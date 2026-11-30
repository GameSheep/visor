"""视觉示教定位：不训练模型，用一段真人录像当参考轨。

思路不是"认出路面"，而是"认出这是上次开到哪一段":

  1. 人正常跑一圈，按固定间隔抽帧，建立 keyframe 序列（`tools/build_reference_track.py`）；
  2. 运行时用 ORB 特征把当前画面匹配到附近的 keyframe；
  3. 用仿射变换把 keyframe 的前视点映射到当前画面；
  4. 前视点相对画面中心的横向偏移，就是 `lateral_error`。

它绕开了"每款游戏重新调 HSV / 分割路面"的坑：参考帧里已经包含了路面、地标、
光影和 HUD，匹配的是整幅画面。代价是每条赛道要先录一圈，且视角/分辨率变化后
需要重新录。

没有匹配上时返回 None，快环会松键；连续偏离过大则标记 `offroad`，交给恢复脚本。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .capture import Frame
from .observation import SteerObservation

log = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class RefKeyframe:
    index: int
    path: Path
    image: np.ndarray          # 已缩放到统一宽度的灰度图
    keypoints: list[Any]
    descriptors: np.ndarray | None
    target: tuple[float, float]  # 前视点（归一化坐标）
    speed: float = 0.0

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


class ReferenceTrack:
    """一组按时间顺序排列的参考帧。"""

    def __init__(self, keyframes: list[RefKeyframe], width: int,
                 roi: tuple[float, float, float, float]) -> None:
        self.keyframes = keyframes
        self.width = width
        self.roi = roi

    def __len__(self) -> int:
        return len(self.keyframes)

    @classmethod
    def load(cls, root: str | Path, *, width: int = 480,
             default_target: tuple[float, float] = (0.5, 0.35),
             max_features: int = 900,
             roi: tuple[float, float, float, float] = (0.05, 0.30, 0.95, 0.95)
             ) -> "ReferenceTrack":
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"参考轨目录不存在：{root}")
        roi = _validate_roi(roi)

        index_path = root / "index.json"
        if index_path.exists():
            raw = json.loads(index_path.read_text(encoding="utf-8"))
            entries = list(raw) if isinstance(raw, list) else list(raw.get("keyframes", []))
        else:
            entries = [{"image": p.name} for p in sorted(root.iterdir())
                       if p.suffix.lower() in _IMAGE_SUFFIXES]

        orb = cv2.ORB_create(nfeatures=max_features, scaleFactor=1.2, nlevels=6)
        keyframes: list[RefKeyframe] = []
        for entry in entries:
            name = str(entry.get("image", ""))
            path = root / name
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                log.warning("参考帧读不出来，跳过：%s", path)
                continue
            image = _resize_to_width(image, width)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            kps, desc = orb.detectAndCompute(gray, _roi_mask(gray.shape, roi))
            target = entry.get("target") or list(default_target)
            try:
                target_point = (float(target[0]), float(target[1]))
            except (TypeError, ValueError, IndexError):
                target_point = default_target
            speed = float(entry.get("speed", 0.0) or 0.0)
            keyframes.append(RefKeyframe(
                index=len(keyframes), path=path, image=gray,
                keypoints=list(kps or []), descriptors=desc,
                target=target_point, speed=speed,
            ))

        if not keyframes:
            raise ValueError(f"参考轨里没有可用图片：{root}")
        return cls(keyframes, width, roi)


@dataclass(frozen=True)
class ReferenceServoConfig:
    """参考帧匹配参数。"""

    #: 当前画面缩放到这个宽度再提特征
    width: int = 480
    #: 只在这个窗口里找匹配；连续失败后再全量重定位
    window_ahead: int = 6
    window_behind: int = 1
    #: 好匹配的最少数量
    min_inliers: int = 10
    #: 特征匹配比率
    ratio: float = 0.75
    #: 连续多少帧认不出后全量搜索
    relocalize_after: int = 8
    #: 横向误差超过这个值（归一化）开始计出界
    offroad_error: float = 1.0
    #: 连续多少帧超限判出界
    offroad_frames: int = 3
    #: 置信度分母（inliers / 这个数，封顶 1）
    confidence_denom: float = 24.0
    #: 匹配分数接近的候选里，选离当前进度最近的那个。
    #: 重复场景/直线段上多个参考帧都能匹配；只看 inlier 数会来回跳。
    similarity_band: float = 0.90
    #: 连续多少帧完全认不出，就报「丢失」并交给恢复脚本（约 1 秒 @20fps）
    lost_offroad_after: int = 20
    #: 丢失后全量重定位时每隔几帧取一个候选（长参考轨全量匹配太慢）
    relocalize_stride: int = 4


class ReferenceServoEstimator:
    """用 ORB + 仿射变换把当前画面映射到参考轨。"""

    def __init__(self, track: ReferenceTrack,
                 cfg: ReferenceServoConfig | None = None) -> None:
        self.track = track
        self.cfg = cfg or ReferenceServoConfig(width=track.width)
        if self.cfg.width != track.width:
            raise ValueError(
                f"ReferenceServoConfig.width={self.cfg.width} 与参考轨宽度 "
                f"{track.width} 不一致；加载参考轨时用同一个宽度")
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._orb = cv2.ORB_create(nfeatures=900, scaleFactor=1.2, nlevels=6)
        self._index = 0
        self._misses = 0
        self._offroad_count = 0
        self.last_index = 0
        self.last_inliers = 0
        self.last_correlation = 0.0

    def reset(self, index: int = 0) -> None:
        self._index = max(0, min(int(index), len(self.track) - 1))
        self._misses = 0
        self._offroad_count = 0

    def estimate(self, frame: Frame | np.ndarray | None) -> SteerObservation | None:
        if frame is None:
            return None
        image = frame.image if isinstance(frame, Frame) else frame
        seq = frame.seq if isinstance(frame, Frame) else 0
        if image is None or getattr(image, "size", 0) == 0:
            return None

        image = _resize_to_width(image, self.cfg.width)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        height, width = gray.shape[:2]
        kps, desc = self._orb.detectAndCompute(
            gray, _roi_mask(gray.shape, self.track.roi))
        if desc is None or len(kps) < self.cfg.min_inliers:
            return self._missed(seq)

        candidates = self._candidates()
        hits: list[tuple[int, np.ndarray, int]] = []
        for keyframe in candidates:
            if keyframe.descriptors is None or len(keyframe.descriptors) < 2:
                continue
            matches = self._matcher.knnMatch(desc, keyframe.descriptors, k=2)
            good = [pair[0] for pair in matches
                    if len(pair) == 2
                    and pair[0].distance < self.cfg.ratio * pair[1].distance]
            if len(good) < self.cfg.min_inliers:
                continue
            src = np.float32([keyframe.keypoints[m.trainIdx].pt for m in good])
            dst = np.float32([kps[m.queryIdx].pt for m in good])
            matrix, inliers = cv2.estimateAffinePartial2D(
                src, dst, method=cv2.RANSAC,
                ransacReprojThreshold=4.0, maxIters=2000, confidence=0.995)
            if matrix is None or inliers is None:
                continue
            count = int(inliers.sum())
            if count < self.cfg.min_inliers:
                continue
            hits.append((keyframe.index, matrix, count))

        if not hits:
            return self._missed(seq)

        # 先找 best inlier，再在"接近 best"的候选里选进度最近的那个：
        # 直线段上相邻参考帧长得几乎一样，纯取 max 会让 keyframe 来回跳。
        top = max(hit[2] for hit in hits)
        band = max(self.cfg.min_inliers, int(round(top * self.cfg.similarity_band)))
        best_index, matrix, inliers = min(
            (hit for hit in hits if hit[2] >= band),
            key=lambda hit: abs(hit[0] - self._index),
        )
        keyframe = self.track.keyframes[best_index]
        # keyframe 的前视点 → 当前画面
        tx = keyframe.target[0] * keyframe.width
        ty = keyframe.target[1] * keyframe.height
        point = matrix @ np.array([tx, ty, 1.0], dtype=np.float64)
        error = (float(point[0]) - width / 2.0) / (width / 2.0)

        confidence = min(1.0, inliers / max(1.0, self.cfg.confidence_denom))
        self._misses = 0
        self.last_index = best_index
        self.last_inliers = inliers
        self.last_correlation = confidence
        if best_index > self._index:
            self._index = best_index

        if abs(error) > self.cfg.offroad_error:
            self._offroad_count += 1
        else:
            self._offroad_count = 0
        offroad = self._offroad_count >= self.cfg.offroad_frames

        return SteerObservation(
            lateral_error=error,
            speed=keyframe.speed,
            confidence=confidence,
            valid=True,
            offroad=offroad,
            seq=seq,
        )

    def _candidates(self) -> list[RefKeyframe]:
        n = len(self.track)
        if self._misses >= self.cfg.relocalize_after:
            stride = max(1, self.cfg.relocalize_stride)
            return self.track.keyframes[::stride]
        lo = max(0, self._index - self.cfg.window_behind)
        hi = min(n, self._index + self.cfg.window_ahead + 1)
        return self.track.keyframes[lo:hi]

    def _missed(self, seq: int) -> SteerObservation | None:
        self._misses += 1
        self.last_inliers = 0
        self.last_correlation = 0.0
        if self._misses >= self.cfg.lost_offroad_after:
            # 连续认不出不是"这一帧不好"，而是已经离开参考轨（或画面被挡住）。
            # 报 offroad 让恢复脚本接管，而不是一直松键滑行。
            self._offroad_count += 1
            return SteerObservation(valid=True, offroad=True,
                                    confidence=0.0, seq=seq)
        return None


def _validate_roi(roi) -> tuple[float, float, float, float]:
    try:
        x0, y0, x1, y1 = (float(v) for v in roi)
    except (TypeError, ValueError):
        raise ValueError("roi 需要四个归一化数：x0,y0,x1,y1") from None
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"roi 必须满足 0<=x0<x1<=1 且 0<=y0<y1<=1，得到 {roi}")
    return x0, y0, x1, y1


def _roi_mask(shape, roi: tuple[float, float, float, float]) -> np.ndarray:
    """只在不含 HUD 的区域提特征。

    赛车画面里速度表/小地图/技能栏是**静止**的，ORB 会大量匹配这些点，
    算出来的变换接近单位矩阵，横向误差永远是 0。默认裁掉顶部 30% 和两边
    5%；不同游戏 HUD 位置不同时用 `--roi` 调整。
    """
    h, w = shape[:2]
    x0, y0, x1, y1 = roi
    mask = np.zeros((h, w), dtype=np.uint8)
    left = max(0, min(w, int(round(x0 * w))))
    right = max(0, min(w, int(round(x1 * w))))
    top = max(0, min(h, int(round(y0 * h))))
    bottom = max(0, min(h, int(round(y1 * h))))
    if right > left and bottom > top:
        mask[top:bottom, left:right] = 255
    return mask


def _resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w == width or w <= 0:
        return image
    scale = width / float(w)
    return cv2.resize(image, (width, max(1, int(round(h * scale)))),
                      interpolation=cv2.INTER_AREA)
