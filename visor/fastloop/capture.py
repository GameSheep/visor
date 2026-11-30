"""30fps 采集环。

刷图链路是 2fps JPEG over WebSocket，够用但**不能用来开赛车**：一帧 500ms，
修正永远晚半秒。快环直接在游戏 PC 本地抓帧（dxcam/mss），只保留最新一帧，
控制线程按自己的节拍取用：

    采集线程 30fps ──► 最新帧槽 ──► 控制线程 15~20Hz

丢帧是设计的一部分：控制跟不上采集时，旧帧没有价值，宁可跳过。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from ..agent.capture import build_capture
from .observation import SteerObservation

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    seq: int
    image: np.ndarray
    timestamp: float


class CaptureThread:
    """后台抓帧，只保留最新一帧。"""

    def __init__(self, *, backend: str = "auto", region=None, fps: float = 30.0,
                 monitor: int = 1,
                 factory: Callable[..., object] | None = None,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        if fps <= 0:
            raise ValueError("fps 必须为正数")
        self._backend = backend
        self._region = list(region) if region else None
        self._fps = float(fps)
        self._monitor = monitor
        self._factory = factory or build_capture
        self._clock = clock
        self._capture = None
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.frames = 0
        self.misses = 0
        self.errors = 0

    def start(self) -> "CaptureThread":
        if self._thread is not None:
            return self
        self._capture = self._factory(self._backend, self._region, self._monitor)
        self._thread = threading.Thread(
            target=self._run, name="fastloop-capture", daemon=True)
        self._thread.start()
        return self

    def latest(self) -> Frame | None:
        with self._lock:
            return self._frame

    def stats(self) -> dict:
        return {"frames": self.frames, "misses": self.misses,
                "errors": self.errors, "fps": self._fps}

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._capture is not None:
            try:
                self._capture.close()
            except Exception:  # noqa: BLE001
                log.exception("关闭采集后端失败")
            self._capture = None

    def __enter__(self) -> "CaptureThread":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _run(self) -> None:
        period = 1.0 / self._fps
        next_at = self._clock()
        while not self._stop.is_set():
            try:
                image = self._capture.grab()
            except Exception:  # noqa: BLE001
                self.errors += 1
                log.exception("快环抓帧失败")
                image = None
            if image is None:
                self.misses += 1
            else:
                now = self._clock()
                with self._lock:
                    self._seq += 1
                    self._frame = Frame(seq=self._seq, image=image, timestamp=now)
                self.frames += 1

            next_at += period
            delay = next_at - self._clock()
            if delay > 0:
                self._stop.wait(delay)
            else:
                # 抓帧本身超时：不要为了补帧疯狂空转，重新对齐节拍
                next_at = self._clock()


class FrameStateSource:
    """采集帧 → 观测。用帧序号去重，过旧直接丢弃。

    `estimator(image)` 目前由视觉伺服实现负责；在它落地之前，测试和回放
    可以直接用 `ReplayEstimator`，快环不关心观测从哪里来。
    """

    def __init__(self, capture: CaptureThread,
                 estimator: Callable[[np.ndarray], SteerObservation | None], *,
                 max_age_ms: float = 150.0,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self._capture = capture
        self._estimator = estimator
        self._max_age_ms = float(max_age_ms)
        self._clock = clock
        self._last_seq = -1
        self.stale = 0
        self.errors = 0

    def latest(self) -> SteerObservation | None:
        frame = self._capture.latest()
        if frame is None or frame.seq == self._last_seq:
            return None
        self._last_seq = frame.seq
        age_ms = (self._clock() - frame.timestamp) * 1000.0
        if age_ms > self._max_age_ms:
            self.stale += 1
            return None
        try:
            observation = self._estimator(frame.image)
        except Exception:  # noqa: BLE001
            self.errors += 1
            log.exception("快环感知失败")
            return None
        if observation is None:
            return None
        return replace(observation, seq=frame.seq)


class VideoCaptureSource:
    """从录像回放（离线验证视觉/控制，不碰游戏）。"""

    name = "video"

    def __init__(self, path, *, repeat_last: bool = True) -> None:
        import cv2

        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise RuntimeError(f"打不开录像：{path}")
        self._repeat_last = repeat_last
        self._last = None

    def grab(self):
        ok, frame = self._cap.read()
        if not ok:
            return self._last if self._repeat_last else None
        self._last = frame
        return frame

    def close(self) -> None:
        self._cap.release()


class SequenceCapture:
    """从图片目录回放（离线验证视觉/控制，不碰游戏）。

    读完后停在最后一帧，`CaptureThread` 会按 fps 重复投递；runner 到时间
    自行停止。
    """

    name = "sequence"

    def __init__(self, paths, *, repeat_last: bool = True) -> None:
        self._paths = sorted(Path(p) for p in paths)
        self._repeat_last = repeat_last
        self._index = 0
        self._last = None

    def grab(self):
        import cv2  # 只在回放时依赖 OpenCV

        if self._index >= len(self._paths):
            return self._last if self._repeat_last else None
        img = cv2.imread(str(self._paths[self._index]), cv2.IMREAD_COLOR)
        self._index += 1
        if img is not None:
            self._last = img
        return img if img is not None else self._last

    def close(self) -> None:
        pass
