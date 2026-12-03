"""Near-field road-surface tracking: the tactical authority for "where do I steer *now*".

The minimap answers *strategic* questions (where does the track go next, which side to be
on, when to slow down).  It cannot answer "is the kart pointing along the road right now",
because one minimap pixel is roughly a full track width.  This module answers that question
from the camera alone:

  * it learns the drivable surface's colour (LAB) online instead of assuming "pale = road"
    (on sandtrack the road is teal while the off-road dunes are pale ochre);
  * per depth row it finds the contiguous drivable span, merging the gap the kart body
    itself cuts into the road;
  * from that span it reports the kart's lateral position on the road, the road's heading
    relative to the kart nose, and whether the kart is already outside the road.

Sign convention matches the rest of the controller: **positive = the road sits to the
kart's right, i.e. steer RIGHT**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

WORK_W = 320
WORK_H = 240
CAR_X = 160.0

# Depth bands (y in the 320x240 work frame).  The chase camera sees the road widest right
# around the kart (NEAR), narrower but closer to head-on ahead of it (MID), thinnest at the
# crest (FAR).  NEAR is the only band that measures "where am I on the road"; FAR is only
# trusted for the heading when it stays inside a plausible cone.
ROWS_NEAR = (150, 176)   # 车正下方/车尾两侧：判"还在不在路上"（会被 HUD 边缘切到，只用作存在性判断）
ROWS_MID = (114, 142)    # 车头前方 2~4m：判横向位置主用这一带（不被任何 HUD 遮挡）
ROWS_FAR = (92, 112)     # 更远处：只用来算路面朝向
ROAD_Y_LO = 90
ROAD_Y_HI = 196
# 透视标定：地面消失线所在的行，以及近似焦距（320x240 下约 55° 水平视场）。
# 路面中心线延长到消失线后的落点，就是这条路"要往哪去"；它离画面中心多远，就是路的方位角。
HORIZON_Y = 70.0
F_PX = 300.0
# 车身所在的那一行（320x240）。横向位置全部折算到这一行来比较，才对车头偏角免疫。
CAR_ROW = 200.0

# Never road, from the driver's seat.
_HUD_BOXES = (
    (0, 0, WORK_W, 34),          # top HUD bar (lane/time/state)
    (0, 136, 84, WORK_H),        # minimap (bottom-left inset)
    (238, 196, WORK_W, WORK_H),  # speedometer / nitro dial
)
# Gaps this small inside a row span are the kart body / its shadow, not a road edge.
_OCCLUSION_GAP = 54.0

# 冷启动帧的可用性门槛：读盘/黑屏/纯色过场里既没有路面也没有结构，
# 在这些帧上做颜色自举必然是白费一次机会（第一版就是这样把三次机会全烧在开赛前）。
_USABLE_MIN_L = 24.0
_USABLE_MIN_STD = 5.0
# 一条路在车身那一行不可能超过这个宽度；比它更宽的"路面"其实是整片沙地。
_PLAUSIBLE_MAX_WIDTH = 170.0
# 认出满屏都是"路面"时，说明颜色模型已经漂到沙地里去了，直接作废重学。
_DEAD_WIDTH = 232.0
_DEAD_COVERAGE = 0.90
# OpenCV HSV 下的水（青绿到蓝，饱和度和亮度都不低）。这个区间里的东西永远不算路面。
_WATER_LO = np.array([70, 70, 50], np.uint8)
_WATER_HI = np.array([125, 255, 255], np.uint8)
# 种子的颜色要在连续这么多帧里都验证通过，模型才算学会：
# 单帧撞大运（正好停在水中／阴影里）学到的颜色会把整轮带偏。
_BOOT_CONFIRM = 3


@dataclass(frozen=True)
class RoadSurface:
    """One frame of near-field surface geometry."""

    ok: bool = False
    lat: float = 0.0            # -1..+1 kart position across the road (+ = road is to the right)
    heading_deg: float = 0.0    # -65..+65 road direction vs kart nose (+ = road bends right)
    coverage: float = 0.0       # fraction of the near wedge that matches the road colour
    width: float = 0.0          # near span width in work px
    conf: float = 0.0           # 0..1 trust in this frame
    on_road: bool = True
    drift_px: float = 0.0       # near span centre minus car centre, in work px
    edge_gap_px: float = 0.0    # signed distance outside the span (>0 = kart left of the road -> steer right)
    rows: int = 0               # depth bands that produced a usable span


class RoadSurfaceTracker:
    """Learns the road's appearance and tracks the drivable span around the kart."""

    def __init__(self, *, learn_rate: float = 0.05) -> None:
        self.learn_rate = float(learn_rate)
        self.reset()

    def reset(self) -> None:
        self._ref: np.ndarray | None = None
        # Brightness (L) swings wildly with sun/shade/dust; the chromatic axes are what
        # actually separate "this is the road surface" from "this is the dune".  So L gets a
        # wide window and (a, b) a tight one.
        self._tol = np.array([42.0, 8.5, 11.0], dtype=np.float32)
        self._center_prev: float | None = None
        self._off_frames = 0
        self._on_frames = 0
        self._boot_attempts = 0
        self._boot_ok = 0
        self._boot_skipped = 0
        self._boot_candidate: np.ndarray | None = None
        self._boot_hits = 0
        self._blank_frames = 0
        self.last_span: dict[int, tuple[float, float]] = {}
        self._lat_ema = 0.0
        self._hdg_ema = 0.0
        self._ema_warm = 0
        self._last = RoadSurface(ok=False, on_road=True)

    def _mask(self, lab: np.ndarray, hsv: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Pixels matching the learned road colour (brightness-tolerant, chroma-strict)."""
        lo = np.clip(self._ref - self._tol, 0, 255).astype(np.uint8)
        hi = np.clip(self._ref + self._tol, 0, 255).astype(np.uint8)
        mask = cv2.inRange(lab, lo, hi)
        mask[~valid] = 0
        # 水永远不是可以开的路面。沙道（sandtrack）上就有一大片青绿色的水塘，颜色和
        # "路面"一样又宽又居中，之前直接把它学成了赛道 —— 然后全程都在"回水里"。
        water = cv2.inRange(hsv, _WATER_LO, _WATER_HI)
        mask[water > 0] = 0
        # When the road is clearly not ochre (it is not here!), the dunes are never road.
        # This keeps a long run from slowly creeping into the sand as the model drifts.
        if float(self._ref[1]) < 112.0:
            ochre = cv2.inRange(hsv, np.array([12, 62, 90], np.uint8), np.array([42, 255, 255], np.uint8))
            mask[ochre > 0] = 0
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # -- geometry helpers --------------------------------------------------
    def _span(
        self, mask: np.ndarray, y1: int, y2: int, *, expect: float | None, half_window: float
    ) -> tuple[float, float, float] | None:
        """Continuous drivable span for a depth band, kart occlusion filled in."""
        band = mask[y1 - ROAD_Y_LO: y2 - ROAD_Y_LO]
        h = max(1, band.shape[0])
        col = band.sum(axis=0) / float(h)
        hit = col >= 0.35
        if expect is not None:
            lo = int(max(0, expect - half_window))
            hi = int(min(WORK_W, expect + half_window))
            keep = np.zeros_like(hit)
            keep[lo:hi] = hit[lo:hi]
            if keep.any():
                hit = keep
        if not hit.any():
            return None
        idx = np.flatnonzero(hit)
        runs: list[tuple[int, int]] = []
        start = prev = int(idx[0])
        for x in idx[1:]:
            x = int(x)
            if x - prev > 3:
                runs.append((start, prev))
                start = x
            prev = x
        runs.append((start, prev))
        runs = [r for r in runs if r[1] - r[0] >= 6]
        if not runs:
            return None
        # Merge runs split only by the kart body / its shadow, then take the widest group.
        groups: list[list[tuple[int, int]]] = [[runs[0]]]
        for r in runs[1:]:
            if r[0] - groups[-1][-1][1] <= _OCCLUSION_GAP:
                groups[-1].append(r)
            else:
                groups.append([r])
        best = max(groups, key=lambda g: g[-1][1] - g[0][0])
        x1, x2 = float(best[0][0]), float(best[-1][1])
        span = max(1.0, x2 - x1)
        density = float(np.mean(col[int(x1): int(x2) + 1]))
        # Ignore noise crumbs that merely happen to be wide when merged.
        if density < 0.28:
            return None
        return x1, x2, density

    def _wedge(self, mask: np.ndarray) -> float:
        wedge = mask[ROWS_NEAR[0] - ROAD_Y_LO: ROWS_NEAR[1] - ROAD_Y_LO, 40:280]
        return float(wedge.mean() / 255.0) if wedge.size else 0.0

    # -- colour model ------------------------------------------------------
    def seed_from_color(self, lab_triplet) -> None:
        """Force the road reference colour (offline validation / manual re-anchor)."""
        self._ref = np.asarray(lab_triplet, dtype=np.float32).reshape(3)
        self._center_prev = None

    def _bootstrap_ref(self, lab: np.ndarray, valid: np.ndarray) -> np.ndarray | None:
        """Road colour from the narrow patch just above the helmet.

        Kept deliberately narrow (~the kart's own width) so it reads the surface the kart is
        *on* rather than averaging road and dune into a phantom colour.  Only used while the
        minimap still says "centred on the ribbon", i.e. right after the start.
        """
        y1, y2 = 100 - ROAD_Y_LO, 124 - ROAD_Y_LO
        sub = lab[y1:y2, 142:178]
        sel = valid[y1:y2, 142:178]
        vals = sub[sel]
        # 纯黑/过曝的像素不是任何材质，先剔掉再取中位色，否则黑屏帧会学出一个"全匹配"的模型。
        if vals.shape[0]:
            keep_l = (vals[:, 0] > 18.0) & (vals[:, 0] < 246.0)
            vals = vals[keep_l]
        if vals.shape[0] < 60:
            return None
        med = np.median(vals, axis=0)
        d = np.linalg.norm(vals - med[None, :], axis=1)
        agree = float(np.mean(d <= 14.0))
        keep = vals[d <= max(9.0, float(np.percentile(d, 60)))]
        # A split patch (kart already straddling an edge) cannot seed a colour model.
        return np.median(keep, axis=0) if agree >= 0.55 and keep.shape[0] >= 40 else None

    @staticmethod
    def _usable(lab: np.ndarray) -> bool:
        """False for black loading screens / flat-colour cutscenes: no road, no structure."""
        l = lab[:, :, 0]
        return float(l.mean()) >= _USABLE_MIN_L and float(l.std()) >= _USABLE_MIN_STD

    # -- main --------------------------------------------------------------
    def update(
        self,
        frame_bgr: np.ndarray,
        *,
        map_centered: bool = False,
    ) -> RoadSurface:
        """Track the drivable surface in one frame.

        `map_centered` is only a *corroboration*: when the minimap independently says the kart
        is sitting on the route ribbon, a surface reading gets a small confidence bonus.  It is
        deliberately not a gate — the frame itself decides whether the kart is on the road.
        """
        small = (
            frame_bgr
            if frame_bgr.shape[:2] == (WORK_H, WORK_W)
            else cv2.resize(frame_bgr, (WORK_W, WORK_H), interpolation=cv2.INTER_LINEAR)
        )
        roi = small[ROAD_Y_LO:ROAD_Y_HI]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        valid = np.ones(lab.shape[:2], dtype=bool)
        for x1, y1, x2, y2 in _HUD_BOXES:
            yy1, yy2 = max(0, y1 - ROAD_Y_LO), min(ROAD_Y_HI - ROAD_Y_LO, y2 - ROAD_Y_LO)
            if yy2 > yy1:
                valid[yy1:yy2, x1:x2] = False
        # The kart body is deliberately NOT masked: it is simply not road-coloured, so it
        # punches a hole in the mask that `_OCCLUSION_GAP` bridges.  A fixed kart box would
        # also erase the road beside the kart, which is exactly what we need to measure.

        if self._ref is None:
            # 只要画面里还有结构，就一直在试 —— 上一版把这个机会锁在"开局三帧"和
            # "小地图确认居中"两个条件后面，结果开局那三帧正是读盘黑屏，整场 150 秒
            # 一次都没自举成功，视觉全程等同于不存在。真正拦"把沙地学成路面"的是
            # 下面那道可信度检查，不是机会次数。
            if not self._usable(lab):
                self._boot_skipped += 1
                return self._last
            seed = self._bootstrap_ref(lab, valid)
            self._boot_attempts += 1
            if seed is None:
                return self._last
            self._ref = seed.astype(np.float32)
            # 自举必须过"像条路"的检查：宽度合理、就在车身下面、而且不是满屏匹配。
            # 否则第一帧车正好压在沙地/水塘上时，会把整片背景学成"路面"，一整轮都纠正不过来。
            mask = self._mask(lab, hsv, valid)
            probe = self._span(mask, *ROWS_NEAR, expect=None, half_window=170.0)
            probe_cov = self._wedge(mask)
            plausible = (
                probe is not None
                and 26.0 <= (probe[1] - probe[0]) <= _PLAUSIBLE_MAX_WIDTH
                and abs(0.5 * (probe[0] + probe[1]) - CAR_X) <= 45.0
                and probe_cov <= 0.93
            )
            if not plausible:
                self._ref = None
                self._boot_candidate = None
                self._boot_hits = 0
                return self._last
            if self._boot_candidate is not None and \
                    float(np.linalg.norm(seed - self._boot_candidate)) <= 18.0:
                self._boot_hits += 1
            else:
                self._boot_hits = 1
            self._boot_candidate = seed.astype(np.float32)
            if self._boot_hits < _BOOT_CONFIRM:
                # 单帧撞对一次不算数：连续几帧都指向同一种"像路"的颜色才收下。
                self._ref = None
                return self._last
            self._boot_ok += 1
        else:
            mask = self._mask(lab, hsv, valid)

        expect = self._center_prev
        mid = self._span(mask, *ROWS_MID, expect=expect, half_window=110.0)
        mid_c = 0.5 * (mid[0] + mid[1]) if mid else expect
        near = self._span(mask, *ROWS_NEAR, expect=mid_c, half_window=100.0)
        far = self._span(mask, *ROWS_FAR, expect=mid_c, half_window=80.0)
        coverage = self._wedge(mask)
        rows = sum(1 for r in (near, mid, far) if r is not None)

        if mid is None and near is None:
            # No drivable span in front of or under the kart: we are off the road (or the
            # road is out of view).  Report the direction to the nearest span we can see.
            self._blank_frames += 1
            if far is None and self._blank_frames >= 4:
                # 颜色模型明显不对（什么都匹配不到）：重新自举一次，而不是瞎跑一整轮。
                self._ref = None
                self._blank_frames = 0
            surf = self._lost(near, far, coverage)
            self._off_frames += 1
            self._on_frames = 0
            self._last = surf
            return surf

        self._blank_frames = 0
        self.last_span = {
            ROWS_NEAR[0]: (0.5 * (near[0] + near[1]), 0.5 * (near[1] - near[0])) if near else None,
            ROWS_MID[0]: (0.5 * (mid[0] + mid[1]), 0.5 * (mid[1] - mid[0])) if mid else None,
            ROWS_FAR[0]: (0.5 * (far[0] + far[1]), 0.5 * (far[1] - far[0])) if far else None,
        }
        self.last_span = {k: v for k, v in self.last_span.items() if v is not None}
        # 横向位置要量在"车所在那一行"，而不是随便挑一条深度带：
        # 车头一歪，同一块路面在画面上会整体横移，只有车所在那一行的偏移才等于真实偏离。
        # 所以把三条带的中心连成一条直线（透视下它就是直线），再外推到车身所在的行。
        samples = [
            (0.5 * (ROWS_NEAR[0] + ROWS_NEAR[1]), near),
            (0.5 * (ROWS_MID[0] + ROWS_MID[1]), mid),
            (0.5 * (ROWS_FAR[0] + ROWS_FAR[1]), far),
        ]
        pts = [
            (yc, 0.5 * (b[0] + b[1]), 0.5 * (b[1] - b[0]))
            for yc, b in samples
            if b is not None and (b[1] - b[0]) >= 12.0
        ]
        heading = 0.0
        if len(pts) >= 2:
            ys = np.array([p_[0] for p_ in pts], dtype=np.float64)
            cxs = np.array([p_[1] for p_ in pts], dtype=np.float64)
            hfs = np.array([p_[2] for p_ in pts], dtype=np.float64)
            ws = np.maximum(4.0, hfs)
            y_mean = float(np.average(ys, weights=ws))
            cx_mean = float(np.average(cxs, weights=ws))
            hf_mean = float(np.average(hfs, weights=ws))
            denom = float(np.sum(ws * (ys - y_mean) ** 2))
            slope = float(np.sum(ws * (ys - y_mean) * (cxs - cx_mean)) / denom) if denom > 1e-6 else 0.0
            hslope = float(np.sum(ws * (ys - y_mean) * (hfs - hf_mean)) / denom) if denom > 1e-6 else 0.0
            center = cx_mean + slope * (CAR_ROW - y_mean)
            half_w = max(10.0, hf_mean + hslope * (CAR_ROW - y_mean))
            if near is not None:
                # 外推出来的宽度不该比车身那一带窄太多，否则 lat 会被放大成假警报。
                half_w = max(half_w, 0.55 * 0.5 * (near[1] - near[0]))
            # 朝向 = 同一条中心线外推到消失线，落点离画面中心多远 = 路的方位角。
            # 这样"车只是横向偏了但车头是正的"不会伪造出一个弯。
            x_horizon = cx_mean + slope * (HORIZON_Y - y_mean)
            heading = math.degrees(math.atan2(x_horizon - CAR_X, F_PX))
        else:
            b = near or mid or far
            assert b is not None
            center = 0.5 * (b[0] + b[1])
            half_w = max(10.0, 0.5 * (b[1] - b[0]))

        width = max(1.0, 2.0 * half_w)
        if width >= _DEAD_WIDTH and coverage >= _DEAD_COVERAGE:
            # 满屏都匹配上了"路面"颜色：这不是路，是模型漂到沙地/天空里去了。
            # 作废它，下一帧重新自举 —— 否则它会带着一个错误模型跑完整场。
            self._ref = None
            self._last = RoadSurface(
                ok=False, on_road=self._last.on_road,
                lat=self._last.lat, heading_deg=self._last.heading_deg,
            )
            return self._last
        drift = center - CAR_X
        lat = float(np.clip(drift / max(12.0, half_w), -3.0, 3.0))

        edge_band = near or mid
        edge_gap = 0.0
        if edge_band is not None:
            ex1, ex2 = edge_band[0], edge_band[1]
            if CAR_X < ex1:          # 车在路面左侧外面 -> 正值 = 要往右打
                edge_gap = ex1 - CAR_X
            elif CAR_X > ex2:        # 车在路面右侧外面 -> 负值 = 要往左打
                edge_gap = ex2 - CAR_X
        heading = float(np.clip(heading, -65.0, 65.0))

        # 可信度：能测到几条带、颜色占多少、车是不是还在带子里。
        conf = float(np.clip(
            0.45 * (rows / 3.0) + 0.35 * min(1.0, coverage * 4.0) + (0.20 if abs(lat) < 1.2 else 0.10),
            0.0, 1.0,
        ))
        if width > _PLAUSIBLE_MAX_WIDTH:
            # 一条路越宽越不像路：170px 起打折，200px 归零。
            plaus = float(np.clip((200.0 - width) / 30.0, 0.0, 1.0))
            conf *= 0.30 + 0.70 * plaus

        self._lat_ema = 0.45 * self._lat_ema + 0.55 * lat
        self._hdg_ema = 0.40 * self._hdg_ema + 0.60 * heading
        if self._ema_warm < 2:
            # 头两帧直接采信，否则一个大的初始偏差会被 EMA 打折，看着像"快回来了"。
            self._lat_ema, self._hdg_ema = lat, heading
            self._ema_warm += 1

        off_now = abs(edge_gap) > 5.0 or abs(lat) > 1.45
        if off_now:
            self._off_frames += 1
            self._on_frames = 0
        else:
            self._on_frames += 1
            self._off_frames = max(0, self._off_frames - 1)
        # Entering off-road is immediate (that is the whole point); leaving it needs the kart
        # to have been inside the span for two consecutive frames.
        on_road = not (off_now and self._off_frames >= 1)
        if not off_now and self._on_frames < 2:
            on_road = abs(edge_gap) <= 2.0
        if map_centered and on_road:
            # 小地图独立地也说"正压在路线带上"：两条互不相干的证据同时成立，可信度略加。
            conf = min(1.0, conf + 0.05)
        self._center_prev = center

        surf = RoadSurface(
            ok=True,
            lat=self._lat_ema,
            heading_deg=self._hdg_ema,
            coverage=coverage,
            width=width,
            conf=conf,
            on_road=on_road,
            drift_px=drift,
            edge_gap_px=edge_gap,
            rows=rows,
        )
        self._last = surf
        return surf

    # -- diagnostics -------------------------------------------------------
    @property
    def booted(self) -> bool:
        return self._ref is not None

    @property
    def boot_stats(self) -> tuple[int, int, int]:
        """`(learned, attempts, skipped)` — 一眼看出"学没学到"和"跳过了多少烂帧"。"""
        return self._boot_ok, self._boot_attempts, self._boot_skipped

    def _lost(self, mid, far, coverage: float) -> RoadSurface:
        """Off the road (or road out of view): point at the nearest span we can still see."""
        best = mid or far
        if best is None:
            return RoadSurface(ok=False, on_road=False, coverage=coverage, conf=0.0,
                               lat=self._last.lat, heading_deg=self._last.heading_deg)
        cx = 0.5 * (best[0] + best[1])
        drift = cx - CAR_X
        width = max(1.0, best[1] - best[0])
        lat = float(np.clip(drift / max(12.0, width * 0.5), -3.0, 3.0))
        self._lat_ema = 0.35 * self._lat_ema + 0.65 * lat
        self._hdg_ema = 0.5 * self._hdg_ema
        # Keep looking at it for a couple of frames so continuity does not snap back.
        self._center_prev = cx
        return RoadSurface(
            ok=True, lat=self._lat_ema, heading_deg=self._hdg_ema, coverage=coverage,
            width=width, conf=0.45, on_road=False, drift_px=drift,
            edge_gap_px=drift, rows=1,
        )


def surface_steer(surf: RoadSurface) -> tuple[float, float]:
    """Turn a surface reading into `(err in [-1,1], corner_deg)` for the controller.

    Stanley-style: the lateral offset is the primary term (that is what "stay on the road"
    means), the road heading is the damping term that stops the kart sawing at the wheel.
    """
    if not surf.ok:
        return 0.0, 0.0
    if not surf.on_road:
        # 方向以"折到车身那一行的横向偏差"为准：它由三条深度带拟合出来，比单条近场带稳；
        # 两者打架时（近场带锁到了另一段路）盲从边缘会把车打向反方向。
        target = surf.lat if abs(surf.lat) > 0.35 else (surf.drift_px if abs(surf.drift_px) > 1.0 else surf.heading_deg)
        push = float(np.clip(0.46 + abs(surf.edge_gap_px) / 60.0, 0.46, 1.0))
        return math.copysign(push, target), 48.0
    lat_term = 0.78 * math.tanh(surf.lat * 1.05)
    # 朝向项只是"贴着中心线时"的阻尼。离开中心线之后它会反过来抵消横向修正，
    # 于是出现"偏了一整个车身、方向盘却回正、然后一直蹭着路边跑"这种最典型的坏行为，
    # 所以它的权重随 |横向偏差| 迅速衰减。
    damp = max(0.0, 1.0 - 2.2 * abs(surf.lat))
    head_term = 0.55 * math.tanh(surf.heading_deg / 18.0) * damp
    err = float(np.clip(lat_term + head_term, -1.0, 1.0))
    if abs(surf.lat) >= 0.35:
        # 明显偏了就必须有实打实的回正力度，不允许"知道偏了却不打方向"。
        floor = min(1.0, 0.30 + 0.55 * (abs(surf.lat) - 0.35))
        if abs(err) < floor and surf.lat * err >= -0.15:
            err = math.copysign(floor, surf.lat)
    corner = max(abs(surf.heading_deg) * 1.30, abs(surf.lat) * 16.0)
    return err, float(corner)
