"""Pure-OpenCV minimap quest icon & objective-dot cluster detector (pure game screenshot).

Reads directly from the top-right minimap inside a game screenshot (works with CinderMap,
CinderQuest, Questie, pfQuest, and native Blizzard minimaps — zero OS APIs, zero memory reads):
  1. Yellow ``?`` (``turnin``)    -> completed quest ready to turn in (已完成任务)
  2. Yellow ``!`` (``available``) -> available quest ready to accept (可接取任务)
  3. Dense cluster of tiny ringed dots (``mob_cluster``) -> quest mobs / quest objective area (任务怪/任务地点)

All coordinates are converted into north-up compass bearings (0=N, 90=E, 180=S, 270=W) and
estimated yard distances relative to the player arrow at the minimap center.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .lamp_state import detect_minimap_pivot, locate_minimap_circle


@dataclass(frozen=True)
class MinimapPin:
    """Single detected minimap quest marker ('!' available or '?' turn-in)."""

    kind: str  # "turnin" (?) | "available" (!)
    px: float  # full-frame x
    py: float  # full-frame y
    bearing_deg: float  # north-up compass bearing from player (0=N, 90=E)
    dist_px: float
    dist_yd: float  # estimated distance in yards (using outdoor default ~160 yd diameter)
    aspect: float = 1.0
    lc_fill: float = 0.0


@dataclass(frozen=True)
class MinimapDotCluster:
    """Dense cluster of tiny quest-objective spawn dots on the minimap."""

    px: float  # cluster centroid full-frame x
    py: float  # cluster centroid full-frame y
    bearing_deg: float
    dist_px: float
    dist_yd: float
    dot_count: int
    total_dots: int


@dataclass(frozen=True)
class MinimapQuestScan:
    """Result of scanning the minimap for quest turn-ins (?), pickups (!), and mob-dot clusters."""

    valid: bool
    center_xy: tuple[float, float] = (0.0, 0.0)
    radius_px: float = 0.0
    turnins: tuple[MinimapPin, ...] = ()
    availables: tuple[MinimapPin, ...] = ()
    mob_cluster: MinimapDotCluster | None = None
    total_dots: int = 0

    @property
    def nearest_turnin(self) -> MinimapPin | None:
        return self.turnins[0] if self.turnins else None

    @property
    def nearest_available(self) -> MinimapPin | None:
        return self.availables[0] if self.availables else None


_EMPTY_SCAN = MinimapQuestScan(valid=False)


def _find_navy_pivot_patch(frame: np.ndarray, cx_i: int, cy_i: int, rad: int, scale: float) -> tuple[float, float] | None:
    h, w = frame.shape[:2]
    x0, x1 = max(0, cx_i - rad), min(w, cx_i + rad)
    y0, y1 = max(0, cy_i - rad), min(h, cy_i + rad)
    patch = frame[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    b, g, r = cv2.split(patch)
    bi, gi, ri = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)
    navy = (b >= 36) & (b <= 125) & (r <= 72) & (g <= 78) & ((bi - ri) >= 14) & ((bi - gi) >= 9)
    n_lbl, _lbl, stats, cents = cv2.connectedComponentsWithStats(navy.astype(np.uint8), 8)
    best_d2, best_xy = 1e18, None
    min_a, max_a = max(6, int(round(10 * scale * scale))), max(48, int(round(72 * scale * scale)))
    for lbl in range(1, n_lbl):
        a = int(stats[lbl, cv2.CC_STAT_AREA])
        if min_a <= a <= max_a:
            px = x0 + float(cents[lbl][0])
            py = y0 + float(cents[lbl][1])
            d2 = (px - cx_i) ** 2 + (py - cy_i) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_xy = (px, py)
    return best_xy


def _minimap_bounds(frame: np.ndarray) -> tuple[float, float, float] | None:
    """Return `(center_x, center_y, half_width_px)` of the playable minimap interior (< 2 ms fast path)."""
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return None
    scale = h / 960.0
    # Fast check 1: standard Blizzard top-right pivot (~w - 107*scale, 113*scale)
    hit = _find_navy_pivot_patch(frame, int(round(w - 107.0 * scale)), int(round(113.0 * scale)), max(12, int(round(18 * scale))), scale)
    if hit is not None:
        return hit[0], hit[1], max(36.0, 92.0 * scale)
    # Fast check 2: CinderMap square minimap top-right pivot (~w - 126*scale, 174*scale) without HoughCircles
    hit2 = _find_navy_pivot_patch(frame, int(round(w - 126.0 * scale)), int(round(174.0 * scale)), max(22, int(round(32 * scale))), scale)
    if hit2 is not None:
        return hit2[0], hit2[1], max(36.0, 92.0 * scale)
    # Slow fallback for non-standard minimap positions
    pivot = detect_minimap_pivot(frame)
    if pivot is not None:
        return float(pivot[0]), float(pivot[1]), max(36.0, 92.0 * scale)
    circ = locate_minimap_circle(frame)
    if circ is not None:
        return float(circ[0]), float(circ[1]), max(36.0, float(circ[2]) * 0.94)
    return float(w - 107.0 * scale), float(113.0 * scale), max(36.0, 84.0 * scale)


def detect_minimap_quest_pins(
    frame: np.ndarray | None,
    *,
    minimap_diameter_yd: float = 165.0,
) -> MinimapQuestScan:
    """Detect yellow ``?`` (turn-in), yellow ``!`` (available), and dense quest-mob dot clusters
    directly on the game screenshot minimap (< 2.5 ms at 1080p).
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return _EMPTY_SCAN
    h, w = frame.shape[:2]
    bounds = _minimap_bounds(frame)
    if bounds is None:
        return _EMPTY_SCAN
    cx, cy, rad = bounds
    r_i = int(round(rad))
    x0 = max(0, int(round(cx)) - r_i)
    x1 = min(w, int(round(cx)) + r_i)
    y0 = max(0, int(round(cy)) - r_i)
    y1 = min(h, int(round(cy)) + r_i)
    if x1 - x0 < 48 or y1 - y0 < 48:
        return _EMPTY_SCAN

    mm = frame[y0:y1, x0:x1]
    mh, mw = mm.shape[:2]
    # Guard against uniform synthetic frames (no real minimap rendered)
    if float(mm.std()) < 8.0:
        return _EMPTY_SCAN

    scale = h / 960.0
    lcx = cx - x0
    lcy = cy - y0
    yd_per_px = minimap_diameter_yd / max(40.0, 2.0 * rad)

    hsv = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(mm, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(mm)

    # Trim 4px bezel rim so square/circular minimap border gold trim never false-triggers
    rim = max(4, int(round(4.0 * scale)))
    interior = np.zeros((mh, mw), dtype=np.uint8)
    interior[rim : max(rim + 1, mh - rim), rim : max(rim + 1, mw - rim)] = 255

    # 1) Yellow '!' (available) & '?' (turn-in) icons on minimap
    ymask = (
        (interior > 0)
        & (hsv[:, :, 0] >= 18)
        & (hsv[:, :, 0] <= 38)
        & (hsv[:, :, 1] >= 165)
        & (hsv[:, :, 2] >= 180)
        & (r >= 195)
        & (g >= 155)
        & (b <= 75)
    ).astype(np.uint8) * 255

    # Close vertically by ~6px to join the dot below the '!' stem or '?' hook without merging neighbours
    v_gap = max(4, int(round(5.5 * scale)))
    yclose = cv2.morphologyEx(ymask, cv2.MORPH_CLOSE, np.ones((v_gap, 2), np.uint8))
    n_y, _lab_y, st_y, ct_y = cv2.connectedComponentsWithStats(yclose, 8)
    min_h = max(6, int(round(7.0 * scale)))
    max_h = max(24, int(round(32.0 * scale)))
    max_w = max(18, int(round(26.0 * scale)))
    min_area = max(10, int(round(12.0 * scale * scale)))

    turnins: list[MinimapPin] = []
    availables: list[MinimapPin] = []
    for i in range(1, n_y):
        bx, by, bw, bh, area = (int(st_y[i, k]) for k in range(5))
        if area < min_area or not (min_h <= bh <= max_h) or bw > max_w or bw < 2:
            continue
        # Must have dark outline around the icon (distinguishes quest icons from bright yellow map terrain)
        rx0, rx1 = max(0, bx - 2), min(mw, bx + bw + 2)
        ry0, ry1 = max(0, by - 2), min(mh, by + bh + 2)
        ring = gray[ry0:ry1, rx0:rx1]
        if ring.size >= 9 and float(np.percentile(ring, 15)) > 82.0:
            continue

        sub = ymask[by : by + bh, bx : bx + bw] > 0
        aspect = bh / max(1.0, float(bw))
        up_h = max(2, int(round(bh * 0.55)))
        up_fill = float(sub[:up_h, :].mean()) if sub[:up_h, :].size else 0.0
        lc_y0, lc_y1 = max(1, int(bh * 0.25)), max(2, int(bh * 0.58))
        lc_x1 = max(1, int(bw * 0.45))
        lc = sub[lc_y0:lc_y1, :lc_x1]
        lc_fill = float(lc.mean()) if lc.size else 1.0

        # Real 1080p minimap measurements:
        #   '?' (turnin):    aspect ~1.4-1.9, up_fill ~0.35-0.52, lc_fill ~0.08-0.30 (open cavity under hook)
        #   '!' (available): aspect ~2.0-3.8, up_fill ~0.60-0.85, lc_fill ~0.55-1.00 (solid vertical stem)
        is_qmark = (lc_fill <= 0.36 and aspect <= 2.15) or (aspect <= 1.85 and up_fill <= 0.54)
        kind = "turnin" if is_qmark else "available"

        px_l, py_l = float(ct_y[i][0]), float(ct_y[i][1])
        dx = px_l - lcx
        dy = py_l - lcy
        dist_px = math.hypot(dx, dy)
        bearing = round(math.degrees(math.atan2(dx, -dy)) % 360.0, 1) if dist_px >= 1.5 else 0.0
        pin = MinimapPin(
            kind=kind,
            px=round(x0 + px_l, 1),
            py=round(y0 + py_l, 1),
            bearing_deg=bearing,
            dist_px=round(dist_px, 1),
            dist_yd=round(dist_px * yd_per_px, 1),
            aspect=round(aspect, 2),
            lc_fill=round(lc_fill, 2),
        )
        if kind == "turnin":
            turnins.append(pin)
        else:
            availables.append(pin)

    turnins.sort(key=lambda p: p.dist_px)
    availables.sort(key=lambda p: p.dist_px)

    # 2) Dense tiny quest-objective dots ('密密麻麻的小点': cyan/green/blue/purple/orange dots with 1px dark ring)
    d_high = gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 3.0 * scale)
    ym_dil = cv2.dilate(yclose, np.ones((7, 7), np.uint8))
    dmask = (
        (interior > 0)
        & (hsv[:, :, 2] >= 145)
        & (hsv[:, :, 1] >= 55)
        & (d_high >= 22.0)
        & (ym_dil == 0)
    ).astype(np.uint8) * 255
    # Exclude center player arrow disc
    cv2.circle(dmask, (int(round(lcx)), int(round(lcy))), max(12, int(round(15.0 * scale))), 0, -1)

    n_d, _lab_d, st_d, ct_d = cv2.connectedComponentsWithStats(dmask, 8)
    max_dot_d = max(7, int(round(9.0 * scale)))
    max_dot_a = max(32, int(round(44.0 * scale * scale)))
    dots: list[tuple[float, float]] = []
    for i in range(1, n_d):
        bx, by, bw, bh, area = (int(st_d[i, k]) for k in range(5))
        if not (2 <= area <= max_dot_a and 2 <= bw <= max_dot_d and 2 <= bh <= max_dot_d):
            continue
        if max(bw, bh) > 2.1 * max(1, min(bw, bh)):
            continue
        rx0, rx1 = max(0, bx - 2), min(mw, bx + bw + 2)
        ry0, ry1 = max(0, by - 2), min(mh, by + bh + 2)
        ring = gray[ry0:ry1, rx0:rx1]
        rm = np.ones_like(ring, dtype=bool)
        rm[by - ry0 : by - ry0 + bh, bx - rx0 : bx - rx0 + bw] = False
        if rm.any() and float(np.percentile(ring[rm], 25)) <= 66.0:
            dots.append((float(ct_d[i][0]), float(ct_d[i][1])))

    mob_cluster: MinimapDotCluster | None = None
    if len(dots) >= 4:
        # Spatial density clustering: find the densest neighborhood of quest dots (radius ~36% of minimap radius)
        # Prefer high dot density with a gentle tie-break toward closer clusters so we don't cross the map needlessly.
        cl_r2 = (rad * 0.42) ** 2
        best_score = -1.0
        best_members: list[tuple[float, float]] = []
        for ax, ay in dots:
            nbrs = [(bx_, by_) for bx_, by_ in dots if (bx_ - ax) ** 2 + (by_ - ay) ** 2 <= cl_r2]
            if len(nbrs) < 4:
                continue
            mcx = sum(p[0] for p in nbrs) / len(nbrs)
            mcy = sum(p[1] for p in nbrs) / len(nbrs)
            dist_c = math.hypot(mcx - lcx, mcy - lcy)
            # Density dominates; slightly prefer clusters not right on top of player (< 10 px) or extreme edge
            score = float(len(nbrs)) - 0.015 * dist_c + (1.5 if dist_c >= 12.0 * scale else -1.5)
            if score > best_score:
                best_score = score
                best_members = nbrs
        if best_members:
            mcx = sum(p[0] for p in best_members) / len(best_members)
            mcy = sum(p[1] for p in best_members) / len(best_members)
            dx = mcx - lcx
            dy = mcy - lcy
            dist_px = math.hypot(dx, dy)
            bearing = round(math.degrees(math.atan2(dx, -dy)) % 360.0, 1) if dist_px >= 1.5 else 0.0
            mob_cluster = MinimapDotCluster(
                px=round(x0 + mcx, 1),
                py=round(y0 + mcy, 1),
                bearing_deg=bearing,
                dist_px=round(dist_px, 1),
                dist_yd=round(dist_px * yd_per_px, 1),
                dot_count=len(best_members),
                total_dots=len(dots),
            )

    return MinimapQuestScan(
        valid=True,
        center_xy=(round(cx, 1), round(cy, 1)),
        radius_px=round(rad, 1),
        turnins=tuple(turnins[:4]),
        availables=tuple(availables[:6]),
        mob_cluster=mob_cluster,
        total_dots=len(dots),
    )
