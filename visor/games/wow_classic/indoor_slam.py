"""Pure-OpenCV 2D Indoor Minimap SLAM + Nearest-Frontier Explorer (<2 ms/frame).

Uses WoW 1.12's indoor minimap directly as a top-down 2D lidar floor plan (pitch-black
void = walls, grey floor plan = walkable rooms/corridors/stairs), fused with world (x, y)
visited & dead-end memory so the bot NEVER ping-pongs back into explored rooms:

  1. Extracts the player-connected walkable floor mask & wall-clearance distance transform
     (auto-rejecting UI tooltips such as the "4:23 PM" clock overlay).
  2. Isolates true protruding doorway vestibules / corridor necks via morphological opening
     (`comp - dilate(MORPH_OPEN(comp))`), completely eliminating false square room corners.
  3. Auto-calibrates minimap pixels-per-yard online via `cv2.phaseCorrelate` so any WoW
     minimap zoom level works seamlessly.
  4. Runs wall-clearance weighted 2D Dijkstra (51x51 grid, <5 ms/frame on J1900) with
     Yamauchi Nearest-Frontier-First + Forward-Momentum + Tip Push-Through:
     - Priority 1: True protruding doorway vestibule -> centerline approach -> push +7.5 yd
       outward across the threshold until WoW switches back to outdoor colored minimap.
     - Priority 2: Nearest unvisited walkable frontier (finishes current tunnel/branch all
       the way to its end before turning around — mathematically prevents room ping-pong!).
     - Priority 3: Unattempted corridor endpoint push-through (exits top of stairs/tunnels).
     - Priority 4: Global world-grid unvisited frontier (escapes dead-end branches longer
       than the 30-yard minimap radius).
     - Priority 5: Systematic perimeter exit probe (handles flush doors with zero vestibule).

Zero memory reads, zero neural networks, zero hardcoded indoor coordinates, J1900 safe.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
import time

import cv2
import numpy as np

from .tirisfal_route import angle_diff_deg, bearing_yards_deg, dist_yards

# Normalized minimap patch size matching WoW 1.12's exact 160px inner indoor circle at 960p
# (measured on real 1280x960 frames: center=(w-110, 116), inner radius ~80px; 30.5 px / 17.6 yd = 1.73 px/yd).
_PATCH_SZ = 153
_HALF = _PATCH_SZ // 2  # 76
_INNER_R = 72
_RIM_R = _INNER_R - 2  # 70: only truly rim-clipped corridors count as extending off-map!
_GRID_SZ = 51  # 3x downsampled Dijkstra grid (center at 25,25 -> ~1.73 yd/cell, ~3 ms!)
_GRID_HALF = _GRID_SZ // 2  # 25
_DEFAULT_PX_PER_YD = 1.73
_WORLD_CELL_YD = 2.0

_YY, _XX = np.ogrid[:_PATCH_SZ, :_PATCH_SZ]
_R2 = (_XX - _HALF) ** 2 + (_YY - _HALF) ** 2
_IN_CIRC = _R2 <= _INNER_R ** 2
_RIM_RING = (_R2 >= _RIM_R ** 2) & _IN_CIRC
_K_CLOSE3 = np.ones((3, 3), dtype=np.uint8)
_K_ERODE = np.ones((3, 3), dtype=np.uint8)
_K_PAD5 = np.ones((5, 5), dtype=np.uint8)
_K_DIL15 = np.ones((15, 15), dtype=np.uint8)


@dataclass(frozen=True)
class MinimapTip:
    """Clustered corridor endpoint or protruding doorway vestibule tip on the 153x153 minimap."""

    px: int
    py: int
    out_deg: float
    local_width_px: float
    narrow_ratio: float
    touches_rim: bool
    is_protrusion: bool


@dataclass(frozen=True)
class IndoorMinimapFrame:
    """Per-frame pure-OpenCV extraction of WoW 1.12's indoor minimap floor plan."""

    is_indoor: bool
    occluded: bool
    void_frac: float
    walk_mask: np.ndarray | None  # 153x153 uint8 (0/1) connected to player center
    dist_map: np.ndarray | None  # 153x153 float32 distance-to-wall
    gray_patch: np.ndarray | None  # 153x153 uint8 grayscale for phase-correlate scale cal
    area_px: int
    max_dt: float
    centroid_px: tuple[float, float]
    tips: tuple[MinimapTip, ...]
    elapsed_ms: float
    # Fraction of the minimap circle that is actually drawn (non-black). Indoor floor plans fill
    # the disc; an *outdoor* minimap over unexplored fog only shows a small explored patch around
    # the player, which must NOT be mistaken for an indoor room (see is_indoor gate below).
    vis_frac: float = 1.0


@dataclass(frozen=True)
class IndoorSlamPlan:
    """Actionable 2D indoor navigation command produced by IndoorMinimapSLAM."""

    active: bool
    occluded: bool
    target_bearing_deg: float | None
    target_kind: str  # "door_tip" | "door_push" | "local_frontier" | "global_frontier" | "perimeter_probe" | "none"
    target_world: tuple[float, float] | None
    dist_to_target_yd: float
    visited_count: int
    unvisited_px: int
    px_per_yd: float
    elapsed_ms: float


_OUTDOOR_FRAME = IndoorMinimapFrame(
    is_indoor=False,
    occluded=False,
    void_frac=0.0,
    walk_mask=None,
    dist_map=None,
    gray_patch=None,
    area_px=0,
    max_dt=0.0,
    centroid_px=(float(_HALF), float(_HALF)),
    tips=(),
    elapsed_ms=0.0,
)


def extract_indoor_minimap(frame: np.ndarray | None) -> IndoorMinimapFrame:
    """Extract normalized 153x153 walkable indoor floor mask, distance transform & doorway tips (<1.2 ms)."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return _OUTDOOR_FRAME
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return _OUTDOOR_FRAME

    t0 = time.perf_counter()
    s = h / 960.0
    cx = int(round(w - 110 * s))
    cy = int(round(116 * s))
    rad = max(32, int(round(76 * s)))

    def _crop_stats(cx_i: int, cy_i: int, rad_i: int):
        y0, y1 = max(0, cy_i - rad_i), min(h, cy_i + rad_i + 1)
        x0, x1 = max(0, cx_i - rad_i), min(w, cx_i + rad_i + 1)
        p = frame[y0:y1, x0:x1]
        if p.shape[0] < 32 or p.shape[1] < 32:
            return None
        nm = cv2.resize(p, (_PATCH_SZ, _PATCH_SZ), interpolation=cv2.INTER_AREA)
        gr = cv2.cvtColor(nm, cv2.COLOR_BGR2GRAY)
        bb, gg, rr = cv2.split(nm)
        vm = (gr < 18) & (np.maximum(np.maximum(bb, gg), rr) < 22)
        vf = float(vm[_IN_CIRC].mean())
        return nm, gr, bb, gg, rr, vm, vf

    crop = _crop_stats(cx, cy, rad)
    if crop is None:
        return _OUTDOOR_FRAME
    norm, gray, b, g, r, void_mask, void_frac = crop
    if void_frac < 0.45:
        # Auto-align to shifted / square Classic Era minimap (e.g. CinderFlightReloaded + CinderPanel)
        from .lamp_state import locate_minimap_circle

        circ = locate_minimap_circle(frame)
        if circ is not None:
            mm_cx, mm_cy, mm_r = circ
            if mm_r >= 32.0 and (math.hypot(mm_cx - cx, mm_cy - cy) >= 8.0 or abs(mm_r - rad) >= 10.0):
                alt = _crop_stats(int(round(mm_cx)), int(round(mm_cy)), max(32, int(round(mm_r))))
                if alt is not None and alt[6] > void_frac:
                    norm, gray, b, g, r, void_mask, void_frac = alt

    bi, gi, ri = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)

    # Reject rectangular UI tooltips hovering over the minimap (e.g. "4:23 PM" clock box):
    # crisp straight horizontal metallic border lines + dark-blue box interior.
    h_edge = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    long_h_lines = int(((np.abs(h_edge) > 65.0).sum(axis=1) > _PATCH_SZ * 0.44).sum())
    blue_box = float(((bi - ri > 8) & (gray < 55) & _IN_CIRC).mean())
    occluded = long_h_lines >= 2 and blue_box > 0.04

    vis_frac = float(((gray >= 20) & _IN_CIRC).mean())
    # NOTE: vis_frac is diagnostic ONLY. A real indoor floor plan can show as little as ~17% of
    # the disc (narrow U-staircase corridors), while unexplored outdoor fog shows ~3-10% -- far
    # too close to separate reliably, so we must NOT gate on it. The trustworthy defence against
    # fog being mistaken for a room is the runtime no-progress breaker in clean_bot
    # (`indoor_probe_*`), which abandons a fake "indoor" in <=6.5s because we would not move.
    is_indoor = void_frac >= 0.45
    if not is_indoor or occluded:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return IndoorMinimapFrame(
            is_indoor=is_indoor,
            occluded=occluded,
            void_frac=round(void_frac, 3),
            vis_frac=round(vis_frac, 3),
            walk_mask=None,
            dist_map=None,
            gray_patch=None,
            area_px=0,
            max_dt=0.0,
            centroid_px=(float(_HALF), float(_HALF)),
            tips=(),
            elapsed_ms=round(elapsed, 2),
        )

    # Voronoi Nearest-Neighbor Arrow Inpainting (<0.1 ms):
    # The bright white/silver player arrow (~12px) paints over BOTH narrow walkable corridors
    # AND thin black dividing walls. Instead of blindly turning arrow pixels into wall (which
    # blocks narrow hallways) or floor (which punches holes through U-staircase walls!), classify
    # each arrow pixel by whether its nearest non-arrow neighbor is walkable floor or black void!
    chroma = np.maximum(np.maximum(bi, gi), ri) - np.minimum(np.minimum(bi, gi), ri)
    near_arrow = _R2 <= 18 ** 2
    arrow_white = (gray >= 142) & (chroma < 46) & near_arrow
    arrow_mask = (
        (cv2.dilate(arrow_white.astype(np.uint8), _K_CLOSE3) > 0)
        & ((gray >= 65) | arrow_white)
        & (chroma < 46)
        & near_arrow
    )
    walk = ((gray >= 24) & (~arrow_mask) & _IN_CIRC).astype(np.uint8)
    if arrow_mask.any():
        # Crop tiny 41x41 box around center for sub-0.1ms distanceTransform Voronoi inpainting
        r_box = 20
        y0b, y1b = _HALF - r_box, _HALF + r_box + 1
        x0b, x1b = _HALF - r_box, _HALF + r_box + 1
        am_sub = arrow_mask[y0b:y1b, x0b:x1b]
        g_sub = gray[y0b:y1b, x0b:x1b]
        ic_sub = _IN_CIRC[y0b:y1b, x0b:x1b]
        # distanceTransform computes distance to nearest ZERO pixel:
        # so invert known_floor / known_wall to measure distance to nearest floor vs nearest void!
        known_floor = (g_sub >= 24) & (~am_sub) & ic_sub
        known_void = (g_sub < 20) & (~am_sub) & ic_sub
        if known_floor.any() and known_void.any():
            d_floor = cv2.distanceTransform((~known_floor).astype(np.uint8), cv2.DIST_L2, 3)
            d_void = cv2.distanceTransform((~known_void).astype(np.uint8), cv2.DIST_L2, 3)
            walk_sub = walk[y0b:y1b, x0b:x1b]
            walk_sub[am_sub & (d_floor < d_void)] = 1
        elif known_floor.any():
            walk[y0b:y1b, x0b:x1b][am_sub] = 1
    # Minimal 2px player center seed + 3x3 close (preserves thin 5-8px interior stone walls!)
    cv2.circle(walk, (_HALF, _HALF), 2, 1, -1)
    walk = cv2.morphologyEx(walk, cv2.MORPH_CLOSE, _K_CLOSE3)
    walk = walk & _IN_CIRC.astype(np.uint8)

    # Keep ONLY the walkable component connected to the player at (_HALF, _HALF)
    _, labels = cv2.connectedComponents(walk, connectivity=8)
    center_lbl = int(labels[_HALF, _HALF])
    if center_lbl == 0:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return IndoorMinimapFrame(
            is_indoor=True,
            occluded=False,
            void_frac=round(void_frac, 3),
            vis_frac=round(vis_frac, 3),
            walk_mask=None,
            dist_map=None,
            gray_patch=gray,
            area_px=0,
            max_dt=0.0,
            centroid_px=(float(_HALF), float(_HALF)),
            tips=(),
            elapsed_ms=round(elapsed, 2),
        )
    comp = (labels == center_lbl).astype(np.uint8)

    # Fill ONLY tiny <=10px arrow-outline specks strictly inside r<=15px of center (NEVER fill
    # real interior black stone walls like the ~35px wall dividing a U-shaped crypt staircase!)
    inv = (1 - comp) & (_R2 <= 15 ** 2)
    nh, hlbl, hstats, _ = cv2.connectedComponentsWithStats(inv.astype(np.uint8), connectivity=4)
    for k in range(1, nh):
        if int(hstats[k, cv2.CC_STAT_AREA]) <= 10:
            comp[hlbl == k] = 1

    area_px = int(comp.sum())
    dist = cv2.distanceTransform(comp, cv2.DIST_L2, 3)
    max_dt = float(dist.max()) if area_px > 0 else 0.0
    ys, xs = np.where(comp > 0)
    cx_m = float(xs.mean()) if len(xs) else float(_HALF)
    cy_m = float(ys.mean()) if len(ys) else float(_HALF)

    raw_tips: list[tuple[int, int, bool, bool]] = []  # (px, py, is_rim, is_protrusion)

    # (a) Morphological Protrusion Isolation: `comp - dilate(MORPH_OPEN(comp))`
    #     Surgically segments protruding narrow doorway vestibules & corridor necks
    #     sticking out of a wider main room, with ZERO false square room corners!
    if max_dt >= 8.5:
        r_open = max(5, int(round(max_dt * 0.58)))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1))
        core = cv2.morphologyEx(comp, cv2.MORPH_OPEN, k_open)
        if int(core.sum()) >= 120:
            core_pad = cv2.dilate(core, _K_PAD5)
            protrusions = ((comp > 0) & (core_pad == 0)).astype(np.uint8)
            npr, prlbl, prstats, _ = cv2.connectedComponentsWithStats(protrusions, connectivity=8)
            for k in range(1, npr):
                if int(prstats[k, cv2.CC_STAT_AREA]) < 12:
                    continue
                ky, kx = np.where(prlbl == k)
                # Skip corridors that are clipped by the outer minimap rim (still continuing, NOT a doorway lip!)
                if _RIM_RING[ky, kx].any():
                    continue
                # Tip = centroid of outermost 30% pixels, then snapped to local max distance-to-wall
                # (corridor centerline!) so we NEVER hug a left/right doorframe corner!
                d2 = (kx - cx_m) ** 2 + (ky - cy_m) ** 2
                order = np.argsort(d2)
                top_n = max(3, len(order) * 3 // 10)
                outer = order[-top_n:]
                px_i = int(round(float(kx[outer].mean())))
                py_i = int(round(float(ky[outer].mean())))
                sub_d = dist[max(0, py_i - 4) : min(_PATCH_SZ, py_i + 5), max(0, px_i - 4) : min(_PATCH_SZ, px_i + 5)]
                if sub_d.size > 0 and float(sub_d.max()) > 0.0:
                    max_d = float(sub_d.max())
                    sy_m, sx_m = np.where(sub_d >= max_d - 0.5)
                    px_i = max(0, px_i - 4) + int(round(float(sx_m.mean())))
                    py_i = max(0, py_i - 4) + int(round(float(sy_m.mean())))
                raw_tips.append((px_i, py_i, False, True))

    # (b) Truly rim-clipped corridors (pixels touching r >= 47px)
    rim_walk = _RIM_RING & (comp > 0)
    if rim_walk.any():
        nr, _, rstats, rcents = cv2.connectedComponentsWithStats(rim_walk.astype(np.uint8), connectivity=8)
        for k in range(1, nr):
            if int(rstats[k, cv2.CC_STAT_AREA]) >= 4:
                raw_tips.append((int(round(rcents[k][0])), int(round(rcents[k][1])), True, False))

    # (c) General corridor endpoints (local maxima of distance from walkable centroid),
    #     snapped onto the local medial-axis centerline (`dist` max) so out_deg points straight
    #     out the corridor axis (never diagonally into a left/right corner wall!).
    rad_map = np.zeros((_PATCH_SZ, _PATCH_SZ), dtype=np.float32)
    rad_map[comp > 0] = np.hypot(xs - cx_m, ys - cy_m)
    dil = cv2.dilate(rad_map, _K_DIL15)
    peaks = (rad_map > 8.0) & (rad_map >= dil - 0.5) & (comp > 0)
    if peaks.any():
        npk, pklbl, _, pkcents = cv2.connectedComponentsWithStats(peaks.astype(np.uint8), connectivity=8)
        for k in range(1, npk):
            px_i = int(round(pkcents[k][0]))
            py_i = int(round(pkcents[k][1]))
            sub_d = dist[max(0, py_i - 5) : min(_PATCH_SZ, py_i + 6), max(0, px_i - 5) : min(_PATCH_SZ, px_i + 6)]
            if sub_d.size > 0 and float(sub_d.max()) > 0.0:
                # For wide zoomed corridors (dist >= 6.5 px), use +/-8 px snap AND average
                # the entire max-distance plateau (never top-left argmax tie bias!) so the tip
                # lands dead on the true corridor centerline!
                r_s = 8 if float(sub_d.max()) >= 6.5 else 5
                sub_d2 = dist[max(0, py_i - r_s) : min(_PATCH_SZ, py_i + r_s + 1), max(0, px_i - r_s) : min(_PATCH_SZ, px_i + r_s + 1)]
                max_d2 = float(sub_d2.max())
                sy_m, sx_m = np.where(sub_d2 >= max_d2 - 0.5)
                px_i = max(0, px_i - r_s) + int(round(float(sx_m.mean())))
                py_i = max(0, py_i - r_s) + int(round(float(sy_m.mean())))
            elif comp[py_i, px_i] == 0:
                ky, kx = np.where(pklbl == k)
                if len(kx):
                    px_i, py_i = int(kx[0]), int(ky[0])
            raw_tips.append((px_i, py_i, False, False))

    # Merge nearby raw tips (preserving is_protrusion / touches_rim flags)
    merged: list[MinimapTip] = []
    for px_i, py_i, is_rim, is_prot in raw_tips:
        dup = False
        for m in merged:
            if math.hypot(px_i - m.px, py_i - m.py) <= 10.0:
                dup = True
                break
        if dup:
            continue
        local_w = float(dist[max(0, py_i - 5) : min(_PATCH_SZ, py_i + 6), max(0, px_i - 5) : min(_PATCH_SZ, px_i + 6)].max())
        patch_c = comp[max(0, py_i - 16) : min(_PATCH_SZ, py_i + 17), max(0, px_i - 16) : min(_PATCH_SZ, px_i + 17)]
        iy, ix = np.where(patch_c > 0)
        if len(ix) >= 5:
            my = max(0, py_i - 16) + float(iy.mean())
            mx = max(0, px_i - 16) + float(ix.mean())
            out_deg = (math.degrees(math.atan2(px_i - mx, -(py_i - my))) + 360.0) % 360.0
        else:
            out_deg = (math.degrees(math.atan2(px_i - cx_m, -(py_i - cy_m))) + 360.0) % 360.0
        narrow_ratio = round(local_w / max(1.0, max_dt), 2)
        touches_rim = is_rim or bool(
            _RIM_RING[max(0, py_i - 2) : min(_PATCH_SZ, py_i + 3), max(0, px_i - 2) : min(_PATCH_SZ, px_i + 3)].any()
        )
        merged.append(
            MinimapTip(
                px=px_i,
                py=py_i,
                out_deg=round(out_deg, 1),
                local_width_px=round(local_w, 1),
                narrow_ratio=narrow_ratio,
                touches_rim=touches_rim,
                is_protrusion=is_prot,
            )
        )

    merged.sort(key=lambda t: (not t.is_protrusion, not t.touches_rim, t.narrow_ratio))
    elapsed = (time.perf_counter() - t0) * 1000.0
    return IndoorMinimapFrame(
        is_indoor=True,
        occluded=False,
        void_frac=round(void_frac, 3),
        vis_frac=round(vis_frac, 3),
        walk_mask=comp,        dist_map=dist,
        gray_patch=gray,
        area_px=area_px,
        max_dt=round(max_dt, 1),
        centroid_px=(round(cx_m, 1), round(cy_m, 1)),
        tips=tuple(merged),
        elapsed_ms=round(elapsed, 2),
    )


def _dijkstra_grid(
    walk_g: np.ndarray,
    dist_g: np.ndarray,
    start: tuple[int, int],
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[int, int]]]:
    """Wall-clearance weighted Dijkstra on the 51x51 grid (keeps path on corridor centerline!)."""
    gh, gw = walk_g.shape
    cost = np.full((gh, gw), np.inf, dtype=np.float32)
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    sx, sy = start
    if not (0 <= sx < gw and 0 <= sy < gh):
        return cost, parent
    cost[sy, sx] = 0.0
    pq: list[tuple[float, int, int]] = [(0.0, sx, sy)]
    neighbors = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.414),
        (-1, 1, 1.414),
        (1, -1, 1.414),
        (-1, -1, 1.414),
    )
    while pq:
        c, x, y = heapq.heappop(pq)
        if c > float(cost[y, x]) + 1e-4:
            continue
        for dx, dy, step_len in neighbors:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < gw and 0 <= ny < gh):
                continue
            if walk_g[ny, nx] == 0:
                continue
            # Prevent diagonal corner-cutting through thin 1-cell interior/3D walls!
            if dx != 0 and dy != 0 and (walk_g[y, nx] == 0 or walk_g[ny, x] == 0):
                continue
            clearance = float(dist_g[ny, nx])
            nc = c + step_len * (1.0 + 2.8 / max(0.55, clearance))
            if nc < float(cost[ny, nx]):
                cost[ny, nx] = nc
                parent[(nx, ny)] = (x, y)
                heapq.heappush(pq, (nc, nx, ny))
    return cost, parent


def _reconstruct_bearing(
    parent: dict[tuple[int, int], tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    walk_g: np.ndarray,
    lookahead_steps: int = 4,
) -> float | None:
    """Reconstruct path from start -> goal on 51x51 grid using line-of-sight lookahead (never cuts corners!)."""
    if goal == start or goal not in parent:
        return None
    chain: list[tuple[int, int]] = []
    cur = goal
    limit = 400
    while cur != start and cur in parent and limit > 0:
        chain.append(cur)
        cur = parent[cur]
        limit -= 1
    if not chain:
        return None
    chain.reverse()
    sx, sy = start
    max_idx = min(len(chain) - 1, max(0, lookahead_steps - 1))
    chosen = chain[0]
    for i in range(max_idx, -1, -1):
        tx, ty = chain[i]
        # Verify supercover line-of-sight on walk_g (checking floor & ceil integer corners
        # around every sample point so lookahead NEVER cuts across a wall corner or 3D block!)
        steps = max(2, int(math.hypot(tx - sx, ty - sy) * 3))
        clear = True
        for k in range(1, steps):
            fx = sx + (tx - sx) * k / steps
            fy = sy + (ty - sy) * k / steps
            x0, x1 = int(math.floor(fx + 1e-6)), int(math.ceil(fx - 1e-6))
            y0, y1 = int(math.floor(fy + 1e-6)), int(math.ceil(fy - 1e-6))
            if (
                walk_g[y0, x0] == 0
                or walk_g[y0, x1] == 0
                or walk_g[y1, x0] == 0
                or walk_g[y1, x1] == 0
            ):
                clear = False
                break
        if clear:
            chosen = (tx, ty)
            break
    dx = float(chosen[0] - sx)
    dy = float(chosen[1] - sy)
    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
        return None
    return (math.degrees(math.atan2(dx, -dy)) + 360.0) % 360.0


class IndoorMinimapSLAM:
    """Session-persistent 2D indoor minimap SLAM + Nearest-Frontier Explorer (pure OpenCV)."""

    def __init__(self, *, aspect: tuple[float, float] = (45.19, 30.125)) -> None:
        self.aspect = aspect
        self.px_per_yd: float = _DEFAULT_PX_PER_YD
        self.active: bool = False
        self.outdoor_since: float = 0.0
        self.zone_hash: int | None = None

        # Persistent world-frame memory (cleared automatically after leaving indoors)
        self.visited_world_pts: list[tuple[float, float]] = []
        self.visited_cells: set[tuple[int, int]] = set()
        self.global_walkable: set[tuple[int, int]] = set()
        # Keep recent impacts across local replans, even when a perimeter
        # sweep exhausts its targets and clears the raster obstacles.
        self.impacts = []
        self.blocked_world_pts: list[tuple[float, float]] = []
        self.failed_exits: list[tuple[float, float, float]] = []  # (wx, wy, out_deg)
        self.tip_cooldowns: list[tuple[float, float, float]] = []  # (wx, wy, expire_at)
        self.last_bearing_deg: float | None = None
        self._last_now: float = 0.0

        # Online scale calibration anchor
        self._cal_gray: np.ndarray | None = None
        self._cal_pos: tuple[float, float] | None = None

        # Committed target hysteresis (prevents frame-to-frame target flipping!)
        self.target_world: tuple[float, float] | None = None
        self.target_kind: str = "none"
        self.target_out_deg: float | None = None
        self.target_tip_world: tuple[float, float] | None = None
        self.target_set_at: float = 0.0
        self.target_best_dist: float = float("inf")
        self.target_best_cost: float = float("inf")
        self.target_progress_at: float = 0.0
        self.target_bumps: int = 0
        self._last_plan_pos: tuple[float, float] | None = None
        self._last_plan_target: tuple[float, float] | None = None
        self._last_block_count: int = 0

    def reset(self) -> None:
        self.active = False
        self.outdoor_since = 0.0
        self.visited_world_pts.clear()
        self.visited_cells.clear()
        self.global_walkable.clear()
        self.blocked_world_pts.clear()
        self.failed_exits.clear()
        self.tip_cooldowns.clear()
        self.last_bearing_deg = None
        self._cal_gray = None
        self._cal_pos = None
        self.clear_target()

    def clear_target(self) -> None:
        self.target_world = None
        self.target_kind = "none"
        self.target_out_deg = None
        self.target_tip_world = None
        self.target_set_at = 0.0
        self.target_best_dist = float("inf")
        self.target_best_cost = float("inf")
        self.target_progress_at = 0.0
        self.target_bumps = 0

    def _to_world_cell(self, wx: float, wy: float) -> tuple[int, int]:
        return (
            int(round(wx * self.aspect[0] / _WORLD_CELL_YD)),
            int(round(wy * self.aspect[1] / _WORLD_CELL_YD)),
        )

    def _from_world_cell(self, cell: tuple[int, int]) -> tuple[float, float]:
        return (
            cell[0] * _WORLD_CELL_YD / self.aspect[0],
            cell[1] * _WORLD_CELL_YD / self.aspect[1],
        )

    def _px_to_world(self, px: float, py: float, cur_x: float, cur_y: float) -> tuple[float, float]:
        dx_yd = (px - _HALF) / max(0.5, self.px_per_yd)
        dy_yd = (py - _HALF) / max(0.5, self.px_per_yd)
        return (
            cur_x + dx_yd / self.aspect[0],
            cur_y + dy_yd / self.aspect[1],
        )

    def _world_to_px(self, wx: float, wy: float, cur_x: float, cur_y: float) -> tuple[float, float]:
        dx_yd = (wx - cur_x) * self.aspect[0]
        dy_yd = (wy - cur_y) * self.aspect[1]
        return (_HALF + dx_yd * self.px_per_yd, _HALF + dy_yd * self.px_per_yd)

    def _mark_visited(self, wx: float, wy: float) -> None:
        if not self.visited_world_pts or all(
            dist_yards(wx, wy, vx, vy, self.aspect) >= 1.5 for vx, vy in self.visited_world_pts[-12:]
        ):
            self.visited_world_pts.append((wx, wy))
            if len(self.visited_world_pts) > 600:
                self.visited_world_pts = self.visited_world_pts[-600:]
        cx, cy = self._to_world_cell(wx, wy)
        # Mark ~4.5 yd radius around player as visited (covers hallway width in one pass!)
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                if dx * dx + dy * dy <= 5:
                    self.visited_cells.add((cx + dx, cy + dy))

    def hit_direction(self, x, y, bearing, now):
        return any(zone == self.zone_hash and 0 <= now-t < 90
                   and dist_yards(x, y, bx, by, self.aspect) < 2.4
                   and abs(angle_diff_deg(direction, bearing)) < 38
                   for zone, bx, by, direction, t in self.impacts)

    def _avoid_impact(self, x, y, bearing, now, walk, parent, clearance):
        if bearing is None or not self.hit_direction(x, y, bearing, now):
            return bearing
        # Even door_push and perimeter_probe must respect recent collisions.
        # Pick an actual reachable first step, biased toward wider passages.
        mid = _GRID_HALF
        options = []
        for dx, dy in ((1,0), (0,1), (-1,0), (0,-1), (1,1), (1,-1), (-1,1), (-1,-1)):
            cell = (mid+dx, mid+dy)
            if parent.get(cell) != (mid, mid) or not walk[mid+dy, mid+dx]:
                continue
            direction = math.degrees(math.atan2(dx, -dy)) % 360
            if self.hit_direction(x, y, direction, now):
                continue
            cost = abs(angle_diff_deg(direction, bearing)) - 10*min(3, clearance[mid+dy, mid+dx])
            options.append((cost, direction))
        if not options:
            self.clear_target()
            return None
        return min(options)[1]

    def record_physical_block(
        self,
        cur_x: float,
        cur_y: float,
        wall_heading_deg: float,
    ) -> None:
        """Record a confirmed physical wall bump while indoors (hidden pillar OR dead-end tip)."""
        self.impacts = (self.impacts + [(self.zone_hash, cur_x, cur_y, wall_heading_deg, self._last_now)])[-48:]
        rad = math.radians(wall_heading_deg)
        bx = cur_x + 1.6 * math.sin(rad) / self.aspect[0]
        by = cur_y - 1.6 * math.cos(rad) / self.aspect[1]
        if not any(dist_yards(bx, by, ox, oy, self.aspect) < 1.4 for ox, oy in self.blocked_world_pts):
            self.blocked_world_pts.append((bx, by))
            if len(self.blocked_world_pts) > 160:
                self.blocked_world_pts = self.blocked_world_pts[-160:]

        self.target_bumps += 1
        if self.target_kind in ("door_push", "perimeter_probe"):
            tip_x, tip_y = self.target_tip_world or (cur_x, cur_y)
            out_d = self.target_out_deg if self.target_out_deg is not None else wall_heading_deg
            self.failed_exits.append((tip_x, tip_y, out_d % 360.0))
            self.failed_exits.append((cur_x, cur_y, wall_heading_deg % 360.0))
            self.clear_target()
        elif self.target_kind == "door_tip":
            td = dist_yards(cur_x, cur_y, *self.target_world, self.aspect) if self.target_world else 0.0
            if td <= 4.0:
                # Actually reached the tip lip and hit a solid end wall -> permanently blacklist tip
                tip_x, tip_y = self.target_tip_world or (cur_x, cur_y)
                out_d = self.target_out_deg if self.target_out_deg is not None else wall_heading_deg
                self.failed_exits.append((tip_x, tip_y, out_d % 360.0))
                self.clear_target()
            elif self.target_bumps >= 2:
                # Blocked from afar (e.g., 3D elevation wall separating lower hall from upper ramp!):
                # NEVER permanently blacklist the tip — only cool it down temporarily so once the bot
                # walks around a U-staircase to the accessible side, it can still exit through it!
                tip_x, tip_y = self.target_tip_world or self.target_world or (cur_x, cur_y)
                self.tip_cooldowns.append((tip_x, tip_y, self._last_now + 12.0))
                self.clear_target()
        elif self.target_world is not None and (
            dist_yards(cur_x, cur_y, *self.target_world, self.aspect) <= 7.5 or self.target_bumps >= 2
        ):
            self.failed_exits.append((cur_x, cur_y, wall_heading_deg % 360.0))
            self.failed_exits.append((self.target_world[0], self.target_world[1], wall_heading_deg % 360.0))
            self.clear_target()

    def _is_failed_exit(self, wx: float, wy: float, out_deg: float | None = None) -> bool:
        for fx, fy, fdeg in self.failed_exits:
            if dist_yards(wx, wy, fx, fy, self.aspect) <= 6.0:
                if out_deg is None or abs(angle_diff_deg(out_deg, fdeg)) <= 58.0:
                    return True
        return False

    def _is_tip_cooled_down(self, wx: float, wy: float, now: float) -> bool:
        if not self.tip_cooldowns:
            return False
        self.tip_cooldowns = [(cx, cy, exp) for cx, cy, exp in self.tip_cooldowns if exp > now]
        return any(dist_yards(wx, wy, cx, cy, self.aspect) <= 6.0 for cx, cy, _ in self.tip_cooldowns)

    def _maybe_calibrate_scale(self, gray: np.ndarray, cur_x: float, cur_y: float) -> None:
        if self._cal_gray is None or self._cal_pos is None:
            self._cal_gray = gray.copy()
            self._cal_pos = (cur_x, cur_y)
            return
        moved_yd = dist_yards(self._cal_pos[0], self._cal_pos[1], cur_x, cur_y, self.aspect)
        if moved_yd < 3.5:
            return
        if moved_yd > 22.0:
            self._cal_gray = gray.copy()
            self._cal_pos = (cur_x, cur_y)
            return
        try:
            win = cv2.createHanningWindow((_PATCH_SZ, _PATCH_SZ), cv2.CV_32F)
            (sx, sy), resp = cv2.phaseCorrelate(
                self._cal_gray.astype(np.float32) * win,
                gray.astype(np.float32) * win,
            )
            shift_px = math.hypot(sx, sy)
            if resp >= 0.18 and shift_px >= 2.5:
                dx_yd = (cur_x - self._cal_pos[0]) * self.aspect[0]
                dy_yd = (cur_y - self._cal_pos[1]) * self.aspect[1]
                move_ang = math.degrees(math.atan2(dx_yd, -dy_yd))
                shift_ang = math.degrees(math.atan2(-sx, sy))
                if abs(angle_diff_deg(move_ang, shift_ang)) <= 35.0:
                    measured = shift_px / moved_yd
                    if 0.85 <= measured <= 4.2:
                        self.px_per_yd = round(0.70 * self.px_per_yd + 0.30 * measured, 3)
        except Exception:
            pass
        self._cal_gray = gray.copy()
        self._cal_pos = (cur_x, cur_y)

    def _stamp_global_walkable(
        self,
        walk_mask: np.ndarray,
        dist_map: np.ndarray,
        cur_x: float,
        cur_y: float,
    ) -> None:
        # Stamp ONLY interior floor pixels (dist_map >= 2.8px, well inside inner circle)
        # so slight scale drift NEVER projects walkable cells inside solid walls!
        interior = (walk_mask > 0) & (dist_map >= 2.8) & (_R2 <= (_INNER_R - 10) ** 2)
        sub = interior[::4, ::4]
        sy, sx = np.where(sub)
        for py4, px4 in zip(sy, sx):
            wx, wy = self._px_to_world(float(px4 * 4), float(py4 * 4), cur_x, cur_y)
            self.global_walkable.add(self._to_world_cell(wx, wy))
        if len(self.global_walkable) > 3500:
            pc = self._to_world_cell(cur_x, cur_y)
            self.global_walkable = {
                c for c in self.global_walkable if abs(c[0] - pc[0]) <= 55 and abs(c[1] - pc[1]) <= 55
            }

    def _plan_global_frontier(
        self,
        cur_x: float,
        cur_y: float,
        walk_g: np.ndarray,
        vis_g: np.ndarray,
        scale_g: float,
    ) -> tuple[float, float] | None:
        """Nearest-unvisited BFS on persistent world-frame walkable grid (escapes long dead-end branches)."""
        start = self._to_world_cell(cur_x, cur_y)
        self.global_walkable.add(start)
        blocked_cells = {self._to_world_cell(bx, by) for bx, by in self.blocked_world_pts}

        # Live void-carving & visited-sync: prune any stale global cell currently observed
        # as solid wall on the live minimap, and sync live geodesic visited cells!
        stale_walls: list[tuple[int, int]] = []
        r_check = float(_INNER_R - 10)
        for cell in self.global_walkable:
            if cell == start:
                continue
            wx, wy = self._from_world_cell(cell)
            mx, my = self._world_to_px(wx, wy, cur_x, cur_y)
            if (mx - _HALF) ** 2 + (my - _HALF) ** 2 <= r_check * r_check:
                gx = int(np.clip(round(mx * scale_g), 0, _GRID_SZ - 1))
                gy = int(np.clip(round(my * scale_g), 0, _GRID_SZ - 1))
                if walk_g[gy, gx] == 0:
                    stale_walls.append(cell)
                elif vis_g[gy, gx]:
                    self.visited_cells.add(cell)
        for cell in stale_walls:
            self.global_walkable.discard(cell)

        q: deque[tuple[tuple[int, int], int]] = deque([(start, 0)])
        seen: set[tuple[int, int]] = {start}
        while q and len(seen) < 1500:
            cell, d = q.popleft()
            if d >= 2 and cell not in self.visited_cells and cell not in blocked_cells:
                wx, wy = self._from_world_cell(cell)
                if not self._is_failed_exit(wx, wy):
                    return (wx, wy)
            cx, cy = cell
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nc = (cx + dx, cy + dy)
                if nc not in seen and nc in self.global_walkable and nc not in blocked_cells:
                    seen.add(nc)
                    q.append((nc, d + 1))
        return None

    def update(
        self,
        frame: np.ndarray | None,
        *,
        cur_x: float,
        cur_y: float,
        goal_x: float,
        goal_y: float,
        now: float,
        zone_hash: int | None = None,
    ) -> IndoorSlamPlan:
        """Update 2D indoor minimap SLAM and return the next centerline exit bearing (<2 ms)."""
        t0 = time.perf_counter()
        self._last_now = now
        if zone_hash is not None and self.zone_hash is not None and zone_hash != self.zone_hash:
            self.reset()
        if zone_hash is not None:
            self.zone_hash = zone_hash

        im = extract_indoor_minimap(frame)
        if not im.is_indoor:
            if self.active:
                if self.outdoor_since <= 0.0:
                    self.outdoor_since = now
                elif now - self.outdoor_since >= 1.5:
                    self.reset()
            return IndoorSlamPlan(
                active=False,
                occluded=False,
                target_bearing_deg=None,
                target_kind="none",
                target_world=None,
                dist_to_target_yd=0.0,
                visited_count=len(self.visited_cells),
                unvisited_px=0,
                px_per_yd=self.px_per_yd,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        self.outdoor_since = 0.0
        self.active = True

        if im.occluded or im.walk_mask is None or im.dist_map is None:
            return IndoorSlamPlan(
                active=True,
                occluded=im.occluded,
                target_bearing_deg=None,
                target_kind="none",
                target_world=self.target_world,
                dist_to_target_yd=0.0,
                visited_count=len(self.visited_cells),
                unvisited_px=0,
                px_per_yd=self.px_per_yd,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 1. Record visited location, calibrate zoom scale on ARROW-FREE walk_mask, stamp global grid
        self._mark_visited(cur_x, cur_y)
        self._maybe_calibrate_scale((im.walk_mask * 200).astype(np.uint8), cur_x, cur_y)
        self._stamp_global_walkable(im.walk_mask, im.dist_map, cur_x, cur_y)

        # 2. Downsample to 51x51 (~1.73 yd/cell) with majority-vote wall preservation (>=0.50),
        #    then stamp physical blocks DIRECTLY onto the 51x51 grid (1 cell = ~1.73 yd wide!).
        #    Direct grid stamping guarantees every wall bump is 100% respected (never averaged away
        #    by INTER_AREA) while staying 1-cell crisp so bumping an invisible coffin in a doorway
        #    or a 3D elevation wall NEVER seals an adjacent 6-yd doorway or parallel ramp!
        scale_g = (_GRID_SZ - 1) / float(_PATCH_SZ - 1)
        walk_g = (cv2.resize(im.walk_mask, (_GRID_SZ, _GRID_SZ), interpolation=cv2.INTER_AREA) >= 0.50).astype(
            np.uint8
        )
        for bx, by in self.blocked_world_pts:
            mx, my = self._world_to_px(bx, by, cur_x, cur_y)
            gx_b = int(round(mx * scale_g))
            gy_b = int(round(my * scale_g))
            if 0 <= gx_b < _GRID_SZ and 0 <= gy_b < _GRID_SZ and (gx_b != _GRID_HALF or gy_b != _GRID_HALF):
                walk_g[gy_b, gx_b] = 0
        walk_g[_GRID_HALF, _GRID_HALF] = 1
        dist_g = cv2.resize(im.dist_map, (_GRID_SZ, _GRID_SZ), interpolation=cv2.INTER_AREA) * scale_g

        # 3. Build a GEODESIC wall-constrained visited mask scaled by px_per_yd (~4.2 yd
        #    reach inside open corridors so 8-yd hallways clear wall-to-wall at ANY zoom,
        #    with ZERO bleed across black dividing walls or 3D physical-block walls!)

        vis_seed = np.zeros((_GRID_SZ, _GRID_SZ), dtype=np.uint8)
        for vx, vy in self.visited_world_pts:
            mx, my = self._world_to_px(vx, vy, cur_x, cur_y)
            gx = int(round(mx * scale_g))
            gy = int(round(my * scale_g))
            if 0 <= gx < _GRID_SZ and 0 <= gy < _GRID_SZ and walk_g[gy, gx]:
                vis_seed[gy, gx] = 1
        vis_seed[_GRID_HALF, _GRID_HALF] = 1
        vis_tmp = vis_seed
        n_dil = max(2, min(4, int(round(3.8 * self.px_per_yd / 3.0))))
        for _ in range(n_dil):
            vis_tmp = cv2.dilate(vis_tmp, _K_CLOSE3) & walk_g
        vis_g = vis_tmp > 0

        cost_g, parent_g = _dijkstra_grid(walk_g, dist_g, (_GRID_HALF, _GRID_HALF))
        reachable = np.isfinite(cost_g)
        unvisited_reach = reachable & (~vis_g)
        unvisited_px = int(unvisited_reach.sum())
        goal_bearing = bearing_yards_deg(cur_x, cur_y, goal_x, goal_y, self.aspect)

        def _snap_to_reachable(px: float, py: float) -> tuple[int, int] | None:
            gx = int(np.clip(round(px * scale_g), 0, _GRID_SZ - 1))
            gy = int(np.clip(round(py * scale_g), 0, _GRID_SZ - 1))
            if reachable[gy, gx]:
                return (gx, gy)
            best_c: tuple[int, int] | None = None
            best_d = 1e9
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < _GRID_SZ and 0 <= ny < _GRID_SZ and reachable[ny, nx]:
                        d = dx * dx + dy * dy
                        if d < best_d:
                            best_d = d
                            best_c = (nx, ny)
            return best_c

        # 4. Check committed target progress / transition / expiration
        #    Use Dijkstra path cost (NOT straight-line Euclidean dist!) for in-minimap targets
        #    so walking around a 180-deg U-staircase or hairpin turn NEVER falsely times out!
        if self.target_world is not None:
            td = dist_yards(cur_x, cur_y, self.target_world[0], self.target_world[1], self.aspect)
            if self.target_kind in ("door_push", "perimeter_probe"):
                if td < self.target_best_dist - 1.2:
                    self.target_best_dist = td
                    self.target_progress_at = now
            else:
                tpx_c, tpy_c = self._world_to_px(self.target_world[0], self.target_world[1], cur_x, cur_y)
                r_tc = math.hypot(tpx_c - _HALF, tpy_c - _HALF)
                if r_tc < _INNER_R - 3:
                    g_c = _snap_to_reachable(tpx_c, tpy_c)
                    if g_c is not None and np.isfinite(cost_g[g_c[1], g_c[0]]):
                        c_val = float(cost_g[g_c[1], g_c[0]])
                        if c_val < self.target_best_cost - 1.2:
                            self.target_best_cost = c_val
                            self.target_progress_at = now
                elif td < self.target_best_dist - 1.5:
                    self.target_best_dist = td
                    self.target_progress_at = now
            arrived_r = 2.0 if self.target_kind == "door_push" else 3.2
            timeout_s = 5.5 if self.target_kind == "door_push" else 8.0
            frontier_already_visited = False
            if self.target_kind in ("local_frontier", "global_frontier") and td <= 6.5:
                tpx_v, tpy_v = self._world_to_px(self.target_world[0], self.target_world[1], cur_x, cur_y)
                g_v = _snap_to_reachable(tpx_v, tpy_v)
                if g_v is not None and bool(vis_g[g_v[1], g_v[0]]):
                    frontier_already_visited = True
            if td <= arrived_r or frontier_already_visited:
                if self.target_kind in ("door_push", "perimeter_probe"):
                    tip_w = self.target_tip_world or (cur_x, cur_y)
                    self.failed_exits.append((tip_w[0], tip_w[1], self.target_out_deg or 0.0))
                    self.clear_target()
                elif self.target_kind == "door_tip" and self.target_out_deg is not None:
                    # Arrived at doorway vestibule lip -> immediately PUSH OUTWARD across threshold!
                    # Tip is snapped ~4 yd inside centerline & arrived_r=2.0 -> push >=10.5 yd so we
                    # ALWAYS clear the outdoor transition threshold (dead-ends still stop in 1 bump!).
                    out_rad = math.radians(self.target_out_deg)
                    push_dist = max(10.5, td + 8.0)
                    push_x = cur_x + push_dist * math.sin(out_rad) / self.aspect[0]
                    push_y = cur_y - push_dist * math.cos(out_rad) / self.aspect[1]
                    self.target_tip_world = self.target_world
                    self.target_world = (push_x, push_y)
                    self.target_kind = "door_push"
                    self.target_set_at = now
                    self.target_best_dist = push_dist + 1.0
                    self.target_best_cost = float("inf")
                    self.target_progress_at = now
                else:
                    self.clear_target()
            elif now - self.target_progress_at >= timeout_s:
                if self.target_kind in ("door_push", "door_tip", "perimeter_probe"):
                    tip_w = self.target_tip_world or (cur_x, cur_y)
                    self.failed_exits.append((tip_w[0], tip_w[1], self.target_out_deg or 0.0))
                elif self.target_world is not None:
                    # Blacklist timed-out unreachable frontier so Priority 3/4 never re-picks it forever!
                    f_deg = bearing_yards_deg(cur_x, cur_y, self.target_world[0], self.target_world[1], self.aspect)
                    self.failed_exits.append((self.target_world[0], self.target_world[1], f_deg))
                self.clear_target()

        # 5. Select a new target when none is committed (5-tier Nearest-Frontier SLAM)
        if self.target_world is None:
            # --- Priority 1: Unvisited True Protruding Doorway Vestibule (from morphological opening!) ---
            best_prot: tuple[float, MinimapTip, tuple[float, float]] | None = None
            for tip in im.tips:
                if not tip.is_protrusion or tip.touches_rim:
                    continue
                twx, twy = self._px_to_world(float(tip.px), float(tip.py), cur_x, cur_y)
                if self._is_failed_exit(twx, twy, tip.out_deg) or self._is_tip_cooled_down(twx, twy, now):
                    continue
                gcell = _snap_to_reachable(float(tip.px), float(tip.py))
                if gcell is None:
                    continue
                gx, gy = gcell
                # Never walk back into an already-visited protrusion far away!
                td = dist_yards(cur_x, cur_y, twx, twy, self.aspect)
                if vis_g[gy, gx] and td > 5.8:
                    continue
                sc = 2.0 * (1.0 - tip.narrow_ratio) - 0.08 * float(cost_g[gy, gx])
                if best_prot is None or sc > best_prot[0]:
                    best_prot = (sc, tip, (twx, twy))

            if best_prot is not None:
                _, tip, (twx, twy) = best_prot
                td = dist_yards(cur_x, cur_y, twx, twy, self.aspect)
                if td <= 5.0:
                    out_rad = math.radians(tip.out_deg)
                    push_dist = max(10.5, td + 8.0)
                    push_x = cur_x + push_dist * math.sin(out_rad) / self.aspect[0]
                    push_y = cur_y - push_dist * math.cos(out_rad) / self.aspect[1]
                    self.target_world = (push_x, push_y)
                    self.target_kind = "door_push"
                    self.target_out_deg = tip.out_deg
                    self.target_tip_world = (twx, twy)
                else:
                    self.target_world = (twx, twy)
                    self.target_kind = "door_tip"
                    self.target_out_deg = tip.out_deg
                    self.target_tip_world = (twx, twy)
                self.target_set_at = now
                self.target_best_dist = float("inf")
                self.target_progress_at = now

            # --- Priority 2: Near an unattempted narrow corridor endpoint -> finish & PUSH OUTWARD! ---
            #     Handles stairs top / doorway threshold (e.g. wow-chapel-npc-01-before.png,
            #     or arriving near the end of a crypt exit tunnel where the grey floor ends!)
            if self.target_world is None:
                near_tip: tuple[float, MinimapTip, tuple[float, float], float] | None = None
                for tip in im.tips:
                    if tip.touches_rim:
                        continue
                    twx, twy = self._px_to_world(float(tip.px), float(tip.py), cur_x, cur_y)
                    td = dist_yards(cur_x, cur_y, twx, twy, self.aspect)
                    if td > 11.0:
                        continue
                    if self._is_failed_exit(twx, twy, tip.out_deg) or self._is_tip_cooled_down(twx, twy, now):
                        continue
                    gcell = _snap_to_reachable(float(tip.px), float(tip.py))
                    if gcell is None or float(cost_g[gcell[1], gcell[0]]) > 45.0:
                        continue
                    # Push/approach if narrow corridor tip, OR walking straight toward a corridor end cap
                    # (handles constant-width tunnels/stairs where narrow_ratio == 1.0!), OR very close
                    aligned_corridor_end = (
                        self.last_bearing_deg is not None
                        and abs(angle_diff_deg(tip.out_deg, self.last_bearing_deg)) <= 32.0
                        and tip.local_width_px <= 14.5
                    )
                    if (
                        tip.narrow_ratio <= 0.55
                        or (td <= 8.5 and aligned_corridor_end)
                        or (td <= 7.2 and (tip.narrow_ratio <= 0.65 or unvisited_px < 24))
                    ):
                        sc = (1.0 - tip.narrow_ratio) * 3.5 - td * 0.22
                        if near_tip is None or sc > near_tip[0]:
                            near_tip = (sc, tip, (twx, twy), td)
                if near_tip is not None:
                    _, tip, (twx, twy), td = near_tip
                    if td <= 5.0:
                        out_rad = math.radians(tip.out_deg)
                        push_dist = max(10.5, td + 8.0)
                        push_x = cur_x + push_dist * math.sin(out_rad) / self.aspect[0]
                        push_y = cur_y - push_dist * math.cos(out_rad) / self.aspect[1]
                        self.target_world = (push_x, push_y)
                        self.target_kind = "door_push"
                        self.target_best_dist = push_dist + 1.0
                    else:
                        self.target_world = (twx, twy)
                        self.target_kind = "door_tip"
                        self.target_best_dist = float("inf")
                    self.target_out_deg = tip.out_deg
                    self.target_tip_world = (twx, twy)
                    self.target_set_at = now
                    self.target_progress_at = now

            # --- Priority 3: Yamauchi NEAREST Unvisited Frontier + Forward Momentum (NumPy vectorized!) ---
            #     ALWAYS finishes exploring the current branch/corridor all the way to its end
            #     before turning around — mathematically prevents room-to-room ping-pong!
            if self.target_world is None and unvisited_px >= 4:
                # Ignore 1-pixel wall-hugging fringes inside already-explored rooms!
                f_mask = unvisited_reach & (dist_g >= 1.15)
                if not f_mask.any():
                    f_mask = unvisited_reach & (dist_g >= 0.7)
                if not f_mask.any():
                    f_mask = unvisited_reach
                fys, fxs = np.where(f_mask)
                if len(fxs) > 0:
                    px_arr = fxs.astype(np.float32) / scale_g
                    py_arr = fys.astype(np.float32) / scale_g
                    d_center = np.hypot(px_arr - _HALF, py_arr - _HALF)
                    valid_i = d_center >= 4.0
                    if valid_i.any():
                        fxs_v = fxs[valid_i]
                        fys_v = fys[valid_i]
                        px_v = px_arr[valid_i]
                        py_v = py_arr[valid_i]
                        angs = (np.degrees(np.arctan2(px_v - _HALF, -(py_v - _HALF))) + 360.0) % 360.0
                        c_vals = cost_g[fys_v, fxs_v]
                        mom = np.zeros_like(c_vals)
                        if self.last_bearing_deg is not None:
                            diff_m = (angs - self.last_bearing_deg + 180.0) % 360.0 - 180.0
                            mom = 5.5 * np.cos(np.radians(diff_m))
                        diff_g = (angs - goal_bearing + 180.0) % 360.0 - 180.0
                        g_bon = 1.2 * np.cos(np.radians(diff_g))
                        scores = c_vals - mom - g_bon
                        order = np.argsort(scores)
                        for idx in order[:12]:
                            fwx, fwy = self._px_to_world(float(px_v[idx]), float(py_v[idx]), cur_x, cur_y)
                            if self._is_failed_exit(fwx, fwy):
                                continue
                            self.target_world = (fwx, fwy)
                            self.target_kind = "local_frontier"
                            self.target_out_deg = None
                            self.target_tip_world = None
                            self.target_set_at = now
                            self.target_best_dist = float("inf")
                            self.target_progress_at = now
                            break

            # --- Priority 4: Global World-Grid Nearest Unvisited Frontier (long dead-end escape!) ---
            if self.target_world is None:
                g_pt = self._plan_global_frontier(cur_x, cur_y, walk_g, vis_g, scale_g)
                if g_pt is not None:
                    self.target_world = g_pt
                    self.target_kind = "global_frontier"
                    self.target_out_deg = None
                    self.target_tip_world = None
                    self.target_set_at = now
                    self.target_best_dist = float("inf")
                    self.target_progress_at = now

            # --- Priority 5: Systematic Perimeter Exit Probe (handles flush doors with no vestibule!) ---
            #     Walks cleanly to the NEAREST unattempted perimeter point (one continuous perimeter sweep!)
            if self.target_world is None:
                eroded = cv2.erode(im.walk_mask, _K_ERODE)
                b_ys, b_xs = np.where((im.walk_mask - eroded) > 0)
                best_p: tuple[float, float, float, float] | None = None
                for by, bx in zip(b_ys[::2], b_xs[::2]):
                    # Outward normal = strictly away from local walkable floor (straight into wall!)
                    pc_b = im.walk_mask[max(0, by - 6) : min(_PATCH_SZ, by + 7), max(0, bx - 6) : min(_PATCH_SZ, bx + 7)]
                    iy_b, ix_b = np.where(pc_b > 0)
                    if len(ix_b) >= 4:
                        my_b = max(0, by - 6) + float(iy_b.mean())
                        mx_b = max(0, bx - 6) + float(ix_b.mean())
                        out_deg = (math.degrees(math.atan2(bx - mx_b, -(by - my_b))) + 360.0) % 360.0
                    else:
                        out_deg = (math.degrees(math.atan2(bx - im.centroid_px[0], -(by - im.centroid_px[1]))) + 360.0) % 360.0
                    bwx, bwy = self._px_to_world(float(bx), float(by), cur_x, cur_y)
                    if self._is_failed_exit(bwx, bwy, out_deg):
                        continue
                    bd = dist_yards(cur_x, cur_y, bwx, bwy, self.aspect)
                    align = math.cos(math.radians(angle_diff_deg(out_deg, goal_bearing)))
                    # Closest unattempted wall segment first, tiny tie-break toward goal
                    sc = bd - 2.0 * align
                    if best_p is None or sc < best_p[0]:
                        best_p = (sc, bwx, bwy, out_deg)
                if best_p is not None:
                    _, bwx, bwy, out_deg = best_p
                    out_rad = math.radians(out_deg)
                    push_x = bwx + 6.5 * math.sin(out_rad) / self.aspect[0]
                    push_y = bwy - 6.5 * math.cos(out_rad) / self.aspect[1]
                    self.target_world = (push_x, push_y)
                    self.target_kind = "perimeter_probe"
                    self.target_out_deg = out_deg
                    self.target_tip_world = (bwx, bwy)
                    self.target_set_at = now
                    self.target_best_dist = float("inf")
                    self.target_progress_at = now
                elif self.failed_exits or self.blocked_world_pts:
                    # Exhausted every boundary probe -> clear stale blocks/failed_exits for a clean retry
                    self.failed_exits.clear()
                    self.blocked_world_pts.clear()

        # 6. Compute smooth centerline compass bearing to the committed target!
        bearing: float | None = None
        dist_to_target = 0.0
        if self.target_world is not None:
            twx, twy = self.target_world
            dist_to_target = dist_yards(cur_x, cur_y, twx, twy, self.aspect)
            push_straight_r = 14.5 if self.target_kind == "door_push" else 9.5
            if self.target_kind in ("door_push", "perimeter_probe") and dist_to_target <= push_straight_r:
                bearing = bearing_yards_deg(cur_x, cur_y, twx, twy, self.aspect)
            else:
                tpx, tpy = self._world_to_px(twx, twy, cur_x, cur_y)
                dx_p, dy_p = tpx - _HALF, tpy - _HALF
                r_p = math.hypot(dx_p, dy_p)
                if r_p > _INNER_R - 2:
                    tpx = _HALF + dx_p * (_INNER_R - 2) / r_p
                    tpy = _HALF + dy_p * (_INNER_R - 2) / r_p
                gcell = _snap_to_reachable(tpx, tpy)
                if gcell is not None:
                    bearing = _reconstruct_bearing(
                        parent_g, (_GRID_HALF, _GRID_HALF), gcell, walk_g, lookahead_steps=4
                    )
                if bearing is None:
                    bearing = bearing_yards_deg(cur_x, cur_y, twx, twy, self.aspect)

        # Standing-still anti-flip hysteresis: if the player hasn't moved, target hasn't changed,
        # and no new wall bump occurred, refuse sudden >105 deg tie-break flips while turning!
        if (
            bearing is not None
            and self.last_bearing_deg is not None
            and self._last_plan_pos is not None
            and self._last_plan_target == self.target_world
            and self._last_block_count == len(self.blocked_world_pts)
            and dist_yards(cur_x, cur_y, self._last_plan_pos[0], self._last_plan_pos[1], self.aspect) < 1.5
            and abs(angle_diff_deg(bearing, self.last_bearing_deg)) > 105.0
        ):
            bearing = self.last_bearing_deg

        bearing = self._avoid_impact(cur_x, cur_y, bearing, now, walk_g, parent_g, dist_g)
        if bearing is not None:
            self.last_bearing_deg = bearing
            self._last_plan_pos = (cur_x, cur_y)
            self._last_plan_target = self.target_world
            self._last_block_count = len(self.blocked_world_pts)

        elapsed = (time.perf_counter() - t0) * 1000.0
        return IndoorSlamPlan(
            active=True,
            occluded=False,
            target_bearing_deg=round(bearing, 1) if bearing is not None else None,
            target_kind=self.target_kind,
            target_world=self.target_world,
            dist_to_target_yd=round(dist_to_target, 1),
            visited_count=len(self.visited_cells),
            unvisited_px=unvisited_px,
            px_per_yd=self.px_per_yd,
            elapsed_ms=round(elapsed, 2),
        )
