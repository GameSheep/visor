"""Real-time pure-OpenCV forward obstacle & corridor scanner (Vector Field Histogram).

Zero game memory reads, zero neural networks, ~2-3 ms/frame on full 1280x960 / 1920x1080
capture frames (designed for J1900 CPU + USB capture card + RP2040 HID).

How it detects walls, iron fences, gateposts, tree trunks, carriages, buildings, and cliffs
BEFORE the character collides with them:
1. Downscales ONLY the forward playfield band (`y in [0.22h, 0.73h]`) to 160x62 via fast
   stride pre-decimation + area resize.
2. Self-calibrates the walkable ground model per frame from dual reference patches beside
   the player's feet (strictly clear of HUD, Quest Tracker, KTM, bags, and avatar), making
   it biome-independent across grass, cobblestone, dirt, sand, and snow.
3. Combines 4 complementary physical cues into a pixel barrier map:
   - Pitch-dark occluders (tree trunks, close iron posts, camera-in-obstacle).
   - Perspective texture anisotropy (`|Gx| > |Gy|` vertical structural edges differing from
     ground color: flat walkable ground foreshortens horizontally `|Gy| > |Gx|`, whereas
     fences, walls, pillars, and tree trunks produce strong vertical structure).
   - Dark structural bars (black-hat morphology + dark horizontal iron fence rails/beams).
   - Non-floor architectural walls/cliffs (ignoring smooth grass<->cobblestone transitions).
4. Applies a 5x4 spatial coherence filter (rejecting tiny pebbles/wildflowers/speckles) and
   runs a vectorized bottom-up raycast across 9 angular sectors (`-44 deg .. +44 deg`).
5. Runs Vector Field Histogram (VFH) gap selection with waypoint-bearing preference and
   side-commitment hysteresis so the bot glides cleanly around obstacles without oscillating.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

# Normalized scan canvas geometry
_W = 160
_H = 120
_Y_OFF = 26  # 0.217h (below top unit frames & VisorField)
_Y_END = 88  # 0.733h (above action bar & tutorial icons)
_BH = _Y_END - _Y_OFF  # 62 rows

# 9 angular sectors spanning x in [14..144] (~88 deg forward field of view)
SECTOR_ANGLES_DEG: tuple[float, ...] = (
    -44.0,
    -33.0,
    -22.0,
    -11.0,
    0.0,
    11.0,
    22.0,
    33.0,
    44.0,
)
_SECTOR_EDGES = np.linspace(14, 144, 10, dtype=int)

# Pre-allocated morphological kernels & HUD/avatar exclusion masks
_K_BH_V = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
_K_BH_H = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))

# Pixel-barrier HUD mask (keeps right playfield rows 51..68 active for low fences/pillars;
# only excludes minimap, bottom-right KTM/bags, and the player avatar).
_UI_MASK = np.zeros((_BH, _W), dtype=bool)
_UI_MASK[: max(0, 35 - _Y_OFF), 124:] = True  # lower edge of top-right minimap
_UI_MASK[68 - _Y_OFF :, 102:] = True          # bottom-right KTM + open bags
_UI_MASK[56 - _Y_OFF : 64 - _Y_OFF, 75:85] = True  # player avatar head
_UI_MASK[63 - _Y_OFF :, 70:90] = True         # player avatar shoulders, shield, torso & legs

# Full upper+mid gradient/slope UI mask (rows 0..88 of 120 = 0..0.733h):
# Also excludes VisorField lamp bar and mid-right Quest Tracker (任务追踪) horizontal text lines
# so HUD text never biases steep-slope texture anisotropy (gx/gy) on sectors 0..2 and 7..8.
_FULL_UI_MASK = np.zeros((_Y_END, _W), dtype=bool)
_FULL_UI_MASK[:23, :56] = True       # VisorField lamp bar + top-left unit frames
_FULL_UI_MASK[:35, 124:] = True      # top-right minimap bezel & frame
_FULL_UI_MASK[51:69, 110:] = True    # mid-right Quest Tracker (任务追踪)
_FULL_UI_MASK[68:, 102:] = True      # bottom-right KTM / bags
_FULL_UI_MASK[56:64, 75:85] = True   # player avatar head
_FULL_UI_MASK[63:, 70:90] = True     # player avatar torso & legs

# Precomputed per-sector float32 validity masks for zero-copy vectorized sums (~4.5 ms/frame).
_SEC_META: list[tuple] = []
for _si in range(9):
    _x0, _x1 = int(_SECTOR_EDGES[_si]), int(_SECTOR_EDGES[_si + 1])
    _sy0, _sy1 = (6, 36) if _si == 4 else (10, 48)
    _bv = (~_UI_MASK[_sy0:_sy1, _x0:_x1]).astype(np.float32)
    _mv = (~_FULL_UI_MASK[_sy0 + _Y_OFF : _sy1 + _Y_OFF, _x0:_x1]).astype(np.float32)
    if _si in (0, 1, 2):
        _ty0, _ty1, _uy0, _uy1 = 23, 37, 23, 45
    elif _si == 8:
        _ty0, _ty1, _uy0, _uy1 = 35, 48, 35, 51
    else:
        _ty0, _ty1, _uy0, _uy1 = 2, 24, 16, 42
    _tv = (~_FULL_UI_MASK[_ty0:_ty1, _x0:_x1]).astype(np.float32)
    _uv = (~_FULL_UI_MASK[_uy0:_uy1, _x0:_x1]).astype(np.float32)
    _sv = (~_FULL_UI_MASK[2:42, _x0:_x1]).astype(np.float32)
    _cv = (~_FULL_UI_MASK[14:62, _x0:_x1]).astype(np.float32)
    _SEC_META.append((
        _x0, _x1, _sy0, _sy1, _bv, float(_bv.sum()), _mv, float(_mv.sum()),
        _ty0, _ty1, _tv, float(_tv.sum()),
        _uy0, _uy1, _uv, float(_uv.sum()),
        _sv, float(_sv.sum()),
        _cv, float(_cv.sum()),
    ))

CUE_LABELS_ZH: dict[str, str] = {
    "OPEN": "畅通",
    "CLIFF": "陡坡山壁",
    "WALL": "建筑墙体",
    "DARK": "树干暗障",
    "BAR": "围栏杂障",
    "PINCH": "窄缝夹角",
}


@dataclass(frozen=True)
class VisualCorridorScan:
    """Per-frame real-time OpenCV forward obstacle & VFH steering result."""

    valid: bool
    sector_risks: tuple[float, ...]
    center_risk: float
    left_risk: float
    right_risk: float
    center_blocked: bool
    dead_end: bool
    best_sector: int
    best_steer_deg: float
    best_sector_risk: float
    elapsed_ms: float
    slope_continuity: float = 0.0
    sector_cues: tuple[str, ...] = ("OPEN",) * 9
    blocked_cue: str = "OPEN"
    sky_visible: bool = False
    corridor_width: int = 9
    need_backstep: bool = False
    sector_features: tuple[tuple[float, ...], ...] | None = None
    # Obstacle extent & clearance sizing (from 9-sector VFH span + proximity):
    obstacle_blocked_sectors: int = 0
    obstacle_width_frac: float = 0.0
    obstacle_size_class: str = "none"  # "none" | "small" | "medium" | "large" | "huge"
    recommended_turn_deg: float = 0.0
    recommended_walk_steps: int = 0
    recommended_walk_s: float = 0.0
    recommended_walk_yd: float = 0.0

    @property
    def clear_ahead(self) -> bool:
        return not self.center_blocked


_CLEAR_FALLBACK = VisualCorridorScan(
    valid=False,
    sector_risks=(0.0,) * 9,
    center_risk=0.0,
    left_risk=0.0,
    right_risk=0.0,
    center_blocked=False,
    dead_end=False,
    best_sector=4,
    best_steer_deg=0.0,
    best_sector_risk=0.0,
    elapsed_ms=0.0,
)


def _select_vfh_steer(
    risks: tuple[float, ...],
    *,
    center_blocked: bool,
    dead_end: bool,
    desired_rel_deg: float,
    prefer_side: int,
) -> tuple[int, float]:
    """Select an open steering sector via smoothed Vector Field Histogram + hysteresis."""
    if not center_blocked:
        return 4, 0.0

    # Neighbor-smoothed risk favors wide open corridors/gates over narrow 1-sector slits.
    eff: list[float] = []
    for i in range(9):
        left_nb = risks[max(0, i - 1)]
        right_nb = risks[min(8, i + 1)]
        eff.append(0.65 * risks[i] + 0.35 * 0.5 * (left_nb + right_nb))

    raw_goal = float(desired_rel_deg)
    clamped_goal = max(-55.0, min(55.0, raw_goal))

    if dead_end:
        # Full-width solid barrier (fence/building/cliff): commit decisively to one parallel side.
        # First honor a wide-open far edge sector (e.g., chapel entrance at far right in lh_007).
        if prefer_side == 0:
            if risks[8] <= 0.25 and risks[0] >= 0.45:
                return 8, 68.0
            if risks[0] <= 0.25 and risks[8] >= 0.45:
                return 0, -68.0
        left_avg = float((0.5 * risks[0] + sum(risks[1:4])) / 3.5)
        right_avg = float((sum(risks[5:8]) + 0.5 * risks[8]) / 3.5)
        if prefer_side != 0:
            other_avg = right_avg if prefer_side < 0 else left_avg
            same_avg = left_avg if prefer_side < 0 else right_avg
            # Keep committed side unless the opposite side is clearly much more open.
            side = prefer_side if same_avg <= other_avg + 0.14 else -prefer_side
        else:
            # Blend visual openness with desired goal bearing; when facing away from the goal
            # (|raw_goal| >= 70 deg) against a symmetric cliff wall, turn strongly back toward the goal!
            goal_bias = 0.14 if abs(raw_goal) >= 70.0 else (0.08 if abs(raw_goal) >= 18.0 else 0.0)
            left_score = left_avg + (goal_bias if raw_goal > 18.0 else 0.0)
            right_score = right_avg + (goal_bias if raw_goal < -18.0 else 0.0)
            side = -1 if left_score <= right_score else 1
        best_i = 1 if side < 0 else 7
        return best_i, side * 82.0

    best_i = 4
    best_cost = float("inf")
    for i in (0, 1, 2, 3, 5, 6, 7, 8):
        ang = SECTOR_ANGLES_DEG[i]
        goal_pen = abs(ang - clamped_goal) / 180.0 * 0.30
        hyst_bonus = -0.10 if (prefer_side != 0 and ang * prefer_side > 0.0) else 0.0
        # Slight penalty for extreme outer sectors unless inner sectors are blocked
        edge_pen = 0.05 if i in (0, 8) else 0.0
        cost = eff[i] + goal_pen + hyst_bonus + edge_pen
        if cost < best_cost:
            best_cost = cost
            best_i = i

    steer = SECTOR_ANGLES_DEG[best_i]
    # Add decisive clearance push when an immediately adjacent center-side sector is a solid barrier
    # so the bot never barely grazes tree trunks or cliff corners (VFH+ obstacle enlargement).
    if best_i in (2, 3) and risks[best_i + 1] >= 0.72:
        steer -= 14.0 if risks[best_i + 1] >= 0.82 else 8.0
    elif best_i in (5, 6) and risks[best_i - 1] >= 0.72:
        steer += 14.0 if risks[best_i - 1] >= 0.82 else 8.0
    return best_i, max(-56.0, min(56.0, steer))


def analyze_obstacle_extent(
    risks: tuple[float, ...],
    *,
    center_risk: float,
    left_risk: float,
    right_risk: float,
    center_blocked: bool,
    dead_end: bool,
    best_steer_deg: float,
    prefer_side: int = 0,
) -> tuple[int, float, str, float, int, float, float]:
    """Measure how wide/big the forward obstacle is from the 9-sector risk profile and compute
    proportionate avoidance steering (exact turn angle, clearance steps, walk duration & yards).

    Returns ``(blocked_sectors, width_frac, size_class, turn_deg, walk_steps, walk_s, walk_yd)``.
    """
    if not center_blocked or len(risks) != 9:
        return 0, 0.0, "none", 0.0, 0, 0.0, 0.0

    # Contiguous blocked sector span straddling center sector 4 (risk >= 0.58)
    lo = 4
    while lo > 0 and risks[lo - 1] >= 0.58:
        lo -= 1
    hi = 4
    while hi < 8 and risks[hi + 1] >= 0.58:
        hi += 1
    span = hi - lo + 1
    total_blocked = sum(1 for r in risks if r >= 0.58)
    eff_span = max(span, min(9, total_blocked))
    width_frac = round(min(1.0, eff_span / 9.0), 3)

    # Determine the clearer open side (-1 left, +1 right) — NEVER pick the solidly blocked wall side!
    if left_risk + 0.08 < right_risk:
        open_side = -1
    elif right_risk + 0.08 < left_risk:
        open_side = 1
    elif abs(best_steer_deg) >= 8.0:
        open_side = 1 if best_steer_deg > 0.0 else -1
    elif prefer_side in (-1, 1):
        open_side = prefer_side
    else:
        open_side = -1 if left_risk <= right_risk else 1

    # Distance to the first truly open sector (< 0.52) on the open side
    edge_deg: float | None = None
    if open_side < 0:
        for i in range(3, -1, -1):
            if risks[i] < 0.52:
                edge_deg = abs(SECTOR_ANGLES_DEG[i])
                break
    else:
        for i in range(5, 9):
            if risks[i] < 0.52:
                edge_deg = abs(SECTOR_ANGLES_DEG[i])
                break

    prox = max(0.0, min(1.0, (center_risk - 0.55) / 0.40))

    if dead_end or eff_span >= 9:
        size_class = "huge"
        turn_mag = 108.0 + 24.0 * prox
        walk_s = round(3.2 + 1.2 * prox, 2)
        walk_steps = int(round(walk_s / 0.36))
    elif eff_span >= 6:
        size_class = "large"
        base_edge = edge_deg if edge_deg is not None else 44.0
        turn_mag = max(62.0, min(96.0, base_edge + 26.0 + 14.0 * prox))
        walk_s = round(3.4 + 1.4 * prox, 2)
        walk_steps = int(round(walk_s / 0.36))
    elif eff_span >= 3:
        size_class = "medium"
        base_edge = edge_deg if edge_deg is not None else 33.0
        turn_mag = max(38.0, min(68.0, base_edge + 18.0 + 10.0 * prox))
        walk_s = round(2.0 + 0.9 * prox, 2)
        walk_steps = int(round(walk_s / 0.36))
    else:
        size_class = "small"
        base_edge = edge_deg if edge_deg is not None else 22.0
        turn_mag = max(22.0, min(42.0, base_edge + 10.0 + 6.0 * prox))
        walk_s = round(1.1 + 0.5 * prox, 2)
        walk_steps = int(round(walk_s / 0.36))

    walk_yd = round(walk_s * 6.4, 1)
    return (
        eff_span,
        width_frac,
        size_class,
        round(turn_mag * open_side, 1),
        max(2, walk_steps),
        walk_s,
        walk_yd,
    )


def scan_forward_corridor(
    frame: np.ndarray | None,
    *,
    desired_rel_deg: float = 0.0,
    prefer_side: int = 0,
    block_threshold: float = 0.62,
    dead_end_threshold: float = 0.58,
    learned_model: object | None = None,
    include_features: bool = False,
) -> VisualCorridorScan:
    """Scan a live BGR frame in real time (<5 ms) for forward obstacles, 3D cliffs & open corridors.

    Combines pixel barrier rays, full-column upper/mid/top steep-cliff foreshortening, biome-independent
    sky/horizon visibility, architectural stone-wall continuity, overhanging canopy/branch clutter,
    and spatial V-crevice pinch closure across all 9 angular sectors.

    Args:
        frame: Live BGR image (`H x W x 3`, uint8).
        desired_rel_deg: Relative target heading error in degrees (-180..+180; + = right).
        prefer_side: Hysteresis side preference (`-1` left, `+1` right, `0` none).
        block_threshold: Center sector risk threshold (`0..1`) above which center is blocked.
        dead_end_threshold: If every interior sector (`1..7`) meets this risk, treat as dead-end.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return _CLEAR_FALLBACK
    fh, fw = frame.shape[:2]
    if fw < 160 or fh < 120:
        return _CLEAR_FALLBACK

    t0 = time.perf_counter()

    # 1. Unified single resize covering top sky/canopy + forward playfield (y in [0, 0.733h] -> 160x88).
    cy1 = max(32, int(fh * _Y_END / _H))
    full_crop = frame[:cy1, :]
    step_y = max(1, full_crop.shape[0] // (_Y_END * 2))
    step_x = max(1, fw // (_W * 2))
    full = cv2.resize(full_crop[::step_y, ::step_x], (_W, _Y_END), interpolation=cv2.INTER_AREA)
    full_gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
    gray = full_gray[_Y_OFF:_Y_END, :]

    # Guard against flat synthetic/loading/blank frames so unit tests & black screens stay safe.
    if float(np.std(gray[4:56, 20:138])) < 4.5:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return VisualCorridorScan(
            valid=False,
            sector_risks=(0.0,) * 9,
            center_risk=0.0,
            left_risk=0.0,
            right_risk=0.0,
            center_blocked=False,
            dead_end=False,
            best_sector=4,
            best_steer_deg=0.0,
            best_sector_risk=0.0,
            elapsed_ms=round(elapsed, 2),
        )

    full_blur = cv2.GaussianBlur(full, (3, 3), 0)
    full_lab = cv2.cvtColor(full_blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = full_lab[_Y_OFF:_Y_END, :]

    full_gx = np.abs(cv2.Sobel(full_gray, cv2.CV_32F, 1, 0, ksize=3))
    full_gy = np.abs(cv2.Sobel(full_gray, cv2.CV_32F, 0, 1, ksize=3))
    full_grad = full_gx + full_gy
    full_grad_s = cv2.boxFilter(full_grad, -1, (5, 5))

    gx = full_gx[_Y_OFF:_Y_END, :]
    gy = full_gy[_Y_OFF:_Y_END, :]
    gx_s = cv2.boxFilter(gx, -1, (7, 7))
    gy_s = cv2.boxFilter(gy, -1, (7, 7))
    bh = np.maximum(
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _K_BH_V),
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _K_BH_H),
    )

    # 2. Self-calibrating dual foot patches beside the avatar (clear of Quest Tracker / KTM).
    #    Only return an all-sector 0.95 dead-end when BOTH left & right & center are truly
    #    pitch-black camera-inside-wall/tree (never wipe out an open side road next to a 3D mound!).
    fl_y0, fl_y1 = 74 - _Y_OFF, 87 - _Y_OFF  # rows 48..61 in cropped canvas
    foot_l_med = float(np.median(gray[fl_y0:fl_y1, 36:66]))
    foot_r_med = float(np.median(gray[fl_y0:fl_y1, 92:104]))
    left_med = float(np.median(gray[8:42, 16:54]))
    right_med = float(np.median(gray[8:42, 106:144]))
    center_med = float(np.median(gray[6:36, 56:104]))
    center_vr = float(gx[6:36, 56:104].mean() / (gy[6:36, 56:104].mean() + 1e-3))
    dark_occluded = (
        center_med < 18.0
        and max(left_med, right_med) < 22.0
        and min(foot_l_med, foot_r_med) < 20.0
        and center_vr >= 0.95
    )
    seeds: list[np.ndarray] = []
    if foot_l_med >= 10.0:
        seeds.append(np.median(lab[fl_y0:fl_y1, 36:66].reshape(-1, 3), axis=0))
    if foot_r_med >= 10.0:
        seeds.append(np.median(lab[fl_y0:fl_y1, 92:104].reshape(-1, 3), axis=0))

    if dark_occluded or not seeds:
        # Camera is jammed directly into a pitch-dark cliff/tree/wall right at feet & center.
        risks = (0.95,) * 9
        best_i, steer = _select_vfh_steer(
            risks,
            center_blocked=True,
            dead_end=True,
            desired_rel_deg=desired_rel_deg,
            prefer_side=prefer_side,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        return VisualCorridorScan(
            valid=True,
            sector_risks=risks,
            center_risk=0.95,
            left_risk=0.95,
            right_risk=0.95,
            center_blocked=True,
            dead_end=True,
            best_sector=best_i,
            best_steer_deg=steer,
            best_sector_risk=0.95,
            elapsed_ms=round(elapsed, 2),
            sector_cues=("DARK",) * 9,
            blocked_cue="DARK",
            sky_visible=False,
            corridor_width=0,
        )

    foot_l = float(np.mean([s[0] for s in seeds]))
    # Biome brightness scale: stays exactly 1.0 in dark zones (e.g. Tirisfal foot_l<=48),
    # and scales smoothly in bright sunlit biomes (desert/snow/forest) so wall/cliff cues
    # never go blind when lighting or ground albedo changes.
    bright_scale = min(2.6, max(1.0, foot_l / 48.0))
    # Only scale Sobel/Lab texture thresholds in genuinely bright sunlit biomes (desert/snow,
    # foot_l > 82) so normal dark/mid-tone outdoor grass (Tirisfal/Elwynn) stays bit-exact.
    grad_scale = min(1.75, max(1.0, (foot_l / 82.0) ** 0.70))
    foot_med = np.mean(seeds, axis=0)
    fm0, fm1, fm2 = float(foot_med[0]), float(foot_med[1]), float(foot_med[2])
    d_floor = np.full((_BH, _W), 999.0, dtype=np.float32)
    for med in seeds:
        dl = np.abs(lab[:, :, 0] - med[0]) * 0.65
        da = np.abs(lab[:, :, 1] - med[1])
        db = np.abs(lab[:, :, 2] - med[2])
        d_floor = np.minimum(d_floor, (dl + da + db) * 0.78)

    # Biome-independent sky / open horizon mask (smooth cool/bright/teal sky strictly clear of UI)
    sky_px = (
        ((full_grad_s < 14.0 * grad_scale) & (full_gray >= 26) & (full_lab[:, :, 2] <= 130.0))
        | ((full_grad_s < 15.0 * grad_scale) & (full_lab[:, :, 0] >= max(72.0, foot_l + 22.0)))
        | ((full_grad_s < 18.0 * grad_scale) & (full_lab[:, :, 1] <= 116.0) & (full_lab[:, :, 0] >= 50.0))
    ) & (~_FULL_UI_MASK)
    sky_f32 = sky_px.astype(np.float32)
    dark_rel_thr = min(52.0, max(24.0, foot_l * 0.50))
    dark_clutter_f = ((full_gray < dark_rel_thr) & (full_grad_s > 28.0 * grad_scale) & (~_FULL_UI_MASK)).astype(np.float32)
    dark_px_f = (full_gray < dark_rel_thr).astype(np.float32)
    full_gray_f = full_gray.astype(np.float32)
    gray_f = full_gray_f[_Y_OFF:_Y_END, :]

    # 3. Four complementary biome-independent pixel barrier cues
    dark_abs_thr = min(22.0, max(14.0, foot_l * 0.62))
    pitch_dark = ((gray < dark_abs_thr) & ((gx_s + gy_s) < 42.0)) | (
        (gray < min(28.0, foot_l * 0.48)) & (d_floor > 12.0)
    )
    vert_dom = ((gx_s > gy_s * 1.06) & (gx_s > 13.5 * grad_scale) & (d_floor > 14.0 * grad_scale)) | (
        (gx_s > gy_s * 1.50) & (gx_s > 25.0 * grad_scale)
    )
    dark_bar = (
        (bh > 18) & (gray < min(58.0, foot_l * 1.00)) & (d_floor > 12.0)
    ) | ((gy_s > 26.0) & (gray < min(48.0, foot_l * 0.85)) & (d_floor > 14.0))
    lum_diff = np.abs(lab[:, :, 0] - foot_l)
    outdoor_portal = (
        (foot_l < 65.0)
        & ((lab[:, :, 1] < 126.0) | (lab[:, :, 0] >= foot_l + 24.0))
        & (gy_s >= gx_s * 0.85)
    )
    lab_shift = np.empty_like(lab)
    lab_shift[:-4] = lab[4:]
    lab_shift[-4:] = lab[-1:]
    v_step_lab = (
        np.abs(lab[:, :, 0] - lab_shift[:, :, 0]) * 0.65
        + np.abs(lab[:, :, 1] - lab_shift[:, :, 1])
        + np.abs(lab[:, :, 2] - lab_shift[:, :, 2])
    )
    walkable_slope = (
        (gy_s >= gx_s * 1.05)
        & (gx_s < 16.0)
        & (bh <= 15)
        & (gray >= 24)
        & (v_step_lab < 18.0)
    )
    non_floor_wall = (
        ((d_floor > 24.0 * grad_scale) & (gx_s > gy_s * 0.90) & (gx_s > 11.0 * grad_scale))
        | (
            (d_floor > 26.0 * grad_scale)
            & (lum_diff > 34.0 * grad_scale)
            & ((gx_s + gy_s) > 24.0 * grad_scale)
            & (~outdoor_portal)
            & (~walkable_slope)
        )
        | ((d_floor > 20.0) & (gray < 28) & (~walkable_slope))
    )

    barrier = (vert_dom | dark_bar | non_floor_wall | pitch_dark) & (~_UI_MASK)
    barrier_f = barrier.astype(np.float32)
    # 5x4 spatial coherence rejects isolated grass tufts, pebbles, and wildflowers.
    coherent = cv2.boxFilter(barrier_f, -1, (5, 4), normalize=False) >= 9.0
    coherent_f = coherent.astype(np.float32)
    nf_f = ((d_floor > 14.0) | (gray < 28)).astype(np.float32)
    pd_f = pitch_dark.astype(np.float32)
    db_f = dark_bar.astype(np.float32)
    nfw_f = non_floor_wall.astype(np.float32)

    # 4. Vectorized bottom-up reach raycast per column
    rev_side = coherent[10:48, :][::-1, :]
    col_reach = np.where(rev_side.any(axis=0), 1.0 - np.argmax(rev_side, axis=0) / 38.0, 0.0)
    c_x0, c_x1 = int(_SECTOR_EDGES[4]), int(_SECTOR_EDGES[5])
    rev_center = coherent[6:30, c_x0:c_x1][::-1, :]
    c_reach = float(
        np.median(np.where(rev_center.any(axis=0), 1.0 - np.argmax(rev_center, axis=0) / 24.0, 0.0))
    )

    g_sky = float(sky_f32[2:34, 56:124].mean())
    has_top_content = float(np.std(full_gray[2:22, 56:124])) >= 2.0

    # 5. Pass 0: Gather clean per-sector 3-band (playfield M, eye-level U, top-skyline T) statistics
    fl0, fl1, fl2 = full_lab[:, :, 0], full_lab[:, :, 1], full_lab[:, :, 2]
    l0, l1, l2 = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    sec_info: list[dict[str, float | bool]] = []
    base_risks: list[float] = []
    base_cues: list[str] = []

    for si in range(9):
        (
            x0, x1, sy0, sy1, bv, b_cnt, mv, m_cnt,
            ty0, ty1, tv, t_cnt,
            uy0, uy1, uv, u_cnt,
            sv, s_cnt,
            cv_m, c_cnt,
        ) = _SEC_META[si]
        if b_cnt < 35.0 or m_cnt < 35.0:
            base_risks.append(0.5)
            base_cues.append("OPEN")
            sec_info.append({"valid": False})
            continue

        inv_b = 1.0 / b_cnt
        inv_m = 1.0 / m_cnt
        reach = c_reach if si == 4 else float(np.median(col_reach[x0:x1]))
        dens = float((barrier_f[sy0:sy1, x0:x1] * bv).sum()) * inv_b
        coh_dens = float((coherent_f[sy0:sy1, x0:x1] * bv).sum()) * inv_b
        nf_frac = float((nf_f[sy0:sy1, x0:x1] * bv).sum()) * inv_b
        sgx = float((gx[sy0:sy1, x0:x1] * mv).sum())
        sgy = float((gy[sy0:sy1, x0:x1] * mv).sum())
        m_vr = sgx / (sgy + 1e-3)
        vr_risk = min(1.0, max(0.0, (m_vr - 0.85) / 0.48)) * min(1.0, nf_frac / 0.25)
        b_risk = 0.42 * reach + 0.42 * min(1.0, (0.5 * dens + 0.5 * coh_dens) / 0.38) + 0.24 * vr_risk

        s_med = float((gray_f[sy0:sy1, x0:x1] * mv).sum()) * inv_m
        m_g = float((full_grad[sy0 + _Y_OFF : sy1 + _Y_OFF, x0:x1] * mv).sum()) * inv_m
        m_l0 = float((l0[sy0:sy1, x0:x1] * mv).sum()) * inv_m
        m_l1 = float((l1[sy0:sy1, x0:x1] * mv).sum()) * inv_m
        m_l2 = float((l2[sy0:sy1, x0:x1] * mv).sum()) * inv_m

        if t_cnt > 8.0 and (has_top_content or ty0 >= _Y_OFF - 3):
            inv_t = 1.0 / t_cnt
            t_vr = float((full_gx[ty0:ty1, x0:x1] * tv).sum()) / (
                float((full_gy[ty0:ty1, x0:x1] * tv).sum()) + 1e-3
            )
            t_med = float((full_gray_f[ty0:ty1, x0:x1] * tv).sum()) * inv_t
            dk_t = float((dark_px_f[ty0:ty1, x0:x1] * tv).sum()) * inv_t
            t_l0 = float((fl0[ty0:ty1, x0:x1] * tv).sum()) * inv_t
            t_l1 = float((fl1[ty0:ty1, x0:x1] * tv).sum()) * inv_t
            t_l2 = float((fl2[ty0:ty1, x0:x1] * tv).sum()) * inv_t
        else:
            t_vr, t_med, dk_t = m_vr, s_med, 0.0
            t_l0, t_l1, t_l2 = fm0, fm1, fm2

        if u_cnt > 8.0 and (has_top_content or uy0 >= _Y_OFF - 3):
            inv_u = 1.0 / u_cnt
            u_vr = float((full_gx[uy0:uy1, x0:x1] * uv).sum()) / (
                float((full_gy[uy0:uy1, x0:x1] * uv).sum()) + 1e-3
            )
            up_med = float((full_gray_f[uy0:uy1, x0:x1] * uv).sum()) * inv_u
            u_g = float((full_grad[uy0:uy1, x0:x1] * uv).sum()) * inv_u
            dk_u = float((dark_px_f[uy0:uy1, x0:x1] * uv).sum()) * inv_u
            u_l0 = float((fl0[uy0:uy1, x0:x1] * uv).sum()) * inv_u
            u_l1 = float((fl1[uy0:uy1, x0:x1] * uv).sum()) * inv_u
            u_l2 = float((fl2[uy0:uy1, x0:x1] * uv).sum()) * inv_u
        else:
            u_vr, up_med, u_g, dk_u = m_vr, s_med, m_g, 0.0
            u_l0, u_l1, u_l2 = fm0, fm1, fm2

        d_tm = abs(t_l0 - m_l0) * 0.65 + abs(t_l1 - m_l1) + abs(t_l2 - m_l2)
        d_tf = abs(t_l0 - fm0) * 0.65 + abs(t_l1 - fm1) + abs(t_l2 - fm2)
        d_mf = abs(m_l0 - fm0) * 0.65 + abs(m_l1 - fm1) + abs(m_l2 - fm2)
        d_um = abs(u_l0 - m_l0) * 0.65 + abs(u_l1 - m_l1) + abs(u_l2 - m_l2)
        d_uf = abs(u_l0 - fm0) * 0.65 + abs(u_l1 - fm1) + abs(u_l2 - fm2)
        sky_f = float((sky_f32[2:42, x0:x1] * sv).sum()) / s_cnt if (s_cnt > 10.0 and has_top_content) else 0.0
        clut = float((dark_clutter_f[14:62, x0:x1] * cv_m).sum()) / c_cnt if (c_cnt > 10.0 and has_top_content) else 0.0

        cue = "OPEN"
        if b_risk >= 0.62:
            if float((pd_f[sy0:sy1, x0:x1] * bv).sum()) * inv_b >= 0.25:
                cue = "DARK"
            elif float((db_f[sy0:sy1, x0:x1] * bv).sum()) * inv_b >= 0.12:
                cue = "BAR"
            elif float((nfw_f[sy0:sy1, x0:x1] * bv).sum()) * inv_b >= 0.20:
                cue = "WALL"
            else:
                cue = "CLIFF"
        base_risks.append(b_risk)
        base_cues.append(cue)
        sec_info.append(
            {
                "valid": True,
                "sky": sky_f,
                "m_vr": m_vr,
                "u_vr": u_vr,
                "t_vr": t_vr,
                "d_tm": d_tm,
                "d_tf": d_tf,
                "d_mf": d_mf,
                "d_um": d_um,
                "d_uf": d_uf,
                "u_l1": u_l1,
                "u_l2": u_l2,
                "s_med": s_med,
                "up_med": up_med,
                "t_med": t_med,
                "dk_t": dk_t,
                "dk_u": dk_u,
                "clut": clut,
                "u_g": u_g,
                "m_g": m_g,
            }
        )

    # 6. Pass 1: Per-sector 3D scene understanding (Steep Mountain Cliffs, Stone Buildings, Dark Canopies)
    sector_risks_list: list[float] = []
    sector_cues_list: list[str] = []
    for si in range(9):
        info = sec_info[si]
        b_risk = base_risks[si]
        cue = base_cues[si]
        if not info["valid"]:
            sector_risks_list.append(0.5)
            sector_cues_list.append("OPEN")
            continue

        m_vr = float(info["m_vr"])
        u_vr = float(info["u_vr"])
        t_vr = float(info["t_vr"])
        d_tm = float(info["d_tm"])
        d_tf = float(info["d_tf"])
        d_mf = float(info["d_mf"])
        d_um = float(info["d_um"])
        d_uf = float(info["d_uf"])
        u_l1 = float(info["u_l1"])
        u_l2 = float(info["u_l2"])
        chroma_diff = math.hypot(u_l1 - fm1, u_l2 - fm2)
        s_med = float(info["s_med"])
        up_med = float(info["up_med"])
        t_med = float(info["t_med"])
        sky_f = float(info["sky"])
        dk_t = float(info["dk_t"])
        dk_u = float(info["dk_u"])
        clut = float(info["clut"])
        u_g = float(info["u_g"])
        m_g = float(info["m_g"])

        # Spatial wall coherence: a true mountain cliff spans >=2 sectors (rejects thin distant poles/trees on flat meadows).
        nb_steep = False
        for ni in (si - 1, si + 1):
            if 0 <= ni < 9 and sec_info[ni]["valid"]:
                if base_risks[ni] >= 0.58 or float(sec_info[ni]["m_vr"]) >= 0.90:
                    nb_steep = True
                    break

        extra_risk = 0.0
        extra_cue = cue

        # Cue A: Close shadowed 3D mound / slope (scales cleanly with scene brightness)
        mound_s_thr = 29.0 * bright_scale
        mound_u_thr = 32.0 * bright_scale
        if m_vr >= 0.74 and s_med < mound_s_thr and up_med < mound_u_thr and (s_med < 29.0 or s_med < foot_l * 0.72):
            r_mound = (
                min(1.0, max(0.0, (m_vr - 0.68) / 0.11))
                * min(1.0, max(0.0, (mound_s_thr + 2.0 * bright_scale - s_med) / (8.0 * bright_scale)))
                * 0.90
            )
            if r_mound > extra_risk:
                extra_risk, extra_cue = r_mound, "CLIFF"

        # Cue B0: Sheer vertical/steep cliff directly in playfield + eye-level (fires even with sky above ridge)
        if m_vr >= 1.12 and u_vr >= 1.12 and (nb_steep or m_vr >= 1.24):
            r_sheer = min(1.0, max(0.0, (min(m_vr, u_vr) - 0.96) / 0.24)) * 0.92
            if r_sheer > extra_risk:
                extra_risk, extra_cue = r_sheer, "CLIFF"

        # Smooth bright sky exemption (relative to ground so sunlit cliffs/snow walls are not mistaken for sky)
        smooth_bright_sky = t_med >= max(66.0, foot_l * 1.15) and d_tm >= 30.0 and t_vr < 1.15
        no_sky = (sky_f < 0.04) and (not smooth_bright_sky)

        if no_sky:
            # Cue B1: Neighbor-coherent steep wall in both playfield and eye-level bands
            if nb_steep and m_vr >= 1.02 and u_vr >= 1.02:
                r_cliff = min(1.0, max(0.0, (min(m_vr, u_vr) - 0.88) / 0.24)) * 0.92
                if r_cliff > extra_risk:
                    extra_risk, extra_cue = r_cliff, "CLIFF"

            # Cue B2: Unbroken full-height mountain slope/cliff rising to top edge (or shadowed upper cliff)
            top_cont_or_shadow = (d_tm <= 24.0) or (t_med <= s_med + 4.0 and t_med <= 46.0 * bright_scale)
            steep_mid_up = (m_vr >= 0.90 and u_vr >= 0.88) or (m_vr >= 0.89 and u_vr >= 0.95)
            if nb_steep and top_cont_or_shadow and steep_mid_up and (max(u_vr, t_vr) >= 0.90 or m_vr >= 1.00):
                if d_mf <= 17.5 or (t_vr >= 1.28 and u_vr >= 1.15) or (t_med <= s_med - 6.0 and m_vr >= 0.94):
                    blend = 0.45 * m_vr + 0.35 * u_vr + 0.20 * max(t_vr, u_vr * 0.9)
                    r_full = min(1.0, max(0.0, (blend - 0.78) / 0.22)) * 0.90
                    if r_full > extra_risk:
                        extra_risk, extra_cue = r_full, "CLIFF"

            # Cue B3: Shadowed cliff face / dark rock wall (m_vr >= 0.78 keeps flat doorway stairs clear!)
            if dk_t >= 0.45 and t_med <= min(58.0, 25.0 * bright_scale) and t_vr >= 0.94 and m_vr >= 0.78 and max(m_vr, u_vr) >= 0.90:
                r_dk = min(1.0, max(0.0, (max(t_vr, u_vr) - 0.84) / 0.24)) * 0.86
                if r_dk > extra_risk:
                    extra_risk, extra_cue = r_dk, "DARK"

            # Cue B4: Sheer upper rock/cliff continuation above steep playfield
            if (
                nb_steep
                and (d_tm <= 16.0 or t_vr >= 1.28)
                and u_vr >= 1.15
                and t_vr >= 1.08
                and m_vr >= 0.90
                and (d_mf <= 18.0 or t_vr >= 1.32 or u_vr >= 1.28)
            ):
                r_uw = min(1.0, max(0.0, (min(u_vr, t_vr) - 0.92) / 0.25)) * 0.88
                if r_uw > extra_risk:
                    extra_risk, extra_cue = r_uw, "CLIFF"

        # Cue C: Architectural Stone / Building Facade Wall (non-floor material continuing upward with vertical structure)
        bldg_top_cap = min(145.0, 55.0 * bright_scale)
        if sky_f < 0.02 and d_mf >= 21.0 and d_tf >= 23.0 and d_tm <= 16.0 and u_vr >= 1.08 and t_med < bldg_top_cap:
            r_bldg = min(1.0, max(0.0, (u_vr - 0.92) / 0.28)) * 0.88
            if r_bldg > extra_risk:
                extra_risk, extra_cue = r_bldg, "WALL"
        if sky_f < 0.02 and d_mf >= 24.0 and u_vr >= 1.45 and t_vr >= 1.45 and t_med < bldg_top_cap:
            if 0.86 > extra_risk:
                extra_risk, extra_cue = 0.86, "WALL"
        # Cue C2: Same-color stone chapel / masonry facade rising above cobbles (zero sky; biome-agnostic)
        if no_sky and g_sky < 0.01:
            if (
                up_med <= 27.5 * bright_scale
                and t_med <= 27.5 * bright_scale
                and dk_u >= 0.25
                and m_vr >= 0.75
                and u_vr >= 0.78
                and t_vr >= 0.84
                and ((u_l1 - 128.0) >= 3.0 or (chroma_diff >= 10.0 and t_vr >= 0.95))
            ):
                if 0.84 > extra_risk:
                    extra_risk, extra_cue = 0.84, "WALL"
            elif (
                m_vr >= 0.88
                and u_vr >= 0.94
                and t_vr >= 1.10
                and d_uf >= 20.0
                and ((u_l1 - 128.0) >= 6.0 or (chroma_diff >= 12.0 and u_vr >= 1.05))
                and t_med <= min(155.0, 62.0 * bright_scale)
            ):
                if 0.82 > extra_risk:
                    extra_risk, extra_cue = 0.82, "WALL"

        # Cue B5: Unbroken steep non-floor cliff wall rising continuously to top edge (any rock/clay/ice palette)
        if (
            sky_f < 0.01
            and d_tm <= 11.0
            and d_um <= 11.0
            and t_med <= min(135.0, 46.0 * bright_scale)
            and up_med <= min(135.0, 46.0 * bright_scale)
            and (
                (abs(u_l1 - fm1) >= 8.0 and (u_l1 - 128.0) >= 9.0)
                or (chroma_diff >= 14.0 and max(m_vr, u_vr) >= 0.90)
            )
        ):
            if 0.82 > extra_risk:
                extra_risk, extra_cue = 0.82, "CLIFF"

        # Cue D: Close-up dense dark dead tree branches / overhanging canopy barrier
        if sky_f < 0.02 and (
            (clut >= 0.40 and u_g >= 85.0 and m_g >= 80.0)
            or (d_mf >= 32.0 and u_g >= 100.0 and m_g >= 100.0)
        ):
            if 0.86 > extra_risk:
                extra_risk, extra_cue = 0.86, "DARK"

        final_risk = min(1.0, max(b_risk, extra_risk))
        final_cue = extra_cue if (extra_risk >= b_risk and extra_risk >= 0.62) else cue
        sector_risks_list.append(round(final_risk, 3))
        sector_cues_list.append(final_cue if final_risk >= 0.58 else "OPEN")

    # 7. Pass 2: Spatial V-Crevice / 1-Sector Keyhole Pinch
    #    A 1-sector (11 deg) crack sandwiched between solid walls on both sides with no open sky is impassable.
    orig_risks = list(sector_risks_list)
    for si in range(1, 8):
        if (
            orig_risks[si] < 0.78
            and orig_risks[si - 1] >= 0.73
            and orig_risks[si + 1] >= 0.73
            and max(orig_risks[si - 1], orig_risks[si + 1]) >= 0.80
        ):
            info = sec_info[si]
            if (
                info["valid"]
                and float(info["sky"]) < 0.03
                and (float(info["d_tm"]) <= 30.0 or float(info["t_med"]) <= float(info["s_med"]) + 6.0)
                and max(float(info["m_vr"]), float(info["u_vr"]), float(info["t_vr"])) >= 0.84
            ):
                sector_risks_list[si] = round(max(sector_risks_list[si], 0.82), 3)
                sector_cues_list[si] = "PINCH"

    # 8. Pass 3: Continuous Mountain Wall Closure (when >=5 sectors blocked & zero global sky)
    blocked_cnt = sum(1 for r in sector_risks_list if r >= 0.68)
    if g_sky < 0.01 and blocked_cnt >= 5:
        for si in range(9):
            if sector_risks_list[si] < 0.68:
                info = sec_info[si]
                if (
                    info["valid"]
                    and float(info["sky"]) < 0.02
                    and (float(info["d_tm"]) <= 26.0 or float(info["t_med"]) <= float(info["s_med"]) + 6.0)
                    and float(info["m_vr"]) >= 0.86
                ):
                    sector_risks_list[si] = round(max(sector_risks_list[si], 0.76), 3)
                    sector_cues_list[si] = "CLIFF"

    # 8.5 Optional 16-dim normalized physical feature vector per sector & bounded learned residual
    packed_feats: tuple[tuple[float, ...], ...] | None = None
    if include_features or learned_model is not None:
        feat_rows: list[tuple[float, ...]] = []
        for si in range(9):
            info = sec_info[si]
            if not info.get("valid"):
                feat_rows.append((0.0,) * 16)
                continue
            feat_rows.append((
                round(float(base_risks[si]), 4),
                round(float(sector_risks_list[si]), 4),
                round(float(info["sky"]), 4),
                round(float(g_sky), 4),
                round(min(3.0, float(info["m_vr"])) / 3.0, 4),
                round(min(3.0, float(info["u_vr"])) / 3.0, 4),
                round(min(3.0, float(info["t_vr"])) / 3.0, 4),
                round(min(80.0, float(info["d_tm"])) / 80.0, 4),
                round(min(80.0, float(info["d_tf"])) / 80.0, 4),
                round(min(80.0, float(info["d_mf"])) / 80.0, 4),
                round(min(80.0, float(info["d_um"])) / 80.0, 4),
                # Relative luminance ratios & unsigned Lab chroma contrast (skin/lighting-invariant!)
                round(min(2.0, float(info["s_med"]) / max(24.0, foot_l)) / 2.0, 4),
                round(min(2.0, float(info["up_med"]) / max(24.0, foot_l)) / 2.0, 4),
                round(min(2.0, float(info["t_med"]) / max(24.0, foot_l)) / 2.0, 4),
                round(float(info["dk_u"]), 4),
                round(min(1.0, math.hypot(float(info["u_l1"]) - fm1, float(info["u_l2"]) - fm2) / 40.0), 4),
            ))
        if learned_model is not None and hasattr(learned_model, "predict_proba"):
            feat_arr = np.asarray(feat_rows, dtype=np.float32)
            probs = learned_model.predict_proba(feat_arr)
            max_delta = float(getattr(learned_model, "max_residual", 0.18))
            for si in range(9):
                if sec_info[si].get("valid"):
                    delta = max(-max_delta, min(max_delta, (float(probs[si]) - 0.5) * 2.0 * max_delta))
                    sector_risks_list[si] = round(min(1.0, max(0.0, sector_risks_list[si] + delta)), 3)
        if include_features:
            packed_feats = tuple(feat_rows)

    risks = tuple(sector_risks_list)
    cues = tuple(sector_cues_list)
    center_risk = risks[4]
    left_risk = round(float(sum(risks[1:4]) / 3.0), 3)
    right_risk = round(float(sum(risks[5:8]) / 3.0), 3)
    center_blocked = center_risk >= block_threshold

    # Width-aware VFH+ dead-end check: if no interior sector (1..7) has smoothed clearance < 0.58,
    # treat as full dead-end so we turn decisively away instead of nudging into adjacent cliff sectors.
    eff = [
        0.65 * risks[i] + 0.35 * 0.5 * (risks[max(0, i - 1)] + risks[min(8, i + 1)])
        for i in range(9)
    ]
    dead_end = center_blocked and (min(risks[1:8]) >= dead_end_threshold or min(eff[1:8]) >= 0.58)

    # Widest contiguous clear sector run (< 0.58)
    best_run, cur_run = 0, 0
    for r in risks:
        if r < 0.58:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
        else:
            cur_run = 0

    best_i, best_steer = _select_vfh_steer(
        risks,
        center_blocked=center_blocked,
        dead_end=dead_end,
        desired_rel_deg=desired_rel_deg,
        prefer_side=prefer_side,
    )
    c_valid = ~_UI_MASK[6:36, c_x0:c_x1]
    slope_cont = (
        round(float(walkable_slope[6:36, c_x0:c_x1][c_valid].mean()), 3)
        if int(c_valid.sum()) > 0
        else 0.0
    )
    blocked_cue = cues[4] if center_blocked else "OPEN"
    # Nose-against-doorframe / corner wall hug: center & adjacent sector solidly blocked (>=0.85)
    # while a clear doorway/corridor exists off to the side -> backstep 2 steps (S) before turning!
    need_backstep = (
        center_blocked
        and (not dead_end)
        and center_risk >= 0.88
        and max(risks[3], risks[5]) >= 0.85
        and min(risks) <= 0.35
        and abs(best_steer) >= 22.0
    )
    obs_span, obs_wfrac, obs_size, rec_turn, rec_steps, rec_walk_s, rec_walk_yd = analyze_obstacle_extent(
        risks,
        center_risk=center_risk,
        left_risk=left_risk,
        right_risk=right_risk,
        center_blocked=center_blocked,
        dead_end=dead_end,
        best_steer_deg=best_steer,
        prefer_side=prefer_side,
    )
    elapsed = (time.perf_counter() - t0) * 1000.0
    return VisualCorridorScan(
        valid=True,
        sector_risks=risks,
        center_risk=center_risk,
        left_risk=left_risk,
        right_risk=right_risk,
        center_blocked=center_blocked,
        dead_end=dead_end,
        best_sector=best_i,
        best_steer_deg=round(best_steer, 1),
        best_sector_risk=risks[best_i],
        elapsed_ms=round(elapsed, 2),
        slope_continuity=slope_cont,
        sector_cues=cues,
        blocked_cue=blocked_cue,
        sky_visible=g_sky >= 0.02,
        corridor_width=best_run,
        need_backstep=need_backstep,
        sector_features=packed_feats,
        obstacle_blocked_sectors=obs_span,
        obstacle_width_frac=obs_wfrac,
        obstacle_size_class=obs_size,
        recommended_turn_deg=rec_turn,
        recommended_walk_steps=rec_steps,
        recommended_walk_s=rec_walk_s,
        recommended_walk_yd=rec_walk_yd,
    )


def detect_loot_popup_slots(frame: np.ndarray | None) -> list[tuple[int, int]]:
    """Detect WoW 1.12 LootFrame popup window in real time (<2 ms) and return filled item click points.

    Works identically whether QuickLoot snapped the popup under the cursor or Blizzard placed
    it at its default top-left anchor, across any 4:3 / 16:9 resolution (UI scales with height).
    Returns `[(x1, y1), ...]` centered on each visible loot item slot (`LootButton1..4`).
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return []
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return []

    s = h / 960.0
    y0, y1 = int(h * 0.08), int(h * 0.72)
    x0, x1 = int(w * 0.08), int(w * 0.90)
    roi = frame[y0:y1, x0:x1]
    b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]

    # Locate candidate crimson [X] close buttons at the top-right corner of LootFrame
    red = (
        (r.astype(np.int16) - np.maximum(g, b).astype(np.int16) > 45)
        & (r > 95)
        & (g < 70)
        & (b < 70)
    ).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []

    best_slots: list[tuple[int, int]] = []
    best_score = -1.0
    min_btn = max(6, int(10 * s))
    max_btn = max(16, int(26 * s))

    for c in cnts:
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (min_btn <= bw <= max_btn and min_btn <= bh <= max_btn):
            continue
        if not (0.65 <= bw / max(1, bh) <= 1.55):
            continue

        rx = x0 + bx + bw // 2
        ry = y0 + by + bh // 2
        # Verify tall dark LootFrame body below-left of [X]: ~214*s wide, ~280*s tall
        lx = int(round(rx - 201 * s))
        rx_end = int(round(rx + 13 * s))
        top_y = int(round(ry + 55 * s))
        bot_y = int(round(ry + 275 * s))
        if lx < 0 or rx_end > w or top_y < 0 or bot_y > h:
            continue

        # Convert ONLY this candidate box to grayscale (keeps non-loot frames <1.2 ms)
        pad_x0, pad_x1 = max(0, lx - 4), min(w, rx_end + 4)
        sub_gray = cv2.cvtColor(frame[top_y:bot_y, pad_x0:pad_x1], cv2.COLOR_BGR2GRAY)
        if sub_gray.size < 400:
            continue

        in_x0 = (lx + int(8 * s)) - pad_x0
        in_x1 = (rx_end - int(8 * s)) - pad_x0
        body = sub_gray[:, max(0, in_x0) : max(1, in_x1)]
        if body.size < 400:
            continue
        dark_frac = float((body < 52).mean())
        if dark_frac < 0.72:
            continue

        # Verify metallic light-grey vertical borders on BOTH sides (rejects Quest Tracker / KTM)
        by_a = int(30 * s)
        by_b = max(by_a + 10, sub_gray.shape[0] - int(20 * s))
        l_off = lx - pad_x0
        r_off = rx_end - pad_x0
        l_strip = sub_gray[by_a:by_b, max(0, l_off - 3) : min(sub_gray.shape[1], l_off + 4)]
        r_strip = sub_gray[by_a:by_b, max(0, r_off - 4) : min(sub_gray.shape[1], r_off + 3)]
        if l_strip.size == 0 or r_strip.size == 0:
            continue
        if float(l_strip.max(axis=1).mean()) < 58.0 or float(r_strip.max(axis=1).mean()) < 58.0:
            continue

        # Check the 4 vertical item icon slots (LootButton1..4) at dx=-166*s, dy=(92+51*k)*s
        slots: list[tuple[int, int]] = []
        ic_r = max(6, int(round(16 * s)))
        slot_strength = 0.0
        for k in range(4):
            sx = int(round(rx - 166 * s))
            sy = int(round(ry + (92 + 51 * k) * s))
            py0, py1 = max(0, sy - top_y - ic_r), min(sub_gray.shape[0], sy - top_y + ic_r)
            px0, px1 = max(0, sx - pad_x0 - ic_r), min(sub_gray.shape[1], sx - pad_x0 + ic_r)
            patch = sub_gray[py0:py1, px0:px1]
            if patch.size == 0:
                continue
            p_mean = float(patch.mean())
            p_std = float(patch.std())
            if p_mean >= 42.0 or p_std >= 18.0:
                slots.append((int(round(sx + 10 * s)), sy))
                slot_strength += p_std

        if slots:
            score = dark_frac + slot_strength / 200.0
            if score > best_score:
                best_score = score
                best_slots = slots

    return best_slots


@dataclass(frozen=True)
class DoorwayScan:
    """Real-time OpenCV 3D doorway & indoor corridor-opening detection result."""

    valid: bool
    found: bool
    is_framed_doorway: bool
    door_angle_deg: float
    door_score: float
    sector_scores: tuple[float, ...]
    elapsed_ms: float


_NO_DOORWAY = DoorwayScan(
    valid=False,
    found=False,
    is_framed_doorway=False,
    door_angle_deg=0.0,
    door_score=0.0,
    sector_scores=(0.0,) * 9,
    elapsed_ms=0.0,
)


def scan_doorway_opening(frame: np.ndarray | None) -> DoorwayScan:
    """Detect a passable doorway, archway, or indoor corridor opening in real time (<3 ms).

    Pure OpenCV physics cues (zero memory reads, zero hardcoded map coords):
    1. Horizontal floor-foreshortening continuity (`|Gy| >= |Gx|`) extending deep into the
       opening, boosted when brighter/greenish outdoor terrain appears through the exit.
    2. Upper doorway-header vertical wall check (`y in [0.08h, 0.28h]`) rejects dead-end
       back walls with windows/pillars.
    3. Dark-bar black-hat suppression rejects horizontal iron fences outdoors.
    4. Requires real flanking-wall contrast (`min_score <= 0.28` & `max - min >= 0.35`) so
       flat walls and open fields do not falsely trigger doorway lock.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return _NO_DOORWAY
    fh, fw = frame.shape[:2]
    if fw < 160 or fh < 120:
        return _NO_DOORWAY

    t0 = time.perf_counter()
    cy0 = int(fh * _Y_OFF / _H)
    cy1 = max(cy0 + 16, int(fh * _Y_END / _H))
    crop = frame[cy0:cy1, :]
    small = cv2.resize(
        crop[:: max(1, crop.shape[0] // (_BH * 2)), :: max(1, fw // (_W * 2))],
        (_W, _BH),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray[4:56, 20:138])) < 4.5:
        return _NO_DOORWAY

    blur = cv2.GaussianBlur(small, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    gx_s = cv2.boxFilter(gx, -1, (7, 7))
    gy_s = cv2.boxFilter(gy, -1, (7, 7))
    bh = np.maximum(
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _K_BH_V),
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _K_BH_H),
    )

    # Upper header strip (y in [0.08h, 0.28h]) rejects dead-end indoor back walls / windows
    up_crop = frame[int(fh * 0.08) : max(int(fh * 0.08) + 8, int(fh * 0.28)), :]
    up_small = cv2.resize(
        up_crop[:: max(1, up_crop.shape[0] // 48), :: max(1, fw // (_W * 2))],
        (_W, 24),
        interpolation=cv2.INTER_AREA,
    )
    up_g = cv2.cvtColor(up_small, cv2.COLOR_BGR2GRAY)
    up_gx = cv2.boxFilter(np.abs(cv2.Sobel(up_g, cv2.CV_32F, 1, 0, ksize=3)), -1, (7, 7))
    up_gy = cv2.boxFilter(np.abs(cv2.Sobel(up_g, cv2.CV_32F, 0, 1, ksize=3)), -1, (7, 7))

    # Reject camera-jammed-in-dark-tree/cliff frames
    center_med = float(np.median(gray[6:36, 56:104]))
    center_vr = float(gx[6:36, 56:104].mean() / (gy[6:36, 56:104].mean() + 1e-3))
    if center_med < 22.0 and center_vr >= 0.85:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return DoorwayScan(True, False, False, 0.0, 0.0, (0.0,) * 9, round(elapsed, 2))

    interior_med = float(np.median(gray[8:46, 16:144]))
    scores: list[float] = []
    for si in range(9):
        x0, x1 = int(_SECTOR_EDGES[si]), int(_SECTOR_EDGES[si + 1])
        sy0, sy1 = (4, 34) if si == 4 else (8, 46)
        v = ~_UI_MASK[sy0:sy1, x0:x1]
        if int(v.sum()) < 30:
            scores.append(0.0)
            continue
        sgx = gx_s[sy0:sy1, x0:x1][v]
        sgy = gy_s[sy0:sy1, x0:x1][v]
        floor_like = float((sgy >= sgx * 0.92).mean())
        vert_wall = float(((sgx > sgy * 1.15) & (sgx > 12.0)).mean())
        # Suppress horizontal dark iron fence rails/bars!
        dark_rail = float(((bh[sy0:sy1, x0:x1][v] > 18) & (gray[sy0:sy1, x0:x1][v] < 58)).mean())
        uv = ~_UI_MASK[0:24, x0:x1]
        ugx = gx_s[0:24, x0:x1][uv]
        ugy = gy_s[0:24, x0:x1][uv]
        ul = lab[0:24, x0:x1, 0][uv]
        ua = lab[0:24, x0:x1, 1][uv]
        deep_floor = float((ugy >= ugx * 0.90).mean()) if int(uv.sum()) >= 20 else 0.0
        # Biome-invariant outdoor portal: green grass OR bright sunlit exterior (sand/snow/stone) seen through dim walls.
        outdoor_portal = (
            float(
                (((ua < 125.0) | ((interior_med <= 95.0) & (ul >= interior_med + 26.0))) & (ugy >= ugx * 0.85)).mean()
            )
            if int(uv.sum()) >= 20
            else 0.0
        )
        up_vw = float(
            ((up_gx[:, x0:x1] > up_gy[:, x0:x1] * 1.12) & (up_gx[:, x0:x1] > 14.0)).mean()
        )
        p = (
            0.48 * floor_like
            + 0.34 * deep_floor
            + 0.25 * outdoor_portal
            - 0.55 * vert_wall
            - 0.40 * up_vw
            - 1.60 * dark_rail
        )
        scores.append(round(max(0.0, min(1.0, p)), 3))

    min_s = min(scores)
    max_s = max(scores)
    elapsed = (time.perf_counter() - t0) * 1000.0
    if max_s < 0.38 or min_s > 0.28 or (max_s - min_s) < 0.34:
        return DoorwayScan(True, False, False, 0.0, round(max_s, 3), tuple(scores), round(elapsed, 2))

    # Find widest contiguous passable cluster & compute weighted center angle
    thr = max(0.36, max_s - 0.22)
    best_cluster: list[int] = []
    cur: list[int] = []
    for i, sc in enumerate(scores):
        if sc >= thr:
            cur.append(i)
        else:
            if cur:
                if (len(cur), sum(scores[j] for j in cur)) > (
                    len(best_cluster),
                    sum(scores[j] for j in best_cluster),
                ):
                    best_cluster = cur
                cur = []
    if cur and (len(cur), sum(scores[j] for j in cur)) > (
        len(best_cluster),
        sum(scores[j] for j in best_cluster),
    ):
        best_cluster = cur
    if not best_cluster:
        return DoorwayScan(True, False, False, 0.0, round(max_s, 3), tuple(scores), round(elapsed, 2))

    left_wall = best_cluster[0] > 0 and min(scores[: best_cluster[0]]) <= 0.25
    right_wall = best_cluster[-1] < 8 and min(scores[best_cluster[-1] + 1 :]) <= 0.25
    framed = left_wall and right_wall
    # Unframed one-sided openings require a higher peak (>=0.52) to avoid noise
    if not framed and max_s < 0.52:
        return DoorwayScan(True, False, False, 0.0, round(max_s, 3), tuple(scores), round(elapsed, 2))

    w_sum = sum(scores[j] for j in best_cluster)
    ang = sum(SECTOR_ANGLES_DEG[j] * scores[j] for j in best_cluster) / max(1e-6, w_sum)
    return DoorwayScan(
        valid=True,
        found=True,
        is_framed_doorway=framed,
        door_angle_deg=round(ang, 1),
        door_score=round(max_s, 3),
        sector_scores=tuple(scores),
        elapsed_ms=round(elapsed, 2),
    )


@dataclass(frozen=True)
class IndoorMinimapScan:
    """Real-time OpenCV indoor black-minimap floor-plan corridor scan (<0.3 ms)."""

    is_indoor: bool
    void_frac: float
    best_exit_deg: float | None
    longest_reach_px: float


_OUTDOOR_MINIMAP = IndoorMinimapScan(
    is_indoor=False, void_frac=0.0, best_exit_deg=None, longest_reach_px=0.0
)


def scan_indoor_minimap(frame: np.ndarray | None) -> IndoorMinimapScan:
    """Detect whether the player is indoors (black minimap void) and find the longest corridor ray."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return _OUTDOOR_MINIMAP
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return _OUTDOOR_MINIMAP
    s = h / 960.0
    cx, cy = int(round(w - 105 * s)), int(round(118 * s))
    rad = max(24, int(round(58 * s)))

    def _crop_gray(cx_i: int, cy_i: int, rad_i: int):
        y0, y1 = max(0, cy_i - rad_i), min(h, cy_i + rad_i)
        x0, x1 = max(0, cx_i - rad_i), min(w, cx_i + rad_i)
        p = frame[y0:y1, x0:x1]
        if p.size == 0:
            return None
        gr = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
        ph_i, pw_i = gr.shape
        mcx_i, mcy_i = cx_i - x0, cy_i - y0
        yy_i, xx_i = np.ogrid[:ph_i, :pw_i]
        ic = (xx_i - mcx_i) ** 2 + (yy_i - mcy_i) ** 2 <= (rad_i * 0.90) ** 2
        if not ic.any():
            return None
        return gr, ph_i, pw_i, mcx_i, mcy_i, float((gr[ic] < 18).mean()), rad_i

    crop = _crop_gray(cx, cy, rad)
    if crop is None:
        return _OUTDOOR_MINIMAP
    gray, ph, pw, mcx, mcy, void_frac, rad = crop
    if void_frac < 0.50:
        from .lamp_state import locate_minimap_circle

        circ = locate_minimap_circle(frame)
        if circ is not None:
            mm_cx, mm_cy, mm_r = circ
            if mm_r >= 32.0 and math.hypot(mm_cx - cx, mm_cy - cy) >= 8.0:
                alt = _crop_gray(int(round(mm_cx)), int(round(mm_cy)), max(24, int(round(mm_r * 0.78))))
                if alt is not None and alt[5] > void_frac:
                    gray, ph, pw, mcx, mcy, void_frac, rad = alt
    if void_frac < 0.50:
        return IndoorMinimapScan(False, round(void_frac, 3), None, 0.0)

    # Cast 24 compass rays (15 deg steps) across walkable grey floor pixels (gray >= 22)
    best_ang: float | None = None
    best_reach = 0.0
    r_start = max(6, int(round(8 * s)))
    r_end = max(r_start + 4, int(round(rad * 0.88)))
    for ang_deg in range(0, 360, 15):
        arad = math.radians(ang_deg)
        dx, dy = math.sin(arad), -math.cos(arad)
        reach = 0.0
        gap = 0
        for r in range(r_start, r_end):
            px = int(round(mcx + dx * r))
            py = int(round(mcy + dy * r))
            if not (0 <= px < pw and 0 <= py < ph):
                break
            val = int(gray[max(0, py - 1) : min(ph, py + 2), max(0, px - 1) : min(pw, px + 2)].max())
            if val >= 22:
                reach = r / s
                gap = 0
            else:
                gap += 1
                if gap >= 3:
                    break
        if reach > best_reach:
            best_reach = reach
            best_ang = float(ang_deg)

    return IndoorMinimapScan(
        is_indoor=True,
        void_frac=round(void_frac, 3),
        best_exit_deg=best_ang if best_reach >= 14.0 else None,
        longest_reach_px=round(best_reach, 1),
    )

def detect_loot_sparkle_clusters(
    frame: np.ndarray | None,
    *,
    prev_frame: np.ndarray | None = None,
) -> list[tuple[float, float, float]]:
    """Locate the glowing/twinkling loot sparkle above an unlooted corpse purely from game frames.

    Combines two pure-OpenCV passes inside the world-ground ROI (excluding HUD bands and the
    player's own avatar silhouette at screen center so armor/hair/weapons cannot pose as loot):
      1. Pass A — Floating pale yellow-green-gold loot glow orbs (calibrated on live 1.14.2 corpse
         sparkles: soft halo ``d10 >= 54``, ``G >= 128``, ``R >= 118``, ``B >= 58``, ``R - G <= 10``,
         ``G - B >= 32``), shifted slightly downward onto the corpse body directly underneath.
      2. Pass B — Sharp pinpoint white/pale-gold twinkling star glints (``d4 > 36``, ``lum > 112``,
         ``B > 85``) while excluding sunlit yellow-brown grass (``B < 58``).
    When a stationary ``prev_frame`` is supplied, pixels that actually twinkle/pulse between frames
    receive a temporal priority boost over static scenery.

    Returns up to 4 candidate centres ``[(x_px, y_px, score), ...]``, strongest first.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return []
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return []
    s = h / 960.0
    y0, y1 = int(0.36 * h), int(0.74 * h)
    x0, x1 = int(0.16 * w), int(0.72 * w)
    pad = max(16, int(round(24.0 * s)))
    py0, py1 = max(0, y0 - pad), min(h, y1 + pad)
    px0, px1 = max(0, x0 - pad), min(w, x1 + pad)
    crop = frame[py0:py1, px0:px1].astype(np.float32)
    b, g, r = cv2.split(crop)
    lum = 0.30 * r + 0.59 * g + 0.11 * b
    d4_pad = lum - cv2.GaussianBlur(lum, (0, 0), 4.0 * s)
    d10_pad = lum - cv2.GaussianBlur(lum, (0, 0), 10.0 * s)

    oy0, ox0 = y0 - py0, x0 - px0
    ry_h, rx_w = y1 - y0, x1 - x0
    lum_roi = lum[oy0 : oy0 + ry_h, ox0 : ox0 + rx_w]
    d4_roi = d4_pad[oy0 : oy0 + ry_h, ox0 : ox0 + rx_w]
    d10_roi = d10_pad[oy0 : oy0 + ry_h, ox0 : ox0 + rx_w]
    b_roi = b[oy0 : oy0 + ry_h, ox0 : ox0 + rx_w]
    g_roi = g[oy0 : oy0 + ry_h, ox0 : ox0 + rx_w]
    r_roi = r[oy0 : oy0 + ry_h, ox0 : ox0 + rx_w]

    # Optional temporal twinkle difference against the previous stationary LOOT frame
    tdiff_roi: np.ndarray | None = None
    if (
        prev_frame is not None
        and isinstance(prev_frame, np.ndarray)
        and prev_frame.shape == frame.shape
    ):
        prev_crop = prev_frame[y0:y1, x0:x1].astype(np.float32)
        prev_lum = 0.30 * prev_crop[:, :, 2] + 0.59 * prev_crop[:, :, 1] + 0.11 * prev_crop[:, :, 0]
        tdiff_roi = np.abs(lum_roi - prev_lum)

    # Mask out the player's own torso/head/weapon column at screen center (ground at feet y>0.62h stays open)
    avatar_mask = np.ones((ry_h, rx_w), dtype=bool)
    ax0 = max(0, int(0.472 * w) - x0)
    ax1 = min(rx_w, int(0.528 * w) - x0)
    ay0 = max(0, int(0.39 * h) - y0)
    ay1 = min(ry_h, int(0.62 * h) - y0)
    if ax1 > ax0 and ay1 > ay0:
        avatar_mask[ay0:ay1, ax0:ax1] = False

    # Pass A: Floating pale yellow-green-gold loot glow orbs above lootable corpses.
    # Calibrated on live 1.14.2 loot sparkles: BGR ~(71, 145, 139) -> G >= R - 10, G - B >= 32,
    # which rejects sunlit orange/yellow grass (B < 58), rain streaks (G - B < 20), and lamps (R >> G).
    orb_mask = (
        avatar_mask
        & (d10_roi > 42.0)
        & (lum_roi > 116.0)
        & (g_roi >= 128.0)
        & (r_roi >= 118.0)
        & (b_roi >= 58.0)
        & ((r_roi - g_roi) <= 10.0)
        & ((g_roi - r_roi) <= 26.0)
        & ((g_roi - b_roi) >= 32.0)
    ).astype(np.uint8)

    # Pass B: Sharp pinpoint white/pale-gold twinkling star glints (high blue > 85 rejects yellow grass)
    star_mask = (
        avatar_mask
        & (d4_roi > 36.0)
        & (lum_roi > 108.0)
        & (b_roi > 85.0)
    ).astype(np.uint8)

    dots: list[tuple[float, float, float, float, bool]] = []

    n_o, lab_o, stats_o, cent_o = cv2.connectedComponentsWithStats(orb_mask, 8)
    min_orb_area = max(8, int(round(12 * s * s)))
    max_orb_area = max(90, int(round(180 * s * s)))
    for i in range(1, n_o):
        area = int(stats_o[i, cv2.CC_STAT_AREA])
        if min_orb_area <= area <= max_orb_area:
            bx = int(stats_o[i, cv2.CC_STAT_LEFT])
            by = int(stats_o[i, cv2.CC_STAT_TOP])
            bw = int(stats_o[i, cv2.CC_STAT_WIDTH])
            bh = int(stats_o[i, cv2.CC_STAT_HEIGHT])
            if max(bw, bh) > 3.2 * max(1, min(bw, bh)):
                continue
            sub_lab = lab_o[by : by + bh, bx : bx + bw]
            m = sub_lab == i
            dmax = float(d10_roi[by : by + bh, bx : bx + bw][m].max())
            if dmax < 54.0:
                continue
            twinkle_boost = 1.0
            if tdiff_roi is not None:
                tmax = float(tdiff_roi[by : by + bh, bx : bx + bw][m].max())
                if tmax >= 18.0:
                    twinkle_boost = 2.5
            cx, cy = float(cent_o[i][0]) + x0, float(cent_o[i][1]) + y0
            dots.append((cx, cy, dmax * 1.6 * twinkle_boost, float(min(area, 36)), True))

    n_s, lab_s, stats_s, cent_s = cv2.connectedComponentsWithStats(star_mask, 8)
    for i in range(1, n_s):
        area = int(stats_s[i, cv2.CC_STAT_AREA])
        if 1 <= area <= 80:
            bx = int(stats_s[i, cv2.CC_STAT_LEFT])
            by = int(stats_s[i, cv2.CC_STAT_TOP])
            bw = int(stats_s[i, cv2.CC_STAT_WIDTH])
            bh = int(stats_s[i, cv2.CC_STAT_HEIGHT])
            if max(bw, bh) > 3.5 * max(1, min(bw, bh)):
                continue
            sub_lab = lab_s[by : by + bh, bx : bx + bw]
            m = sub_lab == i
            dmax = float(d4_roi[by : by + bh, bx : bx + bw][m].max())
            twinkle_boost = 1.0
            if tdiff_roi is not None:
                tmax = float(tdiff_roi[by : by + bh, bx : bx + bw][m].max())
                if tmax >= 18.0:
                    twinkle_boost = 2.2
            cx, cy = float(cent_s[i][0]) + x0, float(cent_s[i][1]) + y0
            dots.append((cx, cy, dmax * twinkle_boost, float(min(area, 12)), False))

    if not dots:
        return []
    if len(dots) > 320:
        dots.sort(key=lambda t: -t[2] * t[3])
        dots = dots[:320]

    # Glints belonging to one corpse sit within a ~62 px (scaled) cloud: merge them so the
    # candidate is the middle of the cloud, not one twinkling dot at its rim.
    radius = 62.0 * s
    dots.sort(key=lambda t: -t[2] * t[3])
    clusters: list[list] = []
    for x, y, d, a, is_orb in dots:
        wt = d * a
        for c in clusters:
            cx, cy = c[0] / c[2], c[1] / c[2]
            if (cx - x) ** 2 + (cy - y) ** 2 <= radius * radius:
                c[0] += x * wt
                c[1] += y * wt
                c[2] += wt
                c[3] += 1.0
                c[4] = max(c[4], d)
                c[5] = c[5] or is_orb
                break
        else:
            if len(clusters) < 24:
                clusters.append([x * wt, y * wt, wt, 1.0, d, is_orb])
    out: list[tuple[float, float, float, bool]] = []
    for sx, sy, wt, cnt, maxd, has_orb in clusters:
        if not has_orb and cnt < 2.0 and maxd < 60.0:
            continue
        # Floating loot glow orbs hover slightly above the corpse back -> bias click +14px*s down
        cy_out = sy / wt + (14.0 * s if has_orb else 0.0)
        out.append((sx / wt, cy_out, wt, has_orb))
    out.sort(key=lambda t: (-int(t[3]), -t[2]))
    return [(round(x, 1), round(y, 1), round(sc, 1)) for x, y, sc, _ in out[:4]]
