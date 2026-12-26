"""Self-supervised 2D Outdoor Minimap Semantic Reader & Local Navigator (<2.5 ms/frame).

Why this exists:
  In WoW Classic, the top-right minimap is a distortion-free 2D top-down orthographic map
  showing ~40 yards in every direction around the player: roads, valleys, buildings, cliffs,
  and water. Previously, outdoor navigation threw away 100% of this map except for the player
  arrow, forcing the bot to discover every cliff, building, and lake by walking face-first into it.

How it works (zero hardcoded biome colors, zero memory reads, PC & J1900 safe):
  1. Extracts the normalized 153x153 circular outdoor minimap patch (reusing the exact WoW
     1.12 circle geometry & UI-tooltip occlusion rejection from `indoor_slam.py`).
  2. Computes an 8-channel biome-normalized appearance tensor across the disc (relative Lab
     L/a/b vs disc median, saturation, smoothed Sobel edge magnitude, local texture std,
     morphological dark-ridge black-hat, and smooth water cue).
  3. Builds a zero-shot structural obstacle prior from local similarity to the player's
     immediate standing ring (r=13..22 px) + ridge/wall edges + water + dark void.
  4. Online self-supervised per-zone L2-SGD classifier (`ZoneMinimapModel`):
       - Walked terrain behind the player (verified GPS displacement) -> label 0.0 (walkable).
       - Blocked terrain directly ahead on physical wall/cliff/water contact -> label 1.0.
     Within a few seconds of entering ANY brand-new biome (Tirisfal, Barrens, Dun Morogh,
     Elwynn, etc.), it learns that zone's exact top-down road/grass vs cliff/roof/water look.
  5. Casts 36 compass rays (10 deg steps, 3px body-clearance beam) to measure 360-deg free
     range (up to ~38 yd), projects forward 9-sector minimap risks aligned with `cur_heading`,
     and runs a 51x51 2D Dijkstra detour check when the direct ray to a goal is blocked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .tirisfal_route import angle_diff_deg, dist_yards
from .visual_obstacle import SECTOR_ANGLES_DEG

_PATCH_SZ = 153
_HALF = _PATCH_SZ // 2  # 76
_INNER_R = 70
_GRID_SZ = 51  # 3x downsampled Dijkstra grid (~1.73 yd/cell)
_GRID_HALF = _GRID_SZ // 2  # 25
_DEFAULT_PX_PER_YD = 1.73
_FEAT_DIM = 8
_NUM_RAYS = 36

_YY, _XX = np.ogrid[:_PATCH_SZ, :_PATCH_SZ]
_R2 = (_XX - _HALF) ** 2 + (_YY - _HALF) ** 2
_IN_CIRC = _R2 <= _INNER_R ** 2
_STAND_RING = (_R2 >= 13 ** 2) & (_R2 <= 22 ** 2)
_TERRAIN_RING = (_R2 >= 20 ** 2) & (_R2 <= 66 ** 2)
_ARROW_EX = _R2 <= 10 ** 2
_K_BH9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_K_OPEN3 = np.ones((3, 3), dtype=np.uint8)

# Precomputed 36 compass ray sample coordinates (r = 10..66 px, 2px stride -> 29 samples/ray)
_RAY_RADII = np.arange(10, 67, 2, dtype=np.float32)  # (29,)
_RAY_ANGLES_DEG = tuple(float(i * 10) for i in range(_NUM_RAYS))
_RAY_SIN = np.array([math.sin(math.radians(a)) for a in _RAY_ANGLES_DEG], dtype=np.float32)
_RAY_COS = np.array([math.cos(math.radians(a)) for a in _RAY_ANGLES_DEG], dtype=np.float32)
# Center + left/right 2px lateral beam offsets for avatar body clearance
_RAY_XS_C = np.clip(np.round(_HALF + _RAY_SIN[:, None] * _RAY_RADII[None, :]).astype(np.int32), 0, _PATCH_SZ - 1)
_RAY_YS_C = np.clip(np.round(_HALF - _RAY_COS[:, None] * _RAY_RADII[None, :]).astype(np.int32), 0, _PATCH_SZ - 1)
_RAY_XS_L = np.clip(np.round(_HALF + _RAY_SIN[:, None] * _RAY_RADII[None, :] - _RAY_COS[:, None] * 2.0).astype(np.int32), 0, _PATCH_SZ - 1)
_RAY_YS_L = np.clip(np.round(_HALF - _RAY_COS[:, None] * _RAY_RADII[None, :] - _RAY_SIN[:, None] * 2.0).astype(np.int32), 0, _PATCH_SZ - 1)
_RAY_XS_R = np.clip(np.round(_HALF + _RAY_SIN[:, None] * _RAY_RADII[None, :] + _RAY_COS[:, None] * 2.0).astype(np.int32), 0, _PATCH_SZ - 1)
_RAY_YS_R = np.clip(np.round(_HALF - _RAY_COS[:, None] * _RAY_RADII[None, :] + _RAY_SIN[:, None] * 2.0).astype(np.int32), 0, _PATCH_SZ - 1)


@dataclass(frozen=True)
class MinimapNavScan:
    """Per-frame 360-deg top-down outdoor minimap passability & detour scan."""

    valid: bool
    is_outdoor: bool
    occluded: bool
    ray_clear_yd: tuple[float, ...] = ()  # 36 compass rays (0..350 deg, step 10)
    ray_near_risk: tuple[float, ...] = ()  # 36 rays average obstacle risk in 6..18 yd
    ray_mid_risk: tuple[float, ...] = ()  # 36 rays average obstacle risk in 18..36 yd
    forward_sector_risks: tuple[float, ...] = ()  # 9 sectors aligned with cur_heading + SECTOR_ANGLES_DEG
    goal_clear_yd: float = 0.0
    goal_blocked: bool = False
    suggested_bearing_deg: float | None = None
    best_open_bearing_deg: float | None = None
    px_per_yd: float = _DEFAULT_PX_PER_YD
    model_ready: bool = False
    elapsed_ms: float = 0.0


_INVALID_SCAN = MinimapNavScan(valid=False, is_outdoor=False, occluded=False)


@dataclass
class ZoneMinimapModel:
    """Lightweight online L2-regularized logistic classifier for one map zone (<0.1 ms)."""

    weights: list[float] = field(default_factory=lambda: [0.0] * _FEAT_DIM)
    bias: float = 0.0
    pos_count: int = 0  # confirmed blocked terrain samples
    neg_count: int = 0  # confirmed walkable terrain samples
    updated_at: float = 0.0
    _buf_x: list[list[float]] = field(default_factory=list, repr=False)
    _buf_y: list[float] = field(default_factory=list, repr=False)

    @property
    def ready(self) -> bool:
        return self.pos_count >= 3 and self.neg_count >= 3

    def update(self, feat: np.ndarray, label: float, *, lr: float = 0.32, l2: float = 0.06, weight: float = 1.0) -> float:
        x = np.clip(np.asarray(feat, dtype=np.float32).reshape(_FEAT_DIM), -4.0, 4.0)
        y = 1.0 if float(label) >= 0.5 else 0.0
        self._buf_x.append([float(v) for v in x])
        self._buf_y.append(y)
        if len(self._buf_x) > 64:
            self._buf_x = self._buf_x[-64:]
            self._buf_y = self._buf_y[-64:]

        w = np.asarray(self.weights, dtype=np.float32)
        b = float(self.bias)
        if (
            self.pos_count + int(y >= 0.5) >= 2
            and self.neg_count + int(y < 0.5) >= 2
            and len(self._buf_x) >= 4
            and any(v >= 0.5 for v in self._buf_y)
            and any(v < 0.5 for v in self._buf_y)
        ):
            # Fast balanced replay refinement (10 vectorized steps on <=64x8 -> <0.08 ms)
            Xb = np.asarray(self._buf_x, dtype=np.float32)
            yb = np.asarray(self._buf_y, dtype=np.float32)
            n_pos = max(1.0, float((yb >= 0.5).sum()))
            n_neg = max(1.0, float((yb < 0.5).sum()))
            sw = np.where(yb >= 0.5, 0.5 / n_pos, 0.5 / n_neg).astype(np.float32)
            for _ in range(12):
                logits = np.clip(Xb @ w + b, -12.0, 12.0)
                preds = 1.0 / (1.0 + np.exp(-logits))
                err = (preds - yb) * sw
                w = w - 0.85 * (Xb.T @ err + l2 * w)
                b = float(max(-3.5, min(3.5, b - 0.85 * float(err.sum()))))
        else:
            logit = float(np.clip(float(x @ w) + b, -12.0, 12.0))
            prob = 1.0 / (1.0 + math.exp(-logit))
            err_s = (prob - y) * max(0.25, min(2.5, float(weight)))
            w = w - lr * (err_s * x + l2 * w)
            b = float(max(-3.5, min(3.5, b - lr * err_s)))
        wn = float(np.linalg.norm(w))
        if wn > 5.0:
            w = w * (5.0 / wn)
        self.weights = [round(float(v), 5) for v in w]
        self.bias = round(b, 5)
        if y >= 0.5:
            self.pos_count += 1
        else:
            self.neg_count += 1
        self.updated_at = time.time()
        logit2 = float(np.clip(float(x @ w) + b, -12.0, 12.0))
        return 1.0 / (1.0 + math.exp(-logit2))

    def predict_map(self, feat_map: np.ndarray) -> np.ndarray:
        """Vectorized obstacle probability map for `(H, W, 8)` feature tensor."""
        w = np.asarray(self.weights, dtype=np.float32)
        logits = np.clip(np.tensordot(feat_map, w, axes=([-1], [0])) + float(self.bias), -12.0, 12.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def _extract_outdoor_patch(frame: np.ndarray | None) -> tuple[np.ndarray | None, bool, bool]:
    """Crop & normalize the 153x153 minimap disc. Returns `(bgr_patch, is_outdoor, occluded)`."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None, False, False
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return None, False, False
    s = h / 960.0
    cx = int(round(w - 110 * s))
    cy = int(round(116 * s))
    rad = max(32, int(round(76 * s)))
    # Auto-align to actual circular minimap bezel when aspect ratio / UI scale shifts it (e.g. 16:9)
    from .lamp_state import locate_minimap_circle

    circ = locate_minimap_circle(frame)
    if circ is not None:
        mm_cx, mm_cy, mm_r = circ
        if mm_r >= 32.0 and (math.hypot(mm_cx - cx, mm_cy - cy) >= 6.0 or abs(mm_r - rad) >= 8.0):
            cx, cy, rad = int(round(mm_cx)), int(round(mm_cy)), max(32, int(round(mm_r)))
    y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
    x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
    patch = frame[y0:y1, x0:x1]
    if patch.shape[0] < 32 or patch.shape[1] < 32:
        return None, False, False
    norm = cv2.resize(patch, (_PATCH_SZ, _PATCH_SZ), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(norm)
    bi, ri = b.astype(np.int16), r.astype(np.int16)

    # Reject rectangular dark-blue UI tooltips over the minimap
    h_edge = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    long_h = int(((np.abs(h_edge) > 65.0).sum(axis=1) > _PATCH_SZ * 0.44).sum())
    blue_box = float(((bi - ri > 8) & (gray < 55) & _IN_CIRC).mean())
    if long_h >= 2 and blue_box > 0.04:
        return None, False, True

    # Reject uniform/blank synthetic placeholder minimaps (check outer terrain ring r=20..66px,
    # strictly outside the r<=18px player arrow tip so an arrow on a solid disc is never mistaken
    # for real outdoor terrain!).
    if float(gray[_TERRAIN_RING].std()) < 4.5:
        return None, False, False

    void_frac = float(((gray < 18) & (np.maximum(np.maximum(b, g), r) < 22))[_IN_CIRC].mean())
    if void_frac >= 0.45:
        return None, False, False  # indoor minimap is owned by IndoorMinimapSLAM
    return norm, True, False


def _compute_minimap_features_and_prior(patch_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(153, 153, 8)` biome-relative features, `(153, 153)` zero-shot prior risk, and gray."""
    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)

    # Disc median & adaptive contrast spread (excludes bright center player arrow & outside corners)
    valid_disc = _IN_CIRC & (~_ARROW_EX) & (gray >= 16)
    if int(valid_disc.sum()) < 200:
        valid_disc = _IN_CIRC
    med_l = float(np.median(lab[:, :, 0][valid_disc]))
    med_a = float(np.median(lab[:, :, 1][valid_disc]))
    med_b = float(np.median(lab[:, :, 2][valid_disc]))
    std_l = max(8.0, float(np.std(lab[:, :, 0][valid_disc])))
    std_a = max(4.0, float(np.std(lab[:, :, 1][valid_disc])))
    std_b = max(4.0, float(np.std(lab[:, :, 2][valid_disc])))

    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.GaussianBlur(np.hypot(gx, gy), (3, 3), 0.0)
    grad_ref = max(16.0, float(np.percentile(grad[valid_disc], 75)))

    # Local 5x5 luminance std
    mu = cv2.blur(gray_f, (5, 5))
    mu2 = cv2.blur(gray_f * gray_f, (5, 5))
    loc_std = np.sqrt(np.maximum(0.0, mu2 - mu * mu))
    loc_ref = max(8.0, float(np.percentile(loc_std[valid_disc], 75)))

    # Dark ridge / cliff contour / roof outline response via morphological black-hat
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _K_BH9).astype(np.float32)
    bh_ref = max(6.0, float(np.percentile(bh[valid_disc], 80)))

    # Smooth cool-blue water indicator (pure blue in CIELAB has b << 114 and a up to ~146)
    water = ((lab[:, :, 2] < 114.0) & (lab[:, :, 1] < 148.0) & (grad < 28.0) & (gray >= 24)).astype(np.float32)

    feats = np.empty((_PATCH_SZ, _PATCH_SZ, _FEAT_DIM), dtype=np.float32)
    feats[:, :, 0] = np.clip((lab[:, :, 0] - med_l) / (std_l * 1.5), -3.0, 3.0)
    feats[:, :, 1] = np.clip((lab[:, :, 1] - med_a) / (std_a * 1.5), -3.0, 3.0)
    feats[:, :, 2] = np.clip((lab[:, :, 2] - med_b) / (std_b * 1.5), -3.0, 3.0)
    feats[:, :, 3] = hsv[:, :, 1] / 255.0
    feats[:, :, 4] = np.clip(grad / (grad_ref * 1.5), 0.0, 3.0)
    feats[:, :, 5] = np.clip(loc_std / (loc_ref * 1.5), 0.0, 3.0)
    feats[:, :, 6] = np.clip(bh / (bh_ref * 1.8), 0.0, 3.0)
    feats[:, :, 7] = water

    # Zero-shot structural prior (adaptive to the minimap's own contrast distribution):
    # Compare every disc pixel against the terrain immediately surrounding the player's feet
    # (`_STAND_RING`, r=13..22px). Whatever palette/biome the player stands on is treated as
    # locally walkable baseline; stark relative departures combined with ridge/wall edges,
    # dark void/fog, or water raise obstacle risk.
    ring_ok = _STAND_RING & (gray >= 18) & (grad < grad_ref * 1.8)
    if int(ring_ok.sum()) < 40:
        ring_ok = _STAND_RING
    st_l = float(np.median(lab[:, :, 0][ring_ok]))
    st_a = float(np.median(lab[:, :, 1][ring_ok]))
    st_b = float(np.median(lab[:, :, 2][ring_ok]))

    d_stand_z = (
        np.abs(lab[:, :, 0] - st_l) / (std_l * 1.4) * 0.55
        + np.abs(lab[:, :, 1] - st_a) / (std_a * 1.4) * 0.90
        + np.abs(lab[:, :, 2] - st_b) / (std_b * 1.4) * 0.90
    )
    ridge_risk = (
        np.clip((grad - grad_ref * 1.15) / (grad_ref * 1.35), 0.0, 1.0) * 0.55
        + np.clip((bh - bh_ref * 1.10) / (bh_ref * 1.60), 0.0, 1.0) * 0.45
    )
    depart_risk = np.clip((d_stand_z - 1.15) / 1.85, 0.0, 1.0)
    dark_cliff = (
        np.clip((st_l - lab[:, :, 0] - std_l * 0.75) / (std_l * 1.5), 0.0, 1.0)
        * np.clip((grad / grad_ref + bh / bh_ref) * 0.5, 0.0, 1.0)
    )
    void_risk = (gray < 18).astype(np.float32) * 0.92
    water_risk = water * 0.85

    prior = np.maximum.reduce([
        0.58 * depart_risk + 0.42 * ridge_risk,
        0.82 * dark_cliff,
        0.78 * ridge_risk,
        void_risk,
        water_risk,
    ])
    # Mask out bright minimap UI blips (yellow dots/arrows, grey player arrow) so they aren't walls
    bright_blip = (hsv[:, :, 2] > 215.0) & (hsv[:, :, 1] > 140.0)
    prior[bright_blip | _ARROW_EX] = 0.0
    prior[~_IN_CIRC] = 1.0
    prior = np.clip(cv2.GaussianBlur(prior.astype(np.float32), (3, 3), 0.0), 0.0, 1.0)
    return feats, prior, gray


def _dijkstra_detour_bearing(
    prob_map: np.ndarray,
    goal_bearing_deg: float,
    px_per_yd: float,
) -> float | None:
    """Fast 51x51 2D Dijkstra on the top-down minimap to route around buildings/cliffs/water."""
    small = cv2.resize(prob_map, (_GRID_SZ, _GRID_SZ), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:_GRID_SZ, :_GRID_SZ]
    in_g = (xx - _GRID_HALF) ** 2 + (yy - _GRID_HALF) ** 2 <= (_GRID_HALF - 2) ** 2

    # Pick target ring cell along goal_bearing_deg near r=20 (~34 yd)
    rad = math.radians(goal_bearing_deg)
    gx = int(round(_GRID_HALF + math.sin(rad) * 20.0))
    gy = int(round(_GRID_HALF - math.cos(rad) * 20.0))
    gx = max(2, min(_GRID_SZ - 3, gx))
    gy = max(2, min(_GRID_SZ - 3, gy))

    # If the exact goal rim cell is inside a mountain/building, snap to nearest passable rim neighbor
    if small[gy, gx] >= 0.72:
        best_g: tuple[float, int, int] | None = None
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                ny, nx = gy + dy, gx + dx
                if 2 <= ny < _GRID_SZ - 2 and 2 <= nx < _GRID_SZ - 2 and in_g[ny, nx]:
                    c = float(small[ny, nx]) + 0.05 * math.hypot(dx, dy)
                    if small[ny, nx] < 0.68 and (best_g is None or c < best_g[0]):
                        best_g = (c, nx, ny)
        if best_g is None:
            return None
        gx, gy = best_g[1], best_g[2]

    start = (_GRID_HALF, _GRID_HALF)
    goal = (gx, gy)
    dist: dict[tuple[int, int], float] = {start: 0.0}
    prev: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, int, int]] = [(0.0, start[0], start[1])]
    dirs = (
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
    )

    found = False
    while pq:
        d_cur, cx, cy = heapq.heappop(pq)
        if d_cur > dist.get((cx, cy), 1e9):
            continue
        if (cx, cy) == goal:
            found = True
            break
        for dx, dy, step_len in dirs:
            nx, ny = cx + dx, cy + dy
            if not (1 <= nx < _GRID_SZ - 1 and 1 <= ny < _GRID_SZ - 1) or not in_g[ny, nx]:
                continue
            p = float(small[ny, nx])
            if p >= 0.80:
                continue
            # Strongly penalize high-risk terrain so path curves cleanly along roads/valleys
            cost = step_len * (1.0 + 7.5 * (p ** 2))
            nd = d_cur + cost
            if nd < dist.get((nx, ny), 1e9):
                dist[(nx, ny)] = nd
                prev[(nx, ny)] = (cx, cy)
                heapq.heappush(pq, (nd, nx, ny))
    if not found:
        return None

    # Reconstruct path and aim ~6-9 cells (~10-15 yd) ahead along the optimal 2D detour
    path: list[tuple[int, int]] = []
    cur = goal
    while cur != start:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    if not path:
        return None
    look_idx = min(len(path) - 1, max(3, int(round(10.0 * px_per_yd / 3.0))))
    tx, ty = path[look_idx]
    ddx = float(tx - _GRID_HALF)
    ddy = float(ty - _GRID_HALF)
    if math.hypot(ddx, ddy) < 1.0:
        return None
    return round((math.degrees(math.atan2(ddx, -ddy)) + 360.0) % 360.0, 1)


class OutdoorMinimapNavigator:
    """Online self-supervised 2D outdoor minimap reader, learner, and local route advisor."""

    def __init__(self, models: dict[int, ZoneMinimapModel] | None = None) -> None:
        self.models: dict[int, ZoneMinimapModel] = dict(models) if models else {}
        self.px_per_yd: float = _DEFAULT_PX_PER_YD
        self.dirty: bool = False
        self.updates: int = 0
        self.last_scan: MinimapNavScan = _INVALID_SCAN
        self._last_feats: np.ndarray | None = None
        self._last_gray: np.ndarray | None = None
        self._last_zone: int = 0
        self._last_pos: tuple[float, float] | None = None
        self._last_at: float = -100.0
        # Cumulative walk anchor: scan() is called at ~4.5 Hz (~1.5 yd/tick on foot), so single-tick
        # displacement (~3 px) can never clear the r_b >= 11 px player-arrow exclusion zone. Anchoring
        # across ~1s of verified travel lets walkable samples accumulate cleanly on foot.
        self._walk_anchor: tuple[int, tuple[float, float], float, np.ndarray | None] | None = None
        self._last_learn_pos: tuple[int, float, float, int] | None = None
        self._last_learn_at: float = -100.0

    def reset_temporal(self) -> None:
        self._last_feats = None
        self._last_gray = None
        self._last_pos = None
        self._walk_anchor = None

    def get_zone_model(self, zone_hash: int) -> ZoneMinimapModel:
        zh = int(zone_hash)
        m = self.models.get(zh)
        if m is None:
            m = ZoneMinimapModel()
            self.models[zh] = m
        return m

    def scan(
        self,
        frame: np.ndarray | None,
        *,
        zone_hash: int = 0,
        cur_heading_deg: float | None = None,
        goal_bearing_deg: float | None = None,
        pos: tuple[float, float] | None = None,
        aspect: tuple[float, float] = (36.0, 24.0),
        now: float = 0.0,
        allow_walk_learn: bool = False,
    ) -> MinimapNavScan:
        """Analyze live outdoor minimap, self-learn from verified motion, and return 360-deg scan."""
        t0 = time.perf_counter()
        patch, is_outdoor, occluded = _extract_outdoor_patch(frame)
        if patch is None or not is_outdoor:
            self.last_scan = MinimapNavScan(valid=False, is_outdoor=is_outdoor, occluded=occluded)
            return self.last_scan

        feats, prior, gray = _compute_minimap_features_and_prior(patch)

        # Online scale calibration & self-supervised walkable learning from verified GPS travel.
        # Accumulate travel from `_walk_anchor` so 4.5 Hz live ticks (~1.5 yd/tick) smoothly
        # build up to >= 11 px (~6 yd) behind the player arrow instead of resetting every 0.22 s.
        if pos is not None and zone_hash:
            zh = int(zone_hash)
            if (
                self._walk_anchor is None
                or self._walk_anchor[0] != zh
                or (now - self._walk_anchor[2]) < 0.0
                or (now - self._walk_anchor[2]) > 6.5
            ):
                self._walk_anchor = (zh, pos, now, gray)
            else:
                _, a_pos, a_at, a_gray = self._walk_anchor
                dt_a = now - a_at
                dx_yd = (pos[0] - a_pos[0]) * aspect[0]
                dy_yd = (pos[1] - a_pos[1]) * aspect[1]
                moved_yd = math.hypot(dx_yd, dy_yd)
                if moved_yd > 26.0:
                    self._walk_anchor = (zh, pos, now, gray)
                elif dt_a >= 0.15 and moved_yd >= 1.8:
                    if moved_yd <= 14.0 and dt_a <= 3.0 and a_gray is not None:
                        try:
                            w_prev = a_gray[18:135, 18:135].astype(np.float32)
                            w_cur = gray[18:135, 18:135].astype(np.float32)
                            (sx_px, sy_px), resp = cv2.phaseCorrelate(w_prev, w_cur)
                            shift_px = math.hypot(sx_px, sy_px)
                            if resp >= 0.25 and 1.5 <= shift_px <= 35.0:
                                est_scale = shift_px / moved_yd
                                if 0.9 <= est_scale <= 3.2:
                                    self.px_per_yd = round(0.85 * self.px_per_yd + 0.15 * est_scale, 3)
                        except cv2.error:
                            pass
                    bx = int(round(_HALF - dx_yd * self.px_per_yd))
                    by = int(round(_HALF - dy_yd * self.px_per_yd))
                    r_b = math.hypot(bx - _HALF, by - _HALF)
                    if r_b >= 11.0:
                        if allow_walk_learn and r_b <= _INNER_R - 4 and 3 <= bx < _PATCH_SZ - 3 and 3 <= by < _PATCH_SZ - 3:
                            sample_feat = feats[by - 2 : by + 3, bx - 2 : bx + 3].mean(axis=(0, 1))
                            self._learn_sample(zh, pos, sample_feat, 0.0, now)
                        self._walk_anchor = (zh, pos, now, gray)
        else:
            self._walk_anchor = None

        self._last_feats = feats
        self._last_gray = gray
        self._last_zone = int(zone_hash)
        self._last_pos = pos
        self._last_at = now

        model = self.models.get(int(zone_hash)) if zone_hash else None
        model_ready = bool(model is not None and model.ready)
        if model_ready and model is not None:
            learned = model.predict_map(feats)
            prob_map = np.clip(np.maximum(0.85 * learned + 0.15 * prior, 0.75 * prior), 0.0, 1.0)
            prob_map[_ARROW_EX] = 0.0
            prob_map[~_IN_CIRC] = 1.0
        else:
            prob_map = prior

        # Vectorized 36-ray beam clearance (max across center/left/right 2px beam for avatar width)
        beam = np.maximum.reduce([
            prob_map[_RAY_YS_C, _RAY_XS_C],
            prob_map[_RAY_YS_L, _RAY_XS_L],
            prob_map[_RAY_YS_R, _RAY_XS_R],
        ])  # (36, 29)

        # Near (r=10..30 px -> ~6..17 yd) and mid (r=30..62 px -> ~17..36 yd) average risk per ray
        near_risks = tuple(round(float(v), 3) for v in beam[:, :11].mean(axis=1))
        mid_risks = tuple(round(float(v), 3) for v in beam[:, 11:27].mean(axis=1))

        # Clearance distance per ray: first sample where 2 consecutive points >= 0.56 (rejects 1px noise)
        hit_mask = beam >= 0.56
        hit_pair = hit_mask[:, :-1] & hit_mask[:, 1:]
        inv_scale = 1.0 / max(0.8, self.px_per_yd)
        clear_yd_list: list[float] = []
        for ri in range(_NUM_RAYS):
            hits = np.flatnonzero(hit_pair[ri])
            if hits.size > 0:
                px_dist = float(_RAY_RADII[int(hits[0])])
            else:
                px_dist = float(_RAY_RADII[-1])
            clear_yd_list.append(round(px_dist * inv_scale, 1))
        ray_clear_yd = tuple(clear_yd_list)

        # Project 360-deg rays onto the 9 forward camera sectors aligned with cur_heading_deg
        fwd_risks: tuple[float, ...] = ()
        if cur_heading_deg is not None:
            f_list: list[float] = []
            for rel_deg in SECTOR_ANGLES_DEG:
                comp = (float(cur_heading_deg) + rel_deg) % 360.0
                idx = int(round(comp / 10.0)) % _NUM_RAYS
                # Blend near-range (dominant) + mid-range anticipation
                r_val = 0.72 * near_risks[idx] + 0.28 * mid_risks[idx]
                f_list.append(round(min(1.0, max(0.0, r_val)), 3))
            fwd_risks = tuple(f_list)

        # Best overall open bearing on the minimap (prefer longest clearance + low near risk)
        best_ri = max(range(_NUM_RAYS), key=lambda i: (ray_clear_yd[i], -near_risks[i]))
        best_open = _RAY_ANGLES_DEG[best_ri]

        goal_clear = 0.0
        goal_blocked = False
        suggested: float | None = None
        if goal_bearing_deg is not None:
            gi = int(round((float(goal_bearing_deg) % 360.0) / 10.0)) % _NUM_RAYS
            # Check narrow cone (+-10 deg) around desired goal bearing
            cone_idx = ((gi - 1) % _NUM_RAYS, gi, (gi + 1) % _NUM_RAYS)
            goal_clear = min(ray_clear_yd[k] for k in cone_idx)
            goal_blocked = goal_clear < 15.0 or near_risks[gi] >= 0.54
            if goal_blocked:
                suggested = _dijkstra_detour_bearing(prob_map, float(goal_bearing_deg), self.px_per_yd)
                if suggested is None:
                    # Fallback: pick clearest ray within +-110 deg of goal
                    cands = [
                        i for i in range(_NUM_RAYS)
                        if abs(angle_diff_deg(float(goal_bearing_deg), _RAY_ANGLES_DEG[i])) <= 115.0
                    ]
                    if cands:
                        pick = max(
                            cands,
                            key=lambda i: ray_clear_yd[i] - 0.06 * abs(angle_diff_deg(float(goal_bearing_deg), _RAY_ANGLES_DEG[i])),
                        )
                        if ray_clear_yd[pick] >= goal_clear + 4.0:
                            suggested = _RAY_ANGLES_DEG[pick]

        elapsed = (time.perf_counter() - t0) * 1000.0
        self.last_scan = MinimapNavScan(
            valid=True,
            is_outdoor=True,
            occluded=False,
            ray_clear_yd=ray_clear_yd,
            ray_near_risk=near_risks,
            ray_mid_risk=mid_risks,
            forward_sector_risks=fwd_risks,
            goal_clear_yd=round(goal_clear, 1),
            goal_blocked=goal_blocked,
            suggested_bearing_deg=suggested,
            best_open_bearing_deg=best_open,
            px_per_yd=self.px_per_yd,
            model_ready=model_ready,
            elapsed_ms=round(elapsed, 2),
        )
        return self.last_scan

    def record_blocked_ahead(
        self,
        zone_hash: int,
        pos: tuple[float, float],
        heading_deg: float | None,
        now: float,
        *,
        dist_ahead_yd: float = 7.5,
    ) -> bool:
        """Teach this zone's minimap model that terrain directly ahead along `heading_deg` is blocked."""
        if (
            not zone_hash
            or heading_deg is None
            or self._last_feats is None
            or self._last_zone != int(zone_hash)
            or (now - self._last_at) > 2.5
        ):
            return False
        rad = math.radians(float(heading_deg))
        r_px = max(11.0, min(22.0, float(dist_ahead_yd) * self.px_per_yd))
        ax = int(round(_HALF + math.sin(rad) * r_px))
        ay = int(round(_HALF - math.cos(rad) * r_px))
        if not (3 <= ax < _PATCH_SZ - 3 and 3 <= ay < _PATCH_SZ - 3):
            return False
        sample_feat = self._last_feats[ay - 2 : ay + 3, ax - 2 : ax + 3].mean(axis=(0, 1))
        return self._learn_sample(zone_hash, pos, sample_feat, 1.0, now, weight=1.35)

    def _learn_sample(
        self,
        zone_hash: int,
        pos: tuple[float, float],
        feat: np.ndarray,
        label: float,
        now: float,
        *,
        weight: float = 1.0,
    ) -> bool:
        lbl_int = 1 if float(label) >= 0.5 else 0
        if self._last_learn_pos is not None:
            lz, lx, ly, ll = self._last_learn_pos
            if (
                lz == int(zone_hash)
                and ll == lbl_int
                and (now - self._last_learn_at) < 4.5
                and dist_yards(lx, ly, pos[0], pos[1], zone_hash=int(zone_hash)) < 2.2
            ):
                return False
        model = self.get_zone_model(zone_hash)
        model.update(feat, float(lbl_int), weight=weight)
        self.dirty = True
        self.updates += 1
        self._last_learn_pos = (int(zone_hash), float(pos[0]), float(pos[1]), lbl_int)
        self._last_learn_at = now
        return True

    def dump(self) -> dict[str, Any]:
        return {
            "version": 1,
            "px_per_yd": round(self.px_per_yd, 3),
            "zones": {
                str(zh): {
                    "weights": m.weights,
                    "bias": m.bias,
                    "pos_count": m.pos_count,
                    "neg_count": m.neg_count,
                    "updated_at": m.updated_at,
                }
                for zh, m in self.models.items()
                if m.pos_count + m.neg_count > 0
            },
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(self.dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        self.dirty = False

    @classmethod
    def load(cls, path: str | Path) -> "OutdoorMinimapNavigator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        models: dict[int, ZoneMinimapModel] = {}
        for k, row in (data.get("zones") or {}).items():
            if not isinstance(row, dict):
                continue
            w = row.get("weights")
            if not isinstance(w, list) or len(w) != _FEAT_DIM:
                continue
            try:
                models[int(k)] = ZoneMinimapModel(
                    weights=[float(v) for v in w],
                    bias=float(row.get("bias", 0.0)),
                    pos_count=int(row.get("pos_count", 0)),
                    neg_count=int(row.get("neg_count", 0)),
                    updated_at=float(row.get("updated_at", 0.0)),
                )
            except (TypeError, ValueError):
                continue
        nav = cls(models=models)
        px = float(data.get("px_per_yd", _DEFAULT_PX_PER_YD) or _DEFAULT_PX_PER_YD)
        if 0.9 <= px <= 3.2:
            nav.px_per_yd = px
        return nav
