"""100% Pure-Vision Perception Engine (zero addons, zero memory reads, zero game hacks).

Designed to work identically on:
  - Desktop screen capture (dxcam / mss)
  - USB camera / capture card pointing at a monitor (J1900 deployment)
  - 3D third/first-person games, 2D/isometric RPGs, and general desktop apps

CPU budget: ~2–5 ms per frame on 160x90 optical flow + 64x36 fingerprint.
"""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np

from .contracts import (
    CorridorMetrics,
    FramePacket,
    MotionMetrics,
    VisualFingerprint,
    VisualObservation,
)

# Downscaled working resolutions (fast on J1900 CPU and invariant to 720p/1080p/1440p)
_FLOW_W, _FLOW_H = 160, 90
_FP_W, _FP_H = 64, 36
# Yaw is measured at 2x the flow resolution: a keyboard turn moves the view tens of pixels
# per tick, and sparse feature matching needs room to survive that displacement.
_YAW_W, _YAW_H = 320, 180
_YAW_CHANGE_FLOOR = 0.004   # mean |frame diff| below this = scene is static, no turn to measure
_CAM_HFOV_DEG = 75.0        # nominal horizontal FOV used to convert feature shift into rotation degrees
_YAW_MIN_COUNT = 6
_YAW_MIN_SIGN_FRAC = 0.75   # true rotation moves every match the same way; walking splits signs
_YAW_MAG_QUANTILE = 20.0    # far background gives the least parallax-inflated rotation magnitude
_YAW_MIN_VOTE_DEG = 0.5
_YAW_MAX_VOTE_DEG = 55.0
_YAW_MAX_TRUST_DEG = _CAM_HFOV_DEG * 0.45  # beyond this the two views share too little to verify a rotation
_YAW_VERIFY_MAX_RATIO = 0.90  # warped far-band residual must drop to <=90% of the unwarped residual


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def compute_fingerprint(frame: np.ndarray) -> VisualFingerprint:
    """Compute a 48-dim L2-normalized visual signature + 64-bit dhash.

    Uses zero-mean normalized spatial luminance (lighting invariant), gradient
    orientation energy (structure/doorway/wall layout), and coarse HSV color
    buckets so it tolerates USB camera brightness shifts and resolution changes.
    """
    small = cv2.resize(frame, (_FP_W, _FP_H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 1) 6x4 = 24 spatial structure blocks (z-scored -> illumination invariant)
    grid = cv2.resize(gray, (6, 4), interpolation=cv2.INTER_AREA).reshape(-1)
    grid = (grid - float(grid.mean())) / (float(grid.std()) + 12.0)

    # 2) 4x3 = 12 edge-energy blocks (captures walls, doorways, railings, UI boxes)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_grid = cv2.resize(mag, (4, 3), interpolation=cv2.INTER_AREA).reshape(-1)
    edge_grid = edge_grid / (float(edge_grid.mean()) + 15.0) - 1.0

    # 3) 12 coarse HSV color/saturation histogram bins (tolerates white-balance drift)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Only weight pixels with non-trivial saturation for hue histogram
    sat_mask = (hsv[:, :, 1] > 35).astype(np.uint8)
    h_hist = cv2.calcHist([hsv], [0], sat_mask, [8], [0, 180]).reshape(-1).astype(np.float32)
    h_hist = h_hist / (float(h_hist.sum()) + 1.0)
    s_mean = float(hsv[:, :, 1].mean()) / 255.0
    v_mean = float(hsv[:, :, 2].mean()) / 255.0
    s_std = float(hsv[:, :, 1].std()) / 128.0
    v_std = float(hsv[:, :, 2].std()) / 128.0
    color_feat = np.concatenate([h_hist * 2.0, np.array([s_mean, v_mean, s_std, v_std], dtype=np.float32)])

    vec = _l2_normalize(np.concatenate([grid, edge_grid * 0.85, color_feat * 0.75]))

    # 4) 64-bit dhash (9x8 grayscale horizontal differences)
    dh_img = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = dh_img[:, 1:] > dh_img[:, :-1]
    bits = 0
    for b in diff.reshape(-1):
        bits = (bits << 1) | int(bool(b))
    dhash = f"{bits:016x}"
    return VisualFingerprint(vec=tuple(float(x) for x in vec), dhash=dhash)


def _build_world_mask(h: int, w: int) -> np.ndarray:
    """Boolean mask selecting world pixels while excluding outer HUD & center avatar.

    In 3D third-person games, the player avatar stands near (0.50, 0.56) and plays
    a walking-in-place leg animation even while stuck against a wall! Excluding that
    central silhouette stops walk-in-place animations from faking forward motion.
    """
    mask = np.zeros((h, w), dtype=bool)
    y0, y1 = int(h * 0.14), int(h * 0.84)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    mask[y0:y1, x0:x1] = True
    # Exclude center avatar column in lower-middle
    ay0, ay1 = int(h * 0.42), int(h * 0.80)
    ax0, ax1 = int(w * 0.42), int(w * 0.58)
    mask[ay0:ay1, ax0:ax1] = False
    return mask


def _compute_wall_clip_score(gray_small: np.ndarray) -> float:
    """Detect when the camera is pushed close into a flat wall/pillar surface.

    Optics-based 3D invariant (game-agnostic): when a camera is shoved close to
    a wall/pillar, magnified surface mipmaps collapse high-frequency Laplacian
    variance by ~5-10x and turn most patches — INCLUDING the center-front floor
    band — into low-gradient smooth regions. Narrow open corridors still show
    crisp center-floor perspective contrast and MUST NOT trigger wall-clip.
    """
    h, w = gray_small.shape
    roi = gray_small[int(h * 0.18):int(h * 0.78), int(w * 0.22):int(w * 0.78)]
    lap_var = float(cv2.Laplacian(roi, cv2.CV_32F).var())
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    strong_edge_frac = float((mag > 28.0).mean())
    ph, pw = max(1, roi.shape[0] // 3), max(1, roi.shape[1] // 4)
    flat_patches = 0
    total_patches = 0
    patch_mags: list[float] = []
    for r in range(3):
        for c in range(4):
            patch = roi[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            p_mag = mag[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            p_std = float(patch.std())
            p_m = float(p_mag.mean())
            patch_mags.append(p_m)
            total_patches += 1
            if p_std < 14.0 and p_m < 22.0:
                flat_patches += 1
    flat_frac = flat_patches / max(1, total_patches)
    med_mag = float(np.median(patch_mags)) if patch_mags else 40.0

    # Center-front walking floor check: an open narrow corridor has real floor contrast ahead!
    center_floor = gray_small[int(h * 0.60):int(h * 0.86), int(w * 0.34):int(w * 0.66)]
    cf_lap = float(cv2.Laplacian(center_floor, cv2.CV_32F).var())
    cf_std = float(center_floor.std())
    has_open_floor = (cf_lap > 180.0 and cf_std > 14.0)

    # Signal A: Close-up magnified wall blur (Laplacian variance collapse + low edge density)
    blur_clip = 0.0
    if lap_var < 220.0 and strong_edge_frac < 0.28 and med_mag < 26.0:
        blur_clip = min(1.0, 0.74 + (220.0 - lap_var) / 420.0)

    # Signal B: Uniform untextured flat wall filling >=65% of center-front patches (no open floor!)
    flat_clip = 0.0
    if not has_open_floor and flat_frac >= 0.65 and strong_edge_frac < 0.22:
        flat_clip = min(1.0, 0.55 + 0.55 * flat_frac - 0.9 * strong_edge_frac)
    elif not has_open_floor:
        flat_clip = max(0.0, min(0.50, flat_frac * 0.55 - strong_edge_frac * 0.7))

    # Signal C: Overhead-camera solid wall band directly in front of the avatar!
    # When a 3D camera zooms up overhead, ceiling trim (top <22%) and floor props/ledges
    # (bottom >56%) keep full-ROI Laplacian high, hiding a giant smooth wall across
    # the entire mid-band [y=0.22..0.56, x=0.14..0.86] (excluding the avatar silhouette).
    full_lap = cv2.Laplacian(gray_small, cv2.CV_32F)
    full_gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
    full_gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
    full_mag = np.sqrt(full_gx * full_gx + full_gy * full_gy)
    mid_mask = np.zeros_like(gray_small, dtype=bool)
    mid_mask[int(h * 0.22):int(h * 0.56), int(w * 0.14):int(w * 0.86)] = True
    mid_mask[int(h * 0.36):int(h * 0.56), int(w * 0.44):int(w * 0.56)] = False
    mb_lap = float(full_lap[mid_mask].var())
    mb_mag = full_mag[mid_mask]
    mb_strong = float((mb_mag > 28.0).mean())
    mb_med = float(np.median(mb_mag))
    overhead_wall_clip = 0.0
    if mb_lap < 120.0 and mb_strong < 0.34 and mb_med < 26.0:
        overhead_wall_clip = min(1.0, 0.78 + (120.0 - mb_lap) / 260.0)

    return float(max(0.0, min(1.0, max(blur_clip, flat_clip, overhead_wall_clip))))


def _scan_corridor(
    frame: np.ndarray,
    gray_small: np.ndarray,
    wall_clip: float,
    *,
    wall_clip_threshold: float = 0.78,
) -> CorridorMetrics:
    """Pure-vision 5-sector forward openness estimator (fast heuristic hint, never sole truth).

    Evaluates the lower-mid walking band across 5 horizontal sectors:
      - Upper-vs-lower continuity (open corridors show depth gradient / distinct floor vs sky/far)
      - Close uniform vertical wall texture extending into the walking floor band
      - Vertical barrier density / low luminance dead-end
    """
    h, w = gray_small.shape
    hsv_small = cv2.cvtColor(
        cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2HSV,
    )
    gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    # Walking corridor band: upper-wall band [24%..52%] vs floor band [56%..82%]
    u0, u1 = int(h * 0.24), int(h * 0.52)
    f0, f1 = int(h * 0.56), int(h * 0.82)
    x_edges = [int(w * p) for p in (0.06, 0.24, 0.41, 0.59, 0.76, 0.94)]

    # Reference ground appearance from bottom-center strip right at player's feet
    foot_hsv = hsv_small[int(h * 0.76):int(h * 0.88), int(w * 0.35):int(w * 0.65)]
    foot_val_med = float(np.median(foot_hsv[:, :, 2])) if foot_hsv.size else 120.0

    risks: list[float] = []
    for i in range(5):
        xa, xb = x_edges[i], x_edges[i + 1]
        upper = gray_small[u0:u1, xa:xb]
        floor = gray_small[f0:f1, xa:xb]
        u_mag = mag[u0:u1, xa:xb]
        f_mag = mag[f0:f1, xa:xb]
        u_hsv = hsv_small[u0:u1, xa:xb]

        # Cue 1: Flat uniform close wall filling BOTH upper & lower bands with same brightness
        lum_gap = abs(float(upper.mean()) - float(floor.mean()))
        u_std = float(upper.std())
        f_std = float(floor.std())
        same_surface_wall = 0.0
        if lum_gap < 14.0 and u_std < 20.0 and float(u_mag.mean()) < 18.0:
            same_surface_wall = 0.75

        # Cue 2: Strong vertical barrier right in upper/mid corridor (sharp vertical edges, low horizontal floor cues)
        vert_ratio = float(np.abs(gx[u0:u1, xa:xb]).mean()) / (float(np.abs(gy[u0:u1, xa:xb]).mean()) + 4.0)
        vert_wall = max(0.0, min(0.75, (vert_ratio - 1.35) * 0.55)) if float(u_mag.mean()) > 16.0 else 0.0

        # Cue 3: Very dark void / close stained-glass or shadowed indoor wall filling upper band
        u_v_mean = float(u_hsv[:, :, 2].mean())
        u_v_std = float(u_hsv[:, :, 2].std())
        dark_wall = 0.0
        if u_v_mean < 32.0 and foot_val_med > 50.0:
            dark_wall = 0.72
        elif u_v_mean < 48.0 and u_v_std < 26.0 and foot_val_med > 65.0:
            dark_wall = 0.68

        # Cue 4: High-contrast chaotic barrier right at floor level (railings/crates/bookshelves blocking feet)
        # Allow up to 0.85 so genuine obstacles at player's feet clearly outweigh mild open-floor texture!
        floor_clutter = max(0.0, min(0.85, (float(f_mag.mean()) - 42.0) / 70.0))

        # Cue 5: Overall wall-clip amplifies center sectors
        clip_boost = wall_clip * (0.95 if i == 2 else (0.75 if i in (1, 3) else 0.45))

        risk = max(same_surface_wall, vert_wall, dark_wall, floor_clutter, clip_boost)
        # Mild reduction if floor band is clearly distinct and calmer than upper band (normal perspective horizon)
        if lum_gap > 24.0 and f_std < 26.0 and wall_clip < 0.55 and dark_wall == 0.0:
            risk = max(0.0, risk - 0.18)
        risks.append(round(float(max(0.0, min(1.0, risk))), 3))

    s = (risks[0], risks[1], risks[2], risks[3], risks[4])
    left_risk = round(0.55 * s[1] + 0.45 * s[0], 3)
    center_risk = s[2]
    right_risk = round(0.55 * s[3] + 0.45 * s[4], 3)

    open_side: Literal["left", "right", "center", "none"]
    if center_risk < 0.48 and wall_clip < 0.60:
        open_side = "center"
    elif min(left_risk, right_risk) > 0.78:
        open_side = "none"
    elif left_risk + 0.04 < right_risk:
        open_side = "left"
    elif right_risk + 0.04 < left_risk:
        open_side = "right"
    else:
        open_side = "left" if s[0] <= s[4] else "right"

    return CorridorMetrics(
        sectors=s,
        center_risk=center_risk,
        left_risk=left_risk,
        right_risk=right_risk,
        open_side=open_side,
        center_blocked=(center_risk >= 0.65 or wall_clip >= wall_clip_threshold),
        wall_filled=(wall_clip >= wall_clip_threshold),
    )


class _YawEstimator:
    """Background-feature camera-yaw estimator (degrees, >0 = turned RIGHT).

    Real third-person cameras orbit the avatar: under a camera yaw θ, a scene point at depth Z
    shifts as if rotated by θ·(1 + r/Z), where r is the orbit radius. Every true match therefore
    moves in the SAME horizontal direction, while the far background (largest Z) gives the
    smallest, least-biased magnitude. Walking is the opposite: forward/backward translation
    moves the left and right halves of the frame in opposite directions.

    So instead of one tight angle cluster we:
      1. let each ratio-test match vote its pinhole yaw angle,
      2. keep the dominant motion direction and reject frames whose matches disagree on it,
      3. read the rotation from a low quantile of the inlier magnitudes (far-field rotation),
      4. confirm photometrically on the far band (walls/ceiling), where orbit parallax is least.
    """

    def __init__(self) -> None:
        self._mask = _build_world_mask(_YAW_H, _YAW_W).astype(np.uint8) * 255
        self._sift = cv2.SIFT_create(nfeatures=300, contrastThreshold=0.02, edgeThreshold=12)
        self._yaw_matcher = cv2.BFMatcher(cv2.NORM_L2)
        # ORB fallback for low-texture views where SIFT finds too few matches; phase correlation
        # is the last resort when both feature matchers fail.
        self._orb = cv2.ORB_create(
            nfeatures=700, scaleFactor=1.2, nlevels=4, edgeThreshold=10, patchSize=15, fastThreshold=6
        )
        self._orb_matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self._phase_win = cv2.createHanningWindow((_FLOW_W, _FLOW_H), cv2.CV_32F)
        # Precomputed rotation-warp helpers for photometric verification of a candidate yaw.
        cx = _YAW_W * 0.5
        focal = (_YAW_W * 0.5) / math.tan(math.radians(_CAM_HFOV_DEG * 0.5))
        self._yaw_cx = cx
        self._yaw_focal = focal
        self._yaw_col_angles = np.arctan((np.arange(_YAW_W, dtype=np.float32) - cx) / focal)
        self._yaw_map_y = np.tile(np.arange(_YAW_H, dtype=np.float32)[:, None], (1, _YAW_W))
        self._yaw_mask = _build_world_mask(_YAW_H, _YAW_W)
        # Far band: walls/ceiling above the avatar's mid-line, least affected by orbit parallax.
        self._verify_mask = np.zeros((_YAW_H, _YAW_W), dtype=bool)
        self._verify_mask[int(_YAW_H * 0.14):int(_YAW_H * 0.55), int(_YAW_W * 0.08):int(_YAW_W * 0.92)] = True
        self._verify_mask &= self._yaw_mask

    def _verify_rotation(self, prev: np.ndarray, cur: np.ndarray, deg: float) -> bool:
        """Photometric check: warping `prev` by `deg` about the camera center must align with
        `cur` better than leaving it unwarped (checked on the far band). This rejects coherent
        but wrong feature matches on repetitive architecture and large-angle (>FOV) guesses."""
        p = prev.astype(np.float32)
        c = cur.astype(np.float32)
        ang = self._yaw_col_angles + math.radians(deg)
        # tan() is monotonic and finite inside (-pi/2, pi/2); columns outside the view collapse.
        valid = (ang > -1.45) & (ang < 1.45)
        mask = self._verify_mask & valid[None, :]
        if int(mask.sum()) < 500:
            return False
        map_x = np.clip(self._yaw_cx + np.tan(ang) * self._yaw_focal, 0.0, _YAW_W - 1.0)
        warped = cv2.remap(
            p,
            np.tile(map_x.astype(np.float32), (_YAW_H, 1)),
            self._yaw_map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        raw_res = float(np.abs(p - c)[mask].mean())
        if raw_res < 1e-3:
            return False
        warp_res = float(np.abs(warped - c)[mask].mean())
        return warp_res <= _YAW_VERIFY_MAX_RATIO * raw_res

    @staticmethod
    def _tests_deg(kp1, des1, kp2, des2, matcher, ratio: float) -> float | None:
        """Dominant-direction far-field rotation angle from ratio-test matches."""
        if des1 is None or des2 is None or len(kp1) < _YAW_MIN_COUNT or len(kp2) < _YAW_MIN_COUNT:
            return None
        pairs = matcher.knnMatch(des1, des2, k=2)
        good = [m for m, n in pairs if m.distance < ratio * n.distance]
        if len(good) < _YAW_MIN_COUNT:
            return None
        cx = _YAW_W * 0.5
        focal = (_YAW_W * 0.5) / math.tan(math.radians(_CAM_HFOV_DEG * 0.5))
        votes: list[float] = []
        for m in good:
            x1, y1 = kp1[m.queryIdx].pt
            x2, y2 = kp2[m.trainIdx].pt
            if abs(y2 - y1) > 0.09 * _YAW_H:
                continue
            # Positive when the world moved left on screen, i.e. the camera turned right.
            ang = math.degrees(math.atan2(x1 - cx, focal) - math.atan2(x2 - cx, focal))
            if _YAW_MIN_VOTE_DEG <= abs(ang) <= _YAW_MAX_VOTE_DEG:
                votes.append(ang)
        if len(votes) < _YAW_MIN_COUNT:
            return None
        v = np.asarray(votes, dtype=np.float32)
        positive = int((v > 0).sum())
        sign = 1.0 if positive * 2 >= len(v) else -1.0
        frac = (positive / len(v)) if sign > 0 else ((len(v) - positive) / len(v))
        if frac < _YAW_MIN_SIGN_FRAC:
            return None
        mags = np.abs(v[v * sign > 0])
        deg = sign * float(np.percentile(mags, _YAW_MAG_QUANTILE))
        if abs(deg) > _YAW_MAX_TRUST_DEG:
            return None
        return deg

    def measure(self, prev_gray: np.ndarray, cur_gray: np.ndarray) -> float | None:
        """prev/cur are 320x180 grayscale frames. Returns degrees or None if unmeasurable."""
        candidates: list[float] = []
        kp1, des1 = self._sift.detectAndCompute(prev_gray, self._mask)
        kp2, des2 = self._sift.detectAndCompute(cur_gray, self._mask)
        deg = self._tests_deg(kp1, des1, kp2, des2, self._yaw_matcher, 0.75)
        if deg is not None:
            candidates.append(deg)
        if not candidates:
            kp1, des1 = self._orb.detectAndCompute(prev_gray, self._mask)
            kp2, des2 = self._orb.detectAndCompute(cur_gray, self._mask)
            deg = self._tests_deg(kp1, des1, kp2, des2, self._orb_matcher, 0.78)
            if deg is not None:
                candidates.append(deg)
        if not candidates:
            # Last resort: phase correlation on 160x90 (accurate only for small shifts, so reject
            # low-response or large readings instead of trusting a bogus sign).
            try:
                p = cv2.resize(prev_gray, (_FLOW_W, _FLOW_H), interpolation=cv2.INTER_AREA).astype(np.float32)
                c = cv2.resize(cur_gray, (_FLOW_W, _FLOW_H), interpolation=cv2.INTER_AREA).astype(np.float32)
                (dx, _dy), resp = cv2.phaseCorrelate(p, c, self._phase_win)
                focal_flow = (_FLOW_W * 0.5) / math.tan(math.radians(_CAM_HFOV_DEG * 0.5))
                pc_deg = -math.degrees(math.atan(dx / focal_flow))
                if resp >= 0.30 and 1.2 <= abs(pc_deg) <= min(14.0, _YAW_MAX_TRUST_DEG):
                    candidates.append(pc_deg)
            except cv2.error:
                pass
        for deg in candidates:
            if self._verify_rotation(prev_gray, cur_gray, deg):
                return deg
        return None


_YAW_ESTIMATOR = _YawEstimator()


def measure_yaw_deg_between(before_frame: np.ndarray, after_frame: np.ndarray) -> float | None:
    """Direct camera yaw (degrees, >0 = right) between two full BGR frames; None if unclear."""
    if before_frame is None or after_frame is None:
        return None
    try:
        a = cv2.resize(cv2.cvtColor(before_frame, cv2.COLOR_BGR2GRAY), (_YAW_W, _YAW_H), interpolation=cv2.INTER_AREA)
        b = cv2.resize(cv2.cvtColor(after_frame, cv2.COLOR_BGR2GRAY), (_YAW_W, _YAW_H), interpolation=cv2.INTER_AREA)
    except cv2.error:
        return None
    return _YAW_ESTIMATOR.measure(a, b)


class PureVisionAnalyzer:
    """Stateful pure-vision perception engine (optical flow odometry + fingerprinting)."""

    def __init__(self, *, wall_clip_threshold: float = 0.78) -> None:
        self._wall_clip_threshold = float(wall_clip_threshold)
        self._prev_gray: np.ndarray | None = None
        self._prev_ts: float | None = None
        self._prev_fp: VisualFingerprint | None = None
        self._scene_epoch: int = 0
        self._world_mask = _build_world_mask(_FLOW_H, _FLOW_W)

        # Precompute unit radial vectors from screen center for 3D forward-expansion dot product
        yy, xx = np.mgrid[0:_FLOW_H, 0:_FLOW_W].astype(np.float32)
        dx = xx - (_FLOW_W * 0.5)
        dy = yy - (_FLOW_H * 0.48)
        dist = np.sqrt(dx * dx + dy * dy) + 1e-5
        self._rad_x = dx / dist
        self._rad_y = dy / dist
        # Peripheral ring (strongest forward parallax in 3D games)
        self._periph_mask = self._world_mask & (dist >= (_FLOW_W * 0.18))
        self._prev_yaw_gray: np.ndarray | None = None

    def _measure_yaw_deg(self, gray_full: np.ndarray) -> float | None:
        """Camera yaw in degrees between the previous and current frame (>0 = turned RIGHT)."""
        cur = cv2.resize(gray_full, (_YAW_W, _YAW_H), interpolation=cv2.INTER_AREA)
        prev = self._prev_yaw_gray
        self._prev_yaw_gray = cur
        if prev is None:
            return None
        return _YAW_ESTIMATOR.measure(prev, cur)

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_ts = None
        self._prev_fp = None
        self._prev_yaw_gray = None
        self._scene_epoch += 1

    def analyze(self, packet: FramePacket) -> VisualObservation:
        frame = packet.frame
        h, w = frame.shape[:2]
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(gray_full, (_FLOW_W, _FLOW_H), interpolation=cv2.INTER_AREA)
        fp = compute_fingerprint(frame)
        wall_clip = _compute_wall_clip_score(gray_small)
        corridor = _scan_corridor(
            frame, gray_small, wall_clip, wall_clip_threshold=self._wall_clip_threshold
        )

        if self._prev_gray is None or self._prev_ts is None:
            self._prev_yaw_gray = cv2.resize(gray_full, (_YAW_W, _YAW_H), interpolation=cv2.INTER_AREA)
            motion = MotionMetrics(wall_clip_score=wall_clip, yaw_deg=0.0, yaw_measured=True)
        else:
            dt_s = max(1e-3, packet.ts - self._prev_ts)
            # USB-camera-safe frame delta: 3x3 Gaussian blur suppresses sensor noise and
            # subtracting median global luminance shift cancels camera auto-exposure flicker
            # (~26x noise reduction on static noisy monitors, while preserving UI popups & motion).
            cur_blur = cv2.GaussianBlur(gray_small, (3, 3), 0).astype(np.float32)
            prev_blur = cv2.GaussianBlur(self._prev_gray, (3, 3), 0).astype(np.float32)
            signed_diff = cur_blur - prev_blur
            dc_shift = float(np.median(signed_diff))
            abs_diff = np.abs(signed_diff - dc_shift) / 255.0
            world_delta = float(abs_diff[self._world_mask].mean())
            # Center UI region delta (popups/dialogs/menus)
            ui_roi = abs_diff[int(_FLOW_H * 0.15):int(_FLOW_H * 0.82), int(_FLOW_W * 0.18):int(_FLOW_W * 0.82)]
            ui_delta = float(ui_roi.mean())

            # Dense optical flow on 160x90 (~1.5-2.5ms CPU!)
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray,
                gray_small,
                None,
                pyr_scale=0.5,
                levels=2,
                winsize=9,
                iterations=2,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )
            fx = flow[:, :, 0]
            fy = flow[:, :, 1]

            # Restrict optical-flow aggregation to textured pixels (sky/ceiling/flat paint
            # produces zero flow and would otherwise drag median() to 0.0 in real games!).
            gx_f = cv2.Sobel(self._prev_gray, cv2.CV_32F, 1, 0, ksize=3)
            gy_f = cv2.Sobel(self._prev_gray, cv2.CV_32F, 0, 1, ksize=3)
            gmag_f = np.sqrt(gx_f * gx_f + gy_f * gy_f)
            tex_mask = self._world_mask & (gmag_f > 10.0)
            if int(tex_mask.sum()) < 40:
                tex_mask = self._world_mask
            periph_tex = self._periph_mask & (gmag_f > 10.0)
            if int(periph_tex.sum()) < 24:
                periph_tex = self._periph_mask

            w_fx = fx[tex_mask]
            w_fy = fy[tex_mask]
            med_fx = float(np.median(w_fx))
            med_fy = float(np.median(w_fy))

            # yaw = measured camera rotation (>0 = turned RIGHT). Static frames are a confident
            # 0 deg; changed frames go through background feature voting.
            if world_delta >= _YAW_CHANGE_FLOOR:
                yaw_est = self._measure_yaw_deg(gray_full)
                yaw_measured = yaw_est is not None
                yaw_deg = yaw_est if yaw_est is not None else 0.0
            else:
                yaw_measured = True
                yaw_deg = 0.0
                self._prev_yaw_gray = cv2.resize(gray_full, (_YAW_W, _YAW_H), interpolation=cv2.INTER_AREA)
            # Legacy flow-pixel equivalent (used for 2D translation separation only)
            yaw_shift_px = float(
                ((_FLOW_W * 0.5) / math.tan(math.radians(_CAM_HFOV_DEG * 0.5)))
                * math.tan(math.radians(max(-75.0, min(75.0, yaw_deg))))
            )

            # Subtract global rotational translation before measuring radial forward expansion
            res_fx = fx - med_fx
            res_fy = fy - med_fy
            radial = res_fx * self._rad_x + res_fy * self._rad_y
            p_radial = radial[periph_tex]
            # Use trimmed mean (15th-85th percentile) to suppress isolated moving NPCs/particles
            if p_radial.size >= 16:
                lo, hi = np.percentile(p_radial, [15, 85])
                trimmed = p_radial[(p_radial >= lo) & (p_radial <= hi)]
                forward_expansion = float(trimmed.mean()) if trimmed.size else float(p_radial.mean())
            else:
                forward_expansion = float(p_radial.mean()) if p_radial.size else 0.0

            # Normalize rates to per-second-like scale (assuming ~0.1s nominal step -> scale by 0.1/dt clamped)
            rate_scale = max(0.25, min(3.0, 0.10 / dt_s))
            norm_forward = forward_expansion * rate_scale

            # 2D/isometric uniform translation magnitude (when turning isn't dominating)
            trans_2d_px = math.hypot(med_fx, med_fy) * rate_scale

            # Unified translation speed:
            # - In 3D walking forward: radial outward flow `norm_forward > 0`
            # - In 2D top-down walking: uniform background shift `trans_2d_px > 0`
            # Note: pure yaw rotation has large `med_fx` & near-zero `norm_forward`,
            # so `visual_speed` keeps `forward_expansion` distinct from yaw when control_mode == 3d!
            # We store BOTH in MotionMetrics so ActionVerifier picks the exact right signal per mode.
            visual_speed = max(0.0, norm_forward) + 0.35 * max(0.0, trans_2d_px - abs(yaw_shift_px) * rate_scale * 0.85)

            motion = MotionMetrics(
                dt_s=round(dt_s, 4),
                frame_delta=round(world_delta, 4),
                forward_expansion=round(norm_forward, 4),
                yaw_shift_px=round(yaw_shift_px, 3),
                yaw_deg=round(yaw_deg, 3),
                yaw_measured=yaw_measured,
                trans_2d_px=round(trans_2d_px, 3),
                visual_speed=round(visual_speed, 4),
                wall_clip_score=round(wall_clip, 3),
                hud_or_ui_delta=round(ui_delta, 4),
            )

            # Bump scene epoch on dramatic scene switch (teleport, menu open, major turn)
            if self._prev_fp is not None and fp.similarity(self._prev_fp) < 0.72:
                self._scene_epoch += 1

        self._prev_gray = gray_small
        self._prev_ts = packet.ts
        self._prev_fp = fp

        return VisualObservation(
            seq=packet.seq,
            ts=packet.ts,
            width=w,
            height=h,
            fingerprint=fp,
            motion=motion,
            corridor=corridor,
            scene_epoch=self._scene_epoch,
        )


# Multi-frame timeline strip geometry (fixed so the layout is recoverable from image size alone).
TIMELINE_PANEL_W = 480
TIMELINE_PANEL_H = 270
TIMELINE_CAPTION_H = 26          # drawn over the top of each tile (same convention as BEFORE|NOW)
TIMELINE_GAP = 4
TIMELINE_TILE_H = TIMELINE_PANEL_H
_TIMELINE_LAYOUTS = {1: (1, 1), 2: (2, 1), 3: (3, 1), 4: (2, 2), 6: (3, 2)}  # (cols, rows)
_TIMELINE_BG = (10, 10, 12)
_TIMELINE_PAD = (12, 12, 14)


def _timeline_frame_count(n: int) -> int:
    """Snap an arbitrary frame count onto a full grid (1/2/3/4/6) without partial rows."""
    if n <= 0:
        raise ValueError("compose_timeline_jpeg needs at least one frame")
    if n in _TIMELINE_LAYOUTS:
        return n
    if n == 5:
        return 4
    if n > 6:
        return 6
    return n


def _fit_timeline_items(items: list, n_target: int) -> list:
    """Keep first & last and evenly sample the middle so the grid stays a full layout."""
    n = len(items)
    if n <= n_target:
        return items
    if n_target <= 2:
        return [items[0], items[-1]][:n_target]
    need = n_target - 2
    mid = items[1:-1]
    if len(mid) <= need:
        return [items[0]] + mid + [items[-1]]
    idxs = sorted(
        {int(round(i * (len(mid) - 1) / max(1, need - 1))) for i in range(need)}
    )
    extra = 0
    while len(idxs) < need:
        if extra not in idxs:
            idxs = sorted(idxs + [extra])
        extra += 1
    picked = [mid[j] for j in idxs[:need]]
    return [items[0]] + picked + [items[-1]]


def compose_timeline_jpeg(
    frames: list[np.ndarray],
    labels: list[str],
    *,
    quality: int = 82,
) -> bytes:
    """Build a chronological contact-sheet JPEG (T0 -> ... -> NOW) for the VLM.

    Each tile keeps its original aspect ratio (letterboxed) with a caption bar naming the
    relative time and the action/outcome. A single image therefore carries the motion
    trajectory (how far a turn actually went, whether a walk advanced or stalled) instead of
    two disconnected snapshots.
    """
    pairs = [(f, l) for f, l in zip(frames, labels) if f is not None and getattr(f, "size", 0) > 0]
    if not pairs:
        raise ValueError("compose_timeline_jpeg needs at least one frame")
    if len(pairs) > 6:
        pairs = _fit_timeline_items(pairs, 6)
    n = _timeline_frame_count(len(pairs))
    if n != len(pairs):
        pairs = _fit_timeline_items(pairs, n)
    cols, rows = _TIMELINE_LAYOUTS[len(pairs)]
    pw, ph, cap, gap = TIMELINE_PANEL_W, TIMELINE_PANEL_H, TIMELINE_CAPTION_H, TIMELINE_GAP

    def _tile(img: np.ndarray, tag: str, is_now: bool) -> np.ndarray:
        tile = np.full((ph, pw, 3), _TIMELINE_PAD, dtype=np.uint8)
        h, w = img.shape[:2]
        if w > 0 and h > 0:
            scale = min(pw / float(w), ph / float(h))
            tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            resized = cv2.resize(img, (tw, th), interpolation=interp)
            ox, oy = (pw - tw) // 2, (ph - th) // 2
            tile[oy : oy + th, ox : ox + tw] = resized
        bg = (30, 86, 74) if is_now else (20, 20, 24)
        cv2.rectangle(tile, (0, 0), (pw, cap), bg, -1)
        text = (tag or "").encode("ascii", "replace").decode("ascii")[:64]
        scale = 0.50
        while scale > 0.34:
            tw_px = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            if tw_px <= pw - 16:
                break
            scale -= 0.02
        cv2.putText(
            tile, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 240, 245), 1, cv2.LINE_AA
        )
        return tile

    canvas_w = cols * pw + (cols - 1) * gap
    canvas_h = rows * ph + (rows - 1) * gap
    canvas = np.full((canvas_h, canvas_w, 3), _TIMELINE_BG, dtype=np.uint8)
    last = len(pairs) - 1
    for idx, (frame, label) in enumerate(pairs):
        r, c = divmod(idx, cols)
        tile = _tile(frame, label, idx == last)
        y0 = r * (ph + gap)
        x0 = c * (pw + gap)
        canvas[y0 : y0 + ph, x0 : x0 + pw] = tile

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed in compose_timeline_jpeg")
    return buf.tobytes()


def extract_now_panel(composite: np.ndarray) -> np.ndarray:
    """Return the bottom-right (NOW) tile from a timeline composite; tolerates legacy 2-panel."""
    if composite is None or composite.size == 0:
        return composite
    h, w = composite.shape[:2]
    pw, tile_h, gap = TIMELINE_PANEL_W, TIMELINE_TILE_H, TIMELINE_GAP
    if w >= pw and h >= tile_h:
        cols = (w + gap) // (pw + gap)
        rows = (h + gap) // (tile_h + gap)
        if cols * pw + (cols - 1) * gap == w and rows * tile_h + (rows - 1) * gap == h:
            x0 = (cols - 1) * (pw + gap)
            y0 = (rows - 1) * (tile_h + gap)
            return composite[y0 : y0 + tile_h, x0 : x0 + pw]
    # Legacy BEFORE|NOW two-panel composite (NOW is the right half) or a bare frame.
    return composite[:, w // 2 :] if w > 700 else composite


def compose_before_after_jpeg(
    before_frame: np.ndarray | None,
    current_frame: np.ndarray,
    *,
    label_before: str = "BEFORE (last action)",
    label_now: str = "NOW (current)",
    panel_w: int = 560,
    quality: int = 82,
) -> bytes:
    """Build a crisp side-by-side Before/After comparison JPEG for Tier 2 VLM.

    Showing the VLM BOTH the previous keyframe and the live frame breaks the
    single-frame echo-chamber hallucination: the model immediately sees when
    nothing moved after its previous command!
    """
    h, w = current_frame.shape[:2]
    panel_h = max(180, int(round(panel_w * (h / max(1, w)))))

    def _prep(img: np.ndarray, tag: str) -> np.ndarray:
        resized = cv2.resize(img, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(resized, (0, 0), (panel_w, 26), (18, 18, 22), -1)
        cv2.putText(
            resized,
            tag[:48],
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 245),
            1,
            cv2.LINE_AA,
        )
        return resized

    now_panel = _prep(current_frame, label_now)
    if before_frame is not None and before_frame.size > 0:
        before_panel = _prep(before_frame, label_before)
        sep = np.full((panel_h, 4, 3), 220, dtype=np.uint8)
        canvas = np.concatenate([before_panel, sep, now_panel], axis=1)
    else:
        canvas = now_panel

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed in compose_before_after_jpeg")
    return buf.tobytes()
