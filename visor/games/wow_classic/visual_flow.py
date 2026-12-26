"""Multi-frame Optical Flow / Motion-Parallax 3D Obstacle & Contact Engine (<1 ms/frame).

Why single-frame screenshots fail at 3D:
  A single 2D screenshot loses depth mathematically. Smooth dirt cliffs look identical to flat
  dirt roads, shadows look like pits, and re-skinned textures break color/edge heuristics.

How continuous video optical flow fixes this (100% skin/color/biome/game-invariant):
  Uses OpenCV's `DISOpticalFlow` (~0.16..0.82 ms/frame at 160x90) across consecutive frames:
  1. Camera-turn rejection: detects uniform horizontal rotational flow (or explicit turn state)
     so turning the camera NEVER creates false obstacle alarms.
  2. Looming & Time-to-Collision (TTC): while walking forward (`w_held=True`), close 3D objects
     expand radially outward from the Focus of Expansion (FOE); short TTC (<1.8 s) flags
     approaching walls/cliffs/trees regardless of color or texture.
  3. Ground-plane vs Vertical-wall parallax violation: on flat walkable ground, distant upper-
     band pixels move much slower than near lower-band pixels; a vertical 3D wall violates this
     ratio because upper-band pixels sit at the same close depth as lower-band pixels.
  4. Fast physical wall-contact & lateral wall-slide detection (~180 ms): when `w_held=True`
     without turning and global 3D flow collapses to ~0 (or shifts purely laterally with zero
     forward expansion), detects wall contact / wall grinding far earlier than 1.2 s GPS stall.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

from .tirisfal_route import angle_diff_deg

_FW = 160
_FH = 90
_FOE_X = 80.0
_FOE_Y = 26.0

# 9 horizontal sectors matching SECTOR_ANGLES_DEG (-44..+44 deg)
_SEC_EDGES = np.linspace(4, _FW - 4, 10, dtype=np.int32)

# Static playfield UI mask on the cropped (y=0.16..0.74, x=0.06..0.88) 160x90 flow grid:
# excludes center-bottom player avatar, top-left VisorField/unit-frame corner, and right quest box.
_FLOW_VALID = np.ones((_FH, _FW), dtype=bool)
_FLOW_VALID[50:, 66:94] = False  # player avatar silhouette
_FLOW_VALID[:14, :48] = False  # top-left VisorField strip / unit frame edge
_FLOW_VALID[36:72, 126:] = False  # right-side quest tracker box

# Precomputed radial unit vectors & radius from Focus of Expansion (FOE)
_YY, _XX = np.mgrid[:_FH, :_FW].astype(np.float32)
_RX = _XX - _FOE_X
_RY = _YY - _FOE_Y
_RAD = np.maximum(6.0, np.hypot(_RX, _RY))
_UX = _RX / _RAD
_UY = _RY / _RAD


@dataclass(frozen=True)
class FlowObstacleScan:
    """Multi-frame optical-flow 3D motion & obstacle analysis."""

    valid: bool
    motion_kind: str  # "init" | "idle" | "turning" | "walking" | "wall_contact" | "wall_slide"
    sector_risks: tuple[float, ...]  # 9 sectors in [0, 1]
    sector_ttc_s: tuple[float, ...]  # estimated Time-to-Collision per sector (99.0 = far/open)
    center_risk: float
    global_flow_mag: float
    ground_flow_v: float
    median_u: float
    wall_contact: bool
    wall_slide_side: int  # -1 = sliding left (wall on right), +1 = sliding right (wall on left), 0 = none
    contact_streak: int
    elapsed_ms: float


_EMPTY_FLOW = FlowObstacleScan(
    valid=False,
    motion_kind="init",
    sector_risks=(0.0,) * 9,
    sector_ttc_s=(99.0,) * 9,
    center_risk=0.0,
    global_flow_mag=0.0,
    ground_flow_v=0.0,
    median_u=0.0,
    wall_contact=False,
    wall_slide_side=0,
    contact_streak=0,
    elapsed_ms=0.0,
)


def _crop_flow_gray(frame: np.ndarray | None) -> np.ndarray | None:
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None
    h, w = frame.shape[:2]
    if w < 160 or h < 120:
        return None
    y0, y1 = int(h * 0.16), int(h * 0.74)
    x0, x1 = int(w * 0.06), int(w * 0.88)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    small = cv2.resize(roi, (_FW, _FH), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Reject completely blank/uniform synthetic frames
    if float(gray[_FLOW_VALID].std()) < 3.0:
        return None
    return gray


class OpticalFlow3DEngine:
    """Stateful multi-frame optical flow engine extracting skin-invariant 3D depth/contact cues."""

    def __init__(self, *, preset: int = cv2.DISOPTICAL_FLOW_PRESET_FAST) -> None:
        self._dis = cv2.DISOpticalFlow_create(preset)
        self._prev_gray: np.ndarray | None = None
        self._prev_at: float = -100.0
        self._prev_hdg: float | None = None
        self._prev_pos: tuple[float, float] | None = None
        self._ema_risks = np.zeros(9, dtype=np.float32)
        self._contact_streak: int = 0
        self.last_scan: FlowObstacleScan = _EMPTY_FLOW

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_at = -100.0
        self._prev_hdg = None
        self._prev_pos = None
        self._ema_risks[:] = 0.0
        self._contact_streak = 0
        self.last_scan = _EMPTY_FLOW

    def update(
        self,
        frame: np.ndarray | None,
        now: float,
        *,
        w_held: bool,
        turning: bool = False,
        cur_heading_deg: float | None = None,
        gps_moving_fast: bool = False,
        pos: tuple[float, float] | None = None,
        aspect: tuple[float, float] = (36.0, 24.0),
    ) -> FlowObstacleScan:
        """Compute optical flow against previous frame and return 3D looming/contact cues."""
        t0 = time.perf_counter()
        gray = _crop_flow_gray(frame)
        if gray is None:
            self.reset()
            return _EMPTY_FLOW

        prev = self._prev_gray
        dt = now - self._prev_at
        hdg_delta = (
            abs(angle_diff_deg(self._prev_hdg, cur_heading_deg))
            if (self._prev_hdg is not None and cur_heading_deg is not None)
            else 0.0
        )
        inst_moving_fast = bool(gps_moving_fast)
        if not inst_moving_fast and pos is not None and self._prev_pos is not None and 0.025 <= dt <= 0.55:
            moved_yd = math.hypot(
                (pos[0] - self._prev_pos[0]) * aspect[0],
                (pos[1] - self._prev_pos[1]) * aspect[1],
            )
            if (moved_yd / max(0.03, dt)) >= 2.5:
                inst_moving_fast = True
        self._prev_gray = gray
        self._prev_at = now
        self._prev_hdg = cur_heading_deg
        self._prev_pos = pos

        if prev is None or dt < 0.025 or dt > 0.55:
            self._ema_risks *= 0.5
            self._contact_streak = 0
            self.last_scan = _EMPTY_FLOW
            return _EMPTY_FLOW

        flow = self._dis.calc(prev, gray, None)  # (90, 160, 2) float32 in px/frame
        # Normalize displacement to a canonical 0.10 s tick so thresholds are FPS-invariant
        scale = 0.10 / max(0.03, dt)
        u = flow[:, :, 0] * scale
        v = flow[:, :, 1] * scale
        mag = np.hypot(u, v)

        u_v = u[_FLOW_VALID]
        v_v = v[_FLOW_VALID]
        m_v = mag[_FLOW_VALID]
        med_u = float(np.median(u_v))
        global_mag = float(np.percentile(m_v, 75))
        # Uniform horizontal camera turn coherence check
        rot_coherence = float((np.abs(u_v - med_u) < max(1.4, abs(med_u) * 0.35)).mean())
        is_turning = bool(
            turning
            or hdg_delta > 4.5
            or (abs(med_u) > 2.2 and rot_coherence > 0.65 and abs(float(np.median(v_v))) < abs(med_u) * 0.45)
        )

        elapsed = (time.perf_counter() - t0) * 1000.0
        if is_turning:
            self._ema_risks *= 0.35
            self._contact_streak = 0
            self.last_scan = FlowObstacleScan(
                valid=True,
                motion_kind="turning",
                sector_risks=(0.0,) * 9,
                sector_ttc_s=(99.0,) * 9,
                center_risk=0.0,
                global_flow_mag=round(global_mag, 3),
                ground_flow_v=0.0,
                median_u=round(med_u, 3),
                wall_contact=False,
                wall_slide_side=0,
                contact_streak=0,
                elapsed_ms=round(elapsed, 2),
            )
            return self.last_scan

        if not w_held:
            self._ema_risks *= 0.5
            self._contact_streak = 0
            self.last_scan = FlowObstacleScan(
                valid=True,
                motion_kind="idle",
                sector_risks=tuple(round(float(x), 3) for x in self._ema_risks),
                sector_ttc_s=(99.0,) * 9,
                center_risk=round(float(self._ema_risks[4]), 3),
                global_flow_mag=round(global_mag, 3),
                ground_flow_v=0.0,
                median_u=round(med_u, 3),
                wall_contact=False,
                wall_slide_side=0,
                contact_streak=0,
                elapsed_ms=round(elapsed, 2),
            )
            return self.last_scan

        # Forward walking (`w_held=True`, not turning):
        # 1) Measure radial outward expansion from Focus of Expansion (FOE)
        radial_out = u * _UX + v * _UY
        low_mask = _FLOW_VALID.copy()
        low_mask[:54, :] = False
        low_mask[84:, :] = False
        ground_v = float(np.median(v[low_mask])) if low_mask.any() else 0.0
        # Symmetry check: true forward walking expands BOTH left & right halves radially (>0),
        # whereas pure lateral wall-slide expands one half and contracts the opposite half (<0).
        rad_left = float(np.median(radial_out[:, :72][_FLOW_VALID[:, :72]]))
        rad_right = float(np.median(radial_out[:, 88:][_FLOW_VALID[:, 88:]]))
        sym_radial = min(rad_left, rad_right)

        # 2) Detect immediate wall-contact (world stopped moving) or lateral wall-slide.
        #    Suppress contact/slide when GPS independently confirms fast forward travel (>=2.5 yd/s),
        #    preventing false alarms on smooth low-texture snow/sand/flat surfaces.
        wall_contact = (not inst_moving_fast) and global_mag < 0.42 and max(rad_left, rad_right) < 0.30
        wall_slide_side = 0
        if (
            not inst_moving_fast
            and not wall_contact
            and abs(med_u) >= 0.85
            and sym_radial < -0.10
            and ground_v < 0.45
        ):
            # Pixels sliding left (med_u < 0) means player is forced right along a left wall (and vice versa)
            wall_slide_side = 1 if med_u < 0.0 else -1

        if wall_contact or wall_slide_side != 0:
            self._contact_streak = min(20, self._contact_streak + 1)
        else:
            self._contact_streak = 0

        # 3) Per-sector 3D looming (TTC) + vertical wall parallax violation
        raw_risks = np.zeros(9, dtype=np.float32)
        ttcs: list[float] = []
        # Measure unoccluded foreground ground speed from left+right strips (avoiding player avatar
        # in the center-bottom columns) so the static avatar never depresses the center reference!
        side_lo_m = low_mask.copy()
        side_lo_m[:, 56:104] = False
        side_ground_p70 = (
            float(np.percentile(mag[side_lo_m], 70)) if int(side_lo_m.sum()) >= 32 else max(1.1, ground_v)
        )
        ref_ground = max(1.1, ground_v, side_ground_p70)

        for si in range(9):
            x0, x1 = int(_SEC_EDGES[si]), int(_SEC_EDGES[si + 1])
            up_m = _FLOW_VALID[12:52, x0:x1]
            lo_m = _FLOW_VALID[54:84, x0:x1]
            if int(up_m.sum()) < 24:
                ttcs.append(99.0)
                continue

            up_rad = radial_out[12:52, x0:x1][up_m]
            up_mag = mag[12:52, x0:x1][up_m]
            up_r = _RAD[12:52, x0:x1][up_m]

            # Outward expansion rate (75th percentile rejects isolated moving mobs/leaves)
            out_speed = float(np.percentile(up_rad, 75))
            up_p70 = float(np.percentile(up_mag, 70))
            lo_p70 = float(np.percentile(mag[54:84, x0:x1][lo_m], 70)) if int(lo_m.sum()) >= 16 else ref_ground
            # Center sectors (3..5) sit directly above the player avatar; anchor against side foreground ground
            denom_ground = max(ref_ground, lo_p70) if 3 <= si <= 5 else max(1.1, lo_p70)

            # Time-to-Collision in seconds: distance-to-FOE / outward-speed-per-second
            # On flat horizontal ground (walking or 100% mount speed!) under a downward-pitched 3rd-person
            # WoW camera, ground scrolls purely downward (`v > 0`), so pixels ABOVE the FOE (`y < 26`) have
            # `radial_out <= 0`. A true looming vertical wall directly ahead (`3 <= si <= 5`) expands UPWARD
            # above the FOE (`top_out_speed >= 0.22`), separating real walls from fast mounted ground flow!
            center_down_only_ground = False
            if 3 <= si <= 5:
                top_m = _FLOW_VALID[4:22, x0:x1]
                if int(top_m.sum()) >= 12:
                    top_out = float(np.percentile(radial_out[4:22, x0:x1][top_m], 85))
                    if top_out <= -0.10:
                        center_down_only_ground = True

            if out_speed > 0.35 and not center_down_only_ground:
                med_r = float(np.median(up_r))
                ttc_s = min(99.0, max(0.1, (med_r / out_speed) * 0.10))
            else:
                ttc_s = 99.0
            ttcs.append(round(ttc_s, 2))

            # Cue F1: Imminent radial looming (TTC < 1.65 s ~ <11 yd while walking forward)
            ttc_risk = (
                max(0.0, min(1.0, (1.65 - ttc_s) / 1.15))
                if (out_speed > 0.70 and not center_down_only_ground)
                else 0.0
            )

            # Cue F2: Vertical wall parallax violation — requires real foreground ground-plane flow
            # (`ground_v >= 0.35`) as reference so static/smooth floors never trigger false ratios.
            if ground_v >= 0.35 and up_p70 >= 0.95 and out_speed >= 0.55:
                parallax_ratio = up_p70 / denom_ground
                wall_ratio_risk = max(0.0, min(1.0, (parallax_ratio - 0.62) / 0.40))
            else:
                wall_ratio_risk = 0.0

            raw_risks[si] = max(ttc_risk, wall_ratio_risk * 0.88)

        # If consecutive frames show physical wall contact/slide while holding W, elevate center sectors
        if self._contact_streak >= 2:
            c_boost = 0.78 if wall_contact else 0.68
            raw_risks[3] = max(raw_risks[3], c_boost * 0.85)
            raw_risks[4] = max(raw_risks[4], c_boost)
            raw_risks[5] = max(raw_risks[5], c_boost * 0.85)
            if wall_slide_side > 0:
                # Sliding right -> obstacle on left
                raw_risks[1:4] = np.maximum(raw_risks[1:4], 0.72)
            elif wall_slide_side < 0:
                raw_risks[5:8] = np.maximum(raw_risks[5:8], 0.72)

        self._ema_risks = 0.58 * raw_risks + 0.42 * self._ema_risks
        risks_tuple = tuple(round(float(x), 3) for x in self._ema_risks)
        motion_kind = (
            "wall_contact"
            if wall_contact
            else ("wall_slide" if wall_slide_side != 0 else "walking")
        )
        self.last_scan = FlowObstacleScan(
            valid=True,
            motion_kind=motion_kind,
            sector_risks=risks_tuple,
            sector_ttc_s=tuple(ttcs),
            center_risk=risks_tuple[4],
            global_flow_mag=round(global_mag, 3),
            ground_flow_v=round(ground_v, 3),
            median_u=round(med_u, 3),
            wall_contact=wall_contact,
            wall_slide_side=wall_slide_side,
            contact_streak=self._contact_streak,
            elapsed_ms=round(elapsed, 2),
        )
        return self.last_scan
