"""Real SuperTuxKart 1.5 Autonomous 3-Tier Racing & Self-Evolution Driver.

Implements the complete human-like 3-tier nervous architecture for real 3D SuperTuxKart:
  - Tier-0 Spinal Reflex (`InstinctLayer`, <1ms):
      * F9 / human mouse takeover -> instant release of all held keys.
      * Wall-stuck / frozen road optical flow -> instant `BACKSPACE` rescue + reverse pulse.
  - Tier-1 Cerebellum (`STKVisionAnalyzer` + `STKCerebellumController`, 25Hz, <5ms/frame pure CPU):
      * Adaptive road-color & edge-symmetry horizon scanner (works across any STK track without GPU).
      * Lookahead curvature anticipation (`near` vs `far` strips) for early corner entry.
      * Duty-cycle (PWM) steering, sharp-corner `V` drift, straight-line `N` nitro, `SPACE` item fire.
      * SDL2/Irrlicht-safe hardware-scancode `SendInput` key-state manager (always releases keys in `finally`).
  - Tier-2 Cerebrum (`StrategyEvolver` + `HumanKnowledgeHub`):
      * Summarizes every race round (finish time, rescues, center error, drift/nitro usage).
      * Evolves the 6 cerebellum control parameters via Champion/Challenger verification
        and writes track archives under `logs/real_videos/games/supertuxkart/tracks/<track>/`.

Usage on Windows Default Desktop:
  python -m autogame.stk_driver --attach --rounds 3 --round-s 90
  python -m autogame.stk_driver --launch --track olivermath --laps 1 --rounds 5
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ...config import load_config
from ...atomic import file_lock
from ...game_runtime import GameExperienceStore, _slugify_game
from ...gui_agent.memory import BoundedMemory
from ...instinct import InstinctLayer, InstinctSignal
from ...strategy_evolver import (
    RunTelemetry,
    StrategyEvolver,
    _safe_slug,
    make_universal_strategist_llm,
)
from ..artifacts import GameArtifacts
from ..control import StableSignal, TimedKeys, corroborated_preview_risk
from .brain import (
    LiveVLMSituationJudge,
    LocalModelDecisionPilot,
    LocalRoadPolicy,
    TrackPainMemoryLearner,
)
from .route import STKProjectedRoute, STKTrackRoute

# Default SuperTuxKart 1.5 Windows installation path
DEFAULT_STK_EXE = Path(r"C:\Program Files\SuperTuxKart 1.5\supertuxkart.exe")

# Evolvable Cerebellum control parameter bounds (v6: OpenCV Road Corridor + Local 0.8B Model + Local RL)
STK_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "steer_gain": (0.45, 1.75),
    "lookahead_px": (18.0, 38.0),
    "map_weight": (0.10, 0.35),          # Macro GPS strictly <= 0.35 so OpenCV Road + Local 0.8B Model drives!
    "local_model_weight": (0.20, 0.65),  # Local 0.8B model tactical blend with 5ms OpenCV road corridor
    "deadzone": (0.07, 0.20),
    "max_hold_ms": (60.0, 155.0),        # Human finger cap: max continuous key hold before mandatory breath
    "kd_damp": (0.60, 2.20),
}

DEFAULT_STK_PARAMS: dict[str, float] = {
    "steer_gain": 0.92,
    "lookahead_px": 24.0,
    "map_weight": 0.24,
    "local_model_weight": 0.42,
    "deadzone": 0.09,
    "max_hold_ms": 105.0,
    "kd_damp": 1.15,
}

# Hardware scan codes matching SuperTuxKart config-0.10/input.xml
# (VK, hardware_scancode, is_extended)
_STK_KEYMAP: dict[str, tuple[int, int, bool]] = {
    "UP": (0x26, 0x48, True),
    "DOWN": (0x28, 0x50, True),
    "LEFT": (0x25, 0x4B, True),
    "RIGHT": (0x27, 0x4D, True),
    "N": (0x4E, 0x31, False),
    "V": (0x56, 0x2F, False),
    "BACKSPACE": (0x08, 0x0E, False),
    "SPACE": (0x20, 0x39, False),
    "ENTER": (0x0D, 0x1C, False),
    "ESC": (0x1B, 0x01, False),
}


# ---------------------------------------------------------------------------
# 1. SDL2 / Irrlicht Hardware-Scancode Keyboard Controller
# ---------------------------------------------------------------------------


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class _INPUT_UNION(ctypes.Union):
    # MUST include _MOUSEINPUT so sizeof(_INPUT) == 40 on 64-bit Windows!
    # Without _MOUSEINPUT, sizeof(_INPUT) is 32 and Win32 SendInput silently fails with ERROR_INVALID_PARAMETER.
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("union", _INPUT_UNION)]


class STKKeyboard(TimedKeys):
    """State-diffed Windows keyboard driver (40-byte x64 INPUT, 3 injection modes, safe release-all).

    Modes:
      - ``scancode`` (default, Microsoft & SDL2 official spec): ``wVk=0``, ``wScan=scan``,
        ``KEYEVENTF_SCANCODE`` (+ ``KEYEVENTF_EXTENDEDKEY`` for arrows).
      - ``vk_scan`` (Win32 WM_KEYDOWN fallback): ``wVk=vk``, ``wScan=scan``, NO ``KEYEVENTF_SCANCODE``.
      - ``keybd_event`` (legacy DirectInput fallback): ``user32.keybd_event(vk, scan, flags, 0)``.
    """

    VALID_MODES: tuple[str, ...] = ("scancode", "vk_scan", "keybd_event")

    def __init__(self, *, dry_run: bool = False, input_mode: str = "scancode") -> None:
        super().__init__()
        self.dry_run = dry_run
        self.input_mode = input_mode if input_mode in self.VALID_MODES else "scancode"
        self.history: list[tuple[str, bool]] = []
        self.send_ok: int = 0
        self.send_errors: int = 0
        self.last_win_error: int = 0
        self._user32 = ctypes.WinDLL("user32", use_last_error=True) if (sys.platform == "win32" and not dry_run) else None

    def set_mode(self, mode: str) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported input_mode: {mode!r}")
        if mode != self.input_mode:
            self.release_all()
            self.input_mode = mode

    def build_key_input(self, key: str, down: bool, *, mode: str | None = None) -> _INPUT | None:
        """Build a 40-byte Win32 `_INPUT` struct for `key` under `mode` (exposed for unit tests)."""
        spec = _STK_KEYMAP.get(key.upper())
        if spec is None:
            return None
        vk, scan, extended = spec
        use_mode = mode or self.input_mode
        if use_mode == "scancode":
            # Microsoft Win32 spec: when KEYEVENTF_SCANCODE (0x0008) is set, wVk MUST be 0!
            flags = 0x0008
            if extended:
                flags |= 0x0001  # KEYEVENTF_EXTENDEDKEY (required for arrow keys in SDL2!)
            if not down:
                flags |= 0x0002  # KEYEVENTF_KEYUP
            return _INPUT(
                type=1,
                union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=0, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)),
            )
        # vk_scan mode: standard VK + hardware scancode without KEYEVENTF_SCANCODE
        flags = 0
        if extended:
            flags |= 0x0001
        if not down:
            flags |= 0x0002
        return _INPUT(
            type=1,
            union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)),
        )

    def _send(self, key: str, down: bool) -> bool:
        k = key.upper()
        self.history.append((k, down))
        if self.dry_run or self._user32 is None:
            self.send_ok += 1
            return True
        spec = _STK_KEYMAP.get(k)
        if spec is None:
            return False
        vk, scan, extended = spec
        if self.input_mode == "keybd_event":
            flags = (0x0001 if extended else 0) | (0x0002 if not down else 0)
            ctypes.set_last_error(0)
            self._user32.keybd_event(vk, scan, flags, 0)
            self.send_ok += 1
            return True
        inp = self.build_key_input(k, down, mode=self.input_mode)
        if inp is None:
            return False
        ctypes.set_last_error(0)
        sent = int(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))
        if sent != 1:
            self.send_errors += 1
            self.last_win_error = int(ctypes.get_last_error())
            return False
        self.send_ok += 1
        return True

    def click_screen(self, x: int, y: int) -> None:
        """Click once at physical screen pixel `(x, y)` to reliably focus an SDL2 game window."""
        if self.dry_run or self._user32 is None:
            return
        self._user32.SetCursorPos(int(x), int(y))
        time.sleep(0.03)
        for fl in (0x0002, 0x0004):  # MOUSEEVENTF_LEFTDOWN, LEFTUP
            inp = _INPUT(
                type=0,
                union=_INPUT_UNION(mi=_MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=fl, time=0, dwExtraInfo=0)),
            )
            self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
            time.sleep(0.03)

    def tap(self, key: str, hold_s: float = 0.08) -> None:
        k = key.upper()
        self._send(k, True)
        time.sleep(max(0.02, float(hold_s)))
        self._send(k, False)

    @staticmethod
    def f9_pressed() -> bool:
        if sys.platform != "win32":
            return False
        try:
            return bool(ctypes.windll.user32.GetAsyncKeyState(0x78) & 0x8000)
        except Exception:  # noqa: BLE001
            return False


# ---------------------------------------------------------------------------
# 2. Pure-CPU Real-Time Vision & Minimap Pure-Pursuit Navigator (<10ms/frame)
# ---------------------------------------------------------------------------


@dataclass
class STKPerception:
    road_center_near: float = 0.0   # -1 (left) .. +1 (right) fused or 3D road alignment
    road_center_mid: float = 0.0
    road_center_far: float = 0.0
    curvature: float = 0.0          # upcoming bend curvature (-1.5..+1.5)
    open_ratio: float = 0.5         # fraction of open road ahead
    motion_delta: float = 10.0      # inter-frame road optical change
    nitro_ratio: float = 0.0        # estimated nitro bar fill (0..1)
    stale_s: float = 0.0            # continuous low-motion duration
    is_finished_hint: bool = False  # static post-race banner detected
    # Minimap Locked-Loop Pure-Pursuit GPS signals (track-agnostic across ALL STK tracks!)
    map_detected: bool = False      # minimap red player circle detected
    map_valid: bool = False         # minimap ribbon + heading + lookahead carrot locked
    map_steer_deg: float = 0.0      # signed Pure-Pursuit turn angle (+deg = RIGHT, -deg = LEFT)
    map_curve_deg: float = 0.0      # signed far-preview curve angle (+deg = RIGHT, -deg = LEFT)
    map_rejoin_deg: float | None = None  # aim back at the nearby forward ribbon when off-road
    map_bend_deg: float = 0.0      # local change in the direction of the track itself
    map_route_valid: bool = False  # game driveline aligned to the race HUD
    map_route_offset_px: float = 0.0
    map_route_halfwidth_px: float = 0.0
    map_route_grade: float = 0.0
    map_off_track_px: float = 0.0   # distance from player dot to white track ribbon (in 140px minimap)
    map_step_progress: float = 0.0  # verified forward progress along locked loop this frame (px)
    map_speed_px: float = 0.0       # smoothed minimap travel speed in px/s
    map_lap_pct: float = 0.0        # 0..100% progress along the locked forward circuit loop
    map_wrong_way: bool = False     # True if heading opposes the locked forward race direction
    map_stuck_spin: bool = False    # True if net minimap displacement < 5.5px over 3.0s (spinning/trapped!)
    map_teleported: bool = False    # rescue-bird teleport / fall-off jump detected
    # 3D Real-Time Environment Perception (wall avoidance + smooth road surface vs rough off-road!)
    ray_steer: float = 0.0          # -1 (left open) .. +1 (right open)
    ray_front_clear: float = 0.5    # 0..1 forward center corridor clearance
    front_wall_risk: float = 0.0    # 0..1 imminent vertical wall/obstacle blocking windshield ahead
    wall_escape_dir: float = 0.0    # -1 (escape left) .. +1 (escape right) open corridor around wall
    road_surface_steer: float = 0.0 # -1..+1 smooth bright paved lane center (avoids rough off-road sand!)
    # OpenCV Viterbi Perspective-Width Road Corridor & Direction (~5ms pure CPU!)
    road_offset_near: float = 0.0   # -1 (road left) .. +1 (road right) close to kart
    road_offset_mid: float = 0.0    # -1..+1 primary road centerline offset ahead
    road_offset_far: float = 0.0    # -1..+1 far horizon road centerline offset
    road_dir_deg: float = 0.0       # -65..+65 deg road direction vector from kart nose
    road_curve_deg: float = 0.0     # -65..+65 deg upcoming road bend curvature
    road_conf: float = 0.0          # 0..1 road corridor segmentation confidence (0 = not computed)
    road_water_ratio: float = 0.0   # 0..1 detected river/water pixel fraction ahead (kart masked out)
    road_view_invalid: bool = False  # tilted camera, submerged view or no visible ground under the kart
    road_water_ahead: float = 0.0   # water in the forward lane before reaching the wheels
    road_water_escape: float = 0.0  # positive when the dry side is on the right
    road_corridor_pts: list[tuple[int, int, int, int]] = field(default_factory=list)  # (cy, lx, cx, rx) in 320x240
    proc_ms: float = 0.0


@dataclass
class _MinimapDebug:
    mm_bgr: np.ndarray | None = None
    track_mask: np.ndarray | None = None
    player_xy: tuple[float, float] | None = None
    heading: tuple[float, float] | None = None
    near_target: tuple[float, float] | None = None
    far_target: tuple[float, float] | None = None


class STKMinimapNavigator:
    """Native-resolution bottom-left minimap GPS with 1-time locked forward circuit distance field.

    Key robustness guarantees:
      1. Locks the ENTIRE forward race circuit geodesic distance field (`_loop_dist`, 0..L_total)
         once the kart rolls >= 4.5px off the start grid — so it can NEVER follow the track backwards!
      2. Measures true minimap translational speed (`map_speed_px`) & 3.0s net displacement, so
         spinning in place is detected immediately even though 3D camera spin creates optical motion.
      3. Preserves the locked HD loop map across `BACKSPACE` rescues (`reset_motion()`).
    """

    WORK_W: int = 140

    def __init__(self, track_route: STKTrackRoute | None = None) -> None:
        self._track_route = track_route
        self._projected_route: STKProjectedRoute | None = None
        self.reset()

    def reset(self) -> None:
        self._score_ema: np.ndarray | None = None
        self._v_ema: np.ndarray | None = None
        self._s_ema: np.ndarray | None = None
        self._loop_dist: np.ndarray | None = None
        self._locked_track_mask: np.ndarray | None = None
        self._loop_len: int = 0
        self._loop_start_xy: tuple[int, int] | None = None
        self._loop_start_fwd: tuple[float, float] | None = None
        self._loop_refreshed: bool = False
        self._loop_lock_frames: int = 0
        self._last_loop_d: int | None = None
        self._last_on_track_d: int | None = None
        self._next_route_fit_at = -math.inf
        self.reset_motion()
        self.last_debug: _MinimapDebug = _MinimapDebug()

    def reset_motion(self) -> None:
        """Reset transient heading/velocity after a rescue without forgetting the locked track loop."""
        self._trail: deque[tuple[float, float, float]] = deque(maxlen=200)  # (t_mono, px, py) ~8s at 25Hz
        self._last_pos: tuple[float, float] | None = None
        self._last_t_mono: float | None = None
        self._heading: tuple[float, float] | None = None
        self._speed_ema: float = 0.0
        self._wrong_way_since: float | None = None
        self._last_backing_at: float = -math.inf
        self._native_progress: float | None = None

    def _follow_projected_route(
        self, mm: np.ndarray, route: STKProjectedRoute, pos: tuple[float, float], *, teleported: bool, backing: bool,
    ) -> dict[str, Any]:
        old_progress = self._native_progress
        progress, offset, halfwidth = route.locate(pos, old_progress)
        self._native_progress = progress
        tangent = route.at(progress + 2.0) - route.at(progress - 2.0)
        if self._heading is None or teleported:
            norm = max(0.01, float(np.linalg.norm(tangent)))
            self._heading = (float(tangent[0]) / norm, float(tangent[1]) / norm)
        hx, hy = self._heading
        lookahead = float(np.clip(3.5 + self._speed_ema * 0.48, 4.2, 8.2))
        near = route.at(progress + lookahead)
        far = route.at(progress + max(lookahead + 4.0, 9.5))
        rejoin = route.at(progress + 2.0)

        def angle(target: np.ndarray) -> float:
            dx, dy = float(target[0] - pos[0]), float(target[1] - pos[1])
            return math.degrees(math.atan2(hx * dy - hy * dx, hx * dx + hy * dy))

        delta = 0.0
        if old_progress is not None and not teleported and not backing and abs(offset) < halfwidth + 2.5:
            delta = (progress - old_progress + route.length * 0.5) % route.length - route.length * 0.5
        steer = angle(near)
        wrong_way = False
        if abs(steer) >= 118.0 and self._speed_ema >= 2.0 and not backing:
            if self._wrong_way_since is None:
                self._wrong_way_since = self._last_t_mono
            if self._last_t_mono is not None and self._wrong_way_since is not None:
                wrong_way = self._last_t_mono - self._wrong_way_since >= 1.5
        else:
            self._wrong_way_since = None
        self.last_debug = _MinimapDebug(mm_bgr=mm, track_mask=route.mask, player_xy=pos, heading=self._heading,
                                        near_target=tuple(near), far_target=tuple(far))
        return {
            "map_detected": True,
            "map_valid": True,
            "map_route_valid": True,
            "map_route_offset_px": offset,
            "map_route_halfwidth_px": halfwidth,
            "map_route_grade": route.grade(progress),
            "map_steer_deg": steer,
            "map_curve_deg": angle(far),
            "map_bend_deg": route.turn_ahead(progress, max(lookahead + 4.0, 9.5)),
            "map_rejoin_deg": angle(rejoin),
            "map_off_track_px": max(0.0, abs(offset) - halfwidth),
            "map_step_progress": delta if 0 < delta <= 4.0 else 0.0,
            "map_speed_px": self._speed_ema,
            "map_lap_pct": 100.0 * progress / route.length,
            "map_wrong_way": wrong_way,
            "map_teleported": teleported,
        }

    def _seed_heading_from_loop(self, px: float, py: float, sx: int, sy: int) -> tuple[float, float] | None:
        """Bootstrap forward heading immediately after a rescue using the already-locked forward loop."""
        if self._loop_dist is None or self._loop_len < 35:
            return None
        cur_d = int(self._loop_dist[sy, sx])
        if cur_d < 0:
            ly, lx = np.where(self._loop_dist >= 0)
            if lx.size == 0:
                return None
            ld2 = (lx.astype(np.float32) - px) ** 2 + (ly.astype(np.float32) - py) ** 2
            li = int(np.argmin(ld2))
            cur_d = int(self._loop_dist[int(ly[li]), int(lx[li])])
        is_closed = self._loop_len >= 110
        td = (cur_d + 16) % self._loop_len if is_closed else min(self._loop_len, cur_d + 16)
        if is_closed:
            diff = np.abs(self._loop_dist - td)
            diff = np.minimum(diff, self._loop_len - diff)
            ys, xs = np.where((self._loop_dist >= 0) & (diff <= 4))
        else:
            ys, xs = np.where((self._loop_dist >= max(0, td - 4)) & (self._loop_dist <= td + 4))
        if xs.size == 0:
            return None
        tx, ty = float(np.mean(xs)), float(np.mean(ys))
        dx, dy = tx - px, ty - py
        dn = math.hypot(dx, dy)
        return (dx / dn, dy / dn) if dn > 1e-4 else None

    def predict_yaw(self, steer_dir: int, dt_s: float, *, drifting: bool = False) -> None:
        """Zero-lag complementary yaw prediction: rotate heading in real time while LEFT/RIGHT is held.

        steer_dir: -1 (LEFT), 0 (straight), +1 (RIGHT).
        In screen coordinates (+x right, +y down), positive angle rotates clockwise (RIGHT).
        """
        if self._heading is None or steer_dir == 0 or dt_s <= 0.0:
            return
        dt = min(0.25, float(dt_s))
        omega_deg_s = 82.0 if drifting else 56.0
        dtheta = math.radians(float(steer_dir) * omega_deg_s * dt)
        c, s = math.cos(dtheta), math.sin(dtheta)
        hx, hy = self._heading
        nx = hx * c - hy * s
        ny = hx * s + hy * c
        nn = math.hypot(nx, ny)
        if nn > 1e-4:
            self._heading = (nx / nn, ny / nn)

    def _build_forward_loop_field(
        self,
        track_mask: np.ndarray,
        start_xy: tuple[int, int],
        fwd_vec: tuple[float, float],
    ) -> tuple[np.ndarray, int]:
        """Run one forward-only BFS from start_xy along track_mask to label 0..L_total."""
        H, W = track_mask.shape
        sx, sy = start_xy
        hx, hy = fwd_vec
        ldist = np.full((H, W), -1, dtype=np.int32)
        if not (0 <= sx < W and 0 <= sy < H):
            return ldist, 0
        ldist[sy, sx] = 0
        q: deque[tuple[int, int]] = deque([(sx, sy)])
        max_d = 0
        while q:
            cx, cy = q.popleft()
            d = int(ldist[cy, cx])
            if d > max_d:
                max_d = d
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < W and 0 <= ny < H and ldist[ny, nx] == -1 and track_mask[ny, nx] > 0:
                    # Block backward side right behind the start line for the first 22 steps
                    if d < 22 and ((nx - sx) * hx + (ny - sy) * hy) < -1.5:
                        continue
                    ldist[ny, nx] = d + 1
                    q.append((nx, ny))
        return ldist, max_d

    def _detect_player_red_dot(
        self,
        hsv: np.ndarray,
        ribbon_hint: np.ndarray | None,
    ) -> tuple[float, float] | None:
        r1 = cv2.inRange(hsv, np.array([0, 90, 105], np.uint8), np.array([12, 255, 255], np.uint8))
        r2 = cv2.inRange(hsv, np.array([162, 90, 105], np.uint8), np.array([179, 255, 255], np.uint8))
        red = cv2.morphologyEx(cv2.bitwise_or(r1, r2), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        num, _, stats, centroids = cv2.connectedComponentsWithStats(red)
        best: tuple[float, float, float] | None = None
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < 20 or area > 1600:
                continue
            aspect = bw / max(1.0, float(bh))
            if aspect < 0.45 or aspect > 2.2:
                continue
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            score = min(float(area), 260.0)
            if self._last_pos is not None:
                d_prev = math.hypot(cx - self._last_pos[0], cy - self._last_pos[1])
                if d_prev <= 20.0:
                    score += 320.0 - d_prev * 8.0
                elif d_prev <= 45.0:
                    score += 80.0
            if ribbon_hint is not None:
                ix, iy = int(round(cx)), int(round(cy))
                y1, y2 = max(0, iy - 10), min(ribbon_hint.shape[0], iy + 11)
                x1, x2 = max(0, ix - 10), min(ribbon_hint.shape[1], ix + 11)
                if np.any(ribbon_hint[y1:y2, x1:x2] > 0):
                    score += 180.0
            if best is None or score > best[0]:
                best = (score, cx, cy)
        return (best[1], best[2]) if best is not None else None

    def analyze(
        self,
        frame_bgr: np.ndarray,
        *,
        lookahead_px: float = 28.0,
        is_moving: bool = True,
        now_mono: float | None = None,
        backing: bool = False,
    ) -> dict[str, Any]:
        now = time.monotonic() if now_mono is None else float(now_mono)
        h, w = frame_bgr.shape[:2]
        mm_raw = frame_bgr[int(h * 0.48) : int(h * 0.99), 0 : int(w * 0.30)]
        if mm_raw.size == 0 or mm_raw.shape[1] < 20 or mm_raw.shape[0] < 20:
            return {"map_detected": False, "map_valid": False}

        work_h = max(40, int(round(mm_raw.shape[0] * (self.WORK_W / float(mm_raw.shape[1])))))
        mm = cv2.resize(mm_raw, (self.WORK_W, work_h), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)

        if self._projected_route is not None and self._projected_route.shape != mm.shape[:2]:
            self._projected_route = None
        if self._projected_route is None and self._track_route is not None and now >= self._next_route_fit_at:
            self._next_route_fit_at = now + 3.0
            self._projected_route = self._track_route.align(mm)

        # 1. Reuse FROZEN clean circuit mask once locked (immune to river water / palm shadows + 8x faster!)
        frozen_ready = (
            self._loop_refreshed
            and self._locked_track_mask is not None
            and self._locked_track_mask.shape == (work_h, self.WORK_W)
            and self._loop_len >= 110
        )
        if self._projected_route is not None:
            ribbon_u8 = self._projected_route.mask
        elif frozen_ready:
            ribbon_u8 = self._locked_track_mask
        else:
            v = hsv[:, :, 2].astype(np.float32)
            s = hsv[:, :, 1].astype(np.float32)
            bg_v = cv2.GaussianBlur(v, (21, 21), 0)
            bg_s = cv2.GaussianBlur(s, (21, 21), 0)
            raw_score = (v - bg_v) + 0.65 * np.maximum(0.0, bg_s - s)

            if self._score_ema is None or self._score_ema.shape != raw_score.shape:
                self._score_ema = raw_score.copy()
                self._v_ema = v.copy()
                self._s_ema = s.copy()
            elif is_moving:
                self._score_ema = 0.88 * self._score_ema + 0.12 * raw_score
                self._v_ema = 0.88 * self._v_ema + 0.12 * v
                self._s_ema = 0.88 * self._s_ema + 0.12 * s

            comb_score = np.maximum(self._score_ema, 0.55 * raw_score)
            ribbon = (comb_score > 9.5) & (self._v_ema > 125.0) & (self._s_ema < 118.0)
            ribbon_u8 = (ribbon.astype(np.uint8) * 255)
            ribbon_u8 = cv2.morphologyEx(ribbon_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            ribbon_u8 = cv2.morphologyEx(ribbon_u8, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

        # 2. Detect player red circular halo
        p_xy = self._detect_player_red_dot(hsv, ribbon_u8)
        if p_xy is None:
            self.last_debug = _MinimapDebug(mm_bgr=mm, track_mask=ribbon_u8)
            return {"map_detected": False, "map_valid": False}

        px, py = p_xy
        teleported = False
        step_dist = 0.0
        if self._last_pos is not None:
            step_dist = math.hypot(px - self._last_pos[0], py - self._last_pos[1])
            if step_dist > 18.0:
                teleported = True
                self.reset_motion()
                self._last_on_track_d = None
            else:
                dt_m = max(0.02, now - (self._last_t_mono if self._last_t_mono is not None else (now - 0.04)))
                inst_spd_s = min(40.0, step_dist / dt_m)  # FPS-independent px/sec!
                self._speed_ema = 0.78 * self._speed_ema + 0.22 * inst_spd_s
        self._last_pos = (px, py)
        self._last_t_mono = now
        self._trail.append((now, px, py))

        # Detect true spinning-in-place / wall trap on the minimap (net displacement < 4.5px over >= 4.2s)
        stuck_spin = False
        if len(self._trail) >= 12:
            t0_tr, x0_tr, y0_tr = self._trail[0]
            if (now - t0_tr) >= 4.2:
                ref_x, ref_y = x0_tr, y0_tr
                for ts, tx, ty in self._trail:
                    if (now - ts) <= 4.3:
                        ref_x, ref_y = tx, ty
                        break
                if math.hypot(px - ref_x, py - ref_y) < 4.5:
                    stuck_spin = True

        if backing:
            self._last_backing_at = now
        # Do not treat reverse travel as the direction in which the kart is facing.
        if not teleported and step_dist >= 0.12 and len(self._trail) >= 2:
            min_heading_step = max(1.65, min(3.2, self._speed_ema * 0.65))
            for observed_at, ox, oy in reversed(list(self._trail)[:-1]):
                if observed_at <= self._last_backing_at or now - observed_at > 1.8:
                    break

                dd = math.hypot(px - ox, py - oy)
                if min_heading_step <= dd <= 22.0 and now - observed_at >= 0.14:
                    rx, ry = (px - ox) / dd, (py - oy) / dd
                    if self._heading is None:
                        self._heading = (rx, ry)
                    else:
                        nx = 0.76 * self._heading[0] + 0.24 * rx
                        ny = 0.76 * self._heading[1] + 0.24 * ry
                        nn = math.hypot(nx, ny)
                        if nn > 1e-4:
                            self._heading = (nx / nn, ny / nn)
                    break

        if self._projected_route is not None:
            info = self._follow_projected_route(mm, self._projected_route, p_xy, teleported=teleported, backing=backing)
            info["map_stuck_spin"] = stuck_spin
            return info

        # 4. Extract connected track loop nearest to player & measure true off-track distance
        raw_ys, raw_xs = np.where(ribbon_u8 > 0)
        if raw_xs.size < 40:
            self.last_debug = _MinimapDebug(mm_bgr=mm, track_mask=ribbon_u8, player_xy=(px, py), heading=self._heading)
            return {
                "map_detected": True,
                "map_valid": False,
                "map_speed_px": round(self._speed_ema, 3),
                "map_stuck_spin": stuck_spin,
                "map_teleported": teleported,
            }

        d2 = (raw_xs.astype(np.float32) - px) ** 2 + (raw_ys.astype(np.float32) - py) ** 2
        min_idx = int(np.argmin(d2))
        sx, sy = int(raw_xs[min_idx]), int(raw_ys[min_idx])
        raw_off_px = float(math.sqrt(float(d2[min_idx])))
        off_track_px = max(0.0, raw_off_px - 2.5)

        if frozen_ready:
            track_only = self._locked_track_mask
        else:
            work_ribbon = ribbon_u8.copy()
            if raw_off_px <= 16.0:
                cv2.circle(work_ribbon, (int(round(px)), int(round(py))), 10, 255, -1)
                cv2.line(work_ribbon, (int(round(px)), int(round(py))), (sx, sy), 255, 3)
            n2, l2, _, _ = cv2.connectedComponentsWithStats(work_ribbon)
            plab = int(l2[sy, sx])
            track_only = np.where(l2 == plab, 255, 0).astype(np.uint8) if plab > 0 else work_ribbon

        if self._heading is None:
            # Post-rescue instant bootstrap: STK's rescue bird always drops the kart facing forward along the loop!
            seeded = self._seed_heading_from_loop(px, py, sx, sy)
            if seeded is not None:
                self._heading = seeded

        if self._heading is None:
            self.last_debug = _MinimapDebug(mm_bgr=mm, track_mask=track_only, player_xy=(px, py))
            return {
                "map_detected": True,
                "map_valid": False,
                "map_off_track_px": round(off_track_px, 2),
                "map_speed_px": round(self._speed_ema, 3),
                "map_stuck_spin": stuck_spin,
                "map_teleported": teleported,
            }

        hx, hy = self._heading

        # 5. Lock 1-time forward geodesic loop field at start of race (and freeze clean mask once EMA settles!)
        if self._loop_dist is None or self._loop_dist.shape != track_only.shape:
            anchor_x = int(round(self._trail[0][1])) if self._trail else sx
            anchor_y = int(round(self._trail[0][2])) if self._trail else sy
            anchor_x = max(0, min(track_only.shape[1] - 1, anchor_x))
            anchor_y = max(0, min(track_only.shape[0] - 1, anchor_y))
            if track_only[anchor_y, anchor_x] == 0:
                anchor_x, anchor_y = sx, sy
            ldist, lmax = self._build_forward_loop_field(track_only, (anchor_x, anchor_y), (hx, hy))
            if lmax >= 35:
                self._loop_dist = ldist
                self._loop_len = lmax
                self._locked_track_mask = track_only.copy()
                self._loop_start_xy = (anchor_x, anchor_y)
                self._loop_start_fwd = (hx, hy)
                self._loop_lock_frames = 1
        elif not self._loop_refreshed and self._loop_start_xy is not None and self._loop_start_fwd is not None:
            self._loop_lock_frames += 1
            if self._loop_lock_frames >= 25:
                # Build clean EMA-only mask (no single-frame raw_score splatter!) and freeze permanently
                ema_rib = ((self._score_ema > 9.5) & (self._v_ema > 125.0) & (self._s_ema < 118.0)).astype(np.uint8) * 255
                ema_rib = cv2.morphologyEx(ema_rib, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                ema_rib = cv2.morphologyEx(ema_rib, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
                cv2.circle(ema_rib, self._loop_start_xy, 10, 255, -1)
                n_e, l_e, _, _ = cv2.connectedComponentsWithStats(ema_rib)
                el = int(l_e[self._loop_start_xy[1], self._loop_start_xy[0]])
                clean_mask = np.where(l_e == el, 255, 0).astype(np.uint8) if el > 0 else track_only
                ldist2, lmax2 = self._build_forward_loop_field(clean_mask, self._loop_start_xy, self._loop_start_fwd)
                if lmax2 >= max(110, int(self._loop_len * 0.85)):
                    self._loop_dist = ldist2
                    self._loop_len = lmax2
                    self._locked_track_mask = clean_mask.copy()
                    self._last_on_track_d = None
                self._loop_refreshed = True

        # 6. Pick Pure-Pursuit near & far forward carrot points from the LOCKED forward loop!
        la = max(14.0, min(46.0, float(lookahead_px)))
        far_la = min(64.0, la * 1.65)
        near_t: tuple[float, float] | None = None
        far_t: tuple[float, float] | None = None
        cur_d: int | None = None
        lap_pct = 0.0
        step_progress = 0.0
        bend_deg = 0.0
        rejoin_target = (float(sx), float(sy))

        if self._loop_dist is not None and self._loop_len >= 35:
            # Lookup current player forward position along the locked loop
            if self._loop_dist[sy, sx] >= 0:
                cur_d = int(self._loop_dist[sy, sx])
            else:
                ly, lx = np.where(self._loop_dist >= 0)
                if lx.size > 0:
                    ld2 = (lx.astype(np.float32) - px) ** 2 + (ly.astype(np.float32) - py) ** 2
                    li = int(np.argmin(ld2))
                    cur_d = int(self._loop_dist[int(ly[li]), int(lx[li])])

            if cur_d is not None:
                is_closed = self._loop_len >= 110
                lap_pct = round(100.0 * cur_d / float(max(1, self._loop_len)), 1)
                # Compute true forward signed delta along the locked loop (ignoring wrap-around & teleports)
                if self._last_loop_d is not None and not teleported and off_track_px <= 11.0:
                    delta_d = cur_d - self._last_loop_d
                    if is_closed and delta_d < -self._loop_len * 0.5:
                        delta_d += self._loop_len  # crossed finish line forward!
                    elif is_closed and delta_d > self._loop_len * 0.5:
                        delta_d -= self._loop_len  # reversed across start line
                    if 0.0 < delta_d <= 12.0:
                        step_progress = float(delta_d)
                self._last_loop_d = cur_d

                if off_track_px <= 1.5:
                    self._last_on_track_d = cur_d
                elif self._last_on_track_d is not None and frozen_ready:
                    # Prefer the same stretch of ribbon the kart left if another branch is closer.
                    levels = self._loop_dist[raw_ys, raw_xs]
                    delta = levels - self._last_on_track_d
                    if is_closed:
                        delta = (delta + self._loop_len // 2) % self._loop_len - self._loop_len // 2
                    nearby = (levels >= 0) & (delta >= -10) & (delta <= 21)
                    if np.any(nearby):
                        idx = int(np.argmin(np.where(nearby, d2, np.inf)))
                        rejoin_target = (float(raw_xs[idx]), float(raw_ys[idx]))

                def _loop_ring(offset_px: float) -> tuple[float, float] | None:
                    if is_closed:
                        td = int(round(cur_d + offset_px)) % self._loop_len
                        diff = np.abs(self._loop_dist - td)
                        diff = np.minimum(diff, self._loop_len - diff)
                        ys, xs = np.where((self._loop_dist >= 0) & (diff <= 4))
                    else:
                        td = min(self._loop_len, int(round(cur_d + offset_px)))
                        ys, xs = np.where((self._loop_dist >= max(0, td - 4)) & (self._loop_dist <= td + 4))
                    if xs.size == 0:
                        return None
                    return (float(np.mean(xs)), float(np.mean(ys)))

                near_t = _loop_ring(la)
                far_t = _loop_ring(far_la)
                if frozen_ready and off_track_px <= 2.0 and near_t is not None:
                    close_t = _loop_ring(8.0)
                    if close_t is not None:
                        ax, ay = close_t[0] - sx, close_t[1] - sy
                        bx, by = near_t[0] - close_t[0], near_t[1] - close_t[1]
                        if math.hypot(ax, ay) >= 4.0 and math.hypot(bx, by) >= 4.0:
                            bend_deg = math.degrees(math.atan2(ax * by - ay * bx, ax * bx + ay * by))

        # Fallback to local forward BFS only if locked loop couldn't resolve a target
        if near_t is None:
            ldist_loc, lmax_loc = self._build_forward_loop_field(track_only, (sx, sy), (hx, hy))
            if lmax_loc >= 8:
                td = min(lmax_loc, int(round(la)))
                ys, xs = np.where((ldist_loc >= max(4, td - 4)) & (ldist_loc <= td + 4))
                if xs.size > 0:
                    near_t = (float(np.mean(xs)), float(np.mean(ys)))
                td2 = min(lmax_loc, int(round(far_la)))
                ys2, xs2 = np.where((ldist_loc >= max(4, td2 - 4)) & (ldist_loc <= td2 + 4))
                if xs2.size > 0:
                    far_t = (float(np.mean(xs2)), float(np.mean(ys2)))

        if near_t is None:
            self.last_debug = _MinimapDebug(mm_bgr=mm, track_mask=track_only, player_xy=(px, py), heading=self._heading)
            return {
                "map_detected": True,
                "map_valid": False,
                "map_off_track_px": round(off_track_px, 2),
                "map_speed_px": round(self._speed_ema, 3),
                "map_stuck_spin": stuck_spin,
                "map_teleported": teleported,
            }

        def _signed_angle_deg(target_xy: tuple[float, float]) -> float:
            dx, dy = target_xy[0] - px, target_xy[1] - py
            dn = math.hypot(dx, dy)
            if dn < 1e-4:
                return 0.0
            ux, uy = dx / dn, dy / dn
            sin_a = hx * uy - hy * ux
            cos_a = hx * ux + hy * uy
            return float(math.degrees(math.atan2(sin_a, cos_a)))

        steer_deg = _signed_angle_deg(near_t)
        curve_deg = _signed_angle_deg(far_t) if far_t is not None else steer_deg
        rejoin_deg = None
        if off_track_px >= 1.5:
            rejoin_deg = round(_signed_angle_deg(rejoin_target), 2)

        # Wrong-way detection: if heading opposes forward track carrot (> 115 deg) for > 1.5s while moving
        wrong_way = False
        if not backing and abs(steer_deg) >= 115.0 and self._speed_ema >= 2.2:
            if self._wrong_way_since is None:
                self._wrong_way_since = now
            elif (now - self._wrong_way_since) >= 1.5:
                wrong_way = True
        else:
            self._wrong_way_since = None

        self.last_debug = _MinimapDebug(
            mm_bgr=mm,
            track_mask=track_only,
            player_xy=(px, py),
            heading=self._heading,
            near_target=near_t,
            far_target=far_t,
        )
        return {
            "map_detected": True,
            "map_valid": True,
            "map_steer_deg": round(steer_deg, 2),
            "map_curve_deg": round(curve_deg, 2),
            "map_bend_deg": round(bend_deg, 2),
            "map_rejoin_deg": rejoin_deg,
            "map_off_track_px": round(off_track_px, 2),
            "map_step_progress": round(step_progress, 3),
            "map_speed_px": round(self._speed_ema, 3),
            "map_lap_pct": lap_pct,
            "map_wrong_way": wrong_way,
            "map_stuck_spin": stuck_spin,
            "map_teleported": teleported,
        }


class STKRoadCorridorDetector:
    """Pure-CPU (~3.5ms) OpenCV Viterbi perspective-width road & direction corridor detector.

    Runs on 200x150 for 2.5x speed while maintaining full accuracy:
      - Strictly symmetric 6-slice perspective corridor around x=100 (zero minimap bias).
      - Masks player's own blue kart + pink helmet.
      - Column-wise sky-blocking tall-wall rejection (prevents climbing onto stone walls/pyramids!).
      - Saturated obstacle rejection (yellow bananas / cones), river water rejection, and pale-road
        vs ochre off-road dune preference.
    """

    WORK_W: int = 200
    WORK_H: int = 150

    # 6 perspective bands in 200x150 from near (y=102..112) to far (y=58..67):
    # (y1, y2, road_w, xmin, xmax, kart_x1, kart_x2) — strictly symmetric around x=100!
    _SLICES: tuple[tuple[int, int, int, int, int, int, int], ...] = (
        (102, 112, 54, 24, 176, 76, 124),
        (93, 102, 48, 20, 180, 78, 122),
        (84, 93, 42, 16, 184, 80, 120),
        (75, 84, 36, 12, 188, 84, 116),
        (67, 75, 30, 8, 192, 86, 114),
        (58, 67, 24, 6, 194, 0, 0),
    )

    def __init__(self) -> None:
        km = np.zeros((self.WORK_H, self.WORK_W), dtype=bool)
        km[69:89, 84:116] = True    # driver helmet + shoulders
        km[89:139, 76:124] = True   # player blue kart chassis + tires
        self._kart_mask = km
        self._valid_water_roi = ~km[76:112, 30:170]
        self._valid_water_cnt = max(1, int(np.sum(self._valid_water_roi)))

    def detect(self, frame_or_small_bgr: np.ndarray) -> dict[str, Any]:
        W, H_img = self.WORK_W, self.WORK_H
        small = (
            frame_or_small_bgr
            if frame_or_small_bgr.shape[:2] == (H_img, W)
            else cv2.resize(frame_or_small_bgr, (W, H_img), interpolation=cv2.INTER_AREA)
        )
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sg = cv2.GaussianBlur(gray, (5, 5), 0)
        gx = np.abs(cv2.Sobel(sg, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(sg, cv2.CV_32F, 0, 1, ksize=3))

        L = lab[:, :, 0].astype(np.float32) * (1.0 / 255.0)
        S_u8 = hsv[:, :, 1]
        S = S_u8.astype(np.float32) * (1.0 / 255.0)
        H = hsv[:, :, 0]
        V = hsv[:, :, 2]

        # Vertical edges (walls/trees/rails) strongly block; horizontal edges (bridge planks/stripes/shadows) are drivable!
        grad_x = np.minimum(1.0, gx * (1.0 / 34.0))
        grad_y = np.minimum(1.0, gy * (1.0 / 48.0))
        vert_wall = ((gx > 14.0) & (gx > gy * 1.20)).astype(np.float32)

        not_kart = ~self._kart_mask
        water = ((H >= 78) & (H <= 135) & (S_u8 >= 48) & (V < 215) & not_kart).astype(np.float32)
        water_roi = np.s_[76:112, 30:170]
        water_ratio = float(np.sum(water[water_roi]) / self._valid_water_cnt)
        water_ahead = max(float(np.mean(water[56:67, 80:120])), float(np.mean(water[67:76, 72:128])))
        water_escape = float(np.mean(water[66:110, 40:76]) - np.mean(water[66:110, 124:160]))
        # The submerged camera can tint the whole near field gray-green instead of blue.
        murky_water = (
            (H[water_roi] >= 54) & (H[water_roi] <= 97)
            & (S_u8[water_roi] >= 10) & (S_u8[water_roi] <= 85) & (V[water_roi] < 192)
        )
        murky_ratio = float(np.count_nonzero(murky_water & self._valid_water_roi) / self._valid_water_cnt)
        dark_obs = ((L < 0.34) & not_kart).astype(np.float32)
        # Bright saturated yellow/orange hazards on the track (bananas, cones, markers!)
        bright_obs = ((H >= 14) & (H <= 36) & (S_u8 >= 125) & (V >= 115) & not_kart).astype(np.float32)
        sky = (((H >= 85) & (H <= 135) & (V >= 115)) | ((S_u8 <= 48) & (V >= 210))).astype(np.float32)

        # Column-wise Sky-Blocking Tall-Wall Detector:
        # Close stone walls/pyramids/cliffs erase upper sky (y=2..46) directly above their exact x columns!
        sky_per_col = np.mean(sky[2:46, :], axis=0)
        max_sky = float(np.max(sky_per_col))
        wall_col = np.zeros(W, dtype=np.float32)
        wall_deadend_risk = 0.0
        if max_sky >= 0.22:
            sky_sm = cv2.blur(sky_per_col.reshape(1, -1).astype(np.float32), (11, 1)).ravel()
            mid_tex = cv2.blur(np.mean(gx[22:66, :], axis=0).reshape(1, -1).astype(np.float32), (11, 1)).ravel()
            mid_sat = cv2.blur(np.mean(S[22:66, :], axis=0).reshape(1, -1).astype(np.float32), (11, 1)).ravel()
            no_sky = np.clip((0.14 - sky_sm) * (1.0 / 0.14), 0.0, 1.0)
            facade = np.clip((mid_tex - 7.0) * (1.0 / 14.0), 0.0, 1.0)
            wall_col = no_sky * np.maximum(facade, np.clip((mid_sat - 0.30) * (1.0 / 0.25), 0.0, 1.0))
        elif max_sky < 0.14:
            # Entire windshield blocked by close-up textured wall (0% sky anywhere!)
            full_tex = float(np.mean(gx[20:68, 25:175]))
            if full_tex >= 10.5:
                wall_deadend_risk = float(np.clip((full_tex - 8.0) / 14.0, 0.55, 0.96))

        # Close sunlit sandstone fills the upper view with pale gold, even when its flat face has few edges.
        stone_face = (H[20:67] >= 16) & (H[20:67] <= 36) & (S_u8[20:67] >= 70) & (V[20:67] >= 230)
        close_face = float(np.mean(stone_face[:, 67:133])) >= 0.63 and float(np.mean(sky[20:67, 67:133])) < 0.07
        face_escape = None
        if close_face:
            wall_deadend_risk = max(wall_deadend_risk, 0.84)
            face_escape = float(np.clip(1.8 * (np.mean(stone_face[:, 15:70]) - np.mean(stone_face[:, 130:185])), -1.0, 1.0))

        sky_ground = sky.copy()
        sky_ground[68:, :] = (
            (H[68:, :] >= 85) & (H[68:, :] <= 135) & (V[68:, :] >= 135) & (S_u8[68:, :] >= 40) & not_kart[68:, :]
        ).astype(np.float32)
        sky_at_kart = max(float(np.mean(sky_ground[76:110, 30:76])), float(np.mean(sky_ground[76:110, 124:170])))
        view_invalid = sky_at_kart >= 0.35 or water_ratio >= 0.78 or murky_ratio >= 0.62
        if view_invalid:
            return {
                "road_corridor_pts": [],
                "road_offset_near": 0.0,
                "road_offset_mid": 0.0,
                "road_offset_far": 0.0,
                "road_dir_deg": 0.0,
                "road_curve_deg": 0.0,
                "road_conf": 0.0,
                "road_water_ratio": round(max(water_ratio, murky_ratio) if murky_ratio >= 0.62 else water_ratio, 3),
                "road_water_ahead": round(water_ahead, 3),
                "road_water_escape": round(water_escape, 3),
                "road_wall_center_risk": 0.0,
                "road_wall_escape": None,
                "road_view_invalid": True,
            }

        score_map = (
            1.20 * L
            - 1.05 * grad_x
            - 0.22 * grad_y
            - 0.85 * S
            - 0.60 * vert_wall
            - 2.2 * bright_obs
            - 3.2 * water
            - 2.2 * dark_obs
            - 2.4 * sky_ground
        )
        score_map[58:96, :] -= (2.1 * wall_col)[None, :]
        score_map[96:112, :] -= (0.9 * wall_col)[None, :]

        row_cands: list[np.ndarray] = []
        row_scores: list[np.ndarray] = []
        for y1, y2, rw, xmin, xmax, kx1, kx2 in self._SLICES:
            col_s = np.mean(score_map[y1:y2, :], axis=0).astype(np.float32)
            if kx2 > kx1:
                l_val = float(np.median(col_s[max(0, kx1 - 10) : kx1]))
                r_val = float(np.median(col_s[kx2 : min(W, kx2 + 10)]))
                if abs(l_val - r_val) < 0.35:
                    col_s[kx1:kx2] = 0.5 * (l_val + r_val)
                else:
                    col_s[kx1:kx2] = np.linspace(l_val, r_val, kx2 - kx1, dtype=np.float32)
            cs = np.concatenate(([0.0], np.cumsum(col_s)))
            half = rw // 2
            c_lo = max(xmin + half, half)
            c_hi = min(xmax - half, W - half)
            centers = np.arange(c_lo, c_hi + 1, 2, dtype=np.int32)
            win = (cs[centers + half] - cs[centers - half]) / float(2 * half)
            norm_x = (centers.astype(np.float32) - 100.0) * (1.0 / 72.0)
            row_cands.append(centers)
            row_scores.append(win - 0.16 * (norm_x * norm_x))

        # Viterbi DP across depth slices for smooth continuous road centerline
        n_s = len(self._SLICES)
        dp: list[np.ndarray] = [row_scores[0].copy()]
        back: list[np.ndarray] = [np.zeros_like(row_cands[0])]
        for i in range(1, n_s):
            c_prev = row_cands[i - 1].astype(np.float32)[:, None]
            c_curr = row_cands[i].astype(np.float32)[None, :]
            tot = dp[i - 1][:, None] - 0.00075 * ((c_curr - c_prev) ** 2) + row_scores[i][None, :]
            best_prev = np.argmax(tot, axis=0)
            dp.append(tot[best_prev, np.arange(len(row_cands[i]))])
            back.append(best_prev.astype(np.int32))

        idx = int(np.argmax(dp[-1]))
        path_c = [0] * n_s
        for i in range(n_s - 1, -1, -1):
            path_c[i] = int(row_cands[i][idx])
            idx = int(back[i][idx])

        # Scale corridor points back to 320x240 logical coordinates (1.6x) for overlay compatibility
        pts: list[tuple[int, int, int, int]] = []
        for i, (y1, y2, rw, *_rest) in enumerate(self._SLICES):
            cy = int(round(((y1 + y2) * 0.5) * 1.6))
            cx = int(round(path_c[i] * 1.6))
            half_320 = int(round((rw * 0.5) * 1.6))
            pts.append((cy, max(8, cx - half_320), cx, min(312, cx + half_320)))

        near_off = float(np.clip((path_c[0] - 100.0) / 66.0, -1.0, 1.0))
        mid_cx = 0.35 * path_c[1] + 0.40 * path_c[2] + 0.25 * path_c[3]
        mid_off = float(np.clip((mid_cx - 100.0) / 64.0, -1.0, 1.0))
        far_cx = 0.45 * path_c[4] + 0.55 * path_c[5]
        far_off = float(np.clip((far_cx - 100.0) / 60.0, -1.0, 1.0))
        aim_x = 0.45 * path_c[3] + 0.55 * path_c[4]
        dir_deg = float(math.degrees(math.atan2(aim_x - 100.0, 111.0 - 75.0)))
        curve_deg = float(math.degrees(math.atan2(float(path_c[5] - path_c[2]), 88.5 - 62.5)))
        contrasts = [float(np.max(rs) - np.percentile(rs, 15)) for rs in row_scores[1:5]]
        conf = float(np.clip(np.mean(contrasts) / 1.1, 0.20, 1.0))
        if close_face:
            conf = min(conf, 0.24)
        wall_center_risk = max(wall_deadend_risk, float(np.mean(wall_col[70:130])))
        return {
            "road_corridor_pts": pts,
            "road_offset_near": round(near_off, 3),
            "road_offset_mid": round(mid_off, 3),
            "road_offset_far": round(far_off, 3),
            "road_dir_deg": round(dir_deg, 1),
            "road_curve_deg": round(curve_deg, 1),
            "road_conf": round(conf, 3),
            "road_water_ratio": round(water_ratio, 3),
            "road_water_ahead": round(water_ahead, 3),
            "road_water_escape": round(water_escape, 3),
            "road_wall_center_risk": round(wall_center_risk, 3),
            "road_wall_escape": face_escape,
            "road_view_invalid": False,
        }


class STKVisionAnalyzer:
    """Pure-CPU multi-sensor vision: OpenCV Viterbi Road Corridor + 3D Wall/Raycast + Minimap GPS."""

    _RAY_ANGLES_DEG: tuple[float, ...] = (-56.0, -48.0, -40.0, -32.0, -24.0, -16.0, -8.0, 0.0, 8.0, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0)

    def __init__(self, *, stall_delta: float = 3.2, track_route: STKTrackRoute | None = None) -> None:
        self.stall_delta = float(stall_delta)
        self.minimap = STKMinimapNavigator(track_route)
        self.road_detector = STKRoadCorridorDetector()
        self._prev_gray: np.ndarray | None = None
        self._motion_stability = StableSignal()
        self._road_hsv_ema: np.ndarray | None = None
        self._road_std_ema: np.ndarray | None = None
        self.last_rays: list[tuple[tuple[int, int], tuple[int, int], float]] = []
        self.last_road_pts: list[tuple[int, int, int, int]] = []

    def reset(self) -> None:
        self._prev_gray = None
        self._motion_stability.reset()
        self._road_hsv_ema = None
        self._road_std_ema = None
        self.minimap.reset()
        self.last_rays = []
        self.last_road_pts = []

    def reset_motion(self) -> None:
        """Reset transient optical/heading buffers after rescue while preserving locked HD track map."""
        self._prev_gray = None
        self._motion_stability.reset()
        self.minimap.reset_motion()

    def _raycast_3d_corridor(self, gray: np.ndarray) -> tuple[float, float, list[tuple[tuple[int, int], tuple[int, int], float]]]:
        """Cast 15 edge-barrier rays ahead of the kart nose to find the deepest open 3D corridor."""
        # Blur first so desert sand grain ripples don't trigger false edges, while pyramid walls/bridge rails stay crisp
        smooth = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(smooth, 65, 150)
        barriers = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        # Never block on the player's own kart + helmet silhouette or bottom corner HUDs (strictly symmetric around x=160!)
        barriers[108:212, 125:196] = 0
        barriers[116:, :96] = 0
        barriers[116:, 224:] = 0

        rays: list[tuple[tuple[int, int], tuple[int, int], float]] = []
        weights: list[float] = []
        angles_norm: list[float] = []
        center_clear = 0.5
        max_steps = 46

        for ang_deg in self._RAY_ANGLES_DEG:
            rad = math.radians(ang_deg)
            sa, ca = math.sin(rad), math.cos(rad)
            # Start cleanly outside the kart + helmet silhouette so center rays probe the open road ahead
            sx = 160.0 + sa * 34.0
            sy = 148.0 - ca * 40.0
            ex, ey = sx, sy
            steps_free = 0
            for s_i in range(1, max_steps + 1):
                nx = sx + sa * (s_i * 2.4)
                ny = sy - ca * (s_i * 1.45)
                ix, iy = int(round(nx)), int(round(ny))
                if ix < 10 or ix >= 310 or iy < 86 or iy >= 220:
                    break
                if barriers[iy, ix] > 0:
                    break
                ex, ey = nx, ny
                steps_free = s_i
            ratio = steps_free / float(max_steps)
            rays.append(((int(round(sx)), int(round(sy))), (int(round(ex)), int(round(ey))), ratio))
            # Slightly square length so genuinely deep open corridors dominate shallow noise
            weights.append(ratio * ratio + 0.02)
            angles_norm.append(ang_deg / 56.0)
            if ang_deg == 0.0:
                center_clear = ratio

        w_sum = sum(weights)
        ray_steer = sum(a * w for a, w in zip(angles_norm, weights)) / max(1e-6, w_sum)
        # Amplify slightly because uniform rays average down toward 0
        ray_steer = max(-1.0, min(1.0, ray_steer * 2.4))
        return round(ray_steer, 4), round(center_clear, 3), rays

    def _analyze_front_wall_and_road_surface(
        self,
        hsv: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        rays: list[tuple[tuple[int, int], tuple[int, int], float]],
    ) -> tuple[float, float, float]:
        """Real-time 3D situational awareness: imminent front wall dodge + smooth paved road centering.

        Returns `(front_wall_risk in [0..1], wall_escape_dir in [-1..+1], road_surface_steer in [-1..+1])`.
        """
        upper_h = hsv[4:60, :]
        sky_mask = (
            ((upper_h[:, :, 0] >= 85) & (upper_h[:, :, 0] <= 135) & (upper_h[:, :, 2] >= 115))  # blue sky
            | ((upper_h[:, :, 1] <= 65) & (upper_h[:, :, 2] >= 175))                             # bright clouds/horizon
        )
        sky_left = float(np.mean(sky_mask[:, 8:100]))
        sky_center = float(np.mean(sky_mask[:, 100:220]))
        sky_right = float(np.mean(sky_mask[:, 220:312]))

        grad = gx + gy

        wall_tex_l = float(np.mean(gx[30:105, 8:100])) / 45.0
        wall_tex_c = float(np.mean(gx[30:105, 100:220])) / 45.0
        wall_tex_r = float(np.mean(gx[30:105, 220:312])) / 45.0

        r_left = float(np.mean([r[2] for r in rays[:5]])) if len(rays) >= 15 else 0.5
        r_right = float(np.mean([r[2] for r in rays[10:15]])) if len(rays) >= 15 else 0.5

        no_sky_c = max(0.0, 1.0 - sky_center / 0.24)
        front_wall_risk = float(np.clip(no_sky_c * min(1.0, wall_tex_c * 1.35), 0.0, 1.0))

        open_left = 1.25 * sky_left + 0.25 * r_left - 0.15 * min(1.0, wall_tex_l)
        open_right = 1.25 * sky_right + 0.25 * r_right - 0.15 * min(1.0, wall_tex_r)
        wall_escape_dir = float(np.clip((open_right - open_left) * 2.2, -1.0, 1.0))

        v_ground = hsv[114:166, 20:300, 2].astype(np.float32)
        g_ground = grad[114:166, 20:300]
        surface_score = v_ground - 1.25 * g_ground
        valid_m = np.ones_like(surface_score, dtype=bool)
        valid_m[:, 106:174] = False
        valid_m[18:, :72] = False
        valid_m[40:, 228:] = False
        vals = surface_score[valid_m]
        road_surface_steer = 0.0
        if vals.size >= 80:
            thresh = float(np.percentile(vals, 68.0))
            top_mask = valid_m & (surface_score >= thresh)
            col_w = np.sum(top_mask, axis=0).astype(np.float32)
            tot = float(np.sum(col_w))
            if tot >= 30.0:
                xs = np.linspace(-1.0, 1.0, col_w.shape[0], dtype=np.float32)
                road_surface_steer = float(np.clip(np.sum(xs * col_w) / tot, -1.0, 1.0))

        return round(front_wall_risk, 3), round(wall_escape_dir, 3), round(road_surface_steer, 3)

    def analyze(
        self,
        frame_bgr: np.ndarray,
        *,
        now_mono: float | None = None,
        lookahead_px: float = 24.0,
        backing: bool = False,
    ) -> STKPerception:
        t0 = time.perf_counter()
        now = time.monotonic() if now_mono is None else float(now_mono)

        # 1. 320x240 fast optical motion + shared Sobel gradients (reused by Road Corridor & Wall detector!)
        small = cv2.resize(frame_bgr, (320, 240), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        smooth_g = cv2.GaussianBlur(gray, (5, 5), 0)
        gx = np.abs(cv2.Sobel(smooth_g, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(smooth_g, cv2.CV_32F, 0, 1, ksize=3))

        roi_g = gray[65:135, 40:280]
        if self._prev_gray is None:
            motion = 12.0
        else:
            motion = float(np.mean(np.abs(roi_g.astype(np.float32) - self._prev_gray.astype(np.float32))))
        self._prev_gray = roi_g

        stalled = motion < self.stall_delta
        stable_for = self._motion_stability.observe(stalled, now=now)
        stale_s = stable_for if stalled else 0.0

        # 2. Primary OpenCV Viterbi Perspective-Width Road Corridor & Direction (~3.5ms pure CPU!)
        road_info = self.road_detector.detect(small)
        self.last_road_pts = list(road_info["road_corridor_pts"])

        # 3. Native-resolution Minimap Locked-Loop GPS (macro progress/progress-reward/tie-breaker)
        mm_info = self.minimap.analyze(
            frame_bgr,
            lookahead_px=lookahead_px,
            is_moving=(motion >= self.stall_delta),
            now_mono=now,
            backing=backing,
        )

        # 4. 3D Edge-Barrier Free-Space Corridor Raycast + Front-Wall Dodge + Smooth Road Surface
        ray_steer, ray_clear, rays = self._raycast_3d_corridor(gray)
        self.last_rays = rays
        wall_risk, wall_escape, road_surf_steer = self._analyze_front_wall_and_road_surface(hsv, gx, gy, rays)
        view_invalid = bool(road_info["road_view_invalid"])
        if view_invalid:
            wall_risk = wall_escape = road_surf_steer = 0.0
        else:
            wall_risk = round(max(wall_risk, float(road_info["road_wall_center_risk"])), 3)
            face_escape = road_info["road_wall_escape"]
            if face_escape is not None and abs(face_escape) >= 0.15:
                wall_escape = round(face_escape, 3)
        # Ground wall_escape in OpenCV's 2D road corridor whenever the open road exit is clearly visible
        if float(road_info["road_conf"]) >= 0.30 and abs(float(road_info["road_offset_mid"])) >= 0.22:
            road_esc = float(
                np.clip(
                    0.55 * float(road_info["road_offset_mid"])
                    + 0.45 * float(np.clip(float(road_info["road_dir_deg"]) / 45.0, -1.0, 1.0)),
                    -1.0,
                    1.0,
                )
            )
            wall_escape = round(road_esc, 3)

        # 4. Adaptive road-surface HSV strip (kept as clean secondary signal & synthetic track compatibility)
        left_lane = hsv[160:194, 96:130].reshape(-1, 3)
        right_lane = hsv[160:194, 190:224].reshape(-1, 3)
        ahead_lane = hsv[104:118, 134:186].reshape(-1, 3)
        patch = np.vstack([left_lane, right_lane, ahead_lane]).astype(np.float32)
        p_med = np.median(patch, axis=0)
        p_std = np.clip(np.std(patch, axis=0), [10.0, 22.0, 24.0], [34.0, 78.0, 82.0])
        if self._road_hsv_ema is None:
            self._road_hsv_ema = p_med
            self._road_std_ema = p_std
        elif motion >= self.stall_delta:
            self._road_hsv_ema = 0.90 * self._road_hsv_ema + 0.10 * p_med
            self._road_std_ema = 0.90 * self._road_std_ema + 0.10 * p_std

        lo = np.clip(self._road_hsv_ema - 2.3 * self._road_std_ema, [0, 0, 0], [179, 255, 255]).astype(np.uint8)
        hi = np.clip(self._road_hsv_ema + 2.3 * self._road_std_ema, [0, 0, 0], [179, 255, 255]).astype(np.uint8)
        road_mask = cv2.inRange(hsv, lo, hi)
        road_mask[122:206, 134:186] = 0
        road_mask[132:, :88] = 0
        road_mask[156:, 252:] = 0
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        def _strip_center(y1: int, y2: int) -> tuple[float, float]:
            sub = road_mask[y1:y2, 20:300]
            col_counts = np.sum(sub > 0, axis=0).astype(np.float32)
            total = float(np.sum(col_counts))
            area = float(sub.shape[0] * sub.shape[1])
            ratio = total / max(1.0, area)
            if total < 25.0:
                return 0.0, ratio
            xs = np.linspace(-1.0, 1.0, sub.shape[1], dtype=np.float32)
            cx = float(np.sum(xs * col_counts) / total)
            return max(-1.0, min(1.0, cx)), ratio

        c_near, r_near = _strip_center(154, 192)
        c_mid, r_mid = _strip_center(122, 152)
        c_far, r_far = _strip_center(102, 120)
        open_ratio = 0.5 * r_near + 0.3 * r_mid + 0.2 * r_far
        hsv_curv = float(np.clip(c_far - c_near, -1.5, 1.5))

        if not mm_info.get("map_valid"):
            if r_near > 0.72 or r_near < 0.14:
                c_near = float(np.clip(0.65 * ray_steer + 0.35 * c_near, -1.0, 1.0))

        # 5. Nitro bar gauge estimation (bottom-right bright saturated cyan/blue/yellow pixels)
        n_roi = hsv[186:232, 266:315]
        nitro_mask = cv2.inRange(n_roi, np.array([15, 110, 150], np.uint8), np.array([125, 255, 255], np.uint8))
        nitro_ratio = float(np.mean(nitro_mask > 0))

        is_finished = stale_s >= 4.0 and motion < 1.0
        map_valid = bool(mm_info.get("map_valid", False))
        map_steer_deg = float(mm_info.get("map_steer_deg", 0.0))
        map_curve_deg = float(mm_info.get("map_curve_deg", 0.0))

        unified_curv = float(np.clip(map_curve_deg / 55.0, -1.5, 1.5)) if map_valid else hsv_curv

        return STKPerception(
            road_center_near=round(c_near, 4),
            road_center_mid=round(c_mid, 4),
            road_center_far=round(c_far, 4),
            curvature=round(unified_curv, 4),
            open_ratio=round(open_ratio, 4),
            motion_delta=round(motion, 2),
            nitro_ratio=round(nitro_ratio, 3),
            stale_s=round(stale_s, 2),
            is_finished_hint=is_finished,
            map_detected=bool(mm_info.get("map_detected", False)),
            map_valid=map_valid,
            map_steer_deg=round(map_steer_deg, 2),
            map_curve_deg=round(map_curve_deg, 2),
            map_rejoin_deg=mm_info.get("map_rejoin_deg"),
            map_bend_deg=float(mm_info.get("map_bend_deg", 0.0)),
            map_route_valid=bool(mm_info.get("map_route_valid", False)),
            map_route_offset_px=float(mm_info.get("map_route_offset_px", 0.0)),
            map_route_halfwidth_px=float(mm_info.get("map_route_halfwidth_px", 0.0)),
            map_route_grade=float(mm_info.get("map_route_grade", 0.0)),
            map_off_track_px=float(mm_info.get("map_off_track_px", 0.0)),
            map_step_progress=float(mm_info.get("map_step_progress", 0.0)),
            map_speed_px=float(mm_info.get("map_speed_px", 0.0)),
            map_lap_pct=float(mm_info.get("map_lap_pct", 0.0)),
            map_wrong_way=bool(mm_info.get("map_wrong_way", False)),
            map_stuck_spin=bool(mm_info.get("map_stuck_spin", False)),
            map_teleported=bool(mm_info.get("map_teleported", False)),
            ray_steer=ray_steer,
            ray_front_clear=ray_clear,
            front_wall_risk=wall_risk,
            wall_escape_dir=wall_escape,
            road_surface_steer=road_surf_steer,
            road_offset_near=float(road_info["road_offset_near"]),
            road_offset_mid=float(road_info["road_offset_mid"]),
            road_offset_far=float(road_info["road_offset_far"]),
            road_dir_deg=float(road_info["road_dir_deg"]),
            road_curve_deg=float(road_info["road_curve_deg"]),
            road_conf=float(road_info["road_conf"]),
            road_water_ratio=float(road_info["road_water_ratio"]),
            road_view_invalid=view_invalid,
            road_water_ahead=float(road_info["road_water_ahead"]),
            road_water_escape=float(road_info["road_water_escape"]),
            road_corridor_pts=list(road_info["road_corridor_pts"]),
            proc_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


def render_debug_overlay(
    frame_bgr: np.ndarray,
    analyzer: STKVisionAnalyzer,
    perc: STKPerception,
    desired_keys: set[str],
    *,
    label: str = "",
    vlm_bias: float = 0.0,
    sector_bias: float = 0.0,
    local_action: str = "",
    local_ms: float = 0.0,
    steer_cmd: float | None = None,
    road_state: str = "",
) -> np.ndarray:
    """Render 480x360 diagnostic overlay showing OpenCV Road Corridor + Direction Arrow + Local 0.8B HUD."""
    vis = cv2.resize(frame_bgr, (480, 360), interpolation=cv2.INTER_AREA)
    sx_r, sy_r = 480.0 / 320.0, 360.0 / 240.0

    # 1. Draw translucent cyan OpenCV Viterbi Road Corridor + magenta centerline + bright yellow road direction arrow!
    pts = perc.road_corridor_pts or analyzer.last_road_pts
    if len(pts) >= 2:
        ov = vis.copy()
        poly_pts = [(int(round(lx * sx_r)), int(round(cy * sy_r))) for cy, lx, _cx, _rx in pts] + [
            (int(round(rx * sx_r)), int(round(cy * sy_r))) for cy, _lx, _cx, rx in reversed(pts)
        ]
        corridor_col = (40, 120, 255) if perc.road_water_ratio >= 0.25 else (235, 225, 40)
        cv2.fillPoly(ov, [np.array(poly_pts, dtype=np.int32)], corridor_col)
        cv2.addWeighted(ov, 0.34, vis, 0.66, 0, vis)
        center_pts = np.array([(int(round(cx * sx_r)), int(round(cy * sy_r))) for cy, _lx, cx, _rx in pts], dtype=np.int32)
        cv2.polylines(vis, [center_pts], False, (255, 0, 255), 2, cv2.LINE_AA)
        aim_x = 0.45 * pts[min(3, len(pts) - 1)][2] + 0.55 * pts[min(4, len(pts) - 1)][2]
        cv2.arrowedLine(
            vis,
            (int(round(160 * sx_r)), int(round(178 * sy_r))),
            (int(round(aim_x * sx_r)), int(round(118 * sy_r))),
            (0, 255, 255),
            2,
            cv2.LINE_AA,
            tipLength=0.22,
        )

    # 2. Draw minimap inset on bottom-left
    md = analyzer.minimap.last_debug
    if md.mm_bgr is not None:
        mm_v = md.mm_bgr.copy()
        if md.track_mask is not None:
            mm_v[md.track_mask > 0] = (0, 210, 0)
        if md.player_xy is not None:
            px, py = int(round(md.player_xy[0])), int(round(md.player_xy[1]))
            cv2.circle(mm_v, (px, py), 6, (0, 0, 255), 2)
            if md.heading is not None:
                hx, hy = md.heading
                cv2.arrowedLine(mm_v, (px, py), (int(px + hx * 20), int(py + hy * 20)), (255, 80, 0), 2)
            if md.near_target is not None:
                tx, ty = int(round(md.near_target[0])), int(round(md.near_target[1]))
                cv2.arrowedLine(mm_v, (px, py), (tx, ty), (0, 255, 255), 2)
                cv2.circle(mm_v, (tx, ty), 4, (255, 255, 0), -1)
            if md.far_target is not None:
                fx, fy = int(round(md.far_target[0])), int(round(md.far_target[1]))
                cv2.circle(mm_v, (fx, fy), 3, (255, 0, 255), -1)
        mh, mw = mm_v.shape[:2]
        tw = 132
        th = min(175, int(round(mh * (tw / float(mw)))))
        mm_fit = cv2.resize(mm_v, (tw, th), interpolation=cv2.INTER_AREA)
        vis[360 - th : 360, 0:tw] = mm_fit
        cv2.rectangle(vis, (0, 360 - th), (tw, 359), (255, 255, 255), 1)

    # 3. Top telemetry HUD: OpenCV Road + Local 0.8B Decision + Hazard + Keys
    cv2.rectangle(vis, (0, 0), (480, 50), (18, 20, 26), -1)
    lm_tag = f" 0.8B:{local_action}({local_ms:.0f}ms)" if local_action else ""
    haz_tag = ""
    if perc.road_water_ratio >= 0.25:
        haz_tag += f" H2O:{int(perc.road_water_ratio*100)}%"
    if perc.front_wall_risk >= 0.45:
        haz_tag += f" WALL:{perc.front_wall_risk:.1f}"
    if abs(sector_bias) >= 0.05:
        haz_tag += f" MEM:{sector_bias:+.2f}"
    if abs(vlm_bias) >= 0.05:
        haz_tag += f" VLM:{vlm_bias:+.2f}"
    road_txt = f"ROAD:m={perc.road_offset_mid:+.2f} d={perc.road_dir_deg:+.0f}d"
    gps_txt = f" lap={perc.map_lap_pct:.0f}%" if perc.map_valid else ""
    hud1 = f"{label} {road_txt}{lm_tag}{haz_tag}{gps_txt}"
    cv2.putText(vis, hud1[:84], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.line(vis, (140, 35), (340, 35), (90, 95, 110), 2)
    cv2.line(vis, (240, 28), (240, 42), (255, 255, 255), 1)
    cv2.putText(vis, road_state, (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"[{','.join(sorted(desired_keys))}]", (345, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 245, 255), 1, cv2.LINE_AA)
    if steer_cmd is not None:
        norm_s = max(-1.0, min(1.0, float(steer_cmd)))
    elif perc.road_conf > 0.0:
        norm_s = max(-1.0, min(1.0, 0.55 * perc.road_offset_mid + 0.45 * (perc.road_dir_deg / 45.0)))
    else:
        norm_s = max(-1.0, min(1.0, perc.map_steer_deg / 45.0 if perc.map_valid else perc.ray_steer))
    bx = int(240 + norm_s * 95)
    bar_col = (40, 90, 255) if (perc.front_wall_risk >= 0.52 or perc.road_water_ratio >= 0.25) else ((0, 230, 255) if "LEFT" in desired_keys or "RIGHT" in desired_keys else (130, 220, 140))
    cv2.line(vis, (240, 35), (bx, 35), bar_col, 5)
    return vis


# ---------------------------------------------------------------------------
# 3. Tier-1 Cerebellum Controller (3D Environment-First + Human Micro-Feathering)
# ---------------------------------------------------------------------------


class STKCerebellumController:
    """25Hz OpenCV-Road + Local-0.8B-Model controller with human keyboard micro-feathering.

    Directly solves keyboard racing over-steering, blind minimap driving, and slow cloud VLMs:
      1. **OpenCV Road Corridor + Local 0.8B Model Primary**: 5ms OpenCV Viterbi road centerline
         & direction fused with ~135ms (~7Hz) local `chinese-decision-0.8b` tactical decisions;
         minimap GPS is demoted to a gentle macro tie-breaker (<= 0.35 weight, drops to 0.08 on hazards).
      2. **Human Micro-Feathering Finger Rhythm**: crisp 38-84ms light taps AND `max_hold_ms`
         (default 105ms) followed by mandatory 42ms release breath so steering never whips!
      3. **Verified Local Self-Learning**: seamlessly applies sign-verified cross-round sector
         memory (`learned_sectors.json`) + pure-NumPy online policy (`local_road_policy.npz`).
    """

    def __init__(self, params: dict[str, float] | None = None) -> None:
        self.params = dict(DEFAULT_STK_PARAMS)
        if params:
            self.params.update({k: float(v) for k, v in params.items() if k in STK_PARAM_BOUNDS})
        self._prev_err: float | None = None
        self._d_err_ema: float = 0.0
        self._hold_dir: str = ""
        self._hold_until: float = 0.0
        self._release_until_t: float = 0.0
        self._brake_until: float = 0.0
        self._next_brake_at: float = 0.0
        self._recovering: bool = False
        self._committed_steer = False
        self._blocked_since: float | None = None
        self._backout_started = 0.0
        self._backout_turn = ""
        self._next_backout_at = 0.0
        self._drive_seen_until = 0.0
        self.last_steer_cmd: float = 0.0
        self.road_state: str = "unknown"
        self.key_deadlines: dict[str, float] = {}

    def reset_state(self) -> None:
        self._prev_err = None
        self._d_err_ema = 0.0
        self._hold_dir = ""
        self._hold_until = 0.0
        self._release_until_t = 0.0
        self._brake_until = 0.0
        self._next_brake_at = 0.0
        self._recovering = False
        self._committed_steer = False
        self._blocked_since = None
        self._backout_started = 0.0
        self._backout_turn = ""
        self._next_backout_at = 0.0
        self._drive_seen_until = 0.0
        self.last_steer_cmd = 0.0
        self.road_state = "unknown"
        self.key_deadlines.clear()

    def compute_steer_signal(
        self,
        p: STKPerception,
        *,
        local_steer: float = 0.0,
        local_hazard: float = 0.0,
        local_conf: float = 0.0,
        policy_bias: float = 0.0,
        vlm_bias: float = 0.0,
        vlm_hazard: float = 0.0,
        sector_bias: float = 0.0,
        recovering: bool = False,
    ) -> tuple[float, float]:
        """Return `(fused_err in [-1, 1], effective_corner_deg >= 0)` driven by OpenCV Road + Local 0.8B Model."""
        map_w = min(0.35, float(self.params.get("map_weight", 0.24)))
        road_steer = float(np.clip(
            0.18 * p.road_offset_near + 0.42 * p.road_offset_mid + 0.40 * np.clip(p.road_dir_deg / 45.0, -1.0, 1.0),
            -1.0, 1.0,
        ))
        rejoin_deg = p.map_rejoin_deg if p.map_rejoin_deg is not None else p.map_steer_deg
        if p.map_route_valid:
            angle = rejoin_deg if recovering and p.map_off_track_px > 1.3 and abs(rejoin_deg) <= 105.0 else p.map_steer_deg
            return float(np.clip(angle / 66.0, -1.0, 1.0)), max(abs(p.map_bend_deg), abs(angle) * 0.52)
        if p.road_view_invalid:
            return (float(np.clip(rejoin_deg / 48.0, -1.0, 1.0)) if p.map_valid else 0.0), 60.0
        water_risk = max(p.road_water_ratio, p.road_water_ahead)
        if water_risk >= 0.20 and abs(p.road_water_escape) >= 0.30:
            return math.copysign(max(0.44, abs(p.road_water_escape) * 0.85), p.road_water_escape), 55.0
        if p.front_wall_risk >= 0.74 and abs(p.wall_escape_dir) >= 0.18:
            return math.copysign(max(0.48, abs(p.wall_escape_dir)), p.wall_escape_dir), 60.0
        if recovering:
            if p.map_valid and (p.map_off_track_px >= 1.5 or p.map_wrong_way):
                visible_edge = (
                    not p.map_wrong_way and p.map_off_track_px <= 4.0 and p.road_conf >= 0.43
                    and abs(p.road_offset_near) >= 0.30 and p.road_offset_near * road_steer > 0.0
                )
                if visible_edge and p.road_offset_near * rejoin_deg < 0.0:
                    return math.copysign(max(0.48, abs(road_steer)), p.road_offset_near), 42.0
                return float(np.clip(rejoin_deg / 48.0, -1.0, 1.0)), max(32.0, abs(rejoin_deg))
            if p.road_conf >= 0.32 and abs(road_steer) >= 0.14 and max(p.road_water_ratio, p.road_water_ahead) >= 0.20:
                return road_steer, 55.0
            if p.road_conf >= 0.32:
                # Follow the visible edge back onto the road before aiming farther along the bend.
                if abs(p.road_offset_near) >= 0.22:
                    return float(np.clip(1.4 * p.road_offset_near, -1.0, 1.0)), 32.0
                return road_steer, 32.0
        if p.road_water_ahead >= 0.20 and p.road_conf >= 0.32 and abs(road_steer) >= 0.14:
            return road_steer, 55.0

        if p.road_conf > 0.0:
            vision_steer = road_steer

            if p.map_valid:
                map_err = float(np.clip(p.map_steer_deg / 42.0, -1.0, 1.0))
                if p.road_water_ratio >= 0.20 or p.front_wall_risk >= 0.48:
                    eff_map_w = 0.08
                elif p.road_conf < 0.32:
                    eff_map_w = 0.35 + map_w
                elif road_steer * map_err < 0.0 and abs(road_steer) >= 0.17:
                    eff_map_w = 0.08
                else:
                    eff_map_w = map_w
                fused = (1.0 - eff_map_w) * vision_steer + eff_map_w * map_err
                corner_deg = max(abs(p.road_dir_deg), abs(p.road_curve_deg),
                                 min(44.0, 0.65 * abs(p.map_curve_deg)), abs(p.map_bend_deg))
            else:
                fused = vision_steer if p.road_conf >= 0.32 else 0.50 * vision_steer
                corner_deg = max(abs(p.road_dir_deg), abs(p.road_curve_deg), abs(p.curvature) * 65.0)

            # Priority 1A: River / Water Trap immediate escape along OpenCV dry-bank corridor!
            if p.road_water_ratio >= 0.25 and abs(road_steer) >= 0.15:
                water_w = min(0.85, 0.45 + p.road_water_ratio * 0.45)
                fused = (1.0 - water_w) * fused + water_w * road_steer
                corner_deg = max(corner_deg, 55.0)
        else:
            # Compatibility path for bare STKPerception objects (e.g. unit tests without OpenCV road fields)
            steer_3d = float(
                np.clip(
                    0.48 * p.ray_steer
                    + 0.34 * p.road_surface_steer
                    + 0.18 * (0.55 * p.road_center_near + 0.45 * p.road_center_far),
                    -1.0,
                    1.0,
                )
            )
            if p.map_valid:
                map_err = float(np.clip(p.map_steer_deg / 42.0, -1.0, 1.0))
                fused = 0.55 * map_err + 0.45 * steer_3d
                corner_deg = max(abs(p.map_steer_deg), abs(p.map_curve_deg), abs(p.map_bend_deg))
            else:
                fused = float(np.clip(0.55 * p.road_center_near + 0.45 * p.road_center_far, -1.0, 1.0))
                corner_deg = max(abs(p.curvature) * 65.0, abs(p.road_center_far) * 55.0)

        # Priority 1B: Real-time 3D Imminent Front-Wall Dodge overrides blind minimap!
        if p.front_wall_risk >= 0.52 and abs(p.wall_escape_dir) >= 0.10:
            dodge_w = min(0.80, (p.front_wall_risk - 0.40) * 1.45)
            fused = (1.0 - dodge_w) * fused + dodge_w * p.wall_escape_dir
            corner_deg = max(corner_deg, p.front_wall_risk * 58.0)

        # Limit asynchronous suggestions and learned biases to the current geometric direction.
        if abs(fused) >= 0.12:
            if fused * local_steer > 0.0 and local_conf > 0.05:
                model_weight = min(0.18, float(self.params["local_model_weight"]) * local_conf)
                fused += model_weight * (local_steer - fused)
            for bias in (sector_bias, policy_bias, vlm_bias):
                if fused * bias > 0.0:
                    fused += math.copysign(min(0.065, abs(bias) * 0.25), fused)
        if local_hazard >= 0.60 and fused * local_steer > 0.0:
            corner_deg = max(corner_deg, float(local_hazard) * 55.0)
        if vlm_hazard >= 0.65 and fused * vlm_bias > 0.0:
            corner_deg = max(corner_deg, vlm_hazard * 55.0)

        return float(np.clip(fused, -1.0, 1.0)), corner_deg

    def decide_keys(
        self,
        p: STKPerception,
        *,
        tick_idx: int,
        now_mono: float | None = None,
        local_steer: float = 0.0,
        local_throttle: float = 1.0,
        local_hazard: float = 0.0,
        local_conf: float = 0.0,
        policy_bias: float = 0.0,
        vlm_bias: float = 0.0,
        vlm_throttle: float = 1.0,
        vlm_hazard: float = 0.0,
        sector_bias: float = 0.0,
        sector_throttle: float = 1.0,
        sector_hold_scale: float = 1.0,
        allow_letter_keys: bool = True,
        allow_item_fire: bool = True,
    ) -> set[str]:
        now = float(now_mono) if now_mono is not None else (tick_idx * 0.04)
        params = DEFAULT_STK_PARAMS if p.map_route_valid else self.params
        steer_gain = float(params["steer_gain"])
        deadzone = float(params["deadzone"])
        kd_damp = float(params["kd_damp"])
        self.key_deadlines.clear()
        path_verified = (p.map_route_valid and abs(p.map_route_offset_px) <= p.map_route_halfwidth_px * 0.65
                         and abs(p.map_steer_deg) <= 22 and not p.road_view_invalid)
        water_risk = corroborated_preview_risk(p.road_water_ahead, p.road_water_ratio, path_verified=path_verified)
        visual_edge = p.road_conf >= 0.32 and abs(p.road_offset_near) >= (0.22 if self._recovering else 0.38)
        map_edge = p.map_valid and p.map_off_track_px >= (1.5 if self._recovering else 2.5)
        self._recovering = visual_edge or map_edge or p.map_wrong_way or p.road_water_ratio >= 0.25
        if p.map_route_valid:
            self._recovering = p.map_off_track_px >= (0.30 if self._recovering else 0.75) or p.map_wrong_way
        if p.road_view_invalid:
            self.road_state = "lost-view"
        elif self._recovering:
            self.road_state = "rejoin"
        elif 0.0 < p.road_conf < 0.32 and not p.map_route_valid:
            self.road_state = "uncertain"
        else:
            self.road_state = "on-road" if p.road_conf > 0.0 or p.map_valid else "unknown"
        hold_scale = 1.0 if self._recovering or p.map_route_valid else max(0.80, min(1.0, float(sector_hold_scale)))
        max_hold_s = float(params["max_hold_ms"]) * hold_scale / 1000.0

        err, corner_deg = self.compute_steer_signal(
            p,
            local_steer=local_steer,
            local_hazard=local_hazard,
            local_conf=local_conf,
            policy_bias=policy_bias,
            vlm_bias=vlm_bias,
            vlm_hazard=vlm_hazard,
            sector_bias=sector_bias,
            recovering=self._recovering,
        )
        self.last_steer_cmd = round(err, 3)

        climbing = (
            p.map_route_valid and p.map_route_grade >= 0.10 and p.map_off_track_px <= 0.65
            and abs(p.map_steer_deg) <= 35.0 and not p.road_view_invalid and water_risk < 0.20
        )

        # When wedged against a wall, forward steering alone cannot create turning room.
        can_back_out = not p.road_view_invalid and p.road_water_ratio < 0.25 and not p.map_teleported
        slow = p.map_speed_px < 1.5 if p.map_detected or p.map_valid else p.stale_s >= 0.5
        obstacle_visible = (p.front_wall_risk >= 0.65 and not climbing) or (map_edge and p.stale_s >= 0.65)
        no_response = p.map_valid and p.map_speed_px < 0.65 and now < self._drive_seen_until
        blocked = can_back_out and slow and (obstacle_visible or no_response)
        if blocked:
            if self._blocked_since is None:
                self._blocked_since = now
            if now >= self._next_backout_at and now - self._blocked_since >= (0.40 if obstacle_visible else 0.90):
                self._backout_started = now
                self._next_backout_at = now + 2.0
                self._hold_dir = ""
                self._release_until_t = now
                exit_dir = p.wall_escape_dir if p.front_wall_risk >= 0.65 and abs(p.wall_escape_dir) >= 0.18 else err
                if no_response and p.front_wall_risk < 0.65 and p.map_valid and abs(p.map_steer_deg) >= 19.0:
                    exit_dir = p.map_steer_deg / 48.0
                self._backout_turn = ("LEFT" if exit_dir > 0 else "RIGHT") if abs(exit_dir) >= 0.18 else ""
            elif now >= self._next_backout_at:
                self.road_state = "blocked"
        else:
            self._blocked_since = None
        if can_back_out and self._next_backout_at and now < self._backout_started + 0.68:
            self.road_state = "back-out"
            keys = {"DOWN"}
            if self._backout_turn and now >= self._backout_started + 0.23:
                keys.add(self._backout_turn)
            for key in keys:
                self.key_deadlines[key] = self._backout_started + 0.68
            return keys
        if not can_back_out:
            self._backout_started = -math.inf

        if self._prev_err is None:
            raw_d = 0.0
        else:
            raw_d = max(-0.35, min(0.35, err - self._prev_err))
        self._prev_err = err
        self._d_err_ema = 0.55 * self._d_err_ema + 0.45 * raw_d

        # Anticipate the correction easing out, without reversing for a one-frame derivative.
        abs_pd = max(0.0, min(1.0, abs(err) + math.copysign(1.0, err) * kd_damp * 0.45 * self._d_err_ema))
        cmd = abs_pd * steer_gain
        steer_key = "RIGHT" if err > 0 else "LEFT"

        keys: set[str] = set()

        # Use lookahead curvature to slow before turning, with brief brake taps only while moving fast.
        eff_haz = max(p.front_wall_risk, water_risk)
        wall_threshold = 0.75 if p.map_route_valid and p.map_off_track_px <= 0.3 else 0.50
        cautious = self._recovering or p.road_view_invalid or p.front_wall_risk >= wall_threshold or water_risk >= 0.18
        if climbing:
            target_speed, throttle_duty = 8.5, 1.0
        elif cautious:
            target_speed, throttle_duty = 3.4, 0.61
        elif p.map_route_valid:
            target_speed = float(np.interp(corner_deg, [0.0, 18.0, 35.0, 60.0], [9.0, 7.5, 5.8, 4.1]))
            throttle_duty = 1.0
        elif corner_deg >= 18.0:
            target_speed = float(np.interp(corner_deg, [18.0, 32.0, 48.0, 70.0], [7.0, 5.6, 4.3, 3.7]))
            throttle_duty = 0.68 if corner_deg >= 32.0 else 0.80
        else:
            target_speed, throttle_duty = math.inf, 1.0
        if self.road_state == "uncertain" and not p.map_route_valid:
            target_speed = min(5.2, target_speed)
            throttle_duty = min(0.64 if p.map_valid else 0.48, throttle_duty)
        if abs(err) >= 0.16 and not cautious and not p.map_route_valid:
            if local_steer * err > 0.0:
                throttle_duty = min(throttle_duty, max(0.60, local_throttle))
            if vlm_bias * err > 0.0:
                throttle_duty = min(throttle_duty, max(0.60, vlm_throttle))
            if sector_bias * err > 0.0:
                throttle_duty = min(throttle_duty, max(0.60, sector_throttle))
        if p.map_valid and p.map_speed_px > max(4.6, target_speed + 0.8) and now >= self._next_brake_at:
            self._brake_until = now + (0.10 if cautious or corner_deg >= 44.0 else 0.075)
            self._next_brake_at = now + 0.23
        if now < self._brake_until and p.map_valid and p.map_speed_px > target_speed:
            keys.add("DOWN")
            self.key_deadlines["DOWN"] = self._brake_until
        elif (water_risk < 0.28 or abs(err) >= 0.18) and (
            not p.road_view_invalid or (p.map_valid and p.road_water_ratio < 0.78)
        ) and (
            not p.map_valid or p.map_speed_px <= target_speed
        ):
            # Once slow enough, keep rolling so the steering can actually turn the kart back onto the road.
            if (p.map_valid and p.map_speed_px < 2.8) or now % 0.24 < throttle_duty * 0.24:
                keys.add("UP")
                if throttle_duty < 1.0 and (not p.map_valid or p.map_speed_px >= 2.8):
                    self.key_deadlines["UP"] = now - now % 0.24 + throttle_duty * 0.24

        # Hold a confirmed bend or recovery direction across frames; use short taps for centering.
        committed = abs(err) >= 0.25 and (self._recovering or water_risk >= 0.18 or (
            corner_deg >= 30.0 and (p.road_conf >= 0.30 or abs(p.map_bend_deg) >= 28.0)
        ))
        if p.map_route_valid:
            committed = abs(err) >= 0.78 and (p.map_off_track_px >= 0.8 or p.map_wrong_way)
        if self._committed_steer and not committed:
            self._hold_dir = ""
            self._release_until_t = now
        self._committed_steer = committed
        if self._hold_dir and now >= self._hold_until:
            self._hold_dir = ""
        effective_deadzone = min(deadzone, 0.065) if p.road_conf >= 0.42 or cautious else deadzone
        if committed:
            if self._hold_dir != steer_key or self._hold_until - now < 0.08:
                self._hold_until = now + 0.17
            self._hold_dir = steer_key
            keys.add(steer_key)
            self.key_deadlines[steer_key] = self._hold_until
        elif min(abs(err), abs_pd) <= effective_deadzone:
            self._hold_dir = ""
        else:
            if cmd < 0.30 and p.front_wall_risk < 0.55 and p.road_water_ratio < 0.25:
                tap_s, rest_s = min(0.038, max_hold_s), 0.068
            elif cmd < 0.58 and p.front_wall_risk < 0.62 and p.road_water_ratio < 0.30:
                tap_s, rest_s = min(0.060, max_hold_s), 0.046
            elif cmd < 0.88 and p.front_wall_risk < 0.72:
                tap_s, rest_s = min(0.084, max_hold_s), 0.038
            else:
                tap_s, rest_s = max_hold_s, 0.030
            if self._hold_dir != steer_key and (self._hold_dir or now >= self._release_until_t):
                self._hold_dir = steer_key
                self._hold_until = now + tap_s
                self._release_until_t = self._hold_until + rest_s
            if self._hold_dir == steer_key:
                keys.add(steer_key)
                self.key_deadlines[steer_key] = self._hold_until

        # 3. Skid / Drift (`V`): strictly reserved for genuine high-speed sweepers (skipped when IME risky!)
        if allow_letter_keys and not p.map_route_valid and not cautious and "DOWN" not in keys and ("LEFT" in keys or "RIGHT" in keys) and p.front_wall_risk < 0.45 and p.road_water_ratio < 0.20:
            if p.map_valid:
                if p.map_speed_px >= 8.0 and 44.0 <= abs(p.map_steer_deg) <= 64.0 and p.map_off_track_px <= 4.5:
                    keys.add("V")
            elif corner_deg >= 44.0:
                keys.add("V")
            if "V" in keys:
                self.key_deadlines["V"] = self._hold_until

        # 4. Nitro (`N`) ONLY on clean open straights (skipped when Chinese IME risky so '你/那' never pops up!)
        straight_ok = (
            not cautious
            and not p.map_route_valid
            and self.road_state != "uncertain"
            and "UP" in keys
            and abs(err) <= max(0.14, deadzone * 1.6)
            and corner_deg < 24.0
            and eff_haz < 0.40
            and p.map_off_track_px <= 5.0
        )
        if allow_letter_keys and straight_ok and p.nitro_ratio >= 0.08:
            keys.add("N")

        # 5. Periodically fire collected powerups safely on straights (disabled in solo 1-kart mode or when IME risky)
        if allow_letter_keys and allow_item_fire and tick_idx % 45 == 0 and straight_ok:
            keys.add("SPACE")

        if "UP" in keys:
            self._drive_seen_until = now + 0.48
        return keys


# ---------------------------------------------------------------------------
# 4. Window Helper & Multi-Round Self-Evolution Runner
# ---------------------------------------------------------------------------


def _window_client_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Return physical client-area `(x, y, w, h)` for `hwnd` even if not yet foreground."""
    if sys.platform != "win32" or not hwnd:
        return None
    from ctypes import wintypes as wt

    u = ctypes.windll.user32
    cr = wt.RECT()
    pt = wt.POINT(0, 0)
    if u.GetClientRect(wt.HWND(hwnd), ctypes.byref(cr)) and u.ClientToScreen(wt.HWND(hwnd), ctypes.byref(pt)):
        w, h = int(cr.right - cr.left), int(cr.bottom - cr.top)
        if w > 120 and h > 100:
            return (int(pt.x), int(pt.y), w, h)
    wr = wt.RECT()
    if u.GetWindowRect(wt.HWND(hwnd), ctypes.byref(wr)):
        w, h = int(wr.right - wr.left), int(wr.bottom - wr.top)
        if w > 120 and h > 100:
            return (int(wr.left), int(wr.top), w, h)
    return None


def find_stk_window(*, pid: int | None = None) -> tuple[int, str, tuple[int, int, int, int]] | None:
    """Locate visible SuperTuxKart window `(hwnd, title, (x, y, w, h))` on current desktop."""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes as wt
    from ...executor.windows_local import Desktop

    d = Desktop()
    try:
        d.physical_pixels()
    except Exception:  # noqa: BLE001
        pass
    found: list[tuple[int, str, tuple[int, int, int, int]]] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def _cb(hwnd, _):
        if d.user.IsWindowVisible(hwnd):
            if pid is not None:
                wpid = wt.DWORD(0)
                d.user.GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(wpid))
                if int(wpid.value) != int(pid):
                    return True
            title = d.window_title(hwnd)
            if title and ("supertuxkart" in title.lower() or "tuxkart" in title.lower()):
                rect = _window_client_rect(int(hwnd))
                if rect is not None:
                    found.append((int(hwnd), title, rect))
        return True

    d.user.EnumWindows(WNDENUMPROC(_cb), 0)
    return found[0] if found else None


def _foreground_info() -> tuple[int, str]:
    """Return `(hwnd, title)` of the current foreground window on Windows."""
    if sys.platform != "win32":
        return (0, "")
    from ctypes import wintypes as wt

    u = ctypes.windll.user32
    fg = int(u.GetForegroundWindow() or 0)
    if not fg:
        return (0, "")
    buf = ctypes.create_unicode_buffer(512)
    u.GetWindowTextW(wt.HWND(fg), buf, len(buf))
    return (fg, buf.value)


def _is_foreground(hwnd: int) -> bool:
    """Check whether `hwnd` is currently the active foreground window."""
    if sys.platform != "win32" or not hwnd:
        return True
    return int(ctypes.windll.user32.GetForegroundWindow() or 0) == hwnd


def _disable_window_ime(hwnd: int) -> bool:
    """Force Windows Chinese IME closed / ASCII mode on `hwnd` so 'N'/'V' never pop up '你/那' & steal arrow keys!"""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        u = ctypes.windll.user32
        imm = ctypes.windll.imm32
        # 1. Request US English keyboard layout (0x04090409) if installed
        u.PostMessageW(hwnd, 0x0050, 0, 0x04090409)  # WM_INPUTLANGCHANGEREQUEST
        # 2. Force Microsoft Pinyin / IME closed & alphanumeric (ASCII) conversion mode
        ime_wnd = int(imm.ImmGetDefaultIMEWnd(hwnd) or 0)
        if ime_wnd:
            res = ctypes.c_size_t(0)
            u.SendMessageTimeoutW(ime_wnd, 0x0283, 0x0006, 0, 0x0002, 80, ctypes.byref(res))  # IMC_SETOPENSTATUS = 0
            u.SendMessageTimeoutW(ime_wnd, 0x0283, 0x0002, 0, 0x0002, 80, ctypes.byref(res))  # IMC_SETCONVERSIONMODE = 0
        return True
    except Exception:  # noqa: BLE001
        return False


def _is_ime_risky(hwnd: int) -> bool:
    """Check the game thread's layout without messaging its IME window on the control loop."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        u = ctypes.windll.user32
        tid = int(u.GetWindowThreadProcessId(hwnd, None) or 0)
        hkl = int(u.GetKeyboardLayout(tid) or 0)
        return not hkl or (hkl & 0x3FF) in {0x04, 0x11, 0x12}
    except Exception:  # noqa: BLE001
        return True


def _focus_window(hwnd: int, kb: STKKeyboard | None = None) -> bool:
    """Reliably pop SuperTuxKart in front of Windows Terminal/CMD, disable IME, and give SDL2 keyboard focus."""
    if sys.platform != "win32" or not hwnd:
        return False
    u = ctypes.windll.user32
    k32 = ctypes.windll.kernel32
    if u.IsIconic(hwnd):
        u.ShowWindow(hwnd, 9)
    # Z-order pop trick: briefly set HWND_TOPMOST (-1) then HWND_NOTOPMOST (-2) so STK rises above CMD!
    SWP_NOSIZE = 0x0001
    SWP_NOMOVE = 0x0002
    SWP_SHOWWINDOW = 0x0040
    try:
        u.SetWindowPos(hwnd, -1, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        u.SetWindowPos(hwnd, -2, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
    except Exception:  # noqa: BLE001
        pass

    fg = u.GetForegroundWindow()
    cur_tid = k32.GetCurrentThreadId()
    fg_tid = u.GetWindowThreadProcessId(fg, None) if fg else 0
    attached = False
    try:
        if fg_tid and fg_tid != cur_tid:
            attached = bool(u.AttachThreadInput(fg_tid, cur_tid, True))
        u.BringWindowToTop(hwnd)
        u.SetForegroundWindow(hwnd)
    finally:
        if attached and fg_tid:
            u.AttachThreadInput(fg_tid, cur_tid, False)
    time.sleep(0.15)

    # Always click once inside safe upper-center sky area of STK so SDL2 gets SDL_WINDOWEVENT_FOCUS_GAINED
    if kb is not None and not kb.dry_run:
        rect = _window_client_rect(hwnd)
        if rect is not None:
            x, y, w, h = rect
            kb.click_screen(x + w // 2, y + max(24, min(55, h // 12)))
            time.sleep(0.15)
    if _is_ime_risky(hwnd):
        _disable_window_ime(hwnd)
    return int(u.GetForegroundWindow()) == int(hwnd)


_FAST_MSS_TL = threading.local()


def _grab_stk_frame(rect: tuple[int, int, int, int] | None) -> np.ndarray | None:
    """Ultra-fast cropped window grab (~5ms vs ~115ms full-desktop grab -> enables real 22-25Hz driving!)."""
    if rect is not None:
        x, y, w, h = rect
        if w >= 160 and h >= 120:
            try:
                import mss

                sct = getattr(_FAST_MSS_TL, "sct", None)
                if sct is None:
                    sct = mss.MSS()
                    _FAST_MSS_TL.sct = sct
                shot = sct.grab({"left": int(x), "top": int(y), "width": int(w), "height": int(h)})
                arr = np.asarray(shot)
                if arr.ndim == 3 and arr.shape[2] >= 3 and arr.shape[0] >= 120 and arr.shape[1] >= 160:
                    return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR) if arr.shape[2] == 4 else arr
            except Exception:  # noqa: BLE001
                try:
                    old = getattr(_FAST_MSS_TL, "sct", None)
                    if old is not None:
                        old.close()
                except Exception:  # noqa: BLE001
                    pass
                _FAST_MSS_TL.sct = None

    from ...gui_agent.windows_driver import grab_desktop_bgr

    full = grab_desktop_bgr()
    if full is None or full.size == 0:
        return None
    if not rect:
        return full
    x, y, w, h = rect
    ih, iw = full.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(iw, x + w), min(ih, y + h)
    if x2 - x1 < 160 or y2 - y1 < 120:
        return full
    return full[y1:y2, x1:x2]


def _probe_drive_input(
    hwnd: int,
    rect: tuple[int, int, int, int] | None,
    kb: STKKeyboard,
    log_fn: Callable[[str], None],
    *,
    preferred_mode: str = "auto",
) -> tuple[bool, float]:
    """2-second startup self-check: test UP throttle across injection modes and lock the working one."""
    if kb.dry_run:
        return (True, 10.0)
    modes = STKKeyboard.VALID_MODES if preferred_mode == "auto" else (preferred_mode,)
    best_mode = kb.input_mode
    best_motion = 0.0
    probe_an = STKVisionAnalyzer()
    try:
        for m in modes:
            if not _is_foreground(hwnd):
                _focus_window(hwnd, kb=kb)
            if not _is_foreground(hwnd):
                _, fg_title = _foreground_info()
                log_fn(f"  [按键自检] 跳过 {m}：SuperTuxKart 不在前台（当前前台=「{fg_title}」）")
                continue
            kb.set_mode(m)
            probe_an.reset()
            f0 = _grab_stk_frame(rect)
            if f0 is None:
                return (False, 0.0)
            probe_an.analyze(f0)
            kb.set_keys({"UP"})
            peak = 0.0
            t0 = time.monotonic()
            while (time.monotonic() - t0) < 0.65:
                time.sleep(0.10)
                fr = _grab_stk_frame(rect)
                if fr is None:
                    break
                p = probe_an.analyze(fr)
                if p.motion_delta > peak:
                    peak = p.motion_delta
            kb.release_all()
            time.sleep(0.10)
            if peak > best_motion:
                best_motion = peak
                best_mode = m
            log_fn(
                f"  [按键自检] mode={m} | 峰值画面动量={peak:.2f} | send_ok={kb.send_ok} | send_err={kb.send_errors} | win_err={kb.last_win_error}"
            )
            if peak >= 2.8:
                kb.set_mode(m)
                log_fn(f"  [按键自检] 已锁定有效输入模式：{m}（画面已明显前进！）")
                return (True, peak)
    finally:
        kb.release_all()

    kb.set_mode(best_mode)
    if kb.last_win_error == 5:
        log_fn("  [诊断] Windows 返回 ERROR_ACCESS_DENIED (5)：SuperTuxKart 可能以管理员权限运行，请右键「以管理员身份运行」start_stk_bot.cmd！")
    elif best_motion < 2.8:
        log_fn(
            "  [诊断] 三种按键注入均未引起画面加速（可能原因：当前比赛已结束/显示 59:59.999、按了 ESC 暂停、或键盘未绑定）。"
            "建议用 start_stk_bot.cmd 选 [1] 自动启动全新单人计时赛！"
        )
    return (False, best_motion)


def run_stk_evolution(
    *,
    track: str = "sandtrack",
    laps: int = 1,
    rounds: int = 3,
    round_max_s: float = 90.0,
    launch_fresh: bool = False,
    stk_exe: str | Path = DEFAULT_STK_EXE,
    knowledge_root: str | Path = "logs/real_videos",
    hz: float = 25.0,
    input_mode: str = "auto",
    probe_input: bool = True,
    enable_local_model: bool = True,
    enable_live_vlm: bool = False,
    enable_visual_learning: bool = False,
    stop_check: Callable[[], bool] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run multi-round real SuperTuxKart autonomous racing powered by:
      - 5ms OpenCV Viterbi Road Corridor & Direction Detector (`STKRoadCorridorDetector`),
      - ~135ms (~7Hz) Local 0.8B Decision Model (`LocalModelDecisionPilot` via `cfg.decision.arbiter.laya`),
      - Pure-local OpenCV-verified Cross-Round Pain Memory (`TrackPainMemoryLearner`) + Pure-NumPy RL (`LocalRoadPolicy`).
    Zero slow cloud DeepSeek Flash calls during real-time racing by default!
    """
    log_fn = on_log or (lambda m: print(m, flush=True))
    root = Path(knowledge_root)
    root.mkdir(parents=True, exist_ok=True)
    task_name = f"SuperTuxKart_{track}"
    game_files = GameArtifacts(root, "supertuxkart")
    track_dir = game_files.scene("tracks", track)
    GameArtifacts.import_legacy(
        track_dir, root / "strategy_evolution" / _safe_slug(task_name),
        ("champion.json", "learned_sectors.json", "local_road_policy.npz", "evolution_log.jsonl", "EVOLUTION.md", "latest_summary.md"),
    )
    legacy_game = _slugify_game(task_name)
    GameArtifacts.import_legacy(track_dir / "experience", root / "game_memory",
                                (f"{legacy_game}.md", f"{legacy_game}.jsonl"))

    cfg = load_config("config.yaml")
    arb = getattr(getattr(cfg, "decision", None), "arbiter", None)
    laya_cfg = getattr(arb, "laya", None)
    planner = getattr(arb, "planner", None)
    # Keep between-round evolution fast & local unless cloud VLM explicitly requested
    strategist_llm = (
        make_universal_strategist_llm(planner)
        if (enable_visual_learning and planner and getattr(planner, "model", ""))
        else None
    )

    mem = BoundedMemory(track_dir / "MEMORY.md")
    exp_store = GameExperienceStore(track_dir / "experience")
    evolver = StrategyEvolver(
        track_dir.parent,
        strategist_llm=strategist_llm,
        experience_store=exp_store,
        memory=mem,
        task_dirs={task_name: track_dir},
    )
    inst_cfg = getattr(getattr(cfg, "neural", None), "instinct", None)
    stuck_s = max(2.5, float(getattr(inst_cfg, "game_stuck_seconds", 2.5)))
    instinct = InstinctLayer.default_game(
        hp_threshold=float(getattr(inst_cfg, "game_hp_threshold", 0.28)),
        stuck_seconds=stuck_s,
        store_path=game_files.directory / "conditioned_reflexes.json",
    )

    champ = evolver.load_champion(task_name, goal=f"在 SuperTuxKart 赛道 {track} 用 OpenCV 识别马路+本机 0.8B 模型实时决策并跨轮自学习", domain="game")
    if champ.params and set(STK_PARAM_BOUNDS).issubset(champ.params.keys()):
        cur_params = {k: float(champ.params[k]) for k in STK_PARAM_BOUNDS}
    else:
        # Archive incompatible legacy champion (e.g. old v4 schema) so StrategyEvolver never rolls back into stale params!
        champ_file = track_dir / "champion.json"
        if champ.params and champ_file.exists():
            try:
                champ_file.replace(track_dir / "champion.legacy_schema.bak")
                log_fn("  [架构升级] 检测到旧版参数结构的 champion.json，已归档并从 v6 新基准重新进化")
            except Exception:  # noqa: BLE001
                pass
            champ = evolver.load_champion(task_name, goal=f"在 SuperTuxKart 赛道 {track} 用 OpenCV 识别马路+本机 0.8B 模型实时决策并跨轮自学习", domain="game")
        cur_params = dict(DEFAULT_STK_PARAMS)
    kb = STKKeyboard(dry_run=False, input_mode="scancode" if input_mode == "auto" else input_mode)
    track_dir_on_disk = Path(stk_exe).parent / "data" / "tracks" / track
    track_route = STKTrackRoute.load(track_dir_on_disk) if not kb.dry_run and Path(track).name == track else None
    analyzer = STKVisionAnalyzer(track_route=track_route)
    debug_dir = track_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    # Local 0.8B Real-Time Decision Model Pilot (~135ms / ~7Hz, ZERO DeepSeek cloud latency!)
    local_pilot = LocalModelDecisionPilot(
        laya_cfg if (enable_local_model and not kb.dry_run) else None,
        min_interval_s=0.08,
        advice_ttl_s=0.42,
        on_log=log_fn,
    )
    if local_pilot.enabled:
        local_pilot.warmup()

    # Cross-round OpenCV-verified pain-memory learner & pure-NumPy online road RL policy (both auto-pack to J1900!)
    pain_learner = TrackPainMemoryLearner(
        track_dir / "learned_sectors.json",
        planner_cfg=(planner if (enable_visual_learning and not kb.dry_run) else None),
        on_log=log_fn,
    )
    road_policy = LocalRoadPolicy(track_dir / "local_road_policy.npz")
    shared_policy = LocalRoadPolicy(game_files.directory / "geometry_policy.npz", transferable=True)
    if pain_learner.lessons:
        log_fn(f"[已载入历史赛道自学习经验] 共 {len(pain_learner.lessons)} 条路段避坑记忆，本地策略已训 {road_policy.rounds_trained} 轮：")
        for r_txt in pain_learner.summary_rules()[:5]:
            log_fn(f"  - {r_txt}")

    # Optional cloud VLM judge (OFF by default in v6!)
    live_vlm = LiveVLMSituationJudge(
        planner if (enable_live_vlm and not kb.dry_run) else None,
        min_interval_s=2.4,
        advice_ttl_s=3.4,
        max_calls_per_round=28 if (enable_live_vlm and not kb.dry_run) else 0,
        on_log=log_fn,
    )

    results: list[dict[str, Any]] = []
    input_verified = False

    for r_idx in range(1, max(1, int(rounds)) + 1):
        if stop_check is not None and stop_check():
            break
        proc: subprocess.Popen[Any] | None = None
        if launch_fresh:
            exe = Path(stk_exe)
            if not exe.exists():
                raise FileNotFoundError(f"未找到 SuperTuxKart 可执行文件：{exe}")
            cmd = [
                str(exe),
                "-R",
                f"--track={track}",
                "--numkarts=1",
                f"--laps={max(1, int(laps))}",
                "--mode=1",
                "--use-keyboard=0",
                "--unlock-all",
                "-w",
                "-s",
                "1024x768",
            ]
            log_fn(f"[Round {r_idx}/{rounds}] 启动全新单人计时赛：{track} ({laps} 圈，单车无AI干扰，强制绑定键盘 0)...")
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            win = None
            for _ in range(45):
                win = find_stk_window(pid=proc.pid)
                if win is not None:
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.4)
            if win is None:
                if proc.poll() is None:
                    proc.terminate()
                raise RuntimeError("未能检测到新启动的 SuperTuxKart 窗口（若在受限沙箱桌面运行，请在正常 Windows 桌面运行 start_stk_bot.cmd）")
            hwnd_tmp, _, rect_tmp = win
            _focus_window(hwnd_tmp, kb=kb)
            wait_t0 = time.monotonic()
            hud_ready = False
            while (time.monotonic() - wait_t0) < 10.0:
                fr_w = _grab_stk_frame(_window_client_rect(hwnd_tmp) or rect_tmp)
                if fr_w is not None:
                    probe_mm = analyzer.minimap.analyze(fr_w, is_moving=False)
                    if probe_mm.get("map_detected"):
                        hud_ready = True
                        break
                time.sleep(0.35)
            log_fn(
                f"  [赛道加载] {'已检测到小地图红圈 HUD，准备开跑！' if hud_ready else '等待超时，尝试直接接管...'}"
            )
            time.sleep(0.6)
        else:
            win = find_stk_window()
            if win is None:
                raise RuntimeError("当前桌面未找到可见的 SuperTuxKart 窗口（请先打开 SuperTuxKart 或改用 --launch）")

        hwnd, title, rect = win
        focused = _focus_window(hwnd, kb=kb)
        rect = _window_client_rect(hwnd) or rect
        log_fn(
            f"  [焦点确认] 窗口=「{title}」| 前台激活={'成功' if focused else '未确认(请点击一下游戏窗口)'} "
            f"| 视口={rect} | OpenCV马路识别=开启(~5ms) | 本机0.8B模型={'开启(' + local_pilot.model_label + ')' if local_pilot.enabled else '关闭'} "
            f"| 云端VLM={'开启' if live_vlm.enabled else '关闭(避免慢延迟)'} | 避坑路段={len(pain_learner.lessons)}个"
        )
        time.sleep(0.25)

        if probe_input and not input_verified:
            ok_probe, _ = _probe_drive_input(hwnd, rect, kb, log_fn, preferred_mode=input_mode)
            input_verified = ok_probe

        analyzer.reset()
        ctrl = STKCerebellumController(cur_params)
        pain_learner.begin_round()
        road_policy.begin_round()
        shared_policy.load()
        shared_policy.begin_round()
        local_pilot.reset_round()
        local_pilot.start()
        live_vlm.reset_round()
        live_vlm.start()

        rescues = 0
        off_track_events = 0
        was_off_track = False
        slow_crawl_since: float | None = None
        water_trap_since: float | None = None
        wrong_way_since: float | None = None
        last_recalled_sector: int = -1
        minimap_progress_px = 0.0
        map_locked_ticks = 0
        route_locked_ticks = 0
        steer_ticks = 0
        nitro_ticks = 0
        drift_ticks = 0
        wall_dodge_ticks = 0
        water_dodge_ticks = 0
        rejoin_ticks = 0
        shared_policy_bias_ticks = 0
        shared_policy_rounds_at_start = shared_policy.rounds_trained
        rejoin_attempts = 0
        rejoin_successes = 0
        rejoin_active = False
        rejoin_stable_since: float | None = None
        rejoin_forward_px = 0.0
        rejoin_origin_pct = 0.0
        backout_attempts = 0
        brake_ticks = 0
        ime_block_ticks = 0
        capture_ms_sum = 0.0
        vision_ms_sum = 0.0
        motion_sum = 0.0
        max_motion_seen = 0.0
        err_sum = 0.0
        ticks = 0
        aborted = False
        stalled_no_motion = False
        finished_early = False
        focus_paused = False
        t_start = time.monotonic()
        straight_until = t_start + (0.65 if not kb.dry_run else 0.0)
        rescue_cooldown_until = t_start + (4.5 if not kb.dry_run else 0.0)
        last_hb = t_start
        last_tick_m = t_start
        last_snap = t_start - 2.0
        last_film_snap = t_start - 10.0
        film_interval = max(3.5, float(round_max_s) / 6.5)
        last_rect_refresh = t_start
        last_steer_dir = 0
        last_drifting = False
        last_backing = False
        backout_grace_until = 0.0
        last_lap_pct: float | None = None
        lap_crossings = 0
        lap_armed = False
        progress_lap_pct: float | None = None
        last_forward_at = t_start
        last_steer_sent_at = t_start
        last_steer_deadline = t_start
        interval = 1.0 / max(5.0, float(hz))
        events: list[str] = []
        filmstrip_frames: list[np.ndarray] = []

        log_fn(f"[Round {r_idx}/{rounds}] 开始接管「{title}」| 模式={kb.input_mode} | 参数={json.dumps(cur_params, ensure_ascii=False)} (按 F9 随时急停)")
        try:
            while (time.monotonic() - t_start) < float(round_max_s):
                if kb.f9_pressed() or (stop_check is not None and stop_check()):
                    aborted = True
                    events.append("用户按 F9 或停止按钮触发急停接管")
                    log_fn("  [本能急停] 检测到停止信号，立即释放全部按键并退出！")
                    break

                if not _is_foreground(hwnd):
                    if not focus_paused:
                        kb.release_all()
                        last_steer_dir = 0
                        last_drifting = False
                        last_backing = False
                        _, fg_title = _foreground_info()
                        log_fn(
                            f"  [暂停接管] SuperTuxKart 失去前台焦点（当前前台=「{fg_title or '未知'}」），已松开全部按键；切回游戏窗口即可自动继续，按 F9 退出"
                        )
                        focus_paused = True
                    time.sleep(0.15)
                    continue
                if focus_paused:
                    focus_paused = False
                    rect = _window_client_rect(hwnd) or rect
                    analyzer.reset_motion()
                    ctrl.reset_state()
                    last_tick_m = time.monotonic()
                    log_fn("  [恢复接管] SuperTuxKart 已回到前台，恢复自主驾驶！")

                tick_started = time.monotonic()
                if (tick_started - last_rect_refresh) >= 1.0:
                    rect = _window_client_rect(hwnd) or rect
                    last_rect_refresh = tick_started

                capture_started = time.monotonic()
                frame = _grab_stk_frame(rect)
                if frame is None:
                    raise RuntimeError("截屏失败（BitBlt 拒绝访问：当前终端无权访问交互桌面，请在正常桌面运行 start_stk_bot.cmd）")
                now_m = time.monotonic()
                capture_ms_sum += 1000.0 * (now_m - capture_started)

                if last_steer_dir != 0:
                    held_s = min(now_m, last_steer_deadline) - max(last_tick_m, last_steer_sent_at)
                    analyzer.minimap.predict_yaw(-last_steer_dir if last_backing else last_steer_dir, held_s, drifting=last_drifting)
                last_tick_m = now_m

                perc = analyzer.analyze(frame, now_mono=now_m, lookahead_px=float(cur_params.get("lookahead_px", 24.0)), backing=last_backing)
                ticks += 1
                vision_ms_sum += perc.proc_ms
                motion_sum += perc.motion_delta
                if perc.motion_delta > max_motion_seen and ticks > 1:
                    max_motion_seen = perc.motion_delta
                if perc.front_wall_risk >= 0.52:
                    wall_dodge_ticks += 1
                if perc.road_water_ratio >= 0.25:
                    water_dodge_ticks += 1

                if perc.map_valid:
                    map_locked_ticks += 1
                    if perc.map_route_valid:
                        if route_locked_ticks == 0:
                            log_fn("  [路线校准] 游戏主赛道已对齐小地图，启用路线跟踪")
                        route_locked_ticks += 1
                    minimap_progress_px += perc.map_step_progress
                    if 30.0 <= perc.map_lap_pct <= 72.0:
                        lap_armed = True
                    if (lap_armed and last_lap_pct is not None and last_lap_pct >= 86.0 and perc.map_lap_pct <= 12.0
                            and perc.map_step_progress > 0.0 and perc.map_off_track_px <= 1.5 and not perc.map_teleported):
                        lap_crossings += 1
                        lap_armed = False
                    last_lap_pct = perc.map_lap_pct
                    progress_threshold = 0.24 if perc.map_route_valid else 0.65
                    if (progress_lap_pct is None or perc.map_teleported
                            or perc.map_lap_pct >= progress_lap_pct + progress_threshold
                            or (progress_lap_pct >= 86.0 and perc.map_lap_pct <= 12.0 and perc.map_step_progress > 0)):
                        progress_lap_pct = perc.map_lap_pct
                        last_forward_at = now_m
                    err_sum += min(1.0, abs(perc.road_offset_mid) if perc.road_conf >= 0.30 else abs(perc.map_steer_deg) / 45.0)
                else:
                    err_sum += abs(perc.road_offset_mid if perc.road_conf > 0.0 else perc.road_center_near)

                if perc.map_route_valid and lap_crossings >= laps and now_m - t_start > 15.0:
                    kb.release_all()
                    finished_early = True
                    events.append(f"t={now_m - t_start:.1f}s 主赛道正向通过终点")
                    log_fn(f"  [完赛] t={now_m - t_start:.1f}s 完成 {lap_crossings} 圈，保存游戏结果画面")
                    if not kb.dry_run:
                        time.sleep(3.2)
                    finish_frame = _grab_stk_frame(rect)
                    if finish_frame is not None:
                        cv2.imwrite(str(debug_dir / f"round_{r_idx}_finish.png"), finish_frame)
                    break

                if perc.map_teleported:
                    rejoin_active = False
                    rejoin_stable_since = None
                    rejoin_forward_px = 0.0
                elif perc.map_valid and perc.map_off_track_px >= 2.5 and not rejoin_active:
                    rejoin_attempts += 1
                    rejoin_active = True
                    rejoin_origin_pct = perc.map_lap_pct
                if rejoin_active:
                    if perc.map_valid and perc.map_off_track_px <= 1.5 and not perc.road_view_invalid and not last_backing:
                        if rejoin_stable_since is None:
                            rejoin_stable_since = now_m
                        rejoin_forward_px += perc.map_step_progress
                        forward_from_origin = (perc.map_lap_pct - rejoin_origin_pct + 50.0) % 100.0 - 50.0
                        if now_m - rejoin_stable_since >= 0.80 and rejoin_forward_px >= 3.0 and forward_from_origin >= -0.3:
                            rejoin_successes += 1
                            rejoin_active = False
                            last_forward_at = now_m
                            log_fn(f"  [主动回线成功 #{rejoin_successes}] t={now_m - t_start:.1f}s | 圈={perc.map_lap_pct:.0f}%")
                    else:
                        rejoin_stable_since = None
                        rejoin_forward_px = 0.0

                # Recall learned cross-round pain-memory rule for current track sector (<0.01ms!)
                sec_les = pain_learner.recall_for_lap(perc.map_lap_pct) if perc.map_valid else None
                sec_bias = sec_les.steer_bias if sec_les is not None else 0.0
                sec_throt = sec_les.throttle_ratio if sec_les is not None else 1.0
                sec_hold = sec_les.max_hold_scale if sec_les is not None else 1.0
                if sec_les is not None and sec_les.sector != last_recalled_sector:
                    last_recalled_sector = sec_les.sector
                    log_fn(
                        f"  [经验主动生效 S{sec_les.sector:02d} ({perc.map_lap_pct:.0f}%)] 提前偏置={sec_bias:+.2f} "
                        f"| 柔舵={sec_hold:.2f} | 上轮教训：{sec_les.lesson_text}"
                    )
                elif sec_les is None:
                    last_recalled_sector = -1

                # Build structured OpenCV road observation for Local 0.8B Model (~135ms) + Local Online RL Policy (<0.1ms)
                obs_dict = {
                    "road_offset_near": perc.road_offset_near,
                    "road_offset_mid": perc.road_offset_mid,
                    "road_offset_far": perc.road_offset_far,
                    "road_dir_deg": perc.road_dir_deg,
                    "road_conf": perc.road_conf,
                    "road_water_ratio": perc.road_water_ratio,
                    "front_wall_risk": perc.front_wall_risk,
                    "wall_escape_dir": perc.wall_escape_dir,
                    "map_valid": perc.map_valid,
                    "map_steer_deg": perc.map_steer_deg,
                    "speed_px_s": perc.map_speed_px,
                    "lap_pct": perc.map_lap_pct,
                    "sector_lesson": sec_les.lesson_text if sec_les is not None else "",
                }

                # Feed OpenCV road & direction asynchronously to Local 0.8B Model (~7Hz, zero blocking!)
                if now_m >= straight_until and not perc.road_view_invalid:
                    if not perc.map_route_valid:
                        local_pilot.submit_observation(obs_dict, now_mono=now_m)
                    if live_vlm.enabled:
                        urgent_vlm = (perc.front_wall_risk >= 0.52) or (perc.map_valid and perc.map_speed_px < 2.2 and (now_m - t_start) > 4.0)
                        live_vlm.submit_if_due(
                            frame,
                            now_mono=now_m,
                            urgent=urgent_vlm,
                            context={
                                "lap_pct": perc.map_lap_pct,
                                "speed_px_s": perc.map_speed_px,
                                "wall_risk": perc.front_wall_risk,
                                "map_steer_deg": perc.map_steer_deg,
                            },
                        )

                l_dec = local_pilot.current_decision(now_mono=now_m)
                pol_bias, _pol_act = road_policy.predict_bias(obs_dict) if not perc.road_view_invalid else (0.0, "straight")
                if not perc.map_route_valid and not perc.road_view_invalid and perc.road_conf >= 0.32 and abs(pol_bias) < 0.02:
                    shared_bias, _action = shared_policy.predict_bias(obs_dict)
                    if abs(shared_bias) >= 0.04:
                        pol_bias = 0.5 * shared_bias
                        shared_policy_bias_ticks += 1
                vlm_bias, vlm_throt, vlm_haz, _vlm_sit = live_vlm.current_advice(now_mono=now_m)

                # Record ring buffer with OpenCV-verified road geometry for pre-crash pain learning
                pain_learner.observe_tick(
                    now_mono=now_m,
                    lap_pct=perc.map_lap_pct,
                    map_valid=perc.map_valid,
                    frame_bgr=frame,
                    steer_cmd=ctrl.last_steer_cmd,
                    wall_escape=perc.wall_escape_dir,
                    road_surface=perc.road_surface_steer,
                    speed_px_s=perc.map_speed_px,
                    road_offset_mid=perc.road_offset_mid,
                    road_dir_deg=perc.road_dir_deg,
                    road_water_ratio=perc.road_water_ratio,
                    road_conf=perc.road_conf,
                )

                had_pain_tick = False

                # Detect sustained river/water entry from OpenCV water detector!
                if perc.map_valid and now_m >= rescue_cooldown_until and perc.road_water_ratio >= 0.35:
                    if water_trap_since is None:
                        water_trap_since = now_m
                    elif (now_m - water_trap_since) >= 1.4:
                        had_pain_tick = True
                        pain_learner.record_pain(
                            round_idx=r_idx,
                            now_mono=now_m,
                            lap_pct=perc.map_lap_pct,
                            kind="water_trap",
                            debug_dir=debug_dir,
                            elapsed_s=(now_m - t_start),
                        )
                        water_trap_since = now_m
                else:
                    water_trap_since = None

                # Detect sustained slow off-road sand crawl (speed < 2.1 px/s for > 3.2s while moving)
                if perc.map_valid and now_m >= rescue_cooldown_until and 0.3 < perc.map_speed_px < 2.1:
                    if slow_crawl_since is None:
                        slow_crawl_since = now_m
                    elif (now_m - slow_crawl_since) >= 3.2:
                        had_pain_tick = True
                        pain_learner.record_pain(
                            round_idx=r_idx,
                            now_mono=now_m,
                            lap_pct=perc.map_lap_pct,
                            kind="slow_offroad",
                            debug_dir=debug_dir,
                            elapsed_s=(now_m - t_start),
                        )
                        slow_crawl_since = now_m
                else:
                    slow_crawl_since = None

                # Real fall-off / off-track detection on minimap!
                is_off_now = perc.map_teleported or (perc.map_detected and perc.map_off_track_px > 12.0)
                if is_off_now and not was_off_track:
                    off_track_events += 1
                    had_pain_tick = True
                    reason_off = "小地图检测到掉出赛道被拉回(瞬移)" if perc.map_teleported else f"偏离赛道白带 {perc.map_off_track_px:.1f}px"
                    events.append(f"t={now_m - t_start:.1f}s {reason_off}")
                    log_fn(f"  [脱轨告警 #{off_track_events}] t={now_m - t_start:.1f}s {reason_off}")
                    pain_learner.record_pain(
                        round_idx=r_idx,
                        now_mono=now_m,
                        lap_pct=perc.map_lap_pct,
                        kind="off_track",
                        debug_dir=debug_dir,
                        elapsed_s=(now_m - t_start),
                    )
                    if perc.map_teleported and not kb.dry_run:
                        straight_until = now_m
                        rescue_cooldown_until = now_m + 5.5
                        ctrl.reset_state()
                was_off_track = is_off_now

                if perc.map_wrong_way:
                    if wrong_way_since is None:
                        wrong_way_since = now_m
                else:
                    wrong_way_since = None

                # Tier-0 Spinal Cord Reflex check (<1ms): suppressed during rescue_cooldown_until
                rescue_reason = ""
                if now_m >= max(rescue_cooldown_until, backout_grace_until) and ctrl.road_state != "blocked":
                    sig = InstinctSignal(
                        domain="game",
                        active_window=title,
                        goal=task_name,
                        stale_frame_s=perc.stale_s,
                        speed=perc.motion_delta,
                    )
                    reflex = instinct.react_game(sig)
                    if reflex is not None and reflex.action_kind == "game_action" and str(reflex.payload.get("action") or "") == "unstuck_reset":
                        rescue_reason = reflex.reason
                    elif wrong_way_since is not None and now_m - wrong_way_since >= 2.0:
                        rescue_reason = "小地图检测到持续逆行，主动回线未果，执行复位"
                    elif (perc.map_stuck_spin and now_m - last_forward_at >= 2.2
                          and (perc.map_speed_px < 1.6 or perc.map_off_track_px >= 2.5 or perc.map_wrong_way)):
                        rescue_reason = "小地图检测到原地打转/困死(4.2s 净位移 < 4.5px)，立即复位脱困"

                if rescue_reason:
                    rescues += 1
                    had_pain_tick = True
                    road_policy.record_step(obs_dict, steer_cmd=ctrl.last_steer_cmd, step_progress=0.0, had_pain=True)
                    events.append(f"t={now_m - t_start:.1f}s [圈{perc.map_lap_pct:.0f}%] {rescue_reason} -> BACKSPACE 复位")
                    log_fn(f"  [脊髓复位 #{rescues} @ 圈{perc.map_lap_pct:.0f}%] {rescue_reason}")
                    pain_learner.record_pain(
                        round_idx=r_idx,
                        now_mono=now_m,
                        lap_pct=perc.map_lap_pct,
                        kind="crash",
                        debug_dir=debug_dir,
                        elapsed_s=(now_m - t_start),
                    )
                    if rescues >= 5 and max_motion_seen < 2.5:
                        stalled_no_motion = True
                        log_fn(
                            "  [异常保护] 连续 5 次复位画面仍完全静止（峰值动量 < 2.5），停止无效刷屏！"
                            "请确认游戏未暂停/未完赛，或直接用 start_stk_bot.cmd 选 [1] 自动开新局。"
                        )
                        break
                    kb.release_all()
                    last_steer_dir = 0
                    last_drifting = False
                    last_backing = False
                    rejoin_active = False
                    rejoin_stable_since = None
                    rejoin_forward_px = 0.0
                    progress_lap_pct = None
                    last_forward_at = now_m
                    kb.tap("BACKSPACE", hold_s=0.10)
                    analyzer.reset_motion()
                    ctrl.reset_state()
                    last_tick_m = time.monotonic()
                    straight_until = last_tick_m
                    rescue_cooldown_until = last_tick_m + (5.5 if not kb.dry_run else 0.0)
                    continue

                if perc.is_finished_hint and lap_crossings >= laps and (now_m - t_start) > 15.0:
                    finished_early = True
                    events.append(f"t={now_m - t_start:.1f}s 检测到完赛静态画面")
                    break

                if now_m < straight_until and not perc.road_view_invalid:
                    desired = {"UP"}
                    ctrl.key_deadlines.clear()
                else:
                    # Shield against Windows Chinese IME: if Chinese layout/IME is active, block letter keys ('N'/'V'/'SPACE')
                    # so Pinyin candidate boxes ('你/那') NEVER pop up and hijack arrow-key steering!
                    ime_block = (not kb.dry_run) and _is_ime_risky(hwnd)
                    ime_block_ticks += int(ime_block)
                    desired = ctrl.decide_keys(
                        perc,
                        tick_idx=ticks,
                        now_mono=time.monotonic(),
                        local_steer=l_dec.steer_target,
                        local_throttle=l_dec.throttle_ratio,
                        local_hazard=l_dec.hazard_level,
                        local_conf=l_dec.confidence,
                        policy_bias=pol_bias,
                        vlm_bias=vlm_bias,
                        vlm_throttle=vlm_throt,
                        vlm_hazard=vlm_haz,
                        sector_bias=sec_bias,
                        sector_throttle=sec_throt,
                        sector_hold_scale=sec_hold,
                        allow_letter_keys=(not ime_block),
                        allow_item_fire=(not launch_fresh),
                    )

                # Feed clean/pain driving sample into pure-NumPy online policy learner
                if not perc.road_view_invalid and (ticks % 2 == 0 or had_pain_tick):
                    road_policy.record_step(
                        obs_dict,
                        steer_cmd=ctrl.last_steer_cmd,
                        step_progress=perc.map_step_progress,
                        had_pain=had_pain_tick,
                    )
                    if (perc.map_route_valid and not perc.map_teleported and not last_backing and not had_pain_tick
                            and perc.road_conf >= 0.32 and perc.map_off_track_px <= 0.2 and "UP" in desired):
                        shared_policy.record_step(obs_dict, steer_cmd=ctrl.last_steer_cmd, step_progress=perc.map_step_progress)

                if "LEFT" in desired or "RIGHT" in desired:
                    steer_ticks += 1
                if "N" in desired:
                    nitro_ticks += 1
                if "V" in desired:
                    drift_ticks += 1
                rejoin_ticks += int(ctrl.road_state == "rejoin")
                backing = ctrl.road_state == "back-out" and "DOWN" in desired
                if backing and not last_backing:
                    backout_attempts += 1
                    backout_grace_until = time.monotonic() + 1.6
                    log_fn(f"  [主动倒车脱困 #{backout_attempts}] t={now_m - t_start:.1f}s")
                last_backing = backing
                brake_ticks += int("DOWN" in desired and not backing)
                last_steer_dir = 1 if "RIGHT" in desired else (-1 if "LEFT" in desired else 0)
                last_drifting = "V" in desired
                last_steer_sent_at = time.monotonic()
                last_steer_deadline = ctrl.key_deadlines.get("RIGHT" if last_steer_dir > 0 else "LEFT", last_steer_sent_at)
                if _is_foreground(hwnd) and not kb.f9_pressed():
                    kb.set_keys(desired, deadlines=ctrl.key_deadlines)
                else:
                    kb.release_all()
                    last_steer_dir = 0
                    last_backing = False

                need_latest = (now_m - last_snap) >= 3.5
                need_film = len(filmstrip_frames) < 6 and (now_m - last_film_snap) >= film_interval
                if need_latest or need_film:
                    try:
                        ov = render_debug_overlay(
                            frame,
                            analyzer,
                            perc,
                            desired,
                            label=f"R{r_idx} t={now_m - t_start:.0f}s",
                            vlm_bias=vlm_bias,
                            sector_bias=sec_bias,
                            local_action=(l_dec.action if l_dec.confidence > 0.0 else ""),
                            local_ms=l_dec.latency_ms,
                            steer_cmd=ctrl.last_steer_cmd,
                            road_state=ctrl.road_state,
                        )
                        if need_latest:
                            last_snap = now_m
                            cv2.imwrite(str(debug_dir / "latest_view.png"), ov)
                        if need_film:
                            last_film_snap = now_m
                            filmstrip_frames.append(ov)
                    except Exception:  # noqa: BLE001
                        pass

                if (now_m - last_hb) >= 2.0:
                    last_hb = now_m
                    cur_hz = ticks / max(0.5, now_m - t_start)
                    lm_s = f" 0.8B={l_dec.action}({l_dec.latency_ms:.0f}ms)" if l_dec.confidence > 0.0 else ""
                    h2o_s = f" 水域={int(perc.road_water_ratio*100)}%" if perc.road_water_ratio >= 0.20 else ""
                    wall_s = f" 避墙={perc.front_wall_risk:.1f}->{perc.wall_escape_dir:+.1f}" if perc.front_wall_risk >= 0.45 else ""
                    mem_s = f" 记忆={sec_bias:+.2f}" if abs(sec_bias) >= 0.05 else ""
                    road_s = f"路况={ctrl.road_state} m:{perc.road_offset_mid:+.2f}/d:{perc.road_dir_deg:+.0f}°"
                    gps_str = (
                        f"{road_s}{lm_s}{h2o_s}{wall_s}{mem_s} | 圈={perc.map_lap_pct:.0f}% 进度={minimap_progress_px:.0f}px "
                        f"速={perc.map_speed_px:.1f} 离路={perc.map_off_track_px:.1f}px 弯={perc.map_bend_deg:+.0f}° "
                        f"{'路线' if perc.map_route_valid else '小地图'}={perc.map_steer_deg:+.0f}°"
                        if perc.map_valid
                        else f"{road_s}{lm_s}{h2o_s}{wall_s}"
                    )
                    log_fn(
                        f"  [驾驶 t={now_m - t_start:4.1f}s {cur_hz:4.1f}Hz] 键={sorted(desired)} "
                        f"| {gps_str} | 复位={rescues}"
                    )

                sleep_s = tick_started + interval - time.monotonic()
                if sleep_s > 0.002:
                    time.sleep(sleep_s)
        finally:
            kb.release_all()
            local_pilot.stop()
            live_vlm.stop()
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if filmstrip_frames:
                try:
                    tiles = list(filmstrip_frames[:6])
                    while len(tiles) < 6:
                        tiles.append(np.zeros_like(tiles[0]))
                    row1 = np.hstack(tiles[:3])
                    row2 = np.hstack(tiles[3:6])
                    cv2.imwrite(str(debug_dir / f"round_{r_idx}_filmstrip.png"), np.vstack([row1, row2]))
                except Exception:  # noqa: BLE001
                    pass

        elapsed = round(time.monotonic() - t_start, 2)
        if stalled_no_motion:
            results.append({
                "round": r_idx,
                "score": 0.0,
                "decision": "aborted_no_motion",
                "metrics": {
                    "crashes": rescues,
                    "off_track": off_track_events,
                    "minimap_progress_px": round(minimap_progress_px, 1),
                    "avg_motion": round(motion_sum / max(1, ticks), 2),
                    "max_motion": round(max_motion_seen, 2),
                    "send_ok": kb.send_ok,
                    "send_errors": kb.send_errors,
                    "last_win_error": kb.last_win_error,
                    "input_mode": kb.input_mode,
                },
                "summary": "画面连续静止未响应加速输入，已中止本轮以免污染策略进化记录。",
                "next_params": dict(cur_params),
                "champion_score": champ.best_score,
            })
            break

        # True cross-round pure-local OpenCV-verified self-learning + pure-NumPy online policy update!
        pain_updates = pain_learner.learn_from_round(
            round_idx=r_idx,
            use_vlm=(enable_visual_learning and not kb.dry_run),
        )
        pol_info = road_policy.train_from_round()
        shared_info = {"trained": False, "rounds_trained": shared_policy.rounds_trained}
        if finished_early and not rescues and not off_track_events and route_locked_ticks >= 0.95 * ticks:
            with file_lock(shared_policy.store_path.with_suffix(".lock")):
                shared_policy.load()
                shared_info = shared_policy.train_from_round()
            if shared_info.get("trained"):
                log_fn(f"  [游戏共享学习] 已从干净完赛轮加入 {shared_info['samples']} 个几何样本")
        if pol_info.get("trained"):
            log_fn(
                f"  [本地策略自进化] 已用本轮 {pol_info['samples']} 帧 OpenCV 马路样本更新权重 "
                f"(拟合准确率={pol_info['accuracy']:.0%}，累计训练 {pol_info['rounds_trained']} 轮 -> local_road_policy.npz)"
            )
        for upd in pain_updates:
            if upd.get("action") == "learned_from_pain" and upd.get("lesson"):
                rule_line = f"[{task_name} S{upd['sector']:02d}] {upd['lesson']} (bias={upd['steer_bias']:+.2f})"
                events.append(f"本地几何自学习: {rule_line}")
                try:
                    mem.add(rule_line, category="game_experience")
                except Exception:  # noqa: BLE001
                    pass

        avg_motion = round(motion_sum / max(1, ticks), 2)
        avg_err = round(err_sum / max(1, ticks), 3)
        steer_pct = round(100.0 * steer_ticks / max(1, ticks), 1)
        map_lock_pct = round(100.0 * map_locked_ticks / max(1, ticks), 1)
        nitro_pct = round(100.0 * nitro_ticks / max(1, ticks), 1)
        drift_pct = round(100.0 * drift_ticks / max(1, ticks), 1)

        score = round(
            minimap_progress_px * 0.55
            + avg_motion * 1.6
            + (50.0 if finished_early else 0.0)
            + nitro_pct * 0.25
            - rescues * 15.0
            - off_track_events * 18.0
            - avg_err * 22.0
            - (elapsed * 0.20 if finished_early else 0.0),
            2,
        )
        tel = RunTelemetry(
            task_id=f"{task_name}_r{r_idx}",
            goal=f"SuperTuxKart 赛道 {track} OpenCV马路识别+本机0.8B实时决策+本地自学习",
            status="done" if finished_early else "aborted" if aborted else "timed_out",
            domain="game",
            score=score,
            duration_s=elapsed,
            steps=ticks,
            metrics={
                "crashes": rescues,
                "off_track": off_track_events,
                "minimap_progress_px": round(minimap_progress_px, 1),
                "map_lock_pct": map_lock_pct,
                "route_lock_pct": round(100.0 * route_locked_ticks / max(1, ticks), 1),
                "steer_pct": steer_pct,
                "wall_dodge_ticks": wall_dodge_ticks,
                "water_dodge_ticks": water_dodge_ticks,
                "rejoin_ticks": rejoin_ticks,
                "rejoin_attempts": rejoin_attempts,
                "rejoin_successes": rejoin_successes,
                "backout_attempts": backout_attempts,
                "lap_crossings": lap_crossings,
                "brake_ticks": brake_ticks,
                "ime_block_ticks": ime_block_ticks,
                "capture_avg_ms": round(capture_ms_sum / max(1, ticks), 1),
                "vision_avg_ms": round(vision_ms_sum / max(1, ticks), 1),
                "local_model_calls": local_pilot.calls_made,
                "local_model_avg_ms": local_pilot.avg_latency_ms,
                "vlm_live_calls": live_vlm.calls_made,
                "learned_sectors_total": len(pain_learner.lessons),
                "learned_updates_round": len(pain_updates),
                "policy_samples_trained": int(pol_info.get("samples", 0)),
                "shared_policy_rounds_at_start": shared_policy_rounds_at_start,
                "shared_policy_samples_trained": int(shared_info.get("samples", 0)) if shared_info.get("trained") else 0,
                "shared_policy_bias_ticks": shared_policy_bias_ticks,
                "avg_motion": avg_motion,
                "max_motion": round(max_motion_seen, 2),
                "avg_center_err": avg_err,
                "nitro_used": nitro_ticks,
                "nitro_pct": nitro_pct,
                "drift_pct": drift_pct,
                "finished_early": finished_early,
                "send_ok": kb.send_ok,
                "send_errors": kb.send_errors,
                "input_mode": kb.input_mode,
                "loop_hz": round(ticks / max(0.5, elapsed), 1),
            },
            events=events,
            strategy_version=r_idx,
            strategy_params=dict(DEFAULT_STK_PARAMS if route_locked_ticks == ticks else cur_params),
            result_preview=(
                f"score={score:.2f} progress={minimap_progress_px:.0f}px rescues={rescues} "
                f"0.8B={local_pilot.calls_made}({local_pilot.avg_latency_ms:.0f}ms) learned={len(pain_learner.lessons)}"
            ),
        )
        report, new_champ = evolver.summarize_and_record(task_name, tel, param_bounds=STK_PARAM_BOUNDS)
        log_fn(
            f"  [Round {r_idx} 总结] 分数={score:.2f} | 进度={minimap_progress_px:.0f}px "
            f"| 本机0.8B={local_pilot.calls_made}次(均{local_pilot.avg_latency_ms:.0f}ms) | 避墙={wall_dodge_ticks}/避水={water_dodge_ticks}帧 "
            f"| 新学/强化={len(pain_updates)}条 (累计{len(pain_learner.lessons)}路段) | 复位={rescues}次 | 决策={report.decision}"
        )
        log_fn(f"  [进化建议] {report.summary}")
        if report.candidate_params:
            merged = dict(cur_params)
            for k, v in report.candidate_params.items():
                if k in STK_PARAM_BOUNDS:
                    lo, hi = STK_PARAM_BOUNDS[k]
                    merged[k] = round(max(lo, min(hi, float(v))), 4)
            cur_params = merged
        results.append({
            "round": r_idx,
            "score": score,
            "decision": report.decision,
            "metrics": tel.metrics,
            "summary": report.summary,
            "pain_updates": pain_updates,
            "policy_update": pol_info,
            "shared_policy_update": shared_info,
            "next_params": dict(cur_params),
            "champion_score": new_champ.best_score,
            "debug_filmstrip": str(debug_dir / f"round_{r_idx}_filmstrip.png"),
        })
        if aborted:
            break

    return {
        "ok": not any(r.get("decision") == "aborted_no_motion" for r in results),
        "track": track,
        "track_dir": str(track_dir),
        "rounds_completed": len(results),
        "rounds_finished": sum(bool(r["metrics"].get("finished_early")) for r in results),
        "best_score": max((r["score"] for r in results), default=0.0),
        "champion_params": evolver.load_champion(task_name).params,
        "learned_sectors": len(pain_learner.lessons),
        "local_model_calls_last": local_pilot.calls_made,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SuperTuxKart 1.5 赛道路线跟踪与 OpenCV 避障驾驶")
    ap.add_argument("--track", default="sandtrack", help="赛道名（如 sandtrack / olivermath / lighthouse / hacienda）")
    ap.add_argument("--laps", type=int, default=1, help="每轮圈数（默认 1）")
    ap.add_argument("--rounds", type=int, default=3, help="连续自进化轮次（默认 3）")
    ap.add_argument("--round-s", type=float, default=150.0, help="单轮最长运行秒数（默认 150）")
    ap.add_argument("--launch", action="store_true", help="每轮自动用 CLI -R 直进赛道开跑（推荐无人值守刷圈）")
    ap.add_argument("--attach", action="store_true", help="接管当前已打开的 SuperTuxKart 窗口")
    ap.add_argument("--mode", default="auto", choices=["auto", "scancode", "vk_scan", "keybd_event"], help="按键注入模式（默认 auto 自动探测）")
    ap.add_argument("--no-probe", action="store_true", help="跳过启动 2 秒按键自检")
    ap.add_argument("--no-local-model", action="store_true", help="关闭本机 0.8B 实时决策模型（仅用纯 OpenCV 马路识别+本地策略）")
    ap.add_argument("--live-vlm", action="store_true", help="可选开启云端实时 VLM（默认关闭：云端延迟太高不适合赛车）")
    ap.add_argument("--vlm-learn", action="store_true", help="可选开启赛后云端 VLM 看图复盘（默认关闭：改用纯本地 OpenCV 几何自学习）")
    ap.add_argument("--out", default="logs/real_videos", help="知识库与进化档案目录")
    args = ap.parse_args(argv)

    # Small per-frame kernels run on the control thread without competing with the game for worker threads.
    cv2.setNumThreads(1)
    res = run_stk_evolution(
        track=args.track,
        laps=args.laps,
        rounds=args.rounds,
        round_max_s=args.round_s,
        launch_fresh=bool(args.launch and not args.attach),
        knowledge_root=args.out,
        input_mode=args.mode,
        probe_input=not args.no_probe,
        enable_local_model=not args.no_local_model,
        enable_live_vlm=bool(args.live_vlm),
        enable_visual_learning=bool(args.vlm_learn),
    )
    print(
        f"\n[运行结束] 共跑 {res['rounds_completed']} 轮 | 实际完赛={res['rounds_finished']} 轮 | 最佳分={res['best_score']} "
        f"| 学会避坑路段={res['learned_sectors']}个 | 冠军参数={res['champion_params']}"
    )
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
