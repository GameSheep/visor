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
  python -m visor.stk_driver --attach --rounds 3 --round-s 90
  python -m visor.stk_driver --launch --track olivermath --laps 1 --rounds 5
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
)
from ..artifacts import GameArtifacts
from ..control import (
    ActionOutcomeTracker,
    BeliefHealth,
    EvidenceConflict,
    EvidenceConflictMonitor,
    ExcursionMonitor,
    StableSignal,
    TimedKeys,
    clamp_params,
    corroborated_preview_risk,
)
from ..dynamics import ActuatorDynamicsModel
from ..effects import MatchedOutcomeBaseline, ObjectEffectLearner
from ..navigation import inner_passage
from .brain import (
    LiveVLMSituationJudge,
    LocalModelDecisionPilot,
    LocalRoadPolicy,
    TrackPainMemoryLearner,
)
from .corners import CornerSpeeds
from .feasibility import (
    CornerFeasibilityShadow,
    CornerWarningAuditor,
    DepartureTimelineRecorder,
    EarlyCoastGate,
)
from .profile import STKTrackProfile
from .roadtrack import CAR_X as CAR_X_WORK, RoadSurface, RoadSurfaceTracker, surface_steer
from .route import STKProjectedRoute, STKTrackRoute
from .item_evidence import ItemEncounterAudit, visible_objects
from .trials import SectorTrials

# Default SuperTuxKart 1.5 Windows installation path
DEFAULT_STK_EXE = Path(r"C:\Program Files\SuperTuxKart 1.5\supertuxkart.exe")

# 近场路面（视觉）是否参与方向盘决策。
#
# 现在关掉，只保留观测（HUD、日志里的 SURF/BOOT 两列照常记录）。原因很具体：
# sandtrack 的**路面和沙丘颜色几乎重叠** —— 路面 L≈195~211 / S≈82~107，向阳沙丘 L≈219 / S≈38
# （比路还亮），背光沙丘 L≈115~134 / S≈90~131。任何颜色阈值都没法把这两者稳定分开，
# 于是视觉会间歇性地"看到"错误的路面，把车直接带出赛道。
# 实测代价：开着它跑出来的结果比纯小地图更差（越改越差的那几轮都是这个原因）。
# 要重新打开，得先把它换成基于**路缘/边墙几何**的检测，并在真实帧上验证过再开。
SURFACE_STEERING_ENABLED = False

# ---- 车身朝向估计 -------------------------------------------------------------
# 方向键是**相对车身**打出去的，所以"车头现在指哪"决定了每一个修正的基准。
# 旧的估计方式要往回找 1.65~3.2px 的位移点（4px/s 时 0.65 秒）再 EMA，等效滞后
# ≈0.78 秒：车从跑道外拐回来时，控制器一直在按 0.78 秒前的车头纠偏，舵压到车身
# 早就转过头才松 —— 于是冲过中线、再从对面拐回来，一路走之字。
# 改成"最近 0.3 秒轨迹的加权主方向"，滞后压到 ~0.1 秒。
HEADING_WINDOW_S = 0.45      # 拟合窗口（秒）
HEADING_DECAY_S = 0.25       # 时间衰减常数：越新的点权重越大；越小越新鲜、也越抖
HEADING_MIN_SPAN_PX = 0.55   # 窗口内位移不足这么多就不更新（低速时方向没有意义）
HEADING_INERTIA = 0.55       # 对上一帧方向的保持比例（抗噪，0.55 ≈ 时间常数 0.06s）
# 转向阻尼：误差在快速收敛时就别再压舵。单位是秒（err 的一阶导按"每秒"算）。
# 旧实现是 `err + kd_damp*0.45*Δerr每帧`，换算成连续时间只有 0.02 秒量级 —— 等于没有。
STEER_DAMP_S = 0.35

# ---- 前瞻减速（弯没到，速度先降） -------------------------------------------
# 用赛道自身的曲率分布识别急弯，再用剩余距离与车速确定入弯时机。
PREVIEW_LOOK_PX = 20.0       # 往前看多远（≈3 秒的路，留出刹车与入弯准备余量）
PREVIEW_MIN_FRACTION = 0.72  # 常规急弯的基础速度比例；预计压线时继续下调
PREVIEW_HOLD_S = 0.55        # 一次减速计划最多沿用这么久，到点必须重新看路（防死锁）
PREVIEW_BRAKE_GAP = 1.20     # 高出目标速度这么多才点刹（0.6 会一路点刹变成龟速）
PREVIEW_CRUISE = 9.0         # 直道巡航速度（与 corner_deg 表的首项一致）

# Evolvable Cerebellum control parameter bounds (v6: OpenCV Road Corridor + Local 0.8B Model + Local RL)
STK_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "steer_gain": (0.55, 1.15),
    "lookahead_px": (18.0, 34.0),
    "map_weight": (0.10, 0.35),          # Macro GPS strictly <= 0.35 so OpenCV Road + Local 0.8B Model drives!
    "local_model_weight": (0.20, 0.65),  # Local 0.8B model tactical blend with 5ms OpenCV road corridor
    "deadzone": (0.055, 0.105),
    "max_hold_ms": (75.0, 140.0),        # Human finger cap: max continuous key hold before mandatory breath
    "kd_damp": (0.85, 1.80),
    "sign_flip_max": (0.0, 2.0),         # 默认 0：实测自动翻转左右映射会来回抖，只在明确要求时开
}

DEFAULT_STK_PARAMS: dict[str, float] = {
    "steer_gain": 0.78,
    "lookahead_px": 24.0,
    "map_weight": 0.24,
    "local_model_weight": 0.42,
    "deadzone": 0.075,
    "max_hold_ms": 108.0,
    "kd_damp": 1.20,
    "sign_flip_max": 0.0,
}


def clamp_stk_params(params: dict[str, Any] | None) -> dict[str, float]:
    """Return a full STK parameter dict clamped strictly inside `STK_PARAM_BOUNDS`."""
    return clamp_params(params, STK_PARAM_BOUNDS, DEFAULT_STK_PARAMS)


class OffTrackMonitor:
    """SuperTuxKart off-track excursion counter built on the shared `ExcursionMonitor` primitive."""

    def __init__(
        self,
        *,
        route_enter_px: float = 0.80,
        route_exit_px: float = 0.20,
        enter_s: float = 0.25,
        exit_s: float = 0.20,
        fallback_enter_px: float = 4.0,
        fallback_exit_px: float = 1.5,
    ) -> None:
        self.route_enter_px = float(route_enter_px)
        self.route_exit_px = float(route_exit_px)
        self.fallback_enter_px = float(fallback_enter_px)
        self.fallback_exit_px = float(fallback_exit_px)
        self._monitor = ExcursionMonitor(
            enter_threshold=self.route_enter_px,
            exit_threshold=self.route_exit_px,
            enter_s=enter_s,
            exit_s=exit_s,
        )

    @property
    def events(self) -> int:
        return self._monitor.events

    @property
    def teleports(self) -> int:
        return self._monitor.immediate_events

    @property
    def active(self) -> bool:
        return self._monitor.active

    def observe(self, perc: STKPerception, now_mono: float) -> tuple[bool, str]:
        """Observe one perception frame and return `(new_event_triggered, reason)`."""
        if perc.map_teleported:
            triggered = self._monitor.observe(None, now=now_mono, immediate=True)
            return (True, "小地图检测到掉出赛道被拉回(瞬移)") if triggered else (False, "")

        if perc.map_route_valid:
            enter_px, exit_px = self.route_enter_px, self.route_exit_px
            off_px = float(perc.map_off_track_px) / max(0.5, float(perc.map_scale_ratio))
        elif perc.map_detected:
            enter_px, exit_px = self.fallback_enter_px, self.fallback_exit_px
            off_px = float(perc.map_off_track_px) / max(0.5, float(perc.map_scale_ratio))
        else:
            return False, ""

        triggered = self._monitor.observe(
            off_px,
            now=now_mono,
            immediate=False,
            enter_threshold=enter_px,
            exit_threshold=exit_px,
        )
        if not triggered:
            return False, ""
        if perc.map_route_valid:
            return True, f"冲出赛道边界 {off_px:.2f}px"
        return True, f"偏离赛道白带 {off_px:.1f}px"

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
# 注意：这里曾经有一个 `compose_route_angle()`，把「弯道前馈」和「横向回中」两个角度
# 手工相加。它是"拐不回来"的结构性根源——两个量都只在"车头沿路线切线"这个假设下成立，
# 车头一旦偏航（贴墙、打滑、撞完弹开），它们就一起错，而且方向常常是继续往墙上推。
# 现在统一改成纯追踪：从车位置指向前视点，基准是**车身真实朝向**，横向修正由几何自动
# 产生，不再需要第二个手工项。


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
    map_corner_deg: float = 0.0    # 脚下这段路往哪拐、拐多少度（HUD 用，带符号）
    banana_row_hint: tuple[int, int] | None = None
    pickup_aim: float | None = None
    map_banana_near: bool = False
    boost_clear_px: float | None = None  # normalized map distance to first boost hazard
    map_corner_px: float = 0.0     # 进入急弯还有多远（路线 px）
    map_bend_now: float = 0.0      # 脚下路面的弯曲度（度/px）
    map_bend_ahead: float = 0.0    # 前方瞻望窗内最急的弯曲度（度/px）
    map_bend_ratio: float = 0.0    # 前方比脚下急多少倍（只剩诊断价值）
    map_bend_hot: bool = False     # 前方 16px 内（或脚下）已经是本条赛道最急的那 15%
    map_predicted_edge_ratio: float = 0.0  # 预测横向偏差 / 路线半宽，正值在路线右侧
    map_route_valid: bool = False  # game driveline aligned to the race HUD
    map_route_offset_px: float = 0.0
    map_route_halfwidth_px: float = 0.0
    map_route_grade: float = 0.0
    map_scale_ratio: float = 1.0  # minimap px/m relative to reference scale (0.31 px/m); keeps speed/lookahead track-agnostic
    map_off_track_px: float = 0.0   # distance from player dot to white track ribbon (in 140px minimap)
    map_step_progress: float = 0.0  # verified forward progress along locked loop this frame (px)
    map_speed_px: float = 0.0       # smoothed minimap travel speed in px/s
    map_lap_pct: float = 0.0        # 0..100% progress along the locked forward circuit loop
    map_wrong_way: bool = False     # True if heading opposes the locked forward race direction
    map_stuck_spin: bool = False    # True if net minimap displacement < 5.5px over 3.0s (spinning/trapped!)
    map_teleported: bool = False    # rescue-bird teleport / fall-off jump detected
    obstacle_passage: str = ""
    obstacle_escape: float = 0.0  # signed clear side of a compact obstacle in the driving corridor
    map_yaw_err_deg: float = 0.0    # 车身朝向 与 路线切线 的夹角（度）；大 = 车头已偏航
    map_heading_src: str = "tangent"  # "body" = 用轨迹估计的真实朝向，"tangent" = 退回切线
    map_route_gated: bool = False   # 本帧投影整条弧都超出连续窗口（只可能是真瞬移/复位）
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
    # 近场路面跟踪（RoadSurfaceTracker）：回答"车此刻在路面上的哪个位置、车头对着哪"
    # 小地图只负责"前面赛道往哪拐、该提前减速/占哪边"，真正打方向以这里为准。
    surface_ok: bool = False        # 本帧是否测出了近场路面
    surface_lat: float = 0.0        # -1..+1 车在路面横向上的位置（+ = 路面在车右边，要往右打）
    surface_heading_deg: float = 0.0  # -65..+65 路面方向相对车头的夹角（+ = 路面往右弯）
    surface_conf: float = 0.0       # 0..1 本帧可信度
    surface_on_road: bool = True    # 车是否还在路面上
    surface_coverage: float = 0.0   # 近场路面占色比例
    surface_edge_px: float = 0.0    # 车偏离路缘的有符号像素（>0 = 车在路左侧外面）
    surface_booted: bool = False    # 路面颜色模型是否已经学到（False = 视觉整场不可用）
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
        self._velocity_xy = (0.0, 0.0)
        self._wrong_way_since: float | None = None
        self._last_backing_at: float = -math.inf
        self._native_progress: float | None = None
        self._route_deg_prev: float | None = None   # 期望转角斜率限幅（每帧 ≤18°）
        self._offset_ema: float | None = None       # 横向偏差低通（滤掉心点检测抖动）
        self._pos_ema: tuple[float, float] | None = None  # 车位置低通（瞄准基准，抗 ±2px 心点抖动）
        self._progress_t: float | None = None        # 上一次投影的时间（用来预测前进量）

    def _update_speed(self, now: float) -> None:
        """Estimate velocity from timestamped HUD positions; pixel jitter has no net direction."""
        samples = []
        for sample in reversed(self._trail):
            if now - sample[0] > 0.28:
                break
            samples.append(sample)
        if len(samples) < 3:
            self._velocity_xy = (0.0, 0.0)
            self._speed_ema = 0.0
            return
        t, x, y = np.asarray(samples, dtype=np.float64).T
        t = t - t.mean()
        variance = float(t @ t)
        if variance > 1e-6:
            vx = float(t @ (x - x.mean())) / variance
            vy = float(t @ (y - y.mean())) / variance
            raw_spd = math.hypot(vx, vy)
            max_step_spd = 32.0 if self._speed_ema <= 0.5 else min(42.0, max(16.0, self._speed_ema * 2.2 + 6.0))
            if raw_spd > max_step_spd and raw_spd > 1e-6:
                scale_down = max_step_spd / raw_spd
                vx *= scale_down
                vy *= scale_down
            retain = math.exp(-max(0.0, samples[0][0] - samples[1][0]) / 0.06)
            self._velocity_xy = (retain * self._velocity_xy[0] + (1 - retain) * vx,
                                 retain * self._velocity_xy[1] + (1 - retain) * vy)
            self._speed_ema = min(42.0, math.hypot(*self._velocity_xy))

    def _update_heading(self, now: float, px: float, py: float, step_dist: float, *, teleported: bool) -> None:
        """估计车身朝向，目标是把滞后压到 ~0.2 秒（旧实现约 0.78 秒）。

        做法：取最近 `HEADING_WINDOW_S` 的轨迹点，用**指数时间权重**做加权主方向拟合
        （越新的点权重越大，等于把直线的"重心"往最近一帧压），再对方向做一次轻 EMA。

        为什么不继续用"往回找一个够远的点"：那个做法的时间基线随速度变化
        （`max(1.65, min(3.2, 0.65v))`），慢的时候要回看 0.65 秒。而慢的时候恰恰是
        在弯里、在回线，车身正在快速旋转 —— 最需要准确朝向的时候，估计最旧。

        为什么不干脆用相邻两帧差分：25Hz 下相邻两帧只走 0.17px，心点 ±0.3px 的噪声
        会把朝向打成 ±60°。加权拟合在"新鲜度"和"噪声"之间取的折中位置是 0.45 秒窗口：
        实测滞后 0.22s、噪声 std 5~16°（4px/s 转 60°/s 时）。
        """
        if teleported or not np.isfinite(px) or not np.isfinite(py):
            self._heading = None
            return
        if step_dist < 0.02 and self._heading is not None:
            return
        pts = [(t, x, y) for (t, x, y) in self._trail
               if now - t <= HEADING_WINDOW_S and t > self._last_backing_at]
        if len(pts) < 4:
            return
        arr = np.asarray(pts, dtype=np.float64)
        span = float(math.hypot(arr[-1, 1] - arr[0, 1], arr[-1, 2] - arr[0, 2]))
        if span < HEADING_MIN_SPAN_PX:
            # 没走够距离，方向全是噪声：保持上一次估计（起步/龟速时用旧值比用噪声好）。
            return
        age = now - arr[:, 0]
        wts = np.exp(-age / HEADING_DECAY_S)
        wts /= wts.sum()
        xy = arr[:, 1:]
        centre = (xy * wts[:, None]).sum(axis=0)
        d = xy - centre
        cov = (d * wts[:, None]).T @ d
        vals, vecs = np.linalg.eigh(cov)
        axis = vecs[:, int(np.argmax(vals))]
        # 主方向没有正负：通常用"最早 → 最新"的位移定符号。但发夹弯里 0.45 秒几乎绕成
        # 一个圈，首尾两点的位移会趋近于 0，符号就不可信 —— 这时沿用上一帧的朝向定符号。
        ref = arr[-1, 1:] - arr[0, 1:]
        if float(np.hypot(ref[0], ref[1])) >= 0.35 * span:
            if float(axis @ ref) < 0.0:
                axis = -axis
        elif self._heading is not None and float(axis @ np.asarray(self._heading)) < 0.0:
            axis = -axis
        if self._heading is None or float(axis @ np.asarray(self._heading)) < -0.50:
            # Antiparallel trajectories (e.g. facing backwards after spin/rescue) cannot cross
            # through 0 with inertia > 0.5: snap directly to the verified displacement direction.
            self._heading = (float(axis[0]), float(axis[1]))
            return
        nx = HEADING_INERTIA * self._heading[0] + (1.0 - HEADING_INERTIA) * float(axis[0])
        ny = HEADING_INERTIA * self._heading[1] + (1.0 - HEADING_INERTIA) * float(axis[1])
        nn = math.hypot(nx, ny)
        if nn > 1e-4:
            self._heading = (nx / nn, ny / nn)

    def _follow_projected_route(
        self, mm: np.ndarray, route: STKProjectedRoute, pos: tuple[float, float], *, teleported: bool, backing: bool,
        use_body_heading: bool = True,
    ) -> dict[str, Any]:
        old_progress = self._native_progress
        route_scale = getattr(route, "scale", None)
        scale_ratio = float(np.clip(route_scale / 0.31, 0.65, 3.5)) if (route_scale is not None and route_scale > 0.05) else 1.0
        # 先按"测得的小地图速度"把投影点往前推一格，再让最近点搜索在预测附近收敛。
        # 只用上一帧位置当中心的话，噪声会把它当成棘轮：车越快、投影落后越多（9px/s 时能落后 30px）。
        dt_p = 0.043
        if self._last_t_mono is not None and self._progress_t is not None:
            dt_p = float(np.clip(self._last_t_mono - self._progress_t, 0.02, 0.55))
        self._progress_t = self._last_t_mono
        predicted = old_progress
        if old_progress is not None and not teleported:
            step_px = float(np.clip(self._speed_ema * dt_p, 0.0, 4.5 * scale_ratio))
            predicted = old_progress + (-step_px if backing else step_px)
        # 硬门限按赛道小地图比例自适应，避免短赛道放大后每帧位移大于固定 2.2px 窗口导致投影卡死。
        progress, offset, halfwidth = route.locate(
            pos,
            predicted,
            window=2.2 * scale_ratio,
            back=(1.2 if backing else 0.8) * scale_ratio,
        )
        self._native_progress = progress
        # 横向偏差低通：心点检测是白噪声（±2px），而真实横向偏差是低频量。不平滑的话
        # "回中线"这一项等于直接把噪声乘上增益打给方向键。
        if self._offset_ema is None or teleported:
            self._offset_ema = float(offset)
        else:
            self._offset_ema = 0.65 * self._offset_ema + 0.35 * float(offset)
        offset = self._offset_ema
        tangent = route.at(progress + 1.0) - route.at(progress - 1.0)
        tnorm = max(0.01, float(np.linalg.norm(tangent)))
        tx, ty = float(tangent[0]) / tnorm, float(tangent[1]) / tnorm
        if self._heading is None or teleported:
            self._heading = (tx, ty)
        # 参考点低通：心点检测是 ±2px 白噪声，而车的位置是低频量。不平滑就是拿噪声当方向盘。
        pos_f = (float(pos[0]), float(pos[1]))
        if self._pos_ema is None or teleported:
            self._pos_ema = pos_f
        else:
            self._pos_ema = (0.62 * self._pos_ema[0] + 0.38 * pos_f[0],
                             0.62 * self._pos_ema[1] + 0.38 * pos_f[1])

        # 先基于真实轨迹位移判断是否在持续逆行：若确实在倒着开，不能把 body 朝向强行覆盖回正向切线
        # （否则 `angle(near)` 会变成 0° 误以为直行并喷氮气一路倒开）。
        reverse_motion = False
        wrong_way = False
        if self._speed_ema >= 1.2 * scale_ratio and not backing and len(self._trail) >= 4:
            _t0, bx, by = self._trail[0]
            for observed_at, ox2, oy2 in self._trail:
                if self._last_t_mono is not None and self._last_t_mono - observed_at <= 0.75:
                    break
                bx, by = ox2, oy2
            span = math.hypot(pos[0] - bx, pos[1] - by)
            along = (pos[0] - bx) * tx + (pos[1] - by) * ty
            if span >= 1.3 * scale_ratio and along <= -0.45 * span:
                reverse_motion = True
                if self._wrong_way_since is None:
                    self._wrong_way_since = self._last_t_mono
                if self._last_t_mono is not None:
                    wrong_way = self._last_t_mono - self._wrong_way_since >= 0.55
            else:
                self._wrong_way_since = None
        else:
            self._wrong_way_since = None

        # 车身实际朝向：轨迹位移的低通估计（`_heading`），而不是路线切线。
        hx_c, hy_c = tx, ty
        heading_src = "tangent"
        if use_body_heading and self._heading is not None and self._speed_ema >= 1.1 * scale_ratio:
            hn = math.hypot(self._heading[0], self._heading[1])
            if hn > 0.5:
                hx_c, hy_c = self._heading[0] / hn, self._heading[1] / hn
                heading_src = "body"
        yaw_err = math.degrees(math.atan2(tx * hy_c - ty * hx_c, tx * hx_c + ty * hy_c))
        # 仅当非真实逆行时，>95° 偏航才视作单帧轨迹噪声退回切线；真实逆行时保留车身朝向以立刻掉头。
        if heading_src == "body" and abs(yaw_err) > 95.0 and not (reverse_motion or wrong_way):
            hx_c, hy_c = tx, ty
            heading_src = "tangent"
            yaw_err = 0.0

        # 瞄准距离：按赛道世界比例自适应（短赛道小地图放大后自动看远相应像素），保持物理前瞻距离一致。
        aim_scale = float(np.clip(math.sqrt(scale_ratio), 0.90, 1.75))
        lat_err = abs(float(offset))
        aim = float(np.clip((5.5 + 0.85 * (lat_err / scale_ratio) + 0.10 * abs(yaw_err)) * aim_scale,
                            6.5 * aim_scale, 10.0 * aim_scale))
        near = route.at(progress + aim)
        if (self._track_route is not None
                and (self._track_route.reference_offsets is not None or self._track_route.tactical_offsets is not None)
                and not backing and not teleported and not route.last_gated and abs(offset) <= halfwidth * 0.80):
            near = self._track_route.tactical_target(route, progress + aim)
        far = route.at(progress + max(aim + 4.0 * aim_scale, 11.0 * aim_scale))

        def angle(target: np.ndarray) -> float:
            """从（平滑后的）车位置指向前视点，基准是车身实际朝向。

            正 = 目标在右手边。这个符号是几何自明的：目标在右就往右打，
            不再需要任何"横向偏差 → 修正角"的隐式换算，也就不会再叠两遍修正。
            """
            dx, dy = float(target[0]) - self._pos_ema[0], float(target[1]) - self._pos_ema[1]
            return math.degrees(math.atan2(hx_c * dy - hy_c * dx, hx_c * dx + hy_c * dy))

        delta = 0.0
        if old_progress is not None and not teleported and not backing and abs(offset) < halfwidth + 2.5 * scale_ratio:
            delta = (progress - old_progress + route.length * 0.5) % route.length - route.length * 0.5
        # 纯追踪几何角已经包含横向修正（目标点在路中央，车偏了角度自然朝回中），
        # 不能再叠一次 offset 项，否则同一份偏差被修正两遍、来回过冲。
        steer = angle(near)
        # 保持当前车头半秒后的落点，与同一段前方路线比较。在路缘及刚压出路肩时都保持有效。
        predicted_edge = 0.0
        if (heading_src == "body" and not teleported and not backing and
                not route.last_gated and abs(offset) <= halfwidth + 2.0 * scale_ratio and self._speed_ema >= 3.0 * scale_ratio):
            travel = 0.5 * self._speed_ema
            future_s = progress + travel * max(0.0, hx_c * tx + hy_c * ty)
            centre = route.at(future_s)
            direction = route.at(future_s + 1.0) - route.at(future_s - 1.0)
            norm = max(0.01, math.hypot(*direction))
            dx = self._pos_ema[0] + travel * hx_c - centre[0]
            dy = self._pos_ema[1] + travel * hy_c - centre[1]
            predicted_edge = float((direction[0] * dy - direction[1] * dx) / (norm * halfwidth))
            bend = route.turn_within(progress, aim)
            # 弯外或直道侧滑将压线就提前加舵拉回，弯内已经指向内侧路缘就松舵。
            if abs(predicted_edge) > 0.72 and (
                (abs(bend) >= 12.0 and bend * steer > 0)
                or (abs(predicted_edge) > 0.88 and predicted_edge * steer < 0)
            ):
                correction = min(9.5, (abs(predicted_edge) - 0.72) * 7.0)
                if bend * predicted_edge > 0 and abs(bend) >= 12.0:
                    correction = min(correction, abs(steer))
                steer -= math.copysign(correction, predicted_edge)
        # 单帧斜率限制 + 轻度非对称一阶低通：入弯加深时响应略快(0.48)减少拐弯滞后，回正时保持平滑(0.42)抑抖。
        # 若车身已经真实逆行/大幅反向偏航（>= 85°），必须立刻给出完整掉头角，不能被 ±18°/帧 限幅卡成小角度。
        bypass_steer_slew = heading_src == "body" and (reverse_motion or wrong_way or abs(yaw_err) >= 85.0)
        if self._route_deg_prev is not None and not bypass_steer_slew:
            steer = self._route_deg_prev + float(np.clip(steer - self._route_deg_prev, -18.0, 18.0))
            alpha = 0.48 if abs(steer) > abs(self._route_deg_prev) else 0.42
            steer = (1.0 - alpha) * self._route_deg_prev + alpha * steer
        self._route_deg_prev = steer
        self.last_debug = _MinimapDebug(mm_bgr=mm, track_mask=route.mask, player_xy=pos, heading=self._heading,
                                        near_target=tuple(near), far_target=tuple(far))
        bend_now = route.bend_at(progress)
        sharp = max(route.bend_sharp, 0.1)
        look_px = PREVIEW_LOOK_PX * scale_ratio
        bend_ahead, bend_px = route.peak_bend(progress + 2.0 * scale_ratio, look_px, entry_threshold=sharp)
        boost_span = 72.0 * scale_ratio
        boost_threshold = max(sharp, 2.0 / scale_ratio)
        peak, entry = route.peak_bend(progress, boost_span, entry_threshold=boost_threshold)
        clear = entry if peak >= boost_threshold else boost_span
        row_hint = None
        banana_distance = math.inf
        if self._track_route is not None and self._track_route.banana_indices:
            for index in self._track_route.banana_indices:
                distance = (float(route.arc[index]) - progress) % route.length
                if distance < banana_distance:
                    banana_distance = distance
                    row_hint = self._track_route.banana_gaps.get(index)
            clear = min(clear, banana_distance)
        bend_ref = max(bend_now, 0.45 * route.bend_typical, 0.05)
        bend_ratio = bend_ahead / bend_ref
        inside_bend = bend_now >= 0.80 * sharp
        bend_hot = inside_bend or bend_ahead >= sharp
        corner_pre_deg = route.turn_within(progress, 10.0 * scale_ratio)
        corner_pre_px = 0.0 if inside_bend else (bend_px / scale_ratio) + 2.0
        return {
            "map_detected": True,
            "map_valid": True,
            "map_route_valid": True,
            "map_route_offset_px": offset,
            "map_route_halfwidth_px": halfwidth,
            "map_route_grade": route.grade(progress),
            "map_scale_ratio": round(scale_ratio, 3),
            "map_steer_deg": steer,
            "map_curve_deg": angle(far),
            "map_bend_deg": route.turn_ahead(progress, max(aim + 4.0 * aim_scale, 9.5 * scale_ratio)),
            # 更远的一段路：刹车需要的是"前面有没有急弯"，不是"我现在瞄的那个点歪不歪"。
            "map_corner_deg": corner_pre_deg,
            "map_corner_px": corner_pre_px,
            "boost_clear_px": clear / scale_ratio,
            "banana_row_hint": row_hint,
            # Only activate camera row-gap threading for genuine multi-banana rows (row_hint is not None)
            # within ~21m (6.5*scale_ratio) so staggered single bananas or mid-corner distant sand
            # banks (33m out) never trigger false -0.65 swerves or suppress corner steering.
            "map_banana_near": (
                not (backing or teleported or route.last_gated or wrong_way)
                and row_hint is not None
                and banana_distance <= 6.5 * scale_ratio
            ),
            "map_bend_now": bend_now,
            "map_bend_ahead": bend_ahead,
            "map_bend_ratio": bend_ratio,
            "map_bend_hot": bool(bend_hot),
            "map_predicted_edge_ratio": predicted_edge,
            # 回线目标就用同一个前视点：以前这里是 `route.at(progress + 2.5)`，2.5px 的前瞻
            # 把 ±2px 的心点噪声放大成 ±16° 的角度抖动，而回线时它占 75% 权重——那正是
            # "越回越偏"的来源。纯追踪本身就走的是"朝前方路上开"，不需要第二个目标点。
            "map_rejoin_deg": angle(near),
            "map_yaw_err_deg": yaw_err,
            "map_heading_src": heading_src,
            "map_off_track_px": max(0.0, abs(offset) - halfwidth),
            "map_step_progress": (delta / scale_ratio) if 0 < delta <= 4.5 * scale_ratio else 0.0,
            "map_speed_px": self._speed_ema,
            "map_lap_pct": 100.0 * progress / route.length,
            "map_wrong_way": wrong_way,
            "map_teleported": teleported,
            "map_route_gated": bool(getattr(route, "last_gated", False)),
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

    def heading_deg(self) -> float | None:
        """Current world-space minimap heading in degrees (+x right, +y down)."""
        if self._heading is None:
            return None
        return float(math.degrees(math.atan2(self._heading[1], self._heading[0])))

    def predict_yaw(
        self,
        steer_dir: int,
        dt_s: float,
        *,
        drifting: bool = False,
        omega_deg_s: float | None = None,
    ) -> None:
        """Zero-lag complementary yaw prediction: rotate heading in real time while LEFT/RIGHT is held.

        steer_dir: -1 (LEFT), 0 (straight), +1 (RIGHT).
        In screen coordinates (+x right, +y down), positive angle rotates clockwise (RIGHT).
        """
        if self._heading is None or steer_dir == 0 or dt_s <= 0.0:
            return
        dt = min(0.25, float(dt_s))
        if omega_deg_s is not None and math.isfinite(omega_deg_s) and omega_deg_s > 0.0:
            rate = float(omega_deg_s) * (1.45 if drifting else 1.0)
        else:
            rate = 82.0 if drifting else 56.0
        dtheta = math.radians(float(steer_dir) * rate * dt)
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
        start_xy: tuple[float, float] | None = None
        if self._projected_route is not None and len(self._projected_route.points) > 0:
            start_xy = (float(self._projected_route.points[0, 0]), float(self._projected_route.points[0, 1]))
        best: tuple[float, float, float] | None = None
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < 20 or area > 1600 or min(bw, bh) <= 4:
                continue
            aspect = bw / max(1.0, float(bh))
            if aspect < 0.45 or aspect > 2.2:
                continue
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            # Ignore small red start/finish bar glitches when the kart was last seen far away.
            if (
                start_xy is not None
                and self._last_pos is not None
                and (area < 65 or min(bw, bh) <= 6)
                and math.hypot(cx - start_xy[0], cy - start_xy[1]) <= 9.0
                and math.hypot(self._last_pos[0] - start_xy[0], self._last_pos[1] - start_xy[1]) > 25.0
            ):
                continue
            near_ribbon = False
            if ribbon_hint is not None:
                ix, iy = int(round(cx)), int(round(cy))
                y1, y2 = max(0, iy - 8), min(ribbon_hint.shape[0], iy + 9)
                x1, x2 = max(0, ix - 8), min(ribbon_hint.shape[1], ix + 9)
                near_ribbon = bool(np.any(ribbon_hint[y1:y2, x1:x2] > 0))
            score = min(float(area), 260.0)
            if self._last_pos is not None:
                d_prev = math.hypot(cx - self._last_pos[0], cy - self._last_pos[1])
                # A rescue teleport always drops the kart ON the road ribbon, never >22px away off-track;
                # reject distant off-road red/pink world-lighting glare behind the translucent minimap.
                if ribbon_hint is not None and not near_ribbon and d_prev > 22.0:
                    continue
                if d_prev <= 20.0:
                    score += 420.0 - d_prev * 10.0
                elif d_prev <= 45.0:
                    score += 80.0
            if near_ribbon:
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
            self._next_route_fit_at = now
            self.reset_motion()
        if self._track_route is not None and now >= self._next_route_fit_at:
            previous = self._projected_route
            self._projected_route = self._track_route.align(mm, current=previous)
            if previous is not None and self._projected_route is not previous:
                self.reset_motion()
            locked_ok = self._projected_route is not None and self._projected_route.confidence >= 0.65
            self._next_route_fit_at = now + (6.0 if locked_ok else 2.0)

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
        proj_scale = getattr(self._projected_route, "scale", None)
        rsr = float(np.clip(proj_scale / 0.31, 0.65, 3.5)) if (proj_scale is not None and proj_scale > 0.05) else 1.0
        teleported = False
        step_dist = 0.0
        if self._last_pos is not None:
            step_dist = math.hypot(px - self._last_pos[0], py - self._last_pos[1])
            if step_dist > 18.0 * rsr:
                teleported = True
                self.reset_motion()
                self._last_on_track_d = None
        self._last_pos = (px, py)
        self._last_t_mono = now
        self._trail.append((now, px, py))
        self._update_speed(now)

        # Detect true spinning-in-place / wall trap on the minimap (net displacement < 4.5*rsr over >= 4.2s)
        stuck_spin = False
        if len(self._trail) >= 12:
            t0_tr, x0_tr, y0_tr = self._trail[0]
            if (now - t0_tr) >= 4.2:
                ref_x, ref_y = x0_tr, y0_tr
                for ts, tx, ty in self._trail:
                    if (now - ts) <= 4.3:
                        ref_x, ref_y = tx, ty
                        break
                if math.hypot(px - ref_x, py - ref_y) < 4.5 * rsr:
                    stuck_spin = True

        if backing:
            self._last_backing_at = now
        # 车身朝向：**用最近 0.30 秒的轨迹、按时间衰减做加权直线拟合**（见 _update_heading）。
        #
        # 旧实现是"往回找第一个离当前 ≥1.65~3.2px 的点"再 EMA(0.76/0.24)：
        # 4px/s 时那个点要往回找 0.65 秒，加上 EMA 的时间常数，等效滞后 ≈0.78 秒。
        # 而方向键是相对车身打出去的 —— 拿 0.78 秒前的车头当基准，控制器永远在纠正
        # "0.78 秒前的朝向"，舵就一直压到车身早就转过头为止：车从跑道外拐回来、
        # 冲过中线、再从对面拐回来，一路走之字。闭环仿真里把滞后从 0.78s 降到 0.20s，
        # 横向偏差 rms 从 6.1px 掉到 2.6px、最大值从 12.3px 掉到 5.5px。
        self._update_heading(now, px, py, step_dist, teleported=teleported)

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
        self._last_gap_x: float | None = None
        km = np.zeros((self.WORK_H, self.WORK_W), dtype=bool)
        km[69:89, 84:116] = True    # driver helmet + shoulders
        km[89:139, 76:124] = True   # player blue kart chassis + tires
        self._kart_mask = km
        self._valid_water_roi = ~km[76:112, 30:170]
        self._valid_water_cnt = max(1, int(np.sum(self._valid_water_roi)))

    def detect(self, frame_or_small_bgr: np.ndarray, *, mapped_banana: bool = False,
               row_hint: tuple[int, int] | None = None,
               ignore_blue_water: bool = False) -> dict[str, Any]:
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
        water_roi = np.s_[76:112, 30:170]
        if ignore_blue_water:
            # Self-calibrated cool/blue road surface (moonlit snow, ice, neon, underwater glass):
            # blue ground pixels are the drivable road itself, not an off-track river hazard.
            water = np.zeros((H_img, W), dtype=np.float32)
            water_ratio = 0.0
            water_ahead = 0.0
            water_escape = 0.0
        else:
            # Painted primary royal-blue guardrails/props (H>=103, S>=195) are not water.
            water = (
                (H >= 78) & (H <= 135) & (S_u8 >= 48) & (V < 215)
                & ~((H >= 103) & (S_u8 >= 195)) & not_kart
            ).astype(np.float32)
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
        if ignore_blue_water:
            sky_ground[68:, :] = 0.0
        else:
            # Real sky visible near ground level (tilted/flipped camera) is bright pale blue,
            # not dark saturated royal-blue guardrails or indoor props.
            sky_ground[68:, :] = (
                (H[68:, :] >= 85) & (H[68:, :] <= 135)
                & (V[68:, :] >= 185) & (S_u8[68:, :] >= 40) & (S_u8[68:, :] <= 155)
                & not_kart[68:, :]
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
        # Compact bright objects (bananas, cones) inside the forward driving lane.
        # Large connected sand banks, shadows, and tunnel openings must not trigger a dodge.
        obstacle_escape = 0.0
        passage = ""
        objects = []
        bright_roi = bright_obs[56:100, 48:152]
        if bright_roi.any():
            _, _, blobs, centres = cv2.connectedComponentsWithStats(bright_roi.astype(np.uint8))
            for (x, y, width, height, area), (cx, cy) in zip(blobs[1:], centres[1:]):
                if not (8 <= area <= 180 and 3 <= width <= 20 and 3 <= height <= 22):
                    continue
                if x == 0 or y == 0 or x + width == 104 or y + height == 44:
                    continue
                cx, cy = cx + 48, cy + 56
                lane_x = float(np.interp(cy, [62, 71, 79, 88, 97, 107], path_c[::-1]))
                # On low-texture pavement the corridor may follow the obstacle's own outline.
                if conf <= 0.25:
                    lane_x = 100.0
                half = float(np.interp(cy, [62, 71, 79, 88, 97, 107], [12, 15, 18, 21, 24, 27]))
                if abs(cx - lane_x) <= half + width / 2:
                    # Perspective-normalized occupied interval, expanded by kart half-width and margin.
                    lo = (x + 48 - lane_x) / half - 0.24
                    hi = (x + 48 + width - lane_x) / half + 0.24
                    objects.append((cy, cx, lane_x, half, lo, hi, width, height))
            threats = [obj for obj in objects if abs(obj[1] - 100) <= 10 + obj[6] / 2]
            if threats:
                cy, cx, lane_x, half, _, _, _, height = max(threats)
                row = [(o[4], o[5]) for o in objects if abs(o[0] - cy) <= (o[7] + height) / 2]
                middle = inner_passage(row, 0.72)
                if middle is not None:
                    passage = "middle"
                    obstacle_escape = float(np.clip((lane_x + middle * half - 100) / half, -0.65, 0.65))
                else:
                    left, right = min(lo for lo, _ in row), max(hi for _, hi in row)
                    if left <= -0.72 and right >= 0.72:
                        passage = "blocked"
                    else:
                        passage = "side"
                        obstacle_escape = 0.60 if 0.72 - right > left + 0.72 else -0.60
        if mapped_banana:
            # The corridor detector can trace a banana as the edge of the road.
            # Use camera coordinates for both members of a mapped row at a common depth.
            mask = cv2.inRange(hsv[52:105, 16:184], (14, 125, 90), (36, 255, 255))
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            boxes = []
            for x, y, w, h, area in stats[1:].tolist():
                if (x > 0 and y > 0 and x + w < 168 and y + h < 53 and 6 <= area <= 450
                        and 3 <= w <= 42 and 3 <= h <= 32 and 0.45 <= w / h <= 2.4):
                    boxes.append((x + 16, x + 16 + w, y + 52 + h, h))
            gaps = []
            boxes.sort()
            for left, right in zip(boxes, boxes[1:]):
                height = min(left[3], right[3])
                if abs(left[2] - right[2]) > max(3, height * 0.45) or max(left[3], right[3]) > 1.6 * height:
                    continue
                # Close-up peel tips spread out. Reserve room for the kart between the silhouettes.
                if right[0] - left[1] < max(6, 0.75 * height):
                    continue
                center = (left[1] + right[0]) / 2
                if abs(center - 100) <= 38 and right[0] - left[1] <= 6 * height:
                    gaps.append((left, right, center))
            if gaps:
                reference = self._last_gap_x if self._last_gap_x is not None else 100.0
                center = min(gaps, key=lambda g: abs(g[2] - reference))[2]
                if row_hint is not None:
                    rank, count = row_hint
                    # Only use the ordinal if every banana in the row was seen at this depth.
                    for start in range(len(gaps) - count + 2):
                        row = gaps[start:start + count - 1]
                        if all(a[1] == b[0] for a, b in zip(row, row[1:])):
                            center = row[rank][2]
                            break
                self._last_gap_x = center
                passage = "mapped-middle"
                obstacle_escape = float(np.clip((center - 100) / 25, -0.65, 0.65))
        else:
            self._last_gap_x = None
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
            "obstacle_escape": obstacle_escape,
            "obstacle_passage": passage,
            "road_view_invalid": False,
        }


class STKVisionAnalyzer:
    """Pure-CPU multi-sensor vision: OpenCV Viterbi Road Corridor + 3D Wall/Raycast + Minimap GPS."""

    _RAY_ANGLES_DEG: tuple[float, ...] = (-56.0, -48.0, -40.0, -32.0, -24.0, -16.0, -8.0, 0.0, 8.0, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0)

    def __init__(self, *, stall_delta: float = 3.2, track_route: STKTrackRoute | None = None) -> None:
        self.stall_delta = float(stall_delta)
        self.minimap = STKMinimapNavigator(track_route)
        self.road_detector = STKRoadCorridorDetector()
        self.surface = RoadSurfaceTracker()
        self._prev_gray: np.ndarray | None = None
        self._motion_stability = StableSignal()
        self._road_hsv_ema: np.ndarray | None = None
        self._road_std_ema: np.ndarray | None = None
        self._blue_road_streak: int = 0
        self._blue_road_surface: bool = False
        self._last_pickup = None
        self.last_rays: list[tuple[tuple[int, int], tuple[int, int], float]] = []
        self.last_road_pts: list[tuple[int, int, int, int]] = []

    def reset(self) -> None:
        self._prev_gray = None
        self._motion_stability.reset()
        self._road_hsv_ema = None
        self._road_std_ema = None
        self._blue_road_streak = 0
        self._blue_road_surface = False
        self._last_pickup = None
        self.minimap.reset()
        self.surface.reset()
        self.last_rays = []
        self.last_road_pts = []

    def reset_motion(self) -> None:
        """Reset transient optical/heading buffers after rescue while preserving locked HD track map."""
        self._prev_gray = None
        self._motion_stability.reset()
        self.minimap.reset_motion()
        self.surface.reset()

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
        small = (
            frame_bgr
            if frame_bgr.shape[:2] == (240, 320)
            else cv2.resize(frame_bgr, (320, 240), interpolation=cv2.INTER_LINEAR)
        )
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

        # Locate the kart before selecting a camera passage through a mapped obstacle row.
        mm_info = self.minimap.analyze(
            frame_bgr,
            lookahead_px=lookahead_px,
            is_moving=(motion >= self.stall_delta),
            now_mono=now,
            backing=backing,
        )

        road_info = self.road_detector.detect(
            small,
            mapped_banana=mm_info.get("map_banana_near", False),
            row_hint=mm_info.get("banana_row_hint"),
            ignore_blue_water=self._blue_road_surface,
        )
        # Self-calibrate cool/blue road surfaces (moonlit snow, ice, neon, underwater glass):
        # if >=50% of the ground is flagged blue "water" while verified dead-center on the main track,
        # the road itself is blue-lit and must not be treated as an off-track river hazard.
        if not self._blue_road_surface and mm_info.get("map_route_valid"):
            scale_norm = max(0.5, float(mm_info.get("map_scale_ratio", 1.0)))
            on_verified_center = (
                not mm_info.get("map_teleported")
                and not mm_info.get("map_wrong_way")
                and (float(mm_info.get("map_off_track_px", 0.0)) / scale_norm) <= 0.25
            )
            if on_verified_center:
                if float(road_info.get("road_water_ratio", 0.0)) >= 0.50:
                    self._blue_road_streak += 1
                    if self._blue_road_streak >= 2:
                        self._blue_road_surface = True
                        road_info = self.road_detector.detect(
                            small,
                            mapped_banana=mm_info.get("map_banana_near", False),
                            row_hint=mm_info.get("banana_row_hint"),
                            ignore_blue_water=True,
                        )
                else:
                    self._blue_road_streak = 0
        self.last_road_pts = list(road_info["road_corridor_pts"])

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

        # 4b. 近场路面跟踪：小地图判"赛道往哪走"，这里判"车和路面此刻的关系"。
        #     路面跟踪器自己决定什么时候学颜色（"像不像一条路"由它内部的几何检查把关），
        #     这里只把"小地图确认居中"作为一个额外线索传下去。
        map_centered = bool(
            map_valid and abs(float(mm_info.get("map_route_offset_px", 99.0))) <= 1.0
            and abs(map_steer_deg) <= 12.0 and not view_invalid
        )
        surf = self.surface.update(small, map_centered=map_centered)
        # 老检测器把"低饱和+高亮度"也算成天空，而沙丘正好是浅色的 —— 车一开上沙丘它就
        # 报"视野无效"，而那正是最需要看清路面在哪的瞬间。所以只有真的在水里/水下才作废
        # 视觉；浅色沙地交给路面跟踪器自己判断（它找不到路面会自己说 on_road=False）。
        if view_invalid and float(road_info["road_water_ratio"]) >= 0.55:
            surf = RoadSurface()

        pickup_aim = None
        candidate = None
        track = self.minimap._track_route
        if (track and track.total_length_m > 0 and mm_info.get("map_route_valid")
                and not (backing or view_invalid or mm_info.get("map_teleported") or mm_info.get("map_wrong_way")
                         or mm_info.get("map_route_gated")) and abs(map_steer_deg) < 18):
            station = mm_info["map_lap_pct"] * track.total_length_m / 100
            lateral = mm_info["map_route_offset_px"] / max(0.5, mm_info["map_route_halfwidth_px"])
            ahead = [(s, lat, tag) for _, s, lat, tag in track.scene_items
                     if 2 <= (s-station) % track.total_length_m <= 22]
            bottles = [(s, lat) for s, lat, tag in ahead if tag in ("small-nitro", "big-nitro")
                       and abs(lat) <= 0.72 and abs(lat-lateral) < 0.65
                       and not any(other == "banana" and abs((other_s-s+track.total_length_m/2)
                                   % track.total_length_m-track.total_length_m/2) < 12
                                   and min(lat, lateral)-0.45 <= other_lat <= max(lat, lateral)+0.45
                                   for other_s, other_lat, other in ahead)]
            if bottles:
                s, lat = min(bottles, key=lambda obj: (obj[0]-station) % track.total_length_m)
                spots = [(x,y) for x,y in visible_objects(hsv, False) if 91 <= y <= 117 and abs(x-160) <= 26
                         and (abs(lat-lateral) < 0.15 or abs(x-160) <= 5 or (lat-lateral)*(x-160) > 0)]
                if len(spots) == 1:
                    x, y = spots[0]
                    candidate = (s, lat, now, x, y)
                    prev = self._last_pickup
                    if (prev and prev[:2] == candidate[:2] and 0 < now-prev[2] < 0.16
                            and abs(x-prev[3]) < 8 and -2 <= y-prev[4] <= 8):
                        pickup_aim = float(np.clip((x-160)/52, -0.36, 0.36))
        self._last_pickup = candidate
        return STKPerception(
            pickup_aim=pickup_aim,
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
            map_corner_deg=float(mm_info.get("map_corner_deg", 0.0)),
            banana_row_hint=mm_info.get("banana_row_hint"),
            map_banana_near=mm_info.get("map_banana_near", False),
            boost_clear_px=mm_info.get("boost_clear_px"),
            map_corner_px=float(mm_info.get("map_corner_px", 0.0)),
            map_bend_now=float(mm_info.get("map_bend_now", 0.0)),
            map_bend_ahead=float(mm_info.get("map_bend_ahead", 0.0)),
            map_bend_ratio=float(mm_info.get("map_bend_ratio", 0.0)),
            map_predicted_edge_ratio=float(mm_info.get("map_predicted_edge_ratio", 0.0)),
            map_bend_hot=bool(mm_info.get("map_bend_hot", False)),
            map_route_valid=bool(mm_info.get("map_route_valid", False)),
            map_route_offset_px=float(mm_info.get("map_route_offset_px", 0.0)),
            map_route_halfwidth_px=float(mm_info.get("map_route_halfwidth_px", 0.0)),
            map_route_grade=float(mm_info.get("map_route_grade", 0.0)),
            map_scale_ratio=float(mm_info.get("map_scale_ratio", 1.0)),
            map_off_track_px=float(mm_info.get("map_off_track_px", 0.0)),
            map_step_progress=float(mm_info.get("map_step_progress", 0.0)),
            map_speed_px=float(mm_info.get("map_speed_px", 0.0)),
            map_lap_pct=float(mm_info.get("map_lap_pct", 0.0)),
            map_wrong_way=bool(mm_info.get("map_wrong_way", False)),
            map_stuck_spin=bool(mm_info.get("map_stuck_spin", False)),
            map_teleported=bool(mm_info.get("map_teleported", False)),
            map_heading_src=str(mm_info.get("map_heading_src", "tangent")),
            map_yaw_err_deg=float(mm_info.get("map_yaw_err_deg", 0.0)),
            obstacle_passage=road_info.get("obstacle_passage", ""),
            obstacle_escape=float(road_info.get("obstacle_escape", 0.0)),
            map_route_gated=bool(mm_info.get("map_route_gated", False)),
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
            surface_ok=bool(surf.ok),
            surface_lat=round(float(surf.lat), 3),
            surface_heading_deg=round(float(surf.heading_deg), 1),
            surface_conf=round(float(surf.conf), 3),
            surface_on_road=bool(surf.on_road),
            surface_coverage=round(float(surf.coverage), 3),
            surface_edge_px=round(float(surf.edge_gap_px), 1),
            surface_booted=bool(self.surface.booted),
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

    # 1b. 近场路面（真正的方向盘依据）：画出路面横带 + 车身位置，一眼就能看出"车在路的哪边"。
    if perc.surface_ok:
        band_col = (60, 235, 90) if perc.surface_on_road else (60, 90, 255)
        for y_row, span in getattr(analyzer.surface, "last_span", {}).items():
            center, half = span
            y_s = int(round(y_row * sy_r))
            cv2.line(vis, (int((center - half) * sx_r), y_s), (int((center + half) * sx_r), y_s), band_col, 2)
            cv2.circle(vis, (int(center * sx_r), y_s), 3, band_col, -1)
        cv2.line(vis, (int(CAR_X_WORK * sx_r), int(148 * sy_r)), (int(CAR_X_WORK * sx_r), int(182 * sy_r)),
                 (255, 255, 255), 2)
        lat_txt = f"{perc.surface_lat:+.2f}"
        cv2.putText(vis, lat_txt, (int(CAR_X_WORK * sx_r) + 6, int(182 * sy_r)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, lat_txt, (int(CAR_X_WORK * sx_r) + 6, int(182 * sy_r)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, band_col, 1, cv2.LINE_AA)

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
    cv2.rectangle(vis, (0, 0), (480, 58), (18, 20, 26), -1)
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
    if perc.surface_ok:
        road_txt = (f"SURF:lat={perc.surface_lat:+.2f} h={perc.surface_heading_deg:+.0f}d "
                    f"c={perc.surface_conf:.2f}{'' if perc.surface_on_road else ' OFF'}"
                    f" | MAP:{perc.map_steer_deg:+.0f}d")
    else:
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
    # 前瞻：小地图扫出来的"前方比脚下急多少倍 + 还有多远"，是提前减速的依据，画出来才看得见。
    if perc.map_corner_px > 0.0 and perc.map_bend_ratio >= 1.05:
        cv2.putText(vis, f"AHEAD x{perc.map_bend_ratio:.1f} in {perc.map_corner_px:.0f}px",
                    (6, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 235, 170), 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# 3. Tier-1 Cerebellum Controller (3D Environment-First + Human Micro-Feathering)
# ---------------------------------------------------------------------------


def surface_from_perception(p: STKPerception) -> RoadSurface:
    """Rebuild the near-field surface reading carried on a perception frame."""
    return RoadSurface(
        ok=bool(p.surface_ok),
        lat=float(p.surface_lat),
        heading_deg=float(p.surface_heading_deg),
        coverage=float(p.surface_coverage),
        conf=float(p.surface_conf),
        on_road=bool(p.surface_on_road),
        drift_px=float(p.surface_edge_px),
        edge_gap_px=float(p.surface_edge_px),
    )


def evaluate_stk_belief_health(
    p: STKPerception,
    *,
    now: float,
    monitor: EvidenceConflictMonitor,
    throttle_on: bool = False,
    backing: bool = False,
    mismatch_streak: int = 0,
    stall_s: float = 0.0,
) -> BeliefHealth:
    """Separately assess STK's 4 belief channels (position, heading, passability, ui_state)
    and surface explicit cross-channel evidence conflicts for cautious speed scaling & attribution.
    """
    scale_ratio = max(0.5, float(p.map_scale_ratio))
    off_norm = float(p.map_off_track_px) / scale_ratio
    speed_norm = float(p.map_speed_px) / scale_ratio
    hw = max(0.5, float(p.map_route_halfwidth_px))
    edge_ratio = abs(float(p.map_route_offset_px)) / hw if p.map_route_valid else 0.0
    climbing = (
        p.map_route_valid and p.map_route_grade >= 0.10 and off_norm <= 0.65
        and abs(p.map_steer_deg) <= 22.0 and not p.road_view_invalid
    )

    pos_ok = bool(p.map_valid and p.map_route_valid and not p.map_route_gated and not p.map_teleported)
    hdg_ok = bool(p.map_valid and p.map_heading_src == "body" and not p.map_wrong_way and mismatch_streak < 3)
    pass_ok = bool(not p.road_view_invalid and p.road_water_ratio < 0.25 and (p.front_wall_risk < 0.65 or climbing))
    ui_ok = bool(not p.road_view_invalid and not p.map_wrong_way)

    conflicts: list[EvidenceConflict] = []
    # 1. Position vs Passability: minimap claims centered on road, yet forward view is blocked by wall/cliff
    if (
        p.map_route_valid
        and edge_ratio <= 0.50
        and not climbing
        and not p.road_view_invalid
        and p.front_wall_risk >= 0.68
        and p.ray_front_clear <= 0.12
    ):
        conflicts.append(EvidenceConflict(
            channels=("position", "passability"),
            code="position_vs_passability",
            severity=0.82,
            detail=(
                f"map_centered(edge={edge_ratio:.2f}w) vs front_wall_blocked"
                f"(wall={p.front_wall_risk:.2f}, ray={p.ray_front_clear:.2f})"
            ),
        ))
    # 1b. Position vs Passability (inverse): minimap claims far off-track while visual corridor is wide open
    elif (
        p.map_route_valid
        and off_norm >= 1.15
        and p.road_conf >= 0.68
        and p.ray_front_clear >= 0.35
        and p.front_wall_risk < 0.25
        and not p.road_view_invalid
    ):
        conflicts.append(EvidenceConflict(
            channels=("position", "passability"),
            code="position_vs_visual_road",
            severity=0.68,
            detail=f"map_off_track(off={off_norm:.2f}px) vs open_visual_road(conf={p.road_conf:.2f})",
        ))

    # 2. Heading vs Visual Road: locked route steer strongly opposes confident visual corridor direction
    if (
        p.map_route_valid
        and not p.map_route_gated
        and not p.road_view_invalid
        and p.road_conf >= 0.55
        and abs(p.map_steer_deg) >= 14.0
        and abs(p.road_dir_deg) >= 24.0
        and (p.map_steer_deg * p.road_dir_deg) < 0.0
    ):
        conflicts.append(EvidenceConflict(
            channels=("heading", "passability"),
            code="heading_vs_visual_road",
            severity=0.66,
            detail=f"map_steer={p.map_steer_deg:+.1f}deg opposes visual_road={p.road_dir_deg:+.1f}deg(conf={p.road_conf:.2f})",
        ))

    # 3. Heading vs Action: repeated steering actions failed to produce predicted yaw response
    if mismatch_streak >= 3 and p.map_valid and speed_norm >= 2.0 and not backing:
        conflicts.append(EvidenceConflict(
            channels=("heading", "action"),
            code="heading_vs_action",
            severity=0.72,
            detail=f"steer_outcome_mismatch_streak={mismatch_streak}",
        ))

    # 4. Passability vs Motion: open route + throttle held, yet vehicle speed stalled
    if (
        throttle_on
        and not backing
        and p.map_valid
        and p.map_route_valid
        and off_norm <= 0.65
        and speed_norm < 1.0
        and stall_s >= 0.50
    ):
        conflicts.append(EvidenceConflict(
            channels=("passability", "motion"),
            code="passability_vs_motion",
            severity=0.78,
            detail=f"throttle_on_open_route vs stalled(v={speed_norm:.2f}, stall={stall_s:.2f}s)",
        ))

    # 5. UI / Camera view invalid or localization jump / wrong-way
    if p.road_view_invalid:
        conflicts.append(EvidenceConflict(
            channels=("ui_state", "passability"),
            code="ui_view_invalid",
            severity=0.88,
            detail="camera_view_occluded_or_invalid",
        ))
    elif p.map_wrong_way:
        conflicts.append(EvidenceConflict(
            channels=("heading", "ui_state"),
            code="wrong_way_heading",
            severity=0.92,
            detail=f"heading_opposes_route(yaw={p.map_yaw_err_deg:+.1f}deg)",
        ))
    elif p.map_route_gated:
        conflicts.append(EvidenceConflict(
            channels=("position", "ui_state"),
            code="localization_gated_jump",
            severity=0.76,
            detail="minimap_route_gate_released_jump",
        ))

    return monitor.observe(
        now=now,
        channels_ok={
            "position": pos_ok,
            "heading": hdg_ok,
            "passability": pass_ok,
            "ui_state": ui_ok,
        },
        conflicts=conflicts,
    )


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

    def __init__(
        self,
        params: dict[str, float] | None = None,
        *,
        track_profile: STKTrackProfile | None = None,
    ) -> None:
        self.params = dict(DEFAULT_STK_PARAMS)
        if params:
            self.params.update({k: float(v) for k, v in params.items() if k in STK_PARAM_BOUNDS})
        self.track_profile = track_profile if track_profile is not None else STKTrackProfile()
        self._prev_err: float | None = None
        self._angle_ema: float = 0.0
        self._prev_off: float | None = None
        self._d_err_ema: float = 0.0
        self._err_t: float | None = None   # 上一次算 err 的时刻（把误差变化率换算成"每秒"）
        self._hold_dir: str = ""
        self._hold_until: float = 0.0
        self._release_until_t: float = 0.0
        self._brake_until: float = 0.0
        self._next_brake_at: float = 0.0
        self._recovering: bool = False
        self._committed_steer = False
        self._blocked_since: float | None = None
        self._backout_started = 0.0
        self._backout_dur = 0.68
        self._backout_streak = 0
        self._backout_turn = ""
        self._next_backout_at = 0.0
        self._drift_dir = ""
        self._drive_seen_until = 0.0
        self.last_steer_cmd: float = 0.0
        self.last_target_speed: float = 0.0   # 当帧实际采用的目标速度（逐帧台账用）
        self.last_pd_cmd: float = 0.0         # 阻尼后的转向指令（负数 = 正在往反方向打）
        # 前瞻计划：跨帧沿用的"前方弯道"结论（deg = 脚下这段的转角，px = 最急处还有多远）
        self._preview_deg: float = 0.0
        self._preview_px: float = 0.0
        self._preview_ratio: float = 1.0      # 前方比脚下急多少倍（减速判据）
        self._preview_until: float = 0.0      # 这一份减速计划的有效期
        self.last_preview_deg: float = 0.0
        self.last_preview_px: float = 0.0
        self.corner_speeds: CornerSpeeds | None = None
        self.dynamics: ActuatorDynamicsModel | None = None
        self.last_safe_speed: float = 99.0    # 前方最急弯允许的过弯速度
        self.last_speed_limit: float = 99.0   # 前瞻包络给出的"现在最多能开多快"
        self.road_state: str = "unknown"
        self.key_deadlines: dict[str, float] = {}
        # --- 行为有效性台账：每个转向动作都要在 140ms 后结算"有没有把车拉回来" ---
        self._act_dir: str = ""          # 正在执行的转向动作
        self._act_started: float = 0.0
        self._act_err0: float = 0.0      # 动作开始时的误差
        self._act_off0: float = 0.0      # 动作开始时的离路像素
        self._act_lat0: float = 0.0      # 动作开始时的近场横向偏差（路面跟踪）
        self._away_since: float | None = None   # 与最新目标方向持续背离的起点
        self._suspect_until: float = 0.0        # 该方向被判无效的冷却终点
        self._suspect_streak: int = 0
        self._last_suspect_at: float = -1e9
        self._sign_flip: int = 1          # 左右映射自校准（-1 = 已翻转）
        self._flip_count: int = 0
        self._last_flip_at: float = -1e9
        self._holdoff_until = 0.0
        self._next_holdoff_at: float = 0.0
        self._amp_prev: float = 0.0       # 转向幅度斜率限幅
        self._verified_dir: str = ""      # 上一次被证实有效的方向
        self._verified_until: float = 0.0
        self.action_stats: dict[str, int] = {
            "issued": 0, "verified": 0, "worsened": 0, "suspect": 0, "conflict": 0, "flips": 0,
        }
        self.last_action_note: str = ""

    def reset_state(self) -> None:
        self._prev_err = None
        self._angle_ema = 0.0
        self._prev_off = None
        self._d_err_ema = 0.0
        self._err_t = None
        self._hold_dir = ""
        self._hold_until = 0.0
        self._release_until_t = 0.0
        self._brake_until = 0.0
        self._next_brake_at = 0.0
        self._recovering = False
        self._committed_steer = False
        self._blocked_since = None
        self._backout_started = 0.0
        self._backout_dur = 0.68
        self._backout_streak = 0
        self._backout_turn = ""
        self._next_backout_at = 0.0
        self._drift_dir = ""
        self._drive_seen_until = 0.0
        self.last_steer_cmd = 0.0
        self.last_target_speed = 0.0
        self.last_pd_cmd = 0.0
        self._preview_deg = 0.0
        self._preview_px = 0.0
        self._preview_ratio = 1.0
        self._preview_until = 0.0
        self.last_preview_deg = 0.0
        self.last_preview_px = 0.0
        self.last_safe_speed = 99.0
        self.last_speed_limit = 99.0
        self.road_state = "unknown"
        self.key_deadlines.clear()
        self._act_dir = ""
        self._act_started = 0.0
        self._act_err0 = 0.0
        self._act_off0 = 0.0
        self._act_lat0 = 0.0
        self._away_since = None
        self._suspect_until = 0.0
        self._suspect_streak = 0
        self._last_suspect_at = -1e9
        self._amp_prev = 0.0
        self._verified_dir = ""
        self._verified_until = 0.0
        self._holdoff_until = 0.0
        self._next_holdoff_at = 0.0
        self.last_action_note = ""

    def _audit_steering(self, p: STKPerception, now: float, steer_key: str, err: float) -> tuple[bool, bool, str]:
        """结算上一个转向动作是否有效；区分「无效」与「方向冲突」两种性质。

        上一版把"方向盘与小地图目标不一致"直接当成无效，结果回线时一路松手，
        90% 的帧不按方向键 —— 那是瘫痪不是修复。现在分两级：

          * **conflict（方向冲突）**：方向盘与当前瞄准点背向 >= 200ms。只降幅（0.7×），
            不禁止转向、不累计无效次数。视觉和小地图打架是常态，不该让车停转。
          * **suspect（无效）**：动作窗口 140ms 后，误差或离路像素**确实变大**才算数。
            连续 3 次（≈0.6s、每 180ms 记一次）且离路 >= 3px，才松手回正 100ms；
            连续 4 次且 `sign_flip_max > 0` 才翻转左右映射（默认关闭 —— 实测会来回抖）。

        Returns `(suspect, conflict, note)`。
        """
        map_ang = 0.0
        if p.map_valid:
            # 必须和方向盘用的是**同一个**角度：compute_steer_signal 在路线锁定分支里
            # 一律用 map_steer_deg（回线时也是），这里却拿 map_rejoin_deg（近端瞄准点）
            # 去比。发夹弯里近端点在前瞻点的另一侧，两帧一过就判"方向冲突"→ 转向幅度
            # 打 0.7 —— 偏偏那就是最需要满舵的地方。实测 r3 有 239/710 帧挂在这里。
            map_ang = float(p.map_steer_deg)
        want = ""
        if self._surface_enabled() and p.surface_ok and p.surface_conf >= 0.32:
            # 有近场路面就直接用它判"该往哪打"：横向偏了看偏移，只是歪了看朝向。
            aim = float(p.surface_lat) if abs(p.surface_lat) > 0.15 else float(p.surface_heading_deg) / 20.0
            if abs(aim) >= 0.15 and abs(err) >= 0.12 and not p.road_view_invalid:
                want = "RIGHT" if aim > 0 else "LEFT"
        elif p.map_valid and abs(map_ang) >= 10.0 and not p.map_wrong_way and not p.road_view_invalid and abs(err) >= 0.12:
            want = "RIGHT" if map_ang > 0 else "LEFT"
        if want and want != steer_key:
            if self._away_since is None:
                self._away_since = now
        else:
            self._away_since = None
        conflict = self._away_since is not None and (now - self._away_since) >= 0.20
        if conflict:
            self.action_stats["conflict"] += 1
            self.last_action_note = "冲突:小地图目标在另一侧"

        outcome = ""
        if self._act_dir and (now - self._act_started) >= 0.14:
            d_err = abs(err) - abs(self._act_err0)
            d_off = float(p.map_off_track_px) - self._act_off0
            # 近场路面给的是连续量：横向偏差真的在收小，就是有效；在变大，就是无效。
            d_lat = 0.0
            if self._surface_enabled() and p.surface_ok and p.surface_conf >= 0.32 and abs(p.surface_heading_deg) <= 22.0:
                d_lat = abs(float(p.surface_lat)) - self._act_lat0
            tightening_route_bend = (
                p.map_route_valid
                and want == steer_key
                and self._act_dir == steer_key
                and (float(p.map_off_track_px) / max(0.5, float(p.map_scale_ratio))) <= 0.50
                and (abs(float(p.map_bend_deg)) >= 18.0 or abs(map_ang) >= 24.0)
            )
            if d_err <= -0.015 or d_off <= -0.10 or d_lat <= -0.06:
                outcome = "ok"
            elif (not tightening_route_bend and d_err >= 0.06) or d_off >= 0.60 or d_lat >= 0.22:
                outcome = "worsened"
            elif abs(d_err) < 0.03 and abs(d_off) < 0.40 and p.map_off_track_px <= 1.0:
                outcome = "ok"      # 稳定跟随弯道，也算有效
            self._act_dir = ""

        if outcome == "worsened":
            if (now - self._last_suspect_at) >= 0.18:
                self._suspect_streak += 1
                self._last_suspect_at = now
            self._suspect_until = now + 0.45
            self.action_stats["worsened"] += 1
            self.action_stats["suspect"] += 1
            self.last_action_note = "无效:误差/离路扩大"
        elif outcome == "ok":
            self.action_stats["verified"] += 1
            self._verified_dir = steer_key
            self._verified_until = now + 0.90
            self._suspect_streak = 0
            if not conflict:
                self.last_action_note = "有效"

        if self._suspect_until and now >= self._suspect_until:
            self._suspect_streak = 0
            self._suspect_until = 0.0

        max_flips = int(round(float(self.params.get("sign_flip_max", 0.0) or 0.0)))
        if (self._suspect_streak >= 4 and self._flip_count < max_flips
                and (now - self._last_flip_at) >= 4.0):
            self._sign_flip *= -1
            self._flip_count += 1
            self.action_stats["flips"] += 1
            self._last_flip_at = now
            self._suspect_streak = 0
            self._suspect_until = 0.0
            self._away_since = None
            self.last_action_note = f"左右映射自校准#{self._flip_count}(sign={self._sign_flip:+d})"
            return False, False, self.last_action_note

        return (now < self._suspect_until), conflict, self.last_action_note

    def _surface_enabled(self) -> bool:
        override = self.track_profile.surface_steering_enabled
        return SURFACE_STEERING_ENABLED if override is None else bool(override)

    def _surface_live(self, p: STKPerception) -> bool:
        """近场路面这一帧是否可信到可以接管方向。"""
        if not self._surface_enabled():
            return False
        return bool(p.surface_ok and p.surface_conf >= 0.32)

    def _surface_route_mix(
        self, p: STKPerception, map_err: float, *, map_angle: float = 0.0
    ) -> tuple[float, float]:
        """方向盘由「车与路面的实时关系」决定，小地图只做前瞻与兜底。

        * 出界（`on_road=False`）：只看眼睛立刻回正，地图最多在方向一致时补 15%（别过头）。
        * 直线保持：路面直 + 车在中间 + 地图也没说前面有弯 → 阻尼直行，不打方向。
        * 正常行驶：视觉为主（横向位置 + 路面朝向），地图按 6~22% 掺入，
          再叠一个小前瞻前馈，让车在弯里提前一点点倾进去（这就是"提前切左右边"）。
        """
        surf = surface_from_perception(p)
        s_err, s_corner = surface_steer(surf)
        # 弯度只用来决定"什么时候该踩刹车"：小地图看得比眼睛远，这是它该干的活。
        corner = max(s_corner, 0.85 * abs(p.map_bend_deg), 0.62 * abs(map_angle))

        if not p.surface_on_road:
            # 已经出界：不加任何延迟，按最近的边直接打回去。
            err = 0.88 * s_err + 0.12 * map_err if map_err * s_err > 0.0 else s_err
            return float(np.clip(err, -1.0, 1.0)), max(corner, 46.0)

        straight = (
            abs(p.surface_lat) <= 0.20 and abs(p.surface_heading_deg) <= 3.0
            and abs(p.map_bend_deg) <= 12.0 and p.front_wall_risk < 0.45
        )
        if straight:
            # 直道就该直着跑：只留 60% 的小幅修正，避免一帧一帧地来回点方向。
            return float(np.clip(0.60 * s_err, -0.35, 0.35)), corner

        if s_err * map_err <= 0.0:
            w = 0.06          # 打架时眼睛赢，但别让地图彻底闭嘴（防止视觉锁到沙地）
        elif abs(p.map_bend_deg) >= 22.0:
            w = 0.22          # 弯道里给小地图一点权重，它看得比眼睛远
        else:
            w = 0.15
        err = (1.0 - w) * s_err + w * map_err
        # 弯道前瞻前馈：小地图唯一该直接改方向的地方 —— 提前倾进弯里。
        ff = 0.12 * math.tanh(float(p.map_bend_deg) / 45.0)
        if ff * err >= 0.0 and abs(err) < 0.85:
            err += ff * (1.0 - abs(err))
        return float(np.clip(err, -1.0, 1.0)), corner

    # -- 小地图的可信范围 ---------------------------------------------------
    MAP_JUMP_PX = 3.0          # 25Hz 下两帧之间横向偏移最多能涨这么多（1px ≈ 一整条赛道宽）

    def _map_lateral_trustworthy(self, p: STKPerception) -> bool:
        """这一帧的横向偏移，是不是"物理上可能"的读数。

        判据只看**跳变**，不看数值大小 —— 这是上一版栽的坑：当时把 `|off| > 3.5`
        一律当成幽灵读数，可真正的偏离恰恰总是大于 3.5 的，于是"偏得越远越不敢回"。

        真实的偏离是逐帧累积出来的（日志里 0.99 → 1.70 → 1.98 → 2.34 → 2.75 …），
        投影没收敛的幽灵则是一帧从 0 蹦到 10、下一帧又消失（开局第一帧、
        复位与瞬移之后都出现过那个 10.03）。
        """
        off = abs(float(p.map_off_track_px)) / max(0.5, float(p.map_scale_ratio))
        if not p.map_valid:
            self._prev_off = off
            return False
        if self._prev_off is None:
            # 还没有历史：大数值一律先不信，等它自己收敛（开局那一帧就走这条路）。
            self._prev_off = off
            return off < 3.0
        jump = off - self._prev_off
        self._prev_off = off
        return not (off >= 3.0 and jump >= self.MAP_JUMP_PX)

    def _damped_map_angle(self, p: STKPerception, angle: float) -> float:
        """把路线给出的转角做一阶平滑，只压掉"单帧蹦出来的"尖峰，不改变方向。

        上一版在 `|off| > 3.5` 时把方向交给旧走廊检测器的 `road_dir_deg`，或者把转角
        直接砍到 ±14°。两个做法都在实战里反着来：

          * `road_dir_deg` 在沙道上有一半的帧和路线方向相反（真实日志 29/71、57/102），
            它一转手方向盘就开始左右打摆：偏 1 条赛道宽 → 12 秒漂到 10 条宽 → 撞墙；
          * 砍到 ±14° 是在"偏得最远"的时候几乎不打方向 —— 越偏越不敢回，
            这就是"开出赛道还不知道"。

        区分幽灵读数和真实偏离，靠的不是"偏了多少"，而是"它是不是一帧蹦出来的"：
        真实的偏离逐帧累积（日志里 0.99 → 1.70 → 1.98 → 2.34 …），
        投影没收敛的幽灵读数是一帧从 0 跳到 10，下一帧又消失。
        所以这里不做任何方向上的否决，只在时间上平滑：单帧尖峰只兑现 45%，
        而真实的弯道目标会持续几十帧，160ms 内完全跟上。
        """
        if not p.map_valid or p.map_wrong_way:
            self._angle_ema = 0.0
            self._prev_off = None
            return angle
        if not self._map_lateral_trustworthy(p):
            # 投影还没收敛（一帧从 0 蹦到 10 条赛道宽）：这一帧的转角不作为依据，
            # 保持上一次的平滑值，等下一帧自己收敛。方向不接管、不反转、不砍半。
            return float(self._angle_ema)
        # 方向翻转（过发夹弯）时给得快一点，免得把真实的转向拖成迟滞；
        # 同向的抖动只给 45%，专门压左右摆。
        alpha = 0.62 if angle * self._angle_ema < 0.0 else 0.45
        self._angle_ema = alpha * angle + (1.0 - alpha) * self._angle_ema
        return float(self._angle_ema)

    def _preview_plan(self, p: STKPerception, now: float) -> tuple[float, float, float]:
        """按剩余弧长计算当前允许速度，短暂保留上一帧的计划以过滤定位抖动。"""
        if not (p.map_valid and p.map_route_valid) or p.map_teleported or p.map_route_gated or p.map_wrong_way:
            self._preview_deg = 0.0
            self._preview_px = 0.0
            self._preview_ratio = 1.0
            self._preview_until = 0.0
            self.last_preview_deg, self.last_preview_px = 0.0, 0.0
            self.last_safe_speed = 99.0
            self.last_speed_limit = 99.0
            return 0.0, 0.0, math.inf

        ratio_raw = max(1.0, float(p.map_bend_ratio))
        deg_raw = float(p.map_corner_deg)
        px_raw = float(p.map_corner_px)
        if ratio_raw >= self._preview_ratio:
            self._preview_ratio = ratio_raw                        # 变急：立刻跟
        else:
            self._preview_ratio = 0.72 * self._preview_ratio + 0.28 * ratio_raw   # 变缓：慢慢放
        self._preview_deg, self._preview_px = deg_raw, px_raw

        v_cap = math.inf
        if p.map_bend_hot:
            # 距离以小地图 px 计。预留入弯准备时间，再用 v² = v弯² + 2ad
            # 将弯中目标速度反推到当前位置。预测将压到路缘时提早收油。
            cruise = float(self.track_profile.cruise_speed)
            min_frac = float(self.track_profile.corner_speed_fraction)
            speed_norm = float(p.map_speed_px) / max(0.5, float(p.map_scale_ratio))
            edge_risk = min(1.0, max(0.0, abs(p.map_predicted_edge_ratio) - 0.75))
            corner_speed = cruise * min_frac - 0.6 * edge_risk
            if self.corner_speeds is not None:
                corner_speed = self.corner_speeds.limit(p, corner_speed)
            usable_px = max(0.0, px_raw - speed_norm * (0.85 + 0.25 * edge_risk))
            base_v_cap = min(cruise, math.sqrt(corner_speed ** 2 + 2.8 * usable_px))
            v_cap = base_v_cap
            if self.dynamics is not None and len(self.dynamics.coast_decels) >= self.dynamics.min_decel_samples:
                decel_2a = 2.0 * float(np.clip(self.dynamics.coast_decel(default=1.40), 0.85, 2.20))
                v_cap = min(cruise, math.sqrt(corner_speed ** 2 + decel_2a * usable_px))
                self.dynamics.predicted_ticks += 1
                if abs(v_cap - base_v_cap) >= 0.15:
                    self.dynamics.changed_cmd_ticks += 1
            self._preview_until = now + PREVIEW_HOLD_S
        elif now < self._preview_until:
            v_cap = self.last_speed_limit

        self.last_preview_deg = float(self._preview_deg)
        self.last_preview_px = float(px_raw)
        self.last_safe_speed = float(v_cap if math.isfinite(v_cap) else 99.0)
        self.last_speed_limit = float(v_cap if math.isfinite(v_cap) else 99.0)
        return self._preview_deg, px_raw, v_cap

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
            angle = float(p.map_steer_deg)
            # 仅当已进入真实弯道(|angle|>=12°, |bend|>=14°)且近场路面与地图路线同向时，用近场观测提前入弯；
            # 直道上严禁叠加 ±10° 视觉额外角，避免走廊方向抖动把 1° 小误差放大成 11° 左右画龙。
            if (not p.road_view_invalid and p.road_conf >= 0.50
                    and abs(angle) >= 12.0 and abs(p.map_bend_deg) >= 14.0
                    and road_steer * angle > 0 and p.road_offset_mid * p.road_dir_deg > 0):
                visual_angle = 55.0 * road_steer
                extra = min(10.0, max(0.0, abs(visual_angle) - abs(angle)))
                angle += math.copysign(extra, angle)
            off_norm = float(p.map_off_track_px) / max(0.5, float(p.map_scale_ratio))
            # 通用提前进弯前馈：前方 13px 内已有确认弯道且尚未压向内沿时，提早平滑带入转角，减少入弯滞后。
            if (not p.road_view_invalid and 0.0 < self._preview_px <= 13.0
                    and abs(self._preview_deg) >= 24.0 and off_norm <= 0.8
                    and abs(p.map_predicted_edge_ratio) < 0.70):
                ramp = float(np.clip(1.0 - self._preview_px / 13.0, 0.0, 1.0))
                if angle * self._preview_deg > 0.0:
                    angle += math.copysign(6.5 * ramp, self._preview_deg)
                elif abs(angle) <= 7.0:
                    angle += math.copysign(4.0 * ramp, self._preview_deg)
            angle = self._damped_map_angle(p, angle)
            # 软膝映射：50° 的弯只给 0.66，幅度不再随角度线性爆掉。
            map_err = 0.88 * math.tanh(angle / 58.0)
            # 同向路段自学习偏置（来自本赛道独立目录 learned_sectors.json）：只顺向微调，绝不反抢方向盘。
            if not p.road_view_invalid and abs(sector_bias) >= 0.05 and map_err * sector_bias > 0.0:
                bias = min(0.06, abs(sector_bias) * 0.22)
                if abs(p.map_bend_deg) < 12 and abs(p.map_curve_deg) < 16 and not p.map_banana_near:
                    bias = min(bias, 0.35 * abs(map_err))
                map_err = float(np.clip(map_err + math.copysign(bias, map_err), -1.0, 1.0))
            if (p.map_banana_near and not recovering and not p.map_route_gated
                    and off_norm <= 0.1 and abs(p.map_predicted_edge_ratio) < 0.75):
                return map_err, max(abs(p.map_bend_deg), abs(angle) * 0.52)
            if self._surface_live(p):
                return self._surface_route_mix(p, map_err, map_angle=angle)
            return map_err, max(abs(p.map_bend_deg), abs(angle) * 0.52)
        if p.road_view_invalid:
            # 视野失效期间横向偏移没有意义，清掉历史，免得恢复后拿旧值判跳变。
            self._prev_off = None
            return (0.88 * math.tanh(rejoin_deg / 58.0) if p.map_valid else 0.0), 60.0
        water_risk = max(p.road_water_ratio, p.road_water_ahead)
        if water_risk >= 0.20 and abs(p.road_water_escape) >= 0.30:
            return math.copysign(max(0.44, abs(p.road_water_escape) * 0.85), p.road_water_escape), 55.0
        if p.front_wall_risk >= 0.74 and abs(p.wall_escape_dir) >= 0.18:
            return math.copysign(max(0.48, abs(p.wall_escape_dir)), p.wall_escape_dir), 60.0
        # 没有锁定的路线时，近场路面一样能开：车在路面上正常跑，出界立刻回线。
        if self._surface_live(p):
            # 涉水风险仍然优先，但只认"路面前方真的有水"这种有证据的判断，
            # 不能用旧走廊的 road_conf（它在沙地上虚高，会伪造出一片水把方向盘带偏）。
            if water_risk >= 0.30 and abs(p.road_water_escape) >= 0.25:
                return math.copysign(max(0.44, abs(p.road_water_escape) * 0.85), p.road_water_escape), 55.0
            map_hint = float(np.clip(p.map_steer_deg / 42.0, -1.0, 1.0)) if p.map_valid else 0.0
            return self._surface_route_mix(p, map_hint, map_angle=p.map_steer_deg if p.map_valid else 0.0)
        if recovering:
            if p.map_valid and (p.map_off_track_px >= 1.5 or p.map_wrong_way):
                visible_edge = (
                    not p.map_wrong_way and p.map_off_track_px <= 4.0 and p.road_conf >= 0.43
                    and abs(p.road_offset_near) >= 0.30 and p.road_offset_near * road_steer > 0.0
                )
                if visible_edge and p.road_offset_near * rejoin_deg < 0.0:
                    return math.copysign(max(0.48, abs(road_steer)), p.road_offset_near), 42.0
                return 0.90 * math.tanh(rejoin_deg / 60.0), max(32.0, abs(rejoin_deg))
            if p.road_conf >= 0.32 and abs(road_steer) >= 0.14 and max(p.road_water_ratio, p.road_water_ahead) >= 0.20:
                return road_steer, 55.0
            if p.road_conf >= 0.32:
                # Follow the visible edge back onto the road before aiming farther along the bend.
                if abs(p.road_offset_near) >= 0.22:
                    return float(np.clip(1.05 * p.road_offset_near, -0.85, 0.85)), 32.0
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

        # ---- 提前进弯：弯还没到，方向盘先带一点 ----
        # 只在"当前方向已经一致"时加，绝不从反方向抢方向盘。幅度随距离收敛（到弯口最大），
        # 目的是让车带着转角进弯，而不是撞到弯口才从正中开始打 —— 那 0.3~0.5 秒的滞后
        # 在 9px/s 下就是一条赛道宽。
        if self._preview_px > 0.0 and abs(self._preview_deg) >= 24.0 and p.map_off_track_px <= 1.2:
            ramp = float(np.clip(1.0 - self._preview_px / 20.0, 0.0, 1.0))
            if fused * self._preview_deg > 0.0:
                fused += math.copysign(0.16 * ramp, self._preview_deg)
            elif abs(fused) <= 0.10:
                fused += math.copysign(0.08 * ramp, self._preview_deg)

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
        evidence_caution_scale: float = 1.0,
        evidence_suppress_boost: bool = False,
    ) -> set[str]:
        now = float(now_mono) if now_mono is not None else (tick_idx * 0.04)
        # 进化出来的参数必须在「路线锁定」这条主路径上真正生效，否则自学习是在对着噪声调参。
        params = self.params
        steer_gain = float(params["steer_gain"])
        deadzone = float(params["deadzone"])
        kd_damp = float(params["kd_damp"])
        self.key_deadlines.clear()
        scale_ratio = max(0.5, float(p.map_scale_ratio))
        off_norm = float(p.map_off_track_px) / scale_ratio
        path_verified = (p.map_route_valid and abs(p.map_route_offset_px) <= p.map_route_halfwidth_px * 0.65
                         and abs(p.map_steer_deg) <= 22 and not p.road_view_invalid)
        water_risk = corroborated_preview_risk(p.road_water_ahead, p.road_water_ratio, path_verified=path_verified)
        visual_edge = p.road_conf >= 0.32 and abs(p.road_offset_near) >= (0.22 if self._recovering else 0.38)
        map_edge = p.map_valid and off_norm >= (1.5 if self._recovering else 2.5)
        surface_live = self._surface_live(p)
        if surface_live:
            # 近场路面是唯一权威：车还在路面上就正常跑；出界了立刻进回线。
            # 这样就不会再因为小地图 0.3px 的抖动，让整场 50% 的帧都挂在"回线"里。
            self._recovering = (not p.surface_on_road) or abs(p.surface_lat) >= 1.05
        else:
            self._recovering = visual_edge or map_edge or p.map_wrong_way
        if p.map_route_valid and not surface_live:
            self._recovering = off_norm >= (0.30 if self._recovering else 0.75) or p.map_wrong_way
        if p.road_water_ratio >= 0.25 or p.map_wrong_way:
            self._recovering = True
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

        # 先读一次"前方的路"：方向盘要用它做提前进弯，速度要用它做提前刹车。
        _preview_deg, _preview_px, v_allow = self._preview_plan(p, now)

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
        # 投影整条弧都跳出连续窗口 = 这一帧的几何不可信（复位/瞬移瞬间），沿用上一帧的期望
        # 转角，别让控制器跟着一次错误的几何跳变去打方向。
        if p.map_route_gated and p.map_route_valid and self._prev_err is not None:
            err = float(self._prev_err)
        speed_norm = float(p.map_speed_px) / scale_ratio
        escape = 0.0
        passage = ""
        steep_ramp = p.map_route_valid and abs(p.map_route_grade) >= float(self.track_profile.ramp_grade_threshold)
        if not p.road_view_invalid:
            if p.road_water_ratio >= 0.22 and abs(p.road_water_escape) >= 0.30:
                escape = p.road_water_escape
            elif (self.track_profile.wall_avoid_enabled
                  and p.front_wall_risk >= 0.74 and abs(p.wall_escape_dir) >= 0.25
                  and (not p.map_route_valid or (
                      not steep_ramp and p.ray_front_clear < 0.45
                      and not (off_norm <= 0.25 and abs(p.map_steer_deg) <= 10.0 and speed_norm >= 3.5)
                      and not (off_norm <= 0.25 and speed_norm >= 4.5 and abs(p.map_steer_deg) >= 12.0 and p.wall_escape_dir * err < 0)
                      and (
                          (p.road_conf < 0.30 and (off_norm >= 0.30 or speed_norm < 3.5 or p.ray_front_clear < 0.14))
                          or (p.ray_front_clear < 0.15 and p.wall_escape_dir * err > 0
                              and (abs(err) >= 0.22 or off_norm >= 0.35 or p.road_conf < 0.40))
                          or (p.front_wall_risk >= 0.82 and p.ray_front_clear <= 0.12
                              and p.road_dir_deg * p.wall_escape_dir > 0
                              and abs(p.road_dir_deg) >= 32.0
                              and (off_norm >= 0.35 or speed_norm < 2.5 or p.ray_front_clear <= 0.10))
                      )
                  ))):
                escape = p.wall_escape_dir
            elif self.track_profile.obstacle_avoid_enabled and (
                    not steep_ramp or (p.map_banana_near and p.obstacle_passage == "mapped-middle")):
                # 当路线已处于明显转向(>=18°)且视觉避障指向反方向时，不让局部噪点把车反向甩向路外或香蕉；
                # 当路线仍在大角度弯中(>=24°)时，不让 mapped-middle 过早抢舵。
                passage = p.obstacle_passage
                if passage == "mapped-middle" and p.map_route_valid and abs(p.map_steer_deg) >= 24.0:
                    passage = ""
                elif not (p.map_route_valid and abs(p.map_steer_deg) >= 18.0 and p.obstacle_escape * err < 0):
                    escape = p.obstacle_escape
        # Near an outer shoulder (or already projected past an edge), keep braking for the hazard
        # but do not swerve further off the road against the verified route direction.
        avoid_hazard = bool(escape or passage)
        if p.map_route_valid and escape and err * escape < 0:
            near_outer_edge = (
                p.map_route_halfwidth_px > 0
                and abs(p.map_route_offset_px) >= 0.70 * p.map_route_halfwidth_px
                and p.map_route_offset_px * escape > 0
            )
            projected_outer_edge = (
                abs(p.map_predicted_edge_ratio) >= 0.70
                and p.map_predicted_edge_ratio * escape > 0
            )
            if near_outer_edge or projected_outer_edge:
                escape = 0.0
        if passage == "mapped-middle" and (escape or p.obstacle_escape == 0.0):
            err = 0.20 * err + 0.80 * escape
        elif passage == "middle" and (escape or p.obstacle_escape == 0.0):
            err = 0.35 * err + 0.65 * escape
        elif escape:
            err = math.copysign(max(0.48, abs(escape)), escape)
        elif (p.pickup_aim is not None and not passage and not self._recovering and not steep_ramp
              and not p.map_banana_near and not p.map_bend_hot and abs(err) < 0.28
              and abs(p.map_predicted_edge_ratio) < 0.55 and water_risk < 0.18
              and p.ray_front_clear >= 0.22):
            err = 0.50 * err + 0.50 * p.pickup_aim
        self.last_steer_cmd = round(err, 3)

        climbing = (
            p.map_route_valid and p.map_route_grade >= 0.10 and off_norm <= 0.65
            and abs(p.map_steer_deg) <= 22.0 and not p.road_view_invalid and water_risk < 0.20
        )

        # When wedged against a wall, forward steering alone cannot create turning room.
        can_back_out = not p.road_view_invalid and p.road_water_ratio < 0.25 and not p.map_teleported
        slow = speed_norm < 1.5 if p.map_detected or p.map_valid else p.stale_s >= 0.5
        corner_trap = not climbing and p.ray_front_clear <= 0.08 and p.front_wall_risk >= 0.20
        open_route_ahead = p.map_route_valid and off_norm <= 0.40 and (
            (p.road_conf >= 0.45 and p.ray_front_clear >= 0.14)
            or (p.road_conf >= 0.35 and p.ray_front_clear >= 0.22)
        )
        obstacle_visible = (
            (p.front_wall_risk >= 0.65 and not climbing and not open_route_ahead)
            or corner_trap
            or (map_edge and p.stale_s >= 0.65)
        )
        no_response = p.map_valid and speed_norm < 0.65 and now < self._drive_seen_until
        blocked = can_back_out and slow and (obstacle_visible or no_response)
        if p.map_valid and speed_norm >= 3.2 and now - self._backout_started > 3.0:
            self._backout_streak = 0
        # 同一位置连续 2 次倒车仍未脱困时不再无限复读倒车/阻塞救援，让脊髓 BACKSPACE 立即把车放回正中。
        backout_exhausted = self._backout_streak >= 2 and (now - self._backout_started) <= 14.0
        if blocked:
            if self._blocked_since is None:
                self._blocked_since = now
            if not backout_exhausted and now >= self._next_backout_at and now - self._blocked_since >= (0.40 if obstacle_visible else 0.90):
                self._backout_streak = (self._backout_streak + 1) if (now - self._backout_started <= 10.0) else 1
                self._backout_dur = 1.02 if self._backout_streak >= 2 else 0.68
                self._backout_started = now
                self._next_backout_at = now + self._backout_dur + 1.32
                self._hold_dir = ""
                self._drift_dir = ""
                self._release_until_t = now
                # When wedged nose-first into a wall, the close-up camera can flip direction;
                # prefer the locked route heading when available, falling back to visual corridor.
                if p.map_route_valid and not p.map_route_gated and abs(p.map_steer_deg) >= 12.0:
                    exit_dir = p.map_steer_deg / 45.0
                elif (p.front_wall_risk >= 0.65 or corner_trap) and abs(p.wall_escape_dir) >= 0.18:
                    exit_dir = p.wall_escape_dir
                elif corner_trap and p.road_conf >= 0.40 and abs(p.road_dir_deg) >= 18.0:
                    exit_dir = p.road_dir_deg / 45.0
                else:
                    exit_dir = err
                if no_response and p.front_wall_risk < 0.65 and not corner_trap and p.map_valid and abs(p.map_steer_deg) >= 19.0:
                    exit_dir = p.map_steer_deg / 48.0
                if abs(exit_dir) < 0.18:
                    # Never reverse dead-straight back into the exact same pillar/post: swing nose toward
                    # road center (or open visual corridor, alternating on repeat traps).
                    if (p.map_route_valid and p.map_route_halfwidth_px > 0
                            and abs(p.map_route_offset_px) >= 0.15 * p.map_route_halfwidth_px):
                        exit_dir = -math.copysign(0.50, p.map_route_offset_px)
                    elif p.road_conf >= 0.35 and abs(p.road_offset_mid) >= 0.12:
                        exit_dir = p.road_offset_mid
                    elif self._backout_streak >= 2:
                        exit_dir = 0.50 if (self._backout_streak % 2 == 0) else -0.50
                self._backout_turn = ("LEFT" if exit_dir > 0 else "RIGHT") if abs(exit_dir) >= 0.18 else ""
            elif not backout_exhausted and now >= self._next_backout_at:
                self.road_state = "blocked"
        else:
            self._blocked_since = None
        if can_back_out and self._next_backout_at and now < self._backout_started + self._backout_dur:
            self.road_state = "back-out"
            self.last_target_speed = 0.0    # 倒车脱困时不前进，台账里别显示成上一帧的巡航速度
            keys = {"DOWN"}
            # 倒车转向窗口封顶 0.28s（0.22s..0.50s）：足够把车头偏开墙柱 ~30°，绝不按满 0.8s 甩成 140° 掉头逆行。
            turn_start = self._backout_started + 0.22
            turn_end = self._backout_started + min(self._backout_dur, 0.50)
            if self._backout_turn and turn_start <= now < turn_end:
                keys.add(self._backout_turn)
            self.key_deadlines["DOWN"] = self._backout_started + self._backout_dur
            if self._backout_turn in keys:
                self.key_deadlines[self._backout_turn] = turn_end
            return keys
        if not can_back_out:
            self._backout_started = -math.inf

        if self._prev_err is None:
            raw_d = 0.0
        else:
            raw_d = max(-0.35, min(0.35, err - self._prev_err))
        self._prev_err = err
        self._d_err_ema = 0.55 * self._d_err_ema + 0.45 * raw_d

        # ---- PD：误差 + 阻尼（阻尼项按"每秒"算，单位是秒）----
        # 旧写法 `abs(err) + copysign(1,err)*kd_damp*0.45*Δerr每帧`：Δerr 是每帧增量，
        # 0.45/帧换算成连续时间只有 ~0.02 秒，等于没有阻尼。
        # 现在 `STEER_DAMP_S = 0.35` 秒：误差以 2/秒 的速度收敛时，指令会提前 0.8 归零 ——
        # 也就是**在误差过零之前就把舵放开甚至反打**。这一项专门治
        # "从跑道外拐回来、一脚油又冲到对面"：等 err 自己过零再反舵，已经晚了半个周期。
        dt_e = 0.04 if self._err_t is None else float(np.clip(now - self._err_t, 0.016, 0.20))
        self._err_t = now
        damp = STEER_DAMP_S * kd_damp / 1.15          # kd_damp 是进化器在调的旧旋钮，保留它的作用
        # 阻尼项限幅 ±0.55：单帧噪声能把 err 变化率推到 8/秒，不限幅的话一次抖动就能
        # 把指令顶到反方向满舵。限幅之后它仍然是"收敛得越快、舵放得越早"。
        damp_term = float(np.clip(damp * (self._d_err_ema / dt_e), -0.55, 0.55))
        straight_wall_clear = p.front_wall_risk < 0.45 or (p.ray_front_clear >= 0.22 and p.road_conf >= 0.35)
        trim_straight = (
            p.map_valid and p.map_route_valid and p.map_route_halfwidth_px > 0
            and not (self._recovering or avoid_hazard or p.map_banana_near or p.map_route_gated
                     or p.map_teleported or p.map_bend_hot or p.road_view_invalid)
            and abs(p.map_route_offset_px) < 0.42 * p.map_route_halfwidth_px
            and abs(p.map_predicted_edge_ratio) < 0.45 and p.map_off_track_px <= 0.05
            and abs(p.map_steer_deg) < 11.0 and abs(p.map_bend_deg) < 10 and abs(p.map_curve_deg) < 14
            and abs(p.map_yaw_err_deg) < 5.0 and abs(err) <= 0.22
            and straight_wall_clear and water_risk < 0.18
        )
        if trim_straight:
            # On straights: (1) shrinking error releases to 0 without counter-steering;
            # (2) 1-frame noise jumps cannot amplify small errors 4x-8x into hard swerves.
            if damp_term * err < 0.0:
                damp_term = float(np.clip(damp_term, -abs(err), abs(err)))
            else:
                cap = 0.35 * abs(err)
                damp_term = float(np.clip(damp_term, -cap, cap))
        elif p.map_route_valid and damp_term * err > 0.0:
            # Derivative term exists to damp converging errors, not amplify a 7-deg trim (err=0.08)
            # into a 0.50 full-lock swerve on a 1-frame noise flip.
            cap = min(0.45 * abs(err), 0.16)
            damp_term = float(np.clip(damp_term, -cap, cap))
        elif p.map_route_valid and abs(err) >= 0.22 and abs(p.map_steer_deg) >= 14.0 and damp_term * err < 0.0:
            # Inside a sustained turn, D-term damping may soften steering down to 0 but must not
            # flip sign and counter-steer outward into the edge/barrier.
            damp_term = float(np.clip(damp_term, -abs(err), abs(err)))
        pd_cmd = float(np.clip(err + damp_term, -1.0, 1.0))
        following_gap = passage in ("middle", "mapped-middle")
        if escape and not following_gap:
            pd_cmd = err
        self.last_pd_cmd = pd_cmd          # 只给 trace 看：它和 err 符号相反 = 正在提前反打
        # 幅度斜率限幅：视觉每帧可能从 ±0.1 跳到 ±1.0（切回路线/回线接管时最典型），
        # 不限制就会直接打满方向、把车甩出跑道。收紧慢、放松快。
        amp = abs(pd_cmd) if abs(pd_cmd) <= self._amp_prev else min(abs(pd_cmd), self._amp_prev + 0.30)
        self._amp_prev = amp
        cmd = amp * steer_gain
        # 阻尼可以把指令压过零：这时候真的该反打，不能再按 err 的符号走。
        # 台账（_audit_steering）仍然拿 err 的符号判"目标在另一侧"，否则回线/收线
        # 的每一帧都会被记成"方向冲突"、幅度被打 0.7。
        err_key = "RIGHT" if err > 0 else "LEFT"
        steer_key = "RIGHT" if pd_cmd > 0 else "LEFT"
        if self._sign_flip < 0:
            err_key = "LEFT" if err > 0 else "RIGHT"
            steer_key = "LEFT" if pd_cmd > 0 else "RIGHT"

        # 上一个动作的有效值结算：方向冲突只降幅，真无效才松手，连续无效才校准映射。
        # 这里比的是 **err 的方向**，不是阻尼后的指令方向 —— 阻尼反打时如果拿反打方向去比，
        # 每一帧都会被判成"方向冲突"、幅度打 0.7，等于把刚加上的阻尼又撤掉。
        suspect, conflict, act_note = self._audit_steering(p, now, err_key, err)
        if act_note.startswith("左右映射自校准"):
            err_key = "LEFT" if err_key == "RIGHT" else "RIGHT"
            steer_key = "LEFT" if steer_key == "RIGHT" else "RIGHT"
        # 幅度系数：方向冲突 0.7，动作无效再打 0.85；两样都在才明显收，但绝不停转。
        steer_scale = 0.70 if conflict else 1.0
        if suspect:
            steer_scale *= 0.85

        keys: set[str] = set()

        # On approach to an edge, reduce speed while keeping fine control of steering.
        outside = p.map_predicted_edge_ratio
        nearing_edge = (p.map_route_valid and p.map_heading_src == "body"
                        and abs(outside) >= 0.85 and outside * err < 0
                        and outside * p.map_route_offset_px > 0
                        and abs(p.map_route_offset_px) >= 0.5 * p.map_route_halfwidth_px
                        and abs(err) >= 0.23 and err * pd_cmd > 0
                        and not p.map_teleported and not p.map_route_gated)

        # Use lookahead curvature to slow before turning, with brief brake taps only while moving fast.
        eff_haz = max(p.front_wall_risk, water_risk)
        on_clean_route = (
            p.map_route_valid and off_norm <= 0.35 and not p.map_wrong_way
            and (abs(p.map_steer_deg) <= 45.0 or (p.road_conf >= 0.45 and p.ray_front_clear >= 0.14))
        )
        # On indoor/night/cave tracks and tunnels there is no blue sky, so distant walls/ceilings raise
        # front_wall_risk even on open roads and tunnel turns. When aligned on the verified route,
        # require close 3D ray blockage before slamming the brakes or blocking Nitro.
        if on_clean_route:
            wall_hazard = (
                p.front_wall_risk >= 0.85 and p.ray_front_clear < 0.22
                and p.road_conf < 0.35
            )
        elif p.map_route_valid and off_norm <= 0.65 and not p.map_wrong_way and p.road_conf >= 0.45 and p.ray_front_clear >= 0.14:
            wall_hazard = False
        else:
            wall_hazard = p.front_wall_risk >= (0.75 if p.map_route_valid and off_norm <= 0.30 else 0.50)
        nitro_haz = max(water_risk, p.front_wall_risk if wall_hazard else 0.0) if on_clean_route else eff_haz
        # 只有真正危险（水/贴墙/视野失效，或障碍物因靠近路缘无法绕行而必须减速）才触发 3.6px/s 的紧急减速；
        # 路面单个小障碍在可安全绕行时只柔和转向，不把油门砍断或急刹。
        hard_hazard = p.road_view_invalid or water_risk >= 0.22 or wall_hazard
        blocked_obstacle = passage == "blocked" or (avoid_hazard and not escape and passage not in ("middle", "mapped-middle"))
        hazard_brake = hard_hazard or blocked_obstacle or (avoid_hazard and (p.road_water_ratio >= 0.22 or wall_hazard))
        cautious = self._recovering or hazard_brake
        cruise = float(self.track_profile.cruise_speed)
        if climbing and not avoid_hazard:
            target_speed, throttle_duty = 8.5, 1.0
        elif cautious:
            target_speed, throttle_duty = (3.6, 0.66) if hazard_brake else (5.6, 0.90)
        elif p.map_route_valid:
            target_speed = float(np.interp(corner_deg, [0.0, 18.0, 35.0, 60.0], [cruise, cruise * (7.8 / 9.0), 6.2, 4.4]))
            throttle_duty = 1.0
            # 只有"看得清路面"时才敢全速跑；路面识别不牢靠时先稳一点，
            # 免得把上一版靠龟速掩盖的走线问题变成撞墙。
            # （视觉只观测时不据此限速 —— 否则它一帧看不清就把整场按到 7.0。）
            if self._surface_enabled() and p.surface_ok and p.surface_conf < 0.55:
                target_speed = min(target_speed, 7.0)
        elif corner_deg >= 18.0:
            target_speed = float(np.interp(corner_deg, [18.0, 32.0, 48.0, 70.0], [7.0, 5.6, 4.3, 3.7]))
            throttle_duty = 0.68 if corner_deg >= 32.0 else 0.80
        else:
            target_speed, throttle_duty = math.inf, 1.0
        if p.map_banana_near:
            target_speed = min(target_speed, 4.8)
        if avoid_hazard and not hard_hazard:
            target_speed = min(target_speed, 6.5)
        if nearing_edge and (corner_deg >= 18.0 or abs(p.map_steer_deg) >= 22.0):
            target_speed = min(target_speed, 5.6)
        if self.road_state == "uncertain" and not p.map_route_valid:
            target_speed = min(5.2, target_speed)
            throttle_duty = min(0.64 if p.map_valid else 0.48, throttle_duty)
        # 车身还歪着就别给满油 —— 这是"一脚油就冲到对面"的直接原因。
        # 日志实证 t=38.9→39.8：刚从跑道外拐回来（err 还有 0.32），状态一切到 on-road，
        # 目标速度就从 5.2 跳到 7.5、油门占空比从 0.82 跳到 1.0，速度 1.7→6.3，
        # 同一秒里 err 从 +0.32 掉到 -0.48 —— 车是斜着加速穿过中线的。
        # 这里让速度和油门随偏角连续收缩，而不是等"状态变了"才切换。
        if not climbing:
            if abs(err) >= 0.40:
                target_speed = min(target_speed, 6.0)
                throttle_duty = min(throttle_duty, 0.78)
            elif abs(err) >= 0.24:
                target_speed = min(target_speed, 7.0)
                throttle_duty = min(throttle_duty, 0.90)
        if abs(err) >= 0.16 and not cautious and not p.map_route_valid:
            if local_steer * err > 0.0:
                throttle_duty = min(throttle_duty, max(0.60, local_throttle))
            if vlm_bias * err > 0.0:
                throttle_duty = min(throttle_duty, max(0.60, vlm_throttle))
            if sector_bias * err > 0.0:
                throttle_duty = min(throttle_duty, max(0.60, sector_throttle))
        # 刹车阈值的余量随"已经偏了多少"收缩：车头和目标差 0.7（≈45° 以上）时
        # 还沿用 +1.8 的宽容度，等于允许它带着 7.2 的速度巡航一整段 ——
        # 日志里 t=36~39 秒就是这么冲出去的：目标 5.8，速度 7.2，`7.2 < 5.8+1.8` 所以不刹车。
        if hazard_brake:
            brake_margin = 1.0
        else:
            brake_margin = 1.8 if abs(err) < 0.35 else (1.2 if abs(err) < 0.60 else 0.6)
        brake_at = max(4.6, target_speed + brake_margin)
        # 回线时保留恢复动力，正常入弯时叠加预测限速。
        if math.isfinite(v_allow) and not self._recovering:
            target_speed = min(target_speed, v_allow)
            brake_at = min(brake_at, float(v_allow) + PREVIEW_BRAKE_GAP)
        # 本赛道独立目录学到的危险路段减速（learned_sectors.json），对任意赛道通用。
        if p.map_route_valid and not cautious and not climbing and sector_throttle < 0.98 and math.isfinite(target_speed):
            target_speed = min(target_speed, max(5.6, target_speed * max(0.84, float(sector_throttle))))
        # 多通道证据冲突时进入谨慎控速（不急刹停死，证据恢复一致后自动解除并恢复巡航提速）。
        if float(evidence_caution_scale) < 0.99 and not climbing:
            ev_cap = max(4.6, cruise * max(0.60, float(evidence_caution_scale)))
            target_speed = min(target_speed, ev_cap)
            throttle_duty = min(throttle_duty, max(0.74, float(evidence_caution_scale)))
        self.last_target_speed = float(target_speed) if math.isfinite(target_speed) else 99.0
        clean_straight = (
            p.map_route_valid and not p.map_banana_near and not cautious and not climbing and not nearing_edge
            and corner_deg < 16.0 and abs(err) < 0.36 and abs(p.map_steer_deg) <= 24.0
            and not math.isfinite(v_allow) and off_norm <= 0.15
            and sector_throttle >= 0.98 and float(self.track_profile.cruise_speed) >= 9.0
        )
        if clean_straight:
            brake_at = math.inf
        if p.map_valid and speed_norm > brake_at and now >= self._next_brake_at:
            self._brake_until = now + (0.10 if cautious or corner_deg >= 44.0 else 0.075)
            self._next_brake_at = now + 0.23
        # On-road Nitro/zipper bursts slightly above v_allow on a straight entry should not
        # abruptly cut UP throttle unless genuinely overspeeding or approaching an edge.
        up_speed_cap = (
            target_speed + 0.70
            if (p.map_route_valid and not cautious and off_norm <= 0.15
                and abs(p.map_steer_deg) <= 22.0 and abs(outside) < 0.85)
            else target_speed
        )
        # A nearly centred kart can still be arriving too fast at a confirmed bend.
        # Preserve the straight-line throttle margin until the entry is within
        # the same preparation time used by the braking envelope.
        if (p.map_bend_hot and math.isfinite(v_allow) and not self._recovering
                and abs(p.map_corner_deg) >= 24.0
                and p.map_corner_px <= speed_norm * 0.85):
            up_speed_cap = min(up_speed_cap, v_allow)
        if now < self._brake_until and p.map_valid and speed_norm > target_speed and not clean_straight:
            keys.add("DOWN")
            self.key_deadlines["DOWN"] = self._brake_until
        elif (water_risk < 0.28 or abs(err) >= 0.18) and (
            not p.road_view_invalid or (p.map_valid and p.road_water_ratio < 0.78)
        ) and (
            not p.map_valid or clean_straight or speed_norm <= up_speed_cap
        ):
            # Keep UP pinned on clean straights, while accelerating below target speed on-road,
            # or while climbing back from sticky off-road terrain (non-hazard rejoin) below 4.6 px/s.
            accelerating_clean = (
                clean_straight
                or (
                    p.map_valid and math.isfinite(target_speed)
                    and (
                        ((not cautious) and speed_norm < target_speed * 0.92)
                        or (self._recovering and not hazard_brake and speed_norm < 4.6)
                    )
                )
            )
            if (p.map_valid and speed_norm < 2.8) or accelerating_clean or now % 0.24 < throttle_duty * 0.24:
                keys.add("UP")
                if throttle_duty < 1.0 and not accelerating_clean and (not p.map_valid or speed_norm >= 2.8):
                    self.key_deadlines["UP"] = now - now % 0.24 + throttle_duty * 0.24

        # Hold a confirmed bend or recovery direction across frames; use short taps for centering.
        committed = abs(err) >= 0.25 and (self._recovering or water_risk >= 0.18 or (
            corner_deg >= 30.0 and (p.road_conf >= 0.30 or abs(p.map_bend_deg) >= 28.0)
        ))
        if surface_live:
            # 路面视角下"持续握方向盘"的条件：真的偏了、真的歪了、或者已经出界。
            committed = abs(err) >= 0.28 and (
                not p.surface_on_road
                or abs(p.surface_lat) >= 0.45
                or abs(p.surface_heading_deg) >= 13.0
                or corner_deg >= 30.0
            )
        elif p.map_route_valid:
            # 点按式打方向用于直道和缓弯控线；但在真急弯/即将压出外沿/已离道时，
            # 尽早切到连续握舵提供足够转向角速度，避免因 45%~55% 占空比转向不足冲出外沿。
            shoulder_pullback = (
                p.map_route_halfwidth_px > 0
                and abs(p.map_route_offset_px) >= 0.55 * p.map_route_halfwidth_px
                and p.map_route_offset_px * err < 0
                and abs(err) >= 0.28 and abs(p.map_steer_deg) >= 16.0
            )
            outer_understeer = (
                err * pd_cmd > 0
                and (abs(pd_cmd) >= 0.16 or off_norm >= 0.30)
                and (not suspect or (abs(err) >= 0.50 and abs(p.map_steer_deg) >= 34.0))
                and not (outside * err > 0 and abs(outside) >= 0.30)
                and (
                    (abs(err) >= 0.44 and abs(p.map_steer_deg) >= 30.0 and (abs(outside) >= 0.80 or abs(p.map_bend_deg) >= 22.0))
                    or (abs(outside) >= 0.90 and outside * err < 0 and abs(err) >= 0.34 and abs(p.map_steer_deg) >= 20.0)
                    or shoulder_pullback
                )
            )
            committed = (
                outer_understeer
                or (abs(err) >= 0.68 and (off_norm >= 0.55 or p.map_wrong_way))
                or (abs(err) >= 0.46 and off_norm >= 1.00)
            )
        drift_direction = "RIGHT" if p.map_bend_deg > 0 else "LEFT"
        drift_safe = (
            allow_letter_keys and p.map_route_valid and p.map_valid
            and not cautious and "DOWN" not in keys and not p.map_wrong_way
            and not p.map_teleported and not p.map_route_gated
            and p.map_route_halfwidth_px > 0
            and off_norm <= 0.10
            and abs(p.map_route_offset_px) <= 0.45 * p.map_route_halfwidth_px
            and abs(outside) < 0.60 and abs(p.map_yaw_err_deg) < 18
            and steer_key == drift_direction and err * pd_cmd > 0
        )
        # 漂移(V)只用于高速真急弯（speed_norm >= 5.5 且弯角 >= 35°、转向 >= 32°）：
        # 之前在 5°~21° 缓弯与中速弯误触发漂移导致实战 7/7 次冲出内弯。
        drift_enter = (
            drift_safe and not passage and p.map_bend_hot and speed_norm >= 5.5
            and abs(p.map_bend_deg) >= 35.0 and abs(p.map_steer_deg) >= 32.0
            and p.map_corner_px <= 4.0 and abs(err) >= 0.22
        )
        drift_keep = (
            drift_safe and not passage and self._drift_dir == drift_direction
            and speed_norm >= 4.0 and abs(p.map_bend_deg) >= 22.0
            and abs(p.map_steer_deg) >= 22.0 and abs(err) >= 0.18
        )
        route_drift = drift_enter or drift_keep
        self._drift_dir = drift_direction if route_drift else ""
        # Staying on the road outranks gap-threading: never suppress outer-edge committed steering
        # when already projected off the outer edge (>=0.95) or touching the shoulder (>=0.15).
        edge_emergency = p.map_route_valid and (abs(outside) >= 0.95 or off_norm >= 0.15)
        committed = route_drift or ((not following_gap or edge_emergency) and (committed or (p.map_route_valid and bool(escape))))
        if self._committed_steer and not committed:
            self._hold_dir = ""
            # Give the chassis a brief settling breath when releasing a sustained corner hold on-road
            # so we do not stack an immediate same-direction extra tap and oversteer out of the bend.
            if p.map_route_valid and off_norm <= 0.30 and not escape and not self._recovering and pd_cmd * err >= 0:
                self._release_until_t = now + (0.055 if abs(pd_cmd) < 0.22 else 0.030)
            else:
                self._release_until_t = now
        self._committed_steer = committed
        if self._hold_dir and now >= self._hold_until:
            self._hold_dir = ""
        near_shoulder = (
            p.map_route_valid and p.map_route_halfwidth_px > 0
            and (abs(p.map_route_offset_px) >= 0.45 * p.map_route_halfwidth_px or off_norm > 0.05)
        )
        # 在路线锁定且居中的直道上保持完整 deadzone，减少直道高频左右微摆掉速；
        # 靠边、入弯、回线或非路线锁定时再收紧到 0.065 提高纠偏灵敏度。
        straight_center = p.map_route_valid and not cautious and not near_shoulder and abs(p.map_bend_deg) < 12.0
        if trim_straight and abs(p.map_steer_deg) < 10:
            effective_deadzone = max(deadzone, 0.105)
        elif straight_center:
            effective_deadzone = deadzone
        else:
            effective_deadzone = min(deadzone, 0.065) if (p.road_conf >= 0.42 or cautious or near_shoulder) else deadzone
        # 被判无效且已经在赛道外：先松手让车身回正 100ms，再让地图重新给方向。
        # 死握着反向键是"拐不回来"的直接原因；但松手必须罕见（连续 3 次无效 + 离路 >= 3 + 2s 冷却），
        # 否则会像上一版那样 90% 的帧不转向，彻底瘫痪。
        hold_off = (
            self._suspect_streak >= 3 and suspect and abs(err) >= 0.55
            and off_norm >= 3.0
            and p.front_wall_risk < 0.50 and p.road_water_ratio < 0.25
            and now >= self._next_holdoff_at
        )
        if hold_off:
            self._next_holdoff_at = now + 2.0
            self._holdoff_until = now + 0.10
        if now < self._holdoff_until and not escape:
            self._hold_dir = ""
            self.last_action_note = "回正:暂停转向"
        elif committed:
            verified = self._verified_dir == steer_key and now <= self._verified_until
            # 必须由 `max_hold_ms` 收口：之前这里硬编码 0.105/0.15，导致进化器一直在调一个
            # 永远不生效的参数（`min(tap, max_hold)` 里 tap 最大只有 84ms，105ms 从不触发）。
            base_hold = 0.105 + 0.045 * abs(err) if verified else 0.105
            hold = min(max_hold_s, base_hold)
            hold = max(0.070, hold * steer_scale)
            if self._hold_dir != steer_key or self._hold_until - now < hold * 0.55:
                self._hold_until = now + hold
            if self._act_dir != steer_key:
                self._act_dir, self._act_started = steer_key, now
                self._act_err0, self._act_off0 = err, float(p.map_off_track_px)
                self._act_lat0 = abs(float(p.surface_lat)) if p.surface_ok else 0.0
                self.action_stats["issued"] += 1
            self._hold_dir = steer_key
            keys.add(steer_key)
            self.key_deadlines[steer_key] = self._hold_until
        elif min(abs(err), abs(pd_cmd)) <= effective_deadzone:
            self._hold_dir = ""
        else:
            # 占空比随实际转向需求平滑爬升（35% -> 52% -> 67% -> 80%），
            # 避免默认 steer_gain=0.74 时 35°~70° 弯永远卡在 45% 占空比导致转向不足；
            # 非路线锁定（纯视觉避墙）保留 >=48ms 喘息间隔防止死打。
            # A distant wall may fill the camera on a tunnel bend. When the
            # route and forward ray are clear, size the tap by steering demand.
            pulse_wall_risk = p.front_wall_risk
            if (path_verified and on_clean_route and not cautious and not avoid_hazard
                    and not p.map_route_gated and not p.map_teleported
                    and not near_shoulder and abs(outside) < 0.60 and p.ray_front_clear >= 0.22):
                pulse_wall_risk = 0.0
            if trim_straight:
                if abs(err) <= 0.16 and abs(p.map_steer_deg) < 10.0:
                    tap_s, rest_s = 0.022, 0.115
                else:
                    tap_s, rest_s = 0.028, 0.095
            elif cmd < 0.22 and pulse_wall_risk < 0.55 and p.road_water_ratio < 0.25:
                tap_s, rest_s = min(0.038, max_hold_s), 0.068
            elif cmd < 0.36 and pulse_wall_risk < 0.62 and p.road_water_ratio < 0.30:
                tap_s, rest_s = min(0.050, max_hold_s), 0.046
            elif cmd < 0.52 and pulse_wall_risk < 0.72:
                tap_s, rest_s = min(0.068, max_hold_s), 0.034
            else:
                tap_s = min(0.088, max_hold_s)
                rest_s = 0.022 if p.map_route_valid else 0.048
            if (self.dynamics is not None and p.map_route_valid and not escape
                    and not p.map_teleported and not p.map_route_gated):
                phys = self.dynamics.pulse_for_angle(
                    speed_norm,
                    abs(p.map_steer_deg),
                    max_hold_s=max_hold_s,
                    gentle=trim_straight,
                )
                if phys is not None:
                    turn_n = sum(len(v) for v in self.dynamics.turn_bins.values())
                    w_dyn = min(0.50, 0.25 + 0.020 * turn_n)
                    new_tap = (1.0 - w_dyn) * tap_s + w_dyn * phys[0]
                    new_rest = (1.0 - w_dyn) * rest_s + w_dyn * phys[1]
                    self.dynamics.predicted_ticks += 1
                    self.dynamics.applied_ticks += 1
                    if abs(new_tap - tap_s) >= 0.002 or abs(new_rest - rest_s) >= 0.004:
                        self.dynamics.changed_cmd_ticks += 1
                    tap_s, rest_s = new_tap, new_rest
            if suspect:
                tap_s, rest_s = tap_s * 0.65, rest_s + 0.040
            tap_floor = 0.020 if trim_straight else 0.028
            tap_s = max(tap_floor, tap_s * steer_scale)
            if trim_straight and self._hold_dir and self._hold_dir != steer_key:
                self._hold_dir = ""
            if self._hold_dir != steer_key and (self._hold_dir or now >= self._release_until_t):
                self._hold_dir = steer_key
                self._hold_until = now + tap_s
                self._release_until_t = self._hold_until + rest_s
                self._act_dir, self._act_started = steer_key, now
                self._act_err0, self._act_off0 = err, float(p.map_off_track_px)
                self._act_lat0 = abs(float(p.surface_lat)) if p.surface_ok else 0.0
                self.action_stats["issued"] += 1
            if self._hold_dir == steer_key:
                keys.add(steer_key)
                self.key_deadlines[steer_key] = self._hold_until

        # 3. Skid / Drift (`V`): strictly reserved for genuine high-speed sweepers (skipped when IME risky!)
        if allow_letter_keys and not passage and not p.map_route_valid and not cautious and "DOWN" not in keys and ("LEFT" in keys or "RIGHT" in keys) and p.front_wall_risk < 0.45 and p.road_water_ratio < 0.20:
            if p.map_valid:
                if p.map_speed_px >= 8.0 and 44.0 <= abs(p.map_steer_deg) <= 64.0 and p.map_off_track_px <= 4.5:
                    keys.add("V")
            elif corner_deg >= 44.0:
                keys.add("V")
            if "V" in keys:
                self.key_deadlines["V"] = self._hold_until

        if route_drift and drift_direction in keys:
            keys.add("V")
            self.key_deadlines["V"] = self._hold_until

        # 4. Nitro (`N`) on clean straights & gentle sweeps (skipped when Chinese IME risky!)
        # 之前要求 `not ({"LEFT", "RIGHT"} & keys)`，导致直道微调方向时 95% 的帧都在浪费氮气。
        # 现在允许在直道/缓弯的轻度微调期间继续喷气，但遇到弯道前瞻限速、偏航、压边或急弯时立刻停氮气。
        straight_ok = (
            not cautious
            and not ({"LEFT", "RIGHT", "V"} & keys)
            and (not p.map_route_valid or (
                abs(p.map_yaw_err_deg) <= 5.5 and abs(p.map_predicted_edge_ratio) < 0.45
                and abs(p.map_route_offset_px) <= 0.45 * p.map_route_halfwidth_px
                and abs(p.map_steer_deg) <= 10.0
                and abs(p.map_bend_deg) < 12.0 and abs(p.map_curve_deg) < 18.0
            ))
            and self.road_state not in ("uncertain", "lost-view")
            and "UP" in keys
            and abs(err) <= max(0.14, deadzone * 1.6)
            and corner_deg < 24.0
            and now >= self._preview_until
            and self.last_safe_speed >= 8.4
            and nitro_haz < 0.40
            and p.map_off_track_px <= 1.2
        )
        nitro_speed_headroom = (
            self.last_safe_speed >= 7.0
            or (p.map_valid and speed_norm <= self.last_safe_speed - 0.8)
        )
        corner_mouth_fast = (
            (p.map_bend_hot and p.map_corner_px <= 8.0 and abs(p.map_bend_deg) >= 18.0)
            or (p.map_valid and speed_norm >= 5.5 and abs(p.map_bend_deg) >= 16.0)
        )
        nitro_ok = (
            straight_ok
            or (
                p.map_route_valid
                and not cautious
                and not committed
                and not avoid_hazard
                and not corner_mouth_fast
                and "UP" in keys
                and "DOWN" not in keys
                and "V" not in keys
                and self.road_state not in ("uncertain", "lost-view")
                and abs(p.map_yaw_err_deg) <= 6.0
                and abs(p.map_predicted_edge_ratio) < 0.48
                and p.map_route_halfwidth_px > 0
                and abs(p.map_route_offset_px) <= 0.55 * p.map_route_halfwidth_px
                and abs(p.map_steer_deg) <= 13.5
                and abs(p.map_bend_deg) < 22.0
                and abs(p.map_curve_deg) < 25.0
                and abs(err) <= 0.22
                and corner_deg < 24.0
                and nitro_speed_headroom
                and nitro_haz < 0.35
                and p.map_off_track_px <= 0.35
            )
        )
        # Reserve a useful burst plus distance to shed the extra speed before the next hazard.
        boosted_speed = max(0.0, speed_norm) + 2.0
        corner_speed = self.track_profile.cruise_speed * self.track_profile.corner_speed_fraction
        brake_distance = max(0.0, boosted_speed ** 2 - corner_speed ** 2) / 2.8
        required = boosted_speed * self.track_profile.boost_lookahead_s + brake_distance
        post_backout_calm = (self._backout_started <= 0.0) or (now >= self._backout_started + self._backout_dur + 1.8)
        heading_confirmed_for_boost = (
            not p.map_valid
            or (speed_norm >= 2.2 and not (p.map_heading_src == "tangent" and speed_norm < 3.5))
        )
        boost_window = (
            not (avoid_hazard or p.map_route_gated or p.map_wrong_way or p.map_teleported or evidence_suppress_boost)
            and post_backout_calm
            and heading_confirmed_for_boost
            and (p.boost_clear_px is None or p.boost_clear_px >= required)
        )
        if allow_letter_keys and boost_window and nitro_ok and p.nitro_ratio >= 0.02:
            keys.add("N")

        # 5. Periodically fire collected powerups safely on straights (disabled in solo 1-kart mode or when IME risky)
        if allow_letter_keys and allow_item_fire and tick_idx % 45 == 0 and straight_ok and boost_window:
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


def _solo_result_visible(frame: np.ndarray, icon_dir: Path) -> bool | None:
    """Check the native solo results controls independently of the minimap finish trigger."""
    h, w = frame.shape[:2]
    if h < 100 or w < 100:
        return False
    strip = cv2.resize(frame[int(0.77*h):int(0.94*h)], (round(w*360/h), 61))
    matches = []
    for name, left, right in (("back", 0.10, 0.47), ("restart", 0.53, 0.90)):
        asset = icon_dir / f"{name}.png"
        if not asset.is_file():
            return None
        template = cv2.imdecode(np.fromfile(asset, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if template is None or template.ndim != 3 or template.shape[2] != 4:
            return None
        roi = strip[:, int(left * strip.shape[1]):int(right * strip.shape[1])]
        good_sizes = set()
        for size in range(28, min(50, roi.shape[1] + 1), 2):
            icon = cv2.resize(template, (size, size), interpolation=cv2.INTER_AREA)
            mask = (icon[:, :, 3] > 210).astype(np.uint8)
            diff = cv2.matchTemplate(roi, icon[:, :, :3], cv2.TM_SQDIFF_NORMED, mask=mask)
            if np.any(diff < 0.055):
                good_sizes.add(size)
        matches.append(good_sizes)
    return bool(matches[0] & matches[1])


def run_stk_evolution(
    *,
    track: str = "sandtrack",
    laps: int = 1,
    rounds: int = 3,
    round_max_s: float = 90.0,
    launch_fresh: bool = False,
    stk_exe: str | Path = DEFAULT_STK_EXE,
    knowledge_root: str | Path = "logs/real_videos",
    hz: float = 30.0,
    input_mode: str = "auto",
    probe_input: bool = True,
    enable_local_model: bool = True,
    enable_live_vlm: bool = False,
    enable_visual_learning: bool = False,
    freeze_shared: bool = False,
    use_dynamics: bool = True,
    feasibility_mode: str = "shadow",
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
    mem = BoundedMemory(track_dir / "MEMORY.md")
    exp_store = GameExperienceStore(track_dir / "experience")
    evolver = StrategyEvolver(
        track_dir.parent,
        strategist_llm=None,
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
        cur_params = clamp_stk_params(champ.params)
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
    track_profile = STKTrackProfile.load(track_dir)
    object_effects = ObjectEffectLearner(game_files.directory / "object_effects.json")
    track_route = None
    if not kb.dry_run and Path(track).name == track:
        track_route = STKTrackRoute.load(
            track_dir_on_disk,
            use_reference_line=launch_fresh and track_profile.reference_line_enabled,
            use_tactical_line=track_profile.tactical_line_enabled,
            bonus_boxes_available=not launch_fresh,
            effect_learner=object_effects,
        )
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
    learned_sector_count = len(pain_learner.lessons)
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
        ctrl = STKCerebellumController(cur_params, track_profile=track_profile)
        corners = CornerSpeeds(game_files.directory / "corner_speeds.json")
        ctrl.corner_speeds = corners
        dynamics = ActuatorDynamicsModel(
            game_files.directory / "actuator_dynamics.json",
            settle_s=0.095,
            min_pulse_hold_s=0.024,
            turn_rate_bounds=(28.0, 130.0),
        )
        dynamics.reset_episode()
        ctrl.dynamics = dynamics if use_dynamics else None
        outcome_tracker = ActionOutcomeTracker()
        conflict_monitor = EvidenceConflictMonitor()
        stall_since: float | None = None
        shadow = CornerFeasibilityShadow(cruise_speed=float(track_profile.cruise_speed))
        departure_rec = DepartureTimelineRecorder()
        warning_auditor = CornerWarningAuditor(outcome_tracker=outcome_tracker)
        early_coast_gate = EarlyCoastGate()
        item_audit = ItemEncounterAudit(debug_dir, r_idx)
        object_effects.reset_episode()
        ordinary_motion = MatchedOutcomeBaseline(("speed", "yaw_abs"), 0.60)
        if r_idx > 1 and track_route is not None and track_profile.tactical_line_enabled:
            track_route.refresh_tactical_line(effect_learner=object_effects)
        next_result_check = 0.0
        first_result_at = None
        crossing_at = None
        pain_learner.begin_round()
        trials = SectorTrials(track_dir, endpoint=planner if enable_visual_learning else None, log=log_fn)
        pending_samples = deque()
        previous_keys = set()
        log_fn(f'[路段验证] 载入 {len(trials.rules)} 个路段记录，赛后识图上限 {3 if enable_visual_learning else 0} 次')
        road_policy.begin_round()
        shared_policy.load()
        shared_policy.begin_round()
        local_pilot.reset_round()
        local_pilot.start()
        live_vlm.reset_round()
        live_vlm.start()

        rescues = 0
        off_track_events = 0
        off_track_mon = OffTrackMonitor()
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
        outside_route_ticks = 0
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
        counter_steers = 0
        last_onroad_steer_dir = 0
        last_onroad_steer_t = -1e9
        heading_sq_sum = 0.0
        heading_sq_n = 0
        incident_sectors: list[int] = []
        last_speed_ref = 0.0
        capture_ms_sum = 0.0
        vision_ms_sum = 0.0
        motion_sum = 0.0
        max_motion_seen = 0.0
        err_sum = 0.0
        ticks = 0
        focus_pauses = 0
        aborted = False
        stalled_no_motion = False
        finish_screen_verified = None
        finish_time_s: float | None = None
        finished_early = False
        focus_paused = False
        t_start = time.monotonic()
        straight_until = t_start + (0.65 if not kb.dry_run else 0.0)
        rescue_cooldown_until = t_start + (4.5 if not kb.dry_run else 0.0)
        last_hb = t_start
        now_m = last_tick_m = t_start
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
        lap_mid_seen = False
        lap_late_ticks = 0
        progress_lap_pct: float | None = None
        last_forward_at = t_start
        last_steer_sent_at = t_start
        last_steer_deadline = t_start
        interval = 1.0 / max(5.0, float(hz))
        events: list[str] = []
        filmstrip_frames: list[np.ndarray] = []
        trace_rows: list[dict[str, Any]] = []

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
                        focus_pauses += 1
                        previous_keys.clear()
                        trials.interrupt()
                        dynamics.interrupt()
                        outcome_tracker.interrupt()
                        item_audit.interrupt()
                        object_effects.interrupt()
                        pending_samples.clear()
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

                last_held_s = 0.0
                if last_steer_dir != 0:
                    last_held_s = max(0.0, min(now_m, last_steer_deadline) - max(last_tick_m, last_steer_sent_at))
                    pred_omega = (
                        float(np.clip(dynamics.turn_rate_dps(last_speed_ref, default=56.0), 30.0, 120.0))
                        if (use_dynamics and dynamics.ready_turn(last_speed_ref))
                        else None
                    )
                    analyzer.minimap.predict_yaw(
                        -last_steer_dir if last_backing else last_steer_dir,
                        last_held_s,
                        drifting=last_drifting,
                        omega_deg_s=pred_omega,
                    )
                pred_hdg_deg = analyzer.minimap.heading_deg()
                last_tick_m = now_m

                perc = analyzer.analyze(frame, now_mono=now_m, lookahead_px=float(cur_params.get("lookahead_px", 24.0)), backing=last_backing)
                obs_hdg_deg = analyzer.minimap.heading_deg()
                scale_norm_dyn = max(0.5, float(perc.map_scale_ratio))
                speed_ref_dyn = perc.map_speed_px / scale_norm_dyn
                clean_dyn_valid = (
                    perc.map_route_valid
                    and perc.map_valid
                    and perc.map_heading_src == "body"
                    and not (perc.map_teleported or perc.map_route_gated or perc.map_wrong_way or last_backing or last_drifting)
                    and (perc.map_off_track_px / scale_norm_dyn) <= 0.35
                )
                steer_rel_at = (
                    last_steer_deadline
                    if (last_steer_dir != 0 and math.isfinite(last_steer_deadline) and last_steer_deadline <= now_m)
                    else None
                )
                dynamics.observe_step(
                    now=now_m,
                    speed=speed_ref_dyn,
                    heading_deg=obs_hdg_deg,
                    steer_dir=last_steer_dir,
                    throttle_on=("UP" in previous_keys),
                    brake_on=("DOWN" in previous_keys and not last_backing),
                    valid=clean_dyn_valid,
                    steer_held_s=last_held_s,
                    steer_released_at=steer_rel_at,
                )
                if clean_dyn_valid:
                    outcome_tracker.observe(now_m, {"steer_heading": obs_hdg_deg, "decel_speed": speed_ref_dyn})
                elif perc.map_teleported:
                    outcome_tracker.interrupt()
                    object_effects.interrupt()

                throttle_held_prev = "UP" in previous_keys and not last_backing
                if throttle_held_prev and perc.map_valid and speed_ref_dyn < 1.0 and (now_m - t_start) >= 3.5:
                    if stall_since is None:
                        stall_since = now_m
                else:
                    stall_since = None
                stall_s = (now_m - stall_since) if stall_since is not None else 0.0
                belief_health = evaluate_stk_belief_health(
                    perc,
                    now=now_m - t_start,
                    monitor=conflict_monitor,
                    throttle_on=throttle_held_prev,
                    backing=last_backing,
                    mismatch_streak=outcome_tracker.mismatch_streak,
                    stall_s=stall_s,
                )

                # Universal causal object-effect learning: contact -> delayed state delta -> positive/negative summary
                if (perc.map_valid and perc.map_route_valid and not (perc.map_teleported or
                        perc.map_route_gated or perc.map_wrong_way or last_backing)):
                    fx_state = {
                        "speed": speed_ref_dyn,
                        "nitro": float(perc.nitro_ratio),
                        "yaw_abs": abs(float(perc.map_yaw_err_deg)),
                        "rescued": float(rescues),
                    }
                    action_context = ("UP" in previous_keys, "DOWN" in previous_keys,
                                      "N" in previous_keys, last_drifting,
                                      abs(perc.map_bend_deg) >= 35.0,
                                      perc.map_off_track_px / scale_norm_dyn > 0.45)
                    speed_band = int(speed_ref_dyn // 2)
                    for fx_ev in object_effects.update(now_m, fx_state, action_context=action_context):
                        if abs(float(fx_ev["reward"])) >= 0.30:
                            log_fn(
                                f"  [效果归纳] {fx_ev['key']} -> {fx_ev['classification']} "
                                f"(效价={fx_ev['valence']:+.2f}, 变化={fx_ev['deltas']})"
                            )
                    if (track_route is not None and track_route.scene_items and track_route.total_length_m > 1.0
                            and perc.map_route_valid and not last_backing):
                        tot_m = track_route.total_length_m
                        kart_s = (float(perc.map_lap_pct) / 100.0) * tot_m
                        kart_lat = float(perc.map_route_offset_px) / max(0.5, float(perc.map_route_halfwidth_px))
                        for event in item_audit.observe(now_m - t_start, frame, track_route, kart_s, kart_lat,
                                                        speed_ref_dyn, fx_state["yaw_abs"],
                                                        not any(action_context[1:]) and perc.front_wall_risk < 0.65):
                            if event["status"] == "pickup_evidence":
                                object_effects.record_pickup("entity:" + event["tag"], event["energy_gain"], f"track:{track}")
                        clear_of_items = True
                        for it_idx, s_it, lat_it, tag_it in track_route.scene_items:
                            ds_it = (s_it - kart_s + 0.5 * tot_m) % tot_m - 0.5 * tot_m
                            w_it = max(1.5, float(track_route.widths[it_idx]))
                            lat_dist_m = abs(kart_lat - lat_it) * w_it
                            if abs(ds_it) <= 8.0 and lat_dist_m <= 2.5:
                                clear_of_items = False
                            # True physical hitbox contact only (<=1.8m along-track, <=0.95m lateral),
                            # so safely dodging a banana 1.5-2.0m away is never mislogged as a neutral contact.
                            if tag_it in ('banana', 'small-nitro', 'big-nitro'):
                                continue
                            if abs(ds_it) <= 1.8 and lat_dist_m <= 0.95 and speed_ref_dyn >= 1.5:
                                ambiguous = any(
                                    other_tag != tag_it
                                    and abs(((s_ot - s_it + 0.5 * tot_m) % tot_m) - 0.5 * tot_m) <= 4.0
                                    and abs(lat_ot - lat_it) * w_it <= 2.4
                                    for _, s_ot, lat_ot, other_tag in track_route.scene_items
                                )
                                if ambiguous:
                                    continue
                                object_effects.observe_contact(
                                    now=now_m,
                                    key=f"entity:{tag_it}",
                                    meta={"action_context": action_context, "comparison_fields": ordinary_motion.fields,
                                          "expected_delta": ordinary_motion.expected(action_context, speed_band),
                                          "variation": ordinary_motion.variation(action_context, speed_band)},
                                    state_before=fx_state,
                                    wait_s=0.60,
                                    intent={
                                        "accelerating": ("UP" in previous_keys),
                                        "braking": ("DOWN" in previous_keys and not last_backing),
                                        "boosting": ("N" in previous_keys),
                                        "spending_resource": ("N" in previous_keys),
                                        "off_road": ((perc.map_off_track_px / scale_norm_dyn) > 0.45),
                                        "sharp_corner": (abs(perc.map_bend_deg) >= 35.0),
                                    },
                                    context=f"track:{track}",
                                )
                                break
                        ordinary_motion.observe(now_m, fx_state, action_context,
                                                clear=clear_of_items, stratum=speed_band)
                    else:
                        ordinary_motion.window = None
                else:
                    ordinary_motion.window = None
                    item_audit.interrupt()
                    object_effects.interrupt()
                if clean_dyn_valid and speed_ref_dyn >= 1.5:
                    heading_sq_sum += float(perc.map_yaw_err_deg) ** 2
                    heading_sq_n += 1
                last_speed_ref = speed_ref_dyn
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
                    clean_lap_sample = not perc.map_teleported and not perc.map_route_gated
                    if clean_lap_sample and 30.0 <= perc.map_lap_pct <= 65.0:
                        lap_mid_seen = True
                    if clean_lap_sample and lap_mid_seen and 72.0 <= perc.map_lap_pct <= 96.0:
                        lap_late_ticks += 1
                    if (lap_mid_seen and lap_late_ticks >= 2
                            and last_lap_pct is not None and last_lap_pct >= 86.0 and perc.map_lap_pct <= 12.0
                            and perc.map_step_progress > 0.0
                            and (perc.map_off_track_px / max(0.5, float(perc.map_scale_ratio))) <= 1.5
                            and clean_lap_sample):
                        lap_crossings += 1
                        lap_mid_seen = False
                        lap_late_ticks = 0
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

                if lap_crossings >= laps and crossing_at is None and now_m - t_start > 15:
                    crossing_at = now_m

                # Result controls survive HUD loss and do not depend on counting a minimap wrap.
                if now_m - t_start > 8 and now_m >= next_result_check and not kb.dry_run:
                    visible = _solo_result_visible(frame, Path(stk_exe).parent / "data/gui/icons")
                    next_result_check = now_m + (0.18 if visible else 0.75)
                    if visible:
                        kb.release_all()
                        last_steer_dir = 0
                        if first_result_at is not None:
                            finish_screen_verified = finished_early = True
                            finish_time_s = round((crossing_at or first_result_at) - t_start, 3)
                            cv2.imwrite(str(debug_dir / f"round_{r_idx}_finish.png"), frame)
                            log_fn(f"  [完赛] 结算界面连续确认，计时 {finish_time_s:.2f}s")
                            break
                        first_result_at = now_m
                    else:
                        first_result_at = None
                if first_result_at is not None:
                    time.sleep(0.04)
                    continue
                if crossing_at is not None:
                    kb.release_all()
                    last_steer_dir = 0
                    if now_m - crossing_at >= 5.0:
                        cv2.imwrite(str(debug_dir / f"round_{r_idx}_unverified.png"), frame)
                        break
                    time.sleep(0.04)
                    continue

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
                scale_norm = max(0.5, float(perc.map_scale_ratio))
                speed_ref = perc.map_speed_px / scale_norm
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
                    "speed_px_s": speed_ref,
                    "lap_pct": perc.map_lap_pct,
                    "sector_lesson": sec_les.lesson_text if sec_les is not None else "",
                }

                # Feed OpenCV road & direction asynchronously to Local 0.8B Model (~7Hz, zero blocking!)
                if now_m >= straight_until and not perc.road_view_invalid:
                    if not perc.map_route_valid:
                        local_pilot.submit_observation(obs_dict, now_mono=now_m)
                    if live_vlm.enabled:
                        urgent_vlm = (perc.front_wall_risk >= 0.52) or (perc.map_valid and speed_ref < 2.2 and (now_m - t_start) > 4.0)
                        live_vlm.submit_if_due(
                            frame,
                            now_mono=now_m,
                            urgent=urgent_vlm,
                            context={
                                "lap_pct": perc.map_lap_pct,
                                "speed_px_s": speed_ref,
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

                trials.observe(perc, now_m, frame, previous_keys=previous_keys)
                had_pain_tick = False

                # Detect sustained river/water entry from OpenCV water detector!
                if perc.map_valid and now_m >= rescue_cooldown_until and perc.road_water_ratio >= 0.35:
                    if water_trap_since is None:
                        water_trap_since = now_m
                    elif (now_m - water_trap_since) >= 1.4:
                        trials.incident(now_m, "water_trap")
                        incident_sectors.append(int(perc.map_lap_pct // 5.0))
                        pending_samples.clear()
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
                        trials.incident(now_m, "slow_offroad")
                        incident_sectors.append(int(perc.map_lap_pct // 5.0))
                        pending_samples.clear()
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

                # Honest fall-off / off-track excursion detection on minimap!
                new_off_event, reason_off = off_track_mon.observe(perc, now_m)
                if new_off_event:
                    off_track_events = off_track_mon.events
                    trials.incident(now_m, "off_track")
                    incident_sectors.append(int(perc.map_lap_pct // 5.0))
                    pending_samples.clear()
                    had_pain_tick = True
                    events.append(f"t={now_m - t_start:.1f}s {reason_off}")
                    log_fn(f"  [冲出赛道告警 #{off_track_events}] t={now_m - t_start:.1f}s {reason_off}")
                    dep_ev = departure_rec.record_departure(t_rel=now_m - t_start, kind="off_track", reason=reason_off)
                    log_fn(f"  [出界因果诊断] {dep_ev['root_cause']} | {dep_ev['earliest_better_decision']}")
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
                        dynamics.interrupt()
                        outcome_tracker.interrupt()
                        ctrl.reset_state()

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
                    elif wrong_way_since is not None and now_m - wrong_way_since >= 1.4:
                        rescue_reason = "小地图检测到持续逆行，主动回线未果，执行复位"
                    elif (perc.map_stuck_spin and now_m - last_forward_at >= 2.2
                          and (perc.map_speed_px < 1.6 or perc.map_off_track_px >= 2.5 or perc.map_wrong_way)):
                        rescue_reason = "小地图检测到原地打转/困死(4.2s 净位移 < 4.5px)，立即复位脱困"

                if rescue_reason:
                    corners.observe(perc, now_m, incident=True)
                    rescues += 1
                    item_audit.interrupt()
                    object_effects.interrupt()
                    ordinary_motion.window = None
                    trials.incident(now_m, "crash")
                    incident_sectors.append(int(perc.map_lap_pct // 5.0))
                    dep_ev = departure_rec.record_departure(t_rel=now_m - t_start, kind="crash", reason=rescue_reason)
                    log_fn(f"  [复位因果诊断] {dep_ev['root_cause']} | {dep_ev['earliest_better_decision']}")
                    dynamics.interrupt()
                    outcome_tracker.interrupt()
                    pending_samples.clear()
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
                    trials.interrupt()
                    previous_keys.clear()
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

                def evaluate_corner():
                    return shadow.evaluate(
                        loop=analyzer.minimap._projected_route,
                        pos_xy=analyzer.minimap._pos_ema,
                        heading_xy=analyzer.minimap._heading,
                        progress=analyzer.minimap._native_progress,
                        speed_norm=speed_ref_dyn,
                        scale_ratio=scale_norm_dyn,
                        dynamics=dynamics,
                        corner_px=perc.map_corner_px,
                        has_nitro=(perc.nitro_ratio >= 0.15),
                        road_view_invalid=perc.road_view_invalid,
                        cruise_speed=float(track_profile.cruise_speed),
                    )

                shadow_snap = evaluate_corner() if feasibility_mode == "early_coast" else None
                corners.observe(perc, now_m, incident=had_pain_tick or last_backing)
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
                        evidence_caution_scale=belief_health.caution_scale,
                        evidence_suppress_boost=belief_health.suppress_boost,
                    )

                original_keys = desired
                if now_m >= straight_until and ctrl.road_state == "on-road":
                    desired = trials.adjust(perc, desired, now_m)
                removed_keys = original_keys - desired

                if "LEFT" in desired or "RIGHT" in desired:
                    steer_ticks += 1
                if "N" in desired:
                    nitro_ticks += 1
                if "V" in desired:
                    drift_ticks += 1
                outside_route_ticks += int(perc.map_route_valid and (perc.map_off_track_px / scale_norm) > 0.5)
                rejoin_ticks += int(ctrl.road_state == "rejoin")
                backing = ctrl.road_state == "back-out" and "DOWN" in desired
                if backing and not last_backing:
                    backout_attempts += 1
                    backout_grace_until = time.monotonic() + 1.6
                    log_fn(f"  [主动倒车脱困 #{backout_attempts}] t={now_m - t_start:.1f}s")
                last_backing = backing
                brake_ticks += int("DOWN" in desired and not backing)
                hw_safe = max(0.5, float(perc.map_route_halfwidth_px))
                edge_ratio_now = abs(float(perc.map_route_offset_px)) / hw_safe
                requested_throttle = "UP" in desired
                early_coasted = False
                if feasibility_mode == "early_coast" and now_m >= straight_until:
                    desired, early_coasted = early_coast_gate.apply(
                        now=now_m - t_start,
                        lap_pct=perc.map_lap_pct,
                        speed_norm=speed_ref_dyn,
                        edge_ratio=edge_ratio_now,
                        desired=desired,
                        shadow=shadow_snap,
                        localization_trusted=(clean_dyn_valid and ctrl.road_state == "on-road"),
                        dynamics_ready=dynamics.ready_turn(speed_ref_dyn),
                    )
                previous_keys = set()
                trial_applied = False
                if _is_foreground(hwnd) and not kb.f9_pressed():
                    errors_before = kb.send_errors
                    sent_at = time.monotonic()
                    dispatched_keys = kb.set_keys(desired, deadlines=ctrl.key_deadlines)
                    applied = any(ctrl.key_deadlines.get(k, math.inf) > sent_at for k in removed_keys)
                    if kb.send_errors == errors_before:
                        previous_keys = dispatched_keys
                        last_steer_dir = int("RIGHT" in previous_keys) - int("LEFT" in previous_keys)
                        last_steer_sent_at = sent_at
                        steer_key = "RIGHT" if last_steer_dir > 0 else "LEFT"
                        last_steer_deadline = ctrl.key_deadlines.get(steer_key, math.inf)
                        if clean_dyn_valid and last_steer_dir != 0 and obs_hdg_deg is not None:
                            plan_hold = max(0.0, min(0.14, last_steer_deadline - sent_at))
                            if plan_hold >= 0.020:
                                exp_turn = float(last_steer_dir) * dynamics.predict_turn_deg(speed_ref_dyn, plan_hold)
                                outcome_tracker.expect(
                                    now=sent_at,
                                    kind="steer_heading",
                                    start_value=obs_hdg_deg,
                                    expected_delta=exp_turn,
                                    wait_s=plan_hold + 0.16,
                                    tolerance=max(4.5, 0.45 * abs(exp_turn)),
                                    wrap_deg=True,
                                    meta={"lap_pct": round(float(perc.map_lap_pct), 1), "hold_ms": round(plan_hold * 1000.0, 1)},
                                )
                        if applied and trials.current is not None:
                            trials.mark_applied(now_m)
                            trial_applied = True
                        # Delay positive labels until the following second has actually gone well.
                        if had_pain_tick:
                            road_policy.record_step(obs_dict, steer_cmd=ctrl.last_steer_cmd, step_progress=0.0, had_pain=True)
                        elif not (last_backing or perc.map_teleported or perc.road_view_invalid or perc.map_route_gated):
                            while pending_samples and now_m - pending_samples[0][0] >= 1.25:
                                _, obs, steer, progress, shared = pending_samples.popleft()
                                road_policy.record_step(obs, steer_cmd=steer, step_progress=progress)
                                if shared:
                                    shared_policy.record_step(obs, steer_cmd=steer, step_progress=progress)
                            if ticks % 2 == 0 and not removed_keys and perc.map_step_progress > 0.15:
                                shared = (perc.map_route_valid and perc.road_conf >= 0.32
                                          and perc.map_off_track_px / scale_norm <= 0.2 and "UP" in desired)
                                pending_samples.append((now_m, obs_dict, ctrl.last_steer_cmd, perc.map_step_progress, shared))
                        else:
                            pending_samples.clear()
                    else:
                        last_steer_dir = 0
                        dynamics.interrupt()
                        pending_samples.clear()
                else:
                    kb.release_all()
                    last_steer_dir = 0
                    last_backing = False

                last_drifting = "V" in previous_keys
                if last_steer_dir != 0 and ctrl.road_state == "on-road" and perc.map_route_valid:
                    if last_onroad_steer_dir == -last_steer_dir and (now_m - last_onroad_steer_t) <= 0.45:
                        counter_steers += 1
                    last_onroad_steer_dir = last_steer_dir
                    last_onroad_steer_t = now_m
                if feasibility_mode != "early_coast":
                    shadow_snap = evaluate_corner()
                if (shadow_snap is not None
                        and shadow_snap.recommended_action in ("coast_early", "brake_entry")
                        and requested_throttle):
                    shadow.divergence_ticks += 1
                warning_auditor.observe(
                    t_rel=now_m - t_start,
                    lap_pct=perc.map_lap_pct,
                    edge_ratio=edge_ratio_now,
                    map_bend_deg=perc.map_bend_deg,
                    map_bend_hot=perc.map_bend_hot,
                    actual_keys=previous_keys,
                    shadow=shadow_snap,
                    early_coast_active=early_coasted,
                    off_track_triggered=new_off_event,
                    valid=clean_dyn_valid,
                )
                departure_rec.observe(
                    t_rel=now_m - t_start,
                    lap_pct=perc.map_lap_pct,
                    speed=speed_ref_dyn,
                    off_px=perc.map_off_track_px / scale_norm_dyn,
                    edge_ratio=edge_ratio_now,
                    road_conf=perc.road_conf,
                    road_view_invalid=perc.road_view_invalid,
                    road_state=ctrl.road_state,
                    map_steer_deg=perc.map_steer_deg,
                    map_bend_deg=perc.map_bend_deg,
                    planned_keys=original_keys,
                    actual_keys=previous_keys,
                    pred_hdg_deg=pred_hdg_deg,
                    obs_hdg_deg=obs_hdg_deg,
                    mismatch_streak=outcome_tracker.mismatch_streak,
                    shadow=shadow_snap,
                    evidence_conflict=belief_health.primary_conflict,
                )

                # 逐帧台账：下次跑完可以直接看出"哪一步在往反方向推、有效值是多少"。
                if ticks % 5 == 0:
                    trace_rows.append({
                        "t": round(now_m - t_start, 2),
                        "keys": sorted(previous_keys),
                        "requested_keys": sorted(desired),
                        "trial_removed": sorted(removed_keys) if trial_applied else [],
                        "state": ctrl.road_state,
                        "conflict": belief_health.primary_conflict[:48],
                        "err": round(float(ctrl.last_steer_cmd), 3),
                        "map_deg": round(float(perc.map_steer_deg), 1),
                        "off_px": round(float(perc.map_off_track_px), 2),
                        "speed": round(float(perc.map_speed_px), 2),
                        "road_conf": round(float(perc.road_conf), 2),
                        "yaw": round(float(perc.map_yaw_err_deg), 1),
                        "hdg": perc.map_heading_src[:1],
                        "road_dir": round(float(perc.road_dir_deg), 0),
                        "slat": round(float(perc.surface_lat), 2),
                        "shdg": round(float(perc.surface_heading_deg), 0),
                        "son": bool(perc.surface_on_road),
                        "sconf": round(float(perc.surface_conf), 2),
                        "sedge": round(float(perc.surface_edge_px), 0),
                        "boot": bool(perc.surface_booted),
                        "vinv": bool(perc.road_view_invalid),
                        "gated": bool(perc.map_route_gated),
                        # 速度到底被谁按住了：墙风险 / 水风险 / 氮气条 / 当帧的目标速度。
                        # 不记这四个数，就只能看着 4.4 的均速猜。
                        "banana_near": perc.map_banana_near,
                        "pickup_aim": perc.pickup_aim,
                        "passage": perc.obstacle_passage,
                        "boost_clear_px": perc.boost_clear_px,
                        "avoid": round(perc.obstacle_escape, 2),
                        "wall": round(float(perc.front_wall_risk), 2),
                        "wrat": round(float(perc.road_water_ratio), 2),
                        "ntro": round(float(perc.nitro_ratio), 3),
                        # 前瞻计划：脚下这段往哪拐 / 最急处还有多远 / 前方比脚下急多少倍 /
                        # 由此算出的此刻速度上限。这几列是判断"有没有提前减速"的唯一依据。
                        "prv": round(float(getattr(ctrl, "last_preview_deg", 0.0)), 0),
                        "pred_edge": round(float(perc.map_predicted_edge_ratio), 2),
                        "prvpx": round(float(getattr(ctrl, "last_preview_px", 0.0)), 1),
                        "rat": round(float(getattr(ctrl, "_preview_ratio", 1.0)), 2),
                        "vlim": round(float(getattr(ctrl, "last_speed_limit", 99.0)), 1),
                        # 阻尼后的转向指令。`pd` 与 `err` 符号相反的那几帧就是"提前反打"，
                        # 是判断走之字有没有被治住的关键：以前这几帧根本不存在。
                        "pd": round(float(getattr(ctrl, "last_pd_cmd", 0.0)), 2),
                        "vsafe": round(float(getattr(ctrl, "last_safe_speed", 99.0)), 1),
                        "lap": round(float(perc.map_lap_pct), 1),
                        # 诊断字段永远不许把一局带崩：属性缺失时退化成 0，日志里一眼可见。
                        "tgt": round(float(getattr(ctrl, "last_target_speed", 0.0)), 1),
                        "hold_ms": round(1000.0 * max(0.0, ctrl.key_deadlines.get(
                            "RIGHT" if ctrl.last_steer_cmd > 0 else "LEFT", now_m) - now_m), 1),
                        "note": ctrl.last_action_note,
                        "stats": dict(ctrl.action_stats),
                    })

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
                    act_s = (
                        f" 有效={100.0 * ctrl.action_stats['verified'] / max(1, ctrl.action_stats['issued']):.0f}%"
                        f"/无效{ctrl.action_stats['suspect']}"
                        + (f"/翻转{ctrl.action_stats['flips']}" if ctrl.action_stats["flips"] else "")
                    )
                    road_s = f"路况={ctrl.road_state} m:{perc.road_offset_mid:+.2f}/d:{perc.road_dir_deg:+.0f}°"
                    gps_str = (
                        f"{road_s}{lm_s}{h2o_s}{wall_s}{mem_s}{act_s} | 圈={perc.map_lap_pct:.0f}% 进度={minimap_progress_px:.0f}px "
                        f"速={perc.map_speed_px:.1f} 离路={perc.map_off_track_px:.1f}px 弯={perc.map_bend_deg:+.0f}° "
                        f"{'路线' if perc.map_route_valid else '小地图'}={perc.map_steer_deg:+.0f}°"
                        if perc.map_valid
                        else f"{road_s}{lm_s}{h2o_s}{wall_s}{act_s}"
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
            if trace_rows:
                try:
                    with open(debug_dir / f"control_r{r_idx}.jsonl", "w", encoding="utf-8") as fh:
                        for row in trace_rows:
                            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                except Exception:  # noqa: BLE001
                    pass
            if departure_rec.departures:
                try:
                    departure_rec.save(debug_dir / f"departures_r{r_idx}.json")
                except Exception:  # noqa: BLE001
                    pass
            item_counts = item_audit.save()
            warning_auditor.finish(now_m - t_start)
            early_coast_gate.finish(now_m - t_start, last_speed_ref)
            if warning_auditor.events or warning_auditor.corner_transits:
                try:
                    warning_auditor.save(debug_dir / f"corner_warnings_r{r_idx}.json")
                except Exception:  # noqa: BLE001
                    pass

        elapsed = round(time.monotonic() - t_start, 2)
        if not finish_screen_verified and (crossing_at is not None or first_result_at is not None):
            log_fn("  [待确认] 完赛证据不完整，本轮跳过经验及参数更新")
            results.append({"round": r_idx, "decision": "unverified", "score": 0.0,
                            "metrics": {"finish_screen_verified": False, "crashes": rescues,
                                        "off_track": off_track_events, "lap_crossings": lap_crossings,
                                        "focus_pauses": focus_pauses, "aborted": aborted}})
            if aborted:
                break
            continue
        if not freeze_shared and not aborted and ticks >= 60:
            object_effects.save_verified()
            fx_sum = object_effects.summary()
            if fx_sum["beneficial"] or fx_sum["hazards"]:
                log_fn(
                    f"  [道具效果总结] 正向收益={fx_sum['beneficial']} | 负向惩罚={fx_sum['hazards']} | 中性={len(fx_sum['neutral'])}项"
                )
        if finish_screen_verified and not freeze_shared:
            corners.save_verified()
            dynamics.save_verified()
            dyn_s = dynamics.summary()
            if dyn_s["turn_samples"] > 0 or dyn_s["coast_samples"] > 0:
                log_fn(
                    f"  [车辆动力学学习] 样本(转={dyn_s['turn_samples']}, 收油={dyn_s['coast_samples']}, "
                    f"刹={dyn_s['brake_samples']}) | 估计转速={dyn_s['est_turn_dps']:.1f}°/s "
                    f"惯性={dyn_s['est_release_lag_s']:.3f}s 收油减速={dyn_s['est_coast_decel']:.2f} "
                    f"| 本轮生效={dyn_s['applied_ticks']}帧"
                )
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
        trial_report = trials.finish(now_m) if not aborted else {"reviews": 0, "events": []}
        pain_updates = trial_report["events"]
        learned_sector_count = len(set(pain_learner.lessons) | {int(k) for k, v in trials.rules.items() if v["status"] == "retained"})
        pol_info = road_policy.train_from_round()
        outside_route_pct = round(100.0 * outside_route_ticks / max(1, route_locked_ticks), 1)
        shared_info = {"trained": False, "rounds_trained": shared_policy.rounds_trained}
        if (not freeze_shared and finished_early and not rescues and not off_track_events
                and outside_route_pct <= 5.0 and route_locked_ticks >= 0.95 * ticks):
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
        avg_motion = round(motion_sum / max(1, ticks), 2)
        avg_err = round(err_sum / max(1, ticks), 3)
        steer_pct = round(100.0 * steer_ticks / max(1, ticks), 1)
        map_lock_pct = round(100.0 * map_locked_ticks / max(1, ticks), 1)
        nitro_pct = round(100.0 * nitro_ticks / max(1, ticks), 1)
        drift_pct = round(100.0 * drift_ticks / max(1, ticks), 1)
        heading_rms_deg = round(math.sqrt(heading_sq_sum / heading_sq_n), 2) if heading_sq_n > 0 else 0.0
        repeat_error_rate = (
            round((len(incident_sectors) - len(set(incident_sectors))) / len(incident_sectors), 3)
            if incident_sectors
            else 0.0
        )
        dyn_summary = dynamics.summary()
        finish_eval_s = finish_time_s if finish_time_s is not None else elapsed

        score = round(
            minimap_progress_px * 0.55
            + avg_motion * 1.6
            + (65.0 if finished_early else 0.0)
            + nitro_pct * 0.35
            - rescues * 20.0
            - off_track_events * 6.0
            - outside_route_pct * 1.1
            - avg_err * 20.0
            - (finish_eval_s * 0.60 if finished_early else 0.0),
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
                "off_track_teleports": off_track_mon.teleports,
                "minimap_progress_px": round(minimap_progress_px, 1),
                "map_lock_pct": map_lock_pct,
                "route_lock_pct": round(100.0 * route_locked_ticks / max(1, ticks), 1),
                "steer_pct": steer_pct,
                "wall_dodge_ticks": wall_dodge_ticks,
                "water_dodge_ticks": water_dodge_ticks,
                "outside_route_ticks": outside_route_ticks,
                "outside_route_pct": outside_route_pct,
                "rejoin_ticks": rejoin_ticks,
                "rejoin_attempts": rejoin_attempts,
                "rejoin_successes": rejoin_successes,
                "steer_actions": int(ctrl.action_stats["issued"]),
                "steer_verified": int(ctrl.action_stats["verified"]),
                "steer_eff_pct": round(100.0 * ctrl.action_stats["verified"] / max(1, ctrl.action_stats["issued"]), 1),
                "steer_suspects": int(ctrl.action_stats["suspect"]),
                "steer_conflicts": int(ctrl.action_stats["conflict"]),
                "sign_flips": int(ctrl.action_stats["flips"]),
                "backout_attempts": backout_attempts,
                "lap_crossings": lap_crossings,
                "brake_ticks": brake_ticks,
                "ime_block_ticks": ime_block_ticks,
                "capture_avg_ms": round(capture_ms_sum / max(1, ticks), 1),
                "vision_avg_ms": round(vision_ms_sum / max(1, ticks), 1),
                "local_model_calls": local_pilot.calls_made,
                "local_model_avg_ms": local_pilot.avg_latency_ms,
                "vlm_live_calls": live_vlm.calls_made,
                "learned_sectors_total": learned_sector_count,
                "learned_updates_round": len(pain_updates),
                "sector_trial_events": pain_updates,
                "sector_review_calls": trial_report["reviews"],
                "policy_samples_trained": int(pol_info.get("samples", 0)),
                "shared_policy_rounds_at_start": shared_policy_rounds_at_start,
                "shared_policy_samples_trained": int(shared_info.get("samples", 0)) if shared_info.get("trained") else 0,
                "shared_policy_bias_ticks": shared_policy_bias_ticks,
                "corner_transfer_ticks": corners.matches,
                "use_dynamics": bool(use_dynamics),
                "feasibility_mode": str(feasibility_mode),
                "counter_steers": counter_steers,
                "heading_rms_deg": heading_rms_deg,
                "repeat_error_rate": repeat_error_rate,
                "dynamics_samples": int(dyn_summary["turn_samples"] + dyn_summary["coast_samples"] + dyn_summary["brake_samples"]),
                "dynamics_predicted_ticks": int(dyn_summary["predicted_ticks"]),
                "dynamics_changed_cmd_ticks": int(dyn_summary["changed_cmd_ticks"]),
                "dynamics_active_ticks": int(dyn_summary["applied_ticks"]),
                "dynamics_summary": dyn_summary,
                "dynamics_calibration": dynamics.calibration_summary(),
                "action_outcome_summary": outcome_tracker.summary(),
                "evidence_conflicts_summary": conflict_monitor.summary(),
                "shadow_evaluated_ticks": int(shadow.evaluated_ticks),
                "shadow_warn_ticks": int(shadow.warn_ticks),
                "shadow_divergence_ticks": int(shadow.divergence_ticks),
                "corner_warning_audit": warning_auditor.summary(),
                "early_coast_summary": early_coast_gate.summary(),
                "early_coast_interventions": early_coast_gate.interventions,
                "object_effects_summary": object_effects.summary(),
                "item_encounters": item_counts,
                "departure_summary": departure_rec.summary(),
                "focus_pauses": focus_pauses,
                "aborted": aborted,
                "avg_motion": avg_motion,
                "max_motion": round(max_motion_seen, 2),
                "avg_center_err": avg_err,
                "nitro_used": nitro_ticks,
                "nitro_pct": nitro_pct,
                "drift_pct": drift_pct,
                "requested_laps": laps,
                "reference_line_used": track_route is not None and track_route.reference_offsets is not None,
                "finish_time_s": finish_time_s,
                "finish_screen_verified": finish_screen_verified,
                "finished_early": finished_early,
                "send_ok": kb.send_ok,
                "send_errors": kb.send_errors,
                "input_mode": kb.input_mode,
                "loop_hz": round(ticks / max(0.5, elapsed), 1),
            },
            events=events,
            strategy_version=r_idx,
            strategy_params=dict(cur_params),
            result_preview=(
                f"score={score:.2f} progress={minimap_progress_px:.0f}px rescues={rescues} "
                f"off_track={off_track_events} outside={outside_route_pct:.1f}% "
                f"0.8B={local_pilot.calls_made}({local_pilot.avg_latency_ms:.0f}ms) learned={len(pain_learner.lessons)}"
            ),
        )
        report, new_champ = evolver.summarize_and_record(task_name, tel, param_bounds=STK_PARAM_BOUNDS)
        time_tag = f" | 完赛={finish_time_s:.2f}s" if finish_time_s is not None else ""
        log_fn(
            f"  [Round {r_idx} 总结] 分数={score:.2f}{time_tag} | 进度={minimap_progress_px:.0f}px "
            f"| 冲出赛道={off_track_events}次(偏离路线={outside_route_pct:.1f}%) | 氮气={nitro_pct:.1f}% "
            f"| 本机0.8B={local_pilot.calls_made}次(均{local_pilot.avg_latency_ms:.0f}ms) | 避墙={wall_dodge_ticks}/避水={water_dodge_ticks}帧 "
            f"| 路段试验记录={len(pain_updates)}条 | 复位={rescues}次 | 决策={report.decision}"
        )
        log_fn(f"  [进化建议] {report.summary}")
        if report.candidate_params:
            merged = dict(cur_params)
            merged.update(report.candidate_params)
            cur_params = clamp_stk_params(merged)
        results.append({
            "round": r_idx,
            "score": score,
            "decision": report.decision,
            "strategy_params": dict(tel.strategy_params),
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

    zero_reset_finishes = [
        row for row in results
        if row["metrics"].get("finish_screen_verified") is True
        and row["metrics"].get("finish_time_s") is not None
        and not row["metrics"]["crashes"]
    ]
    clean_finishes = [
        row for row in zero_reset_finishes
        if not row["metrics"]["off_track"]
        and float(row["metrics"].get("outside_route_pct", 0.0)) <= 2.0
    ]
    fastest_clean = min(clean_finishes, key=lambda row: row["metrics"]["finish_time_s"], default=None)
    fastest_zero_reset = min(zero_reset_finishes, key=lambda row: row["metrics"]["finish_time_s"], default=None)
    return {
        "ok": not any(r.get("decision") == "aborted_no_motion" for r in results),
        "track": track,
        "track_dir": str(track_dir),
        "rounds_completed": len(results),
        "verified_finishes": sum(r["metrics"].get("finish_screen_verified") is True for r in results),
        "fastest_clean_round": fastest_clean["round"] if fastest_clean else None,
        "fastest_clean_time_s": fastest_clean["metrics"]["finish_time_s"] if fastest_clean else None,
        "fastest_zero_reset_round": fastest_zero_reset["round"] if fastest_zero_reset else None,
        "fastest_zero_reset_time_s": fastest_zero_reset["metrics"]["finish_time_s"] if fastest_zero_reset else None,
        "fastest_zero_reset_off_track": fastest_zero_reset["metrics"]["off_track"] if fastest_zero_reset else None,
        "fastest_zero_reset_outside_pct": (
            fastest_zero_reset["metrics"].get("outside_route_pct") if fastest_zero_reset else None
        ),
        "rounds_finished": sum(bool(r["metrics"].get("finished_early")) for r in results),
        "best_score": max((r["score"] for r in results), default=0.0),
        "champion_params": evolver.load_champion(task_name).params,
        "learned_sectors": learned_sector_count,
        "local_model_calls_last": local_pilot.calls_made,
        "results": results,
    }


def format_stk_fastest_line(res: dict[str, Any]) -> str | None:
    """Format an honest fastest-finish summary line that never hides off-track excursions."""
    if res.get("fastest_clean_round") is not None and res.get("fastest_clean_time_s") is not None:
        out_pct = res.get("fastest_zero_reset_outside_pct")
        pct_note = f"（偏离路线 {float(out_pct):.1f}%）" if out_pct is not None else ""
        return (
            f"[本组最快零复位、零冲出赛道完赛] 第 {res['fastest_clean_round']} 轮，"
            f"接管至过线 {float(res['fastest_clean_time_s']):.3f} 秒{pct_note}"
        )
    if res.get("fastest_zero_reset_round") is not None and res.get("fastest_zero_reset_time_s") is not None:
        off_n = int(res.get("fastest_zero_reset_off_track") or 0)
        out_pct = float(res.get("fastest_zero_reset_outside_pct") or 0.0)
        return (
            f"[本组最快零复位完赛] 第 {res['fastest_zero_reset_round']} 轮，"
            f"接管至过线 {float(res['fastest_zero_reset_time_s']):.3f} 秒"
            f"（冲出赛道 {off_n} 次，偏离路线 {out_pct:.1f}%）"
        )
    return None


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
    ap.add_argument("--vlm-learn", action=argparse.BooleanOptionalAction, default=True, help="赛后低频看图复盘，默认开启；--no-vlm-learn 只使用本地证据")
    ap.add_argument("--dynamics", action=argparse.BooleanOptionalAction, default=True, help="是否启用在线学习到的车辆动力学模型（默认开启；--no-dynamics 用于配对 A/B 基线对照）")
    ap.add_argument("--feasibility-mode", default="shadow", choices=["shadow", "early_coast"], help="弯前可行性规划模式（默认 shadow 仅记录预警；early_coast 仅允许提前松油）")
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
        use_dynamics=bool(args.dynamics),
        feasibility_mode=str(args.feasibility_mode),
    )
    print(
        f"\n[运行结束] 共跑 {res['rounds_completed']} 轮 | 过线={res['rounds_finished']} 轮，结算画面确认={res['verified_finishes']} 轮 | 最佳分={res['best_score']} "
        f"| 学会避坑路段={res['learned_sectors']}个 | 冠军参数={res['champion_params']}"
    )
    fastest_line = format_stk_fastest_line(res)
    if fastest_line:
        print(fastest_line)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
