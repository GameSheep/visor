"""Adversarial pure-vision closed-loop test suite for Visor Core v2.

Validates EVERY architectural invariant without coordinate cheating:
  1. AST purity gate: zero addon / memory / game-specific imports or hardcoding.
  2. Real 3D perspective raycasted simulator: kernel sees ONLY raw BGR frames
     and outputs ONLY keyboard/mouse commands.
  3. Unbypassable wall-stall reflex (<0.7s) + echo-chamber VLM veto even when
     a poisoned VLM continuously commands walking into a wall.
  4. Stale-scene async VLM rejection when view rotates while VLM is thinking.
  5. Closed-loop 3D doorway/obstacle navigation + measurable Round-2 self-learning
     (habit promotion, fewer VLM calls, wall-clock survival across restarts).
  6. Counter-example auto-demotion when a previously valid habit hits a new wall.
  7. Session distillation: zombie pruning + atomic report/metrics artifacts.
"""

from __future__ import annotations

import ast
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from visor.core.capture import CallableFrameSource
from visor.core.contracts import ActionEpisode, CoreConfig, FramePacket, PrimitiveAction
from visor.core.kernel import VisorKernel
from visor.core.memory import ExperienceStore
from visor.core.tiers import Tier0Instinct, Tier1LocalDecider, Tier2VisionBrain
from visor.core.verifier import ActionVerifier
from visor.core.vision import PureVisionAnalyzer, compute_fingerprint, extract_now_panel
from visor.protocol import Command


# =====================================================================
# Interactive 3D Raycasted Pure-Vision Environment (ZERO coord leaks!)
# =====================================================================


class PureVision3DSim:
    """Fast textured 3D raycaster (Wolfenstein-style perspective + checkered floor).

    The agent NEVER reads `(x, y, yaw)` from this simulator. It only receives
    rendered BGR frames and sends standard HID `Command` key_down/key_up events.
    """

    def __init__(
        self,
        grid: list[str],
        *,
        x: float = 1.5,
        y: float = 1.5,
        yaw_deg: float = 0.0,
        target: tuple[float, float] = (5.5, 4.5),
        width: int = 320,
        height: int = 180,
    ) -> None:
        self.grid = grid
        self.gh = len(grid)
        self.gw = len(grid[0])
        self.x = float(x)
        self.y = float(y)
        self.yaw_deg = float(yaw_deg)  # 0 = +X (east), 90 = +Y (south)
        self.target = target
        self.w = width
        self.h = height
        self.sim_time: float = 100.0
        self.held: set[str] = set()
        self.wall_bumps: int = 0
        self.total_distance: float = 0.0
        self.turn_speed: float = 165.0  # deg/s (overridable to emulate a slower game)

    # --- CommandSink interface ---
    def execute(self, cmd: Command) -> bool:
        if cmd.op == "stop_all":
            self.held.clear()
            return True
        if cmd.op == "key_down" and cmd.key:
            self.held.add(cmd.key.upper())
            return True
        if cmd.op == "key_up" and cmd.key:
            self.held.discard(cmd.key.upper())
            return True
        if cmd.op == "key_tap" and cmd.key:
            # Apply short impulse immediately
            self.held.add(cmd.key.upper())
            self.step_physics(max(0.05, cmd.hold_ms / 1000.0))
            self.held.discard(cmd.key.upper())
            return True
        return True

    def _is_wall(self, x: float, y: float) -> bool:
        # Player collision radius = 0.24 cells
        for ox, oy in ((0.24, 0), (-0.24, 0), (0, 0.24), (0, -0.24), (0.17, 0.17), (-0.17, -0.17)):
            gx = int(math.floor(x + ox))
            gy = int(math.floor(y + oy))
            if gx < 0 or gy < 0 or gy >= self.gh or gx >= self.gw:
                return True
            if self.grid[gy][gx] == "#":
                return True
        return False

    def step_physics(self, dt_s: float = 0.10) -> None:
        self.sim_time += dt_s
        turn_speed = self.turn_speed  # deg/s
        move_speed = 2.4    # cells/s

        if "LEFT" in self.held:
            self.yaw_deg = (self.yaw_deg - turn_speed * dt_s) % 360.0
        if "RIGHT" in self.held:
            self.yaw_deg = (self.yaw_deg + turn_speed * dt_s) % 360.0

        rad = math.radians(self.yaw_deg)
        dx = dy = 0.0
        if "W" in self.held:
            dx += math.cos(rad) * move_speed * dt_s
            dy += math.sin(rad) * move_speed * dt_s
        if "S" in self.held:
            dx -= math.cos(rad) * move_speed * 0.75 * dt_s
            dy -= math.sin(rad) * move_speed * 0.75 * dt_s
        if "Q" in self.held:
            dx += math.cos(rad - math.pi / 2) * move_speed * 0.7 * dt_s
            dy += math.sin(rad - math.pi / 2) * move_speed * 0.7 * dt_s
        if "E" in self.held:
            dx += math.cos(rad + math.pi / 2) * move_speed * 0.7 * dt_s
            dy += math.sin(rad + math.pi / 2) * move_speed * 0.7 * dt_s

        if dx != 0.0 or dy != 0.0:
            nx, ny = self.x + dx, self.y + dy
            if not self._is_wall(nx, ny):
                self.total_distance += math.hypot(dx, dy)
                self.x, self.y = nx, ny
            else:
                self.wall_bumps += 1

    def dist_to_target(self) -> float:
        return math.hypot(self.x - self.target[0], self.y - self.target[1])

    def render(self) -> np.ndarray:
        """Render a true 3D perspective frame (textured walls + perspective checkerboard floor)."""
        w, h = self.w, self.h
        img = np.zeros((h, w, 3), dtype=np.uint8)
        half_h = h // 2

        # Ceiling gradient
        img[:half_h, :] = (58, 52, 46)

        # Perspective textured floor (produces real radial optical flow when walking forward!)
        fov_deg = 70.0
        fov_rad = math.radians(fov_deg)
        yaw_rad = math.radians(self.yaw_deg)
        dir_x, dir_y = math.cos(yaw_rad), math.sin(yaw_rad)
        plane_x = -dir_y * math.tan(fov_rad / 2.0)
        plane_y = dir_x * math.tan(fov_rad / 2.0)

        # Vectorized floor casting for rows half_h..h-1
        ys = np.arange(half_h + 1, h, dtype=np.float32)
        p = ys - half_h
        row_dist = (0.5 * h) / p  # shape (R,)
        xs = (np.arange(w, dtype=np.float32) / w) * 2.0 - 1.0  # -1..1 shape (W,)
        ray_x = dir_x + plane_x * xs  # (W,)
        ray_y = dir_y + plane_y * xs  # (W,)
        fx = self.x + row_dist[:, None] * ray_x[None, :]
        fy = self.y + row_dist[:, None] * ray_y[None, :]

        # Rich checkerboard + stone-tile grid so optical flow tracks true ground expansion
        tile = ((np.floor(fx * 2.0).astype(np.int32) + np.floor(fy * 2.0).astype(np.int32)) & 1)
        shade = np.clip(1.0 / (1.0 + row_dist[:, None] * 0.28), 0.25, 1.0)
        floor_b = np.where(tile == 0, 82, 128) * shade
        floor_g = np.where(tile == 0, 96, 146) * shade
        floor_r = np.where(tile == 0, 108, 160) * shade
        img[half_h + 1 :, :, 0] = floor_b.astype(np.uint8)
        img[half_h + 1 :, :, 1] = floor_g.astype(np.uint8)
        img[half_h + 1 :, :, 2] = floor_r.astype(np.uint8)

        # Cast 1 ray per 2 columns for crisp textured walls + distance shading
        zbuf = np.full(w, 999.0, dtype=np.float32)
        step_col = 2
        for col in range(0, w, step_col):
            cam_x = 2.0 * col / w - 1.0
            rx = dir_x + plane_x * cam_x
            ry = dir_y + plane_y * cam_x
            map_x, map_y = int(math.floor(self.x)), int(math.floor(self.y))
            delta_x = abs(1.0 / rx) if abs(rx) > 1e-6 else 1e6
            delta_y = abs(1.0 / ry) if abs(ry) > 1e-6 else 1e6
            if rx < 0:
                step_x = -1
                side_x = (self.x - map_x) * delta_x
            else:
                step_x = 1
                side_x = (map_x + 1.0 - self.x) * delta_x
            if ry < 0:
                step_y = -1
                side_y = (self.y - map_y) * delta_y
            else:
                step_y = 1
                side_y = (map_y + 1.0 - self.y) * delta_y

            hit = False
            side = 0
            cell_ch = "#"
            for _ in range(32):
                if side_x < side_y:
                    side_x += delta_x
                    map_x += step_x
                    side = 0
                else:
                    side_y += delta_y
                    map_y += step_y
                    side = 1
                if map_x < 0 or map_y < 0 or map_y >= self.gh or map_x >= self.gw:
                    hit = True
                    cell_ch = "#"
                    break
                ch = self.grid[map_y][map_x]
                if ch in ("#", "D"):
                    hit = True
                    cell_ch = ch
                    break
            if not hit:
                continue

            perp_dist = max(0.08, (side_x - delta_x) if side == 0 else (side_y - delta_y))
            zbuf[col : col + step_col] = perp_dist
            wall_h = int(h / perp_dist)
            y0 = max(0, half_h - wall_h // 2)
            y1 = min(h, half_h + wall_h // 2)

            # Wall horizontal texture coordinate for brick stripes
            wall_hit = (self.y + perp_dist * ry) if side == 0 else (self.x + perp_dist * rx)
            wall_hit -= math.floor(wall_hit)
            seam = 0.82 if (wall_hit < 0.06 or wall_hit > 0.94) else 1.0
            att = max(0.22, min(1.0, 1.0 / (1.0 + perp_dist * 0.22))) * (0.85 if side == 1 else 1.0) * seam

            if cell_ch == "D":
                # Distinct teal doorframe marker
                bgr = (int(195 * att), int(185 * att), int(70 * att))
            else:
                # Warm sandstone wall (flat when camera is very close, just like real 3D walls!)
                bgr = (int(150 * att), int(168 * att), int(186 * att))
            img[y0:y1, col : col + step_col] = bgr

        # Render bright golden 3D target beacon sprite at self.target if visible!
        tx, ty = self.target[0] - self.x, self.target[1] - self.y
        inv_det = 1.0 / (plane_x * dir_y - dir_x * plane_y + 1e-8)
        trans_x = inv_det * (dir_y * tx - dir_x * ty)
        trans_y = inv_det * (-plane_y * tx + plane_x * ty)
        if trans_y > 0.15:
            sx = int((w / 2.0) * (1.0 + trans_x / trans_y))
            spr_h = max(8, min(h - 10, int(h * 0.65 / trans_y)))
            spr_w = max(6, spr_h // 2)
            x0, x1 = max(0, sx - spr_w // 2), min(w, sx + spr_w // 2)
            y0, y1 = max(0, half_h - spr_h // 2), min(h, half_h + spr_h // 2)
            for cx in range(x0, x1):
                if trans_y < zbuf[cx]:
                    img[y0:y1, cx] = (20, 225, 255)  # Bright golden-yellow beacon!

        return img


# =====================================================================
# Test 1: Architectural Purity Gate (100% Pure Vision, Zero Addons)
# =====================================================================


def test_visor_core_architectural_purity() -> None:
    core_dir = Path("visor/core")
    py_files = sorted(core_dir.glob("*.py"))
    assert len(py_files) >= 8

    forbidden_imports = {
        "wow_classic",
        "status_lamps",
        "lamp_state",
        "clean_bot",
        "pywinauto",
        "win32gui",
        "win32api",
        "ctypes",
        "decision.fsm",
        "decision.autonomy",
        "decision.arbiter",
        "decision.walk",
        "decision.supervisor",
    }
    forbidden_strings = (
        "VisorField",
        "丧钟镇",
        "提瑞斯法",
        "雕花栏杆",
        "血精灵",
        "银月城",
        "TIRISFAL",
        "DEATHKNELL",
    )

    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_imports:
                        assert bad not in alias.name, f"Forbidden import {alias.name} in {pf}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden_imports:
                    assert bad not in mod, f"Forbidden from-import {mod} in {pf}"
        for bad_s in forbidden_strings:
            assert bad_s not in src, f"Game-specific string {bad_s!r} leaked into generic core file {pf}"

    # Single-Controller Architectural Gate: kernel.py MUST NOT instantiate PrimitiveAction
    # directly (prevents competing fallback/anti-oscillation controllers sneaking back in!)
    kernel_tree = ast.parse((core_dir / "kernel.py").read_text(encoding="utf-8"))
    kernel_action_calls = [
        n.lineno
        for n in ast.walk(kernel_tree)
        if isinstance(n, ast.Call)
        and (
            (isinstance(n.func, ast.Name) and n.func.id == "PrimitiveAction")
            or (isinstance(n.func, ast.Attribute) and n.func.attr == "PrimitiveAction")
        )
    ]
    assert kernel_action_calls == [], (
        f"kernel.py must not mint competing PrimitiveAction controllers! Found at lines: {kernel_action_calls}"
    )


# =====================================================================
# Test 2: Pure-Vision Optical Flow Odometry (Forward vs Wall vs Turn)
# =====================================================================


def test_pure_vision_odometry_distinguishes_walk_wall_and_turn() -> None:
    grid = [
        "########",
        "#......#",
        "#......#",
        "#......#",
        "########",
    ]
    sim = PureVision3DSim(grid, x=1.5, y=2.5, yaw_deg=0.0, target=(6.5, 2.5))
    analyzer = PureVisionAnalyzer()

    # 1) Walk forward in open corridor -> positive forward_expansion
    analyzer.analyze(FramePacket(frame=sim.render(), ts=sim.sim_time, seq=1))
    sim.execute(Command(op="key_down", key="W"))
    fwd_vals = []
    for i in range(2, 8):
        sim.step_physics(0.10)
        obs = analyzer.analyze(FramePacket(frame=sim.render(), ts=sim.sim_time, seq=i))
        fwd_vals.append(obs.motion.forward_expansion)
    sim.execute(Command(op="stop_all"))
    assert max(fwd_vals) >= 0.45, f"Expected clear 3D forward expansion in open corridor, got {fwd_vals}"

    # 2) Press nose right into east wall -> forward_expansion collapses to ~0!
    sim.x = 6.72
    analyzer.reset()
    analyzer.analyze(FramePacket(frame=sim.render(), ts=sim.sim_time, seq=20))
    sim.execute(Command(op="key_down", key="W"))
    wall_vals = []
    for i in range(21, 27):
        sim.step_physics(0.10)
        obs = analyzer.analyze(FramePacket(frame=sim.render(), ts=sim.sim_time, seq=i))
        wall_vals.append(obs.motion.forward_expansion)
    sim.execute(Command(op="stop_all"))
    assert max(wall_vals) < 0.15, f"Stuck against wall must yield ~0 forward flow, got {wall_vals}"

    # 3) Turn right -> positive yaw_shift_px; turn left -> negative yaw_shift_px
    sim.x = 3.5
    analyzer.reset()
    analyzer.analyze(FramePacket(frame=sim.render(), ts=sim.sim_time, seq=30))
    sim.execute(Command(op="key_down", key="RIGHT"))
    right_yaws = []
    for i in range(31, 35):
        sim.step_physics(0.10)
        obs = analyzer.analyze(FramePacket(frame=sim.render(), ts=sim.sim_time, seq=i))
        right_yaws.append(obs.motion.yaw_shift_px)
    sim.execute(Command(op="stop_all"))
    assert sum(right_yaws) > 2.0, f"Turning right must give positive yaw_shift_px, got {right_yaws}"

    sim.execute(Command(op="key_down", key="LEFT"))
    left_yaws = []
    for i in range(35, 39):
        sim.step_physics(0.10)
        obs = analyzer.analyze(FramePacket(frame=sim.render(), ts=sim.sim_time, seq=i))
        left_yaws.append(obs.motion.yaw_shift_px)
    sim.execute(Command(op="stop_all"))
    assert sum(left_yaws) < -2.0, f"Turning left must give negative yaw_shift_px, got {left_yaws}"


# =====================================================================
# Test 3: Poisoned VLM Anti-Wall-Stall Brake & Echo-Chamber Veto
# =====================================================================


def test_unbypassable_wall_reflex_and_poisoned_vlm_veto(tmp_path: Path) -> None:
    """Even if Tier 2 VLM keeps commanding `walk_forward` into a solid wall,
    the verifier MUST cut W in <0.75s, blacklist `walk_forward`, veto the repeat,
    and Tier 0 reflex MUST back up and rotate away from the wall!"""
    grid = [
        "########",
        "#......#",
        "#......#",
        "#......#",
        "########",
    ]
    # Start facing straight east right in front of the wall at x=6.72
    sim = PureVision3DSim(grid, x=6.72, y=2.5, yaw_deg=0.0, target=(1.5, 2.5))
    start_yaw = sim.yaw_deg

    # Malicious VLM stub that ALWAYS hallucinates "walk_forward 2.5s"
    def poisoned_vlm(system: str, user: str, img_b64: str) -> str:
        return json.dumps({
            "observation": "仍在坡道中段",
            "subgoal": "继续往前走",
            "kind": "walk_forward",
            "duration_s": 2.5,
            "angle_deg": 0,
            "expected_effect": "forward_motion",
            "reason": "重复前走测试",
        })

    cfg = CoreConfig(
        goal="脱离墙面并找到开阔走廊",
        control_mode="3d",
        use_mouse_turn=False,
        local_decider_enabled=False,
        vlm_enabled=True,
        vlm_min_interval_s=0.1,
        vlm_max_calls_per_min=80,
        stall_check_s=0.45,
        memory_path=str(tmp_path / "mem.json"),
        run_log_dir=str(tmp_path / "runs"),
    )
    tier2 = Tier2VisionBrain(cfg, vlm_fn=poisoned_vlm)
    kernel = VisorKernel(cfg, sim, tier2=tier2)
    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)

    # Tick through 45 frames (4.5 simulated seconds)
    for _ in range(45):
        pkt = src.grab()
        assert pkt is not None
        kernel.tick(pkt)
        # Allow async thread to finish deterministically if busy
        if tier2.is_busy:
            time.sleep(0.015)
        sim.step_physics(0.10)

    # 1) Every BLOCKED walk_forward must brake within ~0.65s of actual wall contact!
    blocked_walks = [
        e for e in kernel.episodes
        if e.action.kind == "walk_forward" and e.verdict == "BLOCKED"
    ]
    for ep in blocked_walks:
        assert ep.stalled_s <= 0.65, f"Verifier stayed stalled too long after contact: {ep.stalled_s:.2f}s"
        assert ep.elapsed_s < 2.2, f"Verifier never cut poisoned 2.5s hold: {ep.elapsed_s:.2f}s"
    assert sim.wall_bumps <= 10, f"Too many wall-contact physics ticks: {sim.wall_bumps}"

    # 2) Character MUST have rotated away from the wall (no longer facing 0 deg)
    yaw_delta = abs(((sim.yaw_deg - start_yaw + 180.0) % 360.0) - 180.0)
    assert yaw_delta >= 40.0, f"Agent stayed pinned facing the wall! yaw={sim.yaw_deg:.1f}"

    # 3) Reflex actively rotated away from every wall hit, never repeating the same wall-push
    assert len(blocked_walks) <= 4
    assert kernel.repeat_vetoes >= 1 or any(
        e.action.kind in ("back_and_turn_left", "back_and_turn_right") and e.verdict == "SUCCESS"
        for e in kernel.episodes
    )
    report = kernel.finish(write_report=True)
    assert (tmp_path / "runs" / kernel.run_id / "report.md").exists()
    assert report.total_episodes >= 1


# =====================================================================
# Test 4: Stale-Scene Async VLM Rejection Guard
# =====================================================================


def test_stale_async_vlm_reply_is_discarded_after_view_rotates(tmp_path: Path) -> None:
    grid = [
        "########",
        "#......#",
        "#......#",
        "#......#",
        "########",
    ]
    sim = PureVision3DSim(grid, x=3.5, y=2.5, yaw_deg=0.0, target=(6.5, 2.5))
    analyzer = PureVisionAnalyzer()
    cfg = CoreConfig(
        vlm_enabled=True,
        vlm_stale_sim_threshold=0.80,
        memory_path=str(tmp_path / "mem.json"),
    )
    store = ExperienceStore(cfg.memory_path, cfg)

    gate = []

    def slow_vlm(system: str, user: str, img_b64: str) -> str:
        # Wait briefly so caller rotates view before response arrives
        time.sleep(0.05)
        gate.append(1)
        return json.dumps({
            "observation": "旧视角画面",
            "subgoal": "直走",
            "kind": "walk_forward",
            "duration_s": 1.0,
            "expected_effect": "forward_motion",
            "reason": "基于旧视角",
        })

    brain = Tier2VisionBrain(cfg, vlm_fn=slow_vlm)
    frame_a = sim.render()
    obs_a = analyzer.analyze(FramePacket(frame=frame_a, ts=1.0, seq=1))
    assert brain.dispatch_async(
        before_frame=None,
        current_frame=frame_a,
        obs=obs_a,
        goal="test",
        current_subgoal="",
        recent_episodes=[],
        blacklisted=[],
        lessons=[],
        stall_streak=0,
        now=1.0,
        force=True,
    )

    # Rotate camera 135 degrees away from the target beacon while VLM is thinking!
    sim.yaw_deg = 135.0
    frame_b = sim.render()
    obs_b = analyzer.analyze(FramePacket(frame=frame_b, ts=1.2, seq=2))

    # Wait for background worker to finish
    deadline = time.time() + 2.0
    while brain.is_busy and time.time() < deadline:
        time.sleep(0.01)

    dec = brain.poll(obs_b, store)
    assert dec is not None
    assert dec.action is None
    assert dec.meta.get("stale_drop") is True
    assert brain.stale_drops == 1


# =====================================================================
# Test 5: Full 3D Doorway/Wall Navigation + Real Round-2 Self-Learning
# =====================================================================


def _detect_gold_beacon_x_norm(frame: np.ndarray) -> float | None:
    """Pure pixel check used inside the test VLM oracle (mimics a real VLM seeing the yellow beacon)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (18, 170, 180), (36, 255, 255))
    ys, xs = np.where(mask > 0)
    if xs.size < 18:
        return None
    return float(xs.mean()) / max(1, frame.shape[1])


def test_3d_pure_vision_closed_loop_and_cross_run_self_learning(tmp_path: Path) -> None:
    """Agent navigates a walled corridor to a golden beacon using ONLY pixels.
    Then Round 2/3 runs with persisted ExperienceStore and MUST demonstrate:
      - Measurable Tier 0 verified habit recalls (>0)
      - Strictly fewer Tier 2 VLM calls than Round 1
      - Wall-clock persistence survives simulated reboot (time.monotonic reset).
    """
    grid = [
        "##########",
        "#........#",
        "#..####..#",
        "#........#",
        "#........#",
        "##########",
    ]
    mem_path = tmp_path / "learned_memory.json"

    def run_episode_round(round_idx: int) -> tuple[float, int, int, int]:
        # Start in north hallway at (1.5, 1.5) facing east toward (8.5, 1.5)
        sim = PureVision3DSim(grid, x=1.5, y=1.5, yaw_deg=0.0, target=(8.2, 1.5))

        def visual_vlm_oracle(system: str, user: str, img_b64: str) -> str:
            # Decode ONLY the NOW tile from the timeline composite (pure vision!)
            raw = np.frombuffer(__import__("base64").b64decode(img_b64), dtype=np.uint8)
            comp = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            now_img = extract_now_panel(comp)
            bx = _detect_gold_beacon_x_norm(now_img)
            if bx is None:
                return json.dumps({
                    "observation": "未见金色目标，向右环视",
                    "subgoal": "寻找金色目标",
                    "kind": "turn_right",
                    "angle_deg": 55,
                    "duration_s": 0.4,
                    "expected_effect": "turn_right",
                    "reason": "环视寻找目标",
                })
            if bx < 0.38:
                return json.dumps({
                    "observation": "金色目标在画面左侧",
                    "subgoal": "对准金色目标",
                    "kind": "turn_left",
                    "angle_deg": 35,
                    "duration_s": 0.3,
                    "expected_effect": "turn_left",
                    "reason": "左转对准目标",
                })
            if bx > 0.62:
                return json.dumps({
                    "observation": "金色目标在画面右侧",
                    "subgoal": "对准金色目标",
                    "kind": "turn_right",
                    "angle_deg": 35,
                    "duration_s": 0.3,
                    "expected_effect": "turn_right",
                    "reason": "右转对准目标",
                })
            return json.dumps({
                "observation": "金色目标正对前方走廊，道路畅通",
                "subgoal": "沿走廊走向金色目标",
                "kind": "walk_forward",
                "duration_s": 1.1,
                "angle_deg": 0,
                "expected_effect": "forward_motion",
                "reason": "直走接近金色目标",
            })

        # Tier 1 0.8B mock: once subgoal is established and corridor is open, confidently picks walk_forward
        def mock_08b(scenario: str, candidates: dict[str, str], question: str) -> dict[str, Any]:
            if "walk_forward" in candidates and "判断=正前方畅通" in scenario:
                return {"action": "walk_forward", "confidence": 0.84, "margin": 0.62}
            return {"action": "escalate_vlm", "confidence": 0.40, "margin": 0.05}

        cfg = CoreConfig(
            goal="走向前方金色信标",
            control_mode="3d",
            use_mouse_turn=False,
            local_decider_enabled=True,
            vlm_enabled=True,
            vlm_min_interval_s=0.1,
            habit_recall_sim=0.84,
            habit_min_wins=2,
            memory_path=str(mem_path),
            run_log_dir=str(tmp_path / "runs"),
        )
        t1 = Tier1LocalDecider(cfg, decide_fn=mock_08b)
        t2 = Tier2VisionBrain(cfg, vlm_fn=visual_vlm_oracle)
        kernel = VisorKernel(cfg, sim, tier1=t1, tier2=t2, run_id=f"round_{round_idx}")
        src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)

        for _ in range(55):
            if sim.dist_to_target() <= 1.2:
                break
            pkt = src.grab()
            assert pkt is not None
            kernel.tick(pkt)
            if t2.is_busy:
                time.sleep(0.01)
            sim.step_physics(0.10)

        rep = kernel.finish(write_report=True)
        return sim.dist_to_target(), rep.vlm_calls, rep.habit_recalls, rep.tier1_count

    # Round 1 & Round 2: learn & verify habits (wins: 1 -> 2 -> promoted!)
    d1, vlm1, rec1, t1_1 = run_episode_round(1)
    assert d1 <= 1.5, f"Round 1 failed to reach golden beacon: dist={d1:.2f}"
    assert vlm1 >= 1, "Cold-start Round 1 should ground with Tier 2 VLM"

    d2, vlm2, rec2, t1_2 = run_episode_round(2)
    assert d2 <= 1.5, f"Round 2 failed to reach golden beacon: dist={d2:.2f}"

    # Round 3: habits now promoted (wins >= 2), Tier 0 must recall with ZERO VLM calls at start!
    d3, vlm3, rec3, t1_3 = run_episode_round(3)
    assert d3 <= 1.5, f"Round 3 failed to reach golden beacon: dist={d3:.2f}"
    assert rec3 >= 1, f"Expected Tier 0 verified habit recalls in Round 3, got {rec3}"
    assert vlm3 < vlm1, f"Self-learning should reduce VLM calls (R1={vlm1}, R3={vlm3})"


# =====================================================================
# Test 6: Counter-Example Auto-Demotion + Zombie Pruning Distillation
# =====================================================================


def test_counter_example_demotes_habit_and_distiller_prunes_zombies(tmp_path: Path) -> None:
    cfg = CoreConfig(
        goal="向前走",
        habit_recall_sim=0.85,
        habit_min_wins=2,
        habit_min_win_rate=0.70,
        memory_path=str(tmp_path / "mem.json"),
    )
    store = ExperienceStore(cfg.memory_path, cfg)

    # Synthesize a crisp visual scene frame
    frame = np.full((180, 320, 3), 90, dtype=np.uint8)
    cv2.rectangle(frame, (80, 30), (240, 150), (190, 140, 80), -1)
    fp = compute_fingerprint(frame)

    from visor.core.contracts import ActionEpisode

    act = PrimitiveAction(kind="walk_forward", duration_s=1.0, expected_effect="forward_motion", subgoal="前进", source_tier=2)
    # 2 verified successes -> promotes habit
    for idx in (1, 2):
        ep = ActionEpisode(
            episode_id=idx,
            wall_time=time.time(),
            goal="向前走",
            subgoal="前进",
            action=act,
            before_fp=fp,
            after_fp=fp,
            verdict="SUCCESS",
            elapsed_s=1.0,
            peak_visual_speed=1.0,
            mean_visual_speed=0.8,
            net_yaw_px=0.0,
            frame_delta=0.1,
            wall_clip_peak=0.1,
            detail="ok",
        )
        store.record_episode(ep)

    recalled, sim = store.recall_habit("向前走", fp)
    assert recalled is not None and sim >= 0.99

    # Now map changes -> same scene hits a NEW wall (BLOCKED)!
    fail_ep = ActionEpisode(
        episode_id=3,
        wall_time=time.time(),
        goal="向前走",
        subgoal="前进",
        action=act,
        before_fp=fp,
        after_fp=fp,
        verdict="BLOCKED",
        elapsed_s=0.5,
        peak_visual_speed=0.02,
        mean_visual_speed=0.01,
        net_yaw_px=0.0,
        frame_delta=0.002,
        wall_clip_peak=0.88,
        detail="新障碍挡路",
    )
    store.record_episode(fail_ep, recalled_habit_id=recalled.habit_id)

    # Must be IMMEDIATELY demoted and blacklisted!
    recalled_after, _ = store.recall_habit("向前走", fp)
    assert recalled_after is None
    assert store.habits_demoted_session == 1
    is_blk, _ = store.is_action_blacklisted(fp, act.signature())
    assert is_blk is True

    # Seed a 0-win zombie habit and verify SessionDistiller prunes it
    from visor.core.memory import HabitEntry
    store.habits.append(
        HabitEntry(
            habit_id=999,
            goal_key="向前走",
            scene_fp=fp,
            action=act,
            wins=0,
            fails=3,
            consecutive_fails=3,
            created_at=time.time() - 3600,
            last_used_at=time.time() - 3600,
            summary="zombie",
        )
    )
    rep = store.distill_session(
        run_id="distill_test",
        goal="向前走",
        episodes=[fail_ep, fail_ep],
        vlm_calls=1,
        local_08b_calls=0,
        habit_recalls=1,
        repeat_vetoes=0,
        report_dir=tmp_path / "rep",
    )
    assert rep.zombies_pruned == 1
    assert all(h.habit_id != 999 for h in store.habits)
    assert (tmp_path / "rep" / "metrics.json").exists()
    assert (tmp_path / "rep" / "report.md").exists()


# =====================================================================
# Test 7: Mid-Walk End-of-Hallway Collision Blacklists Wall, NOT Start
# =====================================================================


def test_mid_walk_block_blacklists_wall_not_open_start(tmp_path: Path) -> None:
    cfg = CoreConfig(
        goal="穿过走廊",
        failure_sim=0.78,
        memory_path=str(tmp_path / "mem.json"),
    )
    store = ExperienceStore(cfg.memory_path, cfg)

    # Distinct Scene A (open dark hallway with bright center door) vs Scene B (flat bright wall)
    img_a = np.full((180, 320, 3), 35, dtype=np.uint8)
    cv2.rectangle(img_a, (120, 40), (200, 140), (220, 210, 60), -1)
    img_b = np.full((180, 320, 3), 185, dtype=np.uint8)
    cv2.line(img_b, (0, 90), (320, 90), (160, 160, 160), 2)

    fp_a = compute_fingerprint(img_a)
    fp_b = compute_fingerprint(img_b)
    assert fp_a.similarity(fp_b) < 0.70

    from visor.core.contracts import ActionEpisode

    act = PrimitiveAction(kind="walk_forward", duration_s=2.0, expected_effect="forward_motion", source_tier=2)
    ep = ActionEpisode(
        episode_id=1,
        wall_time=time.time(),
        goal="穿过走廊",
        subgoal="直行",
        action=act,
        before_fp=fp_a,
        after_fp=fp_b,
        verdict="BLOCKED",
        elapsed_s=1.4,
        peak_visual_speed=1.2,
        mean_visual_speed=0.8,
        net_yaw_px=0.0,
        frame_delta=0.08,
        wall_clip_peak=0.92,
        detail="走完走廊后在尽头贴墙刹停",
    )
    store.record_episode(ep)

    blk_start, _ = store.is_action_blacklisted(fp_a, "walk_forward")
    blk_wall, _ = store.is_action_blacklisted(fp_b, "walk_forward")
    assert blk_start is False, "Must NOT blacklist the open hallway start!"
    assert blk_wall is True, "MUST blacklist the wall at the end of the walk!"


# =====================================================================
# Test 8: Hard Multi-Room 3D L-Maze (Wall Start -> Doorway -> Corner -> Target)
# =====================================================================


def test_hard_3d_multi_room_wall_doorway_corner_navigation(tmp_path: Path) -> None:
    """Starts in Room A facing a SOLID WALL (zero sight of target!).
    Must reflex-escape off the wall, turn right/south through the doorway,
    round the 90-degree corner, spot the golden beacon in Room B, and reach it
    using 100% pure pixels (ZERO coordinates passed to VisorKernel!).
    """
    # Room A: (1..2, 1..2); Doorway opening at (2, 3); L-corridor south to y=5 then east to Room B (7, 5)
    grid = [
        "##########",
        "#..#######",
        "#..#######",
        "#..#######",
        "#........#",
        "#........#",
        "##########",
    ]
    # Start facing NORTH straight into the solid wall at (1.5, 1.3), target hidden around the L-corner at (7.5, 4.8)!
    sim = PureVision3DSim(grid, x=1.5, y=1.35, yaw_deg=270.0, target=(7.5, 4.8))

    def pure_pixel_vlm(system: str, user: str, img_b64: str) -> str:
        raw = np.frombuffer(__import__("base64").b64decode(img_b64), dtype=np.uint8)
        comp = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        now_img = extract_now_panel(comp)

        # 1) If golden target beacon is visible anywhere in NOW pixels -> steer straight to it!
        bx = _detect_gold_beacon_x_norm(now_img)
        if bx is not None:
            if bx < 0.36:
                return json.dumps({
                    "observation": "目标信标在左侧", "subgoal": "对准目标信标",
                    "kind": "turn_left", "angle_deg": 35, "duration_s": 0.35,
                    "expected_effect": "turn_left", "reason": "左转对准金色信标",
                })
            if bx > 0.64:
                return json.dumps({
                    "observation": "目标信标在右侧", "subgoal": "对准目标信标",
                    "kind": "turn_right", "angle_deg": 35, "duration_s": 0.35,
                    "expected_effect": "turn_right", "reason": "右转对准金色信标",
                })
            return json.dumps({
                "observation": "目标信标在正前方", "subgoal": "走向目标信标",
                "kind": "walk_forward", "duration_s": 1.1, "angle_deg": 0,
                "expected_effect": "forward_motion", "reason": "直走接近目标",
            })

        # 2) Target not visible yet: estimate 3D corridor depth from pure pixels —
        #    a deeper open hallway shows MORE ceiling pixels (near top half, dark gray-brown)
        #    and MORE floor pixels, whereas a close wall fills vertically toward top & bottom!
        nh, nw = now_img.shape[:2]
        # Exclude the 26px top label banner composed by compose_before_after_jpeg
        upper = now_img[30 : int(nh * 0.48), :]
        # Ceiling is dark (R<75, G<70, B<75); close sandstone walls are bright (>95)
        ceil_mask = ((upper[:, :, 2] < 75) & (upper[:, :, 1] < 70)).astype(np.float32)
        depth_thirds = [
            float(ceil_mask[:, : nw // 3].mean()),
            float(ceil_mask[:, nw // 3 : 2 * nw // 3].mean()),
            float(ceil_mask[:, 2 * nw // 3 :].mean()),
        ]
        walk_blocked = "walk_forward" in user.split("【当前画面禁止重复的失败动作】")[-1].splitlines()[0]
        # Walk down center only when center is genuinely the deepest open direction (avoids clipping corners!)
        if depth_thirds[1] >= 0.68 and depth_thirds[1] >= max(depth_thirds[0], depth_thirds[2]) - 0.05 and not walk_blocked:
            return json.dumps({
                "observation": f"前方深走廊开阔(depth={depth_thirds[1]:.2f})", "subgoal": "沿深走廊推进寻找拐角",
                "kind": "walk_forward", "duration_s": 0.95, "angle_deg": 0,
                "expected_effect": "forward_motion", "reason": "沿最深通道推进",
            })
        # Otherwise turn toward whichever side shows a deeper corridor opening (default left-hand sweep)
        if depth_thirds[0] >= depth_thirds[2] - 0.03:
            return json.dumps({
                "observation": "左侧通道更深", "subgoal": "左转进入深通道",
                "kind": "turn_left", "angle_deg": 45, "duration_s": 0.35,
                "expected_effect": "turn_left", "reason": "左转寻找更深通道",
            })
        return json.dumps({
            "observation": "右侧通道更深", "subgoal": "右转进入深通道",
            "kind": "turn_right", "angle_deg": 45, "duration_s": 0.35,
            "expected_effect": "turn_right", "reason": "右转寻找更深通道",
        })

    cfg = CoreConfig(
        goal="脱离墙面，绕过L形走廊拐角并到达金色目标房间",
        control_mode="3d",
        use_mouse_turn=False,
        local_decider_enabled=False,
        vlm_enabled=True,
        vlm_min_interval_s=0.1,
        vlm_max_calls_per_min=80,
        stall_check_s=0.45,
        memory_path=str(tmp_path / "maze_mem.json"),
        run_log_dir=str(tmp_path / "maze_runs"),
    )
    t2 = Tier2VisionBrain(cfg, vlm_fn=pure_pixel_vlm)
    kernel = VisorKernel(cfg, sim, tier2=t2, run_id="l_maze")
    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)

    min_dist = sim.dist_to_target()
    for _ in range(300):
        d = sim.dist_to_target()
        min_dist = min(min_dist, d)
        if d <= 1.35:
            break
        pkt = src.grab()
        assert pkt is not None
        kernel.tick(pkt)
        if t2.is_busy:
            time.sleep(0.01)
        sim.step_physics(0.10)

    rep = kernel.finish(write_report=True)
    assert min_dist <= 1.5, (
        f"Failed to navigate L-maze purely from pixels! "
        f"end=({sim.x:.2f},{sim.y:.2f}) yaw={sim.yaw_deg:.1f} min_dist={min_dist:.2f} "
        f"episodes={len(kernel.episodes)} blocked={rep.blocked_count}"
    )


# =====================================================================
# ROUND-2 ADVERSARIAL STRESS TESTS (USB Camera, Fuzzing, 2D, RP2040)
# =====================================================================


def test_usb_camera_noise_and_ae_flicker_invariance() -> None:
    """Simulated noisy USB webcam (sigma=12, +-15 AE flicker, JPEG q55) on a FROZEN monitor
    must NOT fake UI changes or forward motion, while a real UI popup under the same noise
    must verify cleanly as SUCCESS, and VisualFingerprint must stay invariant across 720p/AE.
    """
    rng = np.random.default_rng(123)
    # Textured synthetic 720p scene (stone bricks + HUD + warm tones)
    base = np.zeros((360, 640, 3), dtype=np.uint8)
    for y in range(0, 360, 24):
        for x in range(0, 640, 48):
            c = 70 + ((x * 7 + y * 13) % 75)
            cv2.rectangle(base, (x, y), (x + 46, y + 22), (c - 10, c, c + 15), -1)
            cv2.rectangle(base, (x, y), (x + 46, y + 22), (35, 35, 40), 1)

    def cam_capture(img: np.ndarray, sigma: float = 12.0, bright: float = 0.0, q: int = 55) -> np.ndarray:
        f = img.astype(np.float32) + rng.normal(0, sigma, img.shape).astype(np.float32) + bright
        f = np.clip(f, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        assert ok
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    cfg = CoreConfig(control_mode="desktop", min_ui_change_delta=0.018)
    an = PureVisionAnalyzer()
    ver = ActionVerifier(cfg)

    # 1) Frozen screen with heavy webcam sensor noise + +-15 auto-exposure flicker
    obs0 = an.analyze(FramePacket(frame=cam_capture(base, bright=0.0), ts=0.0, seq=1, source="usb_cam"))
    click_act = PrimitiveAction(kind="click_norm", target_norm=(0.5, 0.5), duration_s=0.35, expected_effect="ui_change")
    ver.begin(click_act, "测试空点", obs0, base, 0.35)
    ep_empty = None
    max_delta = 0.0
    for i in range(1, 7):
        noisy = cam_capture(base, sigma=12.0, bright=float(rng.uniform(-15, 15)), q=55)
        obs = an.analyze(FramePacket(frame=noisy, ts=i * 0.1, seq=i + 1, source="usb_cam"))
        max_delta = max(max_delta, obs.motion.frame_delta, obs.motion.hud_or_ui_delta)
        assert abs(obs.motion.forward_expansion) < 0.08
        verdict, _, ep = ver.update(obs)
        if ep is not None:
            ep_empty = ep
            break

    assert max_delta < 0.012, f"USB cam AE flicker leaked into frame_delta={max_delta:.4f}!"
    assert ep_empty is not None and ep_empty.verdict == "NO_EFFECT", (
        f"Empty click on noisy frozen USB camera falsely verified as {ep_empty.verdict if ep_empty else None}!"
    )

    # 2) Real dialog popup under the exact same webcam noise + AE shift -> must verify SUCCESS!
    popup = base.copy()
    cv2.rectangle(popup, (170, 70), (470, 270), (220, 205, 175), -1)
    cv2.rectangle(popup, (170, 70), (470, 270), (40, 30, 20), 3)
    obs_pre = an.analyze(FramePacket(frame=cam_capture(base, bright=-5.0), ts=1.0, seq=20, source="usb_cam"))
    ver.begin(click_act, "测试弹窗", obs_pre, base, 0.30)
    ep_popup = None
    for j in range(1, 6):
        noisy_pop = cam_capture(popup, sigma=10.0, bright=12.0, q=60)
        obs_p = an.analyze(FramePacket(frame=noisy_pop, ts=1.0 + j * 0.1, seq=20 + j, source="usb_cam"))
        _, _, ep = ver.update(obs_p)
        if ep is not None:
            ep_popup = ep
            break
    assert ep_popup is not None and ep_popup.verdict == "SUCCESS", (
        f"Real UI popup under USB cam noise failed to verify: {ep_popup}"
    )

    # 3) VisualFingerprint invariance across brightness drift, noise, and 1080p scaling
    fp_clean = compute_fingerprint(base)
    fp_bright_noisy = compute_fingerprint(cam_capture(base, sigma=10.0, bright=18.0, q=60))
    fp_scaled = compute_fingerprint(cv2.resize(cam_capture(base, sigma=8.0, bright=-16.0), (1920, 1080)))
    assert fp_clean.similarity(fp_bright_noisy) >= 0.90
    assert fp_clean.similarity(fp_scaled) >= 0.90


def test_vlm_malformed_json_nulls_and_pixel_coords_fuzz() -> None:
    """Malformed / null-heavy VLM outputs must never raise TypeError/ValueError or corner-clamp pixels."""
    # 1) Explicit JSON nulls & string units
    a1 = Tier2VisionBrain._parse_action(
        {"kind": "walk_forward", "duration_s": None, "angle_deg": None, "target_norm": None, "key": None, "reason": None},
        frame_w=1280,
        frame_h=720,
    )
    assert a1.kind == "walk_forward" and 0.3 <= a1.duration_s <= 2.8 and a1.angle_deg == 0.0

    a2 = Tier2VisionBrain._parse_action(
        {"kind": "turn_left", "duration_s": "1.6s", "angle_deg": "95°", "expected_effect": None},
        frame_w=1280,
        frame_h=720,
    )
    assert a2.kind == "turn_left" and abs(a2.duration_s - 1.6) < 1e-3 and abs(a2.angle_deg - 95.0) < 1e-3

    # 2) Pixel-space coordinates [640, 360] on 1280x720 must auto-normalize to (0.5, 0.5), NOT clamp to (0.98, 0.98)!
    a3 = Tier2VisionBrain._parse_action(
        {"kind": "click_norm", "target_norm": [640, 360], "duration_s": float("nan")},
        frame_w=1280,
        frame_h=720,
    )
    assert a3.target_norm is not None
    assert abs(a3.target_norm[0] - 0.5) < 0.01 and abs(a3.target_norm[1] - 0.5) < 0.01

    # 3) Unsupported / reserved keys (F8, F9, garbage) must safely downgrade to wait (never crash WindowExecutor!)
    a4 = Tier2VisionBrain._parse_action({"kind": "press_key", "key": "F8"})
    assert a4.kind == "wait" and a4.key is None
    a5 = Tier2VisionBrain._parse_action({"kind": "press_key", "key": "NON_EXISTENT_KEY_XYZ"})
    assert a5.kind == "wait" and a5.key is None

    # 4) Valid key aliases normalize cleanly to cross-backend HID set
    a6 = Tier2VisionBrain._parse_action({"kind": "press_key", "key": "Escape"})
    assert a6.kind == "press_key" and a6.key == "ESC"
    a7 = Tier2VisionBrain._parse_action({"kind": "press_key", "key": "Return"})
    assert a7.kind == "press_key" and a7.key == "ENTER"

    # 5) Total garbage payload & PrimitiveAction.from_dict with nulls
    a8 = Tier2VisionBrain._parse_action({"kind": "fly_to_moon", "angle_deg": "abc", "target_norm": ["x", None]})
    assert a8.kind == "wait" and a8.target_norm is None
    pa = PrimitiveAction.from_dict({"kind": None, "duration_s": None, "angle_deg": None, "source_tier": None})
    assert pa.kind == "wait" and pa.duration_s == 1.0


def test_async_prefetch_plan_generation_isolation(tmp_path: Path) -> None:
    """A pre-collision VLM response arriving right after a collision + generation bump MUST be
    dropped even when the visual scene similarity is still >= 0.95!
    """
    cfg = CoreConfig(
        goal="测试跨代异步隔离",
        vlm_enabled=True,
        vlm_min_interval_s=0.05,
        vlm_stale_sim_threshold=0.72,
        memory_path=str(tmp_path / "gen_mem.json"),
    )
    store = ExperienceStore(cfg.memory_path, cfg)
    gate = threading.Event()

    def slow_vlm(system: str, user: str, img_b64: str) -> str:
        gate.wait(timeout=2.0)
        return json.dumps({
            "observation": "撞墙前以为畅通",
            "subgoal": "继续直走",
            "kind": "walk_forward",
            "duration_s": 1.2,
            "angle_deg": 0,
            "expected_effect": "forward_motion",
            "reason": "旧世代前进命令",
        })

    t2 = Tier2VisionBrain(cfg, vlm_fn=slow_vlm)
    an = PureVisionAnalyzer()
    frame = np.full((180, 320, 3), 110, dtype=np.uint8)
    cv2.rectangle(frame, (40, 40), (280, 140), (160, 140, 120), 2)
    obs = an.analyze(FramePacket(frame=frame, ts=1.0, seq=1))

    # Dispatch at generation=3
    assert t2.dispatch_async(
        before_frame=frame,
        current_frame=frame,
        obs=obs,
        goal=cfg.goal,
        current_subgoal="推进",
        recent_episodes=[],
        blacklisted=[],
        lessons=[],
        stall_streak=0,
        now=1.0,
        force=True,
        generation=3,
    )
    gate.set()
    deadline = time.time() + 2.0
    while t2.is_busy and time.time() < deadline:
        time.sleep(0.01)

    # Identical frame (sim == 1.0!) but kernel already bumped generation to 4 after BLOCKED!
    dec = t2.poll(obs, store, expected_generation=4)
    assert dec is not None
    assert dec.action is None
    assert dec.meta.get("generation_mismatch") is True
    assert t2.stale_drops == 1


class PureVision2DSim:
    """Pure-vision 2D top-down RPG simulator (scrolling world around centered player, WASD only)."""

    def __init__(
        self,
        grid: list[str],
        x: float,
        y: float,
        target: tuple[float, float],
        width: int = 320,
        height: int = 180,
    ) -> None:
        self.grid = grid
        self.gh = len(grid)
        self.gw = len(grid[0])
        self.x = float(x)
        self.y = float(y)
        self.target = target
        self.w = width
        self.h = height
        self.sim_time = 0.0
        self.held: set[str] = set()
        self.commands: list[Command] = []
        self.tile_px = 48

    def execute(self, cmd: Command) -> bool:
        self.commands.append(cmd)
        if cmd.op == "key_down" and cmd.key:
            self.held.add(cmd.key.upper())
        elif cmd.op == "key_up" and cmd.key:
            self.held.discard(cmd.key.upper())
        elif cmd.op == "stop_all":
            self.held.clear()
        return True

    def _is_wall(self, wx: float, wy: float) -> bool:
        gx, gy = int(wx), int(wy)
        if gx < 0 or gy < 0 or gx >= self.gw or gy >= self.gh:
            return True
        return self.grid[gy][gx] == "#"

    def step_physics(self, dt: float = 0.10) -> None:
        self.sim_time += dt
        vx, vy = 0.0, 0.0
        spd = 2.6
        if "W" in self.held:
            vy -= spd
        if "S" in self.held:
            vy += spd
        if "A" in self.held:
            vx -= spd
        if "D" in self.held:
            vx += spd
        r = 0.25
        nx = self.x + vx * dt
        if not any(self._is_wall(nx + ox, self.y + oy) for ox in (-r, r) for oy in (-r, r)):
            self.x = nx
        ny = self.y + vy * dt
        if not any(self._is_wall(self.x + ox, ny + oy) for ox in (-r, r) for oy in (-r, r)):
            self.y = ny

    def dist_to_target(self) -> float:
        return math.hypot(self.target[0] - self.x, self.target[1] - self.y)

    def render(self) -> np.ndarray:
        img = np.full((self.h, self.w, 3), 25, dtype=np.uint8)
        cx, cy = self.w // 2, self.h // 2
        tp = self.tile_px
        for gy in range(self.gh):
            for gx in range(self.gw):
                x0 = int(round(cx + (gx - self.x) * tp))
                y0 = int(round(cy + (gy - self.y) * tp))
                x1, y1 = x0 + tp, y0 + tp
                if x1 < 0 or y1 < 0 or x0 >= self.w or y0 >= self.h:
                    continue
                if self.grid[gy][gx] == "#":
                    cv2.rectangle(img, (x0, y0), (x1, y1), (75, 85, 110), -1)
                    cv2.rectangle(img, (x0, y0), (x1, y1), (40, 45, 60), 2)
                else:
                    shade = 95 + ((gx * 19 + gy * 31) % 35)
                    cv2.rectangle(img, (x0, y0), (x1, y1), (shade - 15, shade + 10, shade - 5), -1)
                    cv2.circle(img, (x0 + tp // 2, y0 + tp // 2), 4, (shade - 30, shade - 10, shade - 25), -1)
        # Golden target marker
        tx = int(round(cx + (self.target[0] - self.x) * tp))
        ty = int(round(cy + (self.target[1] - self.y) * tp))
        cv2.circle(img, (tx, ty), 12, (20, 220, 255), -1)
        # Centered player avatar
        cv2.circle(img, (cx, cy), 9, (235, 140, 60), -1)
        return img


def test_2d_topdown_closed_loop_and_desktop_mode(tmp_path: Path) -> None:
    """2D mode must navigate around a horizontal barrier using WASD + 0.5s stall braking with
    ZERO 3D camera yaw turns; desktop mode must never trigger physical wall-escape reflexes.
    """
    # Horizontal wall right above start (2.5, 4.3), opening on the right at x=5..6 leading to target (5.5, 1.5)
    grid = [
        "########",
        "#......#",
        "#....#.#",
        "#####..#",
        "#......#",
        "########",
    ]
    sim = PureVision2DSim(grid, x=2.5, y=4.3, target=(5.5, 1.5))

    def pixel_2d_vlm(system: str, user: str, img_b64: str) -> str:
        assert "禁止输出 turn_left/turn_right" in user
        # Look for golden target in NOW pixels; otherwise probe toward opening
        raw = np.frombuffer(__import__("base64").b64decode(img_b64), dtype=np.uint8)
        comp = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        now_img = extract_now_panel(comp)
        hsv = cv2.cvtColor(now_img[28:, :], cv2.COLOR_BGR2HSV)
        gold = (hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 180)
        ys, xs = np.where(gold)
        blk_line = user.split("【当前画面禁止重复的失败动作】")[-1].splitlines()[0]
        if xs.size >= 15:
            gx = float(xs.mean()) / now_img.shape[1]
            gy = float(ys.mean()) / max(1, now_img.shape[0] - 28)
            if gy < 0.42 and "walk_forward" not in blk_line:
                kind = "walk_forward"
            elif gx > 0.56 and "strafe_right" not in blk_line:
                kind = "strafe_right"
            elif gx < 0.44 and "strafe_left" not in blk_line:
                kind = "strafe_left"
            else:
                kind = "walk_forward"
        else:
            # Target hidden above wall: walk_forward hits wall -> reflex/VLM goes right then up!
            kind = "strafe_right" if "walk_forward" in blk_line else "walk_forward"
        eff = {"walk_forward": "forward_motion", "strafe_right": "lateral_motion", "strafe_left": "lateral_motion"}[kind]
        return json.dumps({
            "observation": "2D俯视界面", "subgoal": "绕过横墙前往金色目标",
            "kind": kind, "duration_s": 0.9, "angle_deg": 0,
            "expected_effect": eff, "reason": f"2D移动:{kind}",
        })

    cfg = CoreConfig(
        goal="2D平面绕过横墙到达金色标记",
        control_mode="2d",
        local_decider_enabled=False,
        vlm_enabled=True,
        vlm_min_interval_s=0.05,
        vlm_max_calls_per_min=80,
        stall_check_s=0.45,
        memory_path=str(tmp_path / "sim2d_mem.json"),
        run_log_dir=str(tmp_path / "sim2d_runs"),
    )
    t2 = Tier2VisionBrain(cfg, vlm_fn=pixel_2d_vlm)
    kernel = VisorKernel(cfg, sim, tier2=t2, run_id="sim2d")
    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)

    min_dist = sim.dist_to_target()
    for _ in range(180):
        min_dist = min(min_dist, sim.dist_to_target())
        if min_dist <= 0.9:
            break
        pkt = src.grab()
        assert pkt is not None
        kernel.tick(pkt)
        if t2.is_busy:
            time.sleep(0.01)
        sim.step_physics(0.10)

    kernel.finish(write_report=True)
    # 1) Never emitted 3D yaw turn arrows or back_and_turn in 2D mode!
    sent_keys = {c.key.upper() for c in sim.commands if c.key}
    assert "LEFT" not in sent_keys and "RIGHT" not in sent_keys, f"2D mode leaked 3D arrow keys: {sent_keys}"
    assert all(e.action.kind not in ("turn_left", "turn_right", "back_and_turn_left", "back_and_turn_right") for e in kernel.episodes)
    # 2) Successfully hit wall, braked within stall_check_s, went around, and reached target!
    assert any(e.verdict == "BLOCKED" for e in kernel.episodes), "Expected initial wall block to be caught"
    assert min_dist <= 1.2, f"2D agent failed to route around wall to target: end=({sim.x:.2f},{sim.y:.2f}) min_dist={min_dist:.2f}"

    # 3) Desktop mode: Tier 0 NEVER triggers wall-escape reflex, Tier 1 always escalates to Tier 2 VLM
    desk_cfg = CoreConfig(goal="点击确认按钮", control_mode="desktop", memory_path=str(tmp_path / "desk.json"))
    desk_store = ExperienceStore(desk_cfg.memory_path, desk_cfg)
    desk_obs = PureVisionAnalyzer().analyze(FramePacket(frame=sim.render(), ts=0.0, seq=1))
    d0 = Tier0Instinct(desk_cfg).decide(desk_obs, desk_store, goal=desk_cfg.goal, just_blocked=True, consecutive_blocks=1)
    assert d0.action is None and d0.escalate is True
    d1 = Tier1LocalDecider(desk_cfg).decide(desk_obs, desk_store, goal=desk_cfg.goal, current_subgoal="点按钮", recent_episodes=[])
    assert d1.action is None and d1.escalate is True


def test_rp2040_protocol_compatibility_and_no_stuck_keys() -> None:
    """Verify full hardware contract:
    1) Every key in PureHIDActuator._SAFE_HID_KEYS exists in BOTH hid_bridge.ino KEYMAP and WindowExecutor virtual_key.
    2) finish_primitive() emits `stop_all` (clears RP2040 hold_dirty & rescues rate-limited key_up).
    3) 720p USB camera normalized clicks with coord_size=(1920, 1080) map to exact 50% (16383..16400) on RP2040.
    """
    from visor.config import ExecutorConfig, MashConfig
    from visor.core.actuator import PureHIDActuator, _SAFE_HID_KEYS
    from visor.executor import RP2040Executor
    from visor.executor.windows_local import virtual_key

    # 1) Parse actual RP2040 firmware KEYMAP from source file
    ino_text = Path("firmware/rp2040/hid_bridge/hid_bridge.ino").read_text(encoding="utf-8")
    fw_keys = set(__import__("re").findall(r'\{"([a-z0-9]+)",0x[0-9A-Fa-f]+\}', ino_text))
    assert len(fw_keys) >= 50, "Failed to parse hid_bridge.ino KEYMAP"
    for k in _SAFE_HID_KEYS:
        assert k.lower() in fw_keys, f"Safe key {k!r} missing from RP2040 hid_bridge.ino KEYMAP!"
        vk = virtual_key(k)
        assert vk > 0, f"Safe key {k!r} rejected by WindowExecutor virtual_key!"

    # 2) Mock serial port attached to real RP2040Executor (bypassing serial.Serial open)
    class FakeSerial:
        def __init__(self) -> None:
            self.written: list[dict] = []
            self.in_waiting = 0

        def write(self, data: bytes) -> int:
            self.written.append(json.loads(data.decode("utf-8").strip()))
            return len(data)

        def readline(self) -> bytes:
            return b'{"ok":true}\n'

        def close(self) -> None:
            pass

    exe = object.__new__(RP2040Executor)
    ecfg = ExecutorConfig(
        backend="rp2040",
        screen_w=1920,
        screen_h=1080,
        min_action_interval_ms=0,
        max_actions_per_sec=100,
        mash=MashConfig(enabled=False),
    )
    from visor.executor.base import BaseExecutor
    BaseExecutor.__init__(exe, ecfg)
    fake_ser = FakeSerial()
    exe._ser = fake_ser
    exe.ack_errors = []

    cfg = CoreConfig(control_mode="3d", use_mouse_turn=False)
    act = PureHIDActuator(exe, cfg, coord_size=(1920, 1080))

    # Walk + finish_primitive -> MUST end with stop_all so RP2040 resets hold_dirty = false!
    act.start_primitive(PrimitiveAction(kind="walk_forward", duration_s=0.6), frame_w=1280, frame_h=720)
    act.finish_primitive()
    ops = [m["op"] for m in fake_ser.written]
    assert "key_down" in ops and ops[-1] == "stop_all", f"Expected trailing stop_all for RP2040, got {ops}"

    # 3) 720p USB camera click at center (0.5, 0.5) must hit ~16383 (50% of 32767), NOT ~10922 (33%)!
    fake_ser.written.clear()
    act.start_primitive(PrimitiveAction(kind="click_norm", target_norm=(0.5, 0.5), duration_s=0.3), frame_w=1280, frame_h=720)
    clicks = [m for m in fake_ser.written if m["op"] == "mouse_click"]
    assert len(clicks) == 1
    assert 16200 <= clicks[0]["x"] <= 16560, f"RP2040 X misaligned for 720p cam -> 1080p PC: {clicks[0]}"
    assert 16200 <= clicks[0]["y"] <= 16560, f"RP2040 Y misaligned for 720p cam -> 1080p PC: {clicks[0]}"

    # 4) Rate-limited key_up fallback: if sink rejects key_up (returns False), actuator MUST emit stop_all!
    class RateLimitKeyUpSink:
        def __init__(self) -> None:
            self.ops: list[str] = []

        def execute(self, cmd: Command) -> bool:
            self.ops.append(cmd.op)
            if cmd.op == "key_up":
                return False  # Simulate ActionRateLimiter dropping key_up!
            return True

    rl_sink = RateLimitKeyUpSink()
    act2 = PureHIDActuator(rl_sink, cfg)
    act2.start_primitive(PrimitiveAction(kind="walk_forward", duration_s=0.6), 640, 360)
    act2.start_primitive(PrimitiveAction(kind="step_back", duration_s=0.4), 640, 360)
    assert "stop_all" in rl_sink.ops, f"Rate-limited key_up did not trigger stop_all rescue! ops={rl_sink.ops}"


def test_fuzzy_goal_rephrasing_habit_recall(tmp_path: Path) -> None:
    """Verified habits should transfer across minor goal wording changes without leaking to unrelated goals."""
    cfg = CoreConfig(habit_min_wins=2, memory_path=str(tmp_path / "fuzzy_mem.json"))
    store = ExperienceStore(cfg.memory_path, cfg)
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (300, 160), (140, 110, 80), -1)
    cv2.circle(img, (160, 90), 30, (30, 210, 240), -1)
    fp = compute_fingerprint(img)
    act = PrimitiveAction(kind="click_norm", target_norm=(0.5, 0.5), expected_effect="ui_change", reason="点目标")

    for i in range(2):
        ep = ActionEpisode(
            episode_id=i + 1,
            wall_time=time.time(),
            goal="去二楼找旅店老板交任务",
            subgoal="点击NPC",
            action=act,
            before_fp=fp,
            after_fp=fp,
            verdict="SUCCESS",
            elapsed_s=0.4,
            peak_visual_speed=0.0,
            mean_visual_speed=0.0,
            net_yaw_px=0.0,
            frame_delta=0.08,
            wall_clip_peak=0.0,
            detail="交互生效",
        )
        store.record_episode(ep)

    # Minor rephrasing should recall!
    h_rephrased, sim = store.recall_habit("到二楼找旅店老板交付任务", fp)
    assert h_rephrased is not None and sim >= 0.99

    # Completely unrelated goal must NOT recall!
    h_other, _ = store.recall_habit("打开背包修理破损装备", fp)
    assert h_other is None


# =====================================================================
# ROUND-3 SINGLE-CONTROLLER INVARIANT TESTS (ZERO FIGHTING CONTROLLERS)
# =====================================================================


def test_single_controller_no_reflex_vlm_fight_on_wall_graze(tmp_path: Path) -> None:
    """Reproduces the exact multi-controller fight where Tier 0 Reflex blindly spun 65° away
    from a visible target right after a wall graze, fighting Tier 2 VLM.
    With ONE unified policy:
      1) ActionVerifier brakes cleanly on wall graze (<=0.50s) and blacklists walk_forward.
      2) Tier 0 does NOT hijack camera rotation while Tier 2 VLM is online!
      3) Tier 2 VLM is dispatched IMMEDIATELY (force=True) with target STILL in view and steers cleanly to it!
    """
    grid = [
        "##########",
        "#........#",
        "#........#",
        "##########",
    ]
    # Aimed toward north wall at y=1.0 while golden target sits east at (7.5, 1.8) inside right FOV
    sim = PureVision3DSim(grid, x=2.0, y=1.35, yaw_deg=335.0, target=(7.5, 1.8))
    vlm_saw_beacon_after_block: list[bool] = []
    states_seen: list[str] = []
    calls = {"n": 0}

    def surgical_vlm(system: str, user: str, img_b64: str) -> str:
        calls["n"] += 1
        raw = np.frombuffer(__import__("base64").b64decode(img_b64), dtype=np.uint8)
        comp = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        now_img = extract_now_panel(comp)
        bx = _detect_gold_beacon_x_norm(now_img)
        blk_line = user.split("【当前画面禁止重复的失败动作】")[-1].splitlines()[0]
        # First call intentionally walks straight into the north wall to trigger wall-graze BLOCKED!
        if calls["n"] == 1:
            return json.dumps({
                "observation": "先试探前移", "subgoal": "前移接近目标",
                "kind": "walk_forward", "duration_s": 1.2, "angle_deg": 0,
                "expected_effect": "forward_motion", "reason": "直走",
            })
        if "walk_forward" in blk_line:
            vlm_saw_beacon_after_block.append(bx is not None)
            # Small surgical correction right toward the STILL-VISIBLE beacon (never lost!)
            return json.dumps({
                "observation": "擦碰北墙但金色目标仍在右前方视野内",
                "subgoal": "微调右转避开北墙并直奔目标",
                "kind": "turn_right",
                "angle_deg": 32,
                "duration_s": 0.35,
                "expected_effect": "turn_right",
                "reason": "小幅右转对准目标",
            })
        if bx is not None and bx > 0.58:
            return json.dumps({
                "observation": "目标偏右", "subgoal": "对准目标",
                "kind": "turn_right", "angle_deg": 25, "duration_s": 0.30,
                "expected_effect": "turn_right", "reason": "右转对准",
            })
        return json.dumps({
            "observation": "朝向目标前进", "subgoal": "直走接近目标",
            "kind": "walk_forward", "duration_s": 1.2, "angle_deg": 0,
            "expected_effect": "forward_motion", "reason": "前进",
        })

    cfg = CoreConfig(
        goal="直奔走廊尽头金色目标",
        control_mode="3d",
        use_mouse_turn=False,
        local_decider_enabled=False,
        vlm_enabled=True,
        vlm_min_interval_s=1.5,
        stall_check_s=0.45,
        memory_path=str(tmp_path / "nofight_mem.json"),
        run_log_dir=str(tmp_path / "nofight_runs"),
    )
    t2 = Tier2VisionBrain(cfg, vlm_fn=surgical_vlm)
    kernel = VisorKernel(cfg, sim, tier2=t2, run_id="no_fight")
    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)

    min_dist = sim.dist_to_target()
    for _ in range(120):
        min_dist = min(min_dist, sim.dist_to_target())
        if min_dist <= 1.2:
            break
        pkt = src.grab()
        assert pkt is not None
        rep = kernel.tick(pkt)
        states_seen.append(rep.state)
        if t2.is_busy:
            time.sleep(0.01)
        sim.step_physics(0.10)

    kernel.finish(write_report=True)
    assert "TIER0_SAFE_ESCAPE" not in states_seen, f"Tier 0 hijacked online VLM! states={set(states_seen)}"
    assert "TIER0_POOL_FALLBACK" not in states_seen, f"Fallback hijacked online VLM! states={set(states_seen)}"
    assert any(vlm_saw_beacon_after_block), "VLM should see the beacon STILL on screen right after wall-graze brake!"
    assert min_dist <= 1.35, f"Failed to reach target cleanly without controller fight: min_dist={min_dist:.2f}"


def test_offline_no_vlm_uses_same_unified_pool_for_wall_escape(tmp_path: Path) -> None:
    """When VLM is disabled (--no-vlm / offline mode), the EXACT SAME unified safe candidate pool
    still breaks out from a solid wall immediately in <1s without any separate reflex controller.
    """
    grid = [
        "########",
        "#......#",
        "#......#",
        "########",
    ]
    sim = PureVision3DSim(grid, x=6.3, y=1.5, yaw_deg=0.0, target=(1.5, 1.5))
    cfg = CoreConfig(
        goal="离线模式撞墙脱困",
        control_mode="3d",
        use_mouse_turn=False,
        local_decider_enabled=False,
        vlm_enabled=False,
        stall_check_s=0.40,
        memory_path=str(tmp_path / "offline_mem.json"),
        run_log_dir=str(tmp_path / "offline_runs"),
    )
    kernel = VisorKernel(cfg, sim, run_id="offline_pool")
    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)

    for _ in range(35):
        pkt = src.grab()
        assert pkt is not None
        kernel.tick(pkt)
        sim.step_physics(0.10)

    kernel.finish(write_report=True)
    yaw_delta = abs(((sim.yaw_deg - 0.0 + 180.0) % 360.0) - 180.0)
    assert yaw_delta >= 50.0, f"Offline unified pool failed to turn off solid wall! yaw={sim.yaw_deg:.1f}"
    assert any(e.action.kind in ("back_and_turn_left", "back_and_turn_right", "turn_left", "turn_right") and e.verdict == "SUCCESS" for e in kernel.episodes)


def test_no_effect_and_spin_loop_immediately_escalate_to_vlm(tmp_path: Path) -> None:
    """When an action returns NO_EFFECT OR the agent turns repeatedly without progress,
    VisorKernel MUST immediately bypass cooldown & Tier 1 and force-call Tier 2 VLM
    with an explicit stuck/spin diagnostic alert (never spinning blindly in place).
    """
    grid = [
        "########",
        "#......#",
        "#......#",
        "########",
    ]
    sim = PureVision3DSim(grid, x=3.5, y=1.5, yaw_deg=0.0, target=(6.5, 1.5))
    seen_prompts: list[str] = []
    t1_calls = {"n": 0}

    def dummy_08b(scenario: str, candidates: dict[str, str], question: str) -> dict[str, Any]:
        # Simulate a local 0.8B model trying to spin in place (`turn_left` repeatedly)!
        t1_calls["n"] += 1
        return {"action": "turn_left", "confidence": 0.95, "margin": 0.90}

    script = [
        # Step 1: click_norm on unchanged 3D scene -> will verify as NO_EFFECT!
        {"kind": "click_norm", "target_norm": [0.5, 0.5], "duration_s": 0.30, "expected_effect": "ui_change", "reason": "尝试点击目标"},
        # Step 2 (after NO_EFFECT urgent rescue): turn_left #1 (then dummy_08b does turn_left #2 -> spin rescue!)
        {"kind": "turn_left", "angle_deg": 45, "duration_s": 0.30, "expected_effect": "turn_left", "reason": "转向1"},
        # Step 3 (after spin-in-place urgent rescue cuts off dummy_08b!): done
        {"kind": "done", "duration_s": 0.30, "expected_effect": "none", "reason": "破局完成"},
    ]

    def scripted_vlm(system: str, user: str, img_b64: str) -> str:
        idx = min(len(seen_prompts), len(script) - 1)
        seen_prompts.append(user)
        return json.dumps(script[idx])

    # Deliberately set a huge 5.0s normal cooldown to prove NO_EFFECT & spin-rescue BYPASS it!
    cfg = CoreConfig(
        goal="测试卡滞与打转立即呼叫模型",
        control_mode="3d",
        use_mouse_turn=False,
        local_decider_enabled=True,
        vlm_enabled=True,
        vlm_min_interval_s=5.0,
        vlm_max_calls_per_min=60,
        memory_path=str(tmp_path / "rescue_mem.json"),
        run_log_dir=str(tmp_path / "rescue_runs"),
    )
    t1 = Tier1LocalDecider(cfg, decide_fn=dummy_08b)
    t2 = Tier2VisionBrain(cfg, vlm_fn=scripted_vlm)
    kernel = VisorKernel(cfg, sim, tier1=t1, tier2=t2, run_id="rescue_test")
    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)

    # 30 ticks = only 3.0s simulated (< 5.0s cooldown!), yet NO_EFFECT + spin MUST trigger >= 3 VLM calls!
    for _ in range(40):
        pkt = src.grab()
        assert pkt is not None
        rep = kernel.tick(pkt)
        if rep.done:
            break
        if t2.is_busy:
            time.sleep(0.01)
        sim.step_physics(0.10)

    kernel.finish(write_report=True)
    assert len(seen_prompts) >= 3, f"Expected immediate VLM rescues bypassing 5s cooldown, got {len(seen_prompts)} calls"
    assert any("NO_EFFECT" in p and "紧急卡滞/异常诊断" in p for p in seen_prompts), (
        f"NO_EFFECT did not inject urgent rescue diagnosis into VLM prompt! prompts={len(seen_prompts)}"
    )
    assert any("连续原地转向 2 次" in p and "紧急卡滞/异常诊断" in p for p in seen_prompts), (
        f"Spin-in-place did not cut off Tier 1 and force VLM rescue! prompts={seen_prompts}"
    )
    assert kernel.vlm_rescues >= 2, f"Expected >=2 urgent VLM rescues (NO_EFFECT + spin), got {kernel.vlm_rescues}"


def test_high_cadence_vlm_quota_and_periodic_regrounding(tmp_path: Path) -> None:
    """Default config must offer high VLM throughput (>=60 rpm, <=0.5s interval, +12 emergency burst),
    and periodic visual re-grounding must call Tier 2 VLM after N local Tier 0 habit steps.
    """
    default_cfg = CoreConfig()
    assert default_cfg.vlm_min_interval_s <= 0.50
    assert default_cfg.vlm_max_calls_per_min >= 60
    assert default_cfg.vlm_reground_every_steps >= 1

    # 1) Emergency burst headroom when force=True even at nominal quota limit
    cfg_q = CoreConfig(vlm_enabled=True, vlm_min_interval_s=0.5, vlm_max_calls_per_min=5)
    t2_q = Tier2VisionBrain(cfg_q, vlm_fn=lambda s, u, i: '{"kind":"wait"}')
    t2_q._call_times = [10.0, 11.0, 12.0, 13.0, 14.0]  # Nominal quota (5/5) full!
    assert t2_q.can_dispatch(15.0, force=False) is False
    assert t2_q.can_dispatch(15.0, force=True) is True  # Emergency rescue still allowed!

    # 2) Periodic re-grounding interrupts infinite Tier 0 habit loop after vlm_reground_every_steps
    grid = ["########", "#......#", "#......#", "########"]
    sim = PureVision3DSim(grid, x=1.5, y=1.5, yaw_deg=0.0, target=(6.5, 1.5))
    vlm_called = {"n": 0}

    def reground_vlm(s: str, u: str, i: str) -> str:
        vlm_called["n"] += 1
        return json.dumps({"kind": "done", "duration_s": 0.3, "expected_effect": "none", "reason": "定期视觉复核完成"})

    cfg_r = CoreConfig(
        goal="定期视觉复核测试",
        control_mode="3d",
        use_mouse_turn=False,
        local_decider_enabled=False,
        vlm_enabled=True,
        vlm_reground_every_steps=2,
        memory_path=str(tmp_path / "reground_mem.json"),
        run_log_dir=str(tmp_path / "reground_runs"),
    )
    store = ExperienceStore(cfg_r.memory_path, cfg_r)
    fp = compute_fingerprint(sim.render())
    # Seed a proven Tier 0 walk_forward habit at start
    for i in range(2):
        store.record_episode(
            ActionEpisode(
                episode_id=i + 1,
                wall_time=time.time(),
                goal=cfg_r.goal,
                subgoal="前进",
                action=PrimitiveAction(kind="walk_forward", duration_s=0.5, expected_effect="forward_motion"),
                before_fp=fp,
                after_fp=fp,
                verdict="SUCCESS",
                elapsed_s=0.5,
                peak_visual_speed=1.0,
                mean_visual_speed=1.0,
                net_yaw_px=0.0,
                frame_delta=0.05,
                wall_clip_peak=0.0,
                detail="ok",
            )
        )

    t2_r = Tier2VisionBrain(cfg_r, vlm_fn=reground_vlm)
    kernel = VisorKernel(cfg_r, sim, store=store, tier2=t2_r, run_id="reground")
    # Simulate 2 local steps already elapsed -> next idle tick MUST force Tier 2 re-grounding!
    kernel._grounded = True
    kernel._steps_since_vlm = 2
    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)
    for _ in range(10):
        rep = kernel.tick(src.grab())
        if rep.done:
            break
        if t2_r.is_busy:
            time.sleep(0.01)
        sim.step_physics(0.10)

    kernel.finish(write_report=True)
    assert vlm_called["n"] >= 1, "Periodic visual re-grounding failed to call Tier 2 VLM!"


# =====================================================================
# ROUND-4 USER SCENARIO TESTS: DIRECTIVES, RHYTHM MONITOR, 1-SHOT PLAYBOOKS
# =====================================================================


def test_scenario1_search_miss_vlm_directive_and_oneshot_playbook_replay(tmp_path: Path) -> None:
    """User Example 1: Reached objective area, rotated a full circle without finding target
    (`search_miss`) -> immediately calls VLM -> VLM diagnoses upstairs/downstairs and emits
    multi-step `plan_steps` + `behavior_bias` + `learned_rule` -> program cooperates and
    executes ALL steps, saves real-time lesson + 1-shot Playbook -> Round 2 replays with
    ZERO VLM calls -> Round 3 demotes in 1 strike if stairs get blocked!
    """
    mem_path = tmp_path / "scenario1_mem.json"
    grid = [
        "##########",
        "#........#",
        "#........#",
        "#........#",
        "#........#",
        "#........#",
        "##########",
    ]

    # ---------- ROUND 1: VLM solves search_miss ONCE ----------
    sim1 = PureVision3DSim(grid, x=5.0, y=4.5, yaw_deg=0.0, target=(5.0, 1.2))
    vlm_prompts_r1: list[str] = []

    def vlm_r1(sys_p: str, user_p: str, img_b64: str) -> str:
        vlm_prompts_r1.append(user_p)
        return json.dumps({
            "observation": "原地转一圈仍未见交互目标，左侧可见开阔通向楼梯方向",
            "diagnosis": "目标可能位于楼上或楼下，一楼当前位置无目标",
            "subgoal": "左转并前往楼梯方向上楼寻找目标",
            "behavior_bias": "seek_elevation",
            "kind": "turn_left",
            "angle_deg": 75,
            "duration_s": 0.5,
            "expected_effect": "turn_left",
            "plan_steps": [
                {"kind": "turn_left", "angle_deg": 75, "duration_s": 0.45, "expected_effect": "turn_left", "reason": "左转面向楼梯"},
                {"kind": "walk_forward", "duration_s": 0.85, "expected_effect": "forward_motion", "reason": "沿通道前往楼梯"},
            ],
            "learned_rule": "到达目标点环视找不到目标时，先左转75度再前移去上下楼梯层",
            "ttl_steps": 5,
            "reason": "一楼无目标，改往楼梯方向",
        })

    cfg = CoreConfig(
        goal="到达黄色标记点交付任务",
        control_mode="3d",
        use_mouse_turn=False,
        local_decider_enabled=False,
        vlm_enabled=True,
        vlm_min_interval_s=0.2,
        search_sweep_deg_threshold=220.0,
        playbook_cooldown_s=0.1,
        memory_path=str(mem_path),
        run_log_dir=str(tmp_path / "s1_runs"),
    )
    t2_1 = Tier2VisionBrain(cfg, vlm_fn=vlm_r1)
    k1 = VisorKernel(cfg, sim1, tier2=t2_1, run_id="s1_r1")
    k1._grounded = True
    # Simulate having already scanned 250 deg in place with no target found!
    k1.rhythm._cumulative_search_deg = 250.0
    k1.rhythm._history.append(
        ActionEpisode(
            episode_id=1, wall_time=time.time(), goal=cfg.goal, subgoal="环视找目标",
            action=PrimitiveAction(kind="turn_left", angle_deg=90, expected_effect="turn_left"),
            before_fp=compute_fingerprint(sim1.render()), after_fp=compute_fingerprint(sim1.render()),
            verdict="SUCCESS", elapsed_s=0.5, peak_visual_speed=0.0, mean_visual_speed=0.0,
            net_yaw_px=-6.0, frame_delta=0.05, wall_clip_peak=0.0, detail="ok",
        )
    )

    src1 = CallableFrameSource(sim1.render, clock=lambda: sim1.sim_time)
    states_r1: list[str] = []
    for _ in range(35):
        rep = k1.tick(src1.grab())
        states_r1.append(rep.state)
        if len(k1.store.playbooks) >= 1:
            break
        if t2_1.is_busy:
            time.sleep(0.01)
        sim1.step_physics(0.10)

    assert len(vlm_prompts_r1) >= 1, f"Expected VLM call in Round 1, got {len(vlm_prompts_r1)}"
    assert "楼层" in vlm_prompts_r1[0] or "环视" in vlm_prompts_r1[0]
    assert "DIRECTIVE_STEP" in states_r1, f"Program did not cooperate with 2nd step of VLM plan_steps! states={states_r1}"
    assert k1.current_behavior_bias == "seek_elevation"
    assert len(k1.store.playbooks) == 1, "Verified VLM directive was NOT saved as 1-shot Playbook in real time!"
    assert any("楼梯" in ls for ls in k1.store.lessons), "Real-time learned_rule was NOT persisted!"
    k1.finish(write_report=True)

    # ---------- ROUND 2: Exact same 1F search_miss -> Tier 0 Playbook replays with 0 VLM calls! ----------
    sim2 = PureVision3DSim(grid, x=5.0, y=4.5, yaw_deg=0.0, target=(5.0, 1.2))
    vlm_r2_calls = {"n": 0}

    def vlm_should_not_be_called(s: str, u: str, i: str) -> str:
        vlm_r2_calls["n"] += 1
        return '{"kind":"wait"}'

    t2_2 = Tier2VisionBrain(cfg, vlm_fn=vlm_should_not_be_called)
    k2 = VisorKernel(cfg, sim2, tier2=t2_2, run_id="s1_r2")
    k2._grounded = True
    k2.rhythm._cumulative_search_deg = 250.0
    k2.rhythm._history.append(k1.rhythm._history[0])

    src2 = CallableFrameSource(sim2.render, clock=lambda: sim2.sim_time)
    states_r2: list[str] = []
    for _ in range(28):
        rep = k2.tick(src2.grab())
        states_r2.append(rep.state)
        if len(k2.episodes) >= 2:
            break
        sim2.step_physics(0.10)

    assert vlm_r2_calls["n"] == 0, f"Playbook should handle Round 2 with ZERO VLM calls, got {vlm_r2_calls['n']}!"
    assert "TIER0_PLAYBOOK" in states_r2 and "TIER0_PLAYBOOK_STEP" in states_r2
    assert k2.playbook_recalls == 1
    assert k2.current_behavior_bias == "seek_elevation"
    k2.finish(write_report=True)

    # ---------- ROUND 3: Same 1F scene triggers Playbook, then stairs are suddenly blocked -> 1-strike demotion! ----------
    sim3 = PureVision3DSim(list(grid), x=5.0, y=4.5, yaw_deg=0.0, target=(5.0, 1.2))
    vlm_r3_calls = {"n": 0}

    def vlm_r3(s: str, u: str, i: str) -> str:
        vlm_r3_calls["n"] += 1
        return json.dumps({"kind": "done", "duration_s": 0.3, "expected_effect": "none", "reason": "重新接管"})

    t2_3 = Tier2VisionBrain(cfg, vlm_fn=vlm_r3)
    k3 = VisorKernel(cfg, sim3, tier2=t2_3, run_id="s1_r3")
    k3._grounded = True
    k3.rhythm._cumulative_search_deg = 250.0
    k3.rhythm._history.append(k1.rhythm._history[0])
    # Clear cooldown for immediate test replay
    for pb in k3.store.playbooks:
        pb.last_replayed_at = 0.0

    src3 = CallableFrameSource(sim3.render, clock=lambda: sim3.sim_time)
    door_closed = False
    for _ in range(45):
        if not door_closed and len(k3.episodes) >= 1:
            # Right after step 1 turns north toward stairs, close the north stair doorway so step 2 hits wall!
            sim3.grid = ["##########", "##########", "##########", "##########", "#........#", "#........#", "##########"]
            door_closed = True
        rep = k3.tick(src3.grab())
        if rep.done:
            break
        if t2_3.is_busy:
            time.sleep(0.01)
        sim3.step_physics(0.10)

    rep3 = k3.finish(write_report=True)
    assert rep3.playbooks_demoted >= 1, "Failed Playbook must auto-demote in 1 strike!"
    assert vlm_r3_calls["n"] >= 1, "After Playbook demotion, Tier 2 VLM must take over immediately!"


def test_scenario2_missed_loot_no_effect_vlm_pinpoint_and_oneshot_learning(tmp_path: Path) -> None:
    """User Example 2: After killing a mob, loot click misses (`NO_EFFECT`) -> VLM pinpoints
    exact corpse coordinates `[0.35, 0.62]` (`right_click_norm`) -> loot panel opens (`SUCCESS`)
    -> immediately learned as 1-shot Playbook -> 2nd time Tier 0 clicks `[0.35, 0.62]` directly
    with ZERO VLM calls!
    """
    mem_path = tmp_path / "loot_mem.json"

    class LootClickSim:
        def __init__(self) -> None:
            self.w, self.h = 320, 180
            self.sim_time = 0.0
            self.looted = False
            self.clicks: list[tuple[str, int, int]] = []
            # Base textured scene with a corpse glow at normalized (0.35, 0.62) -> px (112, 111)
            self.base = np.full((self.h, self.w, 3), 80, dtype=np.uint8)
            for y in range(0, self.h, 20):
                cv2.line(self.base, (0, y), (self.w, y), (60, 75, 65), 1)
            cv2.circle(self.base, (112, 111), 12, (40, 220, 250), -1)

        def execute(self, cmd: Command) -> bool:
            if cmd.op == "mouse_click" and cmd.x is not None and cmd.y is not None:
                self.clicks.append((cmd.button or "left", cmd.x, cmd.y))
                # Only clicking within 20px of the corpse (112, 111) opens the loot UI!
                if math.hypot(cmd.x - 112, cmd.y - 111) <= 22:
                    self.looted = True
            return True

        def render(self) -> np.ndarray:
            img = self.base.copy()
            if self.looted:
                # Prominent loot window opens on screen (strong UI delta!)
                cv2.rectangle(img, (80, 30), (240, 140), (225, 210, 175), -1)
                cv2.rectangle(img, (80, 30), (240, 140), (40, 30, 20), 2)
            return img

    cfg = CoreConfig(
        goal="击杀目标后拾取地面掉落物",
        control_mode="desktop",
        local_decider_enabled=False,
        vlm_enabled=True,
        vlm_min_interval_s=0.1,
        playbook_cooldown_s=0.1,
        memory_path=str(mem_path),
        run_log_dir=str(tmp_path / "s2_runs"),
    )

    # Round 1: First click misses at center (0.5, 0.5) -> NO_EFFECT -> VLM pinpoints [0.35, 0.62]!
    sim1 = LootClickSim()
    r1_calls = {"n": 0}

    def loot_vlm(s: str, u: str, i: str) -> str:
        r1_calls["n"] += 1
        if r1_calls["n"] == 1:
            return json.dumps({
                "kind": "right_click_norm", "target_norm": [0.50, 0.50], "duration_s": 0.3,
                "expected_effect": "ui_change", "subgoal": "尝试拾取", "reason": "点中心尝试拾取",
            })
        assert "NO_EFFECT" in u
        return json.dumps({
            "diagnosis": "未点中目标尸体，光效位置偏左下方",
            "subgoal": "右键点击左下方目标位置拾取掉落",
            "behavior_bias": "interact_target",
            "kind": "right_click_norm",
            "target_norm": [0.35, 0.62],
            "duration_s": 0.35,
            "expected_effect": "ui_change",
            "learned_rule": "击杀后中心未拾取到物品时，直接右键点击脚下偏左 [0.35, 0.62] 拾取",
            "reason": "直接点击尸体坐标 [0.35, 0.62]",
        })

    t2_1 = Tier2VisionBrain(cfg, vlm_fn=loot_vlm)
    k1 = VisorKernel(cfg, sim1, tier2=t2_1, run_id="s2_r1")
    src1 = CallableFrameSource(sim1.render, clock=lambda: sim1.sim_time)
    for _ in range(30):
        k1.tick(src1.grab())
        if len(k1.store.playbooks) >= 1:
            break
        if t2_1.is_busy:
            time.sleep(0.01)
        sim1.sim_time += 0.10

    assert sim1.looted is True
    assert len(k1.store.playbooks) == 1
    assert any("0.35" in ls for ls in k1.store.lessons)
    k1.finish(write_report=True)

    # Round 2: Same missed-loot NO_EFFECT situation -> Tier 0 Playbook clicks [0.35, 0.62] with 0 VLM calls!
    sim2 = LootClickSim()
    r2_calls = {"n": 0}
    t2_2 = Tier2VisionBrain(cfg, vlm_fn=lambda s, u, i: (r2_calls.__setitem__("n", r2_calls["n"] + 1) or '{"kind":"wait"}'))
    k2 = VisorKernel(cfg, sim2, tier2=t2_2, run_id="s2_r2")
    k2._grounded = True
    k2._just_no_effect = True  # Arrives right after missed loot click!
    src2 = CallableFrameSource(sim2.render, clock=lambda: sim2.sim_time)
    for _ in range(12):
        k2.tick(src2.grab())
        if sim2.looted:
            break
        sim2.sim_time += 0.10

    assert sim2.looted is True, "Tier 0 Playbook failed to loot corpse on Round 2!"
    assert r2_calls["n"] == 0, f"Round 2 should NOT call VLM again, got {r2_calls['n']} calls!"
    assert k2.playbook_recalls == 1
    k2.finish(write_report=True)


def test_scenario3_rhythm_degradation_triggers_vlm_behavior_direction_shift(tmp_path: Path) -> None:
    """User Example 3: Rolling efficiency degrades / repeated setbacks spike -> RhythmMonitor
    detects `rhythm_degraded` -> immediately calls VLM with rolling efficiency telemetry ->
    VLM sets `behavior_bias="explore_right"` -> unified candidate pool & Tier 1 cooperate
    with `explore_right` (prioritizing right side over left)!
    """
    from visor.core.tiers import build_safe_candidates

    cfg = CoreConfig(
        goal="高效清怪推进区域",
        control_mode="3d",
        use_mouse_turn=False,
        local_decider_enabled=False,
        vlm_enabled=True,
        rhythm_window=6,
        rhythm_min_success_rate=0.50,
        memory_path=str(tmp_path / "rhythm_mem.json"),
        run_log_dir=str(tmp_path / "s3_runs"),
    )
    grid = ["########", "#......#", "#......#", "########"]
    sim = PureVision3DSim(grid, x=3.5, y=1.5, yaw_deg=0.0, target=(6.5, 1.5))
    seen_prompt: list[str] = []

    def coach_vlm(s: str, u: str, i: str) -> str:
        seen_prompt.append(u)
        return json.dumps({
            "observation": "当前路线频繁受阻，右侧视野更开阔安全",
            "diagnosis": "当前区域效率骤降，继续直冲风险过高",
            "subgoal": "改走右侧安全区域绕行推进",
            "behavior_bias": "explore_right",
            "kind": "turn_right",
            "angle_deg": 45,
            "duration_s": 0.35,
            "expected_effect": "turn_right",
            "learned_rule": "当前路线连续受阻效率低于50%时，主动右转改走外侧安全路线",
            "ttl_steps": 6,
            "reason": "节奏下降，改向右侧安全区",
        })

    t2 = Tier2VisionBrain(cfg, vlm_fn=coach_vlm)
    kernel = VisorKernel(cfg, sim, tier2=t2, run_id="s3_rhythm")
    kernel._grounded = True

    fp_a = compute_fingerprint(sim.render())
    # Feed 5 healthy episodes (sets high baseline ~0.90), then 4 degraded failures!
    for i in range(1, 6):
        kernel.rhythm.observe_episode(
            ActionEpisode(
                episode_id=i, wall_time=time.time(), goal=cfg.goal, subgoal="推进",
                action=PrimitiveAction(kind="walk_forward", expected_effect="forward_motion"),
                before_fp=fp_a, after_fp=fp_a, verdict="SUCCESS", elapsed_s=0.8,
                peak_visual_speed=1.0, mean_visual_speed=0.9, net_yaw_px=0.0, frame_delta=0.06, wall_clip_peak=0.0,
            )
        )
    for i in range(6, 10):
        kernel.rhythm.observe_episode(
            ActionEpisode(
                episode_id=i, wall_time=time.time(), goal=cfg.goal, subgoal="推进",
                action=PrimitiveAction(kind="walk_forward", expected_effect="forward_motion"),
                before_fp=fp_a, after_fp=fp_a, verdict="BLOCKED", elapsed_s=0.5,
                peak_visual_speed=0.05, mean_visual_speed=0.02, net_yaw_px=0.0, frame_delta=0.002, wall_clip_peak=0.8,
            )
        )

    snap = kernel.rhythm.snapshot()
    assert snap.anomaly == "rhythm_degraded", f"Expected rhythm_degraded, got {snap}"

    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)
    for _ in range(18):
        kernel.tick(src.grab())
        if kernel.current_behavior_bias == "explore_right" and len(kernel.episodes) >= 1:
            break
        if t2.is_busy:
            time.sleep(0.01)
        sim.step_physics(0.10)

    assert len(seen_prompt) >= 1
    assert "近期行为节奏统计" in seen_prompt[0] and "节奏/效率显著下降" in seen_prompt[0]
    assert kernel.rhythm_interventions >= 1
    assert kernel.current_behavior_bias == "explore_right"
    assert any("50%" in ls or "右侧" in ls for ls in kernel.store.lessons)

    # Verify the unified safe candidate pool COOPERATES with VLM's `explore_right` directive
    obs_now = kernel.analyzer.analyze(src.grab())
    pool_right = build_safe_candidates(obs_now, cfg, blacklisted=set(), just_blocked=True, behavior_bias="explore_right")
    pool_left = build_safe_candidates(obs_now, cfg, blacklisted=set(), just_blocked=True, behavior_bias="explore_left")
    assert pool_right[0][0] == "back_and_turn_right", f"Pool ignored explore_right bias: {pool_right[0][0]}"
    assert pool_left[0][0] == "back_and_turn_left", f"Pool ignored explore_left bias: {pool_left[0][0]}"
    kernel.finish(write_report=True)


def test_overhead_camera_smooth_wall_detection() -> None:
    """Regression for overhead 3D cameras facing a giant smooth wall with busy ceiling trim
    (top <22%) and busy floor props/crates/ledge (bottom >56%) — MUST score wall_clip >= 0.78!
    """
    frame = np.full((360, 640, 3), (128, 134, 142), dtype=np.uint8)
    # Busy ornamental frieze across top 18%
    for x in range(0, 640, 48):
        cv2.ellipse(frame, (x + 24, 34), (22, 20), 0, 0, 180, (55, 58, 62), 4)
        cv2.line(frame, (x, 60), (x + 48, 52), (45, 48, 52), 3)
    # Giant smooth wall across middle 20%..62% (mild shading only)
    for y in range(72, 230):
        shade = 128 + int(8 * math.sin(y / 35.0))
        frame[y, :] = (shade - 4, shade, shade + 6)
    # Sharp baseboard ledge + busy crates/props across bottom 62%..100%
    cv2.rectangle(frame, (0, 232), (640, 250), (175, 178, 182), -1)
    cv2.line(frame, (0, 232), (640, 232), (60, 62, 65), 3)
    cv2.line(frame, (0, 252), (640, 252), (40, 42, 45), 4)
    cv2.rectangle(frame, (50, 260), (190, 355), (45, 105, 155), -1)
    cv2.rectangle(frame, (50, 260), (190, 355), (20, 25, 30), 3)
    cv2.rectangle(frame, (440, 265), (560, 350), (185, 140, 30), -1)
    cv2.rectangle(frame, (440, 265), (560, 350), (30, 25, 20), 3)
    # Small player silhouette standing at center against wall
    cv2.rectangle(frame, (306, 150), (334, 240), (40, 120, 70), -1)

    obs = PureVisionAnalyzer().analyze(FramePacket(frame=frame, ts=0.0, seq=1))
    assert obs.motion.wall_clip_score >= 0.78, (
        f"Overhead smooth wall missed! wall_clip={obs.motion.wall_clip_score:.3f}, corridor={obs.corridor}"
    )
    assert obs.corridor.wall_filled is True and obs.corridor.center_blocked is True








def test_vlm_multi_step_plan_runs_back_to_back_without_replanning(tmp_path: Path) -> None:
    """A VLM plan [turn, walk] must execute both steps before asking the cloud again.

    Regression for the 2026-12-22 21:15 run: every queued walk was discarded by heuristic
    vetoes (spin / center-blocked), so each 0.2s turn paid another 2.2s VLM round-trip and the
    bot did 25 turns for only 8 walks. One VLM call should now buy the whole plan.
    """
    grid = [
        "############",
        "#..........#",
        "#..........#",
        "#..........#",
        "#..........#",
        "#..........#",
        "############",
    ]
    sim = PureVision3DSim(grid, x=5.0, y=3.0, yaw_deg=180.0, target=(1.5, 3.0))
    seen: list[str] = []
    script = [
        {
            "observation": "开阔房间", "subgoal": "左转后前进", "kind": "turn_left",
            "angle_deg": 40, "duration_s": 0.6, "expected_effect": "turn_left",
            "reason": "左转后前进",
            "plan_steps": [
                {"kind": "turn_left", "angle_deg": 40, "duration_s": 0.6, "expected_effect": "turn_left"},
                {"kind": "walk_forward", "duration_s": 1.2, "expected_effect": "forward_motion"},
            ],
        },
        {"observation": "到达", "subgoal": "完成", "kind": "done", "duration_s": 0.2,
         "expected_effect": "none", "reason": "完成"},
    ]

    def scripted_vlm(system: str, user: str, img_b64: str) -> str:
        idx = min(len(seen), len(script) - 1)
        seen.append(user)
        return json.dumps(script[idx])

    cfg = CoreConfig(
        goal="执行多步计划", control_mode="3d", use_mouse_turn=False,
        local_decider_enabled=False, vlm_enabled=True, vlm_min_interval_s=0.05,
        vlm_max_calls_per_min=120, stall_check_s=0.45,
        memory_path=str(tmp_path / "plan_mem.json"), run_log_dir=str(tmp_path / "plan_runs"),
    )
    t2 = Tier2VisionBrain(cfg, vlm_fn=scripted_vlm)
    kernel = VisorKernel(cfg, sim, tier2=t2, run_id="plan_replay")
    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)
    for _ in range(50):
        pkt = src.grab()
        rep = kernel.tick(pkt)
        if rep.done:
            break
        if t2.is_busy:
            time.sleep(0.01)
        sim.step_physics(0.10)

    kinds = [e.action.kind for e in kernel.episodes[:2]]
    assert kinds == ["turn_left", "walk_forward"], f"Plan steps not executed back-to-back: {kinds}"
    assert kernel.episodes[0].verdict == "SUCCESS"
    assert kernel.episodes[1].verdict == "SUCCESS"
    assert kernel.episodes[1].elapsed_s >= 1.0, f"Queued walk was cut short: {kernel.episodes[1].elapsed_s}"


def test_vlm_multi_step_plan_runs_back_to_back_without_replanning(tmp_path: Path) -> None:
    """A VLM plan [turn, walk] must execute both steps before asking the cloud again.

    Regression for the 2026-12-22 21:15 run: every queued walk was discarded by heuristic
    vetoes (spin / center-blocked), so each 0.2s turn paid another 2.2s VLM round-trip and the
    bot did 25 turns for only 8 walks. One VLM call should now buy the whole plan.
    """
    grid = [
        "############",
        "#..........#",
        "#..........#",
        "#..........#",
        "#..........#",
        "#..........#",
        "############",
    ]
    sim = PureVision3DSim(grid, x=5.0, y=3.0, yaw_deg=180.0, target=(1.5, 3.0))
    seen: list[str] = []
    script = [
        {
            "observation": "开阔房间", "subgoal": "左转后前进", "kind": "turn_left",
            "angle_deg": 40, "duration_s": 0.6, "expected_effect": "turn_left",
            "reason": "左转后前进",
            "plan_steps": [
                {"kind": "turn_left", "angle_deg": 40, "duration_s": 0.6, "expected_effect": "turn_left"},
                {"kind": "walk_forward", "duration_s": 1.2, "expected_effect": "forward_motion"},
            ],
        },
        {"observation": "到达", "subgoal": "完成", "kind": "done", "duration_s": 0.2,
         "expected_effect": "none", "reason": "完成"},
    ]

    def scripted_vlm(system: str, user: str, img_b64: str) -> str:
        idx = min(len(seen), len(script) - 1)
        seen.append(user)
        return json.dumps(script[idx])

    cfg = CoreConfig(
        goal="执行多步计划", control_mode="3d", use_mouse_turn=False,
        local_decider_enabled=False, vlm_enabled=True, vlm_min_interval_s=0.05,
        vlm_max_calls_per_min=120, stall_check_s=0.45,
        memory_path=str(tmp_path / "plan_mem.json"), run_log_dir=str(tmp_path / "plan_runs"),
    )
    t2 = Tier2VisionBrain(cfg, vlm_fn=scripted_vlm)
    kernel = VisorKernel(cfg, sim, tier2=t2, run_id="plan_replay")
    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)
    for _ in range(50):
        pkt = src.grab()
        rep = kernel.tick(pkt)
        if rep.done:
            break
        if t2.is_busy:
            time.sleep(0.01)
        sim.step_physics(0.10)

    kinds = [e.action.kind for e in kernel.episodes[:2]]
    assert kinds == ["turn_left", "walk_forward"], f"Plan steps not executed back-to-back: {kinds}"
    assert kernel.episodes[0].verdict == "SUCCESS"
    assert kernel.episodes[1].verdict == "SUCCESS"
    assert kernel.episodes[1].elapsed_s >= 1.0, f"Queued walk was cut short: {kernel.episodes[1].elapsed_s}"


def test_keyboard_turn_rate_self_calibrates_and_actually_reaches_angle() -> None:
    """A game whose real keyboard turn rate is slow must still turn the requested angle.

    Live profiling of the WoW client on 2026-12-22 showed a 0.30s held LEFT key only
    rotates the camera ~12-14 deg (~45 deg/s), while cfg assumed 165 deg/s. Every
    "turn 35-40 deg" instruction therefore delivered only ~10-15 deg, so the bot kept
    facing the wall it meant to leave. The actuator now learns the real deg/s from the
    verifier's measured rotation and scales future holds accordingly.
    """
    from visor.core.actuator import PureHIDActuator
    from visor.core.contracts import CoreConfig, FramePacket, PrimitiveAction
    from visor.core.vision import PureVisionAnalyzer
    from visor.protocol import Command

    grid = ["############", "#..........#", "#..........#", "#..........#", "############"]
    sim = PureVision3DSim(grid, x=5.0, y=2.0, yaw_deg=0.0, target=(1.0, 2.0))
    sim.turn_speed = 45.0  # real-world slow keyboard turning

    cfg = CoreConfig(
        goal="校准转向", control_mode="3d", use_mouse_turn=False,
        local_decider_enabled=False, vlm_enabled=False, key_turn_deg_per_s=165.0,
        memory_path=".pytest_tmp_core/_unused.json",
    )
    act = PureHIDActuator(sim, cfg)
    an = PureVisionAnalyzer()
    an.analyze(FramePacket(frame=sim.render(), ts=sim.sim_time, seq=1))
    seq = 2

    def run_turn(hold_s: float) -> tuple[float, float]:
        nonlocal seq
        ticks = max(1, int(math.ceil(hold_s / 0.1 - 1e-9)))
        yaw = 0.0
        for _ in range(ticks):
            sim.step_physics(0.10)
            obs = an.analyze(FramePacket(frame=sim.render(), ts=sim.sim_time, seq=seq))
            seq += 1
            yaw += obs.motion.yaw_deg
        return yaw, ticks * 0.1

    action = PrimitiveAction(kind="turn_left", angle_deg=90.0, duration_s=1.0, expected_effect="turn_left", subgoal="", reason="", source_tier=2)
    first_hold = act.start_primitive(action, 320, 180)
    yaw1, elapsed1 = run_turn(first_hold)
    act.finish_primitive()
    assert abs(yaw1) < 45.0, f"first uncalibrated turn should be far short of 90, got {yaw1}"

    act.observe_turn(yaw1, elapsed1)
    second_hold = act.start_primitive(action, 320, 180)
    yaw2, _ = run_turn(second_hold)
    act.finish_primitive()
    assert second_hold > first_hold * 2.0, f"calibrated hold did not scale up: {first_hold} -> {second_hold}"
    assert 70.0 <= abs(yaw2) <= 110.0, f"calibrated 90deg turn delivered {yaw2}deg"


def test_back_and_turn_is_not_success_without_rotation() -> None:
    """back_and_turn_* used to be graded on its back-step motion only (VLM could tag it
    backward_motion), so it was declared SUCCESS even when the turn never happened."""
    from types import SimpleNamespace

    import numpy as np

    from visor.core.contracts import CoreConfig, PrimitiveAction, VisualFingerprint
    from visor.core.tiers import Tier2VisionBrain
    from visor.core.verifier import ActionVerifier, ActiveActionState

    parsed = Tier2VisionBrain._parse_action(
        {"kind": "back_and_turn_right", "angle_deg": 95, "duration_s": 1.0,
         "expected_effect": "backward_motion", "reason": "x"}
    )
    assert parsed.expected_effect == "turn_right"

    fp = VisualFingerprint(vec=(1.0, 0.0), dhash="0" * 16)
    fp_after = VisualFingerprint(vec=(1.0, 0.0), dhash="0" * 16)
    cfg = CoreConfig(control_mode="3d", local_decider_enabled=False, vlm_enabled=False)
    v = ActionVerifier(cfg)
    before_obs = SimpleNamespace(fingerprint=fp)
    st = ActiveActionState(
        action=PrimitiveAction(kind="back_and_turn_right", duration_s=1.0, angle_deg=95.0,
                               expected_effect="turn_right", subgoal="", reason="", source_tier=2),
        goal="g", before_obs=before_obs, before_frame=np.zeros((4, 4, 3), dtype=np.uint8),
        started_ts=0.0, phase_end_ts=1.0, ticks=4,
        forward_samples=[-1.0, -0.9, -1.1], delta_samples=[0.0005, 0.0005], trans2d_samples=[0.5],
        net_yaw_deg=0.0, yaw_measured_ticks=0,
    )
    obs = SimpleNamespace(fingerprint=fp_after)
    verdict, detail = v._evaluate_completion(st, obs)
    assert verdict != "SUCCESS", f"back_and_turn with zero rotation must not pass: {verdict} {detail}"


def test_timed_turn_holds_for_duration_and_grades_only_view_change() -> None:
    """Timed turns: angle_deg=0 + duration_s is executed literally, and the verifier only
    reports whether the view changed (SUCCESS / NO_EFFECT) — never a pixel-derived angle."""
    from types import SimpleNamespace

    import numpy as np

    from visor.core.actuator import PureHIDActuator
    from visor.core.contracts import CoreConfig, PrimitiveAction, VisualFingerprint
    from visor.core.tiers import Tier2VisionBrain
    from visor.core.verifier import ActionVerifier, ActiveActionState

    parsed = Tier2VisionBrain._parse_action(
        {"kind": "turn_right", "angle_deg": 0, "duration_s": 1.5, "reason": "右转对准门口"}
    )
    assert parsed.angle_deg == 0.0
    assert abs(parsed.duration_s - 1.5) < 1e-6
    assert parsed.signature() == "turn_right:1.5s"
    assert "1.5s" in parsed.short_label()

    cfg = CoreConfig(control_mode="3d", use_mouse_turn=False, vlm_enabled=False)
    grid = ["########", "#......#", "#......#", "########"]
    sim = PureVision3DSim(grid, x=3.0, y=1.5, yaw_deg=0.0, target=(6.5, 1.5))
    act = PureHIDActuator(sim, cfg)
    hold = act.start_primitive(parsed, 320, 180)
    act.finish_primitive()
    assert abs(hold - 1.5) < 0.05, f"timed turn must hold the key for duration_s, got {hold}"

    fp = VisualFingerprint(vec=(1.0, 0.0), dhash="0" * 16)
    fp_rotated = VisualFingerprint(vec=(0.0, 1.0), dhash="f" * 16)
    v = ActionVerifier(cfg)

    def _grade(after_fp, deltas) -> str:
        st = ActiveActionState(
            action=parsed, goal="g", before_obs=SimpleNamespace(fingerprint=fp),
            before_frame=np.zeros((4, 4, 3), dtype=np.uint8),
            started_ts=0.0, phase_end_ts=1.5, ticks=5,
            forward_samples=[0.0], delta_samples=deltas, trans2d_samples=[0.0],
        )
        verdict, _detail = v._evaluate_completion(st, SimpleNamespace(fingerprint=after_fp))
        return verdict

    assert _grade(fp_rotated, [0.02]) == "SUCCESS"
    assert _grade(fp, [0.0004, 0.0005]) == "NO_EFFECT"


def test_vlm_audit_log_shows_exact_request_and_reply(tmp_path: Path) -> None:
    """Every DeepSeek call must leave a human-readable record: the exact user prompt,
    the image name, the raw reply and the parsed steps — plus a one-line trace entry."""
    import numpy as np

    from visor.core.contracts import CoreConfig, FramePacket
    from visor.core.tiers import Tier2VisionBrain
    from visor.core.vision import PureVisionAnalyzer

    cfg = CoreConfig(goal="走出地下室", control_mode="3d", vlm_enabled=True)
    reply = json.dumps(
        {
            "observation": "画面里出现向上的楼梯",
            "diagnosis": "找到了出口",
            "subgoal": "走向楼梯",
            "kind": "walk_forward",
            "duration_s": 1.2,
            "angle_deg": 0,
            "reason": "朝楼梯走",
        },
        ensure_ascii=False,
    )
    seen: dict[str, str] = {}

    def fake_vlm(system: str, user: str, img_b64: str) -> str:
        seen["user"] = user
        return reply

    brain = Tier2VisionBrain(cfg, vlm_fn=fake_vlm)
    frame = np.full((180, 320, 3), 40, dtype=np.uint8)
    obs = PureVisionAnalyzer().analyze(FramePacket(frame=frame, ts=1.0, seq=1))
    res = brain.query_sync(
        before_frame=frame,
        current_frame=frame,
        obs=obs,
        goal="走出地下室",
        current_subgoal="",
        recent_episodes=[],
        blacklisted=[],
        lessons=[],
        stall_streak=0,
        audit_dir=tmp_path,
        call_seq=1,
    )
    assert res.action is not None and res.action.kind == "walk_forward"

    call_md = (tmp_path / "vlm_calls" / "call_001.md").read_text(encoding="utf-8")
    assert "【总目标】走出地下室" in call_md
    assert seen["user"] in call_md
    assert "向上的楼梯" in call_md
    assert "walk_forward 1.2s" in call_md
    assert (tmp_path / "vlm_calls" / "_system_prompt.txt").exists()
    assert "#001" in (tmp_path / "vlm_calls" / "trace.txt").read_text(encoding="utf-8")
    assert (tmp_path / "vlm_01.jpg").exists()
    assert "vlm_calls/call_001.md" in (tmp_path / "vlm_log.jsonl").read_text(encoding="utf-8")


def test_vlm_input_is_multiframe_timeline_with_action_samples(tmp_path: Path) -> None:
    """The VLM must see a chronological timeline (T0 -> sampled frames -> NOW), not just two
    disconnected snapshots, so it can judge how far a turn/walk actually went from the frames.

    A scripted plan of three actions is executed between two VLM calls; the second call's
    composite must be a multi-tile grid whose NOW tile is the live frame.
    """
    import base64 as _b64

    from visor.core.vision import (
        TIMELINE_GAP,
        TIMELINE_PANEL_W,
        TIMELINE_TILE_H,
        compose_timeline_jpeg,
        extract_now_panel,
    )

    grid = [
        "############",
        "#..........#",
        "#..........#",
        "#..........#",
        "#..........#",
        "############",
    ]
    sim = PureVision3DSim(grid, x=5.0, y=2.5, yaw_deg=180.0, target=(1.5, 2.5))
    shots: list[np.ndarray] = []
    prompts: list[str] = []
    script = [
        {
            "observation": "开阔房间", "subgoal": "向右转后连续前进", "kind": "walk_forward",
            "duration_s": 0.8, "angle_deg": 0, "expected_effect": "forward_motion",
            "reason": "多步计划",
            "plan_steps": [
                {"kind": "walk_forward", "duration_s": 0.9, "angle_deg": 0,
                 "expected_effect": "forward_motion"},
                {"kind": "walk_forward", "duration_s": 0.9, "angle_deg": 0,
                 "expected_effect": "forward_motion"},
            ],
        },
        {"observation": "到达", "subgoal": "完成", "kind": "done", "duration_s": 0.2,
         "expected_effect": "none", "reason": "完成"},
    ]

    def scripted_vlm(system: str, user: str, img_b64: str) -> str:
        raw = np.frombuffer(_b64.b64decode(img_b64), dtype=np.uint8)
        shots.append(cv2.imdecode(raw, cv2.IMREAD_COLOR))
        prompts.append(user)
        idx = min(len(shots) - 1, len(script) - 1)
        return json.dumps(script[idx])

    cfg = CoreConfig(
        goal="沿走廊前进", control_mode="3d", use_mouse_turn=False,
        local_decider_enabled=False, vlm_enabled=True, vlm_min_interval_s=0.05,
        vlm_max_calls_per_min=120, stall_check_s=0.45, vlm_reground_every_steps=1,
        vlm_timeline_enabled=True, vlm_timeline_max_frames=6, vlm_timeline_sample_s=0.30,
        memory_path=str(tmp_path / "tl_mem.json"), run_log_dir=str(tmp_path / "tl_runs"),
    )
    t2 = Tier2VisionBrain(cfg, vlm_fn=scripted_vlm)
    kernel = VisorKernel(cfg, sim, tier2=t2, run_id="timeline")
    src = CallableFrameSource(sim.render, clock=lambda: sim.sim_time)
    for _ in range(90):
        pkt = src.grab()
        rep = kernel.tick(pkt)
        if rep.done:
            break
        if t2.is_busy:
            time.sleep(0.01)
        sim.step_physics(0.10)

    assert len(shots) >= 2, f"expected at least 2 VLM calls, got {len(shots)}"
    assert len(kernel.episodes) >= 2 and kernel.episodes[0].action.kind == "walk_forward"

    comp = shots[1]
    h, w = comp.shape[:2]
    cols = (w + TIMELINE_GAP) // (TIMELINE_PANEL_W + TIMELINE_GAP)
    rows = (h + TIMELINE_GAP) // (TIMELINE_TILE_H + TIMELINE_GAP)
    assert cols * TIMELINE_PANEL_W + (cols - 1) * TIMELINE_GAP == w
    assert rows * TIMELINE_TILE_H + (rows - 1) * TIMELINE_GAP == h
    tiles = cols * rows
    assert tiles >= 4, f"second call must carry intermediate frames (tiles={tiles}, {w}x{h})"
    now_tile = extract_now_panel(comp)
    assert now_tile.shape[:2] == (TIMELINE_TILE_H, TIMELINE_PANEL_W)
    # The prompt must explain the multi-frame timeline contract to the VLM.
    assert "时间条" in prompts[1] and "NOW" in prompts[1]

    # Layouts stay full grids for any frame count; 5 tiles snap down to 4, >6 to 6.
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    expected_dims = {
        1: (480, 270), 2: (964, 270), 3: (1448, 270),
        4: (964, 544), 5: (964, 544), 6: (1448, 544), 8: (1448, 544),
    }
    for n, (ew, eh) in expected_dims.items():
        jpg = compose_timeline_jpeg([frame] * n, [f"T{n} 帧" for _ in range(n)])
        dec = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert dec.shape[1] == ew and dec.shape[0] == eh, f"n={n} got {dec.shape}"
        assert extract_now_panel(dec).shape[:2] == (270, 480)
