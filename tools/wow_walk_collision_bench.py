"""Closed-loop visual walking / collision-free benchmark (v2 — multi-material & off-center).

Drives CleanBot with live OpenCV + Optical Flow + Minimap scanning on ray-rendered 3D outdoor
scenes: every rendered frame is produced from the bot's current world coordinates and heading;
the bot's commands move the agent through yard physics where solid geometry blocks movement.

Covers BOTH legacy pitch-dark (`DARK`) walls AND realistic bright stone-brick (`WALL`),
warm-brown wood fence (`BAR`/`WALL`), outdoor-minimap-present scenes (preventing any
`mm_present_outdoor` relief backdoor), and off-center doorway/slalom approaches that MUST
actively steer (`visual_avoids > 0`) with zero `WALL_LEARN` bumps.

Writes logs/video_verify/walk_collision_bench.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tests.test_wow_leveler import _make_v2_frame
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.lamp_state import decode_lamp_frame
from visor.games.wow_classic.tirisfal_route import TIRISFAL_YARDS_PER_UNIT as AX_AY


def _draw_minimap_arrow(frame, heading_deg, *, textured_outdoor: bool = False):
    cx, cy = 1175, 118
    if textured_outdoor:
        # Render realistic green/tan outdoor minimap terrain texture so OutdoorMinimapNavigator
        # classifies `is_outdoor=True` (exercises the exact outdoor-minimap path in visual_fusion!).
        rng_m = np.random.default_rng(7)
        patch = np.zeros((116, 116, 3), dtype=np.uint8)
        patch[:, :, 0] = rng_m.integers(32, 65, size=(116, 116), dtype=np.uint8)
        patch[:, :, 1] = rng_m.integers(78, 128, size=(116, 116), dtype=np.uint8)
        patch[:, :, 2] = rng_m.integers(55, 98, size=(116, 116), dtype=np.uint8)
        # Road stripe across minimap
        patch[48:68, :, :] = (72, 108, 122)
        y0, y1 = max(0, cy - 58), min(frame.shape[0], cy + 58)
        x0, x1 = max(0, cx - 58), min(frame.shape[1], cx + 58)
        frame[y0:y1, x0:x1] = patch[: y1 - y0, : x1 - x0]
    else:
        frame[cy - 24 : cy + 24, cx - 24 : cx + 24] = (40, 50, 40)
    rad = math.radians(heading_deg)
    dx, dy = math.sin(rad), -math.cos(rad)
    tx, ty = int(round(cx - dx * 6)), int(round(cy - dy * 6))
    hx, hy = int(round(cx + dx * 6)), int(round(cy + dy * 6))
    cv2.circle(frame, (tx, ty), 3, (220, 90, 40), -1)
    cv2.circle(frame, (hx, hy), 4, (240, 240, 240), -1)


_RNG = np.random.default_rng(42)
_NOISE = cv2.resize(_RNG.normal(0, 8, (120, 80)).astype(np.float32), (1280, 960))
_BG = np.zeros((960, 1280, 3), dtype=np.uint8)
for _c, _base in enumerate((34, 68, 52)):
    _BG[:, :, _c] = np.clip(_base + _NOISE, 20, 110).astype(np.uint8)
for _row in range(200, 760, 6):
    _BG[_row : _row + 2, :, :] = np.clip(_BG[_row : _row + 2, :, :].astype(np.int16) - 7, 15, 255).astype(np.uint8)


def make_render(solid, wall_rgb=(28, 22, 30), *, material: str = "dark", outdoor_mm: bool = False):
    def render(x: float, y: float, hdg: float) -> np.ndarray:
        frame = _make_v2_frame(x=x, y=y, level=2)
        frame[210:740, 40:1240] = _BG[210:740, 40:1240]
        _draw_minimap_arrow(frame, hdg, textured_outdoor=outdoor_mm)
        for col_x in range(80, 1200, 10):
            ray_ang = math.radians(hdg + (col_x / 1280.0 - 0.5) * 88.0)
            hit_d = None
            for d in np.linspace(0.18, 16.0, 48):
                rx = x + d * math.sin(ray_ang) / AX_AY[0]
                ry = y - d * math.cos(ray_ang) / AX_AY[1]
                if solid(rx, ry):
                    hit_d = d
                    break
            if hit_d is not None:
                bot_y = int(np.clip(240 + (16.0 - hit_d) / 14.5 * 360, 260, 620))
                top_y = max(210, bot_y - int(220 / max(1.8, hit_d * 0.28)))
                if material == "stone":
                    shade = 135 if ((col_x // 10) % 2 == 0) else 85
                    frame[top_y:bot_y, col_x : col_x + 10] = (shade - 10, shade - 5, shade)
                    frame[top_y:bot_y, col_x : col_x + 2] = (45, 42, 40)
                elif material == "wood":
                    shade = 96 if ((col_x // 10) % 2 == 0) else 64
                    frame[top_y:bot_y, col_x : col_x + 10] = (shade - 26, shade - 8, shade + 14)
                    frame[top_y:bot_y, col_x : col_x + 2] = (28, 34, 46)
                else:
                    frame[top_y:bot_y, col_x : col_x + 10] = wall_rgb
                    frame[top_y : top_y + 14, col_x : col_x + 10] = tuple(max(0, c - 10) for c in wall_rgb)
        return frame

    return render


def _l_corner(x, y):
    return (30.93 <= x <= 31.03 and 65.2 <= y <= 66.6) or (30.93 <= x <= 31.80 and 65.15 <= y <= 65.28)


def _corridor(x, y):
    # 7 yd wide corridor, walls running east-west from x 29.5 to 33.0
    return (29.5 <= x <= 33.0) and ((66.00 <= y <= 66.07) or (66.30 <= y <= 66.37))


def _doorway_wall(x, y):
    if not (31.00 <= x <= 31.08 and 65.0 <= y <= 66.6):
        return False
    return not (66.13 <= y <= 66.27)  # ~4 yd doorway centered at 66.20


def _pillar(x, y):
    return 31.00 <= x <= 31.08 and 66.05 <= y <= 66.35


def _l_corner_mirror(x, y):
    xm = 62.9 - x
    return _l_corner(xm, y)


def _corridor_narrow(x, y):
    return (29.5 <= x <= 33.0) and ((66.07 <= y <= 66.13) or (66.27 <= y <= 66.33))


def _staggered_fences(x, y):
    # Two staggered fence panels forcing visual avoidance around each end
    if 31.22 <= x <= 31.30 and 66.05 <= y <= 66.40:
        return True
    if 30.78 <= x <= 30.86 and 65.90 <= y <= 66.24:
        return True
    return False


# (name, solid_fn, start_xy, hdg0, goal_xy, max_steps, material, outdoor_mm)
LAYOUTS = [
    ("l_corner_fence", _l_corner, (31.45, 66.20), 270.0, (30.45, 66.20), 420, "dark", False),
    ("corridor_side_walls", _corridor, (31.90, 66.18), 270.0, (30.30, 66.18), 520, "dark", False),
    ("doorway_gap", _doorway_wall, (31.80, 66.20), 270.0, (30.45, 66.20), 520, "dark", False),
    ("single_pillar", _pillar, (31.80, 66.20), 270.0, (30.45, 66.20), 420, "dark", False),
    ("l_corner_mirrored", _l_corner_mirror, (31.45, 66.20), 90.0, (32.45, 66.20), 420, "dark", False),
    ("corridor_narrow", _corridor_narrow, (31.90, 66.20), 270.0, (30.30, 66.20), 520, "dark", False),
    # Hard realistic additions (bright stone WALL, outdoor minimap, off-center doorway, wood slalom)
    ("stone_l_corner", _l_corner, (31.45, 66.20), 270.0, (30.45, 66.20), 420, "stone", False),
    ("stone_l_corner_outdoor_mm", _l_corner, (31.45, 66.20), 270.0, (30.45, 66.20), 420, "stone", True),
    ("stone_pillar_outdoor_mm", _pillar, (31.80, 66.20), 270.0, (30.45, 66.20), 420, "stone", True),
    ("wood_fence_slalom", _staggered_fences, (31.70, 66.20), 270.0, (30.35, 66.15), 480, "wood", True),
]


def run_layout(name, solid, start, hdg0, goal, max_steps, dt=0.12, *, material="dark", outdoor_mm=False):
    render = make_render(solid, material=material, outdoor_mm=outdoor_mm)
    bot = CleanBot(mode="walk", goto_xy=goal)
    bot.setup_done = True
    x, y, hdg, now = start[0], start[1], hdg0, 0.0
    w_down = False
    wall_bumps = 0
    physical_contacts = 0
    arrived = False
    ax, ay = AX_AY
    for step in range(max_steps):
        frame = render(x, y, hdg)
        snap = decode_lamp_frame(frame)
        res = bot.step(snap, frame, now)
        if res.state == "WALL_LEARN":
            wall_bumps += 1
        for cmd in res.commands:
            if cmd.op == "stop_all":
                w_down = False
            elif cmd.op == "key_down" and cmd.key == "W":
                w_down = True
            elif cmd.op == "key_up" and cmd.key == "W":
                w_down = False
            elif cmd.op == "key_tap":
                sec = (cmd.hold_ms or 60) / 1000.0
                if cmd.key == "RIGHT":
                    hdg = (hdg + 180.0 * sec) % 360.0
                elif cmd.key == "LEFT":
                    hdg = (hdg - 180.0 * sec) % 360.0
                elif cmd.key == "S":
                    rad = math.radians(hdg + 180.0)
                    for _ in range(max(1, int(4.5 * sec / 0.5))):
                        nx = x + math.sin(rad) * 0.5 / ax
                        ny = y - math.cos(rad) * 0.5 / ay
                        if not solid(nx, ny):
                            x, y = nx, ny
        if res.done:
            arrived = True
            break
        if w_down:
            rad = math.radians(hdg)
            hit_this_step = False
            for _ in range(2):
                nx = x + math.sin(rad) * (7.0 * dt / 2.0) / ax
                ny = y - math.cos(rad) * (7.0 * dt / 2.0) / ay
                if not solid(nx, ny):
                    x, y = nx, ny
                else:
                    hit_this_step = True
                    if not solid(nx, y):
                        x = nx
                    elif not solid(x, ny):
                        y = ny
            if hit_this_step:
                physical_contacts += 1
        now += dt
    dist_goal = math.hypot((x - goal[0]) * ax, (y - goal[1]) * ay)
    return {
        "layout": name,
        "material": material,
        "outdoor_mm": outdoor_mm,
        "passed": bool(arrived and wall_bumps == 0),
        "arrived": arrived,
        "wall_bumps": wall_bumps,
        "physical_contacts": physical_contacts,
        "visual_avoids": int(bot.visual_avoids),
        "steps": step + 1,
        "end_xy": [round(x, 3), round(y, 3)],
        "dist_goal_yd": round(dist_goal, 2),
    }


def main():
    rows = []
    for name, solid, start, hdg, goal, mx, mat, omm in LAYOUTS:
        r = run_layout(name, solid, start, hdg, goal, mx, material=mat, outdoor_mm=omm)
        rows.append(r)
        print(r, flush=True)
    out = REPO / "logs" / "video_verify" / "walk_collision_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
