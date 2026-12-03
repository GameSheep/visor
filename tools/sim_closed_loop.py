"""闭环仿真：让真正的控制器在合成赛道上跑圈，看它会不会开出去。

这不是单元测试——它把感知（带噪声的心点）+ 控制器 + 车辆运动学串起来跑，
用来回答"车能不能绕完一圈"这种端到端问题。运行：

    .venv/Scripts/python.exe tools/sim_closed_loop.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visor.games.navigation import ProjectedLoop
from visor.stk_driver import STKMinimapNavigator, STKPerception



def build_track(kind: str = "oval", *, scale_to_px: float = 300.0) -> ProjectedLoop:
    n = 200
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    if kind == "real":
        # 真实 sandtrack 的中心线，等比缩放到小地图尺度（周长 ~300px）。
        # 小地图上 1px 就接近真实赛道的整个宽度，所以这个尺度最能代表实际难度。
        from visor.games.supertuxkart.route import STKTrackRoute

        for base in (r"C:\Program Files\SuperTuxKart 1.5", r"C:\Program Files (x86)\SuperTuxKart 1.5"):
            route = STKTrackRoute.load(Path(base) / "data" / "tracks" / "sandtrack")
            if route is not None:
                centers = np.asarray(route.centers, dtype=np.float32)
                perimeter = float(np.sum(np.linalg.norm(np.diff(np.vstack([centers, centers[:1]]), axis=0), axis=1)))
                pts = (centers * (scale_to_px / perimeter)).astype(np.float32)
                return ProjectedLoop(pts, np.full(len(pts), 2.0, np.float32),
                                     np.zeros(len(pts), np.float32), (150, 150), 1.0)
        kind = "oval"
    if kind == "oval":
        pts = np.stack([70.0 + 58.0 * np.cos(t), 70.0 + 40.0 * np.sin(t)], axis=1)
    elif kind == "hairpin":
        # 带一对发卡弯：模拟 sandtrack 的急弯
        pts = np.stack([
            70.0 + 55.0 * np.cos(t) + 12.0 * np.cos(2.0 * t),
            70.0 + 38.0 * np.sin(t) + 9.0 * np.sin(3.0 * t),
        ], axis=1)
    else:  # figure8-ish: 更极端的连续 S 弯
        pts = np.stack([
            70.0 + 52.0 * np.cos(t) + 16.0 * np.sin(2.0 * t),
            70.0 + 34.0 * np.sin(t) + 12.0 * math.cos(0.0) * np.sin(2.0 * t),
        ], axis=1)
    pts = pts.astype(np.float32)
    return ProjectedLoop(pts, np.full(n, 2.0, np.float32), np.zeros(n, np.float32), (150, 150), 1.0)


class LapCounter:
    """按顺序正向穿过八个横跨路面的检查线，最后一条位于起点。"""

    def __init__(self, loop: ProjectedLoop, start: float):
        self.gates = []
        for index in range(1, 9):
            distance = start + loop.length * index / 8
            centre = loop.at(distance)
            tangent = loop.at(distance + 0.5) - loop.at(distance - 0.5)
            _, _, halfwidth = loop.locate(tuple(centre), distance)
            self.gates.append((centre, tangent / np.linalg.norm(tangent), halfwidth))
        self.next_gate = 0
        self.laps = 0

    def update(self, previous: np.ndarray, current: np.ndarray) -> None:
        centre, tangent, halfwidth = self.gates[self.next_gate]
        before = float((previous - centre) @ tangent)
        after = float((current - centre) @ tangent)
        if before < 0 <= after:
            crossing = previous + (current - previous) * (-before / (after - before))
            if np.linalg.norm(crossing - centre) <= halfwidth:
                self.next_gate = (self.next_gate + 1) % len(self.gates)
                if self.next_gate == 0:
                    self.laps += 1


def simulate(kind: str = "real", *, speed: float = 3.6, jitter: float = 1.6,
             turn_rate_dps: float = 110.0, seconds: float = 90.0, seed: int = 7,
             body_heading: bool = True) -> dict:
    """跑一圈闭环。`body_heading=False` 会把角度基准退回路线切线，用来对比旧行为。"""
    from visor.stk_driver import STKCerebellumController

    loop = build_track(kind)
    nav = STKMinimapNavigator()
    nav.reset()
    nav._projected_route = loop
    ctrl = STKCerebellumController()

    rng = np.random.default_rng(seed)
    dt = 0.043
    pos = loop.at(2.0).astype(float)
    tan0 = loop.at(3.0) - loop.at(2.0)
    theta = math.atan2(float(tan0[1]), float(tan0[0]))
    blank = np.zeros((150, 150, 3), np.uint8)

    frames = int(seconds / dt)
    counter = LapCounter(loop, start=2.0)
    travelled = 0.0
    off_track_frames = 0
    lat: list[float] = []
    previous_observation = None

    for k in range(frames):
        noisy = pos + rng.normal(0.0, jitter, 2)
        now = 1.0 + dt * k
        nav._last_t_mono = now
        nav._speed_ema = speed
        nav._trail.append((now, float(noisy[0]), float(noisy[1])))

        if body_heading:
            step = 0.0 if previous_observation is None else float(np.linalg.norm(noisy - previous_observation))
            nav._update_heading(now, *noisy, step, teleported=False)
        previous_observation = noisy

        info = nav._follow_projected_route(blank, loop, tuple(noisy), teleported=False,
                                           backing=False, use_body_heading=body_heading)
        p = STKPerception(road_conf=0.0, **info)
        keys = ctrl.decide_keys(p, tick_idx=k, now_mono=now, allow_letter_keys=False)

        # 车辆运动学：方向键改变朝向，朝向决定位移（无惯性简化）
        if "LEFT" in keys:
            theta -= math.radians(turn_rate_dps) * dt
        if "RIGHT" in keys:
            theta += math.radians(turn_rate_dps) * dt
        step_move = speed * dt * (1.0 if "DOWN" not in keys else 0.45)
        previous = pos
        pos = np.array([pos[0] + step_move * math.cos(theta), pos[1] + step_move * math.sin(theta)])
        travelled += step_move

        counter.update(previous, pos)
        tp, _, hw = loop.locate(tuple(pos), None)
        off = float(np.linalg.norm(pos - loop.at(tp)))
        lat.append(off - hw)
        if off - hw > 0.5:
            off_track_frames += 1

    lat_a = np.array(lat)
    return {
        "kind": kind,
        "laps": counter.laps,
        "distance_px": round(travelled, 2),
        "off_track_pct": round(100.0 * off_track_frames / frames, 1),
        "lat_med": round(float(np.median(lat_a)), 2),
        "lat_p90": round(float(np.percentile(lat_a, 90)), 2),
        "lat_max": round(float(lat_a.max()), 2),
        "body_heading": body_heading,
    }


if __name__ == "__main__":
    for kind in ("real", "oval"):
        for body, label in ((False, "切线基准(旧)"), (True, "车身基准(新)")):
            for spd in (3.2, 4.4):
                for jit in (1.4, 2.4):
                    r = simulate(kind, speed=spd, jitter=jit, body_heading=body)
                    print(f"{kind:6s} {label:12s} 速度{spd} 抖动±{jit}: 完成圈数={r['laps']}  行驶={r['distance_px']:.1f}px  "
                          f"离道={r['off_track_pct']:5.1f}%  横向偏差 中位={r['lat_med']:+5.2f} "
                          f"p90={r['lat_p90']:5.2f} max={r['lat_max']:5.2f}")
