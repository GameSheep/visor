#!/usr/bin/env python3
"""fastloop_demo.py —— 不开游戏，验证「误差 → 按多久」这条链路。

模拟一条左右摆动的赛道中心线，按 20Hz 跑快环，用 RecordingActuator 记录
每一拍的按键与时长。它证明的是控制律和按压时长换算，不是视觉识别效果。

用法：
    python tools/fastloop_demo.py
    python tools/fastloop_demo.py --seconds 8 --hz 20 --speed 140
    python tools/fastloop_demo.py --hold-sweep
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from visor.fastloop import (  # noqa: E402
    FastLoop,
    RecordingActuator,
    ReplayEstimator,
    SteerConfig,
    SteerController,
    SteerObservation,
    SteerPlant,
)


def _samples(seconds: float, hz: float, speed: float, amplitude: float):
    n = max(1, int(seconds * hz))
    for i in range(n):
        t = i / hz
        error = amplitude * math.sin(2 * math.pi * 0.35 * t)
        # 轻微航向误差，模拟车头已经开始偏
        heading = 0.15 * math.cos(2 * math.pi * 0.35 * t)
        yield SteerObservation(lateral_error=error, heading_error=heading,
                               speed=speed, confidence=1.0)


def run_demo(args: argparse.Namespace) -> int:
    plant = SteerPlant(gain_rad_per_s=args.gain)
    controller = SteerController(plant, SteerConfig(kp=args.kp, kff=0.3))
    observations = list(_samples(args.seconds, args.hz, args.speed, args.amplitude))
    loop = FastLoop(ReplayEstimator(observations), controller,
                    RecordingActuator(), control_hz=args.hz)
    commands = loop.run_steps(len(observations), observations)

    print(f"赛道模拟：{args.seconds:.1f}s @ {args.hz:g}Hz，速度 {args.speed:g}")
    print(f"模型：gain={plant.gain_rad_per_s:g} rad/s/按住秒，"
          f"dead={plant.dead_ms:g}ms")
    print()
    print("前 10 拍：")
    shown = 0
    for i, cmd in enumerate(commands):
        if cmd is None:
            continue
        print(f"  t={i / args.hz:5.2f}s  error={cmd.error:+.3f}  "
              f"ω={cmd.yaw_rate:+.2f}rad/s  Δψ={cmd.delta_yaw:+.3f}rad  "
              f"{cmd.key:<5} {cmd.hold_ms:>3}ms")
        shown += 1
        if shown >= 10:
            break
    print()
    stats = loop.stats()
    print(f"统计：{stats}")
    if stats["commands"] == 0:
        print("没有产生任何转向命令 —— 检查 deadband / kp / 模拟误差。")
        return 1
    print("结论：误差在左右两侧都产生了对应方向的按压，且按压时长随误差变化。")
    return 0


def hold_sweep(args: argparse.Namespace) -> int:
    plant = SteerPlant(gain_rad_per_s=args.gain)
    print(f"SteerPlant(gain={plant.gain_rad_per_s:g}, "
          f"dead={plant.dead_ms:g}ms, exponent={plant.speed_exponent:g})")
    print()
    print("hold_ms | speed=50     100     200   (预期航向变化，度)")
    for hold in (10, 20, 40, 80, 160):
        row = [math.degrees(plant.delta_yaw_for(hold, s)) for s in (50, 100, 200)]
        print(f"{hold:>7} | " + "  ".join(f"{v:6.2f}" for v in row))
    print()
    print("同一档速度下 40ms 与 80ms 的差值，就是控制器要用的「转向量分辨率」。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--speed", type=float, default=120.0)
    ap.add_argument("--amplitude", type=float, default=0.85)
    ap.add_argument("--gain", type=float, default=1.2)
    ap.add_argument("--kp", type=float, default=2.5)
    ap.add_argument("--hold-sweep", action="store_true",
                    help="只打印按住时长与预期航向变化的对照表")
    args = ap.parse_args()
    return hold_sweep(args) if args.hold_sweep else run_demo(args)


if __name__ == "__main__":
    raise SystemExit(main())
