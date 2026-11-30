#!/usr/bin/env python3
"""steer_calibrate.py —— 用真实按键样本标定「按住时长 → 航向变化」。

样本格式（JSONL 或 CSV），每条一条：

    {"speed": 120, "hold_ms": 40, "yaw_delta": 0.083}

采集方法（不需要训练模型）：
  1. 固定速度跑直线，连续按同一方向键 20/40/80/160ms；
  2. 每个时长重复 5 次，用光流/消失点/小地图航向读按下前后的航向差；
  3. 换成中速、高速各做一轮，每档至少 3 个时长。

用法：
    python tools/steer_calibrate.py samples.jsonl
    python tools/steer_calibrate.py samples.csv --ref-speed 120 --out plant.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from visor.fastloop import SteerPlant  # noqa: E402

_REQUIRED = ("speed", "hold_ms", "yaw_delta")


def load_samples(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        if stripped.startswith("["):
            data = json.loads(stripped)
            return [dict(x) for x in data]
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def valid_samples(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        try:
            sample = {k: float(row[k]) for k in _REQUIRED}
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in sample.values()):
            continue
        if sample["hold_ms"] > 0 and sample["yaw_delta"] > 0:
            out.append(sample)
    return out


def render_yaml(plant: SteerPlant) -> str:
    return (
        "fastloop:\n"
        "  plant:\n"
        f"    gain_rad_per_s: {plant.gain_rad_per_s:.4f}\n"
        f"    ref_speed: {plant.ref_speed:.2f}\n"
        f"    speed_exponent: {plant.speed_exponent:.4f}\n"
        f"    dead_ms: {plant.dead_ms:.1f}\n"
        f"    max_hold_ms: {plant.max_hold_ms:.1f}\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("samples", type=Path, help="JSONL / CSV 样本文件")
    ap.add_argument("--ref-speed", type=float, default=None,
                    help="速度基准；不填用样本速度的几何平均")
    ap.add_argument("--dead-ms", type=float, default=None,
                    help="游戏/固件的最小有效按压，默认 10ms")
    ap.add_argument("--max-hold-ms", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None, help="把 YAML 写到文件")
    args = ap.parse_args()

    rows = valid_samples(load_samples(args.samples))
    if len(rows) < 2:
        print(f"有效样本不足（{len(rows)} 条），至少需要 2 条有正 hold / 正航向变化的样本。")
        return 2

    plant = SteerPlant.fit(
        rows, ref_speed=args.ref_speed, dead_ms=args.dead_ms,
        max_hold_ms=args.max_hold_ms)
    rmse = plant.residual_rmse(rows)
    mean_yaw = sum(r["yaw_delta"] for r in rows) / len(rows)

    print(f"样本 {len(rows)} 条，速度 {min(r['speed'] for r in rows):g}"
          f"~{max(r['speed'] for r in rows):g}，"
          f"按住 {min(r['hold_ms'] for r in rows):g}"
          f"~{max(r['hold_ms'] for r in rows):g}ms")
    print(f"拟合：gain={plant.gain_rad_per_s:.4f} rad/s，"
          f"exponent={plant.speed_exponent:.3f}，"
          f"dead={plant.dead_ms:g}ms")
    print(f"RMSE={rmse:.5f} rad（平均航向变化 {mean_yaw:.4f} rad，"
          f"相对误差 {rmse / mean_yaw * 100 if mean_yaw else 0:.1f}%）")
    print()
    print("speed  hold_ms  measured  model   diff")
    for row in rows[:30]:
        model = plant.delta_yaw_for(row["hold_ms"], row["speed"])
        print(f"{row['speed']:>5.0f}  {row['hold_ms']:>7.0f}  "
              f"{row['yaw_delta']:>8.4f}  {model:>6.4f}  "
              f"{model - row['yaw_delta']:+.4f}")
    if len(rows) > 30:
        print(f"... 其余 {len(rows) - 30} 条省略")
    print()
    yaml_text = render_yaml(plant)
    print(yaml_text)
    if args.out:
        args.out.write_text(yaml_text, encoding="utf-8")
        print(f"已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
