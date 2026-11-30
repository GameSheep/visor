#!/usr/bin/env python3
"""build_reference_track.py —— 把一段真人跑图录像变成快环参考轨。

不做训练，只抽帧 + 记录前视点。之后 `run_fastloop.py` 用 ORB 把当前画面
匹配回这些参考帧，按"画面相对参考轨迹偏了多少"打方向。

用法：
    python tools/build_reference_track.py lap.mp4 --out profiles/my_game/fastloop/ref
    python tools/build_reference_track.py frames/ --out profiles/my_game/fastloop/ref
    python tools/build_reference_track.py lap.mp4 --out ... --every 0.2 --width 480

建议：录一段**正常跑完一圈**、没有撞墙/倒车的视频；转弯、直道都要覆盖。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _parse_target(text: str) -> tuple[float, float]:
    parts = [float(x) for x in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--target 需要两个归一化坐标，如 0.5,0.35")
    return parts[0], parts[1]


def _save_frame(frame, out_dir: Path, index: int, width: int) -> str:
    h, w = frame.shape[:2]
    if w != width:
        frame = cv2.resize(frame, (width, max(1, round(h * width / w))),
                           interpolation=cv2.INTER_AREA)
    name = f"{index:06d}.jpg"
    cv2.imwrite(str(out_dir / name), frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return name


def build_from_video(video: Path, out_dir: Path, *, every_s: float,
                     width: int, target: tuple[float, float],
                     speed: float) -> list[dict]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"打不开视频：{video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * every_s)))
    entries: list[dict] = []
    frame_no = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no % step == 0:
            saved += 1
            name = _save_frame(frame, out_dir, saved, width)
            entries.append({
                "image": name,
                "target": list(target),
                "speed": speed,
            })
        frame_no += 1
    cap.release()
    if not entries:
        raise SystemExit("视频里没有抽到帧")
    return entries


def build_from_frames(frames_dir: Path, out_dir: Path, *, width: int,
                      target: tuple[float, float], speed: float,
                      stride: int) -> list[dict]:
    paths = sorted(p for p in frames_dir.iterdir()
                   if p.suffix.lower() in _IMAGE_SUFFIXES)
    if not paths:
        raise SystemExit(f"目录里没有图片：{frames_dir}")
    entries = []
    for i, path in enumerate(paths[::max(1, stride)], start=1):
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        name = _save_frame(frame, out_dir, i, width)
        entries.append({"image": name, "target": list(target), "speed": speed})
    if not entries:
        raise SystemExit("没有可用图片")
    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="真人跑图录像")
    src.add_argument("--frames", type=Path, help="已经抽好的图片目录")
    ap.add_argument("--out", type=Path, required=True, help="参考轨输出目录")
    ap.add_argument("--every", type=float, default=0.25,
                    help="视频每隔多少秒抽一帧（默认 0.25s）")
    ap.add_argument("--stride", type=int, default=1,
                    help="--frames 模式下每隔几张取一张")
    ap.add_argument("--width", type=int, default=480, help="参考帧缩放宽度")
    ap.add_argument("--target", type=_parse_target, default=(0.5, 0.35),
                    help="前视点归一化坐标，默认画面中心偏上")
    ap.add_argument("--speed", type=float, default=0.0,
                    help="该参考帧对应的速度（可选，供 plant 使用）")
    ap.add_argument("--force", action="store_true", help="覆盖已有输出目录")
    args = ap.parse_args()

    out_dir: Path = args.out
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"输出目录非空：{out_dir}（加 --force 覆盖）")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.video:
        entries = build_from_video(
            args.video, out_dir, every_s=args.every, width=args.width,
            target=args.target, speed=args.speed)
    else:
        entries = build_from_frames(
            args.frames, out_dir, width=args.width, target=args.target,
            speed=args.speed, stride=args.stride)

    # index.json 最后写：中途失败时目录里不会出现"看起来完整"的索引
    (out_dir / "index.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{len(entries)} 帧 → {out_dir}")
    print("下一步（离线验证，不按键）：")
    print(f"  python run_fastloop.py --ref-dir {out_dir} --replay <截图目录> "
          f"--seconds 20")
    print("上真机：加 --live（快环独占串口，先停掉 run_server.py）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
