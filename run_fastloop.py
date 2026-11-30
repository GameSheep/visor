#!/usr/bin/env python3
"""run_fastloop.py —— 赛车快环入口。

先用一条真人跑图录像建立参考轨：

    python tools/build_reference_track.py lap.mp4 --out profiles/my_game/fastloop/ref

再离线验证（不按键）：

    python run_fastloop.py --ref-dir profiles/my_game/fastloop/ref \
        --replay assets/frames_replay/lap --seconds 20

上真机（会真的按键）：

    python run_fastloop.py --ref-dir profiles/my_game/fastloop/ref --live

默认是 dryrun：只记录转向命令，不碰键盘。`--live` 才会驱动执行器；
快环独占串口，先停掉 `run_server.py`。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from visor.config import load_config  # noqa: E402
from visor.fastloop import (  # noqa: E402
    CaptureThread,
    ExecutorKeyActuator,
    FastLoop,
    OffroadRecovery,
    RecordingActuator,
    SteerCommand,
    SteerObservation,
    build_fast_executor,
    controller_from_config,
    recovery_from_config,
)
from visor.fastloop.capture import SequenceCapture, VideoCaptureSource  # noqa: E402
from visor.fastloop.perception import PerceptionWorker  # noqa: E402
from visor.fastloop.reference import (  # noqa: E402
    ReferenceServoConfig,
    ReferenceServoEstimator,
    ReferenceTrack,
)

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _images(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--profile", default="")
    ap.add_argument("--ref-dir", required=True, help="参考轨目录（index.json + 图片）")
    ap.add_argument("--replay", default="", help="用图片目录回放，不抓真实屏幕")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=480, help="参考帧/当前帧缩放宽度")
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--capture-fps", type=float, default=None)
    ap.add_argument("--control-hz", type=float, default=None)
    ap.add_argument("--region", default="", help="采集区域 left,top,width,height")
    ap.add_argument("--roi", default="0.05,0.30,0.95,0.95",
                    help="提特征区域 x0,y0,x1,y1（归一化），用来排掉静止 HUD")
    ap.add_argument("--log", default="", help="逐拍 JSONL 输出路径")
    ap.add_argument("--live", action="store_true", help="驱动真实执行器（会按键）")
    args = ap.parse_args()

    cfg = load_config(args.config, profile=args.profile or None)
    fl = cfg.fastloop
    if not fl.enabled:
        print("[提示] config.fastloop.enabled=false，本次仍按命令行参数运行。")
    if fl.control_hz <= 0:
        print("control_hz 必须为正数")
        return 2

    ref_dir = Path(args.ref_dir)
    if not ref_dir.exists():
        print(f"参考轨不存在：{ref_dir}")
        print("先跑：python tools/build_reference_track.py <录像.mp4> --out "
              f"{ref_dir}")
        return 2

    try:
        roi = tuple(float(x) for x in args.roi.split(","))
    except ValueError:
        roi = ()
    if len(roi) != 4:
        print("--roi 需要四个归一化数：x0,y0,x1,y1")
        return 2
    track = ReferenceTrack.load(ref_dir, width=args.width, roi=roi)
    estimator = ReferenceServoEstimator(
        track, ReferenceServoConfig(width=args.width))
    estimator.reset(args.start_index)

    capture_fps = args.capture_fps or fl.capture_fps
    region = None
    if args.region:
        region = [int(x) for x in args.region.split(",") if x.strip()]
    elif fl.region:
        region = fl.region

    controller = controller_from_config(fl)
    if args.live:
        try:
            executor = build_fast_executor(cfg.executor)
            actuator = ExecutorKeyActuator(executor)
        except Exception as e:  # noqa: BLE001
            print(f"执行器启动失败：{type(e).__name__}: {e}")
            print("快环独占串口；先停掉 run_server.py，或确认 executor.serial_port。")
            return 2
        mode = f"live · executor={cfg.executor.backend}"
        if cfg.executor.backend == "dryrun":
            print("[提示] executor.backend=dryrun，--live 也不会真的按键。")
    else:
        actuator = RecordingActuator()
        mode = "dryrun · 只记录，不按键"

    if args.replay:
        replay_path = Path(args.replay)
        if replay_path.is_dir():
            paths = _images(replay_path)
            if not paths:
                print(f"回放目录里没有图片：{replay_path}")
                actuator.close()
                return 2
            capture = CaptureThread(
                fps=capture_fps,
                factory=lambda *_: SequenceCapture(paths),
            )
            source_desc = f"回放 {replay_path}（{len(paths)} 帧）"
        elif replay_path.is_file():
            capture = CaptureThread(
                fps=capture_fps,
                factory=lambda *_: VideoCaptureSource(replay_path),
            )
            source_desc = f"回放录像 {replay_path}"
        else:
            print(f"回放路径不存在：{replay_path}")
            actuator.close()
            return 2
    else:
        capture = CaptureThread(
            backend=cfg.capture.backend,
            region=region, fps=capture_fps, monitor=fl.monitor,
        )
        source_desc = f"真实屏幕 {region or '全屏'}"

    capture.start()
    perception = PerceptionWorker(
        capture, estimator, max_age_ms=fl.max_frame_age_ms).start()

    log_fh = None
    log_path = Path(args.log) if args.log else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = log_path.open("w", encoding="utf-8")

    def on_tick(obs: SteerObservation | None, cmd: SteerCommand | None) -> None:
        if log_fh is None:
            return
        record = {
            "t": round(time.time(), 3),
            "obs": asdict(obs) if obs is not None else None,
            "cmd": asdict(cmd) if cmd is not None else None,
        }
        log_fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    recovery_cfg = recovery_from_config(fl)
    recovery = OffroadRecovery(recovery_cfg, actuator) if recovery_cfg.enabled else None

    loop = FastLoop(
        perception, controller, actuator,
        control_hz=args.control_hz or fl.control_hz,
        on_tick=on_tick,
        recovery=recovery,
    )

    print(f"快环：{mode}")
    print(f"参考轨：{len(track)} 帧，当前 keyframe={estimator.last_index}")
    print(f"采集：{source_desc} @ {capture_fps:g}fps；"
          f"控制：{loop.control_hz:g}Hz；时长：{args.seconds:g}s")
    print("Ctrl+C 停止。")

    try:
        loop.run_for(args.seconds)
    except KeyboardInterrupt:
        print("收到中断")
    finally:
        loop.close()
        perception.stop()
        capture.stop()
        if log_fh is not None:
            log_fh.close()

    print("loop:", loop.stats())
    print("perception:", perception.stats())
    if args.live:
        print("执行器已关闭并发送 stop_all。")
    if log_path:
        print(f"逐拍日志：{log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
