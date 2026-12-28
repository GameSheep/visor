"""Foreground-only human WoW sessions. No game commands or model clients."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback

import cv2
import psutil

from tools import wow_record_demo as demo
from tools.wow_p0_report import build_report

ROOT = demo.REPO_ROOT
RESERVE = 1024 ** 3


def _metrics(process):
    try:
        with process.oneshot():
            t = process.cpu_times()
            return {"pid": process.pid, "cpu_s": t.user + t.system,
                    "rss_mib": round(process.memory_info().rss / 2**20, 2)}
    except psutil.Error as error:
        return {"error": type(error).__name__}


class Monitor:
    """One sample per second of recorder and foreground game. No unrelated process list."""
    def __init__(self, folder, stream):
        self.folder = folder
        self.stream = stream
        self.recorder = psutil.Process()
        self.game = None
        self.next_ms = 0

    def attach(self, pid, t_ms):
        try:
            self.game = psutil.Process(pid) if pid else None
        except psutil.Error:
            self.game = None
        self.next_ms = t_ms

    def poll(self, t_ms, active):
        if t_ms < self.next_ms:
            return None
        self.next_ms = t_ms + 1000
        free = shutil.disk_usage(self.folder).free
        row = dict(t_ms=t_ms, active=active, free_mib=free // 2**20,
                   recorder=_metrics(self.recorder), system_cpu_pct=psutil.cpu_percent(),
                   available_mib=psutil.virtual_memory().available // 2**20)
        if self.game:
            if not self.game.is_running():
                return "game_exited"
            row["game"] = _metrics(self.game)
        self.stream.write(json.dumps(row) + "\n")
        if free < RESERVE:
            return "low_disk"
        return None


def _environment(args):
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                           stderr=subprocess.DEVNULL, timeout=3).decode().strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    files = ("tools/wow_record_demo.py", "tools/wow_p0.py", "tools/wow_p0_report.py",
             "visor/games/wow_classic/lamp_state.py", "config.yaml",
             "visor/games/wow_classic/addon/VisorField/VisorField.lua")
    hashes = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files if (ROOT / f).is_file()}
    return dict(schema=1, source="human", scenario=args.scenario, build=revision,
                workspace_sha256=hashes, os=platform.platform(), cpu=platform.processor(),
                cores=psutil.cpu_count(logical=False), ram_mib=psutil.virtual_memory().total // 2**20,
                python=platform.python_version(), opencv=cv2.__version__, psutil=psutil.__version__,
                target_fps=args.fps, max_minutes=args.max_minutes, lamp=not args.no_lamp)


def main(argv=None):
    parser = argparse.ArgumentParser(description="WoW P0 真人采集与证据报告")
    parser.add_argument("--scenario", choices=[f"S{i}" for i in range(8)], default="S0")
    parser.add_argument("--fps", type=int, choices=range(2, 31), default=12)
    parser.add_argument("--max-minutes", type=int, default=45, help="有效录制分钟，0 不限")
    parser.add_argument("--no-lamp", action="store_true")
    parser.add_argument("--report-dir", type=Path, help="对已有 P0 会话重新生成报告，不录制")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs/p0")
    args = parser.parse_args(argv)
    if args.report_dir:
        if not (args.report_dir / "environment.json").is_file():
            parser.error("请提供包含 environment.json 的 P0 会话目录")
        print(build_report(args.report_dir.resolve()))
        return 0
    if sys.platform != "win32" or args.max_minutes < 0:
        parser.error("仅支持 Windows 实机采集，时限不能为负数")
    base = args.out_dir.resolve()
    base.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(base).free < RESERVE * 2:
        parser.error("请至少预留 2 GiB，长时间录像建议预留 10 GiB 以上")
    name = datetime.now().strftime(f"%Y%m%d-%H%M%S-%f-{args.scenario}")
    folder = base / name
    folder.mkdir()
    (folder / "environment.json").write_text(
        json.dumps(_environment(args), indent=2, ensure_ascii=False), encoding="utf-8")
    config = demo.build_arg_parser().parse_args([])
    config.out_dir = str(base)
    config.name = name
    config.max_minutes = args.max_minutes
    config.fps = args.fps
    config.no_lamp = args.no_lamp
    print(f"本局 {name}，仅录制前台游戏客户区及游戏键位。请勿在登录或聊天时录制。")
    print("切出自动暂停，切回继续。F8 标记异常，F9 暂停或恢复，F12 结束并生成报告。")
    failed = False
    try:
        with (folder / "performance.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
            demo.run_recorder(config, monitor=Monitor(folder, stream))
    except (Exception, KeyboardInterrupt):
        failed = True
        (folder / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        traceback.print_exc()
    print("正在检查视频和操作时间线，生成 P0 报告…", flush=True)
    report = build_report(folder)
    result = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    (base / "latest.html").write_text(
        f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={name}/analysis/report.html">'
        f'<a href="{name}/analysis/report.html">{name}</a>', encoding="utf-8")
    print(f"{result['status']}  {report}\n跨局对照  {base / 'sessions.csv'}")
    return int(failed or not result["video_frames"])


if __name__ == "__main__":
    raise SystemExit(main())
