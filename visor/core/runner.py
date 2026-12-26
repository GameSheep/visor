"""CLI & Live Runner for Visor Core v2 (100% Pure Vision, Zero Addons).

Safety features for live Windows execution:
  - Never attaches to terminal/shell windows (`cmd.exe`, `powershell.exe`, etc.).
  - Supports `--exe` / `--window-title` matching OR interactive F8 attach / countdown.
  - Auto-aligns screen capture region to the exact attached target client area.
  - Global F9 / F12 emergency stop hotkey releases all keys immediately.

Examples:
  python -m visor.core --source screen --executor dryrun --goal "探索前方并避开障碍"
  python -m visor.core --source screen --executor windows --exe flare.exe --mode 2d --goal "..."
  python -m visor.core --source camera --camera-index 0 --executor rp2040 --serial-port COM5 --goal "..."
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path

from ..config import ExecutorConfig, MashConfig
from ..executor import DryRunExecutor, RP2040Executor
from .capture import FrameSource, ScreenFrameSource, USBCameraFrameSource
from .contracts import ControlMode, CoreConfig
from .kernel import VisorKernel

log = logging.getLogger(__name__)

_TERMINAL_EXES = {
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "windowsterminal.exe",
    "conhost.exe",
    "wt.exe",
    "code.exe",
}


def _poll_global_stop_hotkey(desktop) -> bool:
    """Check F9 (0x78) or F12 (0x7B) global emergency stop via user32."""
    if desktop is None:
        return False
    try:
        return bool(
            (desktop.user.GetAsyncKeyState(0x78) & 0x8000)
            or (desktop.user.GetAsyncKeyState(0x7B) & 0x8000)
        )
    except Exception:
        return False


def _wait_for_target_window(
    desktop,
    *,
    exe_filter: str = "",
    title_filter: str = "",
    wait_seconds: float = 20.0,
) -> tuple[int, tuple[int, int, int, int], str, str]:
    """Wait until user focuses a non-terminal target window matching filters (or presses F8)."""
    exe_want = exe_filter.strip().lower()
    title_want = title_filter.strip().lower()
    deadline = time.monotonic() + max(2.0, wait_seconds)
    announced = False

    while time.monotonic() < deadline:
        hwnd = desktop.user.GetForegroundWindow()
        exe = (desktop.foreground_exe() or "").strip()
        title = (desktop.window_title(hwnd) or "").strip()
        region = desktop.region(hwnd)
        exe_low = Path(exe).name.lower() if exe else ""

        matches = (
            region is not None
            and region[2] >= 200
            and region[3] >= 150
            and (
                (exe_want and exe_low == exe_want)
                or (title_want and title_want in title.lower())
                or (not exe_want and not title_want and exe_low and exe_low not in _TERMINAL_EXES)
            )
        )
        if matches:
            return int(hwnd), region, exe_low, title

        if not announced:
            target_desc = exe_filter or title_filter or "目标游戏/应用窗口（非命令行）"
            print(f"  [等待窗口] 请在 {wait_seconds:.0f} 秒内切换到 {target_desc}（按 F9/F12 可随时急停）...")
            announced = True
        if _poll_global_stop_hotkey(desktop):
            raise KeyboardInterrupt("用户在等待窗口阶段按下了 F9/F12 急停")
        time.sleep(0.15)

    raise RuntimeError("等待目标窗口超时（避免误控命令行窗口，已安全退出）")


def _build_source(args: argparse.Namespace, auto_region: tuple[int, int, int, int] | None = None) -> FrameSource:
    region = auto_region
    if args.region:
        parts = [int(x.strip()) for x in args.region.split(",")]
        if len(parts) != 4:
            raise ValueError("--region 需要 4 个整数: left,top,width,height")
        region = (parts[0], parts[1], parts[2], parts[3])

    if args.source == "camera":
        return USBCameraFrameSource(
            device_index=args.camera_index,
            width=args.cam_width,
            height=args.cam_height,
            roi=region,
        )
    return ScreenFrameSource(backend=args.capture_backend, region=region, monitor=args.monitor)


def _build_executor(args: argparse.Namespace, stop_event: threading.Event):
    cfg = ExecutorConfig(
        backend=args.executor if args.executor != "windows" else "dryrun",
        serial_port=args.serial_port,
        screen_w=args.screen_w,
        screen_h=args.screen_h,
        min_action_interval_ms=25,
        max_actions_per_sec=25,
        mash=MashConfig(enabled=False),
    )
    if args.executor == "dryrun":
        return DryRunExecutor(cfg), None, None, None
    if args.executor == "rp2040":
        return RP2040Executor(cfg), None, None, None
    if args.executor == "windows":
        from ..executor.windows_local import Desktop, WindowExecutor

        desktop = Desktop()
        desktop.physical_pixels()
        hwnd, region, exe_name, title = _wait_for_target_window(
            desktop,
            exe_filter=args.exe,
            title_filter=args.window_title,
            wait_seconds=args.attach_timeout,
        )
        print(f"  [已安全绑定窗口] exe={exe_name} title={title!r} region={region}")
        exe = WindowExecutor(cfg, desktop, hwnd, region, stop_event)

        def _drag_right(button: str, x1: int, y1: int, x2: int, y2: int) -> bool:
            if stop_event.is_set() or _poll_global_stop_hotkey(desktop):
                stop_event.set()
                return False
            if desktop.region(hwnd) != region:
                stop_event.set()
                return False
            left, top, w, h = region
            sx1 = max(left + 6, min(left + w - 6, left + x1))
            sy1 = max(top + 6, min(top + h - 6, top + y1))
            sx2 = max(left + 6, min(left + w - 6, left + x2))
            sy2 = max(top + 6, min(top + h - 6, top + y2))
            if not desktop.owns_point(hwnd, sx1, sy1):
                stop_event.set()
                return False
            desktop.move(sx1, sy1)
            desktop.press("mouse", button, True)
            try:
                steps = 8
                for i in range(1, steps + 1):
                    if stop_event.is_set() or _poll_global_stop_hotkey(desktop) or desktop.region(hwnd) != region:
                        stop_event.set()
                        return False
                    nx = int(round(sx1 + (sx2 - sx1) * (i / steps)))
                    ny = int(round(sy1 + (sy2 - sy1) * (i / steps)))
                    desktop.move(nx, ny)
                    time.sleep(0.015)
            finally:
                desktop.press("mouse", button, False)
            return True

        return exe, _drag_right, region, desktop
    raise ValueError(f"不支持的执行器: {args.executor}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Visor Core v2 — 100% 纯视觉通用三层自主内核")
    p.add_argument("--goal", default="探索并推进当前目标，避免撞墙", help="高层任务目标")
    p.add_argument("--mode", choices=["3d", "2d", "desktop"], default="3d", help="控制模式")
    p.add_argument("--source", choices=["screen", "camera"], default="screen", help="视觉输入源")
    p.add_argument("--capture-backend", choices=["auto", "dxcam", "mss"], default="auto")
    p.add_argument("--monitor", type=int, default=1)
    p.add_argument("--region", default="", help="可选裁剪区域 left,top,width,height")
    p.add_argument("--camera-index", type=int, default=0, help="USB 摄像头/采集卡编号")
    p.add_argument("--cam-width", type=int, default=1280)
    p.add_argument("--cam-height", type=int, default=720)
    p.add_argument("--executor", choices=["dryrun", "windows", "rp2040"], default="dryrun")
    p.add_argument("--exe", default="", help="windows 执行器目标进程名，如 flare.exe / WowClassic.exe")
    p.add_argument("--window-title", default="", help="windows 执行器目标窗口标题子串")
    p.add_argument("--attach-timeout", type=float, default=20.0, help="等待切换到目标窗口的最长秒数")
    p.add_argument("--serial-port", default="COM5")
    p.add_argument("--screen-w", type=int, default=1920)
    p.add_argument("--screen-h", type=int, default=1080)
    p.add_argument("--local-08b-url", default="http://127.0.0.1:8787")
    p.add_argument("--no-local-08b", action="store_true")
    p.add_argument("--no-vlm", action="store_true")
    p.add_argument("--vlm-min-interval", type=float, default=0.45, help="VLM 常规最小调用间隔（秒），卡滞/打转时自动跳过冷却")
    p.add_argument("--vlm-max-rpm", type=int, default=60, help="VLM 每分钟最大调用次数（紧急破局可额外突增 +12）")
    p.add_argument("--vlm-reground-steps", type=int, default=1, help="每执行完 N 步就重新让视觉大模型看一次画面（默认 1：VLM 计划一执行完立刻复核）")
    p.add_argument("--no-mouse-turn", action="store_true", help="3D 转向强制改用键盘左右键（默认已开启，更稳定）")
    p.add_argument("--mouse-turn", action="store_true", help="3D 转向改用鼠标右键拖拽（仅在确认游戏不重置指针时开启）")
    p.add_argument("--memory", default="profiles/visor-core/memory.json")
    p.add_argument("--max-seconds", type=float, default=120.0)
    p.add_argument("--tick-s", type=float, default=0.10)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_arg_parser().parse_args(argv)
    mode: ControlMode = args.mode

    cfg = CoreConfig(
        goal=args.goal,
        control_mode=mode,
        tick_interval_s=args.tick_s,
        use_mouse_turn=(bool(args.mouse_turn) and not bool(args.no_mouse_turn)),
        local_decider_enabled=not args.no_local_08b,
        local_decider_url=args.local_08b_url,
        vlm_enabled=not args.no_vlm,
        vlm_min_interval_s=args.vlm_min_interval,
        vlm_max_calls_per_min=args.vlm_max_rpm,
        vlm_reground_every_steps=args.vlm_reground_steps,
        memory_path=args.memory,
    )

    stop_event = threading.Event()
    executor, drag_fn, auto_region, desktop = _build_executor(args, stop_event)
    source = _build_source(args, auto_region=auto_region)
    # For absolute-coordinate hardware bridges (RP2040), match executor's screen_w/h so
    # 720p USB camera normalized clicks map to exact 0..32767 coordinates on a 1080p target PC!
    coord_size = (args.screen_w, args.screen_h) if args.executor == "rp2040" else None
    kernel = VisorKernel(cfg, executor, drag_fn=drag_fn, coord_size=coord_size)

    print("=" * 68)
    print("  Visor Core v2 (100% 纯视觉 / 零插件 / 三层大脑)")
    print(f"  目标: {cfg.goal}")
    print(f"  输入源: {source.name} | 执行器: {args.executor} | 模式: {cfg.control_mode}")
    print(f"  Tier1 0.8B: {'开启 ' + cfg.local_decider_url if cfg.local_decider_enabled else '关闭'}")
    print(f"  Tier2 VLM : {'开启 ' + kernel.tier2._model if (cfg.vlm_enabled and kernel.tier2.configured) else '关闭/未配置'}")
    print("  按 F9 / F12 或 Ctrl+C 立即释放按键并生成复盘报告")
    print("=" * 68)

    t_start = time.monotonic()
    last_print = 0.0
    last_state = ""
    stop_reason = "达到最大运行时间"
    try:
        while not stop_event.is_set() and (time.monotonic() - t_start) < args.max_seconds:
            if _poll_global_stop_hotkey(desktop):
                stop_reason = "检测到全局急停热键 (F9/F12)"
                print(f"\n{stop_reason}，立即释放所有按键...")
                stop_event.set()
                break
            t0 = time.monotonic()
            pkt = source.grab()
            if pkt is None:
                time.sleep(0.05)
                continue
            rep = kernel.tick(pkt)
            now = time.monotonic()
            if rep.completed_episode is not None:
                ep = rep.completed_episode
                print(
                    f"  [核验 #{ep.episode_id:03d}] Tier{ep.action.source_tier} {ep.action.short_label():<20s} "
                    f"-> {ep.verdict:<9s} ({ep.elapsed_s:.2f}s) | {ep.detail}"
                )
            if rep.state != last_state or (now - last_print) >= 8.0:
                print(f"[{rep.state:<15s}] T{rep.tier} | {rep.reason}")
                last_print = now
                last_state = rep.state
            if rep.done:
                stop_reason = "高层大脑判定目标已完成"
                break
            sleep_s = cfg.tick_interval_s - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
        else:
            if stop_event.is_set():
                stop_reason = "目标窗口失焦、被遮挡或位置变化（已自动安全中止）"
                print(f"\n{stop_reason}")
    except KeyboardInterrupt:
        stop_reason = "收到 Ctrl+C"
        print("\n收到 Ctrl+C，立即急停并释放所有按键...")
    finally:
        report = kernel.finish(write_report=True)
        source.close()
        if hasattr(executor, "close"):
            try:
                executor.close()
            except Exception:
                pass
        print(f"\n停止原因: {stop_reason}")
        print("\n" + report.to_markdown())
        print(f"复盘文件已保存至: {Path(cfg.run_log_dir) / kernel.run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
