"""F8 在当前浏览器开始，F9 全局急停。"""

import argparse
import asyncio
import ctypes
from ctypes import wintypes as wt
import logging
import os
from pathlib import Path
import sys
import threading
import time

from autogame.config import load_config
from autogame.executor.windows_local import Desktop, WindowExecutor
from autogame.overlay import Overlay, available as overlay_available, why_unavailable as overlay_why
from autogame.profile import active_profile_id, load_profile

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("webgame")

_CORNERS = {"top-right": "右上", "top-left": "左上",
            "bottom-right": "右下", "bottom-left": "左下"}


def _corner_label(corner: str) -> str:
    return _CORNERS.get(corner, "右上")


class Session:
    def __init__(self, cfg, profile, desktop, hwnd, region):
        self.cfg, self.profile = cfg, profile
        self.stopped = threading.Event()
        self.output = WindowExecutor(cfg.executor, desktop, hwnd, region, self.stopped)
        self.thread = threading.Thread(target=self.run, name="webgame", daemon=True)
        # 给悬浮框看的几个数：帧数、帧率、跑了多久、第几局
        self.frames = 0
        self.fps = 0.0
        self.started_at = 0.0
        self.hub = None

    @property
    def region_label(self) -> str:
        w, h = self.output.region[2], self.output.region[3]
        return f"{w}×{h}"

    def status_line(self) -> str:
        """一行状态：第几局 · 帧率 · 跑了多久。"""
        secs = int(max(0.0, time.time() - self.started_at))
        bits = [f"{self.fps:.0f} fps", f"{secs // 60}:{secs % 60:02d}"]
        task = getattr(self.hub, "ui_task", None)
        try:
            st = task.status() if task is not None and hasattr(task, "status") else None
        except Exception:  # noqa: BLE001
            st = None
        if st and st.get("rounds_target"):
            bits.insert(0, f"第 {st.get('rounds_done', 0)}/{st['rounds_target']} 局")
        elif st and st.get("current"):
            bits.insert(0, str(st["current"])[:14])
        return " · ".join(bits)

    def stop(self):
        self.stopped.set()
        self.output.panic()


    def run(self):
        try:
            asyncio.run(self.play())
        except Exception:
            log.exception("本轮游戏已停止")
        finally:
            self.stop()

    async def play(self):
        import cv2
        from autogame.agent.capture import MsseCapture
        from autogame.server.hub import Hub
        from autogame.vision.pipeline import VisionPipeline

        self.output.desktop.physical_pixels()
        hub = Hub(self.cfg, self.output, VisionPipeline(self.cfg.vision))
        hub.profile = self.profile
        hub.bind_loop(asyncio.get_running_loop())
        self.hub = hub
        self.started_at = time.time()
        cap = MsseCapture(self.output.region)
        decisions = asyncio.create_task(hub.decision_loop())
        watchdog = asyncio.create_task(hub.watchdog_loop())
        fps_from, fps_frames = time.monotonic(), 0
        try:
            if self.stopped.is_set():
                return
            hub.control("start")
            while not self.stopped.is_set():
                if hub._auto_stopped or self.output.panicked:
                    break
                if decisions.done():
                    decisions.result()
                    break
                if self.output.desktop.region(self.output.hwnd) != self.output.region:
                    break
                started = time.monotonic()
                ts = int(time.time() * 1000) & 0xffffffff
                frame = cap.grab()
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.capture.jpeg_quality])
                if ok and not self.stopped.is_set():
                    hub.on_frame(buf.tobytes(), ts)
                    self.frames += 1
                    fps_frames += 1
                now = time.monotonic()
                if now - fps_from >= 1.0:
                    self.fps = fps_frames / (now - fps_from)
                    fps_from, fps_frames = now, 0
                await asyncio.sleep(max(0, 1 / self.cfg.capture.fps - (time.monotonic() - started)))
        finally:
            self.stop()
            decisions.cancel()
            watchdog.cancel()
            await asyncio.gather(decisions, watchdog, return_exceptions=True)
            hub.fsm.arbiter.reset()
            cap.close()


def listen(cfg, profile, overlay=None):
    desktop = Desktop()
    desktop.physical_pixels()
    user = desktop.user
    msg = wt.MSG()
    registered = []
    session = None
    stopped_at = 0.0
    last_ui = 0.0

    # 悬浮框：全屏浏览器下控制台看不见，得有个东西告诉你"在跑 / 停了 / 第几局"。
    # 它坏掉不该拖死游戏，所以建不起来就只是没有它。
    if overlay is None:
        overlay = Overlay() if overlay_available() else None
        if overlay is not None and not overlay.start():
            log.warning("状态框没起来（不影响 F8/F9）")
            overlay = None
    if overlay is not None:
        overlay.set("idle", "", "F8 开始 · F9 急停")

    def stop():
        nonlocal stopped_at
        if session and (not session.stopped.is_set() or session.output.held):
            session.stop()
            stopped_at = time.time()
            if overlay is not None:
                overlay.set("stopped", "", "F8 重开")
            log.info("已停止，可按 F8 重新开始")

    # 系统前台切换事件保留瞬间切走又切回的情况。按键和鼠标每次输出还会再查窗口。
    callback_type = ctypes.WINFUNCTYPE(None, wt.HANDLE, wt.DWORD, wt.HWND,
                                       wt.LONG, wt.LONG, wt.DWORD, wt.DWORD)

    @callback_type
    def foreground_changed(hook, event, hwnd, obj, child, tid, timestamp):
        if session and hwnd != session.output.hwnd:
            stop()

    user.SetWinEventHook.restype = wt.HANDLE
    user.UnhookWinEvent.argtypes = [wt.HANDLE]
    hook = user.SetWinEventHook(3, 3, None, foreground_changed, 0, 0, 0)
    if not hook:
        raise ctypes.WinError(ctypes.get_last_error())
    @ctypes.WINFUNCTYPE(wt.BOOL, wt.DWORD)
    def console_close(event):
        if event in (2, 5, 6) and session:
            session.stop()
        return False

    try:
        if not desktop.kernel.SetConsoleCtrlHandler(console_close, True):
            raise ctypes.WinError(ctypes.get_last_error())
        for vk in (0x78, 0x77):  # 先注册急停，再允许启动
            if not user.RegisterHotKey(None, vk, 0x4000, vk):
                err = ctypes.get_last_error()
                raise RuntimeError(
                    f"F{vk - 111} 注册失败（错误码 {err}）。多半是别的程序占着这个键，"
                    "或者已经有一个助手在跑。关掉冲突的程序再启动。")
            registered.append(vk)
        log.info("就绪。在游戏窗口按 F8 开始，F9 急停，Ctrl+C 退出助手。")
        while True:
            while user.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                if msg.message == 0x0312:  # WM_HOTKEY
                    if msg.wParam == 0x78:
                        if overlay is not None and not (session and session.thread.is_alive()):
                            overlay.set("stopped", "已急停", "F8 重开")
                        stop()
                    elif msg.wParam == 0x77:
                        if session is not None and session.thread.is_alive():
                            # 上一次还没停就再按 F8：以前这里是**静默跳过**的，
                            # 用户只看到"按了没反应"。现在说清楚。
                            log.info("上一轮还在跑，先按 F9 停，再按 F8 重开")
                            if overlay is not None:
                                overlay.set("running", session.region_label,
                                            "已在运行 · F9 先停")
                            continue
                        hwnd = desktop.browser()
                        region = desktop.region(hwnd) if hwnd else None
                        if region:
                            session = Session(cfg, profile, desktop, hwnd, region)
                            session.thread.start()
                            if overlay is not None:
                                overlay.set("running", session.region_label, "启动中…")
                            log.info("开始采集浏览器区域 %s", region)
                        else:
                            # 说清"前台现在是谁"：否则用户只看到"请切到浏览器"，
                            # 不知道该切哪个窗口，也不知道是浏览器没被认出来。
                            front = desktop.foreground_exe() or "（取不到进程名）"
                            if overlay is not None:
                                overlay.set("error", "前台不是浏览器", f"当前前台：{front}")
                            log.info("请先把游戏浏览器切到最前面，再按 F8"
                                     "（当前前台：%s）", front)
                else:
                    user.TranslateMessage(ctypes.byref(msg))
                    user.DispatchMessageW(ctypes.byref(msg))
            if session and desktop.region(session.output.hwnd) != session.output.region:
                stop()
            # 半秒刷一次：帧率/局数/时长，只在真变化时重画
            now = time.time()
            if overlay is not None and now - last_ui >= 0.5:
                last_ui = now
                if session and session.thread.is_alive():
                    overlay.set("running", session.region_label, session.status_line())
                elif now - stopped_at > 4.0:
                    overlay.set("idle", "", "F8 开始 · F9 急停")
            time.sleep(0.01)
    finally:
        stop()
        if session:
            session.thread.join(3)
        if overlay is not None:
            overlay.stop()
        for vk in registered:
            user.UnregisterHotKey(None, vk)
        user.UnhookWinEvent(hook)
        desktop.kernel.SetConsoleCtrlHandler(console_close, False)


def diagnose(overlay=None):
    """F8 没反应时用它：只查"热键收到没有 / 前台是谁"，不启动采集。

    把问题拆成两半：热键这条线通不通，和前台窗口认不认得出浏览器。真实运行时
    这两件事混在一起，看起来都是"按了没反应"，所以单独跑一遍。
    """
    from autogame.executor.windows_local import is_browser

    desktop = Desktop()
    desktop.physical_pixels()
    user = desktop.user
    msg = wt.MSG()
    if overlay is not None:
        overlay.set("idle", "诊断模式", "按 F8 / F9 试试")
    log.info("诊断模式：不采集、不按键，只报告热键和前台窗口。")
    for vk, name in ((0x78, "F9"), (0x77, "F8")):
        if not user.RegisterHotKey(None, vk, 0x4000, vk):
            err = ctypes.get_last_error()
            log.error("注册 %s 失败（错误码 %s）。这个键被别的程序占着了，"
                      "或者已经有一个助手在跑。先关掉重复的进程。", name, err)
            return 1
        log.info("已注册 %s，请把游戏浏览器切到前台按一下。", name)
    log.info("现在每秒报告一次前台窗口。按 Ctrl+C 退出。")
    last = None
    try:
        while True:
            while user.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                if msg.message == 0x0312:
                    name = {0x77: "F8", 0x78: "F9"}.get(msg.wParam, "?")
                    log.info(">>> 收到 %s（id=%#x）—— 热键这条线是通的", name, msg.wParam)
                    if overlay is not None:
                        overlay.set("running" if name == "F8" else "stopped",
                                    f"收到 {name}", "热键通了，问题在别处")
                else:
                    user.TranslateMessage(ctypes.byref(msg))
                    user.DispatchMessageW(ctypes.byref(msg))
            hwnd = user.GetForegroundWindow()
            exe = desktop.foreground_exe()
            if (hwnd, exe) != last:
                last = (hwnd, exe)
                ok = is_browser(exe)
                log.info("前台窗口：%s（hwnd=%s）%s",
                         exe or "（取不到进程名）", hwnd,
                         "  ← 认作浏览器，F8 会开始" if ok
                         else "  ← 不认作浏览器，F8 会被拒")
            time.sleep(0.2)
    finally:
        for vk in (0x78, 0x77):
            user.UnregisterHotKey(None, vk)
        if overlay is not None:
            overlay.stop()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", help="使用指定游戏 profile，默认使用当前 profile")
    parser.add_argument("--no-overlay", action="store_true",
                        help="不显示屏幕角上的状态框（排查它本身的问题时用）")
    parser.add_argument("--overlay-corner", default="top-right",
                        choices=["top-right", "top-left", "bottom-right", "bottom-left"],
                        help="状态框贴哪个角（默认右上）")
    parser.add_argument("--diagnose", action="store_true",
                        help="只检查 F8/F9 热键和前台窗口，不开始采集（F8 没反应时用）")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("本机快捷键模式需要 Windows")
    os.chdir(ROOT)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    box = None
    if args.no_overlay:
        log.info("状态框已关闭（--no-overlay）。F8/F9 照常工作。")
    elif not overlay_available():
        log.warning("状态框不可用：%s。F8/F9 照常工作。", overlay_why())
    else:
        box = Overlay(corner=args.overlay_corner)
        if box.start():
            log.info("状态框已显示：屏幕%s角。看不见它说明你跑的是改动之前的版本。",
                     _corner_label(args.overlay_corner))
        else:
            log.warning("状态框没起来（不影响 F8/F9）")
            box = None
    if args.diagnose:
        try:
            sys.exit(diagnose(overlay=box))
        except KeyboardInterrupt:
            sys.exit(0)
    profile_id = args.profile or active_profile_id()
    profile = load_profile(profile_id) if profile_id else None
    try:
        listen(load_config(ROOT / "config.yaml", profile=profile), profile, overlay=box)
    except KeyboardInterrupt:
        pass
    finally:
        if box is not None:
            box.stop()
