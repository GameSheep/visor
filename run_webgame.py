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
from autogame.profile import active_profile_id, load_profile

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("webgame")


class Session:
    def __init__(self, cfg, profile, desktop, hwnd, region):
        self.cfg, self.profile = cfg, profile
        self.stopped = threading.Event()
        self.output = WindowExecutor(cfg.executor, desktop, hwnd, region, self.stopped)
        self.thread = threading.Thread(target=self.run, name="webgame", daemon=True)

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
        cap = MsseCapture(self.output.region)
        decisions = asyncio.create_task(hub.decision_loop())
        watchdog = asyncio.create_task(hub.watchdog_loop())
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
                await asyncio.sleep(max(0, 1 / self.cfg.capture.fps - (time.monotonic() - started)))
        finally:
            self.stop()
            decisions.cancel()
            watchdog.cancel()
            await asyncio.gather(decisions, watchdog, return_exceptions=True)
            hub.fsm.arbiter.reset()
            cap.close()


def listen(cfg, profile):
    desktop = Desktop()
    desktop.physical_pixels()
    user = desktop.user
    msg = wt.MSG()
    registered = []
    session = None

    def stop():
        if session and (not session.stopped.is_set() or session.output.held):
            session.stop()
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
                raise RuntimeError(f"F{vk-111} 已被占用，请关闭重复运行的助手或修改冲突快捷键")
            registered.append(vk)
        log.info("就绪。在游戏窗口按 F8 开始，F9 急停，Ctrl+C 退出助手。")
        while True:
            while user.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                if msg.message == 0x0312:  # WM_HOTKEY
                    if msg.wParam == 0x78:
                        stop()
                    elif msg.wParam == 0x77 and (session is None or not session.thread.is_alive()):
                        hwnd = desktop.browser()
                        region = desktop.region(hwnd) if hwnd else None
                        if region:
                            session = Session(cfg, profile, desktop, hwnd, region)
                            session.thread.start()
                            log.info("开始采集浏览器区域 %s", region)
                        else:
                            # 说清"前台现在是谁"：否则用户只看到"请切到浏览器"，
                            # 不知道该切哪个窗口，也不知道是浏览器没被认出来。
                            front = desktop.foreground_exe() or "（取不到进程名）"
                            log.info("请先把游戏浏览器切到最前面，再按 F8"
                                     "（当前前台：%s）", front)
                else:
                    user.TranslateMessage(ctypes.byref(msg))
                    user.DispatchMessageW(ctypes.byref(msg))
            if session and desktop.region(session.output.hwnd) != session.output.region:
                stop()
            time.sleep(0.01)
    finally:
        stop()
        if session:
            session.thread.join(3)
        for vk in registered:
            user.UnregisterHotKey(None, vk)
        user.UnhookWinEvent(hook)
        desktop.kernel.SetConsoleCtrlHandler(console_close, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", help="使用指定游戏 profile，默认使用当前 profile")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("本机快捷键模式需要 Windows")
    os.chdir(ROOT)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    profile_id = args.profile or active_profile_id()
    profile = load_profile(profile_id) if profile_id else None
    try:
        listen(load_config(ROOT / "config.yaml", profile=profile), profile)
    except KeyboardInterrupt:
        pass
