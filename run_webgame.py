"""F8 在当前浏览器开始，F9 全局急停。"""

import argparse
import asyncio
import ctypes
from hashlib import sha256
from ctypes import wintypes as wt
import logging
import os
from queue import SimpleQueue
from pathlib import Path
import sys
import threading
import time

import yaml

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
        self.teaching = False
        self.teach_points = SimpleQueue()
        self.guide_status = ""

    @property
    def region_label(self) -> str:
        w, h = self.output.region[2], self.output.region[3]
        return f"{w}×{h}"

    def status_line(self) -> str:
        """一行状态：第几局 · 帧率 · 跑了多久。"""
        if not self.started_at:
            return "启动中…"
        if getattr(self, "guide_status", ""):
            return self.guide_status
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
        title = getattr(self.output.desktop, "window_title", lambda hwnd: "")(self.output.hwnd)
        self.browser_window = bool(self.output.desktop.browser()) if title else True
        if "九梦仙域" in title and (self.profile is None or self.profile.id == "jiumeng_web"):
            from autogame.jiumeng import click_guide
            await click_guide(self)
            return
        if self.profile is None and title and not any(word in title.lower() for word in ("火炬之光", "torchlight")):
            from autogame.webgame_teach import play_taught
            self.started_at = time.time()
            await play_taught(self, title)
            return
        log.info("使用场景适配包 %s，窗口 %s", self.profile.id if self.profile else "火炬之光默认模板", title)
        hub = Hub(self.cfg, self.output, VisionPipeline(self.cfg.vision))
        from autogame.game_guides import guide_for, read_guides
        hub.fsm.arbiter.user_guide = guide_for(title, read_guides())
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


def _desktop_job(cfg, ident, goal, stopped, logfile):
    """每个目标启动新解释器，常驻热键监听器不缓存桌面执行代码。"""
    from autogame.desktop_agent import run_desktop_goal
    from autogame.desktop_posts import PostQueue
    from autogame.desktop_trace import trace
    from autogame.decision.model_io import observe_model_requests

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        filename=logfile, encoding="utf-8")
    logging.getLogger("autogame.model_io").setLevel(logging.INFO)
    queue = PostQueue()
    try:
        desktop = Desktop()
        desktop.physical_pixels()
        log.info("桌面任务 %s 使用新进程 PID=%d", ident, os.getpid())
        def log_request(service, model, provider):
            trace("model_request", f"调用 {service} · {model}",
                  job=ident[:8], service=service, model=model, provider=provider)

        with observe_model_requests(log_request):
            run_desktop_goal(cfg, desktop, queue, ident, goal, stopped)
    except Exception:
        log.exception("桌面任务初始化失败")
        queue.finish(ident, "桌面任务初始化失败，请查看日志")


def listen(cfg, profile, overlay=None, *, config_path=None, exit_requested=None):
    import multiprocessing
    from autogame.desktop_posts import PostQueue, describe
    from autogame.desktop_collector import collect_posts, focus_browser_tab
    posts = PostQueue()
    collecting = None
    collect_stop = threading.Event()
    collect_thread = None
    collection_window = None
    report_at = 0.0
    auto_check_at = 0.0
    last_report = ""
    desktop = Desktop()
    desktop.physical_pixels()
    user = desktop.user
    msg = wt.MSG()
    registered = []
    session = None
    pending = None
    stopped_at = 0.0
    last_ui = 0.0
    #: 这一份进程载入的是哪版代码。心跳只报这个值，不按磁盘重算 ——
    #: 否则"进程还在跑旧代码"这件事就永远看不出来了。
    from autogame.desktop_build import beat as beat_build, stamp as build_stamp
    loaded_build = build_stamp()
    loaded_at = time.time()
    beat_at = 0.0

    # 悬浮框：全屏浏览器下控制台看不见，得有个东西告诉你"在跑 / 停了 / 第几局"。
    # 它坏掉不该拖死游戏，所以建不起来就只是没有它。
    if overlay is not None:
        overlay.set("idle", "", "F8 开始 · F9 急停")

    def start_collection(browser_hwnd):
        nonlocal collecting, collection_window, last_report, pending, collect_thread, collect_stop
        region = desktop.region(browser_hwnd) if browser_hwnd else None
        if not browser_hwnd or not region:
            return False
        collect_cfg = load_config(config_path, profile=profile) if config_path else cfg
        collect_stop = threading.Event()
        collecting = posts.start(desktop.window_title(browser_hwnd))
        if not collecting:
            return False
        collection_window = browser_hwnd
        last_report = ""
        pending = None
        collect_thread = threading.Thread(
            target=collect_posts,
            args=(collect_cfg, desktop, browser_hwnd, region, posts, collecting, collect_stop),
            name="desktop-collect",
            daemon=True,
        )
        collect_thread.start()
        return True

    def stop():
        nonlocal stopped_at, pending, collecting, collect_thread
        if collecting:
            collect_stop.set()
            posts.cancel()
            log.info("采集状态：%s", posts.snapshot().get("state"))
            collecting = None
            collect_thread = None
        pending = None
        stopped_at = time.monotonic()
        if session and (not session.stopped.is_set() or session.output.held):
            session.stop()
            if overlay is not None:
                overlay.set("stopped", "", "F8 重开")
            log.info("已停止，可按 F8 重新开始")

    # 系统前台切换事件保留瞬间切走又切回的情况。按键和鼠标每次输出还会再查窗口。
    callback_type = ctypes.WINFUNCTYPE(None, wt.HANDLE, wt.DWORD, wt.HWND,
                                       wt.LONG, wt.LONG, wt.DWORD, wt.DWORD)

    @callback_type
    def foreground_changed(hook, event, hwnd, obj, child, tid, timestamp):
        if ((pending and hwnd != pending[0])
                or (session and not session.stopped.is_set() and hwnd != session.output.hwnd)):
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
        if user.RegisterHotKey(None, 0x76, 0x4000, 0x76):
            registered.append(0x76)
        else:
            log.warning("F7 已被占用，无法录入新按钮")
        posts.recover_interrupted()
        try:
            beat_build(loaded_build, loaded_at)
        except OSError:
            log.warning("写不了版本心跳，网页端将无法判断执行器是不是旧代码")
        log.info("就绪。在游戏窗口按 F8 开始，F9 急停，%s退出助手。",
                 "运行 start_webgame.cmd --stop " if exit_requested else "Ctrl+C ")
        while not (exit_requested and exit_requested()):
            while user.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                if msg.message == 0x0312:  # WM_HOTKEY
                    if msg.wParam == 0x76:
                        if session and getattr(session, "teaching", False) and not session.stopped.is_set():
                            if desktop.region(session.output.hwnd) == session.output.region:
                                session.teach_points.put(desktop.cursor())
                    elif msg.wParam == 0x78:
                        posts.cancel()
                        if overlay is not None:
                            overlay.set("stopped", "已急停", "F8 重开")
                        stop()
                    elif msg.wParam == 0x77:
                        if session is not None and session.thread.is_alive() and not session.stopped.is_set():
                            # 上一次还没停就再按 F8：以前这里是**静默跳过**的，
                            # 用户只看到"按了没反应"。现在说清楚。
                            log.info("上一轮还在跑，先按 F9 停，再按 F8 重开")
                            if overlay is not None:
                                overlay.set("running", session.region_label,
                                            "已在运行 · F9 先停")
                            continue
                        hwnd = desktop.browser() or desktop.user.GetForegroundWindow()
                        if collecting:
                            log.info("采集正在运行，可按 F9 停止")
                            continue
                        snap = posts.snapshot()
                        if snap.get("state") == "pending":
                            if snap.get("kind") == "goal":
                                continue
                            if not start_collection(desktop.browser()):
                                log.info("请先把浏览器切到前台再按 F8 开始采集")
                            continue
                        if hwnd and not desktop.window_title(hwnd):
                            hwnd = None
                        region = desktop.region(hwnd) if hwnd else None
                        if region:
                            pending = (hwnd, region)
                            if overlay is not None and session and session.thread.is_alive():
                                overlay.set("stopped", "正在结束上一轮", "随后重新开始")
                        else:
                            pending = None
                            stopped_at = time.monotonic()
                            # 说清"前台现在是谁"：否则用户只看到"请切到浏览器"，
                            # 不知道该切哪个窗口，也不知道是浏览器没被认出来。
                            front = desktop.foreground_exe() or "（取不到进程名）"
                            if overlay is not None:
                                overlay.set("error", "未找到游戏窗口", f"当前前台：{front}")
                            log.info("请先把游戏窗口切到最前面，再按 F8"
                                     "（当前前台：%s）", front)
                else:
                    user.TranslateMessage(ctypes.byref(msg))
                    user.DispatchMessageW(ctypes.byref(msg))
            if session and not session.stopped.is_set() and desktop.region(session.output.hwnd) != session.output.region:
                stop()
            if pending:
                hwnd, region = pending
                if desktop.region(hwnd) != region:
                    stop()
                elif session is None or not session.thread.is_alive():
                    pending = None
                    if session and session.output.held:
                        stop()
                    if session and session.output.held:
                        log.error("仍有程序按住的键未释放，请按 F9 重试")
                        if overlay is not None:
                            overlay.set("error", "松键失败", "按 F9 重试")
                    else:
                        try:
                            session_cfg = load_config(config_path, profile=profile) if config_path else cfg
                        except (ValueError, OSError, yaml.YAMLError):
                            # 配置解析异常可能包含密钥原文，只报告文件位置。
                            stopped_at = time.monotonic()
                            log.error("读取配置失败，请检查 %s 及其 runtime 覆盖文件后再按 F8", config_path)
                            if overlay is not None:
                                overlay.set("error", "配置读取失败", "检查配置后按 F8")
                            continue
                        session = Session(session_cfg, profile, desktop, hwnd, region)
                        session.thread.start()
                        if overlay is not None:
                            overlay.set("running", session.region_label, "启动中…")
                        log.info("开始采集前台窗口区域 %s", region)
            # 半秒刷一次：帧率/局数/时长，只在真变化时重画
            now = time.monotonic()
            if time.time() >= beat_at:
                beat_at = time.time() + 15.0
                try:
                    beat_build(loaded_build, loaded_at)
                except OSError:
                    pass
            if not collecting and now >= auto_check_at:
                auto_check_at = now + 0.5
                snap = posts.snapshot()
                if snap.get("state") == "pending" and snap.get("auto_start"):
                    if session and not session.stopped.is_set():
                        session.stop()
                    if snap.get("kind") == "goal":
                        collect_cfg = load_config(config_path, profile=profile) if config_path else cfg
                        spawn = multiprocessing.get_context("spawn")
                        collect_stop = spawn.Event()
                        collecting = posts.start(snap.get("goal", ""))
                        if collecting:
                            collection_window = None
                            last_report = ""
                            pending = None
                            log.info("收到桌面智能体目标：%s", snap.get("goal", ""))
                            logfile = next((h.baseFilename for h in logging.getLogger().handlers
                                            if isinstance(h, logging.FileHandler)), None)
                            collect_thread = spawn.Process(
                                target=_desktop_job,
                                args=(collect_cfg, collecting, snap["goal"], collect_stop, logfile),
                                name="desktop-agent",
                                daemon=True,
                            )
                            try:
                                collect_thread.start()
                            except OSError:
                                posts.finish(collecting, "未能启动桌面执行进程")
                                collect_thread = None
                                collecting = None
                    else:
                        log.info("收到自动采集任务，正在切换浏览器到 NodeSeek 标签页…")
                        browser_hwnd = focus_browser_tab(desktop, "nodeseek")
                        if not start_collection(browser_hwnd):
                            log.warning("未找到可用的浏览器窗口，请打开 Chrome 后按 F8 或重试")
                            posts.cancel("未找到浏览器窗口")
            if collecting and now >= report_at:
                report_at = now + 0.4
                job = posts.snapshot()
                if job.get("state") == "running" and collection_window and desktop.user.GetForegroundWindow() != collection_window:
                    stop()
                else:
                    report = describe(job)
                    if report != last_report:
                        log.info("桌面任务状态 %s · 已采集 %d 条", job.get("state"), len(job.get("posts") or []))
                        last_report = report
                    if job.get("state") != "running" or job.get("id") != collecting or (collect_thread and not collect_thread.is_alive()):
                        if job.get("state") == "running" and job.get("id") == collecting:
                            posts.finish(collecting, "桌面执行器已退出，已保留进度")
                        collect_stop.set()
                        collecting = None
                        collect_thread = None
            if overlay is not None and now - last_ui >= 0.5:
                last_ui = now
                if session and session.thread.is_alive() and not session.stopped.is_set():
                    overlay.set("running", session.region_label, session.status_line())
                elif not pending and now - stopped_at > 4.0:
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
    registered = []
    try:
        for vk, name in ((0x78, "F9"), (0x77, "F8")):
            if not user.RegisterHotKey(None, vk, 0x4000, vk):
                err = ctypes.get_last_error()
                log.error("注册 %s 失败（错误码 %s）。这个键被别的程序占着了，"
                          "或者已经有一个助手在跑。先关掉重复的进程。", name, err)
                return 1
            registered.append(vk)
            log.info("已注册 %s，请把游戏浏览器切到前台按一下。", name)
        log.info("现在每秒报告一次前台窗口。按 Ctrl+C 退出。")
        last = None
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
                         else "  ← 本机应用，F8 可绑定有标题的窗口")
            time.sleep(0.2)
    finally:
        for vk in registered:
            user.UnregisterHotKey(None, vk)
        if overlay is not None:
            overlay.stop()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", help="使用指定游戏 profile，默认使用当前 profile")
    parser.add_argument("--no-overlay", action="store_true",
                        help="不显示屏幕角上的状态框（排查它本身的问题时用）")
    parser.add_argument("--overlay", action="store_true", help="显示状态框")
    parser.add_argument("--background", action="store_true", help="后台监听，日志写入 logs/webgame.log")
    parser.add_argument("--stop", action="store_true", help="退出本项目的后台监听器")
    parser.add_argument("--overlay-corner", default="top-right",
                        choices=["top-right", "top-left", "bottom-right", "bottom-left"],
                        help="状态框贴哪个角（默认右上）")
    parser.add_argument("--diagnose", action="store_true",
                        help="只检查 F8/F9 热键和前台窗口，不开始采集（F8 没反应时用）")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("本机快捷键模式需要 Windows")
    os.chdir(ROOT)
    exit_requested = None
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        name = "Local\\AutoGameExit-" + sha256(os.path.normcase(str(ROOT)).encode()).hexdigest()[:20]
        kernel.CreateEventW.argtypes = [wt.LPVOID, wt.BOOL, wt.BOOL, wt.LPCWSTR]
        kernel.CreateEventW.restype = wt.HANDLE
        handle = kernel.CreateEventW(None, True, False, name)
        exists = ctypes.get_last_error() == 183
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        handle = wt.HANDLE(handle)
        if args.stop:
            if exists and not kernel.SetEvent(handle):
                raise ctypes.WinError(ctypes.get_last_error())
            sys.exit(0)
        if exists:
            sys.exit(0)
        exit_requested = lambda: kernel.WaitForSingleObject(handle, 0) == 0
        (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        filename=ROOT / "logs/webgame.log" if args.background else None, encoding="utf-8")
    box = None
    logging.getLogger("autogame.model_io").setLevel(logging.INFO)
    if args.no_overlay or not args.overlay:
        log.info("无浮窗模式，F8 开始，F9 停止操作。")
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
        listen(None, profile, overlay=box, config_path=ROOT / "config.yaml", exit_requested=exit_requested)
    except KeyboardInterrupt:
        pass
    except Exception:
        log.exception("快捷键助手退出")
        raise
    finally:
        if box is not None:
            box.stop()
