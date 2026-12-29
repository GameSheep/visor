import sys
import threading

import pytest


@pytest.fixture(autouse=True)
def isolated_task_data(tmp_path, monkeypatch):
    monkeypatch.setenv('VISOR_DATA', str(tmp_path))

from visor.config import ExecutorConfig
from visor.executor.windows_local import WindowExecutor
from visor.protocol import Command


class Desktop:
    def __init__(self):
        self.rect = (100, 120, 800, 600)
        self.position = (0, 0)
        self.events = []
        self.pressed = threading.Event()

    def physical_pixels(self):
        pass

    def region(self, hwnd):
        return self.rect

    def owns_point(self, hwnd, x, y):
        return True

    def cursor(self):
        return self.position

    def move(self, x, y):
        self.position = (x, y)

    def press(self, kind, code, down):
        self.events.append((kind, code, down))
        if down:
            self.pressed.set()


def executor():
    desktop = Desktop()
    return WindowExecutor(ExecutorConfig(), desktop, 1, desktop.rect, threading.Event()), desktop


def test_panic_interrupts_long_press():
    out, desktop = executor()
    worker = threading.Thread(target=out.execute, args=(Command(op="key_tap", key="A", hold_ms=5000),))
    worker.start()
    assert desktop.pressed.wait(1)
    out.panic()
    worker.join(1)
    assert not worker.is_alive()
    assert desktop.events == [("key", 65, True), ("key", 65, False)]
    assert not out.execute(Command(op="key_down", key="W"))


def test_click_expires_during_hover_without_pressing(monkeypatch):
    from types import SimpleNamespace
    from visor import protocol

    out, desktop = executor()
    out.cfg.mouse_path.enabled = False
    clock = SimpleNamespace(now=1.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(out, "_wait_input", lambda delay: setattr(clock, "now", 1.5))
    click = Command(op="mouse_click", x=20, y=30).with_deadline(1.45)
    assert out.execute_with_reason(click) == "frame_expired"
    assert desktop.position == (120, 150)
    assert not desktop.events and not out.held and not out.journal


def test_click_maps_client_pixels_and_focus_loss_blocks_next_action():
    out, desktop = executor()
    assert out.execute(Command(op="mouse_click", x=20, y=30))
    assert desktop.position == (120, 150)
    assert desktop.events == [("mouse", "left", True), ("mouse", "left", False)]
    desktop.rect = None
    assert not out.execute(Command(op="key_down", key="D"))
    assert out.stopped.is_set()
    assert len(desktop.events) == 2


class FakeOverlay:
    """假悬浮框：只记录调用，不建真窗口（测试里不该弹出任何东西）。"""

    def __init__(self):
        self.calls = []
        self.closed = False

    def start(self):
        return True

    def set(self, kind, text="", detail=""):
        self.calls.append((kind, text, detail))

    def stop(self):
        self.closed = True


@pytest.mark.skipif(sys.platform != "win32", reason="Windows global hotkeys")
def test_real_hotkeys_register_and_release_twice(monkeypatch):
    import run_webgame

    def exit_listener(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(run_webgame.time, "sleep", exit_listener)
    for _ in range(2):
        box = FakeOverlay()
        try:
            with pytest.raises(KeyboardInterrupt):
                run_webgame.listen(None, None, overlay=box)
        except RuntimeError as exc:
            # 1409 = 热键已被占用。开发机上正开着助手时必然撞上，这不是代码
            # 的问题 —— 但它会让整套测试红掉，看起来像回归。跳过并说明。
            if "1409" in str(exc):
                pytest.skip(f"F8/F9 被另一个进程占着（{exc}），关掉再跑")
            raise
        assert box.calls[0][0] == "idle", "启动时先显示待机"
        assert box.closed, "退出时必须把悬浮框关掉"


def test_overlay_set_before_start_is_a_noop():
    from visor.overlay import Overlay

    box = Overlay()
    box.set("running", "x")      # 不该抛
    box.stop()                   # 没起过也不该抛


def test_overlay_placement_stays_on_screen():
    """贴角算错了会把窗口放到屏幕外，表现就是"根本没有这个框"。

    屏幕尺寸取错（混合 DPI / Tk 报错）或窗口比屏幕还宽时都会踩到。这里不建
    真窗口，只验坐标：算出来的位置必须落在屏幕内。
    """
    from visor.overlay import Overlay

    class Root:
        def __init__(self):
            self.geo = None

        def winfo_screenwidth(self):
            return 0

        def winfo_screenheight(self):
            return 0

        def geometry(self, value):
            self.geo = value

    for corner in ("top-right", "top-left", "bottom-right", "bottom-left"):
        for sw, sh in ((1920, 1080), (800, 600), (100, 60)):
            box = Overlay(corner=corner)
            box._screen_size = lambda root, _s=(sw, sh): _s   # 钉住尺寸
            root = Root()
            box._place(root, 210, 52)
            x, y = (int(v) for v in root.geo.split("+")[1:])
            assert 0 <= x and x + 210 <= max(sw, 210), (corner, sw, sh, root.geo)
            assert 0 <= y and y + 52 <= max(sh, 52), (corner, sw, sh, root.geo)


@pytest.mark.skipif(not sys.platform == "win32", reason="Windows overlay")
def test_overlay_shows_and_updates(tmp_path):
    """真的建一个窗口：能起来、能改状态、能关掉，并且**该有的样式真的生效**。

    这些样式没有一条能靠"看起来对"验证 —— 设错了不报错，只在真机上表现为
    "被全屏浏览器挡住 / 挡住点游戏 / 被截进游戏画面"。所以逐位查。
    """
    import ctypes
    import time
    from ctypes import wintypes

    from visor import overlay as ov

    if not ov.available():
        pytest.skip("这台机器没有 tkinter")
    box = ov.Overlay(corner="top-left", width=200)
    assert box.start(), "悬浮框没起来"
    try:
        box.set("running", "1280×720", "12 fps · 0:05")
        deadline = time.time() + 3
        while time.time() < deadline and (box._shown or ("", "", ""))[0] != "running":
            time.sleep(0.05)
        assert box._shown is not None and box._shown[0] == "running"

        hwnd = box._hwnd
        assert hwnd, "拿不到窗口句柄，点穿/采集排除都设不上"
        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = wintypes.HWND
        assert int(user32.GetForegroundWindow() or 0) != int(hwnd), (
            "状态框一出来就把前台抢走了：接下来按 F8，程序看到的前台是它自己"
            "（python.exe），会判成「不是浏览器」直接拒掉")
        ex = user32.GetWindowLongW(hwnd, -20) & 0xFFFFFFFF
        assert ex & 0x8, "没置顶：全屏浏览器会把它压住"
        assert ex & 0x20, "没点穿：它会挡住点游戏"
        assert ex & 0x80, "没设 TOOLWINDOW：它会出现在 Alt-Tab 里"
        assert ex & 0x8000000, "没设 NOACTIVATE：它会抢走游戏焦点"
        user32.GetWindowDisplayAffinity.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        aff = wintypes.DWORD()
        assert user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(aff)), \
            "查不到采集排除状态"
        assert aff.value == 0x11, \
            f"没排除出画面采集（{aff.value:#x}）：它会被截进游戏画面"

        # 改文字会重新定位窗口。重定位之后这些样式必须还在，否则跑到一半
        # 它就变成"能被截进画面 / 挡鼠标"的普通窗口。
        box.set("running", "1280×720 · 很长的文字用来把窗口撑宽", "第 2/3 局")
        deadline = time.time() + 3
        while time.time() < deadline and "第 2/3 局" not in (box._shown or ("", "", ""))[2]:
            time.sleep(0.05)
        assert box._shown[2] == "第 2/3 局", box._shown
        ex = user32.GetWindowLongW(box._hwnd, -20) & 0xFFFFFFFF
        assert ex & 0x8 and ex & 0x20, f"重定位后样式丢了：{ex:#x}"
        assert user32.GetWindowDisplayAffinity(box._hwnd, ctypes.byref(aff))
        assert aff.value == 0x11, f"重定位后采集排除丢了（{aff.value:#x}）"
        assert int(user32.GetForegroundWindow() or 0) != int(box._hwnd), \
            "改文字重定位时又把前台抢走了"
    finally:
        box.stop()
    assert box._thread is None


@pytest.mark.skipif(not sys.platform == "win32", reason="Windows overlay")
def test_overlay_is_excluded_from_screen_capture():
    """状态框不能出现在采集到的画面里。

    这是整个悬浮框最要紧的一条：采集走的是同一套截屏 API，如果它被截进去，
    画面里就多出一块假的深色 UI，检测会把它当成游戏元素 —— 而且是"跑起来之后
    才出现"的那种，最难查。所以直接比"它在屏上"和"它不在屏上"两张同区域截图。
    """
    import time

    import numpy as np
    import pytest as _pytest

    mss = _pytest.importorskip("mss")
    from mss.exception import ScreenShotError

    from visor import overlay as ov

    def grab(rect):
        with mss.mss() as sct:
            return np.array(sct.grab(rect))[:, :, :3].astype(np.int16)

    if not ov.available():
        pytest.skip("这台机器没有 tkinter")
    box = ov.Overlay(corner="top-right")
    assert box.start()
    try:
        box.set("running", "1280×720", "12 fps · 0:07 · 第 2/3 局")
        time.sleep(0.8)
        import ctypes

        sw = ctypes.windll.user32.GetSystemMetrics(0)
        rect = {"left": sw - 470, "top": 0, "width": 470, "height": 120}
        try:
            on = grab(rect)
        except ScreenShotError:
            # 锁屏或没有活动桌面时 BitBlt 会失败。这条验的是「状态框会不会被截进去」，
            # 不是「这台机器能不能截屏」，别把环境问题记成回归。
            pytest.skip("当前会话截不了屏（锁屏或无桌面），本条只能在解锁的桌面上验证")
    finally:
        box.stop()
    time.sleep(0.6)
    off = grab(rect)

    changed = int((np.abs(on - off).max(axis=2) > 8).sum())
    area = on.shape[0] * on.shape[1]
    assert changed < area * 0.02, (
        f"状态框被截进了画面（{changed}/{area} 像素变了）："
        "采集会把它当成游戏元素")


@pytest.mark.skipif(not sys.platform == "win32", reason="Windows overlay")
def test_overlay_survives_restart():
    """F8 → F9 → F8：反复启停不能崩，也不能一起来就自己退出。

    两个坑都在第二次启动才露出来：
    1. 上一轮留在队列里的退出哨兵会让新窗口刚建好就关掉；
    2. Tcl 解释器如果被主线程回收，进程直接 access violation
       （`Tcl_AsyncDelete: async handler deleted by the wrong thread`）。
    """
    import time

    from visor import overlay as ov

    if not ov.available():
        pytest.skip("这台机器没有 tkinter")
    box = ov.Overlay(corner="bottom-right")
    for i in range(3):
        assert box.start(), f"第 {i + 1} 次没起来"
        box.set("running", f"1280×720 #{i}", "3 fps")
        deadline = time.time() + 3
        while time.time() < deadline and (box._shown or ("", "", ""))[0] != "running":
            time.sleep(0.05)
        assert box._shown and box._shown[1] == f"1280×720 #{i}", box._shown
        box.set("stopped", "已急停", "F8 重开")
        deadline = time.time() + 3
        while time.time() < deadline and (box._shown or ("", "", ""))[0] != "stopped":
            time.sleep(0.05)
        assert box._shown[0] == "stopped", box._shown
        box.stop()
        assert box._thread is None


def test_browser_process_names_are_recognised():
    """F8 只认前台进程名。漏一个常用浏览器，用户就只会看到"请切到浏览器"。"""
    from visor.executor.windows_local import is_browser

    for exe in ("chrome.exe", "msedge.exe", "QQBrowser.exe", "360se.exe",
                r"C:/Program Files/Sogou/SogouExplorer.exe"):
        assert is_browser(exe), exe
    for exe in ("Code.exe", "python.exe", "explorer.exe", ""):
        assert not is_browser(exe), exe


def test_session_starts_captures_and_stops(monkeypatch):
    """F8 按下之后的那条链路：建 Hub → 采集 → 检测 → 决策 → 停。

    用假桌面 + 假采集跑一遍。它不验证"认得多准"，只验证**这条链没有断**：
    接口对不上、Hub 少方法、停止后线程不退出，都会在这里露出来 —— 而这些
    只有真按 F8 才会发现，等发现时人已经在游戏里了。
    """
    import time

    import numpy as np

    import run_webgame
    from visor.config import AppConfig

    made = []

    class Capture:
        def __init__(self, region):
            self.region = region
            self.grabs = 0
            made.append(self)

        def grab(self):
            self.grabs += 1
            img = np.zeros((180, 320, 3), np.uint8)
            img[60:120, 100:220] = (40, 40, 40)
            return img

        def close(self):
            pass

    monkeypatch.setattr("visor.agent.capture.MsseCapture", Capture)

    cfg = AppConfig()
    cfg.capture.fps = 30.0
    cfg.decision.tick_hz = 5.0
    cfg.watchdog.enabled = False
    cfg.executor.min_action_interval_ms = 0

    desktop = Desktop()
    sess = run_webgame.Session(cfg, None, desktop, 1, desktop.rect)
    sess.thread.start()
    time.sleep(0.6)
    sess.stop()
    sess.thread.join(3)

    assert made and made[0].grabs > 1, "采集一帧都没跑到：F8 的链路根本没起来"
    assert not sess.thread.is_alive(), "F9 之后线程必须退出，否则按键可能还按着"
    assert not sess.output.held, "停下时要松开所有按住的键"
    assert sess.stopped.is_set()
