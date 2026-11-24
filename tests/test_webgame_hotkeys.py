import sys
import threading

import pytest

from autogame.config import ExecutorConfig
from autogame.executor.windows_local import WindowExecutor
from autogame.protocol import Command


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


def test_click_maps_client_pixels_and_focus_loss_blocks_next_action():
    out, desktop = executor()
    assert out.execute(Command(op="mouse_click", x=20, y=30))
    assert desktop.position == (120, 150)
    assert desktop.events == [("mouse", "left", True), ("mouse", "left", False)]
    desktop.rect = None
    assert not out.execute(Command(op="key_down", key="D"))
    assert out.stopped.is_set()
    assert len(desktop.events) == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows global hotkeys")
def test_real_hotkeys_register_and_release_twice(monkeypatch):
    import run_webgame

    def exit_listener(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(run_webgame.time, "sleep", exit_listener)
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            run_webgame.listen(None, None)


def test_browser_process_names_are_recognised():
    """F8 只认前台进程名。漏一个常用浏览器，用户就只会看到"请切到浏览器"。"""
    from autogame.executor.windows_local import is_browser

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
    from autogame.config import AppConfig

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

    monkeypatch.setattr("autogame.agent.capture.MsseCapture", Capture)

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
