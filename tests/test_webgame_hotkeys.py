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
