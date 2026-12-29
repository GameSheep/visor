"""Capture and input scoped to one foreground game window on Windows."""

import threading
import time

from visor.agent.capture import MsseCapture
from visor.config import ExecutorConfig
from visor.executor.windows_local import WindowExecutor
from visor.protocol import Command


class ForegroundGame:
    def __init__(self, desktop, executable):
        self.desktop = desktop
        self.hwnd = desktop.user.GetForegroundWindow()
        self.stop = threading.Event()
        self.stop_reason = None
        self.stop_report = None
        self.region = desktop.region(self.hwnd)
        if isinstance(executable, str):
            self.executables = frozenset({executable.casefold()})
            self.executable = executable.casefold()
        else:
            exes = [str(e).casefold() for e in executable if str(e).strip()]
            self.executables = frozenset(exes)
            self.executable = exes[0] if exes else ""
        if not self.region or not self.active():
            raise RuntimeError("指定游戏未在前台")
        self.capture = MsseCapture(self.region)
        cfg = ExecutorConfig(screen_w=self.region[2], screen_h=self.region[3])
        cfg.mouse_path.enabled = False
        cfg.mash.enabled = False
        self.output = WindowExecutor(cfg, desktop, self.hwnd, self.region, self.stop)

        self._watcher = threading.Thread(target=self._watch_focus, daemon=True)
        self._watcher.start()

    def _watch_focus(self):
        while not self.stop.wait(0.025):
            if self.desktop.user.GetAsyncKeyState(0x7B) & 0x8000:
                self.emergency_stop()
                return
            if self.desktop.user.GetForegroundWindow() != self.hwnd:
                self.emergency_stop("focus_loss")
                return

    def emergency_stop(self, reason="F12"):
        # The key may be up again by the time the owner joins the watcher.
        detected = time.monotonic()
        if reason == "F12":
            self.stop_reason = reason
        self.stop.set()
        started = time.monotonic()
        released = self.output.panic()
        self.stop_report = (reason, detected, started, time.monotonic(), released is True)

    def strip_probe(self, roi):
        # MSS objects belong to their creating thread. Open lazily on the
        # watcher, and read only the top of the same client region.
        left, top, width, height = self.region
        x, y, w, h = roi or (0, 0, width, height)
        region = left+x, top+y, min(w, width-x), min(320, h, height-y)
        capture = None

        def read():
            nonlocal capture
            if self.stop.is_set():
                return None, 0.
            if capture is None:
                capture = MsseCapture(region)
            return capture.grab(), time.monotonic()

        def close():
            if capture is not None:
                capture.close()

        return read, close

    def active(self):
        return (
            not self.stop.is_set()
            and self.desktop.region(self.hwnd) == self.region
            and self.desktop.foreground_exe().casefold() in self.executables
        )

    def emit(self, cmd):
        for attempt in range(2):
            if self.desktop.user.GetAsyncKeyState(0x7B) & 0x8000:
                self.emergency_stop()
                raise RuntimeError("F12")
            if not self.active():
                raise RuntimeError("window_inactive")
            reason = self.output.execute_with_reason(cmd)
            if reason is None:
                return
            # Limiter rejection happens before physical output, so only this failure is retryable.
            if reason != "rate_limited" or attempt:
                raise RuntimeError(reason)

    def close(self):
        self.stop.set()
        self._watcher.join()
        try:
            return self.output.execute(Command(op="stop_all"))
        finally:
            self.capture.close()
