"""Capture and input scoped to one foreground game window on Windows."""

import threading

from visor.agent.capture import MsseCapture
from visor.config import ExecutorConfig
from visor.executor.windows_local import WindowExecutor
from visor.protocol import Command


class ForegroundGame:
    def __init__(self, desktop, executable):
        self.desktop = desktop
        self.hwnd = desktop.user.GetForegroundWindow()
        self.stop = threading.Event()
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
            if (
                self.desktop.user.GetForegroundWindow() != self.hwnd
                or self.desktop.user.GetAsyncKeyState(0x7B) & 0x8000
            ):
                self.stop.set()
                self.output.panic()
                return

    def active(self):
        return (
            not self.stop.is_set()
            and self.desktop.region(self.hwnd) == self.region
            and self.desktop.foreground_exe().casefold() in self.executables
        )

    def emit(self, cmd):
        for attempt in range(2):
            if self.desktop.user.GetAsyncKeyState(0x7B) & 0x8000:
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
            self.output.execute(Command(op="stop_all"))
        finally:
            self.capture.close()
