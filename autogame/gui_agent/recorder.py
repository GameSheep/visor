"""Background MP4 screen recorder for real desktop task verification."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


class ScreenRecorder:
    """Records frames from a capture callback into an MP4 video file."""

    def __init__(
        self,
        out_path: str | Path,
        grab_fn: Callable[[], np.ndarray | None],
        *,
        fps: float = 10.0,
    ) -> None:
        self.out_path = Path(out_path)
        self.grab_fn = grab_fn
        self.fps = max(1.0, float(fps))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.frames_written = 0
        self.error: str = ""

    def start(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        writer = None
        interval = 1.0 / self.fps
        try:
            while not self._stop.is_set():
                t0 = time.monotonic()
                frame = self.grab_fn()
                if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
                    if frame.ndim == 3 and frame.shape[2] == 4:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                    if writer is None:
                        h, w = frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (w, h))
                    writer.write(frame)
                    self.frames_written += 1
                elapsed = time.monotonic() - t0
                self._stop.wait(max(0.01, interval - elapsed))
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            if writer is not None:
                writer.release()

    def stop(self) -> Path:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return self.out_path
