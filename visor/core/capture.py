"""Pure-vision frame capture sources (Screen / USB Camera / Simulator / Replay).

All sources obey the exact same minimal contract: `grab() -> FramePacket | None`.
Zero game hooks, zero memory reads, zero addon pixel strips.
"""

from __future__ import annotations

import abc
import time
from typing import Callable

import cv2
import numpy as np

from .contracts import FramePacket


class FrameSource(abc.ABC):
    """Abstract pure-vision frame provider."""

    name: str = "base"

    def __init__(self) -> None:
        self._seq = 0

    def _wrap(self, frame: np.ndarray | None) -> FramePacket | None:
        if frame is None or frame.size == 0:
            return None
        self._seq += 1
        return FramePacket(
            frame=np.ascontiguousarray(frame),
            ts=time.monotonic(),
            seq=self._seq,
            source=self.name,
        )

    @abc.abstractmethod
    def grab(self) -> FramePacket | None: ...

    def close(self) -> None:
        pass


class ScreenFrameSource(FrameSource):
    """Captures desktop/region pixels via dxcam (GPU) or mss (CPU fallback)."""

    name = "screen"

    def __init__(
        self,
        backend: str = "auto",
        region: tuple[int, int, int, int] | None = None,
        monitor: int = 1,
    ) -> None:
        super().__init__()
        from ..agent.capture import build_capture

        self._cap = build_capture(backend, list(region) if region else None, monitor=monitor)
        self.name = f"screen:{self._cap.name}"

    def grab(self) -> FramePacket | None:
        return self._wrap(self._cap.grab())

    def close(self) -> None:
        self._cap.close()


class USBCameraFrameSource(FrameSource):
    """Captures frames from a USB camera or HDMI-to-USB capture card (J1900 target)."""

    name = "usb_camera"

    def __init__(
        self,
        device_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        roi: tuple[int, int, int, int] | None = None,
    ) -> None:
        super().__init__()
        self._roi = roi
        cap = cv2.VideoCapture(device_index)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开 USB 摄像头/采集卡 device_index={device_index}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        cap.set(cv2.CAP_PROP_FPS, float(fps))
        self._cap = cap
        self.name = f"usb_camera:{device_index}"

    def grab(self) -> FramePacket | None:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        if self._roi is not None:
            x, y, w, h = self._roi
            frame = frame[y:y + h, x:x + w]
        return self._wrap(frame)

    def close(self) -> None:
        try:
            self._cap.release()
        except Exception:
            pass


class CallableFrameSource(FrameSource):
    """Adapter for interactive simulators, video files, or deterministic testbeds."""

    def __init__(
        self,
        fn: Callable[[], np.ndarray | None],
        *,
        clock: Callable[[], float] | None = None,
        name: str = "sim",
    ) -> None:
        super().__init__()
        self._fn = fn
        self._clock = clock or time.monotonic
        self.name = name

    def grab(self) -> FramePacket | None:
        frame = self._fn()
        if frame is None or frame.size == 0:
            return None
        self._seq += 1
        return FramePacket(
            frame=np.ascontiguousarray(frame),
            ts=float(self._clock()),
            seq=self._seq,
            source=self.name,
        )
