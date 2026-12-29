"""External pure-vision camera/capture IO utilities (zero memory reads).

Absorbs battle-tested external-vision patterns from:
- learncodebygaming/opencv_tutorials : background latest-frame capture thread (zero VideoCapture lag)
- lehmenkuehler/camera-triggerbot    : 4-corner perspective homography + camera exposure lock + frame-diff motion
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np


class ScreenHomography:
    """4-corner perspective warp turning a tilted USB webcam view into a crisp flat screen."""

    def __init__(
        self,
        src_corners: list[tuple[float, float]] | list[list[float]],
        out_size: tuple[int, int] = (1280, 960),
    ) -> None:
        if len(src_corners) != 4:
            raise ValueError("ScreenHomography requires exactly 4 corners: TL, TR, BR, BL")
        self.src_corners = [(float(x), float(y)) for x, y in src_corners]
        self.out_w = int(out_size[0])
        self.out_h = int(out_size[1])
        src = np.array(self.src_corners, dtype=np.float32)
        dst = np.array(
            [
                [0.0, 0.0],
                [float(self.out_w - 1), 0.0],
                [float(self.out_w - 1), float(self.out_h - 1)],
                [0.0, float(self.out_h - 1)],
            ],
            dtype=np.float32,
        )
        self._matrix = cv2.getPerspectiveTransform(src, dst)

    def warp(self, frame: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(
            frame,
            self._matrix,
            (self.out_w, self.out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "out_size": [self.out_w, self.out_h],
            "corners": [[round(x, 2), round(y, 2)] for x, y in self.src_corners],
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ScreenHomography":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        out_size = tuple(int(v) for v in data.get("out_size", [1280, 960]))
        return cls(data["corners"], out_size=(out_size[0], out_size[1]))


class LatestFrameCamera:
    """Producer-consumer background capture thread that always serves the newest frame.

    Eliminates OpenCV VideoCapture's 2..5 frame internal FIFO lag when the main bot
    thread is busy executing input actions (critical for USB cameras & capture cards).
    """

    def __init__(
        self,
        cap: Any,
        *,
        roi: tuple[int, int, int, int] | None = None,
        homography: ScreenHomography | None = None,
        lock_auto: bool = False,
    ) -> None:
        self._cap = cap
        self._roi = roi
        self._homography = homography
        self._ready = threading.Condition()
        self._stop = threading.Event()
        self._latest: np.ndarray | None = None
        self._latest_ts = 0.0
        self._frame_id = 0
        self._thread: threading.Thread | None = None

        # Reduce OS/driver FIFO buffering to 1 frame where supported
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if lock_auto:
            for prop, val in (
                (cv2.CAP_PROP_AUTOFOCUS, 0),
                (cv2.CAP_PROP_AUTO_WB, 0),
                (cv2.CAP_PROP_AUTO_EXPOSURE, 0.25),
            ):
                try:
                    self._cap.set(prop, val)
                except Exception:
                    pass

    def _transform(self, raw: np.ndarray) -> np.ndarray:
        frame = raw
        if self._roi is not None:
            x, y, w, h = self._roi
            frame = frame[y : y + h, x : x + w]
        if self._homography is not None:
            frame = self._homography.warp(frame)
        return frame

    def start(self) -> "LatestFrameCamera":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="latest-frame-camera", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            ok, raw = self._cap.read()
            if not ok or raw is None:
                time.sleep(0.01)
                continue
            # A warp can finish after the command even if the image arrived
            # during it. Timestamp the raw read before processing the pixels.
            now = time.monotonic()
            processed = self._transform(raw)
            with self._ready:
                self._latest = processed
                self._latest_ts = now
                self._frame_id += 1
                self._ready.notify_all()

    def peek_strip(self):
        """Non-consuming snapshot for input preemption during an active press."""
        with self._ready:
            if self._latest is None:
                return None, 0.
            strip, timestamp = self._latest[:320], self._latest_ts
        return strip.copy(), timestamp

    def read_latest(self, *, timeout: float = 0.5, after_id: int = -1,
                    copy: bool = True) -> tuple[np.ndarray | None, int, float]:
        """Wait for a newer frame, skipping backlog. Borrowed frames are read-only."""
        with self._ready:
            self._ready.wait_for(lambda: self._stop.is_set() or self._frame_id > after_id
                                 and self._latest is not None, timeout=max(0., timeout))
            if self._stop.is_set() or self._latest is None or self._frame_id <= after_id:
                return None, 0, 0.0
            # VideoCapture.read() supplies a new array. Publishing replaces the
            # reference, so consumers can hold this one without blocking a writer.
            frame, fid, timestamp = self._latest, self._frame_id, self._latest_ts
        if copy:
            frame = frame.copy()
        else:
            frame = frame.view()
            frame.setflags(write=False)
        return frame, fid, timestamp

    def close(self) -> None:
        with self._ready:
            self._stop.set()
            self._ready.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        try:
            self._cap.release()
        except Exception:
            pass


def compute_playfield_motion(
    prev_gray: np.ndarray | None, frame: np.ndarray
) -> tuple[float, np.ndarray]:
    """Ultra-lightweight (<0.5ms on J1900) center-3D-playfield frame-difference score.

    Samples only the upper-middle 3D world view (excluding player avatar, action bars,
    chat, minimap, and VisorField lamps) downscaled to 160x72 grayscale.
    Returns (mean_abs_diff, current_small_gray).
    """
    h, w = frame.shape[:2]
    y0, y1 = int(h * 0.16), int(h * 0.50)
    x0, x1 = int(w * 0.12), int(w * 0.80)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        empty = np.zeros((1, 1), dtype=np.uint8)
        return 0.0, empty
    small = cv2.resize(roi, (160, 72), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 99.0, gray
    diff = cv2.absdiff(gray, prev_gray)
    return float(diff.mean()), gray


def calibrate_camera_homography(
    camera: int, out_path: str | Path, *, out_size: tuple[int, int] = (1280, 960)
) -> ScreenHomography:
    """Interactive 4-corner click tool to calibrate a USB webcam aimed at a monitor."""
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 camera={camera}")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"无法从摄像头 camera={camera} 读取画面")

    points: list[tuple[float, float]] = []
    win = "Click 4 Monitor Corners: Top-Left -> Top-Right -> Bottom-Right -> Bottom-Left (ESC cancel)"

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((float(x), float(y)))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    try:
        while len(points) < 4:
            vis = frame.copy()
            for idx, (px, py) in enumerate(points):
                cv2.circle(vis, (int(px), int(py)), 6, (0, 255, 255), -1)
                cv2.putText(
                    vis, str(idx + 1), (int(px) + 8, int(py) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                )
            cv2.imshow(win, vis)
            if cv2.waitKey(30) & 0xFF == 27:
                raise RuntimeError("已取消摄像头四角透视校准")
    finally:
        cv2.destroyWindow(win)

    hom = ScreenHomography(points, out_size=out_size)
    hom.save(out_path)
    return hom
