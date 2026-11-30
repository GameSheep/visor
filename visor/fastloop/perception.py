"""感知线程：把可能很慢的视觉计算挪出控制环。

ECC/ORB 匹配一帧可能要 5~30ms。如果放在 20Hz 控制循环里同步执行，控制周期
会被视觉耗时拖长，刚好又是"越算越慢、越慢越偏"的那类故障。这里让感知线程
持续消费最新帧、只发布最新观测；控制线程永远拿现成的，拿不到就松键。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from .observation import SteerObservation

log = logging.getLogger(__name__)


class PerceptionWorker:
    def __init__(self, capture, estimator: Callable, *,
                 max_age_ms: float = 150.0,
                 clock: Callable[[], float] = time.perf_counter,
                 poll_s: float = 0.002) -> None:
        self._capture = capture
        self._estimator = estimator
        self._max_age_ms = float(max_age_ms)
        self._clock = clock
        self._poll_s = max(0.0005, float(poll_s))
        self._lock = threading.Lock()
        self._obs: SteerObservation | None = None
        self._obs_ts = 0.0
        self._frame_seq = -1
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.frames = 0
        self.stale = 0
        self.errors = 0
        self.misses = 0
        self.last_index = 0
        self.last_inliers = 0

    def start(self) -> "PerceptionWorker":
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="fastloop-perception", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "PerceptionWorker":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def latest(self) -> SteerObservation | None:
        with self._lock:
            obs = self._obs
            ts = self._obs_ts
        if obs is None:
            return None
        if (self._clock() - ts) * 1000.0 > self._max_age_ms:
            return None
        return obs

    def stats(self) -> dict:
        return {
            "frames": self.frames,
            "stale": self.stale,
            "errors": self.errors,
            "misses": self.misses,
            "keyframe": self.last_index,
            "inliers": self.last_inliers,
        }

    def _run(self) -> None:
        last_seq = -1
        while not self._stop.is_set():
            frame = self._capture.latest()
            if frame is None or frame.seq == last_seq:
                self._stop.wait(self._poll_s)
                continue
            last_seq = frame.seq
            age_ms = (self._clock() - frame.timestamp) * 1000.0
            if age_ms > self._max_age_ms:
                self.stale += 1
                continue
            try:
                observation = self._estimate(frame)
            except Exception:  # noqa: BLE001
                self.errors += 1
                log.exception("快环感知异常")
                observation = None
            self.frames += 1
            if observation is None:
                # 单帧匹配失败不等于车已经消失：保留上一条观测，让控制环
                # 在 max_age_ms 内继续用它；连续失败时 latest() 会自然过期。
                self.misses += 1
                continue
            self.last_index = int(getattr(self._estimator, "last_index", 0))
            self.last_inliers = int(getattr(self._estimator, "last_inliers", 0))
            self._publish(observation)

    def _estimate(self, frame):
        """兼容 `estimator(frame)` 和 `estimator.estimate(frame)` 两种写法。"""
        estimate = getattr(self._estimator, "estimate", None)
        if callable(estimate):
            return estimate(frame)
        return self._estimator(frame)

    def _publish(self, observation: SteerObservation | None) -> None:
        with self._lock:
            self._obs = observation
            self._obs_ts = self._clock()
            self._frame_seq = self.frames
