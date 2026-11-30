"""Timing and evidence primitives shared by game adapters."""

from __future__ import annotations

import threading
import time
from typing import Hashable


class StableSignal:
    """Measure how long successive observations agree on the same state."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._value: Hashable = None
        self._since: float | None = None

    def observe(self, value: Hashable, *, now: float) -> float:
        if self._since is None or value != self._value:
            self._value = value
            self._since = now
        return now - self._since


def corroborated_preview_risk(preview: float, contact: float, *, path_verified: bool) -> float:
    """Limit a distant hazard estimate when an independently verified path and nearby view agree."""
    if path_verified:
        return max(contact, min(preview, contact + 0.16))
    return max(preview, contact)


class TimedKeys:
    """Hold a set of keys independently of observation latency, using absolute release deadlines."""

    def __init__(self) -> None:
        self._held: set[str] = set()
        self._key_lock = threading.Lock()
        self._key_deadlines: dict[str, float] = {}
        self._release_timer: threading.Timer | None = None

    def _send(self, key: str, down: bool) -> bool:
        raise NotImplementedError

    def _schedule_release(self) -> None:
        if self._release_timer is not None:
            self._release_timer.cancel()
            self._release_timer = None
        if self._key_deadlines:
            deadline = min(self._key_deadlines.values())
            timer = threading.Timer(max(0.0, deadline - time.monotonic()), self._release_expired_keys)
            timer.daemon = True
            self._release_timer = timer
            timer.start()

    def _release_expired_keys(self) -> None:
        with self._key_lock:
            if threading.current_thread() is not self._release_timer:
                return
            now = time.monotonic()
            for key, deadline in list(self._key_deadlines.items()):
                if deadline <= now:
                    self._send(key, False)
                    self._held.discard(key)
                    del self._key_deadlines[key]
            self._schedule_release()

    def set_keys(self, desired: set[str], *, deadlines: dict[str, float] | None = None) -> None:
        norm = {key.upper() for key in desired}
        with self._key_lock:
            requested = deadlines or {}
            now = time.monotonic()
            norm.difference_update(key for key, deadline in requested.items() if deadline <= now)
            limits = {key: requested[key] for key in norm if key in requested}
            for key in sorted(self._held - norm):
                self._send(key, False)
                self._held.discard(key)
            for key in sorted(norm - self._held):
                if self._send(key, True):
                    self._held.add(key)
            if limits != self._key_deadlines:
                self._key_deadlines = limits
                self._schedule_release()

    def release_all(self) -> None:
        self.set_keys(set())
