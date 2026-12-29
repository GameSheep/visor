"""Session-local hold deadlines and preemption. Only the decision thread can press."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass

from visor.protocol import Command

from .lamp_state import decode_lamp_frame

WALK_RENEW_S = 2.2


class InputInterrupted(RuntimeError):
    """The watcher already requested release. Discard the rest of this decision."""


@dataclass
class Release:
    reason: str
    detected: float
    requested: float
    finished: float
    ok: bool


def hazard(before, after):
    if after.combat and not before.combat:
        return "combat"
    if (after.player_dead, after.player_ghost) != (before.player_dead, before.player_ghost):
        return "life_changed"
    if after.drowning and not before.drowning:
        return "drowning"
    if after.zone_hash != before.zone_hash:
        return "zone_changed"
    if (after.dialog_open or after.service_panel or after.inventory_panel) and not (
            before.dialog_open or before.service_panel or before.inventory_panel):
        return "panel_opened"
    return None


class InputWatch:
    """A fresh observation can extend the observation window, never the hard hold limit."""

    FRAME_LIMIT = .45
    WALK_LIMIT = 3.3  # allow a missed renewal tick at 2.2s, stay below the 5s board watchdog

    def __init__(self, output, send, *, clock=time.monotonic):
        self.output, self.send, self.clock = output, send, clock
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.cancelled = threading.Event()
        self.released = threading.Event()
        self.result = None
        self.snap = None
        self.captured = self.hard_limit = 0.
        self.renew_at = 0.
        self.held = None
        self.held_generation = -1
        self.busy = False
        self.in_batch = False
        self.generation = 0
        self.worker = None
        self.probe = None
        self.previous_gate = output.action_gate

    def start(self, read_strip=None, close_strip=None):
        # Also fence the interval between emit's check and the executor acquiring
        # its cancellation token. stop_all bypasses this ordinary-action gate.
        self.output.action_gate = lambda: (
            not self.cancelled.is_set() and not self.closed.is_set()
            and (self.previous_gate is None or self.previous_gate()))
        self.worker = threading.Thread(target=self._deadlines, daemon=True, name="wow-hold-watch")
        self.worker.start()
        if read_strip:
            self.probe = threading.Thread(target=self._run, args=(read_strip, close_strip),
                                          daemon=True, name="wow-combat-watch")
            self.probe.start()

    def _deadlines(self):
        # Capturing pixels or decoding a corrupt strip can stall independently.
        while not self.closed.wait(.02):
            self.expire()

    def close(self):
        self.closed.set()
        if self.worker:
            self.worker.join()
            if self.probe:
                self.probe.join(timeout=1.)
            self.output.action_gate = self.previous_gate

    @contextmanager
    def batch(self, bot):
        with self.lock:
            self.in_batch = True
        try:
            yield
        finally:
            with self.lock:
                self.in_batch = False
                if bot.w_held and self.held == "W":
                    bot.w_refresh_at = self.renew_at

    def disarm(self):
        with self.lock:
            self.generation += 1
            self.held = self.snap = None
            self.renew_at = 0.

    def _run(self, read_strip, close_strip):
        last_read = None
        try:
            while not self.closed.wait(.02):
                with self.lock:
                    if self.cancelled.is_set() or not (self.held or self.busy or self.in_batch):
                        continue
                    token, snap, at, held = self.generation, self.snap, self.captured, self.held
                if snap is None:
                    continue
                try:
                    frame, captured = read_strip()
                    if (frame is None or captured <= at or captured == last_read
                            or self.clock() - captured >= self.FRAME_LIMIT):
                        continue
                    last_read = captured
                    newer = decode_lamp_frame(frame)
                    if newer is None or (snap.v2_ready and not newer.v2_ready):
                        continue
                    if snap.sample_seq is not None and (newer.sample_seq is None or
                            not 0 < (newer.sample_seq - snap.sample_seq) % 256 < 128):
                        continue
                    reason = hazard(snap, newer)
                    if reason and (held == "W" or reason != "panel_opened"):
                        self._trip(reason, token, self.clock())
                except Exception:
                    self._trip("probe_failed", token, self.clock())
        finally:
            if close_strip:
                close_strip()

    def _trip(self, reason, token, detected):
        with self.lock:
            if token != self.generation or self.cancelled.is_set() or self.closed.is_set():
                return False
            self.cancelled.set()
            self.held = None
            self.renew_at = 0.
        requested = self.clock()
        ok = False
        try:
            ok = self.output.execute(Command(op="stop_all")) is True
        except Exception:
            # Report failure to the owner. Never resume after a failed release.
            ok = False
        finally:
            self.result = Release(reason, detected, requested, self.clock(), ok)
            self.released.set()
        return True

    def expire(self):
        with self.lock:
            now, token = self.clock(), self.generation
            if not self.held or self.cancelled.is_set():
                return False
            if now >= self.hard_limit:
                reason = "hold_expired"
            elif now >= self.captured + self.FRAME_LIMIT:
                reason = "feedback_expired"
            else:
                return False
        return self._trip(reason, token, now)

    def observe(self, snap, captured):
        """Called only for samples admitted by the main loop's sequence and heartbeat checks."""
        if self.expire() or self.cancelled.is_set():
            return False
        with self.lock:
            if self.cancelled.is_set():
                return False
            reason = None
            if self.held and self.snap is not None:
                reason = hazard(self.snap, snap)
                if not reason and (captured <= self.captured or self.clock() - captured >= self.FRAME_LIMIT):
                    return False
                if not reason and self.snap.sample_seq is not None and (snap.sample_seq is None
                        or not 0 < (snap.sample_seq - self.snap.sample_seq) % 256 < 128):
                    return False
                if not reason and not snap.ready and not snap.player_ghost:
                    reason = "not_ready"
            self.generation += 1
            token = self.generation
            self.snap, self.captured = snap, captured
        if reason:
            self._trip(reason, token, self.clock())
        return not self.cancelled.is_set()

    def consume(self):
        if not self.cancelled.is_set():
            return None
        self.released.wait()
        with self.lock:
            result = self.result
            self.result = None
            if result and result.ok:
                self.generation += 1
                self.snap = None
                self.released.clear()
                self.cancelled.clear()
            return result

    def emit(self, cmd):
        if cmd.op not in ("key_up", "stop_all"):
            self.expire()
        with self.lock:
            if self.cancelled.is_set() or self.closed.is_set():
                raise InputInterrupted("input_preempted")
            if cmd.op == "key_down":
                now = self.clock()
                if self.snap is None or now >= self.captured + self.FRAME_LIMIT:
                    raise RuntimeError("frame_expired")
                if cmd.key == "W" and self.snap.combat:
                    raise RuntimeError("combat_walk_blocked")
                if self.held is not None and self.held != cmd.key:
                    raise RuntimeError("hold_conflict")
                if self.held == cmd.key and (self.held_generation == self.generation or now < self.renew_at):
                    raise RuntimeError("renewal_denied")
            self.busy = cmd.op not in ("key_up", "stop_all")
        try:
            result = self.send(cmd)
        except RuntimeError as exc:
            if self.cancelled.is_set():
                raise InputInterrupted("input_preempted") from exc
            raise
        finally:
            with self.lock:
                self.busy = False
        with self.lock:
            if self.cancelled.is_set():
                raise InputInterrupted("input_preempted")
            if result is not False:
                if cmd.op == "key_down":
                    self.held = cmd.key
                    self.held_generation = self.generation
                    ack = self.clock()
                    self.renew_at = ack + WALK_RENEW_S if cmd.key == "W" else 0.
                    self.hard_limit = ack + (self.WALK_LIMIT if cmd.key == "W" else self.FRAME_LIMIT)
                elif cmd.op == "stop_all" or (cmd.op == "key_up" and cmd.key == self.held):
                    self.held = None
                    self.renew_at = 0.
        return result
