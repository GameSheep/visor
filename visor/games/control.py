"""Timing and evidence primitives shared by game adapters."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Hashable


def clamp_params(
    params: Mapping[str, Any] | None,
    bounds: Mapping[str, tuple[float, float]],
    defaults: Mapping[str, float],
    *,
    ndigits: int = 4,
) -> dict[str, float]:
    """Return a parameter dict seeded by `defaults` and clamped strictly inside `bounds`."""
    out = {k: float(v) for k, v in defaults.items()}
    if not params:
        return out
    for k, (lo, hi) in bounds.items():
        if k in params:
            try:
                out[k] = round(max(float(lo), min(float(hi), float(params[k]))), ndigits)
            except (TypeError, ValueError):
                pass
    return out


class ExcursionMonitor:
    """Count sustained threshold excursions with hysteresis (immune to 1-frame spikes).

    Reusable across games: off-track boundary exits in racers, standing in AoE hazard zones
    in ARPGs/MMOs, or drifting outside a safe corridor.
    """

    def __init__(
        self,
        *,
        enter_threshold: float,
        exit_threshold: float,
        enter_s: float = 0.25,
        exit_s: float = 0.20,
    ) -> None:
        self.enter_threshold = float(enter_threshold)
        self.exit_threshold = float(exit_threshold)
        self.enter_s = float(enter_s)
        self.exit_s = float(exit_s)
        self.events: int = 0
        self.immediate_events: int = 0
        self.active: bool = False
        self._over_since: float | None = None
        self._clear_since: float | None = None
        self._last_immediate: bool = False

    def observe(
        self,
        value: float | None,
        *,
        now: float,
        immediate: bool = False,
        enter_threshold: float | None = None,
        exit_threshold: float | None = None,
    ) -> bool:
        """Observe one measurement; return True only on the rising edge of a new excursion."""
        t = float(now)
        if immediate:
            triggered = not self._last_immediate
            self._last_immediate = True
            self.active = True
            self._over_since = None
            self._clear_since = None
            if triggered:
                self.events += 1
                self.immediate_events += 1
                return True
            return False
        self._last_immediate = False

        if value is None:
            return False

        enter_th = self.enter_threshold if enter_threshold is None else float(enter_threshold)
        exit_th = self.exit_threshold if exit_threshold is None else float(exit_threshold)
        val = float(value)

        if self.active:
            if val <= exit_th:
                if self._clear_since is None:
                    self._clear_since = t
                elif (t - self._clear_since) >= self.exit_s:
                    self.active = False
                    self._clear_since = None
                    self._over_since = None
            else:
                self._clear_since = None
            return False

        if val >= enter_th:
            if self._over_since is None:
                self._over_since = t
            elif (t - self._over_since) >= self.enter_s:
                self.active = True
                self._over_since = None
                self._clear_since = None
                self.events += 1
                return True
        else:
            self._over_since = None
        return False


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

    def set_keys(self, desired: set[str], *, deadlines: dict[str, float] | None = None) -> set[str]:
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
            return self._held.copy()

    def release_all(self) -> None:
        self.set_keys(set())


def build_transfer_scoreboard(
    runs_by_target: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    fallback_attempt_s: float = 120.0,
) -> dict[str, Any]:
    """Compute the cross-game acceptance scoreboard across unseen target scenes/tracks.

    Standardizes the five core autonomy KPIs so racing, ARPG, and MMO adapters report
    on the exact same scale:
      - `first_pass_rate`: unseen scenes cleared cleanly on attempt 1
      - `unattended_pass_rate`: unseen scenes cleared cleanly within the attempt budget
      - `interventions_per_hour`: human takeovers / focus interruptions per hour of play
      - `repeat_error_rate`: fraction of incidents repeating in the same sector/zone
      - `mean_clean_finish_s`: mean completion time across clean verified runs
    """
    target_count = len(runs_by_target)
    first_passes = 0
    unattended_passes = 0
    total_interventions = 0
    total_active_s = 0.0
    clean_finish_times: list[float] = []
    repeat_rates: list[float] = []
    counter_steers_vals: list[float] = []
    heading_rms_vals: list[float] = []
    outside_pct_vals: list[float] = []
    dynamics_ticks_total = 0

    for attempts in runs_by_target.values():
        if not attempts:
            continue
        first = attempts[0]
        first_int = int(first.get("interventions", first.get("focus_pauses", 0)) or 0)
        if bool(first.get("verified")) and first_int == 0:
            first_passes += 1
        passed_unattended = False
        for a in attempts:
            interventions = int(a.get("interventions", a.get("focus_pauses", 0)) or 0)
            total_interventions += max(0, interventions)
            dur = a.get("seconds")
            if dur is None:
                dur = a.get("duration_s")
            dur_s = float(dur) if isinstance(dur, (int, float)) and dur > 0 else float(fallback_attempt_s)
            total_active_s += dur_s
            if bool(a.get("verified")) and interventions == 0:
                passed_unattended = True
                if isinstance(dur, (int, float)) and dur > 0:
                    clean_finish_times.append(float(dur))
            if isinstance(a.get("repeat_error_rate"), (int, float)):
                repeat_rates.append(float(a["repeat_error_rate"]))
            if isinstance(a.get("counter_steers"), (int, float)):
                counter_steers_vals.append(float(a["counter_steers"]))
            if isinstance(a.get("heading_rms_deg"), (int, float)):
                heading_rms_vals.append(float(a["heading_rms_deg"]))
            if isinstance(a.get("outside_route_pct"), (int, float)):
                outside_pct_vals.append(float(a["outside_route_pct"]))
            if isinstance(a.get("dynamics_ticks"), (int, float)):
                dynamics_ticks_total += int(a["dynamics_ticks"])
        if passed_unattended:
            unattended_passes += 1

    denom = max(1, target_count)
    interventions_per_hour = (
        round(total_interventions / (total_active_s / 3600.0), 2)
        if total_active_s > 0.0
        else 0.0
    )
    return {
        "target_count": target_count,
        "first_pass_rate": round(first_passes / denom, 3) if target_count else 0.0,
        "unattended_pass_rate": round(unattended_passes / denom, 3) if target_count else 0.0,
        "interventions_per_hour": interventions_per_hour,
        "repeat_error_rate": round(sum(repeat_rates) / len(repeat_rates), 3) if repeat_rates else 0.0,
        "mean_clean_finish_s": (
            round(sum(clean_finish_times) / len(clean_finish_times), 2)
            if clean_finish_times
            else None
        ),
        "mean_counter_steers": (
            round(sum(counter_steers_vals) / len(counter_steers_vals), 1)
            if counter_steers_vals
            else None
        ),
        "mean_heading_rms_deg": (
            round(sum(heading_rms_vals) / len(heading_rms_vals), 2)
            if heading_rms_vals
            else None
        ),
        "mean_outside_route_pct": (
            round(sum(outside_pct_vals) / len(outside_pct_vals), 2)
            if outside_pct_vals
            else None
        ),
        "dynamics_active_ticks": dynamics_ticks_total,
    }


@dataclass
class _PendingExpectation:
    kind: str
    issued_at: float
    due_at: float
    start_value: float
    expected_delta: float
    tolerance: float
    wrap_deg: bool = False
    meta: dict[str, Any] | None = None


class ActionOutcomeTracker:
    """Universal action-effect verifier: did the expected observable change happen?

    Each game adapter declares three quantities per key action:
      - `expected_delta`: anticipated change in a chosen observable
      - `wait_s`: reasonable settling time before judging the outcome
      - `actual_delta`: measured change once `wait_s` has elapsed

    Reusable across racing (steering -> heading delta, coast/brake -> speed drop),
    ARPGs (move -> target distance drop, cast -> cooldown/resource/HP delta), and MMOs.
    Persistent mismatch streaks provide an objective trigger to slow down, switch plan,
    or ask a VLM a targeted diagnostic question.
    """

    def __init__(self, *, max_history: int = 200) -> None:
        self._max_history = max(20, int(max_history))
        self.reset()

    def reset(self) -> None:
        self._pending: list[_PendingExpectation] = []
        self._records: deque[dict[str, Any]] = deque(maxlen=self._max_history)
        self.recent_mismatches: deque[dict[str, Any]] = deque(maxlen=32)
        self.mismatch_streak: int = 0
        self.max_mismatch_streak: int = 0
        self.total_checked: int = 0
        self.total_matched: int = 0
        self.total_mismatched: int = 0

    def interrupt(self) -> None:
        """Discard in-flight expectations across teleports, rescues, pauses, or scene loads."""
        self._pending.clear()

    def record_outcome(
        self,
        *,
        now: float,
        kind: str,
        expected: float,
        actual: float,
        tolerance: float,
        matched: bool | None = None,
        issued_at: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record an already-settled prediction vs actual outcome (e.g. corner edge or quest step)."""
        err = float(actual) - float(expected)
        is_matched = (abs(err) <= max(1e-4, float(tolerance))) if matched is None else bool(matched)
        self.total_checked += 1
        if is_matched:
            self.total_matched += 1
            self.mismatch_streak = 0
        else:
            self.total_mismatched += 1
            self.mismatch_streak += 1
            if self.mismatch_streak > self.max_mismatch_streak:
                self.max_mismatch_streak = self.mismatch_streak
        rec: dict[str, Any] = {
            "kind": str(kind),
            "issued_at": round(float(now if issued_at is None else issued_at), 3),
            "settled_at": round(float(now), 3),
            "expected": round(float(expected), 3),
            "actual": round(float(actual), 3),
            "error": round(err, 3),
            "matched": bool(is_matched),
        }
        if meta:
            rec["meta"] = dict(meta)
        self._records.append(rec)
        if not is_matched:
            self.recent_mismatches.append(rec)
        return rec

    def expect(
        self,
        *,
        now: float,
        kind: str,
        start_value: float | None,
        expected_delta: float,
        wait_s: float,
        tolerance: float,
        wrap_deg: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> bool:
        if start_value is None or not (math.isfinite(start_value) and math.isfinite(expected_delta)):
            return False
        if len(self._pending) >= 16:
            self._pending.pop(0)
        self._pending.append(
            _PendingExpectation(
                kind=str(kind),
                issued_at=float(now),
                due_at=float(now) + max(0.02, float(wait_s)),
                start_value=float(start_value),
                expected_delta=float(expected_delta),
                tolerance=max(1e-4, float(tolerance)),
                wrap_deg=bool(wrap_deg),
                meta=dict(meta) if meta else None,
            )
        )
        return True

    def observe(self, now: float, values: Mapping[str, float | None]) -> list[dict[str, Any]]:
        """Settle all expectations whose `wait_s` has elapsed and return newly settled outcomes."""
        if not self._pending:
            return []
        t = float(now)
        still_pending: list[_PendingExpectation] = []
        settled: list[dict[str, Any]] = []
        for item in self._pending:
            if t < item.due_at:
                still_pending.append(item)
                continue
            cur = values.get(item.kind)
            if cur is None or not math.isfinite(cur):
                continue
            raw_delta = float(cur) - item.start_value
            if item.wrap_deg:
                actual_delta = float((raw_delta + 180.0) % 360.0 - 180.0)
            else:
                actual_delta = raw_delta
            err = actual_delta - item.expected_delta
            # Match when within tolerance OR when same direction and at least 45% of expected magnitude
            same_sign = (item.expected_delta == 0.0) or (actual_delta * item.expected_delta > 0.0)
            matched = abs(err) <= item.tolerance or (
                same_sign and abs(actual_delta) >= 0.45 * abs(item.expected_delta)
                and abs(actual_delta) <= 1.85 * abs(item.expected_delta) + item.tolerance
            )
            self.total_checked += 1
            if matched:
                self.total_matched += 1
                self.mismatch_streak = 0
            else:
                self.total_mismatched += 1
                self.mismatch_streak += 1
                if self.mismatch_streak > self.max_mismatch_streak:
                    self.max_mismatch_streak = self.mismatch_streak
            rec: dict[str, Any] = {
                "kind": item.kind,
                "issued_at": round(item.issued_at, 3),
                "settled_at": round(t, 3),
                "expected": round(item.expected_delta, 3),
                "actual": round(actual_delta, 3),
                "error": round(err, 3),
                "matched": bool(matched),
            }
            if item.meta:
                rec["meta"] = item.meta
            self._records.append(rec)
            if not matched:
                self.recent_mismatches.append(rec)
            settled.append(rec)
        self._pending = still_pending
        return settled

    def summary(self) -> dict[str, Any]:
        by_kind: dict[str, dict[str, Any]] = {}
        for rec in self._records:
            k = str(rec["kind"])
            slot = by_kind.setdefault(k, {"checked": 0, "matched": 0, "abs_err_sum": 0.0})
            slot["checked"] += 1
            slot["matched"] += int(rec["matched"])
            slot["abs_err_sum"] += abs(float(rec["error"]))
        kind_summary = {
            k: {
                "checked": v["checked"],
                "match_rate": round(v["matched"] / max(1, v["checked"]), 3),
                "mae": round(v["abs_err_sum"] / max(1, v["checked"]), 3),
            }
            for k, v in by_kind.items()
        }
        return {
            "checked": self.total_checked,
            "matched": self.total_matched,
            "mismatched": self.total_mismatched,
            "match_rate": round(self.total_matched / max(1, self.total_checked), 3) if self.total_checked else 1.0,
            "mismatch_streak": self.mismatch_streak,
            "max_mismatch_streak": self.max_mismatch_streak,
            "by_kind": kind_summary,
        }


@dataclass(frozen=True)
class EvidenceConflict:
    """One concrete disagreement between two independent perception/belief channels."""

    channels: tuple[str, str]
    code: str
    severity: float
    detail: str


@dataclass(frozen=True)
class BeliefHealth:
    """Per-tick multi-channel self-awareness output."""

    position_ok: bool
    heading_ok: bool
    passability_ok: bool
    ui_state_ok: bool
    conflicts: tuple[EvidenceConflict, ...]
    cautious: bool
    caution_scale: float
    suppress_boost: bool
    primary_conflict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_ok": self.position_ok,
            "heading_ok": self.heading_ok,
            "passability_ok": self.passability_ok,
            "ui_state_ok": self.ui_state_ok,
            "cautious": self.cautious,
            "caution_scale": round(self.caution_scale, 3),
            "suppress_boost": self.suppress_boost,
            "primary_conflict": self.primary_conflict,
            "conflicts": [
                {
                    "channels": list(c.channels),
                    "code": c.code,
                    "severity": round(float(c.severity), 2),
                    "detail": c.detail,
                }
                for c in self.conflicts
            ],
        }


class EvidenceConflictMonitor:
    """Game-agnostic multi-channel belief consistency monitor with cautious-mode hysteresis.

    Tracks four independent belief dimensions (`position`, `heading`, `passability`, `ui_state`).
    When two evidence sources persistently disagree (`>= enter_s`), enters cautious mode
    (trimmed speed, no risky bursts) and logs the exact conflicting pair; once evidence
    agrees again for `>= recover_s`, restores full speed automatically.
    """

    def __init__(
        self,
        *,
        enter_s: float = 0.24,
        recover_s: float = 0.45,
        caution_speed_scale: float = 0.82,
        severe_speed_scale: float = 0.72,
        max_episodes: int = 128,
    ) -> None:
        self.enter_s = max(0.05, float(enter_s))
        self.recover_s = max(0.08, float(recover_s))
        self.caution_speed_scale = float(caution_speed_scale)
        self.severe_speed_scale = float(severe_speed_scale)
        self._max_episodes = max(16, int(max_episodes))
        self.reset()

    def reset(self) -> None:
        self._conflict_since: float | None = None
        self._clear_since: float | None = None
        self.cautious: bool = False
        self._active_episode: dict[str, Any] | None = None
        self.episodes: list[dict[str, Any]] = []
        self.cautious_ticks: int = 0
        self.conflict_ticks: int = 0
        self.recoveries: int = 0
        self._by_code: dict[str, int] = {}

    def observe(
        self,
        *,
        now: float,
        channels_ok: Mapping[str, bool],
        conflicts: Sequence[EvidenceConflict] = (),
    ) -> BeliefHealth:
        t = float(now)
        pos_ok = bool(channels_ok.get("position", True))
        hdg_ok = bool(channels_ok.get("heading", True))
        pass_ok = bool(channels_ok.get("passability", True))
        ui_ok = bool(channels_ok.get("ui_state", True))

        ordered = tuple(sorted(conflicts, key=lambda c: float(c.severity), reverse=True))
        top = ordered[0] if ordered else None
        max_sev = float(top.severity) if top is not None else 0.0
        has_conflict = top is not None and max_sev >= 0.45

        if has_conflict:
            self.conflict_ticks += 1
            self._clear_since = None
            if self._conflict_since is None:
                self._conflict_since = t
            # Severe conflicts (>= 0.85, e.g. occluded view or wrong-way) enter cautious mode faster
            need_s = min(self.enter_s, 0.12) if max_sev >= 0.85 else self.enter_s
            if not self.cautious and (t - self._conflict_since) >= need_s:
                self.cautious = True
                self._by_code[top.code] = self._by_code.get(top.code, 0) + 1
                self._active_episode = {
                    "start_t": round(self._conflict_since, 3),
                    "entered_caution_t": round(t, 3),
                    "end_t": round(t, 3),
                    "recovered": False,
                    "channels": list(top.channels),
                    "code": top.code,
                    "detail": top.detail,
                    "max_severity": round(max_sev, 2),
                }
                self.episodes.append(self._active_episode)
                if len(self.episodes) > self._max_episodes:
                    del self.episodes[:-self._max_episodes]
            elif self.cautious and self._active_episode is not None:
                self._active_episode["end_t"] = round(t, 3)
                if max_sev > float(self._active_episode["max_severity"]):
                    self._active_episode["max_severity"] = round(max_sev, 2)
        else:
            self._conflict_since = None
            if self.cautious:
                if self._clear_since is None:
                    self._clear_since = t
                elif (t - self._clear_since) >= self.recover_s:
                    self.cautious = False
                    self.recoveries += 1
                    if self._active_episode is not None:
                        self._active_episode["end_t"] = round(t, 3)
                        self._active_episode["recovered"] = True
                        self._active_episode = None
                    self._clear_since = None

        if self.cautious:
            self.cautious_ticks += 1
            scale = self.severe_speed_scale if max_sev >= 0.80 else self.caution_speed_scale
        else:
            scale = 1.0

        primary = f"{top.code}: {top.detail}" if top is not None else ""
        return BeliefHealth(
            position_ok=pos_ok,
            heading_ok=hdg_ok,
            passability_ok=pass_ok,
            ui_state_ok=ui_ok,
            conflicts=ordered,
            cautious=self.cautious,
            caution_scale=scale,
            suppress_boost=bool(self.cautious or max_sev >= 0.55),
            primary_conflict=primary,
        )

    def first_conflict_in_window(self, start_t: float, end_t: float) -> dict[str, Any] | None:
        """Return the earliest conflict episode overlapping `[start_t, end_t]`."""
        for ep in self.episodes:
            ep_start = float(ep["start_t"])
            ep_end = float(ep["end_t"])
            if ep_end >= float(start_t) and ep_start <= float(end_t):
                return dict(ep)
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "total_episodes": len(self.episodes),
            "cautious_ticks": self.cautious_ticks,
            "conflict_ticks": self.conflict_ticks,
            "recoveries": self.recoveries,
            "by_code": dict(self._by_code),
            "first_episode": dict(self.episodes[0]) if self.episodes else None,
        }
