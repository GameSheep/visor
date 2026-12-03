"""Game-agnostic online actuator-to-motion dynamics learner.

Learns how discrete key pulses (steering hold, release inertia, coasting, braking)
translate into real physical motion (turn rate by speed bin, post-release lag,
deceleration) from normal gameplay without any game-specific hardcoding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from ..atomic import atomic_write_json, file_lock, load_json_tolerant


def _wrap_deg(delta: float) -> float:
    return float((delta + 180.0) % 360.0 - 180.0)


@dataclass
class _TurnPulse:
    direction: int
    start_t: float
    speed_sum: float
    speed_n: int
    heading_start: float
    held_s: float = 0.0
    last_t: float = 0.0
    released_at: float | None = None
    heading_release: float = 0.0


@dataclass
class _DecelSpan:
    braking: bool
    start_t: float
    start_speed: float
    last_t: float
    last_speed: float


class ActuatorDynamicsModel:
    """Learn `action -> motion` response online and persist across scenes/tracks.

    Works for any 2D/3D game with pulse-based turning and speed control:
    - Racing karts / cars (turn rate vs speed, release overshoot, coast/brake decel)
    - ARPG / MMO character movement, turning, and mount momentum
    """

    MAX_SAMPLES_PER_BUCKET: int = 64

    def __init__(
        self,
        path: Path | None = None,
        *,
        speed_bin_width: float = 2.0,
        settle_s: float = 0.12,
        min_pulse_hold_s: float = 0.020,
        min_turn_samples: int = 5,
        min_decel_samples: int = 4,
        turn_rate_bounds: tuple[float, float] = (20.0, 220.0),
        decel_bounds: tuple[float, float] = (0.4, 12.0),
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.speed_bin_width = max(0.5, float(speed_bin_width))
        self.settle_s = max(0.06, float(settle_s))
        self.min_pulse_hold_s = max(0.015, float(min_pulse_hold_s))
        self.min_turn_samples = max(2, int(min_turn_samples))
        self.min_decel_samples = max(2, int(min_decel_samples))
        self.turn_rate_bounds = (float(turn_rate_bounds[0]), float(turn_rate_bounds[1]))
        self.decel_bounds = (float(decel_bounds[0]), float(decel_bounds[1]))

        self.turn_bins: dict[str, list[float]] = {}
        self.release_lags: list[float] = []
        self.coast_decels: list[float] = []
        self.brake_decels: list[float] = []

        # Pending verified samples from the current episode (flushed on save_verified)
        self._pending_turns: list[tuple[str, float, float]] = []
        self._pending_coasts: list[float] = []
        self._pending_brakes: list[float] = []

        self._active_turn: _TurnPulse | None = None
        self._active_decel: _DecelSpan | None = None
        self._prev_t: float | None = None
        self._prev_heading_deg: float | None = None
        self._prev_hdg_rate_dps: float = 0.0
        self._turn_evals: list[tuple[str, str, float, float]] = []  # (speed_bin, hold_bucket, pred_deg, actual_deg)
        self.predicted_ticks: int = 0
        self.changed_cmd_ticks: int = 0
        self.applied_ticks: int = 0
        self.load()

    def _speed_bin(self, speed: float) -> str:
        return str(max(0, int(round(float(speed) / self.speed_bin_width))))

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        raw = load_json_tolerant(self.path, {}) or {}
        if not isinstance(raw, dict):
            return
        lo_t, hi_t = self.turn_rate_bounds
        lo_d, hi_d = self.decel_bounds
        tb = raw.get("turn_bins", {})
        if isinstance(tb, dict):
            self.turn_bins = {
                str(k): [
                    float(v) for v in vals
                    if isinstance(v, (int, float)) and lo_t <= float(v) <= hi_t
                ][-self.MAX_SAMPLES_PER_BUCKET:]
                for k, vals in tb.items()
                if isinstance(vals, list)
            }
        lags = raw.get("release_lags", [])
        if isinstance(lags, list):
            self.release_lags = [
                float(v) for v in lags if isinstance(v, (int, float)) and 0.0 <= float(v) <= 0.25
            ][-self.MAX_SAMPLES_PER_BUCKET:]
        for attr in ("coast_decels", "brake_decels"):
            vals = raw.get(attr, [])
            if isinstance(vals, list):
                setattr(
                    self,
                    attr,
                    [
                        float(v) for v in vals
                        if isinstance(v, (int, float)) and lo_d <= float(v) <= hi_d
                    ][-self.MAX_SAMPLES_PER_BUCKET:],
                )

    def reset_episode(self) -> None:
        self._active_turn = None
        self._active_decel = None
        self._prev_t = None
        self._prev_heading_deg = None
        self._prev_hdg_rate_dps = 0.0
        self._turn_evals.clear()
        self._pending_turns.clear()
        self._pending_coasts.clear()
        self._pending_brakes.clear()
        self.predicted_ticks = 0
        self.changed_cmd_ticks = 0
        self.applied_ticks = 0

    def interrupt(self) -> None:
        """Discard any in-flight pulse/decel measurement (e.g. after rescue, collision, or pause)."""
        self._active_turn = None
        self._active_decel = None
        self._prev_t = None
        self._prev_heading_deg = None
        self._prev_hdg_rate_dps = 0.0

    def observe_turn_sample(self, speed: float, rate_dps: float, release_lag_s: float | None = None) -> bool:
        """Record one clean `(speed, turn_rate_dps, release_lag_s)` measurement."""
        lo, hi = self.turn_rate_bounds
        if not (math.isfinite(speed) and math.isfinite(rate_dps)) or speed <= 0.5:
            return False
        if not (lo <= rate_dps <= hi):
            return False
        bkey = self._speed_bin(speed)
        lag = float(np.clip(release_lag_s, 0.0, 0.25)) if (release_lag_s is not None and math.isfinite(release_lag_s)) else 0.0
        bucket = self.turn_bins.setdefault(bkey, [])
        bucket.append(round(float(rate_dps), 2))
        del bucket[:-self.MAX_SAMPLES_PER_BUCKET]
        if release_lag_s is not None and math.isfinite(release_lag_s):
            self.release_lags.append(round(lag, 4))
            del self.release_lags[:-self.MAX_SAMPLES_PER_BUCKET]
        self._pending_turns.append((bkey, round(float(rate_dps), 2), round(lag, 4)))
        return True

    def observe_decel_sample(self, decel: float, *, braking: bool) -> bool:
        """Record one clean deceleration `(v0 - v1) / dt` measurement."""
        lo, hi = self.decel_bounds
        if not math.isfinite(decel) or not (lo <= decel <= hi):
            return False
        val = round(float(decel), 3)
        if braking:
            self.brake_decels.append(val)
            del self.brake_decels[:-self.MAX_SAMPLES_PER_BUCKET]
            self._pending_brakes.append(val)
        else:
            self.coast_decels.append(val)
            del self.coast_decels[:-self.MAX_SAMPLES_PER_BUCKET]
            self._pending_coasts.append(val)
        return True

    def _finalize_turn_pulse(self, pulse: _TurnPulse, hdg_f: float, *, record_lag: bool) -> None:
        total_deg = pulse.direction * _wrap_deg(hdg_f - pulse.heading_start)
        overshoot_deg = pulse.direction * _wrap_deg(hdg_f - pulse.heading_release)
        mean_speed = pulse.speed_sum / max(1, pulse.speed_n)
        min_deg = 2.2 if self.min_pulse_hold_s >= 0.040 else 1.0
        if total_deg > min_deg and pulse.held_s >= self.min_pulse_hold_s:
            # Evaluate same-window total turn angle prediction BEFORE ingesting this sample
            if self.ready_turn(mean_speed):
                pred_deg = self.predict_turn_deg(mean_speed, pulse.held_s)
                h_bucket = (
                    "short(<45ms)" if pulse.held_s < 0.045
                    else "med(45-90ms)" if pulse.held_s <= 0.090
                    else "long(>90ms)"
                )
                self._turn_evals.append((self._speed_bin(mean_speed), h_bucket, round(pred_deg, 2), round(total_deg, 2)))
                if len(self._turn_evals) > 256:
                    del self._turn_evals[:-256]
            rate_dps = total_deg / pulse.held_s
            lag_s = (max(0.0, overshoot_deg) / max(15.0, rate_dps)) if record_lag else None
            self.observe_turn_sample(mean_speed, rate_dps, lag_s)

    def observe_step(
        self,
        *,
        now: float,
        speed: float,
        heading_deg: float | None,
        steer_dir: int,
        throttle_on: bool,
        brake_on: bool,
        valid: bool = True,
        steer_held_s: float | None = None,
        steer_released_at: float | None = None,
    ) -> None:
        """Observe one control tick to learn steering & deceleration dynamics passively online.

        Two timing conventions are supported cleanly:
          - If `steer_held_s` is provided (exact sub-tick press duration elapsed in `(prev_t, now]`,
            e.g. from `TimedKeys` deadlines), heading change is anchored to the previous tick's
            heading and exact `steer_held_s` is accumulated. Passing `steer_released_at` lets
            sub-tick pulses enter settling immediately without losing an extra tick.
          - If `steer_held_s` is None, standard zero-order-hold timing is used where `steer_dir`
            reported at `now` is held across `[now, next_now]`.
        """
        if not valid or heading_deg is None or not (math.isfinite(speed) and math.isfinite(heading_deg)):
            self.interrupt()
            return

        now_f = float(now)
        hdg_f = float(heading_deg)
        spd_f = float(speed)
        use_exact_held = steer_held_s is not None
        held_inc = max(0.0, float(steer_held_s)) if use_exact_held else 0.0
        has_prev = self._prev_t is not None and self._prev_heading_deg is not None and 0.0 < (now_f - self._prev_t) <= 0.35
        released_already = (
            steer_released_at is not None
            and math.isfinite(float(steer_released_at))
            and float(steer_released_at) <= now_f
        )

        # 1. Steering pulse -> settled heading change tracker
        pulse = self._active_turn
        if pulse is None:
            if steer_dir in (-1, 1) and spd_f >= 1.8 and self._prev_hdg_rate_dps <= 55.0:
                if use_exact_held:
                    if has_prev and held_inc > 0.0:
                        pulse = _TurnPulse(
                            direction=int(steer_dir),
                            start_t=float(self._prev_t),
                            speed_sum=spd_f,
                            speed_n=1,
                            heading_start=float(self._prev_heading_deg),
                            held_s=held_inc,
                            last_t=now_f,
                        )
                        if released_already:
                            if pulse.held_s >= self.min_pulse_hold_s:
                                pulse.released_at = max(pulse.start_t, float(steer_released_at))
                                pulse.heading_release = hdg_f
                            else:
                                pulse = None
                        self._active_turn = pulse
                else:
                    self._active_turn = _TurnPulse(
                        direction=int(steer_dir),
                        start_t=now_f,
                        speed_sum=spd_f,
                        speed_n=1,
                        heading_start=hdg_f,
                        held_s=0.0,
                        last_t=now_f,
                    )
        else:
            dt = now_f - pulse.last_t
            if dt < 0.0 or dt > 0.35:
                self._active_turn = None
            elif pulse.released_at is None:
                if steer_dir == pulse.direction and (not use_exact_held or held_inc > 0.0):
                    pulse.held_s += held_inc if use_exact_held else dt
                    pulse.speed_sum += spd_f
                    pulse.speed_n += 1
                    pulse.last_t = now_f
                    # Cap pulse tracking to short/medium inputs so long sweepers don't alias heading wrap
                    if pulse.held_s > 0.75:
                        self._active_turn = None
                    elif use_exact_held and released_already:
                        if pulse.held_s >= self.min_pulse_hold_s:
                            pulse.released_at = max(pulse.start_t, float(steer_released_at))
                            pulse.heading_release = hdg_f
                        else:
                            self._active_turn = None
                elif steer_dir == 0 or (use_exact_held and held_inc <= 0.0):
                    if not use_exact_held:
                        pulse.held_s += dt
                    pulse.last_t = now_f
                    if pulse.held_s >= self.min_pulse_hold_s:
                        if use_exact_held and has_prev:
                            pulse.released_at = float(self._prev_t)
                            pulse.heading_release = float(self._prev_heading_deg)
                            if now_f - pulse.released_at >= self.settle_s:
                                self._finalize_turn_pulse(pulse, hdg_f, record_lag=True)
                                self._active_turn = None
                        else:
                            pulse.released_at = now_f
                            pulse.heading_release = hdg_f
                    else:
                        self._active_turn = None
                else:
                    # Immediate opposite reversal: discard ambiguous pulse and start fresh in new direction
                    if spd_f >= 1.8 and (not use_exact_held or (has_prev and held_inc > 0.0)):
                        self._active_turn = _TurnPulse(
                            direction=int(steer_dir),
                            start_t=float(self._prev_t) if use_exact_held else now_f,
                            speed_sum=spd_f,
                            speed_n=1,
                            heading_start=float(self._prev_heading_deg) if use_exact_held else hdg_f,
                            held_s=held_inc if use_exact_held else 0.0,
                            last_t=now_f,
                        )
                    else:
                        self._active_turn = None
            else:
                # Waiting for post-release settling window (`self.settle_s`) with no new steering input
                if steer_dir != 0 and (not use_exact_held or held_inc > 0.0):
                    # Sustained corner holds (>=120ms) that already settled >=40ms still give clean turn rates
                    if pulse.held_s >= 0.12 and (now_f - pulse.released_at) >= 0.04:
                        ref_hdg = float(self._prev_heading_deg) if (use_exact_held and has_prev) else hdg_f
                        self._finalize_turn_pulse(pulse, ref_hdg, record_lag=False)
                    if spd_f >= 1.8 and self._prev_hdg_rate_dps <= 55.0 and (not use_exact_held or (has_prev and held_inc > 0.0)):
                        new_p = _TurnPulse(
                            direction=int(steer_dir),
                            start_t=float(self._prev_t) if use_exact_held else now_f,
                            speed_sum=spd_f,
                            speed_n=1,
                            heading_start=float(self._prev_heading_deg) if use_exact_held else hdg_f,
                            held_s=held_inc if use_exact_held else 0.0,
                            last_t=now_f,
                        )
                        if use_exact_held and released_already:
                            if new_p.held_s >= self.min_pulse_hold_s:
                                new_p.released_at = max(new_p.start_t, float(steer_released_at))
                                new_p.heading_release = hdg_f
                            else:
                                new_p = None
                        self._active_turn = new_p
                    else:
                        self._active_turn = None
                elif now_f - pulse.released_at >= self.settle_s:
                    self._finalize_turn_pulse(pulse, hdg_f, record_lag=True)
                    self._active_turn = None
                else:
                    pulse.last_t = now_f

        # 2. Coast / brake deceleration tracker
        want_decel = (not throttle_on) and (spd_f >= 2.2)
        span = self._active_decel
        if want_decel and (span is None or span.braking != bool(brake_on)):
            self._finalize_decel(span)
            self._active_decel = _DecelSpan(
                braking=bool(brake_on),
                start_t=now_f,
                start_speed=spd_f,
                last_t=now_f,
                last_speed=spd_f,
            )
        elif want_decel and span is not None:
            dt_s = now_f - span.last_t
            if 0.0 <= dt_s <= 0.35:
                span.last_t = now_f
                span.last_speed = spd_f
                if span.last_t - span.start_t >= 0.32:
                    self._finalize_decel(span)
                    self._active_decel = _DecelSpan(
                        braking=bool(brake_on),
                        start_t=now_f,
                        start_speed=spd_f,
                        last_t=now_f,
                        last_speed=spd_f,
                    )
            else:
                self._active_decel = None
        else:
            self._finalize_decel(span)
            self._active_decel = None

        if has_prev:
            self._prev_hdg_rate_dps = abs(_wrap_deg(hdg_f - float(self._prev_heading_deg))) / (now_f - float(self._prev_t))
        else:
            self._prev_hdg_rate_dps = 0.0
        self._prev_t = now_f
        self._prev_heading_deg = hdg_f

    def _finalize_decel(self, span: _DecelSpan | None) -> None:
        if span is None:
            return
        dt = span.last_t - span.start_t
        dv = span.start_speed - span.last_speed
        if dt >= 0.12 and dv >= 0.15:
            self.observe_decel_sample(dv / dt, braking=span.braking)

    def _nearby_turn_rates(self, speed: float) -> list[float]:
        center = max(0, int(round(float(speed) / self.speed_bin_width)))
        vals: list[float] = []
        for b in (center - 1, center, center + 1):
            if b >= 0:
                vals.extend(self.turn_bins.get(str(b), ()))
        return vals

    def _trusted_turn_rate(self, speed: float) -> float | None:
        vals = self._nearby_turn_rates(speed)
        if len(vals) < self.min_turn_samples or not all(math.isfinite(v) and v > 0 for v in vals):
            return None
        rate = median(vals)
        # If typical pulses differ by over a quarter of the median, keep collecting.
        if median(abs(v - rate) for v in vals) > 0.25 * rate:
            return None
        lo, hi = self.turn_rate_bounds
        return max(lo, min(rate, hi))

    def ready_turn(self, speed: float) -> bool:
        return self._trusted_turn_rate(speed) is not None

    def turn_rate_dps(self, speed: float, *, default: float = 56.0) -> float:
        rate = self._trusted_turn_rate(speed)
        return float(default) if rate is None else rate

    def release_lag_s(self, *, default: float = 0.04) -> float:
        if len(self.release_lags) < self.min_turn_samples:
            return float(default)
        return float(np.clip(float(np.median(self.release_lags)), 0.0, 0.22))

    def coast_decel(self, *, default: float = 1.40) -> float:
        if len(self.coast_decels) < self.min_decel_samples:
            return float(default)
        lo, hi = self.decel_bounds
        return float(np.clip(float(np.median(self.coast_decels)), lo, hi))

    def brake_decel(self, *, default: float = 3.20) -> float:
        if len(self.brake_decels) < self.min_decel_samples:
            return float(default)
        lo, hi = self.decel_bounds
        return float(np.clip(float(np.median(self.brake_decels)), lo, hi))

    def predict_turn_deg(self, speed: float, hold_s: float, *, default_rate: float = 56.0) -> float:
        """Predict total settled heading change (deg) for holding steering `hold_s` seconds at `speed`."""
        rate = self.turn_rate_dps(speed, default=default_rate)
        return max(0.0, rate * max(0.0, float(hold_s)))

    def pulse_for_angle(
        self,
        speed: float,
        target_deg: float,
        *,
        max_hold_s: float,
        gentle: bool = False,
    ) -> tuple[float, float] | None:
        """Compute `(tap_s, rest_s)` to turn toward `target_deg` without overshooting.

        Returns `None` until enough online turn samples have been collected so cold-start
        behavior remains identical to the baseline heuristic.
        """
        rate = self._trusted_turn_rate(speed)
        if rate is None:
            return None
        # Calibration self-gate: if our own same-window turn predictions have >3.0 deg MAE
        # (e.g. noisy minimap heading on a rough track), stand down instead of understeering.
        cal = self.calibration_summary()
        if cal["eval_samples"] >= 2 and cal["mae_deg"] is not None and float(cal["mae_deg"]) > 3.0:
            return None
        lag = self.release_lag_s()
        # `rate` is already measured from pulse start to post-release settled heading (`total_deg / held_s`),
        # so dividing the per-pulse target angle by `rate` accounts for release inertia without double-subtracting.
        # Because pulses repeat at ~10-15 Hz toward a lookahead target ~0.8-1.5s ahead, each pulse should close
        # ~15-20% of the lookahead angle: nimble vehicles get shorter taps (less zig-zag), heavy ones get firmer taps.
        frac = 0.16 if gentle else (0.19 if target_deg < 22.0 else 0.15)
        needed_s = (frac * abs(float(target_deg))) / max(20.0, rate)
        floor_s = 0.018 if gentle else 0.024
        cap_s = min(0.040 if gentle else 0.088, float(max_hold_s))
        tap_s = float(np.clip(needed_s, floor_s, max(floor_s, cap_s)))
        # Wait long enough for post-release inertia to settle on gentle trims; stay brisk in corners.
        if gentle:
            rest_s = float(np.clip(0.085 + 0.45 * lag, 0.085, 0.155))
        elif target_deg < 18.0:
            rest_s = float(np.clip(0.048 + 0.35 * lag, 0.045, 0.100))
        else:
            rest_s = float(np.clip(0.022 + 0.20 * lag, 0.020, 0.055))
        return tap_s, rest_s

    def save_verified(self) -> None:
        """Persist verified episode observations into the shared JSON store with file locking."""
        if self.path is None:
            return
        if not (self._pending_turns or self._pending_coasts or self._pending_brakes):
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.path.with_suffix(".lock")):
            raw = load_json_tolerant(self.path, {}) or {}
            if not isinstance(raw, dict):
                raw = {}
            tb = raw.setdefault("turn_bins", {})
            lags = raw.setdefault("release_lags", [])
            coasts = raw.setdefault("coast_decels", [])
            brakes = raw.setdefault("brake_decels", [])
            for bkey, rate, lag in self._pending_turns:
                bucket = tb.setdefault(bkey, [])
                bucket.append(rate)
                del bucket[:-self.MAX_SAMPLES_PER_BUCKET]
                lags.append(lag)
                del lags[:-self.MAX_SAMPLES_PER_BUCKET]
            coasts.extend(self._pending_coasts)
            del coasts[:-self.MAX_SAMPLES_PER_BUCKET]
            brakes.extend(self._pending_brakes)
            del brakes[:-self.MAX_SAMPLES_PER_BUCKET]
            atomic_write_json(self.path, raw)
            self.load()
        self._pending_turns.clear()
        self._pending_coasts.clear()
        self._pending_brakes.clear()

    def calibration_summary(self) -> dict[str, Any]:
        """Compare same-window predicted vs actual total turn angle, grouped by speed & hold bucket."""
        if not self._turn_evals:
            return {
                "eval_samples": 0,
                "mae_deg": None,
                "signed_bias_deg": None,
                "by_speed_bin": {},
                "by_hold_bucket": {},
            }
        abs_errs = [abs(p - a) for _, _, p, a in self._turn_evals]
        signed_errs = [p - a for _, _, p, a in self._turn_evals]

        def _group(idx: int) -> dict[str, dict[str, Any]]:
            buckets: dict[str, list[tuple[float, float]]] = {}
            for row in self._turn_evals:
                buckets.setdefault(str(row[idx]), []).append((row[2], row[3]))
            return {
                k: {
                    "n": len(pairs),
                    "mean_pred_deg": round(sum(p for p, _ in pairs) / len(pairs), 2),
                    "mean_actual_deg": round(sum(a for _, a in pairs) / len(pairs), 2),
                    "mae_deg": round(sum(abs(p - a) for p, a in pairs) / len(pairs), 2),
                }
                for k, pairs in sorted(buckets.items())
            }

        return {
            "eval_samples": len(self._turn_evals),
            "mae_deg": round(sum(abs_errs) / len(abs_errs), 2),
            "signed_bias_deg": round(sum(signed_errs) / len(signed_errs), 2),
            "by_speed_bin": _group(0),
            "by_hold_bucket": _group(1),
        }

    def summary(self, *, ref_speed: float = 6.0) -> dict[str, Any]:
        turn_n = sum(len(v) for v in self.turn_bins.values())
        cal = self.calibration_summary()
        return {
            "turn_samples": turn_n,
            "lag_samples": len(self.release_lags),
            "coast_samples": len(self.coast_decels),
            "brake_samples": len(self.brake_decels),
            "est_turn_dps": round(self.turn_rate_dps(ref_speed), 1),
            "est_release_lag_s": round(self.release_lag_s(), 3),
            "est_coast_decel": round(self.coast_decel(), 2),
            "est_brake_decel": round(self.brake_decel(), 2),
            "predicted_ticks": int(self.predicted_ticks),
            "changed_cmd_ticks": int(self.changed_cmd_ticks),
            "applied_ticks": int(self.applied_ticks),
            "pred_turn_eval_samples": int(cal["eval_samples"]),
            "pred_turn_mae_deg": cal["mae_deg"],
            "pred_turn_bias_deg": cal["signed_bias_deg"],
        }
