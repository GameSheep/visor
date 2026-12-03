"""Shadow short-horizon feasibility planner & pre-departure causal timeline recorder.

Evaluates a small set of candidate longitudinal/tactical plans (`keep_speed`,
`coast_early`, `brake_entry`, `use_nitro`) using the learned `ActuatorDynamicsModel`
over the upcoming `ProjectedLoop` geometry before keys are pressed.

In V1 this runs in **shadow mode**: it does not hijack steering/throttle, but logs
exact divergence points ("when would I have coasted/braked and why?") alongside
aligned pre-departure timelines so every unseen-track excursion pinpoints the
earliest moment and observable evidence where a better decision was available.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ...atomic import atomic_write_json
from ..control import ActionOutcomeTracker
from ..dynamics import ActuatorDynamicsModel
from ..navigation import ProjectedLoop


def _wrap_rad(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass
class FeasibilitySnapshot:
    recommended_action: str = "keep_speed"
    keep_max_edge: float = 0.0
    coast_max_edge: float = 0.0
    brake_max_edge: float = 0.0
    nitro_max_edge: float | None = None
    first_exceed_s: float | None = None
    time_to_apex_s: float | None = None
    margin_gain_coast: float = 0.0
    margin_gain_brake: float = 0.0
    occluded: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CornerFeasibilityShadow:
    """Short-horizon 2D rollout evaluator driven by learned actuator dynamics."""

    def __init__(
        self,
        *,
        dt_s: float = 0.08,
        horizon_s: float = 1.60,
        cruise_speed: float = 8.4,
        accel_rate: float = 2.8,
        nitro_accel_rate: float = 5.4,
        nitro_boost_s: float = 0.55,
        brake_pulse_s: float = 0.48,
        steer_authority_margin: float = 0.90,
        default_turn_dps: float = 78.0,
    ) -> None:
        self.dt_s = max(0.04, float(dt_s))
        self.horizon_s = max(0.6, float(horizon_s))
        self.cruise_speed = float(cruise_speed)
        self.accel_rate = float(accel_rate)
        self.nitro_accel_rate = float(nitro_accel_rate)
        self.nitro_boost_s = float(nitro_boost_s)
        self.brake_pulse_s = float(brake_pulse_s)
        self.steer_authority_margin = float(steer_authority_margin)
        self.default_turn_dps = float(default_turn_dps)
        self.evaluated_ticks: int = 0
        self.warn_ticks: int = 0
        self.divergence_ticks: int = 0

    def reset_episode(self) -> None:
        self.evaluated_ticks = 0
        self.warn_ticks = 0
        self.divergence_ticks = 0

    def _rollout(
        self,
        *,
        loop: ProjectedLoop,
        x0: float,
        y0: float,
        hdg0: float,
        progress0: float,
        speed_norm0: float,
        scale_ratio: float,
        dynamics: ActuatorDynamicsModel | None,
        mode: str,
        horizon_s: float,
        cruise_speed: float,
    ) -> tuple[float, float | None]:
        """Simulate one candidate action along `loop`; return `(max_edge_ratio, first_exceed_s)`."""
        x, y, hdg = float(x0), float(y0), float(hdg0)
        v = max(0.5, float(speed_norm0))
        prog = float(progress0)
        dt = self.dt_s
        steps = max(4, int(round(horizon_s / dt)))
        coast_a = dynamics.coast_decel(default=1.40) if dynamics is not None else 1.40
        brake_a = dynamics.brake_decel(default=3.20) if dynamics is not None else 3.20
        max_edge = 0.0
        first_exceed: float | None = None

        for step in range(1, steps + 1):
            t_rel = step * dt
            # Longitudinal speed update according to candidate mode
            if mode == "keep_speed":
                v = min(cruise_speed, v + self.accel_rate * dt)
            elif mode == "coast_early":
                v = max(1.2, v - coast_a * dt)
            elif mode == "brake_entry":
                if t_rel <= self.brake_pulse_s:
                    v = max(1.0, v - brake_a * dt)
                else:
                    v = max(1.0, v - coast_a * dt)
            elif mode == "use_nitro":
                if t_rel <= self.nitro_boost_s:
                    v = min(cruise_speed + 2.2, v + self.nitro_accel_rate * dt)
                else:
                    v = max(1.5, v - coast_a * dt)

            # Pure-pursuit aim limited by the kart's true learned angular rate at speed `v`
            omega_dps = (
                dynamics.turn_rate_dps(v, default=self.default_turn_dps)
                if dynamics is not None
                else self.default_turn_dps
            )
            max_turn = math.radians(max(18.0, omega_dps * self.steer_authority_margin) * dt)
            aim_dist = min(max(6.0, v * 0.90), 13.5) * scale_ratio
            target = loop.at(prog + aim_dist)
            desired_hdg = math.atan2(float(target[1]) - y, float(target[0]) - x)
            diff = _wrap_rad(desired_hdg - hdg)
            hdg = _wrap_rad(hdg + max(-max_turn, min(max_turn, diff)))

            step_px = v * scale_ratio * dt
            x += math.cos(hdg) * step_px
            y += math.sin(hdg) * step_px

            # Exact read-only centerline projection (avoids arc-length phase drift & stale tangent error on bends)
            prog, lat_signed, hw = loop.project_near(
                (x, y),
                prog,
                window=max(6.0 * scale_ratio, step_px * 3.0),
                back=max(2.5 * scale_ratio, step_px * 1.2),
            )
            edge_ratio = abs(lat_signed) / max(1.0, hw)
            if edge_ratio > max_edge:
                max_edge = edge_ratio
            if first_exceed is None and edge_ratio > 1.0:
                first_exceed = round(t_rel, 2)
        return round(max_edge, 3), first_exceed

    def evaluate(
        self,
        *,
        loop: ProjectedLoop | None,
        pos_xy: tuple[float, float] | None,
        heading_xy: tuple[float, float] | None,
        progress: float | None,
        speed_norm: float,
        scale_ratio: float,
        dynamics: ActuatorDynamicsModel | None,
        corner_px: float = 0.0,
        has_nitro: bool = False,
        road_view_invalid: bool = False,
        cruise_speed: float | None = None,
    ) -> FeasibilitySnapshot | None:
        if loop is None or pos_xy is None or heading_xy is None or progress is None:
            return None
        if speed_norm < 2.0 or not math.isfinite(speed_norm):
            return None
        self.evaluated_ticks += 1
        x0, y0 = float(pos_xy[0]), float(pos_xy[1])
        hdg0 = math.atan2(float(heading_xy[1]), float(heading_xy[0]))
        v_cruise = self.cruise_speed if cruise_speed is None else float(cruise_speed)
        t_apex = round(float(corner_px) / max(1.5, float(speed_norm)), 2) if corner_px > 0.0 else None

        horizon = self.horizon_s
        if t_apex is not None and 1.2 < t_apex <= 2.1:
            horizon = min(2.2, t_apex + 0.35)
        if road_view_invalid:
            horizon = min(horizon, 0.90)

        keep_edge, first_exceed = self._rollout(
            loop=loop, x0=x0, y0=y0, hdg0=hdg0, progress0=progress,
            speed_norm0=speed_norm, scale_ratio=scale_ratio, dynamics=dynamics,
            mode="keep_speed", horizon_s=horizon, cruise_speed=v_cruise,
        )
        coast_edge, _ = self._rollout(
            loop=loop, x0=x0, y0=y0, hdg0=hdg0, progress0=progress,
            speed_norm0=speed_norm, scale_ratio=scale_ratio, dynamics=dynamics,
            mode="coast_early", horizon_s=horizon, cruise_speed=v_cruise,
        )
        brake_edge, _ = self._rollout(
            loop=loop, x0=x0, y0=y0, hdg0=hdg0, progress0=progress,
            speed_norm0=speed_norm, scale_ratio=scale_ratio, dynamics=dynamics,
            mode="brake_entry", horizon_s=horizon, cruise_speed=v_cruise,
        )
        nitro_edge: float | None = None
        if has_nitro:
            nitro_edge, _ = self._rollout(
                loop=loop, x0=x0, y0=y0, hdg0=hdg0, progress0=progress,
                speed_norm0=speed_norm, scale_ratio=scale_ratio, dynamics=dynamics,
                mode="use_nitro", horizon_s=max(horizon, 1.8), cruise_speed=v_cruise,
            )

        edge_limit = 0.80 if road_view_invalid else 1.02
        gain_coast = round(keep_edge - coast_edge, 3)
        gain_brake = round(keep_edge - brake_edge, 3)
        action = "keep_speed"
        reason = f"keep_speed stays inside ({keep_edge:.2f}w)"

        if road_view_invalid and keep_edge > edge_limit:
            action = "coast_early"
            reason = f"occluded/crest view: keep={keep_edge:.2f}w > {edge_limit:.2f}w; coast={coast_edge:.2f}w"
        elif keep_edge > edge_limit:
            if coast_edge <= 0.92 or (gain_coast >= 0.12 and (coast_edge - brake_edge) < 0.10):
                action = "coast_early"
                reason = f"keep exits ({keep_edge:.2f}w @ +{first_exceed or 0.0:.2f}s); coast keeps {coast_edge:.2f}w"
            else:
                action = "brake_entry"
                reason = f"keep exits ({keep_edge:.2f}w @ +{first_exceed or 0.0:.2f}s); brake lowers to {brake_edge:.2f}w"
        elif has_nitro and nitro_edge is not None:
            if not road_view_invalid and nitro_edge <= 0.85:
                action = "use_nitro"
                reason = f"nitro rollout clears next bend ({nitro_edge:.2f}w)"
            else:
                action = "hold_nitro"
                reason = f"hold nitro: boost rollout reaches {nitro_edge:.2f}w"

        if action in ("coast_early", "brake_entry"):
            self.warn_ticks += 1

        return FeasibilitySnapshot(
            recommended_action=action,
            keep_max_edge=keep_edge,
            coast_max_edge=coast_edge,
            brake_max_edge=brake_edge,
            nitro_max_edge=nitro_edge,
            first_exceed_s=first_exceed,
            time_to_apex_s=t_apex,
            margin_gain_coast=gain_coast,
            margin_gain_brake=gain_brake,
            occluded=bool(road_view_invalid),
            reason=reason,
        )


class DepartureTimelineRecorder:
    """Capture aligned pre-departure timelines and diagnose the earliest better decision."""

    def __init__(self, *, window_s: float = 5.0, max_rows: int = 180) -> None:
        self.window_s = max(1.5, float(window_s))
        self._ring: deque[dict[str, Any]] = deque(maxlen=max(40, int(max_rows)))
        self.departures: list[dict[str, Any]] = []

    def reset(self) -> None:
        self._ring.clear()
        self.departures.clear()

    def observe(
        self,
        *,
        t_rel: float,
        lap_pct: float,
        speed: float,
        off_px: float,
        edge_ratio: float,
        road_conf: float,
        road_view_invalid: bool,
        road_state: str,
        map_steer_deg: float,
        map_bend_deg: float,
        planned_keys: Iterable[str],
        actual_keys: Iterable[str],
        pred_hdg_deg: float | None,
        obs_hdg_deg: float | None,
        mismatch_streak: int,
        shadow: FeasibilitySnapshot | None,
        evidence_conflict: str = "",
    ) -> None:
        self._ring.append({
            "t": round(float(t_rel), 3),
            "lap_pct": round(float(lap_pct), 2),
            "speed": round(float(speed), 2),
            "off_px": round(float(off_px), 2),
            "edge_ratio": round(float(edge_ratio), 3),
            "road_conf": round(float(road_conf), 2),
            "road_view_invalid": bool(road_view_invalid),
            "road_state": str(road_state),
            "map_steer_deg": round(float(map_steer_deg), 1),
            "map_bend_deg": round(float(map_bend_deg), 1),
            "planned_keys": sorted(str(k) for k in planned_keys),
            "actual_keys": sorted(str(k) for k in actual_keys),
            "pred_hdg_deg": round(float(pred_hdg_deg), 1) if pred_hdg_deg is not None else None,
            "obs_hdg_deg": round(float(obs_hdg_deg), 1) if obs_hdg_deg is not None else None,
            "mismatch_streak": int(mismatch_streak),
            "evidence_conflict": str(evidence_conflict or ""),
            "shadow_action": shadow.recommended_action if shadow is not None else None,
            "shadow_keep_edge": shadow.keep_max_edge if shadow is not None else None,
            "shadow_coast_edge": shadow.coast_max_edge if shadow is not None else None,
            "shadow_brake_edge": shadow.brake_max_edge if shadow is not None else None,
            "shadow_first_exceed_s": shadow.first_exceed_s if shadow is not None else None,
            "shadow_reason": shadow.reason if shadow is not None else "",
        })

    def record_departure(self, *, t_rel: float, kind: str, reason: str) -> dict[str, Any]:
        cutoff = float(t_rel) - self.window_s
        window = [row for row in self._ring if row["t"] >= cutoff]
        first_shadow_div: dict[str, Any] | None = None
        first_drift: dict[str, Any] | None = None
        first_conflict: dict[str, Any] | None = None
        max_mismatch = 0
        occluded_before = False
        low_conf_before = False

        # Find the start of the contiguous causal segment leading into this departure:
        # ignore earlier warnings that were already superseded by a brake (`DOWN`) or sustained coast (>= 0.35s without UP).
        causal_start_idx = 0
        no_up_since: float | None = None
        for idx, row in enumerate(window):
            keys = row.get("actual_keys") or []
            if "DOWN" in keys:
                causal_start_idx = idx + 1
                no_up_since = None
            elif "UP" not in keys:
                if no_up_since is None:
                    no_up_since = float(row["t"])
                elif float(row["t"]) - no_up_since >= 0.35:
                    causal_start_idx = idx + 1
            else:
                no_up_since = None
        causal_window = window[causal_start_idx:] if causal_start_idx < len(window) else window[-10:]

        for row in window:
            max_mismatch = max(max_mismatch, int(row.get("mismatch_streak", 0)))
            if first_conflict is None and row.get("evidence_conflict"):
                first_conflict = {
                    "t": row["t"],
                    "lap_pct": row["lap_pct"],
                    "conflict": row["evidence_conflict"],
                }
            if row["t"] >= float(t_rel) - 2.0:
                if row.get("road_view_invalid"):
                    occluded_before = True
                if float(row.get("road_conf", 1.0)) < 0.25:
                    low_conf_before = True

        for row in causal_window:
            if first_drift is None and float(row.get("edge_ratio", 0.0)) >= 0.72:
                first_drift = row
            if (
                first_shadow_div is None
                and row.get("shadow_action") in ("coast_early", "brake_entry")
                and "UP" in (row.get("actual_keys") or [])
            ):
                exc = row.get("shadow_first_exceed_s")
                pred_t = (float(row["t"]) + float(exc)) if isinstance(exc, (int, float)) else None
                if pred_t is None or (float(t_rel) - 1.2 <= pred_t <= float(t_rel) + 1.2):
                    first_shadow_div = row

        lead_s = (
            round(float(t_rel) - float(first_shadow_div["t"]), 2)
            if first_shadow_div is not None
            else 0.0
        )
        if first_shadow_div is not None and lead_s >= 0.20:
            brake_edge = float(first_shadow_div.get("shadow_brake_edge") or 9.9)
            coast_edge = float(first_shadow_div.get("shadow_coast_edge") or 9.9)
            if min(coast_edge, brake_edge) <= 0.98:
                root_cause = "late_decel_feasible"
            else:
                root_cause = "entry_speed_exceeds_turn_authority"
            earliest_note = (
                f"t={first_shadow_div['t']:.2f}s (lap {first_shadow_div['lap_pct']:.1f}%, "
                f"{lead_s:.2f}s before {kind}): shadow recommended {first_shadow_div['shadow_action']} "
                f"({first_shadow_div['shadow_reason']}) while controller still held {first_shadow_div['actual_keys']}"
            )
        elif max_mismatch >= 2:
            root_cause = "action_response_mismatch"
            earliest_note = (
                f"action-outcome mismatch streak reached {max_mismatch} before {kind} "
                f"(vehicle did not turn/slow as dynamics predicted)"
            )
        elif first_conflict is not None:
            root_cause = "evidence_conflict"
            earliest_note = (
                f"first evidence conflict at t={first_conflict['t']:.2f}s "
                f"(lap {first_conflict['lap_pct']:.1f}%): {first_conflict['conflict']}"
            )
        elif occluded_before or low_conf_before:
            root_cause = "perception_or_occlusion"
            earliest_note = (
                f"road view occluded/low-conf within 2.0s before {kind}; speed was not trimmed for uncertainty"
            )
        else:
            root_cause = "route_or_tracking_drift"
            if first_drift is not None:
                earliest_note = (
                    f"first drifted past 0.72w at t={first_drift['t']:.2f}s "
                    f"(lap {first_drift['lap_pct']:.1f}%, steer={first_drift['map_steer_deg']:+.1f}deg)"
                )
            else:
                earliest_note = f"abrupt {kind} at t={t_rel:.2f}s without sustained pre-drift"

        # Downsample full timeline to ~25-45 crisp frames so JSON stays lightweight & readable
        stride = max(1, len(window) // 45)
        compact = window[::stride]
        if window and compact[-1] is not window[-1]:
            compact.append(window[-1])

        event = {
            "t": round(float(t_rel), 3),
            "kind": str(kind),
            "reason": str(reason),
            "root_cause": root_cause,
            "shadow_lead_s": lead_s,
            "earliest_shadow_divergence": first_shadow_div,
            "first_evidence_conflict": first_conflict,
            "first_edge_drift": first_drift,
            "max_mismatch_streak": max_mismatch,
            "occluded_before": occluded_before,
            "earliest_better_decision": earliest_note,
            "timeline": compact,
        }
        self.departures.append(event)
        return event

    def summary(self) -> dict[str, Any]:
        causes: dict[str, int] = {}
        leads: list[float] = []
        for dep in self.departures:
            c = str(dep["root_cause"])
            causes[c] = causes.get(c, 0) + 1
            if float(dep.get("shadow_lead_s", 0.0)) > 0.0:
                leads.append(float(dep["shadow_lead_s"]))
        return {
            "count": len(self.departures),
            "by_root_cause": causes,
            "mean_shadow_lead_s": round(sum(leads) / len(leads), 2) if leads else 0.0,
            "first_diagnosis": self.departures[0]["earliest_better_decision"] if self.departures else "",
        }

    def save(self, path: Path) -> None:
        if not self.departures:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, {"summary": self.summary(), "departures": self.departures}, indent=2)


@dataclass
class _ActiveWarning:
    start_t: float
    last_warn_t: float
    start_lap_pct: float
    recommended_action: str
    predicted_exceed_t: float
    pred_keep_edge: float
    pred_coast_edge: float
    frames: int = 1
    no_up_streak: int = 0
    action_changed_at: float | None = None
    actual_max_edge: float = 0.0
    actual_exceed_t: float | None = None


@dataclass
class _ActiveCorner:
    entry_t: float
    start_lap_pct: float
    last_in_t: float
    max_edge_ratio: float = 0.0
    early_coast_s: float = 0.0
    departed: bool = False


class CornerWarningAuditor:
    """P0 event-level auditor for shadow corner warnings & corner transit times.

    Merges consecutive warning frames into per-bend events and classifies each into:
      - `true_positive`: controller kept `UP`, kart actually exceeded `1.0w` road edge
      - `false_positive`: controller kept `UP`, kart stayed cleanly inside (`<= 1.0w`)
      - `action_changed_unverifiable`: controller coasted/braked before predicted exceed time,
        so the `keep_speed` counterfactual cannot be verified
      - `false_negative`: kart exceeded `1.0w` / left track with no warning in the prior 2.0s

    Verifiable events are automatically reported to `ActionOutcomeTracker` (`corner_edge_pred`)
    so prediction misses surface in the cross-game outcome mismatch tracker.
    """

    def __init__(self, *, outcome_tracker: ActionOutcomeTracker | None = None) -> None:
        self._outcome_tracker = outcome_tracker
        self.reset()

    def reset(self) -> None:
        self._active: _ActiveWarning | None = None
        self._last_warn_closed_t: float = -1e9
        self._over_edge_streak: int = 0
        self._last_fn_t: float = -1e9
        self.events: list[dict[str, Any]] = []
        self._corner_in_streak: int = 0
        self._active_corner: _ActiveCorner | None = None
        self.corner_transits: list[dict[str, Any]] = []
        self._last_t: float | None = None

    def _close_active(self, now: float) -> None:
        ev = self._active
        if ev is None:
            return
        self._active = None
        self._last_warn_closed_t = float(now)

        if ev.actual_exceed_t is not None and (
            ev.action_changed_at is None or ev.actual_exceed_t <= ev.action_changed_at + 0.15
        ):
            outcome = "true_positive"
        elif ev.action_changed_at is not None:
            outcome = "action_changed_unverifiable"
        else:
            outcome = "false_positive"

        lead_s = round(ev.actual_exceed_t - ev.start_t, 3) if ev.actual_exceed_t is not None else None
        pred_err_s = round(ev.actual_exceed_t - ev.predicted_exceed_t, 3) if ev.actual_exceed_t is not None else None
        min_margin = round(1.0 - ev.actual_max_edge, 3)

        rec = {
            "outcome": outcome,
            "start_t": round(ev.start_t, 3),
            "end_t": round(float(now), 3),
            "lap_pct": round(ev.start_lap_pct, 2),
            "recommended_action": ev.recommended_action,
            "predicted_exceed_t": round(ev.predicted_exceed_t, 3),
            "actual_exceed_t": round(ev.actual_exceed_t, 3) if ev.actual_exceed_t is not None else None,
            "lead_s": lead_s,
            "pred_exceed_err_s": pred_err_s,
            "pred_keep_edge": round(ev.pred_keep_edge, 3),
            "pred_coast_edge": round(ev.pred_coast_edge, 3),
            "actual_max_edge": round(ev.actual_max_edge, 3),
            "actual_min_margin": min_margin,
            "action_changed_at": round(ev.action_changed_at, 3) if ev.action_changed_at is not None else None,
            "frames": ev.frames,
        }
        self.events.append(rec)

        if self._outcome_tracker is not None and outcome in ("true_positive", "false_positive"):
            self._outcome_tracker.record_outcome(
                now=now,
                kind="corner_edge_pred",
                expected=ev.pred_keep_edge,
                actual=ev.actual_max_edge,
                tolerance=0.35,
                matched=(outcome == "true_positive"),
                issued_at=ev.start_t,
                meta={
                    "lap_pct": rec["lap_pct"],
                    "outcome": outcome,
                    "pred_exceed_t": rec["predicted_exceed_t"],
                },
            )

    def observe(
        self,
        *,
        t_rel: float,
        lap_pct: float,
        edge_ratio: float,
        map_bend_deg: float,
        map_bend_hot: bool,
        actual_keys: Iterable[str],
        shadow: FeasibilitySnapshot | None,
        early_coast_active: bool = False,
        off_track_triggered: bool = False,
        valid: bool = True,
    ) -> None:
        t = float(t_rel)
        dt = max(0.0, min(0.25, t - self._last_t)) if self._last_t is not None else 0.04
        self._last_t = t
        keys = set(actual_keys)
        has_up = "UP" in keys
        has_down = "DOWN" in keys
        edge = float(edge_ratio)

        # 1. Track every corner transit duration (for P1 normal-corner vs saved-corner timing)
        in_corner = valid and (abs(float(map_bend_deg)) >= 22.0 or bool(map_bend_hot))
        if self._active_corner is not None and (t - self._active_corner.last_in_t) >= 0.45:
            c = self._active_corner
            dur = round(c.last_in_t - c.entry_t, 3)
            if dur >= 0.25:
                self.corner_transits.append({
                    "entry_t": round(c.entry_t, 3),
                    "exit_t": round(c.last_in_t, 3),
                    "duration_s": dur,
                    "lap_pct": round(c.start_lap_pct, 2),
                    "max_edge_ratio": round(c.max_edge_ratio, 3),
                    "early_coast_s": round(c.early_coast_s, 3),
                    "departed": bool(c.departed),
                })
            self._active_corner = None
            self._corner_in_streak = 0
        if in_corner:
            self._corner_in_streak += 1
            if self._active_corner is None and self._corner_in_streak >= 2:
                self._active_corner = _ActiveCorner(
                    entry_t=t,
                    start_lap_pct=float(lap_pct),
                    last_in_t=t,
                    max_edge_ratio=edge,
                    early_coast_s=dt if early_coast_active else 0.0,
                    departed=(edge > 1.0 or off_track_triggered),
                )
            elif self._active_corner is not None:
                c = self._active_corner
                c.last_in_t = t
                if edge > c.max_edge_ratio:
                    c.max_edge_ratio = edge
                if early_coast_active:
                    c.early_coast_s += dt
                if edge > 1.0 or off_track_triggered:
                    c.departed = True
        else:
            self._corner_in_streak = 0
            if self._active_corner is not None:
                c = self._active_corner
                if edge > c.max_edge_ratio:
                    c.max_edge_ratio = edge
                if early_coast_active:
                    c.early_coast_s += dt
                if edge > 1.0 or off_track_triggered:
                    c.departed = True
                if (t - c.last_in_t) >= 0.22:
                    dur = round(c.last_in_t - c.entry_t, 3)
                    if dur >= 0.25:
                        self.corner_transits.append({
                            "entry_t": round(c.entry_t, 3),
                            "exit_t": round(c.last_in_t, 3),
                            "duration_s": dur,
                            "lap_pct": round(c.start_lap_pct, 2),
                            "max_edge_ratio": round(c.max_edge_ratio, 3),
                            "early_coast_s": round(c.early_coast_s, 3),
                            "departed": bool(c.departed),
                        })
                    self._active_corner = None

        if not valid:
            self._over_edge_streak = 0
            return

        # 2. Update active shadow warning event
        is_warn = (
            shadow is not None
            and shadow.recommended_action in ("coast_early", "brake_entry")
            and shadow.first_exceed_s is not None
            and shadow.keep_max_edge > 1.0
        )

        if self._active is not None:
            ev = self._active
            if edge > ev.actual_max_edge:
                ev.actual_max_edge = edge
            if ev.actual_exceed_t is None and (edge > 1.0 or off_track_triggered):
                ev.actual_exceed_t = t

            # Detect whether actual controller diverged from `keep_speed` before predicted exceed time
            if ev.action_changed_at is None and ev.actual_exceed_t is None and t <= ev.predicted_exceed_t:
                if has_down:
                    ev.action_changed_at = t
                elif not has_up:
                    ev.no_up_streak += 1
                    if ev.no_up_streak >= 2:
                        ev.action_changed_at = t
                else:
                    ev.no_up_streak = 0

            # If an earlier warning was invalidated by coast/brake AND controller now resumes UP while
            # shadow still warns of a new imminent exit, close old event cleanly and start a fresh one!
            if is_warn and ev.action_changed_at is not None and has_up and (t - ev.action_changed_at) >= 0.35:
                self._close_active(t)
            else:
                if is_warn:
                    ev.last_warn_t = t
                    ev.frames += 1
                # Close once past verification horizon or after warning stopped & settled
                if (
                    t >= ev.predicted_exceed_t + 0.40
                    or (not is_warn and (t - ev.last_warn_t) >= 0.65)
                ):
                    self._close_active(t)

        # 3. Start a new warning event if none is active
        if self._active is None and is_warn and shadow is not None and shadow.first_exceed_s is not None:
            self._active = _ActiveWarning(
                start_t=t,
                last_warn_t=t,
                start_lap_pct=float(lap_pct),
                recommended_action=shadow.recommended_action,
                predicted_exceed_t=t + float(shadow.first_exceed_s),
                pred_keep_edge=float(shadow.keep_max_edge),
                pred_coast_edge=float(shadow.coast_max_edge),
                action_changed_at=None if (has_up and not has_down) else t,
                actual_max_edge=edge,
                actual_exceed_t=t if edge > 1.0 else None,
            )

        # 4. Detect missed warnings (false negatives): sustained edge > 1.0 or off_track with no recent warning
        if edge > 1.0:
            self._over_edge_streak += 1
        else:
            self._over_edge_streak = 0

        if (self._over_edge_streak == 2 or off_track_triggered) and (t - self._last_fn_t) >= 1.5:
            had_recent_warn = self._active is not None or (t - self._last_warn_closed_t) <= 2.0
            if not had_recent_warn:
                self._last_fn_t = t
                self.events.append({
                    "outcome": "false_negative",
                    "start_t": round(t, 3),
                    "end_t": round(t, 3),
                    "lap_pct": round(float(lap_pct), 2),
                    "recommended_action": None,
                    "predicted_exceed_t": None,
                    "actual_exceed_t": round(t, 3),
                    "lead_s": 0.0,
                    "pred_exceed_err_s": None,
                    "pred_keep_edge": shadow.keep_max_edge if shadow is not None else None,
                    "pred_coast_edge": shadow.coast_max_edge if shadow is not None else None,
                    "actual_max_edge": round(edge, 3),
                    "actual_min_margin": round(1.0 - edge, 3),
                    "action_changed_at": None,
                    "frames": 0,
                })

    def finish(self, now: float) -> None:
        self._close_active(now)
        if self._active_corner is not None:
            c = self._active_corner
            dur = round(c.last_in_t - c.entry_t, 3)
            if dur >= 0.25:
                self.corner_transits.append({
                    "entry_t": round(c.entry_t, 3),
                    "exit_t": round(c.last_in_t, 3),
                    "duration_s": dur,
                    "lap_pct": round(c.start_lap_pct, 2),
                    "max_edge_ratio": round(c.max_edge_ratio, 3),
                    "early_coast_s": round(c.early_coast_s, 3),
                    "departed": bool(c.departed),
                })
            self._active_corner = None

    def summary(self) -> dict[str, Any]:
        counts = {
            "true_positive": 0,
            "false_positive": 0,
            "false_negative": 0,
            "action_changed_unverifiable": 0,
        }
        tp_leads: list[float] = []
        tp_pred_errs: list[float] = []
        fp_margins: list[float] = []
        for ev in self.events:
            out = str(ev["outcome"])
            if out in counts:
                counts[out] += 1
            if out == "true_positive":
                if isinstance(ev.get("lead_s"), (int, float)):
                    tp_leads.append(float(ev["lead_s"]))
                if isinstance(ev.get("pred_exceed_err_s"), (int, float)):
                    tp_pred_errs.append(abs(float(ev["pred_exceed_err_s"])))
            elif out == "false_positive" and isinstance(ev.get("actual_min_margin"), (int, float)):
                fp_margins.append(float(ev["actual_min_margin"]))

        verifiable = counts["true_positive"] + counts["false_positive"]
        normal_corners = [c for c in self.corner_transits if not c["departed"]]
        return {
            "total_events": len(self.events),
            **counts,
            "verifiable_precision": round(counts["true_positive"] / verifiable, 3) if verifiable else None,
            "mean_tp_lead_s": round(sum(tp_leads) / len(tp_leads), 3) if tp_leads else None,
            "mean_tp_time_err_s": round(sum(tp_pred_errs) / len(tp_pred_errs), 3) if tp_pred_errs else None,
            "mean_fp_min_margin": round(sum(fp_margins) / len(fp_margins), 3) if fp_margins else None,
            "corner_transits_count": len(self.corner_transits),
            "normal_corners_count": len(normal_corners),
            "departed_corners_count": len(self.corner_transits) - len(normal_corners),
            "mean_normal_corner_s": (
                round(sum(c["duration_s"] for c in normal_corners) / len(normal_corners), 3)
                if normal_corners
                else None
            ),
            "total_corner_time_s": round(sum(c["duration_s"] for c in self.corner_transits), 2),
        }

    def save(self, path: Path) -> None:
        if not self.events and not self.corner_transits:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            path,
            {"summary": self.summary(), "events": self.events, "corner_transits": self.corner_transits},
            indent=2,
        )


class EarlyCoastGate:
    """P1 longitudinal-only early throttle release gate (default disabled in shadow mode).

    Only suppresses `UP` (and `N`) briefly when:
      - localization is verified (`on-road`, body heading, no gate/teleport),
      - learned turn dynamics are ready,
      - `keep_speed` rollout clearly exits road (`>= keep_edge_thresh`) for 2 consecutive ticks,
      - `coast_early` rollout provides a meaningful margin gain (`>= min_margin_gain`).
    Never alters steering (`LEFT`/`RIGHT`) and never presses `DOWN`.
    """

    def __init__(
        self,
        *,
        keep_edge_thresh: float = 1.32,
        release_edge_thresh: float = 1.02,
        max_exceed_s: float = 1.25,
        min_margin_gain: float = 0.20,
        min_speed_norm: float = 3.4,
        floor_speed_norm: float = 3.0,
        max_coast_s: float = 0.72,
        cooldown_s: float = 0.28,
    ) -> None:
        self.keep_edge_thresh = float(keep_edge_thresh)
        self.release_edge_thresh = float(release_edge_thresh)
        self.max_exceed_s = float(max_exceed_s)
        self.min_margin_gain = float(min_margin_gain)
        self.min_speed_norm = float(min_speed_norm)
        self.floor_speed_norm = float(floor_speed_norm)
        self.max_coast_s = float(max_coast_s)
        self.cooldown_s = float(cooldown_s)
        self.reset()

    def reset(self) -> None:
        self.active: bool = False
        self._trigger_streak: int = 0
        self._started_at: float = 0.0
        self._cooldown_until: float = 0.0
        self._cur_episode: dict[str, Any] | None = None
        self.interventions: list[dict[str, Any]] = []
        self.suppressed_ticks: int = 0

    def _finish_episode(self, now: float, speed_norm: float, reason: str) -> None:
        if self._cur_episode is not None:
            self._cur_episode["resume_t"] = round(float(now), 3)
            self._cur_episode["duration_s"] = round(float(now) - float(self._cur_episode["start_t"]), 3)
            self._cur_episode["resume_speed"] = round(float(speed_norm), 2)
            self._cur_episode["resume_reason"] = reason
            self.interventions.append(self._cur_episode)
            self._cur_episode = None
        self.active = False
        self._trigger_streak = 0

    def apply(
        self,
        *,
        now: float,
        lap_pct: float,
        speed_norm: float,
        edge_ratio: float,
        desired: set[str],
        shadow: FeasibilitySnapshot | None,
        localization_trusted: bool,
        dynamics_ready: bool,
    ) -> tuple[set[str], bool]:
        """Return `(possibly_adjusted_keys, suppressed_up_this_tick)`."""
        t = float(now)
        if not (localization_trusted and dynamics_ready) or shadow is None or "DOWN" in desired:
            if self.active:
                self._finish_episode(t, speed_norm, "context_invalid")
            self._trigger_streak = 0
            return desired, False

        if self.active:
            if self._cur_episode is not None:
                self._cur_episode["peak_keep_edge"] = max(
                    float(self._cur_episode["peak_keep_edge"]), round(shadow.keep_max_edge, 3)
                )
                self._cur_episode["actual_max_edge"] = max(
                    float(self._cur_episode["actual_max_edge"]), round(float(edge_ratio), 3)
                )
            elapsed = t - self._started_at
            if shadow.keep_max_edge <= self.release_edge_thresh:
                self._finish_episode(t, speed_norm, "keep_safe")
                return desired, False
            if speed_norm < self.floor_speed_norm:
                self._finish_episode(t, speed_norm, "speed_floor")
                self._cooldown_until = t + self.cooldown_s
                return desired, False
            if elapsed >= self.max_coast_s:
                self._finish_episode(t, speed_norm, "max_coast_cap")
                self._cooldown_until = t + self.cooldown_s
                return desired, False
            if "UP" in desired or "N" in desired:
                adjusted = set(desired)
                adjusted.discard("UP")
                adjusted.discard("N")
                self.suppressed_ticks += 1
                return adjusted, True
            return desired, False

        # Not currently coasting: check 2-frame debounced entry condition
        wants_coast = (
            t >= self._cooldown_until
            and "UP" in desired
            and speed_norm >= self.min_speed_norm
            and shadow.keep_max_edge >= self.keep_edge_thresh
            and shadow.first_exceed_s is not None
            and shadow.first_exceed_s <= self.max_exceed_s
            and shadow.margin_gain_coast >= self.min_margin_gain
            and shadow.recommended_action in ("coast_early", "brake_entry")
        )
        if wants_coast:
            self._trigger_streak += 1
            if self._trigger_streak >= 2:
                self.active = True
                self._started_at = t
                self._cur_episode = {
                    "start_t": round(t, 3),
                    "lap_pct": round(float(lap_pct), 2),
                    "entry_speed": round(float(speed_norm), 2),
                    "peak_keep_edge": round(shadow.keep_max_edge, 3),
                    "coast_pred_edge": round(shadow.coast_max_edge, 3),
                    "actual_max_edge": round(float(edge_ratio), 3),
                }
                adjusted = set(desired)
                adjusted.discard("UP")
                adjusted.discard("N")
                self.suppressed_ticks += 1
                return adjusted, True
        else:
            self._trigger_streak = 0
        return desired, False

    def finish(self, now: float, speed_norm: float = 0.0) -> None:
        if self.active:
            self._finish_episode(now, speed_norm, "episode_end")

    def summary(self) -> dict[str, Any]:
        durs = [float(ep["duration_s"]) for ep in self.interventions if isinstance(ep.get("duration_s"), (int, float))]
        return {
            "interventions": len(self.interventions),
            "suppressed_ticks": int(self.suppressed_ticks),
            "total_coast_s": round(sum(durs), 2),
            "mean_coast_s": round(sum(durs) / len(durs), 3) if durs else 0.0,
        }
