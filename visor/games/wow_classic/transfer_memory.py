"""Cross-site and cross-zone learning for detours, obstacle habits, and recovery policies.

Never stores raw destinations, compass headings, or unverified single-site counts.
Every learned preference is anchored to spatially independent sites, decays over time,
and yields immediately to a local counterexample.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any

from .tirisfal_route import dist_yards

PORTABLE_POLICIES = frozenset({
    "clear_and_unstuck",
    "switch_band(+1)",
    "switch_band(-1)",
    "use_hearthstone",
    "mark_danger",
})

_WALL_LEARN_STATES = frozenset({"WALL_LEARN", "DEEP_UNSTICK"})
_INDOOR_STATES = frozenset({"INDOOR_SLAM"})
_VISION_OBSTACLE_STATES = frozenset({
    "VISION_DETOUR", "VISUAL_AVOID", "SLOPE_CLIMB", "WALL_HOP", "STUCK_ESCAPE", "TERRAIN_SKIRT",
})
_QUEST_LOOP_STATES = frozenset({
    "QUEST_HUB", "QUEST_NPC", "QUEST_SCAN", "QUEST_WAIT", "QUEST_REROUTE", "QUEST_OBJECT",
})
_SEARCH_PATROL_STATES = frozenset({"PATROL", "SCAN", "VISION_GOAL", "VISION_EXPLORE"})
_SPECIAL_STATES = frozenset({"REST", "CORPSE_RUN", "DEAD", "DIALOG", "VENDOR", "COMBAT"})


def classify_situation(recent_states: list[str] | tuple[str, ...]) -> str:
    """Map recent controller states into a coarse, transferable behavioral situation."""
    states = set(recent_states or ())
    if states & _WALL_LEARN_STATES:
        return "wall_learn"
    if states & _INDOOR_STATES:
        return "indoor"
    if states & _VISION_OBSTACLE_STATES:
        return "vision_obstacle"
    if states & _QUEST_LOOP_STATES:
        return "quest_loop"
    if states & _SEARCH_PATROL_STATES:
        return "search_patrol"
    if states & _SPECIAL_STATES:
        return "special_state"
    return "general"


def policy_key(plan_type: str, plan_args: dict[str, Any] | None = None) -> str:
    """Canonical strategy family name, stripping location-specific coordinates and durations."""
    args = plan_args or {}
    if plan_type == "switch_band":
        delta = -1 if int(args.get("delta", 1)) < 0 else 1
        return f"switch_band({delta:+d})"
    return str(plan_type)


def _valid_pos(x: float, y: float) -> bool:
    return 0 < x < 100 and 0 < y < 100


@dataclass(frozen=True)
class Trial:
    zone: int
    context: str
    x: float
    y: float
    angle: int
    success: bool
    at: float


class DetourMemory:
    TTL = 7 * 86400
    LIMIT = 256
    SITE = 24

    def __init__(self, rows=()):
        self.trials: list[Trial] = []
        now = time.time()
        for row in rows[-self.LIMIT:]:
            try:
                trial = Trial(**row)
                if (trial.angle in (85, 125) and type(trial.success) is bool
                        and _valid_pos(trial.x, trial.y)
                        and 0 <= now - trial.at < self.TTL):
                    self.trials.append(trial)
            except (TypeError, ValueError):
                continue

    def dump(self):
        return [asdict(t) for t in self.trials]

    def _near(self, t: Trial, pos: tuple[float, float]) -> bool:
        return dist_yards(t.x, t.y, *pos, zone_hash=t.zone) < self.SITE

    def record(self, zone: int, context: str, pos: tuple[float, float], angle: int, success: bool):
        if angle not in (85, 125) or not zone or not context or not _valid_pos(*pos):
            return
        now = time.time()
        # Anchor a site's coordinates so small changes don't move the site.
        match = next((t for t in reversed(self.trials) if t.zone == zone
                      and t.context == context and 0 <= now - t.at < self.TTL
                      and self._near(t, pos)), None)
        if match:
            pos = match.x, match.y
        self.trials = [t for t in self.trials if 0 <= now - t.at < self.TTL
                       and (t.zone, t.context, t.x, t.y, t.angle)
                       != (zone, context, *pos, angle)]
        self.trials.append(Trial(zone, context, *pos, angle, bool(success), now))
        self.trials = self.trials[-self.LIMIT:]

    def preference(self, zone: int, context: str, pos: tuple[float, float]):
        now = time.time()
        same_sites: dict[tuple[float, float], dict[int, bool]] = {}
        cross_sites: dict[tuple[int, float, float], dict[int, bool]] = {}
        local: dict[int, bool] = {}
        for t in self.trials:
            if t.context != context or not 0 <= now - t.at < self.TTL:
                continue
            if t.zone == zone:
                votes = local if self._near(t, pos) else same_sites.setdefault((t.x, t.y), {})
            else:
                votes = cross_sites.setdefault((t.zone, t.x, t.y), {})
            votes[t.angle] = t.success
        # A failed alternative alone says nothing about whether the other works.
        positive = sum(v.get(85) is False and v.get(125) is True for v in same_sites.values())
        negative = sum(v.get(125) is False or v.get(85) is True for v in same_sites.values())
        if local.get(125) is False or local.get(85) is True:
            return False, "local_counterexample", positive, negative
        if local.get(125) and local.get(85) is False:
            return True, "local_pair", positive, negative
        if positive >= 3 and positive > 2 * negative:
            return True, "other_sites", positive, negative
        # Transfer into a new zone requires >=3 head-to-head paired proofs, >=4 total
        # winning sites (including direct confirmations after learning), and zero same-zone refutations.
        if negative == 0 and cross_sites:
            x_paired = sum(v.get(85) is False and v.get(125) is True for v in cross_sites.values())
            x_direct = sum(v.get(85) is None and v.get(125) is True for v in cross_sites.values())
            x_neg = sum(v.get(125) is False or v.get(85) is True for v in cross_sites.values())
            x_total = x_paired + x_direct
            if x_paired >= 3 and x_total >= 4 and x_total > 3 * x_neg:
                return True, "cross_zone", x_total, x_neg
        return False, "other_sites", positive, negative


@dataclass(frozen=True)
class HabitTrial:
    zone: int
    family: str
    context: str
    x: float
    y: float
    action: str
    success: bool
    at: float


class HabitMemory:
    """Cross-site & cross-zone memory for obstacle/terrain reflexes (hop, slope escape, skirt)."""
    TTL = 7 * 86400
    LIMIT = 256
    SITE = 24

    def __init__(self, rows=()):
        self.trials: list[HabitTrial] = []
        now = time.time()
        for row in rows[-self.LIMIT:]:
            try:
                trial = HabitTrial(**row)
                if (trial.family and trial.context and trial.action
                        and type(trial.success) is bool
                        and _valid_pos(trial.x, trial.y)
                        and 0 <= now - trial.at < self.TTL):
                    self.trials.append(trial)
            except (TypeError, ValueError):
                continue

    def dump(self):
        return [asdict(t) for t in self.trials]

    def _near(self, t: HabitTrial, pos: tuple[float, float]) -> bool:
        return dist_yards(t.x, t.y, *pos, zone_hash=t.zone) < self.SITE

    def record(self, zone: int, family: str, context: str, pos: tuple[float, float],
               action: str, success: bool):
        if not zone or not family or not context or not action or not _valid_pos(*pos):
            return
        now = time.time()
        match = next((t for t in reversed(self.trials)
                      if t.zone == zone and t.family == family and t.context == context
                      and 0 <= now - t.at < self.TTL and self._near(t, pos)), None)
        if match:
            pos = match.x, match.y
        self.trials = [t for t in self.trials if 0 <= now - t.at < self.TTL
                       and (t.zone, t.family, t.context, t.x, t.y, t.action)
                       != (zone, family, context, *pos, action)]
        self.trials.append(HabitTrial(zone, family, context, *pos, action, bool(success), now))
        self.trials = self.trials[-self.LIMIT:]

    def should_avoid(self, zone: int, family: str, context: str, pos: tuple[float, float],
                     *, action: str):
        """Return (avoid, basis, fail_sites, win_sites) for a single zero-win reflex."""
        now = time.time()
        same_sites: dict[tuple[float, float], bool] = {}
        cross_sites: dict[tuple[int, float, float], bool] = {}
        local: bool | None = None
        for t in self.trials:
            if (t.family != family or t.context != context or t.action != action
                    or not 0 <= now - t.at < self.TTL):
                continue
            if t.zone == zone:
                if self._near(t, pos):
                    local = t.success
                else:
                    same_sites[(t.x, t.y)] = t.success
            else:
                cross_sites[(t.zone, t.x, t.y)] = t.success
        same_wins = sum(v is True for v in same_sites.values())
        same_fails = sum(v is False for v in same_sites.values())
        if local is True:
            return False, "local_win", same_fails, same_wins
        if same_wins == 0 and same_fails >= 3:
            return True, "other_sites", same_fails, same_wins
        if same_wins == 0 and cross_sites:
            x_wins = sum(v is True for v in cross_sites.values())
            x_fails = sum(v is False for v in cross_sites.values())
            if x_wins == 0 and x_fails >= 4:
                return True, "cross_zone", x_fails, x_wins
        return False, "other_sites", same_fails, same_wins

    def prefer_alternative(self, zone: int, family: str, context: str, pos: tuple[float, float],
                           *, baseline: str, candidate: str):
        """Paired cross-site preference: baseline failed AND candidate succeeded at same sites."""
        now = time.time()
        same_sites: dict[tuple[float, float], dict[str, bool]] = {}
        cross_sites: dict[tuple[int, float, float], dict[str, bool]] = {}
        local: dict[str, bool] = {}
        for t in self.trials:
            if (t.family != family or t.context != context
                    or t.action not in (baseline, candidate)
                    or not 0 <= now - t.at < self.TTL):
                continue
            if t.zone == zone:
                votes = local if self._near(t, pos) else same_sites.setdefault((t.x, t.y), {})
            else:
                votes = cross_sites.setdefault((t.zone, t.x, t.y), {})
            votes[t.action] = t.success
        pos_n = sum(v.get(baseline) is False and v.get(candidate) is True for v in same_sites.values())
        neg_n = sum(v.get(candidate) is False or v.get(baseline) is True for v in same_sites.values())
        if local.get(candidate) is False or local.get(baseline) is True:
            return False, "local_counterexample", pos_n, neg_n
        if local.get(candidate) is True and local.get(baseline) is False:
            return True, "local_pair", pos_n, neg_n
        if pos_n >= 3 and pos_n > 2 * neg_n:
            return True, "other_sites", pos_n, neg_n
        if neg_n == 0 and cross_sites:
            x_paired = sum(v.get(baseline) is False and v.get(candidate) is True for v in cross_sites.values())
            x_direct = sum(v.get(baseline) is None and v.get(candidate) is True for v in cross_sites.values())
            x_neg = sum(v.get(candidate) is False or v.get(baseline) is True for v in cross_sites.values())
            x_total = x_paired + x_direct
            if x_paired >= 3 and x_total >= 4 and x_total > 3 * x_neg:
                return True, "cross_zone", x_total, x_neg
        return False, "other_sites", pos_n, neg_n


@dataclass(frozen=True)
class PolicyTrial:
    zone: int
    anomaly_kind: str
    situation: str
    policy: str
    x: float
    y: float
    success: bool
    at: float


class PolicyMemory:
    """Cross-site & cross-zone recovery policy induction for Coach anomalies."""
    TTL = 7 * 86400
    LIMIT = 256
    SITE = 25

    def __init__(self, rows=()):
        self.trials: list[PolicyTrial] = []
        now = time.time()
        for row in rows[-self.LIMIT:]:
            try:
                trial = PolicyTrial(**row)
                if (trial.zone and trial.anomaly_kind and trial.situation and trial.policy
                        and type(trial.success) is bool
                        and _valid_pos(trial.x, trial.y)
                        and 0 <= now - trial.at < self.TTL):
                    self.trials.append(trial)
            except (TypeError, ValueError):
                continue

    def dump(self):
        return [asdict(t) for t in self.trials]

    def _near(self, t: PolicyTrial, pos: tuple[float, float]) -> bool:
        return dist_yards(t.x, t.y, *pos, zone_hash=t.zone) < self.SITE

    def record(self, zone: int, anomaly_kind: str, situation: str, policy: str,
               pos: tuple[float, float], success: bool):
        if not zone or not anomaly_kind or not situation or not policy or not _valid_pos(*pos):
            return
        now = time.time()
        match = next((t for t in reversed(self.trials)
                      if t.zone == zone and t.anomaly_kind == anomaly_kind
                      and t.situation == situation and 0 <= now - t.at < self.TTL
                      and self._near(t, pos)), None)
        if match:
            pos = match.x, match.y
        self.trials = [t for t in self.trials if 0 <= now - t.at < self.TTL
                       and (t.zone, t.anomaly_kind, t.situation, t.x, t.y, t.policy)
                       != (zone, anomaly_kind, situation, *pos, policy)]
        self.trials.append(PolicyTrial(zone, anomaly_kind, situation, policy, *pos, bool(success), now))
        self.trials = self.trials[-self.LIMIT:]

    def stats(self, zone: int, anomaly_kind: str, situation: str, pos: tuple[float, float]):
        """Return per-policy local, same-zone, and cross-zone site outcomes."""
        now = time.time()
        local: dict[str, bool] = {}
        same_sites: dict[str, dict[tuple[float, float], bool]] = {}
        cross_sites: dict[str, dict[tuple[int, float, float], bool]] = {}
        any_win_same_zone: set[str] = set()
        for t in self.trials:
            if t.anomaly_kind != anomaly_kind or not 0 <= now - t.at < self.TTL:
                continue
            if t.zone == zone and t.success:
                any_win_same_zone.add(t.policy)
            if t.situation != situation:
                continue
            if t.zone == zone:
                if self._near(t, pos):
                    local[t.policy] = t.success
                else:
                    same_sites.setdefault(t.policy, {})[(t.x, t.y)] = t.success
            else:
                cross_sites.setdefault(t.policy, {})[(t.zone, t.x, t.y)] = t.success
        return local, same_sites, cross_sites, any_win_same_zone

    def rank_portable(self, zone: int, anomaly_kind: str, situation: str, pos: tuple[float, float],
                      *, exclude: set[str] | None = None):
        """Return best proven portable policy (policy, basis, win_sites, fail_sites) or None."""
        skip = exclude or set()
        local, same_sites, cross_sites, _ = self.stats(zone, anomaly_kind, situation, pos)
        best = None
        for pol in sorted(PORTABLE_POLICIES):
            if pol in skip:
                continue
            if local.get(pol) is False:
                continue
            same = same_sites.get(pol, {})
            s_win = sum(v is True for v in same.values())
            s_fail = sum(v is False for v in same.values())
            if local.get(pol) is True:
                cand = (3, s_win + 1, -s_fail, pol, "local_win", s_win + 1, s_fail)
            elif s_win >= 3 and s_win > 2 * s_fail:
                cand = (2, s_win, -s_fail, pol, "other_sites", s_win, s_fail)
            elif s_fail == 0 and pol in cross_sites:
                x = cross_sites[pol]
                x_win = sum(v is True for v in x.values())
                x_fail = sum(v is False for v in x.values())
                if x_win >= 4 and x_win > 3 * x_fail:
                    cand = (1, x_win, -x_fail, pol, "cross_zone", x_win, x_fail)
                else:
                    continue
            else:
                continue
            if best is None or cand[:3] > best[:3]:
                best = cand
        if best is None:
            return None
        return best[3], best[4], best[5], best[6]
