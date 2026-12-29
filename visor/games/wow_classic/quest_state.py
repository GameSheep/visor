"""Quest intent and reconciliation. No routes, screen coordinates or input commands."""

from dataclasses import asdict, dataclass, replace
import time

from .field_yield import DELIVERY
from .lamp_state import reward_advanced


TURNINS = {
    1: ("突然醒来", 1), 2: ("无脑的僵尸", 1), 3: ("断骨骷髅", 1),
    4: ("捡破烂", 2), 5: ("夜行蜘蛛洞穴", 3), 6: ("血色十字军", 3),
    7: ("十字军信使", 3), 8: ("被诅咒者", 4), 9: ("玛拉的遗愿", 4),
}


@dataclass(frozen=True)
class Plan:
    phase: str = ""
    key: int | None = None
    field: str | None = None


@dataclass(frozen=True)
class Goal:
    zone: int
    key: int | None
    phase: str
    stage2: bool
    remaining: int | None
    turnin: int | None
    reward_seq: int | None
    quest_count: int
    kill: bool | None
    seen: float
    rewarded: bool = False

    @classmethod
    def parse(cls, row):
        goal = cls(**row)

        def number(n, high):
            return type(n) is int and 0 <= n <= high

        if not (number(goal.zone, 65535) and goal.zone and type(goal.stage2) is bool
                and number(goal.quest_count, 31) and (goal.kill is None or type(goal.kill) is bool)
                and type(goal.rewarded) is bool
                and (goal.reward_seq is None or number(goal.reward_seq, 255))
                and type(goal.seen) in (int, float)
                and ((goal.phase == "turnin" and type(goal.turnin) is int
                      and goal.turnin in TURNINS and goal.key is goal.remaining is None)
                     or (goal.phase in ("objective", "kill") and number(goal.key, 127)
                         and goal.key and number(goal.remaining, 63) and goal.turnin is None))):
            raise ValueError("invalid quest goal")
        return goal if 0 <= time.time() - goal.seen <= 86400 else None


class QuestState:
    """One verified goal survives nested interruptions. Only live evidence can resume it."""

    def __init__(self):
        self.plan = Plan()
        self.goal = None
        self.interruptions = []
        self.waiting = None
        self.candidate = None
        self.probe_since = self.clear_since = None
        self.resume = None

    def checkpoint(self):
        return asdict(self.goal) if self.goal else None

    def restore(self, row):
        goal = Goal.parse(row) if row is not None else None
        self.goal = goal
        self.interruptions.clear()
        self.resume = self.waiting = self.candidate = None
        if goal:
            self.suspend("restart")

    def suspend(self, reason):
        self.candidate = None
        if not self.goal or reason in self.interruptions:
            return False
        self.interruptions.append(reason)
        return True

    def _repeat(self, snap, identity):
        prior = self.candidate
        if prior is not None and prior[1] is not None and (
                snap.sample_seq is None or not 0 < (snap.sample_seq - prior[1]) % 256 < 128):
            return False
        self.candidate = identity, snap.sample_seq
        return prior is not None and prior[0] == identity

    def admit(self, snap):
        self.resume = self.waiting = None
        old = self.goal
        target = (old.turnin or DELIVERY.get(old.key)) if old else None
        # The reward row is a pulse and may clear before the stale dialog.
        if (target and not old.rewarded and (self.interruptions or snap.combat)
                and snap.v2_ready and not (snap.player_dead or snap.player_ghost)
                and snap.reward_code == target and snap.reward_npc == TURNINS[target][1]
                and reward_advanced(old.reward_seq, snap.reward_seq)):
            self.goal = old = replace(old, rewarded=True)
        if snap.player_ghost or snap.player_dead or snap.combat or snap.drowning:
            reason = ("ghost" if snap.player_ghost else "death" if snap.player_dead
                      else "combat" if snap.combat else "drowning")
            self.suspend(reason)
            return False
        if not self.interruptions:
            return True
        if not (snap.v2_ready and snap.has_coords and snap.zone_hash and snap.quest_strip_present):
            self.waiting = "missing_evidence"
            self.candidate = None
            return False
        delivery = snap.turnin_code if snap.turnin_code in TURNINS else None
        stale_dialog = snap.mode in (2, 3) or (old.key and snap.quest_key == old.key)
        if old.rewarded and (delivery == target or (not delivery and stale_dialog)):
            self.waiting = "reward_pending_refresh"
            return False
        if not delivery and (snap.mission_code == 13 or (
                snap.any_quest_complete and (snap.turnin_code is None or snap.mode in (2, 3)))):
            self.waiting = "missing_identity"
            self.candidate = None
            return False
        if delivery and delivery == target:
            result = "delivery"
        elif old.rewarded:
            result = "rewarded"
        elif old.key and snap.quest_key == old.key and snap.quest_remaining is not None and not delivery:
            if (not snap.quest_count or not snap.quest_remaining
                    or (old.kill is not None and snap.objective_kill is None)
                    or (old.stage2 and snap.objective_stage2 is None)):
                self.waiting = "awaiting_stage"
                self.candidate = None
                return False
            result = ("stage_changed" if (bool(snap.objective_stage2) != old.stage2
                                          or snap.objective_kill != old.kill)
                      else "progress" if snap.quest_remaining < old.remaining
                      else "recount" if snap.quest_remaining > old.remaining
                      else "same_goal")
        elif delivery or (snap.quest_key and snap.quest_remaining is not None) or (
                snap.quest_key == 0 and snap.quest_count == 0 and not snap.any_quest_complete):
            # A single transient selection cannot redirect a handoff or replace the task.
            identity = (snap.zone_hash, delivery, snap.quest_key, snap.objective_stage2,
                        snap.objective_kill, snap.alternate_key, snap.quest_count)
            if not self._repeat(snap, identity):
                self.waiting = "changed_task"
                return False
            if old.key and not delivery and snap.alternate_key == old.key and snap.quest_key:
                self.waiting = "select_original"
                return False
            if snap.quest_count >= old.quest_count:
                self.waiting = "identity_conflict"
                return False
            result = "replaced"
        else:
            self.candidate = None
            self.waiting = "missing_identity"
            return False
        self.resume = dict(event="quest_reconciled", reasons=list(self.interruptions), result=result,
                           previous_key=old.key, previous_turnin=old.turnin, key=snap.quest_key,
                           remaining=snap.quest_remaining, zone=snap.zone_hash, relocated=old.zone != snap.zone_hash)
        self.interruptions.clear()
        self.candidate = self.clear_since = self.probe_since = None
        if result in ("replaced", "rewarded"):
            self.goal = None
        return True

    def choose(self, snap, now, *, delivery, pending_kills, local, pickup):
        """Compute the next stage without inspecting or executing any movement."""
        if (not snap.v2_ready or snap.player_dead or snap.player_ghost or snap.combat
                or snap.drowning or self.interruptions):
            return None
        old = self.plan
        uncertain = (snap.any_quest_complete and snap.turnin_code not in TURNINS
                     and snap.mission_code in (11, 12, 15))
        if not old.phase and uncertain and snap.quest_key is None:
            if self.probe_since is None:
                self.probe_since = now
            if now - self.probe_since < 3:
                return None
        self.probe_since = None
        if (old.phase in ("kill", "objective") and uncertain
                and (snap.turnin_code is None or snap.quest_remaining is None
                     or (snap.quest_incomplete is None and snap.objective_kill is None))):
            return None
        if delivery:
            self.clear_since = None
        elif old.phase == "turnin" and not self.resume:
            if self.clear_since is None:
                self.clear_since = now
            if now - self.clear_since < .8:
                return None
        if (not delivery and old.field and snap.quest_count and snap.mission_code != 13
                and (not snap.has_coords or snap.quest_key is None or snap.objective_kill is None)):
            return None
        if delivery:
            phase = "turnin"
        elif not snap.quest_count and snap.quest_strip_present and local and pickup:
            phase = "pickup"
        elif snap.quest_count and pending_kills:
            phase = "kill"
        elif snap.quest_count and (snap.quest_strip_present or snap.mission_code):
            phase = "objective"
        else:
            phase = "explore"
        key = snap.quest_key if phase in ("objective", "kill") else None
        field = None
        if local and snap.objective_kill is not None:
            if key == 69 and phase == "kill":
                field = "skeleton"
            elif key == 9 and phase == "objective":
                field = "scarlet"
            elif key == 57 and phase == "objective":
                field = "messenger"
            elif key in (126, 19):
                field = "grave" if snap.objective_stage2 else "fipps"
                phase = "objective" if snap.objective_stage2 else "kill"
            elif key in (106, 13) and phase == "kill":
                field = "night_spider" if snap.objective_stage2 else "young_spider"
            elif key == 24 and phase == "objective":
                field = "boxes"
        if snap.quest_strip_present and snap.has_coords and snap.zone_hash:
            turnin = snap.turnin_code if phase == "turnin" and snap.turnin_code in TURNINS else None
            if turnin or (key and snap.quest_remaining is not None):
                self.goal = Goal(snap.zone_hash, key, phase, bool(key and snap.objective_stage2),
                                 None if turnin else snap.quest_remaining, turnin,
                                 snap.reward_seq, snap.quest_count, None if turnin else snap.objective_kill,
                                 time.time())
            elif phase in ("pickup", "explore") and not snap.quest_count:
                self.goal = None
        if phase == old.phase and (not key or key == old.key) and old.field == field:
            return None
        self.plan = Plan(phase, key, field)
        return old
