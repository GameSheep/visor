"""Per-command evidence from raw VisorField samples. Never retain camera frames."""

from __future__ import annotations

from dataclasses import dataclass

from visor.protocol import Command

from .field_yield import DELIVERY
from .quest_state import TURNINS
from .lamp_state import CommandCell, LampSnapshot, reward_advanced
from .tirisfal_route import angle_diff_deg, dist_yards


@dataclass(frozen=True)
class View:
    step: int
    captured: float
    snap: LampSnapshot
    heading: float | None

    @property
    def objective(self):
        s = self.snap
        if (s.v2_ready and s.quest_strip_present and s.quest_key and s.quest_remaining is not None
                and not (s.player_dead or s.player_ghost)):
            return (s.zone_hash, s.quest_key, s.mission_code, s.objective_stage2, s.objective_kill)
        return None

    def completes(self, objective):
        """The last item often removes the tracked title instead of showing zero."""
        s = self.snap
        return bool(objective and s.v2_ready and s.quest_strip_present
                    and s.zone_hash == objective[0] and s.quest_key == 0
                    and s.quest_remaining == 0 and s.any_quest_complete
                    and s.turnin_code and DELIVERY.get(objective[1]) == s.turnin_code
                    and not (s.player_dead or s.player_ghost))


@dataclass
class Trial:
    action_id: str
    command: Command
    guard: str
    before: View
    finished: float
    readings: int = 0
    visual: View | None = None
    candidate_title: tuple | None = None

    @property
    def timeout(self):
        if self.guard in ("capacity", "shop"):
            return 3.
        return 4. if self.guard in ("handoff", "accept", "loot", "revive", "release") else 1.5

    def invalidated_by(self, view):
        a, b = self.before.snap, view.snap
        if view.captured > self.finished + self.timeout + 1:
            return "late_frame"
        if (self.guard in ("loot", "strike") and self.before.objective != view.objective
                and not (self.guard == "loot" and not a.turnin_code and a.objective_kill is False
                         and view.completes(self.before.objective))):
            return "objective_changed"
        if (self.guard in ("handoff", "accept", "page", "shop", "capacity", "loot", "dialog", "close", "switch")
                and (b.combat or b.drowning or b.player_dead or b.player_ghost)):
            return "interrupted"
        if self.guard == "strike" and a.target_seq != b.target_seq:
            return "target_changed"
        if self.guard == "handoff":
            if b.reward_seq != a.reward_seq:
                if not reward_advanced(a.reward_seq, b.reward_seq):
                    return "reward_missing_or_stale"
                if (b.reward_seq - a.reward_seq) % 256 != 1:
                    return "reward_gap"
            elif b.turnin_code not in (None, 0, a.turnin_code):
                return "delivery_changed"
        return None


def _guard(s, cmd):
    if cmd.op in ("key_tap", "key_down"):
        if cmd.key in ("W", "Q", "S", "E", "UP", "DOWN"):
            return "move"
        if cmd.key in ("LEFT", "RIGHT"):
            return "turn"
        if cmd.key == "TAB":
            return "target"
        if cmd.key == "ESC" and (s.inventory_panel or s.service_panel or s.dialog_open):
            return "close"
    if cmd.op != "mouse_click":
        return None
    if cmd.button == "left":
        point = cmd.x, cmd.y
        if s.mode == 2 and point == s.cell(2):
            if s.dialog_stage in ("list", "progress"):
                return "page"
            if s.dialog_stage == "accept":
                return "accept"
            if s.dialog_stage == "reward" and s.turnin_code not in TURNINS:
                return None
            return "handoff" if s.turnin_code in TURNINS else "accept"
        if point == s.cell(CommandCell.RELEASE_OR_REZ):
            return "revive" if s.player_ghost else "release"
        if point == s.cell(CommandCell.ACQUIRE_ENEMY):
            return "target"
        if point in (s.cell(CommandCell.STRIKE), s.cell(CommandCell.MELEE_ONLY)):
            return "strike"
        if point == s.cell(CommandCell.CLEAR_UI):
            return "close"
        if point == s.cell(CommandCell.SWITCH_OBJECTIVE):
            return "switch"
        if s.service_panel and not s.trainer_open and point == s.cell(CommandCell.LOOT_OR_DIALOG):
            return "capacity"
        if s.mode == 1:
            return "loot"
    if cmd.button == "right":
        if s.hover_friendly:
            return "shop" if s.hover_npc == 5 else "dialog"
        if s.object_needed or s.hover_corpse:
            return "loot"
    return None


def _effect(trial, view):
    """True/False are measured changes/no change. None is missing evidence."""
    before = trial.before
    a, b = before.snap, view.snap
    kind = trial.guard
    if not (a.v2_ready and b.v2_ready):
        return None
    if kind == "move" and a.has_coords and b.has_coords:
        return dist_yards(a.x, a.y, b.x, b.y, zone_hash=a.zone_hash) >= .5
    if kind == "turn" and before.heading is not None and view.heading is not None:
        direction = 1 if trial.command.key == "RIGHT" else -1
        return direction * angle_diff_deg(before.heading, view.heading) >= 2
    if kind == "target" and None not in (a.target_seq, b.target_seq):
        return 0 < (b.target_seq - a.target_seq) % 256 < 128
    if kind == "strike" and None not in (a.strike_seq, b.strike_seq):
        return 0 < (b.strike_seq - a.strike_seq) % 8 < 4
    if kind == "switch" and a.quest_key and b.quest_key:
        if a.alternate_key:
            return a.alternate_key == b.quest_key
        return a.quest_key != b.quest_key
    if kind == "capacity" and None not in (a.free_bag_slots, b.free_bag_slots):
        return b.free_bag_slots > a.free_bag_slots
    if kind == "loot":
        if a.mode == 1:
            return b.mode != 1
        if b.mode == 1:
            return True
        if None not in (a.free_bag_slots, b.free_bag_slots):
            return b.free_bag_slots < a.free_bag_slots
    if kind == "revive":
        return not (b.player_dead or b.player_ghost)
    if kind == "release" and a.player_dead:
        return b.player_ghost
    if kind == "shop" and not a.service_panel:
        return b.service_panel and not b.trainer_open
    if kind == "dialog" and not a.dialog_open:
        return b.dialog_open or b.mode in (2, 3)
    if kind == "page" and b.mode == 2 and b.dialog_stage:
        return b.dialog_stage != a.dialog_stage
    if kind == "close" and (a.dialog_open or a.service_panel or a.inventory_panel or a.mode):
        return not (b.dialog_open or b.service_panel or b.inventory_panel or b.mode)
    if kind == "handoff" and None not in (a.reward_seq, b.reward_seq):
        if a.reward_seq == b.reward_seq:
            return False
        if (b.reward_seq - a.reward_seq) % 256 == 1:
            return b.reward_code == a.turnin_code and b.reward_npc == TURNINS[a.turnin_code][1]
    if kind == "accept" and (a.dialog_stage == "accept" or
                             a.turnin_code == 0 and not a.any_quest_complete):
        if b.quest_count != a.quest_count + 1 or (b.mode == 2 and b.dialog_stage in (None, "accept")):
            return False
        if not a.quest_count and a.quest_strip_present:
            return bool(view.objective and b.quest_remaining and b.objective_kill is not None
                        and b.quest_key != a.quest_key)
        return True
    return None


class QuestActions:
    """One pending check per effect. All times use the host monotonic clock."""

    MAX_FRAME_AGE = .45

    def __init__(self, logger, backend):
        self.logger = logger
        self.backend = backend
        self.scene = 0
        self.view = None
        self.pending = {}
        self.plans = {}
        self.low = self.candidate = None
        self.final_drop = self.last_delivery = None
        self.recoveries = 0

    def gap(self, reason):
        self.cancel(reason)
        self.final_drop = self.last_delivery = None
        if self.view is None:
            return
        for trial in self.pending.values():
            self._interrupt(trial, reason)
        self.pending.clear()
        self.view = self.low = self.candidate = None

    def observe(self, step, captured, snap, heading):
        view = View(step, captured, snap, heading)
        if self.view:
            old = self.view.snap
            if step <= self.view.step or captured <= self.view.captured:
                return
            if (old.zone_hash != snap.zone_hash or old.v2_ready != snap.v2_ready
                    or (not (old.player_dead or old.player_ghost) and (snap.player_dead or snap.player_ghost))):
                self.gap("scene_changed")
            elif old.sample_seq is not None and (snap.sample_seq is None or
                    not 0 < (snap.sample_seq - old.sample_seq) % 256 < 128):
                self.gap("sample_reset")
        if not self.view:
            self.scene = step
        previous = self.view
        self.view = view
        advance = self._objective(previous)
        for kind, trial in list(self.pending.items()):
            age = captured - trial.finished
            if age <= 0:
                continue
            limit = trial.timeout
            effect, progress = "unknown", "unknown"
            reason = trial.invalidated_by(view)
            a = trial.before.snap
            if reason:
                self._interrupt(trial, reason, view)
            else:
                changed = _effect(trial, view)
                if kind == "accept" and not a.quest_count and a.quest_strip_present:
                    # The count can lead the title or share a torn frame with an
                    # old title. Wait for the same live objective twice.
                    title = view.objective if changed else None
                    if title != trial.candidate_title:
                        trial.candidate_title = title
                        changed = None
                if changed is not None:
                    trial.readings += 1
                if trial.before.objective and trial.before.objective == view.objective:
                    if snap.quest_remaining == a.quest_remaining:
                        progress = "unchanged"
                if changed and age > limit and not trial.visual:
                    reason = "late_frame"
                elif advance == trial.action_id:
                    effect, reason, progress = "confirmed", "counter_decreased", "advanced"
                elif changed or trial.visual:
                    # A loot window or strike pulse can precede the counter by several frames.
                    if kind in ("loot", "strike") and (view.objective or self.final_drop) and age < limit:
                        trial.visual = trial.visual or view
                        continue
                    effect, reason = "confirmed", kind
                    if kind in ("handoff", "accept"):
                        progress = "delivered" if kind == "handoff" else "accepted"
                        self._quest_transition(trial, view)
                elif kind == "handoff" and changed is False and a.reward_seq != snap.reward_seq:
                    effect, reason = "unexpected", "reward_mismatch"
                elif age >= limit:
                    if changed is False and trial.readings >= 2:
                        effect, reason = "unchanged", "deadline"
                    else:
                        reason = "insufficient_evidence"
                if reason:
                    self._finish(trial.action_id, reason, effect, progress, view, trial.visual)
            if reason:
                del self.pending[kind]

    def _quest_transition(self, trial, view):
        a, b = trial.before.snap, view.snap
        if trial.guard == "handoff":
            self.last_delivery = (trial.action_id, view)
            return
        delivery, self.last_delivery = self.last_delivery, None
        if (not view.objective or not b.quest_remaining or b.objective_kill is None
                or b.quest_key == a.quest_key):
            return
        self.logger.write(event="quest_accepted", key=b.quest_key, remaining=b.quest_remaining,
                          action_id=trial.action_id, observed_step=view.step)
        if not delivery:
            return
        action_id, receipt = delivery
        paid = receipt.snap
        if (0 <= trial.before.captured - receipt.captured <= 30
                and paid.zone_hash == b.zone_hash and paid.reward_seq == a.reward_seq == b.reward_seq
                and paid.quest_count == a.quest_count == 0 and not a.quest_key
                and DELIVERY.get(b.quest_key) and DELIVERY[b.quest_key] != paid.reward_code):
            self.logger.write(event="quest_chain_advanced", delivery=paid.reward_code,
                              reward_seq=paid.reward_seq, npc=paid.reward_npc,
                              handoff_action_id=action_id, accept_action_id=trial.action_id,
                              key=b.quest_key, remaining=b.quest_remaining, observed_step=view.step)

    def _objective(self, previous):
        """Count observed progress once, independent of command volume or attribution."""
        v = self.view
        rem = v.snap.quest_remaining
        if self.final_drop:
            before, first = self.final_drop
            self.final_drop = None
            if v.captured - first.captured <= 3 and v.completes(before.objective):
                return self._progress(before.objective, before.snap.quest_remaining, 0, first, v)
        if (previous and previous.snap.turnin_code == 0 and previous.snap.quest_remaining
                and v.captured - previous.captured <= 3 and v.completes(previous.objective)):
            self.final_drop = (previous, v)
        if (not previous or not v.objective or previous.objective != v.objective
                or v.captured - previous.captured > 3):
            self.low, self.candidate = rem, None
        elif rem >= self.low:
            self.candidate = None
        elif self.candidate is None or rem > self.candidate.snap.quest_remaining:
            self.candidate = v
        else:
            confirmed = self.candidate.snap.quest_remaining
            linked = self._progress(v.objective, self.low, confirmed, self.candidate, v)
            self.low = confirmed
            self.candidate = v if rem < confirmed else None
            return linked

    def _progress(self, objective, old, remaining, first, view):
        # Only link a unique, still pending interaction that predates both readings.
        candidates = [t.action_id for t in self.pending.values()
                      if t.guard in ("loot", "strike") and t.before.objective == objective
                      and t.finished < first.captured
                      and view.captured - t.finished <= t.timeout and not t.invalidated_by(view)]
        linked = candidates[0] if len(candidates) == 1 else None
        self.logger.write(event="objective_progress", scene=self.scene, objective=objective,
                          from_remaining=old, remaining=remaining, first_step=first.step,
                          confirmed_step=view.step, action_id=linked)
        return linked

    def plan(self, commands, state, phase):
        return [self._plan(cmd, str(i), state, phase) for i, cmd in enumerate(commands)]

    def deadline(self, cmd):
        if cmd.op not in ("key_up", "stop_all"):
            return self.view.captured + self.MAX_FRAME_AGE

    def _plan(self, cmd, slot, state, phase):
        v = self.view
        action_id = f"{v.step}.{slot}"
        guard = _guard(v.snap, cmd)
        self.plans[action_id] = (v, cmd, guard)
        self.logger.write(event="action_plan", action_id=action_id, source_step=v.step,
                          scene=self.scene, backend=self.backend, captured_at=v.captured,
                          dispatch_by=None if state == "AUX" else self.deadline(cmd),
                          sample=v.snap.sample_seq, state=state, phase=phase, guard=guard,
                          quest_key=v.snap.quest_key, turnin=v.snap.turnin_code,
                          command=cmd.model_dump(exclude_none=True))
        return action_id

    def receipt(self, action_id, started, finished, status, reason=None, attempts=1):
        plan = self.plans.pop(action_id, None)
        if not plan:
            return
        source, cmd, guard = plan
        self.logger.write(event="action_receipt", action_id=action_id, status=status,
                          started_at=started, finished_at=finished, reason=reason, attempts=attempts)
        if status != "completed":
            self._finish(action_id, reason or status)
        elif not guard:
            self._finish(action_id, "no_visual_guard")
        elif source is not self.view or not source.captured <= started <= finished:
            self._finish(action_id, "stale_receipt")
        elif started >= source.captured + self.MAX_FRAME_AGE:
            self._finish(action_id, "frame_expired")
        else:
            old = self.pending.get(guard)
            if old:
                self._interrupt(old, "superseded")
            self.pending[guard] = Trial(action_id, cmd, guard, source, finished)
        return guard

    def auxiliary(self, cmd, slot, started, finished, success, reason=None):
        # Emit urgent releases before writing diagnostics.
        action_id = self._plan(cmd, slot, "AUX", None)
        self.receipt(action_id, started, finished, "completed" if success else "failed", reason)

    def recovery(self, cmd, captured, started, finished, success):
        """Recovery may be triggered precisely because no valid view exists."""
        self.recoveries += 1
        step = self.logger.step_id
        slot = f"recovery{self.recoveries}"
        action_id = f"{step}.{slot}"
        self.plans[action_id] = (None, cmd, None)
        self.logger.write(event="action_plan", action_id=action_id, source_step=step,
                          backend=self.backend, captured_at=captured, state="RECOVERY",
                          command=cmd.model_dump(exclude_none=True))
        self.receipt(action_id, started, finished, "completed" if success else "failed",
                     None if success else "recovery_interrupted")

    def cancel(self, reason):
        for action_id in list(self.plans):
            self.receipt(action_id, None, None, "cancelled", reason, attempts=0)

    def _interrupt(self, trial, reason, view=None):
        self._finish(trial.action_id, reason, "confirmed" if trial.visual else "unknown",
                     view=trial.visual or view)

    def _finish(self, action_id, reason, effect="unknown", progress="unknown", view=None, visual=None):
        self.logger.write(event="action_outcome", action_id=action_id, effect=effect,
                          progress=progress, reason=reason, observed_step=view.step if view else None,
                          first_effect_step=visual.step if visual else None,
                          observed_at=view.captured if view else None)
