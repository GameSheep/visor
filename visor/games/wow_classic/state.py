"""Section 1: Structured 6-category world state, unknown-preserving tri-state,
context invalidation, and multi-channel evidence conflict evaluation for WoW Classic 1.12.

All fields preserve `None` ("unknown") when a reading is absent from the raw game screen.
For example, an unopened bag yields `bag_free_slots=None` and `items[name]=None`,
never fabricating `0`. Zone transitions, action-bar switches, death, relogin, and target
switches automatically invalidate stale cached state so the agent rebuilds from fresh evidence.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..control import BeliefHealth, EvidenceConflict, EvidenceConflictMonitor


@dataclass
class CastState:
    spell_name: str = ""
    remaining_s: float | None = None
    total_s: float | None = None
    interruptible: bool | None = None
    channeled: bool = False


@dataclass
class SelfState:
    """Category 1: Player status."""

    hp_pct: float | None = None
    hp_rate_per_s: float = 0.0
    resource_type: str = "unknown"  # mana | rage | energy | none | unknown
    resource_pct: float | None = None
    level: int | None = None
    in_combat: bool | None = None
    posture: str = "unknown"  # standing | sitting | mounted | swimming | dead | ghost | unknown
    breath_pct: float | None = None
    cc_effects: set[str] = field(default_factory=set)  # stun | root | silence | disarm | fear | sleep
    buffs: set[str] = field(default_factory=set)
    debuffs: set[str] = field(default_factory=set)
    dot_active: bool = False
    class_name: str = "unknown"  # warrior|hunter|mage|rogue|priest|warlock|druid|shaman|paladin|unknown
    stance_or_form: str = "default"
    cast_bar: CastState | None = None
    eating: bool = False
    drinking: bool = False
    bandage_debuff_until: float = 0.0
    combo_points: int | None = None
    combo_target: str | None = None
    soul_shards: int | None = None
    ammo_count: int | None = None
    has_riding_skill: bool | None = None
    has_mount: bool | None = None


@dataclass
class TargetState:
    """Category 2: Current target status."""

    name: str | None = None
    level: int | str | None = None  # int or "boss_skull" or None
    classification: str = "unknown"  # normal | elite | rare | rare_elite | boss | unknown
    reaction: str = "unknown"  # friendly | neutral | hostile | unknown
    alive: bool | None = None
    tapped_by_other: bool | None = None
    hp_pct: float | None = None
    hp_rate_per_s: float = 0.0
    casting: CastState | None = None
    distance_band: str = "unknown"  # melee | ranged | far | unknown
    in_los: bool | None = None
    facing_ok: bool | None = None
    evading: bool = False
    fleeing: bool = False
    target_of_target_is_self: bool | None = None
    immune_schools: set[str] = field(default_factory=set)
    debuffs: set[str] = field(default_factory=set)
    confidence: float = 0.0

    screen_xy: tuple[int, int] | None = None

    def is_hostile_engageable(self) -> bool | None:
        if self.alive is False or self.tapped_by_other is True or self.evading:
            return False
        if self.reaction == "friendly":
            return False
        if self.name is None or self.reaction == "unknown" or self.alive is None:
            return None
        return self.reaction in ("hostile", "neutral") and self.alive is True


@dataclass
class NearbyUnit:
    unit_id: str
    kind: str  # enemy | neutral | friendly | npc | quest_giver | corpse | object | patrol | unknown
    screen_xy: tuple[int, int]
    name: str | None = None
    reaction: str = "unknown"
    vel_xy: tuple[float, float] = (0.0, 0.0)  # px/s compensated for camera pan
    approaching: bool | None = None
    in_combat_with_us: bool = False
    is_caster: bool | None = None
    classification: str = "unknown"
    distance_hint: str = "unknown"  # near | mid | far | unknown
    last_seen_t: float = 0.0


@dataclass
class PetState:
    present: bool = False
    alive: bool | None = None
    hp_pct: float | None = None
    happy: bool | None = None
    target_name: str | None = None
    mode: str = "defensive"  # passive | defensive | aggressive
    path_safe: bool | None = None


@dataclass
class SurroundingsState:
    """Category 3: Immediate environment & threat picture."""

    nearby_units: list[NearbyUnit] = field(default_factory=list)
    active_attackers: int = 0
    behind_patrol_risk: bool = False
    camp_respawn_risk: bool = False
    cover_corners: list[tuple[int, int]] = field(default_factory=list)
    retreat_path_clear: bool | None = None
    retreat_landmark: str | None = None
    narrow_space: bool = False  # cave / interior / narrow camp
    pet: PetState = field(default_factory=PetState)
    totem_anchor_xy: tuple[float, float] | None = None


@dataclass
class SpellSpec:
    name: str
    rank: int = 1
    role: str = "attack"  # attack|ranged_pull|opener|finisher|slow|cc|interrupt|heal|shield|buff|defensive|pet|totem|seal|judgement|cleanse|disengage|wand|dot
    key: str = "3"
    page: int = 1
    school: str = "physical"  # physical|frost|fire|arcane|shadow|holy|nature
    target_type: str = "enemy"  # enemy|self|pet|ground|none
    min_range_yd: float = 0.0
    max_range_yd: float = 5.0
    needs_facing: bool = True
    cast_s: float = 0.0
    channeled: bool = False
    resource_cost: float = 0.0
    cooldown_s: float = 0.0
    dot_s: float = 0.0
    is_aoe: bool = False
    breaks_cc: bool = True
    requires_stance: str | None = None
    requires_weapon: str | None = None
    requires_shield: bool = False
    requires_ammo: bool = False
    requires_stealth: bool = False
    replaces_auto_attack: bool = False
    ready: bool | None = None
    last_sent_at: float = 0.0
    last_lit_at: float = 0.0
    last_hit_at: float = 0.0
    cooldown_until: float = 0.0


@dataclass
class CapabilitiesState:
    """Category 4: Known skills, action bar, gear, stance & consumables."""

    spells: dict[str, SpellSpec] = field(default_factory=dict)
    action_bar_page: int = 1
    bar_verified: bool = False
    weapon_type: str | None = None
    weapon_skill: int | None = None
    has_shield: bool | None = None
    has_wand: bool | None = None
    consumables: dict[str, int | None] = field(
        default_factory=lambda: {
            "food": None,
            "water": None,
            "potion": None,
            "bandage": None,
            "reagents": None,
            "ammo": None,
        }
    )
    unspent_talent_points: int | None = None
    trainable_spells_pending: bool = False


@dataclass
class QuestObjective:
    kind: str  # kill|collect_drop|world_object|use_item|talk_deliver|explore_event_timed|escort_defend|named_elite_drop|unknown
    text: str
    current: int | None = None
    total: int | None = None
    item_name: str | None = None
    target_names: list[str] = field(default_factory=list)
    target_state_required: str = "any"  # any|alive|weakened|dead|location
    completed: bool | None = None
    kills_observed: int = 0
    drops_observed: int = 0

    def is_done(self) -> bool | None:
        if self.completed is not None:
            return self.completed
        if self.current is not None and self.total is not None:
            return self.current >= self.total
        return None


@dataclass
class QuestEntry:
    title: str
    text: str = ""
    quest_id: int | None = None
    giver: str | None = None
    receiver: str | None = None
    zone: str | None = None
    direction_hints: list[str] = field(default_factory=list)
    objectives: list[QuestObjective] = field(default_factory=list)
    status: str = "active"  # available|active|ready_to_turn_in|completed|failed|deferred
    chain_stage: int = 1
    timer_remaining_s: float | None = None
    requires_item: str | None = None
    requires_key: str | None = None
    level_required: int | None = None
    class_required: str | None = None
    rewards: list[dict[str, Any]] = field(default_factory=list)
    deferred_reason: str = ""
    recurrence: str | None = None

    def identity_key(self) -> tuple[Any, ...]:
        """Distinguish same-named chain quests by quest_id, receiver, objectives, and stage."""
        if self.quest_id is not None:
            return ("id", int(self.quest_id))
        obj_sig = tuple((o.kind, o.text, o.total) for o in self.objectives)
        return ("sig", self.title, self.receiver or "", self.chain_stage, obj_sig)

    def all_objectives_done(self) -> bool | None:
        if self.status == "ready_to_turn_in":
            return True
        if not self.objectives:
            return None
        states = [o.is_done() for o in self.objectives]
        if any(s is False for s in states):
            return False
        if all(s is True for s in states):
            return True
        return None


@dataclass
class QuestBagState:
    """Category 5: Quest log & inventory (strictly preserves unknown `None`)."""

    quests: list[QuestEntry] = field(default_factory=list)
    quest_log_opened: bool = False
    quest_log_full: bool | None = None
    bag_opened: bool = False
    bag_free_slots: int | None = None
    items: dict[str, int | None] = field(default_factory=dict)
    quest_items: set[str] = field(default_factory=set)
    junk_items: list[str] = field(default_factory=list)
    gear_candidates: list[dict[str, Any]] = field(default_factory=list)
    gold_copper: int | None = None
    hearthstone_ready: bool | None = None
    bind_location: str | None = None


@dataclass
class UIState:
    """Category 6: Current interface / screen mode & spatial reference."""

    hud_visible: bool = False
    screen_mode: str = "unknown"  # world|chat_focus|world_map|vendor|quest_dialog|gossip|loot|trainer|flight_map|spirit_healer|loading|disconnected|dead_popup|release_spirit|resurrect_popup|unknown
    open_windows: set[str] = field(default_factory=set)
    error_message: str = ""
    error_code: str = ""  # out_of_range|not_facing|no_los|on_cooldown|no_resource|bag_full|evade|immune|resist|stunned|rooted|silenced|disarmed|moving_cast|chat_focus|""
    continent: str | None = None
    zone_name: str | None = None
    subzone_name: str | None = None
    map_pct: tuple[float, float] | None = None  # (x_pct, y_pct) in 0..100
    world_coords: tuple[int, float, float, float] | None = None  # (map_id, x, y, z)
    coord_system: str = "unknown"  # map_pct | world_xyz | unknown
    camera_yaw_deg: float | None = None
    body_yaw_deg: float | None = None
    cursor_kind: str = "default"  # default|attack|talk|loot|interact|gear|vendor|taxi|disabled
    frame_motion: float = 0.0
    screen_w: int = 800
    screen_h: int = 450


@dataclass
class WorldSnapshot:
    """Complete single-tick observation across all 6 manual categories."""

    now: float
    self_state: SelfState = field(default_factory=SelfState)
    target: TargetState = field(default_factory=TargetState)
    surroundings: SurroundingsState = field(default_factory=SurroundingsState)
    capabilities: CapabilitiesState = field(default_factory=CapabilitiesState)
    quest_bag: QuestBagState = field(default_factory=QuestBagState)
    ui: UIState = field(default_factory=UIState)
    client_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionBaseline:
    """Baseline frame captured before executing a purposeful action (Section 1)."""

    action_label: str
    issued_at: float
    expected_change: str
    hp_pct: float | None
    resource_pct: float | None
    target_name: str | None
    target_hp_pct: float | None
    map_pct: tuple[float, float] | None
    screen_mode: str
    bag_free_slots: int | None
    quest_progress_sig: tuple[Any, ...]


class StateTracker:
    """Tracks temporal derivatives, validates purposeful action baselines, and
    rebuilds state cleanly after zone change, bar switch, death, relogin, or target swap.
    """

    def __init__(self) -> None:
        self._hp_hist: deque[tuple[float, float]] = deque(maxlen=16)
        self._tgt_hp_hist: deque[tuple[float, float]] = deque(maxlen=16)
        self._last_zone: str | None = None
        self._last_bar_page: int | None = None
        self._last_stance: str | None = None
        self._last_posture: str | None = None
        self._last_screen_mode: str | None = None
        self._last_target_name: str | None = None
        self.reset_events: list[dict[str, Any]] = []
        self.needs_rebuild: set[str] = set()
        self.last_baseline: ActionBaseline | None = None

    def update(self, snap: WorldSnapshot) -> list[str]:
        """Update derivatives and detect invalidation triggers; return trigger names."""
        triggers: list[str] = []
        now = float(snap.now)

        # 1. Zone transition -> rebuild spatial & local target context
        if snap.ui.zone_name and self._last_zone and snap.ui.zone_name != self._last_zone:
            triggers.append("zone_change")
            self.needs_rebuild.update({"position", "surroundings", "landmarks"})
        if snap.ui.zone_name:
            self._last_zone = snap.ui.zone_name

        # 2. Action-bar page or stance/form switch -> re-verify available skills
        if (
            self._last_bar_page is not None
            and snap.capabilities.action_bar_page != self._last_bar_page
        ) or (
            self._last_stance is not None
            and snap.self_state.stance_or_form != self._last_stance
        ):
            triggers.append("bar_or_stance_change")
            snap.capabilities.bar_verified = False
            self.needs_rebuild.add("action_bar")
        self._last_bar_page = snap.capabilities.action_bar_page
        self._last_stance = snap.self_state.stance_or_form

        # 3. Death / ghost transition -> clear combat & rebuild after resurrection
        if snap.self_state.posture in ("dead", "ghost") and self._last_posture not in ("dead", "ghost"):
            triggers.append("death")
            self._hp_hist.clear()
            self._tgt_hp_hist.clear()
            self.needs_rebuild.update({"self_state", "buffs", "bag", "position"})
        self._last_posture = snap.self_state.posture

        # 4. Loading / disconnect / relogin -> rebuild all dynamic state
        if self._last_screen_mode in ("loading", "disconnected") and snap.ui.screen_mode == "world":
            triggers.append("relogin_or_load")
            self._hp_hist.clear()
            self._tgt_hp_hist.clear()
            self.needs_rebuild.update({"position", "quests", "bag", "self_state", "action_bar"})
        self._last_screen_mode = snap.ui.screen_mode

        # 5. Target switch -> clear previous target HP & distance history (Section 4.2)
        if snap.target.name != self._last_target_name:
            self._tgt_hp_hist.clear()
            if self._last_target_name is not None:
                triggers.append("target_change")
            self._last_target_name = snap.target.name

        for trig in triggers:
            self.reset_events.append({"t": round(now, 3), "trigger": trig, "zone": snap.ui.zone_name})

        # 6. Compute HP change velocity (%/s) for self and current target
        if snap.self_state.hp_pct is not None:
            self._hp_hist.append((now, float(snap.self_state.hp_pct)))
            snap.self_state.hp_rate_per_s = self._slope(self._hp_hist)
        if snap.target.hp_pct is not None:
            self._tgt_hp_hist.append((now, float(snap.target.hp_pct)))
            snap.target.hp_rate_per_s = self._slope(self._tgt_hp_hist)
        return triggers

    @staticmethod
    def _slope(hist: deque[tuple[float, float]]) -> float:
        if len(hist) < 2:
            return 0.0
        t0, v0 = hist[0]
        t1, v1 = hist[-1]
        dt = t1 - t0
        if dt <= 1e-3:
            return 0.0
        return round((v1 - v0) / dt, 3)

    def capture_baseline(self, snap: WorldSnapshot, action_label: str, expected_change: str) -> ActionBaseline:
        prog_sig = tuple(
            (q.identity_key(), q.status, tuple((o.current, o.completed) for o in q.objectives))
            for q in snap.quest_bag.quests
        )
        base = ActionBaseline(
            action_label=action_label,
            issued_at=float(snap.now),
            expected_change=expected_change,
            hp_pct=snap.self_state.hp_pct,
            resource_pct=snap.self_state.resource_pct,
            target_name=snap.target.name,
            target_hp_pct=snap.target.hp_pct,
            map_pct=snap.ui.map_pct,
            screen_mode=snap.ui.screen_mode,
            bag_free_slots=snap.quest_bag.bag_free_slots,
            quest_progress_sig=prog_sig,
        )
        self.last_baseline = base
        return base

    def verify_baseline(self, snap: WorldSnapshot) -> tuple[bool, str]:
        """Compare current frame against the pre-action baseline to check expected feedback."""
        b = self.last_baseline
        if b is None:
            return True, "no_baseline"
        exp = b.expected_change
        if exp == "move":
            if b.map_pct is not None and snap.ui.map_pct is not None:
                dx = snap.ui.map_pct[0] - b.map_pct[0]
                dy = snap.ui.map_pct[1] - b.map_pct[1]
                if (dx * dx + dy * dy) ** 0.5 >= 0.08:
                    return True, "map_coords_moved"
            if snap.ui.frame_motion >= 2.0:
                return True, "visual_motion_confirmed"
            return False, "no_movement_detected"
        if exp == "damage_target":
            if b.target_hp_pct is not None and snap.target.hp_pct is not None and snap.target.hp_pct < b.target_hp_pct - 0.5:
                return True, "target_hp_dropped"
            if snap.target.alive is False:
                return True, "target_died"
            return False, "target_hp_unchanged"
        if exp == "recover_hp":
            if b.hp_pct is not None and snap.self_state.hp_pct is not None and snap.self_state.hp_pct > b.hp_pct + 0.5:
                return True, "hp_rising"
            return False, "hp_not_rising"
        if exp == "recover_resource":
            if b.resource_pct is not None and snap.self_state.resource_pct is not None and snap.self_state.resource_pct > b.resource_pct + 0.5:
                return True, "resource_rising"
            return False, "resource_not_rising"
        if exp == "window_change":
            if snap.ui.screen_mode != b.screen_mode:
                return True, f"screen_changed:{b.screen_mode}->{snap.ui.screen_mode}"
            return False, "window_unchanged"
        if exp == "quest_or_bag_change":
            prog_sig = tuple(
                (q.identity_key(), q.status, tuple((o.current, o.completed) for o in q.objectives))
                for q in snap.quest_bag.quests
            )
            if prog_sig != b.quest_progress_sig or snap.quest_bag.bag_free_slots != b.bag_free_slots:
                return True, "quest_or_bag_updated"
            return False, "no_quest_or_bag_delta"
        return True, "unchecked"


def evaluate_wow_belief_health(
    snap: WorldSnapshot,
    monitor: EvidenceConflictMonitor,
    *,
    moving_commanded: bool = False,
    stalled_s: float = 0.0,
    action_mismatch_streak: int = 0,
) -> BeliefHealth:
    """Assess the 4 independent belief channels (position, heading, passability, ui_state)
    and surface explicit evidence conflicts via Layer 1 `EvidenceConflictMonitor`.
    """
    pos_ok = snap.ui.zone_name is not None or snap.ui.map_pct is not None
    hdg_ok = snap.ui.error_code != "not_facing" and action_mismatch_streak < 3
    pass_ok = snap.ui.error_code not in ("no_los", "out_of_range", "evade") and stalled_s < 0.8
    ui_ok = snap.ui.hud_visible and snap.ui.screen_mode == "world"

    conflicts: list[EvidenceConflict] = []
    if not snap.ui.hud_visible or snap.ui.screen_mode in ("loading", "disconnected", "chat_focus"):
        conflicts.append(EvidenceConflict(
            channels=("ui_state", "passability"),
            code=f"ui_state_{snap.ui.screen_mode}",
            severity=0.90,
            detail=f"hud_visible={snap.ui.hud_visible}, screen_mode={snap.ui.screen_mode}",
        ))
    if moving_commanded and stalled_s >= 0.8 and snap.ui.screen_mode == "world":
        conflicts.append(EvidenceConflict(
            channels=("position", "passability"),
            code="movement_stalled_against_obstacle",
            severity=0.82,
            detail=f"moving_commanded_for_stalled={stalled_s:.2f}s (frame_motion={snap.ui.frame_motion:.2f})",
        ))
    if snap.self_state.in_combat and snap.target.evading:
        conflicts.append(EvidenceConflict(
            channels=("passability", "action"),
            code="target_evading_reset",
            severity=0.86,
            detail="target_evading_and_resetting_hp",
        ))
    if snap.ui.error_code in ("no_los", "not_facing", "out_of_range"):
        conflicts.append(EvidenceConflict(
            channels=("heading", "passability"),
            code=f"combat_feedback_{snap.ui.error_code}",
            severity=0.74,
            detail=f"ui_error={snap.ui.error_code}:{snap.ui.error_message[:40]}",
        ))
    if snap.self_state.posture == "sitting" and snap.self_state.eating and snap.self_state.hp_rate_per_s <= 0.0:
        conflicts.append(EvidenceConflict(
            channels=("self_state", "action"),
            code="sitting_without_hp_recovery",
            severity=0.62,
            detail="posture=sitting_eating_flag_but_hp_not_rising",
        ))
    if action_mismatch_streak >= 3:
        conflicts.append(EvidenceConflict(
            channels=("heading", "action"),
            code="action_outcome_mismatch",
            severity=0.76,
            detail=f"consecutive_action_mismatches={action_mismatch_streak}",
        ))

    return monitor.observe(
        now=snap.now,
        channels_ok={
            "position": pos_ok,
            "heading": hdg_ok,
            "passability": pass_ok,
            "ui_state": ui_ok,
        },
        conflicts=conflicts,
    )
