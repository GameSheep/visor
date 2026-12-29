"""Unified WoW Classic 1.12 visual field agent orchestrating Sections 1-8.

Shared identically by PC local window mode (`ForegroundGame`), J1900 + RP2040 capture mode
(`screen_runner.py`), and offline deterministic acceptance tests (`acceptance.py`).

Structured into single-responsibility phase handlers with bounded retries, candidate
blacklisting, and a global `SelfRecoveryWatchdog` so transient misses or unexpected UI
states never cause permanent deadlocks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from visor.protocol import Command

from ..control import ActionOutcomeTracker, BeliefHealth, EvidenceConflictMonitor
from ..dynamics import ActuatorDynamicsModel
from ..effects import ObjectEffectLearner
from .classes import (
    ClassTrainerInfo,
    TrainingRecommendation,
    find_nearest_class_trainer,
    plan_spell_training,
)
from .combat import CombatTactician, TacticComparator, default_class_spellbook
from .flights import ClassicFlightRouter, RoutePlan
from .navigation import LandmarkNavigator, MovementController, TransitPlanner
from .operations import ActionResult, FieldOperations
from .perception import PatrolRiskTracker
from .professions import (
    PROFESSION_SPECS,
    ProfessionExecutor,
    ProfessionProgress,
    next_tier_upgrade_needed,
)
from .quests import QuestManager, match_target_to_objective
from .recovery import (
    DeathAndCorpseRunManager,
    MissingTargetDiagnoser,
    SessionRecoveryManager,
    StuckActionDiagnoser,
)
from .state import (
    QuestEntry,
    QuestObjective,
    StateTracker,
    WorldSnapshot,
    evaluate_wow_belief_health,
)
from .upkeep import CorpseEntry, LootManager, RecoveryManager, SupplyAndBagManager
from .watchdog import CandidateBlacklist, SelfRecoveryWatchdog, WatchdogAction

_INDEPENDENT_SCREEN_CUES: dict[str, str] = {
    "world_map": "world_map",
    "flight_map": "flight_map",
    "release_spirit": "release_spirit",
    "resurrect_popup": "resurrect_now",
    "spirit_healer": "spirit_healer",
}
_KNOWN_NON_BLOCKING_WINDOWS = frozenset(
    {"loot", "quest_dialog", "vendor", "trainer", "flight_map", "world_map", "chat"}
)
_OUT_OF_COMBAT_ERROR_CODES = frozenset(
    {"out_of_range", "too_close", "not_facing", "no_los", "on_cooldown", "no_resource"}
)
_RELOGIN_RETRY_S = 5.0
_RELOGIN_MAX_ATTEMPTS = 3
_QUEST_LOG_RETRY_S = 5.0
_MAX_CORPSE_VERIFY_ATTEMPTS = 4


@dataclass
class AgentDecision:
    label: str
    command: Command | None
    phase: str  # recovery|death|ui|combat|pull|loot|rest|quest|travel|stuck|idle
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class _CombatFeedbackState:
    """Per-session combat feedback, immune school memory, combo target, and drop counters."""

    was_in_combat: bool = False
    last_cast_spell_name: str = ""
    last_cast_school: str = ""
    last_cast_key: str = ""
    last_cast_target: str | None = None
    last_cast_target_hp: float | None = None
    last_cast_at: float = 0.0
    bar_lit_confirmed: bool = False
    target_immune_schools: dict[str, set[str]] = field(default_factory=dict)
    combo_target: str | None = None
    last_combo_points: int = 0
    drop_stats: dict[tuple[str, str], list[int]] = field(default_factory=dict)
    engaged_source: str | None = None
    loot_objectives: set[tuple[str, str]] = field(default_factory=set)
    corpse_open_sent: bool = False
    loot_click_sent: bool = False

    def clear_cast(self) -> None:
        self.last_cast_spell_name = ""
        self.last_cast_school = ""
        self.last_cast_key = ""
        self.last_cast_target = None
        self.last_cast_target_hp = None


class WoWFieldAgent:
    """Complete Classic 1.12 field agent covering Sections 1 through 8 with anti-deadlock self-recovery."""

    def __init__(
        self,
        *,
        field_config: dict[str, Any] | None = None,
        dynamics: ActuatorDynamicsModel | None = None,
        effect_learner: ObjectEffectLearner | None = None,
        watchdog: SelfRecoveryWatchdog | None = None,
    ) -> None:
        self.state_tracker = StateTracker()
        self.conflict_monitor = EvidenceConflictMonitor()
        self.outcome_tracker = ActionOutcomeTracker()
        self.patrol_tracker = PatrolRiskTracker()
        self.navigator = LandmarkNavigator()
        cfg = field_config or {}
        self.navigation_goal: str | None = cfg.get("navigation_goal")
        self.quest_requires = cfg.get("quest_prerequisites", {})
        self.reward_profiles = cfg.get("quest_rewards", {})
        self.loot_filter = cfg.get("loot_filter", False)
        self.faction: str = str(cfg.get("faction") or "alliance").casefold()
        self.flight_router = ClassicFlightRouter()
        if cfg.get("use_classic_flights"):
            self.flight_router.seed_navigator(
                self.navigator,
                faction=self.faction,
                discovered_nodes=set(cfg.get("discovered_flights", ())),
            )
        learned_profs = {
            pid: ProfessionProgress(
                prof_id=pid,
                skill=int(meta.get("skill", 1)) if isinstance(meta, dict) else int(meta),
                cap=int(meta.get("cap", 75)) if isinstance(meta, dict) else 75,
                enabled=bool(meta.get("enabled", True)) if isinstance(meta, dict) else True,
            )
            for pid, meta in (cfg.get("professions") or {}).items()
        }
        self.professions = ProfessionExecutor(learned_profs)
        self.ops = FieldOperations(self.navigator, cfg)
        self.movement = MovementController(dynamics=dynamics)
        self.transit = TransitPlanner()
        self.quests = QuestManager()
        self.combat = CombatTactician(effect_learner=effect_learner)
        self.comparator = TacticComparator()
        self.loot = LootManager()
        self.recovery_rest = RecoveryManager()
        self.upkeep = SupplyAndBagManager()
        self.stuck = StuckActionDiagnoser()
        self.death = DeathAndCorpseRunManager()
        self.session = SessionRecoveryManager()
        self.missing_target = MissingTargetDiagnoser()
        self.watchdog = watchdog if watchdog is not None else SelfRecoveryWatchdog()
        self.candidate_blacklist = CandidateBlacklist()

        self._recovery_reads: set[str] = set()
        self._recovery_opened: set[str] = set()
        self._recovery_opened_at: dict[str, float] = {}
        self._recovery_attempts: dict[str, int] = {}

        self._last_level: int | None = None
        self._stalled_since: float | None = None
        self._walking_to: str | None = None
        self._walk_pulse = False
        self._failed_pulses = 0
        self._turnin_log_requested_at = -float("inf")
        self._observed_quest_titles: set[str] = set()
        self._reward_selected_for: str | None = None
        self._last_quest_log_request: bool = False
        self._quest_log_requested_at: float = 0.0
        self._tab_verify_until = -float("inf")
        self._tab_scan_count: int = 0
        self._scan_turn_sent: bool = False
        self._unconfirmed_turns: int = 0

        self._corpse_verify_key: tuple[str, int, int] | None = None
        self._corpse_verify_count: int = 0
        self._skipped_corpses: dict[str, float] = {}
        self._last_clicked_candidate: tuple[int, int] | None = None
        self._last_clicked_at = -float("inf")
        self._candidate_since = -float("inf")
        self._modal_exhausted: list[float] = []
        self._candidate_fails: int = 0
        self._candidates_untrusted_until: float = -float("inf")
        self._giver_hover: tuple[tuple[int,int],float] | None=None
        self._fb = _CombatFeedbackState()
        self.trace: list[dict[str, Any]] = []

    def plan_class_training(
        self,
        snap: WorldSnapshot,
        *,
        learned_spells: set[str] | None = None,
        reserve_mount_gold: bool = True,
    ) -> tuple[ClassTrainerInfo | None, TrainingRecommendation]:
        """Identify the right faction class trainer and prioritized spell upgrade list."""
        cls = snap.self_state.class_name
        lvl = snap.self_state.level or 1
        known = set(learned_spells or ()) | set(snap.capabilities.spells.keys())
        trainer = find_nearest_class_trainer(
            cls, self.faction, current_zone=snap.ui.zone_name
        )
        rec = plan_spell_training(
            cls,
            lvl,
            learned_spells=known,
            gold_copper=snap.quest_bag.gold_copper,
            reserve_mount_gold=reserve_mount_gold,
            faction=self.faction,
        )
        return trainer, rec

    def plan_simplest_flight(
        self,
        origin: str,
        destination: str,
        snap: WorldSnapshot,
        *,
        discovered_nodes: set[str] | None = None,
    ) -> RoutePlan:
        """Compute the simplest Classic 1.12 flight/vessel route for the character's faction."""
        disc = (
            discovered_nodes
            if discovered_nodes is not None
            else (self.navigator.discovered_flight_nodes or None)
        )
        return self.flight_router.plan_simplest_route(
            origin,
            destination,
            faction=self.faction,
            discovered_nodes=disc,
            gold_copper=snap.quest_bag.gold_copper,
            prefer_simplest=True,
        )

    def action_sent(self, decision: AgentDecision, now: float | None = None) -> None:
        t = float(now) if now is not None else self._fb.last_cast_at
        if decision.reason.startswith("field/walk:") and decision.command is not None:
            dest = decision.reason.removeprefix("field/walk:")
            if dest != self._walking_to:
                self._failed_pulses = 0
            self._walking_to = dest
            self._walk_pulse = decision.command.op == "key_tap"
            self.movement.moving_forward = True
        elif self._walking_to and decision.command is not None:
            self._walking_to = None
            self.movement.moving_forward = False
            self._stalled_since = None
        if decision.reason=="verify_quest_giver":
            self._giver_hover=(decision.evidence["marker"],t)
        if (
            decision.reason == "corpse_queue"
            and self._fb.loot_objectives
            and decision.evidence.get("corpse_name") == self._fb.engaged_source
        ):
            self._fb.corpse_open_sent = True
        if decision.reason == "loot_window" and self._fb.corpse_open_sent:
            self._fb.loot_click_sent = True
        if decision.reason in ("relogin_verify_quests", "relogin_verify_bags"):
            self._recovery_opened.add(decision.reason)
            self._recovery_opened_at[decision.reason] = t
            self._recovery_attempts[decision.reason] = (
                self._recovery_attempts.get(decision.reason, 0) + 1
            )
        if decision.reason.startswith("field/") and now is not None:
            self.ops.sent(decision.reason[6:], now)
        elif (
            decision.reason in self._MODAL_OPS
            and decision.command is not None
            and now is not None
        ):
            # 弹窗按钮同样纳入重复计数，否则误判成弹窗时会无限点同一点。
            self.ops.sent(decision.reason, now)
        if decision.reason == "tab_scan":
            self._tab_verify_until = t + 0.8
        if decision.reason == "camera_scan":
            self._scan_turn_sent = True
        if decision.reason == "finish" and decision.evidence.get("quest_title"):
            self.session.mark_turnin_clicked(decision.evidence["quest_title"])
            self._turnin_log_requested_at = -float("inf")
        if decision.reason == "verify_turnin_log":
            self._turnin_log_requested_at = t
        if decision.reason == "open_quest_log":
            self._last_quest_log_request = True
            self._quest_log_requested_at = t
        if decision.reason == "reward_choice":
            self._reward_selected_for = decision.evidence["quest_title"]
        if (
            decision.reason == "select_candidate"
            and decision.command is not None
            and decision.command.x is not None
            and decision.command.y is not None
        ):
            xy = (decision.command.x, decision.command.y)
            if xy != self._last_clicked_candidate:
                # 只在换了候选点时重新计时；同一处连点不刷新，0.8s 无目标框即判否
                self._candidate_since = t
            self._last_clicked_candidate = xy
            self._last_clicked_at = t
        if decision.phase in ("combat", "pull") and decision.evidence.get("spell"):
            self._fb.last_cast_spell_name = str(decision.evidence["spell"])
            self._fb.last_cast_school = str(decision.evidence.get("spell_school") or "")
            self._fb.last_cast_key = str(decision.evidence.get("spell_key") or "")
            self._fb.last_cast_target = decision.evidence.get("target_name")
            self._fb.last_cast_target_hp = decision.evidence.get("target_hp")
            self._fb.last_cast_at = t
            self._fb.bar_lit_confirmed = False

    def step(
        self,
        snap: WorldSnapshot,
        *,
        hits: dict[str, tuple[int, int]] | None = None,
        researched_sources: set[str] | None = None,
        opener_strategy: str = "default",
        frame_bgr: Any = None,
        prev_bgr: Any = None,
    ) -> AgentDecision:
        ui_hits = hits or {}
        now = float(snap.now)
        # 点了候选单位但目标框始终没出现（装饰物/动态噪点）：短时拉黑该位置，避免原地无限点击
        if snap.target.name:
            self._candidate_fails = 0
        if (
            self._last_clicked_candidate is not None
            and now - self._candidate_since >= 0.8
            and not snap.target.name
        ):
            self.candidate_blacklist.reject(self._last_clicked_candidate, now)
            self._last_clicked_candidate = None
            # 连点几个候选都没换来目标框：这一片“敌人”多半是家具/装饰误检，先别再点，
            # 退回任务方位导航继续赶路。
            self._candidate_fails += 1
            if self._candidate_fails >= 3:
                self._candidate_fails = 0
                self._candidates_untrusted_until = float(now) + 20.0
        triggers = self.state_tracker.update(snap)
        if snap.ui.screen_mode in ("loading", "disconnected"):
            self._observed_quest_titles.clear()
        elif snap.ui.screen_mode == "world" and (
            snap.client_meta.get("complete_log") or
            snap.client_meta.get("fresh_objectives", snap.quest_bag.quest_log_opened)
        ):
            self._observed_quest_titles = {q.title for q in snap.quest_bag.quests}
        if snap.ui.screen_mode != "world":
            self._walking_to = None
            self.movement.moving_forward = False
            self.movement.reset_stuck()
            self._stalled_since = None
            self._scan_turn_sent = False
            self._unconfirmed_turns = 0
        elif self._walking_to and "at:" + self._walking_to in ui_hits:
            self._walking_to = None
            self.movement.moving_forward = False
            self._stalled_since = None
            self.movement.reset_stuck()

        # 0. Strict screen safety gate (P1: never emit keys on unknown/black screen)
        gate = self._check_screen_gate(snap, ui_hits)
        if gate is not None:
            self.watchdog.observe(snap, current_landmark=self.ops.current)
            return self._emit(snap, gate)

        self._pre_step_sync(snap, ui_hits, triggers, now, researched_sources)

        # 0b. Relogin / reload verification with timeout self-recovery
        relogin_dec = self._handle_session_recovery(snap, ui_hits, triggers, now)
        if relogin_dec is not None:
            return self._finalize(snap, ui_hits, relogin_dec, now, legitimate_wait=True)

        if (self._walking_to and snap.self_state.in_combat is False
                and self._walking_to in self.ops.dangerous_hops(snap, ui_hits)):
            # Releasing physical keys alone does not cancel client click-to-move.
            return self._emit(snap, AgentDecision(
                "路径点附近出现危险，短按后退中止前进", Command(op="key_tap", key="S", hold_ms=80),
                "travel", "cancel_unsafe_walk",
            ))

        stalled_s = self._update_stall_timer(snap, now)
        health = evaluate_wow_belief_health(
            snap,
            self.conflict_monitor,
            moving_commanded=self.movement.moving_forward,
            stalled_s=stalled_s,
            action_mismatch_streak=self.outcome_tracker.mismatch_streak,
        )

        # 1. Loading / Disconnected / Active Transit / World Map
        if snap.ui.screen_mode in ("loading", "disconnected"):
            self.watchdog.observe(snap, current_landmark=self.ops.current)
            return self._emit(
                snap,
                AgentDecision(
                    "等待载入或重连恢复", None, "recovery", snap.ui.screen_mode, health.to_dict()
                ),
            )
        if snap.ui.screen_mode == "flight_map" or (
            self.ops.departed and snap.self_state.in_combat is not True
        ):
            dec = self._operation(
                "travel", self.ops.travel(self.ops.travel_goal, snap, ui_hits), now
            )
            return self._finalize(snap, ui_hits, dec, now, legitimate_wait=bool(self.ops.departed))

        if snap.ui.screen_mode == "world_map":
            return self._finalize(
                snap,
                ui_hits,
                AgentDecision(
                    "当前打开了全屏大地图，按 M 关闭地图返回世界视野",
                    Command(op="key_tap", key="M"),
                    "ui",
                    "close_world_map",
                    health.to_dict(),
                ),
                now,
            )

        # 2. Death / Ghost / Spirit Healer / Post-resurrection audit
        death_dec = self._handle_death_and_resurrect(snap, ui_hits, triggers, health, now)
        if death_dec is not None:
            return self._finalize(snap, ui_hits, death_dec, now)

        # 3. Blocking UI, chat focus, out-of-combat errors, and open quest log cleanup
        ui_dec = self._handle_blocking_ui_and_errors(snap, ui_hits, health, now)
        if ui_dec is not None:
            return self._finalize(snap, ui_hits, ui_dec, now)

        # 4 & 5. Swimming breath safety and wall-stuck recovery
        move_dec = self._handle_movement_safety(snap, ui_hits, stalled_s, health, now)
        if move_dec is not None:
            return self._finalize(snap, ui_hits, move_dec, now)

        quest = self.quests.schedule_next_quest(snap)
        obj = (
            next((o for o in quest.objectives if o.is_done() is not True), None)
            if quest is not None
            else None
        )

        # 6. Active combat (including weakened quest-item guard & road-encounter retreat)
        combat_dec = self._handle_combat(
            snap,
            ui_hits,
            quest,
            obj,
            researched_sources,
            opener_strategy,
            health,
            now,
        )
        if combat_dec is not None:
            return self._finalize(snap, ui_hits, combat_dec, now)

        if self.navigation_goal and snap.ui.screen_mode == "world" and not snap.self_state.cast_bar:
            result = self.ops.travel(self.navigation_goal, snap, ui_hits)
            if "at:" + self.navigation_goal in ui_hits:
                return self._emit(snap, AgentDecision(result[0], None, "travel", "navigation_arrived"))
            decision = self._operation("travel", result, now)
            return self._finalize(snap, ui_hits, decision, now, legitimate_wait=result[1] is None)

        # 6b. Out-of-combat active cast bar -> never interrupt
        if (
            snap.self_state.cast_bar is not None
            and (snap.self_state.cast_bar.remaining_s or 0.0) > 0.05
        ):
            self.watchdog.observe(snap, current_landmark=self.ops.current, legitimate_wait=True)
            return self._emit(
                snap,
                AgentDecision(
                    f"脱战读条/采集中({snap.self_state.cast_bar.spell_name or 'Opening'})，保持静止等待完成",
                    None,
                    "quest",
                    "wait_cast_complete",
                    health.to_dict(),
                ),
            )

        # 7. UI Dialogs: Loot window & Quest dialog
        dialog_dec = self._handle_dialogs(snap, ui_hits, health, now)
        if dialog_dec is not None:
            return self._finalize(snap, ui_hits, dialog_dec, now)

        # 8. Post-combat corpse looting & skinning (bounded so empty corpses never loop)
        loot_dec = self._handle_corpse_loot_and_skin(
            snap, ui_hits, quest, obj, researched_sources, now
        )
        if loot_dec is not None:
            return self._finalize(snap, ui_hits, loot_dec, now)

        # 9 & 10. Recovery rest, weapon upgrade, pet care, and town supply trips
        upkeep_dec = self._handle_upkeep_and_town(
            snap,
            ui_hits,
            health,
            now,
            opener_strategy=opener_strategy,
            frame_bgr=frame_bgr,
            prev_bgr=prev_bgr,
        )
        if upkeep_dec is not None:
            resting_ok = (
                upkeep_dec.phase == "rest"
                and self.recovery_rest.rest_started_at is not None
                and snap.self_state.hp_rate_per_s > 0.1
            )
            return self._finalize(snap, ui_hits, upkeep_dec, now, legitimate_wait=resting_ok)

        # 11. Quest-driven execution
        self.stuck.record_reliable(snap)
        quest_dec = self._handle_quest_execution(
            snap, ui_hits, quest, obj, researched_sources, opener_strategy, health, now
        )
        return self._finalize(snap, ui_hits, quest_dec, now)

    # ------------------------------------------------------------------ Phase helpers

    def _check_screen_gate(
        self, snap: WorldSnapshot, ui_hits: dict[str, tuple[int, int]]
    ) -> AgentDecision | None:
        mode = snap.ui.screen_mode
        if mode == "stabilizing_world":
            return AgentDecision("等待下一帧确认载入结束", None, "recovery", "stabilizing_world")
        if mode == "uncalibrated_hud":
            return AgentDecision("已定位角色血条和小地图，请校准当前角色界面", None, "recovery", "uncalibrated_hud")
        if mode in ("npc_dialog","character_panel","service_panel"):
            return AgentDecision("等待确认窗口操作",None,"ui","unverified_panel")
        if mode == "unknown" or (
            not snap.ui.hud_visible
            and mode not in ("loading", "disconnected")
            and _INDEPENDENT_SCREEN_CUES.get(mode) not in ui_hits
        ):
            return AgentDecision("等待可确认的游戏界面", None, "recovery", "unknown_screen")
        return None

    def _pre_step_sync(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        triggers: list[str],
        now: float,
        researched_sources: set[str] | None = None,
    ) -> None:
        mode = snap.ui.screen_mode
        self.ops.observe(ui_hits)
        self._sync_combat_and_quest_evidence(snap, triggers, now, researched_sources, ui_hits)

        if snap.quest_bag.quest_log_opened or mode in ("loading", "disconnected"):
            self._last_quest_log_request = False
        elif (
            self._last_quest_log_request
            and (now - self._quest_log_requested_at) >= _QUEST_LOG_RETRY_S
        ):
            # Previous 'L' keypress had no effect; unlock so we can retry cleanly
            self._last_quest_log_request = False

        if mode != "quest_dialog":
            self._reward_selected_for = None

        if self._scan_turn_sent and mode == "world":
            self._scan_turn_sent = False
            dx = float(snap.client_meta.get("camera_shift_x", 0.0))
            moved = snap.ui.frame_motion >= 0.8 and abs(dx) >= 2.0
            self._unconfirmed_turns = 0 if moved else self._unconfirmed_turns + 1

        if snap.self_state.level is not None:
            if (
                self._last_level is not None
                and snap.self_state.level > self._last_level
            ):
                self.upkeep.handle_level_up(
                    self._last_level, snap.self_state.level, snap
                )
            self._last_level = snap.self_state.level

        # Prune expired skipped corpses
        self._skipped_corpses = {
            k: exp for k, exp in self._skipped_corpses.items() if exp > now
        }

    def _sync_combat_and_quest_evidence(
        self,
        snap: WorldSnapshot,
        triggers: list[str],
        now: float,
        researched_sources: set[str] | None = None,
        hits: dict | None = None,
    ) -> None:
        """Keep combat feedback, immune schools, combo target, and drop counters coherent across OCR frames."""
        fb = self._fb
        if "target_change" in triggers:
            fb.last_cast_target_hp = None
            self.combat.consecutive_no_hp_hits = 0

        if fb.was_in_combat and snap.self_state.in_combat is False:
            self.combat.on_combat_end()
            fb.clear_cast()
        fb.was_in_combat = snap.self_state.in_combat is True

        if snap.target.name:
            if snap.ui.error_code == "immune" and fb.last_cast_school:
                fb.target_immune_schools.setdefault(snap.target.name, set()).add(
                    fb.last_cast_school
                )
            if snap.target.name in fb.target_immune_schools:
                snap.target.immune_schools.update(fb.target_immune_schools[snap.target.name])

        if snap.self_state.combo_points is not None:
            if snap.self_state.combo_points > fb.last_combo_points and snap.target.name:
                fb.combo_target = snap.target.name
            elif snap.self_state.combo_points == 0:
                fb.combo_target = None
            fb.last_combo_points = snap.self_state.combo_points
            if snap.self_state.combo_target is None and fb.combo_target is not None:
                snap.self_state.combo_target = fb.combo_target

        if fb.last_cast_spell_name:
            sp = next(
                (s for s in snap.capabilities.spells.values() if s.name == fb.last_cast_spell_name),
                None,
            )
            slots = snap.client_meta.get("slots", [])
            if fb.last_cast_key and len(fb.last_cast_key) == 1:
                slot_num = "1234567890-=".find(fb.last_cast_key) + 1
                if (
                    sp is not None
                    and not fb.bar_lit_confirmed
                    and any(s["slot"] == slot_num and s.get("cd") for s in slots)
                ):
                    self.combat.record_spell_moment(sp, "bar_lit", now)
                    fb.bar_lit_confirmed = True
            if (
                fb.last_cast_target
                and snap.target.name == fb.last_cast_target
                and fb.last_cast_target_hp is not None
                and snap.target.hp_pct is not None
            ):
                if snap.target.hp_pct < fb.last_cast_target_hp - 0.5:
                    if sp is not None:
                        self.combat.record_spell_moment(sp, "hit_confirmed", now)
                    else:
                        self.combat.consecutive_no_hp_hits = 0
                    self.outcome_tracker.record_outcome(
                        now=now,
                        kind="damage_target",
                        expected=-1.0,
                        actual=snap.target.hp_pct - fb.last_cast_target_hp,
                        tolerance=0.5,
                        matched=True,
                        issued_at=fb.last_cast_at,
                    )
                    fb.last_cast_target_hp = None
                elif snap.self_state.in_combat is True and now - fb.last_cast_at >= 1.2:
                    self.combat.consecutive_no_hp_hits += 1
                    self.outcome_tracker.record_outcome(
                        now=now,
                        kind="damage_target",
                        expected=-1.0,
                        actual=0.0,
                        tolerance=0.5,
                        matched=False,
                        issued_at=fb.last_cast_at,
                    )
                    fb.last_cast_target_hp = None

        target = snap.target
        if (
            snap.ui.screen_mode in ("loading", "disconnected")
            or target.alive is True
            or target.tapped_by_other is True
            or snap.ui.error_code
            in ("bag_full", "unique_limit", "not_your_loot", "out_of_range")
            or (target.name and target.name != fb.engaged_source)
        ):
            fb.loot_objectives.clear()
            fb.loot_click_sent = fb.corpse_open_sent = False
            fb.engaged_source = (
                target.name
                if target.alive
                and snap.self_state.in_combat
                and target.tapped_by_other is not True
                else None
            )
        selected = self.quests.schedule_next_quest(snap)
        active = (
            next((o for o in selected.objectives if o.is_done() is not True), None)
            if selected
            else None
        )
        loot_checked = (
            fb.corpse_open_sent
            and snap.ui.screen_mode == "world"
            and (fb.loot_click_sent or "loot_empty" in (hits or {}))
            and not snap.ui.error_code
            and snap.client_meta.get("fresh_objectives", True)
        )
        for q in snap.quest_bag.quests:
            for obj in q.objectives:
                if obj.kind != "collect_drop":
                    continue
                key = (q.title, obj.item_name or obj.text)
                stats = fb.drop_stats.setdefault(
                    key, [obj.kills_observed, obj.drops_observed, obj.current or 0]
                )
                if obj.current is not None and obj.current > stats[2]:
                    stats[1] += obj.current - stats[2]
                    stats[2] = obj.current
                if (
                    target.alive
                    and fb.engaged_source
                    and target.tapped_by_other is not True
                ):
                    sources = set(obj.target_names)
                    if q is selected and obj is active:
                        sources.update(researched_sources or ())
                    if fb.engaged_source.casefold() in {s.casefold() for s in sources}:
                        fb.loot_objectives.add(key)
                if (
                    loot_checked
                    and key in fb.loot_objectives
                    and obj.current is not None
                ):
                    stats[0] += 1
                    fb.loot_objectives.discard(key)
                obj.kills_observed = max(obj.kills_observed, stats[0])
                obj.drops_observed = max(obj.drops_observed, stats[1])

    def _handle_session_recovery(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        triggers: list[str],
        now: float,
    ) -> AgentDecision | None:
        if "relogin_or_load" in triggers:
            self.session.pending_verification = True
            self._recovery_reads.clear()
            self._recovery_opened.clear()
            self._recovery_opened_at.clear()
            self._recovery_attempts.clear()

        mode = snap.ui.screen_mode
        if not (
            self.session.pending_verification
            and mode not in ("loading", "disconnected", "unknown")
            and snap.self_state.in_combat is not True
            and snap.self_state.posture not in ("dead", "ghost")
        ):
            return None
        swim = self.movement.handle_swimming_safety(snap.self_state.breath_pct)
        if swim:
            return AgentDecision(swim[0], swim[1], "travel", "low_breath")
        if snap.self_state.in_combat is None:
            return AgentDecision(
                "等待核对角色战斗状态", None, "recovery", "relogin_unverified"
            )

        if snap.client_meta.get("complete_log", snap.quest_bag.quest_log_opened):
            self.session.on_relogin_or_reload(snap, last_landmark=self.ops.current)
            self._recovery_reads.add("quests")
        if snap.quest_bag.bag_opened:
            self._recovery_reads.add("bags")

        for group, key in (("quests", "L"), ("bags", "B")):
            if group in self._recovery_reads:
                continue
            reason = "relogin_verify_" + group
            if (
                self._recovery_attempts.get(reason, 0) >= _RELOGIN_MAX_ATTEMPTS
                and now - self._recovery_opened_at[reason] >= _RELOGIN_RETRY_S
            ):
                continue
            opened_before = reason in self._recovery_opened
            timed_out = opened_before and (
                now - self._recovery_opened_at.get(reason, now) >= _RELOGIN_RETRY_S
            )
            if timed_out:
                self._recovery_opened.discard(reason)
                opened_before = False
            cmd = (
                None
                if opened_before or (group + "_open") in ui_hits
                else Command(op="key_tap", key=key)
            )
            label = "重新核对任务日志" if group == "quests" else "重新核对背包"
            return AgentDecision(label, cmd, "recovery", reason)

        missing = {"quests", "bags"} - self._recovery_reads
        if missing:
            return AgentDecision(
                "重登核验未完成，等待读取"
                + ("任务日志" if "quests" in missing else "背包"),
                None,
                "recovery",
                "relogin_unverified",
            )
        self.session.pending_verification = False
        for marker, key in (("bags_open", "B"), ("quests_open", "L")):
            if marker in ui_hits:
                self.session.pending_verification = True
                return self._operation(
                    "recovery", ("close:" + marker, Command(op="key_tap", key=key)), now
                )
        return None

    def _update_stall_timer(self, snap: WorldSnapshot, now: float) -> float:
        if self._walking_to and self._walk_pulse and self.movement.moving_forward:
            self.movement.moving_forward = False
            self._failed_pulses = self._failed_pulses + 1 if snap.ui.frame_motion < 0.8 else 0
            if self._failed_pulses >= 2:
                return 0.8
            return 0.0
        if self.movement.moving_forward and snap.ui.frame_motion >= 0.8:
            self.movement.reset_stuck()
            self._stalled_since = None
        if self.movement.moving_forward and snap.ui.frame_motion < 0.8:
            if self._stalled_since is None:
                self._stalled_since = now
        elif self.movement._stuck_phase == 0:
            self._stalled_since = None
        return (now - self._stalled_since) if self._stalled_since is not None else 0.0

    def _handle_death_and_resurrect(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        triggers: list[str],
        health: BeliefHealth,
        now: float,
    ) -> AgentDecision | None:
        mode = snap.ui.screen_mode
        if snap.self_state.posture in ("dead", "ghost") or mode in (
            "release_spirit",
            "resurrect_popup",
            "spirit_healer",
        ):
            if "death" in triggers:
                self.death.record_death(snap.ui.zone_name, snap.ui.map_pct)
                if self.death.should_switch_approach_or_defer(
                    snap.ui.zone_name, snap.ui.map_pct
                ):
                    cur_q = self.quests.schedule_next_quest(snap)
                    if cur_q is not None:
                        self.quests.retry_after[cur_q.title] = now + 300.0
                    blocked_dst = self.ops.next_hop or self.ops.travel_goal
                    if self.ops.current and blocked_dst and self.ops.current != blocked_dst:
                        self.navigator.blocked_edges.add((self.ops.current, blocked_dst))
            if snap.self_state.posture == "ghost" and mode == "world":
                return self._operation("death", self.ops.travel("corpse", snap, ui_hits), now)
            safe_res = snap.surroundings.retreat_path_clear is not False and not any(
                u.kind in ("enemy", "patrol", "floating_enemy")
                for u in snap.surroundings.nearby_units
            )
            lbl, cmd = self.death.step(
                snap,
                release_btn_xy=ui_hits.get("release_spirit"),
                resurrect_btn_xy=ui_hits.get("resurrect_now"),
                safe_res_side_available=safe_res,
            )
            return AgentDecision(lbl, cmd, "death", mode, health.to_dict())

        if (
            self.death.awaiting_post_res_audit
            and snap.self_state.posture == "standing"
            and mode == "world"
        ):
            lbl, cmd = self.death.step(snap)
            return AgentDecision(lbl, cmd, "death", "post_res_audit", health.to_dict())
        return None

    def _handle_blocking_ui_and_errors(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        health: BeliefHealth,
        now: float,
    ) -> AgentDecision | None:
        mode = snap.ui.screen_mode
        if mode == "chat_focus":
            diag = self.stuck.diagnose(snap, action_key="chat_focus")
            return self._diagnose_or_recover(snap, diag, action_key="chat_focus", now=now)

        unexpected_modals = snap.ui.open_windows - _KNOWN_NON_BLOCKING_WINDOWS
        if (
            mode == "world"
            and snap.self_state.in_combat is False
            and (unexpected_modals or snap.ui.error_code in _OUT_OF_COMBAT_ERROR_CODES)
        ):
            key = snap.ui.error_code or "modal"
            diag = self.stuck.diagnose(snap, action_key=key)
            return self._diagnose_or_recover(snap, diag, action_key=key, now=now)

        pending = self.session.pending_turnin_quest
        if pending and mode == "world" and snap.self_state.in_combat is False:
            if self.session.verify_turnin(snap):
                return AgentDecision("任务日志已确认交付", None, "quest", "turnin_verified",
                                     {"quest_title": pending})
            if self.session.awaiting_turnin_log:
                opened = any(k in ui_hits for k in ("quests_open", "full_log", "empty_log"))
                cmd = None
                if not opened and now - self._turnin_log_requested_at >= _QUEST_LOG_RETRY_S:
                    cmd = Command(op="key_tap", key="L")
                return AgentDecision("核对交付后的任务日志", cmd, "quest", "verify_turnin_log")
        if "quests_open" in ui_hits and mode == "world":
            if snap.client_meta.get("complete_log"):
                return self._operation(
                    "ui", ("关闭已核对的日志", Command(op="key_tap", key="L")), now
                )
            return self._operation("ui", ("等待完整日志读数", None), now)
        return None

    def _diagnose_or_recover(
        self, snap: WorldSnapshot, diag: Any, *, action_key: str, now: float
    ) -> AgentDecision:
        if diag.exhausted:
            self.stuck.reset_key(action_key)
            cur_q = self.quests.schedule_next_quest(snap)
            if cur_q is not None and len(snap.quest_bag.quests) > 1:
                self.quests.retry_after[cur_q.title] = now + 45.0
            return AgentDecision(
                f"障碍重试已达上限({diag.cause})，按 ESC 清理并自救重试",
                Command(op="key_tap", key="ESC"),
                "stuck",
                f"recover_{diag.cause}",
                {**diag.evidence, "recovered_from_exhausted": True},
            )
        return AgentDecision(diag.label, diag.command, "stuck", diag.cause, diag.evidence)

    def _handle_movement_safety(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        stalled_s: float,
        health: BeliefHealth,
        now: float,
    ) -> AgentDecision | None:
        swim = self.movement.handle_swimming_safety(snap.self_state.breath_pct)
        if swim is not None:
            return AgentDecision(swim[0], swim[1], "travel", "low_breath", health.to_dict())

        if snap.self_state.in_combat is not True and (
            stalled_s >= 0.8 or self.movement._stuck_phase > 0
        ):
            lbl, cmd, switch = self.movement.handle_wall_stuck(
                screen_w=snap.ui.screen_w, screen_h=snap.ui.screen_h
            )
            if switch:
                self.movement.reset_stuck()
                self._stalled_since = None
                reroute = self.ops.reroute_after_block(snap, ui_hits)
                if reroute is not None:
                    reason, rcmd = reroute
                    rlbl, rcmd = self.ops.limit(reason, rcmd, now)
                    return AgentDecision(
                        rlbl,
                        rcmd,
                        "travel",
                        "switch_entrance",
                        {"switch_entrance": True, "reroute": reason, **health.to_dict()},
                    )
            return AgentDecision(
                lbl,
                cmd,
                "stuck",
                "switch_entrance" if switch else "wall_stuck",
                {"switch_entrance": switch, **health.to_dict()},
            )
        return None

    def _handle_combat(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        quest: QuestEntry | None,
        obj: QuestObjective | None,
        researched_sources: set[str] | None,
        opener_strategy: str,
        health: BeliefHealth,
        now: float,
    ) -> AgentDecision | None:
        if (
            quest is not None
            and obj is not None
            and obj.kind == "use_item"
            and snap.self_state.in_combat
            and snap.self_state.cast_bar is None
        ):
            action = self.ops.special(quest, obj, snap, ui_hits, researched_sources)
            if obj.target_state_required == "weakened" and snap.target.hp_pct is None:
                return self._operation("quest", ("等待目标生命读数", None), now)
            valid_targets = set(obj.target_names) | set(researched_sources or ())
            if action and (
                action[0].startswith(("itemstop:", "recall:", "use:"))
                or (
                    obj.target_state_required == "weakened"
                    and snap.target.hp_pct is not None
                    and snap.target.hp_pct <= 35
                    and snap.target.name in valid_targets
                )
            ):
                return self._operation("quest", action, now)

        if snap.self_state.in_combat is not True:
            return None

        self._tab_scan_count = 0
        if self.ops.travel_goal and self.movement.moving_forward:
            enemies_ahead = sum(
                u.kind in ("enemy", "patrol", "floating_enemy")
                for u in snap.surroundings.nearby_units
            )
            road = self.movement.handle_road_encounter(
                in_combat=True,
                enemies_ahead=enemies_ahead,
                hp_pct=snap.self_state.hp_pct,
                retreat_clear=snap.surroundings.retreat_path_clear,
            )
            if road == "retreat_to_landmark":
                return AgentDecision(
                    "途中遇敌且风险过高，中断前进并撤回安全地标",
                    Command(op="key_tap", key="S", hold_ms=650),
                    "combat",
                    "retreat",
                    {"road_encounter": road, **health.to_dict()},
                )

        qplan = self.quests.plan_step(snap, researched_sources=researched_sources)
        cdec = self.combat.decide_combat(
            snap,
            opener_strategy=opener_strategy,
            keep_target_alive_weakened=qplan.stop_auto_attack,
            do_not_chase_far=qplan.do_not_chase_far,
        )
        if cdec.command is not None:
            self.state_tracker.capture_baseline(snap, cdec.label, "damage_target")
        active_spells = snap.capabilities.spells or default_class_spellbook(
            snap.self_state.class_name
        )
        used_sp = next((s for s in active_spells.values() if s.name == cdec.spell_used), None)
        return AgentDecision(
            cdec.label,
            cdec.command,
            "combat",
            cdec.tactic,
            {
                "spell": cdec.spell_used,
                "spell_school": used_sp.school if used_sp is not None else "",
                "spell_key": (
                    used_sp.key
                    if used_sp is not None
                    else (cdec.command.key if cdec.command else "")
                ),
                "target_name": snap.target.name,
                "target_hp": snap.target.hp_pct,
                "disable_aoe": cdec.disable_aoe,
                "recall_pet": cdec.recall_pet,
                **health.to_dict(),
            },
        )

    def _handle_dialogs(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        health: BeliefHealth,
        now: float,
    ) -> AgentDecision | None:
        if snap.ui.screen_mode == "loot":
            if self.loot_filter:
                allowed = [p for key, p in ui_hits.items() if key.startswith("loot_item:") and (
                    key[10:] in snap.quest_bag.quest_items or "keep:" + key[10:] in ui_hits)]
                if not allowed:
                    return AgentDecision("已检查掉落，关闭拾取窗口", Command(op="key_tap", key="ESC"), "loot", "filtered_loot")
                return AgentDecision("拾取保留物品", Command(op="mouse_click", x=allowed[0][0], y=allowed[0][1]), "loot", "loot_window")
            lbl, cmd = self.loot.step(snap, loot_button_xy=ui_hits.get("loot"))
            return AgentDecision(lbl, cmd, "loot", "loot_window", health.to_dict())

        if snap.ui.screen_mode != "quest_dialog":
            return None

        cur_q = self.quests.schedule_next_quest(snap)
        cur_title = snap.client_meta.get("offer_title", cur_q.title if cur_q else None)
        if ("finish" in ui_hits or "reward_choice" in ui_hits
                or any(key.startswith("reward:") for key in ui_hits)):
            pending = self.session.pending_turnin_quest
            if pending and self.session.awaiting_turnin_log:
                return self._operation("ui", ("关闭对话核对交付", Command(op="key_tap", key="ESC")), now)
            cur_title = snap.client_meta.get("offer_title")
            if cur_title not in self._observed_quest_titles or (pending and cur_title != pending):
                return AgentDecision("等待核对交付任务标题", None, "quest", "read_turnin_title")
        for prefix in ("retry:", "dialog:"):
            if cur_q and (prefix + cur_q.title) in ui_hits:
                point = ui_hits[prefix + cur_q.title]
                return self._operation(
                    "ui",
                    (prefix + cur_q.title, Command(op="mouse_click", x=point[0], y=point[1])),
                    now,
                )
        reward_point = ui_hits.get("reward_choice")
        offered = snap.client_meta.get("offer_title", cur_title)
        if offered in self.reward_profiles and any(k.startswith("reward:") for k in ui_hits):
            choices = [r for r in self.reward_profiles[offered] if "reward:" + r["item"] in ui_hits]
            index, why = self.quests.select_reward(choices, class_name=snap.self_state.class_name,
                                                   bag_free_slots=snap.quest_bag.bag_free_slots)
            if index is None:
                return AgentDecision("等候核对奖励或背包空间", None, "ui", why)
            reward_point = ui_hits["reward:" + choices[index]["item"]]
        if reward_point and self._reward_selected_for != cur_title:
            rx, ry = reward_point
            return AgentDecision(
                "先选中任务奖励选项",
                Command(op="mouse_click", x=rx, y=ry),
                "ui",
                "reward_choice",
                {**health.to_dict(), "quest_title": cur_title},
            )
        for btn in ("finish", "continue", "accept"):
            if btn in ui_hits:
                if btn == "accept" and self.quest_requires:
                    title = snap.client_meta.get("offer_title")
                    if not title:
                        return AgentDecision("等待读取待接任务标题", None, "quest", "read_offer_title")
                    needed = self.quest_requires.get(title, ())
                    if any("completed:" + pre not in ui_hits for pre in needed):
                        return AgentDecision("等待任务链前置完成凭据", None, "quest", "quest_prerequisite")
                x, y = ui_hits[btn]
                if btn == "finish":
                    self._reward_selected_for = None
                self.state_tracker.capture_baseline(snap, btn, "quest_or_bag_change")
                label, limited = self.ops.limit(
                    btn, Command(op="mouse_click", x=x, y=y), now
                )
                return AgentDecision(
                    f"任务对话交互：{btn}" if limited is not None else label,
                    limited,
                    "ui",
                    btn,
                    {**health.to_dict(), "quest_title": cur_title},
                )
        return None

    def _handle_corpse_loot_and_skin(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        quest: QuestEntry | None,
        obj: QuestObjective | None,
        researched_sources: set[str] | None,
        now: float,
    ) -> AgentDecision | None:
        if (
            quest is not None
            and obj is not None
            and obj.kind == "use_item"
            and obj.target_state_required == "dead"
            and snap.target.alive is False
            and snap.target.name in (set(obj.target_names) | set(researched_sources or ()))
        ):
            action = self.ops.special(quest, obj, snap, ui_hits, researched_sources)
            if action is not None:
                return self._operation("quest", action, now)

        if snap.target.alive is True:
            self._corpse_verify_key = None
            self._corpse_verify_count = 0
            self.loot.queue = [
                c
                for c in self.loot.queue
                if (not c.looted and c.eligible is not False) or (c.skinnable and not c.skinned)
            ]
            return None

        if snap.target.alive is False and snap.target.tapped_by_other is not True and (
            not snap.target.name or snap.target.screen_xy is None
        ):
            return self._operation("loot",("等待确认尸体落点与名称",None),now)

        if (
            snap.target.alive is not False
            or snap.target.tapped_by_other is True
            or not snap.target.name
            or snap.target.name in self._skipped_corpses
        ):
            return None

        anchor = snap.target.screen_xy
        if anchor is None:
            return None

        cursor = ui_hits.get("loot_cursor")
        skin_cursor = ui_hits.get("skin_cursor")
        if cursor and abs(cursor[0] - anchor[0]) <= 40 and abs(cursor[1] - anchor[1]) <= 55:
            self._corpse_verify_count = 0
            corpse = CorpseEntry(snap.target.name, cursor, name=snap.target.name)
            self.loot.add_corpse(corpse)
            pending = self.loot.next_corpse()
            if pending and pending.corpse_id == corpse.corpse_id:
                pending.screen_xy = cursor
                lbl, cmd = self.loot.step(snap)
                return AgentDecision(lbl, cmd, "loot", "corpse_queue",{"corpse_name":snap.target.name})
            return None

        if (
            skin_cursor
            and abs(skin_cursor[0] - anchor[0]) <= 40
            and abs(skin_cursor[1] - anchor[1]) <= 55
        ):
            self._corpse_verify_count = 0
            corpse = CorpseEntry(
                snap.target.name, skin_cursor, name=snap.target.name, looted=True, skinnable=True
            )
            existing = next((c for c in self.loot.queue if c.corpse_id == corpse.corpse_id), None)
            if existing is not None:
                existing.looted = True
                existing.skinnable = True
                existing.screen_xy = skin_cursor
            else:
                self.loot.add_corpse(corpse)
            pending = self.loot.next_corpse()
            if (
                pending
                and pending.corpse_id == corpse.corpse_id
                and pending.skinnable
                and not pending.skinned
            ):
                lbl, cmd = self.loot.step(snap)
                return AgentDecision(lbl, cmd, "loot", "skin_corpse")
            return None

        # Bound corpse cursor verification so empty/unreachable corpses never loop mouse_move forever
        verify_key = (snap.target.name, anchor[0] // 16, anchor[1] // 16)
        if verify_key == self._corpse_verify_key:
            self._corpse_verify_count += 1
        else:
            self._corpse_verify_key = verify_key
            self._corpse_verify_count = 1
        if self._corpse_verify_count > _MAX_CORPSE_VERIFY_ATTEMPTS:
            self._skipped_corpses[snap.target.name] = now + 20.0
            self._corpse_verify_count = 0
            return AgentDecision(
                "尸体无可拾取光标，按 ESC 取消目标继续行动",
                Command(op="key_tap", key="ESC"),
                "loot",
                "clear_empty_corpse",
            )
        return AgentDecision(
            "移动光标确认尸体拾取提示",
            Command(op="mouse_move", x=anchor[0], y=anchor[1]),
            "loot",
            "verify_corpse",
        )

    def _handle_upkeep_and_town(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        health: BeliefHealth,
        now: float,
        *,
        opener_strategy: str = "default",
        frame_bgr: Any = None,
        prev_bgr: Any = None,
    ) -> AgentDecision | None:
        rlbl, rcmd = self.recovery_rest.step(snap)
        if rcmd is not None or self.recovery_rest.rest_started_at is not None:
            if rcmd is not None:
                self.state_tracker.capture_baseline(
                    snap,
                    rlbl,
                    "recover_hp" if self.recovery_rest.recovering_hp else "recover_resource",
                )
            return AgentDecision(rlbl, rcmd, "rest", "recover", health.to_dict())

        if snap.ui.screen_mode == "world" and snap.self_state.in_combat is False:
            for item, weights in self.ops.cfg.get("gear_weights", {}).items():
                point = ui_hits.get("equip:" + item)
                if not point or "bags_open" not in ui_hits or "usable:" + item not in ui_hits or "equipped:" + item in ui_hits:
                    continue
                keys = [(f"gear:{item}:{attr}", f"worn:{attr}", weight) for attr, weight in weights.items()]
                if keys and all(k in snap.client_meta and w in snap.client_meta for k, w, _ in keys):
                    delta = sum((snap.client_meta[k] - snap.client_meta[w]) * weight for k, w, weight in keys)
                    if delta > 0:
                        return self._operation("ui", ("equip:" + item, Command(
                            op="mouse_click", button="right", x=point[0], y=point[1])), now)
            for item, spec in self.ops.cfg.get("weapons", {}).items():
                equip = ui_hits.get("equip:" + item)
                if (
                    equip
                    and "bags_open" in ui_hits
                    and ("upgrade:" + item) in ui_hits
                    and ("equipped:" + item) not in ui_hits
                ):
                    if snap.capabilities.weapon_skill is None:
                        return self._operation("ui", ("等待读取武器熟练度", None), now)
                    ok, _ = self.upkeep.evaluate_weapon_equip(
                        {**spec, "weapon_skill": snap.capabilities.weapon_skill}, snap
                    )
                    if ok:
                        return self._operation(
                            "ui",
                            (
                                "equip:" + item,
                                Command(op="mouse_click", button="right", x=equip[0], y=equip[1]),
                            ),
                            now,
                        )
            for cue in ("pet_revive", "pet_heal", "pet_feed"):
                if (
                    (cue + "_needed") in ui_hits
                    and cue in ui_hits
                    and snap.self_state.class_name in ("hunter", "warlock")
                ):
                    point = ui_hits[cue]
                    return self._operation(
                        "rest", (cue, Command(op="mouse_click", x=point[0], y=point[1])), now
                    )
            if "buff_needed" in ui_hits:
                if "self_buff" in ui_hits:
                    bx, by = ui_hits["self_buff"]
                    return self._operation(
                        "rest",
                        ("self_buff", Command(op="mouse_click", x=bx, y=by)),
                        now,
                    )
                buff_key = self.ops.cfg.get("self_buff_key")
                if not buff_key and opener_strategy == "macro_compact":
                    buff_key = "8"
                if not buff_key:
                    buff_spell = next(
                        (
                            sp
                            for sp in snap.capabilities.spells.values()
                            if sp.role == "buff"
                            and sp.name != "生命分流"
                            and sp.ready is not False
                        ),
                        None,
                    )
                    if buff_spell is not None:
                        buff_key = buff_spell.key
                if buff_key:
                    return self._operation(
                        "rest", ("self_buff", Command(op="key_tap", key=str(buff_key))), now
                    )
                return self._operation("rest", ("等待已绑定的增益按键或图标", None), now)

        town = self.upkeep.audit_supplies_and_town_trip(snap)
        service = self.ops.service(snap, ui_hits, town)
        if service is not None:
            return self._operation("travel", service, now)

        # Roadside gathering (Mining / Herbalism), Fishing, and Camp/Town Crafting (Cooking / First Aid / Leatherworking...)
        for profession in self.ops.cfg.get("train_professions", []):
            spec = PROFESSION_SPECS.get(profession)
            if not spec or snap.self_state.level is None:
                continue
            progress = self.professions.learned.get(profession) or ProfessionProgress(
                profession, skill=0, cap=0, enabled=True
            )
            tier = next_tier_upgrade_needed(progress, char_level=snap.self_state.level)
            if tier is None:
                continue
            cue = f"train:{profession}:{tier.tier_name}"
            if "learned:" + cue in ui_hits:
                progress.cap = tier.skill_cap
                if progress.skill == 0:
                    progress.skill = 1
                self.professions.learned[profession] = progress
                continue
            if cue in ui_hits and snap.ui.screen_mode == "trainer":
                fee = snap.client_meta.get("price:" + cue)
                if fee is not None and town.spendable_copper is not None and fee <= town.spendable_copper:
                    return self._operation("ui", (cue, Command(op="mouse_click", x=ui_hits[cue][0], y=ui_hits[cue][1])), now)
            if snap.ui.screen_mode == "world":
                npc = ui_hits.get("trainer:" + profession)
                if npc:
                    return self._operation("ui", ("visit:" + profession, Command(op="mouse_click", button="right", x=npc[0], y=npc[1])), now)
                hub = spec.trainer_hub_alliance if self.faction == "alliance" else spec.trainer_hub_horde
                if hub in self.navigator.nodes:
                    return self._operation("travel", self.ops.travel(hub, snap, ui_hits), now)
        gather_act = self.professions.step_roadside_gather(snap, ui_hits)
        if gather_act is not None:
            return AgentDecision(
                gather_act.label,
                gather_act.command,
                "quest",
                gather_act.reason,
                {"profession": gather_act.prof_id, **health.to_dict()},
            )
        fish_act = self.professions.step_fishing(
            snap, ui_hits, frame_bgr=frame_bgr, prev_bgr=prev_bgr
        )
        if fish_act is not None:
            return AgentDecision(
                fish_act.label,
                fish_act.command,
                "quest",
                fish_act.reason,
                {"profession": fish_act.prof_id, **health.to_dict()},
            )
        for prof_id in self.professions.learned:
            if (
                f"craft:{prof_id}" in ui_hits
                or f"open:{prof_id}" in ui_hits
                or (prof_id == "cooking" and ("cooking_fire" in ui_hits or "basic_campfire" in ui_hits))
            ):
                craft_act = self.professions.step_crafting(snap, ui_hits, prof_id=prof_id)
                if craft_act is not None:
                    return AgentDecision(
                        craft_act.label,
                        craft_act.command,
                        "quest",
                        craft_act.reason,
                        {"profession": craft_act.prof_id, **health.to_dict()},
                    )
        return None

    def _verify_giver(self, snap, ui_hits, marker, now):
        x, y = marker
        cursor = ui_hits.get("quest_cursor")
        if self._giver_hover and self._giver_hover[0] == marker:
            if cursor and abs(cursor[0] - x) <= 20 and abs(cursor[1] - y) <= 20:
                return self._operation(
                    "quest",
                    (
                        "访问任务发布人",
                        Command(
                            op="mouse_click", button="right", x=cursor[0], y=cursor[1]
                        ),
                    ),
                    now,
                )
            if now - self._giver_hover[1] >= 1.5:
                self.candidate_blacklist.reject(marker, now)
                self._giver_hover = None
            return AgentDecision("等待任务交互光标", None, "quest", "wait_quest_cursor")
        return AgentDecision(
            "悬停核对任务交互光标",
            Command(op="mouse_move", x=x, y=y),
            "quest",
            "verify_quest_giver",
            {"marker": marker},
        )

    def _handle_quest_execution(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        quest: QuestEntry | None,
        obj: QuestObjective | None,
        researched_sources: set[str] | None,
        opener_strategy: str,
        health: BeliefHealth,
        now: float,
    ) -> AgentDecision:
        mode = snap.ui.screen_mode
        qplan = self.quests.plan_step(snap, researched_sources=researched_sources)

        if quest is not None and obj is not None and quest.status != "ready_to_turn_in":
            if obj.text == "待核对目标行" and quest.status == "active":
                return self._operation("quest", ("等待重新读取任务目标", None), now)
            special = self.ops.special(quest, obj, snap, ui_hits, researched_sources)
            if special is not None:
                return self._operation("quest", special, now)

        if quest is None and mode == "world":
            level = snap.self_state.level
            if level is not None and snap.client_meta.get("recent_empty_log"):
                route = next((r for r in self.ops.cfg.get("level_routes", ())
                              if r["min_level"] <= level <= r["max_level"]
                              and (not r.get("faction") or r["faction"] == self.faction)), None)
                if route and "at:" + route["hub"] not in ui_hits:
                    return self._operation("travel", self.ops.travel(route["hub"], snap, ui_hits), now)
            giver = next(
                (u for u in snap.surroundings.nearby_units if u.kind in ("quest", "quest_giver") and not self.candidate_blacklist.is_rejected(u.screen_xy,now)),
                None,
            )
            if giver is not None:
                if giver.kind=="quest":
                    return self._verify_giver(snap,ui_hits,giver.screen_xy,now)
                return self._operation(
                    "quest",
                    (
                        "访问任务发布人",
                        Command(
                            op="mouse_click",
                            button="right",
                            x=giver.screen_xy[0],
                            y=giver.screen_xy[1],
                        ),
                    ),
                    now,
                )

        if qplan.action == "open_quest_log":
            if self._last_quest_log_request or "quests_open" in ui_hits:
                return self._operation("quest", ("等待日志文字或空日志图案", None), now)
            return AgentDecision(
                qplan.reason,
                Command(op="key_tap", key="L"),
                "quest",
                qplan.action,
                health.to_dict(),
            )

        capture_pull = (
            obj is not None
            and obj.kind == "use_item"
            and obj.target_state_required in ("weakened", "dead")
        )
        if qplan.action in ("kill_target", "collect_from_mob") or capture_pull:
            return self._handle_hunt_or_pull(
                snap,
                ui_hits,
                quest,
                obj,
                researched_sources,
                capture_pull,
                opener_strategy,
                health,
                now,
            )

        if qplan.action == "interact_world_object":
            if quest is not None and ("toward_object:" + quest.title) in ui_hits:
                if any(
                    u.approaching and u.kind in ("enemy", "patrol", "floating_enemy")
                    for u in snap.surroundings.nearby_units
                ):
                    return self._operation("quest", ("等待巡逻离开物件", None), now)
                point = ui_hits["toward_object:" + quest.title]
                return self._operation(
                    "quest",
                    (
                        "object:" + quest.title,
                        Command(op="mouse_click", button="right", x=point[0], y=point[1]),
                    ),
                    now,
                )
            objs = [u for u in snap.surroundings.nearby_units if u.kind == "object"]
            if objs:
                ox, oy = objs[0].screen_xy
                return AgentDecision(
                    "交互地面任务物件并等待完成",
                    Command(op="mouse_click", button="right", x=ox, y=oy),
                    "quest",
                    qplan.action,
                    health.to_dict(),
                )

        if qplan.action in ("turn_in", "talk_or_deliver", "choose_reward"):
            if quest is not None and quest.receiver:
                marker = ui_hits.get("npc:" + quest.receiver)
                named = next(
                    (
                        u
                        for u in snap.surroundings.nearby_units
                        if u.name == quest.receiver and u.kind in ("quest", "quest_giver", "npc")
                    ),
                    None,
                )
                if named is not None:
                    return AgentDecision(
                        qplan.reason,
                        Command(
                            op="mouse_click",
                            button="right",
                            x=named.screen_xy[0],
                            y=named.screen_xy[1],
                        ),
                        "quest",
                        qplan.action,
                    )
                if marker is not None:
                    return self._operation(
                        "quest",
                        (
                            "访问 " + quest.receiver,
                            Command(op="mouse_click", button="right", x=marker[0], y=marker[1]),
                        ),
                        now,
                    )
                return self._operation(
                    "travel", self.ops.travel(quest.receiver, snap, ui_hits), now
                )
            givers = [
                u
                for u in snap.surroundings.nearby_units
                if u.kind in ("quest", "quest_giver", "npc") and not self.candidate_blacklist.is_rejected(u.screen_xy,now)
            ]
            if givers:
                if givers[0].kind=="quest":
                    return self._verify_giver(snap,ui_hits,givers[0].screen_xy,now)
                gx, gy = givers[0].screen_xy
                return AgentDecision(
                    qplan.reason,
                    Command(op="mouse_click", button="right", x=gx, y=gy),
                    "quest",
                    qplan.action,
                    health.to_dict(),
                )

        if quest is not None and qplan.action in (
            "turn_in",
            "talk_or_deliver",
            "choose_reward",
            "interact_world_object",
        ):
            goal = quest.receiver if qplan.action != "interact_world_object" else None
            return self._operation(
                "travel", self.ops.travel(goal or self.ops.destination(quest), snap, ui_hits), now
            )

        return AgentDecision(qplan.reason, None, "quest", qplan.action, health.to_dict())

    _MODAL_OPS = frozenset(
        {"accept", "continue", "finish", "reward_choice", "loot", "loot_window", "npc_dialog"}
    )
    _COMPASS_WORDS = {
        "north": 0.0, "northeast": 45.0, "east": 90.0, "southeast": 135.0,
        "south": 180.0, "southwest": 225.0, "west": 270.0, "northwest": 315.0,
        "北": 0.0, "东北": 45.0, "东": 90.0, "东南": 135.0,
        "南": 180.0, "西南": 225.0, "西": 270.0, "西北": 315.0,
    }
    _COMPASS_RES = (
        re.compile(
            r"(\d{1,3})\s*(?:码|yd|yards?)\s*[- ]?\s*"
            r"(north[\s-]?east|north[\s-]?west|south[\s-]?east|south[\s-]?west|north|south|east|west)",
            re.IGNORECASE,
        ),
        re.compile(r"(\d{1,3})\s*码?\s*[- ]?\s*(东北|东南|西北|西南|东|南|西|北)"),
        re.compile(r"(东北|东南|西北|西南|东|南|西|北)\s*[- ]?\s*(\d{1,3})\s*码"),
    )

    @classmethod
    def _tracker_compass(cls, quest: QuestEntry | None) -> tuple[float, int] | None:
        """Parse "31 yd south-east" / "东南 31码" style distance + bearing from quest tracker text."""
        if quest is None:
            return None
        texts = [quest.text or ""] + [getattr(o, "text", "") or "" for o in quest.objectives]
        for text in texts:
            for idx, pattern in enumerate(cls._COMPASS_RES):
                for m in pattern.finditer(text):
                    if idx == 2:
                        word, dist = m.group(1), m.group(2)
                    else:
                        dist, word = m.group(1), m.group(2)
                    word = re.sub(r"[\s-]", "", word).lower()
                    bearing = cls._COMPASS_WORDS.get(word)
                    if bearing is not None:
                        return bearing, int(dist)
        return None

    def _handle_hunt_or_pull(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        quest: QuestEntry | None,
        obj: QuestObjective | None,
        researched_sources: set[str] | None,
        capture_pull: bool,
        opener_strategy: str,
        health: BeliefHealth,
        now: float,
    ) -> AgentDecision:
        matched = False
        if obj is not None:
            m_res, _ = match_target_to_objective(
                snap.target, obj, researched_sources=researched_sources
            )
            matched = m_res is True
            if capture_pull:
                matched = bool(
                    snap.target.name
                    and snap.target.name.casefold()
                    in {t.casefold() for t in [*obj.target_names, *(researched_sources or ())]}
                )

        if matched and snap.target.is_hostile_engageable() is True:
            if snap.client_meta.get("player_hp_unreadable"):
                return AgentDecision("等待读取角色生命值",None,"pull","unknown_player_hp")
            self._last_clicked_candidate = None
            self.missing_target.reset()
            if quest is not None and (
                snap.target.level == "boss_skull"
                or (
                    snap.target.classification in ("boss", "rare_elite", "elite")
                    and (
                        not isinstance(snap.target.level, int)
                        or snap.self_state.level is None
                        or snap.target.level >= snap.self_state.level
                    )
                )
            ):
                if snap.target.screen_xy is not None:
                    self.candidate_blacklist.reject(snap.target.screen_xy, now)
                self.quests.retry_after[quest.title] = now + 60
                return self._operation("pull", ("暂缓单人高风险目标", None), now)

            if snap.target.screen_xy is None:
                if (snap.target.distance_band == "melee" and "auto_attack_off" in ui_hits
                        and not any(u.kind in ("enemy", "floating_enemy", "patrol")
                                    for u in snap.surroundings.nearby_units)):
                    x, y = ui_hits["auto_attack_off"]
                    return self._operation("pull", ("普攻接战", Command(op="mouse_click", x=x, y=y)), now)
                return AgentDecision("等待定位已选目标", None, "pull", "unknown_target_position")

            rx, ry = snap.target.screen_xy
            units = snap.surroundings.nearby_units
            aligned = [
                u
                for u in units
                if u.kind in ("enemy", "floating_enemy")
                and abs(u.screen_xy[0] - rx) <= 12
                and 0 <= ry - u.screen_xy[1] <= 85
            ]
            own = aligned[0] if len(aligned) == 1 else None
            risk = self.patrol_tracker.assess_pull_risk(
                own.screen_xy if own else snap.target.screen_xy,
                [u for u in units if u is not own],
                verified_spell_range_ok=(snap.target.distance_band != "far"),
                narrow_space=snap.surroundings.narrow_space,
                retreat_clear=snap.surroundings.retreat_path_clear,
                pet_path_safe=snap.surroundings.pet.path_safe,
                now=now,
                map_pct=snap.ui.map_pct,
            )
            if risk["risk"] == "reposition":
                return AgentDecision(
                    "确认邻怪后短步接近",
                    Command(op="key_tap", key="W", hold_ms=340),
                    "pull",
                    "reposition_in_range",
                )

            pdec = self.combat.decide_pull(
                snap,
                risk,
                camp_inner_caster="camp_caster" in ui_hits,
                opener_strategy=opener_strategy,
            )
            if (
                pdec.tactic == "pull_melee"
                and not pdec.spell_used
                and "auto_attack_off" in ui_hits
                and snap.target.distance_band == "melee"
            ):
                point = ui_hits["auto_attack_off"]
                return self._operation(
                    "pull", ("普攻接战", Command(op="mouse_click", x=point[0], y=point[1])), now
                )

            pull_spells = snap.capabilities.spells or default_class_spellbook(
                snap.self_state.class_name
            )
            pull_sp = next((s for s in pull_spells.values() if s.name == pdec.spell_used), None)
            return AgentDecision(
                pdec.label,
                pdec.command,
                "pull",
                pdec.tactic,
                {
                    "risk": risk,
                    "spell": pdec.spell_used,
                    "spell_school": pull_sp.school if pull_sp is not None else "",
                    "spell_key": (
                        pull_sp.key
                        if pull_sp is not None
                        else (pdec.command.key if pdec.command else "")
                    ),
                    "target_name": snap.target.name,
                    "target_hp": snap.target.hp_pct,
                    **health.to_dict(),
                },
            )

        if now < self._tab_verify_until and snap.target.is_hostile_engageable() is None:
            return AgentDecision("等待读取 Tab 选中的目标框", None, "quest", "verify_tab_target")

        # Target was selected but rejected (non-quest / tapped / friendly): blacklist clicked position!
        if snap.target.name and not matched:
            if self._last_clicked_candidate is not None:
                self.candidate_blacklist.reject(self._last_clicked_candidate, now)
                self._last_clicked_candidate = None
            elif snap.target.screen_xy is not None:
                self.candidate_blacklist.reject(snap.target.screen_xy, now)

        if quest is not None and len(snap.quest_bag.quests) > 1:
            diagnosis = self.missing_target.diagnose(
                snap,
                quest,
                expected_zone=quest.zone,
                corpses_nearby=snap.target.alive is False,
            )
            if diagnosis["switch_to_other_zone_objective"]:
                self.quests.retry_after[quest.title] = now + 60
                self.missing_target.reset()
                return AgentDecision(
                    "保留搜索地点，转查其他任务", None, "quest", "defer_search", diagnosis
                )

        scene_p = (snap.client_meta or {}).get("scene_profile") or {}
        red_trust = float(scene_p.get("red_visual_trust", 1.0))
        candidates_untrusted = float(now) < self._candidates_untrusted_until
        confirmed_kinds = (
            ("enemy",) if red_trust < 0.5 or candidates_untrusted else ("enemy", "floating_enemy")
        )
        enemies = [
            u
            for u in snap.surroundings.nearby_units
            if u.kind in confirmed_kinds and not self.candidate_blacklist.is_rejected(u.screen_xy, now)
        ]
        # Strictly prefer verified nameplates > floating red names > raw motion blobs
        _kind_rank = {"enemy": 0, "floating_enemy": 1, "motion_unit": 2}
        enemies.sort(key=lambda u: (
            _kind_rank.get(u.kind, 9), {"near": 0, "mid": 1, "far": 2}.get(u.distance_hint, 3),
        ))
        if not enemies:
            compass = self._tracker_compass(quest)
            facing = (snap.client_meta or {}).get("facing_deg")
            if compass is not None and facing is not None and compass[1] > 4:
                bearing, _dist = compass
                error = (bearing - float(facing) + 540.0) % 360.0 - 180.0
                if abs(error) > 18.0:
                    hold = int(max(40, min(420, abs(error) * 5.5)))
                    return AgentDecision(
                        "按任务追踪方位" + ("向右转" if error > 0 else "向左转"),
                        Command(op="key_tap", key="RIGHT" if error > 0 else "LEFT", hold_ms=hold),
                        "travel",
                        "compass_turn",
                        health.to_dict(),
                    )
                return AgentDecision(
                    "按任务追踪方位前进",
                    Command(op="key_tap", key="W", hold_ms=420),
                    "travel",
                    "compass_walk",
                    health.to_dict(),
                )
            enemies = (
                []
                if candidates_untrusted
                else [
                    u for u in snap.surroundings.nearby_units
                    if u.kind == "motion_unit"
                    and not self.candidate_blacklist.is_rejected(u.screen_xy, now)
                ]
            )
            enemies.sort(key=lambda u: {"near": 0, "mid": 1, "far": 2}.get(u.distance_hint, 3))
        if enemies:
            ex, ey = enemies[0].screen_xy
            if (
                self._last_clicked_candidate == (ex, ey)
                and now - self._last_clicked_at < 0.8
            ):
                return AgentDecision(
                    "等待目标框确认刚才点选的候选",
                    None,
                    "quest",
                    "candidate_wait",
                    health.to_dict(),
                )
            self._tab_scan_count = 0
            self._unconfirmed_turns = 0
            return AgentDecision(
                "点选候选单位以核对目标框",
                Command(op="mouse_click", x=ex, y=ey),
                "quest",
                "select_candidate",
                health.to_dict(),
            )

        if self._unconfirmed_turns >= 3:
            return AgentDecision(
                "连续转向未看到地标移动，等待自救复核", None, "stuck", "turn_unconfirmed"
            )

        destination = self.ops.destination(quest)
        if (
            destination
            and (("toward:" + destination) in ui_hits or destination in self.navigator.nodes)
            and ("at:" + destination) not in ui_hits
        ):
            return self._operation("travel", self.ops.travel(destination, snap, ui_hits), now)

        self._tab_scan_count += 1
        if self._tab_scan_count % 2 == 1:
            return AgentDecision(
                "视野未见姓名板，按 TAB 试探选中附近目标并用目标框复核",
                Command(op="key_tap", key="TAB"),
                "quest",
                "tab_scan",
                health.to_dict(),
            )
        lbl_cam, cmd_cam = self.movement.camera_look_around(
            45.0, screen_w=snap.ui.screen_w, screen_h=snap.ui.screen_h
        )
        return AgentDecision(f"周围未见目标，{lbl_cam}", cmd_cam, "quest", "camera_scan", health.to_dict())

    # ------------------------------------------------------------------ Watchdog & emission

    def _operation(self, phase: str, result: ActionResult, now: float) -> AgentDecision:
        reason, command = result
        label, command = self.ops.limit(reason, command, now)
        return AgentDecision(label, command, phase, "field/" + reason)

    def _finalize(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        decision: AgentDecision,
        now: float,
        *,
        legitimate_wait: bool = False,
    ) -> AgentDecision:
        """Pass every decision through the anti-deadlock watchdog before emitting."""
        # If an operation exhausted retries, immediately clear stuck locks / reroute if traveling
        if self.ops.exhausted_reason is not None:
            exhausted = self.ops.exhausted_reason
            self.ops.exhausted_reason = None
            if exhausted.startswith(("walk:", "align:", "jump:", "寻找地标")):
                reroute = self.ops.reroute_after_block(snap, ui_hits)
                if reroute is not None and reroute[1] is not None:
                    return self._emit(
                        snap,
                        AgentDecision(
                            f"路线自救重规划：{reroute[0]}",
                            reroute[1],
                            "travel",
                            "field/" + reroute[0],
                            {"recovered_from": exhausted},
                        ),
                    )
            elif exhausted in self._MODAL_OPS or exhausted.startswith(("dialog:", "retry:")):
                # 真实弹窗点一次就会消失；反复点同一个按钮毫无反馈，多半是把场景误判成了弹窗。
                # 连续几次仍如此就按 ESC 退出并交还地面控制，避免原地死点。
                self._modal_exhausted = [
                    t for t in self._modal_exhausted if float(now) - t <= 25.0
                ]
                self._modal_exhausted.append(float(now))
                if len(self._modal_exhausted) >= 2:
                    count = len(self._modal_exhausted)
                    self._modal_exhausted.clear()
                    self.ops.reset_transient_locks()
                    return self._emit(
                        snap,
                        AgentDecision(
                            "弹窗/拾取动作多次无反馈，判定识别异常并按 ESC 退出",
                            Command(op="key_tap", key="ESC"),
                            "recovery",
                            "modal_exhausted",
                            {"recovered_from": exhausted, "attempts": count},
                        ),
                    )

        # Never interrupt active combat survival actions unless truly stagnant
        wd = self.watchdog.observe(
            snap,
            current_landmark=self.ops.current,
            legitimate_wait=legitimate_wait,
        )
        if wd is not None and (
            decision.command is None
            or decision.phase in ("stuck", "recovery", "idle", "quest", "travel", "loot", "ui")
        ):
            recovered = self._apply_watchdog_recovery(snap, ui_hits, wd, now)
            return self._emit(snap, recovered)

        return self._emit(snap, decision)

    def _apply_watchdog_recovery(
        self,
        snap: WorldSnapshot,
        ui_hits: dict[str, tuple[int, int]],
        action: WatchdogAction,
        now: float,
    ) -> AgentDecision:
        if action.reset_transient_locks:
            self.ops.reset_transient_locks()
            self.professions.reset_transient()
            self.movement.reset_stuck()
            self._stalled_since = None
            self._last_quest_log_request = False
            self._recovery_opened.clear()
            self._unconfirmed_turns = 0
            self._corpse_verify_count = 0
            self.candidate_blacklist.clear()

        if action.pivot_objective:
            self.ops.clear_transit_lock()
            if self.ops.town:
                self.ops.abort_town_trip(now)
            cur_q = self.quests.schedule_next_quest(snap)
            if cur_q is not None and len(snap.quest_bag.quests) > 1:
                self.quests.retry_after[cur_q.title] = now + 90.0
            reroute = self.ops.reroute_after_block(snap, ui_hits)
            if reroute is not None and reroute[1] is not None:
                return AgentDecision(
                    f"全局自救切换路线：{reroute[0]}",
                    reroute[1],
                    "recovery",
                    action.reason,
                    {"watchdog_level": action.level, "reroute": reroute[0]},
                )

        return AgentDecision(
            action.label,
            action.command,
            "recovery",
            action.reason,
            {"watchdog_level": action.level},
        )

    def _emit(self, snap: WorldSnapshot, decision: AgentDecision) -> AgentDecision:
        self.trace.append(
            {
                "t": round(snap.now, 2),
                "phase": decision.phase,
                "reason": decision.reason,
                "label": decision.label,
                "cmd": decision.command.op if decision.command is not None else None,
            }
        )
        if len(self.trace) > 512:
            del self.trace[:-512]
        return decision
