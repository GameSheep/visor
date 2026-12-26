"""Deterministic 1-10 WoW Classic leveling state machine driven purely by visual frames.

Zero memory reads. Emits backend-agnostic `visor.protocol.Command` actions so the exact
same controller runs on Windows PC (`ForegroundGame`) and J1900 + USB capture + RP2040.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ..route_graph import RouteProgress
from ..encounters import approach_risks, crossing_risks

from visor.protocol import Command

from .lamp_state import (
    CommandCell,
    LampSnapshot,
    read_minimap_facing,
)
from .pursuit import CameraModel, MobScan
from .visual_escape import VisualEscape, ground_lanes
from .vision import candidates, detect_selection_ring
from .tirisfal_route import (
    ROAD_OUT_OF_DEATHKNELL,
    MISSION_ROUTES as _MISSION_ROUTES,
    QUEST_GIVERS as _QUEST_GIVERS,
    FIRST_OUTDOOR_VISIT,
    DEATHKNELL_CHAPEL_DOORWAY,
    DEATHKNELL_CHAPEL_STAIRS,
    TIRISFAL_YARDS_PER_UNIT,
    RouteBand,
    angle_diff_deg,
    band_for_level,
    bearing_deg,
    is_in_deathknell_box,
    nearest_index,
)


@dataclass
class StepResult:
    state: str
    reason: str
    commands: list[Command] = field(default_factory=list)
    done: bool = False


# An NPC is talked to from about 5 yd. The old 1.3-unit arrival radius (45-65 yd in
# Deathknell) left the bot outside the building, sweeping the screen for an NPC out of range.
# Deathknell's turn-in point lies a few yards inside the chapel door; 0.15 units (5-7 yd)
# around it is still indoors, where every quest NPC is one step away.
TURN_IN_REACH = 0.15
# Yards by which the lines tried round a wall are offset from the walled one, left and right
# in turn. The doorway's place is only known to about a yard or two (the chapel's is estimated
# at y = 66.2 +- 0.1 map units), and a doorway is some 5 yd wide, so lines 2.4 yd apart cover
# it. Left comes first for the chapel: north of the stair is known to be bare wall.
_DOOR_SEARCH = (2.4, -2.4, 4.8, -4.8, 7.2, 9.6)
# A line counts as leading in once the character is this many yards past the blocked one.
_DOOR_PAST_YARDS = 2.0
_CHAPEL_EXIT = (DEATHKNELL_CHAPEL_DOORWAY, DEATHKNELL_CHAPEL_STAIRS, (31.83, 66.24))

# Screen-centre sweep used when no "?" is in view: an NPC within talking distance is large,
# so a coarse grid a little above and beside the avatar covers it.
_TURN_IN_GRID = (
    (0.50, 0.46), (0.44, 0.46), (0.56, 0.46),
    (0.50, 0.52), (0.44, 0.52), (0.56, 0.52),
    (0.50, 0.58), (0.44, 0.58), (0.56, 0.58),
    (0.38, 0.50), (0.62, 0.50),
    (0.50, 0.40), (0.50, 0.66),
)


class LevelerController:
    """Backend-agnostic finite state machine for WoW 1.12 Warrior 1-10 leveling."""

    def __init__(
        self,
        *,
        target_level: int = 10,
        camera: CameraModel | None = None,
        navigation_advisor=None,
        travel_graph=None,
        decision_endpoint=None,
        combat_role: str = "solo",
        aggro_radius: float = 12.0,
        rest_low_hp: int = 72,
        rest_high_hp: int = 92,
        auto_turnin: bool = True,
        custom_waypoints: tuple[tuple[float, float], ...] | None = None,
    ) -> None:
        if not math.isfinite(aggro_radius) or aggro_radius <= 0:
            raise ValueError("引怪预警半径必须是正数")
        self.aggro_radius = aggro_radius
        self.combat_role = combat_role
        self.holding_threat = False
        self.last_pull_at = -math.inf
        self.avoid_origin = None
        self.avoid_retry_at = 0.0
        self.avoid_key = None
        self.failed_dodges = set()
        self.scan = MobScan(camera or CameraModel())
        self.pursuit_id = None
        self.last_walk_y = None
        self.stalled_walks = 0
        self.target_level = max(2, int(target_level))
        self.rest_low_hp = rest_low_hp
        self.rest_high_hp = rest_high_hp
        self.auto_turnin = auto_turnin
        self.custom_waypoints = custom_waypoints

        # Lifecycle & stats
        self.setup_done = False
        self.kills = 0
        self.deaths = 0
        self.last_level = 1

        # Timing / throttling
        self.next_action_at = 0.0
        self.last_strike_at = 0.0
        self.last_facing_turn_at = 0.0
        self.last_visual_pick = None
        self.last_acquire_at = 0.0
        self.acquire_cooldown_until = 0.0
        self.last_food_at = -100.0
        self.last_esc_at = -100.0

        # Combat & loot tracking
        self.was_in_combat = False
        self.combat_last_thp: int | None = None
        self.combat_progress_at = 0.0
        self.loot_until = 0.0
        self.loot_idx = 0
        self.loot_cursor: tuple[int, int] | None = None
        self.loot_clicked = False
        self.bag_full_until = 0.0

        # Rest tracking
        self.resting = False

        # Engage tracking
        self.engage_started_at = 0.0
        self.engage_turns = 0
        self.engage_strikes = 0
        self.engage_nudges = 0
        self.engage_last_rclick_at = 0.0
        self.engage_last_pos: tuple[float, float] | None = None
        self.engage_stalls = 0

        # Target acquisition: back-off after give-ups, and where the pursued mob was last seen
        self.acquire_fails = 0
        self.last_target_bearing: float | None = None
        self.last_target_seen_at = -math.inf
        self.combat_hp_last: int | None = None
        # (x, y, ignore_until): a clicked nameplate that produced no hostile target
        self.ignored_pick: tuple[int, int, float] | None = None

        # Dialog guard
        self.dialog_repeats = 0
        self.dialog_window_start = 0.0

        # Death / corpse tracking
        self.last_alive_pos: tuple[float, float] | None = None
        self.death_pos: tuple[float, float] | None = None
        self.was_dead_or_ghost = False
        self.rez_attempts = 0

        # Quest turn-in tracking
        self.pickup_baseline = None
        self.travel_graph = travel_graph
        self.graph_trip = None
        self.graph_mission = None
        self.hunt_road = None
        self.hunt_road_step = 0
        self.pickup_site = 0
        self.pickup_arrived = False
        self.pickup_dialog_seen = False
        self.pickup_gained = 0
        self.pickup_views = 0
        self.pickup_points = []
        self.pickup_rotate = False
        self.pickup_cursor = None
        self.chapel_exit = None
        self.mission_seen = False
        self.turnin_started_at = 0.0
        self.turnin_cooldown_until = 0.0
        self.turnin_fails = 0
        self.turnin_quest_count = -1
        self.turnin_leg = 0
        self.turnin_gates: tuple[tuple[float, float], ...] = ()
        self.turnin_gate = 0
        self.turnin_door_point: tuple[float, float] | None = None
        self.turnin_leg_goal = 0
        self.turnin_door_trial = -1
        self.turnin_door_phase = "try"
        self.turnin_door_taps = 0
        self.turnin_door_best = math.inf
        self.turnin_door_short = 0
        self.turnin_door_pending = False
        self.turnin_shift_left: float | None = None  # yards of the sideways step still to walk
        self.turnin_door_base: tuple[float, float] | None = None
        self.turnin_door_side: tuple[float, float] = (0.0, 0.0)  # map units per yard to the left
        self.turnin_door_track: tuple[float, float] = (0.0, 0.0)  # way in, in yards: east, south
        self.turnin_walk_started = 0.0
        self.turnin_last_step = 0.0
        self.turnin_aim: tuple[float, float] | None = None   # map point of the last walk tap
        self.turnin_best_distance = math.inf
        self.turnin_looks = 0
        self.turnin_faced = False
        self.turnin_targeted = False
        self.turnin_probe_pending = False
        self.turnin_cursor: tuple[int, int] | None = None
        self.turnin_points: list[tuple[int, int]] = []
        self.turnin_scan_idx = 0
        self.turnin_clicked: list[tuple[int, int]] = []
        self.turnin_marker_tries = 0
        self.turnin_clicks = 0
        self.turnin_wait_until = 0.0
        self.turnin_wait_pos: tuple[float, float] | None = None
        self.turnin_clicked_at = 0.0

        # Navigation & stuck / detour avoidance tracking
        self.active_band_name = ""
        self.wp_index = 0
        self.road_index: int | None = None
        self.escape = VisualEscape(navigation_advisor, decision_endpoint)
        self.last_gps_heading: float | None = None
        self.last_gps_pos: tuple[float, float] | None = None

    def _click_cell(self, snap: LampSnapshot, cell_index: int) -> Command:
        x, y = snap.cell(cell_index)
        return Command(op="mouse_click", button="left", x=x, y=y)

    def _update_gps_heading(self, snap: LampSnapshot) -> None:
        if not snap.has_coords:
            return
        if self.last_gps_pos is not None:
            dx = snap.x - self.last_gps_pos[0]
            dy = snap.y - self.last_gps_pos[1]
            if math.hypot(dx, dy) >= 0.14:
                self.last_gps_heading = math.degrees(math.atan2(dx, -dy)) % 360.0
                self.last_gps_pos = (snap.x, snap.y)
        else:
            self.last_gps_pos = (snap.x, snap.y)

    def step(self, snap: LampSnapshot, frame: np.ndarray, now: float) -> StepResult:
        result = self._decide(snap, frame, now)
        goal = self.escape.goal
        if goal and result.state not in ("WAIT", "NAV_WAIT", "UNSTICK", goal[0]):
            self.escape.reset()
        return result

    def _decide(self, snap: LampSnapshot, frame: np.ndarray, now: float) -> StepResult:
        """Decide the next deterministic action(s) from one decoded visual frame."""
        h, w = frame.shape[:2]
        self._update_gps_heading(snap)

        if snap.v2_ready and snap.level > self.last_level:
            self.last_level = snap.level

        # Record last safe alive coordinates for corpse-run recovery
        if snap.has_coords and not snap.player_dead and not snap.player_ghost:
            self.last_alive_pos = (snap.x, snap.y)

        # 0. Goal check
        if snap.v2_ready and snap.level >= self.target_level and not snap.combat:
            return StepResult(
                state="DONE",
                reason=f"已达到目标等级 {snap.level} 级",
                commands=[Command(op="stop_all")],
                done=True,
            )

        if now < self.next_action_at:
            return StepResult(state="WAIT", reason="等待上一步动作生效")

        if not snap.has_live_hostile_target or snap.player_dead or snap.player_ghost:
            self.last_walk_y = None
            self.stalled_walks = 0
            self.pursuit_id = None

        # 1. Dead / Ghost recovery (must precede snap.ready check)
        if snap.player_dead or snap.player_ghost:
            return self._handle_death(snap, frame, now)
        if self.was_dead_or_ghost:
            self.was_dead_or_ghost = False
            self.death_pos = None
            self.rez_attempts = 0
            self.setup_done = False
            self.resting = True

        # 2. One-time client setup (autoInteract=1, nameplates ON, SetView(2))
        if not self.setup_done:
            self.setup_done = True
            self.next_action_at = now + 0.65
            return StepResult(
                state="SETUP",
                reason="初始化镜头(SetView 2)、开启点击移动与敌对姓名板",
                commands=[self._click_cell(snap, CommandCell.SETUP_VIEW)],
            )

        # 3. Open loot / quest / gossip dialog handling
        if snap.mode in (1, 2, 3):
            if self.pickup_arrived and snap.mode in (2, 3):
                self.pickup_dialog_seen = True
            if snap.mode == 2:
                # A quest panel opened, so reaching and clicking the NPC does work.
                self.turnin_fails = 0
            if now - self.dialog_window_start > 10.0:
                self.dialog_window_start = now
                self.dialog_repeats = 0
            self.dialog_repeats += 1
            max_rep = 3 if snap.mode == 1 else 6
            if self.dialog_repeats > max_rep:
                self.dialog_repeats = 0
                if snap.mode == 1:
                    self.bag_full_until = now + 90.0
                self.next_action_at = now + 0.5
                return StepResult(
                    state="DIALOG",
                    reason="背包可能已满或窗口无进展，关闭界面",
                    commands=[self._click_cell(snap, CommandCell.CLEAR_UI)],
                )
            self.next_action_at = now + 0.45
            labels = {1: "全部拾取", 2: "接取/交付任务", 3: "关闭无关对话"}
            return StepResult(
                state="DIALOG",
                reason=labels[snap.mode],
                commands=[self._click_cell(snap, snap.mode)],
            )

        # 4. Stray UI panel cleanup
        if snap.service_panel or snap.inventory_panel:
            if now - self.last_esc_at >= 1.2:
                self.last_esc_at = now
                self.next_action_at = now + 0.35
                return StepResult(
                    state="UI_RESET",
                    reason="关闭杂项面板",
                    commands=[Command(op="key_tap", key="ESC", hold_ms=70)],
                )
            return StepResult(state="UI_RESET", reason="等待面板关闭")

        if not snap.ready:
            return StepResult(state="WAIT", reason="等待施法或界面就绪")

        if (self.combat_role == "healer" and snap.party_heal_ready and snap.mode not in (10, 11)
                and snap.hp_pct >= 52):
            self.next_action_at = now + .8
            return StepResult("HEAL", "治疗范围内生命最低的队友，然后重新检查队伍状态",
                              [self._click_cell(snap, CommandCell.HEAL_PARTY)])

        # 5. COMBAT (highest priority while alive)
        if snap.combat:
            return self._handle_combat(snap, frame, now, w, h)

        # Transition: combat just ended -> trigger quick loot sweep (unless bags full)
        if self.was_in_combat:
            self.was_in_combat = False
            self.combat_last_thp = None
            self.combat_hp_last = None
            self.engage_started_at = 0.0
            self.engage_turns = 0
            self.engage_strikes = 0
            self.engage_nudges = 0
            if now < self.bag_full_until:
                self.kills += 1
                self.loot_until = 0.0
            else:
                self.loot_until = now + 2.2
            self.loot_idx = 0
            self.loot_cursor = None
            self.loot_clicked = False

        # 6. POST-COMBAT LOOT
        if now < self.loot_until:
            return self._handle_loot(snap, now, w, h)

        # 7. REST (out of combat HP recovery)
        if snap.hp_pct < self.rest_low_hp:
            self.resting = True
        if self.resting:
            if snap.hp_pct >= self.rest_high_hp:
                self.resting = False
            else:
                if snap.mode == 10:
                    self.next_action_at = now + .8
                    return StepResult("HEAL", f"脱战自疗，当前生命 {snap.hp_pct}%",
                                      [self._click_cell(snap, 10)])
                if snap.mode == 7 and now - self.last_food_at > 18.0:
                    self.last_food_at = now
                    self.next_action_at = now + 1.0
                    return StepResult(
                        state="REST",
                        reason=f"血量 {snap.hp_pct}%，进食恢复",
                        commands=[self._click_cell(snap, 7)],
                    )
                self.next_action_at = now + 0.6
                return StepResult(
                    state="REST",
                    reason=f"脱战回血中 ({snap.hp_pct}% -> {self.rest_high_hp}%)",
                )

        if (self.auto_turnin and not self.custom_waypoints and snap.has_coords
                and snap.zone_hash in (32560, 43052, 65130)
                and (not snap.any_quest_complete or snap.mission_code in _MISSION_ROUTES
                     or self.pickup_baseline is not None or self.chapel_exit is not None
                     or (self._in_chapel(snap) and now < self.turnin_cooldown_until))):
            hub_step = self._chapel_followup(snap, frame, now, w, h)
            if hub_step is not None:
                return hub_step
            if snap.mission_code in _MISSION_ROUTES:
                self.mission_seen = True
                title, points = _MISSION_ROUTES[snap.mission_code]
                pos = (snap.x, snap.y)
                if self.hunt_road is None:
                    # At the village exit the direct bearing to the spawns leads into a
                    # building. Retrace the observed entrance if restarting against its wall.
                    if 32.18 <= snap.x <= 32.58 and 65.00 <= snap.y <= 65.85:
                        trail = ((32.43, 65.40), (32.26, 65.57), (32.09, 65.98))
                        self.hunt_road = tuple(p for p in trail if p[1] > snap.y + .08)
                        if self.travel_graph is None:
                            self.hunt_road += ROAD_OUT_OF_DEATHKNELL[:2]
                    elif self.travel_graph is None and 31.4 <= snap.x <= 32.30 and 65.52 <= snap.y <= 66.60:
                        self.hunt_road = ROAD_OUT_OF_DEATHKNELL[:2]
                if self.hunt_road:
                    while self.hunt_road_step < len(self.hunt_road):
                        waypoint = self.hunt_road[self.hunt_road_step]
                        if math.dist(pos, waypoint) > .13:
                            return self._steer_to(*waypoint, snap, frame, now, state="QUEST_TRAVEL",
                                                  label=title + "，沿村道绕过房屋")
                        self.hunt_road_step += 1
                goal = min(points, key=lambda p: math.dist(pos, p))
                if self.travel_graph is not None and not snap.target_is_quest:
                    transit = self._graph_travel(snap, frame, now, title, goal)
                    if transit is not None:
                        return transit
                if math.dist(pos, goal) > 1.15 and not snap.target_is_quest:
                    return self._steer_to(*goal, snap, frame, now, state="QUEST_TRAVEL", label=title + "任务怪区域")
            elif snap.quest_count and (snap.mission_code == 15 or self.mission_seen):
                self.next_action_at = now + .5
                return StepResult("QUEST_WAIT", self._missing_route(snap))
            elif not snap.quest_count:
                self.mission_seen = False

        # 8. ENGAGE (already have a valid live hostile target)
        if snap.has_live_hostile_target and (
            self.custom_waypoints or snap.mission_code not in _MISSION_ROUTES or snap.target_is_quest
        ):
            self.last_visual_pick = None
            return self._handle_engage(snap, frame, now, w, h)
        self.engage_started_at = 0.0
        self.engage_turns = 0
        self.engage_strikes = 0
        self.engage_nudges = 0

        # 9. OPTIONAL QUEST TURN-IN (Deathknell hub when a quest is complete)
        band = self._select_band(snap)
        if (
            self.auto_turnin
            and snap.any_quest_complete and snap.mission_code not in _MISSION_ROUTES
            and band.turnin_point is not None
            and now >= self.turnin_cooldown_until
            and snap.has_coords
        ):
            if self.turnin_started_at != 0.0 and now - self.turnin_last_step > 3.0:
                # Fighting, looting or resting took over on the way: begin again from where the
                # character stands now instead of timing out an attempt that was only paused.
                self.turnin_started_at = 0.0
            res = self._handle_turnin(snap, frame, now, band.turnin_point, w, h, band.turnin_via)
            if res is not None:
                self.turnin_last_step = now
                return res
        else:
            self.turnin_started_at = 0.0

        # 10. PATROL & NAVIGATE
        return self._handle_patrol(snap, frame, now, band, w, h)

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------
    def _handle_death(self, snap: LampSnapshot, frame: np.ndarray, now: float) -> StepResult:
        if not self.was_dead_or_ghost:
            self.was_dead_or_ghost = True
            self.deaths += 1
            self.was_in_combat = False
            self.loot_until = 0.0
            self.rez_attempts = 0
            # Never treat the graveyard ghost spawn coordinates as the corpse position!
            if snap.has_corpse_coords:
                self.death_pos = (snap.corpse_x, snap.corpse_y)
            elif self.last_alive_pos is not None:
                self.death_pos = self.last_alive_pos
            elif snap.player_dead and snap.has_coords:
                self.death_pos = (snap.x, snap.y)
            else:
                self.death_pos = None

        # Always prefer exact GetCorpseMapPosition() once available from VisorField
        if snap.player_ghost and snap.has_corpse_coords:
            self.death_pos = (snap.corpse_x, snap.corpse_y)

        if snap.player_dead:
            self.next_action_at = now + 1.5
            return StepResult(
                state="DEAD",
                reason="角色阵亡，释放灵魂",
                commands=[self._click_cell(snap, CommandCell.RELEASE_OR_REZ)],
            )

        # Ghost: run back to exact corpse coordinates and retrieve corpse
        if self.death_pos is not None and snap.has_coords:
            tx, ty = self.death_pos
            dist = math.hypot(tx - snap.x, ty - snap.y)
            if dist <= 0.75:
                self.rez_attempts += 1
                if self.rez_attempts <= 3:
                    self.next_action_at = now + 1.4
                    return StepResult(
                        state="CORPSE_RUN",
                        reason=f"到达尸体附近 ({tx:.1f},{ty:.1f}, dist={dist:.2f})，尝试复活 ({self.rez_attempts}/3)",
                        commands=[self._click_cell(snap, CommandCell.RELEASE_OR_REZ)],
                    )
                # Slight micro-step in case corpse is just outside recovery radius
                self.rez_attempts = 0
                self.next_action_at = now + 0.7
                return StepResult(
                    state="CORPSE_RUN",
                    reason=f"复活未生效，微调走近尸体 ({tx:.1f},{ty:.1f})",
                    commands=[
                        Command(op="key_tap", key="RIGHT", hold_ms=180),
                        Command(op="key_tap", key="W", hold_ms=350),
                        self._click_cell(snap, CommandCell.RELEASE_OR_REZ),
                    ],
                )
            self.rez_attempts = 0
            return self._steer_to(
                tx, ty, snap, frame, now, state="CORPSE_RUN", label=f"跑尸->({tx:.1f},{ty:.1f})"
            )

        # Started as ghost before /reload (no corpse coords yet): try Spirit Healer / wait
        self.next_action_at = now + 2.0
        return StepResult(
            state="CORPSE_RUN",
            reason="启动时已是幽灵且未读到尸体坐标（请同步插件后 /reload，或手动跑尸复活一次）",
            commands=[self._click_cell(snap, CommandCell.RELEASE_OR_REZ)],
        )

    def _acquire_backoff(self) -> float:
        """How long to wait before asking the game for a target again.

        Each give-up in a row doubles it (2.5s -> 20s). The "nearest enemy" that could not
        be used a moment ago is the same one now; re-selecting it every other second spent
        a clear step or a full spin on it each time.
        """
        self.acquire_fails += 1
        return min(20.0, 2.5 * (2 ** min(self.acquire_fails - 1, 3)))

    def _handle_combat(
        self, snap: LampSnapshot, frame: np.ndarray, now: float, w: int, h: int
    ) -> StepResult:
        if not self.was_in_combat:
            self.acquire_fails = 0
            self.combat_hp_last = None
            self.holding_threat = False
            self.ignored_pick = None
        self.was_in_combat = True
        self.resting = False
        self.loot_until = 0.0

        if snap.mode in (10, 11):
            self.next_action_at = now + 0.8
            return StepResult(
                state="COMBAT",
                reason=f"生命 {snap.hp_pct}%，执行客户端确认可用的治疗或保命动作",
                commands=[self._click_cell(snap, snap.mode)],
            )

        if (self.combat_role in ("damage", "healer") and snap.threat_pct is not None
                and not snap.target_on_me and snap.has_live_hostile_target):
            if snap.threat_pct >= (80 if self.holding_threat else 90):
                self.holding_threat = True
                self.next_action_at = now + .6
                return StepResult("THREAT_HOLD", f"KTM 估计达到换目标阈值的 {snap.threat_pct}%，暂停输出",
                                  [self._click_cell(snap, CommandCell.HOLD_ATTACK)])
        self.holding_threat = False

        if not snap.has_live_hostile_target:
            self.next_action_at = now + 0.35
            return StepResult(
                state="COMBAT",
                reason="战斗中无有效目标，切换攻击者",
                commands=[self._click_cell(snap, CommandCell.ACQUIRE_ENEMY)],
            )

        # Track whether target HP is dropping
        if self.combat_last_thp is None or snap.target_hp_pct < self.combat_last_thp:
            self.combat_last_thp = snap.target_hp_pct
            self.combat_progress_at = now

        # Facing error -> immediate turn
        if snap.err_facing and now - self.last_facing_turn_at > 0.65:
            self.last_facing_turn_at = now
            self.next_action_at = now + 0.50
            return StepResult(
                state="COMBAT",
                reason="收到面朝错误提示，立即转身对准目标",
                commands=[
                    Command(op="key_tap", key="RIGHT", hold_ms=440),
                    self._click_cell(snap, CommandCell.STRIKE),
                ],
            )

        if snap.err_los:
            return self._visual_step(frame, now, ("COMBAT", self.pursuit_id), snap)

        # Out of melee range in COMBAT -> only approach a close mob (<=13 yd),
        # never chase a distant 40-yd mob away from the one fighting us!
        if snap.err_range or (snap.v2_ready and not snap.target_in_melee):
            approach = self._approach(frame, now, "COMBAT", snap=snap, max_yards=13.0)
            if approach:
                return approach
            # Seen moments ago and gone now: it broke away. A mob fleeing at low HP leaves
            # nameplate range within seconds, and pivoting on the spot never regains it, so
            # run after it along the bearing it was last seen at.
            if now - self.last_target_seen_at <= 6.0:
                commands = []
                bearing = self.last_target_bearing or 0.0
                if abs(bearing) > 10.0:
                    hold = min(240, max(45, round(1000 * abs(bearing) / self.scan.camera.turn_deg_s)))
                    commands.append(
                        Command(op="key_tap", key="RIGHT" if bearing > 0 else "LEFT", hold_ms=hold)
                    )
                commands.append(Command(op="key_tap", key="W", hold_ms=330))
                commands.append(self._click_cell(snap, CommandCell.STRIKE))
                self.next_action_at = now + 0.55
                return StepResult(
                    state="COMBAT",
                    reason="目标脱离视野，沿最后方位追击并保持攻击",
                    commands=commands,
                )
            # Out of follow range too: it got away. Nothing here can be hit, so stop turning;
            # only pick a new attacker if something is actually hitting us.
            if snap.v2_ready and not snap.target_in_follow:
                hurt = self.combat_hp_last is not None and snap.hp_pct < self.combat_hp_last
                self.combat_hp_last = snap.hp_pct
                self.next_action_at = now + 0.6
                if hurt:
                    return StepResult(
                        state="COMBAT",
                        reason="目标已逃远且正在受到攻击，切换攻击者",
                        commands=[self._click_cell(snap, CommandCell.ACQUIRE_ENEMY)],
                    )
                return StepResult(state="COMBAT", reason="目标已逃远，原地等待脱离战斗")
            self.next_action_at = now + 0.45
            return StepResult(
                state="COMBAT",
                reason="战斗中目标不在眼前，原地转向搜寻并保持攻击",
                commands=[
                    Command(op="key_tap", key="RIGHT", hold_ms=280),
                    self._click_cell(snap, CommandCell.STRIKE),
                ],
            )

        # Stagnation watchdog: target HP unchanged for 6.5s -> micro-adjust facing & strike
        if now - self.combat_progress_at > 6.5:
            self.combat_progress_at = now
            self.next_action_at = now + 0.55
            return StepResult(
                state="COMBAT",
                reason="目标血量长时间未降，微调朝向与距离",
                commands=[
                    Command(op="key_tap", key="RIGHT", hold_ms=300),
                    Command(op="key_tap", key="W", hold_ms=260),
                    self._click_cell(snap, CommandCell.STRIKE),
                ],
            )

        # Normal warrior melee strike cycle
        if now - self.last_strike_at >= 0.42:
            self.last_strike_at = now
            self.next_action_at = now + 0.35
            return StepResult(
                state="COMBAT",
                reason=f"近战输出 (我方{snap.hp_pct}% / 目标{snap.target_hp_pct}%)",
                commands=[self._click_cell(snap, CommandCell.STRIKE)],
            )
        return StepResult(state="COMBAT", reason="战斗平砍中")

    def _handle_loot(self, snap: LampSnapshot, now: float, w: int, h: int) -> StepResult:
        if snap.hover_corpse and self.loot_cursor is not None and not self.loot_clicked:
            self.loot_clicked = True
            self.kills += 1
            self.next_action_at = now + 0.55
            self.loot_until = now + 0.70
            return StepResult(
                state="LOOT",
                reason="悬停确认尸体，右键拾取",
                commands=[
                    Command(
                        op="mouse_click",
                        button="right",
                        x=self.loot_cursor[0],
                        y=self.loot_cursor[1],
                    )
                ],
            )

        offsets = (
            (0.50, 0.56),
            (0.46, 0.57),
            (0.54, 0.57),
            (0.50, 0.62),
            (0.45, 0.63),
            (0.55, 0.63),
            (0.50, 0.51),
        )
        if not self.loot_clicked and self.loot_idx < len(offsets):
            fx, fy = offsets[self.loot_idx]
            self.loot_idx += 1
            px, py = int(w * fx), int(h * fy)
            self.loot_cursor = (px, py)
            self.next_action_at = now + 0.16
            return StepResult(
                state="LOOT",
                reason=f"扫尸探测 ({self.loot_idx}/{len(offsets)})",
                commands=[Command(op="mouse_move", x=px, y=py)],
            )

        # Finish loot phase. No corpse confirmed means nothing died (e.g. the mob fled and
        # leashed): that is not a kill.
        self.loot_until = 0.0
        self.next_action_at = now + 0.25
        return StepResult(
            state="LOOT",
            reason=f"结束拾取 (累计击杀 {self.kills})" if self.loot_clicked else "未见尸体，结束拾取",
            commands=[self._click_cell(snap, CommandCell.CLEAR_UI)],
        )

    def _approach(
        self,
        frame,
        now,
        state,
        *,
        snap: LampSnapshot | None = None,
        max_yards: float | None = None,
    ):
        if snap is not None and self.escape.goal == (state, self.pursuit_id):
            self.escape.track(self.escape.goal, (snap.x, snap.y))
            if self.escape.blocked or self.escape.following:
                return self._visual_step(frame, now, self.escape.goal, snap)
        visible = self.scan.update(frame, now)
        if max_yards is not None:
            visible = [m for m in visible if m.yards is not None and m.yards <= max_yards]
        mob = next((m for m in visible if m.id == self.pursuit_id), None)
        if mob is None:
            self.pursuit_id = None
        if mob is None and visible:
            ring = detect_selection_ring(frame)
            if ring and ring[0] in ("hostile", "neutral"):
                h, w = frame.shape[:2]
                aligned = [m for m in visible if abs(m.x-ring[1]) < .06*w
                           and 0 <= ring[2]-m.y < .36*h]
                if len(aligned) == 1:
                    mob = aligned[0]
        if mob is None and visible:
            if len(visible) == 1:
                mob = visible[0]
            else:
                centered = [m for m in visible if abs(m.bearing) <= 22.0]
                if centered:
                    mob = min(
                        centered,
                        key=lambda m: (m.yards if m.yards is not None else math.inf, abs(m.bearing)),
                    )
        if mob is None:
            self.last_walk_y = None
            return None
        self.pursuit_id = mob.id
        self.last_target_bearing, self.last_target_seen_at = mob.bearing, now
        if abs(mob.bearing) > 10.0:
            key = "RIGHT" if mob.bearing > 0 else "LEFT"
            hold = min(240, max(45, round(1000 * abs(mob.bearing) / self.scan.camera.turn_deg_s)))
            self.scan.expected_turn = math.copysign(hold * self.scan.camera.turn_deg_s / 1000, mob.bearing)
            self.last_walk_y = None
        elif mob.eta is not None:
            y = mob.y / frame.shape[0]
            if self.last_walk_y is not None:
                self.stalled_walks = self.stalled_walks + 1 if y <= self.last_walk_y + .002 else 0
            self.last_walk_y = y
            if self.stalled_walks >= 2 and snap is not None:
                self.stalled_walks = 0
                self.last_walk_y = None
                return self._visual_step(frame, now, (state, mob.id), snap, failed_forward=True)
            key = "W"
            min_walk = 340 if (snap is not None and snap.err_range) else 260
            hold = min(650, max(min_walk, round(1000 * mob.eta)))
        else:
            return None
        self.next_action_at = now + hold / 1000 + .12
        estimate = "距离未知" if mob.eta is None else f"约 {mob.yards:.1f} 码，预计 {mob.eta:.2f} 秒到近战范围"
        return StepResult(state, f"目标 #{mob.id} 偏角 {mob.bearing:+.1f}°，{estimate}，{key} {hold}ms",
                          [Command(op="key_tap", key=key, hold_ms=hold)])

    def _handle_engage(
        self, snap: LampSnapshot, frame: np.ndarray, now: float, w: int, h: int
    ) -> StepResult:
        if self.engage_started_at == 0.0:
            self.engage_started_at = now
            self.engage_turns = 0
            self.engage_strikes = 0
            self.engage_nudges = 0
            self.engage_last_pos = None
            self.engage_stalls = 0

        # Filter out unsuitable or too-far targets immediately
        if snap.v2_ready and (not snap.target_suitable or not snap.target_in_follow):
            self.engage_started_at = 0.0
            self.engage_strikes = 0
            self.engage_nudges = 0
            self.acquire_cooldown_until = now + self._acquire_backoff()
            self.next_action_at = now + 0.25
            return StepResult(
                state="ENGAGE",
                reason="目标等级不合适或超出28码，放弃切换",
                commands=[self._click_cell(snap, CommandCell.CLEAR_UI)],
            )

        contacts = self.scan.update(frame, now)
        selected = next((mob for mob in contacts if mob.id == self.pursuit_id), None)
        if not snap.target_in_melee and now - self.last_pull_at < 2:
            self.next_action_at = now + .25
            return StepResult("PULL", "等待起手动作生效，核对战斗状态")
        if snap.mode == 9 and not snap.target_in_melee and now - self.last_pull_at >= 3:
            self.last_pull_at = now
            self.next_action_at = now + .8
            return StepResult("PULL", "目标已确认，使用射程内可用的起手技能",
                              [self._click_cell(snap, 9)])

        if (not snap.target_in_melee and len(contacts) > 1 and selected is not None
                and selected.yards is not None and approach_risks(selected, contacts, self.aggro_radius)):
            self.last_visual_pick = None
            self.acquire_cooldown_until = now + self._acquire_backoff()
            self.next_action_at = now + .6
            return StepResult("AVOID", "接近路线经过其他怪物，退回巡逻", [self._click_cell(snap, CommandCell.CLEAR_UI)])

        if self.escape.blocked and self.escape.goal == ("ENGAGE", self.pursuit_id):
            self.engage_started_at = now
        if now - self.engage_started_at > 9.0:
            self.engage_started_at = 0.0
            self.engage_strikes = 0
            self.engage_nudges = 0
            self.acquire_cooldown_until = now + self._acquire_backoff()
            self.next_action_at = now + 0.30
            return StepResult(
                state="ENGAGE",
                reason="接近目标超时，清空目标继续巡逻",
                commands=[self._click_cell(snap, CommandCell.CLEAR_UI)],
            )

        # Only strike in place if melee is reported AND we did not just get out-of-range
        # (CheckInteractDistance(3) is ~9.9 yd while melee swing is 5 yd).
        if snap.target_in_melee and not snap.err_range and self.engage_strikes < 1:
            self.scan.update(frame, now)
            self.engage_strikes += 1
            self.next_action_at = now + 0.45
            return StepResult(
                state="ENGAGE",
                reason="目标已在近战范围，发起攻击",
                commands=[self._click_cell(snap, CommandCell.STRIKE)],
            )

        # If we already tried striking once at duel range and still aren't in combat,
        # use native Click-to-Move right-click on the centered visible mob (autoInteract=1)
        # so the game client itself runs straight to exact 4.5 yd melee and swings.
        if (
            snap.auto_interact
            and (self.engage_strikes >= 1 or (snap.target_in_melee and snap.err_range))
            and now - self.engage_last_rclick_at >= 1.8
        ):
            visible = self.scan.update(frame, now)
            cand = next((m for m in visible if m.id == self.pursuit_id), None)
            if cand is None and len(visible) == 1:
                centered = [
                    m for m in visible if abs(m.bearing) <= 18.0 and (m.yards is None or m.yards <= 12.0)
                ]
                if centered:
                    cand = min(centered, key=lambda m: abs(m.bearing))
            if cand is not None and (cand.yards is None or cand.yards <= 12.0) and abs(cand.bearing) <= 18.0:
                self.engage_last_rclick_at = now
                self.engage_strikes = 0
                self.next_action_at = now + 0.85
                return StepResult(
                    state="ENGAGE",
                    reason=f"右键点击目标 #{cand.id} 触发自动贴近开怪",
                    commands=[Command(op="mouse_click", button="right", x=cand.x, y=cand.y)],
                )

        approach = None
        if len(contacts) <= 1 or selected is not None:
            approach = self._approach(frame, now, "ENGAGE", snap=snap)
        if approach:
            self.acquire_fails = 0
            if approach.commands and approach.commands[0].key == "W":
                # Detect getting pinned against a tree/fence during ENGAGE walk
                if snap.has_coords:
                    moved = math.inf if self.engage_last_pos is None else math.hypot(
                        snap.x - self.engage_last_pos[0], snap.y - self.engage_last_pos[1]
                    )
                    self.engage_stalls = self.engage_stalls + 1 if moved < 0.015 else 0
                    self.engage_last_pos = (snap.x, snap.y)
                    if self.engage_stalls >= 2:
                        self.engage_stalls = 0
                        return self._visual_step(frame, now, ("ENGAGE", self.pursuit_id), snap, failed_forward=True)
                self.engage_strikes = 0
                if not snap.v2_ready or snap.target_in_melee:
                    approach.commands.append(self._click_cell(snap, CommandCell.STRIKE))
            return approach

        # Target is within ~10 yd (duel range) but out of 5 yd melee and no marker visible:
        # step forward before spinning away!
        if (snap.target_in_melee or snap.err_range) and self.engage_nudges < 2:
            self.engage_nudges += 1
            self.engage_strikes = 0
            self.next_action_at = now + 0.50
            return StepResult(
                state="ENGAGE",
                reason=f"目标在近距未入5码，前压贴近 ({self.engage_nudges}/2)",
                commands=[
                    Command(op="key_tap", key="W", hold_ms=340),
                    self._click_cell(snap, CommandCell.STRIKE),
                ],
            )

        # The target frame survives outside nameplate range. Close on the
        # current target instead of sweeping the camera in search of a plate.
        if snap.err_facing and self.engage_turns == 0:
            self.engage_turns = 1
            self.next_action_at = now + 0.35
            return StepResult("ENGAGE", "纠正朝向并攻击当前目标", [
                Command(op="key_tap", key="RIGHT", hold_ms=180),
                self._click_cell(snap, CommandCell.STRIKE),
            ])
        if not snap.err_facing:
            self.engage_turns = 0
        self.next_action_at = now + 0.55
        return StepResult("ENGAGE", "接近并攻击当前目标", [
            Command(op="key_tap", key="W", hold_ms=500),
            self._click_cell(snap, CommandCell.STRIKE),
        ])

    def _handle_turnin(
        self,
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        turnin_point: tuple[float, float],
        w: int,
        h: int,
        approach=None,
    ) -> StepResult | None:
        """Walk up to the quest NPC and open its dialog.

        `approach(x, y)` names waypoints before `turnin_point`. Leg 0 walks to the open-air
        ones, leg 1 looks from the last of them, leg 2 walks in through the doorway and on to
        the NPC's map position, and leg 3 sweeps for the NPC within talking distance.
        """
        tx, ty = turnin_point
        to_npc = math.hypot(tx - snap.x, ty - snap.y)
        if self.turnin_started_at == 0.0:
            if snap.quest_count != self.turnin_quest_count:
                # Another quest became ready to hand in: it deserves fresh attempts.
                self.turnin_quest_count = snap.quest_count
                self.turnin_fails = 0
            waypoints = tuple(approach(snap.x, snap.y)) if approach is not None else ()
            # The last waypoint is the doorway; the ones before it are reached in the open.
            self.turnin_gates = waypoints[:-1]
            self.turnin_gate = 0
            self.turnin_door_point = waypoints[-1] if waypoints else None
            self.turnin_leg = 3 if to_npc <= TURN_IN_REACH else (0 if self.turnin_gates else 2)
            self.turnin_leg_goal = 0
            self._turnin_reset_door()
            self.turnin_started_at = now
            self.turnin_best_distance = math.inf
            self.turnin_looks = 0
            self.turnin_faced = False
            self.turnin_targeted = False
            self.turnin_probe_pending = False
            self.turnin_cursor = None
            self.turnin_points = []
            self.turnin_scan_idx = 0
            self.turnin_clicked = []
            self.turnin_marker_tries = 0
            self.turnin_wait_until = 0.0
            self.escape.reset()

        # Click-to-move runs to a clicked NPC by itself; a key press would cancel the run.
        if now < self.turnin_wait_until or self._turnin_arriving(snap, now):
            self.turnin_wait_pos = (snap.x, snap.y)
            self.next_action_at = now + 0.3
            return StepResult("TURNIN", "等待自动走近并打开任务面板")
        self.turnin_wait_pos = None

        if snap.hover_friendly and self.turnin_cursor is not None:
            px, py = self.turnin_cursor
            self.turnin_cursor = None
            self.turnin_clicked.append((px, py))
            self.turnin_wait_until = now + 3.0
            self.turnin_clicked_at = now
            self.next_action_at = now + 0.3
            return StepResult(
                state="TURNIN",
                reason="悬停确认友方NPC，右键交互",
                commands=[Command(op="mouse_click", button="right", x=px, y=py)],
            )

        if self.turnin_probe_pending:
            self.turnin_probe_pending = False
            kind = self._turnin_target_kind(snap)
            if kind == "self" and self.turnin_leg == 3:
                # "Nearest friend" came back with the player herself: no NPC is anywhere near
                # the recorded spot, and sweeping the screen for one only burns time.
                return self._give_up_turnin(now, "任务点附近没有友方NPC", quick=True)
            if kind != "npc" and self.turnin_leg == 1:
                self._turnin_enter_leg(2, now)  # nothing in range to click from here

        pos = (snap.x, snap.y)
        if self.turnin_leg == 0:
            gate = self.turnin_gates[self.turnin_gate]
            last = self.turnin_gate == len(self.turnin_gates) - 1
            distance = math.dist(gate, pos)
            if distance < self.turnin_best_distance - .12:
                self.turnin_best_distance = distance
                self.turnin_started_at = now
                self.turnin_looks = 0
            # The last one is the doorstep: arrive properly there, the way in starts from it.
            if distance > (0.1 if last else 0.2) and now - self.turnin_started_at > 28:
                return self._give_up_turnin(now, f"通往教堂的路点未到达，仍距 {distance:.2f}")
            if distance <= (0.1 if last else 0.2):
                self.turnin_gate += 1
                if self.turnin_gate < len(self.turnin_gates):
                    gate = self.turnin_gates[self.turnin_gate]
                    self.turnin_started_at, self.turnin_best_distance = now, math.dist(gate, pos)
                    self.turnin_looks = 0
                else:
                    self._turnin_enter_leg(1, now)
            if self.turnin_leg == 0:
                idle = now - self.turnin_started_at
                return self._turnin_walk(snap, frame, now, gate, "绕到教堂门前", idle)
        if self.turnin_leg >= 1 and now - self.turnin_started_at > 28:
            reached = self.turnin_leg == 3
            return self._give_up_turnin(
                now, "到了任务点却没点到任务NPC" if reached else "迟迟走不到任务NPC跟前"
            )
        if self.turnin_leg == 1:
            # Before the last stretch: look at the doorway and see what is in range.
            goal = self.turnin_door_point or turnin_point
            if not self.turnin_faced:
                facing = self._face_toward(*goal, snap, frame, now, state="TURNIN", label="面向任务NPC")
                if facing:
                    return facing
                self.turnin_faced = True
            if not self.turnin_targeted:
                return self._turnin_target(snap, now, "定位最近的友方NPC")
            if to_npc > TURN_IN_REACH:
                spotted = self._turnin_spot_npc(frame, now, w, h)
                if spotted:
                    return spotted
            self._turnin_enter_leg(2, now)
        if self.turnin_leg == 2:
            if to_npc > TURN_IN_REACH:
                # A "?" seen on the way in is the NPC itself: click-to-move then does the walking.
                spotted = self._turnin_spot_npc(frame, now, w, h)
                if spotted:
                    return spotted
                return self._turnin_walk_in(snap, frame, now, turnin_point, w, h)
            self._turnin_enter_leg(3, now)
        return self._turnin_sweep(snap, frame, now, turnin_point, w, h)

    def _turnin_reset_door(self) -> None:
        self.turnin_door_trial = -1
        self.turnin_door_phase = "try"
        self.turnin_door_taps = 0
        self.turnin_door_best = math.inf
        self.turnin_door_short = 0
        self.turnin_door_pending = False
        self.turnin_shift_left = None
        self.turnin_door_base = None
        self.turnin_door_side = (0.0, 0.0)
        self.turnin_door_track = (0.0, 0.0)

    def _turnin_door_line(self, point: tuple[float, float], yards: float) -> tuple[float, float]:
        """The point `yards` to the left of `point`, on a line parallel to the walled one."""
        side = self.turnin_door_side  # map units per yard, to the left of the way in
        return (point[0] + side[0] * yards, point[1] + side[1] * yards)

    def _turnin_along(self, pos: tuple[float, float]) -> float:
        """Yards gone along the walled line since the place it was found blocked."""
        base, (east, south) = self.turnin_door_base, self.turnin_door_track
        ypd_x, ypd_y = TIRISFAL_YARDS_PER_UNIT
        return (pos[0] - base[0]) * ypd_x * east + (pos[1] - base[1]) * ypd_y * south

    def _turnin_walk_in(
        self, snap: LampSnapshot, frame: np.ndarray, now: float,
        turnin_point: tuple[float, float], w: int, h: int,
    ) -> StepResult:
        """Walk the last stretch in, through the doorway if the route names one.

        Walled on that line, the doorway is simply not on it: try the parallel lines a few
        yards to either side, left first, instead of leaving the detour to the lane estimators,
        which on 2026-12-06 walked the character round the outside of the chapel to a dead tree.
        """
        if now - self.turnin_walk_started > 150:
            return self._give_up_turnin(now, "来回找门太久")
        goals = [p for p in (self.turnin_door_point, turnin_point) if p is not None]
        pos = (snap.x, snap.y)
        while True:
            goal = goals[self.turnin_leg_goal]
            last = self.turnin_leg_goal == len(goals) - 1
            beside = (self.turnin_door_phase == "try" and self.turnin_door_trial >= 0
                      and math.dist(self._turnin_line_aim(goal), pos) <= .035)
            if last or (math.dist(goal, pos) > 0.06 and not beside):
                break
            if last and math.dist(goal, pos) > TURN_IN_REACH:
                # Beside the quest point but walled off from it: no line ever gets closer.
                return self._give_up_turnin(now, "任务点旁边被挡住")
            self.turnin_leg_goal += 1
            self._turnin_reset_door()
            self.turnin_started_at = self.turnin_walk_started = now
        goal = goals[self.turnin_leg_goal]
        if self.turnin_leg_goal == len(goals) - 1 and math.dist(goal, pos) <= TURN_IN_REACH:
            self._turnin_enter_leg(3, now)
            return self._turnin_sweep(snap, frame, now, turnin_point, w, h)

        if self.turnin_door_trial >= 0 and self._turnin_along(pos) >= _DOOR_PAST_YARDS:
            # Past the wall on this line: the quest point is the aim again from here.
            self.turnin_door_trial = -1
            self.turnin_door_best, self.turnin_door_short = math.inf, 0
        shifting = self.turnin_door_phase == "shift"
        aim = (self._turnin_door_line(self.turnin_door_base, _DOOR_SEARCH[self.turnin_door_trial])
               if shifting else self._turnin_line_aim(goal))
        distance = math.dist(aim, pos)

        if self.turnin_door_pending:
            # A walking step was taken since the last look at the map: judge it. One reading
            # on its own says nothing: the coordinates come in steps of 0.024 units, and late.
            self.turnin_door_pending = False
            if distance <= self.turnin_door_best - .03:
                self.turnin_door_best = distance
                self.turnin_door_short = 0
                self.turnin_started_at = now
            else:
                self.turnin_door_short += 1
            # Three readings without a step closer: a step shown twice over (one reading
            # late) never reaches that.
            walled = self.turnin_door_short >= 3
            if shifting:
                if walled or distance <= .035 or self.turnin_door_taps >= 9:
                    self._turnin_end_shift(now)
            elif walled:
                if self.turnin_door_trial < 0:
                    self.turnin_door_trial = 0
                    self._turnin_door_blocked_at(pos, goal)
                else:
                    self.turnin_door_trial += 1
                if self.turnin_door_trial >= len(_DOOR_SEARCH):
                    return self._give_up_turnin(now, "沿墙两侧都没找到进门的地方")
                self.turnin_door_phase, self.turnin_door_taps = "shift", 0
                self.turnin_door_best, self.turnin_door_short = math.inf, 0
                self.turnin_shift_left = None
                self.turnin_started_at = now

        if (self.turnin_door_phase == "shift" and self.turnin_shift_left is not None
                and self.turnin_shift_left <= 0.0):
            self._turnin_end_shift(now)
        if self.turnin_door_phase == "shift":
            # Step that many yards to the left of the blocked line, then try again. What is
            # left of that step is counted in walking, not read off the map: the map may still
            # show the step before, and one step too many crosses a narrow doorway.
            line = self._turnin_door_line(self.turnin_door_base, _DOOR_SEARCH[self.turnin_door_trial])
            if self.turnin_shift_left is None:
                ypd_x, ypd_y = TIRISFAL_YARDS_PER_UNIT
                self.turnin_shift_left = math.hypot(
                    (line[0] - pos[0]) * ypd_x, (line[1] - pos[1]) * ypd_y
                )
            facing = self._face_toward(*line, snap, frame, now, state="TURNIN", label="横移找门")
            if facing:
                return facing
            step = min(330.0, max(80.0, self.turnin_shift_left / 7.0 * 1000.0))
            self.turnin_shift_left -= step / 1000.0 * 7.0
            self.turnin_door_taps += 1
            self.turnin_door_pending = True
            self.turnin_aim = line
            self.next_action_at = now + step / 1000.0 + 0.22
            return StepResult(
                "TURNIN", f"被墙挡住，横移找门 ({self.turnin_door_trial + 1}/{len(_DOOR_SEARCH)})",
                [Command(op="key_tap", key="W", hold_ms=int(step))],
            )
        aim = self._turnin_line_aim(goal)
        facing = self._face_toward(*aim, snap, frame, now, state="TURNIN", label="进门走向任务NPC")
        if facing:
            return facing
        self.turnin_door_taps += 1
        self.turnin_door_pending = True
        self.turnin_aim = aim
        self.next_action_at = now + 0.58
        return StepResult(
            "TURNIN", f"进门走向任务NPC 前进 -> ({goal[0]:.1f},{goal[1]:.1f}) 距 {math.dist(goal, pos):.2f}",
            [Command(op="key_tap", key="W", hold_ms=360)],
        )

    def _turnin_line_aim(self, goal: tuple[float, float]) -> tuple[float, float]:
        """The point walked towards on the line being tried: the goal, moved as the line is."""
        if self.turnin_door_trial >= 0:
            return self._turnin_door_line(goal, _DOOR_SEARCH[self.turnin_door_trial])
        return goal

    def _turnin_end_shift(self, now: float) -> None:
        """The sideways step is over: the next walking steps are judged as a try on the line."""
        self.turnin_door_phase, self.turnin_door_taps = "try", 0
        self.turnin_door_best, self.turnin_door_short = math.inf, 0
        self.turnin_started_at = now

    def _turnin_door_blocked_at(
        self, pos: tuple[float, float], goal: tuple[float, float]
    ) -> None:
        """The straight line to `goal` is walled at `pos`: note the place and the line."""
        ypd_x, ypd_y = TIRISFAL_YARDS_PER_UNIT
        east, south = (goal[0] - pos[0]) * ypd_x, (goal[1] - pos[1]) * ypd_y
        span = math.hypot(east, south)
        if span < 1.0:
            east, south, span = 0.0, ypd_y, ypd_y  # standing on the goal: call the way in "south"
        self.turnin_door_base = pos
        self.turnin_door_track = (east / span, south / span)  # one yard of way in: east, south
        # Map units per yard to the left of the way in.
        self.turnin_door_side = (south / span / ypd_x, -east / span / ypd_y)

    def _turnin_enter_leg(self, leg: int, now: float) -> None:
        self.turnin_leg = leg
        self.turnin_started_at = now
        self.turnin_best_distance = math.inf
        self.turnin_looks = 0
        self.turnin_faced = False
        self.turnin_targeted = False
        self.turnin_points = []
        self.turnin_scan_idx = 0
        if leg == 2:
            self.turnin_leg_goal = 0
            self._turnin_reset_door()
            self.escape.reset()
        self.turnin_walk_started = now

    def _turnin_arriving(self, snap: LampSnapshot, now: float) -> bool:
        """Click-to-move is still carrying the character towards the NPC that was clicked.

        The NPC may be 30 yd off when first seen through a doorway, a longer run than the
        three seconds waited for a panel; the run goes on while the map position still changes.
        """
        last = self.turnin_wait_pos
        return (last is not None and now < self.turnin_clicked_at + 8.0
                and math.dist(last, (snap.x, snap.y)) >= 0.012)

    def _turnin_target(self, snap: LampSnapshot, now: float, label: str) -> StepResult:
        self.turnin_targeted = True
        self.turnin_probe_pending = True
        self.next_action_at = now + 0.25
        return StepResult("TURNIN", label, [self._click_cell(snap, CommandCell.TARGET_FRIEND)])

    @staticmethod
    def _turnin_target_kind(snap: LampSnapshot) -> str:
        """"npc", "self" or "none": what a "nearest friend" click left targeted."""
        if not snap.v2_ready or snap.target_level <= 0:
            return "none"
        if (not snap.target_attackable and snap.target_level == snap.level
                and snap.target_hp_pct == snap.hp_pct):
            return "self"
        return "npc"

    def _turnin_walk(self, snap, frame, now, goal, label: str, idle: float) -> StepResult:
        result = self._steer_to(*goal, snap, frame, now, state="TURNIN", label=label)
        if result.commands and result.commands[0].key == "W":
            self.turnin_aim = tuple(self.escape.goal[1:]) if self.escape.goal else goal
        if (result.state == "NAV_WAIT" and self.turnin_looks < 2
                and idle >= (self.turnin_looks + 1) * 6):
            key, duration = (("LEFT", 180), ("RIGHT", 360))[self.turnin_looks]
            self.turnin_looks += 1
            # A new camera angle invalidates pending advice tied to the previous frame.
            self.escape.request_goal = None
            self.next_action_at = now + duration / 1000 + .3
            return StepResult("TURNIN", "通路不明，原地转向重新观察",
                              [Command(op="key_tap", key=key, hold_ms=duration)])
        return result

    @staticmethod
    def _turnin_hover_points(frame, w: int, h: int, *, grid: bool = True, wide: bool = False) -> list[tuple[int, int]]:
        """Cursor positions that may land on the quest NPC, most promising first."""
        points: list[tuple[int, int]] = []
        floor = int(h * .72)  # lower than this is ground next to the character's own feet
        for kind, px, py in candidates(frame):
            # The "?" floats above the NPC's head, so the cursor walks down from it. One down
            # by the avatar is a cart or a lantern: the 19:48 run hovered the same spot a
            # dozen times under two of them without ever finding an NPC.
            if kind != "quest" or (not wide and abs(px - w * .5) > w * .22) or py > h * .68:
                continue
            if any(abs(px - qx) < 24 and abs(py - qy) < 60 for qx, qy in points):
                continue
            for drop in (.0, .04, .08, .13, .18):
                point = (px, min(floor, py + int(h * drop)))
                if not points or points[-1] != point:
                    points.append(point)
        if grid:
            points.extend((int(w * fx), int(h * fy)) for fx, fy in _TURN_IN_GRID)
        return points

    def _turnin_hover(self, now: float, label: str) -> StepResult | None:
        """Move the cursor to the next point of the list not already right-clicked from here."""
        while self.turnin_scan_idx < len(self.turnin_points):
            px, py = self.turnin_points[self.turnin_scan_idx]
            self.turnin_scan_idx += 1
            if any(math.dist(p, (px, py)) < 24 for p in self.turnin_clicked):
                continue
            self.turnin_cursor = (px, py)
            self.next_action_at = now + 0.20
            return StepResult(
                "TURNIN", f"{label} ({px},{py})", [Command(op="mouse_move", x=px, y=py)]
            )
        return None

    def _turnin_spot_npc(self, frame, now: float, w: int, h: int) -> StepResult | None:
        """Hover a golden "?" seen while walking; the next step clicks it once it is an NPC."""
        if self.turnin_marker_tries >= 6:
            return None
        if self.turnin_scan_idx >= len(self.turnin_points):
            self.turnin_points = self._turnin_hover_points(frame, w, h, grid=False)
            self.turnin_scan_idx = 0
        step = self._turnin_hover(now, "悬停任务标记") if self.turnin_points else None
        if step:
            self.turnin_marker_tries += 1
        return step

    def _turnin_sweep(
        self, snap: LampSnapshot, frame: np.ndarray, now: float,
        turnin_point: tuple[float, float], w: int, h: int,
    ) -> StepResult:
        """Within talking distance of the NPC's map position: find the NPC on screen."""
        if not self.turnin_faced:
            # Look at the quest point once, before the sweep. The sweep needs its own small
            # turns to look around, so facing again after each of them only rocked in place.
            facing = self._face_toward(*turnin_point, snap, frame, now, state="TURNIN", label="面向任务NPC")
            if facing:
                return facing
            self.turnin_faced = True
        if not self.turnin_targeted:
            return self._turnin_target(snap, now, "定位最近友方NPC")
        if not self.turnin_points:
            self.turnin_points = self._turnin_hover_points(frame, w, h)
            self.turnin_scan_idx = 0
        step = self._turnin_hover(now, "扫寻任务NPC")
        if step:
            return step
        # Looked everywhere from this angle: turn a little and start over.
        self.turnin_points, self.turnin_clicked = [], []
        self.next_action_at = now + 0.40
        return StepResult(
            "TURNIN", "小幅转向寻找任务NPC", [Command(op="key_tap", key="RIGHT", hold_ms=300)]
        )

    def _give_up_turnin(self, now: float, why: str, *, quick: bool = False) -> StepResult:
        """Drop this attempt and stay away longer each time it comes to nothing.

        A quest stays "complete" until it is handed in, so a flat cooldown kept walking the
        bot back to the same fruitless spot every three minutes.
        """
        self.turnin_started_at = 0.0
        self.turnin_fails += 1
        wait = min(1800.0, (600.0 if quick else 300.0) * 2 ** min(self.turnin_fails - 1, 3))
        self.turnin_cooldown_until = now + wait
        self.escape.reset()
        self.next_action_at = now + 0.5
        return StepResult("TURNIN", f"{why}，先去打怪，{wait / 60:.0f} 分钟后再来交任务")

    def _graph_travel(self, snap, frame, now, title, goal):
        graph = self.travel_graph
        pos = (snap.x, snap.y)
        if self.graph_trip is None or self.graph_mission != snap.mission_code:
            if math.dist(pos, goal) <= 1.15:
                return None
            start = graph.nearest_node(*pos)
            end = graph.nearest_node(*goal)
            if (start is None or end is None or math.dist(pos, (start.x, start.y)) > .65
                    or math.dist(goal, (end.x, end.y)) > 1.15):
                return StepResult("NAV_WAIT", f"{title}，当前位置或任务区域缺少邻近路点")
            self.graph_trip = RouteProgress(graph.route_ids(start.id, end.id), graph.route_ids,
                                            radius=.13, progress_delta=.04, stall_seconds=12)
            self.graph_mission = snap.mission_code
        trip = self.graph_trip
        def distance(node_id):
            node = graph.nodes[node_id]
            return math.dist(pos, (node.x, node.y))
        target = trip.observe(distance, now)
        if trip.unreachable:
            return StepResult("NAV_WAIT", f"{title}，路网没有可达路线，已排除 {len(trip.blocked)} 段")
        if target is None:
            self.graph_trip = None
            return None
        node = graph.nodes[target]
        return self._steer_to(node.x, node.y, snap, frame, now, state="QUEST_TRAVEL",
                              label=f"{title}，路点 {target}，已排除 {len(trip.blocked)} 段")

    @staticmethod
    def _in_chapel(snap):
        return 30.50 <= snap.x <= 31.32 and 65.97 <= snap.y <= 66.49

    def _chapel_followup(self, snap, frame, now, w, h):
        indoors = self._in_chapel(snap)
        if self.pickup_baseline is None and indoors and self.chapel_exit is None:
            self.pickup_baseline = snap.quest_count
            self.pickup_site = 0
            self.graph_trip = None
            self.hunt_road = None
            self.hunt_road_step = 0
            self._reset_pickup_view()

        if self.pickup_baseline is not None and self.chapel_exit is None:
            name, goal = _QUEST_GIVERS[self.pickup_site]
            if snap.quest_count != self.pickup_baseline:
                gained = snap.quest_count > self.pickup_baseline
                self.pickup_gained += max(0, snap.quest_count - self.pickup_baseline)
                self.pickup_baseline = snap.quest_count
                self.pickup_cursor = None
                self.pickup_points.clear()
                self.pickup_rotate = False
                if gained:
                    task = _MISSION_ROUTES.get(snap.mission_code)
                    return StepResult("QUEST_ACCEPT", f"任务数增至 {snap.quest_count}，继续检查{name}和其他NPC"
                                      + (f"，当前打怪任务：{task[0]}" if task else ""))
            if not self.pickup_arrived:
                if math.dist((snap.x, snap.y), goal) > .16:
                    return self._steer_to(*goal, snap, frame, now, state="QUEST_PICKUP", label=f"走近{name}")
                self.pickup_arrived = True
            if self.pickup_cursor is not None and snap.hover_friendly:
                x, y = self.pickup_cursor
                self.pickup_cursor = None
                self.pickup_points = [p for p in self.pickup_points if math.dist(p, (x, y)) >= 24]
                self.next_action_at = now + 1.2
                return StepResult("QUEST_PICKUP", f"检查{name}附近的友方NPC任务",
                                  [Command(op="mouse_click", button="right", x=x, y=y)])
            if not self.pickup_points and not self.pickup_rotate:
                self.pickup_points = self._turnin_hover_points(frame, w, h, grid=self.pickup_views == 0, wide=True)
                self.pickup_rotate = True
            if self.pickup_points:
                self.pickup_cursor = self.pickup_points.pop(0)
                x, y = self.pickup_cursor
                self.next_action_at = now + .20
                return StepResult("QUEST_PICKUP", f"在{name}附近悬停核对任务NPC",
                                  [Command(op="mouse_move", x=x, y=y)])
            self.pickup_cursor = None
            self.pickup_rotate = False
            self.pickup_views += 1
            if self.pickup_views < 8:
                self.next_action_at = now + .6
                return StepResult("QUEST_PICKUP", f"在{name}附近转向检查其他任务标记",
                                  [Command(op="key_tap", key="RIGHT", hold_ms=250)])
            evidence = '已打开对话' if self.pickup_dialog_seen else '未确认打开对话'
            gained = self.pickup_gained
            self.pickup_site += 1
            self._reset_pickup_view()
            if self.pickup_site == FIRST_OUTDOOR_VISIT:
                self.chapel_exit = 0
            elif self.pickup_site == len(_QUEST_GIVERS):
                self.pickup_baseline = None
            return StepResult("QUEST_PICKUP", f"已检查{name}附近，{evidence}，期间新增 {gained} 个任务，当前 {snap.quest_count} 个")

        if self.chapel_exit is None and snap.quest_count and (
            indoors or (31.32 < snap.x <= 31.55 and abs(snap.y - 66.23) < .20)
        ):
            self.chapel_exit = 0 if indoors else 1
        if self.chapel_exit is not None:
            while self.chapel_exit < len(_CHAPEL_EXIT):
                goal = _CHAPEL_EXIT[self.chapel_exit]
                if math.dist((snap.x, snap.y), goal) > .09:
                    return self._steer_to(*goal, snap, frame, now, state="CHAPEL_EXIT",
                                          label=("走向东侧门洞", "走下门外台阶", "走到教堂外")[self.chapel_exit])
                self.chapel_exit += 1
            if self.pickup_baseline is not None:
                self.chapel_exit = None
                return StepResult("CHAPEL_EXIT", "已到室外，继续检查门外任务NPC")
            if snap.mission_code not in _MISSION_ROUTES:
                self.next_action_at = now + 1
                return StepResult("QUEST_WAIT", self._missing_route(snap))
            self.chapel_exit = None
        return None

    def _reset_pickup_view(self):
        self.pickup_arrived = False
        self.pickup_dialog_seen = False
        self.pickup_gained = 0
        self.pickup_views = 0
        self.pickup_cursor = None
        self.pickup_points.clear()
        self.pickup_rotate = False

    @staticmethod
    def _missing_route(snap):
        if snap.mission_code is None:
            return "任务目标行未读到，请确认新版 VisorField 已加载"
        return "任务日志未匹配到已配置的打怪路线，任务名见游戏聊天栏 VisorField 提示"

    def _select_band(self, snap: LampSnapshot) -> RouteBand:
        if self.custom_waypoints:
            return RouteBand(
                name="custom_route",
                min_level=1,
                max_level=60,
                waypoints=self.custom_waypoints,
                turnin_point=None,
                in_deathknell=False,
            )
        band = band_for_level(snap.level if snap.v2_ready else self.last_level)
        if snap.mission_code in _MISSION_ROUTES:
            title, points = _MISSION_ROUTES[snap.mission_code]
            return RouteBand(title, 1, 60, points, band.turnin_point, band.turnin_via)
        return band

    def _handle_patrol(
        self, snap: LampSnapshot, frame: np.ndarray, now: float, band: RouteBand, w: int, h: int
    ) -> StepResult:
        # Check if we need to exit Deathknell via East Gate road first
        in_transit = False
        if (
            snap.has_coords
            and not band.in_deathknell
            and not self.custom_waypoints
            and is_in_deathknell_box(snap.x, snap.y)
        ):
            in_transit = True
            if self.road_index is None:
                self.road_index = nearest_index(ROAD_OUT_OF_DEATHKNELL, snap.x, snap.y)
            tx, ty = ROAD_OUT_OF_DEATHKNELL[self.road_index]
            if math.hypot(tx - snap.x, ty - snap.y) <= 0.9:
                if self.road_index + 1 < len(ROAD_OUT_OF_DEATHKNELL):
                    self.road_index += 1
                    tx, ty = ROAD_OUT_OF_DEATHKNELL[self.road_index]
                else:
                    self.road_index = None
                    in_transit = False
        else:
            self.road_index = None

        # Opportunistically acquire nearby mobs while patrolling (not on transit road).
        # A nameplate on screen is always fair game; the cooldown only paces the game's
        # own "nearest enemy" below, which keeps handing back the same unusable target.
        if self.escape.goal and self.escape.goal[0] == "PATROL" and self.escape.origin is not None:
            self.escape.track(self.escape.goal, (snap.x, snap.y))
        if not in_transit and not self.escape.blocked:
            visible = self.scan.update(frame, now)
            if self.last_visual_pick is not None and now - self.last_acquire_at < 1.1:
                return StepResult("SCAN", "等待游戏确认点选目标")
            if visible and now - self.last_acquire_at >= 1.1 and self.ignored_pick is not None:
                if now >= self.ignored_pick[2]:
                    self.ignored_pick = None
                else:
                    # A plate that was clicked and yielded no hostile target is no mob to
                    # fight (a neutral NPC): clicking it again every other second stalls patrol.
                    ix, iy, _ = self.ignored_pick
                    visible = [m for m in visible if abs(m.x - ix) > 40 or abs(m.y - iy) > 40]
            if visible and now - self.last_acquire_at >= 1.1:
                candidates = [m for m in visible if len(self.scan.visible) == 1 or
                              (m.yards is not None and not approach_risks(m, self.scan.visible, self.aggro_radius))]
                if not candidates:
                    return self._avoid_contacts(snap, frame, now, self.scan.visible)
                mob = min(candidates, key=lambda m: (m.yards if m.yards is not None else math.inf, abs(m.bearing)))
                if mob.id == self.last_visual_pick:
                    self.last_visual_pick = None
                    self.acquire_cooldown_until = now + 2.2
                    self.last_acquire_at = now
                    self.ignored_pick = (mob.x, mob.y, now + 15.0)
                    return StepResult("SCAN", "画面点选未确认，尝试游戏内选敌",
                                      [self._click_cell(snap, CommandCell.ACQUIRE_ENEMY)])
                self.last_visual_pick = mob.id
                self.pursuit_id = mob.id
                self.last_acquire_at = now
                self.next_action_at = now + 0.25
                return StepResult(
                    state="SCAN",
                    reason=f"视野内发现 {len(visible)} 个候选，点选目标 #{mob.id}",
                    commands=[Command(op="mouse_click", button="left", x=mob.x, y=mob.y)],
                )
            if now >= self.acquire_cooldown_until and now - self.last_acquire_at >= 2.2:
                self.last_acquire_at = now
                self.next_action_at = now + 0.22
                return StepResult(
                    state="SCAN",
                    reason="周期扫描附近可打目标",
                    commands=[self._click_cell(snap, CommandCell.ACQUIRE_ENEMY)],
                )

        if in_transit:
            tx, ty = ROAD_OUT_OF_DEATHKNELL[self.road_index or 0]
            return self._steer_to(
                tx, ty, snap, frame, now, state="TRANSIT", label="沿东门大路出丧钟镇"
            )

        # Normal band patrol
        if self.active_band_name != band.name:
            self.active_band_name = band.name
            self.wp_index = (
                nearest_index(band.waypoints, snap.x, snap.y) if snap.has_coords else 0
            )

        tx, ty = band.waypoints[self.wp_index]
        if snap.has_coords and math.hypot(tx - snap.x, ty - snap.y) <= 0.9:
            self.wp_index = (self.wp_index + 1) % len(band.waypoints)
            tx, ty = band.waypoints[self.wp_index]

        if not snap.has_coords:
            self.next_action_at = now + 0.6
            return StepResult(
                state="PATROL",
                reason="等待地图坐标同步，缓步巡逻",
                commands=[Command(op="key_tap", key="W", hold_ms=400)],
            )

        return self._steer_to(
            tx,
            ty,
            snap,
            frame,
            now,
            state="PATROL",
            label=f"{band.name}[{self.wp_index}]",
        )

    def _visual_step(self, frame, now, goal, snap, *, failed_forward=False):
        pos = (snap.x, snap.y)
        self.escape.track(goal, pos)
        self.escape.blocked = True
        if failed_forward:
            self.escape.failures["W"] = 2
            self.escape.last_key = "W"
            self.escape.obstacle_pos = pos
        key, reason = self.escape.choose(frame, goal, now)
        if key is None:
            self.next_action_at = now + .6
            return StepResult("NAV_WAIT", reason)
        self.escape.sent(key, pos)
        self.next_action_at = now + .78
        return StepResult("UNSTICK", f"{reason}，试走 {key} 后核对位移",
                          [Command(op="key_tap", key=key, hold_ms=500)])

    def _face_toward(
        self,
        tx: float,
        ty: float,
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        *,
        state: str,
        label: str,
    ) -> StepResult | None:
        """Turn in place toward (tx, ty); None once the heading error is inside the dead band."""
        target_bearing = bearing_deg(snap.x, snap.y, tx, ty)
        cur_heading = read_minimap_facing(frame)
        if cur_heading is None:
            cur_heading = self.last_gps_heading
        if cur_heading is None:
            return None
        err = angle_diff_deg(cur_heading, target_bearing)
        if abs(err) <= 16.0:
            return None
        key = "RIGHT" if err > 0 else "LEFT"
        hold_ms = int(min(380, max(65, abs(err) / 180.0 * 860.0)))
        self.next_action_at = now + hold_ms / 1000.0 + 0.14
        return StepResult(
            state=state,
            reason=f"{label} 转向至 ({tx:.1f},{ty:.1f}) 偏差 {err:+.0f}°",
            commands=[Command(op="key_tap", key=key, hold_ms=hold_ms)],
        )

    def _avoid_contacts(self, snap, frame, now, contacts):
        pos = snap.x, snap.y
        if now >= self.avoid_retry_at or (self.avoid_origin is not None and math.dist(pos, self.avoid_origin) > .12):
            self.failed_dodges.clear()
        if self.avoid_origin is not None and self.avoid_key is not None:
            if math.dist(pos, self.avoid_origin) < .035:
                self.failed_dodges.add(self.avoid_key)
                self.avoid_retry_at = now + 5
            else:
                self.failed_dodges.clear()
        self.avoid_key = None
        self.avoid_origin = pos
        lanes = ground_lanes(frame)
        self.next_action_at = now + .65
        for key in sorted(("Q", "E"), key=lanes.get, reverse=True):
            offset = -5 if key == "Q" else 5
            if (key not in self.failed_dodges and lanes[key] >= .72
                    and not crossing_risks(contacts, (offset, 0), self.aggro_radius)):
                self.avoid_key = key
                return StepResult("AVOID", f"正前方有引怪风险，沿可见地面 {key} 绕开后核对位移",
                                  [Command(op="key_tap", key=key, hold_ms=390)])
        return StepResult("AVOID", "前方有引怪风险，两侧缺少已确认通路，等待怪物移动")

    def _steer_to(
        self,
        tx: float,
        ty: float,
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        *,
        state: str,
        label: str,
    ) -> StepResult:
        pos = (snap.x, snap.y)
        goal = (state, tx, ty)
        self.escape.track(goal, pos)
        if self.escape.blocked or self.escape.following:
            return self._visual_step(frame, now, goal, snap)
        facing = self._face_toward(tx, ty, snap, frame, now, state=state, label=label)
        if facing:
            return facing

        dist = math.hypot(tx - snap.x, ty - snap.y)
        if state in ("TRANSIT", "QUEST_TRAVEL", "PATROL"):
            contacts = self.scan.update(frame, now)
            if self.ignored_pick and now < self.ignored_pick[2]:
                ix, iy, _ = self.ignored_pick
                contacts = [m for m in contacts if abs(m.x - ix) > 40 or abs(m.y - iy) > 40]
            if crossing_risks(contacts, (0, 7), self.aggro_radius):
                return self._avoid_contacts(snap, frame, now, contacts)
            self.avoid_key = self.avoid_origin = None
            self.failed_dodges.clear()
        walk_ms = 520 if dist > 2.0 else 360
        self.escape.sent('W', pos)
        self.next_action_at = now + walk_ms / 1000.0 + 0.22
        return StepResult(
            state=state,
            reason=f"{label} 前进 -> ({tx:.1f},{ty:.1f}) 距 {dist:.2f}",
            commands=[Command(op="key_tap", key="W", hold_ms=walk_ms)],
        )
