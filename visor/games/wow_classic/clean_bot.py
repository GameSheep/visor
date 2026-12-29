"""Clean, zero-bloat deterministic WoW 1.12 bot built on a recorded NavGraph.

Architecture principles:
- 100% pure visual (VisorField pixel strip + minimap/nameplates). Zero memory reads.
- Zero VLM / NAV_WAIT blocking: navigation follows human-recorded walkable graph edges
  via A* with smooth continuous-W steering (no stop-and-go wall bashing).
- Strictly layered modes so each capability can be verified independently:
    * walk  : pure graph navigation test (zero combat)
    * grind : outdoor graph patrol + combat + loot + rest + graph corpse-run
    * quest : grind + deterministic NPC turn-in/pickup at recorded 'npc' graph nodes
- Emits backend-agnostic `visor.protocol.Command` objects (PC & J1900+RP2040 identical).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import os
import time

import numpy as np

from visor.protocol import Command
from visor.decision.effect_budget import EffectBudget
from visor.decision.feedback import Feedback
from visor.decision.horizon import Horizon
from visor.decision.skill_memory import ControlWindow, SkillMemory
from visor.decision.continuity import Continuity
from visor.decision.discovery import Discovery
from visor.decision.itinerary import Gate, Itinerary, Leg, WorkOrder
from visor.decision.recovery_search import Option, RecoverySearch

from .combat_pacing import CombatPacing
from .box_search import BoxSearch, Pickup, sample_box, visual_matches
from .camera_io import compute_playfield_motion
from .experience_coach import (
    ExperienceMemory,
    ExperienceRecipe,
    ProgressAnomaly,
    ProgressMonitor,
    QUEST_SPATIAL_KINDS,
    QuestAccessMemory,
    QuestSpatialJournal,
    VisualObjective,
    WoWLLMCoach,
    build_portable_recipe,
    project_visual_objective,
)
from .transfer_memory import PORTABLE_POLICIES, policy_key
from .indoor_slam import IndoorMinimapSLAM
from .input_watch import WALK_RENEW_S
from .lamp_state import (
    CommandCell,
    LampSnapshot,
    QuestMarker,
    detect_combat_green_nameplates,
    detect_enemy_nameplates,
    dim_hostile_bars,
    dim_neutral_bars,
    detect_quest_markers,
    read_minimap_facing,
    frame_measurements,
    read_minimap_objective_bearing,
    reward_advanced,
)
from .local_map import LocalOccupancyGrid
from .minimap_quests import MinimapQuestScan, detect_minimap_quest_pins
from .nav_graph import NavGraph, NavNode
from .passability import PassabilityMap
from .terrain_motion import TerrainMotion
from .quest_navigation import CampSweep, SpiderTrail, GhostProgress, east_passage, ghost_route, box_candidates, FieldAttempts, Entrance, IndoorTrail, Passage, QuestTravel, WallView
from .tirisfal_route import MISSION_ROUTES, DEATHKNELL_CHAPEL_STAIRS, DEATHKNELL_CHAPEL_DOORWAY
from .tirisfal_route import (
    TIRISFAL_YARDS_PER_UNIT,
    ZoneScaleCalibrator,
    angle_diff_deg,
    bearing_yards_deg,
    deathknell_chapel_gates,
    dist_yards,
)
from .field_yield import FieldYield, DELIVERY, Sample
from .quest_state import QuestState, TURNINS
from .quest_strategy import HUNT_KEYS, rank, RotationEvidence
from .minimap_nav import MinimapNavScan, OutdoorMinimapNavigator
from .screen_state import detect_screen_context
from .visual_depth import AsyncDepth3DEngine, Depth3DScan
from .visual_flow import FlowObstacleScan, OpticalFlow3DEngine
from .visual_fusion import fuse_visual_corridor
from .visual_learner import SectorTraversabilityModel
from .visual_memory import (
    VisualFingerprint,
    VisualSceneMemory,
    compute_scene_fingerprint,
    compute_target_fingerprint,
    fingerprint_similarity,
)
from .visual_obstacle import (
    CUE_LABELS_ZH,
    SECTOR_ANGLES_DEG,
    VisualCorridorScan,
    detect_loot_popup_slots,
    detect_loot_sparkle_clusters,
    scan_doorway_opening,
    scan_forward_corridor,
    scan_indoor_minimap,
)
from .visual_structure import (
    TRANSFERABLE_STRUCTURAL_KINDS,
    StructuralSignature,
    extract_structural_signature,
)

_ORIG_SCAN_FORWARD_CORRIDOR = scan_forward_corridor


@dataclass
class BotStep:
    state: str
    reason: str
    commands: list[Command] = field(default_factory=list)
    done: bool = False
    tick_hint: float = 0.09  # adaptive tick rate (tibiaeye pattern): 0.06 combat / 0.09 nav / 0.18 idle
    recovery: str | None = None


@dataclass(frozen=True)
class DialogSession:
    mode: int
    quest_count: int
    reward_seq: int | None
    stage: str | None
    zone: int


@dataclass
class VLMDirective:
    """High-priority executable spatial directive issued asynchronously by the VLM brain."""

    directive_id: str
    kind: str  # enter_doorway | circle_building | scan_interior | climb_stairs | descend_stairs | approach_npc | exit_building | avoid_terrain | road_explore | exit_door | quest_area | quest_npc
    description: str
    hypothesis: str
    compass_bearing_deg: float
    rel_deg: float
    dist_yd: float
    target_x: float
    target_y: float
    source_x: float
    source_y: float
    source_heading_deg: float | None
    created_at: float
    expires_at: float
    floor_hint: str = "unknown"
    is_indoor: bool | None = None
    scan_dir: int = 1
    scan_steps_remaining: int = 0
    scope: str = "quest"  # "quest" | "world"
    priority: int = 130
    request_tag: str = "quest_nav"
    heading_relative: bool = False
    start_pos: tuple[float, float] | None = None
    last_pos: tuple[float, float] | None = None
    last_move_at: float = 0.0
    walk_started_at: float = 0.0
    nudged: bool = False
    replan_dispatched: bool = False
    steps_done: int = 0


# A quest that still wants kills outranks "this road looks walkable" (the VLM answers that at 60),
# but never outranks a real '!' beacon (105) or an escape detour (115).
QUEST_OBJ_PRIORITY = 80
# Cold-start search: the first ring we sweep around wherever we happened to be when the objective
# appeared, how far it grows while a ring comes back empty, and how far it may grow at all.
QUEST_SEARCH_RING_YD = 30.0
QUEST_SEARCH_GROW = 1.7
QUEST_SEARCH_MAX_YD = 300.0
# How long the objective counter may sit still before the current spot is declared empty.
QUEST_STALL_S = 45.0
# A goal we had to abandon for reachability reasons (stuck in a pocket, blocked, unreachable slope)
# must not be re-proposed straight away: the VLM and the quest sweep both answer "go there" again,
# the body walks back into the same pocket, and the run spends ten minutes bouncing. Every dropped
# spot is repelled for this long, and anything within this many yards of it counts as the same spot.
GOAL_DROP_REPEL_S = 120.0
GOAL_DROP_REPEL_YD = 35.0
# Never ban these: a quest NPC is the game's own '?' marker, not somebody's guess about where to
# go, and refusing to walk to it stalls the whole quest chain.
GOAL_DROP_REPEL_EXEMPT_KINDS = ("quest_npc",)
# How long a visual goal owns the body before an EQUALLY valuable verdict may replace it. Every
# `road_explore` scores 80 and every `mob_camp` scores 80, so with `>=` as the test each fresh
# look swapped the goal for another one 30 yd away: 2026-12-12 13:5x replaced it 3 times in 89 s
# and the distance-to-goal read 12 -> 44 -> 27 -> 8 yd, which is a body walking in circles.
GOAL_COMMIT_S = 8.0
# Corpse-run fast block detection: while the ghost is driving straight at the current pass
# with W held, a 0.6 s window with < 1.2 yd of net displacement means the body is pushed
# against something (real ghost speed is ~9 yd/s, so 0.6 s normally covers 5+ yd) -- react
# at once instead of waiting for the old 8 s progress cadence. Repeated stalls that do not
# leave the same spot pause the run (corpse_stalled) instead of circling forever.
GHOST_PIN_WINDOW_S = 0.6
GHOST_PIN_MIN_YD = 1.2
GHOST_PIN_MAX_FAILS = 4


BOX_SPOTS = ((32.90, 63.90), (33.16, 63.90), (33.16, 63.50),
             (32.70, 63.50), (32.47, 63.90), (32.75, 64.23))
# Search anchors only. The addon must confirm the exact current objective
# before interacting. The cemetery south of town is not Marla's grave.
HUNT_SPOTS = {
    "skeleton": MISSION_ROUTES[2][1],
    # Start on the western shelf. A confirmed kill unlocks a local sweep.
    "scarlet": ((35.85,68.25), (35.78,68.80), (35.72,67.76),
                (36.12,68.68), (36.10,67.99)),
    # Search the western approaches to Meven's tent, never walk to the spawn itself.
    "messenger": ((36.20,68.50), (36.24,68.74), (36.23,68.26)),
    "fipps": ((36.67, 61.67), (36.48, 61.79), (36.82, 61.52)),
    "young_spider": ((29.7, 58.5), (28.9, 59.5), (28.2, 59.8), (27.7, 59.6), (28.3, 57.4)),
    "night_spider": ((26.25, 59.66), (24.48, 59.71), (23.97, 60.61), (23.41, 58.93)),
}
FIELD_PURPOSE = {
    "skeleton": "断骨骷髅 · 搜索任务怪",
    "messenger": "十字军信使 · 搜索迈文·考加尔，拾取血色十字军文件",
    "scarlet": "血色十字军 · 沿已清理区域搜索臂章",
    "boxes": "捡破烂 · 搜索装备箱",
    "fipps": "玛拉的遗愿 · 在东北营地找塞缪尔·菲普斯并拾取遗骸",
    "grave": "玛拉的遗愿 · 已有遗骸，前往教堂北侧找玛拉的坟墓",
    "young_spider": "夜行蜘蛛洞穴 · 洞外搜索小夜行蜘蛛",
    "night_spider": "夜行蜘蛛洞穴 · 从洞口向内搜索夜行蜘蛛",
}
GRAVE_VIEWS = ((31.20, 65.20), (31.08, 65.10), (31.32, 65.10))
# West door of the repair shop. The 14:30 run entered through
# (32.23,66.30), but the outdoor minimap appeared on the threshold.
SHOP_INSIDE = (32.30, 66.32)
SHOP_OUTSIDE = (32.11, 66.32)
SHOP_CORNER = (32.11, 66.02)


def in_repair_shop(pos):
    return 32.22 <= pos[0] <= 32.51 and 66.16 <= pos[1] <= 66.54


CHAPEL_ENTRY = Entrance(DEATHKNELL_CHAPEL_STAIRS, DEATHKNELL_CHAPEL_DOORWAY)
RECEIVERS = {1: "npc_sarvis", 2: "npc_saltain", 3: "npc_arren", 4: "npc_elreth"}

@dataclass
class PackFlank:
    side: int
    rejected: bool = False
    reposition: bool = False
    last: tuple | None = None
    distance: float = 0.
    stalls: int = 0
    reversals: int = 0
    looks: int = 0


@dataclass
class CampWatch:
    flank: PackFlank | None = None
    dense_at: float | None = None
    aim_error: float | None = None
    aim_at: float = 0.
    aim_turns: int = 0
    aim_misses: int = 0
    conflict_since: float | None = None
    flank_search_until: float = 0.
    tab_tries: int = 0
    range_probes: int = 0
    scan_at: float = 0.
    rotate_at: float = 0.
    view: int = 0
    steps: int = 0
    approach_start: tuple | None = None
    blocked_until: float = 0.
    strike_since: float | None = None
    nudged: bool = False
    corrections: int = 0
    sent_seq: int | None = None
    received: bool = False
    stall_streak: int = 0

    risk_until: dict = field(default_factory=dict)
    visited: dict = field(default_factory=dict)
    last_report: tuple | None = None
    def clear_aim(self):
        self.aim_error = None
        self.aim_turns = self.aim_misses = 0

    def clear_approach(self):
        self.clear_aim()
        self.conflict_since = None
        self.approach_start = self.strike_since = self.sent_seq = None
        self.nudged = self.received = False
        self.steps = self.corrections = 0



def isolated_plates(plates):
    """Reject stacked bars and closer bodies along the approach, including non-quest mobs."""
    def clear(p, other):
        gap = abs(p["cx"] - other["cx"])
        scale = max(p["bw"], other["bw"])
        # A dim neighbour on the same screen row can be standing beside
        # the selected unit even when the bars don't overlap (19:52 run).
        if ((p.get("dim") or other.get("dim")) and gap < 4.2*scale
                and abs(p["cy"]-other["cy"]) < .55*scale):
            return False
        if gap < 1.8 * scale:
            return False
        between = other["err"] * p["err"] >= 0 and abs(other["err"]) < abs(p["err"])
        return not (between and other["bw"] >= .8 * p["bw"])

    return sorted((p for p in plates if all(p is q or clear(p,q) for q in plates)),
                  key=lambda p: (-p["near"], abs(p["err"])))


class CleanBot:
    """Deterministic NavGraph + Combat/Loot/CorpseRun controller (~400 lines, zero bloat)."""

    def __init__(
        self,
        graph: NavGraph | None = None,
        *,
        grid: LocalOccupancyGrid | None = None,
        experiences: ExperienceMemory | None = None,
        coach: WoWLLMCoach | None = None,
        mode: str = "grind",  # "walk" | "grind" | "quest"
        target_level: int = 10,
        rest_low_hp: int = 72,
        rest_high_hp: int = 92,
        goto_npc: str | None = None,
        goto_xy: tuple[float, float] | None = None,
        vision_first: bool = False,
        visual_memory: VisualSceneMemory | None = None,
        corridor_model: SectorTraversabilityModel | None = None,
        minimap_nav: OutdoorMinimapNavigator | None = None,
        flow_engine: OpticalFlow3DEngine | None = None,
        depth_engine: AsyncDepth3DEngine | None = None,
    ) -> None:
        if mode not in ("walk", "grind", "quest"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.graph = graph if graph is not None else NavGraph()
        self.grid = grid if grid is not None else LocalOccupancyGrid()
        # Protect all known doorway nodes in the graph so brushing a doorframe can NEVER seal an exit!
        for _nd in self.graph.nodes.values():
            _tag = (_nd.tag or "").lower()
            if "door" in _tag or "stairs" in _tag or _tag.startswith("chapel_"):
                self.grid.protect_point(_nd.x, _nd.y)
        self.experiences = experiences if experiences is not None else ExperienceMemory()
        self.coach = (
            coach
            if coach is not None
            else WoWLLMCoach(base_url="", api_key="", backlog_path=None)
        )
        self.progress_monitor = ProgressMonitor()
        self.mode = mode
        self.target_level = max(2, int(target_level))
        self.rest_low_hp = rest_low_hp
        self.rest_high_hp = rest_high_hp
        self.goto_npc = goto_npc
        self.goto_xy = goto_xy
        self.vision_first = bool(vision_first)
        self.visual_memory = visual_memory if visual_memory is not None else VisualSceneMemory()
        self.corridor_model = (
            corridor_model if corridor_model is not None else SectorTraversabilityModel()
        )
        self.minimap_nav = (
            minimap_nav if minimap_nav is not None else OutdoorMinimapNavigator()
        )
        self.flow_engine = (
            flow_engine if flow_engine is not None else OpticalFlow3DEngine()
        )
        self.depth_engine = depth_engine
        self.last_minimap_scan: MinimapNavScan | None = None
        self.last_minimap_nav_at = -100.0
        self.last_flow_scan: FlowObstacleScan | None = None
        self.last_flow_at = -100.0
        self.last_depth_scan: Depth3DScan | None = None
        self.last_depth_at = -100.0

        # Stats & lifecycle
        self.setup_done = False
        self.last_setup_at = -100.0
        self.kills = 0
        self.last_xp_sample: tuple[int, int] | None = None
        self.last_combat_credits: int | None = None
        self.last_reward_seq: int | None = None
        self.quest_state = QuestState()
        self.quest_select_after = 0.
        self.quest_reselect_attempts = 0
        self.unmapped_key = None
        self.unmapped_stage = None
        self.probe_deadline = 0.
        self.probe_start_dist = 0.0
        self.ghost_replans = 0
        self.spider_trail = SpiderTrail()
        self.indoor_trail = IndoorTrail()
        self.indoor_search = False
        self.indoor_replan_count = 0
        self.indoor_sample = None
        self.exit_history = []
        self.turn_outlier = None
        self.heading_recovery = None
        self.box_search = BoxSearch()
        self.box_spots = list(BOX_SPOTS)
        self.field_attempts = FieldAttempts()
        self.field_index = None
        self.field_scan_at = 0.0
        self.field_cursor = None
        self.field_candidates = []
        self.field_probe = 0
        self.field_remaining = None
        self.field_view = 0
        self.exit_attempts = 0
        self.exit_last_passed = None
        self.exit_outdoor_ticks = 0
        self.entry_retries = 0
        self.stair_crossing_until = 0.0
        self.quest_route: list[NavNode] = []
        self.quest_travel = QuestTravel()
        self.hop_trial: tuple[int, str, tuple[float, float], float, float] | None = None
        self.slope_trial: tuple[int, str, tuple[float, float], str, float] | None = None
        self.terrain_trial: tuple[int, str, tuple[float, float], str] | None = None
        self.passage = Passage()
        self.quest_scout_sent_at = None
        self.quest_search_index = 0
        self.pickup_hubs = None
        self.quest_retry_at = 0.0
        self.pickup_retry_at = 0.0
        self.last_opener_at = -100.0
        self.active_turnin = 0
        self.turnin_started_at = 0.0
        self.outcome_events: list[dict] = []
        self.search = RecoverySearch()
        self.continuity = Continuity()
        self.discovery = Discovery()
        self.learned = SkillMemory()
        self.control_window = None
        self.itinerary = Itinerary()
        self.conditions = Feedback()
        self.horizon = Horizon()
        self.service_keys = ()
        self.goal_review_at = 0.
        self.supply_trip = None
        self.supply_estimate = 0.
        self.recheck_object = None
        self.work_order = None
        self.receipt = None
        self.receipt_at = 0.
        self.handoff = None
        self.handoff_action_id = None
        self.next_route_check = 0.
        self.discovery_cursor = self.discovery_enemy = None
        self.discovery_scan_at = 0.
        self.survey_arrived = None
        self.probe_trial = self.turn_trial = None
        self.probe_origin = None
        self.probe_heading = None
        self.probe_after = 0.
        self.effects = {
            "reroute": EffectBudget(2, 0),  # QuestTravel owns the 12s observation window.
            "resurrect": EffectBudget(2, 2.0),
            "close_panel": EffectBudget(2, 1.2),
        }
        self.quest_last_reached: NavNode | None = None
        self.quest_backtracked = False
        self.deaths = 0
        self.last_level = 1
        self.last_mission_code: int | None = None
        # Objective-driven steering: when vision has no goal, the quest itself supplies the
        # heading (kill objective -> the field we learned/are searching, /vf wp -> that exact
        # spot). `mission_anchor_retry_at` throttles re-anchoring after we already arrived, so
        # arriving does not loop "arrive -> re-create -> arrive".
        self.mission_anchor_at = -100.0
        self.mission_anchor_retry_at = -100.0
        self.mission_anchor_code: int | None = None
        # Quest progress bookkeeping. `quest_remaining` is the addon's real "still to do" number, so
        # we can tell a mob field that is still feeding us kills from one we already cleared — the
        # difference between playing the quest and playing whack-a-mole in the same polygon forever.
        self.quest_rem_seen: int | None = None
        self.quest_rem_changed_at = -100.0
        self.quest_rem_code: tuple | None = None
        # Learned spawn cells: quest identity -> {cell(x,y) -> hits}. Filled by watching where
        # `quest_remaining` actually dropped. This is the ONLY place the bot learns "where this
        # quest's mobs live" -- there is no per-quest coordinate table anywhere in the controller,
        # because a table can only ever cover the handful of quests somebody typed in by hand.
        self.quest_spawn_cells: dict[int, dict[tuple[float, float], float]] = {}
        self.quest_spawn_cooling: dict[tuple[float, float], float] = {}
        # cell -> time until which no goal may point there (see GOAL_DROP_REPEL_S)
        self.dropped_spots: dict[tuple[float, float], float] = {}
        self.last_goal_installed_at = 0.0
        self.quest_cells_saved = 0
        # Generic area search, one entry per quest identity:
        #   {"ox","oy" (origin), "r" (ring radius yd), "i" (which of 8 bearings is next)}
        # Used only when nothing has been learned yet: sweep a ring, grow it while it stays
        # empty, and let the first real objective drop re-centre it. Works for any quest.
        self.quest_search: dict[int, dict[str, float]] = {}
        # Global bearing phase, so two different cold starts do not both walk due east.
        self.quest_sweep_deg = 0.0
        # Last spot where a kill actually paid XP, and when the sweep last re-centred on one.
        # Quest counters only drop for quest-tagged mobs; any XP credit still proves live mobs
        # are reachable at that spot, which is what the unmapped-objective sweep needs to know.
        self.last_combat_kill_pos: tuple[float, float] | None = None
        self.last_combat_kill_at = -1e9
        self.unmapped_kill_used_at = -1e9

        # Continuous-W walking state
        self.w_held = False
        self.w_refresh_at = 0.0
        self.next_action_at = 0.0

        # Graph & local-occupancy A* path state
        self.path: list[NavNode] = []
        self.local_subpath: list[tuple[float, float]] = []
        self.local_goal_id: tuple[float, float] | None = None
        self.patrol_targets: list[int] = []
        self.patrol_cursor = 0
        self.blocked_graph_nodes: set[int] = set()
        self.wall_contacts: list[tuple[int, int]] = []
        self.wall_normal = 0.0
        self.wall_tangent: float | None = None
        self.wall_bypass_origin: tuple[float, float] | None = None
        self.last_wall_contact_at = -100.0
        self.wp_wall_hits: dict[int, int] = {}
        self.last_nav_pos: tuple[float, float] | None = None
        self.last_nav_check_at = 0.0
        self.last_nav_heading: float | None = None
        self.est_heading: float | None = None
        self.est_heading_at = -100.0
        # 180 deg/s is confirmed by the 2026-12-11 telemetry: 386 taps held 89.2 s produced
        # 15191 deg of absolute rotation -> 170 deg/s. The wobble is NOT a rate error (net heading
        # only moved 1634 deg: 90% of the rotation cancelled itself out).
        self.turn_samples = []
        self.turn_alias = None
        self.turn_rate_dps = 180.0  # self-calibrated EMA from real minimap heading deltas
        self.pending_turn_cal: tuple[float, str, int, float] | None = None
        # Rotation (ms) issued since the arrow last changed, and its signed net direction. Paired
        # with the next real arrow delta to learn deg/s without contaminating it with prediction.
        self.turn_hold_ms = 0
        self.turn_hold_net = 0
        self.last_hop_cell: tuple[int, int] | None = None
        self.last_hop_at = -100.0
        self.last_motion_gray: np.ndarray | None = None
        self.macro_stuck_pos: tuple[float, float] | None = None
        self.macro_stuck_goal: tuple[float, float] | None = None
        self.macro_stuck_best_dist: float = float("inf")
        self.macro_stuck_at = 0.0
        self.last_nav_step_at = -100.0
        self.unstick_side = 1
        # Real-time OpenCV proactive obstacle & corridor steering state
        self.last_visual_scan: VisualCorridorScan | None = None
        self.visual_block_streak = 0
        self.visual_steer_side = 0
        self.visual_steer_offset_deg = 0.0
        self.visual_steer_until = 0.0
        # Decision trace for post-mortem review: every gate that shaped this tick's command,
        # with the numbers that made it pass or fail ("why did it walk / turn / not fight").
        self.trace: list[dict] = []
        self.trace_cap = 14
        self.trace_dropped = 0
        self.last_goal_drop: dict | None = None
        self.visual_avoid_cooldown_until = 0.0
        self.visual_dead_end_hits = 0
        self.visual_dead_end_at = -100.0
        self.visual_avoids = 0
        # Turn-commitment / settle guard. A key_tap physically needs hold_ms to finish rotating, and
        # the minimap heading lags the body by ~1 frame. Issuing the next (often opposite) turn while
        # the previous one was still in flight made the bot pirouette in place: the 2026-12-09 23:00
        # run turned 2485 deg in 49 s (7 full circles) for 37 yd of net progress. Never stack taps,
        # never reverse side inside the commit window.
        self.turn_busy_until = 0.0
        self.turn_commit_side = 0
        self.turn_commit_until = 0.0
        # The minimap arrow does NOT show the new facing for a while after a tap: measured lag
        # from command to first visible heading change is 0.60 s median / 1.63 s p90, and only 16%
        # of taps show up within 0.35 s. Deciding on that stale arrow is what made the body stack
        # 3-4 same-direction taps and then over-rotate -- the "left-right wobble". Until this
        # deadline we steer on the dead-reckoned `est_heading` instead of the lagging arrow.
        self.turn_predicted_until = 0.0
        self.turn_anchor_hdg: float | None = None
        self.turn_dropped = 0
        self.wp_visual_blocks = 0
        self.wp_visual_best_dist = float("inf")
        self.recent_speed_yps = 0.0
        # WALL-PUSH GUARD. `last_nav_pos` gets cleared by every `_stop_walk` / big-correction tick,
        # so with VISUAL_AVOID firing every 60 ms its 0.75 s window never elapsed and the bot
        # happily pressed W into a closed door (2026-12-10 18:0x: Pos frozen at 32.84,71.43 with
        # Spd 0.7 for the whole run). This probe is sampled on its own clock and never reset.
        self.move_probe_pos: tuple[float, float] | None = None
        self.move_probe_at = 0.0
        self.last_move_at = 0.0
        self.push_stall_windows = 0
        self.wall_push_escapes = 0
        # While a turn has been refused (or the body is still rotating) we must NOT keep holding W:
        # that is precisely how the bot ground itself into a wall.
        self.w_block_until = 0.0
        self.slope_slip_streak = 0
        self.slope_slip_pos: tuple[float, float] | None = None
        self.slope_climb_side = 1
        # MACRO ANTI-STUCK SUPERVISOR. Every per-frame reflex above (avoid / detour / wall push)
        # is stateless with respect to FAILURE: a blocked frame just re-issues the same +-45 deg
        # skirt, and the detour heading is re-anchored to the goal on every tick, so any bigger
        # escape turn is overwritten 60 ms later. 2026-12-10 18:49-18:50: 100 s inside a ~1 unit
        # rock pocket, 178 VISION_DETOUR ticks, 2.5 yd of net displacement, 0 kills. This guard
        # measures NET progress on its own clock and escalates turn size (see `_stuck_guard`).
        self.stuck_anchor_pos: tuple[float, float] | None = None
        self.stuck_active_s = 0.0
        self.stuck_last_seen_at = -100.0
        self.stuck_level_applied = 0
        self.stuck_escapes = 0
        # Timestamps of every escape, kept ACROSS anchor resets. The ladder is indexed by a
        # per-anchor clock, so a rung-1 escape that fails resets the clock and the body enters
        # rung 1 again -- forever. 2026-12-12 13:5x: rung 1 fired at 13:54:53, 13:55:03 and
        # 13:55:26 (30/60/100 deg turns) and the run ended without ever reaching rung 3, the only
        # rung that stops walking, backs out with S and gives up the goal pulling it back in.
        self.escape_hist: list[float] = []
        self.stuck_best_net_yd = 0.0
        # Seconds the centre playfield has been visually frozen (<2.0 frame diff). Sliding up a
        # slope keeps the GPS drifting, so coordinates alone cannot prove "blocked" -- a static
        # picture is the honest signal (see `_stuck_guard`).
        self.stuck_frozen_s = 0.0
        self.escape_until = 0.0
        self.escape_deg = 0.0
        # World-anchored passability memory. The forward scanner sees +-44 deg from half a yard
        # away -- one yard wide -- so it cannot see the gate beside the fence, and it remembers
        # nothing between frames. 2026-12-12 09:0x: 710 steps, 15772 deg of turning and 1.4 yd of
        # net progress inside a 1.2 x 1.7 yd pocket, because every single decision was re-derived
        # from a fresh frame taken in a freshly rotated body. This map keeps what the camera and
        # the failed walks already proved, in WORLD bearings (see passability.py).
        self.passmap = PassabilityMap()
        self.terrain = TerrainMotion(self.grid.aspect)
        # The bearing an escape committed to, so the NEXT escape can record it as a failed side.
        self.escape_bearing_world: float | None = None
        self.escape_started_at = -100.0
        # Coordinate-truth pin sensor: where the body was when W went down, and when. Client speed
        # is not evidence (it reports 5.7-6.8 yd/s while the body is grinding into a slope); net
        # displacement while W is held is. See the sensor at the top of `_stuck_guard`.
        self.pin_pos: tuple[float, float] | None = None
        self.pin_at = -100.0
        self.hop_cell_streak = 0
        # cell -> how many times a jump was already wasted against the geometry in it
        self.hop_cell_attempts: dict[tuple[int, int], int] = {}
        self.vision_route_planned_at = -100.0
        self.turn_spin_streak = 0
        self.indoor_sweep_steps = 0
        self.indoor_exit_active = False
        self.indoor_blocked_headings: list[tuple[float, float]] = []
        self.indoor_slam = IndoorMinimapSLAM(aspect=self.grid.aspect)
        self.indoor_slam_last_visited = 0
        # No-progress breaker for the indoor 2D SLAM (see `_handle_indoor_door_exit`).
        # Unexplored outdoor fog looks exactly like an indoor black void, so the extractor can be
        # fooled; this makes the worst case a ~6s detour instead of minutes of hunting a doorway
        # that does not exist. Blacklisted spots are never re-entered for a while.
        self.indoor_probe_origin: tuple[float, float] | None = None
        self.indoor_probe_at = 0.0
        self.indoor_probe_best_yd = 0.0
        self.indoor_cal_pos: tuple[float, float] | None = None
        self.indoor_cal_at = 0.0
        self.indoor_cal_wait_since = 0.0
        self.indoor_cal_turns = 0
        self.indoor_turn_lock: tuple[float, float, tuple[float, float]] | None = None
        self.indoor_blocked_spots: list[tuple[float, float, float]] = []
        self.indoor_false_alarms = 0
        self.indoor_disabled_until = 0.0
        self.last_gps_pos: tuple[float, float] | None = None
        self.last_gps_heading: float | None = None
        self.last_gps_at = 0.0
        self.last_minimap_raw: float | None = None
        self.last_minimap_raw_at = -100.0
        self.minimap_turn_bad_streak = 0
        self.minimap_gps_mismatch_streak = 0
        self.minimap_gps_agree_streak = 0
        self.minimap_arrow_untrusted_until = 0.0
        self.last_indoor_debug_snap_at = -100.0
        self.minimap_none_streak = 0
        self.last_cursor_park_at = -100.0

        # Combat / engage / loot / rest
        self.was_in_combat = False
        self.target_credit_start = 0
        self.next_attacker = False
        self.defending_add = False
        self.attacker_nudged = False
        self.attacker_misses = 0
        self.attacker_cursor = None
        self.attacker_last_pos = None
        self.attacker_stuck = 0
        self.combat_last_thp: int | None = None
        self.combat_progress_at = 0.0
        self.last_strike_at = -100.0
        self.last_facing_turn_at = -100.0
        self.feedback_target = None
        self.feedback_error = None
        self.corrected_error = None
        self.last_face_backstep_at = -100.0
        self.combat_facing_errs = 0
        self.combat_range_tries = 0
        self.combat_stalemates = 0
        self.last_acquire_at = -100.0
        self.acquire_cooldown_until = 0.0
        self.engage_started_at = 0.0
        self.engage_anchor_pos: tuple[float, float] | None = None
        self.engage_turns = 0
        self.engage_rclick_at = -100.0
        self.engage_rclick_tries = 0
        self.engage_rclick_pos: tuple[float, float] | None = None
        self.engage_rclick_last_pos: tuple[float, float] | None = None
        self.engage_progress_at = 0.0
        self.engage_progress_pos: tuple[float, float] | None = None
        self.engage_hopped_at = -100.0
        # "I am swinging at it and nothing is happening." A body can hold a selected hostile that
        # is in range by the client's own reckoning yet never land a blow -- 2026-12-12 13:5x:
        # 38 ENGAGE ticks, 14 range errors, 6 facing errors, target hp 100 the whole time and
        # `combat` never once true across three separate attempts at the same spot. Strikes that
        # produce no damage and no combat state ARE the verdict "unreachable from here".
        self.engage_strikes = 0
        self.engage_melee_strikes = 0
        self.engage_melee_strike_at = 0.0
        self.engage_hp_seen: int | None = None

        self.loot_until = 0.0
        self.loot_credit_until = 0.0
        self.loot_idx = 0
        self.loot_cursor: tuple[int, int] | None = None
        self.loot_probe_pts: list[tuple[int, int]] | None = None
        self.loot_move_at = 0.0
        self.loot_move_emitted_at: float | None = None
        self.loot_prev_frame: np.ndarray | None = None
        self.loot_clicked = False
        self.loot_clicked_at = 0.0
        self.loot_click_pos: tuple[float, float] | None = None
        self.loot_popup_clicks = 0
        self.bag_full_until = 0.0
        self.last_bag_full_warn_at = -100.0
        self.combat_kill_screen_xy: tuple[int, int] | None = None
        self.combat_kill_screen_kind: str = ""
        self.combat_kill_full_w: float = 0.0
        self.combat_kill_screen_hdg: float | None = None
        self.combat_kill_screen_pos: tuple[float, float] | None = None
        self.combat_kill_screen_at = -100.0

        self.pacing = CombatPacing()
        self.resting = False
        self.last_food_at = -100.0
        self.last_buff_at = -100.0
        self.last_combat_buff_at = -100.0
        self.last_combat_kill_tick_at = -100.0
        self.tick_in_combat = False
        self.measured_heading = None
        self.guide_sweep_turns = 0
        self.last_esc_at = -100.0
        self.last_sell_at = -100.0
        self.dialog_repeats = 0
        self.dialog_window_start = -100.0
        self.dialog_session = None
        self.dialog_rewarded = False

        # Death / corpse run
        self.last_alive_pos: tuple[float, float] | None = None
        self.death_pos: tuple[float, float] | None = None
        self.was_dead_or_ghost = False
        self.rez_attempts = 0
        self.corpse_path: list[NavNode] = []
        self.ghost_progress = None
        self.ghost_pin_pos: tuple[float, float] | None = None
        self.ghost_pin_at = -100.0
        self.ghost_vis_streak = 0
        self.ghost_vis_side = 0
        self.ghost_vis_until = 0.0
        self.ghost_vis_cooldown_until = 0.0
        self.defense_since = None
        self.defense_tries = 0
        self.defense_hp = 100

        # Visual quest interaction (ONLY interacts with NPCs under detected golden '!' / '?')
        self.quest_hub_id: int | None = None
        self.quest_hub_started_at = 0.0
        self.quest_waypoint_id: int | None = None
        self.quest_waypoint_best = float("inf")
        self.quest_waypoint_progress_at = 0.0
        self.quest_hub_cooldowns: dict[int, float] = {}
        self.quest_active_marker: QuestMarker | None = None
        self.quest_probe_idx = 0
        self.quest_probe_pt: tuple[int, int] | None = None
        self.quest_approach_tries = 0
        self.quest_wait_dialog_until = 0.0
        self.quest_clicked_sig: tuple[float, float, float | None, int, int] | None = None
        self.quest_dialog_before: tuple[int, bool] | None = None
        self.pending_accept: tuple[DialogSession, float] | None = None
        self.quest_stay_until = 0.0
        self.quest_look_turns = 0
        self.quest_blacklist: list[tuple[float, float, float, float | None, int, int]] = []
        self.quest_screen_rejects: list[tuple[int, int]] = []
        self.quest_screen_ignores: list[tuple[int, int]] = []
        self.quest_approach_prev_bh = 0
        self.quest_last_approach_at = -100.0
        self.quest_area_approach_pos: tuple[float, float] | None = None
        self.quest_area_approach_at = -100.0
        self.quest_area_approach_count = 0
        self.quest_detour_pause_until = 0.0
        self.quest_scan_cache: list[QuestMarker] = []
        self.quest_scan_at = -100.0
        self.last_real_marker_at = -100.0

        # Vendor / repair loop (WoWClassicGrindBot / mod-playerbots RpgStrategy)
        self.camp = CampWatch()
        self.sweep = CampSweep()
        self.repair_active = False
        self.repair_tries = 0
        self.repair_sell_sent = False
        self.repair_station = 0
        self.repair_clear_since = None
        self.repair_scan_at = 0.
        self.rez_ready_seen = False
        self.rez_edge_until = None
        self.vendor_target_id: int | None = None
        self.vendor_started_at = 0.0
        self.vendor_cooldown_until = 0.0
        self.vendor_scan_idx = 0
        self.vendor_cursor: tuple[int, int] | None = None
        self.equip_pending = False

        # Self-evolving Experience Memory + On-Demand Async LLM Coach
        self.level_band_offset = 0
        self.coach_pending_anomaly: ProgressAnomaly | None = None
        self.coach_scope: tuple | None = None
        self.coach_macro_sample: int | None = None
        self.coach_cached_pending: ExperienceRecipe | None = None
        self.coach_active_recipe: ExperienceRecipe | None = None
        self.coach_active_anomaly: ProgressAnomaly | None = None
        self.coach_exec_queue: list[Command] = []
        self.coach_verify_at = 0.0
        self.coach_wall_waypoint: tuple[float, float] | None = None
        self.coach_wall_waypoint_reached = False
        self.coach_turnin_code = 0
        self.coach_objective = None
        self.coach_reward_seq: int | None = None
        self.coach_baseline: tuple[float, float, int, int, int, int, int] | None = None
        self.coach_tried_ids: set[str] = set()
        self.coach_failed_notes: list[str] = []
        self.coach_wait_started_at = 0.0
        self.experience_replays = 0
        self.coach_interventions = 0
        self.last_step_state = "INIT"
        self.yields = FieldYield()
        self._field_cooldowns = {}
        self._bundle_active = False

        # High-priority Persistent Visual Objectives (VLM / LLM / OpenCV distant quest beacons):
        # Survives obstacles, 3D slope detours, combat, looting, and resting — automatically
        # resumes heading toward the objective as soon as the interruption clears!
        self.visual_objective: VisualObjective | None = None
        self.vlm_directive: VLMDirective | None = None
        self.quest_journal = QuestSpatialJournal()
        _isolated_mem = (
            (experiences is not None and experiences.path is None)
            or (coach is not None and (coach._custom_scout_fn is not None or coach._custom_llm_fn is not None or coach.backlog_path is None))
        )
        self.quest_access_memory = QuestAccessMemory(
            path=None if _isolated_mem else "profiles/wow-map/quest_access.json"
        )
        self.last_quest_vlm_at = -1000.0
        self.quest_vlm_cooldown_s = 3.5
        self.quest_near_no_marker_since = 0.0
        self.vlm_handoff_until = 0.0
        self.vision_goal_path: list[NavNode] = []
        self.vision_goal_interrupted = False
        self.vision_goal_resumes = 0
        self.last_vision_scout_at = -1000.0
        self.vision_scout_interval_s = 4.5 if self.vision_first else 30.0
        self.vision_detour_heading: float | None = None
        self.vision_detour_until = 0.0
        self.vision_detour_started_at = 0.0
        self.vision_detour_size = "none"
        self.vision_detour_steps = 0
        self.vision_detour_reason = ""
        self.last_mm_quests: MinimapQuestScan | None = None
        self.last_mm_quests_at = -100.0
        self.mm_pickup_cooling: list[tuple[float, float, float]] = []
        self.vision_last_tick_at = 0.0
        # Wall clock of the tick being processed; used by the few helpers that are handed an
        # objective rather than a timestamp (set_visual_objective, the drop memory).
        self.now = 0.0
        # OpenCV Episodic Visual Memory (scene dedup + habit recall + mob memory)
        self.last_scout_fp: VisualFingerprint | None = None
        self.last_scout_sent_at = -1000.0
        self.last_vlm_api_at = -1000.0
        self.vlm_stale_streak = 0
        self.vision_mem_skips = 0
        self.vision_mem_recalls = 0
        self.structural_recalls = 0
        self.vision_calibrations = 0
        self.active_scene_mem_id: str | None = None
        self.active_structural_id: str | None = None
        self.active_structural_sig: StructuralSignature | None = None
        self.last_scout_structural_sig: StructuralSignature | None = None
        self.last_scout_structural_at = -1000.0
        self.active_scene_mem_at = 0.0
        self.scene_trial = None
        self.last_visual_scan_at = -1000.0
        self.corridor_probe: tuple[int, tuple[float, float], float, tuple[float, ...], float, float] | None = None
        self.last_corridor_cal_at = -1000.0
        self.last_corridor_cal_pos: tuple[int, float, float, int] | None = None
        self.last_corridor_feat_at = -1000.0
        self.observation_lost = False
        self.recovery_frame = None
        self.recent_failed_scene_ids: dict[str, float] = {}
        self.combat_target_fp: VisualFingerprint | None = None
        self.combat_start_hp = 100
        self.combat_mob_tag = ""
        # Rich per-step diagnostic telemetry & event stream for transparent live debugging
        self.vision_events: list[dict] = []
        self.last_diag: dict = {}
        self.last_plates_cache: list[tuple[int, int, int, int]] = []
        # Stale-addon watchdog: the quest strip (magic 176/179) is optional at the wire level, so an
        # old VisorField install is indistinguishable from "this quest has no kill objective" unless
        # we watch for it and say so.
        self.addon_stale_s = 0.0
        self.addon_probe_at = 0.0
        self.addon_stale_warned = False
        # --- Target picking: TAB sweep (quest-first, near-first) + commitment ---------------
        # A nameplate alone is NOT a reason to fight: it says "something red exists", not "it is
        # reachable, suited, or wanted by the quest". Tab therefore becomes a *candidate sweep*:
        # press TAB, read the client truth (quest flag / level / <=28 yd / melee), keep the best of
        # three, and only then commit. The 2026-12-10 20:36 run opened 163 ENGAGE episodes in
        # 1003 s for 27 kills because every plate was chased the instant it appeared.
        self.tab_scan_active = False
        self.tab_scan_started_at = 0.0
        self.tab_scan_last_tab_at = -100.0
        self.tab_scan_tries = 0
        self.tab_scan_seen: list[dict] = []
        self.tab_scan_reason = ""
        self.tab_scan_strict = False
        self.tick_plates: list[dict] = []
        self.tick_plates_at = -100.0
        self.committed_until = 0.0
        self.last_pick: dict = {}
        self.saw_quest_mob_at = 0.0
        self.grind_grace_until = 0.0
        self.post_kill_sweep_until = 0.0
        self.last_kill_seen_at = 0.0
        self.retarget_pending = False
        self.retarget_at = 0.0
        self.last_add_retreat_at = -100.0
        self.add_retreats = 0
        self.pick_stats = {"tabs": 0, "picked": 0, "quest_pick": 0, "rejected_far": 0,
                           "rejected_lvl": 0, "rejected_miss": 0, "quest_only_skip": 0,
                           "grind_grace": 0}
        self.zone_calibrator = ZoneScaleCalibrator()
        self.coach_activation_heading: float | None = None
        self.import_learned_state()

    def import_learned_state(self) -> None:
        """Restore lightweight cross-restart learned parameters stored in grid.extra_meta."""
        meta = getattr(self.grid, "extra_meta", None)
        if not isinstance(meta, dict):
            return
        saved_dps = meta.get("turn_rate_dps")
        self.discovery.restore(meta.get("discovery"))
        self.itinerary.restore(meta.get("itinerary"))
        self.learned.restore(meta.get("skill_evidence"))
        if isinstance(saved_dps, (int, float)) and 95.0 <= float(saved_dps) <= 280.0:
            self.turn_rate_dps = float(saved_dps)
        raw_cells = meta.get("quest_spawn_cells")
        if isinstance(raw_cells, dict):
            restored: dict[int, dict[tuple[float, float], float]] = {}
            for qk_str, cell_rows in raw_cells.items():
                try:
                    qk = int(qk_str)
                except (TypeError, ValueError):
                    continue
                if not isinstance(cell_rows, list):
                    continue
                bucket: dict[tuple[float, float], float] = {}
                for row in cell_rows[-40:]:
                    if isinstance(row, (list, tuple)) and len(row) == 3:
                        try:
                            cx, cy, wt = float(row[0]), float(row[1]), float(row[2])
                            if 0.0 < cx < 100.0 and 0.0 < cy < 100.0 and wt > 0.0:
                                bucket[(cx, cy)] = wt
                        except (TypeError, ValueError):
                            continue
                if bucket:
                    restored[qk] = bucket
            if restored:
                self.quest_spawn_cells.update(restored)

    def export_learned_state(self) -> None:
        """Persist calibrated turn rate & learned quest spawn cells into grid.extra_meta."""
        meta = getattr(self.grid, "extra_meta", None)
        if not isinstance(meta, dict):
            return
        prev_dps = meta.get("turn_rate_dps")
        atlas = self.discovery.dump()
        routes = self.itinerary.dump()
        evidence = self.learned.dump()
        if (evidence or "skill_evidence" in meta) and meta.get("skill_evidence") != evidence:
            meta["skill_evidence"] = evidence
            self.grid.dirty = True
        if (any(routes.values()) or "itinerary" in meta) and meta.get("itinerary") != routes:
            meta["itinerary"] = routes
            self.grid.dirty = True
        if (any(atlas.values()) or "discovery" in meta) and meta.get("discovery") != atlas:
            meta["discovery"] = atlas
            self.grid.dirty = True
        cur_dps = round(float(self.turn_rate_dps), 2)
        if prev_dps != cur_dps:
            meta["turn_rate_dps"] = cur_dps
            self.grid.dirty = True
        if self.quest_spawn_cells:
            serialized: dict[str, list[list[float]]] = {}
            for qk, cells in self.quest_spawn_cells.items():
                top = sorted(cells.items(), key=lambda kv: kv[1], reverse=True)[:40]
                serialized[str(qk)] = [[round(c[0], 2), round(c[1], 2), round(float(w), 2)] for c, w in top]
            if meta.get("quest_spawn_cells") != serialized:
                meta["quest_spawn_cells"] = serialized
                self.grid.dirty = True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _select_enemy(self, snap):
        if self.mode == "quest" and self.vision_first:
            if snap.combat:
                # A physical Tab can select a bystander. Require victim feedback.
                self.next_attacker = True
            return Command(op="key_tap", key="TAB", hold_ms=65)
        return self._cell(snap, CommandCell.ACQUIRE_ENEMY)

    def _cell(self, snap: LampSnapshot, index: int) -> Command:
        x, y = snap.cell(index)
        return Command(op="mouse_click", button="left", x=x, y=y)

    def _stop_walk(self, cmds: list[Command]) -> None:
        if self.w_held:
            cmds.append(Command(op="key_up", key="W"))
            self.w_held = False
            self.w_refresh_at = 0.

    def interrupt_motion(self):
        """Drop navigation timings without resetting combat credit or quest identity."""
        self.w_held = False
        self.w_refresh_at = self.next_action_at = 0.
        self.turn_busy_until = self.turn_commit_until = self.turn_predicted_until = 0.
        self.turn_hold_ms = self.turn_hold_net = 0
        self.turn_anchor_hdg = None
        self.last_nav_pos = self.last_gps_pos = self.move_probe_pos = None
        self.probe_trial = self.turn_trial = None
        self.terrain.cancel()

    def _ensure_walk(self, cmds: list[Command], now: float) -> None:
        # A refused/impossible turn used to keep W held, so the body rotated 0 deg while walking
        # straight into whatever was blocking it (the "top of the wall" run). Respect the gate.
        if now < self.w_block_until or self.tick_in_combat:
            self._stop_walk(cmds)
            return
        # Refresh W every 2.2s so RP2040's 5s safety watchdog never drops continuous walk
        if not self.w_held or now >= self.w_refresh_at:
            cmds.append(Command(op="key_down", key="W"))
            self.w_held = True
            self.w_refresh_at = now + WALK_RENEW_S

    def _update_gps(self, snap: LampSnapshot, now: float) -> None:
        if not snap.has_coords:
            self.last_gps_pos = None
            return
        # Strafing and backing up change position without changing facing.
        # Never feed those displacements, a slide or a turn arc to the gyro.
        if not self.w_held or now < self.turn_busy_until or self.terrain.kind == "slip":
            self.last_gps_pos = (snap.x, snap.y)
            self.minimap_gps_mismatch_streak = 0
            self.minimap_gps_agree_streak = 0
            return
        if self.last_gps_pos is not None:
            dx = (snap.x - self.last_gps_pos[0]) * TIRISFAL_YARDS_PER_UNIT[0]
            dy = (snap.y - self.last_gps_pos[1]) * TIRISFAL_YARDS_PER_UNIT[1]
            moved = math.hypot(dx, dy)
            if moved > 8.5:
                self.last_gps_pos = (snap.x,snap.y)
                self.last_gps_heading = None
                self.minimap_gps_mismatch_streak = self.minimap_gps_agree_streak = 0
                return
            if moved >= 2.2:
                gps_h = math.degrees(math.atan2(dx, -dy)) % 360.0
                self.last_gps_heading = gps_h
                self.last_gps_pos = (snap.x, snap.y)
                self.last_gps_at = now
                # Ground-truth GPS vs Minimap consistency check while walking straight forward:
                # Require consistent forward motion (2.2..8.5 yd, matching previous GPS heading
                # OR 2 consecutive contradictions >65 deg) so teleports/bounces never false-trigger!
                if (
                    self.last_minimap_raw is not None
                    and (now - self.last_minimap_raw_at) <= 1.2
                ):
                    mismatch = abs(angle_diff_deg(self.last_minimap_raw, gps_h))
                    if mismatch > 65.0:
                        self.minimap_gps_mismatch_streak += 1
                        self.minimap_gps_agree_streak = 0
                        if self.minimap_gps_mismatch_streak >= 2 or self.minimap_turn_bad_streak >= 1:
                            self.minimap_arrow_untrusted_until = max(self.minimap_arrow_untrusted_until, now + 25.0)
                            self.est_heading = gps_h
                            self.est_heading_at = now
                    elif mismatch <= 32.0:
                        self.minimap_gps_mismatch_streak = 0
                        self.minimap_gps_agree_streak += 1
                        if self.minimap_gps_agree_streak >= 2:
                            self.minimap_arrow_untrusted_until = 0.0
                            self.minimap_turn_bad_streak = 0
                    else:
                        self.minimap_gps_mismatch_streak = self.minimap_gps_agree_streak = 0
                if now < self.minimap_arrow_untrusted_until:
                    # Keep dead-reckoning gyro tightly locked to ground-truth GPS every 2.2 yd,
                    # even when a raw minimap reading is present (fixes the first-chord None stall).
                    self.est_heading = gps_h
                    self.est_heading_at = now
        else:
            self.last_gps_pos = (snap.x, snap.y)

    def _turn(
        self,
        cmds: list[Command],
        key: str,
        hold_ms: int,
        *,
        before_heading: float | None = None,
        now: float = 0.0,
        commit: bool = True,
        urgent: bool = False,
    ) -> bool:
        side = 1 if key == "RIGHT" else -1
        if now > 0.0:
            # (a) A previous tap is still physically rotating the body. Stacking another tap here is
            #     exactly what produced the 2500-deg spin: let it land and re-decide on the next tick.
            #     `urgent` is for physical escapes only (wedged on a wall): standing still is worse
            #     than one extra tap, so it may cut the remaining busy time short.
            if now < self.turn_busy_until and not urgent:
                self.turn_dropped += 1
                self._why("turn", False, key=key, veto="上一条还在转", rem=round(self.turn_busy_until - now, 2))
                return False
            # (b) Inside the commit window keep turning the SAME way. One fresh frame must never
            #     reverse a turn that has not finished (that is the +/-78 deg flip-flop).
            #     Combat/vendor facing passes commit=False: tracking a strafing mob must stay agile.
            if (
                commit
                and not urgent
                and now < self.turn_commit_until
                and self.turn_commit_side
                and side != self.turn_commit_side
            ):
                self.turn_dropped += 1
                self._why("turn", False, key=key, veto="承诺窗口内禁止反向",
                          keep="RIGHT" if self.turn_commit_side > 0 else "LEFT",
                          rem=round(self.turn_commit_until - now, 2))
                return False
        cmds.append(Command(op="key_tap", key=key, hold_ms=hold_ms))
        self._why("turn", True, key=key, hold=hold_ms, commit=commit,
                  deg=round(self.turn_rate_dps * hold_ms / 1000.0, 0))
        if hold_ms >= 90:
            # Start a fresh straight-line GPS chord after any meaningful turn so curved
            # detours never produce a false GPS-vs-minimap mismatch!
            self.last_gps_pos = None
        if now > 0.0:
            self.turn_busy_until = max(self.turn_busy_until, now + hold_ms / 1000.0 + 0.10)
            # The commit window stays at 90 ms: locking the SIDE for a 60 ms nudge would stop
            # visual avoidance from steering back the other way and it would clip the corner.
            if hold_ms >= 90 and commit:
                self.turn_commit_side = side
                self.turn_commit_until = now + hold_ms / 1000.0 + 0.35
            if hold_ms >= (45 if self.quest_route else 55):
                self.turn_alias = None
                # Keep steering off the dead-reckoned heading until the arrow actually shows this
                # tap. A fixed deadline was wrong in both directions: too short for a 0.6 s capture
                # lag, too long when the camera is instant (and it made visual avoidance clip a
                # wall). The window therefore ends when the reading moves, with a 2.5 s backstop.
                self.turn_anchor_hdg = self.last_minimap_raw
                window = hold_ms/1000 + .75 if self.quest_route else .9
                self.turn_predicted_until = max(self.turn_predicted_until, now + window)
                # Rotation budget waiting for the arrow to catch up: paired with the next real
                # reading change so the deg/s estimate never mixes in prediction error.
                self.turn_hold_ms += hold_ms
                self.turn_hold_net += side * hold_ms
        if self.est_heading is not None:
            delta = self.turn_rate_dps * (hold_ms / 1000.0)
            if key == "LEFT":
                delta = -delta
            self.est_heading = (self.est_heading + delta) % 360.0
            if now > 0.0 and (self.vlm_directive is not None or self.quest_route):
                self.est_heading_at = now
        return True

    def _after_turn(self, now: float, hold_ms: int, extra: float = 0.10, issued: bool = True) -> float:
        """Next decision time that is guaranteed to be AFTER the body stopped rotating."""
        if not issued:
            # The gate refused this turn, so nothing is rotating: re-decide immediately instead of
            # idling out the whole hold_ms (that idling is what made WAIT eat half the run).
            return now + 0.10
        return max(now + hold_ms / 1000.0 + extra, self.turn_busy_until + 0.04)

    def _calibrate_turn_rate(self, prev_h: float, measured_heading: float, now: float) -> None:
        """Learn deg/s from what the ARROW actually did between two real readings.

        This used to compare the new reading against the `before_heading` of a single tap, i.e.
        against the dead-reckoned estimate. During the 0.6 s capture lag that estimate had already
        been advanced, so the "measured" delta was mostly prediction error -- and once steering
        trusted the predictor the loop fed on itself. Pairing two REAL readings with the total hold
        time spent in between is self-consistent whatever the capture delay is.
        """
        signed = angle_diff_deg(prev_h, measured_heading)
        if abs(signed) < 6.0:
            # The arrow has not moved (yet). Keep accumulating hold time; it will be paired with
            # the first reading that actually shows the rotation.
            if self.turn_hold_ms > 3000:
                self.turn_hold_ms = 0
                self.turn_hold_net = 0
            return
        hold_ms = self.turn_hold_ms
        net = self.turn_hold_net
        self.turn_hold_ms = 0
        self.turn_hold_net = 0
        # Short taps have several degrees of quantisation noise. A mixture
        # of opposite keys cannot be calibrated against their total duration.
        if hold_ms < 100 or abs(net) != hold_ms:
            return
        if signed * net > 0:
            self.minimap_turn_bad_streak = 0
            obs_dps = abs(signed) / (hold_ms / 1000.0)
            if 85.0 <= obs_dps <= 300.0:
                # Standalone walking continuously steers through tight turns.
                # Quest navigation must keep its filter even between legs.
                if self.mode != "quest" and not self.quest_route:
                    self.turn_rate_dps = max(95., min(280., .72*self.turn_rate_dps + .28*obs_dps))
                    return
                # A single truncated or quantised short turn should not change
                # every subsequent key duration. Prefer recent longer samples.
                self.turn_samples = (self.turn_samples + [(obs_dps, min(hold_ms, 400))])[-9:]
                half = sum(weight for _, weight in self.turn_samples) / 2
                for rate, weight in sorted(self.turn_samples):
                    half -= weight
                    if half <= 0:
                        self.turn_rate_dps = max(95., min(280., .72*self.turn_rate_dps + .28*rate))
                        break
        elif abs(net) >= 220:
            # Large turn command rotated minimap arrow STRICTLY BACKWARDS (exact indoor
            # South-mirror bug!) -> after 2 consecutive backwards turns, distrust minimap
            # arrow and switch immediately to GPS + dead-reckoning gyro!
            self.minimap_turn_bad_streak += 2
            if self.minimap_turn_bad_streak >= 4:
                self.minimap_turn_bad_streak = 0
                self.minimap_arrow_untrusted_until = now + 25.0
                self.est_heading = None

    def _heading(self, frame: np.ndarray, now: float) -> float | None:
        h = read_minimap_facing(frame)
        if h is not None:
            prev_raw = self.last_minimap_raw
            self.minimap_none_streak = 0
            if self.quest_route and self.est_heading is not None and now >= self.minimap_arrow_untrusted_until:
                # The white arrow can be matched on either rear corner. In the
                # 14:30 run a 40° tap produced a stable 234° instead of 122°.
                # A repeated reading of the same pixels is not independent proof.
                if self.turn_alias:
                    raw, expiry = self.turn_alias
                    if now < expiry and abs(angle_diff_deg(raw,h)) < 9:
                        return self.est_heading
                    self.turn_alias = None
                if prev_raw is not None and now < self.turn_predicted_until and self.turn_hold_ms:
                    predicted = abs(self.turn_hold_net) * self.turn_rate_dps / 1000
                    moved = abs(angle_diff_deg(prev_raw,h))
                    error = abs(angle_diff_deg(self.est_heading,h))
                    if predicted > 24 and moved < predicted * .45 and error > 15:
                        # Old or partway through the tap. Do not calibrate on
                        # this sample or send the remaining angle a second time.
                        self.quest_travel.turn_until = max(self.quest_travel.turn_until, now+.10)
                        return self.est_heading
                    if error > 48 and moved > 25:
                        suspect = self.turn_outlier
                        if not suspect or abs(angle_diff_deg(suspect[0],h)) > 10 or now == suspect[1]:
                            self.turn_outlier = (h, now)
                            self.quest_travel.turn_until = max(self.quest_travel.turn_until, now+.10)
                            return self.est_heading
                        if 88 <= error <= 140:
                            self.turn_alias = (h,now+12)
                            self.turn_outlier = None
                            self.turn_hold_ms = self.turn_hold_net = 0
                            self.last_minimap_raw = None
                            self.vision_events.append(dict(event="turn_alias", measured=h,
                                                          predicted=round(self.est_heading,1)))
                            return self.est_heading
            self.turn_outlier = None
            self.last_minimap_raw = h
            self.last_minimap_raw_at = now
            if now >= self.minimap_arrow_untrusted_until:
                if prev_raw is not None:
                    self._calibrate_turn_rate(prev_raw, h, now)
                elif self.quest_route:
                    # No valid starting arrow after an alias. Do not mix the
                    # unmeasurable tap into the next calibration pair.
                    self.turn_hold_ms = self.turn_hold_net = 0
                # The arrow still shows the OLD facing (0.60 s median / 1.63 s p90 capture lag).
                # Steering on it re-issues the same tap and the body overshoots -- the wobble.
                # Hold the dead-reckoned heading until the reading actually moves.
                if now < self.turn_predicted_until and self.est_heading is not None:
                    if (
                        self.turn_anchor_hdg is not None
                        and abs(angle_diff_deg(self.turn_anchor_hdg, h)) < 3.0
                    ):
                        return self.est_heading
                    self.turn_predicted_until = 0.0
                if now >= self.minimap_arrow_untrusted_until:
                    self.est_heading = h
                    self.est_heading_at = now
                    return h
        else:
            self.minimap_none_streak += 1
        # A stationary character cannot produce the GPS chord required to
        # restore trust. Reacquire from multiple stable, independent frames.
        if ((self.quest_route or self.indoor_slam.active) and h is not None and not self.w_held
                and now >= self.turn_busy_until and now < self.minimap_arrow_untrusted_until
                and (self.est_heading is None or now-self.est_heading_at > 15)):
            candidate = self.heading_recovery
            if not candidate or abs(angle_diff_deg(candidate[0], h)) > 7 or now-candidate[2] > .8:
                self.heading_recovery = (h, now, now, 1)
            elif now > candidate[2]:
                self.heading_recovery = (h, candidate[1], now, candidate[3]+1)
                if candidate[3] >= 2 and now-candidate[1] >= .35:
                    self.minimap_arrow_untrusted_until = 0
                    self.minimap_turn_bad_streak = self.minimap_gps_mismatch_streak = 0
                    self.turn_hold_ms = self.turn_hold_net = 0
                    self.est_heading, self.est_heading_at = h, now
                    self.heading_recovery = None
                    self.vision_events.append(dict(event="heading_recovered", heading=round(h, 1)))
                    return h
        else:
            self.heading_recovery = None
        # When minimap arrow is missing OR self-diagnosed as untrusted/mirrored:
        # prefer dead-reckoning gyro (which integrates every LEFT/RIGHT tap cleanly)
        # seeded & continuously refreshed by real forward GPS displacement!
        if self.est_heading is not None and now - self.est_heading_at <= 15.0:
            return self.est_heading
        if self.last_gps_heading is not None and now - self.last_gps_at <= 2.2:
            self.est_heading = self.last_gps_heading
            self.est_heading_at = now
            return self.last_gps_heading
        return None

    def _near_grind_node(self, snap: LampSnapshot) -> bool:
        if not snap.has_coords:
            return False
        near = self.graph.nearest_node(snap.x, snap.y, kind="grind")
        return near is not None and dist_yards(near.x, near.y, snap.x, snap.y) <= 28.0

    def _build_diag(self, snap: LampSnapshot, now: float) -> dict:
        hdg = self.est_heading if (self.est_heading is not None and now - self.est_heading_at <= 15.0) else self.last_gps_heading
        obj = self.visual_objective
        vlm_goal = None
        if obj is not None:
            d_yd = (
                round(dist_yards(snap.x, snap.y, obj.target_x, obj.target_y), 1)
                if (snap.has_coords and obj.target_x > 0.0 and obj.target_y > 0.0)
                else round(obj.est_dist_yd, 1)
            )
            vlm_goal = {
                "kind": obj.kind,
                "src": obj.source,
                "dist_yd": d_yd,
                "bearing": obj.compass_bearing_deg,
                "prio": obj.priority,
                "resumes": obj.interrupt_count,
                "desc": obj.description[:36],
            }
        detour = None
        if self.vision_detour_heading is not None and now < self.vision_detour_until:
            detour = {
                "hdg": round(self.vision_detour_heading, 1),
                "rem_s": round(self.vision_detour_until - now, 1),
                "reason": self.vision_detour_reason[:30],
            }
        cv_scan = None
        if self.last_visual_scan is not None and self.last_visual_scan.valid:
            sc = self.last_visual_scan
            cv_scan = {
                "c": round(sc.center_risk, 2),
                "l": round(sc.left_risk, 2),
                "r": round(sc.right_risk, 2),
                "dead": bool(sc.dead_end),
                "slope_c": round(sc.slope_continuity, 2),
                "steer": round(sc.best_steer_deg, 1),
            }
        return {
            "hdg": round(hdg, 1) if hdg is not None else None,
            "spd": round(self.recent_speed_yps, 2),
            "indoor": bool(self.indoor_slam.active),
            "quest_pause_s": round(max(0.0, self.quest_detour_pause_until - now), 1),
            # ---- decision context: everything a reviewer needs to explain this tick ----
            "why": self._trace_line(),
            "trace": list(self.trace[:8]),
            "trace_dropped": self.trace_dropped,
            "vitals": {
                "hp": snap.hp_pct,
                "lvl": snap.level,
                "xp": snap.xp_pct,
                "resting": bool(self.resting),
                "rest_band": [self.rest_low_hp, self.rest_high_hp],
                "pull_limits": self.pacing.limits(self.rest_low_hp, self.rest_high_hp, self.field_type in ("scarlet", "messenger")),
                "mana_pct": snap.power_pct if self.pacing.mana else None,
                "sit_requested": self.pacing.sitting,
                "combat": bool(snap.combat),
                # Quest plan from the addon (row 4): which quest is lowest-level, does it want kills
                "q_lvl": snap.quest_min_level,
                "q_n": snap.quest_incomplete,
                "q_kill": snap.quest_kill_pending,
                "q_only": bool(self._quest_pending_kills(snap, now)),
            },
            "pick": {
                "tabs": self.pick_stats["tabs"],
                "picked": self.pick_stats["picked"],
                "quest": self.pick_stats["quest_pick"],
                "skip": self.pick_stats["quest_only_skip"],
                "grace": self.pick_stats["grind_grace"],
                "last": self.last_pick.get("why", ""),
                "lvl": self.last_pick.get("lvl"),
                "dlvl": self.last_pick.get("dlvl"),
            },
            "target": {
                "live": bool(snap.has_live_hostile_target),
                "suit": bool(snap.target_suitable),
                "follow": bool(snap.target_in_follow),
                "melee": bool(snap.target_in_melee),
                "thp": snap.target_hp_pct,
                "rng": bool(snap.err_range),
                "face": bool(snap.err_facing),
                "los": bool(snap.err_los),
            },
            "gates": {
                "next_in": round(max(0.0, self.next_action_at - now), 2),
                "turn_busy_in": round(max(0.0, self.turn_busy_until - now), 2),
                "commit": self.turn_commit_side,
                "commit_in": round(max(0.0, self.turn_commit_until - now), 2),
                "pred_in": round(max(0.0, self.turn_predicted_until - now), 2),
                "hold_ms": self.turn_hold_ms,
                "acquire_cd": round(max(0.0, self.acquire_cooldown_until - now), 1),
                "dropped": self.turn_dropped,
                "avoids": self.visual_avoids,
                "block_streak": self.visual_block_streak,
                # Macro anti-stuck supervisor: how long since the body actually LEFT the anchor,
                # which escape tier it already used, and how much escape lock time is left.
                "stuck_s": round(self.stuck_active_s, 1),
                "stuck_net": round(self.stuck_best_net_yd, 1),
                "stuck_lvl": self.stuck_level_applied,
                # 画面冻结秒数：坐标在漂但镜头一动不动 = 顶着墙/山坡原地磨
                "frozen_s": round(self.stuck_frozen_s, 1),
                "escape_in": round(max(0.0, self.escape_until - now), 1),
                # 世界坐标通行记忆：看过多少个朝向、其中已知是墙的有几个。
                "pm": self.passmap.summary(now, heading=hdg),
                # Target-picking bookkeeping: how many TAB sweeps ran, how many were committed,
                # why the rest were dropped, and how often we had to break off an add pile.
                "tabs": self.pick_stats.get("tabs", 0),
                "picked": self.pick_stats.get("picked", 0),
                "q_pick": self.pick_stats.get("quest_pick", 0),
                "q_skip": self.pick_stats.get("quest_only_skip", 0),
                "far": self.pick_stats.get("rejected_far", 0),
                "high": self.pick_stats.get("rejected_lvl", 0),
                "miss": self.pick_stats.get("rejected_miss", 0),
                "adds": self._add_count(self.tick_plates),
                "add_retreats": self.add_retreats,
            },
            "vlm_goal": vlm_goal,
            "goal_drop": self.last_goal_drop,
            "detour": detour,
            "cv_scan": cv_scan,
            "perception": {
                "depth_on": bool(
                    self.depth_engine is not None
                    and self.depth_engine.available
                    and not self.depth_engine.auto_disabled
                ),
                "depth_c": (
                    round(self.last_depth_scan.center_risk, 2)
                    if (self.last_depth_scan is not None and self.last_depth_scan.valid)
                    else None
                ),
                "depth_ms": (
                    round(self.depth_engine.ema_ms, 1)
                    if (self.depth_engine is not None and self.depth_engine.frames_inferred > 0)
                    else None
                ),
                "flow_kind": (
                    self.last_flow_scan.motion_kind
                    if (self.last_flow_scan is not None and self.last_flow_scan.valid)
                    else None
                ),
                "flow_c": (
                    round(self.last_flow_scan.center_risk, 2)
                    if (self.last_flow_scan is not None and self.last_flow_scan.valid)
                    else None
                ),
                "mm_ready": bool(
                    self.last_minimap_scan is not None and self.last_minimap_scan.model_ready
                ),
                "mm_clr": (
                    self.last_minimap_scan.goal_clear_yd
                    if (self.last_minimap_scan is not None and self.last_minimap_scan.valid)
                    else None
                ),
                "mm_sug": (
                    self.last_minimap_scan.suggested_bearing_deg
                    if (self.last_minimap_scan is not None and self.last_minimap_scan.valid)
                    else None
                ),
            },
            "markers": [[m.cx, m.cy, m.bh] for m in self.quest_scan_cache[:4]],
            "plates": [[p[0], p[1]] for p in self.last_plates_cache[:4]],
            "mem": {
                "scenes": len(self.visual_memory.scenes),
                "structural": len(self.visual_memory.structural.habits),
                "mobs": len(self.visual_memory.mobs),
                "skips": self.vision_mem_skips,
                "recalls": self.vision_mem_recalls,
                "st_recalls": self.structural_recalls,
                "evicts": self.visual_memory.scene_evictions,
                "cv_cals": self.vision_calibrations,
                "cv_ready": self.corridor_model.ready,
                "vlm_calls": self.coach.scout_calls,
                "vlm_tok": self.coach.scout_total_tokens,
                "vlm_hit": self.coach.scout_cached_tokens,
            },
        }

    # ------------------------------------------------------------------
    # Main tick
    # ------------------------------------------------------------------
    def interrupt_observation(self):
        """Keep durable goals, but never bridge a lost view with old inputs or evidence."""
        if self.observation_lost:
            return
        self.observation_lost = True
        self.horizon.interrupt()
        self.learned.trace = self.control_window = None
        self.conditions.reset()
        self._end_supply()
        self.recheck_object = None
        self.work_order = None
        self.handoff = None
        self.handoff_action_id = None
        self.last_reward_seq = self.quest_dialog_before = None
        self.pending_accept = None
        self.last_combat_credits = self.last_xp_sample = None
        self.dialog_rewarded = False
        self.itinerary.interrupt()
        self._drop_transfer()
        self.discovery.interrupt()
        self.discovery_cursor = self.discovery_enemy = None
        self.survey_arrived = None
        self.quest_rem_code = None
        self.search.reset()
        self.continuity.suspend()
        self.quest_state.suspend("observation_gap")
        self.yields.pending = None
        self.probe_trial = self.turn_trial = None
        self.yields.interrupt()
        self.coach.invalidate_observations()
        self._cancel_coach_actions("observation_gap")
        self.coach_active_recipe = self.coach_active_anomaly = self.coach_baseline = None
        self._end_scene_trial()
        self.grid.interrupt_observation()
        self.terrain.cancel()
        self.last_nav_pos = self.move_probe_pos = self.last_gps_pos = None
        self.last_gps_heading = self.est_heading = self.heading_recovery = None
        self.minimap_gps_mismatch_streak = self.minimap_gps_agree_streak = 0
        self.turn_hold_ms = self.turn_hold_net = 0
        self.turn_anchor_hdg = self.last_minimap_raw = self.turn_alias = self.turn_outlier = None
        self.turn_predicted_until = 0.
        self.vision_detour_heading = None
        self.vision_detour_until = 0.
        self.quest_travel = QuestTravel(rejected=self.quest_travel.rejected,
                                        contacts_at=self.quest_travel.contacts_at)
        self._reset_quest_probe()
        self.quest_clicked_sig = None
        self.loot_cursor = self.vendor_cursor = self.field_cursor = self.attacker_cursor = None
        self.loot_probe_pts = None
        self.box_search.pickup = None
        self.camp = CampWatch(risk_until=self.camp.risk_until,visited=self.camp.visited)
        self.combat_target_fp = None
        self.last_scout_fp = None
        self.last_scout_structural_sig = None
        self.corridor_probe = None
        self.flow_engine.reset()
        self.minimap_nav.reset_temporal()

    def close(self) -> None:
        """Release any background vision worker threads cleanly."""
        if self.depth_engine is not None:
            self.depth_engine.close()

    def _observe_feedback(self, snap, now):
        if snap.target_seq is None:
            return snap
        if self.feedback_target is not None and self.feedback_target != snap.target_seq:
            self.vision_events.append(dict(event="target_changed", previous=self.feedback_target,
                                           current=snap.target_seq, sample=snap.sample_seq))
            self.camp.clear_approach()
            self.engage_turns = self.engage_strikes = 0
            self.attacker_last_pos = self.attacker_cursor = None
            self.attacker_stuck = self.attacker_misses = 0
            self.attacker_nudged = False
            self.last_facing_turn_at = -100.
            self.combat_facing_errs = self.combat_range_tries = self.combat_stalemates = 0
            if snap.has_live_hostile_target:
                self.combat_target_fp = None
                self.combat_last_thp = None
                self.combat_progress_at = now
            self.corrected_error = None
        self.feedback_target = snap.target_seq
        event = (snap.target_seq, snap.error_seq, snap.error_kind)
        if event != self.feedback_error:
            self.feedback_error = event
            self.corrected_error = None
            self.camp.nudged = self.attacker_nudged = False
        # Three independent 1.6 second lamps may overlap. Only the latest
        # reported error can describe the present attempt.
        return replace(snap, err_facing=snap.err_facing and snap.error_kind==1,
                       err_range=snap.err_range and snap.error_kind==2,
                       err_los=snap.err_los and snap.error_kind==3)

    def _waiting_for_correction(self, snap):
        return (snap.error_seq is not None and self.corrected_error == self.feedback_error
                and (snap.err_facing or snap.err_range or snap.err_los))

    def _sync_quest_state(self, snap):
        state = self.quest_state
        depth = len(state.interruptions)
        admitted = state.admit(snap)
        if not admitted:
            self.continuity.suspend()
            self.work_order = None
            self.yields.pending = None
            if len(state.interruptions) > depth:
                self.vision_events.append(dict(event="quest_suspended", reason=state.interruptions[-1],
                                               depth=len(state.interruptions), key=state.goal.key,
                                               turnin=state.goal.turnin, remaining=state.goal.remaining))
                self._reset_quest_probe()
                self.quest_clicked_sig = self.quest_dialog_before = None
                self.quest_wait_dialog_until = 0.
                self.field_cursor = self.discovery_cursor = self.discovery_enemy = None
                # Let the pickup observer record the interruption this tick.
                self.box_search = BoxSearch(pickup=self.box_search.pickup)
                self.vlm_directive = None
                self.search.reset()
                self._drop_transfer()
            return False
        if state.resume:
            self.vision_events.append(state.resume)
            self.quest_reselect_attempts = 0
            self.quest_route.clear()
            self.local_subpath.clear()
            self.quest_travel = QuestTravel()
            self.terrain.cancel()
            self.quest_retry_at = self.next_route_check = self.field_scan_at = 0.
            self.field_view = self.field_probe = 0
            self.field_cursor = None
            self.vision_detour_heading = None
            self._reset_quest_probe()
            if (state.resume["relocated"] or state.resume["result"] != "same_goal"
                    or self.field_type not in HUNT_SPOTS):
                self.field_index = self.field_remaining = None
            if state.resume["result"] in ("replaced", "rewarded"):
                self.continuity.active = None
                self.continuity.paused = False
            if self.visual_objective and (state.resume["relocated"] or
                    state.resume["result"] != "same_goal" or "death" in state.resume["reasons"]):
                self.clear_visual_objective("重新核验任务目标")
        return True

    def step(self, snap: LampSnapshot, frame: np.ndarray, now: float) -> BotStep:
        with frame_measurements(frame):
            return self._decide_frame(snap, frame, now)

    def _decide_frame(self, snap: LampSnapshot, frame: np.ndarray, now: float) -> BotStep:
        self.now = now
        self.outcome_events.clear()
        self.vision_events.clear()
        self._rotation_trace = None
        urgent = []
        if self.was_dead_or_ghost and not (snap.player_dead or snap.player_ghost):
            # A ghost's forward hold and movement cooldown end on resurrection.
            self._stop_walk(urgent)
            self.interrupt_motion()
        if snap.combat and not self.tick_in_combat:
            # A navigation cooldown must never delay the first defensive action.
            self._stop_walk(urgent)
            self.interrupt_motion()
            if self.coach_pending_anomaly and self.coach_pending_anomaly.kind == "STUCK_IN_STATE":
                self._cancel_coach_actions("combat")
            self.vision_events.append(dict(event="combat_preempt", sample=snap.sample_seq))
        if self.tick_plates and (now - self.tick_plates_at) > 0.45:
            self.tick_plates = []
            self.last_plates_cache = []
        if self.observation_lost:
            self.observation_lost = False
            self.recovery_frame = None
            self.coach.invalidate_observations()
            self.vision_events.append(dict(event="observation_reacquired",sample=snap.sample_seq))
        snap = self._observe_feedback(snap, now)
        tracking = self.vision_first and self.mode == "quest"
        task_live = not tracking or self._sync_quest_state(snap)
        if self.handoff and self.handoff_action_id and (
                now > self.handoff[3] + 4 or self.handoff[1] != snap.zone_hash
                or (snap.turnin_code and snap.turnin_code != self.handoff[0]
                    and not reward_advanced(self.last_reward_seq, snap.reward_seq))
                or snap.combat or snap.player_dead or snap.player_ghost or snap.drowning):
            self.handoff = self.handoff_action_id = None
        if self.vision_first and self.mode == "quest":
            self._observe_conditions(snap, now)
        if snap.v2_ready and not (snap.inventory_panel or snap.service_panel):
            self.effects["close_panel"].observe(None, self.vision_events, "close_panel")
        if snap.v2_ready and not snap.player_ghost and not snap.player_dead:
            self.effects["resurrect"].observe(None, self.vision_events, "resurrect")
        travel = self.quest_travel
        interrupted = (snap.combat or snap.player_dead or snap.player_ghost or snap.drowning
                       or snap.mode in (1, 2, 3) or snap.service_panel or snap.inventory_panel
                       or not snap.has_coords)
        if travel.wall_view and (interrupted or not travel.wall_view.matches(
                snap.zone_hash, (snap.x, snap.y), travel.wall_view.bearing, now)):
            travel.wall_view = None
        if travel.proposal:
            interrupted = interrupted or snap.zone_hash != travel.proposal_zone
            if interrupted or now > travel.bypass_until + 7:
                # Another controller may move us. Don't attribute its progress or
                # timeout to this proposal, even in the local failure cache.
                self.vision_events.append(dict(event="bypass_cancelled", proposal=travel.proposal,
                    reason="interrupted" if interrupted else "stale"))
                travel.end_bypass(False)
                travel.lesson = None
                travel.extended_lesson = None
                travel.extensions = 0
                if interrupted:
                    travel.replan_at = now
                self.local_subpath.clear()
        if self.vision_first and self.mode == "quest" and snap.tapped_elsewhere and not snap.combat:
            snap = replace(snap,target_suitable=False,target_is_quest=False)
        self._observe_scene_trial(snap, now)
        self._observe_obstacle_trials(snap, now)
        if snap.free_bag_slots is not None and snap.free_bag_slots > 0:
            self.bag_full_until = 0.
        if snap.combat or snap.player_dead or snap.player_ghost:
            self.loot_credit_until = 0.
        if snap.player_dead or snap.player_ghost or snap.drowning:
            self._cancel_coach_actions("danger")
        elif snap.combat:
            # A diagnosis can wait for revalidation after combat. A half-run
            # movement sequence cannot safely resume from a different pose.
            if self.coach_exec_queue:
                self._cancel_coach_actions("combat")
        elif snap.mode in (1,2,3) or snap.service_panel or snap.inventory_panel:
            self._cancel_coach_actions("interaction")
        # A closed window ends this retry budget, even on a waiting tick.
        context = (DialogSession(snap.mode, snap.quest_count, snap.reward_seq, snap.dialog_stage, snap.zone_hash)
                   if snap.mode in (1, 2, 3) else None)
        if self.pending_accept and (snap.combat or snap.player_dead or snap.player_ghost
                                    or snap.drowning or snap.zone_hash != self.pending_accept[0].zone):
            self.pending_accept = None
        if self.dialog_session != context:
            self.dialog_session = context
            self.dialog_repeats = 0
            self.dialog_window_start = now
        self.trace.clear()
        self.trace_dropped = 0
        self.last_goal_drop = None  # only the tick that dropped the goal should report it
        if snap.v2_ready and not snap.player_ghost and not snap.player_dead and snap.level > 0:
            current = (snap.level, snap.xp_pct)
            if (self.last_xp_sample and current[0] == self.last_xp_sample[0]+1
                    and self.mode=="quest" and self.vision_first):
                self.equip_pending = True
                self.vision_events.append(dict(event="level_upkeep",level=snap.level,food=snap.food_count,
                    water=snap.water_count,silver=snap.silver,bags=snap.free_bag_slots))
            if self.last_xp_sample is not None and current > self.last_xp_sample:
                self.outcome_events.append(dict(event="xp_progress", level=snap.level, xp_pct=snap.xp_pct))
            self.last_xp_sample = current
        reward_tick = reward_advanced(self.last_reward_seq, snap.reward_seq)
        if snap.combat_credits is not None and not (snap.player_dead or snap.player_ghost):
            if self.last_combat_credits is not None and snap.combat_credits > self.last_combat_credits:
                gained = snap.combat_credits - self.last_combat_credits
                if not (reward_tick and snap.reward_code):
                    self.kills += gained
                    self.last_combat_kill_tick_at = now
                    if snap.has_coords:
                        self.last_combat_kill_pos = (snap.x, snap.y)
                        self.last_combat_kill_at = now
                    self.outcome_events.append(dict(event="combat_xp_kill", count=gained, kills=self.kills,
                                                    xp_pct=snap.xp_pct, level=snap.level))
            self.last_combat_credits = snap.combat_credits
        if snap.reward_seq is not None and not (snap.player_dead or snap.player_ghost):
            if reward_tick:
                quest, _ = TURNINS.get(snap.reward_code, (None, None))
                # The quest can leave the log one update before its reward pulse.
                sent = bool(self.handoff and self.handoff_action_id
                            and (snap.reward_seq - self.last_reward_seq) % 256 == 1)
                expected = self.handoff[0] if sent else self.active_turnin
                matched = bool(expected in TURNINS and snap.reward_code == expected
                               and snap.reward_npc == TURNINS[expected][1])
                if matched and (sent or self.work_order and self.work_order.owner == ("delivery", expected)):
                    self.receipt = snap.reward_code
                    self.receipt_at = now
                    if self.handoff and snap.has_coords and snap.v2_ready:
                        code, zone, pos, at = self.handoff
                        if (code == snap.reward_code and zone == snap.zone_hash and 0 < now-at <= 6
                                and self._zone_distance(zone, pos, (snap.x, snap.y)) < 8):
                            self.itinerary.receivers[code] = (zone, pos, time.time())
                    complete = dict(event="order_complete", code=snap.reward_code)
                    if sent:
                        complete["action_id"] = self.handoff_action_id
                    self.outcome_events.append(complete)
                if matched:
                    self.handoff = self.handoff_action_id = None
                self.outcome_events.append(dict(event="quest_reward", quest=quest, quest_code=snap.reward_code,
                                                npc=RECEIVERS.get(snap.reward_npc), matched=matched,
                                                elapsed_s=round(now-self.turnin_started_at, 1) if matched else None))
                self.equip_pending = True
                if matched or not self.active_turnin:
                    if self.quest_dialog_before is not None:
                        self.dialog_rewarded = True
                    self.quest_stay_until = now + 6.0
            if self.last_reward_seq is None or reward_tick:
                self.last_reward_seq = snap.reward_seq
        if self.vision_first and self.mode == "quest":
            # The incoming frame is the result of the previous leg. Neither
            # hand-in arbitration nor route reset may rewrite that evidence.
            self.yields.observe(snap,self.field_type,self.field_index,self.last_step_state,
                                now,self.outcome_events, task_live=task_live)
            if self.field_type in HUNT_SPOTS and self.field_index is not None and any(
                    e["event"]=="field_credit" for e in self.outcome_events):
                self.experiences.settle_local(snap.zone_hash,"spot:"+self.field_type,
                    HUNT_SPOTS[self.field_type][self.field_index],True)
            self._bundle_active = False
            if task_live:
                self._settle_switch(snap,now)
                if not self.quest_state.resume:
                    snap = self._combine_nearby(snap,now)
        if task_live and snap.turnin_code is not None and self.active_turnin != snap.turnin_code:
            self.active_turnin = snap.turnin_code
            self.turnin_started_at = now
            self.quest_hub_id = None
            self.quest_last_reached = None
            if self.mode == "quest":
                self.quest_retry_at = 0.0
                self.path.clear()
                self.local_subpath.clear()
                if self.active_turnin in TURNINS:
                    quest, receiver = TURNINS[self.active_turnin]
                    self.outcome_events.append(dict(event="turnin_start", quest=quest,
                                                    npc=RECEIVERS[receiver], pos=[snap.x, snap.y]))
        if self.mode == "quest" and self.vision_first:
            if self.box_search.pickup:
                self._observe_pickup(snap, now)
            if not snap.combat:
                self.next_attacker = self.defending_add = False
                self.attacker_nudged = False
                self.attacker_last_pos = self.attacker_cursor = None
                self.attacker_misses = self.attacker_stuck = 0
            elif (any(e["event"]=="combat_xp_kill" for e in self.outcome_events)
                    or (self.was_in_combat and self.combat_last_thp is not None
                        and (not snap.has_live_hostile_target or snap.target_dead))):
                self._reset_attacker(now)
            self.pacing.observe(snap, self.kills, now)
            if snap.combat and self.pacing.sitting:
                self.next_action_at = now
            # Always refresh minimap yellow '?' BEFORE deciding quest phase outside Deathknell,
            # so starting already indoors (e.g. on 2F ramp) enters `turnin` on Tick 1 instead of
            # mistakenly dropping into `kill` -> `INDOOR_SLAM`!
            if (
                snap.any_quest_complete
                and not self._in_deathknell(snap)
                and not snap.combat
                and frame is not None
            ):
                self._scan_minimap_quests(frame, now)
            if task_live:
                self._update_quest_plan(snap, now)
                self._observe_tasks(snap, now)
            self.yields.movement(snap,self.w_held,now<self.turn_busy_until,
                                 self.terrain.kind=="slip",now,self.vision_events)
            if snap.has_coords and not snap.player_dead and not snap.player_ghost and not self._exiting():
                if self.field_type == "night_spider" or (self.active_turnin == 5 and self.spider_trail.path):
                    self.spider_trail.observe((snap.x, snap.y))
                scan = scan_indoor_minimap(frame)
                self.indoor_trail.observe(snap.zone_hash, (snap.x, snap.y),
                                          scan.is_indoor and scan.void_frac < .98)
        res = self._step_inner(snap, frame, now)
        if (res.state == "LOOT" and snap.hover_corpse and self._discovery_task(snap)
                and any(c.op == "mouse_click" and c.button == "right" for c in res.commands)):
            self._propose_discovery(snap, now, "loot")
        if res.recovery or self.search.goal is not None:
            res = self._recover_blocked(res, snap, frame, now)
        if self.vision_first and self.mode=="quest":
            if res.commands:
                self.control_window = None
            self.yields.bind_leg(snap,self.field_type,self.field_index)
            journal = self.continuity
            if not journal.paused and journal.active == f"{snap.zone_hash}/{self.plan_key}":
                journal.tasks[journal.active].slot = self.field_index
        if (snap.error_seq is not None and (snap.err_facing or snap.err_range or snap.err_los)
                and res.state in ("COMBAT","ENGAGE")
                and any(c.op=="key_tap" and c.key in ("W","S","Q","E","LEFT","RIGHT")
                        for c in res.commands)):
            self.corrected_error = self.feedback_error
        if self.pacing.sitting and (snap.combat or snap.drowning or
                                    (snap.target_on_me and snap.has_live_hostile_target)):
            self.pacing.sitting = False
            self.pacing.requested.clear()
            res.commands.insert(0, self._cell(snap, CommandCell.STAND))
        if urgent:
            res.commands[:0] = urgent
        self._warn_stale_addon(snap, now)
        self.last_step_state = res.state
        if self.vision_first and self.mode == "quest":
            if snap.combat or snap.target_on_me:
                res.tick_hint = min(.06, res.tick_hint)
            elif self.quest_route and snap.has_coords and self.w_held:
                node = self.quest_route[0]
                remaining = dist_yards(snap.x,snap.y,node.x,node.y)
                if remaining < 9:
                    res.tick_hint = min(.045, res.tick_hint)
                elif remaining > 35 and not res.commands and not snap.target_attackable:
                    res.tick_hint = min(.16, max(.12,res.tick_hint))
        self.last_diag = self._build_diag(snap, now)
        self.last_diag["effects"] = {
            key: dict(attempts=b.attempts, blocked=b.blocked, retry_in=max(0, b.due-now))
            for key, b in self.effects.items() if b.attempts
        }
        if self._rotation_trace:
            self.last_diag["rotation"] = self._rotation_trace
        self.last_diag["terrain"] = self.terrain.summary()
        if tracking:
            self.last_diag["quest_state"] = dict(
                goal=self.quest_state.checkpoint(), interruptions=list(self.quest_state.interruptions),
                waiting=self.quest_state.waiting)
        if self.ghost_progress is not None:
            self.last_diag["plan"] = dict(phase="corpse", target_level=self.target_level,
                waypoint=self.quest_route[0].tag if self.quest_route else None,
                destination="corpse" if snap.has_coords else None,
                distance_yd=round(dist_yards(snap.x, snap.y, *self.death_pos), 1) if snap.has_coords else None,
                bypass="ghost_detour" if self.ghost_progress.via else None,
                attempts=self.ghost_progress.failures,
                stalled_s=round(now-self.ghost_progress.improved, 1))
        elif self.quest_phase or self.repair_active:
            paused = self.quest_state.goal if not task_live else None
            self.last_diag["plan"] = dict(target_level=self.target_level,
                                          phase="repair" if self.repair_active else self.quest_phase,
                                          receiver=RECEIVERS.get(TURNINS.get(self.active_turnin, ("", 0))[1]),
                                          key=paused.key if paused else snap.quest_key,
                                          remaining=paused.remaining if paused else snap.quest_remaining,
                                          waypoint=self.quest_route[0].tag if self.quest_route else None)
            if self.quest_route and snap.has_coords:
                target = self.quest_route[-1]
                travel = self.quest_travel
                self.last_diag["plan"].update(
                    destination=target.tag, distance_yd=round(dist_yards(snap.x, snap.y, target.x, target.y), 1),
                    lane=self.passage.lane if self.passage.active else None,
                    failed_lanes=sorted(self.passage.failed), contacts=travel.contacts,
                    attempts=travel.attempts, bypass=travel.bypass[0].tag if travel.bypass else None,
                    stalled_s=round(now - travel.progress_at, 1) if travel.waypoint else 0.0,
                )
        return res

    def _step_inner(self, snap: LampSnapshot, frame: np.ndarray, now: float) -> BotStep:
        h, w = frame.shape[:2]
        self.tick_in_combat = bool(snap.combat)
        self.measured_heading = minimap_hdg = read_minimap_facing(frame)
        if snap.has_coords and not snap.player_dead and snap.zone_hash:
            if self.grid.switch_zone(snap.zone_hash):
                self.learned.trace = self.control_window = None
                self._clear_gate_waypoint()
                self.next_route_check = 0.
                self.terrain = TerrainMotion(self.grid.aspect)
                self.indoor_slam = IndoorMinimapSLAM(aspect=self.grid.aspect)
                self.quest_search.clear()
                self.quest_spawn_cooling.clear()
                self.discovery.interrupt()
                self.discovery_enemy = self.discovery_cursor = self.survey_arrived = None
        if (snap.has_coords and not snap.combat and not snap.player_dead and not snap.player_ghost
                and not snap.dialog_open and snap.ready):
            self.terrain.observe((snap.x, snap.y), minimap_hdg,
                                 self.w_held and now >= self.turn_busy_until, now, snap.zone_hash)
        else:
            self.terrain.cancel()
        self._update_gps(snap, now)

        if snap.v2_ready and snap.level > self.last_level:
            self.last_level = snap.level
            self.patrol_targets = []  # refresh grind band on level-up

        if self.mode == "quest" and snap.mission_code != self.last_mission_code:
            self.last_mission_code = snap.mission_code
            self.patrol_targets = []  # re-focus patrol area when active quest changes
            self.path = []

        if snap.has_coords and not snap.player_dead:
            if not snap.player_ghost:
                self.last_alive_pos = (snap.x, snap.y)
            if snap.zone_hash:
                self.passmap.observe_pose(snap.x, snap.y, snap.zone_hash)
        on_map = (snap.has_coords and not snap.player_dead and not snap.player_ghost
                  and snap.zone_hash and snap.zone_hash == self.grid.zone_hash)
        corrected = self.grid.observe_position(snap.x,snap.y,now,valid=on_map)
        if corrected:
            self.vision_events.append(dict(event="cell_corrected",cell=list(corrected),zone=snap.zone_hash))
        walking = on_map and self.w_held and snap.ready and not snap.combat and now >= self.turn_busy_until
        if walking:
            cal = self.zone_calibrator.observe(
                snap.zone_hash, snap.x, snap.y, self.est_heading, now, walking=True
            )
            if cal is not None:
                self.grid.update_zone_aspect(snap.zone_hash, cal[0], cal[1])
                self.terrain = TerrainMotion(self.grid.aspect)
                self.vision_events.append(
                    dict(event="zone_scale_calibrated", zone=snap.zone_hash, aspect=[round(cal[0], 2), round(cal[1], 2)])
                )
        else:
            self.zone_calibrator.observe(
                snap.zone_hash, snap.x, snap.y, self.est_heading, now, walking=False
            )
        crossed = self.grid.observe_crossing(snap.x,snap.y,now,walking=walking)
        if self.vision_first and self.mode == "quest":
            valid = (on_map and snap.v2_ready and snap.ready and not self.quest_state.interruptions
                     and not (snap.combat or snap.drowning or snap.dialog_open
                              or snap.service_panel or snap.inventory_panel))
            self.discovery.trail.observe(self._survey_area(), self.grid.to_cell(snap.x, snap.y) if valid else None,
                                         now, walking, position=(snap.x, snap.y), distance=self.grid.dist_yards)
            self._observe_control(snap, now, valid)
            self._observe_discovery(snap, now)
            if valid and not snap.target_on_me and snap.mode not in (1, 2, 3):
                gate = self.itinerary.observe(snap.zone_hash, (snap.x, snap.y), now, walking,
                                              self._zone_distance)
                if gate:
                    self.vision_events.append(dict(event="zone_crossing", source=gate.source,
                                                   target=gate.target, wins=gate.wins))
            else:
                self.itinerary.interrupt()
                self._drop_transfer()
            if not (snap.combat or snap.player_dead or snap.player_ghost
                    or snap.drowning or self.quest_state.interruptions):
                self._schedule_work(snap, now)
        if crossed:
            self.vision_events.append(dict(event="edge_corrected",edge=list(crossed),zone=snap.zone_hash))
        self._observe_corridor_calibration(snap, frame, now, minimap_hdg=minimap_hdg, walking=walking)
        self._update_multimodal_perception(snap, frame, now, minimap_hdg=minimap_hdg, walking=walking)

        # 0. Goal check (grind/quest modes)
        if (
            self.mode != "walk"
            and snap.v2_ready
            and snap.level >= self.target_level
            and not snap.combat
        ):
            self.w_held = False
            return BotStep(
                "DONE",
                f"已达到目标等级 {snap.level} 级",
                [Command(op="stop_all")],
                done=True,
            )

        # 0.25 Emergency underwater breath recovery (hold SPACE to swim straight up to surface!)
        if snap.drowning and not snap.player_dead and not snap.player_ghost:
            cmds: list[Command] = []
            cmds.append(Command(op="key_tap", key="SPACE", hold_ms=900))
            self.next_action_at = now + 0.95
            return BotStep("SWIM_UP", "水下呼吸告警，按住空格上浮换气防溺水", cmds, tick_hint=0.08)

        if self.box_search.pickup and not (snap.combat or snap.player_dead or snap.player_ghost):
            return BotStep("QUEST_WAIT", "等待自动靠近、读条和任务更新", tick_hint=.15)

        # Death owns movement even on a restart in ghost form. Do not feed
        # ghost frames to the live quest scout or its no-XP recovery coach,
        # but keep ProgressMonitor alive so a frozen ghost (>40s) is still rescued.
        if (snap.player_dead or snap.player_ghost) and self.vision_first and self.mode == "quest":
            ghost_coach = self._tick_experience_coach(snap, frame, now, w, h, hub_plan=True)
            if ghost_coach is not None:
                return ghost_coach
            if self.was_dead_or_ghost and now < self.next_action_at:
                return BotStep("WAIT", "等待跑尸动作反馈", tick_hint=.12)
            return self._handle_death(snap, frame, now)

        # 0.5 Self-evolving Experience & Async LLM/VLM Coach check (zero latency during healthy play!)
        self._verify_active_experience(snap, now)
        pacing = self.vision_first and self.mode == "quest"
        if pacing:
            hp_min, hp_goal, mp_min, mp_goal = self.pacing.limits(
                self.rest_low_hp, self.rest_high_hp, self.field_type in ("scarlet", "messenger"))
            cost = self.yields.samples.get(self.yields.key(snap,self.field_type,self.field_index))
            if cost and cost.fights >= 3 and snap.has_coords:
                risk = self.yields.risk(snap.zone_hash,(snap.x,snap.y),now,snap.level)
                hp_min = max(hp_min,min(96,int(30+cost.loss/cost.fights+min(20,10*risk))))
                hp_goal = max(hp_goal,hp_min)
            if snap.v2_ready and not snap.combat and (snap.hp_pct < hp_min or snap.power_pct < mp_min):
                self.resting = True
        hub_plan = ((pacing and (self.resting or snap.combat)) or self.repair_active or snap.low_durability or self.quest_phase in ("turnin", "pickup") or self._exiting()
                    or self.indoor_search or bool(self.indoor_trail.inside) or self.field_type is not None
                    or (self.unmapped_key and now-self.unmapped_since >= 45
                        and self.quest_phase == "objective" and snap.guide_x is None)
                    or (self.quest_route and self.quest_route[-1].tag=="objective_probe"))
        # Always feed ProgressMonitor even during hub_plan / protected states so
        # STUCK_IN_STATE watchdogs (frozen COMBAT/DIALOG/VENDOR/REST/GHOST) are never starved.
        coach_step = (None if self.quest_state.waiting else
                      self._tick_experience_coach(snap, frame, now, w, h, hub_plan=hub_plan))
        if coach_step is not None:
            self.terrain.cancel()
            return coach_step

        # 0.6 Adopt any newly arrived background VLM Brain directive / visual objective immediately!
        if not snap.player_dead and not snap.player_ghost and not self.quest_state.waiting:
            scout_obj, scout_rep = self.coach.poll_scout_result()
            scout_action = "none"
            is_quest_or_spatial = bool(
                scout_obj is not None
                and (
                    hub_plan
                    or scout_obj.request_tag == "quest_nav"
                    or scout_obj.kind in QUEST_SPATIAL_KINDS
                )
            )
            if snap.combat or snap.mode in (1, 2, 3) or snap.service_panel or snap.inventory_panel:
                scout_action = "interrupted"
            elif scout_obj is not None and scout_obj.expires_at and now >= scout_obj.expires_at:
                scout_action = "expired"
            elif is_quest_or_spatial and scout_obj is not None:
                scout_action = self._adopt_vlm_spatial_directive(
                    scout_obj, snap, frame, now, hub_plan=hub_plan
                )
            elif self.terrain.points:
                scout_action = "kept_terrain_route"
            elif not hub_plan and scout_obj is not None and scout_obj.created_at == self.quest_scout_sent_at:
                scout_action = "expired_quest_bypass"
            elif scout_obj is not None:
                # Cross-verify close-range VLM 'quest_npc' claims against OpenCV golden '!'/'?' detector:
                # Prevents VLM hallucinations (e.g. mistaking an unmarked NPC or quest tracker text for a
                # golden '!' NPC) from locking the bot into chasing a nonexistent NPC behind walls!
                unverified_npc = False
                if scout_obj.kind == "quest_npc" and scout_obj.est_dist_yd <= 30.0:
                    live_markers = detect_quest_markers(frame)
                    if live_markers:
                        self.last_real_marker_at = now
                    elif (now - self.last_real_marker_at) > 3.5:
                        unverified_npc = True
                if unverified_npc:
                    scout_action = "rejected_unverified_npc"
                else:
                    cur_hdg_now = self._heading(frame, now)
                    if scout_obj.kind == "avoid_terrain":
                        # Stale-heading guard: if OpenCV already turned >=40 deg away from the wall
                        # while VLM was thinking, discard the stale avoid_terrain so we NEVER spin back!
                        hdg_drifted = (
                            cur_hdg_now is not None
                            and scout_obj.source_heading_deg is not None
                            and abs(angle_diff_deg(scout_obj.source_heading_deg, cur_hdg_now)) >= 40.0
                        )
                        reversing_active_detour = (
                            self.vision_detour_heading is not None
                            and now < self.vision_detour_until
                            and abs(angle_diff_deg(self.vision_detour_heading, scout_obj.compass_bearing_deg)) > 95.0
                        )
                        if hdg_drifted:
                            scout_action = "discarded_stale_turn"
                            self.vlm_stale_streak = min(6, self.vlm_stale_streak + 1)
                        elif reversing_active_detour:
                            scout_action = "discarded_reverse_detour"
                        else:
                            # Always apply avoid_terrain as a high-weight 3D detour and preserve any main goal!
                            self.vision_detour_heading = scout_obj.compass_bearing_deg
                            self.vision_detour_until = now + 4.5
                            self.vision_detour_reason = scout_obj.description
                            self.local_subpath.clear()
                            if self.visual_objective is not None:
                                self.vision_goal_interrupted = True
                            if now >= self.turn_busy_until:
                                self.next_action_at = min(self.next_action_at, now)
                            self.vlm_stale_streak = 0
                            scout_action = "adopted_detour"
                    elif self.visual_objective is None or self._goal_may_be_replaced(
                        scout_obj, now
                    ):
                        self.set_visual_objective(scout_obj, snap=snap)
                        if self.visual_objective is scout_obj:
                            self.vlm_stale_streak = 0
                            # Fresh high-priority VLM objective immediately overrides stale local detour
                            if (
                                self.vision_detour_heading is not None
                                and now < self.vision_detour_until
                                and scout_obj.priority >= 110
                            ):
                                self.vision_detour_heading = None
                                self.vision_detour_until = 0.0
                            if now >= self.turn_busy_until:
                                self.next_action_at = min(self.next_action_at, now)
                            scout_action = "adopted_goal"
                        else:
                            scout_action = "repelled_goal"
                    else:
                        scout_action = "kept_higher_prio_goal"
                    if scout_action in ("adopted_detour", "adopted_goal"):
                        self._end_scene_trial()
                        st_sig: StructuralSignature | None = None
                        if scout_obj.kind in TRANSFERABLE_STRUCTURAL_KINDS:
                            if (
                                self.last_scout_structural_sig is not None
                                and abs(scout_obj.created_at - self.last_scout_structural_at) <= 2.5
                            ):
                                st_sig = self.last_scout_structural_sig
                            else:
                                st_sig = self._current_structural_signature(
                                    frame,
                                    scout_obj.source_heading_deg
                                    if scout_obj.source_heading_deg is not None
                                    else cur_hdg_now,
                                    include_door=True,
                                )
                        mem_eid: str | None = None
                        if scout_obj.source_frame_fp is not None:
                            entry = self.visual_memory.remember_scene(
                                scout_obj.source_frame_fp,
                                mode=self.mode,
                                kind=scout_obj.kind,
                                rel_deg=scout_obj.rel_deg,
                                dist_yd=scout_obj.est_dist_yd,
                                priority=scout_obj.priority,
                                description=scout_obj.description,
                                heading_deg=scout_obj.source_heading_deg,
                                zone_hash=snap.zone_hash,
                                is_quest_mob=scout_obj.is_quest_mob,
                                combat_style=scout_obj.combat_style,
                                now=now,
                            )
                            if entry is not None:
                                scout_obj.memory_entry_id = entry.entry_id
                                mem_eid = entry.entry_id
                        if mem_eid is not None or st_sig is not None:
                            self._begin_scene_trial(
                                mem_eid,
                                scout_obj,
                                snap,
                                now,
                                structural_sig=st_sig,
                            )
                        if (
                            snap.has_live_hostile_target
                            and (scout_obj.mob_label or scout_obj.is_quest_mob or scout_obj.combat_style != "melee")
                        ):
                            tfp = compute_target_fingerprint(frame)
                            if tfp is not None:
                                self.visual_memory.remember_mob(
                                    tfp,
                                    label=scout_obj.mob_label or scout_obj.description[:16],
                                    is_quest_mob=scout_obj.is_quest_mob,
                                    combat_style=scout_obj.combat_style,
                                    zone_hash=snap.zone_hash,
                                    now=now,
                                )
                        if scout_obj.kind == "avoid_terrain" and scout_obj.source_heading_deg is not None:
                            # The VLM looked at a real frame and said "this bearing is blocked, that one
                            # is open". That verdict is worth as much as a corridor scan and it is the
                            # only evidence we get about directions outside the scanner's +-44 deg, so
                            # it goes into the world-anchored map too -- otherwise the same wall has to
                            # be rediscovered (and re-photographed) every few seconds.
                            self.passmap.mark(
                                scout_obj.source_heading_deg, now, blocked=True, weight=0.7
                            )
                            self.passmap.mark(
                                scout_obj.compass_bearing_deg, now, blocked=False, weight=0.4
                            )
            elif scout_rep is not None:
                if scout_rep.get("error"):
                    scout_action = "error"
                elif scout_rep.get("keep_current"):
                    scout_action = "keep_current"
                else:
                    scout_action = "no_target"
            if scout_rep is not None:
                scout_rep["action"] = scout_action
                self.vision_events.append(scout_rep)

        if now < self.next_action_at:
            if self.w_held and (snap.combat or snap.dialog_open or snap.player_dead or snap.player_ghost):
                stop = []
                self._stop_walk(stop)
                return BotStep("WAIT", "状态变化，立即停步并等待上一动作结束", stop, tick_hint=.07)
            if (
                snap.combat
                and snap.has_live_hostile_target
                and snap.err_facing
                and not self._waiting_for_correction(snap)
                and now >= self.turn_busy_until
                and now - self.last_facing_turn_at > 0.35
            ):
                # Brand-new facing error ("你面朝错误的方向！") must never sit idle in WAIT.
                self.next_action_at = now
            else:
                self._why("wait", True, remain=round(self.next_action_at - now, 2), prev=self.last_step_state,
                          why="上一条指令还没落地")
                return BotStep("WAIT", "等待动作生效", tick_hint=0.07 if snap.combat else 0.12)

        # 1. Dead / Ghost recovery
        if snap.player_dead or snap.player_ghost:
            if self.visual_objective is not None:
                self.vision_goal_interrupted = True
            return self._handle_death(snap, frame, now)
        if self.was_dead_or_ghost and not snap.v2_ready:
            cmds = []
            self._stop_walk(cmds)
            return BotStep("WAIT", "等待确认复活状态", cmds)
        if self.was_dead_or_ghost:
            if self.ghost_progress is not None:
                self.quest_route.clear()
                self.quest_travel = QuestTravel()
                self.ghost_progress = None
                self.ghost_replans = 0
                self.ghost_pin_pos, self.ghost_pin_at = None, -100.0
                self.ghost_vis_streak = 0
                self.ghost_vis_until = 0.0
                self.ghost_vis_cooldown_until = 0.0
                self.last_gps_pos = None
                self.last_gps_heading = None
                self.vision_events.append(dict(event="corpse_recovered", pos=[snap.x, snap.y]))
            self.was_dead_or_ghost = False
            self.death_pos = None
            self.corpse_path = []
            self.rez_attempts = 0
            self.setup_done = False
            self.resting = True

        # 2. One-time client setup + self-healing if autoInteract was dropped by a pause on tick #1
        if not snap.combat and (not self.setup_done or (
            snap.v2_ready and not snap.auto_interact and now - self.last_setup_at >= 3.0
        )):
            cmds: list[Command] = []
            self._stop_walk(cmds)
            cmds.append(self._cell(snap, CommandCell.SETUP_VIEW))
            cmds.append(Command(op="mouse_move", x=int(w * 0.04), y=int(h * 0.50)))
            self.setup_done = True
            self.last_setup_at = now
            self.next_action_at = now + 0.65
            return BotStep("SETUP", "重置镜头(SetView 2)与敌对姓名板（键盘移动模式）", cmds)

        # Merchant windows also clear the generic ready bit. Handle them
        # before the UI reset and without buying food during a repair trip.
        if (self.vision_first and self.mode == "quest" and not snap.combat and
                (self.repair_active or (snap.low_durability and self._in_deathknell(snap)))
                and (snap.service_panel or snap.repair_state)):
            return self._repair_step(snap, frame, now, w, h)

        if self.quest_state.waiting and snap.mode in (2, 3):
            return self._await_quest_evidence(snap)

        # The detail page, log count and objective row can update separately.
        # Don't click the old page again or leave for another giver in between.
        if self.pending_accept and snap.mode in (0, 2, 3):
            page, deadline = self.pending_accept
            stale_page = snap.mode == 2 and snap.dialog_stage in (None, "accept")
            registered = snap.quest_count > page.quest_count
            awaiting_title = not page.quest_count and snap.quest_strip_present and not (
                snap.quest_key and snap.quest_remaining or snap.turnin_code)
            if now < deadline and (stale_page or not registered or awaiting_title):
                cmds = []
                self._stop_walk(cmds)
                return BotStep("QUEST_WAIT", "已发送接取，等待任务簿与目标同步", cmds, tick_hint=.15)
            self.pending_accept = None
            if stale_page and registered:
                return BotStep("QUEST_WAIT", "任务已入簿，退出旧接取页",
                               [self._cell(snap, CommandCell.CLEAR_UI)], tick_hint=.2)

        # 3. Loot / Quest / Gossip dialog
        if snap.mode in (1, 2, 3) and not snap.combat:
            cmds = []
            self._stop_walk(cmds)
            if snap.mode in (2, 3):
                self.quest_wait_dialog_until = 0.0
                if snap.mode == 2 and (self.vlm_directive is not None or self.quest_journal.vlm_turns > 0):
                    self._record_quest_access_win(snap, now, reason="quest_dialog_opened")
                    self.vlm_directive = None
                elif snap.mode == 3:
                    self.vlm_directive = None
            if snap.mode == 2:
                if (self.handoff and self.handoff_action_id
                        and snap.turnin_code in (None, 0, self.handoff[0])
                        and now < self.handoff[3] + 4):
                    return BotStep("QUEST_WAIT", "交付输入已确认，等待奖励回执", cmds, tick_hint=.15)
                if (snap.turnin_code in TURNINS and self.conditions.owner
                        and (not self.conditions.fresh or
                             self.receipt == snap.turnin_code and now-self.receipt_at < 3)):
                    return BotStep("QUEST_WAIT", "等待新的交付画面", cmds, tick_hint=.2)
                if (snap.turnin_code in TURNINS and self.conditions.owner
                        and self.conditions.blocked((self.conditions.owner, "handoff"), now)):
                    if self.conditions.fresh and not self.conditions.blocked((self.conditions.owner, "dismiss"), now):
                        cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                        self.conditions.exclude((self.conditions.owner, "dismiss"), now, 12)
                    return BotStep("QUEST_WAIT", "交付回执异常，退出旧对话重新核对", cmds, tick_hint=.35)
                if (self.work_order and self.work_order.steps[0] == "reward" and self.handoff
                        and self.handoff[0] == snap.turnin_code and self.handoff[1] == snap.zone_hash
                        and 0 <= now-self.handoff[3] < 1 and snap.quest_strip_present):
                    return BotStep("QUEST_WAIT", "交付已发送，核对回执", cmds, tick_hint=.15)
                if self.quest_dialog_before is None:
                    self.quest_dialog_before = (snap.quest_count, snap.any_quest_complete)
                    self.dialog_rewarded = False
            elif snap.mode == 3 and self.quest_dialog_before is None and self.quest_clicked_sig is not None:
                # Dialog had no available/completable quest -> blacklist this marker direction
                self._blacklist_sig(self.quest_clicked_sig, now, ttl=60.0)
                self.quest_clicked_sig = None
            if now - self.dialog_window_start > 10.0:
                self.dialog_window_start = now
                self.dialog_repeats = 0
            self.dialog_repeats += 1
            max_rep = 2 if snap.mode == 2 and snap.dialog_stage else 6
            if self.dialog_repeats > max_rep:
                self.dialog_repeats = 0
                self.quest_dialog_before = None
                self.quest_stay_until = 0.0
                if snap.mode == 1:
                    # Only cool down looting when bags are genuinely full!
                    if snap.free_bag_slots is not None and snap.free_bag_slots == 0:
                        self.bag_full_until = now + 120.0
                elif self.quest_clicked_sig is not None:
                    self._blacklist_sig(self.quest_clicked_sig, now, ttl=90.0)
                    self.quest_clicked_sig = None
                cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                self.next_action_at = now + 0.5
                return BotStep("DIALOG", "背包已满或窗口无进展，关闭界面", cmds)
            if snap.mode == 1:
                # 1) OpenCV real-time LootFrame popup item detection -> left-click the actual item slot!
                popup_slots = detect_loot_popup_slots(frame)
                if popup_slots:
                    sx, sy = popup_slots[(self.dialog_repeats - 1) % len(popup_slots)]
                    cmds.append(Command(op="mouse_click", button="left", x=sx, y=sy))
                    self.next_action_at = now + 0.35
                    return BotStep(
                        "DIALOG",
                        f"全部拾取：OpenCV定位弹窗物品({sx},{sy}) [{len(popup_slots)}格]并左键点击",
                        cmds,
                    )
                # 2) Fallback when popup frame uses custom skin or synthetic test frame:
                #    trigger VisorField lootAll (cell 1 / cell 18) + direct click at QuickLoot anchor
                cell_to_click = (
                    CommandCell.LOOT_OR_DIALOG if self.dialog_repeats >= 2 else snap.mode
                )
                cmds.append(self._cell(snap, cell_to_click))
                self.next_action_at = now + 0.45
                return BotStep("DIALOG", "全部拾取", cmds)
            cmds.append(self._cell(snap, snap.mode))
            if (snap.mode == 2 and snap.dialog_stage in (None, "reward")
                    and snap.turnin_code in TURNINS and snap.zone_hash
                    and snap.has_coords and snap.v2_ready and self.mode == "quest"):
                self.handoff = (snap.turnin_code, snap.zone_hash, (snap.x, snap.y), now)
                self.handoff_action_id = None
                self.conditions.expect("handoff", "reward", "matched", now, 4)
            self.next_action_at = now + 0.45
            labels = {1: "全部拾取", 2: "接取/交付任务", 3: "关闭无关对话"}
            return BotStep("DIALOG", labels[snap.mode], cmds)

        if self.quest_dialog_before is not None:
            count, complete = self.quest_dialog_before
            self.quest_dialog_before = None
            if self.last_reward_seq is None:
                changed = (snap.quest_count < count or not snap.any_quest_complete) if complete else snap.quest_count > count
            else:
                changed = self.dialog_rewarded
                changed |= not complete and snap.quest_count > count
            if changed:
                self.quest_stay_until = now + 6.0
                self.quest_look_turns = 0
                self.equip_pending = True
                self.quest_hub_id = None
                self.path.clear()
                self.local_subpath.clear()
            elif self.quest_clicked_sig is not None and not snap.combat:
                self._blacklist_sig(self.quest_clicked_sig, now, ttl=6.0)
            self.quest_clicked_sig = None
            self._reset_quest_probe()

        # 4. Vendor auto-sell grey trash (mod-playerbots RpgStrategy) + stray UI panels
        if (snap.service_panel or snap.inventory_panel) and (not snap.combat or not snap.ready):
            cmds = []
            self._stop_walk(cmds)
            panel = self.effects["close_panel"]
            panel.observe((snap.zone_hash, snap.service_panel), self.vision_events, "close_panel")
            allow_training = True
            if snap.trainer_open:
                funds = self._budget()
                # The trainer can charge up to a third of current funds. Leave
                # the projected maintenance reserve and a pack of each staple.
                staples = int(snap.food_count in (None,0,1)) + int(bool(snap.uses_mana)
                              and snap.water_count in (None,0,1))
                allow_training = bool(funds and funds.balance*2/3 >= funds.reserve+staples
                                      and not snap.low_durability)
                if not allow_training:
                    self.vision_events.append(dict(event="training_deferred", silver=snap.silver))
            if (not snap.combat and snap.service_panel and not panel.attempts and now - self.last_sell_at >= 4.0
                    and allow_training
                    and (snap.trainer_open or not self.conditions.blocked((self.conditions.owner, "capacity"), now))):
                self.last_sell_at = now
                self.bag_full_until = 0.0
                cmds.append(self._cell(snap, CommandCell.LOOT_OR_DIALOG))
                self.next_action_at = now + 0.55
                if snap.trainer_open:
                    return BotStep("TRAIN", "检查可负担的职业技能，等待训练窗口刷新", cmds, tick_hint=.12)
                if self.supply_trip:
                    self._record_trip(now)
                if self.service_keys:
                    self.horizon.submitted(self.service_keys, now)
                    self._end_supply()
                if snap.free_bag_slots == 0 and snap.has_grey_trash:
                    self.conditions.expect("capacity", "space", True, now, 3)
                return BotStep("VENDOR", "商人窗口清理灰色垃圾并检查补给", cmds, tick_hint=0.12)
            if now - self.last_esc_at >= 1.2 and panel.request(now, self.vision_events, "close_panel"):
                self.last_esc_at = now
                if panel.attempts > 1 and not snap.combat and not snap.dialog_open:
                    overlay = detect_screen_context(frame)
                    if overlay.ui_modal == "game_menu" and overlay.click_xy is not None:
                        x, y = overlay.click_xy
                        cmds.append(Command(op="mouse_click", x=x, y=y, button="left"))
                        self.next_action_at = now + .35
                        return BotStep("UI_RESET", "已识别系统菜单，选择返回游戏", cmds)
                cmds.append(Command(op="key_tap", key="ESC", hold_ms=70))
                self.next_action_at = now + 0.35
                return BotStep("UI_RESET", "关闭杂项面板", cmds, tick_hint=0.12)
            if panel.blocked:
                return BotStep("WAIT", "面板关闭未确认", cmds, tick_hint=.45, recovery="close_panel")
            return BotStep("UI_RESET", "等待面板关闭", cmds, tick_hint=0.14)

        if not snap.ready:
            cmds = []
            self._stop_walk(cmds)
            return BotStep("WAIT", "等待施法或界面就绪", cmds)

        # 5. COMBAT (always defend ourselves even in walk mode if aggroed; preserves visual_objective!)
        if snap.combat:
            if self.field_attempts.first_strike is not None:
                self._field_attack_result(snap, now, "进入战斗")
            if self.visual_objective is not None:
                self.vision_goal_interrupted = True
            return self._handle_combat(snap, frame, now, w, h)

        if self.was_in_combat:
            confirmed = self.kills > self.target_credit_start or snap.target_dead
            # The outcome strip updates at 0.3s, slower than the combat flag.
            # Allow two refreshes before treating an escape as an empty fight.
            loot_expected = (confirmed or (pacing and self.kills > self.pacing.kills_at_start)
                             or snap.combat_credits is None or snap.hover_corpse)
            if not loot_expected and self.mode != "walk":
                if not self.loot_credit_until:
                    self.loot_credit_until = now + .65
                if now < self.loot_credit_until:
                    cmds = []
                    self._stop_walk(cmds)
                    return BotStep("WAIT", "脱战，等待击杀回执再决定是否拾取", cmds, tick_hint=.12)
                self.vision_events.append(dict(event="loot_skipped", reason="no_kill_evidence"))
            self.loot_credit_until = 0.
            if pacing:
                self.pacing.mark_clear(snap, self.kills, now, self._add_count(self._plate_list(frame, now)))
                self.vision_events.append(dict(event="fight_cost", last=self.pacing.costs[-1] if self.pacing.costs else (0,0),
                    hp_min=hp_min, mp_min=mp_min, cleared=self.pacing.cleared))
            if self.field_type in ("scarlet", "messenger"):
                self.camp = CampWatch(risk_until=self.camp.risk_until, visited=self.camp.visited)
                if self.sweep.contact and self.kills > self.pacing.kills_at_start and snap.has_coords:
                    contact, _ = self.sweep.contact
                    self.sweep.begin((snap.x,snap.y), now)
                    self.vision_events.append(dict(event="camp_clear", contact=contact,
                        kill=[snap.x,snap.y], goals=list(self.sweep.goals), seconds=50))
                    self.local_subpath.clear()
                    self.quest_travel = QuestTravel()
                    self.terrain.cancel()
            self.was_in_combat = False
            # Leaving combat can also mean an evade or a reset. Don't teach
            # visual memory that an untouched mob was a successful kill.
            if self.combat_target_fp is not None and confirmed:
                self.visual_memory.remember_mob(
                    self.combat_target_fp,
                    killed=True,
                    hp_loss=max(0.0, float(self.combat_start_hp - snap.hp_pct)),
                    zone_hash=snap.zone_hash,
                    now=now,
                )
            self.combat_target_fp = None
            self.combat_mob_tag = ""
            self.combat_last_thp = None
            self.combat_facing_errs = 0
            self.combat_range_tries = 0
            self.combat_stalemates = 0
            self.engage_started_at = 0.0
            self.engage_turns = 0
            full_on_spiders = (self.mode == "quest" and snap.free_bag_slots == 0
                                and (self.active_turnin == 5 or self.field_type in ("young_spider", "night_spider")))
            if not loot_expected or self.mode == "walk" or now < self.bag_full_until or full_on_spiders:
                self.loot_until = 0.0
            else:
                self.loot_until = now + 3.2
            # POST-KILL SWEEP (item: after each kill, look around before walking off).
            # Loot ends -> pick one deliberate next mob from what is actually visible, instead of
            # resuming the route and stumbling into the nearest red bar three seconds later.
            if confirmed:
                self.last_kill_seen_at = now
            # Looting eats ~3.2 s of this window; keep the sweep alive long enough that the
            # "look around and pick the cheapest next mob" actually happens AFTER the loot.
            self.post_kill_sweep_until = max(now + 4.0, self.loot_until + 3.0) if loot_expected else 0.
            self.last_acquire_at = -100.0
            self.tab_scan_active = False
            self.loot_idx = 0
            self.loot_cursor = None
            self.loot_probe_pts = None
            self.loot_move_at = 0.0
            self.loot_move_emitted_at = None
            self.loot_prev_frame = None
            self.loot_clicked = False
            self.loot_popup_clicks = 0

        # 6. LOOT
        if now < self.loot_until:
            if self.visual_objective is not None:
                self.vision_goal_interrupted = True
            return self._handle_loot(snap, now, w, h, frame=frame)

        # Do not stand in the tent area to eat after reviving. Leave west
        # first, then recover before the longer trip home.
        if (self.vision_first and self.mode == "quest" and self._in_deathknell(snap)
                and 36.05 < snap.x < 38 and 67.2 < snap.y < 69.5 and snap.low_durability):
            return self._repair_step(snap, frame, now, w, h)

        # 7. REST
        if pacing and self.resting:
            if snap.target_on_me and snap.has_live_hostile_target:
                cmds = []
                self._stop_walk(cmds)
                return BotStep("REST", "已被盯上，起身戒备，暂停主动开怪", cmds)
            return self._recover_for_pull(snap, now, hp_goal, mp_goal)
        rest_high = max(96, self.rest_high_hp) if self.field_type in ("scarlet", "messenger") else self.rest_high_hp
        if snap.hp_pct < (max(90, self.rest_low_hp) if self.field_type in ("scarlet", "messenger") else self.rest_low_hp):
            self.resting = True
        if self.resting and not pacing:
            if self.visual_objective is not None:
                self.vision_goal_interrupted = True
            cmds = []
            self._stop_walk(cmds)
            if snap.hp_pct >= rest_high:
                self.resting = False
            else:
                if snap.mode == 7 and now - self.last_food_at > 18.0:
                    self.last_food_at = now
                    cmds.append(self._cell(snap, 7))
                    self.next_action_at = now + 1.0
                    return BotStep("REST", f"血量 {snap.hp_pct}%，进食恢复", cmds, tick_hint=0.18)
                self.next_action_at = now + 0.6
                return BotStep("REST", f"脱战回血 ({snap.hp_pct}% -> {rest_high}%)", cmds, tick_hint=0.18)

        if (self.vision_first and self.mode == "quest" and
                (self.repair_active or (snap.low_durability and self._in_deathknell(snap)))):
            return self._repair_step(snap, frame, now, w, h)

        # 7.4 PERMANENT SELF-BUFF MAINTENANCE (out-of-combat Aura / Blessing / Fortitude / Armor / Seal)
        if (
            snap.need_buff
            and not snap.combat
            and not snap.consuming
            and snap.ready
            and now - self.last_buff_at >= 1.8
        ):
            cmds = [self._cell(snap, CommandCell.BUFF)]
            self.last_buff_at = now
            self.next_action_at = now + 0.55
            return BotStep("BUFF", "补施常驻增益Buff", cmds, tick_hint=0.10)

        # 7.5 AUTO-EQUIP UPGRADE (wear newly looted / quest-rewarded weapons & armor out of combat)
        if self.equip_pending and self.mode in ("grind", "quest"):
            self.equip_pending = False
            cmds = []
            self._stop_walk(cmds)
            cmds.append(self._cell(snap, CommandCell.EQUIP_UPGRADE))
            self.next_action_at = now + 0.30
            return BotStep("EQUIP", "检查并自动穿戴背包更优武器/装备", cmds, tick_hint=0.10)

        # 8. Pure WALK verification mode (zero mob hunting)
        if self.mode == "walk":
            if self.vision_first and self.goto_xy is None and not self.goto_npc:
                return self._handle_vision_first(snap, frame, now, w, h)
            if self.visual_objective is not None and self.goto_xy is None and not self.goto_npc:
                vstep = self._handle_visual_objective(snap, frame, now)
                if vstep is not None:
                    return vstep
            return self._handle_walk_only(snap, frame, now)

        if self.quest_state.waiting:
            return self._await_quest_evidence(snap)
        if self.quest_state.probe_since is not None:
            cmds = []
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "任务数据不全，等待确认当前目标", cmds, tick_hint=.12)

        # 7.9 HIGH-PRIORITY VLM SPATIAL DIRECTIVE (doorways, interiors, 2F stairs, basement, immediate async override)
        if self.vlm_directive is not None and not snap.combat and not (self.quest_wait_dialog_until > now):
            if self.vlm_directive.scope == "quest" and self.quest_phase not in ("turnin", "pickup"):
                self.vlm_directive = None
            else:
                dstep = self._execute_vlm_directive(snap, frame, now, w, h)
                if dstep is not None:
                    return dstep

        full_collection = (self.quest_phase == "objective" and self.field_type in ("scarlet", "messenger")
                           and snap.quest_key == self.plan_key and snap.quest_remaining
                           and snap.free_bag_slots == 0 and snap.has_grey_trash and snap.vendor_needed
                           and not (snap.combat or snap.target_on_me or snap.drowning or snap.hp_critical)
                           and self._in_deathknell(snap))
        if self.vision_first and self.mode == "quest" and (self.work_order or self.quest_phase == "explore"
                                                          or full_collection):
            prerequisite = self._fulfil_requirements(snap, frame, now, w, h)
            if prerequisite is not None:
                return prerequisite
            if full_collection:
                # A full inventory must not fall through to camp pursuit while
                # waiting for a second capacity sample or a merchant cooldown.
                cmds = []
                self._stop_walk(cmds)
                if snap.has_live_hostile_target and self.conditions.fresh and now >= self.camp.scan_at:
                    self.camp.scan_at = now + 1
                    cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                return BotStep("QUEST_WAIT", "背包已满，暂停拉怪，复核商人路线和可售物品", cmds, tick_hint=.3)
            transfer = self._execute_order(snap, frame, now) if self.work_order else None
            if transfer is not None:
                return transfer

        # Delivery owns movement even if TAB, a stale hostile or a delayed scout is present.
        if self.quest_phase in ("turnin", "pickup") or (
            self.vision_first and self.mode == "quest" and
            (self.quest_wait_dialog_until or now < self.quest_stay_until)
        ):
            result = self._handle_quest(snap, frame, now, w, h)
            if result is not None:
                return result

        if self.vision_first and self.mode == "quest" and self.quest_phase in ("kill", "objective", "explore"):
            switch = self._review_objective(snap,now)
            if switch:
                return switch
            if (self.field_type in ("boxes", "grave") and self.indoor_trail.inside and snap.has_coords
                    and self.field_index is not None and not self._exiting() and not self.indoor_search):
                # If we walked through a door en route, finish one nearby scan.
                # Otherwise retire this approach before exiting, or we walk
                # straight back into the same building on the next tick.
                if dist_yards(snap.x, snap.y, *self.box_spots[self.field_index]) <= 8:
                    return self._quest_field_step(snap, frame, now, w, h)
                self._finish_box_view(now, "indoor")
            # At Arren the roof repeatedly triggered "inside" even on a
            # proven northbound walk. Keep the same exit until clear of it.
            if (self.field_type == "fipps" and snap.has_coords and
                    (32.10 <= snap.x <= 32.53 and 65.0 <= snap.y <= 65.94
                     or self.quest_route and self.quest_route[0].tag == "arren_north")):
                return self._quest_field_step(snap, frame, now, w, h)
            if not self._stay_for_field_target(snap, now):
                since = self.field_attempts.indoor_since
                if (since is not None and now - since >= 10 and self.field_type in HUNT_SPOTS
                        and not self._exiting() and not self.indoor_search and snap.has_coords
                        and not self.field_attempts.avoid((snap.x, snap.y), now)):
                    return self._skip_hunt_spot(snap, now, "室内搜索未接战")
                leave = self._leave_quest_building(snap, frame, now)
                if leave is not None:
                    return leave
            if self.field_type:
                return self._quest_field_step(snap, frame, now, w, h)

            probe = self._unmapped_objective(snap, frame, now)
            if probe is not None:
                return probe

        # 8.2 DUAL-EYE PURE-VISION MODE (vision_first=True):
        #     Drives completely by Vision Model (persistent high-priority objectives) +
        #     OpenCV real-time 3D corridor/slope/mob reflexes with ZERO static map grid!
        if self.vision_first:
            # Only a NEAR landmark may mute combat. A VLM goal estimated 20-25 yd away used to
            # suppress every ENGAGE for the whole run (2026-12-09 23:00: 0 kills, 49 s of walking
            # past mobs). Far goals must not cost us the fight that is right in front of us.
            high_prio_goal = self._goal_mutes_combat(snap)
            if high_prio_goal and self._contact_plate(self._plate_list(frame, now)) is not None:
                high_prio_goal = False  # a mob already in our face is not "a side mob"
            if (
                snap.has_live_hostile_target
                and not snap.target_dead
                and not self.tab_scan_active  # an in-flight TAB sweep owns the target decision
                and now >= self.acquire_cooldown_until
                and not high_prio_goal
            ):
                if self.visual_objective is not None:
                    self.vision_goal_interrupted = True
                return self._handle_engage(snap, frame, now, w, h)
            self.engage_started_at = 0.0
            self.engage_anchor_pos = None
            self.engage_turns = 0
            return self._handle_vision_first(snap, frame, now, w, h)

        # 8.5 HIGH-PRIORITY PERSISTENT VISUAL OBJECTIVE (VLM/LLM/OpenCV distant quest landmark):
        #     Takes precedence over normal PATROL / random mob scanning, and automatically
        #     resumes after any obstacle detour, 3D slope climb, combat, loot, or rest!
        if self.visual_objective is not None:
            vstep = self._handle_visual_objective(snap, frame, now)
            if vstep is not None:
                return vstep

        # 8.6 Non-blocking periodic VLM Visual Scout (ONLY when a real Vision model is configured
        #     and no visual objective is currently active; zero stalling while cruising outdoors!)
        if (
            self.coach.has_vision
            and self.visual_objective is None
            and not self.indoor_slam.active
            and snap.has_coords
            and not self.coach.is_scout_busy()
            and now - self.last_vision_scout_at >= self.vision_scout_interval_s
        ):
            cur_hdg = self._heading(frame, now)
            if cur_hdg is not None:
                self.last_vision_scout_at = now
                self.coach.request_visual_scout_async(
                    frame,
                    cur_x=snap.x,
                    cur_y=snap.y,
                    cur_heading_deg=cur_hdg,
                    level=snap.level if snap.v2_ready else self.last_level,
                    quests=snap.quest_count,
                    mode=self.mode,
                    now=now,
                )

        # 9. ENGAGE (live suitable hostile target)
        if snap.has_live_hostile_target and now >= self.acquire_cooldown_until:
            return self._handle_engage(snap, frame, now, w, h)
        self.engage_started_at = 0.0
        self.engage_anchor_pos = None
        self.engage_turns = 0

        # 9.5 PROACTIVE VENDOR / REPAIR TRIP (when bags full of grey trash or gear durability low)
        if (
            self.mode in ("grind", "quest")
            and snap.vendor_needed
            and now >= self.vendor_cooldown_until
            and snap.has_coords
        ):
            res = self._handle_vendor_trip(snap, frame, now, w, h)
            if res is not None:
                return res
        else:
            self.vendor_target_id = None
            self.vendor_started_at = 0.0

        # 10. VISUAL QUEST PICKUP & TURN-IN (only in mode="quest"; NEVER blindly clicks unmarked NPCs)
        if self.mode == "quest":
            res = self._handle_quest(snap, frame, now, w, h)
            if res is not None:
                return res
        else:
            self.quest_hub_started_at = 0.0

        # 11. GRAPH PATROL + ACQUIRE MOBS ON GRIND NODES
        return self._handle_grind_patrol(snap, frame, now)

    # ------------------------------------------------------------------
    # Graph + Online Occupancy Grid A* Walking Engine (Smooth Continuous-W)
    # ------------------------------------------------------------------
    def _terrain_step(self, snap, frame, now, owner, heading):
        """Own movement only during a verified slip and its bounded contour route."""
        motion = self.terrain
        if not snap.has_coords or snap.combat or snap.player_ghost:
            motion.cancel()
            self.terrain_trial = None
            return None
        if heading is None:
            if motion.points:
                cmds = []
                self._stop_walk(cmds)
                return BotStep("TERRAIN_WAIT", "绕坡中等待朝向恢复", cmds)
            return None
        if motion.owner is not None and motion.owner != owner:
            motion.cancel()
            self.terrain_trial = None
        motion.owner = owner
        pos = (snap.x, snap.y)
        cmds = []
        if motion.kind == "slip" and self.w_held and now >= motion.resume_after:
            if self.terrain_trial is not None:
                tz, tctx, tpos, tang = self.terrain_trial
                self.terrain_trial = None
                if snap.zone_hash == tz:
                    self._settle_habit("terrain_skirt", tz, tctx, tpos, tang, False, "re_slipped")
            # One-way evidence only: going down the same face may be perfectly safe.
            facing = self.last_minimap_raw if self.last_minimap_raw_at == now else heading
            if self.grid.zone_hash in (0, snap.zone_hash):
                self.grid.mark_blocked_edge(*pos, facing)
            self.passmap.mark(facing, now, blocked=True, weight=0.85)
            self.last_visual_scan = self._scan_corridor(frame, include_features=True)
            self.last_visual_scan_at = now
            before = motion.summary()
            motion.points.clear()
            tctx = self._terrain_habit_context(self.last_visual_scan)
            angles = (78, 100, 58)
            t_meta = None
            if tctx and snap.zone_hash:
                prefer_wide, t_basis, t_sup, t_ag = self.experiences.habits.prefer_alternative(
                    snap.zone_hash, "terrain_skirt", tctx, pos, baseline="78", candidate="100"
                )
                if prefer_wide:
                    angles = (100, 78, 58)
                t_meta = (prefer_wide, t_basis, t_sup, t_ag)
            planned = motion.plan(pos, facing, self.last_visual_scan, self.grid, now, angles=angles)
            if planned and tctx and snap.zone_hash:
                if motion.angle in (78, 100):
                    self.terrain_trial = (snap.zone_hash, tctx, pos, str(motion.angle))
                if t_meta is not None and (t_meta[0] or t_meta[1] == "local_counterexample"):
                    self.vision_events.append(dict(
                        event="habit_transfer", family="terrain_skirt", context=tctx,
                        basis=t_meta[1], support=t_meta[2], against=t_meta[3],
                        preferred=str(angles[0]), chosen=str(motion.angle),
                    ))
            else:
                self.terrain_trial = None
            self.vision_events.append(dict(event="terrain_slip", pos=list(pos), heading=round(facing, 1),
                                           forward=before["forward_yd"], lateral=before["lateral_yd"],
                                           via=motion.points[:], owner=owner))
            self._stop_walk(cmds)
            self.local_subpath.clear()
            self.last_nav_pos = None
            self.quest_travel.anchor = None
            motion.reset_sample()
            if not planned:
                motion.resume_after = now + 5.0
                return BotStep("TERRAIN_WAIT", "检测到侧滑，附近没有可用斜行路线，交回导航重规划", cmds)
            self.vision_detour_heading = None
            self.vision_detour_until = 0.0
            return BotStep("TERRAIN_SKIRT", "检测到横滑或倒退，停步后沿坡绕行", cmds)
        if not motion.points:
            return None

        bearing = motion.steer(pos, now)
        if bearing is None:
            self._stop_walk(cmds)
            self.last_nav_pos = self.move_probe_pos = None
            self.push_stall_windows = 0
            self.quest_travel.anchor = None
            failed = now < motion.resume_after
            if self.terrain_trial is not None:
                tz, tctx, tpos, tang = self.terrain_trial
                self.terrain_trial = None
                if snap.zone_hash == tz:
                    self._settle_habit(
                        "terrain_skirt", tz, tctx, tpos, tang, not failed,
                        "terrain_blocked" if failed else "terrain_reached",
                    )
            if not failed:
                self._reset_stuck(now, snap)
            motion.reset_sample()
            self.vision_events.append(dict(event="terrain_end", reached=not failed, pos=list(pos)))
            return BotStep("TERRAIN_WAIT", "绕坡受阻，重新规划" if failed else "绕坡完成，恢复原目标", cmds)

        err = angle_diff_deg(heading, bearing)
        self._why("terrain", True, side=motion.side, legs=len(motion.points), err=round(err))
        if abs(err) > 14:
            self._stop_walk(cmds)
            hold = int(max(55, min(500, abs(err) * 900 / self.turn_rate_dps)))
            issued = self._turn(cmds, "RIGHT" if err > 0 else "LEFT", hold,
                                now=now, before_heading=heading)
            self.next_action_at = self._after_turn(now, hold, 0.2, issued)
        else:
            self._ensure_walk(cmds, now)
        return BotStep("TERRAIN_SKIRT", f"沿坡绕行，剩余{len(motion.points)}段，偏差{err:+.0f}°", cmds)

    def _follow_path(
        self,
        path: list[NavNode],
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        *,
        state: str,
        label: str,
        arrive_radius: float = 0.40,
    ) -> BotStep:
        cmds: list[Command] = []
        base_arrive_yd = arrive_radius * 36.0
        while path:
            nd = path[0]
            # Precision doorway/NPC/vendor waypoints MUST be hit tightly (<=4.5 yd) so the bot
            # never pops chapel_door early and clips the stone doorframe pillar!
            is_precision = (
                nd.kind in ("npc", "vendor")
                or (nd.tag or "").startswith(("chapel_", "npc_", "vendor_"))
            )
            node_arrive_yd = min(base_arrive_yd, 4.5) if is_precision else base_arrive_yd
            if nd.tag in ("chapel_stairs", "chapel_door"):
                node_arrive_yd = min(node_arrive_yd, 2.1)
            if dist_yards(snap.x, snap.y, nd.x, nd.y) > node_arrive_yd:
                break
            path.pop(0)
            if self.coach_wall_waypoint == (nd.x, nd.y):
                self.coach_wall_waypoint_reached = True
            if state == "QUEST_HUB":
                self.quest_last_reached = nd
            self.local_subpath = []
            self.local_goal_id = None
        if not path:
            self._stop_walk(cmds)
            self.local_subpath = []
            self.local_goal_id = None
            return BotStep(state, f"{label} 已到达目标节点", cmds)

        wp = path[0]
        macro_goal = (wp.x, wp.y)
        if self.local_goal_id != macro_goal:
            self.local_goal_id = macro_goal
            self.wall_contacts.clear()
            self.wall_tangent = None
            self.local_subpath = []
            self.visual_block_streak = 0
            self.visual_dead_end_hits = 0
            self.wp_visual_blocks = 0
            self.wp_visual_best_dist = float("inf")
            self.turn_spin_streak = 0

        # Four-yard wall cells span both jambs. Once aligned on the steps
        # keep the door centre, with a bounded hop over the stair lip.
        if state == "QUEST_HUB" and wp.tag == "chapel_door":
            along, side, length = CHAPEL_ENTRY.project((snap.x,snap.y))
            if CHAPEL_ENTRY.aligned((snap.x,snap.y)) and not self.stair_crossing_until:
                self.stair_crossing_until = now+4
            if now < self.stair_crossing_until and -2 <= along <= length and abs(side) < 2:
                self._stop_walk(cmds)
                self.local_subpath.clear()
                heading = self._heading(frame,now)
                if heading is None:
                    return BotStep(state, "教堂台阶上等待朝向", cmds)
                delta = angle_diff_deg(heading,bearing_yards_deg(snap.x,snap.y,wp.x,wp.y))
                if abs(delta)>8:
                    hold = int(min(450,max(45,abs(delta)*960/self.turn_rate_dps)))
                    issued = self._turn(cmds,"RIGHT" if delta>0 else "LEFT",hold,
                                        before_heading=heading,now=now)
                    self.next_action_at = self._after_turn(now,hold,.12,issued)
                    return BotStep(state, "教堂台阶上对准门洞", cmds)
                if along < 3.5:
                    cmds.append(Command(op="key_tap",key="SPACE",hold_ms=80))
                hold = int(min(510,max(140,(length-along)*130)))
                cmds.append(Command(op="key_tap",key="W",hold_ms=hold))
                self.next_action_at = now+hold/1000+.15
                return BotStep("WALL_HOP" if along<3.5 else state, "沿门洞中线跨过台阶", cmds)
        else:
            self.stair_crossing_until = 0.0

        # Pop reached local A* detour points (4-yard cell resolution -> 3.6 yd arrival)
        while self.local_subpath and dist_yards(
            snap.x, snap.y, self.local_subpath[0][0], self.local_subpath[0][1]
        ) <= 3.6:
            self.local_subpath.pop(0)

        # Proactively route around previously learned walls BEFORE bumping them again!
        if not self.local_subpath and self.grid.line_has_obstacle(snap.x, snap.y, wp.x, wp.y):
            self.local_subpath = self.grid.plan(snap.x, snap.y, wp.x, wp.y)

        tx, ty = self.local_subpath[0] if self.local_subpath else macro_goal
        target_bearing = bearing_yards_deg(snap.x, snap.y, tx, ty)
        cur_heading = self._heading(frame, now)
        terrain = self._terrain_step(snap, frame, now, ("path", state, wp.x, wp.y), cur_heading)
        if terrain is not None:
            return terrain
        # If minimap arrow is repeatedly hidden (e.g. "4:23 PM" clock tooltip covering minimap center),
        # park the cursor on the neutral left margin once every 8s to dismiss the tooltip.
        if self.minimap_none_streak >= 4 and now - self.last_cursor_park_at >= 8.0:
            fh, fw = frame.shape[:2]
            self.last_cursor_park_at = now
            cmds.append(Command(op="mouse_move", x=int(fw * 0.04), y=int(fh * 0.50)))

        # Level-3 Global Stuck Watchdog (Trinity-Bots / WoWClassicGrindBot):
        # Only resets when actually closing distance toward the waypoint (or gliding freely
        # >=18 yd without wall impacts), so sideways wall-sliding NEVER hides a stuck loop!
        cur_goal_dist = dist_yards(snap.x, snap.y, wp.x, wp.y)
        if (
            self.macro_stuck_pos is None
            or (now - self.last_nav_step_at > 3.0)
            or self.macro_stuck_goal != macro_goal
        ):
            self.macro_stuck_pos = (snap.x, snap.y)
            self.macro_stuck_goal = macro_goal
            self.macro_stuck_best_dist = cur_goal_dist
            self.macro_stuck_at = now
        self.last_nav_step_at = now
        moved_from_anchor = dist_yards(self.macro_stuck_pos[0], self.macro_stuck_pos[1], snap.x, snap.y)
        made_goal_progress = cur_goal_dist <= self.macro_stuck_best_dist - 5.0
        free_detour_progress = moved_from_anchor >= 18.0 and (now - self.last_wall_contact_at) >= 4.0
        indoor_exploring = (
            self.indoor_slam.active
            and len(self.indoor_slam.visited_cells) > self.indoor_slam_last_visited
        )
        if indoor_exploring:
            self.indoor_slam_last_visited = len(self.indoor_slam.visited_cells)
        if made_goal_progress or free_detour_progress or indoor_exploring:
            self.macro_stuck_pos = (snap.x, snap.y)
            if cur_goal_dist < self.macro_stuck_best_dist:
                self.macro_stuck_best_dist = cur_goal_dist
            self.macro_stuck_at = now
        elif now - self.macro_stuck_at >= 18.0:
            self._stop_walk(cmds)
            self.macro_stuck_pos = (snap.x, snap.y)
            self.macro_stuck_best_dist = cur_goal_dist
            self.macro_stuck_at = now
            self.local_subpath = []
            self.last_nav_pos = None
            strafe_key = "E" if self.unstick_side > 0 else "Q"
            self.unstick_side = -self.unstick_side
            cmds.append(Command(op="key_tap", key=strafe_key, hold_ms=520))
            cmds.append(Command(op="key_tap", key="SPACE", hold_ms=80))
            cmds.append(Command(op="key_tap", key="W", hold_ms=360))
            if state == "VISION_GOAL" and self.visual_objective is not None:
                self.vision_goal_interrupted = True
                self.vision_goal_path = []
            elif state == "PATROL" and len(path) > 0:
                path.clear()  # skip unreachable patrol goal and pick the next node
            elif len(path) >= 2 and wp.id >= 0:
                self._reroute_around_blocked(path, wp, snap)
            self.next_action_at = now + 1.05
            return BotStep(
                "DEEP_UNSTICK",
                f"{label} 持续18秒滞留(<6码)，执行三级斜向侧跳({strafe_key}+SPACE)并切点重规划",
                cmds,
                tick_hint=0.09,
            )

        # Escalating real-time stuck & 3D terrain recovery (Trinity-Bots + 2.5D directional edges):
        # - Level 1 (WALL_HOP): try a quick SPACE jump-hop over low steps/rocks/curbs before marking a wall!
        # - Level 2 (SLOPE_CLIMB / WALL_LEARN):
        #   * Distinguishes 3D steep-slope/pit slipping (slow progress <2.2 yd/s vs normal 7 yd/s)
        #     from solid vertical walls -> records a 2.5D directional blocked_edge (so dropping into a
        #     pit remembers the unclimbable cliff face without poisoning downhill routes!) and executes
        #     a diagonal 3D switchback contour climb (+55/-55 deg + SPACE) out of the pit/slope!
        motion_diff, self.last_motion_gray = compute_playfield_motion(self.last_motion_gray, frame)
        nav_elapsed = now - self.last_nav_check_at
        if self.w_held and self.last_nav_pos is not None and nav_elapsed >= 0.72:
            moved_yd = dist_yards(self.last_nav_pos[0], self.last_nav_pos[1], snap.x, snap.y)
            self.recent_speed_yps = round(moved_yd / max(0.2, nav_elapsed), 2)
            hard_visual_stall = nav_elapsed >= 0.72 and moved_yd < 0.8 and motion_diff < 2.0
            coord_stall = nav_elapsed >= 1.15 and moved_yd < 2.0
            slope_slip = nav_elapsed >= 1.35 and moved_yd < 3.0 and self.recent_speed_yps < 2.2
            if (hard_visual_stall or coord_stall or slope_slip) and self.terrain.kind != "advancing":
                cur_cell = self.grid.to_cell(snap.x, snap.y)
                live_scan = self._scan_corridor(frame, include_features=True)
                self.last_visual_scan = live_scan
                self.last_visual_scan_at = now
                if hard_visual_stall:
                    self._record_corridor_blocked(snap, self.est_heading, now, "wall_push", frame=frame, scan=live_scan)
                # Point-blank blind wall: when a wall surface fills the viewport, the forward corridor
                # scanner can saturate to OPEN/DARK (no horizon/ground texture). The physical stall
                # (no displacement + static playfield) is then the reliable obstacle signal: back off
                # and turn away BEFORE grinding into WALL_HOP/WALL_LEARN collisions.
                if (
                    hard_visual_stall
                    and self.w_held
                    and cur_heading is not None
                    and not live_scan.center_blocked
                    and self.terrain.kind != "advancing"
                    and self.visual_avoids >= 1
                    and state not in ("PATROL", "VISION_GOAL")
                ):
                    self._stop_walk(cmds)
                    side = -self.visual_steer_side if self.visual_steer_side else (1 if self.unstick_side > 0 else -1)
                    hold = int(min(420, max(180, 55.0 / self.turn_rate_dps * 880.0)))
                    cmds.append(Command(op="key_tap", key="S", hold_ms=200))
                    issued = self._turn(cmds, "RIGHT" if side > 0 else "LEFT", hold, before_heading=cur_heading, now=now)
                    self.visual_steer_side = side
                    self.visual_steer_until = now + 4.0
                    self.visual_avoids += 1
                    self.last_nav_pos = (snap.x, snap.y)
                    self.last_nav_check_at = now
                    self.next_action_at = self._after_turn(now, hold, 0.16, issued)
                    return BotStep(
                        "VISUAL_AVOID",
                        f"{label} 贴墙失速({moved_yd:.1f}码)且近墙占满视野，先退步向{'右' if side > 0 else '左'}转55°脱困",
                        cmds,
                        tick_hint=0.08,
                    )
                obs_ctx = self._obstacle_habit_context(live_scan, hard_visual_stall)
                if self.hop_trial is not None:
                    hz, hctx, hpos, _, hstart = self.hop_trial
                    self.hop_trial = None
                    if (snap.zone_hash == hz and 0 <= now - hstart <= 4.0
                            and dist_yards(*hpos, snap.x, snap.y, zone_hash=hz) <= 2.5):
                        self._settle_habit("wall_hop", hz, hctx, hpos, "hop", False, "re_stalled")
                skip_hop = False
                if obs_ctx and snap.zone_hash:
                    avoid_hop, h_basis, h_fails, h_wins = self.experiences.habits.should_avoid(
                        snap.zone_hash, "wall_hop", obs_ctx, (snap.x, snap.y), action="hop"
                    )
                    if avoid_hop:
                        skip_hop = True
                        self.vision_events.append(dict(
                            event="habit_transfer", family="wall_hop", context=obs_ctx,
                            basis=h_basis, fail_sites=h_fails, win_sites=h_wins,
                            preferred="skip_hop", chosen="skip_hop",
                        ))
                if (
                    not skip_hop
                    and (cur_cell != self.last_hop_cell or now - self.last_hop_at >= 6.0)
                    and now - self.last_hop_at >= 2.2
                    and not self._hop_is_pointless(cur_cell, now, None)
                ):
                    # Level 1: quick jump-hop while keeping W held (clears low thresholds/ledges without false wall marks)
                    self.last_hop_cell = cur_cell
                    self.last_hop_at = now
                    self._note_hop_attempt(cur_cell)
                    self.last_nav_pos = (snap.x, snap.y)
                    self.last_nav_check_at = now
                    hop_hdg = cur_heading if cur_heading is not None else self.last_nav_heading
                    if obs_ctx and snap.zone_hash and hop_hdg is not None:
                        self.hop_trial = (snap.zone_hash, obs_ctx, (snap.x, snap.y), hop_hdg, now)
                    self._ensure_walk(cmds, now)
                    cmds.append(Command(op="key_tap", key="SPACE", hold_ms=80))
                    self.next_action_at = now + 0.55
                    return BotStep(
                        "WALL_HOP",
                        f"{label} 前方微阻/台阶({moved_yd:.1f}码/帧差{motion_diff:.1f})，跳跃试跨",
                        cmds,
                        tick_hint=0.08,
                    )
                # Level 2: genuine solid obstacle or 3D steep slope/pit wall!
                self._stop_walk(cmds)
                if self.slope_trial is not None:
                    sz, sctx, spos, sact, sstart = self.slope_trial
                    self.slope_trial = None
                    if (snap.zone_hash == sz and 0 <= now - sstart <= 8.5
                            and dist_yards(*spos, snap.x, snap.y, zone_hash=sz) <= 6.0):
                        self._settle_habit("slope_escape", sz, sctx, spos, sact, False, "re_stalled")
                wall_heading = (
                    cur_heading
                    if cur_heading is not None
                    else (self.last_nav_heading if self.last_nav_heading is not None else target_bearing)
                )
                self.last_nav_pos = None
                self.last_nav_check_at = now
                if self.indoor_slam.active:
                    # Indoor 2D SLAM owns indoor obstacle & dead-end memory (keeps outdoor obstacles.json clean!)
                    self.indoor_slam.record_physical_block(snap.x, snap.y, wall_heading)
                    cmds.append(Command(op="key_tap", key="S", hold_ms=260))
                    self.next_action_at = now + 0.38
                    return BotStep(
                        "WALL_LEARN",
                        f"{label} 室内2D SLAM遇障({moved_yd:.1f}码)，标记障碍/死胡同(共{len(self.indoor_slam.failed_exits)}处)并重选未探前沿",
                        cmds,
                        tick_hint=0.08,
                    )
                # Always record 2.5D directed edge so 3D steep slopes/pit walls stay remembered even if
                # the upper ridge is later marked free via a gentle ramp!
                self.grid.mark_blocked_edge(snap.x, snap.y, wall_heading)
                if state == "VISION_GOAL" and self.visual_objective is not None:
                    self.vision_goal_interrupted = True
                # 3D Steep-Slope / Pit Switchback Contour Climb:
                # When character slipped slowly on a 3D slope (0.5..3.0 yd) instead of dead-stopping
                # on a flat wall, climb diagonally along the gentle contour (+/-55 deg + SPACE) instead
                # of backing straight down and ramming the same steep face!
                is_3d_slope_slip = slope_slip and moved_yd >= 0.45
                if is_3d_slope_slip:
                    if (
                        self.slope_slip_pos is not None
                        and dist_yards(self.slope_slip_pos[0], self.slope_slip_pos[1], snap.x, snap.y) <= 10.0
                    ):
                        self.slope_slip_streak += 1
                        if self.slope_slip_streak >= 2:
                            self.slope_climb_side = -self.slope_climb_side
                    else:
                        self.slope_slip_streak = 1
                    self.slope_slip_pos = (snap.x, snap.y)
                    slope_deg = 55.0
                    slope_action = "shallow"
                    if obs_ctx and snap.zone_hash:
                        prefer_wide, s_basis, s_sup, s_ag = self.experiences.habits.prefer_alternative(
                            snap.zone_hash, "slope_escape", obs_ctx, (snap.x, snap.y),
                            baseline="shallow", candidate="wide",
                        )
                        if prefer_wide:
                            slope_deg = 110.0
                            slope_action = "wide"
                        if prefer_wide or s_basis == "local_counterexample":
                            self.vision_events.append(dict(
                                event="habit_transfer", family="slope_escape", context=obs_ctx,
                                basis=s_basis, support=s_sup, against=s_ag,
                                preferred="wide" if prefer_wide else "shallow", chosen=slope_action,
                            ))
                        self.slope_trial = (snap.zone_hash, obs_ctx, (snap.x, snap.y), slope_action, now)
                    turn_deg = slope_deg * self.slope_climb_side
                    contour_hdg = (wall_heading + turn_deg) % 360.0
                    rad_c = math.radians(contour_hdg)
                    cx_pt = snap.x + 10.0 * math.sin(rad_c) / self.grid.aspect[0]
                    cy_pt = snap.y - 10.0 * math.cos(rad_c) / self.grid.aspect[1]
                    if 0.5 < cx_pt < 99.5 and 0.5 < cy_pt < 99.5:
                        self.local_subpath = [(round(cx_pt, 2), round(cy_pt, 2)), (wp.x, wp.y)]
                    else:
                        self.local_subpath = self.grid.plan(snap.x, snap.y, wp.x, wp.y)
                    tkey = "RIGHT" if self.slope_climb_side > 0 else "LEFT"
                    dir_zh = "右" if self.slope_climb_side > 0 else "左"
                    hold = int(min(620, max(160, slope_deg / self.turn_rate_dps * 840.0)))
                    self._turn(cmds, tkey, hold, before_heading=cur_heading, now=now)
                    cmds.append(Command(op="key_tap", key="SPACE", hold_ms=80))
                    cmds.append(Command(op="key_tap", key="W", hold_ms=420))
                    self.next_action_at = now + hold / 1000.0 + 0.55
                    return BotStep(
                        "SLOPE_CLIMB",
                        f"{label} 3D陡坡/坑洼打滑({moved_yd:.1f}码/{self.recent_speed_yps:.1f}码/s)，记录单向陡坡并向{dir_zh}斜切{slope_deg:.0f}°+跳跃绕坡",
                        cmds,
                        tick_hint=0.08,
                    )
                blk = self.grid.mark_blocked_ahead(snap.x, snap.y, wall_heading, ahead_yards=3.8)
                hit_doorway = blk in self.grid.protected or (
                    (wp.tag or "").startswith("chapel_") and dist_yards(snap.x, snap.y, wp.x, wp.y) <= 10.0
                )
                if hit_doorway:
                    # Brushed a doorway pillar -> DO NOT seal the exit! Back up slightly & sidestep to centerline.
                    side = "E" if self.unstick_side > 0 else "Q"
                    self.unstick_side = -self.unstick_side
                    self.local_subpath = []
                    cmds.append(Command(op="key_tap", key="S", hold_ms=220))
                    cmds.append(Command(op="key_tap", key=side, hold_ms=380))
                    self.next_action_at = now + 0.72
                    return BotStep(
                        "WALL_LEARN",
                        f"{label} 擦碰门框({blk})，不封堵门洞，后撤并侧移({side})对准门中心",
                        cmds,
                        tick_hint=0.08,
                    )
                if wp.id >= 0:
                    self.wp_wall_hits[wp.id] = self.wp_wall_hits.get(wp.id, 0) + 1
                    if self.wp_wall_hits[wp.id] >= 3 and len(path) >= 2 and self._reroute_around_blocked(path, wp, snap):
                        cmds.append(Command(op="key_tap", key="S", hold_ms=280))
                        self.next_action_at = now + 0.42
                        return BotStep(
                            "WALL_LEARN",
                            f"{label} 路点#{wp.id}连续3次撞障，封禁该断路节点并沿路网改道({len(path)}步)",
                            cmds,
                            tick_hint=0.08,
                        )
                bypass = self._wall_bypass(snap, wp, blk, wall_heading, now)
                if bypass:
                    self.local_subpath = bypass
                    cmds.append(Command(op="key_tap", key="S", hold_ms=450))
                    self.next_action_at = now + 0.6
                    return BotStep("WALL_LEARN", f"{label} 连续碰到同侧墙面，退开并沿墙绕行到"
                                   f"({bypass[-1][0]:.2f},{bypass[-1][1]:.2f})", cmds)
                self.local_subpath = self.grid.plan(snap.x, snap.y, wp.x, wp.y)
                cmds.append(Command(op="key_tap", key="S", hold_ms=280))
                if cur_heading is None:
                    self._turn(cmds, "RIGHT", 500)
                    self.next_action_at = now + 0.92
                else:
                    self.next_action_at = now + 0.42
                return BotStep(
                    "WALL_LEARN",
                    f"{label} 遇障({moved_yd:.1f}码)，记忆墙格{blk}(共{len(self.grid.blocked)}障)并A*绕行({len(self.local_subpath)}段)",
                    cmds,
                    tick_hint=0.08,
                )
            if nav_elapsed >= 1.15:
                self.last_nav_pos = (snap.x, snap.y)
                self.last_nav_check_at = now
        elif self.last_nav_pos is None or not self.w_held:
            self.last_nav_pos = (snap.x, snap.y)
            self.last_nav_check_at = now
            if not self.w_held:
                self.recent_speed_yps = 0.0

        dist_yd = dist_yards(snap.x, snap.y, tx, ty)
        sub_tag = f"[绕障余{len(self.local_subpath)}]" if self.local_subpath else ""

        # Pure-OpenCV Indoor Doorway & Exit Navigation:
        # When trapped inside ANY indoor room/crypt/inn/cave (black minimap void >= 50%) and the
        # macro goal is far outside (>20 yd, not an indoor NPC), actively recognize & center the
        # 3D doorway opening (or sweep 360 deg / follow the indoor minimap corridor) to walk out!
        indoor_step = self._handle_indoor_door_exit(
            frame=frame,
            snap=snap,
            wp=wp,
            cur_heading=cur_heading,
            now=now,
            label=label,
            cmds=cmds,
        )
        if indoor_step is not None:
            return indoor_step

        if cur_heading is not None:
            self.last_nav_heading = cur_heading
            err = angle_diff_deg(cur_heading, target_bearing)
            if abs(err) > 52.0:
                self.turn_spin_streak += 1
                # Anti-spin watchdog: a real 180 deg turn takes <=3 taps; >=5 consecutive sharp turns
                # in place means minimap heading is noisy/frozen -> step forward briefly to let GPS lock!
                if self.turn_spin_streak >= 5:
                    self.turn_spin_streak = 0
                    self.est_heading = None
                    self.last_nav_pos = None
                    self._ensure_walk(cmds, now)
                    self.next_action_at = now + 0.45
                    return BotStep(
                        state,
                        f"{label}{sub_tag} 连续原地转向无收敛，前移半秒以GPS重新校准朝向",
                        cmds,
                    )
                self._stop_walk(cmds)
                self.last_nav_pos = None
                self.visual_block_streak = 0
                key = "RIGHT" if err > 0 else "LEFT"
                hold = int(min(380, max(100, abs(err) / self.turn_rate_dps * 840.0)))
                self._turn(cmds, key, hold, before_heading=cur_heading, now=now)
                self.next_action_at = now + hold / 1000.0 + 0.12
                return BotStep(
                    state,
                    f"{label}{sub_tag} 转向({tx:.1f},{ty:.1f}) 偏 {err:+.0f}° (速率{self.turn_rate_dps:.0f}°/s)",
                    cmds,
                )
            self.turn_spin_streak = 0

            # Real-time OpenCV forward obstacle & corridor scanning (<3 ms/frame):
            # Sees fences, gateposts, tree trunks, walls, carriages, and cliffs BEFORE colliding,
            # and proactively steers into the widest open corridor via VFH + hysteresis.
            vis_step = self._proactive_visual_avoid(
                path=path,
                state=state,
                frame=frame,
                snap=snap,
                wp=wp,
                cur_heading=cur_heading,
                now=now,
                label=label,
                cmds=cmds,
            )
            if vis_step is not None:
                return vis_step

            if abs(err) > 12.0:
                self._ensure_walk(cmds, now)
                if abs(err) > 25.0:
                    # Don't falsely mark open ground as a wall while making a wide curve
                    self.last_nav_pos = None
                key = "RIGHT" if err > 0 else "LEFT"
                hold = int(min(220, max(55, abs(err) / self.turn_rate_dps * 680.0)))
                self._turn(cmds, key, hold, before_heading=cur_heading, now=now)
                self.next_action_at = now + hold / 1000.0 + 0.08
                return BotStep(
                    state,
                    f"{label}{sub_tag} 边走边微调({tx:.1f},{ty:.1f}) 偏 {err:+.0f}° 距{dist_yd:.0f}码",
                    cmds,
                )
        else:
            self.turn_spin_streak = 0
            vis_step = self._proactive_visual_avoid(
                path=path,
                state=state,
                frame=frame,
                snap=snap,
                wp=wp,
                cur_heading=None,
                now=now,
                label=label,
                cmds=cmds,
            )
            if vis_step is not None:
                return vis_step

        self._ensure_walk(cmds, now)
        self.next_action_at = now + 0.12
        return BotStep(
            state,
            f"{label}{sub_tag} 前进({tx:.1f},{ty:.1f}) 距{dist_yd:.0f}码",
            cmds,
        )

    def _handle_indoor_door_exit(
        self,
        *,
        frame: np.ndarray,
        snap: LampSnapshot,
        wp: NavNode,
        cur_heading: float | None,
        now: float,
        label: str,
        cmds: list[Command],
    ) -> BotStep | None:
        """Pure-OpenCV 2D Indoor Minimap SLAM + Nearest-Frontier Exit Navigator.

        Treats WoW 1.12's indoor black-void minimap as a top-down 2D floor plan fused with
        world (x, y) visited/blocked/dead-end memory so the bot explores unvisited corridors
        and pushes cleanly through doorway vestibules without ever ping-ponging back into
        already-visited rooms.
        """
        if snap.combat or not snap.has_coords or wp.kind in ("npc", "vendor"):
            self.indoor_exit_active = False
            self.indoor_probe_origin = None
            self.indoor_cal_pos = None
            self.indoor_cal_at = 0.0
            self.indoor_cal_wait_since = 0.0
            self.indoor_cal_turns = 0
            self.indoor_turn_lock = None
            return None
        # Only engage indoor SLAM exit when our macro goal is clearly outside (>20 yd)
        if dist_yards(snap.x, snap.y, wp.x, wp.y) <= 20.0:
            self.indoor_exit_active = False
            self.indoor_probe_origin = None
            self.indoor_cal_pos = None
            self.indoor_cal_at = 0.0
            self.indoor_cal_wait_since = 0.0
            self.indoor_cal_turns = 0
            self.indoor_turn_lock = None
            if self.indoor_slam.active:
                self.indoor_slam.reset()
                self.indoor_slam_last_visited = 0
            return None

        # Never re-enter a spot where the "indoor" reading already proved to be a fog artefact.
        if not self.indoor_search and now < self.indoor_disabled_until:
            self.indoor_exit_active = False
            self.indoor_probe_origin = None
            if self.indoor_slam.active:
                self.indoor_slam.reset()
            return None
        if self.indoor_blocked_spots and not self.indoor_search:
            self.indoor_blocked_spots = [s for s in self.indoor_blocked_spots if s[2] > now]
            for bx, by, _until in self.indoor_blocked_spots:
                if dist_yards(snap.x, snap.y, bx, by, self.grid.aspect) <= 18.0:
                    self.indoor_exit_active = False
                    self.indoor_probe_origin = None
                    if self.indoor_slam.active:
                        self.indoor_slam.reset()
                    return None

        plan = self.indoor_slam.update(
            frame,
            cur_x=snap.x,
            cur_y=snap.y,
            goal_x=wp.x,
            goal_y=wp.y,
            now=now,
            zone_hash=snap.zone_hash,
        )
        if not plan.active:
            self.indoor_exit_active = False
            self.indoor_probe_origin = None
            self.indoor_cal_pos = None
            self.indoor_cal_at = 0.0
            self.indoor_cal_wait_since = 0.0
            self.indoor_cal_turns = 0
            self.indoor_turn_lock = None
            if not self.indoor_slam.active:
                self.indoor_slam_last_visited = 0
            return None

        # --- No-progress breaker -------------------------------------------------------------
        # An indoor exit must physically move us. If we spend >6.5s inside a ~9 yd bubble the
        # "doorway" is a hallucination of the fog -> abandon SLAM here and let outdoor navigation
        # take over (worst case ~6.5s lost instead of the 165s seen on 2026-12-10 20:47).
        if self.indoor_probe_origin is None:
            self.indoor_probe_origin = (snap.x, snap.y)
            self.indoor_probe_at = now
            self.indoor_probe_best_yd = 0.0
        else:
            moved_yd = dist_yards(
                self.indoor_probe_origin[0], self.indoor_probe_origin[1], snap.x, snap.y, self.grid.aspect
            )
            self.indoor_probe_best_yd = max(self.indoor_probe_best_yd, moved_yd)
            if self.indoor_probe_best_yd >= 9.0:
                # Genuine locomotion (long corridor / real room) -> re-anchor the watchdog.
                self.indoor_probe_origin = (snap.x, snap.y)
                self.indoor_probe_at = now
                self.indoor_probe_best_yd = 0.0
            elif now - self.indoor_probe_at >= 6.5 and self.indoor_search:
                self.indoor_slam.clear_target()
                self.indoor_probe_origin = None
                self.indoor_turn_lock = None
                self.indoor_replan_count += 1
                self._stop_walk(cmds)
                self.vision_events.append(dict(event="indoor_replan", pos=[snap.x, snap.y],
                                               moved=round(self.indoor_probe_best_yd, 1),
                                               count=self.indoor_replan_count))
                if self.indoor_replan_count >= 2 and self.coach.has_vision:
                    self._dispatch_quest_spatial_vlm(
                        snap, frame, now, trigger="indoor_slam_stalled",
                        label="室内脱困",
                        obstacle_note="2D小地图室内SLAM已连续2次受阻(可能在多楼层坡道/栏杆处)，请根据3D画面直接给出exit_building或climb_stairs/descend_stairs方向。",
                        force=True,
                    )
                return BotStep("INDOOR_SLAM", "室内无进展，保留墙体记录，重新选择通道", cmds)
            elif now - self.indoor_probe_at >= 6.5:
                self.stuck_escapes += 1
                self.indoor_false_alarms += 1
                # Escalating cooldown: unexplored fog covers whole zones, so a single bad spot is
                # rarely isolated. 1st miss = 60s, then 120s, 240s, capped at 10 min. Stops the
                # "walk 20 yd into the next black patch and waste another 6.5s" loop while still
                # letting a genuine crypt/inn be re-probed later.
                cooldown = min(600.0, 60.0 * (2 ** min(self.indoor_false_alarms - 1, 4)))
                self.vision_events.append(
                    dict(event="indoor_false_alarm", at=[snap.x, snap.y],
                         best_yd=round(self.indoor_probe_best_yd, 1),
                         n=self.indoor_false_alarms, cooldown_s=cooldown)
                )
                self.indoor_blocked_spots.append((snap.x, snap.y, now + cooldown))
                self.indoor_disabled_until = max(self.indoor_disabled_until, now + cooldown)
                self.indoor_slam.reset()
                self.indoor_slam_last_visited = 0
                self.indoor_exit_active = False
                self.indoor_probe_origin = None
                self.indoor_turn_lock = None
                self._stop_walk(cmds)
                self.next_action_at = now + 0.05
                return None

        self.indoor_exit_active = True
        fh, fw = frame.shape[:2]
        # Save one lightweight diagnostic minimap crop per minute while indoors (<1ms, best-effort;
        # never overwrite during pytest runs so real live captures stay preserved!)
        if (
            now - self.last_indoor_debug_snap_at >= 60.0
            and fw >= 320
            and fh >= 240
            and not os.environ.get("PYTEST_CURRENT_TEST")
        ):
            self.last_indoor_debug_snap_at = now
            try:
                import cv2 as _cv2
                from pathlib import Path as _Path
                _dbg = _Path("logs/debug-indoor-minimap.png")
                if _dbg.parent.is_dir():
                    _cv2.imwrite(str(_dbg), frame[0 : min(fh, 240), max(0, fw - 240) : fw])
            except Exception:
                pass

        # If a UI tooltip (e.g. "4:23 PM" clock box) is covering the minimap, park cursor to dismiss it!
        if plan.occluded:
            self._stop_walk(cmds)
            self.last_nav_pos = None
            self.last_cursor_park_at = now
            cmds.append(Command(op="mouse_move", x=int(fw * 0.04), y=int(fh * 0.50)))
            self.next_action_at = now + 0.25
            return BotStep(
                "INDOOR_SLAM",
                f"{label} 室内小地图被浮窗遮挡，移开鼠标恢复2D平面扫描",
                cmds,
                tick_hint=0.09,
            )

        if plan.target_bearing_deg is None:
            return None

        kind_zh = {
            "door_tip": "门廊入口",
            "door_push": "门口跨出",
            "local_frontier": "未探前沿",
            "global_frontier": "全局回溯",
            "perimeter_probe": "周界寻口",
        }.get(plan.target_kind, plan.target_kind)

        target_brg = plan.target_bearing_deg
        if cur_heading is None:
            # Minimap arrow transiently unreadable or untrusted: try a short forward probe for GPS
            # heading lock, but NEVER hold W endlessly into an indoor wall (S1/S8 134-step deadlock).
            if now - self.last_cursor_park_at >= 3.0:
                self.last_cursor_park_at = now
                cmds.append(Command(op="mouse_move", x=int(fw * 0.04), y=int(fh * 0.50)))
            if self.indoor_cal_pos is None:
                self.indoor_cal_pos = (snap.x, snap.y)
                self.indoor_cal_at = now
                self.indoor_cal_wait_since = 0.0
            cal_moved = dist_yards(
                self.indoor_cal_pos[0], self.indoor_cal_pos[1], snap.x, snap.y, self.grid.aspect
            )
            cal_elapsed = now - self.indoor_cal_at
            if cal_moved >= 0.7:
                self.indoor_cal_pos = (snap.x, snap.y)
                self.indoor_cal_at = now
                self.indoor_cal_wait_since = 0.0
            elif cal_elapsed >= 0.75:
                # Pressed against a wall during blind forward calibration: stop W first so stationary
                # minimap heading recovery can lock cleanly; if still unreadable, turn ~105 deg off the wall.
                self._stop_walk(cmds)
                arrow_visible = (
                    self.last_minimap_raw is not None
                    and (now - self.last_minimap_raw_at) <= 1.2
                    and now < self.minimap_arrow_untrusted_until
                )
                if arrow_visible:
                    if self.indoor_cal_wait_since <= 0.0:
                        self.indoor_cal_wait_since = now
                    if now - self.indoor_cal_wait_since < 0.85:
                        self.next_action_at = now + 0.18
                        return BotStep(
                            "INDOOR_SLAM",
                            f"{label} 2D小地图SLAM[{kind_zh}] 顶墙停步，等待小地图稳定复锁朝向",
                            cmds,
                            tick_hint=0.09,
                        )
                self.indoor_cal_turns += 1
                self.indoor_cal_pos = None
                self.indoor_cal_at = 0.0
                self.indoor_cal_wait_since = 0.0
                hold = int(min(620, max(240, 105.0 / max(self.turn_rate_dps, 1e-6) * 880.0)))
                issued = self._turn(cmds, "RIGHT", hold, before_heading=None, now=now, urgent=True)
                self.next_action_at = self._after_turn(now, hold, 0.15, issued)
                self.vision_events.append(
                    dict(event="indoor_cal_turn", pos=[snap.x, snap.y], tries=self.indoor_cal_turns)
                )
                return BotStep(
                    "INDOOR_SLAM",
                    f"{label} 2D小地图SLAM[{kind_zh}] 无朝向顶墙受阻，右转105°脱离后再校准",
                    cmds,
                    tick_hint=0.09,
                )
            self._ensure_walk(cmds, now)
            self.next_action_at = now + 0.35
            return BotStep(
                "INDOOR_SLAM",
                f"{label} 2D小地图SLAM[{kind_zh}] -> {target_brg:.0f}°(已探{plan.visited_count}格)，短步前移校准朝向",
                cmds,
                tick_hint=0.09,
            )

        self.indoor_cal_pos = None
        self.indoor_cal_at = 0.0
        self.indoor_cal_wait_since = 0.0
        self.indoor_cal_turns = 0

        self.last_nav_heading = cur_heading
        # Commit to an indoor turn target across consecutive ticks until aligned (or moved/expired/blocked)
        # so frontier jitter cannot flip 135 deg <-> 315 deg halfway through a multi-tick turn.
        if self.indoor_turn_lock is not None:
            locked_brg, locked_at, locked_pos = self.indoor_turn_lock
            if (0.0 <= now - locked_at <= 3.0
                    and dist_yards(*locked_pos, snap.x, snap.y, self.grid.aspect) < 1.5
                    and abs(angle_diff_deg(cur_heading, locked_brg)) > 35.0
                    and not self.indoor_slam.hit_direction(snap.x, snap.y, locked_brg, now)):
                target_brg = locked_brg
            else:
                self.indoor_turn_lock = None
        err = angle_diff_deg(cur_heading, target_brg)
        wall_ahead = self.indoor_slam.hit_direction(snap.x, snap.y, cur_heading, now)
        if wall_ahead:
            self.vision_events.append(dict(event="indoor_wall_veto", pos=[snap.x, snap.y],
                                           heading=round(cur_heading), alternate=round(target_brg)))
        if abs(err) > 45.0 or wall_ahead:
            if self.indoor_turn_lock is None and abs(err) > 45.0:
                self.indoor_turn_lock = (target_brg, now, (snap.x, snap.y))
            self.turn_spin_streak += 1
            if self.turn_spin_streak >= 5:
                self.turn_spin_streak = 0
                self.indoor_turn_lock = None
                if not wall_ahead:
                    self.est_heading = None
                    self.last_nav_pos = None
                    self._ensure_walk(cmds, now)
                    self.next_action_at = now + 0.42
                    return BotStep(
                        "INDOOR_SLAM",
                        f"{label} 2D小地图SLAM[{kind_zh}] 连续转向无收敛，前移校准GPS朝向",
                        cmds,
                        tick_hint=0.09,
                    )
                self._stop_walk(cmds)
                self.last_nav_pos = None
                self.indoor_slam.clear_target()
                key = "RIGHT" if err >= 0.0 else "LEFT"
                hold = int(min(650, max(240, 110.0 / max(self.turn_rate_dps, 1e-6) * 880.0)))
                self._turn(cmds, key, hold, before_heading=cur_heading, now=now, urgent=True)
                self.next_action_at = now + hold / 1000.0 + 0.14
                self.vision_events.append(dict(event="indoor_wall_escape", pos=[snap.x, snap.y],
                                               heading=round(cur_heading), key=key, hold_ms=hold))
                return BotStep(
                    "INDOOR_SLAM",
                    f"{label} 2D小地图SLAM[{kind_zh}] 顶墙转向反复受阻，大角度转向脱离并重算出口",
                    cmds,
                    tick_hint=0.08,
                )
            self._stop_walk(cmds)
            self.last_nav_pos = None
            key = "RIGHT" if err > 0.0 else "LEFT"
            hold = int(min(380, max(100, abs(err) / self.turn_rate_dps * 840.0)))
            self._turn(cmds, key, hold, before_heading=cur_heading, now=now)
            self.next_action_at = now + hold / 1000.0 + 0.11
            return BotStep(
                "INDOOR_SLAM",
                f"{label} 2D小地图SLAM[{kind_zh}] 转向{target_brg:.0f}°(偏{err:+.0f}°/已探{plan.visited_count}格/未探{plan.unvisited_px}格, {plan.elapsed_ms:.1f}ms)",
                cmds,
                tick_hint=0.08,
            )

        self.turn_spin_streak = 0
        self.indoor_turn_lock = None
        if abs(err) > 16.0:
            self._ensure_walk(cmds, now)
            if abs(err) > 26.0:
                self.last_nav_pos = None
            key = "RIGHT" if err > 0.0 else "LEFT"
            hold = int(min(210, max(55, abs(err) / self.turn_rate_dps * 680.0)))
            self._turn(cmds, key, hold, before_heading=cur_heading, now=now)
            self.next_action_at = now + hold / 1000.0 + 0.08
            return BotStep(
                "INDOOR_SLAM",
                f"{label} 2D小地图SLAM[{kind_zh}] 沿通道居中微调{target_brg:.0f}°(偏{err:+.0f}°/距{plan.dist_to_target_yd:.0f}码, {plan.elapsed_ms:.1f}ms)",
                cmds,
                tick_hint=0.08,
            )

        self._ensure_walk(cmds, now)
        self.next_action_at = now + 0.13
        return BotStep(
            "INDOOR_SLAM",
            f"{label} 2D小地图SLAM[{kind_zh}] 沿中轴前进{target_brg:.0f}°(距{plan.dist_to_target_yd:.0f}码/已探{plan.visited_count}格/未探{plan.unvisited_px}格, {plan.elapsed_ms:.1f}ms)",
            cmds,
            tick_hint=0.08,
        )

    def _moving_on_slope(self, scan):
        # Require genuine cruising speed: a slow wall-slide (<= ~1.5 yd/s) also makes terrain report
        # "advancing", but must NOT suppress the visual wall avoidance (it leads to wall-pushing stalls).
        return (self.terrain.kind == "advancing" and self.w_held and scan.valid
                and scan.slope_continuity >= 0.55 and not scan.dead_end
                and self.recent_speed_yps >= 3.0)

    def _proactive_visual_avoid(
        self,
        *,
        path: list[NavNode] | None = None,
        state: str = "WALK",
        frame: np.ndarray,
        snap: LampSnapshot,
        wp: NavNode,
        cur_heading: float | None,
        now: float,
        label: str,
        cmds: list[Command],
    ) -> BotStep | None:
        """Real-time OpenCV forward corridor scan & proactive pre-collision steering."""
        if snap.combat or now < self.visual_avoid_cooldown_until:
            return None
        # Precision doorway/stairs/NPC guard: never deflect away when entering a narrow doorway or NPC stall.
        wp_tag = (wp.tag or "").lower()
        near_precision = (
            wp.kind in ("npc", "vendor")
            or "door" in wp_tag
            or "stairs" in wp_tag
            or wp_tag.startswith(("chapel_", "npc_", "vendor_"))
        ) and dist_yards(snap.x, snap.y, wp.x, wp.y) <= 10.0
        if near_precision:
            self.visual_block_streak = 0
            return None

        rel_goal = (
            angle_diff_deg(cur_heading, bearing_yards_deg(snap.x, snap.y, wp.x, wp.y))
            if cur_heading is not None
            else 0.0
        )
        prefer_side = self.visual_steer_side if now <= self.visual_steer_until else 0
        scan = self._scan_corridor(frame, desired_rel_deg=rel_goal, prefer_side=prefer_side, include_features=True)
        self.last_visual_scan = scan
        self.last_visual_scan_at = now
        if not scan.valid:
            self.visual_block_streak = 0
            return None

        if not scan.center_blocked or self._moving_on_slope(scan):
            self.visual_block_streak = 0
            if now > self.visual_steer_until:
                self.visual_steer_side = 0
            return None

        self.visual_block_streak += 1
        # Temporal debounce: require 2 consecutive frames to ignore single-frame flicker/mobs,
        # except immediate stop when a full-width solid wall/fence/cliff fills the near viewport.
        # On walkable undulating 3D slopes (cruising smoothly at >= 3.8 yd/s with continuous ground
        # texture), require 3 consecutive frames so hills never trigger stop-and-spin spasms!
        immediate_dead_end = scan.dead_end and scan.center_risk >= 0.85
        req_streak = (
            3
            if (
                self.w_held
                and self.recent_speed_yps >= 3.8
                and scan.slope_continuity >= 0.55
                and not scan.dead_end
                and scan.center_risk < 0.78
            )
            else 2
        )
        if self.visual_block_streak < req_streak and not immediate_dead_end:
            return None

        # Track repeated visual blocks against the same macro waypoint (e.g. solid fence between
        # player & waypoint): if we've been visually blocked >= 5 times without closing distance
        # by 5+ yd, reroute on the macro graph (or switch patrol node) instead of bouncing forever!
        cur_wp_dist = dist_yards(snap.x, snap.y, wp.x, wp.y)
        if cur_wp_dist < self.wp_visual_best_dist - 5.0:
            self.wp_visual_best_dist = cur_wp_dist
            self.wp_visual_blocks = 1
        else:
            self.wp_visual_blocks += 1

        if self.wp_visual_blocks >= 5 and path is not None:
            self.wp_visual_blocks = 0
            self.visual_block_streak = 0
            self._stop_walk(cmds)
            if state == "VISION_GOAL" and self.visual_objective is not None:
                # Persistent visual objective NEVER gets discarded by an obstacle: mark the blocked
                # direction as a 2.5D edge, clear only the temporary road subpath, and replan around it!
                if cur_heading is not None and snap.has_coords:
                    self.grid.mark_blocked_edge(snap.x, snap.y, cur_heading)
                self.vision_goal_interrupted = True
                self.vision_goal_path = []
                self.local_subpath = []
                self.next_action_at = now + 0.25
                return BotStep(
                    "VISUAL_AVOID",
                    f"{label} 前方障碍阻断，保留视觉持续目标并重新绕障规划",
                    cmds,
                    tick_hint=0.08,
                )
            if len(path) >= 2 and wp.id >= 0 and self._reroute_around_blocked(path, wp, snap):
                self.next_action_at = now + 0.30
                return BotStep(
                    "VISUAL_AVOID",
                    f"{label} 路点#{wp.id}前方持续被视觉屏障阻断，自动沿路网改道({len(path)}步)",
                    cmds,
                    tick_hint=0.08,
                )
            if state == "PATROL" and path:
                path.clear()
                self.local_subpath = []
                self.next_action_at = now + 0.30
                return BotStep(
                    "VISUAL_AVOID",
                    f"{label} 前方持续被视觉屏障阻断，切换下一刷怪巡逻点",
                    cmds,
                    tick_hint=0.08,
                )

        # Only run 3D doorway-opening centering when indoors or approaching a tagged doorway/building
        # (never in open undulating 3D hills, where gaps between trees/hills look like false doorways!).
        allow_door_lock = (
            self.indoor_slam.active
            or "door" in wp_tag
            or wp_tag.startswith(("chapel_", "inn_", "crypt_"))
        )
        if not scan.dead_end and allow_door_lock:
            door = scan_doorway_opening(frame)
            if door.found and door.is_framed_doorway and door.door_score >= 0.56:
                steer_deg = door.door_angle_deg
                if abs(steer_deg) <= 10.0:
                    self.visual_block_streak = 0
                    return None
                key = "RIGHT" if steer_deg > 0.0 else "LEFT"
                dir_zh = "右" if steer_deg > 0.0 else "左"
                self._ensure_walk(cmds, now)
                hold = int(min(200, max(70, abs(steer_deg) / self.turn_rate_dps * 720.0)))
                self.last_nav_pos = None
                self.visual_block_streak = 0
                self.visual_avoid_cooldown_until = now + 0.30
                self._turn(cmds, key, hold, before_heading=cur_heading, now=now)
                self.next_action_at = now + hold / 1000.0 + 0.09
                return BotStep(
                    "DOOR_EXIT",
                    f"{label} OpenCV识别前方门洞(偏{steer_deg:+.0f}°/通透{door.door_score:.2f})，向{dir_zh}对准穿过",
                    cmds,
                    tick_hint=0.08,
                )

        steer_deg = scan.best_steer_deg
        if abs(steer_deg) < 8.0:
            steer_deg = float(prefer_side or self.unstick_side or 1) * 38.0
        # Never slam a 78-deg near-perpendicular pivot off a single frame: cap the arc, and honour
        # the active side commitment so the body actually finishes one arc before re-deciding.
        # Keep obstacle-avoidance side commitment (`visual_steer_side`) authoritative over a stale
        # goal-realign `turn_commit_side`, otherwise returning to face the same wall ping-pongs!
        steer_deg = max(-45.0, min(45.0, steer_deg))
        if now < self.visual_steer_until and self.visual_steer_side:
            if steer_deg * self.visual_steer_side < 0.0:
                steer_deg = -steer_deg
        elif now < self.turn_commit_until and self.turn_commit_side and steer_deg * self.turn_commit_side < 0.0:
            steer_deg = -steer_deg
        side = 1 if steer_deg > 0.0 else -1
        self.visual_steer_side = side
        self.visual_steer_until = now + 4.0
        self.visual_block_streak = 0
        self.visual_avoid_cooldown_until = now + 0.35
        self.visual_avoids += 1

        def _project_point(heading_deg: float, yards: float) -> tuple[float, float] | None:
            rad = math.radians(heading_deg)
            px = snap.x + yards * math.sin(rad) / self.grid.aspect[0]
            py = snap.y - yards * math.cos(rad) / self.grid.aspect[1]
            if not (0.5 < px < 99.5 and 0.5 < py < 99.5):
                return None
            if self.grid.is_blocked(self.grid.to_cell(px, py)):
                return None
            return (round(px, 2), round(py, 2))

        key = "RIGHT" if side > 0 else "LEFT"
        dir_zh = "右" if side > 0 else "左"

        if scan.dead_end:
            # Full-width fence/building/cliff ahead -> STOP W before impact & turn parallel!
            # NOTE: Never persist unconfirmed visual scans into obstacles.json (only real WALL_LEARN
            # physical stalls write permanent cells) so dark shadows can never poison the map.
            self._stop_walk(cmds)
            self.last_nav_pos = None
            if now - self.visual_dead_end_at <= 12.0:
                self.visual_dead_end_hits += 1
            else:
                self.visual_dead_end_hits = 1
            self.visual_dead_end_at = now
            if cur_heading is not None:
                avoid_pt = _project_point((cur_heading + steer_deg) % 360.0, 12.0)
                if avoid_pt is not None:
                    self.local_subpath = [avoid_pt, (wp.x, wp.y)]
            hold = int(min(480, max(180, abs(steer_deg) / self.turn_rate_dps * 880.0)))
            issued = self._turn(cmds, key, hold, before_heading=cur_heading, now=now)
            self.next_action_at = self._after_turn(now, hold, 0.14, issued)
            return BotStep(
                "VISUAL_AVOID",
                f"{label} OpenCV实时扫障(满屏障 中{scan.center_risk:.2f}/左{scan.left_risk:.2f}/右{scan.right_risk:.2f})，"
                f"提前停步向{dir_zh}转{abs(steer_deg):.0f}°绕行 ({scan.elapsed_ms:.1f}ms)",
                cmds,
                tick_hint=0.08,
            )

        # Open corridor/gate visible -> glide smoothly into the open gap without hitting the barrier!
        if abs(steer_deg) >= 34.0:
            self._stop_walk(cmds)
            hold = int(min(320, max(110, abs(steer_deg) / self.turn_rate_dps * 840.0)))
        else:
            self._ensure_walk(cmds, now)
            hold = int(min(220, max(75, abs(steer_deg) / self.turn_rate_dps * 720.0)))
        self.last_nav_pos = None
        if cur_heading is not None:
            avoid_pt = _project_point((cur_heading + steer_deg) % 360.0, 9.5)
            if avoid_pt is not None:
                tail = self.local_subpath[1:] if len(self.local_subpath) > 1 else [(wp.x, wp.y)]
                self.local_subpath = [avoid_pt] + tail
        issued = self._turn(cmds, key, hold, before_heading=cur_heading, now=now)
        self.next_action_at = self._after_turn(now, hold, 0.12, issued)
        return BotStep(
            "VISUAL_AVOID",
            f"{label} OpenCV实时扫障(中{scan.center_risk:.2f}/左{scan.left_risk:.2f}/右{scan.right_risk:.2f})，"
            f"主动向{dir_zh}绕避{abs(steer_deg):.0f}° ({scan.elapsed_ms:.1f}ms)",
            cmds,
            tick_hint=0.08,
        )

    def _wall_bypass(
        self, snap: LampSnapshot, waypoint: NavNode, cell: tuple[int, int], heading: float, now: float
    ) -> list[tuple[float, float]]:
        """Group nearby impacts on the same face and commit to a lateral detour."""
        contacts = self.wall_contacts
        if contacts:
            last = contacts[-1]
            adjacent = math.hypot(cell[0] - last[0], cell[1] - last[1]) <= 6
            if (not adjacent or now - self.last_wall_contact_at > 30.0
                    or abs(angle_diff_deg(self.wall_normal, heading)) > 70.0):
                contacts.clear()
                self.wall_tangent = None
        self.last_wall_contact_at = now
        if not contacts:
            self.wall_normal = heading
            self.wall_bypass_origin = None
        contacts.append(cell)
        del contacts[:-6]
        if len(contacts) < 3:
            return []
        if self.wall_bypass_origin and self.grid.dist_yards(*self.wall_bypass_origin, snap.x, snap.y) < 6.0:
            return []

        if self.wall_tangent is None:
            # Infer the face from distinct impact cells when possible. For
            # coincident hits, use the perpendicular to the first approach.
            tangent = self.wall_normal + 90.0
            far = max(contacts, key=lambda c: math.hypot(c[0] - cell[0], c[1] - cell[1]))
            if far != cell:
                along = math.degrees(math.atan2(cell[0] - far[0], far[1] - cell[1]))
                if 45 <= abs(angle_diff_deg(self.wall_normal, along)) <= 135:
                    tangent = along
            goal_heading = bearing_yards_deg(snap.x, snap.y, waypoint.x, waypoint.y)
            if abs(angle_diff_deg(tangent, goal_heading)) > 90:
                tangent += 180
            self.wall_tangent = tangent % 360.0

        normal = math.radians(self.wall_normal)
        scale = self.grid.cell_yards
        # Try committed tangent first; if blocked by an L-corner, flip +180 deg.
        # Requiring clear line_has_obstacle ensures an enclosed room (blocked on both sides)
        # falls through cleanly to full local A* doorway search!
        for cand_tangent in (self.wall_tangent, (self.wall_tangent + 180.0) % 360.0):
            along = math.radians(cand_tangent)
            for along_cells in (6.0, 4.5):
                tx = snap.x + scale * (along_cells * math.sin(along) - 1.5 * math.sin(normal)) / self.grid.aspect[0]
                ty = snap.y - scale * (along_cells * math.cos(along) - 1.5 * math.cos(normal)) / self.grid.aspect[1]
                if (not (0 < tx < 100 and 0 < ty < 100)
                        or self.grid.is_blocked(self.grid.to_cell(tx, ty))
                        or self.grid.line_has_obstacle(snap.x, snap.y, tx, ty)):
                    continue
                bypass = self.grid.plan(snap.x, snap.y, tx, ty, allow_relaxation=False)
                if bypass:
                    self.wall_tangent = cand_tangent
                    self.wall_bypass_origin = (snap.x, snap.y)
                    return bypass
        return []

    def _reroute_around_blocked(
        self, path: list[NavNode], wp: NavNode, snap: LampSnapshot
    ) -> bool:
        """Ban an unreachable intermediate graph node (e.g. fence/wall) and reroute via alternate road."""
        if not path or wp.id < 0 or not snap.has_coords:
            return False
        final_node = path[-1]
        if wp.id == final_node.id or (wp.tag or "").startswith(("chapel_", "npc_", "vendor_")):
            return False
        avoid = self.blocked_graph_nodes | {wp.id}
        alt = (
            self.graph.plan_to_node(snap.x, snap.y, final_node.id, avoid_nodes=avoid)
            if final_node.id >= 0
            else self.graph.plan_to_pos(snap.x, snap.y, final_node.x, final_node.y, avoid_nodes=avoid)
        )
        if not alt or any(node.id == wp.id for node in alt):
            return False
        self.blocked_graph_nodes.add(wp.id)
        path[:] = alt
        self.local_subpath = []
        self.local_goal_id = None
        self.wp_wall_hits.pop(wp.id, None)
        return True

    def _ensure_patrol_path(self, snap: LampSnapshot, *, prefer_kind: str) -> list[NavNode]:
        if self.path:
            return self.path
        if not snap.has_coords or not self.graph.nodes:
            return []

        if not self.patrol_targets:
            lvl = max(1, min(10, (snap.level if snap.v2_ready else self.last_level) + self.level_band_offset))
            pool = self.graph.nodes_by_kind(prefer_kind, level=lvl)
            if not pool:
                pool = sorted(self.graph.nodes.values(), key=lambda n: n.id)
            # In quest mode, keep patrol near wherever this quest has actually produced kills.
            # No table: the focus centre is learned, so a quest nobody configured gets the same
            # treatment as a hand-mapped one. With nothing learned the nearest-neighbour ordering
            # below already keeps the walk local, so there is nothing to fake.
            if self.mode == "quest" and prefer_kind == "grind":
                focus = self._quest_kill_centre(snap)
                if focus is not None:
                    all_grind = self.graph.nodes_by_kind("grind")
                    fx, fy = focus
                    near = [n for n in all_grind if dist_yards(n.x, n.y, fx, fy) <= 90.0]
                    if near:
                        pool = near
            # Order grind nodes as a smooth local nearest-neighbor ring from the player's
            # current position instead of raw node-ID order (avoids 180-deg U-turns & cross-town sprints).
            rem = {n.id: n for n in pool}
            cur_x, cur_y = snap.x, snap.y
            ordered: list[NavNode] = []
            while rem:
                nxt = min(rem.values(), key=lambda n: dist_yards(cur_x, cur_y, n.x, n.y))
                ordered.append(nxt)
                cur_x, cur_y = nxt.x, nxt.y
                del rem[nxt.id]
            self.patrol_targets = [n.id for n in ordered]
            if len(ordered) > 1 and dist_yards(snap.x, snap.y, ordered[0].x, ordered[0].y) < 10.0:
                self.patrol_cursor = 1
            else:
                self.patrol_cursor = 0

        for _ in range(len(self.patrol_targets)):
            goal_id = self.patrol_targets[self.patrol_cursor]
            self.patrol_cursor = (self.patrol_cursor + 1) % len(self.patrol_targets)
            planned = self.graph.plan_to_node(snap.x, snap.y, goal_id, avoid_nodes=self.blocked_graph_nodes)
            if planned:
                self.path = planned
                return self.path
        return []

    def _handle_walk_only(self, snap: LampSnapshot, frame: np.ndarray, now: float) -> BotStep:
        if not snap.has_coords:
            return BotStep("WALK", "等待地图坐标同步")
        if self.goto_xy is not None:
            gx, gy = self.goto_xy
            if dist_yards(snap.x, snap.y, gx, gy) <= 6.0:
                cmds: list[Command] = []
                self._stop_walk(cmds)
                return BotStep("DONE", f"已自主绕障到达坐标 ({gx:.2f}, {gy:.2f})", cmds, done=True)
            if not self.path:
                self.path = [NavNode(id=-1, x=gx, y=gy, kind="road")]
            return self._follow_path(
                self.path, snap, frame, now, state="WALK", label=f"直奔({gx:.1f},{gy:.1f})", arrive_radius=0.16
            )
        if self.goto_npc:
            if not self.path:
                target = next(
                    (n for n in self.graph.nodes.values() if n.tag == self.goto_npc), None
                )
                if target is None:
                    cmds: list[Command] = []
                    self._stop_walk(cmds)
                    return BotStep("DONE", f"未在路网中找到节点 {self.goto_npc}", cmds, done=True)
                if math.hypot(target.x - snap.x, target.y - snap.y) <= 0.45:
                    cmds = []
                    self._stop_walk(cmds)
                    return BotStep("DONE", f"已到达指定节点 {self.goto_npc}", cmds, done=True)
                self.path = self.graph.plan_to_node(snap.x, snap.y, target.id, avoid_nodes=self.blocked_graph_nodes)
            return self._follow_path(
                self.path, snap, frame, now, state="WALK", label=f"前往{self.goto_npc}"
            )

        path = self._ensure_patrol_path(snap, prefer_kind="grind")
        if not path:
            cmds = []
            self._stop_walk(cmds)
            return BotStep("WALK", "路网为空或不可达，请先录制地图", cmds)
        return self._follow_path(path, snap, frame, now, state="WALK", label="路网巡游")

    # ------------------------------------------------------------------
    # High-Priority Persistent Visual Objectives (VLM / LLM / OpenCV)
    # ------------------------------------------------------------------
    def _plan_visual_objective_path(
        self, obj: VisualObjective, snap: LampSnapshot | None
    ) -> list[NavNode]:
        tx, ty = obj.target_x, obj.target_y
        tag = f"vision_{obj.kind}"
        if snap is not None and snap.has_coords:
            d = dist_yards(snap.x, snap.y, tx, ty)
            if self.graph.nodes and d > 22.0:
                road_path = self.graph.plan_to_pos(
                    snap.x, snap.y, tx, ty, avoid_nodes=self.blocked_graph_nodes
                )
                if road_path:
                    # Append the exact visual target after the nearest road node so we arrive accurately
                    tail = road_path[-1]
                    if dist_yards(tail.x, tail.y, tx, ty) > 6.0:
                        road_path.append(NavNode(id=-1, x=tx, y=ty, kind="road", tag=tag))
                    return road_path
            self.local_subpath = self.grid.plan(snap.x, snap.y, tx, ty)
        return [NavNode(id=-1, x=tx, y=ty, kind="road", tag=tag)]

    def _repel_dropped_spot(self, x: float, y: float, now: float) -> bool:
        """True while a spot we had to abandon is still cooling down.

        Reachability failures are not "that goal was wrong", they are "that place cannot be walked
        to from here". Without a memory of them the next scout or the next sweep ring proposes the
        same corner, and the run turns into a loop: 19 goal drops and ten minutes without a single
        quest kill is what that looks like in the log.
        """
        for cell, until in list(self.dropped_spots.items()):
            if until <= now:
                del self.dropped_spots[cell]
                continue
            if dist_yards(x, y, cell[0], cell[1]) <= GOAL_DROP_REPEL_YD:
                return True
        return False

    def _remember_dropped_spot(self, obj, snap: LampSnapshot | None, now: float) -> None:
        """Ban the place an unreachable goal pointed at (or where we stood when it failed)."""
        if obj is not None and obj.kind in GOAL_DROP_REPEL_EXEMPT_KINDS:
            return
        x = y = None
        if obj is not None and (obj.target_x > 0.0 or obj.target_y > 0.0):
            x, y = obj.target_x, obj.target_y
        elif snap is not None and snap.has_coords:
            x, y = snap.x, snap.y
        if x is None or y is None:
            return
        self.dropped_spots[self._quest_cell(x, y)] = now + GOAL_DROP_REPEL_S

    def set_visual_objective(
        self, obj: VisualObjective, *, snap: LampSnapshot | None = None
    ) -> None:
        """Install a high-priority persistent visual objective (survives obstacles, combat, loot, rest)."""
        # A spot we just failed to reach is not a goal, it is a trap we already measured. The
        # exceptions are the player's own /vf wp marker and a quest NPC's '?', both of which are
        # orders rather than guesses.
        if obj.source != "guide" and obj.kind not in GOAL_DROP_REPEL_EXEMPT_KINDS:
            if self._repel_dropped_spot(obj.target_x, obj.target_y, self.now):
                # Safety valve: a ban that outlives every alternative is a deadlock, not a memory.
                # If nothing has been installed for a while, forget the bans and take the goal.
                if self.now - self.last_goal_installed_at < 20.0:
                    return
                self.dropped_spots.clear()
        self.last_goal_installed_at = self.now
        self.visual_objective = obj
        self.vision_goal_interrupted = False
        self.local_subpath = []
        self.local_goal_id = None
        self.vision_goal_path = self._plan_visual_objective_path(obj, snap)

    def clear_visual_objective(self, reason: str = "") -> None:
        """Drop the persistent goal and remember WHY, so the log can explain the sudden wandering."""
        if self.visual_objective is not None and reason:
            self.last_goal_drop = {
                "reason": reason,
                "kind": self.visual_objective.kind,
                "desc": self.visual_objective.description[:24],
                "at": self.vision_last_tick_at,
            }
        self.visual_objective = None
        self.vision_goal_path = []
        self.vision_goal_interrupted = False

    def _vision_route_bearing(
        self, snap: LampSnapshot, obj: VisualObjective, now: float
    ) -> float | None:
        """Bearing along the recorded road to a far visual goal, instead of straight at it.

        `vision_goal_path` already exists -- `_plan_visual_objective_path` fills it from the nav
        graph the moment the goal is installed -- but the vision-first loop steers at the GOAL
        bearing and never consults it. For a goal 140-166 yd away on the far side of the village
        that means walking into the chapel wall: the 09:02-09:07 run asked for "任务刷怪区 (距166码)"
        from a 1.2 x 1.7 yd pocket and pushed at the stonework for four minutes.

        This is used only as a HINT, and only when the map says the straight line is a wall, so a
        goal across open country is still walked straight (the reflex eye is faster than the road).
        """
        if not snap.has_coords:
            return None
        if not self.vision_goal_path or now - self.vision_route_planned_at >= 2.0:
            self.vision_goal_path = self._plan_visual_objective_path(obj, snap)
            self.vision_route_planned_at = now
        path = self.vision_goal_path
        if not path:
            return None
        i = 0
        while i < len(path) and dist_yards(snap.x, snap.y, path[i].x, path[i].y) < 4.0:
            i += 1
        if i >= len(path):
            return None
        return bearing_yards_deg(snap.x, snap.y, path[i].x, path[i].y)

    def _handle_visual_objective(
        self, snap: LampSnapshot, frame: np.ndarray, now: float
    ) -> BotStep | None:
        obj = self.visual_objective
        if obj is None or not snap.has_coords:
            return None

        if obj.expires_at > 0.0 and now > obj.expires_at:
            self.clear_visual_objective("目标过期")
            return None

        dist_yd = dist_yards(snap.x, snap.y, obj.target_x, obj.target_y)
        if dist_yd <= obj.arrive_radius_yd:
            cmds: list[Command] = []
            self._stop_walk(cmds)
            desc = obj.description
            self.clear_visual_objective("已抵达")
            self.patrol_targets = []  # re-center subsequent patrol/quest scan around arrived landmark!
            self.path = []
            self.local_subpath = []
            self.next_action_at = now + 0.15
            return BotStep("VISION_GOAL", f"已抵达视觉持续目标：{desc}", cmds, tick_hint=0.08)

        if dist_yd < obj.best_dist_yd - 4.0:
            obj.best_dist_yd = round(dist_yd, 1)
            obj.last_progress_at = now

        if (now - obj.last_progress_at >= 25.0 and obj.reroutes >= 2) or obj.reroutes >= 6:
            # Two reroutes and 25 s without closing ANY distance means the goal is not "far", it is
            # unreachable from here -- the reflex eye can steer around obstacles forever and never
            # get closer. Drop it AND remember the place: without the memory the next scout proposes
            # the same corner and the run spends a third of its time in detour states, which is
            # exactly what the 07:10 run did (20% VISION_DETOUR + 11% VISUAL_AVOID).
            self._remember_dropped_spot(obj, snap, now)
            self._penalize_dropped_scene(obj, now, "no_progress")
            self.vision_events.append(
                {
                    "event": "goal_dropped",
                    "kind": obj.kind,
                    "source": obj.source,
                    "reroutes": obj.reroutes,
                    "reason": "no_progress",
                    "description": obj.description[:40],
                    "repel_s": GOAL_DROP_REPEL_S,
                }
            )
            self.clear_visual_objective("25s无进展/重试过多")
            return None

        resumed_note = ""
        if self.vision_goal_interrupted or not self.vision_goal_path:
            if self.vision_goal_interrupted:
                obj.interrupt_count += 1
                obj.reroutes += 1
                self.vision_goal_resumes += 1
                self.vision_goal_interrupted = False
                resumed_note = f"[恢复第{obj.interrupt_count}次]"
            self.vision_goal_path = self._plan_visual_objective_path(obj, snap)
            self.local_goal_id = None

        lbl = f"视觉持续目标{resumed_note}({obj.description[:14]})"
        step = self._follow_path(
            self.vision_goal_path,
            snap,
            frame,
            now,
            state="VISION_GOAL",
            label=lbl,
            arrive_radius=max(0.16, obj.arrive_radius_yd / 36.0),
        )
        # If _follow_path finished the temporary road chain but we're still > arrive_radius_yd from
        # the exact visual target, immediately re-plan the final direct leg on next tick!
        if not self.vision_goal_path and dist_yards(snap.x, snap.y, obj.target_x, obj.target_y) > obj.arrive_radius_yd:
            self.vision_goal_path = [NavNode(id=-1, x=obj.target_x, y=obj.target_y, kind="road", tag=f"vision_{obj.kind}")]
        return step

    def _update_multimodal_perception(
        self,
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        *,
        minimap_hdg: float | None = None,
        walking: bool = False,
    ) -> None:
        """Update continuous video Optical Flow 3D, Async Depth 3D ONNX, and Outdoor Minimap 2D."""
        cur_hdg = minimap_hdg if minimap_hdg is not None else self.est_heading
        turning = now < self.turn_busy_until or now < self.turn_predicted_until
        # Layer B/C/A run live during normal navigation AND CORPSE_RUN (`snap.ready` is always False
        # while in ghost form, so excluding `player_ghost` / `not ready` left 2026-12-19 corpse runs
        # completely blind to Depth 3D, Optical Flow 3D, and Outdoor Minimap 2D lookahead!).
        ghost_nav = bool(snap.player_ghost and snap.has_coords and not snap.player_dead)
        interrupted = (
            snap.combat
            or snap.player_dead
            or snap.mode in (1, 2, 3)
            or snap.service_panel
            or snap.inventory_panel
            or not (snap.ready or ghost_nav)
        )

        # Layer B: Multi-frame Optical Flow 3D (<1 ms/frame, runs continuously on PC & J1900)
        if interrupted or self.indoor_slam.active:
            self.flow_engine.reset()
            self.last_flow_scan = None
        else:
            fscan = self.flow_engine.update(
                frame,
                now,
                w_held=self.w_held,
                turning=turning,
                cur_heading_deg=cur_hdg,
                gps_moving_fast=(self.recent_speed_yps >= 3.0),
                pos=(snap.x, snap.y) if snap.has_coords else None,
                aspect=self.grid.aspect,
            )
            if fscan.valid:
                self.last_flow_scan = fscan
                self.last_flow_at = now

        # Layer C: Async Monocular 3D Depth ONNX (non-blocking background thread on PC; auto-disabled on slow CPU)
        if self.depth_engine is not None and self.depth_engine.available and not self.depth_engine.auto_disabled:
            if not interrupted and not self.indoor_slam.active:
                self.depth_engine.submit(frame, now, heading_deg=cur_hdg)
                dscan = self.depth_engine.latest(now, cur_heading_deg=cur_hdg)
                if dscan.valid:
                    self.last_depth_scan = dscan
                    self.last_depth_at = now

        # Layer A: Self-Supervised Outdoor Minimap 2D Reader (360-deg top-down map, ~4.5 Hz)
        if snap.drowning and snap.has_coords and snap.zone_hash and cur_hdg is not None:
            self.minimap_nav.record_blocked_ahead(
                snap.zone_hash, (snap.x, snap.y), cur_hdg, now, dist_ahead_yd=4.0
            )
        if not interrupted and not self.indoor_slam.active and (now - self.last_minimap_nav_at) >= 0.22:
            self.last_minimap_nav_at = now
            goal_hdg: float | None = None
            if self.visual_objective is not None:
                goal_hdg = self.visual_objective.compass_bearing_deg
            elif self.goto_xy is not None and snap.has_coords:
                goal_hdg = bearing_yards_deg(snap.x, snap.y, self.goto_xy[0], self.goto_xy[1])
            elif self.quest_route and snap.has_coords:
                wp = self.quest_route[0]
                goal_hdg = bearing_yards_deg(snap.x, snap.y, wp.x, wp.y)
            mscan = self.minimap_nav.scan(
                frame,
                zone_hash=snap.zone_hash,
                cur_heading_deg=cur_hdg,
                goal_bearing_deg=goal_hdg,
                pos=(snap.x, snap.y) if snap.has_coords else None,
                aspect=self.grid.aspect,
                now=now,
                allow_walk_learn=walking,
            )
            if mscan.valid:
                self.last_minimap_scan = mscan
                # Feed 360-deg minimap terrain knowledge into world-anchored PassabilityMap
                if mscan.model_ready:
                    for ri, near_r in enumerate(mscan.ray_near_risk):
                        comp = float(ri * 10)
                        if near_r >= 0.72:
                            self.passmap.mark(comp, now, blocked=True, weight=0.35)
                        elif near_r <= 0.22 and mscan.ray_clear_yd[ri] >= 22.0:
                            self.passmap.mark(comp, now, blocked=False, weight=0.20)
                elif mscan.ray_near_risk:
                    for ri, near_r in enumerate(mscan.ray_near_risk):
                        comp = float(ri * 10)
                        if near_r >= 0.38:
                            self.passmap.mark(comp, now, blocked=True, weight=0.25 if near_r >= 0.72 else 0.16)
                        elif near_r <= 0.10 and mscan.ray_clear_yd[ri] >= 30.0:
                            self.passmap.mark(comp, now, blocked=False, weight=0.12)

    def _scan_corridor(
        self,
        frame: np.ndarray,
        *,
        desired_rel_deg: float = 0.0,
        prefer_side: int = 0,
        include_features: bool = False,
    ) -> VisualCorridorScan:
        """Run OpenCV 9-sector corridor scan and fuse with live Depth 3D, Optical Flow 3D & Minimap 2D."""
        model = self.corridor_model if self.corridor_model.ready else None
        base = scan_forward_corridor(
            frame,
            desired_rel_deg=desired_rel_deg,
            prefer_side=prefer_side,
            learned_model=model,
            include_features=include_features,
        )
        # Preserve monkeypatched scan_forward_corridor returns intact in isolated unit tests.
        if scan_forward_corridor is not _ORIG_SCAN_FORWARD_CORRIDOR or not base.valid:
            return base
        now = self.now
        dscan = (
            self.last_depth_scan
            if (self.last_depth_scan is not None and self.last_depth_scan.valid and 0.0 <= now - self.last_depth_at <= 0.45)
            else None
        )
        fscan = (
            self.last_flow_scan
            if (self.last_flow_scan is not None and self.last_flow_scan.valid and 0.0 <= now - self.last_flow_at <= 0.35)
            else None
        )
        mscan = (
            self.last_minimap_scan
            if (self.last_minimap_scan is not None and self.last_minimap_scan.valid and 0.0 <= now - self.last_minimap_nav_at <= 0.8)
            else None
        )
        return fuse_visual_corridor(
            base,
            depth=dscan,
            flow=fscan,
            minimap=mscan,
            desired_rel_deg=desired_rel_deg,
            prefer_side=prefer_side,
        )

    def _current_structural_signature(
        self,
        frame: np.ndarray | None,
        cur_hdg: float | None,
        *,
        scan: VisualCorridorScan | None = None,
        include_door: bool = False,
    ) -> StructuralSignature | None:
        sc = scan if (scan is not None and scan.valid) else self.last_visual_scan
        if (sc is None or not sc.valid) and frame is not None:
            sc = self._scan_corridor(frame)
        if sc is None or not sc.valid:
            return None
        goal_rel: float | None = None
        if cur_hdg is not None and self.visual_objective is not None:
            goal_rel = angle_diff_deg(cur_hdg, self.visual_objective.compass_bearing_deg)
        door = None
        if include_door and frame is not None and sc.center_blocked:
            door = scan_doorway_opening(frame)
        return extract_structural_signature(sc, goal_rel_deg=goal_rel, door=door)

    def _apply_corridor_calibration(
        self,
        zone_hash: int,
        pos: tuple[float, float],
        features: tuple[float, ...],
        prior_risk: float,
        label: float,
        now: float,
        *,
        reason: str,
    ) -> bool:
        """Apply one physically verified clear/blocked update with spatial/time anti-spam guard."""
        lbl_int = 1 if float(label) >= 0.5 else 0
        # Avoid drowning obstacle signals with hundreds of trivial already-open green-grass frames.
        if (
            lbl_int == 0
            and float(prior_risk) <= 0.14
            and self.corridor_model.trained_neg >= max(40, self.corridor_model.trained_pos * 2)
        ):
            return False
        if self.last_corridor_cal_pos is not None:
            lz, lx, ly, ll = self.last_corridor_cal_pos
            if (
                lz == zone_hash
                and ll == lbl_int
                and (now - self.last_corridor_cal_at) < 6.0
                and dist_yards(lx, ly, pos[0], pos[1], zone_hash=zone_hash) < 2.0
            ):
                return False
        prob = self.corridor_model.online_update(
            features,
            float(lbl_int),
            weight=1.25 if lbl_int == 1 else 1.0,
        )
        if prob is None:
            return False
        self.vision_calibrations += 1
        self.last_corridor_cal_at = now
        self.last_corridor_cal_pos = (int(zone_hash), float(pos[0]), float(pos[1]), lbl_int)
        self.vision_events.append(
            {
                "event": "vision_calibrated",
                "label": lbl_int,
                "reason": reason,
                "prior_risk": round(float(prior_risk), 3),
                "new_prob": round(float(prob), 3),
                "pos_n": self.corridor_model.trained_pos,
                "neg_n": self.corridor_model.trained_neg,
                "ready": self.corridor_model.ready,
            }
        )
        return True

    def _observe_corridor_calibration(
        self,
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        *,
        minimap_hdg: float | None = None,
        walking: bool = False,
    ) -> None:
        """Self-calibrate OpenCV sector traversability online from verified straight-line GPS motion."""
        interrupted = (
            snap.combat
            or snap.player_dead
            or snap.player_ghost
            or snap.drowning
            or snap.mode in (1, 2, 3)
            or snap.service_panel
            or snap.inventory_panel
            or not snap.ready
            or not snap.has_coords
            or not snap.zone_hash
            or self.indoor_slam.active
        )
        if interrupted:
            self.corridor_probe = None
            return
        cur_hdg = minimap_hdg if minimap_hdg is not None else self.est_heading
        if cur_hdg is None:
            self.corridor_probe = None
            return

        if self.corridor_probe is not None:
            p_zone, p_pos, p_hdg, p_feats, p_risk, p_at = self.corridor_probe
            dt = now - p_at
            hdg_err = abs(angle_diff_deg(p_hdg, cur_hdg))
            dx = (snap.x - p_pos[0]) * self.grid.aspect[0]
            dy = (snap.y - p_pos[1]) * self.grid.aspect[1]
            moved = math.hypot(dx, dy)
            rad = math.radians(p_hdg)
            forward = dx * math.sin(rad) - dy * math.cos(rad)
            if (
                snap.zone_hash != p_zone
                or dt < 0.0
                or dt > 2.4
                or not self.w_held
                or now < self.turn_busy_until
                or hdg_err > 15.0
                or moved > max(2.5, 12.0 * max(0.3, dt))
            ):
                self.corridor_probe = None
            elif dt >= 0.55 and forward >= 2.6:
                self._apply_corridor_calibration(
                    p_zone, p_pos, p_feats, p_risk, 0.0, now, reason="forward_walk"
                )
                self.corridor_probe = None
            elif dt >= 1.25 and moved <= 0.45:
                self._apply_corridor_calibration(
                    p_zone, p_pos, p_feats, p_risk, 1.0, now, reason="wall_pin"
                )
                self.minimap_nav.record_blocked_ahead(p_zone, p_pos, p_hdg, now)
                self.corridor_probe = None

        if (
            self.corridor_probe is None
            and walking
            and now >= self.escape_until
            and (now - self.last_corridor_cal_at) >= 0.4
        ):
            scan = self.last_visual_scan
            if (
                scan is None
                or not scan.valid
                or scan.sector_features is None
                or (now - self.last_visual_scan_at) > 0.4
            ):
                if (now - self.last_corridor_feat_at) < 0.6:
                    return
                self.last_corridor_feat_at = now
                scan = self._scan_corridor(frame, include_features=True)
            if (
                scan is not None
                and scan.valid
                and scan.sector_features is not None
                and len(scan.sector_features) == 9
                and len(scan.sector_features[4]) == 16
            ):
                self.corridor_probe = (
                    int(snap.zone_hash),
                    (float(snap.x), float(snap.y)),
                    float(cur_hdg),
                    tuple(float(v) for v in scan.sector_features[4]),
                    float(scan.center_risk),
                    now,
                )

    def _record_corridor_blocked(
        self,
        snap: LampSnapshot,
        cur_hdg: float | None,
        now: float,
        reason: str,
        *,
        frame: np.ndarray | None = None,
        scan: VisualCorridorScan | None = None,
    ) -> bool:
        """Feed a confirmed physical wall collision into the online OpenCV & Minimap models."""
        if not snap.has_coords or not snap.zone_hash or self.indoor_slam.active:
            return False
        if cur_hdg is not None:
            self.minimap_nav.record_blocked_ahead(
                snap.zone_hash, (float(snap.x), float(snap.y)), cur_hdg, now
            )
        if self.corridor_probe is not None:
            p_zone, p_pos, p_hdg, p_feats, p_risk, p_at = self.corridor_probe
            if (
                p_zone == snap.zone_hash
                and 0.0 <= now - p_at <= 3.0
                and dist_yards(p_pos[0], p_pos[1], snap.x, snap.y, zone_hash=p_zone) <= 2.2
                and (cur_hdg is None or abs(angle_diff_deg(p_hdg, cur_hdg)) <= 20.0)
            ):
                self.corridor_probe = None
                return self._apply_corridor_calibration(
                    p_zone, p_pos, p_feats, p_risk, 1.0, now, reason=reason
                )
        if not (self.w_held and now >= self.turn_busy_until):
            return False
        sc = scan if (scan is not None and scan.valid and scan.sector_features is not None) else None
        if sc is None and frame is not None:
            sc = self._scan_corridor(frame, include_features=True)
        if (
            sc is not None
            and sc.valid
            and sc.sector_features is not None
            and len(sc.sector_features) == 9
            and len(sc.sector_features[4]) == 16
        ):
            return self._apply_corridor_calibration(
                snap.zone_hash,
                (float(snap.x), float(snap.y)),
                tuple(float(v) for v in sc.sector_features[4]),
                float(sc.center_risk),
                1.0,
                now,
                reason=reason,
            )
        return False

    def _begin_scene_trial(
        self,
        eid: str | None,
        obj: VisualObjective,
        snap: LampSnapshot,
        now: float,
        *,
        structural_id: str | None = None,
        structural_sig: StructuralSignature | None = None,
    ) -> None:
        self._end_scene_trial()
        if not snap.has_coords:
            return
        self.active_scene_mem_id = eid
        self.active_structural_id = structural_id
        self.active_structural_sig = structural_sig
        self.active_scene_mem_at = now
        self.scene_trial = (obj, snap.zone_hash, snap.quest_key, (snap.x, snap.y), now, 0., 0., 0.)

    def _end_scene_trial(self):
        self.active_scene_mem_id = None
        self.active_structural_id = None
        self.active_structural_sig = None
        self.scene_trial = None

    def _observe_scene_trial(self, snap, now):
        if self.scene_trial is None:
            return
        obj, zone, key, prev, stamp, gain, walking_s, distance = self.scene_trial
        detour = obj.kind == "avoid_terrain"
        dt = now-stamp
        age = now-self.active_scene_mem_at
        if (snap.combat or snap.player_dead or snap.player_ghost or snap.drowning
                or not snap.ready or snap.dialog_open or not snap.has_coords
                or snap.zone_hash != zone or snap.quest_key != key or dt > 3 or dt < 0
                or (detour and self.vision_detour_heading != obj.compass_bearing_deg)
                or (not detour and (self.visual_objective is not obj or self.vision_goal_interrupted))):
            self._end_scene_trial()
            return
        pos = (snap.x, snap.y)
        sx, sy = self.grid.aspect
        moved = math.hypot((pos[0] - prev[0]) * sx, (pos[1] - prev[1]) * sy)
        if moved > 2 + dt*10:
            self._end_scene_trial()
            return
        if self.w_held and 0 < dt <= 1.5:
            walking_s += dt
            distance += moved
            if detour:
                angle = math.radians(obj.compass_bearing_deg)
                gain += (pos[0]-prev[0])*sx*math.sin(angle) - (pos[1]-prev[1])*sy*math.cos(angle)
            elif obj.target_x > 0 and obj.target_y > 0:
                goal = (obj.target_x, obj.target_y)
                d_prev = math.hypot((prev[0] - goal[0]) * sx, (prev[1] - goal[1]) * sy)
                d_now = math.hypot((pos[0] - goal[0]) * sx, (pos[1] - goal[1]) * sy)
                gain += d_prev - d_now
        self.scene_trial = (obj, zone, key, pos, now, gain, walking_s, distance)
        arrived = (
            not detour
            and math.hypot((pos[0] - obj.target_x) * sx, (pos[1] - obj.target_y) * sy)
            <= obj.arrive_radius_yd
        )
        if (arrived and gain >= 3) or (age >= 3 and gain >= (5 if detour else 8)):
            if self.active_scene_mem_id:
                self.visual_memory.record_scene_outcome(self.active_scene_mem_id, success=True)
                self.vision_events.append(dict(event="scene_verified", entry_id=self.active_scene_mem_id,
                                               gain_yd=round(gain, 1), kind=obj.kind))
            if self.active_structural_id:
                self.visual_memory.structural.record_outcome(
                    self.active_structural_id,
                    success=True,
                    zone_hash=snap.zone_hash,
                    pos=pos,
                )
                self.visual_memory.dirty = True
                self.vision_events.append(
                    dict(
                        event="structural_lesson",
                        habit_id=self.active_structural_id,
                        kind=obj.kind,
                        gain_yd=round(gain, 1),
                        source="recall",
                    )
                )
            elif self.active_structural_sig is not None and obj.kind in TRANSFERABLE_STRUCTURAL_KINDS:
                sh = self.visual_memory.structural.remember(
                    self.active_structural_sig,
                    mode=self.mode,
                    kind=obj.kind,
                    rel_deg=obj.rel_deg,
                    dist_yd=obj.est_dist_yd,
                    priority=obj.priority,
                    description=obj.description,
                    zone_hash=snap.zone_hash,
                    pos=pos,
                    verified=True,
                )
                if sh is not None:
                    self.visual_memory.dirty = True
                    self.vision_events.append(
                        dict(
                            event="structural_lesson",
                            habit_id=sh.habit_id,
                            archetype=sh.archetype,
                            kind=sh.kind,
                            canon_rel_deg=sh.canon_rel_deg,
                            sites=len(sh.win_sites),
                            wins=sh.wins,
                            gain_yd=round(gain, 1),
                            source="distilled",
                        )
                    )
            self._end_scene_trial()
        elif age >= (3.5 if detour else 5.5) or arrived:
            if not arrived and walking_s >= 2 and distance < 1.5:
                self._record_scene_mem_failure(now, max_age_s=age, reason="no_motion", snap=snap)
            else:
                # An inconclusive trial is not evidence of failure or success.
                if self.active_scene_mem_id:
                    self.recent_failed_scene_ids[self.active_scene_mem_id] = now+10
                if self.active_structural_id:
                    self.recent_failed_scene_ids[self.active_structural_id] = now+10
                self._end_scene_trial()

    @staticmethod
    def _obstacle_habit_context(scan: VisualCorridorScan | None, wall_stuck: bool) -> str | None:
        if scan is None or not scan.valid:
            return None
        shape = "dead_end" if scan.dead_end else "blocked" if scan.center_blocked else "open"
        return f"{shape}/steep={scan.slope_continuity >= .55}/push={bool(wall_stuck)}"

    @staticmethod
    def _terrain_habit_context(scan: VisualCorridorScan | None) -> str | None:
        if scan is None or not scan.valid:
            return None
        shape = "dead_end" if scan.dead_end else "blocked" if scan.center_blocked else "open"
        return f"{shape}/steep={scan.slope_continuity >= .55}"

    def _settle_habit(
        self,
        family: str,
        zone: int,
        context: str,
        pos: tuple[float, float],
        action: str,
        success: bool,
        reason: str,
    ) -> None:
        self.experiences.habits.record(zone, family, context, pos, action, success)
        self.experiences.dirty = True
        if self.experiences.path is not None:
            self.experiences.save()
        self.vision_events.append(dict(
            event="habit_lesson", family=family, context=context, action=action,
            success=success, reason=reason, pos=[round(pos[0], 2), round(pos[1], 2)],
        ))

    def _observe_obstacle_trials(self, snap: LampSnapshot, now: float) -> None:
        interrupted = (
            snap.combat or snap.player_dead or snap.player_ghost or snap.drowning
            or snap.mode in (1, 2, 3) or snap.service_panel or snap.inventory_panel
            or not snap.has_coords
        )
        if self.terrain_trial is not None and (interrupted or not self.terrain.points):
            self.terrain_trial = None
        if self.hop_trial is not None:
            zone, ctx, origin, hdg, started = self.hop_trial
            dt = now - started
            if interrupted or snap.zone_hash != zone or dt < 0 or dt > 4.0:
                self.hop_trial = None
            else:
                dx = (snap.x - origin[0]) * self.grid.aspect[0]
                dy = (snap.y - origin[1]) * self.grid.aspect[1]
                moved = math.hypot(dx, dy)
                if moved > 12.0 * max(0.5, dt):
                    self.hop_trial = None
                else:
                    rad = math.radians(hdg)
                    forward = dx * math.sin(rad) - dy * math.cos(rad)
                    if dt >= 0.4 and forward >= 1.8:
                        self.hop_trial = None
                        self._settle_habit("wall_hop", zone, ctx, origin, "hop", True, "forward_cleared")
        if self.slope_trial is not None:
            zone, ctx, origin, action, started = self.slope_trial
            dt = now - started
            if interrupted or snap.zone_hash != zone or dt < 0 or dt > 8.5:
                self.slope_trial = None
            else:
                moved = dist_yards(*origin, snap.x, snap.y)
                if moved > 12.0 * max(0.5, dt):
                    self.slope_trial = None
                elif dt >= 0.8 and moved >= 5.0:
                    self.slope_trial = None
                    self._settle_habit("slope_escape", zone, ctx, origin, action, True, "escaped")

    def _penalize_dropped_scene(self, obj: VisualObjective | None, now: float, reason: str) -> None:
        """Evict or penalize the scene / structural habit that produced a dropped unreachable goal."""
        eids: list[str] = []
        sids: list[str] = []
        if obj is not None and obj.memory_entry_id:
            eids.append(obj.memory_entry_id)
        if self.active_scene_mem_id and self.active_scene_mem_id not in eids:
            eids.append(self.active_scene_mem_id)
        if obj is not None and obj.structural_habit_id:
            sids.append(obj.structural_habit_id)
        if self.active_structural_id and self.active_structural_id not in sids:
            sids.append(self.active_structural_id)
        zone_h = self.scene_trial[1] if self.scene_trial is not None else self.grid.zone_hash
        pos = self.scene_trial[3] if self.scene_trial is not None else self.last_alive_pos
        self._end_scene_trial()
        for eid in eids:
            already = any(e.get("event") == "vlm_evict" and e.get("entry_id") == eid for e in self.vision_events)
            self.recent_failed_scene_ids[eid] = max(
                self.recent_failed_scene_ids.get(eid, 0.0), now + GOAL_DROP_REPEL_S
            )
            if already:
                continue
            prev_ev = self.visual_memory.scene_evictions
            self.visual_memory.record_scene_outcome(eid, success=False)
            self.vision_events.append(
                {
                    "event": "vlm_evict",
                    "entry_id": eid,
                    "evicted": self.visual_memory.scene_evictions > prev_ev,
                    "reason": reason,
                }
            )
        for sid in sids:
            already = any(
                e.get("event") == "structural_evict" and e.get("habit_id") == sid
                for e in self.vision_events
            )
            self.recent_failed_scene_ids[sid] = max(
                self.recent_failed_scene_ids.get(sid, 0.0), now + GOAL_DROP_REPEL_S
            )
            if already:
                continue
            evicted = self.visual_memory.structural.record_outcome(
                sid, success=False, zone_hash=zone_h, pos=pos
            )
            self.visual_memory.dirty = True
            self.vision_events.append(
                {
                    "event": "structural_evict",
                    "habit_id": sid,
                    "evicted": evicted,
                    "reason": reason,
                }
            )

    def _record_scene_mem_failure(
        self,
        now: float,
        *,
        max_age_s: float = 5.5,
        reason: str = "obstacle",
        snap: LampSnapshot | None = None,
    ) -> None:
        if (now - self.active_scene_mem_at) > max_age_s:
            return
        eid = self.active_scene_mem_id
        sid = self.active_structural_id
        if not eid and not sid:
            return
        zone_h = (
            snap.zone_hash
            if (snap is not None and snap.zone_hash)
            else (self.scene_trial[1] if self.scene_trial is not None else self.grid.zone_hash)
        )
        pos = (
            (snap.x, snap.y)
            if (snap is not None and snap.has_coords)
            else (self.scene_trial[3] if self.scene_trial is not None else self.last_alive_pos)
        )
        self._end_scene_trial()
        if eid:
            prev_ev = self.visual_memory.scene_evictions
            self.visual_memory.record_scene_outcome(eid, success=False)
            self.recent_failed_scene_ids[eid] = now + 20.0
            self.vision_events.append(
                {
                    "event": "vlm_evict",
                    "entry_id": eid,
                    "evicted": self.visual_memory.scene_evictions > prev_ev,
                    "reason": reason,
                }
            )
        if sid:
            evicted = self.visual_memory.structural.record_outcome(
                sid, success=False, zone_hash=zone_h, pos=pos
            )
            self.visual_memory.dirty = True
            self.recent_failed_scene_ids[sid] = max(
                self.recent_failed_scene_ids.get(sid, 0.0), now + GOAL_DROP_REPEL_S
            )
            self.vision_events.append(
                {
                    "event": "structural_evict",
                    "habit_id": sid,
                    "evicted": evicted,
                    "reason": reason,
                }
            )

    def _adopt_vlm_spatial_directive(
        self,
        scout_obj: VisualObjective,
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        *,
        hub_plan: bool,
    ) -> str:
        """Immediately adopt a high-priority VLM spatial/building/quest directive without blocking.

        Unlike legacy `_quest_bypass`, this NEVER silently drops VLM guidance because a 20-yard
        projected point landed inside a mapped building cell or because the bot turned locally
        while the VLM was thinking asynchronously.
        """
        kind = scout_obj.kind
        is_spatial = scout_obj.request_tag == "quest_nav" or kind in QUEST_SPATIAL_KINDS
        allowed = (
            QUEST_SPATIAL_KINDS
            | {"avoid_terrain", "exit_door", "road_explore", "quest_area", "quest_npc"}
        )
        if hub_plan and kind not in allowed:
            return "kept_quest_plan"
        if not hub_plan and kind not in QUEST_SPATIAL_KINDS:
            return "kept_quest_plan"

        # Anti-loop guardrail inside an already-exhausted empty 1F hall: if 1F has been checked with
        # 0 real 3D yellow markers, refuse repeated `approach_npc` on unmarked bystanders (e.g. Silvermoon
        # refugees) or endless `scan_interior`, and push the VLM to exit & look for 2F/basement stairs!
        if (
            hub_plan
            and kind in ("approach_npc", "scan_interior")
            and self.quest_journal.must_exit_empty_1f(
                indoor_minimap=bool(self.indoor_trail.inside),
                visible_markers=len(self.quest_scan_cache),
            )
            and not detect_quest_markers(frame)
        ):
            self.quest_journal.record_outcome(
                kind=kind,
                succeeded=False,
                detail="1F已查空且3D无黄标，拒绝靠近无黄标路人/重复环视，必须寻找明亮拱门exit_building出门找二楼楼梯",
                pos=(snap.x, snap.y) if snap.has_coords else None,
                now=now,
                indoor_now=True,
            )
            return "veto_empty_1f_repeat"

        max_age = 8.5 if is_spatial else 4.5
        if now - scout_obj.created_at > max_age:
            return "expired_vlm_directive"
        if (
            snap.has_coords
            and scout_obj.source_x > 0.5
            and scout_obj.source_y > 0.5
        ):
            disp = dist_yards(
                snap.x, snap.y, scout_obj.source_x, scout_obj.source_y, zone_hash=snap.zone_hash
            )
            if disp > (26.0 if is_spatial else 18.0):
                return "stale_pos_vlm_directive"

        # World-anchored target projection: use the exact (source_x, source_y) where the VLM
        # captured the frame so intermediate asynchronous movement/turns are compensated cleanly!
        leg_d = min(max(4.5, float(scout_obj.est_dist_yd)), 18.0 if is_spatial else 22.0)
        origin_x = scout_obj.source_x if scout_obj.source_x > 0.5 else (snap.x if snap.has_coords else 0.0)
        origin_y = scout_obj.source_y if scout_obj.source_y > 0.5 else (snap.y if snap.has_coords else 0.0)
        rad = math.radians(scout_obj.compass_bearing_deg)
        if origin_x > 0.5 and origin_y > 0.5:
            tx = max(0.5, min(99.5, origin_x + leg_d * math.sin(rad) / self.grid.aspect[0]))
            ty = max(0.5, min(99.5, origin_y - leg_d * math.cos(rad) / self.grid.aspect[1]))
            # If the bot already walked near the projected point while VLM was thinking, push
            # cleanly forward along the VLM doorway/stairs bearing so we step all the way through.
            if (
                snap.has_coords
                and kind in ("enter_doorway", "climb_stairs", "descend_stairs", "approach_npc", "exit_building")
                and dist_yards(snap.x, snap.y, tx, ty, zone_hash=snap.zone_hash) < 3.0
            ):
                tx = max(0.5, min(99.5, snap.x + 7.5 * math.sin(rad) / self.grid.aspect[0]))
                ty = max(0.5, min(99.5, snap.y - 7.5 * math.cos(rad) / self.grid.aspect[1]))
        else:
            tx, ty = scout_obj.target_x, scout_obj.target_y

        # Immediately preempt any conflicting local bypass, stall sleep, INDOOR_SLAM, or terrain detour!
        self.terrain.cancel()
        if self.indoor_search:
            self.indoor_search = False
            self.indoor_exit_active = False
            self.indoor_slam.reset()
        self.quest_retry_at = 0.0
        self.local_subpath.clear()
        self.vision_detour_heading = None
        self.vision_detour_until = 0.0
        self.quest_travel.bypass.clear()
        self.quest_travel.proposal = None
        self.quest_travel.scout_at = None
        self.quest_look_turns = 0

        ttl = 9.0 if kind == "scan_interior" else max(5.5, min(11.0, leg_d / 2.2 + 2.5))
        scan_steps = scout_obj.scan_steps if kind == "scan_interior" else 0
        if kind == "scan_interior" and scan_steps <= 0:
            scan_steps = 4
        start_pos = (snap.x, snap.y) if snap.has_coords else None
        directive = VLMDirective(
            directive_id=scout_obj.objective_id,
            kind=kind,
            description=scout_obj.description,
            hypothesis=scout_obj.hypothesis,
            compass_bearing_deg=scout_obj.compass_bearing_deg,
            rel_deg=scout_obj.rel_deg,
            dist_yd=round(leg_d, 1),
            target_x=round(tx, 2),
            target_y=round(ty, 2),
            source_x=scout_obj.source_x,
            source_y=scout_obj.source_y,
            source_heading_deg=scout_obj.source_heading_deg,
            created_at=now,
            expires_at=now + ttl,
            floor_hint=scout_obj.floor_hint,
            is_indoor=scout_obj.is_indoor,
            scan_dir=scout_obj.scan_dir,
            scan_steps_remaining=scan_steps,
            scope="quest" if (hub_plan or scout_obj.request_tag == "quest_nav") else "world",
            priority=max(120, scout_obj.priority),
            request_tag=scout_obj.request_tag,
            start_pos=start_pos,
            last_pos=start_pos,
            last_move_at=now,
        )
        self.vlm_directive = directive
        if getattr(self, "_vlm_dispatch_relative_gyro", False):
            directive.heading_relative = True
            self._vlm_dispatch_relative_gyro = False
        if hub_plan and kind != "scan_interior" and tx > 0.5 and ty > 0.5:
            self.quest_travel.bypass = [NavNode(id=-50, x=round(tx, 2), y=round(ty, 2), tag="vision")]
            self.quest_travel.bypass_until = directive.expires_at
        if now >= self.turn_busy_until:
            self.next_action_at = min(self.next_action_at, now)

        target_xy = self._active_quest_target_xy(snap)
        if target_xy is not None:
            self.quest_journal.sync_target(snap.zone_hash, target_xy, self.quest_journal.label or self.quest_phase, now)
        self.quest_journal.record_vlm_directive(
            kind=kind,
            rel_deg=scout_obj.rel_deg,
            dist_yd=leg_d,
            compass_bearing_deg=scout_obj.compass_bearing_deg,
            hypothesis=scout_obj.hypothesis,
            floor_hint=scout_obj.floor_hint,
            is_indoor=scout_obj.is_indoor,
            pos=start_pos,
            now=now,
            indoor_minimap=bool(self.indoor_trail.inside),
        )
        self.vlm_handoff_until = 0.0
        self.vision_events.append(
            {
                "event": "vlm_directive_start",
                "kind": kind,
                "scope": directive.scope,
                "bearing": round(directive.compass_bearing_deg, 1),
                "rel_deg": round(directive.rel_deg, 1),
                "dist_yd": directive.dist_yd,
                "target": [directive.target_x, directive.target_y],
                "floor": directive.floor_hint,
                "indoor": directive.is_indoor,
                "hypothesis": directive.hypothesis[:100],
                "description": directive.description[:100],
            }
        )
        if scout_obj.source_frame_fp is not None:
            self.visual_memory.remember_scene(
                scout_obj.source_frame_fp,
                mode=self.mode,
                kind=kind,
                rel_deg=scout_obj.rel_deg,
                dist_yd=leg_d,
                priority=directive.priority,
                description=scout_obj.description,
                heading_deg=scout_obj.source_heading_deg,
                zone_hash=snap.zone_hash,
                now=now,
            )
        return "quest_bypass" if (not is_spatial and kind == "avoid_terrain") else f"vlm_directive:{kind}"

    def _active_quest_target_xy(self, snap: LampSnapshot) -> tuple[float, float] | None:
        if self.quest_route:
            dest = self.quest_route[-1]
            return (dest.x, dest.y)
        if snap.guide_x is not None and snap.guide_y is not None:
            return (snap.guide_x, snap.guide_y)
        if self.quest_journal.target_xy is not None:
            return self.quest_journal.target_xy
        return None

    def _record_quest_access_win(self, snap: LampSnapshot, now: float, *, reason: str) -> None:
        j = self.quest_journal
        if j.vlm_turns <= 0 or j.target_xy is None:
            return
        steps = [str(a.get("kind", "")) for a in j.action_trace if a.get("kind")]
        rec = self.quest_access_memory.remember(
            zone_hash=snap.zone_hash or j.zone_hash,
            target_xy=j.target_xy,
            entry_pos=j.entry_pos,
            entry_bearing_deg=j.entry_bearing_deg,
            floor_hint=j.floor_hint,
            steps=steps,
            note=j.last_hypothesis or reason,
            now=now,
        )
        self.vision_events.append(
            {
                "event": "quest_access_learned",
                "reason": reason,
                "target": rec["target_xy"],
                "entry": rec.get("entry_pos"),
                "bearing": rec.get("entry_bearing_deg"),
                "floor": rec.get("floor_hint"),
                "steps": rec.get("steps", []),
                "wins": rec.get("wins", 1),
            }
        )
        j.vlm_turns = 0

    def _dispatch_quest_spatial_vlm(
        self,
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        *,
        trigger: str,
        label: str = "",
        target_xy: tuple[float, float] | None = None,
        obstacle_note: str = "",
        force: bool = False,
    ) -> bool:
        """Fire a non-blocking async VLM spatial-reasoning call for quest buildings/interiors/stairs."""
        if not self.coach.has_vision or self.coach.is_scout_busy():
            return False
        cooldown = 2.0 if force else self.quest_vlm_cooldown_s
        if now - self.last_quest_vlm_at < cooldown:
            return False
        if not force and now < self.turn_busy_until + 0.12:
            return False
        cur_hdg = self._heading(frame, now)
        used_rel_gyro = False
        if cur_hdg is None:
            if self.indoor_trail.inside or self.quest_journal.is_indoor or force:
                # Minimap arrow is occluded (e.g. standing indoors right under yellow '?'):
                # seed a local relative gyro so VLM's relative `rel_deg` turns execute accurately!
                cur_hdg = self.est_heading if self.est_heading is not None else 0.0
                self.est_heading = cur_hdg
                self.est_heading_at = now
                used_rel_gyro = True
            else:
                return False
        self._vlm_dispatch_relative_gyro = used_rel_gyro

        txy = target_xy or self._active_quest_target_xy(snap)
        pos = (snap.x, snap.y) if snap.has_coords else None
        lbl = label or ("交任务" if self.quest_phase == "turnin" else "接任务")
        if txy is not None:
            self.quest_journal.sync_target(snap.zone_hash, txy, lbl, now)
        t_dist = (
            dist_yards(snap.x, snap.y, txy[0], txy[1], zone_hash=snap.zone_hash)
            if (pos is not None and txy is not None)
            else None
        )
        t_bearing = (
            bearing_yards_deg(snap.x, snap.y, txy[0], txy[1])
            if (pos is not None and txy is not None)
            else None
        )
        access_hint = self.quest_access_memory.recall(snap.zone_hash, txy)
        spatial_ctx = self.quest_journal.to_context_dict(
            pos=pos,
            target_dist_yd=t_dist,
            target_bearing_deg=t_bearing,
            cur_heading_deg=cur_hdg,
            indoor_minimap=bool(self.indoor_trail.inside),
            visible_markers=len(self.quest_scan_cache),
            access_hint=access_hint,
        )
        spatial_ctx["trigger"] = trigger
        note = obstacle_note or (
            f"{lbl}({trigger})，目标距{t_dist:.0f}码，当前3D未见黄标，请根据画面与放大地图判断如何进门/绕楼/室内环视/上下楼找到NPC。"
            if t_dist is not None
            else f"{lbl}({trigger})，当前3D未见黄标，请判断如何找到并接近任务NPC。"
        )
        cur_fp = compute_scene_fingerprint(frame)
        ok = self.coach.request_visual_scout_async(
            frame,
            cur_x=snap.x if snap.has_coords else 0.0,
            cur_y=snap.y if snap.has_coords else 0.0,
            cur_heading_deg=cur_hdg,
            level=snap.level if snap.v2_ready else self.last_level,
            quests=snap.quest_count,
            mode=self.mode,
            now=now,
            current_objective=self.visual_objective,
            obstacle_note=note,
            source_frame_fp=cur_fp,
            visible_quest_markers=len(self.quest_scan_cache),
            request_tag="quest_nav",
            spatial_context=spatial_ctx,
            aspect=self.grid.aspect,
        )
        if ok:
            self.last_quest_vlm_at = now
            self.last_vlm_api_at = now
            self.last_vision_scout_at = now
            self.quest_scout_sent_at = now
            self.vision_events.append(
                {
                    "event": "vlm_quest_dispatch",
                    "trigger": trigger,
                    "pos": [snap.x, snap.y] if snap.has_coords else None,
                    "dist_yd": round(t_dist, 1) if t_dist is not None else None,
                    "phase": self.quest_journal.phase,
                    "floor": self.quest_journal.floor_hint,
                }
            )
        return ok

    def _maybe_dispatch_quest_vlm(
        self,
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        *,
        label: str,
        target_xy: tuple[float, float] | None,
        distance: float | None,
        heading: float | None,
    ) -> bool:
        """Non-blocking background trigger during quest turnin/pickup: keeps bot running while VLM thinks!"""
        if not self.coach.has_vision or self.quest_phase not in ("turnin", "pickup"):
            return False
        if target_xy is not None:
            self.quest_journal.sync_target(snap.zone_hash, target_xy, label, now)
        if distance is not None and distance <= 32.0:
            if self.quest_near_no_marker_since <= 0.0:
                self.quest_near_no_marker_since = now
        else:
            self.quest_near_no_marker_since = 0.0

        travel = self.quest_travel
        near_missing = self.quest_near_no_marker_since > 0.0 and (now - self.quest_near_no_marker_since) >= 1.8
        early_stall = (
            travel.progress_at > 0.0
            and (now - max(travel.progress_at, travel.replan_at)) >= 4.5
        )
        indoor_now = bool(self.indoor_trail.inside or self.quest_journal.is_indoor)
        scan_empty = self.quest_look_turns >= 2
        if near_missing:
            trig = "near_no_marker"
        elif indoor_now:
            trig = "indoor_search"
        elif scan_empty:
            trig = "scan_empty"
        elif early_stall:
            trig = "early_stall"
        else:
            return False
        return self._dispatch_quest_spatial_vlm(
            snap, frame, now, trigger=trig, label=label, target_xy=target_xy, force=False
        )

    def _clear_vlm_directive(self) -> None:
        self.vlm_directive = None
        if self.quest_travel.bypass and self.quest_travel.bypass[0].tag == "vision":
            self.quest_travel.bypass.clear()

    def _execute_vlm_directive(
        self, snap: LampSnapshot, frame: np.ndarray, now: float, w: int, h: int
    ) -> BotStep | None:
        """Execute active high-priority VLM directive (doorways, room scans, stairs up/down, circling)."""
        d = self.vlm_directive
        if d is None:
            return None
        cmds: list[Command] = []

        # 1) Immediate golden marker handoff: only let a confident overhead quest marker
        #    (dotted glyph OR substantial height/score) interrupt an active doorway/ramp directive!
        #    Prevents tiny 9x15 dotless wall-trim glints from aborting enter_doorway/climb_stairs.
        if d.scope == "quest" and self.quest_phase in ("turnin", "pickup"):
            markers = self._visible_quest_markers(frame, snap, now, w)
            min_confident_h = max(18, int(round(h * 0.020)))
            strong = [
                m for m in markers
                if m.has_dot or (m.bh >= min_confident_h and m.score >= 1.5)
            ]
            if strong:
                self._clear_vlm_directive()
                return self._interact_with_marker(strong[0], snap, frame, now, w, h, len(strong))

        # 2) Expiration -> log outcome and pipeline next VLM look asynchronously
        if now >= d.expires_at:
            walked = (
                dist_yards(d.start_pos[0], d.start_pos[1], snap.x, snap.y, zone_hash=snap.zone_hash)
                if (snap.has_coords and d.start_pos is not None)
                else 0.0
            )
            self.quest_journal.record_outcome(
                kind=d.kind,
                succeeded=(walked >= 2.5),
                detail=f"时间窗结束(移动{walked:.1f}码)",
                pos=(snap.x, snap.y) if snap.has_coords else None,
                now=now,
                indoor_now=self.indoor_trail.inside,
            )
            scope = d.scope
            self._clear_vlm_directive()
            if scope == "quest":
                if self._dispatch_quest_spatial_vlm(snap, frame, now, trigger=f"timeout_{d.kind}", force=True):
                    self.vlm_handoff_until = now + 1.8
            return None

        # 3) Interior / room 360-deg visual sweep (detects NPCs or updates floor-checked ledger -> stairs!)
        if d.kind == "scan_interior":
            self._stop_walk(cmds)
            if d.scan_steps_remaining <= 0:
                fl = self.quest_journal.floor_hint or ("1F" if self.quest_journal.is_indoor else "outside")
                self.quest_journal.mark_floor_checked(
                    fl,
                    f"已完成{fl}环视({d.steps_done}次)未见黄标，推测NPC在二楼/地下或隔壁，需找楼梯/出口",
                )
                self._clear_vlm_directive()
                self._dispatch_quest_spatial_vlm(snap, frame, now, trigger="scan_interior_empty", force=True)
                return None
            tkey = "RIGHT" if d.scan_dir >= 0 else "LEFT"
            hold = 340
            cur_hdg = self._heading(frame, now)
            issued = self._turn(cmds, tkey, hold, before_heading=cur_hdg, now=now, commit=False)
            if issued:
                d.scan_steps_remaining -= 1
                d.steps_done += 1
            self.next_action_at = self._after_turn(now, hold, 0.22, issued)
            total_s = d.steps_done + d.scan_steps_remaining
            return BotStep(
                "VLM_DIRECTIVE",
                f"VLM室内环视({d.steps_done}/{total_s}) · {d.hypothesis or d.description}",
                cmds,
                tick_hint=0.12,
            )

        # 4) Directional movement directives (enter_doorway, climb_stairs, descend_stairs, circle_building, etc.)
        if snap.has_coords and d.start_pos is None:
            d.start_pos = (snap.x, snap.y)
        walked_yd = (
            dist_yards(d.start_pos[0], d.start_pos[1], snap.x, snap.y, zone_hash=snap.zone_hash)
            if (snap.has_coords and d.start_pos is not None)
            else 0.0
        )
        dist_to_target = (
            dist_yards(snap.x, snap.y, d.target_x, d.target_y, zone_hash=snap.zone_hash)
            if (snap.has_coords and d.target_x > 0.5 and d.target_y > 0.5)
            else max(0.0, d.dist_yd - walked_yd)
        )
        leg_cap = min(max(5.5, d.dist_yd), 16.0)
        arrived = (
            (not d.heading_relative and snap.has_coords and d.target_x > 0.5 and dist_to_target <= 2.6)
            or (walked_yd >= leg_cap)
        )
        if arrived:
            self.quest_journal.record_outcome(
                kind=d.kind,
                succeeded=True,
                detail=f"前进{walked_yd:.1f}码抵达子目标",
                pos=(snap.x, snap.y) if snap.has_coords else None,
                now=now,
                indoor_now=self.indoor_trail.inside,
            )
            scope = d.scope
            kind_done = d.kind
            self._clear_vlm_directive()
            if scope == "quest":
                if self._dispatch_quest_spatial_vlm(snap, frame, now, trigger=f"arrived_{kind_done}", force=True):
                    self.vlm_handoff_until = now + 1.8
            return None

        # Zero-dead-time async pipelining: dispatch the NEXT VLM look while still finishing this walk!
        if (
            not d.replan_dispatched
            and d.scope == "quest"
            and self.w_held
            and (walked_yd >= max(4.0, leg_cap * 0.60) or now - d.created_at >= 3.8)
            and not self.coach.is_scout_busy()
            and now >= self.turn_busy_until + 0.15
        ):
            d.replan_dispatched = True
            self._dispatch_quest_spatial_vlm(snap, frame, now, trigger=f"pipeline_{d.kind}", force=False)

        # Real physical stall guard (GPS-verified, never falsely rejects doorways/stairs!)
        if snap.has_coords:
            if d.last_pos is None:
                d.last_pos = (snap.x, snap.y)
                d.last_move_at = now
            elif dist_yards(d.last_pos[0], d.last_pos[1], snap.x, snap.y, zone_hash=snap.zone_hash) >= 0.85:
                d.last_pos = (snap.x, snap.y)
                d.last_move_at = now
                d.nudged = False
            elif self.w_held and d.walk_started_at > 0.0 and (now - d.last_move_at) >= 1.7:
                if not d.nudged:
                    d.nudged = True
                    d.last_move_at = now
                    nudge_key = "Q" if d.rel_deg <= 0 else "E"
                    cmds.append(Command(op="key_tap", key="SPACE", hold_ms=80))
                    cmds.append(Command(op="key_tap", key=nudge_key, hold_ms=200))
                    self.next_action_at = now + 0.35
                    return BotStep(
                        "VLM_DIRECTIVE",
                        f"VLM[{d.kind}] 遇台阶/门框轻跳微调({nudge_key})",
                        cmds,
                        tick_hint=0.10,
                    )
                self._stop_walk(cmds)
                self.quest_journal.record_outcome(
                    kind=d.kind,
                    succeeded=False,
                    detail=f"朝{d.compass_bearing_deg:.0f}°前行受物理阻挡",
                    pos=(snap.x, snap.y),
                    now=now,
                    indoor_now=self.indoor_trail.inside,
                )
                kind_blk = d.kind
                scope = d.scope
                self._clear_vlm_directive()
                if scope == "quest":
                    self._dispatch_quest_spatial_vlm(snap, frame, now, trigger=f"blocked_{kind_blk}", force=True)
                return BotStep(
                    "VLM_DIRECTIVE",
                    f"VLM[{kind_blk}] 遇物理阻挡，已异步请求大模型调整",
                    cmds,
                    tick_hint=0.12,
                )

        # World-anchored crisp steering (auto-corrects for any movement made while VLM was thinking!)
        if (
            not d.heading_relative
            and snap.has_coords
            and d.target_x > 0.5
            and d.target_y > 0.5
            and dist_to_target > 2.8
        ):
            desired_hdg = bearing_yards_deg(snap.x, snap.y, d.target_x, d.target_y)
        else:
            desired_hdg = d.compass_bearing_deg
        cur_hdg = self._heading(frame, now)
        if cur_hdg is None and self.est_heading is not None:
            cur_hdg = self.est_heading
        if cur_hdg is not None:
            err = angle_diff_deg(cur_hdg, desired_hdg)
            if abs(err) > 14.0:
                if abs(err) > 34.0:
                    self._stop_walk(cmds)
                tkey = "RIGHT" if err > 0.0 else "LEFT"
                hold = int(min(480, max(75, abs(err) / max(90.0, self.turn_rate_dps) * 880.0)))
                issued = self._turn(cmds, tkey, hold, before_heading=cur_hdg, now=now, commit=False)
                self.next_action_at = self._after_turn(now, hold, 0.12, issued)
                return BotStep(
                    "VLM_DIRECTIVE",
                    f"VLM[{d.kind}] 转向{desired_hdg:.0f}°(偏{err:+.0f}°) · {d.description[:30]}",
                    cmds,
                    tick_hint=0.09,
                )

        self._ensure_walk(cmds, now)
        if d.walk_started_at <= 0.0:
            d.walk_started_at = now
            d.last_move_at = now
        return BotStep(
            "VLM_DIRECTIVE",
            f"VLM[{d.kind}] 前进(剩{dist_to_target:.1f}码) · {d.description[:34]}",
            cmds,
            tick_hint=0.09,
        )

    def _trigger_vision_scout(
        self,
        frame: np.ndarray,
        snap: LampSnapshot,
        cur_hdg: float | None,
        now: float,
        *,
        obstacle_note: str = "",
        force: bool = False,
        allow_vlm: bool = True,
    ) -> bool:
        if self.indoor_slam.active:
            return False
        if not force and not obstacle_note and (self.scene_trial is not None or
                (self.vision_detour_heading is not None and now < self.vision_detour_until)):
            return False
        min_gap = 2.0 if (force or self.visual_objective is None) else self.vision_scout_interval_s
        if not force and self.vlm_stale_streak > 0:
            min_gap = max(min_gap, min(8.0, 2.0 + 1.5 * self.vlm_stale_streak))
        gate_ref = self.last_vlm_api_at if force else self.last_vision_scout_at
        if now - gate_ref < min_gap:
            return False

        cur_fp = compute_scene_fingerprint(frame)
        # 1. Temporal Scene Dedup (<0.5ms): if the 3D view still closely matches our last
        #    scouted frame and we're smoothly pursuing an active objective (no surprise obstacle),
        #    skip calling the vision model completely -> 0 tokens!
        if (
            not force
            and not obstacle_note
            and self.visual_objective is not None
            and cur_fp is not None
            and self.last_scout_fp is not None
            and (now - self.last_scout_sent_at) < 28.0
        ):
            sim = fingerprint_similarity(cur_fp, self.last_scout_fp)
            if sim >= 0.84:
                self.vision_mem_skips += 1
                self.last_vision_scout_at = now
                self.vision_events.append(
                    {
                        "event": "vlm_skip",
                        "sim": round(sim, 3),
                        "skips": self.vision_mem_skips,
                        "goal": self.visual_objective.description[:30],
                    }
                )
                return False

        # 2. Persistent Scene-Habit Recall (<0.8ms) + Cross-Skin/Mirror Structural Recall (<1.5ms):
        #    First try exact zone/appearance recall (2a). If that misses (new map, re-skinned biome,
        #    different heading, or left/right mirror), match pure 3D geometric affordances (2b).
        live_scan: VisualCorridorScan | None = None
        if (
            not obstacle_note
            and self.scene_trial is None
            and (force or (now >= self.escape_until and now >= self.turn_busy_until))
        ):
            self.recent_failed_scene_ids = {
                eid: exp for eid, exp in self.recent_failed_scene_ids.items() if exp > now
            }
            exclude_ids = set(self.recent_failed_scene_ids.keys())
            hit = (
                self.visual_memory.match_scene(
                    cur_fp,
                    mode=self.mode,
                    heading_deg=cur_hdg,
                    zone_hash=snap.zone_hash,
                    exclude_ids=exclude_ids,
                    now=now,
                )
                if cur_fp is not None
                else None
            )
            if hit is not None:
                ent, sim = hit
                recalled = project_visual_objective(
                    cur_x=snap.x if snap.has_coords else 0.0,
                    cur_y=snap.y if snap.has_coords else 0.0,
                    cur_heading_deg=cur_hdg,
                    rel_deg=ent.rel_deg,
                    dist_yd=ent.dist_yd,
                    kind=ent.kind,
                    description=f"[复用{sim:.0%}·胜{ent.wins}]{ent.description}",
                    source="opencv_memory",
                    now=now,
                    arrive_radius_yd=9.0,
                    ttl_s=120.0,
                    priority=ent.priority,
                    aspect=self.grid.aspect,
                    is_quest_mob=ent.is_quest_mob,
                    combat_style=ent.combat_style,
                    memory_entry_id=ent.entry_id,
                    source_frame_fp=cur_fp,
                )
                if recalled is not None:
                    if (recalled.kind=="avoid_terrain" and self.vision_detour_heading is not None
                            and now < self.vision_detour_until and abs(angle_diff_deg(
                                self.vision_detour_heading,recalled.compass_bearing_deg))>95):
                        return False
                    if recalled.kind != "avoid_terrain":
                        if self.visual_objective and recalled.priority < self.visual_objective.priority:
                            return False
                        self.set_visual_objective(recalled, snap=snap)
                        if self.visual_objective is not recalled:
                            return False
                    self._begin_scene_trial(ent.entry_id, recalled, snap, now)
                    self.vision_mem_recalls += 1
                    self.last_vision_scout_at = now
                    self.last_scout_fp = cur_fp
                    self.last_scout_sent_at = now
                    self.vision_events.append(
                        {
                            "event": "vlm_recall",
                            "entry_id": ent.entry_id,
                            "sim": sim,
                            "wins": ent.wins,
                            "kind": ent.kind,
                            "rel_deg": ent.rel_deg,
                            "dist_yd": ent.dist_yd,
                            "description": ent.description[:40],
                        }
                    )
                    if recalled.kind == "avoid_terrain":
                        self.vision_detour_heading = recalled.compass_bearing_deg
                        self.vision_detour_until = now + 3.5
                        self.vision_detour_reason = recalled.description
                        if self.visual_objective is not None:
                            self.vision_goal_interrupted = True
                    return False

            if self.visual_memory.structural.habits and frame is not None:
                live_scan = self._scan_corridor(frame)
                st_sig = self._current_structural_signature(
                    frame, cur_hdg, scan=live_scan, include_door=True
                )
                sh_hit = (
                    self.visual_memory.structural.match(
                        st_sig,
                        mode=self.mode,
                        zone_hash=snap.zone_hash,
                        pos=(snap.x, snap.y) if snap.has_coords else None,
                        exclude_ids=exclude_ids,
                    )
                    if st_sig is not None
                    else None
                )
                if sh_hit is not None and st_sig is not None:
                    habit, s_sim, actual_rel = sh_hit
                    recalled = project_visual_objective(
                        cur_x=snap.x if snap.has_coords else 0.0,
                        cur_y=snap.y if snap.has_coords else 0.0,
                        cur_heading_deg=cur_hdg,
                        rel_deg=actual_rel,
                        dist_yd=habit.dist_yd,
                        kind=habit.kind,
                        description=f"[结构复用{s_sim:.0%}·{habit.archetype}]{habit.description}",
                        source="structural_memory",
                        now=now,
                        arrive_radius_yd=9.0,
                        ttl_s=120.0,
                        priority=habit.priority,
                        aspect=self.grid.aspect,
                        structural_habit_id=habit.habit_id,
                        source_frame_fp=cur_fp,
                    )
                    if recalled is not None:
                        if (
                            recalled.kind == "avoid_terrain"
                            and self.vision_detour_heading is not None
                            and now < self.vision_detour_until
                            and abs(
                                angle_diff_deg(
                                    self.vision_detour_heading, recalled.compass_bearing_deg
                                )
                            )
                            > 95.0
                        ):
                            return False
                        if recalled.kind != "avoid_terrain":
                            if (
                                self.visual_objective
                                and recalled.priority < self.visual_objective.priority
                            ):
                                return False
                            self.set_visual_objective(recalled, snap=snap)
                            if self.visual_objective is not recalled:
                                return False
                        self._begin_scene_trial(
                            None,
                            recalled,
                            snap,
                            now,
                            structural_id=habit.habit_id,
                            structural_sig=st_sig,
                        )
                        self.structural_recalls += 1
                        self.vision_mem_recalls += 1
                        self.last_vision_scout_at = now
                        self.last_scout_fp = cur_fp
                        self.last_scout_sent_at = now
                        self.vision_events.append(
                            {
                                "event": "structural_recall",
                                "habit_id": habit.habit_id,
                                "archetype": habit.archetype,
                                "sim": s_sim,
                                "mirrored": st_sig.mirror_sign < 0,
                                "sites": len(habit.win_sites),
                                "wins": habit.wins,
                                "kind": habit.kind,
                                "rel_deg": actual_rel,
                                "dist_yd": habit.dist_yd,
                                "description": habit.description[:40],
                            }
                        )
                        if recalled.kind == "avoid_terrain":
                            self.vision_detour_heading = recalled.compass_bearing_deg
                            self.vision_detour_until = now + 3.5
                            self.vision_detour_reason = recalled.description
                            if self.visual_objective is not None:
                                self.vision_goal_interrupted = True
                        return False

        # 3. Novel scene or unexpected obstacle/anomaly -> wake the real Vision Model async!
        #    Never dispatch a background VLM photo mid-turn or before escape/turn settles (fixes
        #    the 177/527 discarded_stale_turn storm seen in 2026-12-13 S8).
        if not allow_vlm:
            return False
        if not force and (
            now < self.turn_busy_until + 0.18
            or now < self.turn_predicted_until
            or now < self.escape_until
        ):
            return False
        if not self.coach.has_vision or self.coach.is_scout_busy():
            return False
        self.last_vision_scout_at = now
        self.last_vlm_api_at = now
        self.last_scout_fp = cur_fp
        self.last_scout_sent_at = now
        self.last_scout_structural_sig = self._current_structural_signature(
            frame, cur_hdg, scan=live_scan, include_door=True
        )
        self.last_scout_structural_at = now
        return self.coach.request_visual_scout_async(
            frame,
            cur_x=snap.x if snap.has_coords else 0.0,
            cur_y=snap.y if snap.has_coords else 0.0,
            cur_heading_deg=cur_hdg,
            level=snap.level if snap.v2_ready else self.last_level,
            quests=snap.quest_count,
            mode=self.mode,
            now=now,
            current_objective=self.visual_objective,
            obstacle_note=obstacle_note,
            source_frame_fp=cur_fp,
            visible_quest_markers=len(self.quest_scan_cache),
            aspect=self.grid.aspect,
        )

    def _why(self, gate: str, ok: bool | None = None, **kv) -> None:
        """Record ONE evaluated decision gate for this tick (post-mortem trace).

        Each entry answers "what did we check, what were the numbers, did it pass". The trace is
        attached to every logged step as `diag.trace`, so a reviewer can see the exact condition
        that caused a walk / a spin / a skipped fight instead of guessing from the reason string.
        """
        if len(self.trace) >= self.trace_cap:
            self.trace_dropped += 1
            return
        rec: dict = {"g": gate}
        if ok is not None:
            rec["ok"] = bool(ok)
        for k, v in kv.items():
            if v is None:
                continue
            rec[k] = round(v, 2) if isinstance(v, float) else v
        if self.trace and self.trace[-1] == rec:
            return  # the same gate evaluated twice in one tick (dispatch + handler): keep one
        self.trace.append(rec)

    def _trace_line(self, limit: int = 6) -> str:
        """Compact one-liner of the decisive gates, e.g. `acquire(skip,plates=0) -> wait(0.31s)`."""
        parts: list[str] = []
        for rec in self.trace[-limit:]:
            bits = [f"{k}={v}" for k, v in rec.items() if k not in ("g", "ok")]
            mark = "" if "ok" not in rec else ("✓" if rec["ok"] else "✗")
            parts.append(f"{rec['g']}{mark}(" + ",".join(bits) + ")")
        if self.trace_dropped:
            parts.append(f"+{self.trace_dropped}条省略")
        return " -> ".join(parts)

    def _reset_stuck(self, now: float, snap: LampSnapshot) -> None:
        if snap.has_coords:
            self.stuck_anchor_pos = (snap.x, snap.y)
        if self.escape_bearing_world is not None and 0.0 <= now - self.escape_started_at <= 40.0:
            # We escaped and the anchor says we actually covered ground: that bearing is walkable.
            # Without this the map only ever learns walls, and a doorway we once squeezed through
            # would be vetoed for the rest of the run.
            self.passmap.mark(self.escape_bearing_world, now, blocked=False, weight=0.6)
            self.escape_bearing_world = None
        self.stuck_active_s = 0.0
        self.stuck_best_net_yd = 0.0
        self.stuck_frozen_s = 0.0
        self.stuck_level_applied = 0

    def _hop_is_pointless(self, cell, now: float, hdg: float | None) -> bool:
        """True when a jump would be the third wasted attempt against the same piece of geometry.

        2026-12-12 09:0x: 19 WALL_HOP + 20 SLOPE_CLIMB ticks in four minutes, every one of them
        logged at "0.0 yards", i.e. the body was already touching a 3D building wall. A jump only
        makes sense over something LOW; when the passability map already holds that bearing as a
        wall, and this same grid cell has been hopped twice, hopping again just burns two seconds.
        Returning True sends control to the turn-away branch instead, which is the only thing that
        ever clears a wall.
        """
        seen = self.hop_cell_attempts.get(cell, 0)
        if seen >= 2:
            return True
        if hdg is not None and self.passmap.blockedness(hdg, now) >= 0.55 and seen >= 1:
            return True
        return False

    def _note_hop_attempt(self, cell) -> None:
        self.hop_cell_attempts[cell] = self.hop_cell_attempts.get(cell, 0) + 1

    def _stuck_pocket(
        self,
        scan: VisualCorridorScan | None,
        cur_hdg: float | None = None,
        now: float | None = None,
    ) -> int:
        """Which side to leave a pocket through.

        The single-frame answer (`left_risk < right_risk`) is only 44 deg wide: at half a yard
        from a fence it describes one yard of the world, so two escapes in a row can both pick
        "the open side" and both walk into different walls of the same yard. Once the passability
        map has evidence, it -- not this frame -- decides, and it already knows which sides were
        tried and failed.
        """
        if now is not None and cur_hdg is not None and self.passmap.observations >= 6:
            left_open, right_open = self.passmap.side_openness(cur_hdg, now)
            self._why("pocket", True, l=round(left_open, 2), r=round(right_open, 2),
                      why="按世界坐标通行记忆选边", known=self.passmap.summary(now)["walls"])
            if abs(right_open - left_open) >= 0.05:
                return -1 if left_open > right_open else 1
            side = self.unstick_side
            self.unstick_side = -self.unstick_side
            return side
        if scan is not None and scan.valid and abs(scan.right_risk - scan.left_risk) >= 0.10:
            return -1 if scan.left_risk < scan.right_risk else 1
        side = self.unstick_side
        self.unstick_side = -self.unstick_side
        return side

    def _stuck_guard(
        self,
        snap: LampSnapshot,
        cur_hdg: float | None,
        scan: VisualCorridorScan | None,
        now: float,
        cmds: list[Command],
        obj: VisualObjective | None,
        motion: float = 99.0,
        frame: np.ndarray | None = None,
    ) -> BotStep | None:
        """Hard fallback: "I have not actually GONE anywhere for N seconds".

        The per-frame reflexes cannot answer this. `VISUAL_AVOID` re-decides from a single frame,
        so a rock pocket produces an endless 45 deg ping-pong (left blocked -> skirt right -> right
        blocked -> skirt left), and `vision_detour_until` is refreshed every 320 ms so it never
        lapses. This guard only looks at NET displacement from an anchor, and escalates by itself:

          >= 6 s, < 7 yd  -> stop W, hard 100 deg turn away from the blocked half, hold 2.2 s
          >=14 s          -> also DROP the unreachable visual goal (it is what keeps pulling the
                             body back into the same pocket) and force a fresh VLM look
          >=26 s          -> back up with S (nose-first geometry cannot be walked out of), then
                             180 deg about-face for 4 s

        `motion` is the centre-playfield frame difference (0.5 ms). It is the honest measure of
        "am I pushing into a wall": sliding UP a mountainside keeps drifting the GPS by a few yards
        per second, which used to reset this watchdog every time it crossed 7 yd -- so the bot
        ground against the same slope forever. A frozen picture (<2.0) now means "blocked" no
        matter what the coordinates claim, and it also doubles the count-down.
        """
        if not snap.has_coords or cur_hdg is None:
            return None
        # Only ticks that actually come through the vision loop may ACCUMULATE stuck time: combat /
        # loot / rest / dialog never reach here, and standing still there is not a navigation
        # failure. Time is integrated (and clamped per tick) instead of comparing wall-clock
        # against an anchor, because our own escape turns create 1-2 s gaps in this loop.
        raw_dt = now - self.stuck_last_seen_at
        dt = max(0.0, min(raw_dt, 1.5))
        self.stuck_last_seen_at = now
        if self.stuck_anchor_pos is None:
            self.stuck_anchor_pos = (snap.x, snap.y)
            self.stuck_active_s = 0.0
            return None
        net_yd = dist_yards(self.stuck_anchor_pos[0], self.stuck_anchor_pos[1], snap.x, snap.y)
        # -- coordinate truth: "W is down and the body is not moving" -------------------------
        # The colour-based corridor scanner called a bare dirt cliff face "centre risk 0.01" (see
        # f0017_135548_ENGAGE.jpg: the slope fills half the frame) and the client reported
        # 5.7-6.8 yd/s the whole time the body covered 0.02-0.10 yd per tick -- 2.4 yd in 89 s.
        # Both sensors were lying in the same direction, which is why `pm.here` stayed 0.00 while
        # the body ground against the hill and every escape picked another blocked bearing.
        # Displacement is the one thing that cannot lie: if W has been down for 1.2 s and the
        # body has not covered 0.6 yd, that world bearing is a wall, whatever the camera thinks.
        if self.w_held and snap.has_coords:
            if self.pin_pos is None or raw_dt > 1.5 or now - self.pin_at > 3.0:
                self.pin_pos, self.pin_at = (snap.x, snap.y), now
            elif now - self.pin_at >= 0.7:
                moved = dist_yards(self.pin_pos[0], self.pin_pos[1], snap.x, snap.y)
                if moved < 0.45:
                    self.passmap.mark(cur_hdg, now, blocked=True, weight=1.0)
                    self.passmap.mark((cur_hdg + 15.0) % 360.0, now, blocked=True, weight=0.5)
                    self.passmap.mark((cur_hdg - 15.0) % 360.0, now, blocked=True, weight=0.5)
                    self._record_corridor_blocked(snap, cur_hdg, now, "wall_pin", frame=frame)
                    self._why("pin", False, moved=round(moved, 2),
                              s=round(now - self.pin_at, 1), why="按着W却没位移(约3帧)，立即判定撞墙并触发绕障")
                    # Immediate physical pin escalation: 0.7 s (~3 ticks) with < 0.45 yd moved
                    # triggers rung-1 escape right away instead of sitting nose-first for 3-6 s!
                    self.stuck_active_s = max(self.stuck_active_s, 6.0)
                self.pin_pos, self.pin_at = (snap.x, snap.y), now
        else:
            self.pin_pos, self.pin_at = None, -100.0
        # Frozen picture only means "blocked" while we are actually DRIVING into it. Standing
        # still (waiting for a VLM verdict, holding a turn) also freezes the view but is not a
        # navigation failure, so require W to be down.
        pushing = motion < 2.0 and self.w_held
        if pushing:
            self.stuck_frozen_s += dt
        else:
            self.stuck_frozen_s = max(0.0, self.stuck_frozen_s - dt)
        # The steep-slope reflex already owns its own 55 -> 110 -> 160 deg ladder, and walking up
        # a REAL slope legitimately produces a nearly static close-up view. Let it finish three
        # rungs before taking over, otherwise the two escapes interrupt each other (H56).
        if self.last_step_state == "SLOPE_CLIMB" and self.slope_slip_streak <= 3:
            if net_yd >= 7.0 and (not pushing or net_yd >= 15.0):
                self._reset_stuck(now, snap)
            return None
        # A 7 yd drift while grinding against a rock is NOT progress, but 15+ yd of net
        # displacement is: nobody slides that far along a wall, so it always re-anchors.
        if net_yd >= 7.0 and (not pushing or net_yd >= 15.0):
            if self.stuck_level_applied:
                self._why("stuck", True, why="已脱离", net=round(net_yd, 1),
                          lvl=self.stuck_level_applied, s=round(self.stuck_active_s, 1))
            self._reset_stuck(now, snap)
            return None
        # Frozen picture = physically blocked. Count time twice as fast so a rock face is
        # abandoned in ~3 s instead of the full 6 s, without touching the escape ladder itself.
        # Frozen picture = physically blocked. Count time twice as fast, and after 3 s of driving
        # into a motionless wall treat it as a full 6 s stall: a jammed camera is stronger evidence
        # than a drifting GPS, so the first escape must fire in ~3 s, not 6.
        gain = 2.0 if self.stuck_frozen_s >= 1.5 else 1.0
        self.stuck_active_s += dt * gain
        if self.stuck_frozen_s >= 3.0:
            self.stuck_active_s = max(self.stuck_active_s, 6.0)
        stuck_s = self.stuck_active_s
        self.stuck_best_net_yd = max(self.stuck_best_net_yd, net_yd)
        # `tier` picks the action, `seq` only makes sure each action fires once. Past tier 3 the
        # U-turn repeats every 12 s instead of giving up for the rest of the run.
        if stuck_s >= 26.0:
            tier = 3
            seq = 3 + int((stuck_s - 26.0) // 12.0)
        elif stuck_s >= 14.0:
            tier, seq = 2, 2
        elif stuck_s >= 6.0:
            tier, seq = 1, 1
        else:
            return None
        # Repeated rung-1 is not a ladder, it is the same pocket asking again. Escapes are counted
        # ACROSS anchor resets (a failed rung-1 `_reset_stuck`s and restarts the 6 s clock), so two
        # escapes inside 45 s while still inside 8 yd of the anchor means the last one achieved
        # nothing: skip straight to rung 3, which is the only rung that stops walking, backs out
        # with S and drops the unreachable goal that keeps pulling the body back in.
        self.escape_hist = [t for t in self.escape_hist if now - t <= 45.0]
        if tier < 3 and len(self.escape_hist) >= 2 and net_yd < 8.0:
            tier = 3
            seq = max(3, 3 + int((stuck_s - 26.0) // 12.0))
            self._why("escape_boost", True, n=len(self.escape_hist), net=round(net_yd, 1),
                      why="45秒内第2次脱困仍无进展，直接升到后退级")
        if seq <= self.stuck_level_applied:
            return None

        # Always scan the LIVE frame before picking an escape side (never trust a stale scan from a
        # previous heading/position — e.g. f0852 -> f0859 showed a 9s / 74-deg stale cv_scan!).
        if frame is not None:
            scan = self._scan_corridor(frame)
            self.last_visual_scan = scan
            self.last_visual_scan_at = now
        side = self._stuck_pocket(scan, cur_hdg, now)
        deg = 100.0 if tier == 1 else 150.0 if tier == 2 else 180.0
        # 2.2 / 3.0 / 4.0 s was measured on a body that had actually left the pocket. It had not:
        # the escape bearing was re-derived from the same one-yard view that got us stuck, so the
        # walk half of the escape was spent walking into the next wall of the same yard. Hold the
        # committed bearing long enough (~20 yd at running speed) to leave a yard-sized pocket,
        # and let the passability map -- not the current frame -- say which bearing that is.
        dur = 3.0 if tier == 1 else 4.5 if tier == 2 else 5.5
        if scan is not None and scan.valid and scan.center_blocked and cur_hdg is not None:
            # Whatever is straight ahead has just been proved blocked; the frame that got us here
            # must not be allowed to recommend it again (nor its 15 deg neighbours).
            self.passmap.mark(cur_hdg, now, blocked=True, weight=0.8)
        if (
            self.escape_bearing_world is not None
            and 0.0 <= now - self.escape_started_at <= 40.0
        ):
            # The previous escape is over and we are stuck again: that side did not work. The
            # single most expensive thing this bot did all run was choosing the same wall twice.
            self.passmap.mark(
                self.escape_bearing_world, now, blocked=net_yd < 3.0, weight=0.9
            )
        goal_hdg_esc: float | None = None
        if obj is not None and snap.has_coords and obj.target_x > 0.0 and obj.target_y > 0.0:
            goal_hdg_esc = bearing_yards_deg(snap.x, snap.y, obj.target_x, obj.target_y)
        # The ladder (100 / 150 / 180) is the fallback contract: when the camera is jammed into a
        # cliff EVERY bearing is blocked, so no map can say which way out, and a large decisive
        # turn is the only thing that ever helps. The map may only OVERRIDE the ladder when it can
        # name a direction that is materially more open than the ladder's choice -- that is the
        # ordinary case (a yard with a gate), and it is exactly what the 09:0x run lacked.
        escape_bearing = (cur_hdg + deg * side) % 360.0
        cand = self.passmap.best_heading(
            now, goal_bearing=goal_hdg_esc, heading=cur_hdg, max_turn=deg
        )
        cand_open = self.passmap.openness(cand, now)
        ladder_open = self.passmap.openness(escape_bearing, now)
        if cand_open >= 0.30 and cand_open >= ladder_open + 0.15:
            signed = angle_diff_deg(cur_hdg, cand)
            if abs(signed) >= 20.0:
                side = 1 if signed > 0 else -1
                deg = abs(signed)
                escape_bearing = cand
                self._why("escape_map", True, bearing=round(cand, 0), open=round(cand_open, 2),
                          ladder_open=round(ladder_open, 2), why="世界坐标记忆给出更开阔的朝向")
        # Nose-first: W is worthless here, release it BEFORE the body rotates.
        self._stop_walk(cmds)
        if self.hop_trial is not None:
            hz, hctx, hpos, _, hstart = self.hop_trial
            self.hop_trial = None
            if snap.zone_hash == hz and 0 <= now - hstart <= 4.0 and dist_yards(*hpos, snap.x, snap.y) <= 3.5:
                self._settle_habit("wall_hop", hz, hctx, hpos, "hop", False, "stuck_escape")
        if self.slope_trial is not None:
            sz, sctx, spos, sact, sstart = self.slope_trial
            self.slope_trial = None
            if snap.zone_hash == sz and 0 <= now - sstart <= 8.5 and dist_yards(*spos, snap.x, snap.y) <= 6.5:
                self._settle_habit("slope_escape", sz, sctx, spos, sact, False, "stuck_escape")
        if tier >= 3:
            cmds.append(Command(op="key_tap", key="S", hold_ms=780))
        dropped = ""
        if tier >= 2 and obj is not None:
            dropped = f"，放弃不可达目标({obj.description[:12]})"
            self._remember_dropped_spot(obj, snap, now)
            self._penalize_dropped_scene(obj, now, f"stuck_pocket_L{tier}")
            self.vision_events.append(
                {
                    "event": "goal_dropped",
                    "kind": obj.kind,
                    "source": obj.source,
                    "reason": f"stuck_pocket_L{tier}",
                    "description": obj.description[:40],
                    "repel_s": GOAL_DROP_REPEL_S,
                }
            )
            self.clear_visual_objective(f"卡死{tier}级脱困")
            obj = None
            # The goal re-scout must see the NEW view (after the turn), not the wall we just left.
            self.last_vision_scout_at = -100.0
            self.last_vlm_api_at = -100.0
        self.vision_detour_heading = escape_bearing
        # Remember WHICH world bearing this escape committed to: if we are stuck again within
        # 40 s, that bearing gets recorded as a wall and the next escape must pick another one.
        self.escape_bearing_world = escape_bearing
        self.escape_started_at = now
        # The escape must own BOTH phases: the rotation AND a real walk afterwards. Expiring the
        # lock right after the turn is what handed control back to the per-frame avoid branch, which
        # instantly re-anchored the detour to goal+-45 and pulled the body into the same pocket.
        turn_s = min(1.0, max(0.20, deg / self.turn_rate_dps * 0.98))
        self.vision_detour_until = now + turn_s + dur
        self.vision_detour_reason = f"卡死脱困L{tier}({deg:.0f}°)"
        self.escape_until = now + turn_s + dur
        self.escape_deg = deg * side
        self.visual_steer_offset_deg = 0.0
        self.visual_steer_until = 0.0
        self.visual_steer_side = side
        self.turn_commit_side = 0
        self.turn_commit_until = 0.0
        self.stuck_level_applied = seq
        self.stuck_escapes += 1
        self.escape_hist.append(now)
        tkey = "RIGHT" if side > 0 else "LEFT"
        dir_zh = "右" if side > 0 else "左"
        hold = int(turn_s * 1000.0)
        self._why("stuck", True, lvl=tier, seq=seq, stuck_s=round(stuck_s, 1), net=round(net_yd, 1),
                  deg=deg, side=dir_zh, hold_s=dur, dropped=bool(dropped), n=self.stuck_escapes)
        self._turn(cmds, tkey, hold, before_heading=cur_hdg, now=now, urgent=True)
        self.w_block_until = max(self.w_block_until, now + turn_s + 0.05)
        self.next_action_at = now + turn_s + 0.20
        return BotStep(
            "STUCK_ESCAPE",
            f"卡死净位移仅{net_yd:.1f}码/{stuck_s:.0f}秒，停走向{dir_zh}硬转{deg:.0f}°离开死胡同"
            f"(第{tier}级/第{seq}次){dropped}",
            cmds,
            tick_hint=0.08,
        )

    def _goal_mutes_combat(self, snap: LampSnapshot) -> bool:
        """True only when the active visual goal is CLOSE enough to be worth skipping a fight for.

        A VLM landmark estimated 20-25 yd away must never silence mob acquisition: that is exactly
        what produced the 2026-12-09 23:00 run (0 kills in 49 s while walking past mobs, because
        every ACQUIRE/ENGAGE branch was gated behind `obj.kind in (...)` with no distance check).
        """
        obj = self.visual_objective
        if obj is None or obj.kind not in ("quest_area", "quest_npc", "exit_door"):
            return False
        if obj.kind == "quest_area":
            # A quest AREA is a destination, not a doorway: the spec (H53) says side mobs must not
            # hijack the march there, so distance never unlocks combat for it.
            self._why("goal_mutes", True, kind="area", dist=obj.est_dist_yd, why="area恒压制")
            return True
        if snap.has_coords and obj.target_x > 0.0 and obj.target_y > 0.0:
            d = dist_yards(snap.x, snap.y, obj.target_x, obj.target_y)
            muted = d <= 15.0
            self._why("goal_mutes", muted, kind=obj.kind[:5], dist=d, lim=15.0,
                      why=("近目标优先交付" if muted else "远目标不拦打怪"))
            return muted
        self._why("goal_mutes", True, kind=obj.kind[:5], why="无坐标无法测距")
        return True

    # ------------------------------------------------------------------
    # Target picking: TAB sweep (quest-first, near-first) + fight gate
    # ------------------------------------------------------------------
    def _plate_list(self, frame: np.ndarray, now: float) -> list[dict]:
        """Nameplates with a perspective-based closeness estimate, cached once per tick.

        A nameplate bar is a fixed-size UI quad projected onto the screen, so its pixel WIDTH is
        the monotonic distance cue (close mob -> wide bar, capped by the detector's max width).
        Vertical position is NOT used: a mob at 4 yd puts its bar above the viewport.
        """
        if self.tick_plates_at == now:
            return self.tick_plates
        raw = detect_enemy_nameplates(frame)
        green = detect_combat_green_nameplates(frame, raw) if (self.tick_in_combat and self.vision_first) else []
        green_set = set(green)
        if green:
            raw = list(raw) + green
        dim_h = dim_hostile_bars(frame, raw) if self.vision_first else []
        dim_n = dim_neutral_bars(frame, list(raw) + dim_h) if self.vision_first else []
        dim = dim_h + dim_n
        dim_set = set(dim)
        self.last_plates_cache = list(raw) + dim
        h, w = frame.shape[:2]
        maxw = 180.0 * (w / 1280.0)
        out: list[dict] = []
        for cx, cy, bw, bh in self.last_plates_cache:
            pt = (cx, cy, bw, bh)
            is_dim = pt in dim_set
            if is_dim:
                kind = "dim"
            elif pt in green_set:
                kind = "combat_green"
            else:
                px0, px1 = max(0, cx - max(1, bw // 4)), min(w, cx + max(1, bw // 4) + 1)
                py0, py1 = max(0, cy - max(1, bh // 4)), min(h, cy + max(1, bh // 4) + 1)
                patch = frame[py0:py1, px0:px1]
                if patch.size >= 3:
                    g_mean = float(patch[:, :, 1].mean())
                    r_mean = float(patch[:, :, 2].mean())
                    kind = "red" if (g_mean <= 95.0 and (r_mean - g_mean) >= 48.0) else "yellow"
                    # A faded Classic bar can be as thick as a Slate bar.
                    # Slate keeps its green component even at similar red levels.
                    if self.vision_first and kind == "red" and r_mean < 135 and g_mean < 20:
                        is_dim, kind = True, "dim"
                else:
                    kind = "red"
            out.append(
                {
                    "dim": is_dim,
                    "kind": kind,
                    "cx": cx,
                    "cy": cy,
                    "bw": bw,
                    "bh": bh,
                    "near": max(0.0, min(1.0, (bw / max(1.0, maxw) - 0.22) / 0.62)),
                    "err": ((cx - w * 0.5) / max(1.0, w * 0.5)) * 44.0,
                }
            )
        out.sort(key=lambda p: (-p["near"], abs(p["err"])))
        self.tick_plates = out
        self.tick_plates_at = now
        return out

    @staticmethod
    def _plate_side_risk(plates: list[dict]) -> tuple[float, float]:
        """Aggro exposure per side: how much close hostile mass sits left / right of us."""
        left = right = 0.0
        for p in plates:
            if p["near"] < 0.18:
                continue
            if p["err"] < -8.0:
                left += p["near"]
            elif p["err"] > 8.0:
                right += p["near"]
        return min(1.0, left), min(1.0, right)

    @staticmethod
    def _contact_plate(plates: list[dict]) -> dict | None:
        """A mob whose bar is nearly full-width and near the crosshair is already in our face."""
        for p in plates:
            if p["near"] >= 0.62 and abs(p["err"]) <= 26.0:
                return p
        return None

    @staticmethod
    def _add_count(plates: list[dict]) -> int:
        """How many hostiles are physically close enough to join the fight (adds / camp density).

        `near` is a screen-size proxy: >= 0.40 is roughly the width a bar reaches inside ~15 yd,
        so anything at or above that is a mob that can aggro us, not scenery on the horizon.
        """
        return sum(1 for p in plates if p["near"] >= 0.40 and abs(p["err"]) <= 62.0)

    def _warn_stale_addon(self, snap: LampSnapshot, now: float) -> None:
        """Say it out loud when the installed VisorField is too old to report quest progress.

        Both quest strips are optional at the wire level (`magic 176` / `179`), which is what lets
        the bot survive an un-updated addon -- but it also means "the plugin was never reinstalled"
        looks exactly like "this quest has no kill objective". Every quest signal then reads null,
        `target_is_quest` stays false (the old `questTarget()` still gates on `suitable()`), and the
        controller quietly falls back to killing the nearest red bar. That silence is expensive: the
        work looks unshipped in the log when all that is missing is a `/script ReloadUI()`.
        """
        if self.addon_stale_warned or not snap.v2_ready or snap.quest_count <= 0:
            return
        fresh = snap.quest_kill_pending is not None or getattr(snap, "quest_remaining", None) is not None
        # The quest rows being PAINTED is the real question. Rows 8..10 are the last thing the client
        # draws, so a frame grabbed mid-composite loses them for a moment; warning "your addon is out
        # of date" for that sends the reader after a /script ReloadUI() that fixes nothing. Only an
        # addon that never paints those rows at all is actually stale.
        if getattr(snap, "quest_strip_present", False):
            fresh = True
        dt = min(max(now - self.addon_probe_at, 0.0), 1.5)
        self.addon_probe_at = now
        self.addon_stale_s = 0.0 if fresh else self.addon_stale_s + dt
        if self.addon_stale_s < 6.0:
            return
        self.addon_stale_warned = True
        self.vision_events.append(
            dict(
                event="addon_stale",
                quests=snap.quest_count,
                mission=snap.mission_code,
                seconds=round(self.addon_stale_s, 1),
            )
        )

    def _quest_pending_kills(self, snap: LampSnapshot, now: float) -> bool:
        """Do we currently know of an unfinished 'kill N of X' objective?

        Preferred source is the addon's explicit flag (VisorField row 4, bit). Without it we use
        the weaker but self-correcting signal: once the client flagged ANY target as a quest mob
        (`target_is_quest`), the quest log evidently wants kills, so keep honouring that.
        The window used to be 120 s, which quietly switched the quest-first filter OFF during any
        slow stretch of the quest (or after a death / vendor trip), and the bot went back to
        killing whatever red bar was nearest. 10 minutes still expires once the objective is
        actually done, and `_allow_candidate`'s 25 s trash window keeps travel from dead-locking.
        """
        if snap.objective_kill is not None:
            return snap.objective_kill
        explicit = getattr(snap, "quest_kill_pending", None)
        if explicit is not None:
            return bool(explicit)
        if self.saw_quest_mob_at > 0.0 and (now - self.saw_quest_mob_at) <= 600.0:
            return True
        # Third tier, and on an old addon the ONLY tier: `mission_code` is non-None exactly when
        # Lua found an unfinished quest, so "we have a code and the log is not empty" already means
        # "an objective is open". Note what is deliberately NOT required here: that the code appear
        # in some hand-written table. Requiring that is the bug this line replaced -- the player's
        # two open quests both came back as code 15 ("no keyword matched") and every quest signal
        # went silent, which is precisely the "no target, it is just brute-forcing" report. An
        # unknown quest is still a quest; the field gets learned at runtime.
        #
        # The addon now reports the KIND of open work instead of a per-quest route number:
        # 11 = slay, 12 = collect, 13 = finished and waiting to be handed in, 15 = open but
        # unclassified. Only the first and last mean "go and kill something"; the legacy 1..7 codes
        # an older addon still sends were all kill quests, so they keep counting.
        code = snap.mission_code
        if code is None or snap.quest_count <= 0 or code in (0, 12, 13):
            return False
        return not snap.vendor_needed

    def _cand_from_snap(
        self, snap: LampSnapshot, now: float, plates: list[dict] | None = None
    ) -> dict | None:
        if not snap.v2_ready or not snap.has_live_hostile_target or snap.target_dead:
            return None
        dlvl = (snap.target_level or 0) - (snap.level or 1)
        tier = getattr(snap, "target_range_tier", None)
        cand = {
            "quest": bool(snap.target_is_quest),
            "suit": bool(snap.target_suitable),
            "lvl": int(snap.target_level or 0),
            "dlvl": int(dlvl),
            "follow": bool(snap.target_in_follow),
            "melee": bool(snap.target_in_melee or (tier is not None and tier >= 3)),
            "tier": tier,
            "thp": int(snap.target_hp_pct),
            "on_me": bool(snap.target_on_me),
            "near": 1.0,  # unknown plate size -> behave like the old <=28 yd rule
            "seen_at": now,
        }
        # Screen-size distance proxy for the CURRENT target: prefer bright (selected) bars over
        # dim unselected bystanders so a nearby bystander never masquerades as a distant TAB target.
        cand["plates_seen"] = False
        if plates:
            bright_plates = [p for p in plates if not p.get("dim")]
            use_plates = bright_plates if bright_plates else ([] if tier is not None else plates)
            best = None
            for p in use_plates:
                if abs(p["err"]) <= 34.0 and (best is None or p["near"] > best):
                    best = p["near"]
            if best is not None:
                cand["near"] = float(best)
                cand["plates_seen"] = True
            elif not bright_plates and tier is not None:
                cand["near"] = 0.25
        # Exact Lua target range tier (1.14.2 fixed-width nameplates cannot rely on bar width alone!):
        #   tier 3: <=5 yd melee | tier 2: <=10 yd close | tier 1: 11..28 yd | tier 0: >28 yd far
        if tier is not None:
            if tier >= 3:
                cand["near"] = max(cand["near"], 0.95)
            elif tier == 2:
                cand["near"] = max(cand["near"], 0.72)
            elif tier == 1:
                cand["near"] = min(cand["near"], 0.52) if cand["plates_seen"] else 0.35
            else:
                cand["near"] = min(cand["near"], 0.15)
        # Reachability is the whole point of the pick policy:
        #   melee / <=10 yd           -> free/close kill, take it
        #   <=28 yd AND visibly near  -> a real pull, not a cross-country march
        #   quest mobs                -> allowed from further out, that IS the objective
        near_min = 0.12 if cand["quest"] else 0.30
        if tier is not None:
            cand["pull"] = bool(
                tier >= 2
                or (tier == 1 and (cand["quest"] or cand["plates_seen"] or cand["follow"]))
                or (tier == 0 and cand["quest"] and cand["plates_seen"])
            )
        else:
            cand["pull"] = bool(
                cand["melee"]
                or (cand["follow"] and cand["near"] >= near_min)
                or (cand["plates_seen"] and cand["near"] >= 0.42)
            )
        # A quest mob is exempt from the "+2 levels only" comfort rule: starter chains routinely
        # point at mobs 3 levels up, and refusing them meant the objective never progressed
        # (`target_suitable` ships that same +2 cap, so `suit` is false in exactly those cases).
        lvl_cap = 3 if cand["quest"] else 2
        # `target_suitable` also folds in "elite" and "tapped by someone else". If the level sits
        # inside the normal band yet suitable says no, it is one of those two -- never relax there.
        elite_or_tapped = (not cand["suit"]) and dlvl <= 2
        cand["ok"] = (
            cand["pull"]
            and cand["thp"] > 0
            and dlvl <= lvl_cap
            and (
                cand["suit"]
                or (cand["melee"] and dlvl <= 2)
                or (cand["quest"] and not elite_or_tapped)
            )
        )
        cand["score"] = self._cand_score(cand)
        return cand

    @staticmethod
    def _cand_score(c: dict) -> float:
        """Lower is better. Quest mob first, then reachable, then cheap (weak/hurt/danger-free)."""
        s = 0.0
        if c["quest"]:
            s -= 60.0
        tier = c.get("tier")
        if tier is not None:
            if tier >= 3:
                s -= 24.0
            elif tier == 2:
                s -= 16.0
            elif tier == 1:
                s += 8.0
            else:
                s += 52.0
        elif c["melee"]:
            s -= 18.0
        elif not c["follow"]:
            s += 45.0
        elif not c.get("pull", True):
            s += 22.0  # in follow range but still a long walk across open ground
        s += (1.0 - min(1.0, c.get("near", 1.0))) * 16.0  # closer on screen = cheaper to reach
        if c["dlvl"] >= 3:
            if not c["quest"]:
                s += 60.0  # outside the comfort band: misses, resists, adds -- unless it IS the quest
        elif c["dlvl"] > 0:
            s += 8.0 * c["dlvl"]
        if c["dlvl"] <= -5:  # grey: no xp, no drop worth the detour
            s += 35.0
        elif c["dlvl"] <= -3:
            s += 6.0
        s += (100 - c["thp"]) * 0.10  # already wounded = cheap kill
        if c["on_me"]:
            s -= 24.0  # it is already biting us: finishing it beats dragging it along
        return s

    def _allow_candidate(self, cand: dict, snap: LampSnapshot, now: float) -> tuple[bool, str]:
        """Quest-first policy: don't spend the run farming trash the quest never asked for."""
        if (self.field_type in ("scarlet", "messenger") and not snap.combat and not cand["melee"]
                and (snap.x >= 36.36 or self._add_count(self.tick_plates) >= 2)):
            return False, "营地密集，留在外侧"
        if cand["quest"]:
            self.saw_quest_mob_at = now
            return True, ""
        if self.quest_phase in ("kill", "objective"):
            # During an UNMAPPED objective search (custom server / unknown drop quest with no
            # Drops.lua entry), test safe nearby mobs after 8s so quest items actually drop and
            # get learned instead of skipping 30 mobs in circles with kills=0.
            max_adds = 3 if snap.level <= 5 else 2
            unmapped_opportunistic = (
                self.quest_phase == "objective"
                and self.field_type is None
                and self.unmapped_key is not None
                and (now - self.unmapped_since) >= 8.0
                and (cand["follow"] or cand["pull"])
                and cand["dlvl"] <= 1
                and snap.hp_pct >= 75
                and self._add_count(self.tick_plates) <= max_adds
                and (now - self.last_combat_kill_at) >= 4.0
                and (self.saw_quest_mob_at <= 0.0 or (now - self.saw_quest_mob_at) >= 20.0)
            )
            if unmapped_opportunistic:
                self.pick_stats["grind_grace"] += 1
                return True, "未知任务区顺路清怪"
            self.pick_stats["quest_only_skip"] += 1
            return False, "有任务在执行，跳过无关目标"
        if not self._quest_pending_kills(snap, now):
            return True, ""
        if cand["on_me"] or cand["melee"]:
            return True, "已贴身/咬我"
        if now < self.grind_grace_until:
            self.pick_stats["grind_grace"] += 1
            return True, "任务怪空窗期清怪"
        idle = now - self.saw_quest_mob_at if self.saw_quest_mob_at > 0.0 else 1e9
        if idle >= 25.0:
            self.grind_grace_until = now + 20.0
            self.pick_stats["grind_grace"] += 1
            return True, "25s无任务怪，暂开清怪"
        self.pick_stats["quest_only_skip"] += 1
        return False, "只打任务怪"

    @staticmethod
    def _quest_cell(x: float, y: float) -> tuple[float, float]:
        """Snap a map position to the half-unit grid used for spawn cells and cooldowns.

        One map unit is ~45x30 yards here, so whole-unit cells would merge two different corners of
        a field into one "we already cleared that" verdict.
        """
        return (round(x * 2.0) / 2.0, round(y * 2.0) / 2.0)

    def _quest_field_spot(
        self, code: int | None, key: int | None, snap: LampSnapshot, now: float
    ) -> tuple[float, float, float] | None:
        """Where inside this quest's mob field to walk next -- learned, never looked up.

        Two sources only, both content-free:

        1. **Where the objective counter actually dropped.** A cell that produced a kill is worth
           returning to, and the book is keyed by the quest's own identity, so it works for any
           quest in any zone without anyone typing coordinates in advance.
        2. **A coverage sweep** when nothing is learned yet (see `_quest_search_step`).

        What is deliberately gone: the old per-quest anchor table. It could only ever describe the
        seven errands somebody typed by hand, and any quest outside it got no heading at all --
        the player's own open quests decoded as mission_code 15 and the bot walked at random.
        """
        book_key = key if key else code
        if book_key is None:
            return None

        if key and self.plan_key == key and self._discovery_task(snap):
            point = self._survey_goal(snap, now)
            return (*point, 25.) if point else self._quest_search_step(book_key, snap, now)

        best: tuple[float, float, float] | None = None
        best_score = -1e18
        for (cx, cy), weight in (self.quest_spawn_cells.get(book_key) or {}).items():
            if self.quest_spawn_cooling.get((cx, cy), -1e18) > now:
                continue
            if self._repel_dropped_spot(cx, cy, now):
                continue
            d = dist_yards(snap.x, snap.y, cx, cy)
            score = 12.0 * min(weight, 8.0) - 0.5 * d
            if score > best_score:
                best_score, best = score, (cx, cy, 60.0)
        if best is not None:
            return best
        return self._quest_search_step(book_key, snap, now)

    def _quest_search_step(
        self, book_key: int, snap: LampSnapshot, now: float
    ) -> tuple[float, float, float] | None:
        """Generic "go and look" pattern for a quest whose mob field we have not found yet.

        Standing still and re-reading the same screenshot is not a search. Neither is walking the
        one direction the VLM happens to call open. This sweeps eight bearings around the spot
        where the objective first appeared, and grows the ring (30 -> 48 -> 77 -> 123 yd) every
        time a full circle comes back empty, so coverage expands instead of circling one corner.

        Every visited cell is cooled by the caller on arrival, so the sweep actually rotates. The
        first objective drop calls `_quest_search_forget`, which re-centres the search on the cell
        that worked -- that is the whole learning loop, and it needs no per-quest data.
        """
        st = self.quest_search.get(book_key)
        if st is None or dist_yards(st["ox"], st["oy"], snap.x, snap.y) > QUEST_SEARCH_MAX_YD + 40.0:
            # First use, or we drifted far from where we started looking: begin again from here.
            st = {"ox": snap.x, "oy": snap.y, "r": QUEST_SEARCH_RING_YD, "i": self._sweep_index()}
            self.quest_search[book_key] = st
        # Three rings per call: if every bearing on this ring is cooling (we already probed
        # them), widen instead of returning None -- None used to be read as "go back to the
        # origin" and that turned a failed ring into another lap around the same corner.
        for _round in range(3):
            for _ in range(8):
                bearing = math.radians(st["i"] * 45.0)
                rx = st["ox"] + st["r"] * math.cos(bearing) / self.grid.aspect[0]
                ry = st["oy"] - st["r"] * math.sin(bearing) / self.grid.aspect[1]
                st["i"] += 1.0
                if st["i"] >= 8.0:
                    st["i"] = 0.0
                    st["r"] = min(QUEST_SEARCH_MAX_YD, st["r"] * QUEST_SEARCH_GROW)
                if not (0 < rx < 100 and 0 < ry < 100) or self.grid.is_blocked(self.grid.to_cell(rx, ry)):
                    continue
                if self.grid.line_has_obstacle(snap.x, snap.y, rx, ry):
                    continue
                if self.quest_spawn_cooling.get(self._quest_cell(rx, ry), -1e18) > now:
                    continue
                if self._repel_dropped_spot(rx, ry, now):
                    continue
                return rx, ry, max(45.0, st["r"])
            st["r"] = min(QUEST_SEARCH_MAX_YD, st["r"] * QUEST_SEARCH_GROW)
        return None

    def _sweep_index(self) -> float:
        """Rotate the first bearing of each new search, so two cold starts never share a direction."""
        self.quest_sweep_deg = (self.quest_sweep_deg + 47.0) % 360.0
        return float(int(self.quest_sweep_deg // 45.0) % 8)

    def _quest_search_forget(self, book_key: int | None, centre: tuple[float, float] | None) -> None:
        """Re-base a quest's search on the place that just worked (or drop it entirely)."""
        if book_key is None:
            return
        st = self.quest_search.get(book_key)
        if centre is None or st is None:
            self.quest_search.pop(book_key, None)
            return
        st["ox"], st["oy"] = centre
        st["r"] = QUEST_SEARCH_RING_YD
        st["i"] = 0.0

    def _rebase_unmapped_on_kill(self, now: float) -> None:
        """Move an unmapped objective's sweep on top of where a kill just paid out.

        The objective counter only drops for quest-tagged mobs, so a kill of ordinary trash
        never re-centred the sweep: the bot kept probing the walled corner it first saw the
        quest in (5.5 min around the Deathknell inn, 18 probes, 0 quest kills) while the only
        proven live-mob spot was the field outside town where its one kill happened. Any
        combat XP credit is proof that mobs stand there and that the spot is reachable, so
        the sweep resumes outward from the kill instead of walking back to the old origin.
        """
        if (self.last_combat_kill_pos is None
                or self.last_combat_kill_at <= self.unmapped_kill_used_at
                or self.last_combat_kill_at < self.unmapped_since
                or now - self.last_combat_kill_at > 120.0
                or not hasattr(self, "unmapped_origin")):
            return
        self.unmapped_kill_used_at = self.last_combat_kill_at
        kx, ky = self.last_combat_kill_pos
        ox, oy = self.unmapped_origin
        if dist_yards(kx, ky, ox, oy) < 25.0:
            return
        self.unmapped_origin = (kx, ky)
        st = self.quest_search.get(self.plan_key)
        if st is not None:
            st["ox"], st["oy"] = kx, ky
            st["r"] = QUEST_SEARCH_RING_YD
            st["i"] = self._sweep_index()
        if self.quest_route and self.quest_route[-1].tag == "objective_probe":
            self.quest_route.clear()
            self.local_subpath.clear()
            self.quest_travel = QuestTravel()
        self.vision_events.append(dict(event="unmapped_rebase", key=self.plan_key,
                                      old_origin=list((ox, oy)), origin=[kx, ky],
                                      shift_yd=round(dist_yards(kx, ky, ox, oy), 1)))

    def _quest_kill_centre(self, snap: LampSnapshot) -> tuple[float, float] | None:
        """Best learned kill cell for the current objective, weighted by hits and closeness."""
        book_key = getattr(snap, "quest_key", None) or snap.mission_code
        if self.plan_key and self.plan_key == book_key and self._discovery_task(snap):
            skill = self.discovery.recall(self._discovery_task(snap))
            return skill[1] if skill and skill[0] == "enemy" else None
        book = self.quest_spawn_cells.get(book_key) if book_key is not None else None
        if not book:
            return None
        return max(book, key=lambda c: book[c] * 10.0 - dist_yards(snap.x, snap.y, c[0], c[1]))

    def _track_quest_progress(self, snap: LampSnapshot, now: float) -> None:
        """Read the addon's remaining-objective counter and learn where quest kills happen.

        Without this the bot could not tell a mob field that is still feeding it from one it
        already emptied: it walked the same polygon, killed whatever had a red bar, and called
        that progress. A counter that has not moved for QUEST_STALL_S is the missing signal.
        """
        rem = getattr(snap, "quest_remaining", None)
        code = snap.mission_code
        if rem is None or code is None or not snap.has_coords:
            return
        key = getattr(snap, "quest_key", None)
        book_key = key if key else code
        identity = (snap.zone_hash, code, book_key, snap.objective_stage2)
        if identity != self.quest_rem_code:
            # A different quest owns the counter now: rebase instead of comparing across quests.
            self.quest_rem_code, self.quest_rem_seen = identity, rem
            self.quest_rem_changed_at = now
            return
        last = self.quest_rem_seen
        self.quest_rem_seen = rem
        if last is None or rem > last:
            self.quest_rem_changed_at = now
            return
        here = self._quest_cell(snap.x, snap.y)
        if rem < last:
            self.quest_rem_changed_at = now
            if self.plan_key and self.plan_key == key and not self.field_type:
                # The typed validator owns these observations. A bare decrement
                # must not also create a permanent, zone-independent spawn.
                return
            book = self.quest_spawn_cells.setdefault(book_key, {})
            book[here] = min(10.0, book.get(here, 0.0) + float(last - rem))
            self.quest_cells_saved += 1
            # A kill right here proves this corner is alive again; lift any ban we put on it.
            for spot in list(self.quest_spawn_cooling):
                if dist_yards(spot[0], spot[1], here[0], here[1]) <= 55.0:
                    del self.quest_spawn_cooling[spot]
            # ...and a kill is also proof that the place is REACHABLE, so an abandoned-spot ban
            # ("we could not walk there") no longer applies either.
            for spot in list(self.dropped_spots):
                if dist_yards(spot[0], spot[1], here[0], here[1]) <= 55.0:
                    del self.dropped_spots[spot]
            # ...and re-centre the coverage sweep on it, so "search" follows real output instead of
            # replaying the same circle we started from ten minutes ago.
            self._quest_search_forget(book_key, here)
            self._why("quest", True, act="任务进度推进", rem=rem, got=last - rem, cell=here)
            return
        if not self._quest_pending_kills(snap, now):
            return
        stalled = now - self.quest_rem_changed_at
        if stalled < QUEST_STALL_S:
            return
        # The counter sat still long enough that this spot is empty. Forget the cells around it,
        # ban the neighbourhood, widen the search one ring and drop the goal so the next tick
        # walks somewhere else. Widening matters: without it a bad origin keeps generating the
        # same four corners and calling that "looking for the mobs".
        self.quest_rem_changed_at = now
        book = self.quest_spawn_cells.get(book_key) or {}
        for cell in list(book):
            if dist_yards(cell[0], cell[1], here[0], here[1]) <= 60.0:
                del book[cell]
        self.quest_spawn_cooling[here] = now + 150.0
        st = self.quest_search.get(book_key)
        if st is not None:
            st["r"] = min(QUEST_SEARCH_MAX_YD, st["r"] * QUEST_SEARCH_GROW)
            st["ox"], st["oy"] = here
        if self.visual_objective is not None and self.visual_objective.kind == "mob_camp":
            self.clear_visual_objective("任务进度停滞，换一片刷怪区")
        self.mission_anchor_retry_at = 0.0
        self._why("quest", True, act="任务无进展，换点", rem=rem, stall=round(stalled, 1), cell=here)

    def _scan_minimap_quests(self, frame: np.ndarray | None, now: float) -> MinimapQuestScan | None:
        """Pure-OpenCV minimap scan for yellow '!' (pickup), '?' (turn-in), and dense quest-mob dots."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
            return self.last_mm_quests
        if self.last_mm_quests is not None and now - self.last_mm_quests_at < 0.55:
            return self.last_mm_quests
        self.last_mm_quests = detect_minimap_quest_pins(frame)
        self.last_mm_quests_at = now
        return self.last_mm_quests

    def _is_mm_pin_cooled(self, tx: float, ty: float, now: float) -> bool:
        self.mm_pickup_cooling = [(x, y, u) for x, y, u in self.mm_pickup_cooling if u > now]
        return any(dist_yards(tx, ty, x, y) <= 10.0 for x, y, _u in self.mm_pickup_cooling)

    def _cool_mm_pin(self, tx: float, ty: float, now: float, ttl: float = 95.0) -> None:
        self.mm_pickup_cooling = [(x, y, u) for x, y, u in self.mm_pickup_cooling if u > now]
        self.mm_pickup_cooling.append((tx, ty, now + ttl))

    def _mission_anchor_fallback(
        self,
        snap: LampSnapshot,
        now: float,
        *,
        frame: np.ndarray | None = None,
    ) -> VisualObjective | None:
        """Turn the active objective into a direction, even while the VLM keeps chatting.

        The problem this solves is not "which quest is this" but "where do I go at all": a VLM
        scout that always answers "this road looks walkable" (priority 60) keeps a goal installed
        every tick, so anything that only speaks when the goal slot is empty never speaks. A
        16-minute run had `mission=2` the whole way and zero objective-driven destinations, while
        two thirds of its fights were spent on trash no quest wanted.

        Rules, all content-free:
        - an open kill objective outranks `road_explore`, so "walk down whatever looks open" can
          no longer displace "go find the mobs this quest is asking for";
        - the destination comes from learned kill cells, or a coverage sweep, or the player's own
          `/vf wp` marker -- never from a table of pre-typed coordinates;
        - every visited spot is cooled, so a cleared corner hands over to a fresh one instead of
          being walked to again and again.
        """
        if (not snap.has_coords or self.mode != "quest" or self._needs_delivery(snap)
                or self._exiting()):
            return None
        if snap.combat or self.tab_scan_active or now < self.mission_anchor_retry_at:
            return None
        cur = self.visual_objective
        mm_q = self._scan_minimap_quests(frame, now) if frame is not None else self.last_mm_quests

        # Pure-OpenCV Minimap Quest Priorities (outside hardcoded Deathknell hub):
        #   1) Yellow '?' (turnin) when a quest is complete -> turn in immediately
        #   2) Yellow '!' (available) nearby on minimap -> walk over and accept quest
        if not self._in_deathknell(snap) and mm_q is not None and mm_q.valid:
            if (
                snap.any_quest_complete
                and mm_q.nearest_turnin is not None
                and mm_q.nearest_turnin.dist_yd <= 68.0
                and (cur is None or cur.source not in ("minimap_qmark", "opencv_beacon"))
            ):
                tpin = mm_q.nearest_turnin
                obj_q = project_visual_objective(
                    cur_x=snap.x,
                    cur_y=snap.y,
                    cur_heading_deg=0.0,
                    rel_deg=tpin.bearing_deg,
                    dist_yd=max(6.0, tpin.dist_yd),
                    kind="quest_npc",
                    description=f"小地图黄问号交任务({tpin.dist_yd:.0f}码)",
                    source="minimap_qmark",
                    now=now,
                    arrive_radius_yd=8.5,
                    ttl_s=90.0,
                    priority=108,
                    aspect=self.grid.aspect,
                )
                if obj_q is not None and not self._is_mm_pin_cooled(obj_q.target_x, obj_q.target_y, now):
                    return obj_q

            if (
                snap.quest_count < 16
                and not snap.any_quest_complete
                and mm_q.availables
                and (cur is None or cur.kind in ("road_explore", "mob_camp"))
            ):
                max_bang_yd = 85.0 if snap.quest_count == 0 else 42.0
                for bpin in mm_q.availables:
                    if bpin.dist_yd > max_bang_yd:
                        continue
                    obj_b = project_visual_objective(
                        cur_x=snap.x,
                        cur_y=snap.y,
                        cur_heading_deg=0.0,
                        rel_deg=bpin.bearing_deg,
                        dist_yd=max(6.0, bpin.dist_yd),
                        kind="quest_npc",
                        description=f"小地图黄叹号可接任务({bpin.dist_yd:.0f}码)",
                        source="minimap_bang",
                        now=now,
                        arrive_radius_yd=8.5,
                        ttl_s=85.0,
                        priority=98,
                        aspect=self.grid.aspect,
                    )
                    if obj_b is not None and not self._is_mm_pin_cooled(obj_b.target_x, obj_b.target_y, now):
                        return obj_b

        if cur is not None:
            # Only ever displace a "keep walking, something is open" goal. Quest NPCs, exits and
            # detours are orders the player's eyes gave us; they are not ours to overrule.
            guide_moved = (
                cur.source == "guide"
                and snap.guide_x is not None
                and snap.guide_y is not None
                and dist_yards(cur.target_x, cur.target_y, float(snap.guide_x), float(snap.guide_y)) > 12.0
            )
            if not guide_moved and (cur.kind not in ("road_explore", "mob_camp") or cur.priority >= QUEST_OBJ_PRIORITY):
                return None
        # A spot the player marked in-game (/vf wp) is an explicit order: follow it regardless of
        # whether the log currently reports a kill objective.
        mx: float
        my: float
        m_rad: float
        src = "guide"
        mm_dot_cnt = 0
        if (
            not self._in_deathknell(snap)
            and mm_q is not None
            and mm_q.valid
            and mm_q.mob_cluster is not None
            and mm_q.mob_cluster.dot_count >= 5
            and mm_q.mob_cluster.dist_yd >= 18.0
            and (snap.guide_x is None or snap.quest_count > 0)
        ):
            cl = mm_q.mob_cluster
            proj_dots = project_visual_objective(
                cur_x=snap.x,
                cur_y=snap.y,
                cur_heading_deg=0.0,
                rel_deg=cl.bearing_deg,
                dist_yd=cl.dist_yd,
                kind="mob_camp",
                description=f"小地图任务怪聚集区({cl.dot_count}点)",
                source="minimap_dots",
                now=now,
                arrive_radius_yd=14.0,
                ttl_s=95.0,
                priority=84,
                aspect=self.grid.aspect,
            )
            if proj_dots is not None:
                mx, my, m_rad = proj_dots.target_x, proj_dots.target_y, 26.0
                src = "minimap_dots"
                mm_dot_cnt = cl.dot_count
            elif snap.guide_x is not None and snap.guide_y is not None:
                mx, my, m_rad = float(snap.guide_x), float(snap.guide_y), 25.0
            else:
                return None
        elif snap.guide_x is not None and snap.guide_y is not None:
            mx, my, m_rad = float(snap.guide_x), float(snap.guide_y), 25.0
        elif (
            mm_q is not None
            and mm_q.valid
            and mm_q.mob_cluster is not None
            and mm_q.mob_cluster.dot_count >= 4
            and mm_q.mob_cluster.dist_yd >= 16.0
        ):
            cl = mm_q.mob_cluster
            proj_dots = project_visual_objective(
                cur_x=snap.x,
                cur_y=snap.y,
                cur_heading_deg=0.0,
                rel_deg=cl.bearing_deg,
                dist_yd=cl.dist_yd,
                kind="mob_camp",
                description=f"小地图任务怪聚集区({cl.dot_count}点)",
                source="minimap_dots",
                now=now,
                arrive_radius_yd=14.0,
                ttl_s=95.0,
                priority=84,
                aspect=self.grid.aspect,
            )
            if proj_dots is None:
                return None
            mx, my, m_rad = proj_dots.target_x, proj_dots.target_y, 26.0
            src = "minimap_dots"
            mm_dot_cnt = cl.dot_count
        else:
            # Otherwise only march to a mob field when the log actually wants kills. In every other
            # case (deliver a quest, talk to an NPC, hand in) a synthetic destination would drag
            # the body away from the hub.
            if not self._quest_pending_kills(snap, now):
                return None
            # Neither the route code nor the objective fingerprint is required here: a learned
            # kill cell is keyed by whichever identity the addon gave us, and when neither exists
            # the coverage sweep still produces a direction. Any open quest can therefore be
            # worked on, including ones nobody has ever mapped.
            spot = self._quest_field_spot(
                snap.mission_code, getattr(snap, "quest_key", None), snap, now
            )
            if spot is None:
                return None
            mx, my, m_rad = spot
            book_key = getattr(snap, "quest_key", None) or snap.mission_code
            src = "learned" if (self.quest_spawn_cells.get(book_key) or {}) else "sweep"
        d = dist_yards(snap.x, snap.y, mx, my)
        if d <= 18.0:
            # Standing in the spawn field: stop steering, hand control back to target picking so
            # the quest mobs actually get killed instead of being marched past. The spot is cooled
            # down, so when this corner really has nothing left to kill the next anchor is a
            # DIFFERENT corner instead of the same empty patch on repeat.
            if src not in ("guide", "minimap_dots"):
                self.quest_spawn_cooling[self._quest_cell(mx, my)] = now + 75.0
            self.mission_anchor_retry_at = now + (6.0 if src in ("guide", "minimap_dots") else 25.0)
            self.mission_anchor_code = None
            self._why("mission", True, act="已在任务刷怪区", d=round(d, 1), code=snap.mission_code, r=m_rad)
            return None
        obj = project_visual_objective(
            cur_x=snap.x,
            cur_y=snap.y,
            cur_heading_deg=self.est_heading,
            dist_yd=d,
            target_x=mx,
            target_y=my,
            kind="mob_camp",  # NOT quest_area: a quest field must never mute combat on the way in
            description=(
                f"小地图任务怪聚集区({mm_dot_cnt}点)"
                if src == "minimap_dots"
                else (
                    "玩家标记点"
                    if src == "guide"
                    else ("任务刷怪区（已学到刷新点）" if src == "learned" else "任务刷怪区（扫描搜索）")
                )
            ),
            source=src,
            now=now,
            arrive_radius_yd=18.0,
            ttl_s=240.0,
            priority=QUEST_OBJ_PRIORITY,
        )
        if obj is None:
            return None
        self.mission_anchor_at = now
        self.mission_anchor_code = snap.mission_code if src != "guide" else None
        self._why("mission", True, act="按任务目标出发", code=snap.mission_code, src=src,
                  d=round(d, 1), r=m_rad)
        return obj

    def _start_tab_scan(self, now: float, reason: str, *, strict: bool = False) -> None:
        self.tab_scan_active = True
        self.tab_scan_started_at = now
        self.tab_scan_last_tab_at = -100.0
        self.tab_scan_tries = 0
        self.tab_scan_seen = []
        self.tab_scan_reason = reason
        self.tab_scan_strict = strict
        self.retarget_pending = False

    def _end_tab_scan(self) -> None:
        self.tab_scan_active = False
        self.tab_scan_seen = []
        self.tab_scan_tries = 0

    def _commit_candidate(self, cand: dict, cmds: list[Command], now: float, *, why: str) -> BotStep:
        self._end_tab_scan()
        self.committed_until = now + 14.0
        self.engage_started_at = 0.0
        self.acquire_cooldown_until = 0.0
        self.last_pick = dict(cand)
        self.last_pick["why"] = why
        self.pick_stats["picked"] += 1
        self.pick_stats["quest_pick"] += 1 if cand["quest"] else 0
        if cand["quest"]:
            self.saw_quest_mob_at = now
        self._why(
            "pick", True, why=why, quest=cand["quest"], lvl=cand["lvl"], dlvl=cand["dlvl"],
            follow=cand["follow"], melee=cand["melee"], thp=cand["thp"],
            score=round(cand["score"], 1),
        )
        if cand["melee"]:
            self._stop_walk(cmds)
        else:
            self._ensure_walk(cmds, now)
        self.next_action_at = now + 0.10
        kind = "任务怪" if cand["quest"] else "普通怪"
        return BotStep(
            "ENGAGE",
            f"选定{kind}({cand['lvl']}级/血{cand['thp']}%/{why})，跑近开打",
            cmds,
            tick_hint=0.08,
        )

    def _tab_scan_tick(self, snap: LampSnapshot, now: float, w: int, h: int) -> BotStep:
        """Sweep up to 3 TAB candidates, then commit to the best one (or walk away)."""
        cmds: list[Command] = []
        settled = (now - self.tab_scan_last_tab_at) >= 0.22
        if self.tab_scan_tries > 0 and not settled:
            return BotStep("SCAN", "等待客户端更新当前目标", tick_hint=0.05)
        cand = None
        if settled and self.tab_scan_tries > 0:
            cand = self._cand_from_snap(snap, now, self.tick_plates)
            if cand is not None:
                dup = any(
                    c["lvl"] == cand["lvl"] and abs(c["thp"] - cand["thp"]) <= 2 for c in self.tab_scan_seen
                )
                if not dup:
                    self.tab_scan_seen.append(cand)
                ok, why_not = self._allow_candidate(cand, snap, now)
                # A quest mob that is reachable ends the sweep immediately: nothing beats it.
                if cand["ok"] and cand["quest"] and ok:
                    return self._commit_candidate(cand, cmds, now, why="TAB首个任务怪")
                # A <=10 yd close allowed mob ends the sweep immediately when not in strict quest march
                # and no quest mob is expected on another Tab (prevents tabbing away to a 25 yd mob!).
                if (
                    cand["ok"]
                    and ok
                    and not self.tab_scan_strict
                    and cand.get("tier") is not None
                    and cand["tier"] >= 2
                    and (self.quest_phase not in ("kill", "objective") or self.saw_quest_mob_at <= 0.0)
                ):
                    return self._commit_candidate(cand, cmds, now, why="TAB近距目标(<=10码)")

        if self.tab_scan_tries >= 3 or (now - self.tab_scan_started_at) >= 1.8:
            # TAB changes the actual selection. A historical score cannot reselect a mob.
            if self.quest_phase:
                best = cand
            else:
                best = min(self.tab_scan_seen, key=lambda c: c["score"]) if self.tab_scan_seen else None
            strict = self.tab_scan_strict
            self._end_tab_scan()
            if strict and best is not None and not best["quest"]:
                # Strict sweep (quest area march): look, identify, and walk on. Killing trash here
                # would drag us off the destination, which is the H53 contract.
                self.acquire_cooldown_until = now + 2.0
                self.pick_stats["quest_only_skip"] += len(self.tab_scan_seen) or 1
                self._why("pick", False, veto="赶路中只认任务怪", n=len(self.tab_scan_seen),
                          lvl=best["lvl"])
                return self._walk_on_after_reject(cmds, snap, now, "赶路中只认任务怪")
            if best is not None:
                ok, why_not = self._allow_candidate(best, snap, now)
                if best["ok"] and ok:
                    return self._commit_candidate(
                        best, cmds, now, why="当前目标已确认" if self.quest_phase else "3选1"
                    )
                if best["ok"] and not ok:
                    self.acquire_cooldown_until = now + 1.2
                    self._why("pick", False, veto=why_not, lvl=best["lvl"], quest=best["quest"])
                    return self._walk_on_after_reject(cmds, snap, now, why_not)
            self.acquire_cooldown_until = now + 1.6
            far = sum(1 for c in self.tab_scan_seen if not c["follow"])
            high = sum(1 for c in self.tab_scan_seen if c["dlvl"] > 2 and not c["quest"])
            self.pick_stats["rejected_far"] += far
            self.pick_stats["rejected_lvl"] += high
            self.pick_stats["rejected_miss"] += 1 if not self.tab_scan_seen else 0
            self._why("pick", False, veto="扫到的都太远/太高级", far=far, high=high,
                      n=len(self.tab_scan_seen))
            return self._walk_on_after_reject(cmds, snap, now, "扫到的都太远/太高级")

        self.tab_scan_tries += 1
        self.tab_scan_last_tab_at = now
        self.last_acquire_at = now
        self.pick_stats["tabs"] += 1
        cmds.append(self._select_enemy(snap))
        self.next_action_at = now + 0.24
        self._why("pick", True, act="tab", n=self.tab_scan_tries, why=self.tab_scan_reason[:18])
        return BotStep(
            "SCAN",
            f"TAB 挑选第{self.tab_scan_tries}个目标（优先后任务怪/近怪，{self.tab_scan_reason}）",
            cmds,
            tick_hint=0.08,
        )

    def _walk_on_after_reject(
        self, cmds: list[Command], snap: LampSnapshot, now: float, why: str
    ) -> BotStep:
        self._stop_walk(cmds)
        cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
        self.next_action_at = now + 0.22
        return BotStep("SCAN", f"放弃这批目标（{why}），继续赶路", cmds, tick_hint=0.08)

    def _handle_vision_first(
        self, snap: LampSnapshot, frame: np.ndarray, now: float, w: int, h: int
    ) -> BotStep:
        """Zero-grid Dual-Eye Visual Navigation: VLM Persistent Objectives + OpenCV 3ms Reflexes.

        Works with ZERO pre-recorded NavGraph waypoints (and even without GPS coordinates):
        - System 2 (VLM Vision Brain, ~1.1s async): looks at the live 3D frame and anchors
          high-priority persistent VisualObjectives (quest NPC/area, mob camp, road, exit).
        - System 1 (OpenCV Reflex Eye, <3ms @ 15Hz): smoothly steers via pure keyboard along
          the open 3D corridor closest to the objective heading, hops ledges, contour-climbs
          3D slopes/pits, engages mobs via keyboard, and exits indoor rooms via 2D minimap SLAM.
        - After ANY obstacle detour, slope climb, combat, loot, or rest, automatically resumes
          heading straight toward the persistent visual objective until arrival!
        """
        cmds: list[Command] = []
        dt_step = max(0.0, min(0.5, now - self.vision_last_tick_at)) if self.vision_last_tick_at > 0.0 else 0.0
        self.vision_last_tick_at = now
        cur_hdg = self._heading(frame, now)

        # 0. OBJECTIVE-DRIVEN DESTINATION: the addon already knows which objectives are open, and
        #    the bot knows where kills have actually happened. When vision has no objective, that
        #    supplies the heading instead of "wandered down whichever corridor happened to be open".
        #    Nothing here is looked up in a per-quest table: the field is learned, and a quest with
        #    no history yet gets a coverage sweep.
        self._track_quest_progress(snap, now)
        if self.visual_objective is None or self.visual_objective.kind in ("road_explore", "mob_camp"):
            anchor_obj = self._mission_anchor_fallback(snap, now, frame=frame)
            if anchor_obj is not None:
                self.set_visual_objective(anchor_obj, snap=snap)

        # 1. Indoor 2D Minimap SLAM: walk smoothly out of any crypt/building/inn first!
        if snap.has_coords:
            far_x = self.visual_objective.target_x if (self.visual_objective and self.visual_objective.target_x > 0.0) else (snap.x + 1.0)
            far_y = self.visual_objective.target_y if (self.visual_objective and self.visual_objective.target_y > 0.0) else (snap.y - 1.0)
            indoor_step = self._handle_indoor_door_exit(
                frame=frame,
                snap=snap,
                wp=NavNode(id=-1, x=far_x, y=far_y, kind="road"),
                cur_heading=cur_hdg,
                now=now,
                label="纯视觉领航",
                cmds=cmds,
            )
            if indoor_step is not None:
                if self.visual_objective is not None:
                    self.vision_goal_interrupted = True
                return indoor_step

        # 2. Close golden '!' / '?' quest NPC interaction (mode="quest")
        #    NEVER hijack an active 3D wall/slope detour or post-COACH escape!
        in_detour_top = self.vision_detour_heading is not None and now < self.vision_detour_until
        if self.mode == "quest" and not in_detour_top and now >= self.quest_detour_pause_until:
            markers = self._visible_quest_markers(frame, snap, now, w)
            if markers:
                if markers[0].bh >= 22:
                    if self.visual_objective is not None and self.visual_objective.kind == "quest_npc":
                        self.clear_visual_objective("看到真实'!'标记，改用标记")
                    return self._interact_with_marker(markers[0], snap, frame, now, w, h, len(markers))
                if self.visual_objective is None and cur_hdg is not None and markers[0].cy <= int(h * 0.56):
                    rel_deg = ((markers[0].cx - w * 0.5) / max(1.0, w * 0.5)) * 44.0
                    beacon = project_visual_objective(
                        cur_x=snap.x if snap.has_coords else 0.0,
                        cur_y=snap.y if snap.has_coords else 0.0,
                        cur_heading_deg=cur_hdg,
                        rel_deg=rel_deg,
                        dist_yd=32.0,
                        kind="quest_npc",
                        description=f"OpenCV识别远方{rel_deg:+.0f}°任务标记NPC",
                        source="opencv_beacon",
                        now=now,
                        arrive_radius_yd=9.0,
                        ttl_s=90.0,
                        priority=105,
                        aspect=self.grid.aspect,
                    )
                    if beacon is not None:
                        self.set_visual_objective(beacon, snap=snap)

        # 3. Check persistent visual objective arrival / expiry / automatic resume
        obj = self.visual_objective
        resumed_tag = ""
        if obj is not None:
            if obj.expires_at > 0.0 and now > obj.expires_at:
                self.clear_visual_objective("目标过期")
                obj = None
            else:
                in_detour = self.vision_detour_heading is not None and now < self.vision_detour_until
                if self.w_held and not in_detour:
                    obj.remaining_walk_s = max(0.0, obj.remaining_walk_s - dt_step)
                arrived = False
                if snap.has_coords and obj.target_x > 0.0 and obj.target_y > 0.0:
                    d_yd = dist_yards(snap.x, snap.y, obj.target_x, obj.target_y)
                    if d_yd < obj.best_dist_yd - 3.5:
                        obj.best_dist_yd = round(d_yd, 1)
                        obj.last_progress_at = now
                    arrived = d_yd <= obj.arrive_radius_yd
                    if arrived and obj.source in ("minimap_bang", "minimap_qmark"):
                        self._cool_mm_pin(obj.target_x, obj.target_y, now, ttl=90.0)
                else:
                    arrived = obj.remaining_walk_s <= 0.0
                if arrived:
                    self._stop_walk(cmds)
                    desc = obj.description
                    self._end_scene_trial()
                    self.clear_visual_objective("已抵达")
                    self.vision_detour_heading = None
                    self.vision_detour_until = 0.0
                    self._trigger_vision_scout(frame, snap, cur_hdg, now, force=True)
                    self.next_action_at = now + 0.15
                    return BotStep("VISION_GOAL", f"已抵达视觉持续目标：{desc}（已请求视觉模型看下一步）", cmds, tick_hint=0.08)
                if self.vision_goal_interrupted and not in_detour:
                    obj.interrupt_count += 1
                    self.vision_goal_resumes += 1
                    self.vision_goal_interrupted = False
                    # If repeated obstacle/detour bounces make ZERO net progress for >=10s,
                    # abandon this blocked/unreachable objective instead of bouncing forever!
                    if obj.interrupt_count >= 3 and (now - obj.last_progress_at) >= 10.0:
                        self._remember_dropped_spot(obj, snap, now)
                        self._penalize_dropped_scene(obj, now, "obstacle_unreachable")
                        self.vision_events.append(
                            {
                                "event": "goal_dropped",
                                "kind": obj.kind,
                                "source": obj.source,
                                "reroutes": obj.interrupt_count,
                                "reason": "obstacle_unreachable",
                                "description": obj.description[:40],
                                "repel_s": GOAL_DROP_REPEL_S,
                            }
                        )
                        self.clear_visual_objective("障碍不可达")
                        obj = None
                        self.last_vision_scout_at = -100.0
                        self.last_vlm_api_at = -100.0
                    else:
                        resumed_tag = f"[恢复第{obj.interrupt_count}次]"

        # Keep the contour leg ahead of opportunistic TAB or fresh scouting.
        terrain = self._terrain_step(snap, frame, now, ("vision", self.mode), cur_hdg)
        if terrain is not None:
            return terrain

        # 4. Zero-token local OpenCV scene-habit recall / dedup runs first; the actual async VLM
        #    API call is deferred until Step 9 (only when NOT about to execute a big avoid/escape turn!).
        self._trigger_vision_scout(frame, snap, cur_hdg, now, allow_vlm=False)
        obj = self.visual_objective  # refresh in case OpenCV visual memory just recalled a habit!

        # 5. TARGET PICKING (TAB sweep): a nameplate means "something red exists", not "go hit it".
        #    Every candidate is verified through the client (quest flag / level / <=28 yd / melee)
        #    before the body moves one inch toward it. The 2026-12-10 20:36 run opened 163 ENGAGE
        #    episodes in 1003 s for 27 kills, because each plate was chased the moment it appeared.
        in_detour_mid = self.vision_detour_heading is not None and now < self.vision_detour_until
        plates = self._plate_list(frame, now)
        contact = self._contact_plate(plates)
        high_prio = self._goal_mutes_combat(snap)
        if high_prio and contact is not None:
            # Already in our face: walking on just donates a body-pull. Handle it, then resume.
            self._why("goal_mutes", False, why="贴脸怪优先处理", err=round(contact["err"]),
                      near=round(contact["near"], 2))
            high_prio = False
        post_kill = now < self.post_kill_sweep_until
        if self.mode != "walk" and not high_prio and not contact and plates and not post_kill:
            # Standing in a pack is how you get a second and third mob you never chose. Two close
            # bars ahead and no fight in progress => stop and pick deliberately instead of walking in.
            mob_l, mob_r = self._plate_side_risk(plates)
            dense = sum(1 for p in plates if p["near"] >= 0.35 and abs(p["err"]) <= 40.0) >= 2
            if dense and self.w_held:
                self._why("camp", True, why="前方怪堆，先停下选目标", l=round(mob_l, 2), r=round(mob_r, 2),
                          n=len(plates))
                self.retarget_pending = True
                self.retarget_at = now

        if self.mode != "walk" and now >= self.acquire_cooldown_until:
            if self.tab_scan_active:
                return self._tab_scan_tick(snap, now, w, h)
            if self.retarget_pending:
                self.retarget_pending = False
                self._start_tab_scan(now, "换更好的目标")
            elif post_kill:
                # After a kill: spend one TAB on identifying what is actually in front of us.
                # Under a quest-area march this sweep is STRICT (quest-flagged mobs only), so the
                # look-around never turns into chasing trash away from the destination.
                cadence = 0.35
                if now - self.last_acquire_at >= cadence:
                    self._why("acquire", True, plates=len(plates), high=high_prio,
                              contact=bool(contact), post_kill=True,
                              detour=in_detour_mid,
                              since=round(min(now - self.last_acquire_at, 60.0), 1),
                              near=round(max((p["near"] for p in plates), default=0.0), 2))
                    self._start_tab_scan(now, "战后补刀", strict=high_prio)
                else:
                    self._why("acquire", False, veto="刷新间隔未到",
                              wait=round(cadence - (now - self.last_acquire_at), 1),
                              plates=len(plates))
            elif high_prio:
                # Near hand-in / quest NPC: delivering beats every mob on screen. Say so with
                # numbers so the log explains the missing fight instead of leaving a gap.
                obj_d = None
                if obj is not None and snap.has_coords and obj.target_x > 0.0:
                    obj_d = round(dist_yards(snap.x, snap.y, obj.target_x, obj.target_y), 1)
                self._why("acquire", False, veto="目标太近先交付", plates=len(plates), high=True,
                          dist=obj_d, kind=(obj.kind if obj is not None else "?"))
            elif contact is not None or plates:
                cadence = 0.35 if contact is not None else 1.2
                if now - self.last_acquire_at >= cadence:
                    self._why("acquire", True, plates=len(plates), high=high_prio,
                              contact=bool(contact), post_kill=False,
                              detour=in_detour_mid,
                              since=round(min(now - self.last_acquire_at, 60.0), 1),
                              near=round(max((p["near"] for p in plates), default=0.0), 2))
                    self._start_tab_scan(now, "贴脸怪" if contact is not None else "路上遇怪")
                else:
                    self._why("acquire", False, veto="刷新间隔未到",
                              wait=round(cadence - (now - self.last_acquire_at), 1),
                              plates=len(plates))
            elif not high_prio:
                # Standing right inside an active guide/CinderQuest spawn cluster with no plates in front:
                # sweep/turn locally for quest mobs before letting VLM wander away down a road!
                in_guide_field = (
                    snap.guide_x is not None
                    and snap.guide_y is not None
                    and snap.has_coords
                    and not snap.any_quest_complete
                    and self.quest_phase in ("kill", "objective")
                    and dist_yards(snap.x, snap.y, float(snap.guide_x), float(snap.guide_y)) <= 22.0
                )
                if in_guide_field and obj is None and not in_detour_mid and now - self.last_acquire_at >= 1.4:
                    if self.guide_sweep_turns % 2 == 0:
                        self.guide_sweep_turns += 1
                        self._start_tab_scan(now, "任务区寻怪")
                    else:
                        self.guide_sweep_turns += 1
                        self.last_acquire_at = now
                        self._stop_walk(cmds)
                        cmds.append(Command(op="key_tap", key="RIGHT", hold_ms=340))
                        self.next_action_at = now + 0.48
                        return BotStep("SCAN", "任务区内环视寻找任务怪", cmds, tick_hint=0.08)
                else:
                    self._why("acquire", False, veto="视野内无名条",
                              since=round(min(now - self.last_acquire_at, 60.0), 1))
            if self.tab_scan_active:
                return self._tab_scan_tick(snap, now, w, h)
            # Blind polling is for idle cruising only: while ANY goal is pending, a nameplate is
            # the sole reason to stop travelling (never burn ticks re-acquiring into empty air).
            if obj is None and not in_detour_mid and self.w_held and now - self.last_acquire_at >= 2.8:
                self.last_acquire_at = now
                cmds.append(self._select_enemy(snap))
                self.next_action_at = now + 0.20
                return BotStep("SCAN", "纯视觉巡游选附近可打目标", cmds, tick_hint=0.08)
        elif self.mode != "walk":
            veto = "目标太近先交付" if high_prio else "放弃冷却中"
            self._why("acquire", False, veto=veto, plates=len(plates),
                      cd=round(max(0.0, self.acquire_cooldown_until - now), 1))

        # 6. 3D Physical Stall / Steep-Slope / Pit Reflex (WALL_HOP -> SLOPE_CLIMB + urgent VLM look)
        motion_diff, self.last_motion_gray = compute_playfield_motion(self.last_motion_gray, frame)
        nav_elapsed = now - self.last_nav_check_at

        # 6a. WALL-PUSH GUARD — position only, on its own clock.
        #     Everything below keys off `last_nav_pos`, but that anchor is reset on every
        #     `_stop_walk` and every big heading correction. VISUAL_AVOID issues one of those every
        #     60 ms, so `nav_elapsed >= 0.75` never arrived and a body wedged against a closed door
        #     read as "moving" forever. This probe never gets cleared: it samples the GPS every
        #     0.55 s and remembers the last time we ACTUALLY covered >= 1.2 yd while holding W.
        wall_stuck = False
        wall_yd = 0.0
        if snap.has_coords:
            if self.move_probe_pos is None:
                self.move_probe_pos = (snap.x, snap.y)
                self.move_probe_at = now
                self.last_move_at = now
            elif now - self.move_probe_at >= 0.55 and now - self.move_probe_at <= 2.0:
                wall_yd = dist_yards(self.move_probe_pos[0], self.move_probe_pos[1], snap.x, snap.y)
                # Keep counting once the first push-stall window has fired: after we release W the
                # body stops moving by design, and that must not reset the verdict back to zero.
                pushing = self.w_held or now < self.w_block_until or self.push_stall_windows > 0
                slow_forward = (wall_yd >= 0.65 and self.w_held and cur_hdg is not None
                                and abs(angle_diff_deg(cur_hdg, bearing_yards_deg(
                                    *self.move_probe_pos, snap.x, snap.y))) <= 25)
                if wall_yd >= 1.2 or slow_forward:
                    self.last_move_at = now
                    self.push_stall_windows = 0
                elif pushing:
                    # Held W and covered < 1.2 yd in 0.55 s -> release the key RIGHT NOW. Waiting for
                    # the full 1.3 s verdict means a second and a half of grinding into the door.
                    self.push_stall_windows += 1
                    self._stop_walk(cmds)
                    # Stay off W for a full probe window: re-pressing 0.2 s later just resumed the
                    # grinding (60% duty cycle into the door). Either we move next window, or we
                    # declare a wall push and turn away.
                    self.w_block_until = max(self.w_block_until, now + 0.55)
                else:
                    self.push_stall_windows = 0
                self.move_probe_pos = (snap.x, snap.y)
                self.move_probe_at = now
            elif now - self.move_probe_at > 2.0:
                # Frame gap (paused process, replay jump): the sample span is meaningless, so do not
                # turn a burst of wall-pushes into a false "stuck" verdict.
                self.push_stall_windows = 0
                self.last_move_at = now
                self.move_probe_pos = (snap.x, snap.y)
                self.move_probe_at = now
            wall_stuck = self.push_stall_windows >= 2 or (
                self.w_held and self.last_move_at > 0.0 and now - self.last_move_at >= 1.3
            )

        # 6a-bis. MACRO ANTI-STUCK SUPERVISOR — the only reflex that judges FAILURE over time
        # rather than this frame. Runs before the acute wall/slope reflexes so that a body that
        # has been orbiting a rock pocket for 6+ s gets a decision, not another 45 deg skirt.
        stuck_step = self._stuck_guard(
            snap, cur_hdg, self.last_visual_scan, now, cmds, obj, motion=motion_diff, frame=frame
        )
        if stuck_step is not None:
            return stuck_step

        can_measure = (
            self.w_held and self.last_nav_pos is not None and snap.has_coords and nav_elapsed >= 0.75
        )
        moved_yd = max(wall_yd, 0.0)
        hard_stall = False
        slope_slip = False
        if can_measure:
            moved_yd = dist_yards(self.last_nav_pos[0], self.last_nav_pos[1], snap.x, snap.y)
            self.recent_speed_yps = round(moved_yd / max(0.2, nav_elapsed), 2)
            hard_stall = nav_elapsed >= 0.75 and moved_yd < 0.8 and motion_diff < 2.0
            slope_slip = nav_elapsed >= 1.35 and moved_yd < 3.0 and self.recent_speed_yps < 2.2
            if nav_elapsed >= 1.15:
                self.last_nav_pos = (snap.x, snap.y)
                self.last_nav_check_at = now
        elif (self.last_nav_pos is None or not self.w_held) and snap.has_coords:
            self.last_nav_pos = (snap.x, snap.y)
            self.last_nav_check_at = now
            if not self.w_held:
                self.recent_speed_yps = 0.0
        if wall_stuck or (can_measure and (hard_stall or slope_slip) and self.terrain.kind != "advancing"):
                self.wall_push_escapes += 1 if wall_stuck else 0
                if wall_stuck:
                    # Snapshot BEFORE clearing: `still_s` used to be computed after the reset and
                    # therefore printed 0.0 in every single log line (made the diagnosis blind).
                    still_s = round(self.push_stall_windows * 0.55, 1)
                    self.push_stall_windows = 0
                    self.w_block_until = 0.0
                    self._why("escape", True, kind="wall_push", still_s=still_s,
                              moved=moved_yd, motion=motion_diff, w=self.w_held,
                              n=self.wall_push_escapes)
                cur_cell = self.grid.to_cell(snap.x, snap.y)
                if cur_cell == self.last_hop_cell:
                    self.hop_cell_streak += 1
                else:
                    self.hop_cell_streak = 0
                live_scan = self._scan_corridor(frame, include_features=True)
                self.last_visual_scan = live_scan
                self.last_visual_scan_at = now
                if wall_stuck:
                    self._record_corridor_blocked(snap, cur_hdg, now, "wall_stuck", frame=frame, scan=live_scan)
                obs_ctx = self._obstacle_habit_context(live_scan, wall_stuck)
                if self.hop_trial is not None:
                    hz, hctx, hpos, _, hstart = self.hop_trial
                    self.hop_trial = None
                    if (snap.zone_hash == hz and 0 <= now - hstart <= 4.0
                            and dist_yards(*hpos, snap.x, snap.y) <= 2.5):
                        self._settle_habit("wall_hop", hz, hctx, hpos, "hop", False, "re_stalled")
                skip_hop = False
                if obs_ctx and snap.zone_hash:
                    avoid_hop, h_basis, h_fails, h_wins = self.experiences.habits.should_avoid(
                        snap.zone_hash, "wall_hop", obs_ctx, (snap.x, snap.y), action="hop"
                    )
                    if avoid_hop:
                        skip_hop = True
                        self.vision_events.append(dict(
                            event="habit_transfer", family="wall_hop", context=obs_ctx,
                            basis=h_basis, fail_sites=h_fails, win_sites=h_wins,
                            preferred="skip_hop", chosen="skip_hop",
                        ))
                if (
                    not skip_hop
                    and (cur_cell != self.last_hop_cell or now - self.last_hop_at >= 5.0)
                    and now - self.last_hop_at >= 2.0
                    and self.hop_cell_streak < 2
                    and not self._hop_is_pointless(cur_cell, now, cur_hdg)
                ):
                    self.last_hop_cell = cur_cell
                    self.last_hop_at = now
                    self._note_hop_attempt(cur_cell)
                    self.last_nav_pos = (snap.x, snap.y)
                    self.last_nav_check_at = now
                    if obs_ctx and snap.zone_hash and cur_hdg is not None:
                        self.hop_trial = (snap.zone_hash, obs_ctx, (snap.x, snap.y), cur_hdg, now)
                    if wall_stuck:
                        # A jump with W down just bounces the body off the same wall (the operator
                        # literally watched the bot run at the rock and hop). Hop IN PLACE with the
                        # key released, and give the big-turn escape below its turn after 2 tries.
                        self._stop_walk(cmds)
                    else:
                        self._ensure_walk(cmds, now)
                    cmds.append(Command(op="key_tap", key="SPACE", hold_ms=80))
                    self.next_action_at = now + 0.50
                    self._why("escape", True, kind="hop", moved=moved_yd, in_s=nav_elapsed,
                              motion=motion_diff, hop_n=self.hop_cell_streak,
                              why=("顶墙原地起跳试探" if wall_stuck else "疑似低矮台阶，先跳一次"))
                    return BotStep("WALL_HOP", f"纯视觉遇低矮地形({moved_yd:.1f}码)，键盘跳跃跨过", cmds, tick_hint=0.08)
                self._stop_walk(cmds)
                if self.slope_trial is not None:
                    sz, sctx, spos, sact, sstart = self.slope_trial
                    self.slope_trial = None
                    if (snap.zone_hash == sz and 0 <= now - sstart <= 8.5
                            and dist_yards(*spos, snap.x, snap.y) <= 6.0):
                        self._settle_habit("slope_escape", sz, sctx, spos, sact, False, "re_stalled")
                had_mem_replay = (
                    self.active_scene_mem_id is not None
                    or self.active_structural_id is not None
                )
                self._record_scene_mem_failure(now, reason="SLOPE_CLIMB", snap=snap)
                self.last_nav_pos = None
                self.last_nav_check_at = now
                dropped_goal_note = ""
                if obj is not None:
                    obj.reroutes += 1
                    no_recent_prog = (now - obj.last_progress_at) >= 8.0 or obj.source == "opencv_beacon"
                    if (obj.source == "opencv_beacon" and obj.reroutes >= 1) or (obj.reroutes >= 2 and no_recent_prog):
                        dropped_goal_note = f"，放弃不可达目标({obj.description[:14]})"
                        self._remember_dropped_spot(obj, snap, now)
                        self._penalize_dropped_scene(obj, now, "slope_unreachable")
                        self.vision_events.append(
                            {
                                "event": "goal_dropped",
                                "kind": obj.kind,
                                "source": obj.source,
                                "reroutes": obj.reroutes,
                                "reason": "slope_unreachable",
                                "description": obj.description[:40],
                                "repel_s": GOAL_DROP_REPEL_S,
                            }
                        )
                        self.clear_visual_objective("障碍不可达")
                        obj = None
                    else:
                        self.vision_goal_interrupted = True
                if (
                    self.slope_slip_pos is not None
                    and dist_yards(self.slope_slip_pos[0], self.slope_slip_pos[1], snap.x, snap.y) <= 6.0
                ):
                    # Escalate only while still trapped at the SAME spot. The old 14 yd radius kept
                    # counting a lateral escape as "still stuck", so 55 -> 110 -> 160 fired even
                    # after the bot had already walked around the obstacle.
                    self.slope_slip_streak += 1
                    if self.slope_slip_streak >= 4:
                        self.slope_climb_side = -self.slope_climb_side
                else:
                    self.slope_slip_streak = 1
                self.slope_slip_pos = (snap.x, snap.y)
                # Escalating 3D mountain/cliff escape: 55 deg -> 110 deg -> 160 deg U-turn back downhill!
                slope_action: str | None = None
                if self.slope_slip_streak == 1:
                    # Pick the FIRST escape side from the live corridor scan instead of a hardcoded
                    # "always turn right": at a fence whose gap is on the left, turning right walks
                    # straight into the wall end and escalates to a 160 deg U-turn (net progress 0).
                    esc_scan = self.last_visual_scan
                    if esc_scan is not None:
                        gap_left = esc_scan.left_risk
                        gap_right = esc_scan.right_risk
                        if abs(gap_left - gap_right) >= 0.08:
                            self.slope_climb_side = -1 if gap_left < gap_right else 1
                    # A full stop against geometry means the 55-deg skirt is usually too shallow to
                    # clear a door frame: go 90 deg (walk parallel to the obstruction) instead.
                    esc_deg, det_dur = (90.0, 2.6) if wall_stuck else (55.0, 3.0)
                    slope_action = "shallow"
                    if obs_ctx and snap.zone_hash:
                        prefer_wide, s_basis, s_sup, s_ag = self.experiences.habits.prefer_alternative(
                            snap.zone_hash, "slope_escape", obs_ctx, (snap.x, snap.y),
                            baseline="shallow", candidate="wide",
                        )
                        if prefer_wide:
                            esc_deg, det_dur = 110.0, 4.2
                            slope_action = "wide"
                        if prefer_wide or s_basis == "local_counterexample":
                            self.vision_events.append(dict(
                                event="habit_transfer", family="slope_escape", context=obs_ctx,
                                basis=s_basis, support=s_sup, against=s_ag,
                                preferred="wide" if prefer_wide else "shallow", chosen=slope_action,
                            ))
                elif self.slope_slip_streak == 2:
                    esc_deg, det_dur = 110.0, 4.2
                    slope_action = "wide"
                else:
                    esc_deg, det_dur = 160.0, 5.5
                if slope_action and obs_ctx and snap.zone_hash:
                    self.slope_trial = (snap.zone_hash, obs_ctx, (snap.x, snap.y), slope_action, now)
                base_h = cur_hdg if cur_hdg is not None else (self.last_nav_heading or 0.0)
                turn_deg = esc_deg * self.slope_climb_side
                self.vision_detour_heading = (base_h + turn_deg) % 360.0
                self.vision_detour_until = now + det_dur
                self.vision_detour_reason = f"3D陡坡脱困({esc_deg:.0f}°)"
                # Lock the escape so the per-frame avoid branch cannot re-anchor the detour back to
                # goal+-45 deg one tick later (that is how a 160 deg U-turn became a 45 deg grind).
                self.escape_until = max(self.escape_until, now + det_dur * 0.7)
                self.escape_deg = turn_deg
                self.last_acquire_at = now + det_dur  # don't blind-SCAN immediately while escaping a steep cliff!
                if had_mem_replay:
                    self._trigger_vision_scout(
                        frame, snap, cur_hdg, now, obstacle_note="前方遇3D陡坡/坑洼或障碍物打滑", force=True
                    )
                else:
                    # Wait until AFTER we turn away from the mountain wall, then immediately look!
                    self.last_vision_scout_at = -100.0
                    self.last_vlm_api_at = -100.0
                tkey = "RIGHT" if self.slope_climb_side > 0 else "LEFT"
                dir_zh = "右" if self.slope_climb_side > 0 else "左"
                self._why("escape", True, kind=("wall_push" if wall_stuck else "slope"),
                          moved=moved_yd, in_s=nav_elapsed, wall=wall_stuck,
                          stand_s=(round(self.push_stall_windows * 0.55, 1) if wall_stuck else None),
                          motion=motion_diff, streak=self.slope_slip_streak, deg=esc_deg,
                          side=dir_zh, hold_s=det_dur)
                hold = int(min(920, max(160, esc_deg / self.turn_rate_dps * 880.0)))
                # urgent: a body wedged against a wall must be allowed to turn even if the previous
                # tap has not finished settling. Blocking it is how we ended up pressing W into a
                # closed door for an entire run.
                self._turn(cmds, tkey, hold, before_heading=cur_hdg, now=now, urgent=True)
                cmds.append(Command(op="key_tap", key="SPACE", hold_ms=80))
                if wall_stuck:
                    # Wedged against geometry: release W for the whole settle window. Holding it
                    # through the turn is the "walking into the closed door" the operator saw; the
                    # key must be up before the body rotates away, not during.
                    self._stop_walk(cmds)
                    self.w_block_until = max(self.w_block_until, now + hold / 1000.0 + 0.35)
                else:
                    # Steep ground still needs drive: a 420 ms W tap covers ~2.9 yd, which is just
                    # under the 3.0 yd slope_slip threshold -> the very next tick escalated
                    # 55->110->160 and the bot U-turned away from a fence it had almost cleared.
                    self._ensure_walk(cmds, now)
                self.next_action_at = now + hold / 1000.0 + 0.50
                return BotStep(
                    "SLOPE_CLIMB",
                    f"纯视觉3D陡坡/山壁打滑(第{self.slope_slip_streak}次,{moved_yd:.1f}码){dropped_goal_note}，向{dir_zh}大转{esc_deg:.0f}°+跳脱困",
                    cmds,
                    tick_hint=0.08,
                )

        # 7. Determine active desired compass heading (temporary detour -> persistent visual objective -> forward)
        #    `goal_hdg` is the TRUE bearing to the objective, independent of any active detour. The
        #    detour must be anchored to it (see step 8): anchoring to the current heading instead
        #    makes every re-triggered avoid add another +-45 deg, i.e. an unbounded random walk.
        goal_hdg: float | None = None
        if obj is not None:
            if snap.has_coords and obj.target_x > 0.0 and obj.target_y > 0.0:
                goal_hdg = bearing_yards_deg(snap.x, snap.y, obj.target_x, obj.target_y)
            else:
                goal_hdg = obj.compass_bearing_deg
        in_detour = self.vision_detour_heading is not None and now < self.vision_detour_until
        if (
            in_detour
            and cur_hdg is not None
            and goal_hdg is not None
            and self.last_visual_scan is not None
            and self.last_visual_scan.valid
        ):
            elapsed_det = max(0.0, now - self.vision_detour_started_at)
            total_det = max(0.8, self.vision_detour_until - self.vision_detour_started_at)
            g_err = angle_diff_deg(cur_hdg, goal_hdg)
            goal_side_risk = self.last_visual_scan.left_risk if g_err < 0.0 else self.last_visual_scan.right_risk
            # Dynamic obstacle clearance check: finish detour early once both center AND goal-facing
            # side are wide open; extend a large/huge building detour if the wall is still beside us!
            if (
                elapsed_det >= max(0.8, total_det * 0.45)
                and not self.last_visual_scan.center_blocked
                and self.last_visual_scan.center_risk < 0.42
                and goal_side_risk < 0.45
                and abs(g_err) <= 95.0
            ):
                self.vision_detour_until = 0.0
                in_detour = False
            elif (
                (self.vision_detour_until - now) <= 0.35
                and elapsed_det < 7.5
                and not self.last_visual_scan.center_blocked
                and goal_side_risk >= 0.72
                and self.vision_detour_size in ("large", "huge")
            ):
                self.vision_detour_until = now + 1.2
                self.vision_detour_steps += 3
        desired_hdg: float | None = None
        state_name = "VISION_EXPLORE"
        goal_desc = "等待视觉模型选定目标，沿开阔路探索"
        if in_detour:
            desired_hdg = self.vision_detour_heading
            state_name = "VISION_DETOUR"
            rem_steps = max(1, int(round(max(0.0, self.vision_detour_until - now) / 0.36)))
            goal_desc = f"临时绕障({self.vision_detour_reason[:12]}·余约{rem_steps}步)，完成后恢复主目标"
        elif obj is not None:
            state_name = "VISION_GOAL"
            if snap.has_coords and obj.target_x > 0.0 and obj.target_y > 0.0:
                desired_hdg = goal_hdg
                rem_yd = dist_yards(snap.x, snap.y, obj.target_x, obj.target_y)
                goal_desc = f"{resumed_tag}{obj.description[:20]} (距{rem_yd:.0f}码)"
                # Far goal + the straight line is a wall we have already met: walk the road leg
                # instead of the wall. Only then -- an open field must still be walked straight.
                if (
                    rem_yd >= 25.0
                    and goal_hdg is not None
                    and self.passmap.blockedness(goal_hdg, now) >= 0.5
                ):
                    leg = self._vision_route_bearing(snap, obj, now)
                    if leg is not None and abs(angle_diff_deg(leg, goal_hdg)) >= 20.0:
                        desired_hdg = leg
                        goal_desc = f"{resumed_tag}{obj.description[:18]} (距{rem_yd:.0f}码/沿路"
                        goal_desc += f"偏{angle_diff_deg(cur_hdg or leg, leg):.0f}°)"
                        self._why("route", True, goal=round(goal_hdg, 0), leg=round(leg, 0),
                                  why="直线朝向已在墙里，改走已记录道路")
            else:
                desired_hdg = goal_hdg
                goal_desc = f"{resumed_tag}{obj.description[:20]} (余{obj.remaining_walk_s:.0f}s)"

        err = (
            angle_diff_deg(cur_hdg, desired_hdg)
            if (cur_hdg is not None and desired_hdg is not None)
            else 0.0
        )

        # 7.9 Pure-vision modal UI safety gate (zero OCR, <2.5ms): never steer into walls when
        #     ESC menu, system options, world map, death popup, or quest dialog covers the playfield.
        sctx = detect_screen_context(frame)
        if sctx.ui_modal == "game_menu":
            self._stop_walk(cmds)
            if sctx.click_xy is not None:
                cmds.append(Command(op="mouse_click", x=sctx.click_xy[0], y=sctx.click_xy[1], button="left"))
            else:
                cmds.append(Command(op="key_tap", key="esc"))
            self.next_action_at = now + 0.35
            return BotStep("UI_DISMISS", sctx.action_hint, cmds, tick_hint=0.35)
        if sctx.ui_modal == "system_options":
            self._stop_walk(cmds)
            cmds.append(Command(op="key_tap", key="esc"))
            self.next_action_at = now + 0.35
            return BotStep("UI_DISMISS", sctx.action_hint, cmds, tick_hint=0.35)
        if sctx.ui_modal == "world_map":
            self._stop_walk(cmds)
            cmds.append(Command(op="key_tap", key="m"))
            self.next_action_at = now + 0.35
            return BotStep("UI_DISMISS", sctx.action_hint, cmds, tick_hint=0.35)
        if sctx.ui_modal == "death_popup":
            self._stop_walk(cmds)
            if sctx.click_xy is not None:
                cmds.append(Command(op="mouse_click", x=sctx.click_xy[0], y=sctx.click_xy[1], button="left"))
            self.next_action_at = now + 0.50
            return BotStep("RELEASE_SPIRIT", sctx.action_hint, cmds, tick_hint=0.50)
        if sctx.ui_modal in ("quest_dialog", "quest_log"):
            self._stop_walk(cmds)
            self.next_action_at = now + 0.25
            return BotStep("WAIT_DIALOG", sctx.action_hint, cmds, tick_hint=0.25)

        # 8. Real-time OpenCV 3ms 3D Corridor Scanner (VFH) — smooth eye-hand obstacle avoidance!
        #    When no active goal/detour is locked, check visible actionable quest markers (gold '!' / '?')
        #    and the minimap inner-rim objective arrow so escapes turn toward real quest/objective direction.
        scan_goal_err = err
        quest_marker_steer: float | None = None
        if not snap.combat and frame is not None and isinstance(frame, np.ndarray) and frame.ndim == 3:
            fh_q, fw_q = frame.shape[:2]
            live_qms = [m for m in detect_quest_markers(frame) if m.actionable]
            if live_qms:
                top_qm = live_qms[0]
                qm_rel = max(-52.0, min(52.0, (top_qm.cx - fw_q * 0.5) / max(1.0, fw_q * 0.5) * 46.0))
                # Standing right in front of a close-up gold '?'/'!' NPC: interact instead of skirting away
                if top_qm.bh >= int(fh_q * 0.065) and abs(qm_rel) <= 14.0:
                    self._stop_walk(cmds)
                    cmds.append(Command(op="mouse_click", x=top_qm.click_x, y=top_qm.click_y, button="right"))
                    self.next_action_at = now + 0.35
                    return BotStep("INTERACT_NPC", "已贴近可接/可交任务 NPC，停步并右键交互", cmds, tick_hint=0.30)
                if goal_hdg is None or abs(qm_rel) >= 18.0:
                    quest_marker_steer = qm_rel
                    scan_goal_err = qm_rel
        if quest_marker_steer is None and goal_hdg is None and cur_hdg is not None:
            rim_obj_hdg = read_minimap_objective_bearing(frame)
            if rim_obj_hdg is not None:
                scan_goal_err = angle_diff_deg(cur_hdg, rim_obj_hdg)
        prefer_side = self.visual_steer_side if now <= self.visual_steer_until else 0
        if quest_marker_steer is not None and abs(quest_marker_steer) >= 18.0:
            prefer_side = 1 if quest_marker_steer > 0.0 else -1
        scan = self._scan_corridor(
            frame, desired_rel_deg=scan_goal_err, prefer_side=prefer_side, include_features=True
        )
        self.last_visual_scan = scan
        self.last_visual_scan_at = now
        if scan.valid and cur_hdg is not None:
            # Every frame the scanner sees is folded into the world-anchored map, whether or not
            # this frame ends up steering anything. That is what lets a 44 deg keyhole accumulate
            # into a picture of the yard instead of being thrown away 60 ms later.
            self.passmap.observe(cur_hdg, SECTOR_ANGLES_DEG, scan.sector_risks, now)
        if (
            scan.valid
            and scan.center_blocked
            and not self._moving_on_slope(scan)
            and now >= self.visual_avoid_cooldown_until
            and now >= self.escape_until
        ):
            self.visual_block_streak += 1
            flow_hit_now = bool(
                self.last_flow_scan is not None
                and self.last_flow_scan.valid
                and 0.0 <= now - self.last_flow_at <= 0.35
                and (self.last_flow_scan.wall_contact or self.last_flow_scan.contact_streak >= 2)
            )
            # Immediate 1-tick reaction for full-width barriers, very high risk walls, or confirmed
            # live optical-flow wall contact; 2 ticks (~0.4 s) while cruising (was 4 ticks = ~1 s!).
            immediate_dead = (
                (scan.dead_end and scan.center_risk >= 0.72)
                or scan.center_risk >= 0.88
                or (flow_hit_now and scan.center_risk >= 0.50)
            )
            req_streak = (
                4
                if (
                    self.w_held
                    and self.recent_speed_yps >= 5.0
                    and self.terrain.kind != "slip"
                    and not flow_hit_now
                    and not scan.dead_end
                    and scan.center_risk < 0.88
                )
                else 3
                if (
                    self.w_held
                    and self.recent_speed_yps >= 3.8
                    and scan.slope_continuity >= 0.55
                    and not scan.dead_end
                    and scan.center_risk < 0.78
                )
                else 1
                if ((not self.w_held or self.recent_speed_yps < 1.2) and scan.center_risk >= 0.72)
                else 2
            )
            if self.visual_block_streak >= req_streak or immediate_dead:
                # Size-aware avoidance: scale turn angle & forward clearance steps directly to the
                # measured obstacle span ("small" post -> ~25-40 deg / 3 steps, "medium" wagon/tent
                # -> ~45-68 deg / 6 steps, "large" building wall -> ~68-96 deg / 10-13 steps,
                # "huge" dead-end -> backstep + 110-132 deg escape).
                obs_size = scan.obstacle_size_class
                steer_cap = (
                    128.0 if (scan.dead_end or obs_size == "huge")
                    else (96.0 if obs_size == "large" else (68.0 if obs_size == "medium" else 48.0))
                )
                if (
                    not scan.dead_end
                    and obs_size not in ("large", "huge")
                    and now <= self.visual_steer_until
                    and abs(self.visual_steer_offset_deg) >= 8.0
                ):
                    steer_deg = self.visual_steer_offset_deg
                else:
                    rec_deg = scan.recommended_turn_deg
                    steer_deg = rec_deg if abs(rec_deg) >= 12.0 else scan.best_steer_deg
                    if abs(steer_deg) < 8.0:
                        steer_deg = float(prefer_side or self.unstick_side or 1) * 38.0
                    elif not scan.dead_end and scan.center_risk >= 0.78 and abs(steer_deg) < 26.0:
                        steer_deg = math.copysign(26.0, steer_deg)
                    steer_deg = max(-steer_cap, min(steer_cap, steer_deg))
                    if now < self.turn_commit_until and self.turn_commit_side and steer_deg * self.turn_commit_side < 0.0:
                        committed_blocked = (
                            self.turn_commit_side > 0 and scan.right_risk > scan.left_risk + 0.10
                        ) or (
                            self.turn_commit_side < 0 and scan.left_risk > scan.right_risk + 0.10
                        )
                        if committed_blocked:
                            self.turn_commit_side = 0
                        else:
                            steer_deg = -steer_deg
                    self.visual_steer_offset_deg = steer_deg
                side = 1 if steer_deg > 0.0 else -1
                mob_l, mob_r = self._plate_side_risk(plates)
                l_eff = scan.left_risk + 0.55 * mob_l
                r_eff = scan.right_risk + 0.55 * mob_r
                if max(mob_l, mob_r) >= 0.30:
                    self._why("mob_risk", True, l=round(mob_l, 2), r=round(mob_r, 2),
                              n=len(plates), why="怪多的一侧当成额外屏障")
                if scan.valid and abs(r_eff - l_eff) >= 0.12 and not (scan.dead_end and min(l_eff, r_eff) >= 0.75) and quest_marker_steer is None:
                    open_side = -1 if l_eff < r_eff else 1
                    if side != open_side:
                        side = open_side
                        steer_deg = abs(steer_deg) * open_side
                        self.visual_steer_offset_deg = steer_deg
                        self.visual_steer_side = side
                        self.turn_commit_side = 0
                        self._why("avoid_side", True, why="改走更开阔且怪更少一侧", left=round(l_eff, 2),
                                  right=round(r_eff, 2), side=("右" if side > 0 else "左"))
                detour_s = (
                    float(scan.recommended_walk_s)
                    if scan.recommended_walk_s > 0.0
                    else (2.8 if scan.dead_end else 2.0)
                )
                detour_steps = (
                    int(scan.recommended_walk_steps)
                    if scan.recommended_walk_steps > 0
                    else max(3, int(round(detour_s / 0.36)))
                )
                self.visual_steer_side = side
                self.visual_steer_until = max(self.visual_steer_until, now + max(1.8, detour_s))
                self.visual_block_streak = 0
                self.visual_avoid_cooldown_until = now + 0.32
                self.visual_avoids += 1
                if obj is not None:
                    self.vision_goal_interrupted = True
                turn_err = steer_deg
                if cur_hdg is not None:
                    anchor = goal_hdg if goal_hdg is not None else cur_hdg
                    target_hdg = (anchor + steer_deg) % 360.0
                    if scan.dead_end:
                        self.passmap.mark(cur_hdg, now, blocked=True, weight=0.6)
                    cand_err = angle_diff_deg(cur_hdg, target_hdg)
                    # CRITICAL: Never let `goal_hdg + steer_deg` flip our turn INTO the blocked wall
                    # side (e.g. left=0.86 wall, right=0.36 open, yet turning LEFT -102 deg!) or shrink
                    # a medium/large obstacle escape down to a useless 13 deg nudge!
                    wrong_side = (cand_err * side < 0.0) and abs(r_eff - l_eff) >= 0.10
                    too_shallow = abs(cand_err) < (
                        22.0 if scan.dead_end else (abs(steer_deg) * 0.55 if obs_size in ("medium", "large", "huge") else 12.0)
                    )
                    if wrong_side or too_shallow:
                        cand = self.passmap.best_heading(
                            now, goal_bearing=goal_hdg, heading=cur_hdg, max_turn=110.0
                        )
                        cand_pass_err = angle_diff_deg(cur_hdg, cand)
                        if (
                            not wrong_side
                            and abs(cand_pass_err) >= 25.0
                            and cand_pass_err * side >= 0.0
                            and self.passmap.openness(cand, now) >= 0.35
                        ):
                            target_hdg = cand
                        else:
                            target_hdg = (cur_hdg + steer_deg) % 360.0
                    self.vision_detour_heading = target_hdg
                    turn_err = angle_diff_deg(cur_hdg, target_hdg)
                    self.vision_detour_started_at = now
                    self.vision_detour_until = max(now + detour_s, self.visual_steer_until)
                    self.vision_detour_size = obs_size
                    self.vision_detour_steps = detour_steps
                    self.vision_detour_reason = f"绕{obs_size}障"
                turn_mag = abs(turn_err)
                turn_side = 1 if turn_err > 0.0 else (-1 if turn_err < 0.0 else side)
                did_backstep = False
                if scan.dead_end:
                    self._stop_walk(cmds)
                    if scan.center_risk >= 0.84:
                        cmds.append(Command(op="key_tap", key="s", hold_ms=340))
                        did_backstep = True
                    had_mem_replay = (
                        self.active_scene_mem_id is not None
                        or self.active_structural_id is not None
                    )
                    self._record_scene_mem_failure(now, reason="VISUAL_AVOID_DEAD_END", snap=snap)
                    if had_mem_replay:
                        self._trigger_vision_scout(
                            frame, snap, cur_hdg, now, obstacle_note="正前方视觉满屏障阻挡，请看左右开阔路", force=True
                        )
                    else:
                        self.last_vision_scout_at = -100.0
                        self.last_vlm_api_at = -100.0
                    hold = int(min(640, max(220, turn_mag / self.turn_rate_dps * 880.0)))
                elif scan.need_backstep:
                    self._stop_walk(cmds)
                    cmds.append(Command(op="key_tap", key="s", hold_ms=420))
                    did_backstep = True
                    hold = int(min(360, max(120, turn_mag / self.turn_rate_dps * 820.0)))
                else:
                    if turn_mag >= 34.0 or obs_size in ("large", "huge"):
                        self._stop_walk(cmds)
                        hold = int(min(520, max(130, turn_mag / self.turn_rate_dps * 840.0)))
                    else:
                        self._ensure_walk(cmds, now)
                        hold = int(min(220, max(75, turn_mag / self.turn_rate_dps * 720.0)))
                tkey = "RIGHT" if turn_side > 0 else "LEFT"
                dir_zh = "右" if turn_side > 0 else "左"
                cue_zh = CUE_LABELS_ZH.get(scan.blocked_cue, scan.blocked_cue)
                size_zh = {"small": "小障", "medium": "中障", "large": "大障", "huge": "全屏堵死"}.get(obs_size, "")
                size_tag = f"·{size_zh}宽{int(round(scan.obstacle_width_frac * 100))}%" if size_zh else ""
                self._why(
                    "avoid", True,
                    center=scan.center_risk, left=scan.left_risk, right=scan.right_risk,
                    size=obs_size, width=scan.obstacle_width_frac, steps=detour_steps,
                    dead=bool(scan.dead_end), backstep=bool(did_backstep), cue=scan.blocked_cue, steer=round(turn_err, 1),
                    side=dir_zh, cap=steer_cap,
                    sticky=bool(now <= self.visual_steer_until),
                    goal=goal_hdg, detour_s=round(max(0.0, self.vision_detour_until - now), 1),
                )
                issued = self._turn(cmds, tkey, hold, before_heading=cur_hdg, now=now,
                                    urgent=bool(scan.dead_end or did_backstep or turn_mag >= 60.0))
                if not issued:
                    self._stop_walk(cmds)
                    self.w_block_until = max(self.w_block_until, self.turn_busy_until + 0.05)
                self.next_action_at = self._after_turn(now, hold, 0.12, issued)
                back_tag = "·后退再转" if did_backstep else ""
                qm_tag = "·朝向可接/交任务标" if quest_marker_steer is not None else ""
                return BotStep(
                    "VISUAL_AVOID",
                    f"OpenCV实时3D绕障[{cue_zh}{size_tag}{'·死胡同' if scan.dead_end else ''}{back_tag}{qm_tag}]"
                    f"(中{scan.center_risk:.2f}/左{scan.left_risk:.2f}/右{scan.right_risk:.2f})，"
                    f"向{dir_zh}偏{turn_mag:.0f}°并前行约{detour_steps}步({detour_s:.1f}s)绕过 ({scan.elapsed_ms:.1f}ms)",
                    cmds,
                    tick_hint=0.08,
                )
        elif scan.valid and not scan.center_blocked:
            self.visual_block_streak = 0
            # Early pre-collision curving: when a fence/wall appears 14-20 yd ahead (risk 0.48..0.62)
            # with a wide-open flank sector, gently curve around it while keeping W down instead of
            # driving straight up to it and braking hard!
            if (
                self.w_held
                and not scan.dead_end
                and scan.center_risk >= 0.48
                and scan.slope_continuity < 0.50
                and scan.best_sector_risk <= scan.center_risk - 0.22
                and abs(scan.best_steer_deg) >= 18.0
                and cur_hdg is not None
                and now >= self.visual_avoid_cooldown_until
                and now >= self.escape_until
                and (obj is None or dist_yards(snap.x, snap.y, obj.target_x, obj.target_y) > 8.0)
            ):
                early_deg = max(-30.0, min(30.0, float(scan.best_steer_deg) * 0.75))
                if not (now < self.turn_commit_until and self.turn_commit_side and early_deg * self.turn_commit_side < 0.0):
                    tkey = "RIGHT" if early_deg > 0.0 else "LEFT"
                    dir_zh = "右" if early_deg > 0.0 else "左"
                    hold = int(min(180, max(60, abs(early_deg) / self.turn_rate_dps * 700.0)))
                    self._ensure_walk(cmds, now)
                    issued = self._turn(cmds, tkey, hold, before_heading=cur_hdg, now=now)
                    self.visual_steer_side = 1 if early_deg > 0.0 else -1
                    self.visual_steer_until = max(self.visual_steer_until, now + 1.8)
                    self.visual_avoid_cooldown_until = now + 0.40
                    self.next_action_at = self._after_turn(now, hold, 0.10, issued)
                    return BotStep(
                        state_name,
                        f"{goal_desc} | 提前预判前方障碍({scan.center_risk:.2f})，边走向{dir_zh}预偏{abs(early_deg):.0f}°绕开",
                        cmds,
                        tick_hint=0.08,
                    )

        # 9. Smooth pure-keyboard steering along the active visual heading (ZERO static grid!)
        if cur_hdg is not None and desired_hdg is not None:
            self.last_nav_heading = cur_hdg
            self._why(
                "steer", True, want=desired_hdg, hdg=cur_hdg, err=err,
                center=scan.center_risk if scan.valid else None,
                state=state_name,
            )
            if abs(err) > 48.0:
                self._stop_walk(cmds)
                self.last_nav_pos = None
                tkey = "RIGHT" if err > 0.0 else "LEFT"
                hold = int(min(380, max(100, abs(err) / self.turn_rate_dps * 840.0)))
                issued = self._turn(cmds, tkey, hold, before_heading=cur_hdg, now=now)
                if not issued:
                    self._stop_walk(cmds)
                    self.w_block_until = max(self.w_block_until, self.turn_busy_until + 0.05)
                self.next_action_at = self._after_turn(now, hold, 0.12, issued)
                return BotStep(state_name, f"{goal_desc} | 键盘转向偏{err:+.0f}°", cmds, tick_hint=0.08)
            if abs(err) <= 35.0:
                self._trigger_vision_scout(frame, snap, cur_hdg, now, allow_vlm=True)
            if abs(err) > 10.0:
                self._ensure_walk(cmds, now)
                tkey = "RIGHT" if err > 0.0 else "LEFT"
                hold = int(min(220, max(55, abs(err) / self.turn_rate_dps * 680.0)))
                issued = self._turn(cmds, tkey, hold, before_heading=cur_hdg, now=now)
                self.next_action_at = self._after_turn(now, hold, 0.10, issued)
                return BotStep(state_name, f"{goal_desc} | 边走边微调偏{err:+.0f}°", cmds, tick_hint=0.08)
        else:
            self._trigger_vision_scout(frame, snap, cur_hdg, now, allow_vlm=True)

        self._ensure_walk(cmds, now)
        self.next_action_at = now + 0.12
        return BotStep(state_name, f"{goal_desc} | 前进", cmds, tick_hint=0.08)

    def _handle_grind_patrol(self, snap: LampSnapshot, frame: np.ndarray, now: float) -> BotStep:
        if not snap.has_coords:
            cmds = []
            self._stop_walk(cmds)
            return BotStep("PATROL", "等待地图坐标同步", cmds)

        # In quest mode, if OpenCV spots a distant golden '!'/'?' beacon while cruising outdoors
        # (not already in a quest hub turn-in), anchor it as a persistent visual objective so
        # dodging a rock/mob never loses the distant quest NPC!
        if (
            self.mode == "quest"
            and self.visual_objective is None
            and self.quest_hub_id is None
            and not self.indoor_slam.active
        ):
            fw = frame.shape[1]
            markers = self._visible_quest_markers(frame, snap, now, fw)
            if markers and markers[0].bh < 20:
                cur_hdg = self._heading(frame, now)
                if cur_hdg is not None:
                    rel_deg = ((markers[0].cx - fw * 0.5) / max(1.0, fw * 0.5)) * 44.0
                    obj = project_visual_objective(
                        cur_x=snap.x,
                        cur_y=snap.y,
                        cur_heading_deg=cur_hdg,
                        rel_deg=rel_deg,
                        dist_yd=32.0,
                        kind="quest_npc",
                        description=f"远方{rel_deg:+.0f}°任务标记NPC",
                        source="opencv_beacon",
                        now=now,
                        arrive_radius_yd=9.0,
                        ttl_s=90.0,
                        priority=90,
                        aspect=self.grid.aspect,
                    )
                    if obj is not None:
                        self.set_visual_objective(obj, snap=snap)
                        vstep = self._handle_visual_objective(snap, frame, now)
                        if vstep is not None:
                            return vstep

        # Only scan for mobs when near recorded outdoor 'grind' nodes (never on roads/indoors!)
        if self._near_grind_node(snap) and now >= self.acquire_cooldown_until:
            # Pure-keyboard visual-first pull: when an enemy nameplate is visible ahead, steer
            # smoothly toward it via keyboard LEFT/RIGHT + W and select the enemy
            # (ZERO mouse right-click walking!).
            if now - self.last_acquire_at >= 1.2:
                plates = detect_enemy_nameplates(frame)
                if plates:
                    _h, fw = frame.shape[:2]
                    nx, ny, _, _ = min(plates, key=lambda p: abs(p[0] - fw * 0.5))
                    err_deg = ((nx - fw * 0.5) / max(1.0, fw * 0.5)) * 44.0
                    cmds: list[Command] = []
                    self.last_acquire_at = now
                    if abs(err_deg) >= 34.0:
                        self._stop_walk(cmds)
                    else:
                        self._ensure_walk(cmds, now)
                    if abs(err_deg) > 7.5:
                        tkey = "RIGHT" if err_deg > 0.0 else "LEFT"
                        hold = int(min(260, max(55, abs(err_deg) / self.turn_rate_dps * 720.0)))
                        self._turn(cmds, tkey, hold, before_heading=self.est_heading, now=now, commit=False)
                    cmds.append(self._select_enemy(snap))
                    self.next_action_at = now + 0.25
                    return BotStep(
                        "ENGAGE",
                        f"直视前方怪({nx},{ny},偏{err_deg:+.0f}°)，键盘转向跑近并锁定开打",
                        cmds,
                        tick_hint=0.08,
                    )
            if now - self.last_acquire_at >= 2.2:
                cmds = []
                self.last_acquire_at = now
                cmds.append(self._select_enemy(snap))
                self.next_action_at = now + 0.22
                return BotStep("SCAN", "刷怪区选最近可打目标", cmds)

        path = self._ensure_patrol_path(snap, prefer_kind="grind")
        if not path:
            cmds = []
            self._stop_walk(cmds)
            return BotStep("PATROL", "路网中缺少可到达的刷怪点", cmds)
        return self._follow_path(path, snap, frame, now, state="PATROL", label="刷怪路网")

    # ------------------------------------------------------------------
    # Engage / Combat / Loot / Death / NPC
    # ------------------------------------------------------------------
    def _goal_may_be_replaced(self, scout_obj: VisualObjective, now: float) -> bool:
        """Can this new scout verdict take over from the goal we are already walking to?

        Fresh high-authority VLM directives take priority quickly (6s commit window or immediate
        when upgrading over non-VLM / higher priority / distinct direction), while preventing
        identical-priority jitter on consecutive frames.
        """
        cur = self.visual_objective
        if cur is None:
            return True
        if scout_obj.source == "vlm" and cur.source != "vlm" and scout_obj.priority >= cur.priority:
            return True
        if scout_obj.priority >= cur.priority + 10:
            return True
        if scout_obj.source == "vlm" and scout_obj.authority in ("high", "directive"):
            if scout_obj.kind != cur.kind and scout_obj.priority >= cur.priority:
                return True
            if self.now - self.last_goal_installed_at >= 6.0:
                return True
        return self.now - self.last_goal_installed_at >= GOAL_COMMIT_S

    def _handle_engage(
        self, snap: LampSnapshot, frame: np.ndarray, now: float, w: int, h: int
    ) -> BotStep:
        cmds: list[Command] = []

        if (self.field_type in ("scarlet", "messenger") and not snap.combat and not snap.target_in_melee
                and (snap.x >= 36.36 or self._add_count(self.tick_plates) >= 2)):
            return self._skip_hunt_spot(snap, now, "营地密集，停止深入")
        # Refuse a fight we never chose: a leftover selection the quest does not want must be
        # dropped instead of chased (the "kills every red bar" behaviour the user flagged).
        if (now >= self.committed_until or self.quest_phase in ("kill", "objective")) and not snap.combat:
            cand0 = self._cand_from_snap(snap, now, self._plate_list(frame, now))
            if cand0 is not None and not cand0["quest"]:
                ok0, why0 = self._allow_candidate(cand0, snap, now)
                if not ok0:
                    self.engage_started_at = 0.0
                    self.acquire_cooldown_until = now + 1.0
                    self._stop_walk(cmds)
                    cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                    self.next_action_at = now + 0.22
                    self._why("pick", False, veto=why0, lvl=cand0["lvl"], dlvl=cand0["dlvl"])
                    return BotStep("SCAN", f"目标不是任务要的（{why0}），清掉重挑", cmds, tick_hint=0.08)
            # A target we did not pick ourselves (a stale selection, or the mob Tab found last
            # time) still has to pass the same vetting before a single step is taken towards it.
            # Only enforced when a bar is actually on screen: with no plate evidence the client's
            # own follow flag is all we have, and episodic-memory playbooks (H54) depend on being
            # allowed to close on a remembered mob to identify it.
            if cand0 is not None and cand0["plates_seen"] and not cand0["ok"]:
                why0 = (
                    "太远"
                    if not cand0["follow"]
                    else ("看不清距离" if not cand0["pull"] else ("等级太高" if cand0["dlvl"] > 2 else "目标不可打"))
                )
                self.engage_started_at = 0.0
                self.acquire_cooldown_until = 0.0  # let the sweep start on the very next tick
                self._stop_walk(cmds)
                cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                self.next_action_at = now + 0.20
                self._why("pick", False, veto=f"未挑选的目标({why0})", lvl=cand0["lvl"],
                          dlvl=cand0["dlvl"], near=round(cand0["near"], 2),
                          follow=cand0["follow"], quest=cand0["quest"])
                self.retarget_pending = True
                return BotStep("SCAN", f"目标没通过挑选（{why0}），清掉重新 TAB 选", cmds, tick_hint=0.08)

        if self.engage_started_at == 0.0:
            self.engage_strikes = 0
            self.engage_hp_seen = snap.target_hp_pct
            self.last_opener_at = -100.0
            self.outcome_events.append(dict(event="engage_attempt", pos=[snap.x, snap.y],
                                            target_level=snap.target_level))
            self.engage_started_at = now
            self.engage_anchor_pos = (snap.x, snap.y) if snap.has_coords else None
            if self.vision_first and self.mode == "quest":
                self.pacing.mark_origin(snap, now, self._add_count(self._plate_list(frame,now)))
            self.engage_turns = 0
            self.engage_rclick_tries = 0
            self.engage_rclick_pos = None
            self.engage_rclick_last_pos = None
            self.engage_progress_at = now
            self.engage_progress_pos = (snap.x, snap.y) if snap.has_coords else None
            self.engage_hopped_at = -100.0
            self.combat_target_fp = compute_target_fingerprint(frame)
            self.combat_start_hp = snap.hp_pct
            self.combat_mob_tag = ""
            if self.combat_target_fp is not None:
                mob_hit = self.visual_memory.match_mob(
                    self.combat_target_fp, zone_hash=snap.zone_hash, now=now
                )
                if mob_hit is not None:
                    mob, _msim = mob_hit
                    if mob.combat_style == "avoid":
                        self.engage_started_at = 0.0
                        self.engage_anchor_pos = None
                        self.acquire_cooldown_until = now + 2.5
                        self.combat_target_fp = None
                        self._stop_walk(cmds)
                        cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                        self.next_action_at = now + 0.25
                        return BotStep(
                            "ENGAGE",
                            f"视觉记忆：上次目标({mob.label})过强/致死(死{mob.deaths})，直接避开放弃",
                            cmds,
                            tick_hint=0.08,
                        )
                    if mob.combat_style == "cautious" and snap.hp_pct < max(self.rest_high_hp - 5, 85):
                        self.engage_started_at = 0.0
                        self.resting = True
                        self.combat_target_fp = None
                        self._stop_walk(cmds)
                        cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                        self.next_action_at = now + 0.30
                        return BotStep(
                            "REST",
                            f"视觉记忆：目标({mob.label})伤血较高，先回满血再开打",
                            cmds,
                            tick_hint=0.12,
                        )
                    tag_lbl = "任务怪" if mob.is_quest_mob else mob.label
                    self.combat_mob_tag = f"[{tag_lbl}·已杀{mob.kills}]"

        # Strict Leashing (Trinity-Bots pattern): never chase a mob >36 yd off our safe grind anchor
        if (
            self.engage_anchor_pos is not None
            and snap.has_coords
            and dist_yards(self.engage_anchor_pos[0], self.engage_anchor_pos[1], snap.x, snap.y) > 36.0
        ):
            leash_off = dist_yards(self.engage_anchor_pos[0], self.engage_anchor_pos[1], snap.x, snap.y)
            self.engage_started_at = 0.0
            self.engage_anchor_pos = None
            self.acquire_cooldown_until = now + 2.5
            self._stop_walk(cmds)
            cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
            self.next_action_at = now + 0.25
            self._why("engage", False, veto="超出36码牵引半径", off=leash_off)
            return BotStep("ENGAGE", "追击超出36码牵引半径，放弃并返回安全路线", cmds, tick_hint=0.08)

        if snap.v2_ready:
            tdlvl = (snap.target_level or 0) - (snap.level or 1)
            # `target_suitable` bakes in a "+2 levels" cap that quest objectives routinely exceed.
            # A quest mob at +3 is still the thing we came for; anything unsuitable INSIDE the
            # band is an elite or a mob someone else tapped, and stays refused.
            quest_relaxed = bool(snap.target_is_quest) and 2 < tdlvl <= 3
            if not snap.target_in_follow or (not snap.target_suitable and not quest_relaxed):
                self.engage_started_at = 0.0
                self.acquire_cooldown_until = now + 0.8
                self.retarget_pending = True
                self._stop_walk(cmds)
                cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                self.next_action_at = now + 0.25
                self._why("engage", False, veto="目标不合适/超出跟随距离",
                          suitable=bool(snap.target_suitable), follow=bool(snap.target_in_follow),
                          thp=snap.target_hp_pct, lvl=snap.target_level, quest=bool(snap.target_is_quest))
                return BotStep("ENGAGE", "目标不合适或超28码，换下一个候选", cmds)

        # A target that never comes within 28 yd is a cross-country chase: it drags the body
        # through every camp between us and it (the add-risk the user cares about). Cut it at 2.5 s.
        if (
            snap.has_coords
            and not snap.target_in_follow
            and now - self.engage_started_at >= 2.5
        ):
            self.engage_started_at = 0.0
            self.acquire_cooldown_until = now + 0.8
            self.retarget_pending = True
            self._stop_walk(cmds)
            cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
            self.next_action_at = now + 0.25
            self._why("engage", False, veto="2.5s仍未进28码", melee=bool(snap.target_in_melee),
                      rng=bool(snap.err_range))
            return BotStep("ENGAGE", "追了2.5秒还没进28码，放弃换目标", cmds)

        hunting = self.field_type in HUNT_SPOTS and snap.has_coords and not snap.combat
        if hunting:
            attempt = self.field_attempts
            if attempt.observe(snap):
                self._field_attack_result(snap, now, "目标血量下降")
                self.engage_started_at = now
                self.engage_strikes = 0
                self.last_opener_at = now
            if snap.err_los:
                return self._skip_hunt_spot(snap, now, "客户端报告视线受阻")
            if attempt.first_strike is not None:
                elapsed = now - attempt.first_strike
                if elapsed >= 4:
                    return self._skip_hunt_spot(snap, now, "近战4秒未进战斗且目标未掉血")
                if snap.target_in_melee and not snap.err_facing and not snap.err_range:
                    if (self.field_type in ("young_spider", "night_spider") and elapsed >= 2
                            and attempt.received and not snap.auto_attack and not attempt.adjusted):
                        attempt.adjusted = True
                        self._stop_walk(cmds)
                        cmds.append(Command(op="key_tap", key="W", hold_ms=150))
                        self.next_action_at = now + .3
                        return BotStep("ENGAGE", "首次开怪已收到但无伤害，靠近一步重新检查", cmds)
                    if elapsed < 2 or attempt.clicks >= 2 or snap.auto_attack:
                        self._stop_walk(cmds)
                        return BotStep("ENGAGE", "等待开怪反馈，检查战斗状态和目标血量",
                                       cmds, tick_hint=.15)
            elif now - self.engage_started_at > 6.5:
                return self._skip_hunt_spot(snap, now, "接近任务怪超时")
        if not hunting and now - self.engage_started_at > 6.5:
            self.engage_started_at = 0.0
            self.acquire_cooldown_until = now + 1.2
            self.retarget_pending = True
            self._stop_walk(cmds)
            cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
            self.next_action_at = now + 0.30
            self._why("engage", False, veto="接近超时6.5s", dur=round(now - self.engage_started_at, 1),
                      melee=bool(snap.target_in_melee), rng=bool(snap.err_range))
            return BotStep("ENGAGE", "接近目标超时，清目标回到路网", cmds)

        # -- "I am swinging at nothing" ------------------------------------------------------
        # Damage is the only proof of reach. 2026-12-12 13:5x: three attempts at the same spot,
        # 38 ENGAGE ticks, 14 `err_range` + 6 `err_facing` replies from the client, target hp 100
        # and `combat` false for all 250 ticks of the run. The 6.5 s approach timeout kept
        # clearing the target and TAB handed the same unreachable mob straight back. Three strikes
        # with no damage and no combat state is the verdict: this bearing is not a path to it.
        if not snap.combat:
            if self.engage_hp_seen is None or snap.target_hp_pct != self.engage_hp_seen:
                self.engage_hp_seen = snap.target_hp_pct
                self.engage_strikes = 0
            # Only the CONTRADICTION counts: the client says the mob is inside melee reach
            # (`target_in_melee`) yet answers the strike with a reach/facing error, over and over,
            # with the hp never moving. A body that is still closing a 21 yd gap has none of those
            # (it is simply out of melee range) and must be allowed to keep walking -- that is
            # exactly H27, and requiring `target_in_melee` here is what keeps it working.
            contradicted = bool(
                snap.err_range or snap.err_facing or snap.err_los
            )
            if self.engage_strikes >= 3 and (
                (snap.target_in_melee and contradicted)
                or (self.engage_strikes >= 6 and not snap.err_facing and not snap.err_range)
            ):
                cur_h2 = self._heading(frame, now)
                if cur_h2 is None:
                    cur_h2 = self.est_heading
                if cur_h2 is not None and snap.has_coords:
                    self.passmap.mark(cur_h2, now, blocked=True, weight=1.0)
                self.engage_strikes = 0
                self.engage_hp_seen = None
                self.engage_started_at = 0.0
                # Long enough that TAB cannot immediately re-select the same stuck mob.
                self.acquire_cooldown_until = now + 4.0
                self.retarget_pending = True
                self._stop_walk(cmds)
                cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                self.next_action_at = now + 0.30
                self.vision_events.append(
                    {
                        "event": "engage_unreachable",
                        "pos": [snap.x, snap.y],
                        "lvl": snap.target_level,
                        "thp": snap.target_hp_pct,
                        "rng": bool(snap.err_range),
                        "face": bool(snap.err_facing),
                        "los": bool(snap.err_los),
                    }
                )
                self._why("engage", False, veto="砍3刀无伤害且未进战斗", thp=snap.target_hp_pct,
                          rng=bool(snap.err_range), face=bool(snap.err_facing))
                return BotStep("SCAN", "砍了3刀没有伤害也未进战斗，判定此处够不到，记住这面墙换目标", cmds)
        else:
            self.engage_strikes = 0
            self.engage_hp_seen = snap.target_hp_pct

        if self._waiting_for_correction(snap):
            self._stop_walk(cmds)
            self.next_action_at = now+.14
            return BotStep("ENGAGE","已处理本次错误，等待新的距离或朝向反馈",cmds)
        if snap.err_facing:
            self._stop_walk(cmds)
            visible = [p for p in self._plate_list(frame, now) if not p.get("dim")]
            err = visible[0]["err"] if len(visible) == 1 else None
            if self.engage_turns >= 6:
                if hunting:
                    return self._skip_hunt_spot(snap, now, "任务怪朝向修正失败")
                self.engage_started_at = self.committed_until = 0.0
                self.acquire_cooldown_until = now + 3.0
                cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                return BotStep("SCAN", "朝向连续修正失败，停止追击", cmds)
            # Re-evaluate after each turn. An off-screen unit can be behind us.
            # A facing error by itself says nothing about impassable terrain.
            if err is None or abs(err) > 8:
                delta = err if err is not None else 57
                hold = int(max(50, min(440, abs(delta)*940/self.turn_rate_dps)))
                issued = self._turn(cmds, "LEFT" if delta<0 else "RIGHT", hold,
                                    before_heading=self._heading(frame,now), now=now, commit=False)
                self.next_action_at = self._after_turn(now,hold,.12,issued)
                if not issued:
                    return BotStep("ENGAGE", "停步等待转向反馈", cmds)
            else:
                self.next_action_at = now+.3
            self.engage_turns += 1
            if not self.vision_first or (err is not None and abs(err)<=8 and snap.target_in_melee):
                cmds.append(self._cell(snap, CommandCell.STRIKE))
            return BotStep("ENGAGE", "停步核对目标方位，修正后复查", cmds)
        self.engage_turns = 0
        # On 1.14.2 melee classes without a 5-yd spell (e.g. Lv2 Paladin), CheckInteractDistance(3)
        # reports ~10 yd as target_in_melee (tier=2). If our melee strike didn't start combat within
        # 0.85s and target HP is still 100%, we are at 6-10 yd — walk forward instead of freezing!
        if self.engage_strikes == 0:
            self.engage_melee_strikes = 0
            self.engage_melee_strike_at = 0.0
        unproven_melee_stall = (
            snap.target_in_melee
            and not snap.combat
            and snap.target_hp_pct >= 99
            and self.engage_melee_strikes >= 1
            and (now - self.engage_melee_strike_at) >= 0.85
            and (
                getattr(snap, "target_range_tier", None) == 2
                or (getattr(snap, "target_range_tier", None) is None and self.engage_melee_strikes >= 2)
            )
        )
        if self.vision_first and self.mode == "quest" and not unproven_melee_stall:
            if snap.target_in_melee and not snap.err_range and now - self.last_opener_at < 1.5:
                self._stop_walk(cmds)
                return BotStep("ENGAGE", "等待自动攻击生效", cmds, tick_hint=0.15)

        # Stop closing once the client reports melee range and strike the selected target.
        if snap.target_in_melee and not snap.err_range and not snap.err_facing and not unproven_melee_stall:
            self._stop_walk(cmds)
            if hunting:
                self.field_attempts.strike(snap, now)
            cmds.append(self._cell(snap, CommandCell.STRIKE))
            self.engage_strikes += 1
            self.engage_melee_strikes += 1
            self.engage_melee_strike_at = now
            self.last_opener_at = now
            self.next_action_at = now + 0.45
            self._why("engage", True, act="开怪", melee=True, thp=snap.target_hp_pct)
            return BotStep("ENGAGE", "近距试砍开怪", cmds)

        # Early keyboard fence/slope stall guard: hop once over low 3D steps at 1.2s; if still
        # stalled (<1.2 yd) after 2.3s while pressing W, learn 2.5D wall/slope & abort target!
        if snap.has_coords:
            if self.engage_progress_pos is None or dist_yards(*self.engage_progress_pos, snap.x, snap.y) >= 1.2:
                self.engage_progress_pos = (snap.x, snap.y)
                self.engage_progress_at = now
            elif self.w_held and now - self.engage_progress_at >= 2.3:
                if hunting:
                    return self._skip_hunt_spot(snap, now, "接近任务怪时持续被挡")
                cur_h = self._heading(frame, now)
                if cur_h is not None:
                    self.grid.mark_blocked_ahead(snap.x, snap.y, cur_h, ahead_yards=3.8)
                    self.grid.mark_blocked_edge(snap.x, snap.y, cur_h)
                self._stop_walk(cmds)
                self.engage_started_at = 0.0
                self.acquire_cooldown_until = now + 2.5
                cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                self.next_action_at = now + 0.30
                self._why("engage", False, veto="跑近受阻2.3s", stall_s=round(now - self.engage_progress_at, 1),
                          w=bool(self.w_held))
                return BotStep("ENGAGE", "键盘跑近受阻(疑似栅栏/陡坡)，记录障碍并切换目标", cmds)
            elif self.w_held and now - self.engage_progress_at >= 1.2 and now - self.engage_hopped_at >= 3.0:
                self.engage_hopped_at = now
                self._ensure_walk(cmds, now)
                cmds.append(Command(op="key_tap", key="SPACE", hold_ms=80))
                self.next_action_at = now + 0.40
                return BotStep("ENGAGE", "接近目标遇低矮地形阻挡，键盘跳跃跨过", cmds, tick_hint=0.08)

        # Pure-keyboard visual steering toward the SELECTED mob. TAB picks the nearest hostile in
        # front, so follow the WIDEST bar (perspective: wide = close), not the one nearest the
        # crosshair — with a pack on screen those are different mobs, and steering at the wrong
        # one is how a "committed" fight turns into a body-pull on a third mob.
        plates = self._plate_list(frame, now)
        if plates and not snap.err_facing:
            bright = [p for p in plates if not p.get("dim")]
            cands = [p for p in bright if abs(p["err"]) <= 35.0] or bright or plates
            pick = max(cands, key=lambda p: (p["near"], -abs(p["err"])))
            err_deg = pick["err"]
            if abs(err_deg) > 7.5:
                tkey = "RIGHT" if err_deg > 0.0 else "LEFT"
                hold = int(min(260, max(55, abs(err_deg) / self.turn_rate_dps * 720.0)))
                if abs(err_deg) >= 34.0:
                    self._stop_walk(cmds)
                else:
                    self._ensure_walk(cmds, now)
                self._turn(cmds, tkey, hold, before_heading=self.est_heading, now=now, commit=False)
                self.next_action_at = now + hold / 1000.0 + 0.08
                return BotStep(
                    "ENGAGE",
                    f"键盘对准目标(偏{err_deg:+.0f}°/近度{pick['near']:.2f})并跑近",
                    cmds,
                    tick_hint=0.08,
                )

        # A selected hostile is sufficient evidence to attack. Nameplates can
        # disappear outside rendering range while the target remains in range.
        self._ensure_walk(cmds, now)
        if self.vision_first and self.mode == "quest":
            # One ranged opener is possible. While closing, hold W and watch range.
            if snap.err_range or self.last_opener_at >= self.engage_started_at:
                return BotStep("ENGAGE", "保持接近，等待进入近战范围", cmds, tick_hint=0.12)
            self.last_opener_at = now
        cmds.append(self._cell(snap, CommandCell.STRIKE))
        self.engage_strikes += 1
        self.next_action_at = now + 0.45
        self._why("engage", True, act="逼近", melee=bool(snap.target_in_melee), thp=snap.target_hp_pct,
                  rng=bool(snap.err_range), face=bool(snap.err_facing))
        return BotStep("ENGAGE", "保持当前目标，键盘前进接近并攻击", cmds)

    def _recover_for_pull(self, snap, now, hp_goal, mp_goal):
        cmds = []
        self._stop_walk(cmds)
        pace = self.pacing
        if not snap.v2_ready or (pace.sitting and snap.uses_mana is None):
            return BotStep("REST", "等待恢复状态信号", cmds, tick_hint=.25)
        mana = f"，法力 {snap.power_pct}%→{mp_goal}%" if mp_goal else ""
        reason = f"战前恢复 · 生命 {snap.hp_pct}%→{hp_goal}%" + mana
        if snap.hp_pct >= hp_goal and snap.power_pct >= mp_goal:
            if pace.sitting:
                cmds.append(self._cell(snap, CommandCell.STAND))
                self.next_action_at = now+.3
            pace.sitting = self.resting = False
            pace.requested.clear()
            self.vision_events.append(dict(event="rest_done",hp=snap.hp_pct,mp=snap.power_pct))
            return BotStep("REST", "已恢复，起身后重新观察周围", cmds)
        if self.visual_objective is not None:
            self.vision_goal_interrupted = True
        if snap.uses_mana is not None:
            if not pace.sitting:
                if cmds:
                    return BotStep("REST", reason + "，先停步", cmds)
                self._end_tab_scan()
                self.camp = CampWatch(risk_until=self.camp.risk_until, visited=self.camp.visited)
                self.engage_started_at = 0.
                pace.origin = None
                pace.sitting = True
                self.vision_events.append(dict(event="rest_start",hp=snap.hp_pct,mp=snap.power_pct,
                    hp_goal=hp_goal,mp_goal=mp_goal,pos=[snap.x,snap.y]))
                cmds.append(self._cell(snap, CommandCell.SIT))
                self.next_action_at = now+.45
            else:
                for cell, deficit in ((CommandCell.EAT, hp_goal-snap.hp_pct),
                                      (CommandCell.DRINK, mp_goal-snap.power_pct)):
                    stock = snap.food_count if cell == CommandCell.EAT else snap.water_count
                    if stock != 0 and deficit >= 12 and cell not in pace.requested:
                        pace.requested.add(cell)
                        cmds.append(self._cell(snap,cell))
                        self.next_action_at = now+.65
                        break
            reason += "，进食或饮水中" if snap.consuming else "，坐下休息"
        elif snap.mode in (7,8) and now-self.last_food_at > 18:
            self.last_food_at = now
            cmds.append(self._cell(snap,snap.mode))
        return BotStep("REST", reason, cmds, tick_hint=.22)

    def _pull_back(self, snap, frame, now, cmds, adds):
        pace = self.pacing
        if not (pace.origin or pace.cleared) or now >= pace.deadline:
            return None
        if snap.hp_critical or snap.err_facing or not snap.target_on_me:
            return None
        # A non-following caster should not draw us indefinitely backwards.
        if pace.pulled and not snap.target_in_melee and now > pace.deadline-3.5:
            pace.deadline = 0
            return None
        retreat = pace.retreat(snap, now, self._heading(frame,now), self.grid)
        if retreat is None:
            return None
        goal, kind, distance = retreat
        hold = int(min(560, max(220, (distance-1.6)*200)))
        if snap.target_in_melee and now-self.last_strike_at >= .62:
            cmds.append(self._cell(snap,CommandCell.STRIKE))
            self.last_strike_at = now
        cmds.append(Command(op="key_tap",key="S",hold_ms=hold))
        self.next_action_at = now+hold/1000+.12
        self.combat_progress_at = now
        self.vision_events.append(dict(event="pull_back",source=kind,goal=list(goal),
            pos=[snap.x,snap.y],distance=round(distance,1),nearby=adds))
        return BotStep("COMBAT", f"面向攻击者后退引怪，距回撤点 {distance:.1f} 码", cmds)

    def _reset_attacker(self, now):
        """A kill is not the end of combat. Discard the old target's timers."""
        self.next_attacker = True
        self.attacker_nudged = False
        self.attacker_cursor = self.attacker_last_pos = None
        self.attacker_misses = self.attacker_stuck = 0
        self.combat_last_thp = self.combat_target_fp = None
        self.combat_progress_at = now
        self.combat_range_tries = self.combat_stalemates = self.combat_facing_errs = 0
        self.defense_since = None
        self.defense_tries = 0
        self.pacing.deadline = 0
        self.last_strike_at = -100.
        self.next_action_at = now

    def _close_on_attacker(self, snap, frame, now, cmds):
        """Close only on a confirmed attacker. Never chase an arbitrary TAB target."""
        plates = self._plate_list(frame,now)
        bright = [p for p in plates if not p.get("dim")]
        cursor, self.attacker_cursor = self.attacker_cursor, None
        target = bright[0] if len(bright)==1 else None
        if len(bright)>1:
            if cursor and now-cursor[2]<.9 and snap.hover_is_target:
                target = next((p for p in bright if abs(p["cx"]-cursor[0]) < .35*p["bw"]
                               and abs(p["cy"]-cursor[1]) < .35*p["bw"]),None)
            if not target and self.attacker_misses >= min(6, 2*len(bright)):
                self._reset_attacker(now)
                cmds.append(self._select_enemy(snap))
                self.next_action_at = now+.35
                return BotStep("COMBAT","姓名板重叠，重新锁定正在攻击我的怪",cmds)
            if not target:
                p = bright[self.attacker_misses % len(bright)]
                self.attacker_misses += 1
                self.attacker_cursor = (p["cx"],p["cy"],now)
                cmds.append(Command(op="mouse_move",x=p["cx"],y=p["cy"]))
                self.next_action_at = now+.2
                return BotStep("COMBAT","多个姓名板，核对正在攻击我的目标",cmds)
        if not target:
            self.attacker_misses += 1
            # Do not repeatedly spin or run forwards when the target is hidden.
            if self.attacker_misses >= 9:
                # Keep the scan bounded even if TAB returns the same invisible attacker.
                if self.attacker_misses % 4 == 1:
                    cmds.append(self._select_enemy(snap))
                self.next_action_at = now+.4
            elif self.attacker_misses in (2,4,6,8):
                hold = int(85000/self.turn_rate_dps)
                issued = self._turn(cmds,"LEFT",hold,before_heading=self._heading(frame,now),now=now)
                self.next_action_at = self._after_turn(now,hold,.15,issued)
            else:
                self.next_action_at = now+.25
            return BotStep("COMBAT","保留攻击者，确认其方向",cmds)
        self.attacker_misses = 0
        err = target["err"]
        if abs(err)>8:
            hold = int(min(300,max(40,(abs(err)-1)*940/self.turn_rate_dps)))
            issued = self._turn(cmds,"RIGHT" if err>0 else "LEFT",hold,
                                before_heading=self._heading(frame,now),now=now,commit=False)
            self.next_action_at = self._after_turn(now,hold,.14,issued)
            return BotStep("COMBAT",f"转向正在攻击我的远处目标，偏角{err:+.0f}°",cmds)
        # A different body in the approach corridor takes priority over W.
        obstructed = any(p is not target and abs(p["err"]-err)<10 and p["near"]>.35 for p in plates)
        if obstructed or not snap.target_in_follow or snap.err_los:
            self.next_action_at = now+.35
            return BotStep("COMBAT","攻击者前方有遮挡或超出跟随范围，暂停前进",cmds)
        if snap.err_range and self.attacker_nudged:
            self.next_action_at = now+.18
            return BotStep("COMBAT","等待攻击者距离重新确认",cmds)
        if snap.has_coords:
            pos = (snap.x,snap.y)
            if self.attacker_last_pos:
                moved = dist_yards(*self.attacker_last_pos,*pos)
                self.attacker_stuck = self.attacker_stuck+1 if moved < .6 else 0
            self.attacker_last_pos = pos
            if self.attacker_stuck >= 2:
                self.attacker_last_pos = None
                self.attacker_stuck = 0
                cmds.append(Command(op="key_tap",key="S",hold_ms=260))
                self.next_action_at = now+.45
                return BotStep("COMBAT","接近攻击者受阻，退一步重测",cmds)
        self.attacker_nudged = bool(snap.err_range)
        hold = 110 if snap.err_range else 235
        cmds.append(Command(op="key_tap", key="W", hold_ms=hold))
        self.next_action_at = now+hold/1000+.13
        return BotStep("COMBAT","已对准攻击者，短步靠近并复查近战距离",cmds)

    def _handle_combat(
        self, snap: LampSnapshot, frame: np.ndarray, now: float, w: int, h: int
    ) -> BotStep:
        cmds: list[Command] = []
        self._stop_walk(cmds)
        if not self.was_in_combat:
            self.combat_kill_screen_xy = None
            self.combat_kill_screen_kind = ""
            self.combat_kill_full_w = 0.0
            self.combat_kill_screen_hdg = None
            self.combat_kill_screen_pos = None
            self.combat_kill_screen_at = -100.0
            self.target_credit_start = self.kills
            if self.field_type in ("scarlet", "messenger"):
                self.sweep.goals.clear()
                self.sweep.contact = (((snap.x,snap.y), self.camp.approach_start)
                                      if snap.has_coords and (snap.target_is_quest or self.camp.steps)
                                      else None)
            self.defense_since = None
            self.defense_tries = 0
            self.defense_hp = snap.hp_pct
        self.was_in_combat = True
        self.resting = False
        self.loot_until = 0.0

        if snap.hp_critical and snap.mode in (10, 11):
            cmds.append(self._cell(snap, snap.mode))
            self.next_action_at = now + 0.8
            return BotStep("COMBAT", f"危急血量 {snap.hp_pct}%，保命", cmds)

        if snap.need_combat_buff and now - self.last_combat_buff_at >= 1.8:
            cmds.append(self._cell(snap, CommandCell.COMBAT_BUFF))
            self.last_combat_buff_at = now
            self.next_action_at = now + 0.45
            return BotStep("COMBAT", "战斗中刷新常驻增益Buff", cmds, tick_hint=0.08)

        # Being in combat does not mean TAB selected the unit hitting us.
        # Recheck the actual victim after every combat Tab.
        if snap.target_on_me or (snap.target_in_melee and snap.has_live_hostile_target):
            self.defense_since = None
            self.defense_tries = 0
            self.defense_hp = snap.hp_pct
        elif (self.defense_since is not None or
              (snap.hp_pct <= self.defense_hp-2 and not snap.auto_attack
               and (self.combat_last_thp is None or snap.target_hp_pct >= self.combat_last_thp))):
            if self.defense_since is None:
                self.defense_since = now
            self.defense_tries += 1
            self.combat_last_thp = None
            self.combat_stalemates = 0
            self.vision_events.append(dict(event="combat_reacquire", hp=snap.hp_pct,
                target_hp=snap.target_hp_pct, tries=self.defense_tries, pos=[snap.x, snap.y]))
            if self.defense_tries >= 3:
                # The attacker may be behind us, outside the forward TAB cone.
                cmds.append(Command(op="key_tap", key="S", hold_ms=450))
                if self.defense_tries % 3 == 0:
                    cmds.append(Command(op="key_tap", key="RIGHT", hold_ms=int(150000/self.turn_rate_dps)))
            cmds.append(self._select_enemy(snap))
            self.next_action_at = now + .55
            return BotStep("COMBAT", "持续受伤且远处目标未攻击我，停止追击并锁定攻击者", cmds)

        if not snap.has_live_hostile_target:
            cmds.append(self._select_enemy(snap))
            self.next_action_at = now + 0.35
            self._why("combat", False, veto="战斗中丢目标", hp=snap.hp_pct, act="重新锁定")
            return BotStep("COMBAT", "战斗中无目标，锁定攻击者", cmds)

        if self.next_attacker and not snap.target_on_me:
            cmds.append(self._select_enemy(snap))
            self.next_action_at = now+.3
            return BotStep("COMBAT", "上一只已倒下，只锁定仍在攻击我的怪", cmds)
        if self.next_attacker:
            self.target_credit_start = self.kills
            self.combat_last_thp = self.combat_target_fp = None
            self.combat_kill_screen_xy = None
            self.combat_kill_screen_kind = ""
            self.combat_kill_full_w = 0.0
            self.next_attacker = False
            self.defending_add = True
            self.combat_progress_at = now
            self.vision_events.append(dict(event="attacker_switch", level=snap.target_level,
                melee=snap.target_in_melee, hp=snap.hp_pct))
        if self.combat_target_fp is None:
            self.combat_target_fp = compute_target_fingerprint(frame)
            self.combat_start_hp = snap.hp_pct

        # ADD / AGGRO CONTROL. On these level-1 mobs nothing ever bites back on its own, so the
        # "walk in and keep pressing W" habit looked harmless. At higher levels the same habit
        # body-pulls a second and third mob out of a camp. Two rules:
        #   1) never keep pushing forward while more than one hostile bar is already close;
        #   2) if we are low and it is not the target that is hitting us, break contact first.
        plates_cbt = self._plate_list(frame, now)
        # Remember the active combat target's exact screen body position (directly below its combat
        # nameplate) so post-kill LOOT moves straight onto the dead mob instead of wide-sweeping!
        # Priority lock: CinderPlates threat-green > hostile red > close neutral yellow (cy >= 0.36h).
        # Never let a distant hillside yellow bystander overwrite a locked active combat target,
        # and compensate for right-to-left health-bar depletion shifting the green/red sliver left!
        if snap.has_live_hostile_target and not snap.target_dead and plates_cbt:
            green_cbt = [
                p for p in plates_cbt
                if p.get("kind") == "combat_green" and abs(p["err"]) <= 38.0 and p["cy"] >= int(h * 0.26)
            ]
            red_cbt = [
                p for p in plates_cbt
                if p.get("kind") == "red" and not p.get("dim") and abs(p["err"]) <= 34.0 and p["cy"] >= int(h * 0.28)
            ]
            yel_cbt = [
                p for p in plates_cbt
                if p.get("kind") == "yellow" and not p.get("dim") and abs(p["err"]) <= 28.0 and p["cy"] >= int(h * 0.36)
            ]
            best_p: dict | None = None
            picked_kind = ""
            if green_cbt:
                best_p = min(green_cbt, key=lambda p: (abs(p["err"]), -p["cy"]))
                picked_kind = "combat_green"
            elif red_cbt and self.combat_kill_screen_kind != "combat_green":
                best_p = min(red_cbt, key=lambda p: (abs(p["err"]), -p["cy"]))
                picked_kind = "red"
            elif yel_cbt and self.combat_kill_screen_kind not in ("combat_green", "red"):
                best_p = min(yel_cbt, key=lambda p: (abs(p["err"]), -p["cy"]))
                picked_kind = "yellow"
            if best_p is not None:
                bw = float(best_p["bw"])
                if snap.target_hp_pct >= 25 and bw >= 18.0:
                    inferred_full = min(0.095 * w, bw / max(0.25, snap.target_hp_pct / 100.0))
                    self.combat_kill_full_w = max(self.combat_kill_full_w, inferred_full)
                true_cx = float(best_p["cx"])
                if 1 <= snap.target_hp_pct <= 95 and bw > 0.0:
                    if picked_kind == "combat_green":
                        est_full = max(self.combat_kill_full_w, 0.088 * w)
                    else:
                        est_full = (
                            self.combat_kill_full_w
                            if self.combat_kill_full_w > bw
                            else min(0.092 * w, bw / max(0.18, snap.target_hp_pct / 100.0))
                        )
                    shift_x = 0.5 * min(0.110 * w, max(0.0, est_full - bw))
                    true_cx = float(best_p["cx"]) + shift_x
                body_x = max(int(w * 0.14), min(int(w * 0.86), int(round(true_cx))))
                body_y = max(int(h * 0.34), min(int(h * 0.72), int(round(best_p["cy"] + h * 0.082))))
                self.combat_kill_screen_xy = (body_x, body_y)
                self.combat_kill_screen_kind = picked_kind
                self.combat_kill_screen_hdg = self.est_heading
                self.combat_kill_screen_pos = (snap.x, snap.y) if snap.has_coords else None
                self.combat_kill_screen_at = now
        adds = self._add_count(plates_cbt)
        if self.vision_first and self.mode == "quest":
            pull = self._pull_back(snap, frame, now, cmds, adds)
            if pull:
                return pull
        if (adds >= 2 and snap.target_hp_pct > 60 and snap.hp_pct < 55
                and now - self.last_add_retreat_at >= 1.6 and not self.pacing.pulled):
            self.last_add_retreat_at = now
            self.add_retreats += 1
            side = "E" if self.unstick_side > 0 else "Q"
            self._why("adds", True, act="脱战后退", n=adds, hp=snap.hp_pct, thp=snap.target_hp_pct,
                      n_retreat=self.add_retreats)
            cmds.append(Command(op="key_tap", key="S", hold_ms=520))
            if not (self.vision_first and self.mode == "quest"):
                cmds.append(Command(op="key_tap", key=side, hold_ms=340))
            cmds.append(self._cell(snap, CommandCell.STRIKE))
            self.next_action_at = now + 0.95
            return BotStep("COMBAT", f"身边{adds}只怪围攻且血量{snap.hp_pct}%，后退脱战避免继续堆怪", cmds,
                           tick_hint=0.06)
        if (adds >= 2 and snap.hp_pct < 55 and not snap.target_in_melee
                and self.vision_first and self.mode == "quest" and snap.target_on_me):
            # Do not immediately walk back into a pack after taking a retreat step.
            if now-self.last_add_retreat_at >= .95:
                cmds.append(Command(op="key_tap", key="S", hold_ms=400))
                self.last_add_retreat_at = now
            self.next_action_at = now+.5
            return BotStep("COMBAT", "低血量且多怪在侧，后撤等近战机会", cmds)
        if adds >= 2:
            self._why("adds", False, why="多怪在侧，禁止前压", n=adds, hp=snap.hp_pct,
                      thp=snap.target_hp_pct)

        if self.combat_last_thp is None or snap.target_hp_pct < self.combat_last_thp:
            self.combat_last_thp = snap.target_hp_pct
            self.combat_progress_at = now
            self.combat_facing_errs = 0
            self.combat_range_tries = 0
            self.combat_stalemates = 0

        if self._waiting_for_correction(snap):
            self.next_action_at = now+.14
            return BotStep("COMBAT","本次错误已修正，等待客户端刷新",cmds)
        if (self.vision_first and self.mode=="quest" and snap.target_on_me
                and not snap.target_in_melee
                and (self.defending_add or self.field_type in ("scarlet", "messenger")
                     or self.pacing.pulled or len(plates_cbt) > 1)):
            # A caster will not walk into melee. Its HP cannot measure
            # progress while we are closing, so don't run the evade rotation.
            self.combat_progress_at = now
            return self._close_on_attacker(snap,frame,now,cmds)
        self.attacker_nudged = False
        self.attacker_last_pos = self.attacker_cursor = None
        self.attacker_stuck = self.attacker_misses = 0
        if snap.err_facing and now - self.last_facing_turn_at > 0.35:
            self.last_facing_turn_at = now
            self.combat_facing_errs += 1
            # Turn #1 sweeps ~140 deg so a mob directly behind us (180 deg) lands squarely inside
            # the front melee arc in a single turn (~0.75 s) instead of falling short at 95 deg.
            # Turn #2+ combines a ~115 deg turn WITH a short S backstep so BOTH opposite-rear mobs
            # AND true hitbox overlaps are resolved in one shot (never pure S with zero turning!).
            if self.combat_facing_errs >= 2 and now - self.last_face_backstep_at >= 1.2:
                self.combat_facing_errs = 0
                self.last_face_backstep_at = now
                turn_ms = int(min(680, max(440, 115.0 / self.turn_rate_dps * 1000.0)))
                cmds.append(Command(op="key_tap", key="RIGHT", hold_ms=turn_ms))
                cmds.append(Command(op="key_tap", key="S", hold_ms=160))
                cmds.append(self._cell(snap, CommandCell.STRIKE))
                self.next_action_at = now + (turn_ms + 160) / 1000.0 + 0.08
                self._why("combat", True, act="转身+后撤对准", face_err=2, hold=turn_ms)
                return BotStep("COMBAT", "背对/贴身重叠，转身并后撤半步拉出正面再砍", cmds, tick_hint=0.06)
            turn_ms = int(min(820, max(540, 140.0 / self.turn_rate_dps * 1000.0)))
            cmds.append(Command(op="key_tap", key="RIGHT", hold_ms=turn_ms))
            cmds.append(self._cell(snap, CommandCell.STRIKE))
            self.next_action_at = now + turn_ms / 1000.0 + 0.08
            self._why("combat", True, act="转身对准", face_err=self.combat_facing_errs, hold=turn_ms)
            return BotStep("COMBAT", "面朝错误，立即大幅转身对准", cmds, tick_hint=0.06)

        # Fast follow-up after a facing turn: slow 2H weapons (3.5s swing) with 0 rage do not emit
        # a second UI_ERROR_MESSAGE until the next swing. If 1.75s passes after Turn #1 with zero
        # HP drop in melee range, sweep the remaining rear sector + short backstep immediately!
        if (
            self.combat_facing_errs >= 1
            and snap.target_in_melee
            and not snap.err_facing
            and now - self.last_facing_turn_at >= 1.75
            and self.combat_last_thp is not None
            and snap.target_hp_pct >= self.combat_last_thp
            and now - self.last_face_backstep_at >= 1.2
        ):
            self.last_facing_turn_at = now
            self.last_face_backstep_at = now
            self.combat_facing_errs = 0
            turn_ms = int(min(680, max(440, 115.0 / self.turn_rate_dps * 1000.0)))
            cmds.append(Command(op="key_tap", key="RIGHT", hold_ms=turn_ms))
            cmds.append(Command(op="key_tap", key="S", hold_ms=160))
            cmds.append(self._cell(snap, CommandCell.STRIKE))
            self.next_action_at = now + (turn_ms + 160) / 1000.0 + 0.08
            self._why("combat", True, act="补转对准", hold=turn_ms)
            return BotStep("COMBAT", "转身后目标仍未掉血，立即补转并微退对准", cmds, tick_hint=0.06)

        if now - self.combat_progress_at > 4.5:
            self.combat_progress_at = now
            self.combat_range_tries = 0
            self.combat_stalemates += 1
            if self.combat_stalemates >= 3:
                # Mob has taken zero damage for >13.5s (evading/glitched on terrain) -> disengage & retarget!
                self.combat_stalemates = 0
                side = "E" if self.unstick_side > 0 else "Q"
                self.unstick_side = -self.unstick_side
                cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                cmds.append(Command(op="key_tap", key="S", hold_ms=550))
                cmds.append(Command(op="key_tap", key=side, hold_ms=500))
                self.next_action_at = now + 1.15
                return BotStep("COMBAT", "目标13.5秒零掉血(疑似闪避/卡怪)，脱离重置并切目标", cmds, tick_hint=0.06)
            # Micro-adjust while keeping the swing cadence sane. 4.5s of zero HP movement means
            # we are not connecting: backstep + meaningful ~90 deg turn re-opens the swing arc.
            side = "E" if self.unstick_side > 0 else "Q"
            self.unstick_side = -self.unstick_side
            turn_ms = int(min(560, max(380, 95.0 / self.turn_rate_dps * 1000.0)))
            cmds.append(Command(op="key_tap", key="S", hold_ms=180))
            cmds.append(Command(op="key_tap", key="RIGHT", hold_ms=turn_ms))
            cmds.append(Command(op="key_tap", key=side, hold_ms=140))
            cmds.append(self._cell(snap, CommandCell.STRIKE))
            self.next_action_at = now + (turn_ms + 320) / 1000.0 + 0.08
            return BotStep("COMBAT", "目标血量停滞，后撤半步大幅换角度重攻", cmds, tick_hint=0.06)

        if (adds >= 2 or self.field_type in ("scarlet", "messenger") or self.pacing.pulled) and (
                snap.err_los or snap.err_range or not snap.target_in_melee):
            self._stop_walk(cmds)
            if not snap.target_on_me:
                cmds.append(self._select_enemy(snap))
            self.next_action_at = now + .4
            return BotStep("COMBAT", "防止引怪，原地等攻击者靠近，不追击", cmds)

        if snap.err_los:
            cmds.append(Command(op="key_tap", key="E", hold_ms=420))
            cmds.append(Command(op="key_tap", key="W", hold_ms=260))
            self.next_action_at = now + 0.70
            return BotStep("COMBAT", "目标卡视野，侧移(E)", cmds)

        if snap.err_range or (snap.v2_ready and not snap.target_in_melee):
            self.combat_range_tries += 1
            plates = detect_enemy_nameplates(frame)
            # Pure-keyboard melee closing (ZERO mouse right-click walking!):
            if plates and not snap.err_facing:
                nx, _ny, _, _ = min(plates, key=lambda p: abs(p[0] - w * 0.5))
                err_deg = ((nx - w * 0.5) / max(1.0, w * 0.5)) * 44.0
                if abs(err_deg) > 14.0:
                    tkey = "RIGHT" if err_deg > 0.0 else "LEFT"
                    hold = int(min(240, max(60, abs(err_deg) / self.turn_rate_dps * 720.0)))
                    cmds.append(Command(op="key_tap", key=tkey, hold_ms=hold))
                    cmds.append(Command(op="key_tap", key="W", hold_ms=260))
                    cmds.append(self._cell(snap, CommandCell.STRIKE))
                    self.next_action_at = now + hold / 1000.0 + 0.32
                    return BotStep("COMBAT", f"未进5码，键盘转向({err_deg:+.0f}°)并前压贴近敌人", cmds, tick_hint=0.06)
                cmds.append(Command(op="key_tap", key="W", hold_ms=300))
                cmds.append(self._cell(snap, CommandCell.STRIKE))
                self.next_action_at = now + 0.42
                self._why("combat", True, act="前压", rng=bool(snap.err_range), melee=False,
                          tries=self.combat_range_tries)
                return BotStep("COMBAT", "未进5码，键盘前压贴近敌人", cmds, tick_hint=0.06)
            if self.combat_range_tries % 2 == 1 and not snap.err_facing:
                cmds.append(Command(op="key_tap", key="W", hold_ms=280))
                cmds.append(self._cell(snap, CommandCell.STRIKE))
                self.next_action_at = now + 0.45
                return BotStep("COMBAT", "未进5码，短步前压贴近敌人", cmds, tick_hint=0.06)
            turn_ms = int(min(620, max(300, 90.0 / self.turn_rate_dps * 1000.0)))
            cmds.append(Command(op="key_tap", key="RIGHT", hold_ms=turn_ms))
            cmds.append(self._cell(snap, CommandCell.STRIKE))
            self.next_action_at = now + turn_ms / 1000.0 + 0.10
            return BotStep("COMBAT", "未进近战，原地转身对准敌人", cmds, tick_hint=0.06)

        if now - self.last_strike_at >= 0.62:
            self.last_strike_at = now
            cmds.append(self._cell(snap, CommandCell.STRIKE))
            self.next_action_at = now + 0.48
            self._why("combat", True, act="平砍", hp=snap.hp_pct, thp=snap.target_hp_pct,
                      melee=bool(snap.target_in_melee))
            return BotStep(
                "COMBAT",
                f"近战输出 (我方{snap.hp_pct}% / 目标{snap.target_hp_pct}%)",
                cmds,
                tick_hint=0.06,
            )
        return BotStep("COMBAT", "平砍中", cmds, tick_hint=0.06)

    def _loot_probe_points(
        self,
        frame: np.ndarray | None,
        w: int,
        h: int,
        *,
        snap: LampSnapshot | None = None,
        now: float | None = None,
    ) -> list[tuple[int, int]]:
        """Ordered mouse-hover probes for an unlooted corpse.

        1. Exact body center of the mob we just killed (tracked directly under its bright combat
           nameplate, heading-compensated) plus a tight +-3% micro-cross right on that corpse.
        2. Genuine high-blue white/gold loot sparkle clusters (within the melee neighborhood when
           the killed mob's screen spot is already known).
        3. Compact player-front feet ring, then fallback ground grid covering x 0.34-0.66,
           y 0.42-0.72 sorted from center-front outwards.
        """
        pts: list[tuple[int, int]] = []
        gap = max(24.0, 34.0 * (h / 960.0)) ** 2

        def _add(px: int, py: int, min_sq: float = gap) -> None:
            if not (int(w * 0.12) <= px <= int(w * 0.88) and int(h * 0.34) <= py <= int(h * 0.76)):
                return
            if any((px - qx) ** 2 + (py - qy) ** 2 <= min_sq for qx, qy in pts):
                return
            pts.append((px, py))

        # 1) Direct-to-killed-mob body center + tight local micro-cross (no wide screen sweeping!)
        kill_xy: tuple[int, int] | None = None
        if self.combat_kill_screen_xy is not None:
            fresh_age = (now is None) or (now - self.combat_kill_screen_at <= 25.0)
            same_spot = True
            if (
                snap is not None
                and snap.has_coords
                and self.combat_kill_screen_pos is not None
                and dist_yards(snap.x, snap.y, *self.combat_kill_screen_pos) > 5.0
            ):
                same_spot = False
            if fresh_age and same_spot:
                tx, ty = self.combat_kill_screen_xy
                if self.combat_kill_screen_hdg is not None and self.est_heading is not None:
                    dh = angle_diff_deg(self.est_heading, self.combat_kill_screen_hdg)
                    if abs(dh) <= 35.0:
                        tx = int(round(tx - (dh / 44.0) * (w * 0.5)))
                kill_xy = (tx, ty)
                micro_gap = max(14.0, 20.0 * (h / 960.0)) ** 2
                for dx_f, dy_f in (
                    (0.0, 0.0),
                    (0.0, 0.028),
                    (-0.024, 0.008),
                    (0.024, 0.008),
                    (0.0, -0.024),
                ):
                    _add(int(round(tx + w * dx_f)), int(round(ty + h * dy_f)), micro_gap)

        # 2) Pure-OpenCV corpse loot sparkles (floating pale-gold glow orbs + twinkling stars)
        sparkles = [
            (int(round(sx)), int(round(sy)))
            for sx, sy, _score in detect_loot_sparkle_clusters(frame, prev_frame=self.loot_prev_frame)
            if 0 <= int(round(sx)) < w and 0 <= int(round(sy)) < h
        ]
        far_sparkles: list[tuple[int, int]] = []
        if kill_xy is not None:
            near_r2 = (0.18 * w) ** 2
            for sx, sy in sparkles:
                if (sx - kill_xy[0]) ** 2 + (sy - kill_xy[1]) ** 2 <= near_r2:
                    _add(sx, sy)
                else:
                    far_sparkles.append((sx, sy))
        else:
            for sx, sy in sparkles[:2]:
                _add(sx, sy)

        # 3) Tight player-front feet ring (melee corpses right in front of the character)
        feet_ring = ((0.50, 0.54), (0.44, 0.57), (0.56, 0.57), (0.50, 0.59), (0.38, 0.58), (0.62, 0.58))
        for fx, fy in feet_ring:
            _add(int(round(w * fx)), int(round(h * fy)))
        if kill_xy is None:
            for sx, sy in sparkles[2:]:
                _add(sx, sy)
        else:
            for sx, sy in far_sparkles[:2]:
                _add(sx, sy)

        # 4) Outer ground fallback grid (only reached if tight probes didn't hover the corpse)
        grid: list[tuple[float, float]] = [
            (fx, fy) for fy in (0.42, 0.48, 0.54, 0.60, 0.66, 0.72)
            for fx in (0.34, 0.42, 0.50, 0.58, 0.66)
        ]
        grid.sort(key=lambda p: ((p[0] - 0.50) / 0.08) ** 2 + ((p[1] - 0.54) / 0.06) ** 2)
        for fx, fy in grid:
            _add(int(round(w * fx)), int(round(h * fy)))
            if len(pts) >= 34:
                break
        return pts

    def on_loot_mouse_moved(self, emitted_at: float) -> None:
        """Record the real wall-clock time AFTER mouse_move physically executed (pure screenshot sync)."""
        self.loot_move_emitted_at = emitted_at

    def _handle_loot(
        self,
        snap: LampSnapshot,
        now: float,
        w: int,
        h: int,
        *,
        frame: np.ndarray | None = None,
    ) -> BotStep:
        cmds: list[Command] = []
        self._stop_walk(cmds)
        # If OpenCV already sees the LootFrame popup open on screen, click each item inside it!
        if frame is not None and self.loot_popup_clicks < 6:
            popup_slots = detect_loot_popup_slots(frame)
            if popup_slots:
                sx, sy = popup_slots[self.loot_popup_clicks % len(popup_slots)]
                self.loot_popup_clicks += 1
                self.loot_clicked = True
                self.loot_clicked_at = now
                self.loot_until = max(self.loot_until, now + 1.60)
                cmds.append(Command(op="mouse_click", button="left", x=sx, y=sy))
                self.next_action_at = now + 0.35
                return BotStep(
                    "LOOT",
                    f"检测到拾取弹窗，左键点击弹窗物品({sx},{sy}) [{len(popup_slots)}格]",
                    cmds,
                )

        if self.loot_cursor is not None and not self.loot_clicked:
            if self.loot_move_emitted_at is not None:
                # `now` was captured BEFORE grab(); require >= 140 ms AFTER mouse_move physically
                # executed so the screenshot + VisorField paint is guaranteed to reflect THIS point
                # (never the previous probe!).
                hover_fresh = (now - self.loot_move_emitted_at) >= 0.14
            else:
                hover_fresh = (now - self.loot_move_at) >= 0.16

            if snap.hover_corpse and hover_fresh:
                self.loot_clicked = True
                self.loot_clicked_at = now
                self.loot_popup_clicks = 0
                self.loot_click_pos = (snap.x, snap.y) if snap.has_coords else None
                # When WoW Classic 1.14 autoLootDefault=1 is enabled, holding SHIFT *inverts* auto-loot
                # and suppresses auto-loot; use plain Right-Click instead! On 1.12.1 use Shift+Right-Click.
                if not snap.auto_loot:
                    cmds.append(Command(op="key_down", key="SHIFT"))
                cmds.append(
                    Command(
                        op="mouse_click",
                        button="right",
                        x=self.loot_cursor[0],
                        y=self.loot_cursor[1],
                    )
                )
                if not snap.auto_loot:
                    cmds.append(Command(op="key_up", key="SHIFT"))
                self.next_action_at = now + 0.45
                self.loot_until = now + 2.20
                bag_warn = ""
                if snap.free_bag_slots == 0:
                    bag_warn = "（警告：背包已满0空位，仅可拾取可堆叠任务品/金币）"
                    if now - self.last_bag_full_warn_at >= 60.0:
                        self.last_bag_full_warn_at = now
                        self.vision_events.append(dict(event="bag_full_loot_warning", free_bag_slots=0, kills=self.kills))
                act = "右键自动拾取" if snap.auto_loot else "Shift+右键打开/拾取"
                return BotStep("LOOT", f"悬停确认尸体，{act}{bag_warn}", cmds)

            if not hover_fresh:
                # Hold cursor STILL on the current probe until a fresh screenshot confirms this spot:
                # NEVER move off the corpse to Probe N+1 before Probe N has been observed, or a
                # delayed hover_corpse=True from Probe N will right-click empty grass at Probe N+1!
                if frame is not None and self.loot_prev_frame is None:
                    self.loot_prev_frame = frame
                return BotStep("LOOT", "等待悬停结果刷新", cmds, tick_hint=0.05)

            # Live multi-frame temporal twinkle rescan: if a fresh twinkling loot sparkle just
            # pulsed into view in the screenshot while standing still, inject it right at the front!
            if frame is not None and self.loot_prev_frame is not None and self.loot_probe_pts is not None:
                live_sp = detect_loot_sparkle_clusters(frame, prev_frame=self.loot_prev_frame)
                self.loot_prev_frame = frame
                if live_sp:
                    sx, sy, _sc = live_sp[0]
                    cand = (int(round(sx)), int(round(sy)))
                    rem = self.loot_probe_pts[self.loot_idx :]
                    seen_pts = self.loot_probe_pts[: self.loot_idx]
                    min_sq = max(24.0, 34.0 * (h / 960.0)) ** 2
                    if (
                        int(w * 0.14) <= cand[0] <= int(w * 0.86)
                        and int(h * 0.34) <= cand[1] <= int(h * 0.76)
                        and not any((cand[0] - qx) ** 2 + (cand[1] - qy) ** 2 <= min_sq for qx, qy in seen_pts)
                        and not any((cand[0] - qx) ** 2 + (cand[1] - qy) ** 2 <= min_sq for qx, qy in rem[:2])
                    ):
                        self.loot_probe_pts.insert(self.loot_idx, cand)

        # Wait cleanly after clicking corpse so Click-to-Move can finish walking 2-4 yd to open LootFrame!
        if self.loot_clicked:
            moved = (
                dist_yards(self.loot_click_pos[0], self.loot_click_pos[1], snap.x, snap.y)
                if (self.loot_click_pos is not None and snap.has_coords)
                else 0.0
            )
            if snap.has_coords:
                self.loot_click_pos = (snap.x, snap.y)
            since_click = now - self.loot_clicked_at
            min_wait = 1.05 if snap.auto_loot else 0.80
            if now < self.loot_until and (since_click < min_wait or moved >= 0.4):
                return BotStep("LOOT", "等待走近尸体并完成拾取", cmds, tick_hint=0.12)

        if self.loot_probe_pts is None:
            self.loot_probe_pts = self._loot_probe_points(frame, w, h, snap=snap, now=now)
            if frame is not None:
                self.loot_prev_frame = frame
            # Keep the longer sweep for healthy pulls. When recovery is due,
            # limit blind probing to four seconds; confirmed loot has its own timers.
            needs_rest = self.resting or snap.hp_pct < self.rest_low_hp
            self.loot_until = max(self.loot_until, now + (4.0 if needs_rest else 4.8))
        points = self.loot_probe_pts
        if not self.loot_clicked and self.loot_idx < len(points):
            px, py = points[self.loot_idx]
            self.loot_idx += 1
            self.loot_cursor = (px, py)
            self.loot_move_at = now
            self.loot_move_emitted_at = None
            cmds.append(Command(op="mouse_move", x=px, y=py))
            self.next_action_at = now + 0.06
            return BotStep("LOOT", f"扫尸探测 ({self.loot_idx}/{len(points)})", cmds, tick_hint=0.05)

        if self.loot_clicked:
            # Just looted a corpse -> check bags for any white/green weapon or armor upgrade
            cmds.append(self._cell(snap, CommandCell.EQUIP_UPGRADE))
        self.loot_until = 0.0
        self.loot_probe_pts = None
        self.loot_cursor = None
        self.loot_move_emitted_at = None
        self.loot_prev_frame = None
        self.combat_kill_screen_xy = None
        self.combat_kill_screen_kind = ""
        self.combat_kill_full_w = 0.0
        cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
        self.next_action_at = now + 0.25
        full_tag = " [背包0空位]" if snap.free_bag_slots == 0 else ""
        return BotStep("LOOT", f"结束拾取 (累计击杀 {self.kills}){full_tag}", cmds)

    def _ghost_step(self, snap, frame, now, cmds):
        pos = (snap.x, snap.y)
        target = self.death_pos
        recovery = self.ghost_progress
        # The corpse dialog may become clickable long after the last approach.
        # Only rearm on a new ready edge, never on every frozen frame.
        if snap.recovery_state == 2 and not self.rez_ready_seen:
            self.rez_ready_seen = True
            if recovery:
                recovery.paused = None
            self.rez_attempts = 0
        elif snap.recovery_state in (0, 1):
            self.rez_ready_seen = False
        if recovery and recovery.paused:
            changed = (self.quest_route and
                       dist_yards(self.quest_route[-1].x, self.quest_route[-1].y, *target) > 4)
            retry = (not self.rez_attempts and self.ghost_replans < 2
                     and now-recovery.paused_at >= 35)
            if not changed and not retry and dist_yards(*pos, *recovery.paused) < 6:
                self._stop_walk(cmds)
                return BotStep("CORPSE_RUN", "跑尸无进展，暂停输入，位置改变后重算", cmds, tick_hint=.6)
            if retry and not changed:
                self.ghost_replans += 1
                self.vision_events.append(dict(event="corpse_replan", attempt=self.ghost_replans,
                                               pos=list(pos), goal=list(target)))
            else:
                self.ghost_replans = 0
            recovery = None
        if (not recovery or not self.quest_route or
                dist_yards(self.quest_route[-1].x, self.quest_route[-1].y, *target) > 4):
            self.quest_route = ghost_route(snap.zone_hash, pos, target,
                                           east_gate=self.grid.passages.get("deathknell_east"))
            self.ghost_progress = recovery = GhostProgress(now, now, reverse=self.ghost_replans==1)
            self.ghost_pin_pos, self.ghost_pin_at = None, -100.0
            self.ghost_vis_streak = 0
            self.last_gps_pos = self.last_gps_heading = None
            self.rez_attempts = 0
            self.vision_events.append(dict(event="corpse_route", pos=list(pos), goal=list(target),
                points=[[p.x,p.y] for p in self.quest_route]))
        while len(self.quest_route) > 1:
            point = self.quest_route[0]
            radius = 1.65 if point.tag == "ghost_east" and point.x < 33 else 4
            if dist_yards(*pos, point.x, point.y) > radius:
                break
            if (point.tag == "ghost_east" and 33.15 <= pos[0] <= 33.4
                    and 65.99 <= pos[1] <= 66.32):
                self.grid.passages["deathknell_east"] = (33.28, pos[1])
                self.grid.dirty = True
                self.vision_events.append(dict(event="east_crossed", pos=list(pos)))
            self.quest_route.pop(0)
            self.ghost_replans = 0
            self.ghost_progress = recovery = GhostProgress(now, now)
            self.ghost_pin_pos, self.ghost_pin_at = None, -100.0
            self.ghost_vis_streak = 0
        distance = dist_yards(*pos, *target)
        # Reposition while still a ghost, when walking away from the tents
        # cannot body-pull a pack. Bound this detour even if the edge is blocked.
        edge = None
        if (snap.zone_hash == 32560 and 36.2 <= target[0] <= 38 and 67.2 <= target[1] <= 69.5
                and distance <= 22 and snap.recovery_state in (1, 2) and self.rez_attempts == 0):
            if self.rez_edge_until is None:
                self.rez_edge_until = now + 6
            if now < self.rez_edge_until and snap.x > target[0] - .30:
                edge = (target[0] - .39, target[1])
        if edge is None and distance <= 22 and snap.recovery_state == 1:
            self._stop_walk(cmds)
            recovery.started = recovery.improved = now
            return BotStep("CORPSE_RUN", "复活倒计时中，等待接受按钮可用", cmds, tick_hint=.5)
        # Reserve the second unconfirmed probe for a closer position. A real
        # enabled prompt takes precedence over the estimated corpse distance.
        if edge is None and (snap.recovery_state == 2 or distance <= (7 if self.rez_attempts else 22)):
            self._stop_walk(cmds)
            rez = self.effects["resurrect"]
            # Keep the route's stable destination, not noisy frame-by-frame corpse coordinates.
            corpse = self.quest_route[-1]
            rez.observe((self.deaths, snap.zone_hash, corpse.x, corpse.y), self.vision_events, "resurrect")
            if not rez.request(now, self.vision_events, "resurrect", evidence=snap.recovery_state == 2):
                reason = "复活未确认，等待按钮可用或存活信号" if rez.blocked else "等待复活结果"
                return BotStep("WAIT", reason, cmds, tick_hint=.5,
                               recovery="resurrect" if rez.blocked else None)
            self.rez_attempts = rez.attempts
            cmds.append(self._cell(snap, CommandCell.RELEASE_OR_REZ))
            self.next_action_at = now + 2
            return BotStep("CORPSE_RUN", f"距尸体 {distance:.1f} 码，尝试复活并等待确认", cmds)
        point = self.quest_route[0]
        goal = edge or (point.x, point.y)
        heading = self._heading(frame, now)
        if heading is None:
            self._stop_walk(cmds)
            self.ghost_pin_pos = None
            return BotStep("CORPSE_RUN", "跑尸等待朝向", cmds)

        # 1) Look before touching: live fused scan (OpenCV + Depth 3D + Optical Flow 3D + Minimap 2D)
        #    sees walls/fences/Spirit Healer ahead and commits a sustained lateral sidestep anchored
        #    to the base `goal` (NEVER chaining off a dying `recovery.via`!) BEFORE grinding into it.
        vis_step = self._ghost_visual_avoid(
            frame=frame, pos=pos, goal=goal, heading=heading, now=now,
            cmds=cmds, recovery=recovery, distance=distance,
        )
        if vis_step is not None:
            return vis_step

        # 2) Fast physical block: W held, aligned, yet the last 0.6 s (~3 ticks) moved < 1.2 yd.
        pin_step = self._ghost_fast_pin(
            pos=pos, goal=goal, heading=heading, now=now, cmds=cmds,
            recovery=recovery, distance=distance,
        )
        if pin_step is not None:
            return pin_step

        previous = recovery.failures
        aim = recovery.aim(pos, goal, now)
        if aim is None:
            self._stop_walk(cmds)
            self.vision_events.append(dict(event="corpse_stalled", pos=list(pos), goal=list(goal),
                                           distance=distance, elapsed=now-recovery.started))
            return BotStep("CORPSE_RUN", "跑尸持续受阻，停止原地绕圈", cmds)
        if previous != recovery.failures:
            self.vision_events.append(dict(event="corpse_bypass", pos=list(pos), via=list(aim),
                                           attempt=recovery.failures))
        delta = angle_diff_deg(heading, bearing_yards_deg(*pos, *aim))
        label = ("复活前先到营地西侧" if edge else "跑尸") + f" · 途经({aim[0]:.2f},{aim[1]:.2f}) 距尸体{distance:.1f}码"
        if abs(delta) > (15 if self.w_held else 11):
            self._stop_walk(cmds)
            hold = int(max(55, min(600, abs(delta)*965/self.turn_rate_dps)))
            issued = self._turn(cmds, "RIGHT" if delta > 0 else "LEFT", hold,
                                now=now, before_heading=heading)
            self.next_action_at = self._after_turn(now, hold, .18, issued)
            return BotStep("CORPSE_RUN", label + f" 转向{delta:+.0f}°", cmds)
        self._ensure_walk(cmds, now)
        return BotStep("CORPSE_RUN", label + " 保持前进", cmds, tick_hint=.12)

    def _ghost_visual_avoid(
        self, *, frame, pos, goal, heading, now, cmds, recovery, distance: float = 0.0
    ) -> BotStep | None:
        """Ghost-run look-ahead: fused A+B+C scan steers early and follows walls without ping-pong.

        Fixes from 2026-12-19 runs (`537928` & `233596`):
          - Always anchor `via` off `goal` (never chaining off an expiring `recovery.via`).
          - Size `hold_s` as `turn_s + walk_s` so the turn itself cannot consume the whole detour
            and snap the ghost straight back (-139 deg) into the same fence.
          - Feed scans into `passmap` and preserve `ghost_pin_pos` so a stuck wall cannot starve
            the fast physical pin watchdog or exceed the 36 s no-progress pause.
        """
        # Track real progress & enforce the 36 s no-progress pause even when visual avoids keep firing
        if distance and distance < recovery.best - 2.0:
            recovery.best, recovery.improved = distance, now
            recovery.fast_fails = 0
            self.ghost_vis_side = 0
        if recovery.via is not None and now - recovery.improved >= 36.0:
            self._stop_walk(cmds)
            self.ghost_pin_pos = None
            recovery.paused = pos
            recovery.paused_at = now
            self.vision_events.append(dict(
                event="corpse_stalled", pos=list(pos), goal=list(goal), distance=distance,
                elapsed=now - recovery.started, cause="visual_loop",
            ))
            return BotStep("CORPSE_RUN", "跑尸持续受阻，停止原地绕圈", cmds, tick_hint=.6)
        if frame is None or now < self.ghost_vis_cooldown_until:
            return None
        # Do not re-interrupt a sidestep that is still in flight; re-scan only after turning + brief walk.
        if recovery.via is not None and now < recovery.via_until - 0.35:
            return None
        rel_goal = angle_diff_deg(heading, bearing_yards_deg(*pos, *goal))
        prefer_side = self.ghost_vis_side if now < self.ghost_vis_until else 0
        scan = self._scan_corridor(frame, desired_rel_deg=rel_goal, prefer_side=prefer_side)
        self.last_visual_scan = scan
        self.last_visual_scan_at = now
        if not scan.valid:
            self.ghost_vis_streak = 0
            return None
        self.passmap.observe(heading, SECTOR_ANGLES_DEG, scan.sector_risks, now)
        flow_hit_now = bool(
            self.last_flow_scan is not None
            and self.last_flow_scan.valid
            and 0.0 <= now - self.last_flow_at <= 0.35
            and (self.last_flow_scan.wall_contact or self.last_flow_scan.contact_streak >= 2)
        )
        if not scan.center_blocked or self._moving_on_slope(scan):
            # Early gentle curve around distant fences (risk 0.48..0.62) while keeping W held
            if (
                self.w_held
                and not scan.dead_end
                and scan.center_risk >= 0.48
                and scan.slope_continuity < 0.50
                and scan.best_sector_risk <= scan.center_risk - 0.22
                and abs(scan.best_steer_deg) >= 18.0
                and recovery.via is None
            ):
                early_deg = max(-28.0, min(28.0, float(scan.best_steer_deg) * 0.7))
                if not prefer_side or early_deg * prefer_side >= 0.0:
                    tkey = "RIGHT" if early_deg > 0.0 else "LEFT"
                    dir_zh = "右" if early_deg > 0.0 else "左"
                    hold = int(min(180, max(60, abs(early_deg) / self.turn_rate_dps * 700.0)))
                    self.ghost_vis_side = 1 if early_deg > 0.0 else -1
                    self.ghost_vis_until = max(self.ghost_vis_until, now + 2.5)
                    self.ghost_vis_cooldown_until = now + 0.45
                    self._ensure_walk(cmds, now)
                    issued = self._turn(cmds, tkey, hold, now=now, before_heading=heading)
                    self.next_action_at = self._after_turn(now, hold, .12, issued)
                    return BotStep(
                        "CORPSE_RUN",
                        f"跑尸 · 提前预判障碍({scan.center_risk:.2f})，边走向{dir_zh}预偏{abs(early_deg):.0f}°绕开",
                        cmds,
                        tick_hint=.10,
                    )
            self.ghost_vis_streak = 0
            if now >= self.ghost_vis_until:
                self.ghost_vis_side = 0
            return None
        self.ghost_vis_streak += 1
        # React on the FIRST frame for full-width dead ends, very close walls, or live flow wall contact;
        # keep 2-frame debounce for partial obstacles (`~0.4 s`).
        need = 1 if (
            (scan.dead_end and scan.center_risk >= 0.72)
            or scan.center_risk >= 0.88
            or flow_hit_now
        ) else 2
        if self.ghost_vis_streak < need:
            return None
        self.ghost_vis_streak = 0
        self.passmap.mark(heading, now, blocked=True, weight=0.6 if scan.dead_end else 0.35)
        steer = float(scan.best_steer_deg)
        if abs(steer) < 8.0:
            steer = -34.0 if scan.left_risk <= scan.right_risk else 34.0
        side = 1 if steer > 0.0 else -1
        # Sticky wall-follow side commitment: when facing another dead-end fence while a side
        # commitment is still active, keep skirting the SAME way unless passmap clearly favors flipping.
        if scan.dead_end and prefer_side and side != prefer_side:
            cur_open = self.passmap.openness((heading + 85.0 * side) % 360.0, now)
            pref_open = self.passmap.openness((heading + 85.0 * prefer_side) % 360.0, now)
            if cur_open < pref_open + 0.25:
                side = prefer_side
                steer = abs(steer) * side
        offset = max(62.0, min(92.0, abs(steer) + 30.0)) * side
        angle_rad = math.radians(bearing_yards_deg(*pos, *goal) + offset)
        est_delta = abs(angle_diff_deg(heading, math.degrees(angle_rad) % 360.0))
        turn_hold_ms = int(max(55, min(620, est_delta * 965.0 / self.turn_rate_dps)))
        back_s = 0.42 if scan.need_backstep else 0.0
        walk_s = 2.6 if scan.dead_end else 2.0
        total_hold_s = back_s + turn_hold_ms / 1000.0 + 0.16 + walk_s
        reach_yd = 12.0 if scan.dead_end else 10.0
        via = recovery.nudge(pos, goal, now, offset_deg=offset, reach_yd=reach_yd, hold_s=total_hold_s)
        self.ghost_vis_side = side
        self.ghost_vis_until = max(self.ghost_vis_until, now + max(6.5, total_hold_s + 2.0))
        self.ghost_vis_cooldown_until = now + back_s + turn_hold_ms / 1000.0 + 0.35
        self.vision_events.append(dict(
            event="corpse_vis_bypass", pos=list(pos), via=list(via), side=side,
            steer=round(steer, 1), center=round(scan.center_risk, 2),
            left=round(scan.left_risk, 2), right=round(scan.right_risk, 2),
            dead_end=bool(scan.dead_end), backstep=bool(scan.need_backstep),
        ))
        self._stop_walk(cmds)
        if scan.need_backstep:
            cmds.append(Command(op="key_tap", key="s", hold_ms=420))
        delta = angle_diff_deg(heading, bearing_yards_deg(*pos, *via))
        hold = int(max(55, min(620, abs(delta) * 965.0 / self.turn_rate_dps)))
        issued = self._turn(cmds, "RIGHT" if delta > 0 else "LEFT", hold,
                            now=now, before_heading=heading)
        self.next_action_at = self._after_turn(now, hold, .16 + back_s, issued)
        dir_zh = "右" if delta > 0 else "左"
        kind = "满屏障" if scan.dead_end else "阻挡"
        back_tag = "·后退两步再转" if scan.need_backstep else ""
        return BotStep(
            "CORPSE_RUN",
            f"跑尸 · 前方{kind}{back_tag}(中{scan.center_risk:.2f}/左{scan.left_risk:.2f}/右{scan.right_risk:.2f})"
            f" 提前向{dir_zh}绕行 {abs(delta):.0f}°",
            cmds,
            tick_hint=.10,
        )

    def _ghost_fast_pin(
        self, *, pos, goal, heading, now, cmds, recovery, distance
    ) -> BotStep | None:
        """Ghost-run fast block: W held & aligned but < 1.2 yd in the last 0.6 s (~3 ticks) -> stop & turn now."""
        aim = recovery.via or goal
        turn_tol = 15.0 if self.w_held else 11.0
        aligned = abs(angle_diff_deg(heading, bearing_yards_deg(*pos, *aim))) <= turn_tol
        if not (self.w_held and aligned):
            self.ghost_pin_pos, self.ghost_pin_at = None, -100.0
            return None
        if self.ghost_pin_pos is None:
            self.ghost_pin_pos, self.ghost_pin_at = pos, now
            return None
        elapsed = now - self.ghost_pin_at
        if elapsed < GHOST_PIN_WINDOW_S:
            return None
        moved = dist_yards(self.ghost_pin_pos[0], self.ghost_pin_pos[1], pos[0], pos[1])
        self.ghost_pin_pos, self.ghost_pin_at = pos, now
        if moved >= GHOST_PIN_MIN_YD:
            recovery.fast_fails = 0
            return None
        self.passmap.mark(heading, now, blocked=True, weight=1.0)
        if recovery.fast_fails + 1 >= GHOST_PIN_MAX_FAILS:
            self._stop_walk(cmds)
            self.ghost_pin_pos = None
            recovery.paused = pos
            recovery.paused_at = now
            self.vision_events.append(dict(
                event="corpse_stalled", pos=list(pos), goal=list(goal), distance=distance,
                elapsed=now - recovery.started, cause="pin",
            ))
            return BotStep("CORPSE_RUN", "跑尸连续受阻，停止原地绕圈", cmds, tick_hint=.6)
        side = self.ghost_vis_side if now < self.ghost_vis_until and self.ghost_vis_side else (
            1 if recovery.fast_fails % 2 == 0 else -1
        ) * (-1 if recovery.reverse else 1)
        offset = 80.0 * side
        via = recovery.nudge(pos, goal, now, offset_deg=offset, reach_yd=10.0, hold_s=2.4)
        self.ghost_vis_side = side
        self.ghost_vis_until = max(self.ghost_vis_until, now + 5.0)
        self.vision_events.append(dict(
            event="corpse_pin", pos=list(pos), via=list(via), moved=round(moved, 2),
            window=round(elapsed, 2), attempt=recovery.failures,
        ))
        self.vision_events.append(dict(event="corpse_bypass", pos=list(pos), via=list(via),
                                       attempt=recovery.failures))
        self._stop_walk(cmds)
        delta = angle_diff_deg(heading, bearing_yards_deg(*pos, *via))
        hold = int(max(55, min(620, abs(delta) * 965.0 / self.turn_rate_dps)))
        issued = self._turn(cmds, "RIGHT" if delta > 0 else "LEFT", hold,
                            now=now, before_heading=heading)
        self.next_action_at = self._after_turn(now, hold, .16, issued)
        dir_zh = "右" if delta > 0 else "左"
        return BotStep(
            "CORPSE_RUN",
            f"跑尸 · {elapsed:.1f}秒位移仅{moved:.1f}码，立即向{dir_zh}绕行 {abs(delta):.0f}°",
            cmds,
            tick_hint=.10,
        )

    def _handle_death(self, snap: LampSnapshot, frame: np.ndarray, now: float) -> BotStep:
        cmds: list[Command] = []
        if not self.was_dead_or_ghost:
            self._stop_walk(cmds)
            self._end_scene_trial()
            if self.combat_target_fp is not None:
                self.visual_memory.remember_mob(
                    self.combat_target_fp, died=True, zone_hash=snap.zone_hash, now=now
                )
                self.combat_target_fp = None
                self.combat_mob_tag = ""
            if self.vision_first and self.mode == "quest":
                self.quest_route.clear()
                self.local_subpath.clear()
                self.quest_travel = QuestTravel()
                self.terrain.cancel()
                self.spider_trail = SpiderTrail()
                self.indoor_trail = IndoorTrail()
                self.indoor_search = False
                self.indoor_slam.reset()
                self._end_tab_scan()
                self.field_attempts.reset_attack()
                self.engage_started_at = self.committed_until = 0
                self.combat_last_thp = None
                self.ghost_progress = None
                self.ghost_replans = 0
                self.ghost_pin_pos, self.ghost_pin_at = None, -100.0
                self.ghost_vis_streak = 0
                self.ghost_vis_until = 0.0
                self.ghost_vis_cooldown_until = 0.0
            self.rez_ready_seen = False
            self.rez_edge_until = None
            self.repair_active = False
            self.camp = CampWatch()
            self.sweep = CampSweep()
            self.was_dead_or_ghost = True
            self.deaths += 1
            self.was_in_combat = False
            self.loot_until = 0.0
            self.loot_cursor = self.loot_probe_pts = self.loot_prev_frame = None
            self.loot_click_pos = self.loot_move_emitted_at = None
            self.loot_clicked = False
            self.combat_kill_screen_xy = self.combat_kill_screen_pos = None
            self.last_combat_kill_pos = self.last_combat_credits = None
            self.last_combat_kill_at = self.last_combat_kill_tick_at = -1e9
            self.unmapped_key = None
            self.post_kill_sweep_until = 0.
            self.attacker_cursor = self.attacker_last_pos = None
            self.retarget_pending = self.next_attacker = self.defending_add = False
            self.box_search = BoxSearch()
            self._reset_quest_probe()
            self.coach.invalidate_observations()
            self.coach_active_recipe = self.coach_active_anomaly = self.coach_baseline = None
            self.corpse_path = []
            self.rez_attempts = 0
            if snap.has_corpse_coords:
                self.death_pos = (snap.corpse_x, snap.corpse_y)
            elif self.last_alive_pos is not None:
                self.death_pos = self.last_alive_pos
            elif snap.player_dead and snap.has_coords:
                self.death_pos = (snap.x, snap.y)
            else:
                self.death_pos = None
            if self.death_pos and self.mode == "quest" and self.vision_first:
                self.yields.danger(snap.zone_hash,self.death_pos,now,snap.level,True)
                risk = self.yields.risk(snap.zone_hash,self.death_pos,now,snap.level)
                self.vision_events.append(dict(event="death_risk",pos=self.death_pos,risk=round(risk,2)))
                if self.field_type in HUNT_SPOTS and self.field_index is not None:
                    key = self.yields.key(snap,self.field_type,self.field_index)
                    if key in self.yields.samples:
                        self.yields.samples[key].deaths += 1
                    self.field_index = None

        if snap.player_ghost and snap.has_corpse_coords:
            self.death_pos = (snap.corpse_x, snap.corpse_y)

        if snap.player_dead:
            self._stop_walk(cmds)
            if self.vision_first and self.mode == "quest":
                if self.rez_attempts >= 4:
                    return BotStep("DEAD", "释放灵魂未确认，停止重复点击", cmds, tick_hint=.6)
                self.rez_attempts += 1
            cmds.append(self._cell(snap, CommandCell.RELEASE_OR_REZ))
            self.next_action_at = now + 1.5
            return BotStep("DEAD", "角色阵亡，释放灵魂", cmds)

        if self.death_pos is not None and snap.has_coords:
            if self.vision_first and self.mode == "quest":
                return self._ghost_step(snap, frame, now, cmds)
            tx, ty = self.death_pos
            dist = dist_yards(snap.x, snap.y, tx, ty)
            if dist <= 36 or snap.recovery_state == 2 or self.ghost_progress is not None:
                # Leave the graph for the final approach. The map scales differ
                # along X and Y, so a circular radius in map units is unsafe.
                return self._ghost_step(snap, frame, now, cmds)
            if not self.corpse_path:
                self.corpse_path = self.graph.plan_to_pos(snap.x, snap.y, tx, ty, avoid_nodes=self.blocked_graph_nodes)
                # Append exact corpse point at the end
                self.corpse_path.append(NavNode(id=-1, x=tx, y=ty, kind="road"))
            return self._follow_path(
                self.corpse_path,
                snap,
                frame,
                now,
                state="CORPSE_RUN",
                label=f"沿路网跑尸->({tx:.1f},{ty:.1f})",
                arrive_radius=0.50,
            )

        self._stop_walk(cmds)
        return BotStep("CORPSE_RUN", "位置不完整，停步等待尸体坐标", cmds, tick_hint=.4)

    def _blacklist_sig(
        self,
        sig: tuple[float, float, float | None, int, int],
        now: float,
        *,
        ttl: float = 60.0,
    ) -> None:
        px, py, bearing, cx, cy = sig
        self.quest_blacklist = [e for e in self.quest_blacklist if e[0] > now]
        self.quest_blacklist.append((now + ttl, px, py, bearing, cx, cy))
        # If the exact same screen pixel (e.g. glare / addon icon / UI artifact) fails twice,
        # permanently mask that screen spot for the session regardless of player heading!
        if any(abs(cx - rx) <= 24 and abs(cy - ry) <= 24 for rx, ry in self.quest_screen_rejects):
            if not any(abs(cx - ix) <= 24 and abs(cy - iy) <= 24 for ix, iy in self.quest_screen_ignores):
                self.quest_screen_ignores.append((cx, cy))
        else:
            self.quest_screen_rejects.append((cx, cy))

    def _marker_sig(
        self, marker: QuestMarker, snap: LampSnapshot, heading: float | None, w: int
    ) -> tuple[float, float, float | None, int, int]:
        est_bearing: float | None = None
        if heading is not None and w > 0:
            est_bearing = (heading + (marker.cx - w * 0.5) / float(w) * 62.0) % 360.0
        return (snap.x, snap.y, est_bearing, marker.cx, marker.cy)

    def _is_marker_blacklisted(
        self,
        marker: QuestMarker,
        snap: LampSnapshot,
        heading: float | None,
        w: int,
        now: float,
    ) -> bool:
        if any(abs(marker.cx - ix) <= 26 and abs(marker.cy - iy) <= 26 for ix, iy in self.quest_screen_ignores):
            return True
        self.quest_blacklist = [e for e in self.quest_blacklist if e[0] > now]
        est_bearing: float | None = None
        if heading is not None and w > 0:
            est_bearing = (heading + (marker.cx - w * 0.5) / float(w) * 62.0) % 360.0
        for _, bx, by, b_deg, bcx, bcy in self.quest_blacklist:
            dist_yd = dist_yards(snap.x, snap.y, bx, by) if snap.has_coords else 0.0
            if est_bearing is not None and b_deg is not None:
                if dist_yd <= 15.0 and abs(angle_diff_deg(est_bearing, b_deg)) <= 14.0:
                    return True
            elif dist_yd <= 10.0 and abs(marker.cx - bcx) <= 75 and abs(marker.cy - bcy) <= 75:
                return True
        return False

    def _visible_quest_markers(
        self, frame: np.ndarray, snap: LampSnapshot, now: float, w: int
    ) -> list[QuestMarker]:
        # Don't chase new '!' when quest log is full unless we have a turn-in '?'
        if snap.quest_count >= 20 and not snap.any_quest_complete:
            return []
        heading = self._heading(frame, now)
        # Staggered CV frequency (tibiaeye pattern): run every tick while actively probing/staying,
        # otherwise throttle to ~3.5Hz during normal patrol to save J1900 CPU.
        fast_mode = self.quest_active_marker is not None or now < self.quest_stay_until
        if fast_mode or (now - self.quest_scan_at >= 0.28):
            self.quest_scan_cache = detect_quest_markers(frame)
            self.quest_scan_at = now
            if self.quest_scan_cache:
                self.last_real_marker_at = now
        return [m for m in self.quest_scan_cache if not self._is_marker_blacklisted(m, snap, heading, w, now)]

    def _reset_quest_probe(self) -> None:
        self.quest_active_marker = None
        self.quest_probe_idx = 0
        self.quest_probe_pt = None
        self.quest_approach_tries = 0
        self.quest_approach_prev_bh = 0

    def _interact_with_marker(
        self,
        marker: QuestMarker,
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        w: int,
        h: int,
        total_markers: int,
    ) -> BotStep:
        cmds: list[Command] = []
        self._stop_walk(cmds)
        heading = self._heading(frame, now)

        # Keep probe state if still tracking the same visual marker
        # (preserve quest_approach_tries for 2.5s after a walk-closer step so camera shift never resets 1/2 forever!)
        shifted = (
            self.quest_active_marker is None
            or abs(marker.cx - self.quest_active_marker.cx) > max(48, marker.bw * 4)
            or abs(marker.cy - self.quest_active_marker.cy) > max(48, marker.bh * 3)
        )
        if shifted:
            self.quest_active_marker = marker
            self.quest_probe_idx = 0
            self.quest_probe_pt = None
            if now - self.quest_last_approach_at > 2.5:
                self.quest_approach_tries = 0
        else:
            self.quest_active_marker = marker

        # 1) If the previous targeted hover directly under this '!'/'?' confirmed a friendly NPC -> RIGHT-CLICK!
        if snap.hover_friendly and self.quest_probe_pt is not None:
            if self.active_turnin in TURNINS and snap.hover_npc != TURNINS[self.active_turnin][1]:
                self.quest_blacklist.append((now + 4.0, *self._marker_sig(marker, snap, heading, w)))
                self._reset_quest_probe()
                return BotStep("QUEST_NPC", "黄标下的NPC未匹配当前交付人，继续寻找", cmds)
            px, py = self.quest_probe_pt
            self.quest_clicked_sig = self._marker_sig(marker, snap, heading, w)
            self.quest_wait_dialog_until = now + 4.0
            self._reset_quest_probe()
            cmds.append(Command(op="mouse_click", button="right", x=px, y=py))
            self.next_action_at = now + 0.55
            return BotStep(
                "QUEST_NPC",
                f"锁定黄标任务NPC({px},{py})，右键自动跑近交接 (视野共{total_markers}个标记)",
                cmds,
            )

        # 2) If the marker is near the far left/right edge of FOV, turn gently to center it first
        dx_frac = (marker.cx - w * 0.5) / max(1.0, float(w))
        if abs(dx_frac) > 0.34:
            self.quest_probe_idx = 0
            self.quest_probe_pt = None
            key = "RIGHT" if dx_frac > 0 else "LEFT"
            hold = int(min(260, max(90, abs(dx_frac) * 520.0)))
            cmds.append(Command(op="key_tap", key=key, hold_ms=hold))
            self.next_action_at = now + hold / 1000.0 + 0.14
            return BotStep("QUEST_NPC", f"转向居中黄标任务NPC ({marker.cx},{marker.cy})", cmds)

        # 3) Probe ONLY 4 vertical points directly underneath this golden '!'/'?' (NEVER sweep random NPCs!)
        probe_mults = (1.2, 2.0, 3.0, 4.2)
        if self.quest_probe_idx < len(probe_mults):
            mult = probe_mults[self.quest_probe_idx]
            self.quest_probe_idx += 1
            px = marker.cx
            py = min(int(h * 0.84), marker.bottom + max(16, int(round(marker.bh * mult))))
            self.quest_probe_pt = (px, py)
            cmds.append(Command(op="mouse_move", x=px, y=py))
            self.next_action_at = now + 0.18
            return BotStep(
                "QUEST_NPC",
                f"核对黄标({marker.cx},{marker.cy})下方NPC ({self.quest_probe_idx}/{len(probe_mults)})",
                cmds,
            )

        # 4) All 4 vertical probes below the marker were NOT hover_friendly:
        #    - Only step closer if the marker is genuinely above horizon (cy <= 0.48h), small,
        #      NOT blocked by a solid wall/cliff right ahead, and within per-area approach budget!
        area_budget_hit = (
            snap.has_coords
            and self.quest_area_approach_pos is not None
            and (now - self.quest_area_approach_at) <= 18.0
            and dist_yards(self.quest_area_approach_pos[0], self.quest_area_approach_pos[1], snap.x, snap.y) <= 12.0
            and self.quest_area_approach_count >= 3
        )
        grew = (self.quest_approach_tries == 0) or (marker.bh > self.quest_approach_prev_bh)
        if (
            not area_budget_hit
            and marker.cy <= int(h * 0.48)
            and marker.bh < int(h * 0.032)
            and self.quest_approach_tries < 2
            and grew
        ):
            qscan = self._scan_corridor(frame)
            self.last_visual_scan = qscan
            self.last_visual_scan_at = now
            if qscan.valid and qscan.dead_end and qscan.center_risk >= 0.88:
                # Marker is behind a steep cliff/solid wall — DO NOT keep tapping W into the wall!
                self._blacklist_sig(self._marker_sig(marker, snap, heading, w), now, ttl=90.0)
                self._reset_quest_probe()
                self.quest_detour_pause_until = now + 8.0
                self.vision_events.append(
                    {
                        "event": "quest_blacklist",
                        "cx": marker.cx,
                        "cy": marker.cy,
                        "bh": marker.bh,
                        "reason": f"wall_blocked(c={qscan.center_risk:.2f})",
                    }
                )
                self.next_action_at = now + 0.12
                return BotStep(
                    "QUEST_NPC",
                    f"黄标({marker.cx},{marker.cy})正前方为实墙/陡坡(风{qscan.center_risk:.2f})，拉黑并暂停8秒先绕障",
                    cmds,
                )
            self.quest_approach_prev_bh = marker.bh
            self.quest_approach_tries += 1
            self.quest_last_approach_at = now
            if snap.has_coords:
                if (
                    self.quest_area_approach_pos is None
                    or (now - self.quest_area_approach_at) > 18.0
                    or dist_yards(self.quest_area_approach_pos[0], self.quest_area_approach_pos[1], snap.x, snap.y) > 12.0
                ):
                    self.quest_area_approach_pos = (snap.x, snap.y)
                    self.quest_area_approach_at = now
                    self.quest_area_approach_count = 1
                else:
                    self.quest_area_approach_count += 1
            self.quest_probe_idx = 0
            self.quest_probe_pt = None
            if abs(dx_frac) > 0.10:
                key = "RIGHT" if dx_frac > 0 else "LEFT"
                cmds.append(Command(op="key_tap", key=key, hold_ms=int(max(60, abs(dx_frac) * 320.0))))
            cmds.append(Command(op="key_tap", key="W", hold_ms=480))
            self.next_action_at = now + 0.65
            return BotStep(
                "QUEST_NPC",
                f"黄标较远(h={marker.bh}px)，走近后再核对 ({self.quest_approach_tries}/2)",
                cmds,
            )

        # Close-up yellow highlight or repeated cliff-blocked marker had no friendly NPC -> reject & blacklist!
        self._blacklist_sig(self._marker_sig(marker, snap, heading, w), now, ttl=90.0 if area_budget_hit else 60.0)
        self._reset_quest_probe()
        if area_budget_hit:
            self.quest_detour_pause_until = now + 10.0
            self.quest_area_approach_count = 0
        self.vision_events.append(
            {
                "event": "quest_blacklist",
                "cx": marker.cx,
                "cy": marker.cy,
                "bh": marker.bh,
                "reason": "area_approach_budget" if area_budget_hit else "no_friendly_npc",
            }
        )
        self.next_action_at = now + 0.12
        return BotStep(
            "QUEST_NPC",
            f"黄标({marker.cx},{marker.cy})下方无可达友方NPC({'同区域3次逼近无果，暂停10秒绕路' if area_budget_hit else '忽略并跳过'})",
            cmds,
        )

    def _needs_delivery(self, snap):
        if snap.turnin_code in TURNINS or snap.mission_code == 13:
            return True
        # Outside Deathknell, if any quest is complete AND either a turn-in guide waypoint is active
        # OR a completed yellow '?' is clearly visible right on the minimap (<= 55 yd away),
        # turn it in right away even if another quest is still open in the log!
        if snap.any_quest_complete and not self._in_deathknell(snap):
            if snap.guide_x is not None and snap.guide_y is not None:
                return True
            if (
                self.last_mm_quests is not None
                and self.last_mm_quests.valid
                and self.last_mm_quests.nearest_turnin is not None
                and self.last_mm_quests.nearest_turnin.dist_yd <= 55.0
            ):
                return True
        # The completion flag covers ALL log entries. An unidentified completed
        # entry must not monopolize movement while a tracked objective is open.
        if (snap.turnin_code == 0 and snap.quest_strip_present
                and (snap.quest_incomplete or snap.objective_kill is not None)
                and snap.mission_code in (11, 12, 15) and (snap.quest_remaining or 0) > 0):
            return False
        return snap.any_quest_complete

    def _await_quest_evidence(self, snap):
        cmds = []
        self._stop_walk(cmds)
        state = self.quest_state
        if (state.waiting == "select_original" and self.quest_reselect_attempts < 2
                and self.now >= self.quest_select_after
                and snap.ready and not snap.target_on_me and not snap.has_live_hostile_target
                and not snap.dialog_open and snap.mode not in (1, 2, 3)
                and not snap.inventory_panel and not snap.service_panel):
            # VisorField rejects switches for ten seconds. A cold restart can
            # land inside that window, so allow one newly corroborated retry.
            self.quest_reselect_attempts += 1
            self.quest_select_after = self.now + 10.2
            self.yields.switch_after = self.now + 180
            state.candidate = None
            cmds.append(self._cell(snap, CommandCell.SWITCH_OBJECTIVE))
            self.vision_events.append(dict(event="quest_reselect", expected=state.goal.key,
                                           actual=snap.quest_key, attempt=self.quest_reselect_attempts))
        reason = {
            "missing_evidence": "等待位置和任务栏恢复",
            "missing_identity": "等待读取任务编号和剩余数量",
            "awaiting_stage": "等待确认下一阶段或可交付任务",
            "changed_task": "任务栏发生变化，等待下一帧核对",
            "identity_conflict": "当前任务与原任务不符，暂停任务操作",
            "select_original": f"等待切回原任务 {state.goal.key}",
            "reward_pending_refresh": "奖励已确认，等待旧交付窗口刷新",
        }
        return BotStep("QUEST_WAIT", reason[state.waiting], cmds, tick_hint=.12)

    @property
    def quest_phase(self):
        return self.quest_state.plan.phase

    @quest_phase.setter
    def quest_phase(self, phase):
        self.quest_state.plan = replace(self.quest_state.plan, phase=phase)

    @property
    def plan_key(self):
        return self.quest_state.plan.key

    @property
    def field_type(self):
        return self.quest_state.plan.field

    @field_type.setter
    def field_type(self, field):
        self.quest_state.plan = replace(self.quest_state.plan, field=field)

    def _update_quest_plan(self, snap: LampSnapshot, now: float) -> None:
        old = self.quest_state.choose(
            snap, now, delivery=self._needs_delivery(snap),
            pending_kills=self._quest_pending_kills(snap, now),
            local=self._in_deathknell(snap), pickup=now >= self.pickup_retry_at)
        if old is None:
            return
        phase, key, field_type = self.quest_phase, self.plan_key, self.field_type
        previous = old.phase
        field_changed = old.field != field_type
        if old.field in HUNT_SPOTS:
            self._field_cooldowns[old.field] = (
                self.field_attempts.blocked, self.camp.risk_until)
        if field_changed:
            self.camp = CampWatch()
            self.sweep = CampSweep()
        self.box_search = BoxSearch()
        self.box_spots = list(GRAVE_VIEWS if field_type == "grave" else BOX_SPOTS)
        self.field_attempts = FieldAttempts()
        if field_type in self._field_cooldowns:
            self.field_attempts.blocked, self.camp.risk_until = self._field_cooldowns[field_type]
        self.field_index = self.field_cursor = self.field_remaining = None
        self.field_view = self.field_probe = 0
        self.field_scan_at = 0.0
        changed_task = bool(key and old.key and key != old.key)
        if phase in ("turnin", "pickup") and self.indoor_search:
            self.indoor_search = False
            self.indoor_exit_active = False
            self.indoor_slam.reset()
        self.unmapped_key = None
        self.outcome_events.append(dict(event="quest_plan", target_level=self.target_level,
                                        phase=phase, previous=previous, quests=snap.quest_count,
                                        turnin_code=snap.turnin_code, key=snap.quest_key,
                                        remaining=snap.quest_remaining, field=field_type, purpose=FIELD_PURPOSE.get(field_type),
                                        objective_kill=snap.objective_kill))
        if (self._exiting() or self.indoor_search) and phase in ("kill", "objective", "explore"):
            return
        self.indoor_search = False
        self.indoor_sample = None
        if not field_changed and not changed_task and {phase, previous}.isdisjoint({"turnin", "pickup"}):
            return
        self._end_tab_scan()
        self.retarget_pending = False
        self.post_kill_sweep_until = self.committed_until = self.engage_started_at = 0.0
        self.mission_anchor_retry_at = 0.0
        self.quest_route.clear()
        self.passage = Passage()
        self.quest_travel = QuestTravel()
        self.quest_search_index = self.quest_look_turns = 0
        self.pickup_hubs = None
        self.quest_retry_at = 0.0
        self.local_subpath.clear()
        self.vision_detour_heading = None
        if self.visual_objective is not None:
            self.clear_visual_objective("任务阶段变化")

    @staticmethod
    def _in_deathknell(snap: LampSnapshot) -> bool:
        return snap.has_coords and snap.zone_hash == 32560 and 23 <= snap.x <= 39 and 55 <= snap.y <= 75

    @staticmethod
    def _bypass_action(waypoint):
        return "via:%.2f:%.2f" % waypoint

    def _try_detour(self, snap, now, base, side, reach, source, scan, facing):
        travel = self.quest_travel
        pos = snap.x, snap.y
        tag = self.quest_route[0].tag if self.quest_route else ""
        context = None
        offsets = (85, -85, 125, -125)
        aligned = facing is not None and abs(angle_diff_deg(facing, base)) < 30
        view, travel.wall_view = travel.wall_view, None
        eligible = (snap.has_coords and snap.zone_hash and not snap.combat and travel.waypoint
                and not self.passage.active and not self.indoor_trail.inside
                and not tag.startswith(("cave_", "entry_", "shop_", "arren_", "exit_"))
                and tag not in ("east_gate", "south_cross"))
        if eligible and scan.valid and aligned:
            shape = "dead_end" if scan.dead_end else "blocked" if scan.center_blocked else "open"
            gap = abs(scan.left_risk - scan.right_risk) > .12
            # Only compare the visually preferred flank. Mirrored scenes share evidence.
            if not gap or (scan.left_risk - scan.right_risk) * side > 0:
                context = f"{source}/{shape}/slope={scan.slope_continuity >= .55}/gap={gap}"
                if source in ("wall", "local"):
                    travel.wall_view = WallView(snap.zone_hash, pos, base, side, context, now)
        elif (eligible and source == "wall" and not aligned and facing is not None and view
              and view.matches(snap.zone_hash, pos, base, now)):
            # The camera now faces a rejected flank. Compare retries in the
            # original wall's frame, without extending the observation lifetime.
            travel.wall_view = view
            context, side = view.context, view.side
        if context:
            prefer, basis, support, against = self.experiences.detours.preference(
                snap.zone_hash, context, pos)
            if prefer:
                offsets = (125, 85, -125, -85)
        if source == "wall":
            offsets += (180,)
        for offset in offsets:
            direction = (base + side * offset) % 360
            if travel.collision_near(pos, direction, now):
                continue
            if not self._quest_bypass(snap, now, direction, reach, source):
                continue
            if context:
                if offset in (85, 125):
                    travel.lesson = (context, offset)
                self.vision_events.append(dict(event="bypass_transfer", context=context,
                    basis=basis, support=support, against=against, preferred=offsets[0], chosen=offset))
            return direction
        return None

    def _settle_bypass(self,snap,travel,proposal,success,reason):
        lesson, travel.lesson = travel.lesson, None
        extended, travel.extended_lesson = travel.extended_lesson, None
        travel.extensions = 0
        if reason != "collision":
            travel.wall_view = None
        if not proposal or not travel.waypoint:
            return
        x,y,bearing = proposal
        if (lesson and travel.proposal_zone == snap.zone_hash and snap.has_coords and not snap.combat
                and reason in ("collision", "original_waypoint", "waypoint_reached")
                and (not success or dist_yards(x, y, snap.x, snap.y) >= 1.5)):
            context, angle = lesson
            self.experiences.detours.record(snap.zone_hash, context, (x, y), angle, success)
            self.experiences.dirty = True
            self.vision_events.append(dict(event="bypass_lesson", context=context, angle=angle,
                                           success=success, reason=reason, pos=[x, y]))
        elif (extended and travel.proposal_zone == snap.zone_hash and snap.has_coords and not snap.combat):
            ext_ctx, ext_angle, orig_pos = extended
            if success and reason in ("original_waypoint", "waypoint_reached") and dist_yards(*orig_pos, snap.x, snap.y) >= 1.5:
                # An extension cleared a wider obstacle: neither claim single-hop 125 succeeded
                # nor poison 125 as a counterexample that forces regression to 85.
                self.vision_events.append(dict(event="bypass_lesson", context=ext_ctx, angle=ext_angle,
                                               success=True, reason="wall_extension_cleared",
                                               pos=[orig_pos[0], orig_pos[1]], extended=True))
            elif not success and reason in ("collision", "original_waypoint", "via_timeout"):
                self.experiences.detours.record(snap.zone_hash, ext_ctx, orig_pos, ext_angle, False)
                self.experiences.dirty = True
                self.vision_events.append(dict(event="bypass_lesson", context=ext_ctx, angle=ext_angle,
                                               success=False, reason="extension_failed",
                                               pos=[orig_pos[0], orig_pos[1]], extended=True))
        item = self.experiences.settle_local(snap.zone_hash,self._bypass_action(travel.waypoint),
                                            (x,y),success,bearing)
        if (lesson or extended) and self.experiences.dirty:
            self.experiences.save()
        if item:
            self.vision_events.append(dict(event="bypass_memory",success=success,reason=reason,
                pos=[x,y],bearing=bearing,waypoint=travel.waypoint,failures=item.count))

    def _quest_bypass(self, snap: LampSnapshot, now: float, bearing: float, yards: float, source: str) -> bool:
        """A temporary waypoint never replaces the NPC or the entrance sequence."""
        if self.quest_route and self.quest_route[0].tag.startswith("cave_"):
            yards = min(4, yards)
        rad = math.radians(bearing)
        x = snap.x + yards * math.sin(rad) / self.grid.aspect[0]
        y = snap.y - yards * math.cos(rad) / self.grid.aspect[1]
        if not (0 < x < 100 and 0 < y < 100) or self.grid.is_blocked(self.grid.to_cell(x, y)):
            return False
        travel = self.quest_travel
        if self._exiting() or (self.quest_route and self.quest_route[0].tag in ("entry_foot", "entry_door")):
            return False
        if travel.refused((snap.x, snap.y), bearing):
            self._why("quest_nav", False, veto="此处已尝试该方向", bearing=round(bearing))
            return False
        if travel.proposal is not None:
            return False
        if travel.waypoint:
            veto = self.experiences.failures.blocked(snap.zone_hash,self._bypass_action(travel.waypoint),
                                                      (snap.x,snap.y),bearing)
            if veto:
                self.vision_events.append(dict(event="bypass_veto",pos=[snap.x,snap.y],
                    waypoint=travel.waypoint,bearing=bearing,failures=veto.count))
                return False
        travel.departure_yd = (dist_yards(snap.x, snap.y, *travel.waypoint)
                               if travel.waypoint else travel.best_yd)
        travel.proposal = (snap.x, snap.y, bearing)
        travel.proposal_zone = snap.zone_hash
        travel.lesson = None
        travel.bypass = [NavNode(id=-50, x=x, y=y, tag=source)]
        travel.bypass_until = now + 8.0
        travel.scout_at = None
        self.local_subpath.clear()
        self.vision_events.append(dict(event="quest_bypass", source=source, pos=[snap.x, snap.y],
                                       via=[round(x, 2), round(y, 2)], attempt=travel.attempts))
        return True

    def _stay_for_field_target(self, snap, now):
        trail, attempt = self.indoor_trail, self.field_attempts
        if not trail.inside:
            attempt.indoor_since = None
            return False
        if (self._exiting() or self.indoor_search or not snap.has_coords
                or self.field_type not in HUNT_SPOTS):
            return False
        if self.field_type == "night_spider" and 23 <= snap.x <= 27.1 and 57 <= snap.y <= 62:
            # Here the interior is the objective. Per-leg stalls still switch spots.
            return True
        if attempt.avoid((snap.x, snap.y), now):
            return False
        # A nearby quest mob can be inside. Give the room a bounded check,
        # without letting an unrelated selection hijack an ongoing exit.
        spots = HUNT_SPOTS[self.field_type]
        candidates = spots if self.field_index is None else (spots[self.field_index],)
        near = any(dist_yards(snap.x, snap.y, *p) <= 12 for p in candidates)
        selected = snap.has_live_hostile_target and snap.target_is_quest and snap.target_in_follow
        if not (selected or near or attempt.first_strike is not None):
            attempt.indoor_since = None
            return False
        if attempt.indoor_since is None:
            attempt.indoor_since = now
        return now - attempt.indoor_since < 10

    def _field_attack_result(self, snap, now, result):
        attempt = self.field_attempts
        attempt.observe(snap)
        self.vision_events.append(dict(event="field_attack_result", result=result,
                                       pos=[snap.x, snap.y], clicks=attempt.clicks,
                                       received=attempt.received, armed=snap.auto_attack,
                                       hp=[attempt.baseline_hp, snap.target_hp_pct],
                                       elapsed=round(now-attempt.first_strike, 2)))
        attempt.reset_attack()

    def _skip_hunt_spot(self, snap, now, reason):
        cmds = []
        self._stop_walk(cmds)
        attempt = self.field_attempts
        if attempt.first_strike is not None:
            self._field_attack_result(snap, now, reason)
        spots = HUNT_SPOTS[self.field_type]
        pos = (snap.x, snap.y)
        idx = self.field_index
        if idx is None:
            idx = min(range(len(spots)), key=lambda i: dist_yards(*pos, *spots[i]))
        attempt.cool(spots[idx], pos, now)
        self.experiences.settle_local(snap.zone_hash,"spot:"+self.field_type,spots[idx],False)
        self.field_index = self._ranking(snap,self.field_type,now).best
        self.vision_events.append(dict(event="field_skip", reason=reason, pos=list(pos),
                                       failed=spots[idx], cooldown=90,
                                       goal=spots[self.field_index] if self.field_index is not None else None))
        self.quest_route.clear()
        self.local_subpath.clear()
        self.quest_travel = QuestTravel()
        self.camp = CampWatch(risk_until=self.camp.risk_until, visited=self.camp.visited)
        self.terrain.cancel()
        self._end_tab_scan()
        self.field_view = 0
        self.engage_started_at = self.committed_until = self.quest_retry_at = 0.0
        self.engage_anchor_pos = None
        self.engage_strikes = 0
        self.retarget_pending = False
        self.field_scan_at = self.acquire_cooldown_until = now + 2.5
        if snap.has_live_hostile_target:
            cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
        self.next_action_at = now + .3
        return BotStep("QUEST_REROUTE", f"{reason}，暂停搜索该处90秒，换任务点", cmds)

    def _finish_box_view(self, now, result):
        spot = self.box_spots[self.field_index]
        self.box_search.finish(spot, now, result)
        self.vision_events.append(dict(event="box_view_result", goal=list(spot), result=result,
                                       misses=self.box_search.misses,
                                       retry_s=self.box_search.cooldown[spot]-now))
        self.field_index = self.field_cursor = None
        self.field_view = self.field_probe = 0
        self.quest_route.clear()
        self.local_subpath.clear()
        self.quest_travel = QuestTravel()

    def _observe_pickup(self, snap, now):
        search = self.box_search
        pickup = search.pickup
        expected = 9 if self.field_type == "grave" else 4
        result = pickup.observe(snap, now)
        if result != "interrupted" and snap.turnin_code == expected:
            result = "success"
        if result == "pending":
            return
        pos = (snap.x, snap.y) if snap.has_coords else pickup.anchor
        self.vision_events.append(dict(event="box_pickup_result", kind=self.field_type, result=result,
            origin=list(pickup.origin), pos=list(pos), elapsed_s=round(now-pickup.started, 2),
            busy=pickup.busy, remaining=snap.quest_remaining))
        if result == "success":
            if self.field_type == "boxes" and snap.has_coords:
                search.remember(self.grid, snap.zone_hash, pos)
            self.field_remaining = snap.quest_remaining
            self.vision_events.append(dict(event="field_progress", key=self.plan_key,
                                           remaining=0 if snap.turnin_code == expected else snap.quest_remaining, pos=list(pos)))
        self._finish_box_view(now, result)

    def _box_views(self, zone):
        # The first two views produced real pickups on 2026-12-13. Keep the
        # viewing position distinct from the pickup location behind a wall.
        hints = [((32.82, 63.64), (11, (602/1280, 373/960))),
                 ((32.70, 64.05), (58, (417/1280, 318/960)))]
        records = [r for r in self.grid.box_sightings if r["zone"] == zone]
        hints.extend((tuple(r["origin"]), (r["facing"], r.get("pixel"))) for r in records)
        for point, _ in hints:
            if point not in self.box_spots:
                self.box_spots.append(point)
        if self.box_search.misses >= 5:
            # Search beyond the original six anchors, from the outside of the
            # observed cluster. Never use a pickup coordinate as a walk order.
            for x, y in [tuple(r["collected"]) for r in records] or [(32.80, 63.25), (33.06, 63.20)]:
                for dx, dy in ((0, -.40), (.32, 0), (-.32, 0), (0, .4)):
                    point = (round(x+dx, 3), round(y+dy, 3))
                    if len(self.box_spots) < 32 and all(dist_yards(*point, *p) > 9 for p in self.box_spots):
                        self.box_spots.append(point)
        return records, dict(hints)

    def _advance_camp(self, snap, now, heading, cmds):
        """One short move with a fresh density check before the next."""
        sweep = self.sweep
        self._stop_walk(cmds)
        pos = (snap.x, snap.y)
        kind, goal = sweep.goals[0]
        if now < sweep.until:
            return BotStep("SCAN", "观察新区域，复查巡逻怪", cmds, tick_hint=.2)
        distance = dist_yards(*pos,*goal)
        if sweep.last_step is not None:
            sweep.failed_steps = sweep.failed_steps+1 if distance > sweep.last_step-.7 else 0
            sweep.last_step = None
        blocked = self.grid.line_has_obstacle(*pos,*goal) or sweep.failed_steps >= 2 or sweep.turns >= 4
        if distance <= 2.2 or blocked:
            self.vision_events.append(dict(event="camp_leg",kind=kind,pos=list(pos),goal=goal,
                result="blocked" if blocked else "arrived"))
            sweep.finish_leg(pos,now)
            if blocked and kind=="return":
                sweep.goals.clear()
            self.camp.rotate_at = now+2
            self.camp.scan_at = now+1
            if not blocked:
                cmds.append(self._select_enemy(snap))
                self.next_action_at = now+.25
            return BotStep("SCAN", "前路受阻，更换搜索方向" if blocked else "抵达新观察点，搜索下一只任务怪", cmds)
        if heading is None:
            return BotStep("SCAN", "推进前确认朝向", cmds)
        delta = angle_diff_deg(heading,bearing_yards_deg(*pos,*goal))
        if abs(delta)>14:
            hold = int(min(480,(abs(delta)-2)*970/self.turn_rate_dps))
            issued = self._turn(cmds,"RIGHT" if delta>0 else "LEFT",hold,
                                before_heading=heading, now=now)
            if issued:
                sweep.turns += 1
            self.next_action_at = self._after_turn(now,hold,.18,issued)
            return BotStep("SCAN", f"对准下一搜索点，偏差{delta:+.0f}°", cmds)
        sweep.turns = 0
        sweep.last_step = distance
        hold = int(min(430 if kind=="return" else 320, max(140,(distance-1)*130)))
        cmds.append(Command(op="key_tap",key="W",hold_ms=hold))
        self.next_action_at = now+hold/1000+.12
        label = "沿清理过的路线回到接战点" if kind=="return" else "向外扩大搜索范围"
        return BotStep("SCAN", f"{label}，剩{distance:.1f}码", cmds)

    def _skirt_pack(self, snap, now, heading, cmds, plates, *, rejected=False, reposition=False):
        """Move across the pack's bearing, checking each short strafe for progress."""
        watch = self.camp
        pos = (snap.x, snap.y)
        flank = watch.flank
        if flank is None:
            side = -1 if sum(p["err"] for p in plates) >= 0 else 1
            watch.flank = PackFlank(side, rejected=rejected, reposition=reposition)
            watch.tab_tries = watch.view = 0
            watch.clear_approach()
            watch.blocked_until = watch.scan_at = 0
            self.pacing.origin = None
            self.next_action_at = now+.12
            if reposition:
                return BotStep("SCAN", "多次转向未对准高亮目标，横移换角度", cmds)
            if rejected:
                return BotStep("SCAN", "附近目标不匹配，沿营地外围换位置寻找迈文·考加尔", cmds)
            return BotStep("SCAN", "前方怪群，停止直行，准备向" + ("左" if side < 0 else "右") + "绕行", cmds)

        if flank.last is not None:
            moved = dist_yards(*flank.last,*pos)
            flank.stalls = flank.stalls+1 if moved < .65 else 0
            flank.distance += moved
            flank.last = None

        # Look down the flank, then across the other side if the first view is empty.
        if flank.distance >= 7 or flank.looks:
            if flank.looks < 2:
                delta = flank.side * (38 if not flank.looks else -76)
                hold = int(abs(delta)*970/self.turn_rate_dps)
                issued = self._turn(cmds, "RIGHT" if delta>0 else "LEFT", hold,
                                    before_heading=heading, now=now)
                if issued:
                    flank.looks += 1
                self.next_action_at = self._after_turn(now,hold,.2,issued)
                return BotStep("SCAN", "沿外围查看" + ("右" if delta>0 else "左") + "侧目标", cmds)
            watch.flank = None
            watch.flank_search_until = now+3
            watch.rotate_at = now+3
            watch.scan_at = now+.5
            if plates:
                return self._skirt_pack(snap, now, heading, cmds, plates)
            cmds.append(self._select_enemy(snap))
            self.next_action_at = now+.25
            return BotStep("SCAN", "已绕到外围新位置，搜索任务怪", cmds)

        def blocked(side):
            if heading is None:
                return False
            rad = math.radians(heading + 90*side)
            sx, sy = TIRISFAL_YARDS_PER_UNIT
            goal = (pos[0]+2.5*math.sin(rad)/sx, pos[1]-2.5*math.cos(rad)/sy)
            return (self.grid.line_has_obstacle(*pos,*goal) or
                    (self.field_type in ("scarlet", "messenger") and not
                     (35.40 <= goal[0] <= 36.85 and 67.25 <= goal[1] <= 69.55)))

        if flank.stalls >= 2 or blocked(flank.side):
            flank.side *= -1
            flank.stalls = 0
            flank.reversals += 1
            if flank.reversals >= 2 or blocked(flank.side):
                watch.flank = None
                cmds.append(Command(op="key_tap", key="S", hold_ms=320))
                self.next_action_at = now+.5
                return BotStep("SCAN", "两侧受阻，后撤重新选路", cmds)
        flank.last = pos
        key, label = ("Q","左") if flank.side < 0 else ("E","右")
        cmds.append(Command(op="key_tap",key=key,hold_ms=300))
        self.next_action_at = now+.45
        return BotStep("SCAN", f"沿怪群外围向{label}横移，已走{flank.distance:.1f}码，复查落单目标", cmds)

    def _camp_step(self, snap, frame, now, distance, label):
        watch = self.camp
        if snap.tapped_elsewhere and snap.has_live_hostile_target and not snap.combat:
            cmds = []
            self._stop_walk(cmds)
            watch.clear_approach()
            self.pacing.origin = None
            if now >= watch.scan_at:
                cmds.append(self._select_enemy(snap))
                watch.scan_at = now + .65
                self.vision_events.append(dict(event="camp_contested", key=snap.quest_key,
                                               remaining=snap.quest_remaining))
            return BotStep("SCAN", "目标已被其他玩家占用，停步换目标", cmds, tick_hint=.2)
        # Continue observing turn feedback even while waiting for a hover.
        prior = self.est_heading
        heading = self._heading(frame,now)
        cmds = []
        plates = self._plate_list(frame, now)
        choices = isolated_plates(plates)
        pos = (snap.x, snap.y)
        scarlet = self.field_type in ("scarlet", "messenger")
        dense = bool(plates and not choices)
        if self.field_index is not None and distance <= 12 and now >= self.turn_busy_until:
            self.yields.view(self.yields.key(snap,self.field_type,self.field_index),heading,bool(plates),now)
        if dense:
            watch.dense_at = now
            watch.risk_until[self.field_index] = now + 30
        report = (self.field_index, len(plates), len(choices))
        if report != watch.last_report:
            self.vision_events.append(dict(event="camp_observe", pos=list(pos),
                spot=self.field_index, visible=len(plates), isolated=len(choices),
                dim=sum(bool(p.get("dim")) for p in plates)))
            if choices and (not watch.last_report or not watch.last_report[2]):
                # A new bar takes priority over an old TAB/rotation timer.
                watch.scan_at = now
                watch.rotate_at = max(watch.rotate_at, now+4)
            watch.last_report = report
        if scarlet and self.sweep.active(pos,now):
            if dense:
                # A patrol or respawn invalidates the plan, even immediately
                # after a kill. Do not retry the same lane after turning away.
                self.sweep.goals.clear()
                self.vision_events.append(dict(event="camp_leg",kind="risk",pos=list(pos),
                                               goal=None,result="dense"))
            elif (not plates and not watch.flank and not watch.steps and not snap.target_on_me
                  and not (snap.has_live_hostile_target and snap.target_in_melee)
                  and now >= watch.blocked_until):
                return self._advance_camp(snap,now,heading,cmds)
        if (dense or (watch.flank and not choices)
                or (watch.flank and watch.flank.reposition and watch.flank.last is None
                    and not watch.flank.looks and not snap.target_on_me)
                or (watch.flank and watch.flank.rejected and not snap.target_is_quest
                    and not watch.flank.looks and watch.flank.distance < 7)):
            self._stop_walk(cmds)
            return self._skirt_pack(snap, now, heading, cmds, plates)
        if watch.flank:
            # A dim neighbour can disappear for one capture during a strafe.
            # Keep the last position so the next dense frame credits that move.
            if (watch.dense_at is not None and now-watch.dense_at < .9
                    and snap.has_live_hostile_target and snap.target_is_quest
                    and not snap.target_on_me and not snap.target_in_melee):
                watch.dense_at = None
                self._stop_walk(cmds)
                self.next_action_at = now+.16
                return BotStep("SCAN", "刚离开怪群，复查高亮目标旁是否仍有其他怪", cmds)
            watch.flank = None
            watch.flank_search_until = now+5
            watch.rotate_at = now+4
            watch.scan_at = now
        # A plate may render beyond TAB range. Advance along the planned
        # observation route for one update, never toward an unselected bar.
        if (self.field_type == "messenger" and distance > 7 and self.quest_route
                and len(plates) == len(choices) == 1 and watch.tab_tries >= 3
                and now >= max(watch.scan_at, watch.blocked_until, watch.flank_search_until)
                and watch.range_probes < 4 and not watch.steps and not snap.combat
                and not snap.target_on_me and not snap.target_in_melee and not snap.err_los
                and (not snap.target_attackable or
                     (snap.target_is_quest and snap.target_suitable and not snap.target_in_follow))):
            watch.range_probes += 1
            watch.tab_tries = 0
            watch.rotate_at = 0
            self.vision_events.append(dict(event="camp_range_probe", pos=list(pos),
                                           attempt=watch.range_probes, remaining=round(distance,1)))
            return self._navigate_quest(snap, frame, now, label)
        # Default observation points are only a fallback without a fresh kill.
        if (scarlet and not plates and distance > 7 and not snap.target_in_melee and not snap.target_on_me
                and now >= watch.blocked_until and not watch.steps and not watch.rotate_at):
            watch.rotate_at = 0
            return self._navigate_quest(snap, frame, now, label)
        self._stop_walk(cmds)
        if not watch.rotate_at:
            watch.rotate_at = now + (3 if scarlet and not plates else 10)
            # Approach is usually from the north. Look towards the tents
            # from the west instead of scanning the empty road behind us.
            if scarlet and not plates and not snap.target_in_melee:
                delta = angle_diff_deg(heading, 90) if heading is not None else 0
                if abs(delta)>18:
                    hold = int(min(700,abs(delta)*960/self.turn_rate_dps))
                    issued = self._turn(cmds,"RIGHT" if delta>0 else "LEFT",hold,
                                        before_heading=heading, now=now)
                    self.next_action_at = self._after_turn(now,hold,.18,issued)
                    return BotStep("SCAN", "从西侧原地观察营地外围", cmds)
        if now < watch.blocked_until and now < watch.rotate_at:
            return BotStep("SCAN", "暂停追击，重新观察目标", cmds, tick_hint=.35)

        target = (snap.has_live_hostile_target and snap.target_is_quest and snap.target_suitable)
        # With no selection every bar may be bright. A live quest target and
        # exactly one highlighted, isolated plate must agree in the same frame.
        bright = [p for p in plates if not p.get("dim")]
        verified = bright[0] if target and len(bright)==1 and bright[0] in choices else None
        if verified and abs(verified["err"]) <= 8:
            watch.clear_aim()
            # Short W taps aren't continuous GPS walking. Only reject a rear
            # arrow match when the actual approach and prior facing agree.
            if (watch.approach_start and watch.steps >= 2 and snap.has_coords
                    and prior is not None and heading is not None and now >= self.turn_busy_until
                    and 4 <= dist_yards(*watch.approach_start,*pos) <= min(18,watch.steps*2.2)
                    and abs(angle_diff_deg(prior,heading)) > 95
                    and abs(angle_diff_deg(prior,bearing_yards_deg(*watch.approach_start,*pos))) <= 18):
                self.turn_alias = (heading,now+5)
                self.last_minimap_raw = None
                self.turn_hold_ms = self.turn_hold_net = 0
                self.est_heading, self.est_heading_at = prior, now
                self.vision_events.append(dict(event="turn_alias", measured=heading,
                                               predicted=round(prior,1), source="camp_approach"))
        if verified and (snap.target_in_follow or snap.target_in_melee) and not snap.err_los:
            if watch.tab_tries:
                self.vision_events.append(dict(event="camp_selected", level=snap.target_level,
                    x=verified["cx"], tries=watch.tab_tries))
            watch.tab_tries = 0
        if watch.sent_seq is not None and snap.strike_seq is not None and snap.strike_seq != watch.sent_seq:
            watch.received = True
        if not snap.err_range:
            watch.nudged = False
        # An error occupies 1.6 seconds of the old 3s window. Allow one short
        # correction per distinct range error without clearing a valid selection.
        expired = (watch.strike_since is not None
                   and now-watch.strike_since >= 3 + 1.6*min(2,watch.corrections))
        # The client's 1.6s error lamp may still describe the previous target.
        # Do not walk through a melee target or turn into a blocked line of sight.
        conflict = (verified is not None and watch.strike_since is None
                    and ((snap.err_range and snap.target_in_melee)
                         or (snap.err_los and not watch.steps)))
        if conflict:
            if watch.conflict_since is None:
                watch.conflict_since = now
            if now-watch.conflict_since < 1.8:
                self.next_action_at = now+.18
                return BotStep("SCAN", "距离或视线提示冲突，停步复核当前目标", cmds)
            expired = True
        else:
            watch.conflict_since = None
        if verified and watch.aim_error is not None and not expired and not snap.err_los:
            improved = abs(verified["err"]) < abs(watch.aim_error)-2
            if not improved and now-watch.aim_at < .7:
                self.next_action_at = min(now+.15, watch.aim_at+.7)
                return BotStep("SCAN", "等待高亮血条响应上次转向", cmds)
            watch.aim_misses = 0 if improved else watch.aim_misses+1
            watch.aim_error = None
        aim_stalled = watch.aim_misses >= 3 or watch.aim_turns >= 6
        if (not expired and verified and abs(verified["err"]) <= 8 and snap.target_in_melee
                and not (snap.err_range or snap.err_los or snap.err_facing)):
            if watch.strike_since is None:
                watch.strike_since = now
                watch.sent_seq = snap.strike_seq
            cmds.append(self._cell(snap, CommandCell.MELEE_ONLY))
            self.next_action_at = now+.55
            return BotStep("ENGAGE", "已对准高亮任务怪，原地试砍并等战斗确认", cmds)
        # Limit the *approach*, not the world X coordinate. The verified mob
        # at (35.97,68.45) used to be unreachable even facing due south.
        advanced = dist_yards(*pos,*watch.approach_start) if watch.approach_start else 0
        if watch.steps >= 1 and advanced >= 2.0:
            watch.stall_streak = 0
        stalled = watch.steps >= 3 and advanced < 1.5
        if (watch.steps >= 13 or advanced >= 18 or stalled or aim_stalled
                or (watch.steps and (not plates or not target or snap.err_los))
                or expired or (watch.corrections >= 3 and snap.err_range and not watch.nudged)):
            if stalled:
                watch.stall_streak += 1
            elif not (aim_stalled or conflict):
                watch.stall_streak = 0
            self.vision_events.append(dict(event="camp_abort", steps=watch.steps, moved=round(advanced,1),
                visible=len(plates), target=target, los=bool(snap.err_los), stalled=stalled,
                stall_streak=watch.stall_streak,
                corrections=watch.corrections, received=watch.received, expired=expired,
                aim_stalled=aim_stalled, aim_turns=watch.aim_turns, aim_misses=watch.aim_misses,
                conflict=conflict))
            watch.clear_approach()
            if stalled or snap.err_los or aim_stalled:
                self.pacing.origin = None
            watch.blocked_until = now + 2
            watch.rotate_at = now + 2
            watch.view = 2
            cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
            if stalled and watch.stall_streak >= 2 and self.field_type in HUNT_SPOTS:
                return self._skip_hunt_spot(snap, now, "营地接近连续受阻")
            if stalled or aim_stalled or conflict:
                step = self._skirt_pack(snap, now, heading, cmds, plates, reposition=True)
                if conflict:
                    return BotStep("SCAN", "距离或视线冲突持续，横移换角度", cmds)
                if stalled:
                    return BotStep("SCAN", "接近受阻，横移换角度避开障碍", cmds)
                return step
            return BotStep("SCAN", "目标丢失或接近未奏效，重新选择观察点", cmds)
        if verified:
            err = verified["err"]
            if abs(err)>8:
                hold = int(min(300, max(40, (abs(err)-1.5)*920/self.turn_rate_dps)))
                issued = self._turn(cmds, "RIGHT" if err>0 else "LEFT", hold,
                                    before_heading=heading, now=now)
                if issued:
                    watch.aim_error = err
                    watch.aim_at = now
                    watch.aim_turns += 1
                self.next_action_at = self._after_turn(now,hold,.18,issued)
                return BotStep("SCAN", "原地对准落单目标", cmds)
            if snap.err_facing:
                if watch.strike_since is None:
                    watch.strike_since = now
                self.next_action_at = now+.25
                return BotStep("SCAN","已对准，等待客户端清除朝向错误",cmds)
            if snap.target_in_follow and not snap.err_los:
                if not watch.steps:
                    watch.approach_start = pos
                    self.pacing.mark_origin(snap, now, self._add_count(plates))
                    self.vision_events.append(dict(event="camp_approach",pos=list(pos),
                        visible=len(plates),level=snap.target_level,err=round(err,1)))
                watch.rotate_at = max(watch.rotate_at,now+2)
                # The range-error lamp persists after a failed strike. Allow
                # one fine adjustment, then wait for a fresh range reading.
                if watch.strike_since is not None and snap.err_range:
                    if watch.nudged:
                        self.next_action_at = now+.18
                        return BotStep("SCAN","等待近战距离重新确认",cmds)
                    watch.nudged = True
                    watch.corrections += 1
                watch.steps += 1
                hold = 100 if watch.strike_since is not None or advanced >= 8 else 220
                cmds.append(Command(op="key_tap",key="W",hold_ms=hold))
                self.next_action_at = now+hold/1000+.13
                return BotStep("SCAN", f"接近落单任务怪 · 已走{advanced:.1f}码，复查周围", cmds)
        if now >= watch.rotate_at:
            watch.view += 1
            watch.rotate_at = now + (3 if scarlet and not plates else 8)
            if watch.view >= 3 and not dense:
                spots = HUNT_SPOTS[self.field_type]
                candidates = [i for i in self._ranking(snap,self.field_type,now).scores
                              if i != self.field_index]
                if candidates:
                    watch.visited[self.field_index] = now
                    unseen = [i for i in candidates if now-watch.visited.get(i,-1e9) > 60]
                    self.field_index = self.yields.choose(snap,self.field_type,spots,unseen or candidates,now)
                    self.quest_route.clear()
                    self.local_subpath.clear()
                    self.camp = CampWatch(risk_until=watch.risk_until, visited=watch.visited, blocked_until=watch.blocked_until)
                    return BotStep("SCAN", "换到未记录密集怪群的新观察点", cmds)
            delta = 40 if watch.view % 2 else -75
            hold = int(abs(delta)*1000/self.turn_rate_dps)
            issued = self._turn(cmds,"RIGHT" if delta>0 else "LEFT",hold,
                                before_heading=self._heading(frame,now),now=now)
            self.next_action_at = self._after_turn(now,hold,.2,issued)
            return BotStep("SCAN", "原地换角度观察刷新", cmds)
        if choices and now >= watch.scan_at:
            if watch.tab_tries >= 3:
                if self.field_type == "messenger":
                    return self._skirt_pack(snap, now, heading, cmds, plates, rejected=True)
                watch.tab_tries = 0
                watch.rotate_at = now
                return BotStep("SCAN", "Tab 未找到可接近的落单任务怪，换角度搜索", cmds)
            watch.tab_tries += 1
            watch.scan_at = now+.35
            watch.clear_approach()
            self.pacing.origin = None
            cmds.append(self._select_enemy(snap))
            self.next_action_at = now+.25
            return BotStep("SCAN", f"Tab 选择任务怪，第{watch.tab_tries}次，等待高亮确认", cmds)
        if not plates and now >= watch.scan_at:
            watch.tab_tries = 0
            watch.scan_at = now + 5
            cmds.append(self._select_enemy(snap))
            self.next_action_at = now+.25
        return BotStep("SCAN", "外围等待刷新，不追视野外目标", cmds, tick_hint=.3)

    def _end_supply(self):
        self.service_keys = ()
        if self.supply_trip is None:
            return
        self.supply_trip = self.vendor_cursor = None
        self.vendor_scan_idx = 0
        if self.quest_route and self.quest_route[-1].tag == "supply":
            self.quest_route.clear()
            self.local_subpath.clear()
            self.quest_travel = QuestTravel()
            self.terrain.cancel()

    def on_quest_click(self, action_id, guard, finished_at, success):
        """Only a dispatched click may start the live effect timer."""
        name = "open_shop" if guard == "shop" else guard
        self.conditions.acknowledge(name, action_id, self.now, finished_at, success)
        if guard == "accept" and success and self.quest_dialog_before and self.dialog_session:
            wait = 4 if self.dialog_session.stage == "accept" else 1.2
            self.pending_accept = (self.dialog_session, finished_at + wait)
        if guard == "handoff" and self.handoff and self.handoff[3] == self.now:
            self.handoff = (*self.handoff[:3], finished_at) if success else None
            self.handoff_action_id = action_id if success else None
        if not success and guard in ("handoff", "accept"):
            self.quest_dialog_before = None

    def _observe_conditions(self, snap, now):
        model = self.conditions
        if (snap.v2_ready and snap.has_coords and snap.zone_hash and snap.quest_strip_present
                and not (snap.player_dead or snap.player_ghost)):
            owner = (snap.zone_hash, snap.quest_key, snap.objective_stage2, snap.turnin_code)
            levels = {"space": snap.free_bag_slots, "food": snap.food_count,
                      "water": snap.water_count if snap.uses_mana else None}
            receipt = self.horizon.observe(owner, snap.sample_seq, now, levels, money=snap.silver)
            if receipt is not None:
                self.vision_events.append(dict(event="stock_receipt", increased=list(receipt)))
        else:
            self.horizon.interrupt()
        valid = (not self.quest_state.interruptions and snap.quest_strip_present
                 and snap.has_coords and snap.zone_hash and snap.v2_ready
                 and not (snap.combat or snap.target_on_me or snap.player_dead or snap.player_ghost
                          or snap.drowning or snap.hp_critical))
        if not valid:
            model.reset()
            self._end_supply()
            self.recheck_object = None
            return
        code = snap.turnin_code
        # On the payment frame the quest can already have left the log.
        if (self.handoff and "handoff" in model.pending and
                ((not code and self.handoff_action_id) or reward_advanced(self.last_reward_seq, snap.reward_seq))):
            code = self.handoff[0]
        owner = ((snap.zone_hash, "delivery", code) if code in TURNINS else
                 (snap.zone_hash, snap.quest_key, snap.objective_stage2, snap.objective_kill))
        reward = None
        if code in TURNINS and snap.reward_seq is not None:
            reward = "waiting"
            if reward_advanced(self.last_reward_seq, snap.reward_seq):
                reward = ("matched" if snap.reward_code == code and snap.reward_npc == TURNINS[code][1]
                          else "other")
        space = None if snap.free_bag_slots is None else snap.free_bag_slots > 0
        shop = snap.service_panel and not snap.trainer_open
        dispatched = {k: t.action_id for k, t in model.pending.items() if t.action_id}
        results = model.observe(owner, now, snap.sample_seq, space=space, shop=shop,
            surplus=snap.has_grey_trash and snap.vendor_needed, merchant=self._in_deathknell(snap),
            reward=reward, target=snap.target_is_quest, tooltip=snap.object_needed,
            npc=snap.hover_npc if snap.hover_friendly else None,
            remaining=snap.quest_remaining)
        if self.supply_trip and (self.supply_trip[0] != owner or space is None
                or (space and not self.service_keys)
                or snap.low_durability or snap.guide_x is not None or (not snap.quest_remaining and snap.quest_count)
                or snap.dialog_open or snap.mode in (1,2,3) or snap.trainer_open):
            self._end_supply()
        for action,result in results:
            event = dict(event="effect_check", action=action, result=result)
            if action in dispatched:
                event["action_id"] = dispatched[action]
            self.vision_events.append(event)
            if result not in ("unchanged","unexpected"):
                continue
            if action == "handoff":
                self.handoff = self.handoff_action_id = None
                self.quest_search_index += 1
                self.quest_wait_dialog_until = 0.
                self._reset_quest_probe()
            if action in ("capacity","open_shop"):
                self._record_trip(now, failed=True)
                self._end_supply()
            model.exclude((owner,action),now,12 if action=="handoff" else 60)
            self.vision_events.append(dict(event="effect_replan",action=action,reason=result))

    def _budget(self):
        return self.horizon.economy.forecast(minimum=2, cap=25, fraction=.25)

    def _record_trip(self, now, failed=False):
        if self.supply_trip:
            elapsed = now-self.supply_trip[1]
            self.horizon.economy.record_trip(now,self.supply_estimate,elapsed,failed=failed)
            self.vision_events.append(dict(event="service_route",seconds=round(elapsed,1),failed=failed))

    def _begin_supply(self, now, keys=(), estimate=0.):
        self._drop_transfer()
        self._end_tab_scan()
        self.camp.clear_approach()
        self.camp.flank = None
        self.sweep = CampSweep()
        self.supply_trip = self.conditions.owner, now
        self.supply_estimate = estimate
        self.service_keys = keys
        self.repair_station = self.vendor_scan_idx = 0
        self.repair_scan_at = now
        self.vendor_cursor = self.field_cursor = self.discovery_cursor = None
        self.quest_route.clear()
        self.local_subpath.clear()
        self.terrain.cancel()

    def _field_value(self, snap, field, now):
        ranking = self._ranking(snap,field,now)
        if ranking.best is None:
            return (0.,0.,1.),0.
        point = HUNT_SPOTS[field][ranking.best]
        stats = self.yields.samples.get(self.yields.key(snap,field,ranking.best),Sample())
        loss = stats.loss/stats.fights if stats.fights >= 3 else 0.
        # Field ranking already discounts transit for local spot selection.
        # Compare work rates before charging the actual transfer once.
        transit = self.grid.dist_yards(snap.x,snap.y,*point)/5
        return (stats.work_rate,loss,self.yields.risk(snap.zone_hash,point,now,snap.level)),transit

    def _long_term_goal(self, snap, frame, now, w, h):
        planner = self.horizon
        idle = self.quest_phase == "explore" and snap.quest_count == 0
        if (not self.conditions.owner or not snap.ready
                or (not idle and (self.quest_phase not in ("kill","objective")
                    or not snap.quest_key or not snap.quest_remaining))
                or snap.turnin_code in TURNINS or self.active_turnin or self._bundle_active
                or not self._in_deathknell(snap) or snap.guide_x is not None
                or snap.mode in (1,2,3) or snap.dialog_open or snap.hover_corpse
                or snap.target_is_quest or snap.has_live_hostile_target or snap.object_needed
                or snap.low_durability or self.repair_active or self._exiting() or self.indoor_search
                or self.discovery.pending or self.discovery_cursor or self.yields.pending
                or snap.inventory_panel or snap.service_panel or self.quest_wait_dialog_until):
            self._end_supply()
            return
        if not self.supply_trip and (now < self.goal_review_at or now-planner.started < 5
                                    or not planner.fresh or planner.pending):
            return
        service = {}
        funds = self._budget()
        budget = funds.available if funds else 0
        if snap.has_grey_trash:
            service["space"] = 4
        # Respect the addon's low-stock threshold, money reserve and mana class.
        if budget and snap.free_bag_slots:
            service["food"] = 5
            if snap.uses_mana:
                service["water"] = 5
        location = (snap.x,snap.y)
        risk = max(self.yields.risk(snap.zone_hash,p,now,snap.level)
                   for p in (location,SHOP_OUTSIDE,SHOP_INSIDE))
        if self.supply_trip:
            if now-self.supply_trip[1] >= 100 or risk >= .8:
                self._record_trip(now,failed=True)
                self._end_supply()
                return
            if not planner.fresh or "open_shop" in self.conditions.pending:
                cmds = []
                self._stop_walk(cmds)
                return BotStep("QUEST_WAIT","复核补给状态",cmds,tick_hint=.2)
            if not any(k in service and planner.stocks[k].last is not None
                       and planner.stocks[k].last < service[k] for k in self.service_keys):
                self._end_supply()
                return
            return self._approach_merchant(snap,frame,now,w,h,"supply")
        self.goal_review_at = now+5
        if (self.conditions.blocked((self.conditions.owner,"open_shop"),now)
                or self.conditions.blocked((self.conditions.owner,"capacity"),now)
                or self.conditions.recent("target",now,1) or self.conditions.recent("tooltip",now,.7)):
            service.clear()
        current = self.field_type
        alt = HUNT_KEYS.get(snap.alternate_key)
        switchable = (current in HUNT_SPOTS and alt and current != alt
                      and now >= self.yields.switch_after and now-planner.started >= 35
                      and not self.indoor_trail.inside and snap.quest_remaining > 1)
        if not service and not switchable:
            return
        work, approach = self._field_value(snap,current,now) if current in HUNT_SPOTS else ((.03,0.,0.),0.)
        choices = {"continue": work}
        switch_time = 0.
        if switchable:
            choices["switch"], detour = self._field_value(snap,alt,now)
            switch_time = 15 + max(0,detour-approach)
        travel = 10 + self.grid.dist_yards(*location,*SHOP_OUTSIDE)/5
        stall = min(self.yields.clock-self.yields.objective_at,now-planner.started)
        if planner.economy.measured:
            stall = min(stall,max(0,now-planner.economy.measured-travel))
        goals = planner.generate(now, remaining=snap.quest_remaining, choices=choices, service=service,
                                 travel=travel,risk=risk,stall=stall,
                                 budget=budget,prices={"food":1,"water":1},funds=funds,switch_time=switch_time)
        goal = goals[0]
        if len(goals)>1:
            self.vision_events.append(dict(event="goal_review",selected=goal.action,
                scores={g.action:round(g.score,3) for g in goals}, resources=list(goal.resources),
                travel_s=round(travel+planner.economy.extra_time(now),1), switch_s=round(switch_time,1),
                funds=vars(funds) if funds else None,coverage_s={k:round(eta,1) for k,v in planner.stocks.items()
                                                   if (eta:=v.seconds_left()) is not None}))
        if goal.action == "service":
            self._begin_supply(now,goal.resources,travel)
            return self._approach_merchant(snap,frame,now,w,h,"supply")
        if goal.action == "switch":
            step = self._review_objective(snap,now,blocked=True)
            if step:
                step.reason = "备选任务综合收益更高，等待任务簿确认切换"
            return step

    def _fulfil_requirements(self, snap, frame, now, w, h):
        model = self.conditions
        if (self.horizon.owner and snap.free_bag_slots is not None
                and (snap.free_bag_slots or self.quest_phase in ("kill","explore") or self.service_keys)):
            return self._long_term_goal(snap, frame, now, w, h)
        if (not model.owner or not snap.ready or snap.mode in (1,2,3) or snap.dialog_open
                or self.quest_phase != "objective" or not snap.quest_key or not snap.quest_remaining
                or snap.objective_kill is not False or snap.guide_x is not None or snap.target_is_quest
                or snap.has_live_hostile_target or snap.turnin_code in TURNINS or snap.hover_corpse
                or snap.object_needed or self.discovery.pending or self.repair_active
                or snap.low_durability or self._exiting() or self.indoor_search or self.yields.pending
                or snap.mission_code != 12 or self.field_type == "grave"):
            self._end_supply()
            return
        if snap.free_bag_slots != 0:
            return
        if model.recent("target",now,1) or model.recent("tooltip",now,.7):
            self._end_supply()
            return
        if self.supply_trip and now-self.supply_trip[1] >= max(100, 2*self.supply_estimate+30):
            model.exclude((model.owner,"open_shop"),now,90)
            self._record_trip(now,failed=True)
            self._end_supply()
        if not model.fresh and self.supply_trip:
            cmds = []
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "复核背包状态", cmds, tick_hint=.25)
        if not model.confirmed("space",False):
            return
        if "capacity" in model.pending or "open_shop" in model.pending:
            cmds = []
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT","复核商店和背包变化",cmds,tick_hint=.2)
        chain = model.resolve(("space",), {
            "space": (("capacity",("surplus","shop")),),
            "shop": (("open_shop",("merchant",)),)
        },now)
        if (chain and chain[0]=="open_shop" and now>=self.horizon.economy.blocked_until
                and (self.supply_trip or self.yields.risk(snap.zone_hash,(snap.x,snap.y),now,snap.level)<.8)):
            if not self.supply_trip:
                self._begin_supply(now,estimate=10+self.grid.dist_yards(snap.x,snap.y,*SHOP_OUTSIDE)/5)
                self.vision_events.append(dict(event="prerequisite_plan",missing="space",steps=list(chain)))
            return self._approach_merchant(snap,frame,now,w,h,"supply")
        self._end_supply()
        # Only known kill objectives are independent of inventory space.
        if HUNT_KEYS.get(snap.alternate_key) in ("skeleton","young_spider","night_spider"):
            switch = self._review_objective(snap,now,blocked=True)
            if switch:
                self.vision_events.append(dict(event="prerequisite_defer",missing="space"))
                return switch


    @staticmethod
    def _zone_distance(zone, start, end):
        return dist_yards(*start, *end, zone_hash=zone)

    def _drop_transfer(self):
        self.itinerary.leg = None
        self._clear_gate_waypoint()

    def _clear_gate_waypoint(self):
        if self.quest_route and self.quest_route[-1].tag == "zone_gate":
            self.quest_route.clear()
            self.local_subpath.clear()
            self.quest_travel = QuestTravel()
            self.terrain.cancel()

    def _schedule_work(self, snap, now):
        if not (snap.quest_strip_present and snap.v2_ready and snap.has_coords and snap.zone_hash):
            self._drop_transfer()
            return
        delivery = snap.turnin_code if snap.turnin_code in TURNINS else None
        if delivery != self.receipt:
            self.receipt = None
        order = WorkOrder.build(
            snap.quest_key, snap.objective_stage2, snap.objective_kill, snap.quest_remaining,
            delivery, self.discovery.pending is not None,
            snap.target_is_quest or snap.object_needed or self.discovery_cursor is not None,
            bool(self.handoff and self.handoff[0] == delivery and 0 <= now-self.handoff[3] < 2),
            snap.mode == 2)
        if order == self.work_order:
            return
        previous = self.work_order
        self.work_order = order
        self.next_route_check = now
        if not order or not previous or order.owner != previous.owner:
            self._drop_transfer()
            self.itinerary.destination = None
        if order:
            self.vision_events.append(dict(event="order_steps", owner=list(order.owner), steps=list(order.steps)))

    def _remote_goals(self, order):
        if order.owner[0] == "delivery":
            receiver = self.itinerary.receivers.get(order.owner[1])
            if receiver and 0 <= time.time()-receiver[2] < 604800:
                return {receiver[0]: receiver[1]}
            return {}
        _, key, stage, kill = order.owner
        suffix = f"/{key}/{int(stage)}/{int(kill)}"
        goals = {}
        for task in self.discovery.skills:
            if task.endswith(suffix):
                prefix = task.removesuffix(suffix)
                skill = self.discovery.recall(task)
                if skill and prefix.isdecimal() and len(prefix) <= 5:
                    goals[int(prefix)] = skill[1]
        return goals

    def _execute_order(self, snap, frame, now):
        order = self.work_order
        routes = self.itinerary
        zone, pos = snap.zone_hash, (snap.x, snap.y)
        delivery = order.owner[0] == "delivery"
        if (not snap.ready or not snap.v2_ready or not snap.quest_strip_present or not snap.has_coords
                or not zone or snap.combat or snap.target_on_me or snap.player_dead or snap.player_ghost
                or snap.drowning or snap.dialog_open or snap.mode in (1, 2, 3) or snap.service_panel
                or snap.inventory_panel or self._exiting() or self.indoor_search or self.repair_active
                or snap.guide_x is not None or self.quest_wait_dialog_until or snap.hp_critical
                or snap.need_food or snap.need_water or self.field_type or snap.hover_corpse
                or (not delivery and (self.quest_phase not in ("kill","objective")
                    or self.plan_key != snap.quest_key or order.steps[0] != "locate"
                    or (not snap.objective_kill and snap.free_bag_slots == 0)))):
            self._drop_transfer()
            return
        if delivery and (order.steps[0] == "reward" or
                         self.receipt == order.owner[1] and now-self.receipt_at < 3):
            self._drop_transfer()
            cmds = []
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "等待交付回执或任务簿更新", cmds, tick_hint=.25)
        if not routes.gates and not routes.receivers:
            return
        if routes.candidate:
            cmds = []
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "跨区后复核坐标", cmds, tick_hint=.12)
        if not routes.leg and now < self.next_route_check:
            return

        def risk(area, point):
            if area == zone and self.grid.is_blocked(self.grid.to_cell(*point)):
                return 1.
            return self.yields.risk(area, point, now, snap.level)

        if routes.leg:
            gate = routes.leg.gate
            if (routes.leg.owner != order.owner or gate.source != zone or risk(zone,gate.exit) >= .8
                    or risk(gate.target,gate.entry) >= .8):
                self._drop_transfer()
            elif routes.stalled(now,self.grid.dist_yards(*pos,*gate.aim)):
                self.vision_events.append(dict(event="gate_stalled", target=gate.target))
                self._drop_transfer()
        if not routes.leg:
            self.next_route_check = now+2
            goals = self._remote_goals(order)
            if not goals:
                return
            if zone in goals:
                # Only own the last mile of a transfer we initiated. Local
                # objectives otherwise stay with their existing controllers.
                if routes.destination != (order.owner, zone):
                    return
                point = goals[zone]
                distance = self.grid.dist_yards(*pos, *point)
                if distance <= 5 or risk(zone, point) >= .8:
                    routes.destination = None
                    return
                gate = Gate(zone, zone, point, point, point)
                routes.leg = Leg(gate, order.owner, distance, now, now)
        if not routes.leg:
            pressure = int(snap.hp_pct < 60) + int(snap.free_bag_slots in (0,1))
            goals = {area:p for area,p in goals.items() if risk(area,p) < .8}
            path = routes.choose(zone, pos, goals, now, self._zone_distance, risk, pressure)
            if not path:
                return
            gate, destination, cost = path
            routes.destination = (order.owner, destination)
            routes.leg = Leg(gate, order.owner, self.grid.dist_yards(*pos,*gate.aim), now, now)
            self.next_route_check = now
            self.vision_events.append(dict(event="zone_route", target=gate.target, destination=destination,
                score=round(cost,2), reliability=round(gate.reliability,3)))
        gate = routes.leg.gate
        if gate.target == zone and self.grid.dist_yards(*pos, *gate.aim) <= 5:
            routes.destination = None
            self._drop_transfer()
            cmds = []
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "已到达，重新核对目标", cmds, tick_hint=.15)
        if not self.quest_route or self.quest_route[-1].tag != "zone_gate":
            self.quest_route = [NavNode(id=-901,x=gate.aim[0],y=gate.aim[1],tag="zone_gate")]
            self.quest_travel = QuestTravel()
            self.local_subpath.clear()
            self.terrain.cancel()
        label = "接近已验证地点" if gate.target == zone else f"跨区前往 {gate.target}"
        return self._navigate_quest(snap,frame,now,label)


    def _survey_area(self):
        x, y = self.grid.aspect
        return f"{self.grid.zone_hash}/{x:.2f}/{y:.2f}/{self.grid.cell_yards}"

    def _discovery_task(self, snap):
        goal = self.quest_state.goal
        if self.quest_state.waiting or (snap.combat and goal and snap.quest_key != goal.key):
            return None
        if (self.mode == "quest" and self.vision_first and not self.field_type and snap.v2_ready
                and snap.has_coords and snap.zone_hash and snap.quest_strip_present and snap.quest_key
                and snap.quest_remaining is not None and not (snap.player_dead or snap.player_ghost
                    or snap.service_panel or snap.inventory_panel or snap.drowning)):
            return f"{snap.zone_hash}/{snap.quest_key}/{int(bool(snap.objective_stage2))}/{int(bool(snap.objective_kill))}"

    def _skill_context(self, snap):
        x, y = self._quest_cell(snap.x, snap.y)
        return (f"collect/{snap.mission_code}/{int(bool(snap.objective_stage2))}",
                f"{snap.zone_hash}/{x}/{y}", str(snap.quest_key))

    def _observe_control(self, snap, now, valid):
        # Use naturally quiet intervals. Never delay the controller for training.
        if (not valid or not self._discovery_task(snap) or snap.objective_kill is not False
                or snap.target_on_me or snap.target_is_quest or snap.hover_corpse
                or snap.mode in (1, 2, 3) or snap.turnin_code in TURNINS or self.w_held
                or self.discovery.pending or self.discovery_cursor or snap.object_needed
                or snap.free_bag_slots == 0 or now < self.turn_busy_until):
            self.control_window = None
            return
        owner = self._skill_context(snap)
        pos = snap.x, snap.y
        window = self.control_window
        if (not window or window.owner != owner or not 0 <= now-window.last <= 3
                or self.grid.dist_yards(*pos, *window.origin) > 2
                or snap.quest_remaining > window.remaining):
            self.control_window = (ControlWindow(owner, pos, now, now, snap.quest_remaining,
                                                 snap.sample_seq) if snap.quest_remaining else None)
            return
        result = window.update(now, snap.quest_remaining, snap.sample_seq)
        if result is not None:
            self.learned.record(*owner, (), result)
            self.control_window = None

    @staticmethod
    def _hover_token(frame, point):
        # Small colour descriptor, invariant to position and overall brightness.
        h, w = frame.shape[:2]
        x, y = round(point[0]*w), round(point[1]*h)
        patch = frame[max(0,y-4):y+5, max(0,x-4):x+5, :3]
        channels = patch.mean(axis=(0, 1))
        spread = float(np.ptp(channels))
        if spread < 24:
            return "hover:neutral"
        return "hover:" + bytes(round(float(v)) for v in (channels-channels.min())*32/spread).hex()

    def _rank_inspections(self, snap, frame, candidates):
        scene, site, _ = self._skill_context(snap)
        if len(candidates) < 2 or not self.learned.rows:
            return candidates[:3]
        tokens = {p:self._hover_token(frame, p) for p in candidates}
        palette = {t:bytes.fromhex(t[6:]) for t in tokens.values() if t != "hover:neutral"}

        def project(action):
            # Match only to visible prototypes. Two close historical samples
            # cannot transitively merge two different current candidates.
            if not action.startswith("hover:") or len(action)!=12 or not palette:
                return action
            try:
                sample = bytes.fromhex(action[6:])
            except ValueError:
                return action
            if len(sample) != 3:
                return action
            distance, token = min((math.dist(sample, color), t) for t,color in palette.items())
            return token if distance <= 3 else action

        skills = self.learned.discover(scene, site, project=project, alternatives=True)
        if not skills:
            return candidates[:3]
        preferred = {}
        for skill in skills:
            preferred.setdefault(skill.steps[0], skill)
        scores = {p: preferred.get(token) if token in palette else None for p, token in tokens.items()}
        candidates.sort(key=lambda p: scores[p].lift if scores[p] else 0, reverse=True)
        if candidates and (best := scores[candidates[0]]):
            self.vision_events.append(dict(event="skill_prior", steps=list(best.steps),
                                           sites=best.sites, lift=round(best.lift, 3)))
        return candidates[:3]

    def _propose_discovery(self, snap, now, kind, point=None):
        task = self._discovery_task(snap)
        if task and self.discovery.propose(task, kind, (snap.x, snap.y), snap.quest_remaining,
                                           now, snap.sample_seq, point):
            self.vision_events.append(dict(event="objective_hypothesis", task=task, kind=kind))

    def _observe_discovery(self, snap, now):
        task = self._discovery_task(snap)
        model = self.discovery
        if not task or snap.dialog_open or snap.mode in (1, 2, 3):
            self.learned.trace = None
            model.pending = model.previous = None
            self.discovery_enemy = self.discovery_cursor = None
            return
        pos = snap.x, snap.y
        # A combat credit is a candidate only if the previous target was tagged.
        if self.discovery_enemy:
            owner, at, credits, remaining, sample, previous_pos, target_seq = self.discovery_enemy
            if (owner != task or now-at > 2 or snap.target_seq != target_seq):
                self.discovery_enemy = None
            elif (0 < now-at <= 2 and snap.combat_credits is not None
                    and self.grid.dist_yards(*previous_pos, *pos) < 12
                    and snap.combat_credits > credits and remaining > 0):
                if model.propose(task, "enemy", pos, remaining, at, sample):
                    self.vision_events.append(dict(event="objective_hypothesis", task=task, kind="enemy"))
                self.discovery_enemy = None
        if snap.combat and snap.target_is_quest and not snap.target_dead and snap.combat_credits is not None:
            self.discovery_enemy = task, now, snap.combat_credits, snap.quest_remaining, snap.sample_seq, pos, snap.target_seq
        if snap.combat or snap.target_on_me:
            self.learned.trace = None
            self.discovery_cursor = None
            if model.pending and model.pending.kind != "enemy":
                model.pending = None
        trial = model.pending
        if self.learned.trace and (not snap.ready or self.learned.trace[:3] != self._skill_context(snap)):
            self.learned.trace = None
        outcome = model.observe(task, pos, snap.quest_remaining, now, snap.sample_seq, self.grid.dist_yards)
        if outcome:
            if trial.kind == "object" and self.learned.trace:
                proven = outcome == "verified"
                negative = (outcome in ("unconfirmed", "retired", "reverted")
                            and self.conditions.confirmed("remaining", trial.remaining))
                if (proven or negative) and snap.free_bag_slots != 0 and not snap.target_is_quest:
                    self.learned.finish(proven)
                self.learned.trace = None
            if outcome == "verified":
                self.quest_spawn_cooling.pop(self._quest_cell(*trial.position), None)
                self.recheck_object = None
            elif (trial.kind == "object" and trial.point and outcome in ("unconfirmed","retired","reverted")
                    and self.conditions.confirmed("remaining", trial.remaining)
                    and self.grid.dist_yards(*trial.position, *pos) < 3
                    and snap.free_bag_slots != 0 and not snap.target_is_quest):
                key = ((task, self._quest_cell(*pos)), trial.point)
                self.conditions.exclude(key, now, 45)
                self.recheck_object = task, pos, now
                self.discovery_scan_at = now
                self.survey_arrived = task
                self.vision_events.append(dict(event="effect_replan", action="object",
                                               reason=outcome, point=list(trial.point)))
            self.vision_events.append(dict(event="objective_validation", task=trial.task,
                                           kind=trial.kind, result=outcome))

    def _survey_goal(self, snap, now):
        grid = self.grid
        pos = snap.x, snap.y
        task = self._discovery_task(snap)
        def usable(x, y):
            return (0 < x < 100 and 0 < y < 100 and not grid.is_blocked(grid.to_cell(x, y))
                    and not self.conditions.blocked((task,"empty_site",self._quest_cell(x,y)),now)
                    and self.quest_spawn_cooling.get(self._quest_cell(x, y), 0) <= now
                    and not self._repel_dropped_spot(x, y, now)
                    and self.yields.risk(snap.zone_hash, (x, y), now, snap.level) < .8)

        skill = self.discovery.recall(task)
        if skill and usable(*skill[1]) and 6 < grid.dist_yards(*pos, *skill[1]) <= QUEST_SEARCH_MAX_YD:
            if not grid.line_has_obstacle(*pos, *skill[1]):
                self.vision_events.append(dict(event="objective_reuse", kind=skill[0], goal=list(skill[1])))
                return skill[1]

        def clear(a, b):
            return not grid.is_blocked(b) and not grid.is_edge_blocked(a, b)

        def eligible(cell):
            point = grid.to_map(*cell)
            return (9 <= grid.dist_yards(*pos, *point) <= 55 and usable(*point)
                    and not grid.line_has_obstacle(*pos, *point))

        frontier = self.discovery.trail.frontier(self._survey_area(), grid.to_cell(*pos),
                                                 grid.free, clear, eligible)
        if frontier:
            point = grid.to_map(*frontier)
            self.vision_events.append(dict(event="survey_frontier", cell=list(frontier), goal=list(point)))
            return point

    def _inspect_unknown(self, snap, frame, now, task):
        # Propose one hover only. Even a learned location needs a fresh matching tooltip.
        if (not task or not snap.ready or snap.combat or snap.dialog_open or snap.target_on_me
                or snap.mode in (1, 2, 3) or snap.turnin_code in TURNINS
                or snap.target_is_quest or snap.objective_kill or snap.free_bag_slots == 0):
            self.discovery_cursor = None
            return
        if self.discovery.pending and self.discovery.pending.kind == "object":
            return BotStep("QUEST_WAIT", "核对交互后的任务计数", tick_hint=.15)
        if self.recheck_object:
            owner, pos, at = self.recheck_object
            if owner != task or now-at > 3 or self.grid.dist_yards(*pos,snap.x,snap.y) >= 3:
                self.recheck_object = None
            elif snap.object_needed and now-at < 1:
                cmds = []
                self._stop_walk(cmds)
                if not self.conditions.blocked((task,"park"),now):
                    self.conditions.exclude((task,"park"),now,1)
                    cmds.append(Command(op="mouse_move", x=int(.04*frame.shape[1]), y=int(.95*frame.shape[0])))
                return BotStep("QUEST_WAIT","移开鼠标，复核未生效的交互",cmds,tick_hint=.15)
        if self.discovery_cursor:
            owner, at, pos, facing, point, seq, rest = self.discovery_cursor
            if now-at < .1:
                return BotStep("QUEST_WAIT", "等待新悬停提示", tick_hint=.1)
            self.discovery_cursor = None
            current = read_minimap_facing(frame)
            fresh = (owner == task and now-at <= .65
                    and (seq is None or seq != snap.sample_seq)
                    and self.grid.dist_yards(*pos, snap.x, snap.y) < 1 and current is not None
                    and abs(angle_diff_deg(facing, current)) < 12 and not self.discovery.pending
                    and not self.w_held and now >= self.turn_busy_until)
            if (fresh and snap.object_needed and not snap.hover_friendly
                    and not snap.hover_corpse and not snap.hover_quest_enemy):
                self.learned.extend("interact")
                self._propose_discovery(snap, now, "object", point)
                return BotStep("QUEST_OBJECT", "任务提示已确认，尝试交互并验证进度",
                               [Command(op="mouse_click", button="right", x=round(point[0]*frame.shape[1]),
                                        y=round(point[1]*frame.shape[0]))], tick_hint=.2)
            if fresh and not snap.object_needed and rest:
                point = rest[0]
                self.learned.extend(self._hover_token(frame, point))
                self.discovery_cursor = task, now, pos, facing, point, snap.sample_seq, rest[1:]
                return BotStep("QUEST_OBJECT", "未命中任务提示，检查下个候选",
                               [Command(op="mouse_move", x=round(point[0]*frame.shape[1]),
                                        y=round(point[1]*frame.shape[0]))], tick_hint=.15)
        if (snap.object_needed and not self.recheck_object) or self.w_held or now < max(self.discovery_scan_at, self.turn_busy_until):
            return
        skill = self.discovery.recall(task)
        near = skill and skill[2] and self.grid.dist_yards(snap.x, snap.y, *skill[1]) < 6
        if not near and self.survey_arrived != task:
            return
        self.survey_arrived = None
        self.discovery_scan_at = now + 5
        facing = read_minimap_facing(frame)
        if facing is None:
            return
        h, w = frame.shape[:2]
        candidates = [skill[2]] if near else []
        candidates.extend((x/w, y/h) for x,y in box_candidates(frame)
                          if (x,y) != (w//2, round(.375*h)) and .2*w < x < .8*w and .2*h < y < .8*h)
        cell = self._quest_cell(snap.x, snap.y)
        candidates = [p for p in dict.fromkeys(candidates)
                      if not self.conditions.rejected_point((task,cell),p,now)]
        candidates = self._rank_inspections(snap, frame, candidates)
        if self.recheck_object:
            self.recheck_object = None
            if snap.object_needed or not candidates:
                self.conditions.exclude((task,"empty_site",cell),now,45)
                if snap.object_needed:
                    self.conditions.exclude((task,"stale_tooltip",cell),now,4)
                self.vision_events.append(dict(event="object_relocate",task=task))
                return
        if candidates:
            point = candidates[0]
            self.learned.start(*self._skill_context(snap), self._hover_token(frame, point))
            self.discovery_cursor = task, now, (snap.x, snap.y), facing, point, snap.sample_seq, candidates[1:]
            return BotStep("QUEST_OBJECT", "检查候选物体的任务提示",
                           [Command(op="mouse_move", x=round(point[0]*w), y=round(point[1]*h))], tick_hint=.15)

    def _unmapped_objective(self, snap, frame, now):
        """Bound exploration when an item objective has no known destination."""
        if (self.quest_phase != "objective" or not self.plan_key or not snap.has_coords
                or not snap.quest_remaining or snap.guide_x is not None):
            return None
        pos = (snap.x, snap.y)
        key = (snap.zone_hash, self.plan_key, snap.quest_remaining)
        stage = snap.objective_stage2, snap.objective_kill
        if self.unmapped_key != key or self.unmapped_stage != stage:
            if self.unmapped_stage != stage:
                self.quest_search.pop(self.plan_key, None)
            self.unmapped_stage = stage
            self.discovery_cursor = self.survey_arrived = None
            if self.quest_route and self.quest_route[-1].tag == "objective_probe":
                self.quest_route.clear()
                self.local_subpath.clear()
                self.quest_travel = QuestTravel()
            self.unmapped_key = key
            self.unmapped_origin = pos
            self.unmapped_since = now
            self.vision_events.append(dict(event="unmapped_objective", key=self.plan_key,
                                          remaining=snap.quest_remaining, origin=list(pos)))
        # A fresh kill outside the sweep is live-mob evidence: re-centre on it before probing.
        self._rebase_unmapped_on_kill(now)
        task = self._discovery_task(snap)
        inspection = self._inspect_unknown(snap, frame, now, task)
        if inspection:
            return inspection
        # Leave direct observations, nearby objects, visible turn-in '?' markers, and
        # opportunistic safe-level mobs during unknown-area searches to the usual handlers.
        cell = self._quest_cell(*pos)
        tooltip_key = (task,"stale_tooltip",cell)
        if not snap.object_needed:
            self.conditions.avoid.pop(tooltip_key, None)
        stale = self.conditions.blocked(tooltip_key,now)
        if (snap.object_needed and not stale) or snap.target_is_quest or snap.target_on_me:
            return None
        if snap.any_quest_complete and any(m.kind == "gold_qmark" for m in self.quest_scan_cache):
            return None
        max_adds = 3 if snap.level <= 5 else 2
        if (
            snap.has_live_hostile_target
            and not snap.target_dead
            and (snap.target_in_melee or snap.target_in_follow)
            and (not snap.v2_ready or snap.target_level <= snap.level + 1)
            and snap.hp_pct >= 75
            and now >= self.acquire_cooldown_until
            and self._add_count(self.tick_plates) <= max_adds
            and (now - self.last_combat_kill_at) >= 4.0
        ):
            return None
        distance = self.grid.dist_yards(*pos, *self.unmapped_origin)
        skill = self.discovery.recall(task)
        if (now-self.unmapped_since < (6 if skill else 45) and distance < 60
                and not self.conditions.blocked((task,"empty_site",cell),now)):
            return None
        cmds = []
        if not self.quest_route or self.quest_route[-1].tag != "objective_probe":
            self._stop_walk(cmds)
            self._end_tab_scan()
            self.terrain.cancel()
            self.local_subpath.clear()
            self.vision_detour_heading = None
            if self.visual_objective is not None:
                self.clear_visual_objective("任务没有进展，返回有界搜索")
            # Never rebase onto the end of an unrelated detour.
            origin = self.unmapped_origin
            book = self.quest_search.get(self.plan_key)
            if book is None or dist_yards(*origin, book["ox"], book["oy"]) > QUEST_SEARCH_MAX_YD:
                self.quest_search[self.plan_key] = book = dict(
                    ox=origin[0], oy=origin[1], r=QUEST_SEARCH_RING_YD, i=self._sweep_index())
            # No radius cap here: the old `min(60, r)` pinned the sweep to a 60-yard disc
            # around the origin. Inside a town that disc is all walls, so every probe landed
            # in a building, failed, cooled for 90 s and came back -- eight minutes of walking
            # in a 30x40-yard box with zero kills.
            if distance > 95:
                # Drifted far from the anchor (teleport/death/respawn): walk back first.
                goal = origin
            else:
                goal = self._survey_goal(snap, now)
                if goal is None:
                    spot = self._quest_search_step(self.plan_key, snap, now)
                    if not spot:
                        return BotStep("QUEST_WAIT", "附近没有安全探索点", cmds, tick_hint=.5,
                                       recovery="survey")
                    goal = spot[:2]
            d0 = self.grid.dist_yards(*pos, *goal)
            self.quest_route = [NavNode(id=-199, x=goal[0], y=goal[1], tag="objective_probe")]
            self.quest_travel = QuestTravel()
            self.probe_deadline = now + max(16.0, min(75.0, d0 / 2.4 + 10.0))
            self.probe_start_dist = d0
            self.vision_events.append(dict(event="objective_probe", key=self.plan_key,
                                          pos=list(pos), goal=list(goal), r=round(book["r"], 1)))
            return BotStep("QUEST_REROUTE", f"任务 {self.plan_key} 未知位置，切换到分区搜索", cmds)
        goal = self.quest_route[-1]
        arrived = self.grid.dist_yards(*pos, goal.x, goal.y) <= 5
        if arrived or now>=self.probe_deadline:
            book = self.quest_search.get(self.plan_key)
            cell = self._quest_cell(goal.x, goal.y)
            if arrived:
                self.survey_arrived = task
                # The corner is empty, but we can stand in it: carry the sweep OUTWARD along the
                # same bearing (straight frontier drift) instead of rotating +47 deg on every
                # 30-yd hop (which closed into a 37-yd regular octagon after 8 steps!). Cool the
                # empty cell for 5 minutes so we do not bounce back into cleared pockets.
                self.quest_spawn_cooling[cell] = now + 300.0
                if book is not None:
                    keep_i = (float(book.get("i", 0.0)) - 1.0) % 8.0
                    book["ox"], book["oy"] = goal.x, goal.y
                    book["r"] = QUEST_SEARCH_RING_YD
                    book["i"] = keep_i
                    book["fails"] = 0
                self.unmapped_origin = (goal.x, goal.y)
                self.vision_events.append(dict(event="probe_reached", key=self.plan_key,
                                              pos=list(pos), goal=[goal.x, goal.y]))
            else:
                # Could not get there (walls, fences, wrong pocket): do not re-probe the same
                # ring for the next 3 minutes -- cool the cell longer and widen the sweep so
                # the next probe leaves the blocked block instead of circling it.
                self.quest_spawn_cooling[cell] = now + 180.0
                if book is not None:
                    book["fails"] = int(book.get("fails", 0)) + 1
                    book["r"] = min(QUEST_SEARCH_MAX_YD, max(book["r"] * 1.5, book["r"] + 20.0))
                    book["i"] = self._sweep_index()
                self.vision_events.append(dict(event="probe_timeout", key=self.plan_key,
                                              pos=list(pos), goal=[goal.x, goal.y],
                                              fails=int(book.get("fails", 0)) if book else None,
                                              r=round(book["r"], 1) if book else None))
            self.quest_route.clear()
            self.local_subpath.clear()
            self._stop_walk(cmds)
            if self._plate_list(frame, now):
                cmds.append(self._select_enemy(snap))
                self.next_action_at = now+.35
            elif snap.has_live_hostile_target and not (snap.target_in_melee or snap.target_in_follow):
                cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
                self.next_action_at = now+.15
            return BotStep("SCAN", f"任务 {self.plan_key} 复查附近目标，下一步换区", cmds)
        return self._navigate_quest(snap, frame, now, f"任务 {self.plan_key} 分区搜索")

    def _ranking(self,snap,field,now):
        if field == self.field_type:
            blocked,dense = self.field_attempts.blocked,self.camp.risk_until
        else:
            blocked,dense = self._field_cooldowns.get(field, ((),{}))
        spots = HUNT_SPOTS.get(field,())
        remembered = [(p,None,now+1) for p in spots
                      if self.experiences.failures.blocked(snap.zone_hash,"spot:"+field,p)]
        return rank(self.yields,snap,field,spots,now,[*blocked,*remembered],dense)

    def _combine_nearby(self,snap,now):
        # A ready delivery may wait once for a different objective already in
        # reach. Never defer a hand-in we started, or one after a death.
        field = HUNT_KEYS.get(snap.quest_key)
        code = DELIVERY.get(snap.quest_key)
        if (snap.alternate_key is None or not self._in_deathknell(snap)
                or snap.turnin_code not in TURNINS or self.active_turnin or not field
                or snap.turnin_code==code or snap.objective_stage2 or not snap.quest_remaining
                or snap.quest_remaining > 2 or snap.low_durability or snap.player_dead or snap.player_ghost
                or snap.dialog_open or snap.free_bag_slots==0):
            return snap
        pos = snap.x,snap.y
        if (not any(dist_yards(*pos,*HUNT_SPOTS[field][i])<=25
                    for i in self._ranking(snap,field,now).scores)
                or self.yields.risk(snap.zone_hash,pos,now,snap.level) >= .8):
            return snap
        pair = (snap.turnin_code,snap.quest_key)
        if pair not in self.yields.bundles:
            self.yields.bundles[pair] = now+90
            self.vision_events.append(dict(event="bundle_nearby",delivery=pair[0],objective=pair[1]))
        if now < self.yields.bundles[pair]:
            self._bundle_active = True
            return replace(snap,turnin_code=0,any_quest_complete=False,
                           mission_code=12 if snap.mission_code==13 else snap.mission_code)
        return snap

    def _observe_tasks(self, snap, now):
        journal = self.continuity
        if not (snap.v2_ready and snap.quest_strip_present and snap.has_coords):
            journal.suspend()
            return
        key = f"{snap.zone_hash}/{snap.quest_key}"
        if snap.turnin_code in TURNINS:
            for title, code in DELIVERY.items():
                if code == snap.turnin_code:
                    journal.finish(f"{snap.zone_hash}/{title}")
        if snap.quest_key and snap.quest_remaining == 0:
            journal.finish(key)
        if (snap.combat or snap.player_dead or snap.player_ghost or snap.drowning or snap.target_on_me
                or snap.service_panel or snap.inventory_panel or snap.dialog_open
                or snap.mode in (1, 2, 3) or self._exiting() or self.indoor_search
                or self.field_type not in HUNT_SPOTS or self.plan_key != snap.quest_key
                or not snap.quest_remaining or not snap.ready or self.was_dead_or_ghost):
            journal.suspend()
            return
        stage = f"{self.quest_phase}/{self.field_type}/{int(bool(snap.objective_stage2))}"
        prior = journal.tasks.get(key)
        changed_while_paused = (journal.paused and prior is not None and
                                (prior.stage != stage or prior.remaining != snap.quest_remaining))
        slot = journal.observe(key, stage, snap.quest_remaining)
        if slot is None and not changed_while_paused:
            return
        # A saved slot is only a preference. Replan from the current pose with
        # today's exclusions instead of replaying the interrupted route.
        ranking = self._ranking(snap, self.field_type, now)
        usable = slot in ranking.scores and ranking.scores[slot] >= .6 * ranking.value
        self.field_index = slot if usable else ranking.best
        self.quest_route.clear()
        self.local_subpath.clear()
        self.quest_travel = QuestTravel()
        self.terrain.cancel()
        self.vision_events.append(dict(event="task_resume", key=snap.quest_key,
                                       saved=slot, selected=self.field_index, retained=usable))

    def _settle_switch(self,snap,now):
        plan = self.yields
        if plan.pending:
            expected,deadline = plan.pending
            reason = ("matched" if snap.quest_key==expected else
                      "delivery" if snap.turnin_code in TURNINS else
                      "death" if snap.player_dead or snap.player_ghost else
                      "timeout" if now>=deadline else None)
            if reason:
                if (reason == "matched" and snap.quest_strip_present and snap.v2_ready
                        and self.continuity.active == f"{snap.zone_hash}/{self.plan_key}"
                        and snap.quest_remaining and not (snap.player_dead or snap.player_ghost)):
                    self.continuity.divert(f"{snap.zone_hash}/{expected}", snap.quest_remaining)
                self.vision_events.append(dict(event="objective_receipt",expected=expected,
                    actual=snap.quest_key,matched=reason=="matched",reason=reason))
                plan.pending = None

    def _recover_blocked(self, step, snap, frame, now):
        """Only the current owner can propose an alternative. Never queue a macro."""
        search, kind = self.search, step.recovery
        self._settle_probe_trial(snap, now)
        goal = (kind, snap.zone_hash, snap.quest_key,
                self.effects[kind].goal if kind in self.effects else self.field_type)
        if search.pending and (search.goal != goal or snap.combat or snap.drowning or snap.dialog_open):
            matched = (search.pending == "switch" and any(
                e["event"] == "objective_receipt" and e["matched"] for e in self.vision_events))
            cleared = (search.pending == "map" and snap.v2_ready and not snap.inventory_panel
                       and not snap.service_panel)
            moved = (search.pending.startswith("advance") and snap.has_coords
                     and snap.zone_hash == search.goal[1] and not (snap.combat or snap.player_dead or snap.drowning)
                     and dist_yards(*self.probe_origin, snap.x, snap.y) >= 1)
            self.vision_events.append(dict(event="probe_end", action=search.pending,
                result="confirmed" if matched or cleared or moved else "context_changed"))
        if not kind or snap.combat or snap.drowning or snap.player_dead or snap.dialog_open:
            self.probe_trial = self.turn_trial = None
            search.reset()
            return step
        if search.goal != goal:
            self.probe_trial = self.turn_trial = None
            self.probe_after = now
            self.probe_heading = self.probe_origin = None
        search.enter(goal, now)
        if now < self.probe_after or step.commands:
            return step
        self.probe_after = now + .5
        heading = read_minimap_facing(frame) if kind in ("reroute", "resurrect") else None
        if search.pending:
            action = search.pending
            confirmed = False
            if action in ("LEFT", "RIGHT") and heading is not None:
                confirmed = abs(angle_diff_deg(heading, self.probe_heading)) < 14
            elif action.startswith("advance") and snap.has_coords:
                confirmed = dist_yards(*self.probe_origin, snap.x, snap.y) >= 1.0
            result = search.observe(now, confirmed)
            if result is None:
                return step
            self.vision_events.append(dict(event="probe_end", action=action, result=result))
            if action in ("LEFT", "RIGHT") and not confirmed:
                self.turn_trial = None
            if confirmed and action.startswith("advance"):
                if kind == "reroute":
                    if self.effects[kind].request(now, self.vision_events, kind, evidence=True):
                        self.quest_travel.replan_at = now
                elif (kind == "resurrect" and snap.player_ghost and snap.v2_ready and snap.has_corpse_coords
                      and snap.recovery_state != 1 and not (snap.inventory_panel or snap.service_panel)):
                    target = snap.corpse_x, snap.corpse_y
                    remaining = dist_yards(snap.x, snap.y, *target)
                    closer = dist_yards(*self.probe_origin, *target) - remaining
                    # A verified closer position shares the single bonus with a late prompt.
                    # Only the existing life-state handler can confirm resurrection.
                    if remaining < 2.5 and closer >= 1 and self.effects[kind].request(
                            now, self.vision_events, kind, evidence=True):
                        self.rez_attempts = self.effects[kind].attempts
                        self.next_action_at = now + 2
                        return BotStep("CORPSE_RUN", "已靠近尸体，再次尝试并核对存活状态",
                                       [self._cell(snap, CommandCell.RELEASE_OR_REZ)])
                return step
        if search.exhausted(now):
            self.vision_events.append(dict(event="recovery_exhausted", owner=kind,
                                           attempted=sorted(search.tried)))
            return BotStep("RECOVERY_EXHAUSTED", f"{kind} 无进展，安全备选已用尽",
                           [Command(op="stop_all")], done=True)
        if not snap.v2_ready or snap.mode in (1, 2, 3) or len(search.tried) >= search.limit:
            return step
        options = []
        if kind in ("field", "reroute") and self.field_type in HUNT_SPOTS:
            if self._review_objective(snap, now, blocked=True, evaluate=True):
                options.append(Option("switch", 10, 2, 2))
        if kind == "close_panel" and "map" not in search.tried:
            if detect_screen_context(frame).ui_modal == "world_map":
                options.append(Option("map", 5, 1, 2))
        angles = {}
        self.probe_scene = None
        if (heading is not None and snap.has_coords and not snap.target_on_me
                and not (snap.inventory_panel or snap.service_panel)
                and kind in ("reroute", "resurrect") and now >= self.turn_busy_until
                and now >= self.minimap_arrow_untrusted_until):
            angles = self._recovery_directions(options, kind, snap, frame, heading, now)
        choice = search.choose(options, now)
        if choice is None:
            self.probe_after = now + 2
            return step
        key = choice.key
        cmds = []
        self._stop_walk(cmds)
        if key == "switch":
            switch = self._review_objective(snap, now, blocked=True)
            if not switch or not switch.commands:
                return step
            cmds.extend(switch.commands)
        elif key in angles:
            delta = angles[key]
            hold = int(max(60, min(450, abs(delta) * 1000 / self.turn_rate_dps)))
            if not self._turn(cmds, key, hold, before_heading=heading, now=now):
                return step
            self.probe_heading = (heading + delta) % 360
            self.turn_trial = (*self.probe_scene, key) if self.probe_scene else None
        elif key.startswith("advance"):
            self.probe_origin = (snap.x, snap.y)
            if self.probe_scene and kind == "reroute":
                source = self.turn_trial or (*self.probe_scene, "forward")
                self.probe_trial = (source, snap.zone_hash, snap.quest_key, self.quest_travel.waypoint,
                                    self.probe_origin, now, snap.sample_seq)
            self.turn_trial = None
            cmds.append(Command(op="key_tap", key="W", hold_ms=320))
        elif key == "map":
            cmds.append(Command(op="key_tap", key="M", hold_ms=70))
        search.issued(choice, now)
        self.vision_events.append(dict(event="probe_start", owner=kind, action=key,
                                       scores={o.key: round(o.benefit-o.cost, 2) for o in options}))
        return BotStep("RECOVERY_PROBE", f"{kind} 尝试 {key}，等待反馈", cmds, tick_hint=.25)

    def _settle_probe_trial(self, snap, now):
        if not self.probe_trial:
            return
        source, zone, task, target, origin, started, sample = self.probe_trial
        if (not snap.v2_ready or not snap.has_coords or snap.zone_hash != zone or snap.quest_key != task
                or snap.player_ghost or snap.player_dead or snap.combat or snap.drowning or snap.target_on_me
                or snap.dialog_open or snap.service_panel or snap.inventory_panel or not snap.ready
                or now-started > 4):
            self.probe_trial = None
            return
        if now-started < .35 or (sample is not None and sample == snap.sample_seq):
            return
        gain = dist_yards(*origin, *target) - dist_yards(snap.x, snap.y, *target)
        if gain < 1 and now-started < 2:
            return
        scene, site, strategy = source
        self.continuity.record(scene, strategy, site, gain >= 1)
        # A confirmed turn alone has no movement credit. Compare the sequence
        # with walking straight from the same site, task and approach scene.
        steps = ("advance",) if strategy == "forward" else (strategy, "advance")
        if (target == self.quest_travel.waypoint and now > started
                and dist_yards(*origin, snap.x, snap.y, zone_hash=zone) <= 10*(now-started)+1.6):
            self.learned.record("route/"+scene, site, str(task), steps, gain >= 1)
        self.vision_events.append(dict(event="strategy_outcome", scene=scene, strategy=strategy,
                                       gain=round(gain, 2), success=gain >= 1))
        self.probe_trial = None

    def _recovery_directions(self, options, kind, snap, frame, heading, now):
        search = self.search
        forward = f"advance:{round(heading / 45) % 8}"
        if {"LEFT", "RIGHT", forward} <= search.tried:
            return {}
        pos = snap.x, snap.y
        if kind == "resurrect":
            if not snap.has_corpse_coords or snap.recovery_state in (1, 2):
                return {}
            target = snap.corpse_x, snap.corpse_y
            if dist_yards(*pos, *target) < 2.5:
                return {}
        else:
            target = self.quest_travel.waypoint
            if not target or not snap.ready or self._exiting() or self.indoor_trail.inside:
                return {}
        error = angle_diff_deg(heading, bearing_yards_deg(*pos, *target))
        scan = self._scan_corridor(frame)
        angles = {}
        if kind == "reroute" and scan.valid:
            # Transfer relative actions between similar views, never world coordinates.
            side = "ahead" if abs(error) < 20 else "left" if error < 0 else "right"
            flank = "even" if abs(scan.left_risk-scan.right_risk) < .15 else (
                "left" if scan.left_risk < scan.right_risk else "right")
            scene = f"{side}/{flank}/{int(scan.center_blocked)}/{int(scan.dead_end)}/{int(scan.slope_continuity > .55)}"
            site = f"{snap.zone_hash}/{int(snap.x)}/{int(snap.y)}"
            self.probe_scene = scene, site
        if kind == "reroute":
            for key, delta, risk in (("LEFT", -48, scan.left_risk), ("RIGHT", 48, scan.right_risk)):
                if scan.valid and risk >= .85:
                    continue
                side = (heading + delta) % 360
                if self.quest_travel.refused(pos, side) or self.quest_travel.collision_near(pos, side, now):
                    continue
                angles[key] = delta
                options.append(Option(key, 4, (risk if scan.valid else 1) + abs(error-delta)/180, 2))
        elif 16 < abs(error) <= 80:
            key = "RIGHT" if error > 0 else "LEFT"
            angles[key] = error
            options.append(Option(key, 4, 1, 2))
        if (abs(error) <= (16 if kind == "resurrect" else 70)
                and scan.valid and not scan.center_blocked and not scan.dead_end and scan.center_risk < .3
                and now >= self.w_block_until and not self.quest_travel.refused(pos, heading)
                and not self.quest_travel.collision_near(pos, heading, now)):
            rad = math.radians(heading)
            x = snap.x + 3 * math.sin(rad) / self.grid.aspect[0]
            y = snap.y - 3 * math.cos(rad) / self.grid.aspect[1]
            if 0 < x < 100 and 0 < y < 100 and not self.grid.line_has_obstacle(*pos, x, y):
                options.append(Option(forward, 6, 1 + scan.center_risk, 2))
        if self.probe_scene:
            skills = self.learned.discover("route/"+scene, site, ("advance",))
            for i, option in enumerate(options):
                if option.key not in angles and option.key != forward:
                    continue
                strategy = "forward" if option.key == forward else option.key
                bias = self.continuity.bias(scene, strategy, site)
                learned = next((s for s in skills if s.steps[0] == strategy), None)
                if learned and bias >= 0:
                    bias = max(bias, 3 * learned.lift)
                    self.vision_events.append(dict(event="skill_prior", steps=list(learned.steps),
                                                   sites=learned.sites, lift=round(learned.lift, 3)))
                if bias:
                    options[i] = replace(option, benefit=option.benefit + bias)
                    self.vision_events.append(dict(event="strategy_prior", strategy=strategy,
                                                   scene=scene, weight=round(bias, 3)))
        return angles

    def _review_objective(self,snap,now, *, blocked=False, evaluate=False):
        plan = self.yields
        self._settle_switch(snap,now)
        if self._bundle_active or self.active_turnin or snap.turnin_code in TURNINS:
            return
        if plan.pending:
            if evaluate:
                return False
            return BotStep("QUEST_WAIT","等待任务簿确认切换",tick_hint=.12)
        alt = HUNT_KEYS.get(snap.alternate_key)
        if (not alt or not snap.quest_key or snap.quest_key==snap.alternate_key
                or not self._in_deathknell(snap) or not snap.ready or not snap.quest_remaining
                or now < plan.switch_after or self.field_type in ("boxes","grave")
                or snap.target_on_me or snap.has_live_hostile_target or snap.combat
                or self._exiting() or self.indoor_trail.inside or snap.dialog_open or snap.guide_x):
            return
        risk = plan.risk(snap.zone_hash,(snap.x,snap.y),now,snap.level)
        best = self._ranking(snap,alt,now).value
        current = self._ranking(snap,self.field_type,now).value if self.field_type in HUNT_SPOTS else 0
        if best <= 0:
            return
        returning = (snap.quest_strip_present and self.continuity.active == f"{snap.zone_hash}/{snap.quest_key}"
                     and self.continuity.ready(f"{snap.zone_hash}/{snap.alternate_key}")
                     and not self.continuity.paused and risk < .8)
        if not blocked and not returning and risk < 1.4 and (plan.clock-plan.objective_at < 180 or best <= current*1.25):
            return
        if risk >= 1.4 and best <= current:
            return
        if evaluate:
            return True
        cmds = []
        self._stop_walk(cmds)
        self._end_tab_scan()
        cmds.append(self._cell(snap,CommandCell.SWITCH_OBJECTIVE))
        self.quest_select_after = now + 10.2
        plan.pending = snap.alternate_key,now+2
        plan.switch_after = now+180
        self.vision_events.append(dict(event="objective_switch",prior=snap.quest_key,
            expected=snap.alternate_key,score=best,current=current,risk=risk,returning=returning))
        return BotStep("QUEST_WAIT","当前任务长期无进展或风险过高，申请切换任务",cmds)

    def _quest_field_step(self, snap, frame, now, w, h):
        """One persistent search leg. A detour never changes the quest or its field."""
        cmds = []
        grave = self.field_type == "grave"
        interaction = self.field_type in ("boxes", "grave")
        label = FIELD_PURPOSE[self.field_type]
        if not snap.has_coords or now < self.quest_retry_at:
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", label + " · 等待定位或重新规划", cmds)
        # Search around the reported equipment cache. These are inspection
        # positions, not proof of an object. Only a live tooltip permits a click.
        if interaction:
            records, hints = ([], {}) if grave else self._box_views(snap.zone_hash)
        spots = self.box_spots if interaction else HUNT_SPOTS[self.field_type]
        pos = (snap.x, snap.y)
        plan = self.yields
        if not interaction and plan.dry_kills>=3:
            busy = ("approach" if self.camp.steps else "flank" if self.camp.flank else
                    "sweep" if self.sweep.active(pos,now) else None)
            evidence = RotationEvidence.capture(plan,snap,self.field_type,spots,self.field_index,now,
                                                self._ranking(snap,self.field_type,now),busy)
            choice = evidence.decide()
            self._rotation_trace = dict(inputs=vars(evidence),result=vars(choice))
            if choice.index is not None:
                plan.next_rotation = now+90
                plan.dry_kills = 0
                self.field_attempts.cool(spots[self.field_index],pos,now)
                self.experiences.settle_local(snap.zone_hash,"spot:"+self.field_type,
                                              spots[self.field_index],False)
                self.field_index = choice.index
                self.quest_route.clear()
                self.local_subpath.clear()
                self.quest_travel = QuestTravel()
                self.camp = CampWatch(risk_until=self.camp.risk_until,visited=self.camp.visited)
                self.terrain.cancel()
                self._end_tab_scan()
                self._stop_walk(cmds)
                self.vision_events.append(dict(event="dry_rotation",spot=self.field_index))
                return BotStep("QUEST_REROUTE","连续击杀未推进任务，改查其他安全区域",cmds)
        if self.field_index is None:
            nearest = min(range(len(spots)), key=lambda i: dist_yards(*pos, *spots[i]))
            if interaction:
                self.field_index = self.box_search.choose(spots, pos, now)
            else:
                ranking = self._ranking(snap,self.field_type,now)
                self.field_index = ranking.best
                self.vision_events.append(dict(event="field_rank",nearest=nearest,chosen=self.field_index,
                    scores=ranking.scores,excluded=ranking.excluded))
            if self.field_index is None:
                self._stop_walk(cmds)
                return BotStep("QUEST_WAIT", "所有候选区域暂时受阻", cmds, tick_hint=.5,
                               recovery="field" if not interaction else None)
        if snap.quest_remaining is not None:
            if self.field_remaining is not None and snap.quest_remaining < self.field_remaining:
                self.vision_events.append(dict(event="field_progress", key=self.plan_key,
                                               remaining=snap.quest_remaining, pos=list(pos)))
                self.field_view = 0
                self.field_probe = 0
                self.field_cursor = None
                if interaction:
                    self._finish_box_view(now, "success")
                    self.field_remaining = snap.quest_remaining
                    self._stop_walk(cmds)
                    return BotStep("QUEST_WAIT", "装备箱 · 确认延迟进度", cmds)
            self.field_remaining = snap.quest_remaining
        if self.field_type in ("scarlet", "messenger"):
            if self.sweep.active(pos, now):
                kind, goal = self.sweep.goals[0]
                self.quest_route = [NavNode(id=-195, x=goal[0], y=goal[1], tag="sweep_"+kind)]
            elif self.quest_route and self.quest_route[0].tag.startswith("sweep_"):
                self.quest_route.clear()
                self.local_subpath.clear()
                self.field_index = self._ranking(snap,self.field_type,now).best
                if self.field_index is None:
                    self._stop_walk(cmds)
                    return BotStep("QUEST_WAIT","清扫结束，观察点仍在冷却",cmds,tick_hint=.5)
        if not self.quest_route:
            x, y = spots[self.field_index]
            self.quest_route = []
            if snap.y > 67.04 and snap.x < 32.55:
                self.passage = Passage()
                self.quest_route = self.passage.begin(self.grid, *pos)
            if self.field_type == "fipps" and 32.10 <= snap.x <= 32.53 and 65 <= snap.y <= 65.94:
                self.quest_route.extend(NavNode(id=-170-i,x=u,y=v,tag="arren_north")
                    for i,(u,v) in enumerate(((32.21,65.52),(32.21,65.18),(32.28,64.93),(32.55,64.66)))
                    if v < snap.y)
            if self.field_type in ("scarlet", "messenger") and not self.sweep.active(pos,now):
                if snap.x > (36.38 if self.field_type == "messenger" else 36.20) and snap.y > 67.25:
                    self.quest_route.append(NavNode(id=-179,x=35.76,y=snap.y,tag="camp_exit"))
                gates = east_passage(pos, self.grid.passages.get("deathknell_east"))
                self.quest_route.extend(NavNode(id=-180-i,x=u,y=v,tag="east_gate")
                                        for i,(u,v) in enumerate(gates))
                if snap.x < 35.75:
                    # Approach the messenger from the north-east. Re-entering
                    # the recruit camp from the west keeps TAB on the old mobs.
                    edge = (36.58, 67.12) if self.field_type == "messenger" else (35.80, 67.40)
                    self.quest_route.extend(NavNode(id=-190-i,x=u,y=v,tag="camp_edge")
                        for i,(u,v) in enumerate(((34.31,66.45),(35.29,66.79),edge))
                        if u > snap.x)
                    if self.field_type == "messenger":
                        self.quest_route.append(NavNode(id=-194,x=36.45,y=68.23,tag="messenger_edge"))
            self.quest_route.append(NavNode(id=-160, x=x, y=y, tag="field_"+self.field_type))
            self.quest_travel = QuestTravel()
            self.local_subpath.clear()
            self.vision_events.append(dict(event="field_target", key=self.plan_key,
                                           kind=self.field_type, purpose=label, pos=list(pos), goal=[x,y]))
        dest = self.quest_route[-1]
        dist = dist_yards(*pos, dest.x, dest.y)
        if not interaction:
            attempt = self.field_attempts
            if self.field_type in ("scarlet", "messenger"):
                self._end_tab_scan()
                waypoint = self.quest_route[0]
                east_approach = (waypoint.tag == "messenger_edge"
                                 and dist_yards(*pos, waypoint.x, waypoint.y) <= 10)
                if (not east_approach and not self.camp.flank and now >= self.camp.flank_search_until
                        and not self.camp.steps and not self.sweep.active(pos,now)
                        and (snap.x < 35.40 or snap.y < 67.25
                             or snap.x > (36.38 if self.field_type == "messenger" else 36.20))):
                    return self._navigate_quest(snap, frame, now, label)
                return self._camp_step(snap, frame, now, dist, label)
            # Other hunting grounds also need to veto a blind TAB chase
            # when a pack appears. Keep the veto through transient bar loss.
            if (self.camp.flank or now < self.camp.flank_search_until
                    or (dist <= 32 and (len(self._plate_list(frame, now)) >= 2
                        or self.camp.tab_tries or self.camp.steps or now < self.camp.blocked_until))):
                self._end_tab_scan()
                return self._camp_step(snap, frame, now, dist, label)
            if attempt.first_strike is not None and not (snap.has_live_hostile_target and snap.target_is_quest):
                self._field_attack_result(snap, now, "目标消失或已切换")
                self.engage_started_at = 0.0
            if attempt.avoid(pos, now) and dist > 7:
                self._end_tab_scan()
                return self._navigate_quest(snap, frame, now, label)
            if self.tab_scan_active:
                return self._tab_scan_tick(snap, now, w, h)
            if (snap.has_live_hostile_target and snap.target_is_quest and not snap.target_dead
                    and now >= self.acquire_cooldown_until):
                return self._handle_engage(snap, frame, now, w, h)
            if dist <= 30 and now >= max(self.field_scan_at, self.acquire_cooldown_until):
                self.field_scan_at = now + 3
                if dist <= 7:
                    self.field_view += 1
                self._start_tab_scan(now, label, strict=True)
                return self._tab_scan_tick(snap, now, w, h)
        # These are viewing positions, not exact object coordinates. Inspect
        # from the edge rather than forcing W through the side of a building.
        radius = 4 if grave else (8 if interaction else 7)
        if interaction and spots[self.field_index] in hints and not self.indoor_trail.inside:
            radius = 4
        if dist > radius:
            self.field_cursor = None
            self.field_probe = 0
            return self._navigate_quest(snap, frame, now, label)
        self._stop_walk(cmds)
        if interaction:
            search = self.box_search
            facing = read_minimap_facing(frame)
            preferred, pixel = hints.get(spots[self.field_index], (None, None))
            if grave:
                preferred = bearing_yards_deg(*pos, 31.20, 65.10)
            if not search.aligned:
                search.aligned = True
                if preferred is not None and facing is not None:
                    delta = angle_diff_deg(facing, preferred)
                    if abs(delta) > 18:
                        hold = int(abs(delta)*1000/self.turn_rate_dps)
                        search.aligned = self._turn(cmds, "RIGHT" if delta > 0 else "LEFT",
                                                    hold, now=now, before_heading=facing)
                        self.next_action_at = self._after_turn(now, hold, .18, search.aligned)
                        return BotStep("QUEST_OBJECT", "朝向墓碑所在位置" if grave else "回看曾成功拾取的方向", cmds)
            cursor = self.field_cursor
            self.field_cursor = None
            if (cursor and snap.object_needed and not snap.inventory_panel and
                    .10 <= now-cursor[2] <= .65 and dist_yards(*pos, *cursor[3]) < 1 and
                    (cursor[4] is None or facing is None or abs(angle_diff_deg(cursor[4], facing)) < 12)):
                px, py = cursor[:2]
                search.pickup = Pickup(pos, facing, cursor[5], (px/w, py/h),
                                       self.field_remaining, now, pos, now)
                self.vision_events.append(dict(event="box_pickup_start", kind=self.field_type, pos=list(pos),
                    pixel=[px, py], facing=facing, remaining=self.field_remaining))
                cmds.extend([Command(op="key_down", key="SHIFT"),
                             Command(op="mouse_click", button="right", x=px, y=py),
                             Command(op="key_up", key="SHIFT")])
                return BotStep("QUEST_OBJECT", "确认玛拉的坟墓，安葬遗骸" if grave else "悬停确认任务物品，拾取装备箱", cmds)
            # A tooltip already lit before moving the cursor proves nothing
            # about the new pixel. Clear it once, never click through it.
            if snap.object_needed or snap.inventory_panel:
                if search.parked_at is None:
                    search.parked_at = now
                    cmds.append(Command(op="mouse_move", x=int(.04*w), y=int(.95*h)))
                    self.next_action_at = now + .22
                    return BotStep("QUEST_OBJECT", "移开鼠标清除旧物品提示", cmds)
                if now-search.parked_at < 1:
                    return BotStep("QUEST_WAIT", "等待旧物品提示消失", cmds, tick_hint=.15)
                self._finish_box_view(now, "stale")
                return BotStep("QUEST_REROUTE", "提示持续未刷新，跳过本处", cmds)
            search.parked_at = None
            if not self.field_probe:
                matches = visual_matches(frame, records)
                self.field_candidates = []
                if (pixel and preferred is not None and facing is not None and
                        abs(angle_diff_deg(facing, preferred)) < 15):
                    self.field_candidates.append((round(pixel[0]*w), round(pixel[1]*h)))
                if grave:
                    # A headstone can be tall, narrow, and missing a closed contour.
                    matches = [(round(w*x), round(h*y)) for x,y in
                               ((.50,.43),(.44,.49),(.56,.49),(.38,.47),(.62,.47),(.50,.36))]
                for px, py in matches + box_candidates(frame):
                    if all(math.hypot(px-u, py-v) > .022*h for u,v in self.field_candidates):
                        self.field_candidates.append((px,py))
                self.vision_events.append(dict(event="box_scan", kind=self.field_type, pos=list(pos), facing=facing,
                    learned=len(records), matches=len(matches), candidates=self.field_candidates[:8]))
            if self.field_probe < min(8, len(self.field_candidates)):
                px, py = self.field_candidates[self.field_probe]
                self.field_probe += 1
                self.field_cursor = (px, py, now, pos, facing, sample_box(frame, px, py))
                cmds.append(Command(op="mouse_move", x=px, y=py))
                self.next_action_at = now + .18
                return BotStep("QUEST_OBJECT", "核对墓碑名称" if grave else "核对候选箱子的任务提示", cmds)
            self.field_probe = 0
            self.field_view += 1
            pan = search.next_pan(pos, facing, now)
            if (pan is not None and not self.indoor_trail.inside
                    and self.field_view < (3 if preferred is not None else 2)):
                hold = int(abs(pan)*1000/self.turn_rate_dps)
                issued = self._turn(cmds, "RIGHT" if pan > 0 else "LEFT", hold,
                                    now=now, before_heading=facing)
                self.next_action_at = self._after_turn(now, hold, .18, issued)
                if issued:
                    return BotStep("QUEST_OBJECT", f"检查未观察方向 {pan:+}°", cmds)
            self._finish_box_view(now, "empty")
            return BotStep("QUEST_REROUTE", label + " · 未找到，换观察点", cmds)
        elif self.field_view < 2:
            return BotStep("QUEST_WAIT", "等待下一轮任务怪确认", cmds, tick_hint=.15)
        self.field_view = 0
        if self.field_type != "skeleton":
            # An empty sweep only cools this viewpoint. It must not blacklist
            # mobs within 24 yards of the next, potentially overlapping view.
            self.field_attempts.cool_empty(spots[self.field_index], now)
        ranking = self._ranking(snap,self.field_type,now)
        self.field_index = max((i for i in ranking.scores if i!=self.field_index),
                               key=ranking.scores.get,default=ranking.best)
        self.quest_route.clear()
        return BotStep("QUEST_REROUTE", label + " · 本处未找到，前往下一处", cmds)

    def _exiting(self):
        return bool(self.quest_route and self.quest_route[0].tag.startswith("exit_"))

    def _clear_threshold(self, snap, frame, now, cmds):
        """Keep the exit leg until the body has moved beyond the map switch."""
        pos = (snap.x, snap.y)
        inside = self.indoor_trail.last_inside
        if not inside or dist_yards(*inside, *pos) >= 4:
            return None
        # Continue along the crossing, never towards the next outdoor quest.
        # Small coordinate changes at the jamb are too noisy to infer a bearing.
        anchor = next((p for p in reversed(self.exit_history)
                       if 2.5 <= dist_yards(*p,*pos) <= 12), None)
        heading = bearing_yards_deg(*anchor,*pos) if anchor else self._heading(frame,now)
        self._stop_walk(cmds)
        if heading is None:
            return BotStep("QUEST_WAIT", "门槛处等待朝向", cmds)
        rad = math.radians(heading)
        sx, sy = TIRISFAL_YARDS_PER_UNIT
        goal = (pos[0]+5.8*math.sin(rad)/sx, pos[1]-5.8*math.cos(rad)/sy)
        self.indoor_search = self.indoor_exit_active = False
        self.indoor_slam.reset()
        if not self.exit_history:
            self.exit_history = [pos]
        self.quest_route = [NavNode(id=-78, x=goal[0], y=goal[1], tag="exit_clear")]
        self.quest_travel = QuestTravel()
        self.local_subpath.clear()
        self.exit_attempts = 0
        self.exit_last_passed = anchor
        self.quest_retry_at = 0
        self.exit_outdoor_ticks = 0
        self.vision_events.append(dict(event="door_clearance",pos=list(pos),
                                       inside=list(inside),goal=list(goal)))
        return BotStep("QUEST_EXIT", "小地图已切换，沿出门方向走过门框再转弯", cmds)

    def _search_indoor_exit(self, snap, frame, now):
        """One navigation owner during loss of the inbound trace, including staircases."""
        pos = (snap.x, snap.y)
        cmds = []
        if not self.indoor_search:
            self.indoor_search = True
            self.indoor_replan_count = 0
            self.indoor_search_since = now
            self.indoor_search_cells = 0
            self.indoor_pause_until = 0
            self.indoor_slam.reset()
            self.indoor_probe_origin = self.indoor_sample = None
            self.exit_history = []
            self.terrain.cancel()
            self.quest_route.clear()
            self.local_subpath.clear()
            self._end_tab_scan()
            self._stop_walk(cmds)
            self.vision_events.append(dict(event="quest_exit_start", source="minimap", pos=list(pos),
                                           route=[], resume=self.quest_phase))
            return BotStep("QUEST_EXIT", "没有连续来路，按室内小地图寻找出口", cmds)
        if self.indoor_trail.outdoor_ticks >= 3:
            clearance = self._clear_threshold(snap, frame, now, cmds)
            if clearance:
                return clearance
            self._stop_walk(cmds)
            self.indoor_trail.remember(self.grid, self.exit_history + [pos])
            self.indoor_search = self.indoor_exit_active = False
            self.indoor_replan_count = 0
            self.indoor_slam.reset()
            self.indoor_trail = IndoorTrail()
            self.quest_travel = QuestTravel()
            self.vision_events.append(dict(event="quest_exit_done", pos=list(pos), resume=self.quest_phase))
            return BotStep("QUEST_EXIT", "已连续确认室外，恢复任务", cmds)
        if len(self.indoor_slam.visited_cells) > self.indoor_search_cells:
            self.indoor_search_cells = len(self.indoor_slam.visited_cells)
            self.indoor_search_since = now
            self.indoor_pause_until = 0
        if now - self.indoor_search_since > 45:
            self.indoor_search_since = now + 15
            self.indoor_pause_until = now + 15
            self.indoor_slam.clear_target()
            self.indoor_sample = None
            self.vision_events.append(dict(event="indoor_stalled", pos=list(pos), cells=self.indoor_search_cells))
        if now < self.indoor_pause_until:
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "室内45秒未探索到新区域，停步后重新观察", cmds, tick_hint=.4)
        if not self.exit_history or dist_yards(*self.exit_history[-1], *pos) >= 3:
            self.exit_history = (self.exit_history + [pos])[-80:]
        heading = self._heading(frame, now)
        if not self.w_held or heading is None:
            self.indoor_sample = None
        elif self.indoor_sample:
            old, facing, started = self.indoor_sample
            if abs(angle_diff_deg(heading, facing)) > 25 or dist_yards(*old, *pos) > 1.5:
                self.indoor_sample = None
            elif now-started >= 1.25:
                self.indoor_slam.record_physical_block(*pos, heading)
                self.indoor_sample = None
                self._stop_walk(cmds)
                self.vision_events.append(dict(event="indoor_contact", pos=list(pos), heading=round(heading)))
                return BotStep("INDOOR_SLAM", "前进被挡，记录室内障碍并换通道", cmds)
        if self.w_held and heading is not None and not self.indoor_sample:
            self.indoor_sample = (pos, heading, now)
        # Keep a stable outdoor bearing even as the avatar moves.
        if self._in_deathknell(snap) and snap.y > 69:
            goal = (31.7, 67.4)
        else:
            goal = (snap.x + 1, snap.y - 1)
        result = self._handle_indoor_door_exit(frame=frame, snap=snap,
            wp=NavNode(id=-150, x=goal[0], y=goal[1], kind="road"), cur_heading=heading,
            now=now, label="出门", cmds=cmds)
        if result is not None:
            return result
        self._stop_walk(cmds)
        return BotStep("QUEST_WAIT", "重新确认室内通道，暂停室外导航", cmds, tick_hint=.15)

    def _leave_quest_building(self, snap, frame, now):
        """Own movement until we have passed the door AND seen outdoor terrain."""
        cmds = []
        if not snap.has_coords:
            if not self._exiting() and not self.indoor_search:
                return None
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "出门等待坐标恢复", cmds)
        pos = (snap.x, snap.y)
        if self.indoor_search:
            return self._search_indoor_exit(snap, frame, now)
        if not self._exiting():
            if not self.indoor_trail.inside:
                return None
            points = self.indoor_trail.reverse_route()
            source = "trace"
            if self._in_deathknell(snap) and in_repair_shop(pos):
                # The north wall has no door. Clear the west jamb before
                # turning north, then clear the corner before heading east.
                source = "repair_shop"
                points = [SHOP_INSIDE, SHOP_OUTSIDE, SHOP_CORNER]
                if snap.x < SHOP_INSIDE[0] + .03 and abs(snap.y-SHOP_INSIDE[1]) < .05:
                    points.pop(0)
            if not points:
                points = self.indoor_trail.recall(self.grid, pos)
                source = "memory"
            if not points and self._in_deathknell(snap) and 30.50 <= snap.x <= 31.32 and 65.81 <= snap.y <= 66.53:
                # Restart inside the chapel. The 16:34 successful walk followed
                # the central aisle, then the north half of the stair.
                source = "chapel"
                points = [(31.13, 66.14), (31.28, 66.20), (31.48, 66.20), (31.64, 66.23)]
                if snap.x > 31.19 and abs(snap.y-66.20) < .06:
                    points.pop(0)
            if not points:
                return self._search_indoor_exit(snap, frame, now)
            # A captured breadcrumb at the avatar's feet is already reached.
            # Don't turn back to it if movement continues during the next frame.
            self.exit_history = [pos]
            self.quest_route = [NavNode(id=-80-i, x=x, y=y, tag=f"exit_{i}")
                                for i, (x, y) in enumerate(points)]
            self.quest_travel = QuestTravel()
            self.exit_last_passed = None
            while len(self.quest_route) > 1:
                first = self.quest_route[0]
                if dist_yards(*pos, first.x, first.y) > 1.65:
                    break
                self.exit_last_passed = (first.x, first.y)
                self.quest_route.pop(0)
            self.exit_attempts = self.exit_outdoor_ticks = 0
            self.quest_retry_at = 0
            self.local_subpath.clear()
            self.terrain.cancel()
            self._end_tab_scan()
            self._stop_walk(cmds)
            self.vision_events.append(dict(event="quest_exit_start", source=source, pos=list(pos),
                                           route=points, resume=self.quest_phase))
            return BotStep("QUEST_EXIT", "室内，沿来路出门后继续任务", cmds)
        if snap.zone_hash != self.indoor_trail.zone:
            self.quest_route.clear()
            self.indoor_trail = IndoorTrail()
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "区域变化，重新定位出口", cmds)
        if dist_yards(*self.exit_history[-1], *pos) > 15:
            self.quest_route.clear()
            return self._search_indoor_exit(snap, frame, now)
        if dist_yards(*self.exit_history[-1], *pos) >= 3:
            self.exit_history = (self.exit_history + [pos])[-80:]
        scan = scan_indoor_minimap(frame)
        if scan.is_indoor:
            self.indoor_trail.last_inside = pos
        self.exit_outdoor_ticks = 0 if scan.is_indoor else self.exit_outdoor_ticks + 1
        while self.quest_route:
            wp = self.quest_route[0]
            distance = dist_yards(*pos, wp.x, wp.y)
            if distance > 1.65:
                break
            if len(self.quest_route) == 1 and self.exit_outdoor_ticks < 2:
                if scan.is_indoor:
                    if distance > .65:
                        break
                    return self._search_indoor_exit(snap, frame, now)
                self._stop_walk(cmds)
                return BotStep("QUEST_WAIT", "到达出口，等待小地图确认室外", cmds)
            if len(self.quest_route) == 1 and wp.tag != "exit_clear":
                clearance = self._clear_threshold(snap, frame, now, cmds)
                if clearance:
                    return clearance
            self.quest_route.pop(0)
            self.local_subpath.clear()
            if wp.tag != "exit_realign":
                self.exit_last_passed = (wp.x, wp.y)
                self.exit_attempts = 0
                self.quest_retry_at = 0
        if not self.quest_route:
            self._stop_walk(cmds)
            self.indoor_trail.remember(self.grid, self.exit_history + [pos])
            self.indoor_trail = IndoorTrail()
            self.quest_travel = QuestTravel()
            self.quest_retry_at = 0
            self.vision_events.append(dict(event="quest_exit_done", pos=list(pos), resume=self.quest_phase))
            return BotStep("QUEST_EXIT", "已确认室外，恢复任务", cmds)
        travel = self.quest_travel
        if travel.waypoint != (wp.x, wp.y):
            travel = self.quest_travel = QuestTravel(waypoint=(wp.x, wp.y), turn_until=travel.turn_until)
        travel.observe_progress(distance, now)
        self._why("exit", True, waypoint=wp.tag, indoor=scan.is_indoor, distance=round(distance, 1),
                  attempts=self.exit_attempts)
        if now < self.quest_retry_at or now < travel.turn_until:
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "出门等待移动反馈", cmds, tick_hint=.12)
        heading = self._heading(frame, now)
        if now < travel.turn_until:
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "出门核对转向反馈", cmds)
        # A remembered route can itself bend back through the door before
        # its last waypoint. Guard this turn too, even on the first outdoor frame.
        if (self.exit_outdoor_ticks and heading is not None
                and wp.tag not in ("exit_clear", "exit_realign")
                and abs(angle_diff_deg(heading, bearing_yards_deg(*pos, wp.x, wp.y))) > 50):
            clearance = self._clear_threshold(snap, frame, now, cmds)
            if clearance:
                return clearance
        if now - max(travel.progress_at, travel.replan_at) >= 4:
            return self._exit_blocked(snap, now)
        return self._drive_quest_leg(snap, frame, now, "出门", heading)

    def _exit_blocked(self, snap, now):
        cmds = []
        self._stop_walk(cmds)
        self.local_subpath.clear()
        self.exit_attempts += 1
        self.quest_travel.replan_at = now
        self.vision_events.append(dict(event="quest_exit_blocked", pos=[snap.x, snap.y],
                                       waypoint=self.quest_route[0].tag, attempt=self.exit_attempts))
        if (self.exit_attempts == 1 and self.exit_last_passed
                and dist_yards(snap.x, snap.y, *self.exit_last_passed) > 2.0):
            x, y = self.exit_last_passed
            self.quest_route.insert(0, NavNode(id=-79, x=x, y=y, tag="exit_realign"))
            return BotStep("QUEST_REROUTE", "出门受阻，退回上一处已通过的位置重新对齐", cmds)
        if self.exit_attempts == 1:
            cmds.append(Command(op="key_tap", key="S", hold_ms=450))
            self.next_action_at = now + .65
            return BotStep("QUEST_REROUTE", "门框受阻，后退留出转向空间", cmds)
        if self.exit_attempts >= 3:
            self.quest_route.clear()
            self.indoor_trail.outside.clear()
            self.grid.exit_routes = {key: rec for key, rec in self.grid.exit_routes.items()
                                     if rec["zone"] != snap.zone_hash or not any(
                                         dist_yards(snap.x, snap.y, *p) < 4 for p in rec["points"])}
            self.grid.dirty = True
            self.quest_retry_at = 0
            result = self._search_indoor_exit(snap, None, now)
            result.commands[:0] = cmds
            return result
        return BotStep("QUEST_REROUTE", "出门受阻，保留出口并重算局部路径", cmds)

    def _reset_entrance(self, snap, now, label, reason):
        cmds = []
        self._stop_walk(cmds)
        self.entry_retries += 1
        self.local_subpath.clear()
        self.terrain.cancel()
        self.quest_travel = QuestTravel()
        self.quest_route = self._entrance_nodes() + [self.quest_route[-1]]
        self.vision_events.append(dict(event="quest_entry_retry", reason=reason,
                                       pos=[snap.x, snap.y], attempt=self.entry_retries))
        if self.entry_retries % 3 == 0:
            self.quest_retry_at = now + 15
        return BotStep("QUEST_REROUTE", f"{label} · {reason}，退回入口外重新对齐", cmds)

    def _entrance_nodes(self):
        points = [("approach", CHAPEL_ENTRY.approach(5 + min(self.entry_retries, 3)*2)),
                  ("foot", CHAPEL_ENTRY.foot), ("door", CHAPEL_ENTRY.top)]
        return [NavNode(id=-20-i, x=x, y=y, tag="entry_"+tag)
                for i, (tag, (x, y)) in enumerate(points)]

    def _navigate_quest(self, snap: LampSnapshot, frame: np.ndarray, now: float, label: str) -> BotStep:
        self._reset_quest_probe()
        self.quest_scan_cache.clear()
        # Select the next leg before measuring it, including on the frame that
        # reaches an intermediate gate. Never start a detour for a completed leg.
        while len(self.quest_route) > 1:
            gate = self.quest_route[0]
            radius = 2.4 if gate.tag in ("south_approach", "cave_path", "cave_mouth", "east_gate", "arren_north") else 4.32
            pos = (snap.x, snap.y)
            if gate.tag == "shop_door":
                radius = 1.45
            if gate.tag == "courtyard" and self.passage.failed and not self.passage.active:
                learned = self.passage.observe_fallback(self.grid, pos)
                if learned:
                    self.vision_events.append(dict(event="quest_crossed", lane="实测", pos=list(pos),
                                                   learned=list(learned)))
            if gate.tag == "entry_approach":
                if dist_yards(*pos, gate.x, gate.y) > 1.8:
                    break
            elif gate.tag in ("entry_foot", "entry_door"):
                along, side, length = CHAPEL_ENTRY.project(pos)
                passed = CHAPEL_ENTRY.aligned(pos) if gate.tag == "entry_foot" else CHAPEL_ENTRY.crossed(pos)
                self._why("entry", passed, waypoint=gate.tag, along=round(along, 2),
                          lateral=round(side, 2), length=round(length, 2))
                if not passed:
                    if gate.tag == "entry_door" and (abs(side) > 2.2 or along < -3):
                        return self._reset_entrance(snap, now, label, "偏离入口通道")
                    if gate.tag == "entry_foot" and along > 2:
                        return self._reset_entrance(snap, now, label, "错过入口起点")
                    break
                self.vision_events.append(dict(event="quest_entry_gate", gate=gate.tag,
                                               pos=list(pos), lateral=round(side, 2)))
            elif self.passage.active and snap.y <= 66.87 and gate.tag.startswith("south_"):
                if gate.tag == "south_cross":
                    self.passage.active = False
                    if self.passage.entered and abs(snap.x - gate.x) < 0.14:
                        self.grid.passages["deathknell_south"] = (gate.x, gate.y)
                        self.grid.dirty = True
                    self.vision_events.append(dict(event="quest_crossed", lane=self.passage.lane,
                                                   pos=[snap.x, snap.y]))
            elif gate.tag == "south_cross" or dist_yards(snap.x, snap.y, gate.x, gate.y) > radius:
                break
            if gate.tag == "arren_north":
                self.indoor_trail = IndoorTrail()
            if gate.tag == "cave_mouth":
                self.indoor_trail = IndoorTrail()
                self.spider_trail = SpiderTrail()
                self.vision_events.append(dict(event="cave_mouth_reached", pos=list(pos)))
            travel = self.quest_travel
            if travel.proposal and travel.waypoint==(gate.x,gate.y):
                self._settle_bypass(snap,travel,travel.proposal,True,"waypoint_reached")
                travel.end_bypass(False)
            self.quest_route.pop(0)
            if self.quest_route[0].tag == "south_cross" and snap.y >= 67.04:
                self.passage.entered = True
            self.local_subpath.clear()
        wp = self.quest_route[0]
        travel = self.quest_travel
        distance = dist_yards(snap.x, snap.y, wp.x, wp.y)
        if travel.waypoint != (wp.x, wp.y):
            travel = self.quest_travel = QuestTravel(waypoint=(wp.x, wp.y), turn_until=travel.turn_until)
        proposal = travel.proposal
        result = travel.observe_progress(distance, now)
        reroute = self.effects["reroute"]
        reroute.observe((snap.zone_hash, self.plan_key, wp.x, wp.y, travel.checkpoint_yd),
                        self.vision_events, "reroute")
        if reroute.blocked and not self.coach.has_vision:
            if travel.blocked_heading is not None and not reroute.used_evidence and now >= travel.inspect_after:
                travel.inspect_after = now + 1
                facing = self._heading(frame, now)
                if facing is not None and abs(angle_diff_deg(facing, travel.blocked_heading)) < 15:
                    scan = self._scan_corridor(frame)
                    if scan.valid and not scan.center_blocked and not scan.dead_end and scan.center_risk < .3:
                        if reroute.request(now, self.vision_events, "reroute", evidence=True):
                            travel.replan_at = now
            if reroute.blocked:
                stop = []
                self._stop_walk(stop)
                return BotStep("QUEST_WAIT", "改道未靠近", stop, tick_hint=.6, recovery="reroute")
        if result is not None:
            self._settle_bypass(snap,travel,proposal,result,"original_waypoint")
            self.vision_events.append(dict(event="quest_bypass_verified", success=result,
                                           gain_yd=round(travel.departure_yd-distance, 1), waypoint=wp.tag))
        heading = self._heading(frame, now)
        terrain = self._terrain_step(snap, frame, now, ("quest", wp.x, wp.y), heading)
        if terrain is not None:
            if travel.bypass:
                travel.end_bypass(True)
            travel.replan_at = now
            return terrain
        if travel.bypass:
            via = travel.bypass[0]
            reached = dist_yards(snap.x, snap.y, via.x, via.y) <= 3.0
            if reached or now >= travel.bypass_until:
                if reached:
                    travel.bypass.clear()
                    travel.anchor = None
                    travel.return_deadline = now + 6.0
                    travel.replan_at = now
                else:
                    self._settle_bypass(snap,travel,travel.proposal,False,"via_timeout")
                    travel.end_bypass(True)
                self.local_subpath.clear()
        cmds: list[Command] = []
        # Non-blocking async VLM quest spatial navigator: runs in background while the bot keeps
        # moving/probing locally! Never freezes in QUEST_WAIT while the model is thinking.
        self._maybe_dispatch_quest_vlm(
            snap, frame, now, label=label, target_xy=(wp.x, wp.y), distance=distance, heading=heading
        )
        # During the ~1s VLM relay handoff right after finishing an indoor/ramp/multi-floor directive,
        # keep cruising gently forward if clear (NEVER let local 2D QUEST_HUB whip a -99 deg U-turn
        # back down a 2F spiral ramp toward the 1F coordinate while the next VLM instruction is in flight!).
        if (
            now < self.vlm_handoff_until
            and self.coach.is_scout_busy()
            and (self.indoor_trail.inside or self.quest_journal.is_indoor or self.quest_journal.exited_empty_1f)
        ):
            scan_h = self._scan_corridor(frame)
            if scan_h.valid and scan_h.center_risk >= 0.58:
                self._stop_walk(cmds)
                return BotStep("VLM_DIRECTIVE", f"{label} · 坡道/室内前方贴障，稳步等下一条VLM接力", cmds, tick_hint=0.10)
            self._ensure_walk(cmds, now)
            return BotStep("VLM_DIRECTIVE", f"{label} · VLM接力平滑前行中(防回拐)", cmds, tick_hint=0.10)

        # Measure actual closure to this gate. Walking sideways or revisiting a past
        # position does not restart the clock. A timeout only changes the approach.
        stalled = now - max(travel.progress_at, travel.replan_at) >= 12.0
        if stalled and wp.tag in ("entry_foot", "entry_door"):
            return self._reset_entrance(snap, now, label, "通道内未取得进展")
        if stalled and self.passage.active and (wp.tag == "south_cross" or travel.attempts >= 4):
            return self._change_passage(snap, now, label)
        if stalled and wp.tag in ("field_boxes", "field_grave") and travel.attempts >= 1:
            self._stop_walk(cmds)
            self._finish_box_view(now, "blocked")
            return BotStep("QUEST_REROUTE", label + " · 观察点受阻，改从下一处查看", cmds)
        if stalled and self.field_type in HUNT_SPOTS and wp.tag == "field_" + self.field_type and travel.attempts >= 2:
            return self._skip_hunt_spot(snap, now, "搜索点连续绕行无进展")
        if (stalled and wp.tag == "npc_arren" and travel.attempts >= 2
                and 31.98 <= snap.x <= 32.70 and 64.70 <= snap.y <= 65.54):
            # The fence prevented a direct southward crossing in the 20:48 run.
            # Approach from the west along the path that reached the receiver.
            points = [(32.50,65.13), (32.38,64.81), (32.21,64.96),
                      (32.04,65.03), (31.82,65.18), (32.01,65.57), (32.16,65.86)]
            start = min(range(5), key=lambda i: dist_yards(snap.x,snap.y,*points[i]))
            self.quest_route[:0] = [NavNode(id=-430-i,x=x,y=y,tag="arren_return")
                                    for i,(x,y) in enumerate(points[start:])]
            self._stop_walk(cmds)
            self.local_subpath.clear()
            self.quest_travel = QuestTravel()
            self.vision_events.append(dict(event="arren_return", pos=[snap.x,snap.y]))
            return BotStep("QUEST_REROUTE", "阿伦北侧受阻，沿西侧通路返回", cmds)
        if stalled and travel.attempts >= 5:
            if self.coach.has_vision:
                # Never freeze 30 seconds when VLM brain is available: dispatch async spatial replan
                # and continue exploratory movement immediately until the model adjusts course!
                travel.attempts = 0
                travel.replan_at = now
                self.quest_journal.record_outcome(
                    kind="local_bypass",
                    succeeded=False,
                    detail=f"本地连续5次改道距目标仍{distance:.0f}码，需大模型判断建筑入口或上下楼路径",
                    pos=(snap.x, snap.y),
                    now=now,
                    indoor_now=self.indoor_trail.inside,
                )
                self._dispatch_quest_spatial_vlm(
                    snap, frame, now, trigger="attempts_exhausted", label=label, target_xy=(wp.x, wp.y), force=True
                )
            else:
                # Offline pure-OpenCV fallback without VLM
                self._stop_walk(cmds)
                reroute.stop(self.vision_events, "reroute")
                self.vision_events.append(dict(event="quest_route_stalled", pos=[snap.x, snap.y],
                                               waypoint=wp.tag, best_yd=round(travel.best_yd, 1)))
                return BotStep("QUEST_WAIT", f"{label} · 多次改道未靠近", cmds, tick_hint=.6, recovery="reroute")
        if not travel.bypass and stalled:
            if not self.coach.has_vision and not reroute.request(now, self.vision_events, "reroute"):
                self._stop_walk(cmds)
                self.local_subpath.clear()
                scan = self._scan_corridor(frame)
                travel.blocked_heading = heading if scan.valid and scan.center_blocked else None
                travel.inspect_after = now + 1
                return BotStep("QUEST_WAIT", f"{label} · 改道未靠近", cmds, tick_hint=.6, recovery="reroute")
            travel.attempts += 1
            travel.replan_at = now
            self.local_subpath.clear()
            self.last_nav_pos = None
            note = (
                f"{label}，路点{wp.tag}({wp.x:.2f},{wp.y:.2f})剩{distance:.0f}码，12秒无进展，"
                f"第{travel.attempts}次纠偏。请优先判断建筑入口/绕楼/室内环视/上下楼或可绕行缺口。"
            )
            if self.coach.has_vision:
                if self._dispatch_quest_spatial_vlm(
                    snap, frame, now, trigger="route_stalled", label=label, target_xy=(wp.x, wp.y),
                    obstacle_note=note, force=True,
                ):
                    travel.scout_at = now
            # Keep moving with a provisional local detour while VLM thinks asynchronously!
            # The moment VLM returns, Step 0.6 preempts this provisional detour immediately.
            direct = bearing_yards_deg(snap.x, snap.y, wp.x, wp.y)
            side = 1 if travel.attempts % 2 else -1
            reach = 4 if wp.tag.startswith("cave_") else min(32, 14 + 6 * ((travel.attempts - 1) // 2))
            scan = self._scan_corridor(frame)
            if scan.valid and scan.center_blocked and abs(scan.left_risk-scan.right_risk) > .12:
                side = 1 if scan.right_risk < scan.left_risk else -1
                if heading is not None:
                    direct = heading
            if self._try_detour(snap, now, direct, side, reach, "local", scan, heading) is not None:
                return BotStep("QUEST_REROUTE", f"{label} · 路点无进展，暂沿侧面探索", cmds)
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", f"{label} · 没有可用绕行点，等待大模型或重试", cmds)

        if now < travel.turn_until:
            return BotStep("QUEST_WAIT", f"{label} · 等待转向反馈", tick_hint=0.1)
        return self._drive_quest_leg(snap, frame, now, label, heading)

    def _change_passage(self, snap, now, label):
        cmds = []
        self._stop_walk(cmds)
        previous = self.passage.lane
        legs = self.passage.alternate(self.grid, snap.x, snap.y)
        self.local_subpath.clear()
        self.quest_travel = QuestTravel()
        self.vision_events.append(dict(event="quest_lane_change", failed=previous,
                                       lane=self.passage.lane if legs else None, pos=[snap.x, snap.y]))
        suffix = [p for p in self.quest_route if not p.tag.startswith("south_")]
        self.quest_route = legs + suffix
        if not legs:
            self.passage.active = False
            self.passage.previous = (snap.x, snap.y)
            return BotStep("QUEST_REROUTE", f"{label} · 候选入口均受阻，按障碍地图重规划到院内", cmds)
        return BotStep("QUEST_REROUTE", f"{label} · 通道{previous}受阻，改走通道{self.passage.lane}", cmds)

    def _drive_quest_leg(self, snap, frame, now, label, heading):
        """One steering owner. Vision supplies evidence, never a second turn command."""
        travel = self.quest_travel
        pos = (snap.x, snap.y)
        wp = (travel.bypass or self.quest_route)[0]
        goal = (wp.x, wp.y)
        cmds = []
        if self.local_goal_id != goal:
            self.local_goal_id = goal
            self.local_subpath.clear()
        while self.local_subpath and dist_yards(*pos, *self.local_subpath[0]) <= 1.35:
            bend = self.local_subpath.pop(0)
            travel.recent_bends = (travel.recent_bends + [(pos, bend, now)])[-5:]
        constrained = wp.tag in ("entry_foot", "entry_door")
        follow_trace = self._exiting() and (not self.exit_attempts or wp.tag == "exit_realign"
                                             or (self.exit_attempts == 1 and self.exit_last_passed is not None))
        if wp.tag in ("cave_path", "cave_mouth", "east_gate", "arren_north", "arren_return", "shop_door") and not travel.contacts:
            follow_trace = True
        if not constrained and not follow_trace and not self.local_subpath and self.grid.line_has_obstacle(*pos, *goal):
            path = self.grid.plan(*pos, *goal, allow_relaxation=False)
            if not path:
                self._stop_walk(cmds)
                return BotStep("QUEST_WAIT", f"{label} · 已知障碍封闭，等待改道", cmds)
            self.local_subpath = path[:-1]
        aim = self.local_subpath[0] if self.local_subpath else goal
        bearing = bearing_yards_deg(*pos, *aim, aspect=self.grid.aspect) if wp.tag == "zone_gate" else bearing_yards_deg(*pos, *aim)
        if heading is None:
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", f"{label} · 等待可用朝向", cmds)
        # A* works on four-yard cells. Check the actual commanded bearing
        # too: rounding a diagonal edge can otherwise reopen a known wall.
        repeated = self.local_subpath and travel.repeated_bend(pos, aim, now)
        if not constrained and not self._exiting() and (repeated or travel.collision_near(pos, bearing, now)):
            self._stop_walk(cmds)
            self.local_subpath.clear()
            if travel.proposal:
                travel.end_bypass(True)
            if self.passage.active:
                return self._change_passage(snap, now, label)
            side = 1 if travel.attempts % 2 == 0 else -1
            scan = self._scan_corridor(frame)
            if scan.valid and abs(angle_diff_deg(heading, bearing)) < 30:
                delta = scan.left_risk-scan.right_risk
                if abs(delta) > .12:
                    side = 1 if delta > 0 else -1
            direction = self._try_detour(snap, now, bearing, side, 10, "wall", scan, heading)
            if direction is not None:
                travel.attempts += 1
                travel.replan_at = now
                self.vision_events.append(dict(event="quest_wall_veto", pos=list(pos),
                    reason="重复折返" if repeated else "已撞墙", bearing=round(bearing),
                    alternate=round(direction)))
                return BotStep("QUEST_REROUTE", f"{label} · 拒绝重复路线，沿障碍绕行", cmds)
            return BotStep("QUEST_WAIT", f"{label} · 已尝试附近通道，等待重规划", cmds, tick_hint=.25)
        err = angle_diff_deg(heading, bearing)
        distance = dist_yards(*pos, *aim)
        scan = self._scan_corridor(frame, desired_rel_deg=err, prefer_side=0, include_features=True)
        self.last_visual_scan = scan
        self.last_visual_scan_at = now
        if scan.valid and heading is not None:
            self.passmap.observe(heading, SECTOR_ANGLES_DEG, scan.sector_risks, now)
        flow_hit_now = bool(
            self.last_flow_scan is not None
            and self.last_flow_scan.valid
            and 0.0 <= now - self.last_flow_at <= 0.35
            and (self.last_flow_scan.wall_contact or self.last_flow_scan.contact_streak >= 2)
        )
        blocked = (scan.valid and scan.center_blocked) or flow_hit_now
        self._why("quest_nav", True, wp=wp.tag, aim=list(aim), dist=round(distance, 1),
                  err=round(err), blocked=bool(blocked), contacts=travel.contacts)
        if travel.blocked(pos, aim, now, self.w_held and abs(err) < 35, blocked):
            if self.hop_trial is not None:
                hz, hctx, hpos, _, hstart = self.hop_trial
                self.hop_trial = None
                if (snap.zone_hash == hz and 0 <= now - hstart <= 4.0
                        and dist_yards(*hpos, snap.x, snap.y, zone_hash=hz) <= 2.5):
                    self._settle_habit("wall_hop", hz, hctx, hpos, "hop", False, "quest_stalled")
            if self.slope_trial is not None:
                sz, sctx, spos, sact, sstart = self.slope_trial
                self.slope_trial = None
                if (snap.zone_hash == sz and 0 <= now - sstart <= 8.5
                        and dist_yards(*spos, snap.x, snap.y, zone_hash=sz) <= 6.0):
                    self._settle_habit("slope_escape", sz, sctx, spos, sact, False, "quest_stalled")
            if constrained:
                return self._reset_entrance(snap, now, label, "入口受阻")
            self.grid.mark_blocked_edge(*pos, heading)
            if self._exiting():
                return self._exit_blocked(snap, now)
            if blocked and scan.dead_end and scan.slope_continuity < 0.35:
                self.grid.mark_blocked_ahead(*pos, heading)
            self.local_subpath.clear()
            self.vision_events.append(dict(event="quest_contact", pos=list(pos), heading=round(heading),
                                           aim=list(aim), waypoint=wp.tag, visual=bool(blocked)))
            self._record_corridor_blocked(snap, heading, now, "quest_contact", frame=frame, scan=scan)
            if travel.proposal:
                # If we completed a diagonal (or prior extension) and hit the wall on re-entry,
                # the flank was traversable. Probe along it up to two bounded extensions without
                # poisoning the 125-vs-85 preference unless the extension itself fails.
                extension = None
                lateral = 0.0
                ext_source = (travel.lesson and travel.lesson[1] == 125) or travel.extended_lesson is not None
                if (travel.return_deadline and ext_source and travel.extensions < 2
                        and scan.valid and not scan.dead_end and travel.waypoint
                        and abs(err) < 30 and travel.attempts < 5):
                    x, y, _ = travel.proposal
                    orig_pos = travel.extended_lesson[2] if travel.extended_lesson is not None else (x, y)
                    wall_direct = bearing_yards_deg(*orig_pos, *travel.waypoint)
                    moved = bearing_yards_deg(x, y, *pos)
                    lateral = dist_yards(x, y, *pos) * math.sin(math.radians(angle_diff_deg(wall_direct, moved)))
                    safer_side = math.copysign(1, lateral) * (scan.left_risk - scan.right_risk) > .12
                    if abs(lateral) >= 4 and safer_side:
                        # Stand off 10 deg past parallel so discrete turn overshoot never grazes the wall.
                        extension = (wall_direct + math.copysign(100, lateral)) % 360
                extended_ok = False
                if extension is not None and not travel.collision_near(pos, extension, now):
                    saved_proposal = travel.proposal
                    saved_zone = travel.proposal_zone
                    saved_lesson = travel.lesson
                    saved_ext = travel.extended_lesson
                    prev_ext = travel.extensions
                    deferred = saved_ext or (saved_lesson[0], saved_lesson[1], (saved_proposal[0], saved_proposal[1]))
                    travel.end_bypass(False)
                    if self._quest_bypass(snap, now, extension, 9, "wall_extension"):
                        travel.extended_lesson = deferred
                        travel.extensions = prev_ext + 1
                        travel.attempts += 1
                        travel.replan_at = now
                        extended_ok = True
                        self.vision_events.append(dict(event="wall_extension", bearing=extension,
                                                       lateral_yd=round(lateral, 1), count=travel.extensions))
                    else:
                        travel.proposal = saved_proposal
                        travel.proposal_zone = saved_zone
                        travel.lesson = saved_lesson
                        travel.extended_lesson = saved_ext
                if not extended_ok:
                    self._settle_bypass(snap,travel,travel.proposal,False,"collision")
                    travel.end_bypass(True)
            elif self.passage.active and (wp.tag == "south_cross" or travel.contacts >= 2):
                return self._change_passage(snap, now, label)
            elif not self.passage.active and blocked and not scan.dead_end:
                # A physically confirmed collision makes a clear visual opening actionable.
                # Size both turn angle and forward bypass reach from the measured obstacle span!
                door = scan_doorway_opening(frame)
                steer = scan.recommended_turn_deg if abs(scan.recommended_turn_deg) >= 20.0 else scan.best_steer_deg
                reach_yd = max(7.0, min(22.0, scan.recommended_walk_yd if scan.recommended_walk_yd > 0.0 else 9.0))
                if door.valid and door.found and door.is_framed_doorway:
                    steer = door.door_angle_deg
                    reach_yd = 8.0
                if abs(steer) >= 20 and scan.best_sector_risk < scan.center_risk-.15:
                    if self._quest_bypass(snap, now, heading+steer, reach_yd, "opening"):
                        travel.attempts += 1
                        travel.replan_at = now
            self._stop_walk(cmds)
            return BotStep("QUEST_REROUTE", f"{label} · 前进未靠近，记录障碍并重算路径", cmds)
        # A local bend stays locked until reached; never deflect away from doors/stairs/NPCs/gates.
        precision = constrained or self._exiting() or wp.tag == "shop_door" or wp.tag.startswith(("south_", "cave_"))
        tolerance = 10 if precision else (14 if distance < 10 else 16)
        # Proactive pre-collision lookahead on open quest legs: when fused perception sees a clear
        # wall/dead-end ahead (2 ticks >= 0.74 with open flank, 1 tick dead-end >= 0.78, or outdoor
        # minimap confirming blocked <= 18 yd), steer around it BEFORE nose-bumping into it!
        if (
            not precision
            and not self.passage.active
            and not travel.proposal
            and self.w_held
            and distance > 6.0
            and abs(err) < 28.0
            and scan.valid
            and scan.center_blocked
            and not self._moving_on_slope(scan)
            and (travel.contacts > 0 or (now - travel.replan_at) >= 3.5)
        ):
            # When fresh Depth 3D sees wide-open ground directly ahead (nothing close within ~15 yd:
            # close[4] <= 0.24, or center <= 0.25 & close[4] <= 0.36; real walls/cliffs/fences all have
            # close[4] >= 0.50!), never spin-preempt on high-texture sunlit grass or unlearned minimap dots!
            depth_open_ahead = bool(
                self.last_depth_scan is not None
                and self.last_depth_scan.valid
                and 0.0 <= now - self.last_depth_at <= 0.65
                and not self.last_depth_scan.dropoff_ahead
                and len(self.last_depth_scan.sector_closeness) == 9
                and (
                    float(self.last_depth_scan.sector_closeness[4]) <= 0.24
                    or (
                        float(self.last_depth_scan.center_risk) <= 0.25
                        and float(self.last_depth_scan.sector_closeness[4]) <= 0.36
                    )
                )
            )
            mm_blk_soon = bool(
                self.last_minimap_scan is not None
                and self.last_minimap_scan.valid
                and self.last_minimap_scan.is_outdoor
                and self.last_minimap_scan.model_ready
                and self.last_minimap_scan.goal_blocked
                and self.last_minimap_scan.goal_clear_yd <= 18.0
                and scan.center_risk >= 0.65
            )
            has_open_flank = scan.best_sector_risk <= scan.center_risk - 0.18 and abs(scan.best_steer_deg) >= 18.0
            preempt = (not depth_open_ahead) and (
                (scan.dead_end and scan.center_risk >= 0.78)
                or (travel.visual_hits >= 2 and scan.center_risk >= 0.74 and has_open_flank)
                or (mm_blk_soon and has_open_flank)
            )
            if preempt:
                steer = (
                    float(scan.recommended_turn_deg)
                    if abs(scan.recommended_turn_deg) >= 18.0
                    else float(scan.best_steer_deg)
                )
                if abs(steer) < 18.0:
                    steer = -42.0 if scan.left_risk <= scan.right_risk else 42.0
                reach_yd = max(7.0, min(22.0, scan.recommended_walk_yd if scan.recommended_walk_yd > 0.0 else 10.0))
                if self._quest_bypass(snap, now, heading + steer, reach_yd, "opening"):
                    travel.attempts += 1
                    travel.replan_at = now
                    dir_zh = "右" if steer > 0 else "左"
                    if abs(steer) >= 34.0 or scan.obstacle_size_class in ("large", "huge"):
                        self._stop_walk(cmds)
                    hold = int(max(55, min(520, abs(steer) * 850.0 / self.turn_rate_dps)))
                    issued = self._turn(cmds, "RIGHT" if steer > 0 else "LEFT", hold,
                                        now=now, before_heading=heading)
                    travel.turn_until = self._after_turn(now, hold, 0.14, issued)
                    self.vision_events.append(dict(
                        event="quest_vis_preempt", pos=list(pos), heading=round(heading),
                        steer=round(steer, 1), reach_yd=round(reach_yd, 1),
                        size=scan.obstacle_size_class, steps=scan.recommended_walk_steps,
                        center=round(scan.center_risk, 2),
                        dead_end=bool(scan.dead_end), mm_blk=bool(mm_blk_soon),
                    ))
                    size_zh = {"small": "小障", "medium": "中障", "large": "大障", "huge": "全屏墙"}.get(
                        scan.obstacle_size_class, "障碍"
                    )
                    return BotStep(
                        "QUEST_REROUTE",
                        f"{label} · 预判前方{size_zh}({scan.center_risk:.2f}/宽{int(round(scan.obstacle_width_frac*100))}%)，"
                        f"向{dir_zh}绕行{abs(steer):.0f}°并前行{reach_yd:.0f}码(约{scan.recommended_walk_steps}步)",
                        cmds,
                        tick_hint=0.08,
                    )
        # Keep a straight, closing leg stable through GPS quantisation. Avoid
        # a second tap to correct the last few degrees of a medium turn.
        if self.w_held and not precision and not blocked and self.terrain.kind == "advancing":
            tolerance += 3
        if abs(err) > tolerance:
            if precision and self.w_held and abs(err) > 30:
                # A character can coast 1–2 yd after W is released. Measure
                # from the stopped position before committing a sharp corner.
                self._stop_walk(cmds)
                travel.turn_until = now + .18
                return BotStep("QUEST_WAIT", f"{label} · 窄口先停步，复测位置再转弯", cmds)
            self._stop_walk(cmds)
            hold = int(max(45, min(520, (abs(err)-2) * 990 / self.turn_rate_dps)))
            issued = self._turn(cmds, "RIGHT" if err > 0 else "LEFT", hold,
                                now=now, before_heading=heading)
            travel.turn_until = self._after_turn(now, hold, 0.24, issued)
            return BotStep("QUEST_HUB", f"{label} · 对准{wp.tag} 偏{err:+.0f}°", cmds)
        self._ensure_walk(cmds, now)
        return BotStep("QUEST_HUB", f"{label} · {wp.tag} 余{distance:.1f}码，保持前进", cmds,
                       tick_hint=0.08 if blocked or distance < 8 else 0.14)

    def _visit_quest_hub(self, snap: LampSnapshot, frame: np.ndarray, now: float) -> BotStep:
        """Visit likely receivers in order. Only marker + hover can trigger a click."""
        cmds: list[Command] = []
        delivery = self.quest_phase == "turnin"
        label = "交任务" if delivery else "接任务"
        if delivery and self.quest_state.clear_since is not None:
            self._stop_walk(cmds)
            return BotStep("QUEST_WAIT", "等待任务簿确认交付", cmds, tick_hint=0.15)
        if now < self.quest_retry_at:
            self._stop_walk(cmds)
            reason = "路线受阻，等待重新观察" if self.quest_route else "未确认，等待新黄标或重试"
            return BotStep("QUEST_WAIT", f"{label} · {reason}", cmds, tick_hint=0.4)
        receiver = TURNINS.get(self.active_turnin, ("", 0))[1]
        # Same NPC positions as build_tirisfal_graph. No graph required.
        hubs = {1: (30.84, 66.20), 2: (31.70, 65.65), 3: (32.15, 66.05), 4: (30.86, 66.05)}
        if self._in_deathknell(snap):
            choices = [receiver] if receiver else [1, 2, 3]
            if not delivery:
                # Start at the giver we just visited. Freeze the order for the
                # whole search so walking to a different hub can't reorder it.
                if self.pickup_hubs is None:
                    nearby = min(choices, key=lambda c: dist_yards(snap.x, snap.y, *hubs[c]))
                    if dist_yards(snap.x, snap.y, *hubs[nearby]) <= 10:
                        choices.remove(nearby)
                        choices.insert(0, nearby)
                    self.pickup_hubs = choices
                choices = self.pickup_hubs
            dest = choices[self.quest_search_index % len(choices)]
            tag = RECEIVERS[dest]
            # Keep the entire tunnel traversal under one owner. IndoorTrail
            # can lose its history at every bend when the minimap flickers.
            returning = bool(self.quest_route and self.quest_route[0].tag in
                             ("cave_path", "cave_mouth", "spider_return"))
            if (delivery and self.active_turnin == 5 and not returning and
                    23 <= snap.x < 27.45 and 57 <= snap.y <= 62):
                source, gates = self.spider_trail.route((snap.x, snap.y))
                x, y = hubs[dest]
                self.quest_route = gates + [NavNode(id=-dest, x=x, y=y, kind="npc", tag=tag)]
                self.quest_travel = QuestTravel()
                self.local_subpath.clear()
                self.terrain.cancel()
                self.indoor_search = False
                self.passage = Passage()
                self.vision_events.append(dict(event="cave_return_start", source=source,
                    pos=[snap.x,snap.y], route=[[p.x,p.y] for p in gates], receiver=tag))
                returning = True
            if dest not in (1, 4) and not returning:
                leave = self._leave_quest_building(snap, frame, now)
                if leave is not None:
                    return leave
            x, y = hubs[dest]
            if not self.quest_route or self.quest_route[-1].tag != tag:
                self.passage = Passage()
                self.quest_route = []
                start = (snap.x, snap.y)
                if snap.y >= 66.95 and 28.0 <= snap.x <= 32.55:
                    self.quest_route = self.passage.begin(self.grid, *start)
                    start = (31.50, 66.47)
                    self.quest_route.append(NavNode(id=-9, x=start[0], y=start[1], tag="courtyard"))
                if dest == 3 and delivery and 33.3 <= start[0] <= 38.5 and 66 <= start[1] <= 70:
                    gate = self.grid.passages.get("deathknell_east")
                    gy = gate[1] if gate and 65.99 <= gate[1] <= 66.32 else 66.13
                    approach = [(35.29,66.79), (34.31,66.45), (33.28,gy), (32.95,66.08),
                                (32.50,66.11), (32.16,66.20)]
                    self.quest_route.extend(NavNode(id=-415-i,x=u,y=v,tag="east_gate")
                                            for i,(u,v) in enumerate(approach) if u < start[0])
                gates = deathknell_chapel_gates(*start) if dest in (1, 4) else ()
                self.entry_retries = 0
                if gates:
                    self.quest_route.extend(NavNode(id=-10-i, x=gx, y=gy, tag=f"chapel_{i}")
                                            for i, (gx, gy) in enumerate(gates[:-2]))
                    self.quest_route.extend(self._entrance_nodes())
                self.quest_route.append(NavNode(id=-dest, x=x, y=y, kind="npc", tag=tag))
                self.quest_travel = QuestTravel()
                self.quest_look_turns = 0
            if dist_yards(snap.x, snap.y, x, y) > 5.0:
                return self._navigate_quest(snap, frame, now, f"{label} · {tag}")
        elif snap.has_coords and snap.guide_x is not None and snap.guide_y is not None:
            choices = []
            if dist_yards(snap.x, snap.y, snap.guide_x, snap.guide_y) > 6.0:
                self.quest_route = [NavNode(id=-1, x=snap.guide_x, y=snap.guide_y, tag="guide")]
                return self._navigate_quest(snap, frame, now, f"{label} · 玩家标记点")
        elif snap.has_coords and not self._in_deathknell(snap):
            choices = []
            mm_q = self._scan_minimap_quests(frame, now)
            pin = (mm_q.nearest_turnin if delivery else mm_q.nearest_available) if (mm_q and mm_q.valid) else None
            if pin is not None and pin.dist_yd > 6.5:
                proj = project_visual_objective(
                    cur_x=snap.x,
                    cur_y=snap.y,
                    cur_heading_deg=0.0,
                    rel_deg=pin.bearing_deg,
                    dist_yd=pin.dist_yd,
                    kind="quest_npc",
                    source="minimap_qmark" if delivery else "minimap_bang",
                    now=now,
                    aspect=self.grid.aspect,
                )
                if proj is not None:
                    self.quest_route = [NavNode(id=-1, x=proj.target_x, y=proj.target_y, tag="minimap_pin")]
                    pin_lbl = "小地图黄问号" if delivery else "小地图黄叹号"
                    return self._navigate_quest(snap, frame, now, f"{label} · {pin_lbl}")
        else:
            choices = []
        self.quest_travel = QuestTravel()
        h, w = frame.shape[:2]
        markers = self._visible_quest_markers(frame, snap, now, w)
        if markers:
            self.quest_look_turns = 0
            return self._interact_with_marker(markers[0], snap, frame, now, w, h, len(markers))
        self._reset_quest_probe()
        self._stop_walk(cmds)
        if self.quest_look_turns >= 2 and self.coach.has_vision:
            self.quest_journal.mark_floor_checked(
                self.quest_journal.floor_hint or ("1F" if self.indoor_trail.inside else "outside"),
                f"到达目标附近环视{self.quest_look_turns}次未见黄标，推测NPC在屋内/二楼/地下",
            )
            self._dispatch_quest_spatial_vlm(
                snap, frame, now, trigger="arrival_scan_empty", label=label,
                target_xy=self._active_quest_target_xy(snap), force=False,
            )
        if self.quest_look_turns < 6:
            self.quest_look_turns += 1
            cmds.append(Command(op="key_tap", key="RIGHT", hold_ms=340))
            self.next_action_at = now + 0.55
            return BotStep("QUEST_SCAN", f"{label} · 环视黄标 {self.quest_look_turns}/6", cmds)
        self.quest_route.clear()
        self.quest_look_turns = 0
        self.quest_search_index += 1
        if self.quest_search_index >= len(choices):
            self.quest_search_index = 0
            if self.coach.has_vision:
                self.quest_journal.mark_floor_checked(
                    self.quest_journal.floor_hint or ("1F" if self.indoor_trail.inside else "outside"),
                    "原地360°环视完毕未见NPC，请大模型立即判断建筑入口/楼梯/地下通道",
                )
                self._dispatch_quest_spatial_vlm(
                    snap, frame, now, trigger="full_scan_empty", label=label,
                    target_xy=self._active_quest_target_xy(snap), force=True,
                )
                self.quest_retry_at = now + 1.5
            else:
                self.quest_retry_at = now + 15.0
                if not delivery:
                    self.pickup_retry_at = now + 120.0
        return BotStep("QUEST_WAIT", f"{label} · 未找到可确认的任务NPC", cmds)

    def _handle_quest(
        self, snap: LampSnapshot, frame: np.ndarray, now: float, w: int, h: int
    ) -> BotStep | None:
        # 1) Waiting for autoInteract walk-up after right-clicking a confirmed golden-marker NPC
        if now < self.quest_wait_dialog_until:
            return BotStep("QUEST_NPC", "正自动走向任务NPC开启对话")
        if self.quest_wait_dialog_until > 0.0:
            # Timed out without opening dialog -> blacklist that marker so we don't loop
            self.quest_wait_dialog_until = 0.0
            if self.quest_clicked_sig is not None:
                self._blacklist_sig(self.quest_clicked_sig, now, ttl=45.0)
                self.quest_clicked_sig = None

        # Do not let grass or a lantern on the road interrupt the route. Search
        # around the destination, where a marker can be verified by friendly hover.
        if self.quest_phase in ("turnin", "pickup"):
            if not snap.has_coords:
                cmds = []
                self._stop_walk(cmds)
                return BotStep("QUEST_WAIT", "等待坐标恢复，保留交接路线", cmds)
            return self._visit_quest_hub(snap, frame, now)

        # A marker visible through a wall must not shortcut the chapel stairs.
        receiver = TURNINS.get(snap.turnin_code, ("", 0))[1]
        outside_chapel = (receiver in (1,4) and self._in_deathknell(snap)
                           and not (30.60 <= snap.x <= 31.23 and 65.94 <= snap.y <= 66.46)
                           and any(n.tag == RECEIVERS[receiver] for n in self.graph.nodes_by_kind("npc")))
        markers = [] if outside_chapel else self._visible_quest_markers(frame, snap, now, w)
        if markers:
            self.quest_look_turns = 0
            return self._interact_with_marker(markers[0], snap, frame, now, w, h, len(markers))

        self._reset_quest_probe()

        # 3) Just accepted/turned in a quest: scan slightly left/right for a 2nd nearby '!'/'?' NPC
        if now < self.quest_stay_until:
            if self.quest_look_turns < 4:
                self.quest_look_turns += 1
                cmds: list[Command] = []
                self._stop_walk(cmds)
                cmds.append(Command(op="key_tap", key="RIGHT", hold_ms=320))
                self.next_action_at = now + 0.45
                return BotStep(
                    "QUEST_SCAN",
                    f"检查附近是否还有其他黄标任务NPC ({self.quest_look_turns}/4)",
                    cmds,
                )
            self.quest_stay_until = 0.0
            self.quest_look_turns = 0

        # 4) If a quest is complete (turn-in needed), walk along graph + obstacle A* to nearest NPC hub
        if not self._needs_delivery(snap) or not snap.has_coords:
            self.quest_hub_id = None
            self.quest_hub_started_at = 0.0
            return None

        npcs = list(self.graph.nodes_by_kind("npc"))
        if snap.turnin_code in TURNINS:
            expected_tag = RECEIVERS[TURNINS[snap.turnin_code][1]]
            npcs = [n for n in npcs if n.tag == expected_tag]
        elif len(npcs) > 1:
            # Legacy lamps report completion without the recipient. Use visible quest
            # markers and normal patrol until a recipient is known.
            if self.quest_hub_id is not None:
                self.quest_hub_id = None
                self.path.clear()
                self.local_subpath.clear()
            return None
        npcs = [n for n in npcs if now >= self.quest_hub_cooldowns.get(n.id, 0.0)]
        if not npcs:
            return None

        if self.quest_hub_id is None or self.quest_hub_id not in self.graph.nodes:
            target = min(npcs, key=lambda n: dist_yards(snap.x, snap.y, n.x, n.y))
            self.quest_waypoint_id = None
            self.quest_last_reached = None
            self.quest_backtracked = False
            self.quest_hub_id = target.id
            self.quest_hub_started_at = now
            self.quest_look_turns = 0
            self.path = self.graph.plan_to_node(snap.x, snap.y, target.id, avoid_nodes=self.blocked_graph_nodes)

        target = self.graph.nodes[self.quest_hub_id]
        if now - self.quest_hub_started_at > 150.0:
            self.quest_hub_cooldowns[target.id] = now + 300.0
            self.quest_hub_id = None
            self.quest_hub_started_at = 0.0
            self.path = []
            return None

        # Walk tightly inside (<= 7.5 yd) so indoor NPCs like Sarvis are NEVER scanned from outside the chapel wall!
        if dist_yards(snap.x, snap.y, target.x, target.y) > 7.5:
            if not self.path:
                self.path = self.graph.plan_to_node(snap.x, snap.y, target.id, avoid_nodes=self.blocked_graph_nodes)
            if not self.path:
                self.quest_hub_cooldowns[target.id] = now + 60.0
                self.quest_hub_id = None
                cmds = []
                self._stop_walk(cmds)
                return BotStep("QUEST_HUB", f"没有到{target.tag}的可达路线，暂停该NPC 60秒", cmds)
            waypoint = self.path[0]
            distance = dist_yards(snap.x, snap.y, waypoint.x, waypoint.y)
            if (
                self.quest_waypoint_id != waypoint.id
                or now - self.last_nav_step_at > 3.0
                or distance <= self.quest_waypoint_best - 3.0
            ):
                self.quest_waypoint_id = waypoint.id
                self.quest_waypoint_best = distance
                self.quest_waypoint_progress_at = now
            elif now - self.quest_waypoint_progress_at >= 18.0:
                cmds = []
                self._stop_walk(cmds)
                self.quest_waypoint_id = None
                if self._reroute_around_blocked(self.path, waypoint, snap):
                    return BotStep("QUEST_HUB", f"交任务路点#{waypoint.id}持续无进展，改走备选路线", cmds)
                entry = self.quest_last_reached
                if (not self.quest_backtracked and entry is not None and entry.id != waypoint.id
                        and dist_yards(snap.x, snap.y, entry.x, entry.y) > 5.0):
                    suffix = self.graph.shortest_path(entry.id, target.id, avoid_nodes=self.blocked_graph_nodes)
                    if suffix:
                        self.quest_backtracked = True
                        self.path = suffix
                        self.local_subpath.clear()
                        return BotStep("QUEST_HUB", f"退回上次已到达的路点#{entry.id}，重新进场", cmds)
                self.quest_hub_cooldowns[target.id] = now + 60.0
                self.quest_hub_id = None
                self.path.clear()
                self.local_subpath.clear()
                return BotStep("QUEST_HUB", f"交任务路点#{waypoint.id}无可用绕路，暂停该NPC 60秒", cmds)
            return self._follow_path(
                self.path,
                snap,
                frame,
                now,
                state="QUEST_HUB",
                label=f"前往交任务({target.tag or 'NPC'})",
                arrive_radius=0.14,
            )

        # Arrived near hub with no golden '?' in current view: look around up to 6 turns (~360°),
        # NEVER blindly click unmarked NPCs!
        cmds = []
        self._stop_walk(cmds)
        if self.quest_look_turns < 6:
            self.quest_look_turns += 1
            cmds.append(Command(op="key_tap", key="RIGHT", hold_ms=340))
            self.next_action_at = now + 0.45
            return BotStep(
                "QUEST_SCAN",
                f"环视寻找金色问号/叹号NPC ({self.quest_look_turns}/6)",
                cmds,
            )

        self.quest_hub_cooldowns[target.id] = now + 300.0
        self.quest_hub_id = None
        self.quest_hub_started_at = 0.0
        self.quest_look_turns = 0
        self.path = []
        return None

    def _repair_step(self, snap, frame, now, w, h):
        cmds = []
        if not self.repair_active:
            self.camp = CampWatch()
            self.sweep = CampSweep()
            self.repair_active = True
            self.repair_sell_sent = False
            self.repair_station = self.repair_tries = self.vendor_scan_idx = 0
            self.repair_clear_since = self.vendor_cursor = None
            self.repair_scan_at = now
            self.quest_route.clear()
            self.local_subpath.clear()
            self.terrain.cancel()
            self._end_tab_scan()
            self.quest_retry_at = 0
            self.vision_events.append(dict(event="repair_start", pos=[snap.x,snap.y], resume=self.field_type))
        state = snap.repair_state
        if state is None or snap.free_bag_slots is None or not snap.has_coords:
            self._stop_walk(cmds)
            return BotStep("REPAIR", "等待耐久和商人信号，请确认新版插件已加载", cmds, tick_hint=.5)
        if not snap.low_durability and state in (0,4):
            self._stop_walk(cmds)
            if self.repair_clear_since is None:
                self.repair_clear_since = now
            if now-self.repair_clear_since < .45:
                return BotStep("REPAIR", "核对修理后耐久", cmds, tick_hint=.2)
            if snap.service_panel:
                cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
            self.repair_active = False
            self.quest_route.clear()
            self.local_subpath.clear()
            self.quest_travel = QuestTravel()
            if self._in_deathknell(snap) and in_repair_shop((snap.x,snap.y)):
                self.indoor_trail.observe(snap.zone_hash, (snap.x,snap.y), True)
            self.vendor_cursor = None
            self.next_action_at = now + .5
            self.vision_events.append(dict(event="repair_done", pos=[snap.x,snap.y], resume=self.field_type))
            return BotStep("REPAIR", "耐久警告已消失，恢复原任务", cmds)
        self.repair_clear_since = None
        if state or snap.service_panel:
            self._stop_walk(cmds)
            if state == 3:
                if snap.has_grey_trash and snap.service_panel and not self.repair_sell_sent:
                    self.repair_sell_sent = True
                    cmds.append(self._cell(snap, CommandCell.REPAIR))
                    self.next_action_at = now+1.5
                    return BotStep("REPAIR","修理费不足，先出售灰色物品并复查报价",cmds)
                return BotStep("REPAIR", "修理费不足，保留商店窗口并暂停出战", cmds, tick_hint=1.)
            if state == 4:
                return BotStep("REPAIR", "修理报价为零但耐久仍告警，暂停出战并复查", cmds, tick_hint=.5)
            if state == 2:
                if self.repair_tries >= 3:
                    return BotStep("REPAIR", "修理未收到确认，停止重复付款操作", cmds, tick_hint=1.)
                self.repair_tries += 1
                cmds.append(self._cell(snap, CommandCell.REPAIR))
                self.next_action_at = now + 1.5
                self.vision_events.append(dict(event="repair_request", attempt=self.repair_tries))
                return BotStep("REPAIR", "商人确认可修理且钱够，修理全部装备", cmds)
            cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
            self.repair_station += 1
            self.vendor_scan_idx = 0
            self.quest_route.clear()
            self.next_action_at = now + .6
            return BotStep("REPAIR", "该窗口不能修理，换下一位商人", cmds)
        return self._approach_merchant(snap, frame, now, w, h, "repair")

    def _approach_merchant(self, snap, frame, now, w, h, purpose):
        cmds = []
        state = "REPAIR" if purpose == "repair" else "VENDOR_TRAVEL"
        role = "修理商" if purpose == "repair" else "商人"
        stations = ((32.40,66.40), (32.40,66.22), (32.41,65.66))
        if self.repair_station >= len(stations):
            self._stop_walk(cmds)
            if now < self.repair_scan_at:
                return BotStep(state, f"未确认{role}，暂停出战后重新观察", cmds, tick_hint=.8)
            self.repair_station = 0
        x,y = stations[self.repair_station]
        if self.repair_station < 2 and in_repair_shop((snap.x,snap.y)):
            # An NPC already within interaction range can be checked in
            # place, including a restart next to the northern counter.
            if dist_yards(snap.x,snap.y,*stations[1]) <= 1.5:
                x,y = stations[1]
        if not self.quest_route or self.quest_route[-1].tag != purpose:
            self.quest_route = []
            if 36.05 < snap.x < 38 and 67.2 < snap.y < 69.5:
                self.quest_route.append(NavNode(id=-719,x=35.76,y=snap.y,tag="camp_exit"))
            if snap.x > 33.35 and snap.y > 65.8:
                # Take the wall opening from the east, not a diagonal into the camp.
                self.quest_route.extend(NavNode(id=-720-i,x=u,y=v,tag="east_gate")
                    for i,(u,v) in enumerate(((35.29,66.79),(34.31,66.45),(33.28,66.13),(32.95,66.13)))
                    if u < snap.x)
            if self.repair_station < 2 and not in_repair_shop((snap.x,snap.y)):
                points = [SHOP_OUTSIDE, SHOP_INSIDE]
                if snap.x > 32.51 or (snap.x > 32.19 and snap.y <= 66.16):
                    points.insert(0,SHOP_CORNER)
                self.quest_route.extend(NavNode(id=-730-i,x=u,y=v,tag="shop_door")
                                        for i,(u,v) in enumerate(points))
            self.quest_route.append(NavNode(id=-711,x=x,y=y,tag=purpose))
            self.quest_travel = QuestTravel()
            self.local_subpath.clear()
        pos = (snap.x,snap.y)
        if now < self.quest_retry_at:
            self._stop_walk(cmds)
            return BotStep(state, "商店路线受阻，等待重新规划", cmds, tick_hint=.5)
        if dist_yards(*pos,x,y)>7 or (self.repair_station < 2 and not in_repair_shop(pos)):
            self.vendor_cursor = None
            self.vendor_scan_idx = 0
            label = "装备耐久告警 · 返回丧钟镇修理" if purpose == "repair" else "前往商人整理背包和补给"
            return self._navigate_quest(snap,frame,now,label)
        self._stop_walk(cmds)
        cursor = self.vendor_cursor
        self.vendor_cursor = None
        if (cursor and snap.hover_friendly and snap.hover_npc==5 and now-cursor[2]<.7
                and (purpose == "repair" or (.1 <= now-cursor[2] and self.conditions.fresh
                     and self.conditions.recent("npc",now,0) == 5))
                and dist_yards(*pos,*cursor[3])<1):
            cmds.append(Command(op="mouse_click",button="right",x=cursor[0],y=cursor[1]))
            if purpose == "supply":
                self.conditions.expect("open_shop", "shop", True, now, 3)
            self.next_action_at = now+2
            return BotStep(state, f"已核对{role}姓名，打开商店", cmds)
        heading = self._heading(frame,now)
        if heading is not None and not self.vendor_scan_idx and dist_yards(*pos,x,y)>1.5:
            delta = angle_diff_deg(heading,bearing_yards_deg(*pos,x,y))
            if abs(delta)>9:
                hold=int(min(620,abs(delta)*960/self.turn_rate_dps))
                issued=self._turn(cmds,"RIGHT" if delta>0 else "LEFT",hold,now=now,before_heading=heading)
                self.next_action_at=self._after_turn(now,hold,.2,issued)
                return BotStep(state, f"面向{role}", cmds)
        probes=[(u,v) for v in (.45,.51,.39,.56) for u in (.50,.46,.54,.42,.58,.36,.64)]
        if self.vendor_scan_idx>=len(probes):
            self.vendor_scan_idx=0
            self.repair_station+=1
            self.repair_scan_at=now+20
            self.quest_route.clear()
            return BotStep(state,f"本处未确认{role}，更换观察点",cmds)
        u,v=probes[self.vendor_scan_idx]
        self.vendor_scan_idx+=1
        self.vendor_cursor=(round(w*u),round(h*v),now,pos)
        cmds.append(Command(op="mouse_move",x=self.vendor_cursor[0],y=self.vendor_cursor[1]))
        self.next_action_at=now+.2
        return BotStep(state,f"核对{role}姓名",cmds)

    def _handle_vendor_trip(
        self, snap: LampSnapshot, frame: np.ndarray, now: float, w: int, h: int
    ) -> BotStep | None:
        """Proactively walk to nearest repair/general vendor when bags full of grey trash
        or durability is critically low (WoWClassicGrindBot + mod-playerbots RpgStrategy)."""
        vendors = self.graph.nodes_by_kind("vendor")
        if not vendors:
            return None
        if self.vendor_target_id is None or self.vendor_target_id not in self.graph.nodes:
            target = min(vendors, key=lambda n: dist_yards(snap.x, snap.y, n.x, n.y))
            self.vendor_target_id = target.id
            self.vendor_started_at = now
            self.vendor_scan_idx = 0
            self.vendor_cursor = None
            self.path = self.graph.plan_to_node(snap.x, snap.y, target.id, avoid_nodes=self.blocked_graph_nodes)

        target = self.graph.nodes[self.vendor_target_id]
        if now - self.vendor_started_at > 180.0:
            self.vendor_cooldown_until = now + 180.0
            self.vendor_target_id = None
            self.vendor_started_at = 0.0
            self.path = []
            return None

        if dist_yards(snap.x, snap.y, target.x, target.y) > 6.5:
            if not self.path:
                self.path = self.graph.plan_to_node(snap.x, snap.y, target.id, avoid_nodes=self.blocked_graph_nodes)
            return self._follow_path(
                self.path,
                snap,
                frame,
                now,
                state="VENDOR_TRAVEL",
                label=f"回城修装卖灰({target.tag or '商人'})",
                arrive_radius=0.16,
            )

        cmds: list[Command] = []
        self._stop_walk(cmds)
        if snap.hover_friendly and self.vendor_cursor is not None:
            px, py = self.vendor_cursor
            self.vendor_cursor = None
            cmds.append(Command(op="mouse_click", button="right", x=px, y=py))
            self.next_action_at = now + 0.90
            return BotStep("VENDOR_TRAVEL", f"确认商人({target.tag})，右键打开卖灰修装", cmds)

        # Face the vendor's map bearing before hovering. Use a +-9 deg deadband because the
        # minimum 50ms tap turns ~7.5-9 deg (a +-5 deg deadband limit-cycles under heading noise!)
        # and the hover sweep already covers +-15 deg horizontally around screen center.
        cur_h = self._heading(frame, now)
        if cur_h is not None and self.vendor_scan_idx == 0 and dist_yards(snap.x, snap.y, target.x, target.y) >= 1.5:
            want_b = bearing_yards_deg(snap.x, snap.y, target.x, target.y)
            err = angle_diff_deg(cur_h, want_b)
            if abs(err) > 9.0:
                key = "RIGHT" if err > 0 else "LEFT"
                hold = int(min(360, max(50, abs(err) / self.turn_rate_dps * 840.0)))
                self._turn(cmds, key, hold, before_heading=cur_h, now=now, commit=False)
                self.next_action_at = now + hold / 1000.0 + 0.14
                return BotStep("VENDOR_TRAVEL", f"面朝商人({target.tag}) 偏 {err:+.0f}°", cmds)

        pts = (
            (0.50, 0.46),
            (0.46, 0.48),
            (0.54, 0.48),
            (0.42, 0.46),
            (0.58, 0.46),
            (0.50, 0.52),
            (0.34, 0.46),
            (0.66, 0.46),
        )
        if self.vendor_scan_idx >= len(pts) * 3:
            self.vendor_cooldown_until = now + 180.0
            self.vendor_target_id = None
            self.vendor_started_at = 0.0
            return None
        idx = self.vendor_scan_idx % len(pts)
        if idx == 0 and self.vendor_scan_idx > 0 and self.vendor_cursor is not None:
            # Sweep LEFT on pass 2, then RIGHT*2 on pass 3 (past center), and keep idx=0 for next tick!
            pass_num = self.vendor_scan_idx // len(pts)
            turn_key = "LEFT" if pass_num == 1 else "RIGHT"
            turn_ms = 240 if pass_num == 1 else 480
            self.vendor_cursor = None
            self._turn(cmds, turn_key, turn_ms)
            self.next_action_at = now + turn_ms / 1000.0 + 0.14
            return BotStep("VENDOR_TRAVEL", f"微调朝向({turn_key})定位商人NPC", cmds)
        self.vendor_scan_idx += 1
        px, py = int(w * pts[idx][0]), int(h * pts[idx][1])
        self.vendor_cursor = (px, py)
        cmds.append(Command(op="mouse_move", x=px, y=py))
        self.next_action_at = now + 0.18
        return BotStep("VENDOR_TRAVEL", f"定位商人 ({idx + 1}/{len(pts)})", cmds)

    # ------------------------------------------------------------------
    # Self-Evolving Experience Memory + On-Demand Async LLM Coach
    # ------------------------------------------------------------------
    def _verify_active_experience(self, snap: LampSnapshot, now: float) -> None:
        if self.coach_active_recipe is None or self.coach_baseline is None:
            return
        if now < self.coach_verify_at:
            return
        if self.coach_exec_queue:
            self._cancel_coach_actions("macro_expired")
            return
        bx, by, blvl, bxp, bkills, bquests, bdeaths = self.coach_baseline
        anomaly = self.coach_active_anomaly
        recipe = self.coach_active_recipe
        moved_yd = dist_yards(bx, by, snap.x, snap.y, zone_hash=snap.zone_hash) if snap.has_coords else 0.0
        gained_prog = ((snap.level,snap.xp_pct) > (blvl,bxp) or self.kills > bkills)
        if self.mode=="quest" and self.coach_objective:
            key,remaining = self.coach_objective
            gained_prog = ((snap.quest_key==key and snap.quest_remaining is not None
                            and snap.quest_remaining<remaining)
                           or bool(snap.turnin_code and snap.turnin_code==DELIVERY.get(key)))
        if self.coach_turnin_code and self.coach_reward_seq is not None:
            gained_prog = (reward_advanced(self.coach_reward_seq, snap.reward_seq)
                           and snap.reward_code == self.coach_turnin_code
                           and snap.reward_npc == TURNINS[self.coach_turnin_code][1])
        if self.deaths > bdeaths:
            succeeded = False
        elif self.coach_turnin_code and self.coach_reward_seq is not None:
            succeeded = gained_prog
        elif self.coach_wall_waypoint is not None:
            succeeded = gained_prog or (not self.coach_turnin_code and self.coach_wall_waypoint_reached)
        elif self.mode=="quest" and self.coach_objective:
            # Travelling sixteen yards, even away from the task, cannot
            # establish that this fix recovered the original objective.
            succeeded = gained_prog
        elif anomaly is not None and anomaly.kind == "REPEATED_DEATH":
            succeeded = (self.deaths == bdeaths) and (moved_yd >= 12.0 or gained_prog)
        elif anomaly is not None and (
            anomaly.kind == "NO_XP_PROGRESS"
            or (anomaly.kind == "SMALL_AREA_STUCK" and "ENGAGE" in anomaly.recent_states)
        ):
            succeeded = gained_prog
        else:
            succeeded = gained_prog or (moved_yd >= 16.0 and self.last_step_state not in ("WALL_LEARN", "DEEP_UNSTICK"))

        act_hdg = self.coach_activation_heading
        recorded = self.experiences.record_outcome(
            recipe, succeeded=succeeded, now=now, anomaly=anomaly, heading_deg=act_hdg
        )
        local_veto = self.experiences.veto(recorded, anomaly, heading_deg=act_hdg) if anomaly else None
        self.vision_events.append(dict(event="recipe_verified", recipe=recipe.recipe_id,
            succeeded=succeeded, moved_yd=round(moved_yd,1), consecutive_failures=recorded.consecutive_failures,
            local_veto=bool(local_veto),
            eligible=not local_veto and recorded.wins>recorded.fails and recorded.consecutive_failures<2))
        if anomaly is not None:
            self.coach.log_evolution_ticket(anomaly, recipe, succeeded=succeeded)
        if succeeded:
            self.coach_tried_ids.clear()
            self.coach_failed_notes.clear()
            self.progress_monitor.reset_after_recovery(now, snap.x, snap.y)
        else:
            self.coach_failed_notes.append(f"{recipe.plan_type}:{recipe.diagnosis[:48]}")
            self.coach_failed_notes = self.coach_failed_notes[-4:]
            # Failed recovery -> allow quick escalation to a different strategy within 6s
            self.progress_monitor.last_trigger_at = now - max(0.0, self.progress_monitor.trigger_cooldown_s - 6.0)
        self.coach_active_recipe = None
        self.coach_active_anomaly = None
        self.coach_baseline = None

    def _activate_experience_recipe(
        self,
        recipe: ExperienceRecipe,
        anomaly: ProgressAnomaly,
        snap: LampSnapshot,
        now: float,
        w: int,
        h: int,
        *,
        replayed: bool,
        frame: np.ndarray | None = None,
    ) -> BotStep:
        cmds: list[Command] = []
        self._stop_walk(cmds)
        act_hdg = self.est_heading if self.est_heading is not None else self.last_nav_heading
        veto = self.experiences.veto(recipe, anomaly, heading_deg=act_hdg)
        if veto:
            other = self.experiences.lookup(anomaly, exclude_ids=self.coach_tried_ids, heading_deg=act_hdg)
            self.vision_events.append(dict(event="recovery_veto",plan=recipe.plan_type,
                failures=veto.count,pos=[anomaly.x,anomaly.y],alternative=other.recipe_id if other else None))
            if other is None:
                self.coach_failed_notes = (self.coach_failed_notes+
                    [f"{recipe.plan_type} 在此处已失败{veto.count}次，换一种方案"])[-4:]
                self.next_action_at=now+.2
                return BotStep("COACH_WAIT","此处已重复失败，取消相同动作并恢复本地规划",cmds)
            recipe,replayed = other,True
        elif not replayed or recipe.radius_yd == 0.0:
            avoid_info = self.experiences.cross_site_avoid(recipe, anomaly)
            if avoid_info is not None:
                orig_pol = policy_key(recipe.plan_type, recipe.plan_args)
                alt = self.experiences.lookup(anomaly, exclude_ids=self.coach_tried_ids, heading_deg=act_hdg)
                alt_basis = "local_recipe"
                if alt is None:
                    advice = self.experiences.advise_policy(anomaly, exclude={orig_pol})
                    if advice and advice.get("policy") in PORTABLE_POLICIES:
                        cand = build_portable_recipe(advice["policy"], anomaly, source="transfer")
                        if cand is not None and not self.experiences.veto(cand, anomaly):
                            alt = cand
                            alt_basis = str(advice.get("basis", "other_sites"))
                if alt is None:
                    fallback_order = {
                        "NO_XP_PROGRESS": ("switch_band(+1)", "clear_and_unstuck"),
                        "REPEATED_DEATH": ("switch_band(-1)",),
                        "SMALL_AREA_STUCK": ("mark_danger", "clear_and_unstuck", "switch_band(+1)"),
                        "STUCK_IN_STATE": ("clear_and_unstuck", "switch_band(+1)"),
                        "IDLE_STARING": ("clear_and_unstuck", "switch_band(+1)"),
                    }.get(anomaly.kind, ("switch_band(+1)",))
                    for fpol in fallback_order:
                        if fpol == orig_pol:
                            continue
                        cand = build_portable_recipe(fpol, anomaly, source="policy_guard")
                        if (cand is not None
                                and not self.experiences.veto(cand, anomaly)
                                and self.experiences.cross_site_avoid(cand, anomaly) is None):
                            alt = cand
                            alt_basis = "avoid_zero_win"
                            break
                if alt is not None:
                    self.vision_events.append(dict(
                        event="policy_override", anomaly=anomaly.kind,
                        original=orig_pol, chosen=policy_key(alt.plan_type, alt.plan_args),
                        fail_sites=avoid_info[0], scope=avoid_info[1], basis=alt_basis,
                    ))
                    recipe = alt
        if recipe.source == "transfer":
            advice = anomaly.policy_advice or self.experiences.advise_policy(anomaly)
            self.vision_events.append(dict(
                event="policy_transfer", anomaly=anomaly.kind,
                policy=policy_key(recipe.plan_type, recipe.plan_args),
                basis=advice.get("basis", "other_sites"),
                win_sites=advice.get("win_sites", 0),
                fail_sites=advice.get("fail_sites", 0),
            ))
        self.minimap_arrow_untrusted_until = 0.0
        self.minimap_turn_bad_streak = 0
        self.coach_active_recipe = recipe
        self.coach_activation_heading = act_hdg
        self.coach_wall_waypoint = None
        self.coach_wall_waypoint_reached = False
        if any(state in ("WALL_LEARN", "WALL_HOP", "DEEP_UNSTICK") for state in anomaly.recent_states):
            self.coach_wall_waypoint = self.local_goal_id
        self.coach_turnin_code = self.active_turnin
        self.coach_reward_seq = snap.reward_seq
        self.coach_active_anomaly = anomaly
        self.coach_objective = ((snap.quest_key,snap.quest_remaining)
                                if snap.quest_key and snap.quest_remaining else None)
        self.coach_tried_ids.add(recipe.recipe_id)
        self.coach_baseline = (
            snap.x,
            snap.y,
            snap.level,
            snap.xp_pct,
            self.kills,
            snap.quest_count,
            self.deaths,
        )
        self.coach_verify_at = now + 20.0
        self.coach_exec_queue = []
        self.coach_scope = None
        self.coach_macro_sample = None

        ptype = recipe.plan_type
        args = recipe.plan_args
        tag = "复用历史经验" if replayed else f"大模型教练({recipe.source})"

        if ptype == "macro_keys":
            for k, ms in args.get("keys", []):
                self.coach_exec_queue.append(Command(op="key_tap", key=str(k), hold_ms=int(ms)))
            if self.coach_exec_queue:
                first_cmd = self.coach_exec_queue.pop(0)
                if self.coach_exec_queue:
                    self.coach_scope = self._recovery_scope(snap)
                    self.coach_macro_sample = snap.sample_seq
                cmds.append(first_cmd)
                self.next_action_at = now + (first_cmd.hold_ms or 100) / 1000.0 + 0.10
            else:
                self.next_action_at = now + 0.30
        elif ptype == "set_objective":
            cur_hdg = self.est_heading if self.est_heading is not None else self.last_nav_heading
            obj = project_visual_objective(
                cur_x=snap.x,
                cur_y=snap.y,
                cur_heading_deg=cur_hdg if cur_hdg is not None else 0.0,
                rel_deg=args.get("rel_deg"),
                dist_yd=float(args.get("dist_yd", 55.0)),
                target_x=args.get("x"),
                target_y=args.get("y"),
                kind=str(args.get("kind", "quest_area")),
                description=str(args.get("description") or recipe.diagnosis),
                source="vlm" if self.coach.has_vision else recipe.source,
                now=now,
                arrive_radius_yd=float(args.get("arrive_radius_yd", 10.0)),
                ttl_s=float(args.get("ttl_s", 180.0)),
                priority=100,
                aspect=self.grid.aspect,
            )
            if obj is not None:
                self.set_visual_objective(obj, snap=snap)
                self.path = list(self.vision_goal_path)
            self.vision_detour_until = 0.0
            self.quest_detour_pause_until = now + 12.0
            self.coach.poll_scout_result()
            self.next_action_at = now + 0.15
        elif ptype == "detour_xy":
            tx, ty = float(args["x"]), float(args["y"])
            # Promote detour_xy into a high-priority persistent visual objective too, while keeping
            # self.path populated via NavGraph road nodes so cross-town detours never clip walls!
            obj = project_visual_objective(
                cur_x=snap.x,
                cur_y=snap.y,
                cur_heading_deg=self.est_heading,
                target_x=tx,
                target_y=ty,
                kind="landmark",
                description=recipe.diagnosis or f"绕行至({tx:.1f},{ty:.1f})",
                source=recipe.source,
                now=now,
                arrive_radius_yd=10.0,
                ttl_s=120.0,
                priority=115,
                aspect=self.grid.aspect,
            )
            if obj is not None:
                self.set_visual_objective(obj, snap=snap)
                self.path = list(self.vision_goal_path)
            else:
                self.local_subpath = self.grid.plan(snap.x, snap.y, tx, ty)
                self.path = [NavNode(id=-1, x=tx, y=ty, kind="road")]
            self.vision_detour_until = 0.0
            self.quest_detour_pause_until = now + 12.0
            self.coach.poll_scout_result()
            self.next_action_at = now + 0.15
        elif ptype == "mark_danger":
            if snap.has_coords and self.est_heading is not None:
                self.yields.danger(snap.zone_hash,(snap.x,snap.y),now,snap.level)
                self.vision_events.append(dict(event="temporary_danger",pos=[snap.x,snap.y],ttl=45))
            self.local_subpath = []
            self.path = []
            cmds.append(Command(op="key_tap", key="S", hold_ms=350))
            self.next_action_at = now + 0.45
        elif ptype == "switch_band":
            delta = int(args.get("delta", 1))
            self.level_band_offset = max(-2, min(2, self.level_band_offset + delta))
            if self.quest_hub_id is not None:
                self.quest_hub_cooldowns[self.quest_hub_id] = now + 300.0
                self.quest_hub_id = None
                self.quest_hub_started_at = 0.0
            self.vendor_target_id = None
            self.patrol_targets = []
            self.path = []
            self.local_subpath = []
            cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
            self.next_action_at = now + 0.30
        elif ptype == "click_world":
            px = int(round(w * float(args["fx"])))
            py = int(round(h * float(args["fy"])))
            btn = str(args.get("button", "right"))
            cmds.append(Command(op="mouse_click", button=btn, x=px, y=py))
            self.next_action_at = now + 0.70
        elif ptype == "clear_and_unstuck":
            self.resting = False
            if self.quest_hub_id is not None:
                self.quest_hub_cooldowns[self.quest_hub_id] = now + 300.0
            self.quest_hub_id = None
            self.quest_hub_started_at = 0.0
            self.vendor_target_id = None
            self.vendor_started_at = 0.0
            self.path = []
            self.local_subpath = []
            self.patrol_targets = []
            cmds.append(self._cell(snap, CommandCell.CLEAR_UI))
            # Closing panels is NOT a fix when the body is wedged against geometry. Reuse the local
            # escape ladder instead: back off nose-first, turn ~150 deg away from the blocked half,
            # then actually walk for 2.4 s under the escape lock. The old ESC/E/RIGHT recipe was
            # followed by more grinding in 5/5 coach verdicts on 2026-12-10 20:47.
            hdg = self._heading(frame, now) if frame is not None else self.est_heading
            if frame is not None:
                self.last_visual_scan = self._scan_corridor(frame)
                self.last_visual_scan_at = now
            side = self._stuck_pocket(self.last_visual_scan)
            deg = 150.0
            turn_s = min(1.0, max(0.20, deg / max(self.turn_rate_dps, 1e-6) * 0.98))
            self.clear_visual_objective("教练判定卡死")
            cmds.append(Command(op="key_tap", key="S", hold_ms=420))
            if hdg is not None:
                self.vision_detour_heading = (hdg + deg * side) % 360.0
            self.vision_detour_until = now + turn_s + 2.4
            self.vision_detour_reason = f"教练脱困({deg:.0f}°)"
            self.escape_until = now + turn_s + 2.4
            self.escape_deg = deg * side
            self.visual_steer_offset_deg = 0.0
            self.visual_steer_until = 0.0
            self.visual_steer_side = side
            self.turn_commit_side = 0
            self.turn_commit_until = 0.0
            issued = self._turn(
                cmds, "RIGHT" if side > 0 else "LEFT", int(turn_s * 1000.0),
                before_heading=hdg, now=now, urgent=True,
            )
            self.next_action_at = max(now + 0.55, self._after_turn(now, int(turn_s * 1000.0), 0.15, issued))
        elif ptype == "use_hearthstone":
            self.resting = False
            self.quest_hub_id = None
            self.vendor_target_id = None
            self.clear_visual_objective()
            self.path = []
            self.local_subpath = []
            self.patrol_targets = []
            cmds.append(self._cell(snap, CommandCell.HEARTHSTONE))
            self.next_action_at = now + 11.0  # 10s Hearthstone cast bar
            self.coach_verify_at = now + 18.0

        return BotStep(
            "COACH",
            f"[{tag}] {anomaly.kind} -> {ptype}: {recipe.diagnosis}",
            cmds,
            tick_hint=0.09,
        )

    def _recovery_scope(self, snap):
        # Position changes are expected while escaping. A different task or
        # target, even with the same number of quests, needs a new decision.
        return (snap.zone_hash, snap.v2_ready, snap.has_coords, snap.quest_strip_present,
                snap.quest_key, snap.quest_count, snap.mission_code, snap.quest_remaining,
                snap.objective_stage2, snap.objective_kill, snap.turnin_code, snap.reward_seq,
                snap.guide_x, snap.guide_y, snap.target_seq, snap.target_dead,
                snap.player_dead, snap.player_ghost, self.kills, self.deaths)

    def _cancel_coach_actions(self, reason):
        if not self.coach_exec_queue and self.coach_pending_anomaly is None:
            return
        self.vision_events.append(dict(event="coach_cancelled", reason=reason,
                                       remaining=len(self.coach_exec_queue)))
        if self.coach_exec_queue:
            # A partial macro can't take credit for progress made in combat.
            self.coach_active_recipe = self.coach_active_anomaly = self.coach_baseline = None
            self.coach_exec_queue.clear()
        if self.coach_pending_anomaly is not None and self.coach_cached_pending is None:
            self.coach.cancel_recipe()
        self.coach_pending_anomaly = None
        self.coach_scope = self.coach_macro_sample = self.coach_cached_pending = None
        self.coach_wait_started_at = 0.

    def _tick_experience_coach(
        self,
        snap: LampSnapshot,
        frame: np.ndarray,
        now: float,
        w: int,
        h: int,
        *,
        hub_plan: bool = False,
    ) -> BotStep | None:
        # A local receipt wait is not an idle navigation failure. Never carry
        # an old unstuck macro across a resurrection or a panel transition.
        if self.coach_exec_queue and self.coach_scope is not None:
            if self.coach_scope != self._recovery_scope(snap):
                self._cancel_coach_actions("context_changed")
                return None
            if now >= self.coach_verify_at or now > self.next_action_at + 1.5:
                self._cancel_coach_actions("macro_expired")
                return None
        awaiting_life = (snap.player_ghost and
                         (self.effects["resurrect"].attempts or snap.recovery_state in (1, 2)))
        returning = self.was_dead_or_ghost and not (snap.player_dead or snap.player_ghost)
        awaiting_panel = ((snap.inventory_panel or snap.service_panel) and not snap.combat
                          and not (snap.player_dead or snap.player_ghost))
        awaiting_route = (self.effects["reroute"].blocked and self.quest_route
                          and not self.coach.has_vision and not snap.combat
                          and not (snap.player_dead or snap.player_ghost)
                          and self.quest_travel.waypoint == (self.quest_route[0].x, self.quest_route[0].y))
        if awaiting_life or returning or awaiting_panel or awaiting_route:
            self._cancel_coach_actions("local_recovery")
            if returning or self.progress_monitor.special_state_since is not None:
                self.progress_monitor.reset_after_recovery(now, snap.x, snap.y)
            return None
        protected_state = (
            snap.combat
            or self.was_in_combat
            or now < self.loot_until
            or not snap.ready
            or snap.mode in (1, 2, 3)
            or snap.service_panel
            or snap.inventory_panel
        )
        # Keep ProgressMonitor fed even during protected states and quest-owned hub_plan legs!
        # Healthy COMBAT/DIALOG/VENDOR/REST/GHOST return None (no takeover); only a genuine
        # >=40s STUCK_IN_STATE deadlock escalates through ExperienceMemory / LLM Coach.
        stuck_recovery_in_flight = (
            self.coach_pending_anomaly is not None
            and self.coach_pending_anomaly.kind == "STUCK_IN_STATE"
        ) or (
            bool(self.coach_exec_queue)
            and self.coach_active_anomaly is not None
            and self.coach_active_anomaly.kind == "STUCK_IN_STATE"
        )
        if (protected_state or hub_plan) and not stuck_recovery_in_flight:
            if (
                self.coach_active_recipe is not None
                or self.coach_exec_queue
                or self.coach.is_busy()
            ):
                return None
            stuck_anom = self.progress_monitor.observe(
                now=now,
                zone_hash=snap.zone_hash,
                x=snap.x,
                y=snap.y,
                has_coords=snap.has_coords,
                level=snap.level if snap.v2_ready else self.last_level,
                xp_pct=snap.xp_pct,
                quests=snap.quest_count,
                kills=self.kills,
                deaths=self.deaths,
                state=self.last_step_state,
                in_combat=snap.combat,
                resting=self.resting,
                dead_or_ghost=snap.player_dead or snap.player_ghost,
                hp_pct=snap.hp_pct,
                target_hp_pct=snap.target_hp_pct,
                failed_attempts=self.coach_failed_notes[-4:],
            )
            if stuck_anom is None or stuck_anom.kind != "STUCK_IN_STATE":
                return None
            anomaly = stuck_anom
        else:
            pending = self.coach_pending_anomaly
            # A movement cooldown prevents issuing the next key, not observing
            # displacement. Missing these ticks hides sustained contact with walls.
            if now < self.next_action_at and (pending is not None or self.coach_exec_queue):
                return None
            if pending is not None and (now - self.coach_wait_started_at > 15
                    or snap.zone_hash != pending.zone_hash or self.kills != pending.kills
                    or (self.coach_scope is not None and self.coach_scope != self._recovery_scope(snap))
                    or snap.quest_count != pending.quests or snap.level != pending.level or snap.xp_pct != pending.xp_pct
                    or (snap.has_coords and pending.x and pending.y
                        and dist_yards(pending.x,pending.y,snap.x,snap.y,zone_hash=snap.zone_hash) > 12)):
                self._cancel_coach_actions("context_changed")
                return None
            # 1) Finish any remaining queued macro steps from the active recovery recipe
            if self.coach_exec_queue:
                if self.coach_macro_sample is not None and (snap.sample_seq is None or
                        not 0 < (snap.sample_seq - self.coach_macro_sample) % 256 < 128):
                    return BotStep("COACH_WAIT", "等待恢复动作后的新画面", tick_hint=.09)
                cmd = self.coach_exec_queue.pop(0)
                self.coach_macro_sample = snap.sample_seq if self.coach_exec_queue else None
                if not self.coach_exec_queue:
                    self.coach_scope = None
                hold_s = (cmd.hold_ms or 100) / 1000.0
                self.next_action_at = now + hold_s + 0.10
                return BotStep("COACH", f"执行经验恢复动作 ({cmd.key or cmd.op})", [cmd], tick_hint=0.09)

            replayed = self.coach_cached_pending is not None
            ready_recipe = self.coach_cached_pending if replayed else self.coach.poll_ready()
            if ready_recipe is not None and self.coach_pending_anomaly is not None:
                anom = self.coach_pending_anomaly
                self.coach_pending_anomaly = None
                self.coach_scope = self.coach_cached_pending = None
                self.coach_wait_started_at = 0.0
                if replayed:
                    self.experience_replays += 1
                return self._activate_experience_recipe(
                    ready_recipe, anom, snap, now, w, h, replayed=replayed, frame=frame
                )

            # 2.5) STOP & WAIT cleanly while LLM Coach is diagnosing (never keep walking/wall-bashing!)
            if self.coach.is_busy():
                if self.coach_wait_started_at > 0.0 and (now - self.coach_wait_started_at) <= 15.0:
                    cmds: list[Command] = []
                    self._stop_walk(cmds)
                    kind = self.coach_pending_anomaly.kind if self.coach_pending_anomaly else "ANOMALY"
                    return BotStep(
                        "COACH_WAIT",
                        f"角色无有效行为({kind})，已停步等待大模型诊断({now - self.coach_wait_started_at:.1f}s)",
                        cmds,
                        tick_hint=0.15,
                    )
                return None

            # 3) Always feed ProgressMonitor (<0.05ms) across ALL states so NO deadlock can hide!
            if self.coach_active_recipe is not None:
                return None
            anomaly = self.progress_monitor.observe(
                now=now,
                zone_hash=snap.zone_hash,
                x=snap.x,
                y=snap.y,
                has_coords=snap.has_coords,
                level=snap.level if snap.v2_ready else self.last_level,
                xp_pct=snap.xp_pct,
                quests=snap.quest_count,
                kills=self.kills,
                deaths=self.deaths,
                state=self.last_step_state,
                in_combat=snap.combat,
                resting=self.resting,
                dead_or_ghost=snap.player_dead or snap.player_ghost,
                hp_pct=snap.hp_pct,
                target_hp_pct=snap.target_hp_pct,
                failed_attempts=self.coach_failed_notes[-4:],
            )
            if anomaly is None:
                return None

        # Quest navigation owns per-waypoint retries and NPC cooldowns. Suppressing
        # NO_XP_PROGRESS avoids aborting a healthy turn-in walk, while still allowing
        # SMALL_AREA_STUCK / IDLE_STARING deadlocks to be rescued immediately.
        if (
            self.mode == "quest"
            and snap.any_quest_complete
            and self.quest_hub_id is not None
            and anomaly.kind == "NO_XP_PROGRESS"
            and not snap.combat
        ):
            return None

        # 4) EXPERIENCE MEMORY FIRST (<0.5ms, ZERO LLM CALLS!)
        cur_hdg = self.est_heading if self.est_heading is not None else self.last_nav_heading
        cached = self.experiences.lookup(anomaly, exclude_ids=self.coach_tried_ids, heading_deg=cur_hdg)
        if cached is not None:
            if now < self.next_action_at:
                self.coach_pending_anomaly = anomaly
                self.coach_scope = self._recovery_scope(snap)
                self.coach_cached_pending = cached
                self.coach_wait_started_at = now
                cmds = []
                self._stop_walk(cmds)
                return BotStep("COACH_WAIT", "已发现受阻，等当前动作结束后复核恢复方案", cmds)
            self.experience_replays += 1
            return self._activate_experience_recipe(
                cached, anomaly, snap, now, w, h, replayed=True
            )

        # 5) NOVEL ANOMALY -> IMMEDIATELY STOP CHARACTER & launch LLM/VLM Coach!
        cmds = []
        self._stop_walk(cmds)
        self.coach_interventions += 1
        self.coach_pending_anomaly = anomaly
        self.coach_scope = self._recovery_scope(snap)
        self.coach_wait_started_at = now
        anomaly.failed_sites = self.experiences.failed_sites(anomaly)
        anomaly.policy_summary = self.experiences.summarize_lessons(anomaly)
        anomaly.policy_advice = self.experiences.advise_policy(anomaly)
        if anomaly.failed_sites:
            self.vision_events.append(dict(event="coach_prior_failures", kind=anomaly.kind,
                                           sites=anomaly.failed_sites))
        self.coach.request_async(anomaly, frame)
        return BotStep(
            "COACH_WAIT",
            f"检测到无有效行为({anomaly.kind})，已立即停步呼叫大模型诊断",
            cmds,
            tick_hint=0.15,
        )
