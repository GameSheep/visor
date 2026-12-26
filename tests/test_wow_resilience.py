"""Anti-deadlock and self-recovery stress tests for WoW Classic field execution."""

from __future__ import annotations

from visor.games.wow_classic.agent import AgentDecision, WoWFieldAgent
from visor.games.wow_classic.navigation import LandmarkNavigator
from visor.games.wow_classic.operations import FieldOperations
from visor.games.wow_classic.screen_runner import _AgentFrameHydrator
from visor.games.wow_classic.state import NearbyUnit, WorldSnapshot
from visor.games.wow_classic.tracker import tracker_entries
from visor.games.wow_classic.upkeep import RecoveryManager, TownTripPlan
from visor.games.wow_classic.watchdog import SelfRecoveryWatchdog


def _world(now: float = 10.0) -> WorldSnapshot:
    snap = WorldSnapshot(now=now)
    snap.ui.screen_mode = "world"
    snap.ui.hud_visible = True
    snap.self_state.in_combat = False
    snap.self_state.posture = "standing"
    snap.self_state.hp_pct = 100.0
    return snap


def test_relogin_dropped_key_retries_and_escapes_instead_of_deadlocking():
    agent = WoWFieldAgent()
    snap = _world(1.0)
    snap.ui.screen_mode = "loading"
    agent.step(snap)

    # Return to world; first L press is sent, then completely ignored (dropped)
    snap.ui.screen_mode = "world"
    snap.now = 2.0
    first = agent.step(snap)
    assert first.reason == "relogin_verify_quests" and first.command.key == "L"
    agent.action_sent(first, snap.now)

    # Immediately next frame: waits cleanly without double-toggling
    snap.now = 2.5
    assert agent.step(snap).command is None

    # After 5s timeout, retries L (up to 3 total attempts), then escapes to bags instead of freezing forever
    for t in (8.0, 14.0):
        snap.now = t
        retry = agent.step(snap)
        assert retry.reason == "relogin_verify_quests" and retry.command.key == "L"
        agent.action_sent(retry, snap.now)

    snap.now = 20.0
    first_escape = agent.step(snap)
    assert first_escape.reason in ("watchdog_soft_reset", "relogin_verify_bags")
    snap.now = 20.5
    escaped = agent.step(snap)
    assert escaped.reason == "relogin_verify_bags" and escaped.command.key == "B"
    agent.action_sent(escaped, snap.now)
    agent.session.mark_turnin_clicked("unfinished")
    snap.ui.screen_mode = "quest_dialog"
    for t in (27, 34, 41, 90):
        snap.now = t
        d = agent.step(snap, hits={"finish": (1, 1)})
        if d.command:
            assert d.command.key == "B"
            agent.action_sent(d, t)
    assert agent.session.pending_verification and not agent._recovery_reads
    assert agent.session.pending_turnin_quest == "unfinished"
    snap.self_state.in_combat = True
    assert agent.step(snap).phase == "combat"
    snap.self_state.in_combat = False
    snap.quest_bag.quest_log_opened = True
    snap.quest_bag.bag_opened = True
    snap.client_meta["complete_log"] = True
    agent.step(snap)
    assert (
        not agent.session.pending_verification
        and not agent.session.pending_turnin_quest
    )


def test_cooldown_acknowledged_once_per_dispatched_cast():
    agent = WoWFieldAgent()
    cast = AgentDecision(
        "", None, "combat", "cast_skill", {"spell": "冲锋", "spell_key": "1"}
    )
    for start in (10, 30):
        agent.action_sent(cast, start)
        for t in (start + 1, start + 2, start + 7):
            snap = _world(t)
            snap.client_meta["slots"] = [{"slot": 1, "ready": False, "cd": True}]
            _AgentFrameHydrator._apply_screen_spellbook(
                snap, {"spell:charge:1": (1, 1)}, "warrior"
            )
            agent._sync_combat_and_quest_evidence(snap, [], t)
            assert agent.combat.gcd_until == start + 1 + agent.combat.gcd_s


def test_drop_diagnostics_require_matching_source_and_verified_loot():
    agent = WoWFieldAgent()
    snap = _world()
    snap.quest_bag.quests = tracker_entries(
        {
            "title:1": "Pelts",
            "objective:1:1": "Collect pelt 0/8",
            "title:2": "Horns",
            "objective:2:1": "Collect horn 0/9",
        }
    )
    first, other = (q.objectives[0] for q in snap.quest_bag.quests)
    selected = agent.quests.schedule_next_quest(snap)
    assert selected.title == "Pelts"

    def frame():
        agent._sync_combat_and_quest_evidence(snap, [], snap.now, {"Wolf"})
        snap.now += 1

    for name in ["Boar"] * 6 + ["Wolf"]:
        snap.target.name = name
        snap.target.alive = snap.self_state.in_combat = True
        frame()
        snap.target.alive = snap.self_state.in_combat = False
        frame()
    assert first.kills_observed == other.kills_observed == 0
    agent.action_sent(
        AgentDecision("", None, "loot", "corpse_queue", {"corpse_name": "Wolf"}),
        snap.now,
    )
    snap.ui.screen_mode = "loot"
    frame()
    agent.action_sent(AgentDecision("", None, "loot", "loot_window"), snap.now)
    snap.ui.screen_mode = "world"
    snap.client_meta["fresh_objectives"] = False
    frame()
    assert first.kills_observed == 0
    snap.client_meta["fresh_objectives"] = True
    frame()
    frame()
    assert first.kills_observed == 1 and other.kills_observed == 0


def test_quest_log_open_dropped_key_retries_after_timeout():
    agent = WoWFieldAgent()
    snap = _world(1.0)
    d1 = agent.step(snap)
    assert d1.reason == "open_quest_log" and d1.command.key == "L"
    agent.action_sent(d1, snap.now)

    # Immediate tick waits; after 5s timeout without log opening, retries L cleanly
    snap.now = 2.0
    assert agent.step(snap).command is None
    snap.now = 7.0
    d2 = agent.step(snap)
    assert d2.reason == "open_quest_log" and d2.command.key == "L"


def test_empty_corpse_clears_target_instead_of_looping_mouse_move():
    agent = WoWFieldAgent()
    snap = _world(10.0)
    snap.target.name = "空尸狼"
    snap.target.alive = False
    snap.target.screen_xy = (260, 240)
    snap.quest_bag.quests = tracker_entries(
        {"title:1": "清狼", "objective:1:1": "消灭 幼狼 0/3"}
    )
    snap.quest_bag.quest_log_opened = True

    for i in range(4):
        snap.now = 10.0 + i * 0.5
        dec = agent.step(snap)
        assert dec.reason == "verify_corpse" and dec.command.op == "mouse_move"

    # 5th attempt escapes deadlock with ESC and skips the empty corpse
    snap.now = 12.5
    esc = agent.step(snap)
    assert esc.reason == "clear_empty_corpse" and esc.command.key == "ESC"


def test_candidate_blacklist_cycles_past_non_quest_mob_instead_of_looping():
    agent = WoWFieldAgent()
    snap = _world(10.0)
    snap.quest_bag.quests = tracker_entries(
        {"title:1": "清狼", "objective:1:1": "消灭 幼狼 0/3"}
    )
    snap.quest_bag.quest_log_opened = True
    snap.surroundings.nearby_units = [
        NearbyUnit("wrong", "enemy", (200, 200)),
        NearbyUnit("right", "enemy", (420, 220)),
    ]

    # First click selects candidate 0
    d1 = agent.step(snap)
    assert d1.reason == "select_candidate" and (d1.command.x, d1.command.y) == (
        200,
        200,
    )
    agent.action_sent(d1, snap.now)

    # Target turns out to be a non-quest mob -> candidate 0 is blacklisted and agent picks candidate 1!
    snap.now = 11.0
    snap.target.name = "森林熊"
    snap.target.reaction = "hostile"
    snap.target.alive = True
    d2 = agent.step(snap)
    assert d2.reason == "select_candidate" and (d2.command.x, d2.command.y) == (
        420,
        220,
    )


def test_uncertain_purchase_survives_timeouts_watchdog_and_town_restart():
    ops = FieldOperations(
        LandmarkNavigator(),
        {
            "services": [
                {
                    "action": "buy:food",
                    "stock": 5,
                    "done": "food_stocked",
                    "place": "inn",
                    "npc": "vendor",
                }
            ]
        },
        service_ack_timeout_s=2.0,
        max_service_failures=2,
        town_cooldown_s=30.0,
    )
    snap = _world(10.0)
    snap.ui.screen_mode = "vendor"
    snap.quest_bag.items["food"] = 0
    snap.client_meta["price:buy:food"] = 5
    hits = {"buy:food": (100, 100)}
    plan = TownTripPlan(True, spendable_copper=50)

    snap.quest_bag.gold_copper = 100
    reason, click = ops.service(snap, hits, plan)
    assert click.button == "right"
    ops.sent(reason, snap.now)
    for t in (12.5, 16, 35):
        snap.now = t
        assert ops.service(snap, hits, plan)[1] is None
        ops.reset_transient_locks()
    ops.abort_town_trip(35, cooldown_s=1)
    snap.now = 40
    assert ops.service(snap, hits, plan)[1] is None
    snap.quest_bag.items["food"] = 2
    assert ops.service(snap, hits, plan)[1] is None
    snap.quest_bag.gold_copper = 95
    reason, click = ops.service(snap, hits, plan)
    assert click.button == "right"
    ops.sent(reason, snap.now)
    assert ops.service(snap, {**hits, "failed:buy:food": (1, 1)}, plan)[1] is None
    plan.spendable_copper = 0
    assert ops.service(snap, hits, plan)[1] is None
    plan.spendable_copper = 10
    assert ops.service(snap, hits, plan)[1].button == "right"


def test_departed_transit_timeout_clears_lock_and_replans():
    ops = FieldOperations(
        LandmarkNavigator(),
        {
            "nodes": [
                {"node_id": n, "name": n, "continent": "a", "zone": "z", "kind": "dock"}
                for n in ("A", "B")
            ],
            "edges": [{"src": "A", "dst": "B", "kind": "boat", "cost": 1}],
        },
        departure_stall_s=10.0,
    )
    snap = _world(10.0)
    ops.observe({"at:A": (1, 1)})
    r, c = ops.travel("B", snap, {"at:A": (1, 1), "docked:B": (2, 2), "board:B": (3, 3)})
    assert r == "ride:B" and c is not None
    ops.sent(r, 10.0)

    # Missed the boat: still at A after 12s -> clears departed lock and re-attempts boarding instead of waiting forever
    snap.now = 22.0
    r2, c2 = ops.travel("B", snap, {"at:A": (1, 1), "docked:B": (2, 2), "board:B": (3, 3)})
    assert ops.departed is None
    assert r2 == "ride:B" and c2 is not None


def test_recovery_manager_backs_off_when_food_has_no_effect():
    rm = RecoveryManager(max_failed_rest_attempts=2, rest_cooldown_s=15.0)
    snap = _world(10.0)
    snap.self_state.hp_pct = 50.0
    snap.self_state.hp_rate_per_s = 0.0

    # Attempt 1
    assert rm.step(snap)[1].key == "5"
    # 3.5s later HP unchanged -> Attempt 2
    snap.now = 13.5
    assert rm.step(snap)[1].key == "5"
    # 3.5s later still unchanged -> enters cooldown (no infinite key spam!)
    snap.now = 17.0
    lbl, cmd = rm.step(snap)
    assert cmd is None and rm.rest_cooldown_until > 17.0 and "空转" in lbl


def test_stuck_diagnoser_exhausted_self_recovers_with_esc():
    agent = WoWFieldAgent()
    snap = _world(10.0)
    snap.ui.error_code = "no_los"

    for i in range(4):
        snap.now = 10.0 + i
        dec = agent.step(snap)
        assert dec.reason == "no_los" and dec.command.key in ("Q", "E")

    # 5th tick exhausts StuckActionDiagnoser -> self-recovers with ESC & resets counter
    snap.now = 15.0
    rec = agent.step(snap)
    assert rec.reason == "recover_no_los" and rec.command.key == "ESC"
    assert rec.evidence.get("recovered_from_exhausted") is True


def test_global_watchdog_escalates_all_four_levels_and_respects_black_screen():
    wd = SelfRecoveryWatchdog(
        soft_reset_s=5.0,
        clear_ui_s=10.0,
        spatial_unstick_s=15.0,
        pivot_objective_s=20.0,
        cycle_reset_s=30.0,
        action_cooldown_s=1.0,
    )
    agent = WoWFieldAgent(watchdog=wd)

    # 1. Black / unknown screen -> NEVER emits any recovery keys even after 100s!
    black = WorldSnapshot(now=0.0)
    black.ui.hud_visible = False
    black.ui.screen_mode = "unknown"
    for t in (0.0, 20.0, 50.0, 100.0):
        black.now = t
        assert agent.step(black).command is None

    # 2. Stagnant world state -> cleanly escalates Level 1 -> 2 -> 3 -> 4 -> cycle reset!
    snap = _world(100.0)
    snap.quest_bag.quests = tracker_entries(
        {
            "title:1": "任务A",
            "objective:1:1": "消灭 怪物A 0/2",
            "title:2": "任务B",
            "objective:2:1": "消灭 怪物B 0/3",
        }
    )
    snap.quest_bag.quest_log_opened = True
    agent.step(snap)  # Establish fingerprint at t=100

    snap.now = 106.0
    l1 = agent.step(snap)
    assert l1.reason == "watchdog_soft_reset" and l1.command.op == "stop_all"

    snap.now = 111.0
    l2 = agent.step(snap)
    assert l2.reason == "watchdog_clear_ui" and l2.command.key == "ESC"

    snap.now = 116.0
    l3 = agent.step(snap)
    assert l3.reason == "watchdog_spatial_unstick" and l3.command.key in ("SPACE", "S", "E", "Q")

    snap.now = 121.0
    l4 = agent.step(snap)
    assert l4.reason == "watchdog_pivot"
    assert agent.quests.retry_after.get("任务A", 0.0) > 121.0

    # After cycle_reset_s, watchdog cycles back instead of wedging permanently
    snap.now = 132.0
    cycled = agent.step(snap)
    assert cycled.reason == "watchdog_soft_reset" and cycled.command.op == "stop_all"


def test_real_image_regressions_candidate_priority_hud_mask_and_breath_border():
    import numpy as np

    from visor.games.wow_classic.perception import (
        detect_world_candidates,
        measure_bar_fill,
    )

    # 1. Agent strictly prioritizes enemy nameplate > floating_enemy > motion_unit
    agent = WoWFieldAgent()
    snap = _world(10.0)
    snap.quest_bag.quests = tracker_entries({"title:1": "清蝠", "objective:1:1": "消灭 吸血夜蝠 0/3"})
    snap.quest_bag.quest_log_opened = True
    snap.surroundings.nearby_units = [
        NearbyUnit("road_parallax", "motion_unit", (400, 290)),
        NearbyUnit("duskbat", "floating_enemy", (112, 137)),
    ]
    dec = agent.step(snap)
    assert dec.reason == "select_candidate" and (dec.command.x, dec.command.y) == (112, 137)

    # 2. Bright blue snowy mountain at top-center does NOT trigger fake underwater breath bar
    snow = np.full((450, 800, 3), (230, 175, 130), dtype=np.uint8)  # bright sky/snow blue
    assert measure_bar_fill(snow, (356, 52, 88, 11), bar_kind="breath", allow_zero=False) is None

    # 3. Bottom-left chat yellow icons & top-right objective tracker icons are masked from world candidates
    ui_frame = np.full((450, 800, 3), (30, 35, 30), dtype=np.uint8)
    ui_frame[315:335, 100:108] = (20, 240, 250)  # chat-area yellow arrow
    ui_frame[100:115, 670:682] = (20, 240, 250)  # right quest-tracker icon
    cands = detect_world_candidates(ui_frame)
    assert not any(k in ("quest", "object") for k, _, _ in cands)
