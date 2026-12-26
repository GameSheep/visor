import json
from types import SimpleNamespace

from visor.games.wow_classic.agent import WoWFieldAgent
from visor.games.wow_classic.combat import default_class_spellbook
from visor.games.wow_classic.journal import FightJournal, compare_file
from visor.games.wow_classic.navigation import LandmarkNavigator
from visor.games.wow_classic.operations import FieldOperations
from visor.games.wow_classic.state import NearbyUnit, WorldSnapshot
from visor.games.wow_classic.tracker import apply_notes, query_for, tracker_entries
from visor.games.wow_classic.upkeep import TownTripPlan


def world():
    snap = WorldSnapshot(now=10)
    snap.ui.screen_mode = "world"
    snap.ui.hud_visible = True
    snap.self_state.in_combat = False
    return snap


def test_tracker_keeps_mixed_types_and_incomplete_rows():
    rows = {
        "title:1": "A",
        "objective:1:1": "Kill Wolf 2/2",
        "objective:1:2": "Escort Ben",
        "title:2": "B",
        "objective:2:1": "Gather crate 0/1",
        "timer:2": "00:00",
    }
    first, second = tracker_entries(rows)
    assert [o.kind for o in first.objectives] == ["kill", "escort_defend"]
    assert second.status == "failed"
    assert query_for(first) == "A\nEscort Ben"
    del rows["objective:1:2"]
    first = tracker_entries(rows, regions=["objective:1:2"])[0]
    assert first.all_objectives_done() is None
    assert not query_for(first)
    assert tracker_entries(rows, {"completed:A"}, ["objective:1:2"])[
        0
    ].all_objectives_done()


def test_capture_through_agent_stops_then_uses_on_verified_subject():
    agent = WoWFieldAgent()
    snap = world()
    quest = tracker_entries({"title:1": "Capture", "objective:1:1": "Use net 0/1"})[0]
    apply_notes(quest, {"target_state": "weakened"})
    snap.quest_bag.quests = [quest]
    snap.target.name = "Wolf"
    snap.target.alive = True
    snap.target.hp_pct = 18
    snap.self_state.in_combat = True
    hits = {"auto_attack_on": (2, 2), "use:Capture": (9, 9)}
    stop = agent.step(snap, hits=hits, researched_sources={"Wolf"})
    assert stop.reason == "field/itemstop:Capture"
    agent.action_sent(stop, snap.now)
    assert agent.step(snap, hits=hits, researched_sources={"Wolf"}).command is None
    del hits["auto_attack_on"]
    use = agent.step(snap, hits=hits, researched_sources={"Wolf"})
    assert use.reason == "field/use:Capture" and use.command.x == 9


def test_buy_waits_for_observed_stock_and_never_spends_reserve():
    ops = FieldOperations(
        LandmarkNavigator(),
        {
            "services": [
                {
                    "action": "buy:food",
                    "stock": 5,
                    "done": "food_stocked",
                    "place": "inn",
                    "npc": "merchant",
                }
            ]
        },
    )
    snap = world()
    snap.ui.screen_mode = "vendor"
    snap.quest_bag.items["food"] = 0
    hits = {"buy:food": (4, 4)}
    plan = TownTripPlan(True, spendable_copper=4)
    snap.client_meta["price:buy:food"] = 5
    assert ops.service(snap, hits, plan)[1] is None
    plan.spendable_copper = 10
    reason, cmd = ops.service(snap, hits, plan)
    assert cmd.button == "right"
    ops.sent(reason, 10)
    assert ops.service(snap, hits, plan)[1] is None
    snap.quest_bag.items["food"] = 2
    assert ops.service(snap, hits, plan)[1].button == "right"


def test_transit_exits_at_intermediate_dock():
    ops = FieldOperations(
        LandmarkNavigator(),
        {
            "nodes": [
                {"node_id": n, "name": n, "continent": "a", "zone": "b", "kind": "dock"}
                for n in ("A", "B", "C")
            ],
            "edges": [
                {"src": "A", "dst": "B", "kind": "boat", "cost": 1},
                {"src": "B", "dst": "C", "cost": 1},
            ],
        },
    )
    snap = world()
    ops.observe({"at:A": (1, 1)})
    assert ops.travel("C", snap, {"board:B": (2, 2)})[1] is None
    reason, cmd = ops.travel("C", snap, {"docked:B": (1, 1), "board:B": (2, 2)})
    assert cmd.x == 2
    ops.sent(reason, 10)
    assert (
        ops.travel("C", snap, {"dock_exit:C": (2, 2), "arrival:C": (2, 2)})[1] is None
    )
    assert ops.travel("C", snap, {"dock_exit:B": (3, 3), "arrival:B": (3, 3)})[1].x == 3
    ops.observe({"at:B": (1, 1)})
    assert ops.travel("C", snap, {"toward:C": (4, 4)})[1].x == 4


def test_relogin_verifies_log_then_bags_without_toggling():
    agent = WoWFieldAgent()
    snap = world()
    snap.ui.screen_mode = "loading"
    agent.step(snap)
    snap.ui.screen_mode = "world"
    decision = agent.step(snap)
    assert decision.command.key == "L"
    agent.action_sent(decision, 10)
    assert agent.step(snap).command is None
    snap.quest_bag.quest_log_opened = True
    snap.client_meta["complete_log"] = True
    assert agent.step(snap).command.key == "B"
    snap.quest_bag.bag_opened = True
    assert agent.step(snap).reason != "relogin_verify_bags"




def test_journal_excludes_incomplete_cycles_and_requires_comparable_fights(tmp_path):
    path = tmp_path / "fights.jsonl"
    snap = world()
    snap.target.name = "Wolf"
    snap.target.level = 4
    snap.self_state.level = 5
    snap.self_state.class_name = "warrior"
    snap.capabilities.consumables["food"] = 2
    with path.open("w", encoding="utf-8") as stream:
        for strategy in [
            "default",
            "default",
            "reserve_hamstring",
            "reserve_hamstring",
            "default",
        ]:
            journal = FightJournal(stream, strategy)
            snap.self_state.in_combat = True
            snap.target.alive = True
            if snap.now < 50:
                snap.client_meta["engaged_count"] = 1
            else:
                snap.client_meta.clear()
            journal.observe(snap, SimpleNamespace(phase="combat", reason="cast_skill"))
            snap.now += 10
            snap.target.alive = False
            snap.self_state.in_combat = False
            journal.observe(snap, SimpleNamespace(phase="quest", reason="done"))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["extra_adds"] is None
    report = next(iter(compare_file(path).values()))
    assert report["incomplete_fights"] == 1
    assert report["strategies"]["default"]["kills"] == 2
    assert report["winner"]


def test_combat_resets_cc_learns_immune_school_and_tracks_three_stage_feedback():
    agent = WoWFieldAgent()
    snap = world()
    snap.self_state.class_name = "mage"
    snap.self_state.hp_pct = 90.0
    snap.self_state.resource_type = "mana"
    snap.self_state.resource_pct = 90.0
    snap.self_state.in_combat = True
    snap.target.name = "冰霜元素"
    snap.target.alive = True
    snap.target.hp_pct = 100.0
    snap.capabilities.spells = default_class_spellbook("mage")
    snap.surroundings.active_attackers = 2

    cc = agent.step(snap)
    assert cc.reason == "cc_add" and agent.combat.cc_active_count == 1
    # Leaving combat resets CC lock so AoE/CC is not permanently stuck off
    snap.self_state.in_combat = False
    snap.surroundings.active_attackers = 0
    agent.step(snap)
    assert agent.combat.cc_active_count == 0

    # Back in combat: Frostbolt -> immune -> learns frost immunity and switches to Fireball
    snap.now = 20.0
    snap.self_state.in_combat = True
    snap.surroundings.active_attackers = 1
    frost = agent.step(snap)
    assert frost.evidence["spell"] == "寒冰箭"
    agent.action_sent(frost, snap.now)

    # Slot enters cooldown -> bar_lit updates GCD
    snap.now = 20.4
    snap.client_meta["slots"] = [{"slot": 3, "ready": False, "cd": True, "oor": False, "oom": False}]
    snap.ui.error_code = "immune"
    fire = agent.step(snap)
    assert "frost" in snap.target.immune_schools
    assert fire.evidence["spell"] == "火球术"
    agent.action_sent(fire, snap.now)

    # Target HP drops -> hit_confirmed resets no-HP-drop streak and records matched outcome
    snap.now = 22.0
    snap.ui.error_code = ""
    snap.client_meta["slots"] = []
    snap.target.hp_pct = 72.0
    agent.step(snap)
    assert agent.combat.consecutive_no_hp_hits == 0
    assert agent.outcome_tracker.total_matched >= 1


def test_melee_pull_clicks_auto_attack_off_when_in_range():
    agent = WoWFieldAgent()
    snap = world()
    snap.self_state.class_name = "warrior"
    snap.self_state.hp_pct = 100.0
    snap.quest_bag.quests = tracker_entries({"title:1": "清狼", "objective:1:1": "消灭 幼狼 0/2"})
    snap.quest_bag.quest_log_opened = True
    snap.client_meta["screen_spellbook"] = True
    snap.capabilities.spells = {}
    snap.target.name = "幼狼"
    snap.target.reaction = "hostile"
    snap.target.alive = True
    snap.target.tapped_by_other = False
    snap.target.screen_xy = (380, 220)
    snap.target.distance_band = "melee"

    dec = agent.step(snap, hits={"auto_attack_off": (120, 410)})
    assert dec.phase == "pull" and dec.command is not None and (dec.command.x, dec.command.y) == (120, 410)


def test_collect_drop_persists_empty_kills_across_fresh_ocr_frames():
    agent = WoWFieldAgent()
    for idx in range(6):
        snap = world()
        snap.now = 10.0 + idx * 5
        snap.quest_bag.quests = tracker_entries(
            {"title:1": "狼肉", "objective:1:1": "硬狼肉 0/8"}
        )
        snap.quest_bag.quest_log_opened = True
        snap.target.name = "幼狼"
        snap.target.alive = True
        agent.step(snap)
        snap.self_state.in_combat = True
        agent.step(snap, researched_sources={"幼狼"})
        snap.target.alive = False
        snap.self_state.in_combat = False
        snap.target.screen_xy = (190, 210)
        opened = agent.step(snap, hits={"loot_cursor": (190, 210)})
        assert opened.reason == "corpse_queue" and opened.command
        agent.action_sent(opened, snap.now)
        snap.ui.screen_mode = "loot"
        looted = agent.step(snap, hits={"loot": (90, 60)})
        assert looted.command and looted.reason == "loot_window"
        agent.action_sent(looted, snap.now)
        snap.ui.screen_mode = "world"
        snap.now += 1
        agent.step(snap)

    check_snap = world()
    check_snap.now = 60.0
    check_snap.quest_bag.quests = tracker_entries(
        {"title:1": "狼肉", "objective:1:1": "硬狼肉 0/8"}
    )
    check_snap.quest_bag.quest_log_opened = True
    dec = agent.step(check_snap)
    assert dec.reason == "check_bag_or_source"


def test_navigation_cave_exit_wall_switch_entrance_and_road_retreat():
    cfg = {
        "nodes": [
            {"node_id": "road", "name": "路口", "continent": "ek", "zone": "z", "kind": "fork"},
            {
                "node_id": "cave",
                "name": "矿洞口",
                "continent": "ek",
                "zone": "z",
                "kind": "cave_mouth",
                "alternate_entries": ("side",),
            },
            {"node_id": "side", "name": "侧坡入口", "continent": "ek", "zone": "z", "kind": "pass"},
        ],
        "edges": [
            {"src": "road", "dst": "cave", "cost": 5},
            {"src": "road", "dst": "side", "cost": 8},
        ],
    }
    agent = WoWFieldAgent(field_config=cfg)
    snap = world()
    # Observe entering cave_mouth pushes exit anchor, returning to it pops it
    agent.ops.observe({"at:cave": (1, 1)})
    assert agent.navigator.current_exit_anchor().node_id == "cave"
    agent.ops.observe({"at:road": (1, 1)})
    agent.ops.observe({"at:cave": (1, 1)})
    assert agent.navigator.current_exit_anchor() is None

    # Travel road -> cave, stall until wall retries exhaust -> blocks edge and routes to alternate entrance
    agent.ops.observe({"at:road": (1, 1)})
    agent.ops.travel("cave", snap, {"toward:cave": (300, 200)})
    agent.movement.moving_forward = True
    agent.movement.max_wall_retries = 1
    snap.ui.frame_motion = 0.0
    for step_t in (10.0, 11.0, 12.0, 13.0, 14.0):
        snap.now = step_t
        dec = agent.step(snap, hits={"toward:side": (500, 200)})
        if dec.reason == "switch_entrance":
            break
    assert dec.reason == "switch_entrance"
    assert ("road", "cave") in agent.navigator.blocked_edges
    assert dec.command is not None and (dec.command.x, dec.command.y) == (500, 200)

    # Road encounter while moving forward with low HP & clear retreat -> retreat instead of fighting
    road_snap = world()
    road_snap.now = 20.0
    road_snap.self_state.in_combat = True
    road_snap.self_state.hp_pct = 38.0
    road_snap.surroundings.retreat_path_clear = True
    road_snap.surroundings.nearby_units = [NearbyUnit("e1", "enemy", (350, 200)), NearbyUnit("e2", "enemy", (420, 200))]
    agent.movement.moving_forward = True
    agent.ops.travel_goal = "side"
    rdec = agent.step(road_snap)
    assert rdec.reason == "retreat" and rdec.evidence.get("road_encounter") == "retreat_to_landmark"


def test_death_post_res_audit_repeated_death_deferral_skinning_and_stuck_error():
    agent = WoWFieldAgent()
    q = tracker_entries({"title:1": "山猫", "objective:1:1": "消灭 山猫 0/3"})[0]
    q2 = tracker_entries({"title:2": "草药", "objective:2:1": "采集 草药 0/2"})[0]

    # Die twice at the same spot -> currently scheduled quest (草药 0/2 < 山猫 0/3) is deferred
    for t in (10.0, 30.0):
        alive_snap = world()
        alive_snap.now = t
        alive_snap.ui.zone_name = "林地"
        alive_snap.ui.map_pct = (40.0, 50.0)
        alive_snap.self_state.posture = "standing"
        alive_snap.quest_bag.quests = [q, q2]
        agent.step(alive_snap)

        dead_snap = world()
        dead_snap.now = t + 2.0
        dead_snap.ui.zone_name = "林地"
        dead_snap.ui.map_pct = (40.5, 50.2)
        dead_snap.self_state.posture = "dead"
        dead_snap.ui.screen_mode = "release_spirit"
        dead_snap.quest_bag.quests = [q, q2]
        agent.step(dead_snap, hits={"release_spirit": (400, 200)})
    assert agent.quests.retry_after.get("草药", 0) > 32.0

    # After resurrecting back to standing in world -> emits post_res_audit once
    res_snap = world()
    res_snap.now = 45.0
    res_snap.self_state.posture = "standing"
    audit = agent.step(res_snap)
    assert audit.reason == "post_res_audit" and agent.death.awaiting_post_res_audit is False

    # Dead target with skin_cursor near anchor -> right-clicks to skin
    skin_snap = world()
    skin_snap.now = 50.0
    skin_snap.target.name = "幼狼"
    skin_snap.target.alive = False
    skin_snap.target.screen_xy = (220, 260)
    skin_dec = agent.step(skin_snap, hits={"skin_cursor": (224, 258)})
    assert skin_dec.reason == "skin_corpse" and skin_dec.command.button == "right"

    # Out-of-combat LOS error triggers StuckActionDiagnoser strafe
    los_snap = world()
    los_snap.now = 55.0
    los_snap.ui.error_code = "no_los"
    los_dec = agent.step(los_snap)
    assert los_dec.phase == "stuck" and los_dec.reason == "no_los" and los_dec.command.key in ("Q", "E")


def test_service_sell_repair_train_clear_on_observed_change():
    ops = FieldOperations(
        LandmarkNavigator(),
        {
            "services": [
                {"action": "sell:gray_pelt", "done": "sold_all", "place": "inn", "npc": "vendor"},
                {"action": "repair_all", "done": "repaired_icon", "place": "inn", "npc": "vendor"},
                {"action": "train:heroic", "done": "trained_icon", "place": "hall", "npc": "trainer"},
            ]
        },
    )
    snap = world()
    snap.ui.screen_mode = "vendor"
    snap.quest_bag.bag_free_slots = 1
    snap.client_meta["price:repair_all"] = 10
    snap.client_meta["price:train:heroic"] = 10
    plan = TownTripPlan(True, spendable_copper=50)

    # Sell waits until bag_free_slots increases
    r1, c1 = ops.service(
        snap,
        {"sell:gray_pelt": (10, 10), "junk:gray_pelt": (10, 10), "needs_repair": (1, 1), "training_due": (2, 2)},
        plan,
    )
    assert c1.button == "right"
    ops.sent(r1, 10)
    assert ops.service(snap, {"sell:gray_pelt": (10, 10), "junk:gray_pelt": (10, 10)}, plan)[1] is None
    snap.quest_bag.bag_free_slots = 2
    # Mark sell done via sold_all -> proceeds to repair_all
    r2, c2 = ops.service(
        snap,
        {"sold_all": (1, 1), "repair_all": (20, 20), "needs_repair": (1, 1), "training_due": (2, 2)},
        plan,
    )
    assert r2 == "service:repair_all" and c2.button == "left"
    ops.sent(r2, 12)
    # Once needs_repair disappears, repair finishes even without repaired_icon
    snap.ui.screen_mode = "trainer"
    r3, c3 = ops.service(
        snap,
        {"sold_all": (1, 1), "train:heroic": (30, 30), "training_due": (2, 2)},
        plan,
    )
    assert r3 == "service:train:heroic" and c3.button == "left"
    ops.sent(r3, 14)
    # Once training_due disappears and plan no longer requires return, town trip finishes
    plan.should_return = False
    snap.ui.screen_mode = "world"
    assert ops.service(snap, {"sold_all": (1, 1)}, plan) is None
    assert ops.town is False
