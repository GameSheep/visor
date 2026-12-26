"""Regression tests covering bugs and 100-item Classic field capabilities."""

from __future__ import annotations

from visor.games.wow_classic.agent import AgentDecision, WoWFieldAgent
from visor.games.wow_classic.assignments import FieldAssignments
from visor.games.wow_classic.combat import CombatTactician, default_class_spellbook
from visor.games.wow_classic.field_session import FieldSession, render_status
from visor.games.wow_classic.navigation import LandmarkNode
from visor.games.wow_classic.professions import pick_craftable_recipe
from visor.games.wow_classic.state import (
    QuestEntry,
    QuestObjective,
    SpellSpec,
    WorldSnapshot,
)
from visor.games.wow_classic.tracker import apply_readings
from visor.games.wow_classic.upkeep import RecoveryManager
from visor.protocol import Command


def _world(now: float = 10.0) -> WorldSnapshot:
    snap = WorldSnapshot(now=now)
    snap.ui.screen_mode = "world"
    snap.ui.hud_visible = True
    snap.self_state.in_combat = False
    snap.self_state.posture = "standing"
    snap.self_state.hp_pct = 100.0
    snap.self_state.resource_pct = 100.0
    return snap


def test_emergency_survival_skills_screen_spellbook_and_direct_mode():
    # Screen spellbook mode: only fires when action-bar slot confirms ready=True.
    tac = CombatTactician()
    snap = _world(now=10.0)
    snap.self_state.class_name = "mage"
    snap.self_state.in_combat = True
    snap.self_state.hp_pct = 18.0
    snap.ui.error_code = "not_facing"
    snap.client_meta["screen_spellbook"] = True
    ice = default_class_spellbook("mage")["ice_block"]
    ice.ready = None
    snap.capabilities.spells = {"ice_block": ice}
    dec_unverified = tac.decide_combat(snap)
    assert dec_unverified.tactic != "defensive"

    ice.ready = True
    dec_ready = tac.decide_combat(snap)
    assert dec_ready.tactic == "defensive"
    assert dec_ready.spell_used == "寒冰屏障"
    assert dec_ready.command is not None and dec_ready.command.key == "-"

    # Direct mode (no screen_spellbook): rogue Vanish and hunter Feign Death trigger at <=22% HP.
    for cls, expected_name in (("rogue", "消失"), ("hunter", "假死"), ("paladin", "圣盾术/保护祝福")):
        s = _world(now=20.0)
        s.self_state.class_name = cls
        s.self_state.in_combat = True
        s.self_state.hp_pct = 15.0
        s.ui.error_code = "not_facing"
        d = CombatTactician().decide_combat(s)
        assert d.tactic == "defensive"
        assert d.spell_used == expected_name
        assert d.command is not None


def test_combat_tactician_persists_cooldown_across_fresh_spellbook_instances():
    tac = CombatTactician()
    snap = _world(now=10.0)
    snap.self_state.class_name = "warrior"
    snap.self_state.in_combat = True
    snap.capabilities.has_shield = True

    sp1 = default_class_spellbook("warrior")["shield_bash"]
    assert tac._spell_usable(snap, sp1, 10.0) is True
    tac.record_spell_moment(sp1, "bar_lit", 10.0)

    # Next tick constructs a brand-new SpellSpec (as screen_runner._apply_screen_spellbook does)
    sp2 = default_class_spellbook("warrior")["shield_bash"]
    assert tac._spell_usable(snap, sp2, 15.0) is False
    assert tac._spell_usable(snap, sp2, 23.0) is True


def test_self_buff_uses_cue_config_or_bound_spell_not_blind_key_8():
    # Default mode without any buff cue/config/spell -> waits instead of pressing key "8"
    agent = WoWFieldAgent()
    snap = _world(now=10.0)
    snap.self_state.class_name = "warrior"
    dec = agent.step(snap, hits={"buff_needed": (10, 10)})
    assert dec.phase == "rest"
    assert dec.command is None

    # Calibrated self_buff click target takes priority
    dec_click = agent.step(snap, hits={"buff_needed": (10, 10), "self_buff": (300, 400)})
    assert dec_click.command == Command(op="mouse_click", x=300, y=400)

    # Configured self_buff_key
    agent_cfg = WoWFieldAgent(field_config={"self_buff_key": "F2"})
    dec_cfg = agent_cfg.step(snap, hits={"buff_needed": (10, 10)})
    assert dec_cfg.command == Command(op="key_tap", key="F2")

    # Bound buff spell (ignoring Warlock life_tap)
    snap_wl = _world(now=12.0)
    snap_wl.self_state.class_name = "warlock"
    snap_wl.capabilities.spells = {
        "life_tap": default_class_spellbook("warlock")["life_tap"],
        "demon_skin": SpellSpec("恶魔皮肤", role="buff", key="=", target_type="self"),
    }
    dec_sp = WoWFieldAgent().step(snap_wl, hits={"buff_needed": (10, 10)})
    assert dec_sp.command == Command(op="key_tap", key="=")

    # Compact macro strategy still uses slot "8"
    dec_macro = WoWFieldAgent().step(
        snap, hits={"buff_needed": (10, 10)}, opener_strategy="macro_compact"
    )
    assert dec_macro.command == Command(op="key_tap", key="8")


def test_unlearned_profession_trains_apprentice_and_registers_learned():
    agent = WoWFieldAgent(field_config={"train_professions": ["cooking"]})
    assert "cooking" not in agent.professions.learned

    snap = _world(now=10.0)
    snap.self_state.level = 5
    snap.quest_bag.gold_copper = 5000
    snap.quest_bag.quest_log_opened = True
    snap.quest_bag.bag_opened = True

    # Step 1: in world, click trainer NPC
    dec_visit = agent.step(snap, hits={"trainer:cooking": (200, 180)})
    assert dec_visit.command == Command(op="mouse_click", button="right", x=200, y=180)

    # Step 2: trainer panel open, fee within spendable budget -> click train button
    snap_train = _world(now=12.0)
    snap_train.ui.screen_mode = "trainer"
    snap_train.self_state.level = 5
    snap_train.quest_bag.gold_copper = 5000
    snap_train.client_meta["price:train:cooking:apprentice"] = 100
    dec_train = agent.step(snap_train, hits={"train:cooking:apprentice": (120, 260)})
    assert dec_train.command == Command(op="mouse_click", x=120, y=260)

    # Step 3: learned receipt observed -> registers profession into learned dict
    agent.step(snap_train, hits={"learned:train:cooking:apprentice": (120, 260)})
    assert "cooking" in agent.professions.learned
    assert agent.professions.learned["cooking"].cap == 75
    assert agent.professions.learned["cooking"].skill == 1


def test_unknown_none_item_counts_never_crash_crafting():
    assert pick_craftable_recipe("first_aid", 10, {"linen_cloth": None}) is None
    assert pick_craftable_recipe("first_aid", 10, {"linen_cloth": 2}) is not None

    plan = FieldAssignments(
        [
            {
                "kind": "craft",
                "id": "bandage",
                "item": "Linen Bandage",
                "quantity": 2,
                "ingredients": {"linen_cloth": 1},
            }
        ]
    )
    snap = _world(now=10.0)
    snap.quest_bag.items["linen_cloth"] = None
    hits = {"panel:craft": (1, 1), "selected:Linen Bandage": (2, 2), "create_batch": (3, 3)}
    act = plan.step(snap, hits, {"quantity": "2"}, None)
    assert act is not None and act.command is None


def test_auction_sell_parses_formatted_market_prices_and_undercuts():
    plan = FieldAssignments(
        [
            {
                "kind": "auction_sell",
                "id": "sell_ore",
                "item": "Copper Ore",
                "min_total": 100,
                "max_total": 500,
            }
        ]
    )
    snap = _world(now=10.0)
    hits = {
        "panel:auctions": (10, 10),
        "selected:Copper Ore": (20, 20),
        "create_auction": (30, 30),
    }
    rows = {
        "market_price:0": "2s 50c",
        "market_price:1": "2s 40c",
        "market_price:2": "2s 60c",
        "total": "2s 49c",
    }
    act = plan.step(snap, hits, rows, None)
    assert act is not None
    assert act.receipt == "done:sell_ore"
    assert act.command is not None


def test_recovery_bandage_fallback_respects_dot_and_debuff():
    rec = RecoveryManager(bandage_key="0")
    snap = _world(now=100.0)
    snap.self_state.hp_pct = 45.0
    snap.capabilities.consumables["food"] = 0
    snap.capabilities.consumables["bandage"] = 4

    # DoT active -> refuse bandage
    snap.self_state.dot_active = True
    _, cmd_dot = rec.step(snap)
    assert cmd_dot is None

    # Recently bandaged debuff -> refuse bandage
    snap.self_state.dot_active = False
    snap.self_state.debuffs.add("recently_bandaged")
    _, cmd_debuff = rec.step(snap)
    assert cmd_debuff is None

    # Clean state -> uses bandage key
    snap.self_state.debuffs.clear()
    _, cmd_ok = rec.step(snap)
    assert cmd_ok == Command(op="key_tap", key="0")


def test_mount_dismount_and_new_flight_master_discovery():
    agent = WoWFieldAgent(
        field_config={
            "navigation_goal": "inn",
            "nodes": [
                {
                    "node_id": "inn",
                    "name": "Inn",
                    "continent": "Eastern Kingdoms",
                    "zone": "Elwynn",
                    "kind": "town",
                }
            ],
        }
    )
    snap = _world(now=10.0)
    dec_dismount = agent.step(
        snap,
        hits={"mounted": (10, 10), "must_dismount": (20, 20), "mount_toggle": (50, 410)},
    )
    assert dec_dismount.command == Command(op="mouse_click", x=50, y=410)

    dec_fp = agent.step(
        snap,
        hits={"new_flight_master": (10, 10), "flight_master": (320, 210)},
    )
    assert dec_fp.command == Command(op="mouse_click", button="right", x=320, y=210)


def test_escort_under_attack_targets_attacker_then_attacks():
    agent = WoWFieldAgent()
    snap = _world(now=10.0)
    q = QuestEntry(
        title="护送商队",
        objectives=[QuestObjective(kind="escort_defend", text="护送商队到哨岗", completed=False)],
    )
    snap.quest_bag.quests = [q]
    snap.quest_bag.quest_log_opened = True

    hits = {
        "escort_under_attack": (10, 10),
        "escort_attacker:护送商队": (410, 220),
        "attack_ready": (120, 420),
    }
    dec1 = agent.step(snap, hits=hits)
    assert dec1.command == Command(op="mouse_click", x=410, y=220)

    snap.target.reaction = "hostile"
    snap.target.screen_xy = (412, 222)
    dec2 = agent.step(snap, hits=hits)
    assert dec2.command == Command(op="mouse_click", x=120, y=420)


def test_quest_rewards_prerequisites_and_level_routes():
    agent = WoWFieldAgent(
        field_config={
            "quest_prerequisites": {"Chain Part 2": ["Chain Part 1"]},
            "quest_rewards": {
                "Wolf Hunt": [
                    {"item": "Cloth Hat", "allowed_classes": ["mage"], "upgrade_score": 10, "vendor_copper": 50},
                    {"item": "Iron Axe", "allowed_classes": ["warrior"], "upgrade_score": 25, "vendor_copper": 30},
                ]
            },
            "level_routes": [
                {"min_level": 10, "max_level": 20, "faction": "alliance", "hub": "westfall"}
            ],
            "faction": "alliance",
        }
    )
    agent.navigator.add_node(
        LandmarkNode("westfall", "Sentinel Hill", "Eastern Kingdoms", "Westfall", "town")
    )

    # Prerequisite blocks accept until offer_title & completed prerequisite appear
    snap = _world(now=10.0)
    snap.ui.screen_mode = "quest_dialog"
    dec_no_title = agent.step(snap, hits={"accept": (100, 350)})
    assert dec_no_title.command is None and dec_no_title.reason == "read_offer_title"

    snap.client_meta["offer_title"] = "Chain Part 2"
    dec_missing_pre = agent.step(snap, hits={"accept": (100, 350)})
    assert dec_missing_pre.command is None and dec_missing_pre.reason == "quest_prerequisite"

    dec_ok = agent.step(snap, hits={"accept": (100, 350), "completed:Chain Part 1": (10, 10)})
    assert dec_ok.command == Command(op="mouse_click", x=100, y=350)

    # Reward selection picks class-appropriate Iron Axe for warrior
    snap_rew = _world(now=12.0)
    snap_rew.quest_bag.quest_log_opened = True
    snap_rew.quest_bag.quests = [QuestEntry(title="Wolf Hunt")]
    assert agent.step(snap_rew).reason == "open_quest_log"
    snap_rew.ui.screen_mode = "quest_dialog"
    snap_rew.self_state.class_name = "warrior"
    snap_rew.quest_bag.bag_free_slots = 4
    snap_rew.client_meta["offer_title"] = "Wolf Hunt"
    dec_rew = agent.step(
        snap_rew,
        hits={"reward:Cloth Hat": (80, 200), "reward:Iron Axe": (160, 200), "finish": (90, 360)},
    )
    assert dec_rew.command == Command(op="mouse_click", x=160, y=200)

    # Level route guides empty-log character to matching hub
    snap_lvl = _world(now=15.0)
    snap_lvl.self_state.level = 12
    snap_lvl.quest_bag.quest_log_opened = True
    snap_lvl.client_meta["recent_empty_log"] = True
    dec_route = agent.step(snap_lvl, hits={"toward:westfall": (500, 200)})
    assert dec_route.phase == "travel"
    assert dec_route.command == Command(op="mouse_click", button="right", x=500, y=200)


def test_loot_filter_and_gear_weights_upgrade():
    agent = WoWFieldAgent(
        field_config={
            "loot_filter": True,
            "gear_weights": {"Wolf Cloak": {"stamina": 2.0, "agility": 1.5}},
        }
    )
    snap_loot = _world(now=10.0)
    snap_loot.ui.screen_mode = "loot"
    snap_loot.quest_bag.quest_items.add("Wolf Paw")
    dec_keep = agent.step(
        snap_loot,
        hits={"loot_item:Broken Fang": (100, 140), "loot_item:Wolf Paw": (100, 180)},
    )
    assert dec_keep.command == Command(op="mouse_click", x=100, y=180)

    dec_close = agent.step(snap_loot, hits={"loot_item:Broken Fang": (100, 140)})
    assert dec_close.command == Command(op="key_tap", key="ESC")

    snap_gear = _world(now=12.0)
    snap_gear.quest_bag.quest_log_opened = True
    apply_readings(
        snap_gear,
        {
            "gear:Wolf Cloak:stamina": "5",
            "gear:Wolf Cloak:agility": "4",
            "worn:stamina": "2",
            "worn:agility": "2",
        },
    )
    dec_equip = agent.step(
        snap_gear,
        hits={"bags_open": (1, 1), "usable:Wolf Cloak": (2, 2), "equip:Wolf Cloak": (650, 340)},
    )
    assert dec_equip.command == Command(op="mouse_click", button="right", x=650, y=340)


def test_session_flanking_backstab_consumable_buffs_route_variation_and_status(tmp_path):
    sess = FieldSession(
        tmp_path,
        {"lateral_ms": 120, "telemetry": True, "gold_goal": 1000},
        now=0.0,
    )
    snap = _world(now=10.0)
    snap.self_state.in_combat = True
    snap.self_state.hp_pct = 80.0

    # Backstab & melee flanking
    act_bs = sess.decide(snap, {"behind_target": (1, 1), "backstab_ready": (200, 420)})
    assert act_bs is not None and act_bs.command == Command(op="mouse_click", x=200, y=420)
    act_flank = sess.decide(snap, {"bad_melee_angle": (1, 1), "flank_left": (1, 1)})
    assert act_flank is not None and act_flank.command == Command(op="key_tap", key="Q", hold_ms=160)

    # Surrounded & enemy player escape
    act_esc = sess.decide(snap, {"surrounded": (1, 1), "escape:rear": (1, 1)})
    assert act_esc is not None and act_esc.command == Command(op="key_tap", key="S", hold_ms=300)

    # Food buff & elixir only at safe_camp out of combat
    snap.self_state.in_combat = False
    assert sess.decide(snap, {"food_buff_needed": (1, 1), "buff_food_ready": (300, 420)}) is None
    act_food = sess.decide(
        snap,
        {"food_buff_needed": (1, 1), "buff_food_ready": (300, 420), "safe_camp": (1, 1)},
    )
    assert act_food is not None and act_food.command == Command(op="mouse_click", x=300, y=420)

    # Non-linear route variation when clear_side is verified
    walk_dec = AgentDecision("前进", Command(op="key_tap", key="W"), "travel", "field/walk:camp")
    lat = sess.route_variation(walk_dec, snap, {"clear_side:right": (1, 1)})
    assert lat is not None and lat.command == Command(op="key_tap", key="E", hold_ms=120)

    # Readings + status rendering
    apply_readings(
        snap,
        {"stat:stamina": "42", "talent:arms": "11", "profession:mining": "75", "durability_pct": "88"},
    )
    assert snap.client_meta["stat:stamina"] == 42
    assert snap.client_meta["talent:arms"] == 11
    assert snap.client_meta["profession:mining"] == 75
    assert snap.client_meta["durability_pct"] == 88

    rendered = render_status(
        {
            "screen": "world",
            "state": "quest",
            "elapsed_s": 120,
            "commands": 15,
            "balance": 600,
            "income": 200,
            "expenses": 50,
            "goal_remaining": 400,
            "deaths_by_zone": {"Westfall": 1},
            "character": {"stat:stamina": 42, "talent:arms": 11},
            "reload_error": "",
        }
    )
    assert "距金币目标还差 400 铜" in rendered
    assert "Westfall" in rendered
    assert "stat:stamina" in rendered
