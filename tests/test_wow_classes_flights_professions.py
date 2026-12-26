"""Verification of all 9 Classic classes' trainers & spell priorities, Classic 1.12 flight/vessel
simplest-route planning, and primary/secondary profession workflows (including real fishing frames).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from visor.games.wow_classic.agent import WoWFieldAgent
from visor.games.wow_classic.classes import (
    CLASSIC_CLASSES,
    find_nearest_class_trainer,
    is_class_valid_for_faction,
    plan_spell_training,
)
from visor.games.wow_classic.flights import ClassicFlightRouter
from visor.games.wow_classic.navigation import LandmarkNavigator
from visor.games.wow_classic.professions import (
    PROFESSION_SPECS,
    ProfessionExecutor,
    ProfessionProgress,
    detect_bobber_splash,
    detect_fishing_bobber,
    next_tier_upgrade_needed,
    pick_craftable_recipe,
    recommend_professions,
)
from visor.games.wow_classic.state import NearbyUnit, WorldSnapshot


def _world(now: float = 10.0) -> WorldSnapshot:
    snap = WorldSnapshot(now=now)
    snap.ui.screen_mode = "world"
    snap.ui.hud_visible = True
    snap.self_state.in_combat = False
    snap.self_state.posture = "standing"
    snap.self_state.hp_pct = 100.0
    return snap


@pytest.mark.parametrize("cls", CLASSIC_CLASSES)
def test_all_nine_classes_have_trainers_spell_priorities_and_professions(cls):
    # Faction constraints: Paladin Alliance-only, Shaman Horde-only in Classic 1.12
    factions = (
        ("alliance",)
        if cls == "paladin"
        else (("horde",) if cls == "shaman" else ("alliance", "horde"))
    )
    for fac in factions:
        assert is_class_valid_for_faction(cls, fac) is True
        trainer = find_nearest_class_trainer(cls, fac)
        assert trainer is not None and trainer.class_name == cls and trainer.faction == fac

    rec = plan_spell_training(cls, level=20, gold_copper=50_000)
    assert len(rec.train_now) >= 3
    assert all(sp.priority != "skip_save_mount" for sp in rec.train_now)

    gold_profs = recommend_professions(cls, goal="leveling_gold")
    craft_profs = recommend_professions(cls, goal="self_crafted")
    assert len(gold_profs["primary"]) == 2 and len(craft_profs["primary"]) == 2
    assert set(gold_profs["secondary"]) == {"first_aid", "cooking", "fishing"}


def test_spell_training_protects_level40_mount_gold_except_free_mount_classes():
    # Level 34 Warrior with 91g (910,000c): keeps 90g reserve -> defers non-essential/skip spells
    w_rec = plan_spell_training("warrior", level=34, gold_copper=910_000, reserve_mount_gold=True)
    deferred_ids = {sp.spell_id for sp in w_rec.defer_for_mount}
    assert "slam" in deferred_ids and "thunder_clap" in deferred_ids
    assert w_rec.reserve_kept_copper == 900_000

    # Level 34 Warlock gets free Level 40 Felsteed -> does not hold 90g mount reserve
    wl_rec = plan_spell_training("warlock", level=34, gold_copper=200_000, reserve_mount_gold=True)
    assert wl_rec.reserve_kept_copper < 10_000
    assert any(q.quest_en == "Summon Voidwalker" for q in wl_rec.pending_class_quests)


def test_classic_flight_router_simplest_routes_faction_safety_and_unlock_hints():
    router = ClassicFlightRouter()

    # 1. Alliance cross-continent: Stormwind -> Theramore (simplest route via Ironforge -> Menethil boat -> Theramore)
    a_plan = router.plan_simplest_route("暴风城", "塞拉摩", faction="alliance", gold_copper=10_000)
    assert a_plan.reachable is True
    assert "menethil" in a_plan.nodes and a_plan.nodes[-1] == "theramore"
    assert any(leg.kind == "boat" for leg in a_plan.legs)
    # Never routes Alliance through Horde cities!
    assert "orgrimmar" not in a_plan.nodes and "undercity" not in a_plan.nodes

    # 2. Horde cross-continent: Orgrimmar -> Undercity (direct 1-hop zeppelin, 0 transfers, 0 copper!)
    h_plan = router.plan_simplest_route("奥格瑞玛", "幽暗城", faction="horde", gold_copper=0)
    assert h_plan.reachable is True
    assert h_plan.total_transfers == 0
    assert h_plan.total_fee_copper == 0
    assert h_plan.legs[0].kind == "zeppelin"

    # 3. Undiscovered flight nodes are flagged for unlocking instead of blind routing
    locked = router.plan_simplest_route(
        "stormwind",
        "booty_bay",
        faction="alliance",
        discovered_nodes={"stormwind"},
        gold_copper=10_000,
    )
    assert locked.reachable is False
    assert "booty_bay" in locked.unlock_along_way

    # 4. Seeding LandmarkNavigator integrates directly with WoWFieldAgent
    nav = LandmarkNavigator()
    router.seed_navigator(nav, faction="horde", discovered_nodes={"orgrimmar", "crossroads"})
    assert nav.plan_route("orgrimmar", "crossroads", gold_copper=500) == ["orgrimmar", "crossroads"]


def test_professions_gathering_cooking_leatherworking_fishing_and_tier_upgrades():
    assert set(PROFESSION_SPECS) >= {
        "cooking",
        "fishing",
        "first_aid",
        "skinning",
        "mining",
        "herbalism",
        "leatherworking",
        "blacksmithing",
        "alchemy",
        "tailoring",
        "enchanting",
        "engineering",
    }

    # Tier upgrade trigger near 75 cap
    tier = next_tier_upgrade_needed(ProfessionProgress("mining", skill=68, cap=75), char_level=14)
    assert tier is not None and tier.tier_name == "journeyman"

    # Recipe selection picks highest-utility craftable recipe
    lw_rec = pick_craftable_recipe("leatherworking", skill=15, bag_items={"light_leather": 3})
    assert lw_rec is not None and lw_rec.recipe_en == "Light Armor Kit"

    # End-to-end through WoWFieldAgent: roadside ore gathering, patrol guard, camp cooking, fishing timeout
    agent = WoWFieldAgent(
        field_config={
            "faction": "alliance",
            "use_classic_flights": True,
            "discovered_flights": ["stormwind", "sentinel_hill"],
            "professions": {
                "mining": {"skill": 20, "cap": 75},
                "cooking": {"skill": 10, "cap": 75},
                "fishing": {"skill": 15, "cap": 75},
            },
        }
    )

    # Class training + simplest flight helper on WoWFieldAgent
    snap = _world(10.0)
    snap.self_state.class_name = "paladin"
    snap.self_state.level = 12
    snap.ui.zone_name = "闪金镇"
    snap.quest_bag.gold_copper = 5000
    trainer, rec = agent.plan_class_training(snap)
    assert trainer is not None and trainer.npc_en == "Brother Wilhelm"
    assert any(sp.spell_id == "hammer_of_justice" for sp in rec.train_now)
    fplan = agent.plan_simplest_flight("stormwind", "sentinel_hill", snap)
    assert fplan.reachable is True and fplan.total_transfers == 0

    # Roadside mining blocked when enemy approaches, succeeds when safe
    snap.surroundings.nearby_units = [NearbyUnit("m1", "enemy", (300, 220), approaching=True)]
    snap.quest_bag.items["mining_pick"] = 1
    assert agent.professions.step_roadside_gather(snap, {"ore_node": (420, 260)}) is None
    snap.surroundings.nearby_units = []
    gdec = agent.step(snap, hits={"ore_node": (420, 260)})
    assert gdec.reason == "gather_mining" and gdec.command.button == "right"

    # Camp cooking lights basic_campfire first, then crafts Charred Wolf Meat
    snap.quest_bag.items["stringy_wolf_meat"] = 3
    fire_dec = agent.step(snap, hits={"basic_campfire": (90, 410)})
    assert fire_dec.reason == "light_campfire"
    cook_dec = agent.step(snap, hits={"cooking_fire": (1, 1), "craft:cooking": (210, 340)})
    assert cook_dec.reason == "craft:Charred Wolf Meat"

    # Fishing loop: cast -> splash -> reel in, plus 22s anti-deadlock timeout
    ex = ProfessionExecutor({"fishing": ProfessionProgress("fishing", skill=10, cap=75)})
    snap.quest_bag.items["fishing_pole"] = 1
    cast_act = ex.step_fishing(snap, {"water_edge": (1, 1), "cast_fishing": (100, 420)})
    assert cast_act is not None and cast_act.reason == "cast_fishing"
    snap.now = 15.0
    reel_act = ex.step_fishing(snap, {"bobber": (350, 240), "bobber_splash": (350, 240)})
    assert reel_act is not None and reel_act.reason == "fishing_reel_in" and reel_act.command.button == "right"

    # Timeout test: never hangs past 22s
    snap.now = 20.0
    ex.step_fishing(snap, {"water_edge": (1, 1), "cast_fishing": (100, 420)})
    snap.now = 45.0
    timeout_act = ex.step_fishing(snap, {"water_edge": (1, 1)})
    assert timeout_act is not None and timeout_act.reason == "fishing_recast_timeout"
    assert ex.fishing_cast_at is None


def test_real_fishing_screenshots_bobber_and_splash_detection():
    wiki_dir = Path("logs/real_videos/games/wow_classic/frames_v4_wiki")
    calm_path = wiki_dir / "FishingLine.jpg"
    splash_path = wiki_dir / "FishingSplash.jpg"
    if not (calm_path.exists() and splash_path.exists()):
        pytest.skip("Real fishing screenshots not present")

    calm = cv2.imread(str(calm_path))
    splash = cv2.imread(str(splash_path))
    bob_calm = detect_fishing_bobber(calm)
    bob_splash = detect_fishing_bobber(splash)
    assert bob_calm is not None and 100 <= bob_calm[0] <= 170 and 190 <= bob_calm[1] <= 245
    assert bob_splash is not None and 500 <= bob_splash[0] <= 610 and 280 <= bob_splash[1] <= 370
    assert detect_bobber_splash(calm, bob_calm)[0] is False
    assert detect_bobber_splash(splash, bob_splash)[0] is True
