"""Comprehensive verification of all 9 sections of docs/魔兽世界经典旧世野外能力手册.md."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from visor.games.control import EvidenceConflictMonitor
from visor.games.wow_classic.acceptance import run_acceptance_suite
from visor.games.wow_classic.agent import WoWFieldAgent
from visor.games.wow_classic.combat import (
    CLASSIC_CLASSES,
    CombatTactician,
    default_class_spellbook,
)
from visor.games.wow_classic.navigation import (
    LandmarkEdge,
    LandmarkNavigator,
    LandmarkNode,
    MovementController,
    TransitPlanner,
)
from visor.games.wow_classic.perception import (
    PatrolRiskTracker,
    classify_error_text,
    detect_target_reaction,
    detect_world_candidates,
    measure_bar_fill,
    parse_target_level_text,
)
from visor.games.wow_classic.quests import (
    QuestManager,
    match_target_to_objective,
    parse_quest_entry,
)
from visor.games.wow_classic.recovery import (
    DeathAndCorpseRunManager,
    MissingTargetDiagnoser,
)
from visor.games.wow_classic.state import (
    CapabilitiesState,
    CastState,
    NearbyUnit,
    QuestBagState,
    SelfState,
    StateTracker,
    SurroundingsState,
    TargetState,
    UIState,
    WorldSnapshot,
    evaluate_wow_belief_health,
)
from visor.games.wow_classic.upkeep import (
    CorpseEntry,
    LootManager,
    RecoveryManager,
    SupplyAndBagManager,
)


def test_section1_state_preserves_unknown_rebuilds_on_triggers_and_detects_conflicts():
    tracker = StateTracker()
    mon = EvidenceConflictMonitor(enter_s=0.15, recover_s=0.30)

    # Unopened bag must remain None (unknown), never 0
    s0 = WorldSnapshot(
        now=1.0,
        self_state=SelfState(hp_pct=100.0, stance_or_form="battle"),
        target=TargetState(name="森林狼", hp_pct=100.0),
        quest_bag=QuestBagState(bag_opened=False, bag_free_slots=None),
        ui=UIState(hud_visible=True, screen_mode="world", zone_name="艾尔文森林"),
    )
    assert s0.quest_bag.bag_free_slots is None
    tracker.update(s0)
    tracker.capture_baseline(s0, "attack", "damage_target")

    # Zone change + target switch + HP velocity
    s1 = WorldSnapshot(
        now=2.0,
        self_state=SelfState(hp_pct=80.0, stance_or_form="defensive"),
        target=TargetState(name="狗头人斥候", hp_pct=70.0),
        ui=UIState(hud_visible=True, screen_mode="world", zone_name="西部荒野"),
    )
    trigs = tracker.update(s1)
    assert "zone_change" in trigs and "bar_or_stance_change" in trigs and "target_change" in trigs
    assert s1.self_state.hp_rate_per_s == pytest.approx(-20.0, abs=0.5)
    assert s1.capabilities.bar_verified is False

    # Multi-channel evidence conflict: commanded forward motion stalled against obstacle
    evaluate_wow_belief_health(s1, mon, moving_commanded=True, stalled_s=1.0)
    h = evaluate_wow_belief_health(
        WorldSnapshot(now=2.25, ui=UIState(hud_visible=True, screen_mode="world", frame_motion=0.1)),
        mon,
        moving_commanded=True,
        stalled_s=1.25,
    )
    assert h.cautious is True and "movement_stalled_against_obstacle" in h.primary_conflict


def test_section4_opencv_bars_reaction_error_text_and_patrol_risk():
    frame = np.zeros((200, 320, 3), dtype=np.uint8)
    # 60% green HP bar at (20, 20, 100, 10)
    frame[20:30, 20:80] = (0, 210, 0)
    assert measure_bar_fill(frame, (20, 20, 100, 10), bar_kind="hp") == pytest.approx(60.0, abs=2.0)
    # 40% blue mana bar
    frame[40:50, 20:60] = (220, 40, 20)
    assert measure_bar_fill(frame, (20, 40, 100, 10), bar_kind="mana") == pytest.approx(40.0, abs=2.0)

    # Hostile red target vs tapped gray target vs ambiguous blank
    frame[70:90, 20:100] = (10, 10, 210)
    assert detect_target_reaction(frame, (20, 70, 80, 20))[:2] == ("hostile", False)
    frame[100:120, 20:100] = (120, 120, 120)
    assert detect_target_reaction(frame, (20, 100, 80, 20))[:2] == ("hostile", True)
    assert detect_target_reaction(frame, (200, 150, 40, 15))[:2] == ("unknown", None)

    assert parse_target_level_text("12+") == (12, "elite")
    assert parse_target_level_text("??") == ("boss_skull", "boss")
    assert classify_error_text("目标不在视野中") == "no_los"
    assert classify_error_text("Out of range.") == "out_of_range"
    assert classify_error_text("闪避") == "evade"
    assert classify_error_text("你面朝错误的方向！") == "not_facing"
    assert classify_error_text("怒气值不足") == "no_resource"
    assert classify_error_text("现在没有可以攻击的目标") == "invalid_target"

    # Sparkle object discovery (compact 10x5 horizontal golden glint, distinct from tall quest '!'/'?')
    frame[90:95, 140:150] = (40, 240, 250)
    cands = detect_world_candidates(frame)
    assert any(k == "object" for k, _, _ in cands)

    pt = PatrolRiskTracker()
    pt.update(0.0, [("enemy", 200, 220)], screen_w=800, screen_h=450)
    units_in = pt.update(0.5, [("enemy", 240, 225)], screen_w=800, screen_h=450)
    assert units_in[0].approaching is True
    assert pt.assess_pull_risk((400, 225), units_in)["risk"] == "high"
    # Moving away -> wait_patrol instead of blind pull (keep within max_match_px)
    units_out = pt.update(1.0, [("enemy", 205, 220)], screen_w=800, screen_h=450)
    units_out = pt.update(1.5, [("enemy", 170, 220)], screen_w=800, screen_h=450)
    assert units_out[0].approaching is False


def test_section2_navigation_landmarks_elevation_swimming_and_transit():
    nav = LandmarkNavigator()
    nav.add_node(LandmarkNode("a", "起点", "卡利姆多", "杜隆塔尔", "town", map_pct=(40.0, 50.0), world_coords=(1, -600.0, -4200.0, 38.0)))
    nav.add_node(LandmarkNode("b", "洞口", "卡利姆多", "杜隆塔尔", "cave_mouth", map_pct=(48.0, 45.0), elevation_layer=-1, alternate_entries=("c",)))
    nav.add_node(LandmarkNode("c", "侧坡入口", "卡利姆多", "杜隆塔尔", "pass", map_pct=(50.0, 48.0)))
    nav.add_edge(LandmarkEdge("a", "b", cost=8.0))
    nav.add_edge(LandmarkEdge("a", "c", cost=12.0))
    assert nav.find_vertical_access("杜隆塔尔", -1)[0].node_id == "b"
    assert nav.find_alternate_entrance("b").node_id == "c"
    nav.enter_enclosed_area("b")
    assert nav.leave_enclosed_area().node_id == "b"

    mv = MovementController(max_wall_retries=2)
    assert mv.handle_swimming_safety(35.0)[1].key == "SPACE"
    assert mv.handle_road_encounter(in_combat=True, enemies_ahead=2, hp_pct=40.0, retreat_clear=True) == "retreat_to_landmark"

    tp = TransitPlanner()
    assert tp.can_fly(origin_node="a", dest_node="b", discovered_nodes={"a"}, fee_copper=50, gold_copper=500)[0] is False
    assert tp.can_fly(origin_node="a", dest_node="b", discovered_nodes={"a", "b"}, fee_copper=50, gold_copper=500)[0] is True
    assert tp.should_mount(has_riding_skill=True, has_mount=True, in_combat=False, travel_distance=80.0) is True
    assert tp.should_use_hearthstone(hearthstone_ready=True, bind_location="奥格瑞玛", desired_town="奥格瑞玛", walk_time_s=300.0) is True


def test_section3_quest_suffix_matching_elite_deferral_and_reward_choice():
    qm = QuestManager()
    q1 = parse_quest_entry("同类连环任务", "消灭 狗头人矿工 0/5", receiver="NPC甲", chain_stage=1)
    q2 = parse_quest_entry("同类连环任务", "消灭 狗头人矿工 0/5", receiver="NPC乙", chain_stage=2)
    assert q1.identity_key() != q2.identity_key()

    # Exact suffix distinction
    ok, _ = match_target_to_objective(TargetState(name="狗头人矿工"), q1.objectives[0])
    bad, reason = match_target_to_objective(TargetState(name="狗头人斥候"), q1.objectives[0])
    assert ok is True and bad is False and "same_family_suffix_mismatch" in reason

    # Elite deferral & reward choice checking class & bag space
    q_el = parse_quest_entry("通缉：霍格", "击杀精英头目 霍格 0/1", zone="艾尔文森林")
    p_el = qm.plan_step(WorldSnapshot(
        now=1.0,
        self_state=SelfState(level=10),
        target=TargetState(name="霍格", level=11, classification="elite", reaction="hostile", alive=True),
        quest_bag=QuestBagState(quests=[q_el], quest_log_opened=True),
    ))
    assert p_el.action == "defer_elite" and q_el.status == "deferred" and qm.abandoned_count == 0
    ridx, _ = qm.select_reward(
        [{"allowed_classes": ["mage"], "upgrade_score": 5.0}, {"allowed_classes": ["warrior"], "upgrade_score": 3.0}],
        class_name="warrior",
        bag_free_slots=3,
    )
    assert ridx == 1


@pytest.mark.parametrize("cls", CLASSIC_CLASSES)
def test_section5_and_6_all_nine_classic_classes_and_tactical_guards(cls):
    tac = CombatTactician()
    snap = WorldSnapshot(
        now=5.0,
        self_state=SelfState(
            hp_pct=85.0,
            resource_type="rage" if cls == "warrior" else ("energy" if cls == "rogue" else "mana"),
            resource_pct=85.0,
            class_name=cls,
            in_combat=True,
            stance_or_form="battle" if cls == "warrior" else ("cat" if cls == "druid" else "default"),
            combo_points=4 if cls == "rogue" else None,
            combo_target="野猪" if cls == "rogue" else None,
        ),
        target=TargetState(name="野猪", alive=True, hp_pct=80.0, distance_band="melee"),
        surroundings=SurroundingsState(active_attackers=1, retreat_path_clear=True),
        capabilities=CapabilitiesState(spells=default_class_spellbook(cls), has_wand=True, has_shield=True),
        ui=UIState(hud_visible=True, screen_mode="world"),
    )
    dec = tac.decide_combat(snap)
    assert dec.command is not None or dec.tactic == "wait_gcd"

    # Evading target always stops chasing immediately
    snap.target.evading = True
    assert tac.decide_combat(snap).tactic == "stop_evade"

    # Active cast bar must not be casually interrupted by movement when HP is safe
    snap.target.evading = False
    snap.self_state.cast_bar = CastState(spell_name="寒冰箭", remaining_s=1.2)
    assert tac.decide_combat(snap).tactic == "wait_cast"


def test_section7_and_8_upkeep_corpse_run_and_missing_target():
    # Multi-corpse loot + skinning + bag-full classification
    lm = LootManager()
    lm.add_corpse(CorpseEntry("c1", (300, 240), name="幼狼", skinnable=True))
    s_loot = WorldSnapshot(now=1.0, self_state=SelfState(in_combat=False), ui=UIState(hud_visible=True, screen_mode="world"))
    _, cmd1 = lm.step(s_loot)
    assert cmd1 is not None and cmd1.button == "right"
    s_win = WorldSnapshot(now=2.0, self_state=SelfState(in_combat=False), ui=UIState(hud_visible=True, screen_mode="loot"))
    lm.step(s_win, loot_button_xy=(150, 150))
    lbl_skin, cmd_skin = lm.step(s_loot)
    assert "剥皮" in lbl_skin and cmd_skin is not None

    # Bandage blocked by active DoT; bag never sells unknown quest items; 2H check protects shield skills
    rm = RecoveryManager()
    assert rm.can_use_bandage(WorldSnapshot(now=5.0, self_state=SelfState(dot_active=True), capabilities=CapabilitiesState(consumables={"bandage": 3})))[0] is False
    sbm = SupplyAndBagManager()
    assert sbm.classify_bag_item("神秘信件", quest_items={"神秘信件"}, known_supplies=set(), quality="white") == "keep_quest"
    ok_2h, why_2h = sbm.evaluate_weapon_equip(
        {"slot": "two_hand", "dps_gain": 4.0},
        WorldSnapshot(now=5.0, self_state=SelfState(class_name="warrior"), capabilities=CapabilitiesState(spells=default_class_spellbook("warrior"))),
    )
    assert ok_2h is False and why_2h == "breaks_shield_dependent_skills"
    lvl_res = sbm.handle_level_up(9, 10, WorldSnapshot(now=5.0))
    assert lvl_res["leveled_up"] is True and "allocate_talent_point" in lvl_res["actions"]

    # Death, spirit healer warning, and missing target fallback
    dm = DeathAndCorpseRunManager(max_deaths_same_spot=2)
    assert dm.record_death("艾尔文森林", (45.0, 55.0)) == 1
    assert dm.record_death("艾尔文森林", (45.5, 55.2)) == 2
    assert dm.should_switch_approach_or_defer("艾尔文森林", (45.2, 55.0)) is True
    _, cmd_sh = dm.step(WorldSnapshot(now=10.0, ui=UIState(screen_mode="spirit_healer")))
    assert dm.spirit_healer_warning_read is True and cmd_sh.key == "ESC"

    mtd = MissingTargetDiagnoser(search_timeout_s=10.0)
    q = parse_quest_entry("找矿洞头目", "消灭 矿洞头目 0/1", zone="艾尔文森林")
    mtd.diagnose(WorldSnapshot(now=1.0, ui=UIState(zone_name="艾尔文森林")), q, expected_layer=-1, current_layer=0)
    res_mt = mtd.diagnose(WorldSnapshot(now=12.0, ui=UIState(zone_name="艾尔文森林")), q, expected_layer=-1, current_layer=0)
    assert res_mt["switch_to_other_zone_objective"] is True and "elevation_or_floor_mismatch" in res_mt["hypotheses"]


def test_section9_full_seven_scenario_acceptance_suite(tmp_path):
    report_path = tmp_path / "wow_acceptance.json"
    report = run_acceptance_suite(save_report_path=report_path)
    assert report_path.exists()
    assert report["all_passed"] is True
    assert report["passed_count"] == 7 and report["total_count"] == 7
    assert report["scoreboard"]["first_pass_rate"] == 1.0


def test_real_scene_edge_cases_world_map_gather_cast_action_bar_and_tab_scan():
    from visor.games.wow_classic.perception import (
        detect_resource_bar,
        inspect_action_bar_slots,
    )

    agent = WoWFieldAgent()
    # 1. Full-screen world map open -> closes map via 'M' instead of clicking fake targets
    d_map = agent.step(WorldSnapshot(now=1.0, ui=UIState(hud_visible=False, screen_mode="world_map")), hits={"world_map": (42, 21)})
    assert d_map.reason == "close_world_map" and d_map.command is not None and d_map.command.key == "M"

    # 2. Out-of-combat gathering cast bar ('Opening') -> waits still without interrupting cast!
    d_cast = agent.step(WorldSnapshot(
        now=2.0,
        self_state=SelfState(in_combat=False, posture="standing", cast_bar=CastState(spell_name="Opening", remaining_s=1.1)),
        ui=UIState(hud_visible=True, screen_mode="world"),
    ))
    assert d_cast.reason == "wait_cast_complete" and d_cast.command is None

    # 3. Quest dialog with reward choice -> selects reward first, then clicks finish
    q_done = parse_quest_entry("收集狼肉", "硬狼肉 2/2", receiver="哨兵")
    q_done.objectives[0].completed = True
    s_dlg = WorldSnapshot(
        now=3.0,
        self_state=SelfState(in_combat=False, posture="standing"),
        quest_bag=QuestBagState(quests=[q_done], quest_log_opened=True),
        ui=UIState(hud_visible=True, screen_mode="quest_dialog"),
    )
    s_dlg.ui.screen_mode = "world"
    agent.step(s_dlg)
    s_dlg.ui.screen_mode = "quest_dialog"
    s_dlg.client_meta["offer_title"] = q_done.title
    d_rw = agent.step(s_dlg, hits={"reward_choice": (80, 260), "finish": (60, 380)})
    assert agent.step(s_dlg, hits={"reward_choice": (80, 260), "finish": (60, 380)}).reason == "reward_choice"
    agent.action_sent(d_rw, s_dlg.now)
    d_fin = agent.step(s_dlg, hits={"reward_choice": (80, 260), "finish": (60, 380)})
    assert d_rw.reason == "reward_choice" and d_fin.reason == "finish"

    # 4. Nameplates OFF with no visible enemy on kill quest -> TAB scan then camera scan
    q_kill = parse_quest_entry("清理夜蝠", "消灭 吸血夜蝠 0/3")
    s_empty = WorldSnapshot(
        now=4.0,
        self_state=SelfState(in_combat=False, posture="standing", hp_pct=100.0),
        quest_bag=QuestBagState(quests=[q_kill], quest_log_opened=True),
        ui=UIState(hud_visible=True, screen_mode="world"),
    )
    d_tab = agent.step(s_empty)
    agent.action_sent(d_tab, s_empty.now)
    s_empty.now += 0.2
    waiting = agent.step(s_empty)
    assert waiting.reason == "verify_tab_target" and waiting.command is None
    s_empty.now += 0.7
    d_cam = agent.step(s_empty)
    assert d_tab.reason == "tab_scan" and d_tab.command.key == "TAB"
    assert d_cam.reason == "camera_scan" and d_cam.command.op == "key_tap" and d_cam.command.key == "RIGHT"

    for attempt in range(3):
        agent.action_sent(d_cam)
        after = agent.step(s_empty)
        if attempt < 2:
            assert after.reason == "tab_scan"
            d_cam = agent.step(s_empty)
        else:
            assert after.reason == "turn_unconfirmed" and after.command is None

    # When Tab yields the quest target in melee range, attack via the
    # verified action button even if its world-space plate isn't visible.
    s_empty.target = TargetState(name="吸血夜蝠", reaction="hostile", alive=True,
                                 distance_band="melee", screen_xy=None)
    hit = agent.step(s_empty, hits={"auto_attack_off": (40, 550)})
    assert hit.command and (hit.command.x, hit.command.y) == (40, 550)

    # 5. Combat error recovery: not_facing -> turn, no_combo_points -> Sinister Strike
    tac = CombatTactician()
    s_rogue = WorldSnapshot(
        now=5.0,
        self_state=SelfState(hp_pct=90.0, resource_type="energy", resource_pct=80.0, class_name="rogue", in_combat=True),
        target=TargetState(name="食人魔法师", alive=True, hp_pct=80.0),
        capabilities=CapabilitiesState(spells=default_class_spellbook("rogue")),
        ui=UIState(hud_visible=True, screen_mode="world", error_code="no_combo_points"),
    )
    assert tac.decide_combat(s_rogue).spell_used == "邪恶攻击"
    s_rogue.ui.error_code = "not_facing"
    assert tac.decide_combat(s_rogue).command.key == "D"

    # 6. Action bar pure-pixel slot reader: ready / cooldown (dark) / OOM (blue) / OOR (red key digit)
    bar = np.full((30, 120, 3), (110, 110, 110), dtype=np.uint8)
    bar[:, 30:60] = (15, 15, 15)           # slot 2: dark cooldown
    bar[:, 60:90] = (180, 90, 60)          # slot 3: blue OOM tint
    bar[2:12, 105:118] = (15, 15, 225)     # slot 4: red out-of-range digit top-right
    slots = inspect_action_bar_slots(bar, (0, 0, 120, 30), num_slots=4)
    assert slots[0].ready is True
    assert slots[1].on_cooldown is True
    assert slots[2].out_of_resource is True
    assert slots[3].out_of_range is True

    # 7. Auto resource bar detection: yellow energy bar
    e_img = np.zeros((30, 120, 3), dtype=np.uint8)
    e_img[10:16, 10:60] = (10, 210, 225)
    rtype, rpct = detect_resource_bar(e_img, (10, 10, 100, 6))
    assert rtype == "energy" and rpct == pytest.approx(50.0, abs=3.0)


def test_real_extracted_wow_classic_video_frames_regression():
    from pathlib import Path

    from visor.games.wow_classic.perception import (
        detect_native_ui_windows,
        detect_resource_bar,
        detect_target_reaction,
        detect_world_candidates,
        measure_bar_fill,
    )

    fdir = Path("logs/real_videos/games/wow_classic/frames")
    if not (fdir / "balnir_001.jpg").exists():
        pytest.skip("Real extracted WoW frames not downloaded in this environment")

    def load800(name: str) -> np.ndarray:
        img = cv2.imread(str(fdir / name))
        h, w = img.shape[:2]
        return cv2.resize(img, (800, round(800 * h / w)), interpolation=cv2.INTER_AREA)

    # balnir_001: Quest Dialog open, '!' detected, friendly target, NO false cast bar on brown floor
    b1 = load800("balnir_001.jpg")
    u1 = detect_native_ui_windows(b1)
    assert u1["quest_dialog"] is True and u1["quest_primary_btn"] is not None
    assert measure_bar_fill(b1, (358, 406, 84, 8), bar_kind="cast", allow_zero=False) is None
    assert detect_target_reaction(b1, (95, 10, 45, 7))[0] == "friendly"
    assert any(k == "quest" for k, _, _ in detect_world_candidates(b1, ui_windows=u1))

    # balnir_010: Dusk outdoor road with nameplates OFF -> spots red floating 'Vampiric Duskbat' & NO dead target hallucination
    b10 = load800("balnir_010.jpg")
    u10 = detect_native_ui_windows(b10)
    assert any(k == "floating_enemy" for k, _, _ in detect_world_candidates(b10, ui_windows=u10))
    assert measure_bar_fill(b10, (95, 17, 45, 5), bar_kind="hp", allow_zero=False) is None

    # balnir_014: Full-screen World Map -> detected as world_map with ZERO fake world candidates
    b14 = load800("balnir_014.jpg")
    u14 = detect_native_ui_windows(b14)
    assert u14["world_map"] is True
    assert detect_world_candidates(b14, ui_windows=u14) == []

    # balnir_018: Gathering cast bar 'Opening' detected cleanly
    b18 = load800("balnir_018.jpg")
    c18 = measure_bar_fill(b18, (358, 406, 84, 8), bar_kind="cast", allow_zero=False)
    assert c18 is not None and 40.0 <= c18 <= 90.0

    # balnir_019: Native Loot Window detected cleanly
    b19 = load800("balnir_019.jpg")
    assert detect_native_ui_windows(b19)["loot_window"] is True

    # balnir_022 & 023: Golden '?' turn-in marker and Continue quest dialog detected
    b22 = load800("balnir_022.jpg")
    b23 = load800("balnir_023.jpg")
    assert any(k == "quest" for k, _, _ in detect_world_candidates(b22))
    assert detect_native_ui_windows(b23)["quest_dialog"] is True

    # ogre_010 & ogre_013: Rogue yellow energy bar & live drain + combat red portrait glow
    o10 = load800("ogre_010.jpg")
    o13 = load800("ogre_013.jpg")
    assert detect_resource_bar(o10, (35, 22, 43, 5))[0] == "energy"
    rt13, rp13 = detect_resource_bar(o13, (35, 22, 43, 5))
    assert rt13 == "energy" and rp13 is not None and rp13 < 75.0
    assert detect_native_ui_windows(o13)["combat_glow"] is True

    # v2 multi-biome stress regression (Barrens red dirt, Booty Bay red wood, World Map ocean/island, Warrior rage)
    fdir2 = Path("logs/real_videos/games/wow_classic/frames_v2")
    if (fdir2 / "barrens_travel_019.jpg").exists():
        def load800_v2(name: str) -> np.ndarray:
            img = cv2.imread(str(fdir2 / name))
            h, w = img.shape[:2]
            return cv2.resize(img, (800, round(800 * h / w)), interpolation=cv2.INTER_AREA)

        # Barrens red cliffs must NOT trigger false combat_glow, false cast_bar, or spam floating_enemy
        bt19 = load800_v2("barrens_travel_019.jpg")
        ub19 = detect_native_ui_windows(bt19)
        assert ub19["combat_glow"] is False and ub19["world_map"] is False
        assert measure_bar_fill(bt19, (358, 406, 84, 8), bar_kind="cast", allow_zero=False) is None
        assert len([c for c in detect_world_candidates(bt19, ui_windows=ub19) if c[0] == "floating_enemy"]) <= 4

        # Booty Bay orange-red wooden docks must NOT spam floating_enemy (was 19, now <= 1!)
        hj08 = load800_v2("human_journey_008.jpg")
        assert len([c for c in detect_world_candidates(hj08) if c[0] == "floating_enemy"]) <= 1

        # Stranglethorn Vale World Map (mostly ocean + island) still detected cleanly with 0 world cands
        hj15 = load800_v2("human_journey_015.jpg")
        uh15 = detect_native_ui_windows(hj15)
        assert uh15["world_map"] is True and detect_world_candidates(hj15, ui_windows=uh15) == []


def test_scene_baseline_zone_reset_and_relative_ghost_detection() -> None:
    """SceneBaseline learns lighting/clutter per zone online, resets on zone change, and detects
    ghost shader by relative saturation collapse across arbitrary gamma/capture cards.
    """
    from visor.games.wow_classic.adaptive import SceneBaseline

    sb = SceneBaseline()
    # 1. Lush forest biome (high green saturation ~150)
    forest = np.full((300, 480, 3), (35, 130, 40), dtype=np.uint8)
    for _ in range(4):
        prof = sb.update(forest, zone_name="Elwynn Forest", is_world_view=True, alive_known=True)
    assert prof.red_visual_trust == 1.0
    assert prof.ghost_relative is False
    assert prof.living_sat_baseline is not None and prof.living_sat_baseline > 120.0

    # 2. Switch map to blazing lava biome -> resets clutter EMA while keeping living_sat_baseline
    lava = np.full((300, 480, 3), (15, 45, 220), dtype=np.uint8)
    prof_lava = sb.update(lava, zone_name="Molten Core", is_world_view=True, alive_known=True)
    assert prof_lava.samples == 1
    assert prof_lava.red_clutter_high is True
    assert prof_lava.red_visual_trust == 0.25
    assert prof_lava.living_sat_baseline is not None and prof_lava.living_sat_baseline > 120.0

    # 3. Ghost shader with elevated capture-card saturation (S~34 > static 24, yet <= 42% of living baseline!)
    ghost_hsv = np.full((300, 480, 3), (100, 34, 140), dtype=np.uint8)
    ghost_bgr = cv2.cvtColor(ghost_hsv, cv2.COLOR_HSV2BGR)
    prof_ghost = sb.update(ghost_bgr, zone_name="Molten Core", is_world_view=True, alive_known=False)
    assert prof_ghost.ghost_relative is True

    # 4. High-red-clutter biome makes WoWFieldAgent prefer TAB verification instead of clicking floating_enemy
    agent = WoWFieldAgent()
    q_lava = parse_quest_entry("清理火焰小鬼", "消灭 火焰小鬼 0/4")
    snap = WorldSnapshot(
        now=1.0,
        self_state=SelfState(in_combat=False, posture="standing", hp_pct=100.0, resource_pct=100.0),
        quest_bag=QuestBagState(quests=[q_lava], quest_log_opened=True),
        surroundings=SurroundingsState(nearby_units=[NearbyUnit(unit_id="u1", kind="floating_enemy", screen_xy=(420, 210))]),
        ui=UIState(hud_visible=True, screen_mode="world"),
        client_meta={"scene_profile": prof_lava.to_dict()},
    )
    dec = agent.step(snap)
    assert dec.reason == "tab_scan" and dec.command is not None and dec.command.op == "key_tap" and dec.command.key == "TAB"


def test_dynamic_session_layout_and_diff_discovery() -> None:
    """Action-verified diff discovery learns Loot / Quest Dialog / Full Map bounds across ANY version
    with zero hardcoded coords, and invalidates automatically on resolution change.
    """
    from visor.games.wow_classic.adaptive import (
        DynamicSessionLayout,
        discover_panel_from_diff,
    )

    layout = DynamicSessionLayout()
    a = np.full((300, 480, 3), 40, dtype=np.uint8)
    b = a.copy()
    cv2.rectangle(b, (20, 40), (160, 220), (190, 200, 210), -1)
    cv2.rectangle(b, (32, 198), (76, 214), (25, 25, 180), -1)  # primary red button
    learned = layout.learn_panel("quest_dialog", a, b)
    assert learned is not None and len(learned["buttons"]) >= 1
    assert "quest_dialog" in layout.learned_panels
    # Resolution change clears stale layout cache
    changed = layout.ensure_resolution((450, 800, 3))
    assert changed is True and layout.learned_panels == {}

    # Real video pairs (balnir_018->019 loot, balnir_024->023 quest+buttons, balnir_013->014 map)
    fdir = Path("logs/real_videos/games/wow_classic/frames")
    if (fdir / "balnir_018.jpg").exists():
        def load800(name: str) -> np.ndarray:
            img = cv2.imread(str(fdir / name))
            h, w = img.shape[:2]
            return cv2.resize(img, (800, round(800 * h / w)), interpolation=cv2.INTER_AREA)

        d_loot = discover_panel_from_diff(load800("balnir_018.jpg"), load800("balnir_019.jpg"))
        assert d_loot is not None and d_loot["bbox"][0] < 30 and d_loot["area_frac"] < 0.08
        d_quest = discover_panel_from_diff(load800("balnir_024.jpg"), load800("balnir_023.jpg"))
        assert d_quest is not None and len(d_quest["buttons"]) == 2
        d_map = discover_panel_from_diff(load800("balnir_013.jpg"), load800("balnir_014.jpg"))
        assert d_map is not None and d_map["area_frac"] >= 0.70


def test_cross_version_and_extreme_biome_real_frames() -> None:
    """Verify aspect-ratio/version-agnostic detection on 4:3 2005 Vanilla, windowed overlay map,
    blazing lava, snowy Winterspring, and underwater Breath bar + multi-add Murloc fight.
    """
    from visor.games.wow_classic.adaptive import SceneBaseline
    from visor.games.wow_classic.perception import detect_native_ui_windows

    fdir1 = Path("logs/real_videos/games/wow_classic/frames")
    fdir3 = Path("logs/real_videos/games/wow_classic/frames_v3")
    if not (fdir1 / "ogre_005.jpg").exists() or not (fdir3 / "mulgore_elwynn_005.jpg").exists():
        return

    def load800(p: Path) -> np.ndarray:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        return cv2.resize(img, (800, round(800 * h / w)), interpolation=cv2.INTER_AREA) if w > 800 else img

    # 1. Windowed overlay World Map (ogre_005)
    o5 = load800(fdir1 / "ogre_005.jpg")
    uo5 = detect_native_ui_windows(o5)
    assert uo5["world_map_mode"] == "overlay_world_map" and uo5["world_map_bbox"] is not None

    # 2. 2005 4:3 Vanilla Goldshire quest/gossip dialog (34% wide parchment, y=68% button — NOT 16:9!)
    m5 = load800(fdir3 / "mulgore_elwynn_005.jpg")
    um5 = detect_native_ui_windows(m5)
    assert um5["quest_dialog"] is True and um5["quest_bbox"] is not None

    # 3. Winterspring bright snow (Classic 1.13.2) -> zero false map/enemy/floating/cast
    w5 = load800(fdir3 / "winterspring_005.jpg")
    uw5 = detect_native_ui_windows(w5)
    assert uw5["world_map"] is False and uw5["quest_dialog"] is False
    wc5 = detect_world_candidates(w5, ui_windows=uw5)
    assert not any(k in ("enemy", "floating_enemy") for k, _, _ in wc5)

    # 4. Molten Core blazing lava -> SceneBaseline demotes red_visual_trust & suppresses floating_enemy
    l5 = load800(fdir3 / "lava_005.jpg")
    sb = SceneBaseline()
    sp_lava = sb.update(l5, is_world_view=True)
    assert sp_lava.red_visual_trust <= 0.55
    lc5 = detect_world_candidates(l5, scene_profile=sp_lava)
    assert sum(1 for k, _, _ in lc5 if k == "floating_enemy") == 0

    # 5. Underwater Murloc fight -> real Breath bar detected underwater & cleared on surfacing + multi-add nameplates
    mu4 = load800(fdir3 / "murlocs_004.jpg")
    mu5 = load800(fdir3 / "murlocs_005.jpg")
    mu6 = load800(fdir3 / "murlocs_006.jpg")
    sh, sw = mu5.shape[:2]
    breath_reg = (int(sw * 0.445), int(sh * 0.115), int(sw * 0.110), int(sh * 0.025))
    assert measure_bar_fill(mu4, breath_reg, bar_kind="breath", allow_zero=False) == 100.0
    assert measure_bar_fill(mu5, breath_reg, bar_kind="breath", allow_zero=False) == 100.0
    assert measure_bar_fill(mu6, breath_reg, bar_kind="breath", allow_zero=False) is None
    assert detect_native_ui_windows(mu5)["combat_glow"] is True
    assert sum(1 for k, _, _ in detect_world_candidates(mu5) if k == "enemy") >= 2

@pytest.mark.parametrize("hud,mode", [(False,"unknown"), (False,"quest_dialog"), (False,"world_map")])
def test_unverified_screen_never_operates(hud,mode):
    snap=WorldSnapshot(now=1,ui=UIState(hud_visible=hud,screen_mode=mode))
    assert WoWFieldAgent().step(snap).command is None


def test_stationary_neighbor_blocks_approach_even_out_of_range():
    snap=WorldSnapshot(now=1, ui=UIState(hud_visible=True,screen_mode="world"),
        target=TargetState(name="山猫",reaction="hostile",alive=True,tapped_by_other=False,
                           screen_xy=(300,220),distance_band="far"),
        quest_bag=QuestBagState(quests=[parse_quest_entry("山猫","消灭 山猫 0/2")],quest_log_opened=True),
        surroundings=SurroundingsState(nearby_units=[NearbyUnit("near","enemy",(335,209))]))
    agent=WoWFieldAgent()
    assert agent.step(snap).reason=="wait_patrol"
    snap.target.screen_xy=None
    assert agent.step(snap).command is None


def test_corpse_click_follows_current_visual_evidence():
    agent=WoWFieldAgent()
    snap=WorldSnapshot(now=1,ui=UIState(hud_visible=True,screen_mode="world"),
                       target=TargetState(name="狼",alive=False,screen_xy=(170,270)))
    assert agent.step(snap).command.op=="mouse_move"
    assert agent.step(snap,hits={"loot_cursor":(600,210)}).command.op=="mouse_move"
    cmd=agent.step(snap,hits={"loot_cursor":(176,265)}).command
    assert (cmd.button,cmd.x,cmd.y)==("right",176,265)
