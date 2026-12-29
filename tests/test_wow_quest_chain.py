"""Continuous two-quest replay plus failures that must not advance the chain."""
from dataclasses import replace

import cv2
import pytest

from tests.test_wow_quest_actions import Recorder
from tests.test_wow_repair_camp import camp
from tests.wow_economy_shop import ADDON
from tools.wow_quest_chain import Timeline, run_chain, summarize
from visor.games.wow_classic.lamp_state import CommandCell, decode_lamp_frame
from visor.games.wow_classic.quest_navigation import ghost_route
from visor.games.wow_classic.quest_actions import QuestActions
from visor.games.wow_classic.virtual_world import ArrenQuestWorld, VirtualMob
from visor.protocol import Command


@pytest.mark.parametrize("misses", [0, 1])
def test_empty_log_to_both_rewards_from_pixels(misses):
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        result = run_chain(armbands=2, drop_rate=1, misses=misses, max_steps=1400)
    finally:
        cv2.setNumThreads(threads)
    assert result["passed"], result
    assert result["kills"] == 3 + misses and not result["unmarked_clicks"]
    assert [e["remaining"] for e in result["events"] if e["event"] == "objective_progress"] == [1, 0, 0]


def test_wrong_corpse_unopened_loot_and_full_bags_do_not_award_items():
    world = ArrenQuestWorld(armbands=2, drop_rate=1)
    world.active_npc, world.dialog_mode = world.giver, 2
    world._exec_visor_cell(2, 1)
    world._exec_visor_cell(2, 2)
    world._on_mob_killed(VirtualMob(120, world.x, world.y, 3), 3)
    world.dialog_mode = 1
    world._exec_visor_cell(1, 4)
    assert world.history[-1] == ("loot", 0, 2)
    world._on_mob_killed(world.mobs[0], 5)
    world._exec_visor_cell(1, 6)
    assert world.remaining == 2 and not world.ready_quest_code
    world.free_bag_slots = 0
    world.dialog_mode = 1
    world._exec_visor_cell(1, 7)
    assert world.remaining == 2 and world.loot_corpse_xy
    assert not world.giver.available_quests


def test_full_length_seeded_chain_recovers_all_interruptions():
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        result = run_chain(seed=2, scenario="mixed")
    finally:
        cv2.setNumThreads(threads)
    assert result["passed"], result
    assert result["history"][0] == ("accept", 9, 12)
    assert result["empty_rolls"] > 0 and result["tapped_hits"] == 0
    assert result["history"][-2:] == [("loot", 57, 0), ("deliver", 57, 7)]
    assert set(result["recovery"]) == {"contest", "death", "full"}
    for event in result["recovery"].values():
        assert event["start"] < event["restored"] < event["resumed"]
    assert sum(k == "loot" and key == 9 for k, key, _ in result["history"]) == 12


def test_random_loot_stacks_and_shop_does_not_sell_quest_items():
    world = ArrenQuestWorld(seed=1, full_after=3)
    world._after_accept()
    for i in range(3):
        world._on_mob_killed(world.mobs[i], i)
        assert world.remaining == (12, 11, 11)[i]
        world.dialog_mode = 1
        world._exec_visor_cell(1, i)
    assert world.remaining == 10 and world.quest_stack == 2
    assert world.free_bag_slots == 0 and world.grey_slots == 11
    world._exec_visor_cell(CommandCell.LOOT_OR_DIALOG, 5)
    assert world.free_bag_slots == 0
    world.service_panel = True
    world._exec_visor_cell(CommandCell.LOOT_OR_DIALOG, 6)
    assert world.free_bag_slots == 11 and world.grey_slots == 0
    assert world.remaining == 10 and world.quest_stack == 2


def test_meven_can_drop_both_items_but_recruits_never_drop_documents():
    world = ArrenQuestWorld(armbands=2, drop_rate=1, full_after=1)
    world._after_accept()
    recruit, meven = world.mobs[0], world.mobs[-1]
    for mob in (recruit, meven):
        assert world._quest_target(mob)
        world._on_mob_killed(mob, 1)
        world.dialog_mode = 1
        world._exec_visor_cell(1, 2)
        assert world.free_bag_slots == 0
    assert world.remaining == 0 and world.quest_stack == 2
    world._after_delivery(world.giver)
    world._after_accept()
    assert world._quest_target(meven) and not world._quest_target(recruit)
    assert world.free_bag_slots == 1


def test_faded_classic_bar_is_never_the_highlighted_plate():
    bot, _, frame = camp()
    for x, color in ((420, (10, 12, 112)), (750, (16, 32, 112))):
        cv2.rectangle(frame, (x-56, 313), (x+56, 327), (12, 12, 12), -1)
        cv2.rectangle(frame, (x-53, 316), (x+53, 324), color, -1)
    bars = bot._plate_list(frame, 1)
    assert any(p["dim"] and abs(p["cx"]-420) < 3 for p in bars)
    assert any(not p["dim"] and abs(p["cx"]-750) < 3 for p in bars)


@pytest.mark.parametrize("key", [9, 57])
def test_full_inventory_stops_pulls_until_verified_shop_trip(key):
    bot, s, frame = camp()
    s = replace(s, quest_key=key, quest_remaining=1, objective_kill=False, free_bag_slots=0,
                has_grey_trash=True, vendor_needed=True, target_attackable=False,
                turnin_code=0, any_quest_complete=False, mission_code=12, sample_seq=1)
    first = bot.step(s, frame, 1)
    assert first.state == "QUEST_WAIT" and not bot.supply_trip
    bot.step(replace(s, sample_seq=2), frame, 2)
    assert bot.supply_trip and bot.quest_route[-1].tag == "supply"
    assert bot.plan_key == key


def test_no_sales_or_recovery_from_open_merchant_alone():
    _, s, _ = camp()
    log = Timeline()
    log.step_id = 1
    log.observe(replace(s, free_bag_slots=0))
    log.step_id = 2
    log.observe(replace(s, service_panel=True, free_bag_slots=0))
    log.step_id = 3
    log.observe(replace(s, free_bag_slots=8))
    assert not log.recovered(("full",))
    assert "restored" not in log.recovery["full"]


def test_contested_target_has_no_drop_and_never_receives_opening_strike():
    world = ArrenQuestWorld(contest_after=0)
    world._after_accept()
    world.target = world.mobs[0]
    world.x, world.y = world.target.x - .1, world.target.y
    world.tick_physics(.3, 1)
    frame = world.render_frame(1)
    s = decode_lamp_frame(frame)
    assert s.tapped_elsewhere and s.target_in_melee
    bot, _, _ = camp()
    step = bot.step(s, frame, 1)
    assert all(c.op != "mouse_click" and c.key != "W" for c in step.commands)
    world.tick_physics(.3, 3.1)
    assert world.target is None and not world.rolls and world.report.kills == 0
    assert not world.loot_corpse_xy and world.remaining == 12


def test_ghost_camp_route_clears_bookcase_house():
    world = ArrenQuestWorld()
    pos = (31.09, 64.88)
    for point in ghost_route(32560, pos, (35.85, 68.25)):
        for n in range(101):
            x = pos[0] + (point.x-pos[0])*n/100
            y = pos[1] + (point.y-pos[1])*n/100
            assert not world.is_solid(x, y), (x, y)
        pos = (point.x, point.y)


def test_failed_runs_stay_in_denominator_but_not_success_latency():
    failed = run_chain(max_steps=1, scenario="mixed")
    assert not failed["passed"] and "step_limit" in failed["failures"]
    assert "recovery_unconfirmed" in failed["failures"]
    stats = summarize([failed, dict(failed, scenario="normal", passed=True, failures=[], seconds=42)])
    assert stats["success_pct"] == 50 and stats["mean_s"] == stats["p90_s"] == 42
    assert stats["armbands_unlooted"] == 0
    assert stats["recovery"]["death"] == dict(expected=1, observed=0, resumed=0,
                                               mean_restore_s=None, mean_progress_s=None)
    assert summarize([failed])["median_s"] is None


def test_pages_require_separate_clicks_and_only_reward_starts_handoff():
    bot, _, _ = camp()
    world = ArrenQuestWorld()
    world.active_npc, world.dialog_mode = world.giver, 2
    world.quests = 1
    world.giver.available_quests = 0
    world.giver.turnin_ready = world.any_quest_complete = True
    world.ready_quest_code = 6
    for i, page in enumerate(("list", "progress", "reward"), 1):
        frame = world.render_frame(i)
        s = decode_lamp_frame(frame)
        assert (s.mode, s.dialog_stage) == (2, page)
        step = bot.step(s, frame, i)
        assert step.state == "DIALOG", step
        assert bool(bot.handoff) == (page == "reward")
        world.apply_commands(step.commands, s, i)
    assert world.report.quests_turned_in == 1


def test_accept_waits_for_delayed_title_and_never_reclicks_a_stale_page():
    bot, s, frame = camp()
    s = replace(s, mode=2, dialog_stage="accept", quest_count=0, mission_code=0,
                quest_key=0, quest_remaining=0, any_quest_complete=False, turnin_code=0,
                objective_kill=None, quest_kill_pending=False, sample_seq=1)
    assert bot.step(s, frame, 1).state == "DIALOG"
    bot.on_quest_click("1.0", "accept", 1.1, True)
    for i, sample in enumerate((s, replace(s, quest_count=1), replace(s, mode=0, quest_count=1)), 2):
        step = bot.step(replace(sample, sample_seq=i), frame, i)
        assert step.state == "QUEST_WAIT" and not step.commands
    bot.step(replace(s, mode=0, dialog_stage=None, quest_count=1, quest_key=9,
                     quest_remaining=2, objective_kill=False, mission_code=12, sample_seq=5), frame, 5)
    assert bot.field_type == "scarlet" and not bot.pending_accept


@pytest.mark.parametrize("event", ["wrong_code", "flicker", "gap", "stale", "match"])
def test_final_item_needs_two_fresh_matching_delivery_samples(event):
    _, s, _ = camp()
    s = replace(s, mode=1, quest_remaining=1, objective_kill=False, turnin_code=0,
                quest_count=1, any_quest_complete=False, sample_seq=10)
    log = Recorder()
    actions = QuestActions(log, "simulation")
    actions.observe(1, 1, s, None)
    click = Command(op="mouse_click", button="left", x=s.cell(1)[0], y=s.cell(1)[1])
    action, = actions.plan([click], "DIALOG", "objective")
    actions.receipt(action, 1.01, 1.02, "completed")
    ready = replace(s, mode=0, quest_key=0, quest_remaining=0, any_quest_complete=True,
                    objective_kill=None, sample_seq=11, turnin_code=7 if event == "wrong_code" else 6)
    actions.observe(2, 2, ready, None)
    assert not any(r["event"] == "objective_progress" for r in log.rows)
    if event == "gap":
        actions.gap("camera_lost")
    after = replace(s if event == "flicker" else ready, sample_seq=11 if event == "stale" else 12)
    actions.observe(3, 3, after, None)
    progress = [r for r in log.rows if r["event"] == "objective_progress"]
    assert [r["action_id"] for r in progress] == ([action] if event == "match" else [])


@pytest.mark.parametrize("issue", ["wrong_npc", "same_key", "no_counter", "no_key", "no_growth",
                                   "flicker", "gap", "valid"])
def test_new_quest_requires_delivery_and_a_distinct_live_title(issue):
    _, s, _ = camp()
    log = Recorder()
    actions = QuestActions(log, "simulation")
    s = replace(s, mode=2, dialog_stage="reward", quest_key=0, quest_remaining=0, objective_kill=None,
                quest_count=1, turnin_code=6, any_quest_complete=True, reward_seq=255, sample_seq=1)
    click = Command(op="mouse_click", button="left", x=s.cell(2)[0], y=s.cell(2)[1])
    actions.observe(1, 1, s, None)
    action, = actions.plan([click], "DIALOG", "turnin")
    actions.receipt(action, 1.01, 1.02, "completed")
    paid = replace(s, mode=0, dialog_stage=None, turnin_code=0, any_quest_complete=False, quest_count=0,
                   reward_seq=0, reward_code=6, reward_npc=2 if issue == "wrong_npc" else 3, sample_seq=2)
    actions.observe(2, 2, paid, None)
    if issue == "gap":
        actions.gap("lost")
    actions.observe(3, 3, replace(paid, mode=2, dialog_stage="accept", sample_seq=3), None)
    accept, = actions.plan([click], "DIALOG", "pickup")
    actions.receipt(accept, 3.01, 3.02, "completed")
    fresh = replace(paid, quest_count=0 if issue == "no_growth" else 1, objective_kill=False,
                    quest_remaining=0 if issue == "no_counter" else 1, sample_seq=4,
                    quest_key={"same_key": 9, "no_key": 0}.get(issue, 57))
    actions.observe(4, 4, fresh, None)
    assert not any(r["event"] == "quest_chain_advanced" for r in log.rows)
    actions.observe(5, 5, replace(paid if issue == "flicker" else fresh, sample_seq=5), None)
    links = [r for r in log.rows if r["event"] == "quest_chain_advanced"]
    assert len(links) == int(issue == "valid")
    if links:
        assert (links[0]["handoff_action_id"], links[0]["accept_action_id"]) == (action, accept)


def test_lua_dialog_rechecks_title_page_and_speaker_before_click():
    lua = pytest.importorskip("lupa.lua51").LuaRuntime()
    source = ADDON.read_text(encoding="utf-8-sig")
    lua.compile(source)
    helpers = source[source.index("local function normalizeTitle("):source.index("local function anyQuestComplete(")]
    pages = source[source.index("VF.turninNpc ="):source.index("-- Find the visible default quest button")]
    lua.execute("""
        local VF = {}
        function shown(frame) return frame end
        function UnitName() return speaker end
        function GetTitleText() return title end
        function GetNumQuestLogEntries() return 1 end
        function GetQuestLogTitle() return title,5,nil,false,nil,1 end
    """ + helpers + pages + """
        speaker, title = 'Arren', 'The Scarlet Crusade'
        QuestFrameRewardPanel = true
        VF.lastPage, VF.lastTitle, VF.lastSpeaker, VF.turnin = 4, title, 3, 6
        assert(VF.sameDialog())
        QuestFrameProgressPanel = true
        assert(not VF.sameDialog())
        QuestFrameProgressPanel = false
        speaker = 'Saltain'
        assert(not VF.sameDialog())
        VF.lastSpeaker = 2
        assert(not VF.sameDialog())
        speaker, VF.lastSpeaker = 'Arren', 3
        title = 'The Red Messenger'
        assert(not VF.sameDialog())
        VF.lastTitle = title
        assert(not VF.sameDialog())
    """)


def test_lua_actually_switches_drop_sources_and_emits_one_reward_per_title():
    lua = pytest.importorskip("lupa.lua51").LuaRuntime()
    source = ADDON.read_text(encoding="utf-8-sig")
    lua.execute("function GetLocale() return 'zhCN' end")
    lua.execute(ADDON.with_name("Drops.lua").read_text(encoding="utf-8-sig"))
    # Use the addon routines and shipped drop table. Only the game API is fake.
    matching = source[source.index("local function identifiable("):source.index("local function useSlot(")]
    dialog = source[source.index("local function bestQuestReward("):source.index("local function blocked(")]
    objectives = source[source.index("local routeGroup ="):source.index("local function numberAt(")]
    lua.execute("""
        local VF = {mod=math.fmod, learnedDrops={}}
        local title, item, done, target
        function VF.isTappedOther() return false end
        function GetTime() return 1 end
        function GetNumQuestLogEntries() return title and 1 or 0 end
        function GetQuestLogTitle() return title,5,nil,false,nil,done end
        function GetNumQuestLeaderBoards() return 1 end
        function GetQuestLogLeaderBoard() return item,'item',done end
        function UnitName(u) if u=='npc' then return '阿伦' end return target end
        function UnitExists() return true end
        function UnitCanAttack() return true end
        function UnitIsPlayer() return false end
        UnitPlayerControlled, UnitIsDead = UnitIsPlayer, UnitIsPlayer
        function shown(f) return f end
        function GetTitleText() return title end
        function GetNumQuestChoices() return 0 end
        function GetQuestReward() title=nil end
        QuestFrameRewardPanel = true
    """ + matching + dialog + objectives + """
        local function pay(code, seq)
            done=1
            local rem, key = readObjective()
            assert(rem==0 and key==0 and readTurnin(1)==code)
            local click=dialog()
            click()
            assert(VF.rewardSeq==seq-1)
            assert(readTurnin(2)==0 and VF.rewardCode==code and VF.rewardNpc==3)
            readTurnin(3)
            assert(VF.rewardSeq==seq)
            done=nil
        end
        title, item, target = '血色十字军', '血色十字军臂章：0/12', '血色新兵'
        local rem, key = readObjective()
        assert(rem==12 and key==9 and questTarget('target'))
        pay(6, 1)
        title, item = '十字军信使', '血色十字军文件：0/1'
        rem, key = readObjective()
        assert(rem==1 and key==57 and not questTarget('target'))
        target = '迈文·考加尔'
        assert(questTarget('target'))
        pay(7, 2)
    """)
