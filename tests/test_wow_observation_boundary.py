"""Lost observations cannot authorize later movement, clicks or memory updates."""
from dataclasses import replace
from random import Random
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock

import pytest

from scripts.wow_bot import _SampleGate, _visor_lost_coach_cmds
from tests.test_wow_repair_camp import camp, plate
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.experience_coach import ExperienceRecipe, ProgressAnomaly, WoWLLMCoach
from visor.games.wow_classic.lamp_state import decode_lamp_frame
from visor.games.wow_classic.virtual_world import HistoricalTirisfalWorld, VirtualMob
from visor.protocol import Command


def test_gap_discards_pixels_and_pending_movement_but_keeps_task():
    bot,snap,frame=camp()
    bot.step(snap,frame,1)
    bot.coach_exec_queue=[Command(op="key_tap",key="W",hold_ms=350)]
    bot.loot_cursor=bot.vendor_cursor=bot.field_cursor=bot.quest_probe_pt=(540,455)
    bot.est_heading=bot.last_gps_heading=100
    bot.quest_travel.rejected=[(34.,67.,90.)]
    bot.interrupt_observation()
    assert bot.plan_key==9 and bot.quest_travel.rejected==[(34.,67.,90.)]
    assert not bot.coach_exec_queue
    assert bot.quest_probe_pt is bot.vendor_cursor is bot.loot_cursor is bot.field_cursor is None
    assert bot.est_heading is bot.last_gps_heading is None
    bot.step(snap,frame,2)
    assert any(e["event"]=="observation_reacquired" for e in bot.vision_events)


def test_pre_gap_background_jobs_cannot_reappear_after_recovery():
    bot,snap,frame=camp()
    gate=Event()
    def reply(*_):
        gate.wait(2)
        return {"found":True,"kind":"road_explore","dist_yd":15,"rel_deg":5,
                "plan_type":"macro_keys","plan_args":{"keys":[["W",400]]}}
    coach=bot.coach=WoWLLMCoach(llm_fn=reply,scout_fn=reply,api_key="",backlog_path=None)
    anomaly=ProgressAnomaly("SMALL_AREA_STUCK",32560,35,68,4,0,2,0,[],"",1)
    assert coach.request_async(anomaly,frame)
    assert coach.request_visual_scout_async(frame,cur_x=35,cur_y=68,cur_heading_deg=0,
                                           level=4,quests=2,mode="quest",now=1)
    bot.interrupt_observation()
    gate.set()
    deadline=monotonic()+3
    while (coach.is_busy() or coach.is_scout_busy()) and monotonic()<deadline:
        sleep(.01)
    assert not coach.is_busy() and not coach.is_scout_busy()
    assert coach.poll_ready() is None and coach.poll_scout_result()==(None,None)


def test_cancelled_recipe_cannot_resurface_or_erase_independent_scout():
    _, _, frame = camp()
    gate = Event()

    def reply(*_):
        gate.wait(2)
        return {"plan_type": "macro_keys", "plan_args": {"keys": [["W", 400]]}}

    coach = WoWLLMCoach(llm_fn=reply, api_key="", backlog_path=None)
    anomaly = ProgressAnomaly("SMALL_AREA_STUCK", 32560, 35, 68, 4, 0, 2, 0, [], "", 1)
    scout = coach._pending_objective = object()
    assert coach.request_async(anomaly, frame)
    coach.cancel_recipe()
    gate.set()
    deadline = monotonic() + 3
    while coach.is_busy() and monotonic() < deadline:
        sleep(.01)
    assert not coach.is_busy() and coach.poll_ready() is None
    assert coach.poll_scout_result()[0] is scout


def test_lost_strip_rejects_old_recipe_and_changed_click_target():
    bot,_,frame=camp()
    bot.coach=Mock()
    rec=ExperienceRecipe("1",0,"SMALL_AREA_STUCK",0,0,0,"macro_keys",{"keys":[["W",450]]},"")
    bot.coach.poll_ready.return_value=rec
    assert not _visor_lost_coach_cmds(bot,frame,17,0,16)[0]
    rec.anomaly_kind="VISOR_LOST"
    cmds,_=_visor_lost_coach_cmds(bot,frame,17,0,16)
    assert [c.op for c in cmds]==["stop_all"]
    bot.recovery_frame=frame.copy()
    rec.plan_type,rec.plan_args="click_world",dict(fx=.5,fy=.5,button="left")
    cmds,_=_visor_lost_coach_cmds(bot,255-frame,17,0,16)
    assert [c.op for c in cmds]==["stop_all"]


def test_old_pair_of_frames_is_not_a_client_restart():
    bot,snap,_=camp()
    gate=_SampleGate()
    assert [gate.accept(replace(snap,sample_seq=n),t,bot,Mock(),Mock())
            for t,n in [(0,100),(.1,98),(.2,99),(.3,100),(.4,101)]]==[True,False,False,False,True]


def test_strafe_and_coordinate_jump_cannot_recalibrate_forward_heading():
    bot,snap,_=camp()
    bot.w_held=False
    bot.minimap_arrow_untrusted_until=30
    bot._update_gps(snap,1)
    bot._update_gps(replace(snap,x=snap.x+.15),1.8)
    assert bot.last_gps_heading is None
    bot.w_held=True
    bot._update_gps(replace(snap,x=snap.x+1),2.1)
    assert bot.last_gps_heading is None
    bot._update_gps(replace(snap,x=snap.x+1,y=snap.y+.1),2.6)
    assert bot.last_gps_heading==180


def test_short_noisy_turn_cannot_override_sustained_free_walk_calibration():
    bot,_,_=camp()
    assert not bot.quest_route
    for i in range(6):
        bot.turn_hold_ms=bot.turn_hold_net=400
        bot._calibrate_turn_rate(0,58,i+1)
    before=bot.turn_rate_dps
    bot.turn_hold_ms=bot.turn_hold_net=100
    bot._calibrate_turn_rate(0,28,8)
    assert 145 <= bot.turn_rate_dps <= before < 155


def test_messenger_never_range_probes_into_pack_or_past_wrong_selection():
    for bars,selected in [([plate(640),plate(690)],False),([plate(640)],True)]:
        bot,snap,frame=camp()
        snap=replace(snap,quest_key=57,quest_remaining=1,target_attackable=selected,
                     target_is_quest=False,target_level=3)
        bot._plate_list=lambda *_: bars
        for i in range(6):
            step=bot.step(snap,frame,i+1)
            assert all(c.key!="W" or c.op=="key_up" for c in step.commands)
            assert bot.camp.range_probes==0


@pytest.mark.parametrize("origin,bearing", [((36.20,68.50),78), ((33.50,71.09),103.6)])
def test_no_graph_messenger_tab_pull_loot_and_return_to_arren(origin,bearing):
    """The fixture supplies the quest log and guaranteed document drop, never the route."""
    run_messenger(origin,bearing,(36.47,68.50),145)


@pytest.mark.parametrize("seed",[975,204825,6216])
def test_random_messenger_approach(seed):
    rng=Random(seed)
    origin=(36.20+rng.uniform(-.04,.04),68.50+rng.uniform(-.06,.06))
    mob=(36.48+rng.uniform(-.04,.04),68.50+rng.uniform(-.08,.08))
    run_messenger(origin,rng.uniform(0,360),mob,rng.uniform(135,180))


def run_messenger(origin,bearing,mob,rate):
    world=HistoricalTirisfalWorld(start_xy=origin,start_heading=bearing,start_level=6,
        client_turn_dps=rate,force_death_at_kills=None,force_vendor_at_kills=None,camera_degrade=True)
    world.mobs=[VirtualMob(1,*mob,5)]
    world.mission_code,world.quests=12,1
    bot=CleanBot(None,mode="quest",vision_first=True,target_level=10,
                 coach=WoWLLMCoach(api_key="",base_url="",backlog_path=None))
    tabbed=pulled=looted=False
    for i in range(400):
        now=1+i*.3
        frame=world.render_frame(now)
        snap=decode_lamp_frame(frame,robust=True)
        assert snap is not None
        snap=replace(snap,quest_strip_present=True,quest_key=57,quest_remaining=int(not looted),
                     objective_kill=False,quest_kill_pending=False,target_is_quest=world.target is not None,
                     target_on_me=bool(world.target and world.target.in_combat),strike_seq=world.strike_seq)
        step=bot.step(snap,frame,now)
        for c in step.commands:
            tabbed |= c.key=="TAB"
            pulled |= c.key=="S" and snap.combat
            if c.op=="mouse_click" and c.button=="right" and not looted:
                assert snap.hover_corpse and world.report.kills==1
        world.apply_commands(step.commands,snap,now)
        world.tick_physics(.3,now)
        if world.free_bag_slots<12 and not looted:
            assert world.report.kills==1 and not world.loot_corpse_xy
            looted=True
            world.ready_quest_code=7
            world.any_quest_complete=True
            next(n for n in world.npcs if n.name=="Arren").turnin_ready=True
        if world.report.quests_turned_in:
            break
    assert tabbed and pulled and looted and world.strike_seq==1, (tabbed,pulled,looted,step.reason)
    assert world.report.quests_turned_in==1 and (world.reward_npc,world.reward_code)==(3,7)
    assert not world.report.unmarked_npc_clicks
