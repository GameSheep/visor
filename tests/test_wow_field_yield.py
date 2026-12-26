"""Offline contracts for the strategy row, dynamic risk and route selection."""
from dataclasses import replace
from random import Random

import pytest

from tests.test_wow_repair_camp import camp
from tests.test_wow_strip_geometry import CELL, STEP, _strip_frame, _paint_row, _encode_bits
from visor.games.wow_classic.field_yield import FieldYield, Sample
from visor.games.wow_classic.clean_bot import HUNT_SPOTS
from visor.games.wow_classic.lamp_state import decode_lamp_frame
from visor.games.wow_classic.experience_coach import ExperienceRecipe, ProgressAnomaly


@pytest.mark.parametrize("robust",[True,False])
def test_strategy_and_legacy_strip(robust):
    frame=_strip_frame(wide=True)
    for i,values in enumerate([[(181,8),(0,8)],[(182,8),(1,24)],
                              [(183,8),(57,7),(1,1),(8,4),(2,4),(45,7),(1,1)]],11):
        bits=[b for n,w in values for b in _encode_bits(n,w)]
        _paint_row(frame,round(20+i*STEP),bits,cell=CELL)
        s=decode_lamp_frame(frame, robust=robust)
        if i<13:
            assert s.food_count is None and s.alternate_key is None
    assert (s.alternate_key,s.tapped_elsewhere,s.food_count,s.water_count,s.silver,s.trainer_open)==(57,True,8,2,45,True)
    assert s.cell(29)[0]>s.cell(28)[0]


def test_real_death_pattern_survives_long_corpse_runs_and_expires():
    plan=FieldYield()
    for t,pos in [(0,(36.34,68.42)),(481,(36.56,68.03)),(628,(36.34,68.01)),
                  (917,(36.63,68.62)),(1419,(36.48,68.60))]:
        plan.danger(32560,pos,t,6,True)
    assert plan.risk(32560,pos,1420,6)>1.4
    assert plan.risk(32560,pos,1420,7)<1
    assert plan.risk(32561,pos,1420,6)==plan.risk(32560,pos,3220,6)==0


def test_mark_danger_is_not_a_wall():
    bot,snap,_=camp()
    before=set(bot.grid.blocked)
    bot.est_heading=90
    rec=ExperienceRecipe("1",0,"SMALL_AREA_STUCK",0,0,0,"mark_danger",{},"")
    a=ProgressAnomaly("SMALL_AREA_STUCK",32560,35,68,4,0,2,0,[],"",1)
    bot._activate_experience_recipe(rec,a,snap,10,1280,960,replayed=True)
    assert set(bot.grid.blocked)==before
    assert bot.yields.risk(snap.zone_hash,(snap.x,snap.y),11,4)>0
    assert not bot.yields.risk(snap.zone_hash,(snap.x,snap.y),56,4)


def test_failed_stale_route_is_retested_after_decay(tmp_path):
    bot,snap,_=camp()
    plan=bot.yields
    key=plan.key(snap,"scarlet",0)
    plan.samples[key]=Sample(seconds=300,deaths=3)
    path=tmp_path/"test.json"
    plan.save(path)
    loaded=FieldYield()
    loaded.load(path)
    assert loaded.samples[key].deaths==2.25
    spots=HUNT_SPOTS["scarlet"]
    assert loaded.choose(snap,"scarlet",spots,[0,1],1)==1
    for _ in range(24):
        loaded.samples[key].decay()
    assert loaded.choose(snap,"scarlet",spots,[0,1],1)==0


def test_coverage_is_directional_and_temporary():
    plan=FieldYield()
    plan.view("a",355,False,1)
    plan.view("a",90,True,25)
    assert not plan.returns
    plan.view("a",4,True,31)
    assert plan.returns["a"]==30
    plan.view("a",90,False,38)
    plan.interrupt()
    plan.view("a",90,True,50)
    assert plan.returns["a"]==30


def test_switch_requires_receipt_and_respects_cooldown():
    bot,snap,frame=camp()
    snap=replace(snap,alternate_key=69,quest_count=2,quest_remaining=4,
                 target_attackable=False,turnin_code=0,any_quest_complete=False)
    bot.step(snap,frame,1)
    bot.yields.clock=200
    for i in range(len(HUNT_SPOTS["scarlet"])):
        bot.yields.samples[bot.yields.key(snap,"scarlet",i)]=Sample(seconds=1000,deaths=4)
    assert not bot._review_objective(replace(snap,combat=True),2)
    result=bot._review_objective(snap,3)
    assert result and result.commands[-1].x==snap.cell(29)[0]
    assert not bot._review_objective(snap,4).commands
    assert not bot._review_objective(replace(snap,quest_key=69),4.5)
    assert bot.vision_events[-1]["matched"]
    assert not bot._review_objective(snap,5)


def test_grouping_is_bounded_and_preserves_delivery():
    bot,snap,_=camp()
    snap=replace(snap,alternate_key=0,quest_remaining=2,turnin_code=3,any_quest_complete=True)
    assert bot._combine_nearby(snap,5).turnin_code==0
    assert bot._combine_nearby(replace(snap,low_durability=True),6).turnin_code==3
    assert bot._combine_nearby(snap,95).turnin_code==3
    assert bot._combine_nearby(replace(snap,turnin_code=6),6).turnin_code==6


def test_no_cross_gap_gain_or_mixed_rewards():
    _,s,_=camp()
    p=FieldYield()
    p.observe(replace(s,xp_pct=10),"scarlet",0,"SCAN",1,[])
    p.interrupt()
    p.observe(replace(s,xp_pct=30),"scarlet",0,"SCAN",50,[])
    p.observe(replace(s,xp_pct=40),"scarlet",0,"DIALOG",51,[dict(event="quest_reward")])
    assert p.totals["bars"]==10 and p.clock==1
    assert p.samples[p.key(s,"scarlet",0)].xp==0


def test_randomized_risk_and_cooling_never_choose_excluded_spot():
    rng=Random(204825)
    _,snap,_=camp()
    spots=HUNT_SPOTS["scarlet"]
    for _ in range(200):
        p=FieldYield()
        x,y=rng.choice(spots)
        snap=replace(snap,x=x+rng.uniform(-.1,.1),y=y+rng.uniform(-.1,.1))
        for t in range(rng.randrange(8)):
            p.danger(snap.zone_hash,rng.choice(spots),t,snap.level,True)
            p.view(p.key(snap,"scarlet",rng.randrange(5)),rng.randrange(360),False,t)
        allowed=rng.sample(range(5),rng.randint(1,4))
        assert p.choose(snap,"scarlet",spots,allowed,10) in allowed


def test_dry_spell_does_not_override_active_combat_or_new_drop():
    bot,snap,frame=camp()
    bot.step(snap,frame,1)
    bot.field_index=0
    plan=bot.yields
    for t in range(2,101):
        plan.observe(snap,"scarlet",0,"SCAN",t,[])
    plan.dry_kills=3
    step=bot._quest_field_step(snap,frame,101,1280,960)
    assert step.state=="QUEST_REROUTE" and bot.field_index!=0
    assert plan.dry_kills==0
    plan.dry_kills=2
    plan.observe(replace(snap,quest_remaining=9),"scarlet",1,"LOOT",102,
                 [dict(event="combat_xp_kill",count=1)])
    assert plan.dry_kills==0
    assert plan.samples[plan.key(snap,"scarlet",1)].progress==1


def test_movement_windows_separate_ui_turn_and_displacement():
    _,snap,_=camp()
    p=FieldYield()
    logs=[]
    for t in (1,2,3,4,5):
        p.movement(replace(snap,dialog_open=t==2),True,t==3,False,t,logs)
    assert len(logs)==1 and logs[0]["event"]=="unconfirmed_walk"
    assert p.totals["interrupted_panel"]==1 and p.totals["walk_windows"]==1
    p.movement(replace(snap,x=snap.x+.12),True,False,False,6,logs)
    assert p.totals["walk_windows"]==2 and p.totals["no_motion"]==1


def test_hourly_report_respects_level_rollover_and_observation_loss():
    _,snap,_=camp()
    p=FieldYield()
    logs=[]
    for t in range(31):
        p.observe(replace(snap,level=5 if t<15 else 6,xp_pct=99 if t<15 else 1),
                  "scarlet",0,"SCAN",t,logs)
    report=logs[-1]
    assert report["event"]=="level_efficiency"
    assert report["scan_s"]==30 and report["level_pct_per_hour"]==240


def test_tapped_messenger_is_never_an_opener():
    from tests.test_wow_repair_camp import plate
    bot,snap,frame=camp()
    snap=replace(snap,x=36.2,y=68.5,quest_key=57,quest_remaining=1,
                 target_is_quest=True,target_suitable=True,target_in_melee=True,
                 target_attackable=True,target_hp_pct=100,tapped_elsewhere=True)
    bot._plate_list=lambda *_:[plate(640)]
    step=bot.step(snap,frame,1)
    assert step.state!="ENGAGE" and all(c.key!="W" for c in step.commands)
