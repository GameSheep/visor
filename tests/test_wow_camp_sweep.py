"""15:28 armband run. The pull site and corpse were seven yards apart."""
from dataclasses import replace
import math

from tests.test_wow_repair_camp import camp, plate
from visor.games.wow_classic.quest_navigation import CampSweep
from visor.games.wow_classic.tirisfal_route import TIRISFAL_YARDS_PER_UNIT as SCALE

CONTACT = (36.09,68.64)
KILL = (36.,68.45)
START = (35.95,68.4)


def after_kill(monkeypatch, credit=1):
    bot,snap,frame=camp()
    bars=[]
    monkeypatch.setattr(bot,"_plate_list",lambda *_:bars)
    monkeypatch.setattr(bot,"_heading",lambda *_:150.7)
    snap=replace(snap,x=START[0],y=START[1],uses_mana=False,combat_credits=0)
    bot.step(snap,frame,1)
    bot.camp.approach_start=START
    mob=replace(snap,x=CONTACT[0],y=CONTACT[1],combat=True,target_on_me=True,
                target_is_quest=True,target_attackable=True,target_in_melee=True)
    bot.step(mob,frame,3)
    end=replace(snap,x=KILL[0],y=KILL[1],combat_credits=credit,hp_pct=88)
    bot.step(end,frame,18)
    assert bot.step(end,frame,22).state=="REST"
    ready=replace(end,hp_pct=100)
    bot.step(ready,frame,24)
    return bot,ready,frame,bars


def test_revisit_contact_after_rest_even_without_an_armband(monkeypatch):
    bot,snap,frame,_=after_kill(monkeypatch)
    assert bot.sweep.goals[0]==("return",CONTACT)
    step=bot.step(snap,frame,25)
    assert bot.quest_route[0].tag=="sweep_return"
    assert [(c.key,c.hold_ms) for c in step.commands]==[("W",430)]
    x,y=KILL
    heading=150.7
    monkeypatch.setattr(bot,"_heading",lambda *_:heading)
    for i in range(1,10):
        for cmd in step.commands:
            if cmd.key=="W":
                assert cmd.op=="key_tap"
                x+=math.sin(math.radians(heading))*7*cmd.hold_ms/1000/SCALE[0]
                y-=math.cos(math.radians(heading))*7*cmd.hold_ms/1000/SCALE[1]
            if cmd.key in ("RIGHT","LEFT"):
                heading=(heading+(1 if cmd.key=="RIGHT" else -1)*.18*cmd.hold_ms)%360
        step=bot.step(replace(snap,x=round(x,2),y=round(y,2)),frame,25+i*.7)
    assert x>CONTACT[0] and y>CONTACT[1]


def test_visible_target_interrupts_advance_then_patrol_cancels_it(monkeypatch):
    bot,snap,frame,bars=after_kill(monkeypatch)
    bars.append(plate(640))
    assert bot.step(snap,frame,25).commands[-1].key=="TAB"
    bars.append(plate(700))
    step=bot.step(snap,frame,26)
    assert not bot.sweep.goals and not step.commands and not bot.w_held


def test_stuck_and_unconfirmed_combat_never_unlock_deeper_route(monkeypatch):
    bot,snap,frame,_=after_kill(monkeypatch,credit=0)
    assert not bot.sweep.goals
    bot,snap,frame,_=after_kill(monkeypatch)
    for t in (25,26,27):
        step=bot.step(snap,frame,t)
    assert not bot.sweep.goals and not any(c.key=="W" for c in step.commands)


def test_temporary_sweep_expires_and_new_kill_avoids_recent_sites():
    sweep=CampSweep(contact=(CONTACT,START))
    sweep.begin(KILL,10)
    assert len(sweep.goals)==4
    first=sweep.goals[1][1]
    sweep.finish_leg(first,15)
    sweep.contact=(CONTACT,START)
    sweep.begin(KILL,20)
    assert first not in [p for _,p in sweep.goals]
    assert sweep.active(KILL,69) and not sweep.active(KILL,70)


def test_pack_beyond_old_boundary_does_not_force_exit_during_tab(monkeypatch):
    bot, snap, frame, bars = after_kill(monkeypatch)
    snap = replace(snap, x=36.31, y=68.50)
    bot.sweep.goals = [("probe", (36.31, 68.52))]
    bars.extend([plate(557, 125), dict(plate(803, 125), dim=True)])
    bot.step(snap, frame, 25)
    assert not bot.sweep.goals
    assert bot.step(snap, frame, 26).commands[-1].key == "Q"
    bars[:] = [plate(640)]
    assert bot.step(snap, frame, 27).commands[-1].key == "TAB"
    selected = replace(snap, target_is_quest=True, target_attackable=True)
    assert bot.step(selected, frame, 27.4).commands[-1].key == "W"
