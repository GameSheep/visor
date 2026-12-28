"""Regression cases for the 10:33 Deathknell spider run."""
import math
from dataclasses import replace

import pytest

from tests.test_wow_quest_plan import scenario, _draw_minimap_arrow
from visor.games.wow_classic.lamp_state import CommandCell
from visor.games.wow_classic.tirisfal_route import TIRISFAL_YARDS_PER_UNIT as SCALE


def ghost():
    bot, snap, frame = scenario()
    return bot, replace(snap, x=28.40, y=62.12, quest_key=106, objective_kill=True,
                        player_ghost=True, ready=False, hp_pct=0, has_corpse_coords=True,
                        corpse_x=26.98, corpse_y=59.63, target_attackable=False), frame


def clicked(step, snap, cell):
    return any(c.op == "mouse_click" and (c.x,c.y) == snap.cell(cell) for c in step.commands)


@pytest.mark.parametrize("start", [(31.09,64.88), (28.40,62.12), (27.4,63.1)])
def test_ghost_bypasses_cliff_from_graveyard_and_restarts(start):
    bot,snap,frame = ghost()
    x,y = start
    heading, held, now = 280, False, 1
    crossed = False
    for _ in range(500):
        _draw_minimap_arrow(frame, heading)
        step = bot.step(replace(snap,x=round(x,2),y=round(y,2)),frame,now)
        assert step.state in ("CORPSE_RUN", "WAIT")
        if clicked(step,snap,CommandCell.RELEASE_OR_REZ):
            assert crossed and not bot.w_held
            break
        dt = .2
        for c in step.commands:
            if c.key == "W":
                held = c.op=="key_down"
            elif c.key in ("RIGHT","LEFT"):
                assert not held
                heading = (heading + (1 if c.key=="RIGHT" else -1)*180*c.hold_ms/1000)%360
                dt += c.hold_ms/1000
        if held:
            nx = x + math.sin(math.radians(heading))*9*dt/SCALE[0]
            ny = y - math.cos(math.radians(heading))*9*dt/SCALE[1]
            if y>=62.0>ny:
                if nx<28.85:
                    ny = 62.0
                else:
                    crossed=True
            x,y = nx,ny
        now += dt
    else:
        pytest.fail(f"failed to retrieve corpse at {x},{y}, {step.reason}")
    alive = replace(snap,player_ghost=False,ready=True,hp_pct=50,x=x,y=y)
    bot.step(alive,frame,now+3)
    assert not bot.was_dead_or_ghost and not bot.quest_route and bot.resting


def test_frozen_ghost_stops_and_recovers_when_moved():
    bot,snap,frame = ghost()
    events = []
    for t in range(1,65):
        step=bot.step(snap,frame,t)
        events.extend(e["event"] for e in bot.vision_events)
        if t>40:
            assert not step.commands and not bot.w_held
    assert events.count("corpse_stalled")==1 and events.count("corpse_bypass")==4
    bot.step(replace(snap,x=28.9),frame,66)
    assert bot.ghost_progress.paused is None


def test_unanswered_rez_does_not_spam_forever():
    bot,snap,frame = ghost()
    snap=replace(snap,x=27,y=59.64)
    steps=[bot.step(snap,frame,t) for t in range(1,40)]
    assert [t for t,step in enumerate(steps,1) if clicked(step,snap,CommandCell.RELEASE_OR_REZ)] == [1,3]
    assert bot.last_diag["effects"]["resurrect"]["blocked"]
    assert not steps[-1].commands


def test_combat_reacquires_actual_attacker_instead_of_chasing_full_hp_target():
    bot,snap,frame = scenario()
    snap=replace(snap,combat=True,hp_pct=100,target_on_me=False,target_in_melee=False,
                 target_is_quest=True,auto_attack=False,target_hp_pct=100)
    bot.step(snap,frame,1)
    step=bot.step(replace(snap,hp_pct=98),frame,3)
    assert step.commands[-1].key=="TAB"
    assert not clicked(step,snap,CommandCell.STRIKE) and not bot.w_held
    step=bot.step(replace(snap,hp_pct=97,target_on_me=True,target_in_melee=True,
                          target_is_quest=False),frame,4)
    assert bot.defense_tries==0 and not any(c.key=="TAB" for c in step.commands)


def test_ghost_status_reports_real_goal_and_last_observable_xp():
    from scripts.wow_bot import _format_status_line
    from tools.wow_run_report import session_stats
    bot,snap,frame = ghost()
    step=bot.step(snap,frame,1)
    summary=replace(snap,xp_pct=0).to_summary()
    message=_format_status_line(step,summary,bot)
    assert "跑尸复活" in message and "灵魂状态" in message
    assert 95 < bot.last_diag["plan"]["distance_yd"] < 102
    stats=session_stats([dict(event="step", snap=dict(summary, ghost=False, xp=32)),
                         dict(event="step", snap=summary)])
    assert stats["xp"]==(32,32)


def test_missing_corpse_and_unanswered_release_are_bounded():
    bot,snap,frame = ghost()
    unknown=replace(snap,has_corpse_coords=False,corpse_x=0,corpse_y=0)
    assert not bot.step(unknown,frame,1).commands
    assert bot.step(snap,frame,2).state == "CORPSE_RUN"
    bot,snap,frame=ghost()
    dead=replace(snap,player_dead=True,player_ghost=False,has_corpse_coords=False)
    assert sum(clicked(bot.step(dead,frame,t),dead,CommandCell.RELEASE_OR_REZ)
               for t in range(1,30)) == 4


def test_spider_melee_without_damage_adjusts_only_once():
    bot,snap,frame=scenario()
    snap=replace(snap, x=28.9,y=59.5, quest_key=106,objective_stage2=False,objective_kill=True,
                 target_is_quest=True,target_in_melee=True,auto_attack=False,strike_seq=1)
    bot.step(snap,frame,1)
    steps=[bot.step(replace(snap,strike_seq=2),frame,t) for t in [2,3.2,3.6,4.1,5.2]]
    assert sum(c.key=="W" and c.op=="key_tap" for step in steps for c in step.commands)==1
    assert steps[-1].state=="QUEST_REROUTE"


@pytest.mark.parametrize("start", [(31.09,64.88), (32.99,65.45), (33.06,65.27)])
def test_east_wall_requires_southward_clearance_before_turning(start):
    bot,snap,frame=ghost()
    snap=replace(snap,corpse_x=37.34,corpse_y=67.74)
    x,y=start
    heading,held,now=114,False,1
    crossed=False
    for _ in range(500):
        _draw_minimap_arrow(frame,heading)
        step=bot.step(replace(snap,x=round(x,2),y=round(y,2)),frame,now)
        if clicked(step,snap,CommandCell.RELEASE_OR_REZ):
            assert crossed and "deathknell_east" in bot.grid.passages
            break
        dt=.2
        for c in step.commands:
            if c.key=="W":
                held=c.op=="key_down"
            elif c.key in ("RIGHT","LEFT"):
                assert not held
                heading=(heading+(1 if c.key=="RIGHT" else -1)*180*c.hold_ms/1000)%360
                dt+=c.hold_ms/1000
        if held:
            nx=x+math.sin(math.radians(heading))*9*dt/SCALE[0]
            ny=y-math.cos(math.radians(heading))*9*dt/SCALE[1]
            if x<=33.06<nx:
                assert ny>=65.99, (nx,ny)
                crossed=True
            x,y=nx,ny
        now+=dt
    else:
        pytest.fail(f"east gate failed at {x},{y}, {step.reason}")
