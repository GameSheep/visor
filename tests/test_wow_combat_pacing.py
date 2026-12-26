"""Recovery and single-pull regressions in the vision-first quest loop."""
from dataclasses import replace

import pytest

from tests.test_wow_ghost_recovery import clicked
from tests.test_wow_repair_camp import camp, plate
from tests.test_wow_strip_geometry import CELL, STEP, _strip_frame, _paint_row, _encode_bits
from visor.games.wow_classic.lamp_state import CommandCell, decode_lamp_frame


@pytest.mark.parametrize("mana", [True, False])
def test_power_type_not_derived_from_power_percentage(mana):
    frame = _strip_frame(wide=True)
    bits = _encode_bits(181,8)+[False]*5+[True,mana,True]
    _paint_row(frame, int(round(20+11*STEP)), bits, cell=CELL)
    for robust in (False,True):
        snap = decode_lamp_frame(frame, robust=robust)
        assert snap.uses_mana is mana and snap.consuming


def test_rage_is_not_mana():
    bot,snap,frame=camp()
    step=bot.step(replace(snap, uses_mana=False, power_pct=0),frame,1)
    assert step.state=="SCAN" and not bot.pacing.sitting


def test_stop_sit_drink_once_and_stand_before_next_pull():
    bot,snap,frame=camp()
    snap=replace(snap, uses_mana=True, power_pct=42, hp_pct=100)
    bot.w_held=True
    assert [c.op for c in bot.step(snap,frame,1).commands]==["key_up"]
    assert clicked(bot.step(snap,frame,1.3),snap,CommandCell.SIT)
    assert clicked(bot.step(snap,frame,2),snap,CommandCell.DRINK)
    for t in (3,7,9):
        step=bot.step(replace(snap,power_pct=65),frame,t)
        assert step.state=="REST" and not step.commands
    ready=replace(snap,power_pct=86)
    assert clicked(bot.step(ready,frame,11),snap,CommandCell.STAND)
    assert bot.step(ready,frame,12).state=="SCAN"


def test_ambush_interrupts_eating_without_waiting():
    bot,snap,frame=camp()
    snap=replace(snap,uses_mana=False,hp_pct=60)
    assert clicked(bot.step(snap,frame,1),snap,CommandCell.SIT)
    assert clicked(bot.step(snap,frame,1.6),snap,CommandCell.EAT)
    step=bot.step(replace(snap,combat=True,target_on_me=True,target_attackable=True,
                          target_in_melee=True),frame,1.7)
    assert step.state=="COMBAT" and clicked(step,snap,CommandCell.STAND)
    assert not bot.pacing.sitting and not bot.resting


def test_recent_expensive_fight_raises_mana_reserve():
    bot,snap,frame=camp()
    snap=replace(snap,uses_mana=True,power_pct=100)
    bot.step(snap,frame,1)
    bot.step(replace(snap,combat=True,power_pct=40),frame,2)
    bot.step(replace(snap,power_pct=60),frame,3)
    assert bot.pacing.costs[-1]==(0,60)
    assert bot.step(replace(snap,power_pct=65),frame,8).state=="REST"


def test_confirmed_pull_faces_enemy_and_returns_to_approach(monkeypatch):
    bot,snap,frame=camp()
    monkeypatch.setattr(bot,"_heading",lambda *_:90)
    monkeypatch.setattr(bot,"_plate_list",lambda *_:[plate(640)])
    mob=replace(snap,uses_mana=False,hover_is_target=True,hover_quest_enemy=True,
                hover_suitable=True,target_is_quest=True,target_attackable=True)
    bot.step(mob,frame,1)
    assert bot.step(mob,frame,1.5).commands[-1].key=="W"
    aggro=replace(mob,combat=True,target_on_me=True,x=36.02,target_in_melee=True)
    for t,x in [(3,36.02),(4,35.97),(5,35.92)]:
        step=bot.step(replace(aggro,x=x),frame,t)
        assert step.state=="COMBAT" and any(c.key=="S" for c in step.commands)
        assert not any(c.key=="W" for c in step.commands)
    step=bot.step(replace(aggro,x=35.88),frame,6)
    assert not any(c.key in ("S","W") for c in step.commands)


def test_pull_aborts_on_collision_and_never_uses_stale_clear(monkeypatch):
    bot,snap,frame=camp()
    monkeypatch.setattr(bot,"_heading",lambda *_:90)
    bot.pacing.mark_origin(snap,1,0)
    mob=replace(snap,x=36,combat=True,target_on_me=True,target_attackable=True,target_in_melee=True)
    for t in (2,3):
        assert any(c.key=="S" for c in bot.step(mob,frame,t).commands)
    assert not any(c.key=="S" for c in bot.step(mob,frame,4).commands)
    pace=bot.pacing
    pace.observe(snap,1,5)
    pace.mark_clear(snap,1,5,0)
    pace.observe(mob,1,40)
    assert pace.retreat(mob,40,90,bot.grid) is None


def test_recent_clear_is_only_used_behind_and_without_a_wall(monkeypatch):
    bot,snap,frame=camp()
    pace=bot.pacing
    pace.mark_clear(snap,1,1,0)
    mob=replace(snap,x=36,combat=True,target_on_me=True)
    pace.observe(mob,1,4)
    assert pace.retreat(mob,4,270,bot.grid) is None
    monkeypatch.setattr(bot.grid,"line_has_obstacle",lambda *_:True)
    assert pace.retreat(mob,4,90,bot.grid) is None
    monkeypatch.setattr(bot.grid,"line_has_obstacle",lambda *_:False)
    assert pace.retreat(mob,4,90,bot.grid)[1]=="kill"
