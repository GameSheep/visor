"""Live feedback protocol, capture timing and delayed game messages."""
from dataclasses import replace
from unittest.mock import Mock

import pytest

from scripts.wow_bot import _SampleGate, _settle_inputs, _emit_pc_batch
from tests.test_wow_repair_camp import camp, plate
from tests.test_wow_strip_geometry import CELL, STEP, _strip_frame, _paint_row, _encode_bits
from visor.games.wow_classic.lamp_state import decode_lamp_frame
from visor.protocol import Command


@pytest.mark.parametrize("robust", [False,True])
def test_feedback_row_is_optional_and_decodes_all_bits(robust):
    frame = _strip_frame(wide=True)
    _paint_row(frame,round(20+11*STEP),_encode_bits(181,8)+[False]*8,cell=CELL)
    assert decode_lamp_frame(frame,robust=robust).sample_seq is None
    values = [(182,8),(255,8),(139,8),(63,6),(2,2)]
    bits = [b for n,w in values for b in _encode_bits(n,w)]
    _paint_row(frame,round(20+12*STEP),bits,cell=CELL)
    s = decode_lamp_frame(frame,robust=robust)
    assert (s.sample_seq,s.target_seq,s.error_seq,s.error_kind)==(255,139,63,2)
    assert s.quest_key is not None


def test_skip_duplicates_reordering_and_missing_row_release_walk_once():
    bot,snap,_=camp()
    gate,emit,logger=_SampleGate(),Mock(),Mock()
    def accept(n,t):
        return gate.accept(replace(snap,sample_seq=n),t,bot,emit,logger)
    assert accept(None,0) and accept(255,1)
    bot.w_held=True
    assert not accept(255,1.1)
    assert not accept(254,1.3)
    assert bot.w_held
    assert not accept(None,1.5)
    assert not accept(255,2)
    emit.assert_called_once_with(Command(op="key_up",key="W"))
    assert not bot.w_held
    assert accept(0,2.2) and accept(2,2.4)
    assert not accept(1,2.6)
    assert accept(3,2.8)


def test_reload_rebases_only_after_a_second_advancing_sample():
    bot,snap,_=camp()
    gate=_SampleGate()
    assert [gate.accept(replace(snap,sample_seq=n),i,bot,Mock(),Mock())
            for i,n in enumerate((90,1,1,2,3))]==[True,False,False,True,True]


def test_settle_time_starts_after_real_emission_without_double_counting_hold():
    bot,_,_=camp()
    bot.next_action_at=10.6
    bot.turn_busy_until=10.5
    bot.turn_predicted_until=11
    bot.turn_commit_until=9
    commands=[Command(op="key_tap",key="LEFT",hold_ms=400)]
    assert _settle_inputs(bot,commands,10,10.7)==300
    assert bot.next_action_at==pytest.approx(10.9)
    assert bot.turn_busy_until==pytest.approx(10.8)
    assert bot.turn_predicted_until==pytest.approx(11.3)
    assert bot.turn_commit_until==9
    assert not _settle_inputs(bot,[],10,11)


def test_facing_lamp_does_not_create_a_second_backstep():
    bot,snap,frame=camp()
    target=replace(snap,combat=True,target_on_me=True,target_in_melee=True,
                   target_attackable=True,target_hp_pct=100,err_facing=True,
                   error_seq=63,error_kind=1,target_seq=5)
    bot._plate_list=lambda *_: [plate(640)]
    first=bot.step(target,frame,1)
    assert any(c.key=="RIGHT" for c in first.commands)
    assert not bot.step(target,frame,2).commands
    assert bot.combat_facing_errs==1
    again=bot.step(replace(target,error_seq=0),frame,2.4)
    assert any(c.key=="S" for c in again.commands)


def test_new_target_does_not_inherit_old_aim_or_error_even_at_same_hp():
    bot,snap,frame=camp()
    target=replace(snap,target_attackable=True,target_is_quest=True,target_seq=255,
                   target_in_melee=True,error_seq=3,error_kind=2)
    bot._plate_list=lambda *_: [plate(640)]
    assert bot.step(target,frame,1).state=="ENGAGE"
    bot.camp.corrections=3
    bot.combat_facing_errs=1
    assert bot.step(replace(target,target_seq=0),frame,5).state=="ENGAGE"
    assert bot.camp.strike_since==5 and bot.camp.corrections==0
    assert not bot.combat_facing_errs
    assert any(e["event"]=="target_changed" for e in bot.vision_events)


def test_overlap_latest_error_wins_and_new_range_event_rearms_without_dark_frame():
    bot,snap,frame=camp()
    bot._plate_list=lambda *_: [plate(640)]
    target=replace(snap,target_attackable=True,target_is_quest=True,target_seq=7,
                   target_in_melee=True,error_seq=12,error_kind=1)
    assert bot.step(target,frame,1).state=="ENGAGE"
    far=replace(target,target_in_melee=False,err_range=True,err_facing=True,
                error_kind=2,error_seq=13)
    assert bot.step(far,frame,1.7).commands[-1].key=="W"
    assert not bot.step(far,frame,2.1).commands
    assert bot.step(replace(far,error_seq=14,x=35.87),frame,2.5).commands[-1].key=="W"
    assert bot.camp.corrections==2


def test_combat_during_settle_releases_forward_then_defends_on_first_frame():
    bot,snap,frame=camp()
    bot.w_held=True
    bot.next_action_at=3
    bot.turn_busy_until=bot.turn_commit_until=3
    fight=replace(snap,combat=True,target_on_me=True)
    step=bot.step(fight,frame,1)
    assert step.state=="COMBAT" and step.commands[0]==Command(op="key_up",key="W")
    assert step.commands[1].key=="TAB" and not bot.w_held
    assert not bot.turn_busy_until and not bot.turn_commit_until
    assert 1 < bot.next_action_at < 3
    due=bot.next_action_at
    assert _settle_inputs(bot,step.commands[:1],1,1.25)==0
    assert not bot.step(fight,frame,1.01).commands and bot.next_action_at==due


def test_target_clear_before_credit_keeps_fingerprint_for_confirmed_kill(monkeypatch):
    bot,snap,frame=camp()
    remember=Mock()
    monkeypatch.setattr(bot.visual_memory,"remember_mob",remember)
    first=replace(snap,combat=True,target_on_me=True,target_in_melee=True,target_seq=9,
                  target_attackable=True,combat_credits=10)
    bot.step(first,frame,1)
    bot.combat_target_fp=(1,2,3)
    bot.step(replace(snap,target_attackable=False,target_seq=10,combat_credits=11),frame,3)
    assert remember.call_count==1 and remember.call_args.kwargs["killed"]


def test_failed_strip_prerequisite_cancels_walk_and_releases():
    bot,_,frame=camp()
    game,logger=Mock(),Mock()
    game.emit.side_effect=[RuntimeError("cursor"),RuntimeError("cursor"),None]
    res=Mock(state="SETUP",commands=[Command(op="mouse_click",x=20,y=20),
                                    Command(op="key_down",key="W")])
    bot.w_held=bot.setup_done=True
    receipt=_emit_pc_batch(game,logger,res,frame,bot)
    assert [c.args[0].op for c in game.emit.call_args_list]==["mouse_click","mouse_click","stop_all"]
    assert not bot.w_held and not bot.setup_done and receipt["skipped"]==1
    assert logger.write.call_args.kwargs["remaining"]==1


def test_focus_loss_on_retry_is_not_a_cursor_refusal():
    bot,_,frame=camp()
    game=Mock()
    game.emit.side_effect=[RuntimeError("cursor"),RuntimeError("window_inactive")]
    res=Mock(state="SCAN",commands=[Command(op="mouse_click",x=20,y=20),
                                   Command(op="key_down",key="W")])
    with pytest.raises(RuntimeError,match="window_inactive"):
        _emit_pc_batch(game,Mock(),res,frame,bot)
    assert game.emit.call_count==2
