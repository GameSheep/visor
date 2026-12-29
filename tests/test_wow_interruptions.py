"""Boundaries between asynchronous advice, combat and client dialogs."""
from dataclasses import replace
from unittest.mock import Mock

import pytest

from tests.test_wow_repair_camp import camp
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.experience_coach import VisualObjective, ProgressAnomaly
from visor.games.wow_classic.nav_graph import NavGraph
from visor.protocol import Command


def plain():
    _,snap,frame=camp()
    bot=CleanBot(NavGraph(),mode="grind",target_level=99)
    bot.setup_done=True
    return bot,replace(snap,low_durability=False,turnin_code=0),frame


def start_escape():
    from tests.test_wow_repeat_failures import proposal

    bot, snap, frame = plain()
    snap = replace(snap, sample_seq=255, quest_remaining=4, target_seq=7)
    recipe, anomaly = proposal(snap, "escape")
    recipe.plan_args["keys"] = [["E", 200], ["W", 300]]
    first = bot._activate_experience_recipe(recipe, anomaly, snap, 1, 1280, 960, replayed=False)
    assert [cmd.key for cmd in first.commands] == ["E"]
    return bot, snap, frame, recipe


@pytest.mark.parametrize("change,now", [
    (dict(zone_hash=999), 2), (dict(quest_key=57), 2), (dict(quest_remaining=3), 2),
    (dict(target_seq=8), 2), ({}, 3), ({}, 60),
])
def test_partial_recovery_cannot_continue_or_claim_progress(change, now):
    bot, snap, frame, recipe = start_escape()
    current = replace(snap, sample_seq=0, **change)
    assert bot._tick_experience_coach(current, frame, now, 1280, 960) is None
    assert not bot.coach_exec_queue and bot.coach_active_recipe is bot.coach_baseline is None
    assert bot.vision_events[-1] == dict(event="coach_cancelled", remaining=1,
                                        reason="context_changed" if change else "macro_expired")
    bot._verify_active_experience(replace(current, xp_pct=current.xp_pct + 1), 70)
    assert recipe.wins == recipe.fails == 0


def test_macro_requires_new_sample_and_accepts_wraparound():
    bot, snap, frame, _ = start_escape()
    for seq in (255, 254, None):
        wait = bot._tick_experience_coach(replace(snap, sample_seq=seq), frame, 1.5, 1280, 960)
        assert wait.state == "COACH_WAIT" and not wait.commands
    step = bot._tick_experience_coach(replace(snap, sample_seq=0), frame, 1.6, 1280, 960)
    assert [cmd.key for cmd in step.commands] == ["W"]
    assert not bot.coach_exec_queue


def test_verification_deadline_does_not_score_unfinished_macro():
    bot, snap, _, recipe = start_escape()
    bot._verify_active_experience(replace(snap, xp_pct=snap.xp_pct + 1), 22)
    assert not bot.coach_exec_queue and recipe.wins == recipe.fails == 0


@pytest.mark.parametrize("heading,expiry,expected", [
    (100,20,"discarded_stale_turn"),(0,1,"expired"),(0,20,"adopted_detour")])
def test_scout_must_be_adopted_before_learning(monkeypatch,heading,expiry,expected):
    bot,snap,frame=plain()
    bot.next_action_at=5
    obj=VisualObjective("x","avoid_terrain","slope","vlm",32,65,45,12,created_at=.1,
                        expires_at=expiry,source_heading_deg=0,source_frame_fp=(1,2,3))
    bot.coach._pending_objective=obj
    bot.coach._pending_scout_report=dict(event="vlm_scout")
    monkeypatch.setattr(bot,"_heading",lambda *_:heading)
    scene,mark=Mock(),Mock()
    monkeypatch.setattr(bot.visual_memory,"remember_scene",scene)
    monkeypatch.setattr(bot.passmap,"mark",mark)
    bot.step(snap,frame,2)
    assert bot.coach.poll_scout_result()==(None,None)
    assert any(e.get("action")==expected for e in bot.vision_events)
    assert scene.call_count==int(expected=="adopted_detour")
    assert mark.call_count==2*int(expected=="adopted_detour")


def test_reward_received_on_wait_tick_survives_until_dialog_close():
    bot,snap,frame=plain()
    opening=replace(snap,mode=2,turnin_code=4,reward_seq=5,any_quest_complete=True)
    bot.quest_clicked_sig=(32.,65.,90.,100,200)
    assert bot.step(opening,frame,1).state=="DIALOG"
    paid=replace(opening,mode=0,reward_seq=6,reward_npc=2,reward_code=4,turnin_code=0)
    assert bot.step(paid,frame,1.1).state=="WAIT"
    bot.step(paid,frame,2)
    assert not bot.quest_blacklist and not bot.quest_screen_rejects
    assert bot.quest_dialog_before is None and bot.quest_stay_until>2


def test_loot_dialog_budget_does_not_close_next_quest():
    bot,snap,frame=plain()
    for i in range(6):
        bot.step(replace(snap,mode=1),frame,1+i*.6)
    assert bot.dialog_repeats==6
    step=bot.step(replace(snap,mode=2),frame,5)
    assert bot.dialog_repeats==1 and "交付" in step.reason
    bot.step(snap,frame,5.1)
    bot.step(replace(snap,mode=2),frame,6)
    assert bot.dialog_repeats==1


def test_combat_preempts_ui_setup_and_cancels_partial_movement():
    bot,snap,frame=plain()
    bot.setup_done=False
    bot.coach_exec_queue=[Command(op="key_tap",key="W",hold_ms=400)]
    mob=replace(snap,combat=True,target_attackable=True,target_on_me=True,
                target_in_melee=True,mode=1,service_panel=True)
    assert bot.step(mob,frame,1).state=="COMBAT"
    assert not bot.coach_exec_queue and not bot.setup_done


@pytest.mark.parametrize("late,moved",[(True,False),(False,True)])
def test_discard_recovery_if_position_changed_or_too_old(monkeypatch,late,moved):
    bot,snap,frame=plain()
    bot.coach_pending_anomaly=ProgressAnomaly("SMALL_AREA_STUCK",snap.zone_hash,
        snap.x,snap.y,snap.level,snap.xp_pct,snap.quest_count,0,[],"",1)
    bot.coach_wait_started_at=1
    monkeypatch.setattr(bot.coach,"poll_ready",lambda:object())
    monkeypatch.setattr(bot.progress_monitor,"observe",lambda **kw:None)
    step=bot.step(replace(snap,x=snap.x+int(moved)),frame,17 if late else 3)
    assert step.state not in ("COACH","COACH_WAIT")
    assert any(e["event"]=="coach_cancelled" for e in bot.vision_events)


@pytest.mark.parametrize("credit",[False,True])
def test_exit_combat_waits_for_delayed_credit_and_skips_empty_sweep(credit):
    bot,snap,frame=camp()
    end=replace(snap,combat_credits=4,target_dead=False,hover_corpse=False)
    bot.step(replace(end,combat=True,target_attackable=True,target_in_melee=True,
                     target_on_me=True),frame,1)
    assert bot.step(end,frame,3).state=="WAIT"
    step=bot.step(replace(end,combat_credits=4+int(credit)),frame,3.4 if credit else 4)
    assert (step.state=="LOOT")==credit
    assert bool(bot.post_kill_sweep_until)==credit


@pytest.mark.parametrize("changed",[True,False])
def test_cached_recovery_waits_for_current_turn_and_rechecks_quest(monkeypatch,changed):
    bot,snap,frame=plain()
    anomaly=ProgressAnomaly("SMALL_AREA_STUCK",snap.zone_hash,snap.x,snap.y,
                            snap.level,snap.xp_pct,snap.quest_count,0,[],"",1)
    monkeypatch.setattr(bot.progress_monitor,"observe",Mock(side_effect=[anomaly,None]))
    monkeypatch.setattr(bot.experiences,"lookup",Mock(return_value=object()))
    activate=Mock(return_value="executed")
    monkeypatch.setattr(bot,"_activate_experience_recipe",activate)
    bot.next_action_at=2
    bot.w_held=True
    step=bot._tick_experience_coach(snap,frame,1,1280,960)
    assert step.state=="COACH_WAIT" and step.commands==[Command(op="key_up",key="W")]
    assert not activate.called
    current=replace(snap,quest_key=57) if changed else snap
    bot._tick_experience_coach(current,frame,2.1,1280,960)
    assert activate.called==bool(not changed)
    assert bot.coach_cached_pending is None


def test_merchant_blocks_combat_close_it_without_selling():
    bot,snap,frame=plain()
    blocked=replace(snap,combat=True,service_panel=True,ready=False)
    step=bot.step(blocked,frame,5)
    assert [cmd.key for cmd in step.commands]==["ESC"]
    assert bot.step(replace(snap,combat=True,ready=True),frame,6).state=="COMBAT"


def test_space_freed_expires_bag_lock_early():
    bot,snap,frame=camp()
    bot.bag_full_until=120
    bot.step(replace(snap,free_bag_slots=1),frame,2)
    assert not bot.bag_full_until
