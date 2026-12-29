"""Task identity is durable. Commands, screen positions and routes are disposable."""
from dataclasses import replace
import json
import time

import pytest

from tests.test_wow_box_search import boxes, click
from tests.test_wow_ghost_recovery import clicked
from tests.test_wow_repair_camp import camp
from tests.test_wow_strategy_decisions import scenario
from visor.games.wow_classic.lamp_state import CommandCell
from visor.games.wow_classic.quest_actions import Trial, View, _effect
from visor.games.wow_classic.quest_state import QuestState


def test_combat_death_ghost_then_incomplete_strip_resumes_original_task():
    bot, s, frame = scenario()
    saved = bot.quest_state.goal
    original = bot.continuity.active
    slot = bot.field_index
    assert original == "32560/9" and saved.remaining == 2
    reasons = []
    for t, expected, fields in (
        (3, "COMBAT", dict(combat=True, target_on_me=True, quest_key=24, quest_remaining=6)),
        (4, "COMBAT", dict(combat=True, quest_remaining=0, turnin_code=6)),
        (5, "DEAD", dict(player_dead=True, quest_key=0, quest_remaining=0, turnin_code=6)),
        (7, "CORPSE_RUN", dict(player_ghost=True, quest_key=0, quest_remaining=0)),
    ):
        if t == 5:
            bot.loot_click_pos = bot.combat_kill_screen_xy = (342, 291)
            bot.loot_probe_pts = [(300, 420)]
            bot.coach_exec_queue = [object()]
        step = bot.step(replace(s, **fields), frame, t)
        assert step.state == expected
        reasons.extend(e["reason"] for e in bot.vision_events if e["event"] == "quest_suspended")
        assert bot.quest_state.goal == saved and bot.plan_key == 9
        assert bot.continuity.active == original and bot.continuity.paused
        assert bot.continuity.tasks[original].slot == slot
        assert bot.work_order is None and not bot.active_turnin
        assert not any(e["event"] in ("field_credit", "order_complete") for e in bot.outcome_events)
    assert reasons == ["combat", "death", "ghost"]
    assert not bot.coach_exec_queue and bot.loot_probe_pts is None
    assert bot.combat_kill_screen_xy is bot.loot_click_pos is None

    bot.next_action_at, bot.w_held = 20, True
    missing = replace(s, quest_strip_present=False, quest_key=None, quest_remaining=None, mission_code=0)
    step = bot.step(missing, frame, 9)
    assert step.state == "SETUP"
    assert (step.commands[0].op, step.commands[0].key) == ("key_up", "W")
    assert bot.quest_state.waiting == "missing_evidence" and bot.work_order is None
    assert bot.quest_state.goal == saved
    events = []
    for t in (12, 16):
        step = bot.step(s, frame, t)
        events.extend(e for e in bot.vision_events if e["event"] == "quest_reconciled")
    assert len(events) == 1 and events[0]["reasons"] == reasons
    assert events[0]["result"] == "same_goal"
    assert bot.work_order.owner == ("task", 9, False, False)
    assert bot.continuity.active == original and not bot.continuity.paused
    assert bot.field_index is not None and bot.field_index != slot
    assert step.state == "QUEST_HUB" and any(c.key == "W" for c in step.commands)


def test_combat_preserves_pickup_intent_without_replaying_the_click(monkeypatch):
    bot, s, frame = boxes(monkeypatch)
    click(bot, s, frame)
    assert bot.box_search.pickup
    bot.step(replace(s, combat=True, turnin_code=4, quest_remaining=0), frame, 2)
    assert not bot.box_search.pickup and not bot.grid.box_sightings
    assert bot.quest_state.goal.key == 24 and not bot.active_turnin
    assert any(e.get("result") == "interrupted" for e in bot.vision_events)
    result = bot.step(replace(s, object_needed=True, quest_remaining=4), frame, 4)
    assert bot.quest_state.resume["result"] == "progress"
    assert bot.field_type == "boxes" and bot.quest_state.goal.remaining == 4
    assert not any(c.op == "mouse_click" and (c.x, c.y) == (340, 420) for c in result.commands)


def test_reselect_requires_two_new_samples_and_a_confirmed_switch():
    bot, s, frame = scenario()
    bot.interrupt_observation()
    other = replace(s, quest_key=69, alternate_key=9, objective_kill=True)
    selected = []
    for t, seq in enumerate((255, 255, 254, 255, 0, 1), 3):
        step = bot.step(replace(other, sample_seq=seq), frame, t)
        if clicked(step, other, CommandCell.SWITCH_OBJECTIVE):
            selected.append(seq)
        assert bot.plan_key == 9 and bot.work_order is None
    assert selected == [0]
    bot.step(replace(s, sample_seq=2, quest_remaining=1), frame, 10)
    assert bot.quest_state.resume["result"] == "progress"
    assert bot.quest_state.goal.remaining == 1
    assert bot.work_order.owner == ("task", 9, False, False)


def test_reselection_honors_addon_cooldown_and_only_retries_once():
    bot, s, frame = scenario()
    bot.quest_select_after = 12.2
    bot.yields.pending = (69, 4)
    bot.step(replace(s, combat=True), frame, 3)
    assert bot.yields.pending is None
    other = replace(s, quest_key=69, alternate_key=9, objective_kill=True)
    clicks = []
    for seq, t in enumerate((4, 5, 8, 12, 13, 14, 22, 23, 24, 25, 36, 48)):
        step = bot.step(replace(other, sample_seq=seq), frame, t)
        if clicked(step, other, CommandCell.SWITCH_OBJECTIVE):
            clicks.append(t)
        assert bot.work_order is None
    assert clicks == [13, 24]
    bot.step(replace(s, sample_seq=12), frame, 50)
    assert bot.quest_state.resume["result"] == "same_goal" and bot.quest_reselect_attempts == 0


def test_switch_action_requires_the_offered_task_and_an_uninterrupted_observation():
    bot, s, _ = scenario()
    trial = Trial("1.0", bot._cell(s, CommandCell.SWITCH_OBJECTIVE), "switch", View(1, 1., s, None), 1.1)
    other = View(2, 1.2, replace(s, quest_key=24), None)
    assert _effect(trial, other) is False
    target = View(2, 1.2, replace(s, quest_key=s.alternate_key), None)
    assert _effect(trial, target) is True
    interrupted = replace(target, snap=replace(target.snap, combat=True))
    assert trial.invalidated_by(interrupted) == "interrupted"


def test_new_map_relocates_without_reusing_hunt_slot_or_route():
    bot, s, frame = scenario()
    bot.step(replace(s, combat=True), frame, 3)
    bot.quest_route.append(object())
    bot.local_subpath.append((11., 22.))
    bot.step(replace(s, zone_hash=1, x=42., y=60.), frame, 5)
    assert bot.quest_state.resume["relocated"] and bot.quest_state.goal.zone == 1
    assert bot.quest_state.goal.key == 9 and bot.field_index is None
    assert (11., 22.) not in bot.local_subpath
    assert not any(e.get("retained") for e in bot.vision_events)


def test_more_quests_or_more_remaining_do_not_imply_completion():
    bot, s, frame = scenario()
    bot.interrupt_observation()
    for t in (3, 4):
        bot.step(replace(s, quest_key=24, quest_count=4), frame, t)
    assert bot.quest_state.waiting == "identity_conflict"
    bot.step(replace(s, quest_remaining=4), frame, 5)
    assert bot.quest_state.resume["result"] == "recount"
    assert bot.quest_state.goal.remaining == 4 and bot.plan_key == 9
    assert not any(e["event"] == "field_credit" for e in bot.outcome_events)


def test_missing_count_and_unrelated_dialog_cannot_advance_or_redirect_task():
    bot, s, frame = scenario()
    bot.interrupt_observation()
    before = bot.quest_state.goal
    for t, changed in enumerate((
        dict(quest_remaining=0, xp_pct=85, combat_credits=2),
        dict(quest_remaining=None),
        dict(quest_key=24, turnin_code=4),
        dict(quest_key=24, turnin_code=4),
    ), 3):
        step = bot.step(replace(s, mode=2, dialog_open=True, **changed), frame, t)
        assert step.state == "QUEST_WAIT" and not any(c.op == "mouse_click" for c in step.commands)
        assert bot.quest_state.goal == before and not bot.active_turnin
        assert bot.work_order is None
    assert bot.quest_state.waiting == "identity_conflict"
    for t in (7, 8):
        bot.step(replace(s, quest_key=24, alternate_key=69, quest_count=2), frame, t)
    assert bot.quest_state.resume["result"] == "replaced" and bot.plan_key == 24


def test_live_completion_after_combat_goes_to_matching_receiver():
    bot, s, frame = scenario()
    bot.step(replace(s, combat=True), frame, 3)
    bot.step(replace(s, turnin_code=6, any_quest_complete=True, quest_key=69), frame, 4)
    assert bot.quest_state.resume["result"] == "delivery"
    assert bot.quest_phase == "turnin" and bot.quest_state.goal.turnin == 6
    assert bot.work_order.owner == ("delivery", 6)
    assert "32560/9" not in bot.continuity.tasks


def test_reward_pulse_during_combat_outlives_the_old_dialog():
    bot, s, frame = camp()
    delivery = replace(s, turnin_code=4, reward_seq=255, any_quest_complete=True)
    bot.step(delivery, frame, 1)
    assert bot.quest_state.goal.turnin == 4
    bot.step(replace(delivery, combat=True, reward_seq=0, reward_code=4, reward_npc=2), frame, 2)
    assert bot.quest_state.goal.rewarded
    for t in (4, 5):
        step = bot.step(replace(delivery, mode=2, dialog_open=True, reward_seq=0), frame, t)
        assert bot.quest_state.waiting == "reward_pending_refresh"
        assert not any(c.op == "mouse_click" for c in step.commands)
        assert bot.work_order is None
    bot.step(replace(s, turnin_code=0, any_quest_complete=False, reward_seq=0), frame, 6)
    assert bot.quest_state.resume["result"] == "rewarded"
    assert bot.quest_state.goal.key == 9 and not bot.quest_state.goal.rewarded


@pytest.mark.parametrize("wrong", [dict(reward_npc=3), dict(reward_code=5), dict(reward_seq=0),
                                   dict(player_ghost=True), dict(player_dead=True)])
def test_reward_requires_live_serial_receiver_and_code(wrong):
    bot, s, frame = camp()
    bot.step(replace(s, turnin_code=4, reward_seq=12), frame, 1)
    state = bot.quest_state
    pulse = replace(s, combat=True, reward_seq=13, reward_code=4, reward_npc=2)
    assert not state.admit(replace(pulse, **wrong))
    assert not state.goal.rewarded


def test_restart_restores_objective_without_commands_and_checks_new_stage(tmp_path):
    bot, s, frame = camp()
    first = replace(s, quest_key=126, objective_stage2=False, objective_kill=True,
                    quest_remaining=1, turnin_code=0, any_quest_complete=False)
    bot.step(first, frame, 1)
    assert bot.field_type == "fipps"
    bot.step(replace(first, player_dead=True, quest_key=0), frame, 2)
    path = tmp_path / "world.tasks.json"
    bot.continuity.save(path, intent=bot.quest_state.checkpoint())
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data["intent"]) == {"zone", "key", "phase", "stage2", "remaining", "turnin",
                                   "reward_seq", "quest_count", "kill", "seen", "rewarded"}
    other, _, _ = camp()
    other.continuity.load(path, restore_intent=other.quest_state.restore)
    assert other.quest_state.interruptions == ["restart"] and other.work_order is None
    other.step(replace(first, quest_strip_present=False), frame, 3)
    assert other.quest_state.waiting == "missing_evidence"
    current = replace(first, objective_stage2=True, objective_kill=False)
    other.step(current, frame, 4)
    assert other.quest_state.resume["result"] == "stage_changed"
    assert other.field_type == "grave" and other.quest_state.goal.stage2
    assert other.work_order.owner == ("task", 126, True, False)


def test_invalid_or_expired_identity_is_not_restored():
    bot, _, _ = scenario()
    row = bot.quest_state.checkpoint()
    state = QuestState()
    for seen in (time.time() - 86401, time.time() + 300):
        state.restore(dict(row, seen=seen))
        assert not state.goal and not state.interruptions
    for fields in (dict(key=True), dict(key=0), dict(remaining=-1), dict(stage2=1), dict(phase="combat")):
        with pytest.raises(ValueError):
            state.restore(dict(row, **fields))
    assert not state.goal and not state.interruptions
