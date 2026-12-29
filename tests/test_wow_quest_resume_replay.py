"""Replay the same interruptions at mapped, staged and unmapped objectives."""
from dataclasses import replace

import pytest

from tests.test_wow_repair_camp import camp


# Expected hand-ins are independent of the controller's lookup table. A first
# stage or an unknown objective has no verified direct hand-in in this replay.
OBJECTIVES = [
    # key, kill, second stage, final delivery code
    (9, False, False, 6),
    (57, False, False, 7),
    (24, False, False, 4),
    (69, True, False, 3),
    (126, True, False, None),
    (126, False, True, 9),
    (106, True, False, None),
    (106, True, True, 5),
    (87, False, False, None),
]


@pytest.mark.parametrize("cause", ["combat", "death", "combat/death/ghost", "gap"])
@pytest.mark.parametrize("key,kill,stage,code,outcome", [
    (*goal, outcome) for goal in OBJECTIVES for outcome in ("same_goal", "progress", "delivery")
    if outcome != "delivery" or goal[3] is not None
])
def test_resume_at_confirmed_boundary(key, kill, stage, code, cause, outcome):
    bot, base, frame = camp()
    s = replace(base, quest_key=key, quest_remaining=2, objective_kill=kill, objective_stage2=stage,
                quest_count=3, quest_incomplete=3, mission_code=11 if kill else 12,
                target_attackable=False, turnin_code=0, any_quest_complete=False,
                reward_seq=18, combat_credits=0)
    t = 1
    bot.step(s, frame, t)
    saved = bot.quest_state.goal
    assert saved.key == key and saved.remaining == 2
    for reason in cause.split("/"):
        if reason == "gap":
            bot.interrupt_observation()
            continue
        t += 3
        # A bogus zero and a completion button during danger cannot settle work.
        danger = replace(s, combat=reason == "combat", player_dead=reason == "death",
                         player_ghost=reason == "ghost", quest_key=0, quest_remaining=0,
                         turnin_code=4, combat_credits=1)
        bot.step(danger, frame, t)
        assert bot.work_order is None and bot.quest_state.goal == saved
        assert not any(e["event"] in ("order_complete", "field_credit") for e in bot.outcome_events)

    t += 3
    partial = replace(s, quest_strip_present=False, quest_key=None, quest_remaining=None, has_coords=False)
    bot.step(partial, frame, t)
    assert bot.quest_state.goal == saved and bot.quest_state.waiting and bot.work_order is None
    current = replace(s, quest_remaining=1) if outcome == "progress" else s
    if outcome == "delivery":
        current = replace(s, turnin_code=code, quest_remaining=0, any_quest_complete=True, mission_code=13)

    results = []
    for _ in range(3):
        t += 3
        bot.step(current, frame, t)
        results.extend(e["result"] for e in bot.vision_events if e["event"] == "quest_reconciled")
    assert results == [outcome]
    if outcome == "delivery":
        assert bot.quest_state.goal.turnin == code
        assert bot.work_order.owner == ("delivery", code)
    else:
        assert bot.quest_state.goal.key == key and bot.quest_state.goal.remaining == current.quest_remaining
        assert bot.work_order.owner == ("task", key, stage, kill)
