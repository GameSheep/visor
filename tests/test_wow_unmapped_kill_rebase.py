"""An unmapped objective's coverage sweep follows where kills actually pay out.

Regression for the 22:16 run (20261218-221618-400650): quest 34 was unmapped, the bot killed one
mob outside town at (58.17, 52.60) and then spent 5.5 minutes probing walls around the original
origin (59.80, 51.09) because the quest counter never dropped. Any combat XP credit proves live
mobs at that spot, so the sweep must re-centre there.
"""
from dataclasses import replace

from tests.test_wow_repair_camp import camp
from visor.games.wow_classic.tirisfal_route import dist_yards


def _unknown_quest_snap(snap):
    return replace(snap, quest_key=87, quest_remaining=1, target_is_quest=False,
                   target_attackable=False, quest_count=1, combat_credits=0)


def test_unmapped_sweep_recentres_on_xp_kill_and_replaces_probe():
    bot, snap, frame = camp()
    base = _unknown_quest_snap(snap)
    bot.step(base, frame, 1.0)
    bot.step(base, frame, 46.0)
    assert bot.unmapped_origin == (35.85, 68.25)
    assert bot.quest_route[-1].tag == "objective_probe"
    old_goal = (bot.quest_route[-1].x, bot.quest_route[-1].y)

    # A kill pays combat XP ~7 map units away (outside the old sweep).
    kill = replace(base, x=30.0, y=62.0, combat_credits=3)
    res = bot.step(kill, frame, 47.0)
    assert res.state == "QUEST_REROUTE"
    assert bot.kills == 3
    assert bot.last_combat_kill_pos == (30.0, 62.0)

    # The sweep origin and its book move onto the kill spot, ring reset, old probe dropped.
    assert bot.unmapped_origin == (30.0, 62.0)
    book = bot.quest_search[bot.plan_key]
    assert (book["ox"], book["oy"]) == (30.0, 62.0)
    assert book["r"] == 30.0
    assert bot.quest_route[-1].tag == "objective_probe"
    new_goal = (bot.quest_route[-1].x, bot.quest_route[-1].y)
    assert new_goal != old_goal
    assert 20.0 <= dist_yards(30.0, 62.0, *new_goal) <= 48.0
    assert any(e.get("event") == "unmapped_rebase" and e.get("origin") == [30.0, 62.0]
               for e in bot.vision_events)

    # Same kill credit must not re-trigger a rebase on later ticks.
    used_at = bot.unmapped_kill_used_at
    bot.step(kill, frame, 48.0)
    assert bot.unmapped_kill_used_at == used_at
    assert bot.unmapped_origin == (30.0, 62.0)


def test_kill_close_to_origin_or_stale_does_not_move_the_sweep():
    bot, snap, frame = camp()
    base = _unknown_quest_snap(snap)
    bot.step(base, frame, 1.0)
    bot.step(base, frame, 46.0)

    # Kill right beside the origin: no gain from re-centring.
    near = replace(base, x=35.95, y=68.15, combat_credits=3)
    bot.step(near, frame, 47.0)
    assert bot.unmapped_origin == (35.85, 68.25)

    # A kill older than 120 s is stale evidence and must not yank the sweep back.
    bot.last_combat_kill_pos = (30.0, 62.0)
    bot.last_combat_kill_at = 50.0
    bot.unmapped_kill_used_at = -1e9
    bot._rebase_unmapped_on_kill(250.0)
    assert bot.unmapped_origin == (35.85, 68.25)
