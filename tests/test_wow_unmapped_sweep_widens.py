"""Unmapped objectives must widen and drift, not orbit one 60-yard disc forever.

Regression for the 22:27 run (20261218-222739-013195): quest 34 was unmapped, the sweep around
the origin (61.10, 51.55) stayed inside a 60-yard disc for all 8 minutes (30 probes, 0 kills,
XP frozen at 82%). `_unmapped_objective` re-applied `book["r"] = min(60, r)` on every new probe,
so even after a full ring the radius was clipped back to 60; inside a town that disc is all
walls, every probe timed out, and the cooling cells rotated back in after 90 s. The same block
also turned a failed probe into "walk back to the origin", which is another lap of the same box.
"""
from dataclasses import replace

from tests.test_wow_repair_camp import camp
from visor.games.wow_classic.clean_bot import QUEST_SEARCH_MAX_YD
from visor.games.wow_classic.tirisfal_route import dist_yards


def _unknown(snap, **kw):
    return replace(snap, quest_key=91, quest_remaining=2, target_is_quest=False,
                   target_attackable=False, quest_count=1, combat_credits=0, **kw)


def test_timed_out_probes_widen_past_the_old_60yd_cap():
    bot, snap, frame = camp()
    s = _unknown(snap)
    bot.step(s, frame, 1.0)
    bot.step(s, frame, 46.0)
    assert bot.quest_route[-1].tag == "objective_probe"
    origin = bot.unmapped_origin

    radii = []
    goals = []
    t = 46.0
    for _ in range(6):
        # Jump past the probe deadline without moving: the probe fails as unreachable.
        t = max(t + 1.0, bot.probe_deadline + 0.5)
        bot.step(s, frame, t)
        t += 0.5
        res = bot.step(s, frame, t)
        assert res.state == "QUEST_REROUTE"
        assert bot.quest_route[-1].tag == "objective_probe"
        book = bot.quest_search[bot.plan_key]
        radii.append(book["r"])
        goal = (bot.quest_route[-1].x, bot.quest_route[-1].y)
        goals.append(dist_yards(*origin, *goal))

    assert max(radii) > 60.0, f"半径被截死在 60 码内：{radii}"
    assert radii[-1] > radii[0], f"超时后必须放大半径：{radii}"
    assert max(goals) > 60.0, f"探点从未离开 60 码圈：{goals}"
    assert radii[-1] <= QUEST_SEARCH_MAX_YD
    # Each timeout bumps the failure counter and the event is reported on that step.
    assert book.get("fails", 0) >= 5
    bot.step(s, frame, bot.probe_deadline + 0.5)
    assert any(e.get("event") == "probe_timeout" for e in bot.vision_events)


def test_reaching_an_empty_probe_carries_the_sweep_forward():
    bot, snap, frame = camp()
    s = _unknown(snap)
    bot.step(s, frame, 1.0)
    bot.step(s, frame, 46.0)
    goal = (bot.quest_route[-1].x, bot.quest_route[-1].y)
    old_origin = bot.unmapped_origin

    # Walk to the probe: the corner is empty, so the sweep re-centres on it.
    walked = replace(s, x=goal[0], y=goal[1])
    res = bot.step(walked, frame, 46.5 + 1.0)
    assert res.state == "SCAN"
    book = bot.quest_search[bot.plan_key]
    assert (book["ox"], book["oy"]) == goal
    assert book["r"] == 30.0 and book["fails"] == 0
    assert bot.unmapped_origin == goal and bot.unmapped_origin != old_origin
    assert any(e.get("event") == "probe_reached" and e.get("goal") == list(goal)
               for e in bot.vision_events)
    # And the next probe leaves from the new centre, not the old one.
    res2 = bot.step(walked, frame, 47.0)
    assert res2.state == "QUEST_REROUTE"
    nxt = (bot.quest_route[-1].x, bot.quest_route[-1].y)
    assert 15.0 <= dist_yards(*goal, *nxt) <= 51.0
