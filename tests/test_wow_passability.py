"""The world-anchored passability map: what the camera proved, remembered per bearing.

The failure this guards against is the 2026-12-12 09:02-09:07 run: 710 steps, 15772 deg of
turning (43 full rotations) and 1.4 yd of net progress inside a 1.2 x 1.7 yd pocket in the
Deathknell chapel yard. Not one decision in that run was locally wrong -- the scanner sees
+-44 deg (one yard at half a yard away), so "turn left, it is clearer" was true every time.
What was missing was memory: the body re-derived the answer from a fresh frame taken in a
freshly rotated body, so the answers cancelled out instead of accumulating.

These tests pin the two properties that make accumulation possible:
  * the same wall lands on the same sector no matter which way the body faces (world anchoring);
  * evidence fades, so a doorway once squeezed through does not stay vetoed forever.
"""

from __future__ import annotations

import numpy as np

from tests.test_wow_clean_bot import _rock_wall_frame
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.lamp_state import decode_lamp_frame
from visor.games.wow_classic.nav_graph import NavGraph
from visor.games.wow_classic.passability import PassabilityMap, SECTOR_DEG
from visor.games.wow_classic.visual_obstacle import SECTOR_ANGLES_DEG


def _scan(*, center: float, left: float, right: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """A 9-sector scan shaped like the real one: centre highest, the wings lower."""
    risks = [left + (center - left) * (1.0 - (a - 0.0) / 44.0) for a in SECTOR_ANGLES_DEG]
    risks = tuple(max(0.0, min(1.0, r)) for r in risks)
    return SECTOR_ANGLES_DEG, risks


def test_the_same_wall_lands_on_the_same_world_sector():
    """A wall the body sees while facing 0 deg must be blocked at 90 deg when it faces 90."""
    angles, risks = _scan(center=0.95, left=0.2, right=0.2)

    north = PassabilityMap()
    north.observe(0.0, angles, risks, now=0.0)
    east = PassabilityMap()
    east.observe(90.0, angles, risks, now=0.0)

    # Centre of the view is the body axis in both cases...
    assert north.blockedness(0.0, 0.0) > 0.5
    assert east.blockedness(90.0, 0.0) > 0.5
    # ...but never the same world bearing for both: heading decides where it lands.
    assert north.blockedness(90.0, 0.0) < 0.2
    assert east.blockedness(0.0, 0.0) < 0.2


def test_evidence_fades_so_a_doorway_can_reopen():
    map_ = PassabilityMap(decay_s=30.0)
    map_.mark(17.0, now=0.0, blocked=True, weight=1.0)
    assert map_.blockedness(17.0, 0.0) > 0.3
    assert map_.blockedness(17.0, 29.0) < map_.blockedness(17.0, 0.0)
    assert map_.blockedness(17.0, 31.0) == 0.0


def test_repeated_clear_frames_undo_a_single_bad_verdict():
    map_ = PassabilityMap(decay_s=60.0)
    map_.mark(200.0, now=0.0, blocked=True, weight=1.0)
    angles, risks = _scan(center=0.05, left=0.05, right=0.05)
    for i in range(20):
        map_.observe(200.0, angles, risks, now=1.0 + i * 0.2)
    assert map_.blockedness(200.0, 5.0) < 0.2, "obvious open ground must outweigh one old wall"


def test_the_map_walks_along_the_wall_toward_the_goal():
    """A wall filling the goal bearing must not send the body back into it.

    This is the 09:0x loop in miniature: goal at 0 deg, wall at 0 deg. The answer has to be a
    bearing that is both open and on the goal's side of the wall -- turning 180 deg away is
    "open" too, and it is how the body ran out of the yard in the wrong direction.
    """
    map_ = PassabilityMap(decay_s=60.0)
    for rep in range(6):
        for bearing in range(-45, 50, 15):
            map_.mark(float(bearing) % 360.0, now=rep * 0.2, blocked=True, weight=1.0)
    best = map_.best_heading(0.0, goal_bearing=0.0, heading=0.0, max_turn=120.0)
    off = min(abs(best - 0.0), abs(best - 360.0))
    assert 30.0 <= off <= 120.0, f"选了 {best:.0f}°，应当沿墙走而不是回头看或继续顶墙"


def test_a_real_gate_wins_over_the_ladder():
    """With a free sector in memory, that sector is what the map returns, not "keep going"."""
    map_ = PassabilityMap(decay_s=60.0)
    for bearing in range(0, 360, int(SECTOR_DEG)):
        map_.mark(float(bearing), now=0.0, blocked=True, weight=1.0)
        map_.mark(float(bearing), now=0.0, blocked=True, weight=1.0)
    # Carve a gate at 300 deg, exactly like a doorway in an otherwise closed yard.
    for i in range(8):
        map_.mark(300.0, now=1.0 + i * 0.1, blocked=False, weight=1.0)
    best = map_.best_heading(2.0, goal_bearing=0.0, heading=0.0, max_turn=180.0)
    assert min(abs(best - 300.0), abs(best - 300.0 + 360.0), abs(best - 300.0 - 360.0)) <= 20.0, best


def test_the_bot_records_an_escape_as_a_failed_bearing():
    """A body wedged in a cliff must leave a mark behind, or the next escape repeats the wall."""
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    frame = _rock_wall_frame(32.87, 71.33, 149.0)
    snap = decode_lamp_frame(frame)
    t = 1.0
    escapes = 0
    for _ in range(60):
        res = bot.step(snap, frame, now=t)
        if res.state == "STUCK_ESCAPE":
            escapes += 1
        t += 0.4
    assert escapes >= 1, "测试环境没有触发脱困，用例失效"
    assert bot.passmap.observations > 0, "扫描结果没有进入通行记忆"
    assert bot.passmap.summary(t)["walls"] >= 1, "脱困走过的朝向没有被记成墙"


def test_observation_is_capped_so_one_blur_cannot_wall_off_a_direction():
    map_ = PassabilityMap(decay_s=60.0)
    angles, risks = _scan(center=1.0, left=1.0, right=1.0)
    for _ in range(10):
        map_.observe(45.0, angles, risks, now=0.0)
    assert map_.blockedness(45.0, 0.0) <= 1.0
    # A single numerical picture cannot exceed the scale either.
    assert not np.isnan(map_.blockedness(45.0, 0.0))


def test_a_far_goal_behind_a_known_wall_follows_the_recorded_road():
    """Straight-line steering at a goal 140+ yd away is what walked the bot into the chapel.

    09:02-09:07: every goal was `任务刷怪区 (距166码)` and every step was `| 前进` at the goal
    bearing, from inside a walled yard. The recorded road exists and `vision_goal_path` is built
    from it on install -- but only the non vision-first handler ever read it.
    """
    from tests.test_wow_clean_bot import _draw_minimap_arrow, _make_v2_frame
    from visor.games.wow_classic.experience_coach import project_visual_objective
    from visor.games.wow_classic.tirisfal_route import bearing_yards_deg

    g = NavGraph()
    a = g.add_node(31.0, 66.0, kind="road")
    b = g.add_node(31.0, 63.0, kind="road")  # the road leaves north...
    c = g.add_node(34.0, 60.0, kind="road")
    d = g.add_node(38.0, 61.0, kind="road")  # ...and comes back around to the goal side
    for n1, n2 in ((a, b), (b, c), (c, d)):
        g.add_edge(n1.id, n2.id)

    bot = CleanBot(g, mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    obj = project_visual_objective(
        cur_x=31.0, cur_y=66.0, cur_heading_deg=90.0, rel_deg=0.0, dist_yd=60.0,
        kind="quest_area", description="远处刷怪区", source="vlm", now=0.0,
        arrive_radius_yd=4.0,
    )
    # Put the goal on the far node of the road, due-east-of-north from the body.
    obj.target_x, obj.target_y = 34.0, 60.0
    goal_bearing = bearing_yards_deg(31.0, 66.0, obj.target_x, obj.target_y)
    obj.compass_bearing_deg = goal_bearing
    obj.best_dist_yd = float("inf")
    bot.set_visual_objective(obj)
    for _ in range(3):
        bot.passmap.mark(goal_bearing, 0.0, blocked=True, weight=1.0)  # that bearing is a wall

    frame = _make_v2_frame(x=31.0, y=66.0, level=3)
    _draw_minimap_arrow(frame, 90.0)
    snap = decode_lamp_frame(frame)
    res = bot.step(snap, frame, now=1.0)
    assert "沿路" in res.reason, res.reason


def test_an_open_field_goal_is_still_walked_straight():
    """The road hint must not hijack ordinary travel: no wall in memory -> goal bearing."""
    from tests.test_wow_clean_bot import _draw_minimap_arrow, _make_v2_frame
    from visor.games.wow_classic.experience_coach import project_visual_objective
    from visor.games.wow_classic.tirisfal_route import bearing_yards_deg

    g = NavGraph()
    a = g.add_node(31.0, 66.0, kind="road")
    b = g.add_node(31.0, 63.0, kind="road")
    g.add_edge(a.id, b.id)

    bot = CleanBot(g, mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    bot.set_visual_objective(
        project_visual_objective(
            cur_x=31.0, cur_y=66.0, cur_heading_deg=90.0, rel_deg=0.0, dist_yd=60.0,
            kind="quest_area", description="开阔地刷怪区", source="vlm", now=0.0,
            arrive_radius_yd=4.0,
        )
    )
    frame = _make_v2_frame(x=31.0, y=66.0, level=3)
    _draw_minimap_arrow(frame, 90.0)
    snap = decode_lamp_frame(frame)
    res = bot.step(snap, frame, now=1.0)
    assert "沿路" not in res.reason, res.reason
