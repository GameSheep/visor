"""Exercise terrain with map positions generated from the controller's actual key events."""
from dataclasses import replace
import math

import pytest

from tests.test_wow_quest_plan import scenario, _draw_minimap_arrow
from visor.games.wow_classic.terrain_motion import TerrainMotion
from visor.games.wow_classic.tirisfal_route import TIRISFAL_YARDS_PER_UNIT as SCALE


@pytest.mark.parametrize("heading", [0, 85, 180, 273])
def test_forward_projection_ignores_map_orientation_and_separates_slip(heading):
    m = TerrainMotion(SCALE)
    pos = (44, 58)
    m.observe(pos, heading, False, 1, 25)
    pos = m.project(pos, heading, 2.0)
    m.observe(pos, heading, True, 2, 25)
    assert m.kind == "advancing"
    pos = m.project(pos, heading+90, 4)
    m.observe(pos, heading, True, 3, 25)
    assert m.kind == "slip" and m.lateral == pytest.approx(4)
    m.observe(m.project(pos, heading, -3), heading, True, 4, 25)
    assert m.kind == "slip" and m.forward == pytest.approx(-3)
    m.observe(pos, heading+90, True, 5, 25)
    assert m.kind == "idle"
    m.observe(pos, heading, True, 9, 26)
    assert m.kind == "idle" and not m.points


@pytest.mark.parametrize("mode", ["walk", "quest", "grind"])
def test_slide_uses_common_driver_and_preserves_return_edge(mode):
    bot,snap,f = scenario()
    bot.mode = mode
    if mode == "walk":
        bot.goto_xy = (44, 57)
    snap = replace(snap, x=44, y=58, zone_hash=1234, guide_x=44, guide_y=57,
                   target_attackable=False, target_hp_pct=0, target_in_melee=False)
    _draw_minimap_arrow(f, 0)
    for i in range(7):
        result = bot.step(replace(snap, x=44+i*.018), f, 1+i*.2)
        if bot.terrain.points:
            break
    assert result.state == "TERRAIN_SKIRT", result
    assert bot.grid.blocked_edges and not bot.grid.blocked
    a,b,c,d = next(iter(bot.grid.blocked_edges))
    assert not bot.grid.is_edge_blocked((c,d), (a,b))
    assert not bot.w_held
    assert any(e["event"] == "terrain_slip" for e in bot.vision_events)


@pytest.mark.parametrize("base,rotation", [((44,58),0), ((53,47),90), ((28,23),180)])
def test_hillside_contour_resumes_destination(base, rotation):
    bot,snap,f = scenario()
    bot.mode = "walk"
    def xy(east,north):
        a = math.radians(rotation)
        return (base[0]+(east*math.cos(a)+north*math.sin(a))/SCALE[0],
                base[1]+(east*math.sin(a)-north*math.cos(a))/SCALE[1])
    bot.goto_xy = xy(0,40)
    east = north = 0.0
    now, heading, held = 1.0, rotation, False
    states = []
    for _ in range(200):
        x,y = xy(east,north)
        _draw_minimap_arrow(f, heading)
        result = bot.step(replace(snap,x=x,y=y,zone_hash=1234,target_attackable=False), f, now)
        states.append(result.state)
        dt = .2
        for c in result.commands:
            if c.key == "W":
                held = c.op == "key_down"
            elif c.key in ("LEFT","RIGHT"):
                heading = (heading + (1 if c.key=="RIGHT" else -1)*c.hold_ms*.18)%360
                dt += c.hold_ms/1000
        if result.done:
            break
        if held:
            r = math.radians(heading-rotation)
            de,dn = math.sin(r)*dt*7, math.cos(r)*dt*7
            # The central steep face deflects uphill movement sideways.
            # The shoulder is climbable but loses horizontal speed to vertical rise.
            if 0 <= north < 10 and abs(east) < 9 and dn>abs(de):
                east += dt*4
            else:
                grade = 0.85 if 0 <= north < 10 else 0
                east += de
                north += dn / math.sqrt(1+grade**2)
        now += dt
    assert "TERRAIN_SKIRT" in states, states
    assert result.done and not held, (east, north, states[-10:])


def test_slow_climb_and_combat_interruption():
    bot, snap, f = scenario()
    snap = replace(snap, x=44, y=58, zone_hash=1234, guide_x=44, guide_y=57,
                   target_attackable=False, target_hp_pct=0, target_in_melee=False)
    _draw_minimap_arrow(f, 0)
    for i in range(25):
        result = bot.step(replace(snap, y=58 - i*.2*1.6/SCALE[1]), f, 1+i*.2)
        assert not any(c.key in ("LEFT", "RIGHT", "SPACE") for c in result.commands)
    assert bot.terrain.kind == "advancing"
    assert not bot.grid.blocked and not bot.grid.blocked_edges
    bot.terrain.points = [(44.5, 58.0)]
    result = bot.step(replace(snap, combat=True), f, 7)
    assert result.state == "COMBAT" and not bot.terrain.points


def test_contour_leg_expires_without_position_feedback_and_retries_other_side():
    bot, snap, f = scenario()
    from visor.games.wow_classic.visual_obstacle import scan_forward_corridor
    scan = scan_forward_corridor(f)
    motion = bot.terrain
    pos = (44,58)
    assert motion.plan(pos, 0, scan, bot.grid, 1)
    first = motion.side
    assert motion.steer(pos, 1) is not None
    assert motion.steer(pos, 5) is None
    assert not motion.points
    assert motion.plan(pos, 0, scan, bot.grid, 8)
    assert motion.side == -first
