"""Closed-loop quest navigation: positions follow actual output commands."""
import math
from dataclasses import replace

import pytest

from tests.test_wow_quest_plan import scenario, _draw_minimap_arrow
from visor.games.wow_classic.local_map import LocalOccupancyGrid
from visor.games.wow_classic.tirisfal_route import TIRISFAL_YARDS_PER_UNIT as SCALE
from visor.games.wow_classic import clean_bot


def drive(bot, snap, frame, opening, *, speed=7, rate=180, ticks=480, start=(31.38, 67.12), stairs=False):
    x, y = start
    heading, now, held = 0.0, 1.0, False
    events, history = [], []
    for _ in range(ticks):
        _draw_minimap_arrow(frame, heading)
        state = replace(snap, x=round(x, 2), y=round(y, 2))
        step = bot.step(state, frame, now)
        events.extend(bot.vision_events)
        history.append((round(now, 1), round(x, 2), round(y, 2), round(heading), step.reason))
        dt = 0.18
        for c in step.commands:
            if c.key == "W":
                held = c.op == "key_down"
            if c.key in ("RIGHT", "LEFT"):
                assert not held, "must release forward before changing direction"
                heading = (heading + (1 if c.key == "RIGHT" else -1)*c.hold_ms*rate/1000) % 360
                dt += c.hold_ms / 1000
        if step.state == "QUEST_SCAN":
            break
        if held:
            nx = x + math.sin(math.radians(heading))*dt*speed/SCALE[0]
            ny = y - math.cos(math.radians(heading))*dt*speed/SCALE[1]
            # Continuous east-west fence. Allow sliding along it, but crossing only in the gap.
            if y >= 67.04 > ny and abs(nx-opening) > 0.076:
                ny = 67.04
            if stairs:
                # The raised terrace cannot be entered through a side rail.
                along, side, length = clean_bot.CHAPEL_ENTRY.project((nx, ny))
                prev, offset, _ = clean_bot.CHAPEL_ENTRY.project((x, y))
                on_stairs = 0 < prev < length and abs(offset) <= 1.65
                entering_side = 0 < prev < length and abs(offset) > 1.65 >= abs(side)
                if (entering_side or (on_stairs and along < length and abs(side) > 1.65)
                        or (prev < length <= along and abs(side) > 1.65)):
                    nx, ny = x, y
            x, y = nx, ny
        now += dt
    return events, history, held


@pytest.mark.parametrize("opening,rate", [(31.91, 180), (32.04, 165), (31.79, 205)])
def test_fence_opening_and_route_memory(tmp_path, monkeypatch, opening, rate):
    bot, snap, frame = scenario()
    # Even constant false alarms cannot reverse a turn on a physically open route.
    scan = clean_bot.scan_forward_corridor(frame, desired_rel_deg=0, prefer_side=0)
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **k: replace(
        scan, valid=True, center_blocked=True, dead_end=True, best_steer_deg=-55))
    events, history, held = drive(bot, snap, frame, opening, rate=rate)
    assert "环视" in history[-1][-1], history[-12:]
    assert not held
    assert any(e["event"] == "quest_lane_change" for e in events)
    assert any(e["event"] == "quest_crossed" for e in events)
    assert bot.quest_route[-1].tag == "npc_sarvis"
    path = tmp_path / "grid.json"
    bot.grid.save(path)
    bot, snap, frame = scenario()
    bot.grid = LocalOccupancyGrid.load(path)
    assert bot.grid.passages["deathknell_south"][0] == opening
    events, history, _ = drive(bot, snap, frame, opening, rate=rate)
    assert "环视" in history[-1][-1], history[-12:]
    assert not any(e["event"] == "quest_lane_change" for e in events)


def test_failed_bypass_excluded_in_world_coordinates():
    bot, snap, frame = scenario()
    bot.step(snap, frame, 1)
    assert bot._quest_bypass(snap, 2, 315, 15, "vision")
    bot.quest_travel.end_bypass(True)
    assert not bot._quest_bypass(snap, 5, 325, 17, "vision")
    assert bot._quest_bypass(snap, 5, 90, 15, "local")


def test_solid_fence_never_counts_as_arrival_or_success():
    bot, snap, frame = scenario()
    bot.grid.passages["deathknell_south"] = (31.91, 66.8)
    events, history, _ = drive(bot, snap, frame, opening=99)
    failed = [e["failed"] for e in events if e["event"] == "quest_lane_change"]
    assert failed[0] == 2 and len(failed) == len(set(failed)) == 5
    assert "deathknell_south" not in bot.grid.passages
    assert not any(e["event"] == "quest_crossed" for e in events)
    assert not any("环视" in row[-1] for row in history)
    assert bot.quest_route[-1].tag == "npc_sarvis"
    assert bot.grid.blocked_edges


def test_a_turn_without_forward_motion_is_not_a_collision():
    from visor.games.wow_classic.quest_navigation import QuestTravel
    travel = QuestTravel()
    for i in range(20):
        assert not travel.blocked((31, 67), (31, 66), i * .2, False, True)
    assert not travel.contacts


def test_elreth_replay_cannot_skip_stairs_or_cut_across_wall():
    bot, snap, frame = scenario()
    def visit(t, x, y):
        return bot.step(replace(snap, x=x, y=y, turnin_code=8), frame, t)
    visit(1, 31.50, 66.37)
    assert bot.quest_route[-1].tag == "npc_elreth"
    assert bot.quest_route[0].tag == "entry_approach"
    visit(2, *clean_bot.CHAPEL_ENTRY.approach())
    visit(3, 31.50, 66.37)
    assert bot.quest_route[0].tag == "entry_foot"
    visit(4, 31.50, 66.23)
    assert bot.quest_route[0].tag == "entry_door"
    assert visit(5, 31.31, 66.35).state == "QUEST_REROUTE"
    assert bot.quest_route[0].tag == "entry_approach"
    assert bot.quest_route[-1].tag == "npc_elreth"
    assert not bot.w_held
    visit(6, *clean_bot.CHAPEL_ENTRY.approach(7))
    visit(7, 31.50, 66.23)
    visit(8, 31.28, 66.21)
    assert bot.quest_route[0].tag == "npc_elreth"
    assert visit(9, 30.86, 66.05).state == "QUEST_SCAN"


def test_rejoin_can_gain_after_lateral_detour():
    from visor.games.wow_classic.quest_navigation import QuestTravel
    for distance, success in [(8, True), (12, False)]:
        travel = QuestTravel(proposal=(31, 66, 90), departure_yd=10, return_deadline=9)
        assert travel.observe_progress(16, 5) is None
        assert travel.observe_progress(distance, 9) is success
        assert travel.refused((31, 66), 90) != success


def test_learn_only_confirmed_fallback_crossing():
    from visor.games.wow_classic.quest_navigation import Passage
    grid = LocalOccupancyGrid()
    route = Passage()
    for pos in [(31.93, 67.08), (31.97, 67.0), (32.01, 66.94)]:
        assert not route.observe_fallback(grid, pos)
    assert not grid.passages
    assert route.observe_fallback(grid, (32.06, 66.81)) == (31.95, 66.80)
    legs = route.begin(grid, 31.38, 67.12)
    assert legs[-1].x == legs[-2].x == 31.95
    route.alternate(grid, 31.95, 67.04)
    assert not grid.passages


def test_closed_loop_from_last_wall_to_elreth():
    bot, snap, frame = scenario()
    events, history, held = drive(bot, replace(snap, turnin_code=8), frame, 31.97,
                                  start=(31.33, 66.35), stairs=True, ticks=220)
    assert "环视" in history[-1][-1] and not held, history[-10:]
    assert [e["gate"] for e in events if e["event"] == "quest_entry_gate"] == ["entry_foot", "entry_door"]
    assert bot.quest_route[-1].tag == "npc_elreth"


@pytest.mark.parametrize("restart", [False, True])
def test_reward_then_exit_and_resume_with_unidentified_completion(monkeypatch, restart):
    from visor.games.wow_classic.visual_obstacle import IndoorMinimapScan
    bot, snap, frame = scenario()
    snap = replace(snap, target_attackable=False, quest_incomplete=1,
                   reward_seq=0, combat_credits=0, turnin_code=8)
    indoor = True
    monkeypatch.setattr(clean_bot, "scan_indoor_minimap", lambda f:
                        IndoorMinimapScan(indoor, .86 if indoor else .05, None, 0))
    if not restart:
        for i, (x, y) in enumerate([(31.65,66.23), (31.53,66.25), (31.48,66.20),
                                    (31.40,66.20), (31.28,66.20), (31.18,66.15),
                                    (31.06,66.13), (30.92,66.13)]):
            indoor = x <= 31.28
            bot.step(replace(snap, x=x, y=y), frame, i+1)
        bot.step(replace(snap, x=30.92, y=66.13, turnin_code=0, quest_count=2,
                         reward_seq=1, reward_code=8, reward_npc=4, combat_credits=1), frame, 9)
        assert any(e["event"] == "quest_reward" and e["matched"] for e in bot.outcome_events)
        assert not bot.kills
    x, y = (30.94, 66.47) if restart else (30.92, 66.13)
    snap = replace(snap, turnin_code=0, quest_incomplete=2, reward_seq=1,
                   combat_credits=1, reward_code=8, reward_npc=4)
    now, heading, held = 17., 152., False
    events = []
    for i in range(160):
        _draw_minimap_arrow(frame, heading)
        indoor = x < 31.34
        state = replace(snap, x=round(x,2), y=round(y,2),
                        quest_incomplete=None if i == 6 else 2)
        step = bot.step(state, frame, now)
        events.extend(bot.vision_events)
        assert bot.quest_phase == "kill" and "npc_saltain" not in step.reason
        if any(e["event"] == "quest_exit_done" for e in events):
            break
        dt = .18
        for c in step.commands:
            if c.key == "W":
                held = c.op == "key_down"
            if c.key in ("RIGHT", "LEFT"):
                heading = (heading + (1 if c.key == "RIGHT" else -1)*c.hold_ms*.18) % 360
                dt += c.hold_ms/1000
        if held:
            nx = x + math.sin(math.radians(heading))*dt*7/SCALE[0]
            ny = y - math.cos(math.radians(heading))*dt*7/SCALE[1]
            if not (31.24 <= nx <= 31.48 and abs(ny-66.20) > .052):
                x, y = nx, ny
        now += dt
    assert any(e["event"] == "quest_exit_done" for e in events), (events, x, y, step.reason)
    assert x > 31.48 and not bot.quest_route and not bot.w_held
    assert not bot._needs_delivery(snap)
    assert bot._needs_delivery(replace(snap, turnin_code=4))
    assert bot._needs_delivery(replace(snap, quest_remaining=0, mission_code=13))


def test_blocked_exit_realigns_without_abandoning_destination(monkeypatch):
    from visor.games.wow_classic.visual_obstacle import IndoorMinimapScan
    bot, snap, frame = scenario()
    monkeypatch.setattr(clean_bot, "scan_indoor_minimap", lambda f:
                        IndoorMinimapScan(True, .86, 90, 30))
    snap = replace(snap, x=31.13, y=66.14, quest_incomplete=2, target_attackable=False)
    bot.step(snap, frame, 1)
    bot.step(snap, frame, 2)
    assert bot._exiting()
    dest = bot.quest_route[-1]
    wall = replace(snap, x=31.21, y=66.18)
    bot._exit_blocked(wall, 3)
    assert bot.quest_route[0].tag == "exit_realign"
    bot.step(snap, frame, 4)
    assert bot.quest_route[0].tag == "exit_1" and bot.exit_attempts == 1
    assert bot.quest_route[-1] == dest
    assert not bot._quest_bypass(snap, 5, 90, 20, "vision")
    assert bot.quest_phase == "kill"


def test_missing_trace_keeps_indoor_navigation_even_after_six_seconds(monkeypatch, tmp_path):
    from visor.games.wow_classic.visual_obstacle import IndoorMinimapScan
    from types import SimpleNamespace
    bot, snap, frame = scenario()
    snap = replace(snap, x=30.01, y=71.75, quest_incomplete=3, quest_count=4,
                   quest_remaining=6, quest_key=24, objective_kill=False)
    indoor = True
    monkeypatch.setattr(clean_bot, "scan_indoor_minimap", lambda f:
                        IndoorMinimapScan(indoor, .75 if indoor else .05, 165, 30))
    monkeypatch.setattr(bot.indoor_slam, "update", lambda *a, **k:
                        SimpleNamespace(active=indoor, occluded=False, target_bearing_deg=None))
    bot.indoor_trail.observe(32560, (31.7,72.11), False)
    first = bot.step(snap, frame, 1)
    assert first.state == "QUEST_EXIT" and bot.indoor_search
    assert bot.quest_phase == "objective" and bot.field_type == "boxes"
    for t in (2, 4, 9, 14, 47):
        step = bot.step(snap, frame, t)
        assert step.state in ("INDOOR_SLAM", "QUEST_WAIT")
        assert bot.indoor_disabled_until < t and not bot.indoor_false_alarms
    assert any(e["event"] == "indoor_stalled" for e in bot.vision_events)
    indoor = False
    for t in (48,49,50):
        step = bot.step(replace(snap, x=30.19), frame, t)
    assert not bot.indoor_search and step.state == "QUEST_EXIT"
    path = tmp_path / "grid.json"
    bot.grid.save(path)
    grid = LocalOccupancyGrid.load(path)
    bot.indoor_trail.observe(32560, (30.01,71.75), True)
    assert bot.indoor_trail.recall(grid, (30.01,71.75))[-1] == [30.19,71.75]
    assert not bot.indoor_trail.recall(grid, (31.70,72.11))


def test_boxes_require_live_hover_and_never_tab(monkeypatch):
    bot, snap, frame = scenario()
    snap = replace(snap, x=32.9, y=63.9, quest_incomplete=None, quest_count=4,
                   quest_remaining=6, quest_key=24, objective_kill=False)
    monkeypatch.setattr(clean_bot, "box_candidates", lambda f: [(340, 420), (480, 430)])
    step = bot.step(snap, frame, 1)
    assert bot.quest_phase == "objective" and bot.field_type == "boxes"
    assert [c.op for c in step.commands] == ["mouse_move"]
    step = bot.step(snap, frame, 1.3)
    assert [c.op for c in step.commands] == ["mouse_move"]
    step = bot.step(replace(snap, object_needed=True), frame, 1.6)
    assert [(c.x,c.y) for c in step.commands if c.op=="mouse_click"] == [(480,430)]
    assert not bot.step(snap, frame, 2.4).commands
    bot.step(replace(snap, quest_remaining=5), frame, 3)
    assert any(e["event"]=="field_progress" for e in bot.vision_events)
    assert not bot.tab_scan_active


def test_skeleton_task_routes_and_holds_destination_across_partial_frames():
    bot, snap, frame = scenario()
    snap = replace(snap, x=31.64, y=66.23, quest_incomplete=2, objective_kill=True)
    bot.step(snap, frame, 1)
    assert bot.field_type == "skeleton" and bot.quest_route[-1].tag == "field_skeleton"
    spot = bot.quest_route[-1]
    bot.step(replace(snap, quest_key=None, objective_kill=None), frame, 2)
    assert bot.quest_route[-1] == spot
    step = bot.step(replace(snap, x=spot.x, y=spot.y), frame, 3)
    assert step.state == "SCAN"
    bot.step(replace(snap, turnin_code=3), frame, 4)
    assert bot.quest_phase == "turnin" and not bot.field_type


def test_full_quest_controller_exits_u_stairs_with_hidden_height_barrier():
    """Use actual turn durations and W state, not the planner's ideal heading."""
    import cv2
    import numpy as np
    bot, snap, _ = scenario()
    snap = replace(snap, quest_incomplete=3, objective_kill=True, target_attackable=False)
    floor = np.zeros((240, 240), np.uint8)
    for y0, y1, x0, x1 in [(70,136,70,118), (48,72,86,102), (134,166,98,118),
                           (148,166,116,134), (66,152,118,134)]:
        floor[y0:y1, x0:x1] = 1
    floor[126:148,114:120] = 0
    physical = floor.copy()
    physical[46:68,116:136] = 1
    physical[70:148,115:119] = 0  # overlap in the minimap, different heights
    dy, dx = np.mgrid[-76:77, -76:77]
    x, y, angle, now, held = 47., 50., 0., 1., False
    for _ in range(320):
        if 116 <= round(x*2) < 136 and 46 <= round(y*2) < 68:
            return
        now += .18
        frame = np.zeros((960,1280,3), np.uint8)
        patch = frame[40:193,1094:1247]
        ix = np.round(x*2 + dx*(2/1.73)).astype(int)
        iy = np.round(y*2 + dy*(2/1.73)).astype(int)
        valid = (dx*dx + dy*dy <= 76**2) & (ix>=0) & (ix<240) & (iy>=0) & (iy<240)
        pixels = np.zeros_like(ix)
        pixels[valid] = floor[iy[valid], ix[valid]]
        patch[pixels>0] = (118,108,95)
        r = math.radians(angle)
        ax, ay = math.sin(r), -math.cos(r)
        arrow = [(round(76+a*ax-b*ay), round(76+a*ay+b*ax))
                 for a,b in [(9,0),(-6,5),(-2,0),(-6,-5)]]
        cv2.fillConvexPoly(patch, np.array(arrow, np.int32), (240,240,240))
        state = replace(snap, x=round(30+(x-47)/SCALE[0],2), y=round(71.75+(y-50)/SCALE[1],2))
        step = bot.step(state, frame, now)
        assert step.state in {"QUEST_EXIT", "QUEST_WAIT", "INDOOR_SLAM", "WAIT"}
        for cmd in step.commands:
            if cmd.key == "W":
                held = cmd.op == "key_down"
            elif cmd.key in ("RIGHT","LEFT"):
                angle = (angle+(1 if cmd.key=="RIGHT" else -1)*cmd.hold_ms*.18)%360
                if not held:
                    now += cmd.hold_ms/1000
        if held:
            r = math.radians(angle)
            px, py = x, y
            for frac in np.linspace(.15, 1, 10):
                tx, ty = px+1.26*frac*math.sin(r), py-1.26*frac*math.cos(r)
                if not physical[round(ty*2), round(tx*2)]:
                    break
                x, y = tx, ty
    pytest.fail(f"Still inside at {x}, {y}")


def skeleton_at_wall():
    bot, snap, frame = scenario()
    return bot, replace(snap, x=32.94, y=63.30, quest_incomplete=3, objective_kill=True,
                        target_level=2, target_is_quest=True, target_in_melee=True,
                        strike_seq=7, auto_attack=False), frame


def strikes_in(step, snap):
    return sum(c.op == "mouse_click" and (c.x,c.y) == snap.cell(clean_bot.CommandCell.STRIKE)
               for c in step.commands)


@pytest.mark.parametrize("armed,expected", [(True,1), (False,2), (None,2)])
def test_no_error_no_damage_leaves_the_building_area(armed, expected):
    bot, snap, frame = skeleton_at_wall()
    if armed is None:
        snap = replace(snap, strike_seq=None, auto_attack=None)
    count = strikes_in(bot.step(snap, frame, 1), snap)
    snap = replace(snap, strike_seq=0 if armed is not None else None, auto_attack=armed)
    for t in (1.7, 2.4, 3.2, 4.1, 4.9, 5.2):
        step = bot.step(snap, frame, t)
        count += strikes_in(step, snap)
    assert count == expected and step.state == "QUEST_REROUTE"
    assert not bot.w_held
    result = next(e for e in bot.vision_events if e["event"] == "field_attack_result")
    assert result["received"] is (True if armed is not None else None)
    for t in (6, 9, 12):
        step = bot.step(snap, frame, t)
        assert step.state != "ENGAGE" and not strikes_in(step, snap)
        assert bot.quest_route[-1].x == 31.9 and not bot.tab_scan_active
    assert bot.field_attempts.avoid((snap.x,snap.y), 50)
    assert not bot.field_attempts.avoid((snap.x,snap.y), 96)


def test_los_failure_never_attacks_and_combat_preempts_cooldown():
    bot, snap, frame = skeleton_at_wall()
    step = bot.step(replace(snap, err_los=True), frame, 1)
    assert not strikes_in(step, snap) and step.state == "QUEST_REROUTE"
    assert bot.step(replace(snap, combat=True), frame, 2).state == "COMBAT"


def test_melee_damage_and_combat_preempt_the_timeout():
    bot, snap, frame = skeleton_at_wall()
    bot.step(snap, frame, 1)
    bot.step(replace(snap, target_hp_pct=80), frame, 5.2)
    assert not bot.field_attempts.blocked
    assert any(e.get("result") == "目标血量下降" for e in bot.vision_events)
    assert bot.step(replace(snap, combat=True, target_hp_pct=60), frame, 6).state == "COMBAT"
    assert not bot.field_attempts.blocked


def test_indoor_task_target_gets_a_chance_then_exit_keeps_new_field(monkeypatch):
    from visor.games.wow_classic.visual_obstacle import IndoorMinimapScan
    bot, snap, frame = skeleton_at_wall()
    indoor = False
    monkeypatch.setattr(clean_bot, "scan_indoor_minimap", lambda f:
                        IndoorMinimapScan(indoor, .8 if indoor else .05, 90, 30))
    for t, y in [(1,63.64), (2,63.44)]:
        bot.step(replace(snap, y=y, target_attackable=False), frame, t)
    bot._end_tab_scan()
    indoor = True
    snap = replace(snap, x=33.02, y=63.2)
    assert bot.step(snap, frame, 3).state == "ENGAGE"
    assert bot.step(snap, frame, 7.3).state == "QUEST_REROUTE"
    assert bot.step(snap, frame, 8).state == "QUEST_EXIT"
    assert bot.field_index == 2
    indoor = False
    for t, y in [(9,63.44),(10,63.64),(11,63.64)]:
        bot.step(replace(snap, x=32.94, y=y, target_attackable=False), frame, t)
    assert not bot._exiting() and bot.quest_route[-1].x == 31.9


def test_indoor_search_window_does_not_cool_the_next_distant_field():
    bot, snap, _ = skeleton_at_wall()
    bot.field_type = "skeleton"
    bot.indoor_trail.observe(snap.zone_hash, (snap.x, snap.y), True)
    snap = replace(snap, target_attackable=False)
    bot.field_index = 1
    assert bot._stay_for_field_target(snap, 1)
    bot.field_index = 2
    assert not bot._stay_for_field_target(snap, 12)
    assert bot.field_attempts.indoor_since is None


def test_all_field_cooldowns_expire_and_do_not_affect_other_quests():
    bot, snap, frame = skeleton_at_wall()
    bot.step(snap, frame, 1)
    spots = clean_bot.MISSION_ROUTES[2][1]
    for i, spot in enumerate(spots):
        bot.field_attempts.cool(spot, spot, 10+i)
    assert bot.field_attempts.choose(spots, 0, 60) is None
    assert bot.field_attempts.choose(spots, 1, 100) == 0
    bot.step(replace(snap, quest_key=24, objective_kill=False), frame, 61)
    assert bot.field_type == "boxes" and not bot.field_attempts.blocked


def test_observed_wall_rejects_same_approach_even_if_grid_allows_it(monkeypatch):
    bot, snap, frame = scenario()
    snap = replace(snap, x=32.14, y=64.76, turnin_code=3, target_attackable=False)
    monkeypatch.setattr(bot, "_heading", lambda *_: 204.)
    monkeypatch.setattr(bot.grid, "line_has_obstacle", lambda *args: False)
    steps, events = [], []
    for t in (1, 1.2, 1.8, 2.2, 2.65, 2.9, 3.2):
        steps.append(bot.step(snap, frame, t))
        events += bot.vision_events
    assert sum(e["event"] == "quest_contact" for e in events) == 1
    veto = next(e for e in events if e["event"] == "quest_wall_veto")
    assert abs(clean_bot.angle_diff_deg(204, veto["alternate"])) > 45
    assert not bot.w_held and bot.quest_travel.bypass
    assert bot.quest_route[-1].tag == "npc_sarvis"


def test_repeated_astar_bend_is_rejected_only_locally():
    travel = clean_bot.QuestTravel()
    travel.recent_bends = [((32.65,64.35), (32.66,64.4), 1.)]
    assert travel.repeated_bend((32.65,64.32), (32.66,64.4), 2.)
    assert not travel.repeated_bend((32.65,64.32), (32.66,64.4), 10.)
    assert not travel.repeated_bend((32.65,64.15), (32.66,64.4), 2.)


def test_single_mirrored_arrow_cannot_command_another_turn(monkeypatch):
    bot, snap, frame = scenario()
    bot.step(snap, frame, 1.)
    bot.turn_rate_dps = 198.6
    bot.est_heading = bot.last_minimap_raw = 257.8
    bot.turn_hold_net = bot.turn_hold_ms = 0
    bot._turn([], "LEFT", 256, before_heading=257.8, now=2., urgent=True)
    monkeypatch.setattr(clean_bot, "read_minimap_facing", lambda _:324.)
    assert bot._heading(frame, 2.5) == pytest.approx(207, abs=1.)
    assert bot._heading(frame, 2.5) == pytest.approx(207, abs=1.)
    assert bot.quest_travel.turn_until > 2.5 and bot.minimap_turn_bad_streak == 0
    monkeypatch.setattr(clean_bot, "read_minimap_facing", lambda _:206.)
    assert bot._heading(frame, 2.7) == 206.


def test_quest_stationary_heading_recovers_before_25_second_timeout(monkeypatch):
    bot, snap, frame = scenario()
    bot.step(snap, frame, 1)
    bot.w_held = False
    bot.minimap_arrow_untrusted_until = 29
    bot.est_heading = bot.last_gps_heading = None
    monkeypatch.setattr(clean_bot, "read_minimap_facing", lambda _:117.2)
    assert bot._heading(frame, 4.) is None
    assert bot._heading(frame, 4.2) is None
    assert bot._heading(frame, 4.4) == 117.2
    assert bot.minimap_arrow_untrusted_until == 0


def test_reach_box_from_edge_without_turning_into_house():
    bot, snap, frame = scenario()
    snap = replace(snap, x=32.65, y=64.30, quest_incomplete=2, quest_key=24,
                   quest_remaining=6, objective_kill=False, target_attackable=False)
    step = bot.step(snap, frame, 1)
    assert [c.op for c in step.commands] == ["mouse_move"]
    step = bot.step(replace(snap, object_needed=True), frame, 1.35)
    assert any(c.op == "mouse_click" and c.button == "right" for c in step.commands)
    assert not bot.w_held


def test_partial_turn_feedback_cannot_trigger_a_second_long_tap(monkeypatch):
    bot, snap, frame = scenario()
    bot.step(snap, frame, 1)
    bot.est_heading = bot.last_minimap_raw = 354.9
    bot.turn_hold_net = bot.turn_hold_ms = 0
    bot._turn([], "LEFT", 520, before_heading=354.9, now=2, urgent=True)
    monkeypatch.setattr(clean_bot, "read_minimap_facing", lambda _: 348.6)
    assert bot._heading(frame, 2.8) == pytest.approx(261.3)
    assert bot.quest_travel.turn_until > 2.8 and bot.turn_hold_net == -520
    monkeypatch.setattr(clean_bot, "read_minimap_facing", lambda _: 259.)
    assert bot._heading(frame, 3.) == 259.
    assert bot.turn_hold_net == 0


def test_repeated_rear_corner_reading_does_not_reverse_camp_turn(monkeypatch):
    bot, snap, frame = scenario()
    bot.step(snap, frame, 1)
    bot.est_heading = bot.last_minimap_raw = 82.5
    bot.turn_hold_net = bot.turn_hold_ms = 0
    bot._turn([], "RIGHT", 203, before_heading=82.5, now=2, urgent=True)
    monkeypatch.setattr(clean_bot, "read_minimap_facing", lambda _: 234.)
    for t in (2.4, 2.7, 3.4, 9.):
        assert bot._heading(frame, t) == pytest.approx(119.04)
    assert bot.turn_rate_dps == 180
    monkeypatch.setattr(clean_bot, "read_minimap_facing", lambda _: 122.)
    assert bot._heading(frame, 9.2) == 122.


def test_west_shop_door_does_not_turn_back_into_jamb(monkeypatch):
    """14:30 run. Outdoors at x=32.23, but still against the frame at 32.21."""
    from visor.games.wow_classic.visual_obstacle import IndoorMinimapScan
    from tests.test_wow_repair_camp import camp
    bot, snap, frame = camp()
    x, y, heading, held = 32.36, 66.40, 130., False
    bot.grid.exit_routes["bad"] = dict(zone=32560, points=[
        (32.36,66.40), (32.45,66.18), (32.23,66.25)])
    monkeypatch.setattr(clean_bot, "scan_indoor_minimap", lambda f:
                        IndoorMinimapScan(x > 32.23, .75 if x > 32.23 else .05, None, 0))
    events = []
    t = 1.
    for _ in range(90):
        _draw_minimap_arrow(frame, heading)
        step = bot.step(replace(snap,x=round(x,2),y=round(y,2)),frame,t)
        events.extend(bot.vision_events)
        dt = .2
        for cmd in step.commands:
            if cmd.key == "W":
                held = cmd.op == "key_down"
            elif cmd.key in ("RIGHT","LEFT"):
                assert not held
                if 32.17 < x < 32.26:
                    assert cmd.hold_ms < 150
                heading = (heading + (1 if cmd.key=="RIGHT" else -1)*cmd.hold_ms*.18)%360
                dt += cmd.hold_ms/1000
        if any(e["event"] == "quest_exit_done" for e in events):
            break
        if held:
            nx = x + math.sin(math.radians(heading))*dt*7/SCALE[0]
            ny = y - math.cos(math.radians(heading))*dt*7/SCALE[1]
            assert not (32.20 < nx < 32.26 and abs(ny-66.32)>.05)
            x, y = nx, ny
        t += dt
    assert x < 32.16 and y < 66.09 and not held
    assert [e["source"] for e in events if e["event"]=="quest_exit_start"] == ["repair_shop"]
    assert sum(e["event"]=="quest_exit_done" for e in events)==1


def test_exit_map_switch_needs_physical_clearance(monkeypatch):
    from visor.games.wow_classic.visual_obstacle import IndoorMinimapScan
    bot,snap,frame=scenario()
    monkeypatch.setattr(clean_bot, "scan_indoor_minimap", lambda f:
                        IndoorMinimapScan(False,.05,None,0))
    snap=replace(snap,x=33.2,y=63.4)
    bot.indoor_trail.observe(32560,(33.24,63.4),True)
    bot.indoor_search=True
    bot.exit_history=[(33.32,63.4)]
    bot.w_held=True
    for _ in range(3):
        bot.indoor_trail.observe(32560,(snap.x,snap.y),False)
    step=bot._leave_quest_building(snap,frame,5)
    assert not bot.w_held and bot._exiting()
    assert bot.quest_route[0].tag=="exit_clear" and bot.quest_route[0].x < 33.10
    assert step.commands[0].op=="key_up"
    assert not bot.grid.exit_routes
    bot.w_held=True
    step=bot._exit_blocked(snap,6)
    assert [c.op for c in step.commands]==["key_up"]
    assert bot.quest_route[0].tag=="exit_realign"


def test_repair_approaches_via_west_door_not_north_wall():
    from tests.test_wow_repair_camp import camp
    bot,snap,frame=camp()
    snap=replace(snap,x=32.33,y=66.13,low_durability=True)
    bot.step(snap,frame,1)
    assert [(p.x,p.y) for p in bot.quest_route[:-1]]==[
        clean_bot.SHOP_CORNER,clean_bot.SHOP_OUTSIDE,clean_bot.SHOP_INSIDE]


def test_exit_memory_does_not_send_player_on_lap_from_threshold():
    bot,snap,_=scenario()
    trail=bot.indoor_trail
    trail.observe(32560,(32.23,66.28),True)
    route=[(32.23,66.25),(32.42,66.18),(32.41,66.42),(32.23,66.28)]
    trail.remember(bot.grid,route)
    assert not bot.grid.exit_routes
    bot.grid.exit_routes["old"]=dict(zone=32560,points=route)
    assert not trail.recall(bot.grid,(32.23,66.25))


def test_outdoor_breadcrumb_cannot_reverse_at_jamb(monkeypatch):
    from visor.games.wow_classic.visual_obstacle import IndoorMinimapScan
    bot, snap, frame = scenario()
    monkeypatch.setattr(clean_bot, "scan_indoor_minimap", lambda f:
                        IndoorMinimapScan(False, .10, None, 0))
    monkeypatch.setattr(bot, "_heading", lambda *_: 270.)
    snap = replace(snap, x=32.21, y=66.25)
    bot.indoor_trail.observe(snap.zone_hash, (32.26,66.28), True)
    bot.exit_history = [(32.33,66.25)]
    bot.quest_route = [
        clean_bot.NavNode(id=-80, x=32.23, y=66.25, tag="exit_0"),
        clean_bot.NavNode(id=-81, x=32.45, y=66.18, tag="exit_1")]
    bot.w_held = True
    step = bot._leave_quest_building(snap,frame,5.)
    assert [(c.op,c.key) for c in step.commands] == [("key_up","W")]
    assert bot.quest_route[0].tag=="exit_clear"
    assert bot.quest_route[0].x < 32.11
    assert not bot.grid.exit_routes
