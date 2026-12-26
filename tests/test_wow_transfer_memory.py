import math
from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_wow_quest_plan import scenario
from visor.games.wow_classic import clean_bot
from visor.games.wow_classic.experience_coach import ExperienceMemory, ExperienceRecipe, ProgressAnomaly
from visor.games.wow_classic.transfer_memory import DetourMemory, HabitMemory, PolicyMemory
from visor.games.wow_classic.tirisfal_route import TIRISFAL_YARDS_PER_UNIT as SCALE
from visor.games.wow_classic.visual_obstacle import VisualCorridorScan

SCAN = VisualCorridorScan(True, (.5,) * 9, .8, .8, .2, True, False, 7, 30, .2, 0.)


def start(bot, snap, tag="field_scarlet"):
    wp = clean_bot.NavNode(id=-1, x=snap.x, y=snap.y - 1., tag=tag)
    bot.quest_route = [wp]
    bot.quest_travel = clean_bot.QuestTravel(waypoint=(wp.x, wp.y))
    return bot.quest_travel


def train(bot, snap):
    # Synthetic feedback. Only the right rear gap permits rejoining the route.
    for x in (31., 33., 35.):
        s = replace(snap, x=x)
        travel = start(bot, s)
        for expected in (85, 275, 125):
            direction = bot._try_detour(s, 1., 0, 1, 10, "wall", SCAN, 0)
            assert direction == expected
            if direction != 125:
                bot._settle_bypass(s, travel, travel.proposal, False, "collision")
                travel.end_bypass(True)
        proposal = travel.proposal
        travel.bypass.clear()
        travel.return_deadline = 9.
        assert travel.observe_progress(travel.departure_yd + 2, 4.) is None
        result = travel.observe_progress(travel.departure_yd - 3, 5.)
        assert result is True
        bot._settle_bypass(replace(s, y=s.y - .1), travel, proposal, result, "original_waypoint")


def test_wall_transfer_mirrored_restart_and_local_refutation(tmp_path, monkeypatch):
    bot, snap, frame = scenario()
    path = tmp_path / "memory.json"
    bot.experiences = ExperienceMemory(path)
    train(bot, snap)
    bot.experiences = ExperienceMemory(path)
    assert len(bot.experiences.detours.trials) == 6
    s = replace(snap, x=39.)
    mirror = replace(SCAN, left_risk=.2, right_risk=.8)
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **k: mirror)
    bot.last_visual_scan = SCAN
    travel = start(bot, s)
    travel.contacts_at = [((s.x, s.y), 0, 9.)]
    step = bot._drive_quest_leg(s, frame, 10., "test", 0)
    assert step.state == "QUEST_REROUTE"
    assert travel.proposal[2] == pytest.approx(235)
    event = next(e for e in reversed(bot.vision_events) if e["event"] == "bypass_transfer")
    assert event["support"] == 3 and event["chosen"] == 125
    bot._settle_bypass(s, travel, travel.proposal, False, "collision")
    bot.experiences = ExperienceMemory(path)
    start(bot, s)
    assert bot._try_detour(s, 20., 0, -1, 10, "wall", mirror, 0) == 275
    assert bot.vision_events[-1]["basis"] == "local_counterexample"


def test_veto_context_and_interruption(tmp_path):
    bot, snap, frame = scenario()
    bot.experiences = ExperienceMemory(tmp_path / "m.json")
    train(bot, snap)
    s = replace(snap, x=39.)
    for scan in (replace(SCAN, slope_continuity=.9), replace(SCAN, valid=False),
                 replace(SCAN, dead_end=True)):
        start(bot, s)
        assert bot._try_detour(s, 1., 0, 1, 10, "wall", scan, 0) == 85
    travel = start(bot, s, "cave_path")
    assert bot._try_detour(s, 1., 0, 1, 10, "wall", SCAN, 0) == 85
    assert travel.lesson is None
    travel = start(bot, s)
    travel.contacts_at = [((s.x, s.y), 125., 1.)]
    assert bot._try_detour(s, 2., 0, 1, 10, "wall", SCAN, 0) == 85
    bot._settle_bypass(s, travel, travel.proposal, False, "via_timeout")
    travel = start(bot, s)
    assert bot._try_detour(s, 3., 0, 1, 10, "wall", SCAN, 0) == 125
    bot.step(replace(s, combat=True), frame, 4.)
    assert travel.lesson is None and travel.proposal is None
    assert any(e["event"] == "bypass_cancelled" for e in bot.vision_events)
    assert len(bot.experiences.detours.trials) == 6


@pytest.mark.parametrize("changes,now", [
    ({"mode": 1}, 3.), ({"zone_hash": 100}, 3.), ({}, 22.),
])
def test_interrupted_leg_cannot_poison_local_memory(changes, now):
    bot, s, frame = scenario()
    travel = start(bot, s)
    assert bot._try_detour(s, 1., 0, 1, 10, "wall", SCAN, 0) == 85
    bot.step(replace(s, **changes), frame, now)
    assert travel.proposal is None and not travel.rejected
    assert not bot.experiences.detours.trials and not bot.experiences.failures.items


def test_independence_decay_and_reversal(monkeypatch):
    mem = DetourMemory()
    def prefer():
        return mem.preference(7, "wall", (45., 61.))[0]
    for i in range(100):
        mem.record(7, "wall", (31. + (i % 3) * .01, 61.), 85, False)
        mem.record(7, "wall", (31., 61.), 125, True)
    assert not prefer() and len(mem.trials) == 2
    for x in (33., 35.):
        mem.record(7, "wall", (x, 61.), 85, False)
        mem.record(7, "wall", (x, 61.), 125, True)
    assert prefer() and not mem.preference(9, "wall", (45., 61.))[0]
    mem.record(7, "wall", (33., 61.), 125, False)
    assert not prefer()
    mem.record(7, "wall", (33., 61.), 125, True)
    assert prefer()
    monkeypatch.setattr("visor.games.wow_classic.transfer_memory.time.time", lambda: 1e10)
    assert not prefer()


def test_old_failures_change_plan_without_escalating():
    bot, _, _ = scenario()
    mem = ExperienceMemory()
    anomaly = ProgressAnomaly("NO_XP_PROGRESS", 7, 35., 63., 4, 0, 0, 0, ["QUEST_SCAN"], "", 1.)
    def plan():
        anomaly.failed_sites = mem.failed_sites(anomaly)
        return bot.coach._heuristic_fallback(anomaly).plan_type
    for i in range(5):
        mem.recipes.append(ExperienceRecipe(str(i), 7, anomaly.kind, 35.+i, 63., 0.,
                                            "clear_and_unstuck", {}, "", fails=20))
        if i < 4:
            assert plan() == "clear_and_unstuck"
    assert plan() == "switch_band" and not anomaly.failed_attempts
    assert not mem.failed_sites(replace(anomaly, kind="SMALL_AREA_STUCK"))
    anomaly.recent_states.append("WALL_LEARN")
    assert plan() == "clear_and_unstuck"
    anomaly.recent_states.pop()
    mem.recipes[-1].wins = 1
    assert plan() == "clear_and_unstuck"


def drive_wall(memory, x, mirrored, monkeypatch, width=8, rate=180, *, zone=None, flank_wall_x=None):
    """Known contact at the middle of a wall. No A* or terrain recovery."""
    bot, snap, frame = scenario()
    bot.turn_rate_dps = rate
    bot.experiences = memory
    snap = replace(snap, x=x, zone_hash=zone if zone is not None else snap.zone_hash)
    travel = start(bot, snap)
    travel.contacts_at = [((snap.x, snap.y), 0., 1.)]
    heading = dx = dy = 0.
    now = 1.
    bot._heading = lambda f, t: heading
    bot._terrain_step = lambda *a: None
    bot.grid.line_has_obstacle = lambda *a: False
    scan = replace(SCAN, left_risk=.2, right_risk=.8) if mirrored else SCAN
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: scan)
    choices = []
    for _ in range(160):
        bot.now = now
        bot.vision_events.clear()
        state = replace(snap, x=x + dx/SCALE[0], y=snap.y + dy/SCALE[1])
        step = bot._navigate_quest(state, frame, now, "test")
        for event in bot.vision_events:
            if event["event"] == "quest_wall_veto":
                choices.append(event["alternate"])
            if event["event"] == "wall_extension":
                choices.append("extend")
            if event["event"] == "quest_bypass_verified" and event["success"]:
                assert event["gain_yd"] >= 1.5
                assert dy <= -1.5
                return choices, now - 1.
        dt = .17
        for cmd in step.commands:
            if cmd.key in ("RIGHT", "LEFT"):
                sign = 1 if cmd.key == "RIGHT" else -1
                heading = (heading + sign*cmd.hold_ms*bot.turn_rate_dps/1000) % 360
                dt += cmd.hold_ms/1000
        if bot.w_held:
            nx = dx + math.sin(math.radians(heading))*7*dt
            ny = dy - math.cos(math.radians(heading))*7*dt
            blocked_flank = flank_wall_x is not None and abs(nx) > flank_wall_x
            if (ny >= 0 or abs(nx) > width/2) and not blocked_flank:
                dx, dy = nx, ny
        now += dt
    pytest.fail(f"Failed to rejoin original route after {choices}")


def test_real_turns_preserve_wall_context_across_retries(tmp_path, monkeypatch):
    path = tmp_path / "memory.json"
    memory = ExperienceMemory(path)
    for x in (31., 33., 35.):
        assert drive_wall(memory, x, False, monkeypatch)[0] == [85, 275, 125]
    for x in (37., 39.):
        cold, cold_time = drive_wall(ExperienceMemory(), x, True, monkeypatch)
        learned, learned_time = drive_wall(ExperienceMemory(path), x, True, monkeypatch)
        assert cold == [275, 85, 235] and learned == [235]
        assert learned_time < cold_time


@pytest.mark.parametrize("rate", [145, 180, 220])
def test_wide_wall_rejoin_extends_on_the_same_clear_flank(monkeypatch, rate):
    memory = ExperienceMemory()
    bot, snap, _ = scenario()
    bot.experiences = memory
    train(bot, snap)
    choices, elapsed = drive_wall(memory, 39., True, monkeypatch, width=16, rate=rate)
    assert choices == [235, "extend"]
    assert elapsed < 12


def test_cross_zone_detour_transfer_and_zone_refutation(tmp_path, monkeypatch):
    mem = DetourMemory()
    for x in (31., 33., 35.):
        mem.record(7, "wall", (x, 61.), 85, False)
        mem.record(7, "wall", (x, 61.), 125, True)
    # Three sites suffice within zone 7, not across zones.
    assert mem.preference(7, "wall", (45., 61.))[0] is True
    assert mem.preference(9, "wall", (45., 61.))[0] is False
    # Fourth independent site unlocks conservative cross-zone transfer.
    mem.record(7, "wall", (37., 61.), 85, False)
    mem.record(7, "wall", (37., 61.), 125, True)
    prefer, basis, sup, ag = mem.preference(9, "wall", (45., 61.))
    assert prefer is True and basis == "cross_zone" and sup == 4 and ag == 0
    # A single failure in the new zone revokes both locally and for the rest of zone 9.
    mem.record(9, "wall", (45., 61.), 125, False)
    assert mem.preference(9, "wall", (45., 61.))[:2] == (False, "local_counterexample")
    assert mem.preference(9, "wall", (52., 61.))[0] is False

    # End-to-end real-turn simulation into an unseen zone.
    path = tmp_path / "xzone.json"
    exp = ExperienceMemory(path)
    for x in (31., 33., 35.):
        assert drive_wall(exp, x, False, monkeypatch)[0] == [85, 275, 125]
    # 4th site in the training zone succeeds directly on 125, confirming cross-zone readiness.
    assert drive_wall(exp, 37., False, monkeypatch)[0] == [125]
    cold, cold_t = drive_wall(ExperienceMemory(), 39., True, monkeypatch, zone=99901)
    learned, learned_t = drive_wall(ExperienceMemory(path), 39., True, monkeypatch, zone=99901)
    assert cold == [275, 85, 235] and learned == [235]
    assert learned_t < cold_t


def test_wide_wall_extension_no_poisoning_multi_extend_and_blocked_flank_refutation(tmp_path, monkeypatch):
    path = tmp_path / "wide.json"
    memory = ExperienceMemory(path)
    bot, snap, _ = scenario()
    bot.experiences = memory
    train(bot, snap)
    memory.save()

    # Site 1 (16 yd wall) clears via extension without poisoning the learned 125 preference.
    choices1, _ = drive_wall(ExperienceMemory(path), 39., True, monkeypatch, width=16)
    assert choices1 == [235, "extend"]
    # Site 2 (another 16 yd wall after reload) must still choose 235 first, not regress to 275/85.
    choices2, _ = drive_wall(ExperienceMemory(path), 41., True, monkeypatch, width=16)
    assert choices2 == [235, "extend"]
    # Site 3 (26 yd wall) clears using two bounded flank extensions along the original wall plane.
    choices3, elapsed3 = drive_wall(ExperienceMemory(path), 43., True, monkeypatch, width=26)
    assert choices3 == [235, "extend", "extend"]
    assert elapsed3 < 18

    # If the flank itself is blocked (L-corner), the failed extension MUST settle 125 as False
    # and trigger local_counterexample on the next attempt.
    reloaded = ExperienceMemory(path)
    b2, s2, frame2 = scenario()
    b2.experiences = reloaded
    s2 = replace(s2, x=45.)
    mirror = replace(SCAN, left_risk=.2, right_risk=.8)
    travel = start(b2, s2)
    assert b2._try_detour(s2, 1., 0, -1, 10, "wall", mirror, 0) == 235
    travel.bypass.clear()
    travel.return_deadline = 12.
    # Simulate colliding after moving 6 yd left (triggers wall_extension).
    s2_lat = replace(s2, x=s2.x - 6.0 / SCALE[0])
    travel.anchor, travel.anchor_at, travel.last_tick, travel.aim = (s2_lat.x, s2_lat.y), 2.0, 3.0, (travel.waypoint[0], travel.waypoint[1])
    b2.w_held = True
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: mirror)
    b2._drive_quest_leg(s2_lat, frame2, 3.5, "test", 0.)
    assert travel.extended_lesson is not None and travel.extensions == 1
    # Now the extension itself fails on collision -> must settle 125: False locally!
    b2._settle_bypass(s2_lat, travel, travel.proposal, False, "collision")
    travel.end_bypass(True)
    reloaded2 = ExperienceMemory(path)
    start(b2, s2)
    b2.experiences = reloaded2
    # Local counterexample revokes 125 preference (preferred=85); local FailureMemory also vetoes
    # the blocked left flank (~260 deg), so the bot cleanly tries the opposite flank (85 deg).
    assert b2._try_detour(s2, 20., 0, -1, 10, "wall", mirror, 0) == 85
    ev = next(e for e in reversed(b2.vision_events) if e["event"] == "bypass_transfer")
    assert ev["basis"] == "local_counterexample" and ev["preferred"] == 85


def test_wall_hop_habit_learns_skips_tall_walls_keeps_low_curbs_and_cancels_on_combat(tmp_path, monkeypatch):
    path = tmp_path / "hop.json"
    blocked_scan = VisualCorridorScan(True, (.8,) * 9, .8, .8, .2, True, False, 7, 30, .2, 0.)
    open_scan = VisualCorridorScan(True, (.15,) * 9, .2, .2, .2, False, False, 4, 0, .1, 0.)

    # Train 3 independent sites where hopping into a blocked wall fails.
    for x in (31., 33., 35.):
        bot, snap, frame = scenario()
        bot.mode = "walk"
        bot.vision_first = True
        bot.experiences = ExperienceMemory(path)
        s = replace(snap, x=x, target_attackable=False, target_hp_pct=0, target_in_melee=False)
        bot._heading = lambda f, t: 0.
        monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: blocked_scan)
        # First wall_push triggers WALL_HOP and opens a hop_trial.
        bot.push_stall_windows = 2
        bot.w_held = True
        step1 = bot._handle_vision_first(s, frame, 10., 1280, 960)
        assert step1.state == "WALL_HOP"
        assert bot.hop_trial is not None
        # Stalling again at the same spot settles hop_trial=False and escalates to SLOPE_CLIMB.
        bot.push_stall_windows = 2
        bot.w_held = True
        step2 = bot._handle_vision_first(s, frame, 12.2, 1280, 960)
        assert step2.state == "SLOPE_CLIMB"
        assert any(e["event"] == "habit_lesson" and e["family"] == "wall_hop" and not e["success"]
                   for e in bot.vision_events)

    # Unseen 4th site: blocked wall skips WALL_HOP directly to SLOPE_CLIMB.
    bot4, snap4, frame4 = scenario()
    bot4.mode = "walk"
    bot4.vision_first = True
    bot4.experiences = ExperienceMemory(path)
    s4 = replace(snap4, x=39., target_attackable=False, target_hp_pct=0, target_in_melee=False)
    bot4._heading = lambda f, t: 0.
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: blocked_scan)
    bot4.push_stall_windows = 2
    bot4.w_held = True
    step4 = bot4._handle_vision_first(s4, frame4, 10., 1280, 960)
    assert step4.state == "SLOPE_CLIMB"
    assert any(e["event"] == "habit_transfer" and e["family"] == "wall_hop" and e["chosen"] == "skip_hop"
               for e in bot4.vision_events)

    # Same unseen 4th site with an OPEN low curb: still executes WALL_HOP and records success on forward progress!
    bot_curb, snap_c, frame_c = scenario()
    bot_curb.mode = "walk"
    bot_curb.vision_first = True
    bot_curb.experiences = ExperienceMemory(path)
    sc = replace(snap_c, x=39., target_attackable=False, target_hp_pct=0, target_in_melee=False)
    bot_curb._heading = lambda f, t: 0.
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: open_scan)
    bot_curb.push_stall_windows = 2
    bot_curb.w_held = True
    step_c = bot_curb._handle_vision_first(sc, frame_c, 10., 1280, 960)
    assert step_c.state == "WALL_HOP"
    bot_curb.w_held = True
    bot_curb._observe_obstacle_trials(replace(sc, y=sc.y - 2.5 / SCALE[1]), 11.0)
    assert any(e["event"] == "habit_lesson" and e["family"] == "wall_hop" and e["success"]
               for e in bot_curb.vision_events)

    # Combat interruption cancels hop_trial without recording failure.
    before_n = len(ExperienceMemory(path).habits.trials)
    bot_int, snap_i, frame_i = scenario()
    bot_int.mode = "walk"
    bot_int.vision_first = True
    bot_int.experiences = ExperienceMemory(path)
    si = replace(snap_i, x=43., target_attackable=False, target_hp_pct=0, target_in_melee=False)
    bot_int._heading = lambda f, t: 0.
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: open_scan)
    bot_int.push_stall_windows = 2
    bot_int.w_held = True
    assert bot_int._handle_vision_first(si, frame_i, 10., 1280, 960).state == "WALL_HOP"
    assert bot_int.hop_trial is not None
    bot_int._observe_obstacle_trials(replace(si, combat=True), 11.0)
    assert bot_int.hop_trial is None
    assert len(ExperienceMemory(path).habits.trials) == before_n

    # 4th blocked-wall failure enables cross-zone transfer; a local win in the new zone immediately clears it.
    hm = ExperienceMemory(path).habits
    ctx = "blocked/steep=False/push=True"
    assert hm.should_avoid(99902, "wall_hop", ctx, (40., 60.), action="hop")[0] is False
    hm.record(snap4.zone_hash, "wall_hop", ctx, (45., 61.), "hop", False)
    assert hm.should_avoid(99902, "wall_hop", ctx, (40., 60.), action="hop")[:2] == (True, "cross_zone")
    hm.record(99902, "wall_hop", ctx, (40., 60.), "hop", True)
    assert hm.should_avoid(99902, "wall_hop", ctx, (40., 60.), action="hop")[:2] == (False, "local_win")


def test_slope_escape_habit_transfers_wide_turn_and_reverts_on_local_counterexample(tmp_path, monkeypatch):
    path = tmp_path / "slope.json"
    steep_scan = replace(SCAN, slope_continuity=.75)

    def trigger_slope(bot, s, frame, t):
        bot.last_hop_at = t - 0.5  # bypass WALL_HOP to exercise SLOPE_CLIMB directly
        bot.move_probe_pos = None
        bot.push_stall_windows = 0
        bot.w_held = True
        bot.last_nav_pos = (s.x, s.y)
        bot.last_nav_check_at = t - 1.5
        return bot._handle_vision_first(replace(s, y=s.y - 1.4 / SCALE[1]), frame, t, 1280, 960)

    for x in (31., 33., 35.):
        bot, snap, frame = scenario()
        bot.mode = "walk"
        bot.vision_first = True
        bot.experiences = ExperienceMemory(path)
        s = replace(snap, x=x, target_attackable=False, target_hp_pct=0, target_in_melee=False)
        bot._heading = lambda f, t: 0.
        monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: steep_scan)
        # Streak 1 shallow (55 deg) stalls -> streak 2 wide (110 deg) escapes >= 5 yd.
        st1 = trigger_slope(bot, s, frame, 10.)
        assert st1.state == "SLOPE_CLIMB" and "55°" in st1.reason
        st2 = trigger_slope(bot, s, frame, 12.)
        assert st2.state == "SLOPE_CLIMB" and "110°" in st2.reason
        bot._observe_obstacle_trials(replace(s, x=s.x + 6.0 / SCALE[0]), 14.0)
        assert any(e["event"] == "habit_lesson" and e["family"] == "slope_escape"
                   and e["action"] == "wide" and e["success"] for e in bot.vision_events)

    # Unseen 4th site: immediately starts SLOPE_CLIMB at 110 deg!
    bot4, snap4, frame4 = scenario()
    bot4.mode = "walk"
    bot4.vision_first = True
    bot4.experiences = ExperienceMemory(path)
    s4 = replace(snap4, x=39., target_attackable=False, target_hp_pct=0, target_in_melee=False)
    bot4._heading = lambda f, t: 0.
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: steep_scan)
    st4 = trigger_slope(bot4, s4, frame4, 10.)
    assert st4.state == "SLOPE_CLIMB" and "110°" in st4.reason
    assert any(e["event"] == "habit_transfer" and e["family"] == "slope_escape" and e["chosen"] == "wide"
               for e in bot4.vision_events)

    # Local counterexample: if 110 deg fails at this spot, next visit reverts to shallow 55 deg.
    trigger_slope(bot4, s4, frame4, 12.)
    bot5, snap5, frame5 = scenario()
    bot5.mode = "walk"
    bot5.vision_first = True
    bot5.experiences = ExperienceMemory(path)
    s5 = replace(snap5, x=39., target_attackable=False, target_hp_pct=0, target_in_melee=False)
    bot5._heading = lambda f, t: 0.
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: steep_scan)
    st5 = trigger_slope(bot5, s5, frame5, 10.)
    assert st5.state == "SLOPE_CLIMB" and "55°" in st5.reason
    assert any(e["event"] == "habit_transfer" and e["basis"] == "local_counterexample"
               for e in bot5.vision_events)


def test_terrain_skirt_habit_prefers_100_deg_and_cancels_on_combat(tmp_path, monkeypatch):
    path = tmp_path / "terrain.json"
    steep_scan = replace(SCAN, slope_continuity=.75)
    mem = ExperienceMemory(path)
    ctx = "blocked/steep=True"
    for x in (31., 33., 35.):
        mem.habits.record(32560, "terrain_skirt", ctx, (x, 61.), "78", False)
        mem.habits.record(32560, "terrain_skirt", ctx, (x, 61.), "100", True)
    mem.save()

    bot, snap, frame = scenario()
    bot.experiences = ExperienceMemory(path)
    s = replace(snap, x=39., y=61., zone_hash=32560)
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: steep_scan)
    bot.w_held = True
    bot.terrain.kind = "slip"
    bot.terrain.lateral = 3.0
    step = bot._terrain_step(s, frame, 10., ("walk",), 0.)
    assert step.state == "TERRAIN_SKIRT"
    assert bot.terrain.angle == 100
    assert bot.terrain_trial is not None
    assert any(e["event"] == "habit_transfer" and e["family"] == "terrain_skirt" and e["chosen"] == "100"
               for e in bot.vision_events)

    # Combat cancels terrain_trial without poisoning HabitMemory.
    before_n = len(bot.experiences.habits.trials)
    bot._terrain_step(replace(s, combat=True), frame, 11., ("walk",), 0.)
    assert bot.terrain_trial is None
    assert len(bot.experiences.habits.trials) == before_n

    # Local failure of 100 deg at (39, 61) reverts next slip there to 78 deg.
    bot.w_held = True
    bot.terrain.kind = "slip"
    bot.terrain.lateral = 3.0
    assert bot._terrain_step(s, frame, 15., ("walk",), 0.).state == "TERRAIN_SKIRT"
    # Expire the contour leg without progress -> terrain_end(reached=False) settles 100: False.
    bot._terrain_step(s, frame, 15.5, ("walk",), 0.)
    bot._terrain_step(s, frame, 20., ("walk",), 0.)
    assert any(e["event"] == "habit_lesson" and e["family"] == "terrain_skirt"
               and e["action"] == "100" and not e["success"] for e in bot.vision_events)
    bot.terrain.resume_after = 0.0
    bot.w_held = True
    bot.terrain.kind = "slip"
    bot.terrain.lateral = 3.0
    bot._terrain_step(s, frame, 25., ("walk",), 0.)
    assert bot.terrain.angle == 78


def test_policy_induction_llm_override_cross_zone_and_real_experiences_replay(tmp_path):
    # 1. Read-only replay of real profiles/wow-map/experiences.json (never writes to repo file!).
    real_path = Path("profiles/wow-map/experiences.json")
    if real_path.is_file():
        before_bytes = real_path.read_bytes()
        ro_mem = ExperienceMemory()
        ro_mem.load(real_path)
        ro_mem.path = None
        anom = ProgressAnomaly(
            "NO_XP_PROGRESS", 32560, 35.0, 63.0, 6, 34, 2, 16,
            ["VISION_DETOUR", "QUEST_SCAN"], "90s no xp", 100.0,
        )
        failed = ro_mem.failed_sites(anom)
        assert failed["clear_and_unstuck"] >= 15
        assert failed["set_objective"] >= 13
        assert failed["macro_keys"] >= 5
        assert "switch_band(+1)" not in failed
        # SMALL_AREA_STUCK has real wins for clear_and_unstuck and set_objective -> not blacklisted.
        small = replace(anom, kind="SMALL_AREA_STUCK")
        assert "clear_and_unstuck" not in ro_mem.failed_sites(small)
        assert "set_objective" not in ro_mem.failed_sites(small)

        # Even if LLM proposes zero-win clear_and_unstuck or set_objective at an unseen spot,
        # CleanBot overrides to switch_band(+1) without incrementing failed_attempts.
        bot, snap, _ = scenario()
        bot.experiences = ro_mem
        s = replace(snap, zone_hash=32560, x=35.0, y=63.0)
        for bad_type, bad_args in (
            ("clear_and_unstuck", {}),
            ("set_objective", {"rel_deg": 15.0, "dist_yd": 45.0, "kind": "quest_area"}),
        ):
            bot.vision_events.clear()
            bad_rec = ExperienceRecipe("llm_" + bad_type, 32560, "NO_XP_PROGRESS", 35.0, 63.0, 24.0,
                                       bad_type, bad_args, "llm repeat", source="llm")
            bot._activate_experience_recipe(bad_rec, anom, s, 100.0, 1280, 960, replayed=False)
            assert bot.coach_active_recipe.plan_type == "switch_band"
            assert not anom.failed_attempts
            ev = next(e for e in bot.vision_events if e["event"] == "policy_override")
            assert ev["original"] == bad_type and ev["chosen"] == "switch_band(+1)"

        # Legacy recipes must still respect WALL_LEARN situation safety.
        wall_anom = replace(anom, recent_states=["WALL_LEARN"])
        wall_rec = ExperienceRecipe("llm_wall", 32560, "NO_XP_PROGRESS", 35.0, 63.0, 24.0,
                                    "clear_and_unstuck", {}, "wall", source="llm")
        bot.vision_events.clear()
        bot._activate_experience_recipe(wall_rec, wall_anom, s, 110.0, 1280, 960, replayed=False)
        assert bot.coach_active_recipe.plan_type == "clear_and_unstuck"
        assert real_path.read_bytes() == before_bytes

    # 2. Positive cross-site and cross-zone policy transfer + local counterexample + hearthstone guard.
    path = tmp_path / "policy.json"
    mem = ExperienceMemory(path)
    for i, x in enumerate((31., 33., 35., 37.)):
        a = ProgressAnomaly("NO_XP_PROGRESS", 32560, x, 63., 5, 10, 1, 2, ["VISION_DETOUR"], "", float(i))
        bad = ExperienceRecipe(f"b{i}", 32560, a.kind, x, 63., 0., "clear_and_unstuck", {}, "", source="llm")
        good = ExperienceRecipe(f"g{i}", 32560, a.kind, x, 63., 0., "switch_band", {"delta": 1}, "", source="llm")
        mem.record_outcome(bad, succeeded=False, now=float(i), anomaly=a)
        mem.record_outcome(good, succeeded=True, now=float(i + 1), anomaly=a)

    # Reload into a brand-new zone (99001): transfers switch_band(+1) via cross_zone.
    reloaded = ExperienceMemory(path)
    new_zone_anom = ProgressAnomaly("NO_XP_PROGRESS", 99001, 42., 58., 8, 20, 1, 3, ["VISION_DETOUR"], "", 50.)
    new_zone_anom.failed_sites = reloaded.failed_sites(new_zone_anom)
    new_zone_anom.policy_summary = reloaded.summarize_lessons(new_zone_anom)
    new_zone_anom.policy_advice = reloaded.advise_policy(new_zone_anom)
    assert new_zone_anom.policy_advice["policy"] == "switch_band(+1)"
    assert new_zone_anom.policy_advice["basis"] == "cross_zone"
    bot, snap, _ = scenario()
    bot.experiences = reloaded
    rec = bot.coach._heuristic_fallback(new_zone_anom)
    assert rec.plan_type == "switch_band" and rec.source == "transfer"
    bot._activate_experience_recipe(rec, new_zone_anom, replace(snap, zone_hash=99001, x=42., y=58.),
                                    50., 1280, 960, replayed=False)
    assert any(e["event"] == "policy_transfer" and e["basis"] == "cross_zone" for e in bot.vision_events)

    # Local failure at (42, 58) immediately revokes the transferred preference there.
    reloaded.record_outcome(rec, succeeded=False, now=70., anomaly=new_zone_anom)
    assert reloaded.advise_policy(new_zone_anom) == {}

    # Hearthstone must NOT be promoted on 0 failed_attempts even after 4 wins.
    hs_mem = ExperienceMemory()
    for i, x in enumerate((31., 33., 35., 37.)):
        a = ProgressAnomaly("SMALL_AREA_STUCK", 32560, x, 63., 5, 10, 1, 2, ["VISION_DETOUR"], "", float(i))
        hs = ExperienceRecipe(f"hs{i}", 32560, a.kind, x, 63., 24., "use_hearthstone", {}, "")
        hs_mem.record_outcome(hs, succeeded=True, now=float(i), anomaly=a)
    probe0 = ProgressAnomaly("SMALL_AREA_STUCK", 32560, 45., 63., 5, 10, 1, 2, ["VISION_DETOUR"], "", 10.)
    assert hs_mem.advise_policy(probe0) == {}
    probe2 = replace(probe0, failed_attempts=["a", "b"])
    assert hs_mem.advise_policy(probe2)["policy"] == "use_hearthstone"

    # Anti-deadlock + re-verification: if all alternatives are avoided, allow execution; a win clears avoidance.
    all_mem = ExperienceMemory()
    for i, x in enumerate((31., 33., 35., 37.)):
        a = ProgressAnomaly("NO_XP_PROGRESS", 32560, x, 63., 5, 10, 1, 2, ["VISION_DETOUR"], "", float(i))
        for ptype, pargs in (("clear_and_unstuck", {}), ("switch_band", {"delta": 1})):
            r = ExperienceRecipe(f"{ptype}{i}", 32560, a.kind, x, 63., 0., ptype, pargs, "")
            all_mem.record_outcome(r, succeeded=False, now=float(i), anomaly=a)
    unseen = ProgressAnomaly("NO_XP_PROGRESS", 32560, 45., 63., 5, 10, 1, 2, ["VISION_DETOUR"], "", 20.)
    cand = ExperienceRecipe("retry", 32560, unseen.kind, 45., 63., 0., "clear_and_unstuck", {}, "", source="llm")
    bot.experiences = all_mem
    bot.vision_events.clear()
    bot._activate_experience_recipe(cand, unseen, replace(snap, zone_hash=32560, x=45., y=63.),
                                    20., 1280, 960, replayed=False)
    assert bot.coach_active_recipe.plan_type == "clear_and_unstuck"
    assert not any(e["event"] == "policy_override" for e in bot.vision_events)
    all_mem.record_outcome(cand, succeeded=True, now=40., anomaly=unseen)
    assert "clear_and_unstuck" not in all_mem.failed_sites(unseen)


def test_wow_bot_event_formatter_handles_all_transfer_events():
    import scripts.wow_bot as wow_bot

    events = [
        {"event": "bypass_transfer", "basis": "cross_zone", "support": 4, "against": 0, "preferred": 125, "chosen": 125},
        {"event": "bypass_lesson", "pos": [39.0, 61.0], "angle": 125, "success": True, "reason": "wall_extension_cleared", "extended": True},
        {"event": "wall_extension", "lateral_yd": -6.2, "bearing": 270.0, "count": 2},
        {"event": "habit_transfer", "family": "wall_hop", "context": "blocked/steep=False/push=True", "basis": "cross_zone", "chosen": "skip_hop"},
        {"event": "habit_lesson", "family": "slope_escape", "pos": [39.0, 61.0], "action": "wide", "success": True, "reason": "escaped"},
        {"event": "policy_override", "anomaly": "NO_XP_PROGRESS", "original": "clear_and_unstuck", "chosen": "switch_band(+1)", "fail_sites": 16, "scope": "other_sites", "basis": "avoid_zero_win"},
        {"event": "policy_transfer", "anomaly": "NO_XP_PROGRESS", "policy": "switch_band(+1)", "basis": "cross_zone", "win_sites": 4, "fail_sites": 0},
    ]
    for ev in events:
        text = wow_bot._format_vision_event(ev)
        assert isinstance(text, str) and len(text) > 5
