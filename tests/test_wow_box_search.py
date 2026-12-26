"""Regression cases from the Dec 13 Deathknell run."""
from dataclasses import replace

import numpy as np

from tests.test_wow_quest_plan import scenario
from visor.games.wow_classic import clean_bot
from visor.games.wow_classic.box_search import sample_box, visual_matches
from visor.games.wow_classic.indoor_slam import IndoorMinimapSLAM, _GRID_HALF, _GRID_SZ
from visor.games.wow_classic.local_map import LocalOccupancyGrid


def boxes(monkeypatch):
    bot, snap, frame = scenario()
    snap = replace(snap, x=32.9, y=63.9, quest_incomplete=None, quest_count=4,
                   quest_remaining=5, quest_key=24, objective_kill=False)
    monkeypatch.setattr(clean_bot, "box_candidates", lambda f: [(340, 420), (480, 430)])
    return bot, snap, frame


def click(bot, snap, frame):
    assert bot.step(snap, frame, 1).commands[-1].op == "mouse_move"
    result = bot.step(replace(snap, object_needed=True), frame, 1.3)
    assert any(c.op == "mouse_click" for c in result.commands)


def test_old_tooltip_cannot_authorize_new_pixel(monkeypatch):
    bot, snap, frame = boxes(monkeypatch)
    stale = replace(snap, object_needed=True)
    for t in (1, 1.3, 1.6):
        assert not any(c.op == "mouse_click" for c in bot.step(stale, frame, t).commands)
    result = bot.step(snap, frame, 1.9)
    assert result.commands[-1].x == 340
    assert any(c.op == "mouse_click" for c in bot.step(stale, frame, 2.2).commands)


def test_walk_inside_then_cast_then_counter_update(monkeypatch, tmp_path):
    bot, snap, frame = boxes(monkeypatch)
    click(bot, snap, frame)
    # Right click 09:22:02.621. Still moving after 4s, then inside a building.
    for t, x, y, ready in [(2.7,32.80,63.86,True), (5.3,33.02,63.37,True),
                           (6,33.06,63.22,True), (6.9,33.06,63.20,False),
                           (10,33.06,63.20,False), (11.1,33.06,63.20,True)]:
        snap = replace(snap, x=x, y=y, ready=ready)
        if t >= 6:
            monkeypatch.setattr(clean_bot, "scan_indoor_minimap",
                                lambda f: type("Scan", (), dict(is_indoor=True, void_frac=.5)))
        assert not bot.step(snap, frame, t).commands
        assert not bot._exiting() and not bot.indoor_search
    bot.step(replace(snap, quest_remaining=4), frame, 11.7)
    assert bot.box_search.pickup is None
    assert any(e["event"] == "field_progress" for e in bot.vision_events)
    path = tmp_path/"grid.json"
    bot.grid.save(path)
    grid = LocalOccupancyGrid.load(path)
    assert grid.box_sightings[0]["collected"] == [33.06,63.20]
    assert grid.box_sightings[0]["origin"] == [32.9,63.9]


def test_timeout_moves_on_and_does_not_learn_false_example(monkeypatch):
    bot, snap, frame = boxes(monkeypatch)
    click(bot, snap, frame)
    spot = bot.box_spots[bot.field_index]
    bot.step(snap, frame, 5.5)
    assert bot.box_search.cooldown[spot] > 6 and not bot.grid.box_sightings
    assert bot.box_search.pickup is None
    assert bot.field_index is None or bot.box_spots[bot.field_index] != spot
    assert any(e.get("result") == "timeout" for e in bot.vision_events)


def test_failed_sweep_expands_exploration(monkeypatch):
    bot, snap, frame = boxes(monkeypatch)
    bot._box_views(snap.zone_hash)
    initial = list(bot.box_spots)
    for i, spot in enumerate(initial):
        bot.box_search.finish(spot, i, "empty")
    bot._box_views(snap.zone_hash)
    idx = bot.box_search.choose(bot.box_spots, (snap.x,snap.y), 10)
    assert bot.box_spots[idx] not in initial


def test_template_follows_object_on_screen():
    frame = np.zeros((720,960,3), np.uint8)
    frame[284:316,304:336] = np.random.default_rng(42).integers(0,255,(32,32,3))
    patch = sample_box(frame, 320, 300)
    moved = np.roll(frame, 120, axis=1)
    hits = visual_matches(moved, [dict(patch=patch)])
    assert any(abs(x-440)<4 and abs(y-300)<4 for x,y in hits)


def test_indoor_push_cannot_override_repeated_wall():
    slam = IndoorMinimapSLAM()
    slam.zone_hash = 32560
    slam._last_now = 20
    slam.record_physical_block(32.92, 64.15, 60)
    slam.reset()
    mid = _GRID_HALF
    walk = np.ones((_GRID_SZ,_GRID_SZ), np.uint8)
    parent = {(mid+1,mid):(mid,mid), (mid,mid+1):(mid,mid)}
    assert slam._avoid_impact(32.92,64.15,65,21,walk,parent,walk) == 180
    assert slam._avoid_impact(32.92,64.15,65,21,walk,{},walk) is None
    assert slam._avoid_impact(32.92,64.15,65,120,walk,parent,walk) == 65
    assert not slam.hit_direction(32.92,64.15,240,21)

def test_learned_view_is_reused_but_needs_new_tooltip(monkeypatch):
    bot, snap, frame = boxes(monkeypatch)
    monkeypatch.setattr(clean_bot, "read_minimap_facing", lambda frame: 100)
    bot.grid.box_sightings.append(dict(zone=snap.zone_hash, origin=[32.9,63.9],
        facing=100, pixel=[.31,.45], patch=None, collected=[32.8,63.25]))
    probe = bot.step(snap, frame, 1)
    h, w = frame.shape[:2]
    assert [(c.op,c.x,c.y) for c in probe.commands] == [("mouse_move",round(.31*w),round(.45*h))]
    assert not any(c.op == "mouse_click" for c in bot.step(snap, frame, 1.3).commands)


def test_combat_interrupts_pickup(monkeypatch):
    bot, snap, frame = boxes(monkeypatch)
    click(bot, snap, frame)
    bot.step(replace(snap, combat=True), frame, 2)
    assert not bot.box_search.pickup
    assert any(e.get("result") == "interrupted" for e in bot.vision_events)
    assert not bot.grid.box_sightings


def test_unexpected_indoor_detour_retires_far_view(monkeypatch):
    bot, snap, frame = boxes(monkeypatch)
    bot.step(snap, frame, 1)
    spot = bot.box_spots[bot.field_index]
    monkeypatch.setattr(clean_bot, "scan_indoor_minimap",
                        lambda f: type("Scan", (), dict(is_indoor=True, void_frac=.5)))
    bot.step(replace(snap, y=64.25), frame, 1.4)
    assert spot in bot.box_search.cooldown and bot.field_index is None


def test_choose_an_unseen_side_and_stop_after_local_coverage(monkeypatch):
    bot, snap, _ = boxes(monkeypatch)
    search = bot.box_search
    pos = (snap.x, snap.y)
    assert search.next_pan(pos, 0, 1) == 75
    search.next_pan(pos, 74, 3)
    assert search.next_pan(pos, 359, 65) == -75
    search.next_pan(pos, 180, 66)
    assert search.next_pan(pos, 270, 67) is None
    assert search.next_pan(pos, 0, 300) == 75
