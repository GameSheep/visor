"""Synthetic GPS, tooltip and task-counter evidence. No game executor."""

import math
from dataclasses import replace

import cv2
import pytest

from tests.test_wow_unmapped_sweep_widens import _unknown, camp
from visor.decision.discovery import Discovery, TrailMap
from visor.games.wow_classic.local_map import LocalOccupancyGrid


def test_directed_crossings_break_on_gap_teleport_and_zone():
    m = TrailMap()
    m.observe("A", (0, 0), 0, False)
    m.observe("A", (1, 0), 0.5, True)
    m.observe("A", (5, 0), 1, True)
    m.observe("A", (6, 0), 4, True)
    m.observe("B", (7, 0), 4.5, True)
    m.observe("B", None, 4.6, False)
    m.observe("B", (8, 0), 5, True)
    assert list(m.edges) == [("A", (0, 0), (1, 0))]
    assert m.frontier("B", (8, 0), set(), lambda a, b: True, lambda p: True) is None


def test_impossible_speed_and_scale_change_do_not_connect_neighbors():
    m = TrailMap()
    distance = lambda x, y, a, b: math.hypot(x - a, y - b)
    m.observe("A/40", (0, 0), 0, True, position=(0, 0), distance=distance)
    m.observe("A/40", (1, 0), 0.01, True, position=(4, 0), distance=distance)
    m.observe("A/50", (2, 0), 0.5, True, position=(8, 0), distance=distance)
    assert not m.edges


def test_same_sample_never_confirms_a_drop():
    m = Discovery()
    m.propose("a", "enemy", (2, 2), 3, 0, 1)
    for i in range(1, 4):
        assert m.observe("a", (2, 2), 2, i, 2, lambda *args: 0) is None
    assert not m.skills
    assert m.observe("a", (2, 2), 2, 4, 3, lambda *args: 0) == "verified"


def test_empty_atlas_replaces_retired_persistent_skill():
    b, _, _ = camp()
    b.grid.extra_meta["discovery"] = {"skills": [["stale", []]]}
    b.export_learned_state()
    assert b.grid.extra_meta["discovery"]["skills"] == []


def test_observed_route_reaches_frontier_and_does_not_invent_reverse_edges():
    m = TrailMap()
    for i in range(6):
        m.observe("A", (i, 0), i * 0.4, True)
    seen = {(i, 0) for i in range(6)}
    goal = lambda: m.frontier("A", (0, 0), seen, lambda a, b: True, lambda p: p == (5, 5))
    assert goal() == (5, 5)
    assert m.frontier("A", (0, 0), seen, lambda a, b: b != (3, 0), lambda p: p == (5, 5)) is None
    assert m.frontier("A", (5, 0), seen, lambda a, b: True, lambda p: p == (0, 5)) is None


def test_frontier_respects_wall_and_survives_map_reload(tmp_path):
    b, s, f = camp()
    s = _unknown(s)
    for i in range(5):
        b.step(replace(s, x=s.x + 0.09 * i), f, 1 + 0.5 * i)
    s = replace(s, x=s.x + 0.36)
    c = b.grid.to_cell(s.x, s.y)
    b.grid.blocked_edges[(*c, c[0] + 1, c[1])] = 1
    b.step(s, f, 46)
    event = next(e for e in b.vision_events if e["event"] == "survey_frontier")
    assert not b.grid.line_has_obstacle(s.x, s.y, *event["goal"])
    assert tuple(event["cell"]) not in b.grid.free
    b.export_learned_state()
    path = tmp_path / "atlas.json"
    b.grid.save(path)
    other, _, _ = camp()
    other.grid = LocalOccupancyGrid.load(path)
    other.import_learned_state()
    assert other.discovery.trail.edges == b.discovery.trail.edges
    assert other._survey_goal(s, 47) == tuple(event["goal"])


def prepare_object():
    b, s, f = camp()
    s = _unknown(s)
    cv2.rectangle(f, (380, 420), (450, 477), (15, 211, 240), -1)
    b.step(s, f, 1)
    b.step(s, f, 46)
    goal = b.quest_route[-1]
    s = replace(s, x=goal.x, y=goal.y)
    b.step(s, f, 48)
    step = b.step(replace(s, sample_seq=1), f, 48.5)
    assert [c.op for c in step.commands] == ["mouse_move"]
    return b, s, f


def test_object_proposal_needs_fresh_tooltip_and_confirmed_counter():
    b, s, f = prepare_object()
    step = b.step(replace(s, object_needed=True, sample_seq=2), f, 48.75)
    assert [c.op for c in step.commands] == ["mouse_click"]
    s = replace(s, quest_remaining=1)
    b.step(replace(s, sample_seq=3), f, 49.5)
    assert not b.discovery.skills
    b.step(replace(s, sample_seq=4), f, 50)
    task = b._discovery_task(s)
    assert b.discovery.recall(task)[0] == "object"
    assert not b.quest_spawn_cells.get(s.quest_key)
    b.export_learned_state()
    other, _, _ = camp()
    other.grid = b.grid
    other.import_learned_state()
    assert other._survey_goal(replace(s, x=s.x - 1), 60) == (s.x, s.y)
    assert not other.discovery.recall(other._discovery_task(replace(s, objective_stage2=True)))


@pytest.mark.parametrize("event", ["missing", "stale", "moved", "gap", "late", "combat"])
def test_no_speculative_click(event):
    b, s, f = prepare_object()
    state = replace(
        s,
        object_needed=event != "missing",
        sample_seq=1 if event == "stale" else 2,
        x=s.x + 0.2 if event == "moved" else s.x,
        combat=event == "combat",
    )
    if event == "gap":
        b.interrupt_observation()
    step = b.step(state, f, 50 if event == "late" else 48.75)
    assert not any(c.op == "mouse_click" and c.button == "right" for c in step.commands)
    assert not b.discovery.skills


@pytest.mark.parametrize(
    "event", ["good", "other", "stage", "zone", "bounce", "gap", "xp_only", "untagged"]
)
def test_enemy_credit_is_not_objective_proof(event):
    b, s, _ = camp()
    s = replace(_unknown(s), combat=True, target_is_quest=event != "untagged", sample_seq=1)
    b._observe_discovery(s, 1)
    after = replace(
        s,
        combat=False,
        target_dead=True,
        combat_credits=1,
        sample_seq=2,
        quest_remaining=2 if event == "xp_only" else 1,
        quest_key=88 if event == "other" else s.quest_key,
        objective_stage2=event == "stage",
        zone_hash=1 if event == "zone" else s.zone_hash,
    )
    b._observe_discovery(after, 2)
    if event == "gap":
        b.interrupt_observation()
    b._observe_discovery(
        replace(
            after, sample_seq=3, quest_remaining=2 if event == "bounce" else after.quest_remaining
        ),
        3,
    )
    assert bool(b.discovery.skills) == (event == "good")


def test_two_fresh_counterexamples_retire_a_stale_location():
    model = Discovery()
    dist = lambda x, y, a, b: math.hypot(x - a, y - b)
    model.propose("a", "loot", (1, 2), 4, 0, 0)
    model.observe("a", (1, 2), 3, 1, 1, dist)
    assert model.observe("a", (1, 2), 3, 2, 2, dist) == "verified"
    for start in (2, 9):
        model.propose("a", "loot", (1, 2), 3, start, start)
        for i in range(start + 1, start + 8):
            outcome = model.observe("a", (1, 2), 3, i, i, dist)
    assert outcome == "retired" and not model.recall("a")
