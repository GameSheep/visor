"""Repeat the fixed discovery probes on the current bot without sending inputs."""

import random
from dataclasses import replace

import cv2
import pytest

from tests.test_wow_unmapped_sweep_widens import _unknown, camp
from visor.games.wow_classic.local_map import LocalOccupancyGrid


def scene(seed, case, tmp_path):
    rng = random.Random(seed)
    b, s, f = camp()
    s = replace(
        _unknown(s),
        quest_key=rng.randrange(73, 98),
        x=35 + rng.uniform(0.1, 0.6),
        y=67 + rng.uniform(0.1, 0.5),
    )
    for j in range(5):
        if j:
            s = replace(s, x=s.x + 0.09)
        b.step(s, f, 1 + j * 0.5)
    x, y = b.grid.to_cell(s.x, s.y)
    if case == "map":
        # The east and north-east exits are walled. Other directions remain open.
        for dy in range(-4, 5):
            b.grid.blocked[x + 2, y + dy] = 1
    b.step(s, f, 46)
    p = b.quest_route[-1]
    wall = b.grid.line_has_obstacle(s.x, s.y, p.x, p.y)
    if case == "map":
        return "wall" if wall else "clear"
    s = replace(s, x=p.x, y=p.y)
    u, v = rng.randint(330, 430), rng.randint(370, 470)
    cv2.rectangle(f, (u - 24, v - 19), (u + 24, v + 19), (24, 230, 167), -1)
    if case == "decoy":
        cv2.rectangle(f, (705, 370), (816, 465), (55, 237, 42), -1)
    b.step(s, f, 48)
    hover = False
    clicked = False
    bad = False
    count = 2
    for j in range(9):
        if case == "interrupt" and j == 1:
            b.interrupt_observation()
        if clicked and case != "unrelated":
            count = 1
        if case == "unrelated" and j >= 3:
            count = 1
        a = replace(
            s, sample_seq=40 + j, quest_remaining=count, object_needed=hover and case != "unrelated"
        )
        st = b.step(a, f, 48.5 + j * 0.23)
        for c in st.commands:
            if c.op == "mouse_move":
                hover = abs(c.x - u) < 20 and abs(c.y - v) < 18
            if c.op == "mouse_click" and c.button == "right":
                if not hover or abs(c.x - u) > 20 or abs(c.y - v) > 18:
                    bad = True
                else:
                    clicked = True
    if bad:
        return "bad_click"
    if case in ("interrupt", "unrelated") and clicked:
        return "unexpected_click"
    if case in ("object", "decoy", "reuse") and not clicked:
        return "no_return" if case == "reuse" else "none"
    b.export_learned_state()
    dest = tmp_path / "map.json"
    b.grid.save(dest)
    other, _, _ = camp()
    other.grid = LocalOccupancyGrid.load(dest)
    other.import_learned_state()
    if case == "reuse":
        moved = replace(s, x=s.x - 0.67, quest_remaining=1)
        other.step(moved, f, 1)
        other.step(moved, f, 9)
        if other.quest_route:
            end = other.quest_route[-1]
            if other.grid.dist_yards(s.x, s.y, end.x, end.y) < 2:
                return "returned"
        return "no_return"
    if getattr(other, "discovery", None) and other.discovery.skills:
        return "verified"
    if other.quest_spawn_cells.get(s.quest_key):
        return "raw_count"
    return "clicked" if clicked else "none"


@pytest.mark.parametrize("seed", [1873, 2029, 4819, 5203, 7237])
@pytest.mark.parametrize(
    "case,expected",
    [
        ("map", "clear"),
        ("object", "verified"),
        ("decoy", "verified"),
        ("interrupt", "none"),
        ("unrelated", "none"),
        ("reuse", "returned"),
    ],
)
def test_discovery_replay(seed, case, expected, tmp_path):
    assert scene(seed, case, tmp_path) == expected
