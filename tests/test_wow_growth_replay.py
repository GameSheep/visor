"""Seeded offline curriculum. The policy sees pixels and observations, never the answer key."""

import random
from dataclasses import replace

import cv2
import pytest

from tests.test_wow_unmapped_sweep_widens import _unknown, camp
from visor.games.wow_classic.local_map import LocalOccupancyGrid

SEEDS = [15173, 17431, 19739, 21017, 24121]
HOLDOUT = [31039, 42307, 50383, 62311, 79973]
# RGB order is immaterial. Choose a different useful appearance for each curriculum.
PALETTE = [(25, 210, 220), (190, 212, 15), (220, 40, 205), (35, 230, 60), (38, 120, 240)]


def episode(
    seed,
    index,
    source=None,
    output=None,
    *,
    control="quiet",
    feedback="success",
    decoys=0,
    stage=False,
    swap=False,
):
    rng = random.Random(seed * 100 + index)
    colors = PALETTE.copy()
    random.Random(seed).shuffle(colors)
    if swap:
        colors[0], colors[1] = colors[1], colors[0]
    b, s, f = camp()
    if source:
        b.grid = LocalOccupancyGrid.load(source)
        b.import_learned_state()
    s = replace(
        _unknown(s),
        quest_key=73 + index,
        zone_hash=100 + index,
        x=rng.uniform(32, 45),
        y=rng.uniform(55, 67),
        objective_stage2=stage,
        any_quest_complete=False,
    )
    b.step(s, f, 1)
    b.step(s, f, 46)
    goal = b.quest_route[-1]
    s = replace(s, x=goal.x, y=goal.y)
    positions = [(355, 375), (752, 388), (402, 580), (784, 588)]
    rng.shuffle(positions)
    for k, (x, y) in enumerate(positions[: decoys + 1]):
        width = 25 if k == 0 else 42 + 5 * k
        col = tuple(int(v * rng.uniform(0.99, 1.01)) for v in colors[k])
        cv2.rectangle(f, (x - width, y - width + 6), (x + width, y + width - 6), col, -1)
    if control:
        # Simulate a pre-existing input cooldown. The controller does not insert a wait.
        b.next_action_at = 56
        for seq in range(1, 8):
            n = 3 if control == "external" and seq < 5 else 2
            idle = b.step(replace(s, sample_seq=seq, quest_remaining=n), f, 48 + seq)
            assert not idle.commands
    b.step(s, f, 56)
    aim = positions[0]

    def hit(c):
        return abs(c.x - aim[0]) < 15 and abs(c.y - aim[1]) < 15

    hover = clicked = bad = False
    hovers = 0
    verified = False
    for j in range(9):
        n = 1 if clicked and feedback == "success" else 2
        state = replace(
            s, sample_seq=10 + j, quest_remaining=n, object_needed=hover and feedback != "silent"
        )
        step = b.step(state, f, 56.3 + j * 0.24)
        for c in step.commands:
            if c.op == "mouse_move":
                hover = hit(c)
                hovers += 1
            if c.op == "mouse_click" and c.button == "right":
                bad |= not hover or not hit(c) or feedback == "silent"
                clicked = True
        verified |= any(
            e["event"] == "objective_validation" and e["result"] == "verified"
            for e in b.vision_events
        )
        if feedback == "gap" and clicked:
            b.interrupt_observation()
            break
        if verified:
            break
    if feedback == "failure":
        for j in range(4):
            b.step(replace(s, sample_seq=25 + j), f, 59 + j * 1.6)
    if output:
        b.export_learned_state()
        b.grid.save(output)
    assert not bad
    return hovers, clicked, verified


def evaluate(seed, d):
    def train(name, ids, source=None, **kw):
        for i in ids:
            dest = d / f"{name}-{i}.json"
            _, clicked, verified = episode(
                seed, i, source, dest, decoys=(i % 3 if seed in HOLDOUT else 0), **kw
            )
            assert clicked and verified == (kw.get("feedback", "success") == "success")
            source = dest
        return source

    def probe(source, **kw):
        return episode(seed, 20, source, control=None, **kw)

    partial = train("positive", [1, 2])
    learned = train("positive", [3], partial)
    passive = train("passive", [1, 2, 3], control="external")
    gaps = train("gap", [1, 2, 3], feedback="gap")
    reversed_env = train("change", [4, 5], learned, feedback="failure")
    adapted = train("adapt", [6, 7, 8], reversed_env, swap=True)
    return {
        "transfer": probe(learned, decoys=1) == (1, True, True),
        "clutter": probe(learned, decoys=3) == (1, True, True),
        "insufficient": probe(partial, decoys=1) == (2, True, True),
        "external": probe(passive, decoys=1) == (2, True, True),
        "interrupted": probe(gaps, decoys=1) == (2, True, True),
        "different_stage": probe(learned, decoys=1, stage=True) == (2, True, True),
        "no_tooltip": not probe(learned, decoys=1, feedback="silent")[1],
        "retire": probe(reversed_env, decoys=1) == (2, True, True),
        "relearn": probe(adapted, decoys=3, swap=True) == (1, True, True),
    }


@pytest.mark.parametrize("seed", SEEDS + HOLDOUT)
def test_growth(seed, tmp_path):
    results = evaluate(seed, tmp_path)
    assert all(results.values()), results
