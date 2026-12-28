"""Outcome-based decision replay. No executor, model or game client."""

import random
from dataclasses import replace

import cv2
import pytest

from tests.test_wow_ghost_recovery import clicked
from tests.test_wow_unmapped_sweep_widens import _unknown, camp
from visor.games.wow_classic.lamp_state import CommandCell

SEEDS = [1511, 3323, 4397, 5971, 7901]
CASES = [
    "sell_resume",
    "defer",
    "stale",
    "new_target",
    "relocate",
    "delayed",
    "wrong_reward",
    "right_reward",
]


def run(case, seed):
    rng = random.Random(seed)
    b, s, f = camp()
    s = replace(
        _unknown(s),
        quest_key=rng.randrange(73, 98),
        any_quest_complete=False,
        x=rng.uniform(35.3, 36),
        y=rng.uniform(67.5, 68.4),
    )
    if case in ("sell_resume", "defer", "stale"):
        s = replace(s, free_bag_slots=0, alternate_key=rng.choice([69, 106]))
        if case == "sell_resume":
            s = replace(
                s,
                x=32.4 + rng.uniform(-0.01, 0.01),
                y=66.22,
                vendor_needed=True,
                has_grey_trash=True,
            )
        b.step(replace(s, sample_seq=1), f, 1)
        step = b.step(replace(s, sample_seq=1 if case == "stale" else 2), f, 2)
        switch = clicked(step, s, CommandCell.SWITCH_OBJECTIVE)
        if case == "stale":
            return not switch and not b.yields.pending
        if case == "defer":
            if not switch:
                return False
            b.step(replace(s, sample_seq=3, quest_key=s.alternate_key, objective_kill=True), f, 3)
            return b.plan_key == s.alternate_key and not b.yields.pending
        if switch or not any(c.op == "mouse_move" for c in step.commands):
            return False
        view = replace(s, sample_seq=3, hover_friendly=True, hover_npc=5)
        step = b.step(view, f, 2.3)
        if not any(c.op == "mouse_click" and c.button == "right" for c in step.commands):
            return False
        panel = replace(s, service_panel=True, ready=False)
        sell = b.step(replace(panel, sample_seq=4), f, 5)
        if not clicked(sell, s, CommandCell.LOOT_OR_DIALOG) or clicked(sell, s, CommandCell.REPAIR):
            return False
        b.step(replace(panel, sample_seq=5, free_bag_slots=2), f, 6)
        next_step = b.step(
            replace(s, sample_seq=6, free_bag_slots=2, vendor_needed=False, has_grey_trash=False),
            f,
            7,
        )
        return b.plan_key == s.quest_key and next_step.state not in (
            "REPAIR",
            "VENDOR",
            "QUEST_WAIT",
        )
    if case in ("wrong_reward", "right_reward"):
        code, npc = rng.choice([(4, 2), (5, 3), (9, 4)])
        dialog = replace(
            s,
            turnin_code=code,
            mission_code=13,
            mode=2,
            dialog_open=True,
            any_quest_complete=True,
            reward_seq=7,
        )
        if not clicked(b.step(dialog, f, 1), s, 2):
            return False
        bad = case == "wrong_reward"
        result = b.step(
            replace(
                dialog,
                reward_seq=8,
                reward_code=code,
                reward_npc=1 if bad else npc,
                mode=2 if bad else 0,
                dialog_open=bad,
                turnin_code=code if bad else 0,
            ),
            f,
            2.4,
        )
        match = any(e["event"] == "quest_reward" and e["matched"] for e in b.outcome_events)
        if not bad:
            return match
        return not match and clicked(result, s, CommandCell.CLEAR_UI) and not clicked(result, s, 2)

    x, y = rng.randint(360, 440), rng.randint(390, 460)
    cv2.rectangle(f, (x - 34, y - 27), (x + 34, y + 27), (15, 211, 240), -1)
    b.step(s, f, 1)
    b.step(s, f, 46)
    goal = b.quest_route[-1]
    s = replace(s, x=goal.x, y=goal.y)
    b.step(s, f, 48)
    first = b.step(replace(s, sample_seq=1), f, 48.5)
    if not any(c.op == "mouse_move" and abs(c.x - x) < 10 for c in first.commands):
        return False
    click = b.step(replace(s, object_needed=True, sample_seq=2), f, 48.75)
    if not any(c.op == "mouse_click" and c.button == "right" for c in click.commands):
        return False
    if case == "new_target":
        cv2.rectangle(f, (730, 410), (798, 462), (30, 214, 220), -1)
    for i, t in enumerate((50, 52, 54, 54.6), 3):
        count = 1 if case == "delayed" and t >= 54 else 2
        step = b.step(replace(s, quest_remaining=count, sample_seq=i), f, t)
        if any(c.op == "mouse_click" for c in step.commands):
            return False
    if case == "delayed":
        return bool(b.discovery.skills)
    step = b.step(replace(s, sample_seq=7), f, 55)
    if case == "relocate":
        return bool(
            b.quest_route
            and b.grid.dist_yards(s.x, s.y, b.quest_route[-1].x, b.quest_route[-1].y) > 8
        )
    if not any(c.op == "mouse_move" and abs(c.x - 764) < 12 for c in step.commands):
        return False
    click = b.step(replace(s, object_needed=True, sample_seq=8), f, 55.25)
    if not any(
        c.op == "mouse_click" and c.button == "right" and abs(c.x - 764) < 12
        for c in click.commands
    ):
        return False
    for i in (9, 10):
        b.step(replace(s, quest_remaining=1, sample_seq=i), f, 53 + i * 0.3)
    return bool(b.discovery.skills)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case", CASES)
def test_feedback_replay(case, seed):
    assert run(case, seed)
