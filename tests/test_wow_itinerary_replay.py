"""Paired, deterministic planning probes. Only consume emitted commands and waypoints."""

import random
import time
from dataclasses import replace

import pytest

from tests.test_wow_unmapped_sweep_widens import _unknown, camp
from visor.games.wow_classic.local_map import LocalOccupancyGrid

SEEDS = [1277, 2381, 3413, 4931, 6709]
CASES = ["two_hops", "danger", "phase", "return", "blocked", "wrong_phase", "chain"]


def train(seed, path):
    rng = random.Random(seed)
    a, b, c, d = rng.sample(range(300, 30000), 4)
    x, y = rng.uniform(29, 48), rng.uniform(49, 60)
    bot, s, f = camp()
    s = replace(
        _unknown(s),
        quest_key=24,
        quest_remaining=1,
        any_quest_complete=False,
        objective_stage2=False,
        zone_hash=a,
        x=x,
        y=y,
        reward_seq=0,
    )
    # Supply the same observed walks to both versions. No reverse travel is implied.
    for j, (source, target, start) in enumerate(
        [(a, b, x + 0.5), (b, c, x - 0.8), (a, d, x - 2), (d, c, x + 0.5), (c, a, x + 2)]
    ):
        for i, (area, u) in enumerate(
            [(source, start - 0.07), (source, start), (target, x), (target, x + 0.04)]
        ):
            bot.w_held = True
            bot.turn_busy_until = 0
            bot.step(replace(s, zone_hash=area, x=u), f, 1 + 5 * j + i * 0.5)
    # A previous successful delivery, with a matching NPC receipt.
    dialog = replace(
        s, turnin_code=4, mode=2, dialog_open=True, any_quest_complete=True, mission_code=13
    )
    bot.step(dialog, f, 30)
    bot.step(replace(s, reward_seq=1, reward_code=4, reward_npc=2), f, 31)
    bot.discovery.skills[f"{c}/24/0/0"] = ("object", (x + 1, y), (0.36, 0.55), time.time())
    bot.discovery.skills[f"{d}/24/1/1"] = ("enemy", (x + 0.4, y), None, time.time())
    bot.export_learned_state()
    bot.grid.save(path)
    return s, (a, b, c, d)


def run(case, s, zones, path):
    bot, _, f = camp()
    bot.grid = LocalOccupancyGrid.load(path)
    bot.import_learned_state()
    a, b, c, _d = zones
    x = s.x

    def at(offset):
        return bool(
            bot.quest_route
            and abs(bot.quest_route[-1].x - x - offset) < 0.25
            and abs(bot.quest_route[-1].y - s.y) < 0.2
        )

    if case == "wrong_phase":
        bot.step(replace(s, objective_stage2=True), f, 1)
        return not at(0.5) and not at(-2)
    if case == "return":
        bot.step(
            replace(s, zone_hash=c, turnin_code=4, mission_code=13, any_quest_complete=True), f, 1
        )
        return at(2)
    if case == "danger":
        bot.yields.danger(a, (x + 0.5, s.y), 1, s.level, True)
        bot.step(s, f, 1)
        return at(-2)
    first = bot.step(s, f, 1)
    if not at(0.5) or not first.commands:
        return False
    if case == "phase":
        bot.step(replace(s, objective_stage2=True, objective_kill=True), f, 2)
        return at(-2)
    if case == "blocked":
        for i in range(2, 20):
            bot.step(s, f, i)
            if at(-2):
                return True
        return False
    bot.step(replace(s, zone_hash=b), f, 2)
    if not at(-0.8):
        return False
    dest = replace(s, zone_hash=c)
    bot.step(dest, f, 3)
    if not at(1):
        return False
    if case == "two_hops":
        return True
    # Feed the next frame only after the previous waypoint/interaction matched.
    dest = replace(dest, x=x + 1)
    bot.step(dest, f, 4)
    move = bot.step(replace(dest, sample_seq=1), f, 5)
    if not any(
        cmd.op == "mouse_move" and abs(cmd.x - 0.36 * f.shape[1]) < 2 for cmd in move.commands
    ):
        return False
    click = bot.step(replace(dest, object_needed=True, sample_seq=2), f, 5.25)
    if not any(cmd.op == "mouse_click" and cmd.button == "right" for cmd in click.commands):
        return False
    for i in (3, 4):
        bot.step(replace(dest, quest_remaining=0, sample_seq=i), f, 5 + i * 0.3)
    if not any(
        e["event"] == "objective_validation" and e["result"] == "verified"
        for e in bot.vision_events
    ):
        return False
    done = replace(dest, quest_remaining=0, turnin_code=4, mission_code=13, any_quest_complete=True)
    bot.step(done, f, 7)
    if not at(2):
        return False
    result = bot.step(replace(done, zone_hash=a, x=x, mode=2, dialog_open=True), f, 8)
    if result.state != "DIALOG" or not result.commands:
        return False
    bot.step(replace(s, reward_seq=1, reward_code=4, reward_npc=2), f, 9)
    return any(e["event"] == "quest_reward" and e["matched"] for e in bot.outcome_events)


@pytest.mark.parametrize("seed", SEEDS)
def test_planning_replay(seed, tmp_path):
    path = tmp_path / "atlas.json"
    s, zones = train(seed, path)
    results = {case: run(case, s, zones, path) for case in CASES}
    assert all(results.values()), results
