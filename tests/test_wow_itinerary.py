import time
from dataclasses import replace
from math import dist

import pytest

from tests.test_wow_unmapped_sweep_widens import _unknown, camp
from visor.decision.itinerary import Gate, Itinerary, Leg, WorkOrder


def distance(zone, a, b):
    return dist(a, b) * 40


def path(model, zone=1, now=3, pressure=0, risk=lambda z, p: 0):
    return model.choose(zone, (20, 20), {3: (40, 40)}, now, distance, risk, pressure)


def test_one_way_and_landing_confirmation():
    m = Itinerary()
    for i, (zone, x) in enumerate([(1, 20), (1, 20.06), (3, 39)]):
        m.observe(zone, (x, 20), i * 0.5, True, distance)
    assert not m.gates
    m.observe(3, (39.01, 20), 1.5, False, distance)
    assert path(m)[0].aim[0] > 20.06
    assert not m.choose(3, (39, 20), {1: (20, 20)}, 2, distance, lambda *args: 0)


@pytest.mark.parametrize(
    "event", ["teleport", "gap", "interrupt", "still", "bounce", "bad_landing"]
)
def test_no_speculative_gate(event):
    m = Itinerary()
    m.observe(1, (20, 20), 1, True, distance)
    m.observe(1, (25 if event == "teleport" else 20.05, 20), 1.5, True, distance)
    if event == "interrupt":
        m.interrupt()
    at = 4 if event == "gap" else 2
    m.observe(3, (39, 20), at, event != "still", distance)
    m.observe(
        1 if event == "bounce" else 3,
        (40 if event == "bad_landing" else 39, 20),
        at + 0.5,
        True,
        distance,
    )
    assert not m.gates


def test_wrong_exit_only_penalized_after_stable_observation():
    m = Itinerary()
    g = Gate(1, 2, (20, 20), (20.2, 20), (30, 30))
    m.remember(g, distance)
    m.leg = Leg(g, (), 8, 0, 0)
    for i, (z, x) in enumerate([(1, 20), (1, 20.05), (3, 40)]):
        m.observe(z, (x, 20), i * 0.5, True, distance)
    assert g.misses == 0
    m.observe(3, (40, 20), 1.5, False, distance)
    assert g.misses == 1 and m.gates[-1].target == 3


def test_different_landings_in_same_zone_and_cycles():
    m = Itinerary()
    m.gates = [
        Gate(1, 2, (20, 20), (20, 21), (10, 10)),
        Gate(1, 2, (21, 20), (21, 21), (30, 30)),
        Gate(2, 1, (30, 30), (30, 31), (20, 20)),
        Gate(2, 3, (30, 30), (30, 31), (40, 40)),
    ]
    assert path(m)[0] is m.gates[1]
    assert not path(m, risk=lambda z, p: 1 if z == 2 else 0)


def test_pressure_changes_ranking_and_failed_route_is_demoted_after_restart():
    m = Itinerary()
    near = Gate(1, 3, (20, 20), (20.1, 20), (40, 40))
    far = Gate(1, 3, (21, 20), (21.1, 20), (40, 40))
    m.gates = [near, far]

    def risk(zone, p):
        return 0.5 if p == near.exit else 0

    assert path(m, risk=risk)[0] == near
    assert path(m, risk=risk, pressure=1)[0] == far
    m.penalize(near, 1)
    assert path(m)[0] == far
    m.penalize(near, 60)
    other = Itinerary()
    other.restore(m.dump())
    assert path(other, now=500)[0] == far
    other.remember(near, distance)
    assert other.gates[0].misses == 1


def test_progress_or_lost_time_cannot_count_as_failure():
    m = Itinerary()
    gate = Gate(1, 2, (21, 20), (21.1, 20), (40, 40))
    m.leg = Leg(gate, (), 40, 0, 0)
    for i in range(20):
        assert not m.stalled(i, 40 - i)
    assert not m.stalled(45, 21)
    assert gate.misses == 0


def test_restore_budget_and_corrupt_rows():
    m = Itinerary()
    for i in range(125):
        m.remember(Gate(i + 1, i + 2, (20, 20), (21, 20), (40, 40)), distance)
    assert len(m.gates) == 96
    data = m.dump()
    data["gates"].extend([None, {}, dict(data["gates"][0], aim=[-1, 5])])
    data["receivers"] = [[1, [3, [5, 6], 0]], None]
    other = Itinerary()
    other.restore(data)
    assert len(other.gates) == 93 and not other.receivers


def test_order_requires_evidence_to_advance():
    def order(n=1, kill=False, delivery=None, verify=False, contact=False):
        return WorkOrder.build(93, False, kill, n, delivery, verify, contact).steps

    assert order() == ("locate", "interact", "verify", "refresh")
    assert order(kill=True, contact=True)[0] == "fight"
    assert order(verify=True)[0] == "verify"
    assert order(0) == ("refresh",)
    assert order(0, delivery=4) == ("locate_receiver", "handoff", "reward")


@pytest.mark.parametrize(
    "event", ["good", "wrong_npc", "stale", "wrong_code", "moved", "interrupt", "late"]
)
def test_only_nearby_matching_reward_teaches_return_location(event):
    bot, s, f = camp()
    s = replace(_unknown(s), turnin_code=4, mode=2, dialog_open=True, mission_code=13, reward_seq=7)
    assert bot.step(s, f, 1).state == "DIALOG"
    if event == "interrupt":
        bot.interrupt_observation()
    reward = replace(
        s,
        reward_seq=7 if event == "stale" else 8,
        reward_code=5 if event == "wrong_code" else 4,
        reward_npc=1 if event == "wrong_npc" else 2,
        x=s.x + int(event == "moved"),
        mode=0,
        dialog_open=False,
        turnin_code=0,
    )
    bot.step(reward, f, 10 if event == "late" else 2)
    assert bool(bot.itinerary.receivers) == (event == "good")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"combat": True},
        {"guide_x": 25, "guide_y": 40},
        {"free_bag_slots": 0},
        {"target_is_quest": True},
        {"quest_strip_present": False},
        {"quest_remaining": 0},
    ],
)
def test_transfer_yields_to_live_evidence_and_prerequisites(kwargs):
    bot, s, f = camp()
    s = replace(_unknown(s), any_quest_complete=False)
    bot.itinerary.gates = [Gate(s.zone_hash, 3, (36, 68), (36.1, 68), (40, 40))]
    bot.discovery.skills["3/91/0/0"] = ("object", (40, 40), None, time.time())
    bot.step(s, f, 1)
    assert bot.itinerary.leg
    bot.step(replace(s, **kwargs), f, 2)
    assert not bot.itinerary.leg and all(v.tag != "zone_gate" for v in bot.quest_route)


def test_handoff_wait_has_a_deadline_and_does_not_spam_submission():
    bot, s, f = camp()
    s = replace(_unknown(s), turnin_code=4, mode=2, dialog_open=True, mission_code=13, reward_seq=7)
    assert bot.step(s, f, 1).state == "DIALOG"
    assert not bot.step(s, f, 1.6).commands
    assert bot.work_order.steps == ("reward",)
    assert bot.step(s, f, 3.5).state == "DIALOG"
    assert not bot.itinerary.receivers
