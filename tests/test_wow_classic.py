from unittest.mock import Mock

import pytest

from visor.games.wow_classic.__main__ import exercise
from visor.games.wow_classic.planner import Observation, Route, decide, read_objective


@pytest.mark.parametrize("zone", ["northshire", "valley"])
def test_routes_complete_with_faults(zone):
    clean, normal = exercise(zone, faults=False)
    recovered, counts = exercise(zone)
    expected = {q.id for q in Route.load(zone).quests}
    assert recovered.completed == clean.completed == expected
    assert counts["stop_and_relocate"] == 1
    assert counts["attack"] == normal["attack"] + 1  # one empty drop
    assert counts["select_target"] == normal["select_target"] + 2  # plus one wrong target


def test_wolf_meat_uses_observed_items():
    route = Route.load("northshire")
    state = Observation(route.points[299], completed={783, 7, 5261}, active={33},
                        kills={33: 8}, target=299)
    assert decide(route, state).verb == "inspect_progress"
    state.inventory[750] = 7
    assert decide(route, state).verb == "attack"
    state.corpse = True
    assert decide(route, state).verb == "loot"
    state.inventory[750] = 8
    assert decide(route, state).subject == 196
    state.position = route.points[196]
    assert decide(route, state).verb == "choose_reward"
    state.reward = 6070
    assert decide(route, state).verb == "turn_in"


@pytest.mark.parametrize(("text", "expected"), [
    ("狼肉 ７／８", 7), ("8/10", None), ("9/8", None), ("", None), ("1/8 2/8", None)
])
def test_objective_ocr(text, expected):
    engine = Mock()
    engine.read_text.return_value = text
    assert read_objective(engine, None, (2, 3, 40, 10), 8) == expected
    engine.read_text.assert_called_once_with(None, 2, 3, 40, 10)
