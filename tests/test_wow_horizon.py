"""Long-term utility, forecast reliability and integration with safety owners."""

from dataclasses import replace

import pytest

from tests.test_wow_ghost_recovery import clicked
from tests.test_wow_unmapped_sweep_widens import _unknown, camp
from tests.wow_horizon_sim import simulate
from visor.decision.horizon import Horizon
from visor.games.wow_classic.clean_bot import HUNT_SPOTS
from visor.games.wow_classic.field_yield import Sample
from visor.games.wow_classic.lamp_state import CommandCell


def choose(p, t=12, **kw):
    settings = {
        "remaining": 10,
        "choices": {"continue": (1, 0, 0)},
        "service": {"food": 5, "water": 5},
        "travel": 30,
        "risk": 0,
        "stall": 0,
    }
    return p.generate(t, **(settings | kw))[0]


def test_forecast_uses_confirmed_depletion_and_forgets_old_history():
    p = Horizon()
    for i, n in enumerate([5, 5, 4, 4, 3, 3]):
        p.observe((1,), i, 2 * i, {"food": n})
    assert choose(p).resources == ("food",)
    assert choose(p, risk=0.9).action == "continue"
    assert choose(p, travel=400).action == "continue"
    for i in range(11, 650):
        p.observe((1,), i, i, {"food": 3})
    assert choose(p, 650).action == "continue"


def test_repeated_sample_one_frame_dip_and_missing_never_trigger_trip():
    p = Horizon()
    for i, (sample, value) in enumerate(
        [(1, 5), (2, 5), (3, 0), (3, 0), (4, 5), (5, None), (6, 0)]
    ):
        p.observe((1,), sample, i, {"food": value})
        assert choose(p).action == "continue"
    p.observe((1,), 7, 11, {"food": 0})
    assert choose(p).action == "continue"


def test_mixed_receipts_have_separate_cooldowns():
    p = Horizon()
    for i in range(2):
        p.observe((1,), i, i, {"food": 1, "water": 0})
    assert set(choose(p).resources) == {"food", "water"}
    p.submitted(("food", "water"), 1)
    for i in range(2, 12):
        result = p.observe((1,), i, i, {"food": 6 if i >= 6 else 1, "water": 0})
    assert result == ("food",)
    assert p.cool["water"] > p.cool["food"]
    assert choose(p, 200).action == "continue"
    assert choose(p, 300).resources == ("water",)


def test_late_stock_does_not_count_after_task_change():
    p = Horizon()
    for i in range(2):
        p.observe((1, 2), i, i, {"food": 0})
    p.submitted(("food",), 1)
    assert p.observe((1, 3), 2, 2, {"food": 8}) is None
    assert not p.pending and not p.failures


def test_forecast_is_bounded_and_no_burst_counts_as_regular_consumption():
    p = Horizon()
    for i in range(500):
        p.observe((1,), i, i, {"food": 5 - (i // 2) % 4})
    assert len(p.stocks["food"].losses) == 32
    p.interrupt()
    for i, n in enumerate([15, 15, 7, 7, 3, 3]):
        p.observe((1,), i, i, {"food": n})
    assert choose(p).action == "continue"


@pytest.mark.parametrize(
    "rate,damage,exposure,left,expect",
    [
        (1.1, 0, 0, 10, "continue"),
        (1.7, 0, 0, 10, "switch"),
        (1.7, 0, 0, 1, "continue"),
        (1.7, 90, 0, 10, "continue"),
        (10, 0, 0.9, 10, "continue"),
    ],
)
def test_value_accounts_for_switch_cost_risk_health_and_finish(
    rate, damage, exposure, left, expect
):
    assert (
        choose(
            Horizon(),
            remaining=left,
            choices={"continue": (1, 0, 0), "switch": (rate, damage, exposure)},
        ).action
        == expect
    )


def setup():
    b, s, f = camp()
    return (
        b,
        replace(
            _unknown(s),
            x=32.4,
            y=66.22,
            food_count=1,
            silver=8,
            uses_mana=True,
            power_pct=100,
            water_count=6,
            any_quest_complete=False,
        ),
        f,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"food_count": None},
        {"silver": 1},
        {"food_count": 7, "water_count": 0, "uses_mana": False},
        {"guide_x": 33, "guide_y": 64},
        {"quest_strip_present": False},
        {"quest_remaining": 1},
        {"target_on_me": True},
        {"combat": True},
        {"turnin_code": 4, "mission_code": 13},
        {"low_durability": True},
        {"object_needed": True},
        {"sample_seq": 1},
    ],
)
def test_preparation_does_not_bypass_other_owners(change):
    b, s, f = setup()
    for i in range(1, 8):
        b.step(replace(replace(s, sample_seq=i), **change), f, i)
        assert not b.service_keys


def test_service_trip_requires_hover_then_stock_increase_and_resumes():
    b, s, f = setup()
    seen = []
    for i in range(1, 17):
        a = replace(
            s,
            sample_seq=i,
            hover_friendly=i == 7,
            hover_npc=5 if i == 7 else 0,
            service_panel=i == 9,
            ready=i != 9,
            food_count=6 if i >= 13 else 1,
        )
        result = b.step(a, f, i if i != 7 else 6.3)
        seen.extend((i, e["increased"]) for e in b.vision_events if e["event"] == "stock_receipt")
        if i == 6:
            assert b.service_keys == ("food",) and any(
                c.op == "mouse_move" for c in result.commands
            )
        if i == 7:
            assert any(c.op == "mouse_click" and c.button == "right" for c in result.commands)
        if i == 9:
            assert clicked(result, s, CommandCell.LOOT_OR_DIALOG) and b.horizon.pending
    assert seen == [(14, ["food"])] and not b.supply_trip and b.plan_key == s.quest_key


def test_efficient_alternative_does_not_wait_for_three_minutes_of_stalling():
    b, s, f = camp()
    s = replace(s, alternate_key=69, quest_count=2, quest_remaining=7, any_quest_complete=False)
    for field in ("skeleton", "scarlet"):
        for i in range(len(HUNT_SPOTS[field])):
            b.yields.samples[b.yields.key(s, field, i)] = Sample(
                seconds=300, xp=50 if field == "skeleton" else 0
            )
    for i in range(1, 40):
        a = replace(s, sample_seq=i)
        b._observe_conditions(a, i)
        b._update_quest_plan(a, i)
        step = b._fulfil_requirements(a, f, i, 1280, 960)
        if step:
            assert i >= 36 and clicked(step, s, CommandCell.SWITCH_OBJECTIVE)
            assert b.yields.pending
            break
    else:
        pytest.fail("missed profitable alternative")


def test_virtual_hour_progress_and_bounded_trips():
    row = simulate(7119, duration=3600)
    assert row["completed"] > 0 and 0 < row["planned"] < 20
    assert row["missed_visits"] == 0 and row["silver_end"] >= 0


def test_budget_for_required_set_and_optional_bundling():
    p = Horizon()
    prices = {"food": 1, "water": 1}
    for i in range(2):
        p.observe((1,), i, i, {"food": 1, "water": 0})
    assert choose(p, prices=prices, budget=1).action == "continue"
    assert set(choose(p, prices=prices, budget=2).resources) == {"food", "water"}
    for i in range(2, 4):
        p.observe((1,), i, i, {"food": 4, "water": 0})
    assert choose(p, prices=prices, budget=1).resources == ("water",)
    assert set(choose(p, prices=prices, budget=2).resources) == {"food", "water"}


def test_supply_timeout_cannot_leave_merchant_path_in_charge():
    b, s, f = setup()
    for i in range(1, 7):
        b.step(replace(s, sample_seq=i), f, i)
    assert b.supply_trip
    b._observe_conditions(replace(s, sample_seq=120), 120)
    b._fulfil_requirements(s, f, 120, 1280, 960)
    assert not b.supply_trip and not any(n.tag == "supply" for n in b.quest_route)


def test_service_trip_preempted_by_delivery():
    b, s, f = setup()
    for i in range(1, 7):
        b.step(replace(s, sample_seq=i), f, i)
    assert b.supply_trip
    b.step(replace(s, turnin_code=4, mission_code=13, sample_seq=7), f, 7)
    assert not b.supply_trip and b.quest_phase == "turnin"
