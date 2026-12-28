"""Cash-flow evidence, opportunity costs and actual addon checkout behavior."""

from dataclasses import replace

import pytest

from tests.test_wow_ghost_recovery import clicked
from tests.test_wow_repair_camp import camp
from tests.wow_economy_shop import merchant
from visor.decision.economy import Economy, allocate
from visor.decision.horizon import Horizon
from visor.games.wow_classic.lamp_state import CommandCell


def forecast(e):
    return e.forecast(minimum=2, cap=25, fraction=0.25)


def test_wallet_needs_independent_samples_and_survives_objective_change():
    p = Horizon()
    p.observe((1, 1), 2, 1, {}, money=6)
    p.observe((1, 1), 2, 2, {}, money=6)
    assert forecast(p.economy) is None
    p.observe((1, 1), 3, 3, {}, money=6)
    assert forecast(p.economy).available == 1.5
    p.observe((1, 1), 4, 4, {}, money=127)
    assert forecast(p.economy) is None
    p.observe((1, 2), 5, 5, {}, money=6)
    assert forecast(p.economy).income == 0
    p.observe((1, 2), 6, 6, {}, money=None)
    assert forecast(p.economy) is None


def test_cash_flow_is_bounded_and_decays_to_unknown_after_a_gap():
    e = Economy()
    for t in range(500):
        e.observe(5 + (t // 2) % 2, t)
    assert len(e.flows) == 64
    e.observe(6, 1400)
    assert not e.flows
    e.interrupt()
    assert forecast(e) is None


@pytest.mark.parametrize("balance,available", [(0, 0), (1, 0), (2, 0), (4, 1), (8, 2), (127, 25)])
def test_confirmed_balance_caps_spending(balance, available):
    e = Economy()
    for t in (0, 1):
        e.observe(balance, t)
    assert forecast(e).available == available


def test_shortfall_increases_reserve_and_next_reward_is_not_credited():
    e = Economy()
    for i, n in enumerate([8, 8, 4, 4]):
        e.observe(n, i)
    funds = forecast(e)
    assert funds.reserve == 4 and not funds.available and funds.wait_for(1) == float("inf")
    for i, n in enumerate([10, 10], 4):
        e.observe(n, i)
    funds = forecast(e)
    assert funds.reserve == 2 and funds.wait_for(3) == 300 and funds.available == 2.5
    assert funds.wait_for(26) == float("inf")


def test_greater_return_per_coin_and_free_work_take_priority():
    needs = [("x", 130, 2), ("y", 105, 1), ("capacity", 0, 0)]
    assert {k for k, _, _ in allocate(needs, 2, partial=True)} == {"y", "capacity"}
    assert allocate(needs, 1, partial=False) == []


def decision(p, now, **kw):
    defaults = {
        "remaining": 7,
        "service": {"a": 5, "b": 5},
        "choices": {"continue": (1, 0, 0)},
        "travel": 30,
        "risk": 0,
        "stall": 0,
        "prices": {"a": 1, "b": 1},
        "funds": forecast(p.economy),
    }
    return p.generate(now, **(defaults | kw))[0]


def test_urgent_partial_refill_and_combined_trip_with_future_income():
    p = Horizon()
    for t in range(2):
        p.observe((1,), t, t, {"a": 1, "b": 0}, money=4)
    assert decision(p, 5).resources == ("b",)
    assert decision(p, 5, travel=120).action == "continue"
    for t in (2, 3):
        p.observe((1,), t, t, {"a": 1, "b": 0}, money=8)
    assert set(decision(p, 5).resources) == {"a", "b"}


def test_repeated_unproductive_route_is_not_a_merchant_stockout():
    p = Horizon()
    for t in range(2):
        p.observe((1,), t, t, {"a": 0}, money=7)
    p.economy.record_trip(101, 30, 100, failed=True)
    assert not p.failures and decision(p, 210).action == "continue"
    assert p.economy.extra_time(210) > 0
    assert p.economy.extra_time(1050) == 0 and decision(p, 1050).action == "service"
    p.interrupt()
    p.observe((2,), 3, 1051, {"a": 0}, money=7)
    assert p.economy.blocked_until == 0


def test_confirmed_gain_from_another_source_clears_previous_outage():
    p = Horizon()
    for t in range(2):
        p.observe((1,), t, t, {"a": 0})
    p.failed(("a",), 1)
    p.observe((1,), 3, 2, {"a": 4})
    assert p.failures["a"] == 1
    p.observe((1,), 4, 3, {"a": 4})
    assert not p.failures and p.cool["a"] <= 123


def test_switch_cost_and_loss_of_current_yield_change_the_decision():
    p = Horizon()
    choices = {"continue": (1, 0, 0), "switch": (1.6, 0, 0)}
    assert decision(p, 20, choices=choices, switch_time=15).action == "switch"
    assert decision(p, 20, choices=choices, switch_time=60).action == "continue"
    assert decision(p, 20, choices=choices, switch_time=60, stall=160).action == "switch"
    assert decision(p, 20, choices=choices, switch_time=120, stall=160).action == "continue"


@pytest.mark.parametrize("balance,allow", [(None, False), (2, False), (12, True)])
def test_trainer_does_not_spend_maintenance_reserve(balance, allow):
    b, s, f = camp()
    s = replace(s, silver=balance, food_count=0, water_count=0, uses_mana=True)
    b._observe_conditions(replace(s, sample_seq=1), 1)
    panel = replace(s, sample_seq=2, trainer_open=True, ready=False, service_panel=True)
    step = b.step(panel, f, 2)
    assert bool(clicked(step, s, CommandCell.LOOT_OR_DIALOG)) == allow


def test_emergency_cash_sale_is_bounded_and_rechecks_payment():
    b, s, f = camp()
    s = replace(
        s, low_durability=True, has_grey_trash=True, service_panel=True, repair_state=3, ready=False
    )
    assert clicked(b.step(s, f, 1), s, CommandCell.REPAIR)
    assert not b.step(s, f, 4).commands and b.repair_tries == 0
    assert clicked(b.step(replace(s, repair_state=2), f, 6), s, CommandCell.REPAIR)
    assert b.repair_tries == 1


@pytest.fixture(scope="module")
def trade():
    pytest.importorskip("lupa.lua51")
    return merchant()


@pytest.mark.parametrize(
    "food,water,caster,fp,wp,after",
    [
        (1, 0, True, 50, 80, (1, 5)),
        (0, 0, True, 75, 60, (0, 5)),
        (0, 0, False, 70, 50, (5, 0)),
        (1, 0, True, 100, 0, (6, 0)),
        (1, 1, True, 0, 0, (1, 1)),
        (2, 1, True, 50, 50, (7, 6)),
        (5, 5, True, 50, 50, (5, 5)),
    ],
)
def test_lua_uses_actual_quotes_and_priority(trade, food, water, caster, fp, wp, after):
    result = trade("shop", 400, 0, 0, 0, food, water, caster, fp, wp, 0)
    assert result[3:5] == after and result[5] <= 100 and result[0] >= 200


def test_lua_insufficient_repair_sells_grey_once_without_buying(trade):
    result = trade("repair", 100, 170, 4, 20, 0, 0, True, 20, 20, 0)
    assert result == (180, 170, 0, 0, 0, 0, 0, 0, 80)
    assert trade("repair", 180, 170, 0, 20, 0, 0, True, 20, 20, 0)[:2] == (10, 0)


def test_lua_nonurgent_repair_and_training_preserve_reserve(trade):
    assert trade("shop", 400, 200, 0, 20, 0, 0, True, 50, 50, 0)[:2] == (300, 200)
    assert trade("train", 450, 0, 0, 0, 0, 0, True, 0, 0, 150)[7] == 0
    assert trade("train", 600, 0, 0, 0, 0, 0, True, 0, 0, 150)[7] == 150


def test_optional_packs_share_a_cap_and_do_not_displace_missing_staples(trade):
    assert trade("shop", 1600, 0, 0, 0, 0, 0, True, 100, 100, 0)[3:6] == (10, 10, 400)
    assert trade("shop", 800, 0, 0, 0, 0, 0, True, 100, 100, 0)[3:6] == (5, 5, 200)
    assert trade("shop", 1600, 0, 0, 0, 0, 0, True, 100, 0, 0)[3:6] == (5, 0, 100)


def test_pressure_run_has_a_reproducible_ledger(trade):
    from tests.wow_economy_sim import simulate

    first = simulate(42062, 4000)
    assert first == simulate(42062, 4000)
    assert first["deaths"] == 3 and first["completed"] > 0
    assert first["initial"] + first["sales"] + first["earn"] == sum(
        first[k] for k in ("end", "skills", "supplies", "repair")
    )
