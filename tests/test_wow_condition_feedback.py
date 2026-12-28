"""Guard against inventing a missing prerequisite or acting on a stale receipt."""

from dataclasses import replace

import pytest

from tests.test_wow_discovery import prepare_object
from tests.test_wow_ghost_recovery import clicked
from tests.test_wow_unmapped_sweep_widens import _unknown, camp
from visor.decision.feedback import Feedback
from visor.games.wow_classic.lamp_state import CommandCell


def test_recursive_dependencies_alternate_and_cycle():
    m = Feedback()
    plans = {
        "ready": [("impossible", ["ready"]), ("gather", ["access", "tool"]), ("trade", ["coin"])],
        "access": [("unlock", ["tool"])],
    }
    for i in [1, 2]:
        m.observe("goal", i, i, ready=False, access=False, tool=True, coin=True)
    assert m.resolve(["ready"], plans, 2) == ("unlock", "gather")
    m.exclude(("goal", "unlock"), 2, 3)
    assert m.resolve(["ready"], plans, 3) == ("trade",)
    assert m.resolve(["ready"], plans, 6) == ("unlock", "gather")
    assert m.resolve(["unknown"], plans, 6) is None
    assert m.resolve(["ready"], {"ready": [("bad", ["ready"])]}, 2) is None


def test_stale_samples_do_not_confirm_or_change_an_expectation():
    m = Feedback()
    m.observe(1, 1, 7, open=False)
    m.expect("use", "open", True, 1, 2)
    assert not m.observe(1, 2, 7, open=True)
    assert not m.confirmed("open", True)
    assert m.observe(1, 2.2, 8, open=True) == [("use", "confirmed")]
    assert not m.observe(1, 3, 9, open=True)
    assert m.confirmed("open", True)


@pytest.mark.parametrize("event", ["unknown", "unchanged", "unexpected", "gap", "scope"])
def test_negative_outcomes_need_continuity(event):
    m = Feedback()
    m.observe("a", 1, 1, value=0)
    m.expect("act", "value", 1, 1, 2)
    assert not m.observe("a", 2, 2, value=0)
    result = m.observe(
        "b" if event == "scope" else "a",
        6 if event == "gap" else 3,
        3,
        value={"unknown": None, "unexpected": 2}.get(event, 0),
    )
    assert result == ([] if event in ("gap", "scope") else [("act", event)])
    assert not m.pending


def test_history_is_bounded_and_only_recent_sightings_survive():
    m = Feedback()
    m.observe(1, 1, 1, npc=5)
    m.observe(1, 1.3, 2, npc=None)
    assert m.recent("npc", 1.3, 0.5) == 5 and m.recent("npc", 2, 0.5) is None
    assert not m.confirmed("npc", 5)
    for i in range(90):
        m.exclude(i, 1, 10)
    assert len(m.avoid) == m.LIMIT
    m.exclude((("task", 1), (0.4, 0.5)), 1, 10)
    assert m.rejected_point(("task", 1), (0.402, 0.499), 2)
    assert not m.rejected_point(("task", 2), (0.4, 0.5), 2)
    assert not m.rejected_point(("task", 1), (0.4, 0.5), 12)


def shop():
    b, s, f = camp()
    s = replace(
        _unknown(s),
        x=32.4,
        y=66.22,
        free_bag_slots=0,
        vendor_needed=True,
        has_grey_trash=True,
        any_quest_complete=False,
    )
    b.step(replace(s, sample_seq=1), f, 1)
    return b, s, f


@pytest.mark.parametrize(
    "event",
    [
        "stage",
        "area",
        "guide",
        "combat",
        "signal",
        "space",
        "duplicate",
        "dead",
        "kill",
        "interrupted",
    ],
)
def test_invalid_context_cannot_start_supply(event):
    b, s, f = shop()
    if event == "interrupted":
        b.interrupt_observation()
    opts = {
        "stage": {"objective_stage2": True},
        "area": {"zone_hash": 34},
        "guide": {"guide_x": 34, "guide_y": 65},
        "combat": {"combat": True},
        "signal": {"quest_strip_present": False},
        "space": {"free_bag_slots": 1},
        "duplicate": {"sample_seq": 1},
        "dead": {"player_dead": True},
        "kill": {"objective_kill": True},
    }
    state = replace(replace(s, sample_seq=2), **opts.get(event, {}))
    b.step(state, f, 2)
    assert not b.supply_trip and not any(p.tag == "supply" for p in b.quest_route)


@pytest.mark.parametrize("npc,seq", [(0, 3), (4, 3), (5, 2)])
def test_wrong_or_stale_merchant_not_clicked(npc, seq):
    b, s, f = shop()
    b.step(replace(s, sample_seq=2), f, 2)
    assert b.supply_trip
    step = b.step(replace(s, hover_friendly=True, hover_npc=npc, sample_seq=seq), f, 2.3)
    assert not any(c.op == "mouse_click" for c in step.commands)


def test_failed_sale_does_not_repeat_or_count_open_panel_as_progress():
    b, s, f = shop()
    b.step(replace(s, sample_seq=2), f, 2)
    b.step(replace(s, hover_friendly=True, hover_npc=5, sample_seq=3), f, 2.3)
    panel = replace(s, ready=False, service_panel=True)
    assert clicked(b.step(replace(panel, sample_seq=4), f, 5), s, CommandCell.LOOT_OR_DIALOG)
    b.step(replace(s, sample_seq=5), f, 6)
    b.step(replace(s, sample_seq=6), f, 8.2)
    assert any(
        e.get("action") == "capacity" and e.get("result") == "unchanged" for e in b.vision_events
    )
    assert not b.supply_trip
    assert not clicked(b.step(replace(panel, sample_seq=7), f, 10), s, CommandCell.LOOT_OR_DIALOG)


def test_stale_tooltip_is_cleared_once_before_relocating():
    b, s, f = prepare_object()
    for i, t in enumerate((48.75, 50, 52, 54, 55, 55.25, 56.2), 2):
        step = b.step(replace(s, object_needed=True, sample_seq=i), f, t)
        if t == 55:
            assert any(c.op == "mouse_move" and c.x < 0.1 * f.shape[1] for c in step.commands)
        elif t > 55:
            assert not any(c.op in ("mouse_move", "mouse_click") for c in step.commands)
    assert b.quest_route and not b.discovery.skills


def test_stale_handoff_after_missing_receipt_is_bounded():
    b, s, f = camp()
    dialog = replace(
        _unknown(s), turnin_code=4, mode=2, dialog_open=True, mission_code=13, reward_seq=7
    )
    for t in (1, 2, 3, 4, 5.1):
        result = b.step(dialog, f, t)
    assert clicked(result, dialog, CommandCell.CLEAR_UI)
    assert not clicked(b.step(dialog, f, 6), dialog, 2)
    assert not b.itinerary.receivers


@pytest.mark.parametrize("event", ["duplicate", "reward"])
def test_same_dialog_must_not_submit_again(event):
    b, s, f = camp()
    dialog = replace(
        _unknown(s),
        turnin_code=4,
        mode=2,
        dialog_open=True,
        mission_code=13,
        reward_seq=7,
        sample_seq=4,
    )
    assert clicked(b.step(dialog, f, 1), dialog, 2)
    if event == "reward":
        dialog = replace(dialog, reward_seq=8, reward_code=4, reward_npc=2, sample_seq=5)
    assert not clicked(b.step(dialog, f, 2.5), dialog, 2)


def test_danger_does_not_authorize_an_inventory_trip():
    bot, s, f = shop()
    bot.yields.danger(s.zone_hash, (s.x, s.y), 1, s.level, True)
    bot.step(replace(s, sample_seq=2), f, 2)
    assert not bot.supply_trip
