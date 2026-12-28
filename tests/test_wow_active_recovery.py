"""Black-box receipts plus limits on the reusable candidate selector."""
from dataclasses import replace

import pytest

from tests.test_wow_cave_return import finished
from tests.test_wow_ghost_recovery import ghost
from tests.test_wow_quest_plan import scenario, _draw_minimap_arrow
from tests.test_wow_strategy_decisions import scenario as field
from visor.decision.recovery_search import Option, RecoverySearch
from visor.games.wow_classic import clean_bot
from visor.games.wow_classic.screen_state import ScreenContext


def test_search_ranks_waits_and_remembers_failed_paths_across_goals():
    search = RecoverySearch(limit=2)
    a, b = Option("a", 9, 8, 1), Option("b", 6, 1, 1)
    search.enter(1, 0)
    assert search.choose([a, b], 0) == b
    search.issued(b, 0)
    assert search.choose([a], .5) is None
    assert search.observe(.5, False) is None
    assert search.observe(1, False) == "unconfirmed"
    search.enter(2, 2)
    assert search.choose([b], 2) == b
    search.enter(1, 3)
    assert search.choose([a, b], 3) == a
    for i in range(50):
        search.enter(i, 4)
        search.issued(a, 4)
        search.observe(5, False)
    assert len(search.failed) == 32


def blocked_route():
    bot, snap, frame = scenario()
    for t in (1, 14, 28):
        bot.step(snap, frame, t)
    return bot, snap, frame


def test_heading_then_new_forward_path_requires_two_separate_receipts(monkeypatch):
    bot, snap, frame = blocked_route()
    scan = replace(bot._scan_corridor(frame), valid=True, center_risk=.1, center_blocked=False,
                   dead_end=False, left_risk=.1, right_risk=.3)
    monkeypatch.setattr(bot, "_scan_corridor", lambda *a, **k: scan)
    first = bot.step(snap, frame, 44)
    assert first.commands[-1].key == "W"
    assert not bot.step(snap, frame, 45).commands
    turn = bot.step(snap, frame, 46)
    assert turn.commands[-1].key == "LEFT"
    assert not bot.step(snap, frame, 46.3).commands
    _draw_minimap_arrow(frame, 90)
    assert bot.step(snap, frame, 47).commands[-1].key == "W"
    bot.step(replace(snap, x=snap.x + .05), frame, 48)
    assert not bot.effects["reroute"].blocked
    assert bot.search.goal is None
    assert any(e.get("result") == "confirmed" for e in bot.vision_events)


def test_failed_heading_does_not_authorise_blind_walk():
    bot, snap, frame = blocked_route()
    steps = [bot.step(snap, frame, t) for t in (44, 45, 47, 53, 90, 106)]
    assert steps[-1].done and steps[-1].state == "RECOVERY_EXHAUSTED"
    assert [c.op for c in steps[-1].commands] == ["stop_all"]
    keys = [c.key for s in steps for c in s.commands if c.key]
    assert keys and len(keys) == len(set(keys)) and "W" not in keys


def blocked_field():
    bot, snap, frame = field()
    bot.field_index = None
    bot.quest_route.clear()
    bot.field_attempts.blocked = [(pt, None, 800) for pt in clean_bot.HUNT_SPOTS[bot.field_type]]
    return bot, snap, frame


def test_alternate_goal_needs_real_receipt_and_does_not_ping_pong():
    bot, snap, frame = blocked_field()
    first = bot.step(snap, frame, 3)
    assert first.commands[-1].x == snap.cell(29)[0]
    assert bot.yields.pending and bot.field_type == "scarlet"
    assert not bot.step(snap, frame, 4).commands
    changed = replace(snap, quest_key=69, alternate_key=9, objective_kill=True)
    bot.step(changed, frame, 4.5)
    assert not bot.yields.pending and bot.field_type == "skeleton"
    assert any(e["event"] == "objective_receipt" and e["matched"] for e in bot.vision_events)
    assert not bot._review_objective(changed, 6, blocked=True)


@pytest.mark.parametrize("change", [dict(combat=True), dict(dialog_open=True),
                                    dict(turnin_code=3), dict(alternate_key=0)])
def test_must_not_switch_when_protected(change):
    bot, snap, frame = blocked_field()
    step = bot.step(replace(snap, **change), frame, 4)
    assert not bot.yields.pending
    assert all(c.op != "mouse_click" or (c.x, c.y) != snap.cell(29) for c in step.commands)


def test_panel_alternative_once_then_confirm_closure(monkeypatch):
    bot, snap, frame = finished()
    panel = replace(snap, inventory_panel=True, ready=False)
    monkeypatch.setattr(clean_bot, "detect_screen_context", lambda f: ScreenContext(ui_modal="world_map"))
    steps = [bot.step(panel, frame, t) for t in (1, 3, 6, 10, 14)]
    assert [c.key for s in steps for c in s.commands] == ["ESC", "ESC", "M"]
    bot.step(snap, frame, 16)
    assert not bot.search.goal


def test_no_safe_resurrection_option_does_not_run_forever():
    bot, snap, frame = ghost()
    near = replace(snap, x=snap.corpse_x, y=snap.corpse_y, recovery_state=0)
    steps = [bot.step(near, frame, t) for t in (1, 3, 8, 15, 40, 70)]
    assert sum(c.op == "mouse_click" for s in steps for c in s.commands) == 2
    assert steps[-1].state == "RECOVERY_EXHAUSTED" and steps[-1].done


def test_ghost_must_close_distance_and_observe_life(monkeypatch):
    bot, snap, frame = ghost()
    _draw_minimap_arrow(frame, 90)
    near = replace(snap, x=snap.corpse_x - .09, y=snap.corpse_y, recovery_state=0)
    scan = replace(bot._scan_corridor(frame), valid=True, center_risk=.08,
                   center_blocked=False, dead_end=False)
    monkeypatch.setattr(bot, "_scan_corridor", lambda *a, **k: scan)
    for t in (1, 3):
        assert bot.step(near, frame, t).commands[-1].op == "mouse_click"
    assert bot.step(near, frame, 8).commands[-1].key == "W"
    close = replace(near, x=near.x + .05)
    step = bot.step(close, frame, 9)
    assert step.commands[-1].op == "mouse_click" and bot.was_dead_or_ghost
    assert not bot.step(close, frame, 20).commands and bot.was_dead_or_ghost
    bot.step(replace(close, player_ghost=False, ready=True, hp_pct=45), frame, 25)
    assert not bot.was_dead_or_ghost and bot.resting
