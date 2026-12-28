"""Perturb observation timing, context and action receipts outside the P0 traces."""
from dataclasses import replace

import pytest

from tests.test_wow_cave_return import finished
from tests.test_wow_ghost_recovery import ghost, clicked
from tests.test_wow_quest_plan import scenario
from visor.decision.effect_budget import EffectBudget
from visor.games.wow_classic import clean_bot
from visor.games.wow_classic.lamp_state import CommandCell
from visor.games.wow_classic.screen_state import ScreenContext


def test_effect_budget_never_refills_on_time_or_duplicate_signal():
    budget = EffectBudget(2, 1)
    events = []
    budget.observe("goal", events, "probe")
    assert [t for t in (0, .1, 1, 2, 3, 10, 1000)
            if budget.request(t, events, "probe")] == [0, 1]
    assert sum(e["event"] == "effect_unconfirmed" for e in events) == 1
    assert budget.request(1001, events, "probe", evidence=True)
    assert not budget.request(1100, events, "probe", evidence=True)
    budget.observe("other", events, "probe")
    assert budget.request(1101, events, "probe")
    assert budget.attempts == 1 and not budget.blocked


@pytest.mark.parametrize("delay", [9.25, 32, 75])
def test_late_ready_once_then_flicker_and_confirm_life(delay):
    bot, snap, frame = ghost()
    near = replace(snap, x=snap.corpse_x, y=snap.corpse_y, recovery_state=0)
    def observe(t, state):
        return clicked(bot.step(replace(near, recovery_state=state), frame, t),
                       near, CommandCell.RELEASE_OR_REZ)
    assert [observe(t, 0) for t in (1, 3.1, 7.5)] == [True, True, False]
    assert not observe(delay - 1, 1)
    assert observe(delay, 2)
    assert not observe(delay + 4, 0)
    assert not observe(delay + 9, 2)
    assert not observe(delay + 25, 2)
    bot.step(replace(near, player_ghost=False, ready=True, hp_pct=45), frame, delay + 30)
    assert not bot.was_dead_or_ghost and bot.resting
    assert "resurrect" not in bot.last_diag["effects"]


def test_unconfirmed_distant_rez_requires_approach_before_retry():
    bot, snap, frame = ghost()
    far = replace(snap, x=snap.corpse_x + .3, y=snap.corpse_y, recovery_state=0)
    assert clicked(bot.step(far, frame, 1), far, CommandCell.RELEASE_OR_REZ)
    assert not clicked(bot.step(far, frame, 4), far, CommandCell.RELEASE_OR_REZ)
    near = replace(far, x=snap.corpse_x)
    assert clicked(bot.step(near, frame, 8), near, CommandCell.RELEASE_OR_REZ)
    assert not bot.w_held


def test_panel_frozen_then_combat_then_new_session():
    bot, snap, frame = finished()
    panel = replace(snap, inventory_panel=True, ready=False)
    bot.step(snap, frame, 1)
    steps = [bot.step(panel, frame, t) for t in (2, 2.4, 3.4, 4, 6, 12, 19)]
    assert sum(c.key == "ESC" for st in steps for c in st.commands) == 2
    assert not steps[-1].commands and not bot.w_held
    danger = replace(panel, ready=True, combat=True, target_on_me=True,
                     target_attackable=True, target_in_melee=True)
    assert bot.step(danger, frame, 20).state == "COMBAT"
    bot.step(snap, frame, 24)
    assert "close_panel" not in bot.last_diag["effects"]
    assert any(c.key == "ESC" for c in bot.step(panel, frame, 27).commands)


def test_only_recognised_menu_can_replace_second_escape(monkeypatch):
    bot, snap, frame = finished()
    panel = replace(snap, inventory_panel=True, ready=False)
    bot.step(panel, frame, 1)
    monkeypatch.setattr(clean_bot, "detect_screen_context",
                        lambda frame: ScreenContext(ui_modal="game_menu", click_xy=(640, 500)))
    step = bot.step(panel, frame, 3)
    assert [(c.op, c.x, c.y) for c in step.commands] == [("mouse_click", 640, 500)]
    assert not bot.step(panel, frame, 9).commands


def test_route_exhaustion_clears_on_measured_closure():
    bot, snap, frame = scenario()
    for t in (1, 15, 30, 48, 71):
        bot.step(snap, frame, t)
    assert bot.effects["reroute"].blocked
    target = bot.quest_route[0]
    closer = replace(snap, x=snap.x + (target.x - snap.x) * .3,
                     y=snap.y + (target.y - snap.y) * .3)
    bot.step(closer, frame, 72)
    assert not bot.effects["reroute"].blocked
    assert bot.quest_travel.progress_at == 72
    assert bot.step(closer, frame, 87).state == "QUEST_REROUTE"


def test_route_reopens_on_clear_view_in_same_direction(monkeypatch):
    bot, snap, frame = scenario()
    for t in (1, 16, 33):
        bot.step(snap, frame, t)
    scan = bot._scan_corridor(frame)
    monkeypatch.setattr(bot, "_scan_corridor", lambda *a, **k: replace(scan, valid=True, center_blocked=True))
    bot.step(snap, frame, 60)
    assert bot.effects["reroute"].blocked
    monkeypatch.setattr(bot, "_scan_corridor", lambda *a, **k: replace(
        scan, valid=True, center_blocked=False, dead_end=False, center_risk=.1))
    heading = bot.quest_travel.blocked_heading
    monkeypatch.setattr(bot, "_heading", lambda *a, **k: heading + 90)
    bot.step(snap, frame, 62)
    assert bot.effects["reroute"].blocked
    monkeypatch.setattr(bot, "_heading", lambda *a, **k: heading)
    bot.step(snap, frame, 64)
    assert not bot.effects["reroute"].blocked and bot.effects["reroute"].used_evidence
