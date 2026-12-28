"""Reconcile saved intent with live evidence; no client or input executor."""
from dataclasses import replace
import json

import pytest

from tests.test_wow_active_recovery import blocked_field, blocked_route, _draw_minimap_arrow
from tests.test_wow_repair_camp import camp
from tests.test_wow_strategy_decisions import scenario
from visor.decision.continuity import Continuity
from visor.games.wow_classic.clean_bot import BotStep, HUNT_SPOTS


def test_dependency_requires_receipt_then_progress_and_no_reverse_cycle():
    m = Continuity()
    m.observe("A", "first", 2)
    m.tasks["A"].slot = 3
    m.divert("B", 5)
    m.observe("B", "work", 5)
    assert not m.ready("A")
    m.observe("B", "work", 4)
    assert m.ready("A")
    m.divert("A", 2)
    assert m.observe("A", "first", 2) == 3
    assert not m.ready("B")
    m.suspend()
    assert m.observe("A", "second", 2) is None
    m.observe("A", "second", 0)
    assert "A" not in m.tasks


def test_dependency_completion_differs_from_eviction():
    m = Continuity()
    m.observe("B", "work", 4)
    m.observe("A", "first", 2)
    m.divert("B", 4)
    for i in range(m.LIMIT - 1):
        m.observe(str(i), "work", 2)
    assert "B" not in m.tasks and not m.ready("A")
    m.finish("B")
    assert m.ready("A")


def test_expired_slot_does_not_revive_when_another_task_is_saved(tmp_path):
    m = Continuity()
    m.observe("A", "first", 3)
    m.tasks["A"].seen -= 90000
    m.observe("B", "other", 2)
    m.save(tmp_path / "c.json")
    restored = Continuity()
    restored.load(tmp_path / "c.json")
    assert list(restored.tasks) == ["B"]


def test_diversion_returns_after_confirmed_progress_and_cooldown():
    bot, a, frame = blocked_field()
    bot.field_attempts.blocked = [(pt, None, 90) for pt, _, _ in bot.field_attempts.blocked]
    bot.step(a, frame, 3)
    assert bot.continuity.tasks["32560/9"].after is None
    b = replace(a, quest_key=69, alternate_key=9, objective_kill=True, quest_remaining=6)
    bot.step(b, frame, 4)
    assert not bot.continuity.ready("32560/9")
    b = replace(b, quest_remaining=5)
    bot.step(b, frame, 10)
    assert bot.continuity.ready("32560/9") and not bot.yields.pending
    bot.step(b, frame, 185)
    assert bot.yields.pending[0] == 9
    assert any(e.get("returning") for e in bot.vision_events)
    bot.step(a, frame, 186)
    assert bot.field_type == "scarlet" and not bot.yields.pending
    assert not bot.continuity.ready("32560/69")


@pytest.mark.parametrize("reason", ["restart", "progress", "excluded", "other_zone"])
def test_checkpoint_only_restores_a_safe_unchanged_slot(tmp_path, reason):
    source, snap, frame = scenario()
    path = tmp_path / "tasks.json"
    source.continuity.save(path)
    bot, _, _ = camp()
    bot.continuity.load(path)
    x, y = HUNT_SPOTS["scarlet"][1]
    snap = replace(snap, x=x, y=y)
    if reason == "progress":
        snap = replace(snap, quest_remaining=1)
    if reason == "excluded":
        bot._field_cooldowns["scarlet"] = ([(HUNT_SPOTS["scarlet"][0], None, 80)], {})
    if reason == "other_zone":
        snap = replace(snap, zone_hash=1)
    bot.step(snap, frame, 20)
    retained = any(e.get("retained") for e in bot.vision_events)
    assert retained == (reason == "restart")
    if reason != "other_zone":
        assert bot.field_index == (0 if reason == "restart" else 1)


def test_gap_and_combat_do_not_replay_stale_motion():
    bot, snap, frame = scenario()
    bot.interrupt_observation()
    bot.step(replace(snap, combat=True, target_on_me=True), frame, 5)
    assert bot.continuity.paused
    bot.step(snap, frame, 10)
    assert any(e["event"] == "task_resume" for e in bot.vision_events)
    bot.step(snap, frame, 11)
    assert not any(e["event"] == "task_resume" for e in bot.vision_events)


def test_progress_during_gap_replans_without_claiming_previous_spot_credit():
    bot, snap, frame = scenario()
    bot.interrupt_observation()
    x, y = HUNT_SPOTS["scarlet"][1]
    bot.step(replace(snap, x=x, y=y, quest_remaining=1), frame, 20)
    assert bot.field_index == 1
    assert not any(e["event"] == "field_credit" for e in bot.outcome_events)


def test_invalid_or_expired_memory_never_replaces_valid_task(tmp_path):
    m = Continuity()
    m.observe("A", "step", 2)
    path = tmp_path / "a.json"
    m.save(path)
    data = json.loads(path.read_text())
    data["tasks"]["A"]["slot"] = -1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        m.load(path)
    assert m.active == "A" and m.tasks["A"].slot is None
    data["saved"] -= 90000
    path.write_text(json.dumps(data))
    m.load(path)
    assert not m.tasks


def test_evidence_bounds_counterexample_and_expiry(monkeypatch):
    m = Continuity()
    for i in range(140):
        m.record("s", "LEFT", str(i), True)
        m.observe(str(i), "work", 2)
    assert len(m.trials) == 128 and len(m.tasks) == 16
    assert m.bias("s", "LEFT", "here") > 0
    assert m.bias("other", "LEFT", "here") == 0
    m.record("s", "LEFT", "here", False)
    assert m.bias("s", "LEFT", "here") < 0
    monkeypatch.setattr("visor.decision.continuity.time.time", lambda: 10**11)
    assert m.bias("s", "LEFT", "here") == 0


def play_probe(memory, site, *, gap=False, hazard=False):
    bot, snap, frame = blocked_route()
    bot.continuity = memory
    snap = replace(snap, x=snap.x+site, quest_key=site+30)
    bot.quest_travel.waypoint = (snap.x+.1, snap.y)
    scan = replace(bot._scan_corridor(frame), valid=True, center_risk=.1, center_blocked=False,
                   dead_end=False, left_risk=.98 if hazard else .1, right_risk=.3)
    bot._scan_corridor = lambda *a, **k: scan
    bot.effects["reroute"].observe((site,), [], "test")
    bot.effects["reroute"].blocked = True
    keys = []
    for j in range(6):
        step = bot._recover_blocked(BotStep("QUEST_WAIT", "", recovery="reroute"),
                                    replace(snap, sample_seq=j), frame, 44+j)
        for cmd in step.commands:
            keys.append(cmd.key)
            if gap:
                bot.interrupt_observation()
                return keys
            if cmd.key == "LEFT":
                _draw_minimap_arrow(frame, 90)
            if cmd.key == "W" and "LEFT" in keys:
                snap = replace(snap, x=snap.x+.05)
        if not bot.effects["reroute"].blocked:
            break
    return keys


def test_transfer_only_after_independent_verified_outcomes(tmp_path):
    m = Continuity()
    play_probe(m, 1, gap=True)
    assert not m.trials
    assert play_probe(m, 1) == ["W", "LEFT", "W"]
    assert play_probe(m, 3) == ["W", "LEFT", "W"]
    m.save(tmp_path / "m.json")
    restored = Continuity()
    restored.load(tmp_path / "m.json")
    assert play_probe(restored, 5) == ["LEFT", "W"]
    assert "LEFT" not in play_probe(restored, 7, hazard=True)
