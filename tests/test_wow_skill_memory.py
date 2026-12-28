import time
from dataclasses import replace

import pytest

from tests.test_wow_continuity import play_probe
from tests.test_wow_unmapped_sweep_widens import _unknown, camp
from visor.decision.continuity import Continuity
from visor.decision.skill_memory import ControlWindow, SkillMemory


def pair(m, site, steps=("seek", "use"), *, win=True, idle=False, task="1"):
    m.record("s", str(site), task, (), idle)
    m.start("s", str(site), task, steps[0])
    for step in steps[1:]:
        m.extend(step)
    m.finish(win)


def test_discovery_extracts_common_suffix_and_deduplicates_by_site():
    m = SkillMemory()
    for i in range(10):
        pair(m, i % 2, (f"scan{i}", "turn", "reach", "use"))
    assert not m.discover("s", "elsewhere")
    pair(m, 3, ("look", "turn", "reach", "use"))
    (skill,) = m.discover("s", "elsewhere")
    assert skill.steps == ("reach", "use") and skill.sites == 3 and skill.lift == 1
    assert not m.discover("s", "3")
    assert not m.discover("unrelated", "elsewhere")


@pytest.mark.parametrize(
    "reason", ["passive", "task", "stale", "missing", "future", "later", "site", "same"]
)
def test_no_credit_without_matched_contrast(reason):
    m = SkillMemory()
    now = time.time()
    for i in range(8):
        site = "one" if reason == "same" else str(i)
        if reason != "missing":
            stamp = now - 500 if reason == "stale" else now - 2
            m.record(
                "s",
                "other" if reason == "site" else site,
                "x" if reason == "task" else "1",
                (),
                reason == "passive",
                stamp=stamp,
            )
        m.record(
            "s",
            site,
            "1",
            ("look", "use"),
            True,
            stamp=now + 500 if reason == "future" else now - 1,
        )
        if reason == "later":
            m.record("s", site, "1", (), False, stamp=now)
    assert not m.discover("s", "test")


def test_two_fresh_failures_disable_even_without_quiet_period():
    m = SkillMemory()
    for i in range(6):
        pair(m, i)
    assert m.discover("s", "new")
    m.record("s", "a", "1", ("seek", "use"), False)
    assert not m.discover("s", "a")
    m.record("s", "b", "1", ("seek", "use"), False)
    assert not m.discover("s", "new")


def test_negative_first_baseline_cannot_erase_spontaneous_progress():
    m = SkillMemory()
    for i in range(4):
        m.record("s", str(i), "1", (), True)
        pair(m, i)
    assert not m.discover("s", "new")


def test_restore_budget_corruption_and_expiry(monkeypatch):
    m = SkillMemory()
    for i in range(300):
        pair(m, i)
    assert len(m.rows) == m.LIMIT
    other = SkillMemory()
    other.restore(
        m.dump() + [None, [], ["s", {}, 1, ["a"], True, time.time()], ["s", "s", "a", [], 1, 1e99]]
    )
    assert other.discover("s", "x")
    assert other.trace is None
    monkeypatch.setattr("visor.decision.skill_memory.time.time", lambda: 10**11)
    assert not other.discover("s", "x") and not other.dump()


def test_trace_overflow_is_not_truncated_to_false_success():
    m = SkillMemory()
    m.start("a", "b", "c", "first")
    for _ in range(m.LENGTH):
        m.extend("turn")
    m.finish(True)
    assert not m.rows


def test_repeated_control_sample_and_bounce():
    w = ControlWindow(("s",), (1, 2), 1, 1, 3, 0)
    assert w.update(2, 2, 1) is None
    assert w.update(3, 2, 1) is None
    assert w.update(4, 3, 2) is None
    assert w.update(7, 3, 3) is False


@pytest.mark.parametrize(
    "case", ["combat", "gap", "area", "moved", "interrupt", "duplicate", "menu"]
)
def test_unsafe_control_is_discarded(case):
    bot, s, _ = camp()
    s = _unknown(s)
    for i in range(7):
        kw = {}
        if i == 3:
            kw = {
                "combat": {"combat": True},
                "area": {"zone_hash": 345},
                "moved": {"x": s.x + 2},
                "menu": {"mode": 2},
            }.get(case, {})
            if case == "interrupt":
                bot.interrupt_observation()
        snap = replace(s, sample_seq=1 if case == "duplicate" else i, **kw)
        bot._observe_control(snap, i + (4 if case == "gap" and i >= 3 else 0), not snap.combat)
    assert not bot.learned.rows


def test_active_comparator_learns_turn_only_when_it_beats_straight(monkeypatch):
    shared = SkillMemory()
    from visor.games.wow_classic import clean_bot

    monkeypatch.setattr(clean_bot, "SkillMemory", lambda: shared)
    for site in [1, 3, 5]:
        assert play_probe(Continuity(), site) == ["W", "LEFT", "W"]
    assert play_probe(Continuity(), 7) == ["LEFT", "W"]
    assert "LEFT" not in play_probe(Continuity(), 9, hazard=True)


def test_matched_retry_uses_the_preceding_alternative_only():
    m = SkillMemory()
    for i in range(3):
        m.record("s", str(i), "a", ("distractor", "click"), False)
        m.record("s", str(i), "a", ("item", "click"), True)
    assert not m.discover("s", "elsewhere")
    assert m.discover("s", "elsewhere", alternatives=True)[0].steps == ("item", "click")
    for i in range(3):
        m.record("s", str(i), "a", ("correct", "click"), True)
    assert all(
        skill.steps[0] != "correct" for skill in m.discover("s", "elsewhere", alternatives=True)
    )


def test_runtime_learns_from_retries_without_waiting_for_passive_controls():
    import cv2

    # Reuse the production preparation, but transfer only learned evidence.
    lessons = SkillMemory()
    for i in range(3):
        bot, s, f = camp()
        s = replace(_unknown(s), quest_key=81 + i, zone_hash=501 + i)
        cv2.rectangle(f, (380, 420), (450, 477), (15, 211, 240), -1)
        bot.learned = lessons
        bot.step(s, f, 1)
        bot.step(s, f, 46)
        goal = bot.quest_route[-1]
        s = replace(s, x=goal.x, y=goal.y)
        bot.step(s, f, 48)
        bot.step(replace(s, sample_seq=1), f, 48.5)
        bot.step(replace(s, object_needed=True, sample_seq=2), f, 48.75)
        cv2.rectangle(f, (730, 410), (798, 462), (30, 214, 65), -1)
        for j, t in enumerate((50, 52, 54, 55), 3):
            bot.step(replace(s, sample_seq=j), f, t)
        bot.step(replace(s, sample_seq=7, object_needed=True), f, 55.25)
        for j, t in enumerate((55.7, 56), 8):
            bot.step(replace(s, quest_remaining=1, sample_seq=j), f, t)
    assert not any(not key[2] for key in lessons.rows)
    ranked = bot._rank_inspections(
        replace(s, zone_hash=555), f, [(415 / 1280, 448 / 960), (764 / 1280, 436 / 960)]
    )
    assert ranked[0][0] > 0.5
