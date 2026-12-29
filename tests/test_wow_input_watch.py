"""No hardware. Exercise confirmed holds, interrupted batches and live pixel probes."""

from dataclasses import replace
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import wow_bot
from tests.test_webgame_hotkeys import executor
from tests.test_wow_interruptions import plain
from tests.test_wow_leveler import _make_v2_frame
from visor.games.wow_classic.input_watch import InputInterrupted, InputWatch
from visor.games.wow_classic.lamp_state import decode_lamp_frame
from visor.protocol import Command


def session():
    bot, snap, _ = plain()
    clock = SimpleNamespace(now=1.)
    writes = []
    output = Mock(action_gate=None)
    output.execute.return_value = True

    def send(cmd):
        writes.append((clock.now, cmd.key))
        clock.now += .125
        return True

    watch = InputWatch(output, send, clock=lambda: clock.now)
    snap = replace(snap, ready=True, combat=False, sample_seq=252)
    return watch, bot, snap, writes, clock


def test_renew_only_on_confirmed_walk_with_fresh_frames():
    watch, bot, snap, writes, clock = session()
    for i in range(41):
        clock.now = 1 + i * .25
        current = replace(snap, sample_seq=(252 + i) % 256)
        assert watch.observe(current, clock.now)
        commands = []
        bot._ensure_walk(commands, clock.now)
        with watch.batch(bot):
            for cmd in commands:
                assert watch.emit(cmd)
        assert bot.w_refresh_at == pytest.approx(writes[-1][0] + .125 + 2.2)
    # With a 125ms backend delay, a renewal due 2.2s after the reply
    # first becomes eligible at the 2.5s tick, not at 2.25s.
    assert writes == [(1 + 2.5*i, "W") for i in range(5)]
    assert not watch.output.execute.called
    watch.emit(Command(op="key_up", key="W"))
    clock.now += 20
    assert not watch.expire() and watch.held is None


@pytest.mark.parametrize("seq", [252, 251, None])
def test_old_samples_cannot_extend_a_hold_or_replay_its_suffix(seq):
    watch, bot, snap, writes, clock = session()
    watch.observe(snap, 1.)
    assert watch.emit(Command(op="key_down", key="W"))
    clock.now = 1.4
    assert not watch.observe(replace(snap, sample_seq=seq), clock.now)
    clock.now = 1.45
    assert watch.expire()
    with pytest.raises(InputInterrupted):
        watch.emit(Command(op="key_tap", key="E"))
    assert not watch.expire()
    release = watch.consume()
    assert release.ok and release.reason == "feedback_expired"
    watch.output.execute.assert_called_once_with(Command(op="stop_all"))
    assert writes == [(1., "W")] and not watch.renew_at
    with pytest.raises(RuntimeError, match="frame_expired"):
        watch.emit(Command(op="key_down", key="W"))


def test_observations_alone_cannot_renew_an_abandoned_walk():
    watch, _, snap, _, clock = session()
    watch.observe(snap, 1.)
    watch.emit(Command(op="key_down", key="W"))
    for i in range(1, 14):
        clock.now = 1 + .25*i
        assert watch.observe(replace(snap, sample_seq=i), clock.now)
    clock.now = 4.43
    assert watch.expire() and watch.consume().reason == "hold_expired"


def test_duplicate_press_and_rejected_renewal_do_not_move_deadline():
    watch, bot, snap, writes, clock = session()
    cmd = Command(op="key_down", key="W")
    watch.observe(snap, 1.)
    watch.emit(cmd)
    deadline = watch.hard_limit
    with pytest.raises(RuntimeError, match="renewal_denied"):
        watch.emit(cmd)
    with pytest.raises(RuntimeError, match="hold_conflict"):
        watch.emit(Command(op="key_down", key="SHIFT"))
    assert len(writes) == 1
    for i in range(1, 11):
        clock.now = 1 + i*.25
        assert watch.observe(replace(snap, sample_seq=i), clock.now)
    watch.send = Mock(return_value=False)
    bot.w_held = True
    with watch.batch(bot):
        assert not watch.emit(cmd)
    assert watch.hard_limit == deadline and bot.w_refresh_at < clock.now


@pytest.mark.parametrize("change,reason", [
    (dict(combat=True), "combat"), (dict(player_dead=True), "life_changed"),
    (dict(drowning=True), "drowning"), (dict(zone_hash=88), "zone_changed"),
    (dict(dialog_open=True), "panel_opened"), (dict(ready=False), "not_ready")])
def test_release_precedes_next_decision(change, reason):
    watch, bot, snap, _, clock = session()
    watch.observe(snap, clock.now)
    watch.emit(Command(op="key_down", key="W"))
    bot.w_held, bot.next_action_at = True, 6.
    logger = Mock()
    current = replace(snap, sample_seq=253, **change)
    accepted = wow_bot._admit_input_frame(watch, bot, current, clock.now, logger, None)
    assert accepted == (reason == "combat")
    assert not bot.w_held and not bot.next_action_at
    watch.output.execute.assert_called_once_with(Command(op="stop_all"))
    event = logger.write.call_args.kwargs
    assert event["reason"] == reason and event["released"] and event["request_ms"] == 0
    assert event["detected_at"] <= event["requested_at"] <= event["finished_at"]


def test_release_failure_blocks_rearm():
    watch, bot, snap, writes, clock = session()
    watch.observe(snap, 1.)
    watch.emit(Command(op="key_down", key="W"))
    watch.output.execute.return_value = False
    clock.now = 2.
    assert watch.expire()
    with pytest.raises(RuntimeError, match="释放"):
        wow_bot._drain_stop(watch, bot, Mock(), None)
    assert not watch.observe(snap, 2.)
    with pytest.raises(InputInterrupted):
        watch.emit(Command(op="key_down", key="W"))
    assert len(writes) == 1


def test_background_combat_pixels_preempt_long_turn_and_discard_click():
    out, desktop = executor()
    bot, _, _ = plain()
    frame = _make_v2_frame()
    snap = decode_lamp_frame(frame)
    combat = _make_v2_frame(combat=True)[:320]
    assert decode_lamp_frame(combat).combat
    watch = InputWatch(out, out.execute)
    logger = Mock()
    # The pixel source changes only after the real executor has sent key down.
    watch.start(lambda: (combat if desktop.pressed.is_set() else None, monotonic()))
    try:
        assert watch.observe(snap, monotonic())
        batch = SimpleNamespace(state="NAV", commands=[
            Command(op="key_tap", key="LEFT", hold_ms=2000),
            Command(op="mouse_click", x=20, y=30)])
        result = wow_bot._emit_batch(watch.emit, logger, batch, frame, bot, None)
        report = wow_bot._drain_stop(watch, bot, logger, None)
        assert report.ok and report.reason == "combat"
        assert result["skipped"] and not result["completed"]
        assert desktop.events == [("key", 37, True), ("key", 37, False)]
        assert not out.held and not out.panicked
        assert watch.observe(decode_lamp_frame(combat), monotonic())
        assert watch.emit(Command(op="key_tap", key="TAB", hold_ms=20))
    finally:
        watch.close()


def test_stalled_decision_and_pixel_probe_release_without_a_new_step():
    out, desktop = executor()
    _, snap, _ = plain()
    clock = SimpleNamespace(now=1.)
    watch = InputWatch(out, out.execute, clock=lambda: clock.now)
    reading, resume = Event(), Event()

    def blocked_camera():
        reading.set()
        resume.wait(3)
        return None, 0.

    watch.start(blocked_camera)
    try:
        assert watch.observe(snap, 1.)
        assert watch.emit(Command(op="key_down", key="W"))
        assert reading.wait(1)
        clock.now = 1.5
        assert watch.released.wait(2)
        assert desktop.events == [("key", 87, True), ("key", 87, False)]
        assert not out.held
    finally:
        resume.set()
        watch.close()


def test_f12_during_press_releases_all_keys_and_latches(monkeypatch):
    from visor.games import foreground
    from tests.test_webgame_hotkeys import Desktop

    desktop = Desktop()
    desktop.user = Mock()
    desktop.user.GetForegroundWindow.return_value = 1
    desktop.user.GetAsyncKeyState.return_value = 0
    desktop.foreground_exe = lambda: "WoW.exe"
    monkeypatch.setattr(foreground, "MsseCapture", Mock())
    press = desktop.press

    def trigger(kind, code, down):
        press(kind, code, down)
        if code == 37 and down:
            desktop.user.GetAsyncKeyState.return_value = 0x8000

    desktop.press = trigger
    game = foreground.ForegroundGame(desktop, "wow.exe")
    try:
        game.emit(Command(op="key_down", key="W"))
        with pytest.raises(RuntimeError, match="input_cancelled"):
            game.emit(Command(op="key_tap", key="LEFT", hold_ms=2000))
        desktop.user.GetAsyncKeyState.return_value = 0
        game._watcher.join(1)
        assert game.stop_reason == "F12" and game.stop_report[-1]
        assert game.output.panicked and not game.output.held
        with pytest.raises(RuntimeError, match="window_inactive"):
            game.emit(Command(op="key_down", key="W"))
        assert sorted(desktop.events) == sorted([
            ("key", code, down) for code in (87, 37) for down in (True, False)])
    finally:
        assert game.close()


def test_failed_release_stays_due_and_other_keys_are_released():
    out, desktop = executor()
    assert out.execute(Command(op="key_down", key="SHIFT"))
    assert out.execute(Command(op="key_down", key="W"))
    press = desktop.press

    def fail_w(kind, code, down):
        if code == 87 and not down:
            raise OSError("failed key up")
        press(kind, code, down)

    desktop.press = fail_w
    assert not out.panic() and out.held == {("key", 87)}
    assert not out.execute(Command(op="key_down", key="W"))
    desktop.press = press
    assert out.execute(Command(op="stop_all")) and not out.held
    assert len([e for e in desktop.events if not e[-1]]) == 2


def test_press_with_uncertain_os_result_still_gets_a_release():
    out, desktop = executor()
    press = desktop.press

    def uncertain(kind, code, down):
        press(kind, code, down)
        if down:
            raise OSError("uncertain key down")

    desktop.press = uncertain
    assert not out.execute(Command(op="key_down", key="W"))
    assert out.panic() and desktop.events == [("key", 87, True), ("key", 87, False)]
