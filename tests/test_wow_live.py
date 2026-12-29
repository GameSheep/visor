import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from visor.games.status_lamps import LampRow, read_lamp_row
from visor.games.waypoints import TrailFollower
from visor.games.wow_classic import live
from visor.games.wow_classic.field import FieldController
from visor.games.wow_classic.vision import candidates


def lamps(*active):
    return LampRow(tuple(i in active for i in range(1, 30)), (8, 8), 8)


def paint(frame, y, bits):
    colors = (
        [(255, 0, 255)]
        + [(255, 255, 255) if b else (0, 0, 0) for b in bits]
        + [(255, 255, 0)]
    )
    for i, c in enumerate(colors):
        frame[y : y + 8, 4 + 8 * i : 12 + 8 * i] = c


def test_real_screen_encoding_and_candidates():
    frame = np.zeros((600, 900, 3), dtype=np.uint8)
    bits = lamps(1, 7, 12, 16).bits
    paint(frame, 4, bits)
    numbers = ((321, 16), (2714, 12), (52, 12))
    paint(frame, 15, [v & (1 << i) for v, n in numbers for i in range(n)])
    cv2.rectangle(frame, (330, 300), (379, 305), (0, 0, 210), -1)
    assert read_lamp_row(frame, 29).bits == bits
    assert live.map_fix(frame) == (321, 2714, 52)
    assert candidates(frame) == [("enemy", 355, 325)]
    frame[4:12, 12:20] = (0, 120, 255)
    assert read_lamp_row(frame, 29) is None


def test_verify_hover_then_attack_only_quest_target():
    c = FieldController()
    mob = ("enemy", 120, 200)
    assert c.step(lamps(1, 12), [mob], 0)[1].op == "mouse_move"
    cmd = c.step(lamps(1, 7, 8, 12), [mob], 1, cursor=(120, 200))[1]
    assert cmd.button == "right"
    c = FieldController(probe=mob)
    cmd = c.step(lamps(1, 9, 12), [mob], 0, cursor=(120, 200))[1]
    assert cmd.op != "mouse_click"


@pytest.mark.parametrize(
    "cursor,others", [((0, 0), []), ((120, 200), [("enemy", 150, 205)])]
)
def test_avoid_wrong_cursor_or_extra_mob(cursor, others):
    mob = ("enemy", 120, 200)
    c = FieldController(probe=mob)
    cmd = c.step(lamps(1, 7, 8, 12), [mob, *others], 0, cursor=cursor)[1]
    assert cmd.op != "mouse_click"


def test_rest_dialog_and_combat_priorities():
    c = FieldController()
    row = lamps(1, 4, 11, 12, 23)
    assert c.step(row, [], 0)[1].x == row.cell(7)[0]
    assert c.step(row, [], 2)[1] is None
    assert c.step(lamps(1, 2, 3), [], 3)[1] is None
    assert c.step(lamps(12, 23), [], 4)[1] is None


def test_trail_uses_motion_and_stops_when_stuck():
    trail = TrailFollower([[9, 100, 100], [9, 160, 100]])
    assert trail.advance(None) == "wait"
    assert trail.advance((8, 100, 100)) == "wrong_map"
    assert trail.advance((9, 100, 100)) == "UP"
    assert trail.advance((9, 100, 105)) == "LEFT"
    for _ in range(5):
        last = trail.advance((9, 100, 105))
    assert last == "stuck"
    assert trail.advance((9, 160, 100)) == "done"


def test_installer_is_repeatable_and_preserves_existing_files(tmp_path):
    with pytest.raises(ValueError):
        live.install(tmp_path)
    (tmp_path / "WoW.exe").touch()
    dest = live.install(tmp_path)
    assert live.install(tmp_path) == dest
    (dest / "VisorField.lua").write_text("changed")
    with pytest.raises(ValueError):
        live.install(tmp_path)
    assert (dest / "VisorField.lua").read_text() == "changed"


def test_live_entry_dispatch_and_focus_loss(monkeypatch):
    frame = np.zeros((600, 900, 3), dtype=np.uint8)
    frames = []
    for bits in [lamps(1, 12), lamps(1, 12, 16, 11, 18)]:
        f = frame.copy()
        paint(f, 4, bits.bits)
        frames.append(f)
    game = Mock(region=(0, 0, 900, 600))
    game.active.side_effect = [True, True, False]
    game.capture.grab.side_effect = frames
    desktop = Mock()
    desktop.foreground_exe.return_value = "Wow.exe"
    desktop.user.GetAsyncKeyState.return_value = 0
    desktop.cursor.return_value = (240, 320)
    monkeypatch.setattr(live, "Desktop", lambda: desktop)
    monkeypatch.setattr(live, "ForegroundGame", lambda *_: game)
    live.run(SimpleNamespace(route=None, record=None, grind=False))
    cmd = game.emit.call_args.args[0]
    assert (cmd.op, cmd.x, cmd.y) == ("mouse_click", 24, 8)
    game.close.assert_called_once()


def test_route_file_rejects_invalid_coordinates(tmp_path):
    p = tmp_path / "route.json"
    p.write_text(json.dumps([[1, -2, 3], [2, 4, 5]]))
    with pytest.raises(ValueError):
        live.load_trail(p)


@pytest.mark.parametrize("f12", [False, True])
def test_foreground_session_releases_on_focus_loss_or_f12(monkeypatch, f12):
    import threading

    from visor.games import foreground

    desktop = Mock()
    desktop.user.GetForegroundWindow.return_value = 100
    desktop.region.return_value = (0, 0, 900, 600)
    desktop.foreground_exe.return_value = "WoW.exe"
    desktop.user.GetAsyncKeyState.return_value = 0
    lost = threading.Event()
    output = Mock()
    output.panic.side_effect = lost.set
    monkeypatch.setattr(foreground, "MsseCapture", Mock())
    monkeypatch.setattr(foreground, "WindowExecutor", lambda *args: output)
    game = foreground.ForegroundGame(desktop, "wow.exe")
    try:
        if f12:
            desktop.user.GetAsyncKeyState.return_value = 0x8000
        else:
            desktop.user.GetForegroundWindow.return_value = 101
        assert lost.wait(1)
        desktop.user.GetAsyncKeyState.return_value = 0
        assert game.stop_reason == ("F12" if f12 else None)
        with pytest.raises(RuntimeError):
            game.emit(Mock())
        output.execute.assert_not_called()
    finally:
        game.close()
    assert output.execute.call_args.args[0].op == "stop_all"


def test_f12_during_dispatch_cancels_the_rate_limit_retry():
    from threading import Event
    from visor.games.foreground import ForegroundGame

    game = object.__new__(ForegroundGame)
    game.desktop, game.output, game.stop = Mock(), Mock(), Event()
    game.active = Mock(return_value=True)
    game.desktop.user.GetAsyncKeyState.side_effect = [0, 0x8000]
    game.output.execute_with_reason.return_value = "rate_limited"
    with pytest.raises(RuntimeError, match="F12"):
        game.emit(Mock())
    assert game.stop.is_set() and game.stop_reason == "F12"
    game.output.panic.assert_called_once()
    assert game.output.execute_with_reason.call_count == 1


def test_critical_life_uses_only_emergency_slot():
    row = lamps(1, 2, 3, 11, 17, 18)
    state = FieldController()
    command = state.step(row, [], 0)[1]
    assert command.x == row.cell(10)[0]
    assert state.step(row, [], 0.5)[1] is None
    assert state.step(row, [], 2)[1].x == command.x
    assert state.step(row, [], 4)[1] is None


def test_crossing_an_observed_zone_boundary_is_bounded():
    route = [[12, 3200, 582], [48, 1062, 823], [48, 1080, 825]]
    follower = TrailFollower(route)
    assert follower.advance((12, 3200, 582)) == "UP"
    assert follower.advance((48, 1062, 823)) == "UP"
    assert follower.advance((48, 1080, 825)) == "done"
    follower = TrailFollower(route)
    for _ in range(4):
        assert follower.advance((12, 3200, 582)) == "UP"
    assert follower.advance((12, 3200, 582)) == "wrong_map"

def test_pc_command_batch_retries_only_unsent_command_and_records_partial_failure():
    from scripts.wow_bot import _emit_pc_batch
    from visor.games.foreground import ForegroundGame
    from visor.protocol import Command

    game = object.__new__(ForegroundGame)
    game.active = Mock(return_value=True)
    game.desktop = Mock()
    game.desktop.user.GetAsyncKeyState.return_value = 0
    game.output = Mock()
    game.output.execute_with_reason.side_effect = ["rate_limited", None, "point_outside_window"]
    commands = [Command(op="key_up", key="W"), Command(op="mouse_click", x=1, y=2),
                Command(op="key_down", key="W")]
    logger = Mock()
    with pytest.raises(RuntimeError, match="point_outside_window"):
        _emit_pc_batch(game, logger, SimpleNamespace(state="SCAN", commands=commands), None, Mock())
    assert [call.args[0] for call in game.output.execute_with_reason.call_args_list] == [
        commands[0], commands[0], commands[1]]
    logger.write.assert_called_once_with(event="input_interrupted", state="SCAN",
        completed=[commands[0].model_dump(exclude_none=True)],
        failed=commands[1].model_dump(exclude_none=True), reason="point_outside_window")


def test_capture_stall_stops_once_then_resumes_on_fresh_frame(monkeypatch):
    from scripts import wow_bot
    from visor.protocol import Command

    frame = np.zeros((64, 80, 3), dtype=np.uint8)
    camera, executor, bot, logger = Mock(), Mock(), Mock(), Mock()
    clock = SimpleNamespace(now=1.0)
    samples = iter([(1, frame, 1, 1), (1, frame, 1, 1), (1.1, frame, 2, 1),
                    (7, frame, 2, 1), (8, None, 0, 0), (9, frame, 3, 1), (10, frame, 4, 10)])

    def read_latest(**kwargs):
        clock.now, frame_read, fid, captured = next(samples)
        return frame_read, fid, captured

    camera.read_latest.side_effect = read_latest
    monkeypatch.setattr(wow_bot, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda _: None))
    monkeypatch.setattr(wow_bot.cv2, "VideoCapture", Mock())
    monkeypatch.setattr(wow_bot, "LatestFrameCamera", lambda *a, **kw: SimpleNamespace(start=lambda: camera))
    monkeypatch.setattr(wow_bot, "RP2040Executor", lambda cfg: executor)
    snap = Mock(v2_ready=True, combat=False, ready=True)
    snap.to_summary.return_value = dict(lvl=1, xp=0, hp=100, x=1, y=1)
    def decode(*args, **kwargs):
        snap.beat = int(clock.now == 10)
        snap.sample_seq = int(clock.now)
        return snap

    monkeypatch.setattr(wow_bot, "decode_lamp_frame", decode)
    bot.outcome_events = []
    bot.vision_events = []
    bot.last_diag = {}
    bot.kills = bot.deaths = 0
    bot.next_action_at = 0.
    def step(snap, frame, now):
        if now == 10:
            assert not bot.w_held
        bot.w_held = now == 1
        return SimpleNamespace(state="PATROL", reason="", commands=[Command(op="key_down", key="W")]
                               if now == 1 else [], tick_hint=0.1, done=now == 10)
    bot.step.side_effect = step
    executor.execute.return_value = True
    executor.execute_with_reason.return_value = None
    args = wow_bot.build_parser().parse_args(["--port", "mock"])
    # A recorder with no output dir is a pure no-op, which keeps this test about the capture
    # stall watchdog instead of about JPEG annotation.
    assert wow_bot._run_rp2040(args, bot, logger, wow_bot._DebugFrameRecorder(None)) == 0
    assert [(name, args[0].op) for name, args, _ in executor.method_calls if args] == [
        ("execute_with_reason", "key_down"), ("execute", "stop_all"), ("execute", "stop_all")]
    executor.close.assert_called_once()
    assert [call.kwargs["event"] for call in logger.write.call_args_list] == [
        "step", "input_result", "sample_skip", "camera_stalled", "camera_resumed", "step"]
    assert logger.write.call_args_list[2].kwargs["reason"]=="captured_during_input"
    assert bot.step.call_count==2
    camera.close.assert_called_once()

@pytest.mark.parametrize("fail_on_click", [True, False])
def test_pc_setup_recovery_remembers_completed_click(fail_on_click):
    from scripts.wow_bot import _emit_pc_batch
    from visor.protocol import Command

    frame = np.zeros((96, 128, 3), dtype=np.uint8)
    bot = SimpleNamespace(setup_done=True)
    setup = SimpleNamespace(state="SETUP", commands=[Command(op="mouse_click", x=8, y=8)])
    game = Mock()
    failure = RuntimeError("window_inactive")
    game.emit.side_effect = [failure] if fail_on_click else [None, failure]
    with pytest.raises(RuntimeError, match="window_inactive"):
        _emit_pc_batch(game, Mock(), setup, frame, bot)
    assert bot.setup_done == (not fail_on_click)
