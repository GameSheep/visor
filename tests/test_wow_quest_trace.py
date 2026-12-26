"""Exercise the diagnostic path without issuing any real game inputs."""

import json
from dataclasses import replace
from unittest.mock import Mock

from scripts import wow_bot
from tests.test_wow_quest_plan import scenario
from visor.games.wow_classic.quest_trace import QuestTrace


def test_pc_quest_emission_links_to_observed_frame(monkeypatch, tmp_path):
    bot, snap, frame = scenario()
    desktop, game = Mock(), Mock()
    desktop.user.GetAsyncKeyState.side_effect = [0, 0, 0, 0, 0x8000]
    desktop.foreground_exe.return_value = "WoW.exe"
    game.region = (0, 0, 1280, 960)
    game.active.side_effect = [True, True, True, False]
    game.capture.grab.return_value = frame
    monkeypatch.setattr("visor.executor.windows_local.Desktop", lambda: desktop)
    monkeypatch.setattr("visor.games.foreground.ForegroundGame", lambda *a: game)
    monkeypatch.setattr(wow_bot, "_dump_strip", lambda *a: None)
    monkeypatch.setattr(wow_bot, "decode_lamp_frame", Mock(side_effect=[
        snap, replace(snap, x=31.16, quest_key=None), replace(snap, x=31.26, y=67.03)]))
    clock = Mock()
    clock.monotonic.return_value = 100.0
    def advance(_):
        clock.monotonic.return_value += 0.4
    clock.sleep.side_effect = advance
    monkeypatch.setattr(wow_bot, "time", clock)
    args = wow_bot.build_parser().parse_args(["--mode", "quest"])
    path = tmp_path / "run.jsonl"
    log = wow_bot._JsonlLog(path)
    try:
        assert wow_bot._run_pc(args, bot, log, wow_bot._DebugFrameRecorder(tmp_path)) == 0
    finally:
        log.close()
    records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    steps = [r for r in records if r["event"] == "step"]
    assert [r["step_id"] for r in steps] == [1, 2, 3]
    assert len({r["run_id"] for r in records}) == 1
    assert {p.as_posix() for p in (tmp_path / "raw").glob("*.jpg")} == {
        r["raw_img"] for r in steps if r.get("raw_img")
    }
    assert steps[0]["raw_img"] and not steps[1].get("raw_img")
    assert steps[1]["sensors"]["held_fields"] == ["quest_key"]
    assert steps[1]["feedback"]["after_step"] == 1
    assert steps[1]["feedback"]["wp_gain_yd"] > 4
    assert steps[0]["nav"]["route"][0] != steps[1]["nav"]["route"][0]
    receipt = next(r for r in records if r["event"] == "input_result")
    assert receipt["step_id"] == 1 and any(c["op"] == "key_tap" for c in receipt["completed"])
    assert receipt["batch_ms"] >= 0
    assert any(r["event"] == "progress_window" for r in records)


def test_trace_bypass_result_is_against_original_gate_and_ignores_gaps():
    bot, snap, frame = scenario()
    bot.step(snap, frame, 1)
    logger, trace = Mock(), QuestTrace()
    bot.vision_events = [dict(event="quest_bypass", source="vision"),
                         dict(event="vlm_scout", action="quest_bypass", rel_deg=-55)]
    bot.quest_travel.bypass = [bot.quest_route[-1]]
    trace.observe(bot, snap, frame, 1, 1, logger)
    bot.vision_events = []
    bot.quest_travel.bypass = []
    bot.quest_travel.return_deadline = 4
    trace.observe(bot, replace(snap, x=30.96), frame, 3, 2, logger)
    assert not logger.write.called
    bot.quest_travel.return_deadline = 0
    trace.observe(bot, replace(snap, x=30.96), frame, 4, 2, logger)
    rec = logger.write.call_args.kwargs
    assert rec["event"] == "bypass_result" and rec["from_step"] == 1 and rec["gain_yd"] < 0
    trace.gap()
    assert trace.observe(bot, snap, frame, 30, 3, logger)[1] is None
