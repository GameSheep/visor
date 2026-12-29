"""Exercise the live dispatch path with recording backends; no real keyboard or mouse."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import wow_bot
from tests.test_wow_unmapped_sweep_widens import _unknown, camp
from tools.wow_run_report import action_timeline, load_sessions, session_stats, show_actions
from visor.games.wow_classic.lamp_state import CommandCell
from visor.games.wow_classic.quest_actions import QuestActions
from visor.protocol import Command


class Recorder:
    step_id = 0

    def __init__(self):
        self.rows = []

    def write(self, **row):
        self.rows.append(dict(row, step_id=self.step_id))


@pytest.fixture
def loop(monkeypatch, request):
    bot, s, frame = camp()
    s = replace(_unknown(s), mode=2, dialog_open=True, turnin_code=getattr(request, "param", 4),
                mission_code=13, reward_seq=255, sample_seq=254)
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(wow_bot, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda _: None))
    log = Recorder()
    actions = QuestActions(log, "pc")

    def observe(snap, t, heading=None):
        log.step_id += 1
        clock.now = t
        actions.observe(log.step_id, t, snap, heading)
        log.write(event="step", snap=snap.to_summary(), state="TEST", scene=actions.scene, captured_at=t)

    observe(s, 1)
    return bot, s, frame, clock, log, actions, observe


@pytest.mark.parametrize("pc", [True, False])
@pytest.mark.parametrize("loop,npc", [(4, 2), (5, 3), (9, 4)], indirect=["loop"])
def test_delayed_payment_waits_from_click_and_is_settled_once(loop, pc, npc, capsys):
    bot, s, frame, clock, log, actions, observe = loop
    actions.backend = "pc" if pc else "rp2040"
    source = log.step_id
    click_id = f"{source}.0"
    res = bot.step(s, frame, 1)
    sent = []

    def send(cmd):
        sent.append(cmd.op)
        clock.now = 1.8
        return True

    wow_bot._emit_batch(send, log, res, frame, bot, actions, pc=pc)
    assert sent == ["mouse_click", "mouse_move"]
    assert bot.conditions.pending["handoff"].deadline == pytest.approx(5.8)
    for i, at in enumerate((2.5, 3.5, 5.2)):
        waiting = replace(s, sample_seq=(255+i) % 256)
        observe(waiting, at)
        assert not bot.step(waiting, frame, at).commands
    paid = replace(s, mode=0, dialog_open=False, turnin_code=0, reward_seq=0,
                   reward_code=s.turnin_code, reward_npc=npc, sample_seq=2)
    observe(paid, 5.5)
    bot.step(paid, frame, 5.5)
    assert any(e.get("event") == "effect_check" and e["result"] == "confirmed"
               and e["action_id"] == click_id for e in bot.vision_events)
    assert any(e["event"] == "order_complete" and e["action_id"] == click_id for e in bot.outcome_events)
    observe(replace(paid, sample_seq=3), 5.7)
    bot.step(replace(paid, sample_seq=3), frame, 5.7)
    assert not any(e["event"] == "order_complete" for e in bot.outcome_events)
    actions.gap("end")
    timeline = session_stats(log.rows)["actions"]
    click, park = timeline
    assert click["effect"] == "confirmed" and click["progress"] == "delivered"
    assert click["action_outcome"]["observed_step"] == source + 4
    assert click["feedback_ms"] == 3700
    truncated = [r for r in log.rows if r["step_id"] != source + 4 or r["event"] != "step"]
    assert action_timeline(truncated)[0]["reason"] == "missing_step"
    assert park["progress"] == park["effect"] == "unknown"
    assert len([r for r in log.rows if r["event"] == "action_outcome"]) == 2
    show_actions(timeline, 10)
    assert "delivered" in capsys.readouterr().out


@pytest.mark.parametrize("event,reason", [
    ("gap", "strip_missing"), ("death", "scene_changed"), ("zone", "scene_changed"),
    ("stale", "reward_missing_or_stale"), ("npc", "reward_mismatch"),
    ("code", "reward_mismatch"), ("late", "late_frame"), ("reset", "sample_reset"),
    ("attack", "interrupted"), ("shutdown", "shutdown"),
])
def test_invalid_payment_never_gets_credit(loop, event, reason):
    bot, s, frame, clock, log, actions, observe = loop
    res = bot.step(s, frame, 1)
    wow_bot._emit_pc_batch(Mock(), log, res, frame, bot, actions)
    if event in ("gap", "shutdown"):
        actions.gap(reason)
    paid = replace(s, reward_seq=254 if event == "stale" else 0,
                   reward_code=1 if event == "code" else 4, reward_npc=1 if event == "npc" else 2,
                   combat=event == "attack", player_dead=event == "death",
                   zone_hash=s.zone_hash + (event == "zone"), sample_seq=12 if event != "reset" else 253)
    observe(paid, 5.2 if event == "late" else 2)
    actions.gap("end")
    click = action_timeline(log.rows)[0]
    assert click["reason"] == reason and click["progress"] != "delivered"
    assert click["effect"] != "confirmed"


@pytest.mark.parametrize("pc", [True, False])
@pytest.mark.parametrize("stale_at_start", [True, False])
def test_expired_dialog_never_clicks_or_collects_reward(loop, pc, stale_at_start):
    bot, s, frame, clock, log, actions, observe = loop
    res = bot.step(s, frame, 1)
    res.commands.insert(0, Command(op="key_up", key="W"))
    res.commands.append(Command(op="key_down", key="W"))
    if stale_at_start:
        clock.now = 1.6
    sent = []

    def send(cmd):
        sent.append(cmd.op)
        clock.now = 1.7
        return True

    result = wow_bot._emit_batch(send, log, res, frame, bot, actions, pc=pc)
    assert sent == ["key_up", "stop_all"] and result["skipped"]
    assert not bot.w_held and bot.handoff is None and not bot.conditions.pending
    assert actions.view is None and not actions.plans
    paid = replace(s, mode=0, dialog_open=False, turnin_code=0, reward_seq=0,
                   reward_code=s.turnin_code, reward_npc=2, sample_seq=255)
    observe(paid, 2)
    bot.step(paid, frame, 2)
    rows = {r["action_id"]: r for r in action_timeline(log.rows)}
    assert rows["1.1"]["action_plan"]["dispatch_by"] == pytest.approx(1.45)
    for action in ("1.1", "1.2"):
        assert rows[action]["status"] == "cancelled" and rows[action]["reason"] == "frame_expired"
        assert rows[action]["action_receipt"]["attempts"] == 0
    assert all(r["progress"] == "unknown" for r in rows.values())
    assert not any(e["event"] == "order_complete" for e in bot.outcome_events)


def test_expired_cursor_retry_does_not_click_twice(loop):
    bot, s, frame, clock, log, actions, _ = loop
    res = bot.step(s, frame, 1)
    sent = []

    def send(cmd):
        sent.append(cmd.op)
        if cmd.op == "mouse_click":
            clock.now = 1.5
            raise RuntimeError("cursor")

    wow_bot._emit_batch(send, log, res, frame, bot, actions, pc=True)
    assert sent == ["mouse_click", "stop_all"] and bot.handoff is None
    click = action_timeline(log.rows)[0]
    assert click["action_receipt"]["attempts"] == 1 and click["reason"] == "frame_expired"


def test_failed_prerequisite_releases_and_cancels_suffix(loop):
    bot, s, frame, clock, log, actions, observe = loop
    res = bot.step(s, frame, 1)
    res.commands.append(Command(op="key_down", key="W"))
    game = Mock()
    game.emit.side_effect = [RuntimeError("cursor"), RuntimeError("cursor"), None]
    receipt = wow_bot._emit_pc_batch(game, log, res, frame, bot, actions)
    assert receipt["skipped"] == 1 and bot.handoff is None
    assert "handoff" not in bot.conditions.pending
    assert [c.args[0].op for c in game.emit.call_args_list] == ["mouse_click", "mouse_click", "stop_all"]
    rows = {r["action_id"]: r for r in action_timeline(log.rows)}
    assert rows["1.0"]["action_receipt"]["attempts"] == 2
    assert rows["1.0"]["status"] == "failed"
    assert rows["1.1"]["status"] == "cancelled"
    assert rows["1.0.release"]["status"] == "completed"
    assert all(r["effect"] == "unknown" for r in rows.values())


@pytest.mark.parametrize("pc", [True, False])
def test_partial_batch_keeps_prefix_and_never_sends_suffix(loop, pc):
    bot, s, frame, clock, log, actions, observe = loop
    res = SimpleNamespace(state="TEST", commands=[Command(op="key_down", key="W"),
                          Command(op="key_tap", key="RIGHT"), Command(op="key_tap", key="TAB")])
    send = Mock(side_effect=[True, RuntimeError("window_inactive") if pc else False])
    with pytest.raises(RuntimeError):
        wow_bot._emit_batch(send, log, res, frame, bot, actions, pc=pc)
    actions.gap("interrupted")
    assert send.call_count == 2
    assert [r["status"] for r in action_timeline(log.rows)] == ["completed", "failed", "cancelled"]


def test_reordered_reward_does_not_rearm_old_payment_or_cross_gap(loop):
    bot, s, frame, clock, log, actions, observe = loop
    s = replace(s, reward_seq=12, reward_code=4, reward_npc=2)
    bot.step(s, frame, 1)
    for i, serial in enumerate((11, 12, 13, 13, 14)):
        if serial == 14:
            bot.interrupt_observation()
        bot.step(replace(s, reward_seq=serial, sample_seq=i), frame, 2+i)
        events = [e for e in bot.outcome_events if e["event"] == "quest_reward"]
        assert len(events) == int(i == 2)


def test_dialog_loses_turnin_code_before_reward_and_cannot_submit_again(loop):
    bot, s, frame, clock, log, actions, observe = loop
    res = bot.step(s, frame, 1)
    wow_bot._emit_pc_batch(Mock(), log, res, frame, bot, actions)
    cleared = replace(s, turnin_code=0, sample_seq=255, any_quest_complete=False)
    observe(cleared, 2.7)
    assert not bot.step(cleared, frame, 2.7).commands
    assert not any(e["event"] == "order_complete" for e in bot.outcome_events)
    paid = replace(cleared, mode=0, dialog_open=False, sample_seq=0,
                   reward_seq=0, reward_code=4, reward_npc=2)
    observe(paid, 3.1)
    bot.step(paid, frame, 3.1)
    assert any(e["event"] == "order_complete" and e["action_id"] == "1.0" for e in bot.outcome_events)
    assert action_timeline(log.rows)[0]["progress"] == "delivered"


def test_backpack_interruption_cannot_confirm_sale_from_later_free_space(loop):
    bot, s, frame, clock, log, actions, observe = loop
    full = replace(s, mode=0, dialog_open=False, turnin_code=0, service_panel=True,
                   free_bag_slots=0, has_grey_trash=True, sample_seq=255)
    observe(full, 1.1)
    x, y = full.cell(CommandCell.LOOT_OR_DIALOG)
    actions.plan([Command(op="mouse_click", x=x, y=y)], "VENDOR", "supply")
    actions.receipt("2.0", 1.12, 1.15, "completed")
    observe(replace(full, combat=True, sample_seq=0), 1.3)
    observe(replace(full, free_bag_slots=2, sample_seq=1), 1.5)
    result, = action_timeline(log.rows)
    assert result["reason"] == "interrupted"
    assert result["effect"] == result["progress"] == "unknown"


def test_effect_and_task_evidence_are_independent(loop):
    bot, s, frame, clock, log, actions, observe = loop
    actions.plan([Command(op="key_down", key="W")], "WALK", "objective")
    actions.receipt("1.0", 1, 1.1, "completed")
    observe(replace(s, sample_seq=255, x=s.x+.1, xp_pct=99), 1.3)
    actions.plan([Command(op="key_tap", key="W")], "WALK", "objective")
    actions.receipt("1.0", 1, 1.1, "completed")  # delayed duplicate, slot 0 reused
    actions.receipt("2.0", 1.3, 1.4, "completed")
    for i, t in enumerate((1.6, 3.0)):
        observe(replace(s, sample_seq=i, x=s.x+.1), t)
    rows = action_timeline(log.rows)
    assert [(r["effect"], r["progress"]) for r in rows] == [
        ("confirmed", "unchanged"), ("unchanged", "unchanged")]
    assert not rows[0]["duplicates"]


def test_counter_requires_two_raw_frames_same_objective_and_never_rewards_bounce(loop):
    bot, s, frame, clock, log, actions, observe = loop
    s = replace(s, mode=0, turnin_code=0, object_needed=True, sample_seq=255)
    observe(s, 1.1)
    actions.plan([Command(op="mouse_click", button="right", x=450, y=390)], "LOOT", "objective")
    actions.receipt("2.0", 1.12, 1.15, "completed")
    for i, rem in enumerate((1, 2, 1, 1, 2, 1, 1)):
        observe(replace(s, sample_seq=i, quest_remaining=rem), 1.3+i*.15)
    for i, fields in enumerate([dict(quest_key=None), dict(quest_remaining=0),
                                dict(quest_key=3), dict(objective_stage2=True, quest_remaining=0)]):
        observe(replace(s, sample_seq=8+i, **fields), 3+i*.2)
    stats = session_stats(log.rows)
    assert stats["objective_changes"] == 1
    assert stats["actions"][0]["progress"] == "advanced"
    assert next(r for r in log.rows if r["event"] == "objective_progress")["action_id"] == "2.0"


@pytest.mark.parametrize("interrupt", [False, True])
def test_loot_effect_precedes_counter_and_survives_loss_of_later_evidence(loop, interrupt):
    _, s, _, _, log, actions, observe = loop
    s = replace(s, mode=0, turnin_code=0, hover_corpse=True, sample_seq=255)
    observe(s, 1.1)
    actions.plan([Command(op="mouse_click", button="right", x=450, y=390)], "LOOT", "objective")
    actions.receipt("2.0", 1.12, 1.15, "completed")
    observe(replace(s, mode=1, sample_seq=0), 1.3)
    if interrupt:
        actions.gap("camera_stalled")
    observe(replace(s, quest_remaining=1, sample_seq=1), 1.7)
    observe(replace(s, quest_remaining=1, sample_seq=2), 1.9)
    result, = action_timeline(log.rows)
    assert result["effect"] == "confirmed"
    assert result["progress"] == ("unknown" if interrupt else "advanced")
    assert not result["duplicates"]
    assert session_stats(log.rows)["objective_changes"] == int(not interrupt)


def test_no_cached_goal_across_stage_or_map_changes(loop):
    _, s, *_ = loop
    cache = {}
    s = replace(s, objective_stage2=False)
    wow_bot._hold_quest_fields(s, cache, 1)
    missing = replace(s, quest_remaining=None)
    assert wow_bot._hold_quest_fields(missing, cache, 1.1).quest_remaining == s.quest_remaining
    stage = replace(missing, objective_stage2=True)
    assert wow_bot._hold_quest_fields(stage, cache, 1.2).quest_remaining is None
    new_zone = replace(missing, zone_hash=13, quest_key=None)
    assert wow_bot._hold_quest_fields(new_zone, cache, 1.3).quest_key is None


def test_dead_ghost_alive_requires_separate_feedback_and_ignores_corpse_xp(loop):
    _, s, _, _, log, actions, observe = loop
    dead = replace(s, player_dead=True, mode=0, sample_seq=255)
    observe(dead, 1.2)
    x, y = dead.cell(CommandCell.RELEASE_OR_REZ)
    cmd = Command(op="mouse_click", x=x, y=y)
    actions.plan([cmd], "DEAD", "recovery")
    actions.receipt("2.0", 1.21, 1.22, "completed")
    observe(replace(dead, player_dead=False, player_ghost=True, xp_pct=99, sample_seq=0), 1.4)
    actions.plan([cmd], "GHOST", "recovery")
    actions.receipt("3.0", 1.41, 1.42, "completed")
    observe(replace(s, hp_pct=50, sample_seq=1), 1.8)
    assert [(r["reason"], r["effect"], r["progress"]) for r in action_timeline(log.rows)] == [
        ("release", "confirmed", "unknown"), ("revive", "confirmed", "unknown")]


def test_report_joins_out_of_order_and_rejects_missing_or_conflicting_receipts(loop):
    bot, s, frame, clock, log, actions, observe = loop
    actions.plan([Command(op="key_tap", key="TAB")], "SCAN", "kill")
    actions.receipt("1.0", 1, 1.1, "completed")
    actions.gap("no_frame")
    p, r, o = [row for row in log.rows if row["event"].startswith("action_")]
    assert action_timeline([o, r, p, r])[0]["duplicates"] == 1
    assert action_timeline([p, r])[0]["reason"] == "unsettled"
    assert action_timeline([p, o])[0]["reason"] == "missing_receipt"
    assert action_timeline([p, r, dict(r, status="failed"), o])[0]["status"] == "conflict"
    fake = dict(o, effect="confirmed", observed_at=1.05, observed_step=2)
    assert action_timeline([p, r, fake])[0]["reason"] == "invalid_timing"
    assert action_timeline([dict(p, dispatch_by=1.), r, fake])[0]["reason"] == "frame_expired"
    assert action_timeline([p, fake])[0]["effect"] == "unknown"
    assert action_timeline([dict(event="input_result", completed=[])]) == []


def test_camera_late_uart_reply_cannot_confirm_release(loop, monkeypatch, tmp_path):
    """Exercise the real executor, including its stop path, against a fake UART."""
    from visor import protocol

    bot, snap, frame, _, _, _, _ = loop
    cam, serial = Mock(), Mock()
    cam.read_latest.side_effect = [(frame, 0, 1.), (frame, 1, 1.), KeyboardInterrupt()]
    serial.in_waiting = 0
    serial.timeout = .5
    serial.write.side_effect = len
    serial.readline.side_effect = [b"", b'{"ok":true}\n']
    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=lambda *a, **kw: serial))
    monkeypatch.setattr(protocol, "time", wow_bot.time)
    monkeypatch.setattr(wow_bot.cv2, "VideoCapture", Mock())
    monkeypatch.setattr(wow_bot, "LatestFrameCamera", lambda *a, **kw: SimpleNamespace(start=lambda: cam))
    monkeypatch.setattr(wow_bot, "decode_lamp_frame", lambda *a, **kw: snap)
    args = wow_bot.build_parser().parse_args(["--port", "mock", "--mode", "quest"])
    log = wow_bot._JsonlLog(tmp_path / "run.jsonl")
    try:
        with pytest.raises(RuntimeError, match="rp2040_unverified_release"):
            wow_bot._run_rp2040(args, bot, log, wow_bot._DebugFrameRecorder(None))
    finally:
        log.close()
    assert [json.loads(c.args[0])["op"] for c in serial.write.call_args_list] == ["mouse_click", "stop_all"]
    assert not bot.handoff and "handoff" not in bot.conditions.pending
    rows = load_sessions(tmp_path / "run.jsonl")[0]
    click, release = action_timeline(rows)
    assert click["status"] == release["status"] == "failed"
    assert click["reason"] == "rp2040_ack_timeout"
    assert any(r["event"] == "release_unconfirmed" and r["reason"] == "rp2040_unverified_release"
               for r in rows)
    cam.close.assert_called_once()
    serial.close.assert_called_once()


@pytest.mark.parametrize("reject", [False, True])
def test_camera_runner_executes_and_verifies_dialog_pixels(monkeypatch, tmp_path, reject):
    """Decode actual rendered lamp pixels before and after the recorded HID click."""
    from visor.games.wow_classic.virtual_world import HistoricalTirisfalWorld

    bot, _, _ = camp()
    world = HistoricalTirisfalWorld(start_xy=(31.7, 65.65), start_level=3,
                                    force_death_at_kills=None, force_vendor_at_kills=None)
    npc = next(n for n in world.npcs if n.name == "Saltain")
    npc.available_quests = 1
    world.dialog_mode, world.active_npc = 2, npc
    world.quests, world.any_quest_complete = 0, False
    clock = SimpleNamespace(now=1.)
    cam = Mock()
    hardware = Mock()
    images = []

    def capture(**kwargs):
        i = len(images)
        if i == 5:
            raise KeyboardInterrupt
        clock.now = 1. + i
        if i == 3:
            world.dialog_mode, world.active_npc = 2, npc
            world.ready_quest_code = 4
            npc.turnin_ready = world.any_quest_complete = True
        frame = world.render_frame(clock.now)
        images.append(wow_bot.decode_lamp_frame(frame))
        return frame, i, clock.now

    def execute(cmd):
        if reject and cmd.op == "mouse_click":
            return "rp2040_rejected:unknown key"
        world.apply_commands([cmd], images[-1], clock.now)
        return None

    cam.read_latest.side_effect = capture
    hardware.execute_with_reason.side_effect = execute
    hardware.execute.return_value = True
    monkeypatch.setattr(wow_bot, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda _: None))
    monkeypatch.setattr(wow_bot.cv2, "VideoCapture", Mock())
    monkeypatch.setattr(wow_bot, "LatestFrameCamera", lambda *a, **kw: SimpleNamespace(start=lambda: cam))
    monkeypatch.setattr(wow_bot, "RP2040Executor", lambda cfg: hardware)
    args = wow_bot.build_parser().parse_args(["--port", "mock", "--mode", "quest"])
    log = wow_bot._JsonlLog(tmp_path / "run.jsonl")
    try:
        if reject:
            with pytest.raises(RuntimeError, match="rp2040_rejected"):
                wow_bot._run_rp2040(args, bot, log, wow_bot._DebugFrameRecorder(None))
        else:
            assert wow_bot._run_rp2040(args, bot, log, wow_bot._DebugFrameRecorder(None)) == 0
    finally:
        log.close()
    rows = load_sessions(tmp_path / "run.jsonl")[0]
    assert hardware.synchronous_ack is True
    assert hardware.execute.call_args.args[0].op == "stop_all"
    cam.close.assert_called_once()
    hardware.close.assert_called_once()
    if reject:
        timeline = action_timeline(rows)
        assert timeline[0]["status"] == "failed" and "rp2040_rejected" in timeline[0]["reason"]
        assert all(r["progress"] == "unknown" for r in timeline)
        assert world.report.quests_accepted == world.report.quests_turned_in == 0
        return
    assert world.report.quests_accepted == 1
    assert world.report.quests_turned_in == 1
    assert [r["frame_id"] for r in rows if r["event"] == "step"] == [1, 2, 3, 4]
    assert sum(r["progress"] == "accepted" for r in action_timeline(rows)) == 1
    assert sum(r["progress"] == "delivered" for r in action_timeline(rows)) == 1
