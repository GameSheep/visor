import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from visor.games.wow_classic import research, screen_runner
from visor.games.wow_classic.pixels import PixelPolicy, ScreenProfile


def test_pixels_confirm_hud_and_target(tmp_path):
    rng = np.random.default_rng(12)
    frame = np.zeros((450, 800, 3), np.uint8)
    patch = rng.integers(0, 255, (12, 22), np.uint8)
    frame[5:17, 5:27] = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(tmp_path / "hud.png"), patch)
    (tmp_path / "profile.json").write_text(
        json.dumps(
            {
                "size": [800, 450],
                "regions": {},
                "templates": {"hud": {"file": "hud.png", "region": [0, 0, 40, 30]}},
            }
        )
    )
    profile = ScreenProfile(tmp_path)
    assert profile.observe(np.zeros_like(frame))[1] == {}
    frame[225:230, 300:350] = (0, 0, 220)
    scaled, hits = profile.observe(frame)
    assert hits == {"hud": (16, 11)}
    policy = PixelPolicy()
    assert policy.decide(scaled, hits, "", {"幼狼"}, 0)[1].button == "left"
    assert policy.decide(scaled, hits, "森林狼", {"幼狼"}, 1)[1].button == "left"
    assert policy.decide(scaled, hits, "幼狼", {"幼狼"}, 2)[1].button == "right"
    assert policy.decide(scaled, {}, "幼狼", {"幼狼"}, 3)[1] is None


def test_deepseek_uses_web_tool_and_target_list(monkeypatch):
    post = Mock(
        return_value={"choices": [{"message": {"content": '{"targets":["幼狼"]}'}}]}
    )
    monkeypatch.setattr(research, "post_json", post)
    assert research.lookup("硬狼肉 2/8", "test") == {"幼狼"}
    assert post.call_args.kwargs["payload"]["tools"] == [
        {"type": "deepseek_web_search"}
    ]


def test_serial_probe_failure_never_dispatches(monkeypatch):
    capture = Mock()
    capture.read.return_value = (True, np.zeros((450, 800, 3), np.uint8))
    monkeypatch.setattr(screen_runner.cv2, "VideoCapture", lambda _: capture)
    monkeypatch.setattr(
        screen_runner, "ScreenProfile", lambda _: SimpleNamespace(regions={})
    )
    output = Mock()
    output.probe.return_value = {"ok": False}
    monkeypatch.setattr(screen_runner, "RP2040Executor", lambda _: output)
    with pytest.raises(RuntimeError, match="探活"):
        screen_runner.run(
            SimpleNamespace(profile="unused", backend="rp2040", camera=0, port="test")
        )
    output.execute.assert_not_called()
    output.close.assert_called_once()
    capture.release.assert_called_once()

@pytest.mark.parametrize("scenario,expected", [("black", []), ("same", ["mouse_click"]), ("gone", []), ("loot_same", ["mouse_click"]), ("loot_gone", [])])
def test_agent_dispatch_rechecks_native_buttons(monkeypatch, scenario, expected):
    from visor.games.wow_classic import perception
    frame=np.zeros((450,800,3),np.uint8)
    fresh=frame.copy()
    fresh[0,0,0]=int(scenario.endswith("gone"))
    capture=Mock()
    capture.read.side_effect=[(True,frame),(True,frame),(True,fresh),(False,None)]
    monkeypatch.setattr(screen_runner.cv2,"VideoCapture",lambda _:capture)
    def observe(f):
        return f, ({} if scenario=="black" else {"hud":(16,11)})
    profile=SimpleNamespace(size=(800,450),regions={},observe=observe)
    monkeypatch.setattr(screen_runner,"ScreenProfile",lambda _:profile)
    native=perception.detect_native_ui_windows
    def detect(f, **kwargs):
        state=native(f,**kwargs)
        if scenario!="black" and not f[0,0,0]:
            if scenario.startswith("loot"):
                state.update(loot_window=True,loot_slot_xy=(181,333))
            else:
                state.update(quest_dialog=True,quest_primary_btn=(181,333))
        return state
    monkeypatch.setattr(perception,"detect_native_ui_windows",detect)
    output=Mock()
    output.ack_errors=[]
    output.probe.return_value={"ok":True}
    monkeypatch.setattr(screen_runner,"RP2040Executor",lambda _:output)
    with pytest.raises(RuntimeError,match="采集源断开"):
        screen_runner.run(SimpleNamespace(profile="unused",backend="rp2040",camera=0,port="test"))
    commands=[call.args[0] for call in output.execute.call_args_list if call.args[0].op!="stop_all"]
    assert [cmd.op for cmd in commands]==expected
    if commands:
        assert (commands[0].x,commands[0].y)==(181,333)


def test_pending_turnin_checkpoint_persists_and_tolerates_corrupt_file(monkeypatch, tmp_path):
    checkpoint = tmp_path / "pending-turnin.json"
    checkpoint.write_text('{"title": "狼肉"}', encoding="utf-8")

    frame = np.full((450, 800, 3), (35, 130, 40), np.uint8)
    # 1st grab (init size), then 2 ticks: tick 1 requests L (open quest log), tick 2 sees empty_log & bags_open -> clears checkpoint
    frames = [
        (True, frame),
        (True, frame),
        (True, frame),  # verify frame for L
        (True, frame),
        (False, None),
    ]
    capture = Mock()
    capture.read.side_effect = frames
    monkeypatch.setattr(screen_runner.cv2, "VideoCapture", lambda _: capture)

    call_idx = {"n": 0}

    def observe(f):
        call_idx["n"] += 1
        if call_idx["n"] <= 2:
            return f, {"hud": (16, 11)}
        return f, {"hud": (16, 11), "empty_log": (20, 20), "bags_open": (30, 30)}

    profile = SimpleNamespace(size=(800, 450), regions={"free_slots": [0, 0, 10, 10]}, observe=observe)
    monkeypatch.setattr(screen_runner, "ScreenProfile", lambda _: profile)
    monkeypatch.setattr(screen_runner, "TesseractOCR", lambda *_: SimpleNamespace(read_text=lambda *a: "5"))
    output = Mock()
    output.ack_errors = []
    output.probe.return_value = {"ok": True}
    monkeypatch.setattr(screen_runner, "RP2040Executor", lambda _: output)

    with pytest.raises(RuntimeError, match="采集源断开"):
        screen_runner.run(SimpleNamespace(profile=tmp_path, backend="rp2040", camera=0, port="test"))

    sent_keys = [c.args[0].key for c in output.execute.call_args_list if c.args[0].op == "key_tap"]
    assert "L" in sent_keys
    assert json.loads(checkpoint.read_text(encoding="utf-8")) == {"title": None}

    # Corrupted checkpoint file is backed up and never crashes startup
    checkpoint.write_text("{corrupt", encoding="utf-8")
    capture2 = Mock()
    capture2.read.side_effect = [(True, frame), (False, None)]
    monkeypatch.setattr(screen_runner.cv2, "VideoCapture", lambda _: capture2)
    with pytest.raises(RuntimeError, match="采集源断开"):
        screen_runner.run(SimpleNamespace(profile=tmp_path, backend="rp2040", camera=0, port="test"))
    assert any(p.name.startswith("pending-turnin.json.corrupt-") for p in tmp_path.iterdir())


def test_cooldown_spell_stays_in_spellbook_as_not_ready(monkeypatch, tmp_path):
    frame = np.full((450, 800, 3), 110, np.uint8)
    # Action bar at (0, 420, 360, 30) -> 12 slots of 30px each; make slot 8 (x=210..240) dark (cooldown)
    frame[420:450, 210:240] = (15, 15, 15)
    capture = Mock()
    capture.read.side_effect = [(True, frame), (True, frame), (False, None)]
    monkeypatch.setattr(screen_runner.cv2, "VideoCapture", lambda _: capture)

    seen_spells = {}
    orig_step = screen_runner.WoWFieldAgent.step

    def spy_step(self, snap, **kwargs):
        seen_spells.update(snap.capabilities.spells)
        return orig_step(self, snap, **kwargs)

    monkeypatch.setattr(screen_runner.WoWFieldAgent, "step", spy_step)
    profile = SimpleNamespace(
        size=(800, 450),
        regions={"action_bar": [0, 420, 360, 30]},
        observe=lambda f: (f, {"hud": (16, 11), "spell:shield_bash:8": (225, 435), "empty_log": (20, 20)}),
    )
    monkeypatch.setattr(screen_runner, "ScreenProfile", lambda _: profile)
    monkeypatch.setattr(screen_runner, "TesseractOCR", lambda *_: SimpleNamespace(read_text=lambda *a: ""))
    output = Mock()
    output.ack_errors = []
    output.probe.return_value = {"ok": True}
    monkeypatch.setattr(screen_runner, "RP2040Executor", lambda _: output)

    with pytest.raises(RuntimeError, match="采集源断开"):
        screen_runner.run(
            SimpleNamespace(profile=tmp_path, backend="rp2040", camera=0, port="test", class_name="warrior")
        )
    assert "shield_bash" in seen_spells
    assert seen_spells["shield_bash"].ready is False
    assert seen_spells["shield_bash"].requires_shield is True

def test_reward_verification_with_missing_rows_and_retry(tmp_path):
    from visor.games.wow_classic.agent import WoWFieldAgent
    from visor.games.wow_classic.state import WorldSnapshot

    agent = WoWFieldAgent()
    hydrator = screen_runner._AgentFrameHydrator()
    checkpoint = screen_runner.TurninCheckpoint(tmp_path)
    fields = ["offer_title", "title:1", "objective:1:1"]
    profile = SimpleNamespace(regions={key: (i, 0, 1, 1) for i, key in enumerate(fields)})
    title = "收集硬鳞"
    now = 0

    def observe(mode, cues, rows):
        nonlocal now
        now += 4
        snap = WorldSnapshot(now=now)
        snap.ui.screen_mode = mode
        snap.ui.hud_visible = True
        snap.self_state.in_combat = False
        hits = {cue: (20, 20) for cue in ("hud", *cues)}
        ocr = SimpleNamespace(read_text=lambda image, x, *args: rows.get(fields[x], ""))
        hydrator.hydrate(snap, None, hits, profile, ocr, agent, "mage", now)
        decision = agent.step(snap, hits=hits)
        if decision.command:
            agent.action_sent(decision, now)
        checkpoint.sync(agent)
        return decision

    still_listed = {"title:1": title, "objective:1:1": "硬鳞 2/2"}
    observe("world", ["full_log", "quests_open"], still_listed)
    wrong = observe("quest_dialog", ["finish", "reward_choice"], {"offer_title": "收集硬麟"})
    assert wrong.command is None and agent.session.pending_turnin_quest is None
    finish = observe("quest_dialog", ["finish"], {"offer_title": title})
    assert finish.reason == "finish" and finish.command
    wait = observe("world", ["full_log", "quests_open"], {"title:1": "其他任务"})
    assert wait.reason == "verify_turnin_log" and wait.command is None
    observe("world", ["full_log", "quests_open"], still_listed)
    restored = WoWFieldAgent()
    screen_runner.TurninCheckpoint(tmp_path).load_into(restored)
    assert restored.session.pending_turnin_quest == title
    assert not restored.session.awaiting_turnin_log
    # A later unrelated removal cannot upgrade the failed click into a verified delivery.
    assert observe("world", ["empty_log"], {}).reason != "turnin_verified"
    assert observe("quest_dialog", ["finish"], {"offer_title": title}).command is None
    observe("world", ["full_log", "quests_open"], still_listed)
    assert observe("quest_dialog", ["finish"], {"offer_title": title}).reason == "finish"
    verified = observe("world", ["full_log"], {"title:1": "其他任务", "objective:1:1": "狼 0/3"})
    assert verified.reason == "turnin_verified" and verified.evidence["quest_title"] == title
    assert json.loads(checkpoint.path.read_text(encoding="utf-8")) == {"title": None}
