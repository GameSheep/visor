"""20 independent end-to-end & adversarial scenarios verifying GUI Agent, safety, recovery, and integration."""
from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autogame import desktop_agent, upgrade
from autogame.config import AppConfig
from autogame.decision.page_choice import PageExperience
from autogame.desktop_posts import PostQueue
from autogame.gui_agent import (
    ActionVerifier,
    AgentAction,
    BoundedMemory,
    CredentialVault,
    ElementResolver,
    EpisodicMemory,
    GuiAgentExecutor,
    LocatedElement,
    RiskLevel,
    SafetyMonitor,
    SkillLibrary,
    TaskCheckpointer,
    TaskLogger,
    TaskReplayer,
    classify_risk,
)
from autogame.gui_agent.benchmark import SimDesktop


def test_scenario_01_skill_match_then_episodic_recall(tmp_path):
    lib = SkillLibrary(tmp_path / "skills")
    ep = EpisodicMemory(tmp_path / "episodic.json")
    driver = SimDesktop()
    fast_calls = []

    def fast(ctx):
        fast_calls.append(ctx["fields"]["goal"])
        return {"action": "done", "result": "price=99", "confidence": 1.0}

    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs", fast_decide=fast, episodic=ep)
    out1 = ex.run("打开 Chrome 网站搜索价格并提取内容", task_id="s01_1",
                  skill_params={"url": "https://example.org", "keyword": "price", "topic": "价格"})
    assert out1.status == "done" and out1.used_skill == "browser_find_info"
    assert ep.find_match("Chrome 搜索价格") is not None

    # Second run recalls via episodic memory even if skill threshold wouldn't match directly
    out2 = ex.run("Chrome 搜索价格", task_id="s01_2",
                  skill_params={"url": "https://example.org", "keyword": "price", "topic": "价格"})
    assert out2.status == "done" and out2.used_skill == "browser_find_info"
    assert len(fast_calls) == 2


def test_scenario_02_adhoc_creates_draft_and_promote_enables_reuse(tmp_path):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    steps = iter([
        {"action": "launch", "app_name": "notepad", "confidence": 0.95},
        {"action": "type_text", "text": "audit note", "into": "editor", "confidence": 0.92},
        {"action": "done", "result": "written", "confidence": 1.0},
    ])
    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs", fast_decide=lambda _c: next(steps))
    out1 = ex.run("打开记事本写笔记", task_id="s02_1")
    assert out1.status == "done" and out1.draft_skill == "auto_s02_1"
    assert not lib.match("打开记事本写笔记")

    lib.promote_draft("auto_s02_1")
    assert lib.match("打开记事本写笔记")

    driver2 = SimDesktop()
    ex2 = GuiAgentExecutor(driver=driver2, skills=lib, log_root=tmp_path / "logs",
                           fast_decide=lambda _c: {"action": "done", "result": "reused", "confidence": 1.0})
    out2 = ex2.run("打开记事本写笔记", task_id="s02_2")
    assert out2.status == "done" and out2.used_skill == "auto_s02_1"


def test_scenario_03_medium_confidence_strict_verify_triggers_fallback(tmp_path):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)

    class SubtleDriver(SimDesktop):
        def screenshot(self):
            frame = np.zeros((100, 100, 3), dtype=np.uint8)
            if self._tick == 1:
                frame[:15, :15] = 255  # 2.25% diff: passes 0.99 normal, FAILS 0.97 strict
            elif self._tick >= 2:
                frame[:40, :40] = 255  # 16% diff: passes strict after fallback
            return frame

    driver = SubtleDriver()
    steps = iter([
        {"action": "click_element", "target": "地址栏", "fallback": "hotkey:ctrl+l", "confidence": 0.65},
        {"action": "done", "result": "ok", "confidence": 1.0},
    ])
    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs", fast_decide=lambda _c: next(steps))
    out = ex.run("聚焦地址栏", task_id="s03")
    assert out.status == "done"
    assert ("hotkey", None) in driver.history


def test_scenario_04_low_confidence_escalates_without_executing(tmp_path):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    deep_contexts = []

    def fast(_ctx):
        return {"action": "click_element", "target": "可疑按钮", "confidence": 0.35}

    def deep(ctx):
        deep_contexts.append(ctx)
        if len(deep_contexts) == 1:
            return {"action": "hotkey", "keys": "ctrl+l", "confidence": 0.92}
        return {"action": "done", "result": "escalated_ok", "confidence": 1.0}

    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs", fast_decide=fast, deepseek_decide=deep)
    out = ex.run("点可疑按钮", task_id="s04")
    assert out.status == "done" and out.escalations >= 1
    assert all(op != "click_element" for op, _ in driver.history)
    assert "【系统提示词】" in deep_contexts[0]["text"] and deep_contexts[0]["screenshot_b64"]


def test_scenario_05_low_confidence_executes_then_stops_when_stuck(tmp_path):
    """低置信不再当场 ask_human 放弃：先按大模型的判断执行。
    但一直重复同一个动作会被识别，最终交人工，不会无限打转。"""
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    ex = GuiAgentExecutor(
        driver=driver, skills=lib, log_root=tmp_path / "logs",
        fast_decide=lambda _c: {"action": "click_element", "target": "A", "confidence": 0.2},
        deepseek_decide=lambda _c: {"action": "click_element", "target": "B", "confidence": 0.3},
    )
    out = ex.run("不确定操作", task_id="s05")
    assert driver.history, "低置信也要真的执行，不能当场放弃"
    assert out.status == "ask_human" and out.steps <= 16


def test_scenario_06_repeated_failure_retries_then_hands_over(tmp_path):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    driver._fail_targets.add("失效按钮")
    ex = GuiAgentExecutor(
        driver=driver, skills=lib, log_root=tmp_path / "logs",
        fast_decide=lambda _c: {"action": "click_element", "target": "失效按钮", "confidence": 0.9},
        deepseek_decide=lambda _c: {"action": "click_element", "target": "失效按钮", "confidence": 0.9},
    )
    out = ex.run("点击失效按钮", task_id="s06")
    # 不再数到第 3 步就把任务判死；连续 12 步毫无推进才会交人工
    assert out.status == "ask_human" and out.steps >= 6
    steps = TaskReplayer(tmp_path / "logs" / "task_s06").load_steps()
    assert steps[-1]["verification"] in {"stalled", "repeat", "failed"}


def test_scenario_07_wait_until_timeout_escalates_to_deepseek(tmp_path):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    fast = iter([
        {"action": "wait_until", "condition": "timeout_spinner", "timeout": 1, "confidence": 0.9},
        {"action": "done", "result": "refreshed", "confidence": 1.0},
    ])
    deep = iter([
        {"action": "hotkey", "keys": "f5", "confidence": 0.95},
    ])
    ex = GuiAgentExecutor(
        driver=driver, skills=lib, log_root=tmp_path / "logs",
        fast_decide=lambda _c: next(fast), deepseek_decide=lambda _c: next(deep),
    )
    out = ex.run("等待页面加载", task_id="s07")
    assert out.status == "done" and out.escalations >= 1


def test_scenario_08_wal_checkpoint_identifies_inflight_crash(tmp_path):
    cp = TaskCheckpointer(tmp_path / "cp")
    cp.record_start("crash08", "导入数据", 1, "launch", {"app": "excel"})
    cp.record_finish("crash08", "导入数据", 1, "launch", {"app": "excel"}, status="completed", observation="opened")
    cp.record_start("crash08", "导入数据", 2, "click_element", {"target": "提交"})
    summary = cp.resume_summary("crash08")
    assert summary["found"] is True
    assert [e.step_index for e in summary["completed_steps"]] == [1]
    assert summary["in_flight"].step_index == 2 and summary["in_flight"].action_name == "click_element"


def test_scenario_09_4tier_locator_falls_back_to_icon_template(tmp_path):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    resolver = ElementResolver(
        uia_finder=lambda _t: None,
        ocr_finder=lambda _t: None,
        anchor_finder=lambda _t: (_ for _ in ()).throw(RuntimeError("anchor unavailable")),
        template_finder=lambda t: LocatedElement(tier="icon_template", name=t, cx=420, cy=260, score=0.91),
    )
    driver = SimDesktop()
    steps = iter([
        {"action": "click_element", "target": "铅笔图标", "confidence": 0.9},
        {"action": "done", "result": "clicked", "confidence": 1.0},
    ])
    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs",
                          fast_decide=lambda _c: next(steps), resolver=resolver)
    out = ex.run("点击铅笔图标", task_id="s09")
    assert out.status == "done"
    logged = TaskReplayer(tmp_path / "logs" / "task_s09").load_steps()
    assert "icon_template: 命中 '铅笔图标' @ (420, 260)" in logged[0]["opencv_observation"]


def test_scenario_10_3tier_risk_blocks_and_confirms(tmp_path):
    assert classify_risk(AgentAction(action="type_text", text="reg delete hklm\\software", into="cmd", confidence=0.95))[0] == RiskLevel.BLOCKED
    assert classify_risk(AgentAction(action="click_element", target="发送邮件", confidence=0.95))[0] == RiskLevel.CONFIRM_REQUIRED
    assert classify_risk(AgentAction(action="hotkey", keys="ctrl+f", confidence=0.95))[0] == RiskLevel.SAFE

    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs",
                          fast_decide=lambda _c: {"action": "click_element", "target": "发送邮件", "confidence": 0.95})
    out = ex.run("发邮件", task_id="s10")
    assert out.status == "ask_human" and not driver.history


def test_scenario_11_credential_vault_isolated_across_all_outputs(tmp_path):
    vault = CredentialVault(tmp_path / "vault.enc")
    secret = "TopSecret#2026!Vault"
    vault.store("corp", username="admin", password=secret)
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    cp = TaskCheckpointer(tmp_path / "cp")
    driver = SimDesktop()
    seen_prompts = []

    def fast(ctx):
        seen_prompts.append(ctx["text"])
        if len(seen_prompts) == 1:
            return {"action": "fill_credentials", "service": "corp", "field": "password", "into": "密码框", "confidence": 0.95}
        return {"action": "done", "result": "logged_in", "confidence": 1.0}

    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs",
                          fast_decide=fast, vault=vault, checkpointer=cp)
    out = ex.run("登录公司内网", task_id="s11")
    assert out.status == "done"
    assert ("fill_credentials", secret) in driver.history
    for artifact in [
        tmp_path / "vault.enc",
        tmp_path / "logs" / "task_s11" / "steps.jsonl",
        tmp_path / "cp" / "s11.jsonl",
        tmp_path / "skills" / f"{out.draft_skill}.yaml",
    ]:
        assert secret not in artifact.read_text(encoding="utf-8")
    assert all(secret not in p for p in seen_prompts)


def test_scenario_12_emergency_stop_hotkey_freezes_execution(tmp_path):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    safety = SafetyMonitor()
    calls = {"n": 0}

    def fast(_ctx):
        calls["n"] += 1
        if calls["n"] == 1:
            safety.on_hotkey("Ctrl+Alt+End")
            return {"action": "hotkey", "keys": "ctrl+l", "confidence": 0.95}
        return {"action": "done", "result": "should_not_run", "confidence": 1.0}

    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs", fast_decide=fast, safety=safety)
    out = ex.run("中途急停", task_id="s12")
    assert out.status == "emergency_stop"
    assert ("release_all", None) in driver.history


def test_scenario_13_human_takeover_detection_pauses_on_cursor_jump(tmp_path):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop(cursor=(100, 100))
    safety = SafetyMonitor(takeover_px_threshold=50)
    calls = {"n": 0}

    def fast(_ctx):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"action": "hotkey", "keys": "ctrl+l", "confidence": 0.95}
        return {"action": "done", "result": "never", "confidence": 1.0}

    orig_exec = driver.execute
    def exec_and_move(act, secret_value=None):
        res = orig_exec(act, secret_value=secret_value)
        driver._cursor = (260, 100)  # Human grabs mouse after step 1
        return res
    driver.execute = exec_and_move

    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs", fast_decide=fast, safety=safety)
    out = ex.run("人工接管测试", task_id="s13")
    assert out.status == "human_takeover"
    assert ("release_all", None) in driver.history


def test_scenario_14_logger_100_retention_and_replay_diagnosis(tmp_path):
    log_root = tmp_path / "logs"
    for i in range(103):
        TaskLogger(log_root, f"r{i:03d}", max_tasks=100)
    assert len([p for p in log_root.iterdir() if p.is_dir()]) == 100

    logger = TaskLogger(log_root, "diag14", max_tasks=100)
    img = np.full((24, 32, 3), 80, dtype=np.uint8)
    logger.log_step(step=1, action={"action": "launch", "app_name": "chrome", "confidence": 0.95},
                    opencv_observation="opened", verification="passed", latency_ms=10, screenshot=img)
    logger.log_step(step=2, action={"action": "click_element", "target": "提交", "confidence": 0.9},
                    opencv_observation="unchanged", verification="failed", latency_ms=42, screenshot=img)
    replayer = TaskReplayer(logger.task_dir)
    assert replayer.failure_point()["step"] == 2
    assert (log_root.parent / replayer.failure_point()["screenshot"]).exists()


def test_scenario_15_bounded_memory_refuses_overflow_until_consolidated(tmp_path):
    mem = BoundedMemory(tmp_path / "MEMORY.md", budget=75, warn_at=0.8)
    assert mem.add("使用 Ctrl+L 聚焦地址栏")[0]
    ok, msg = mem.add("这是一条会超出七十五字符预算上限的额外长记忆条目用于测试拒绝写入")
    assert not ok and "上限" in msg
    assert mem.replace("使用 Ctrl+L 聚焦地址栏", "Ctrl+L")[0]
    assert mem.add("F9 急停")[0]


def test_scenario_16_ime_mode_switches_only_for_ascii(monkeypatch, tmp_path):
    from autogame.gui_agent import executor as ex_mod
    ime_calls = []

    @contextlib.contextmanager
    def fake_ime(*, force_english: bool = True):
        ime_calls.append(force_english)
        yield

    monkeypatch.setattr(ex_mod, "preserve_ime_mode", fake_ime)
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    steps = iter([
        {"action": "type_text", "text": "https://example.org", "into": "url", "confidence": 0.9},
        {"action": "type_text", "text": "中文关键词", "into": "search", "confidence": 0.9},
        {"action": "done", "result": "ok", "confidence": 1.0},
    ])
    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs", fast_decide=lambda _c: next(steps))
    out = ex.run("中英输入法测试", task_id="s16")
    assert out.status == "done" and ime_calls == [True, False]


def test_scenario_17_action_schema_blocks_pixel_coordinates():
    for bad in (
        {"action": "click_element", "target": "登录", "x": 10, "y": 20, "confidence": 0.9},
        {"action": "click_element", "target": "120, 340", "confidence": 0.9},
        {"action": "drag", "from_element": "(10,20)", "to_element": "Trash", "confidence": 0.9},
    ):
        with pytest.raises(ValueError, match="像素坐标"):
            AgentAction(**bad)


def test_scenario_18_popup_dismissal_verification():
    verifier = ActionVerifier()
    f1 = np.zeros((80, 80, 3), dtype=np.uint8)
    act = AgentAction(action="click_element", target="确定", confidence=0.92)
    assert verifier.verify(act, f1, f1, before_state={"popups": ["弹窗A"]}, after_state={"popups": []}).passed
    assert not verifier.verify(act, f1, f1, before_state={"popups": ["弹窗A"]}, after_state={"popups": ["弹窗A"]}).passed


def test_scenario_19_desktop_agent_console_distractor_must_execute(tmp_path, monkeypatch):
    queue = PostQueue(tmp_path)
    goal = "打开 example.org 搜索 新品"
    queue.prepare_goal(goal)
    ident = queue.start("Console")
    monkeypatch.setattr(desktop_agent, "_page_doc", lambda _: {"url": "http://localhost/console", "links": []})
    monkeypatch.setattr(desktop_agent, "_find_window", lambda *_: [])
    monkeypatch.setattr(desktop_agent, "trail_enabled", lambda: False)
    desktop = SimpleNamespace(
        user=SimpleNamespace(GetForegroundWindow=lambda: 17, GetClipboardSequenceNumber=lambda: 1),
        foreground_exe=lambda: "cmd.exe", window_title=lambda _: goal,
        region=lambda _: (0, 0, 300, 200),
    )
    class Reader:
        async def read(self, _frame):
            return [(goal, (10, 10, 280, 30))]
    def chat(_ep, system, _payload):
        if system == desktop_agent._PLAN_SYSTEM:
            return json.dumps({"mode": "execute", "target_host": "example.org", "search_query": "新品",
                               "plan": ["打开网站"], "checks": {"window": "Chrome", "visible": ["新品"]}})
        return json.dumps({"op": "done", "result": "假装完成"})
    monkeypatch.setattr(desktop_agent, "chat", chat)
    desktop_agent.run_desktop_goal(
        AppConfig(), desktop, queue, ident, goal, threading.Event(),
        reader=Reader(), capture_factory=lambda r: SimpleNamespace(grab=lambda: np.zeros((200, 300, 3), np.uint8)),
        experience=PageExperience(), max_steps=2,
    )
    assert queue.snapshot(ident)["state"] != "done"


def test_scenario_20_upgrade_tampered_snapshot_and_non_loopback_auth(tmp_path, monkeypatch):
    from test_settings import _cfg, _hub, _client, _h
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))

    # Tampered snapshot fails before touching live files
    (tmp_path / "cfg.yaml").write_text("v1")
    snap = Path(upgrade.snapshot(tmp_path, "s20")["path"])
    (snap / "cfg.yaml").write_text("tampered")
    (tmp_path / "cfg.yaml").write_text("live")
    assert not upgrade.restore_snapshot(tmp_path, snap)["ok"]
    assert (tmp_path / "cfg.yaml").read_text() == "live"

    # Non-loopback server enforces token
    cfg = _cfg()
    cfg.server.host = "0.0.0.0"
    cfg.server.require_token = False
    client = _client(cfg, _hub(cfg))
    assert client.get("/api/config").status_code == 401
    assert client.get("/api/config", headers=_h()).status_code == 200
