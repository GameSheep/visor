"""Comprehensive tests for visor.gui_agent covering all Section 11 checklist items."""
from __future__ import annotations

import json
import numpy as np
import pytest

from visor.gui_agent import (
    ActionVerifier,
    AgentAction,
    CredentialVault,
    GuiAgentExecutor,
    SYSTEM_PROMPT,
    SafetyMonitor,
    SkillLibrary,
    TaskLogger,
    TaskReplayer,
    build_decision_context,
    is_sensitive_action,
    route_confidence,
)
from visor.gui_agent.benchmark import SimDesktop, run_benchmark


def test_action_space_rejects_raw_pixel_coordinates():
    with pytest.raises(ValueError, match="像素坐标"):
        AgentAction(action="click_element", target="按钮", x=100, y=200, confidence=0.9)
    with pytest.raises(ValueError, match="像素坐标"):
        AgentAction(action="click_element", target="(120, 340)", confidence=0.9)
    act = AgentAction(action="click_element", target="地址栏", fallback="hotkey:ctrl+l", confidence=0.92)
    assert act.target == "地址栏"


def test_confidence_routing_thresholds():
    assert route_confidence(0.85) == "direct"
    assert route_confidence(0.80) == "direct"
    assert route_confidence(0.65) == "strict_verify"
    assert route_confidence(0.50) == "strict_verify"
    assert route_confidence(0.49) == "escalate"


def test_decision_context_contains_all_required_sections():
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    ctx = build_decision_context(
        goal="打开 Chrome 搜索价格",
        active_window="Chrome",
        completed_steps=["launch(chrome) -> 成功"],
        opencv_observations=["检测到 Chrome 窗口在 (100,200)-(900,600)"],
        matched_skills=["browser_find_info"],
        last_action_result="passed",
        screenshot=frame,
    )
    assert ctx["system"] == SYSTEM_PROMPT
    for marker in ("【系统提示词】", "【任务目标】", "【当前状态】", "【可用动作清单】", "【上一次动作及验证结果】"):
        assert marker in ctx["text"]
    assert "检测到 Chrome 窗口" in ctx["text"]
    assert ctx["screenshot_b64"]


def test_opencv_verifier_frame_diff_and_strict_threshold():
    verifier = ActionVerifier(normal_sim_threshold=0.99, strict_sim_threshold=0.97)
    f1 = np.zeros((100, 100, 3), dtype=np.uint8)
    f2 = f1.copy()
    f2[:15, :15] = 255  # 2.25% changed -> similarity = 0.9775

    # High confidence (0.9) passes normal threshold (0.99)
    assert verifier.verify(AgentAction(action="click_element", target="按钮", confidence=0.9), f1, f2).passed
    # Medium confidence (0.65) triggers strict threshold (0.97) and fails
    assert not verifier.verify(AgentAction(action="click_element", target="按钮", confidence=0.65), f1, f2).passed
    # Unchanged frame fails
    assert not verifier.verify(AgentAction(action="click_element", target="按钮", confidence=0.9), f1, f1).passed


def test_skill_library_match_draft_and_promote(tmp_path):
    lib = SkillLibrary(tmp_path / "skills")
    matches = lib.match("打开 Chrome 网站搜索内容", params={"url": "https://example.org", "keyword": "k", "topic": "t"})
    assert matches and matches[0][0].name == "browser_find_info"

    draft = lib.create_draft(
        name="custom_flow",
        description="保存记事本文件",
        triggers=["记事本", "保存"],
        actions=[AgentAction(action="hotkey", keys="ctrl+s", confidence=0.95)],
        source="test",
    )
    assert draft.status == "draft"
    assert not lib.match("保存记事本文件")
    lib.promote_draft("custom_flow")
    assert lib.match("保存记事本文件")


def test_logger_retention_100_and_replay_failure_localization(tmp_path):
    log_root = tmp_path / "logs"
    for i in range(105):
        TaskLogger(log_root, f"{i:03d}", max_tasks=100)
    remaining = [p for p in log_root.iterdir() if p.is_dir() and p.name.startswith("task_")]
    assert len(remaining) == 100

    logger = TaskLogger(log_root, "replay_case", max_tasks=100)
    frame = np.full((30, 40, 3), 120, dtype=np.uint8)
    logger.log_step(step=1, action={"action": "launch", "app_name": "chrome", "confidence": 0.9},
                    opencv_observation="ok", verification="passed", latency_ms=12, screenshot=frame)
    logger.log_step(step=2, action={"action": "click_element", "target": "登录", "confidence": 0.9},
                    opencv_observation="no change", verification="failed", latency_ms=25, screenshot=frame)

    replayer = TaskReplayer(logger.task_dir)
    fail = replayer.failure_point()
    assert fail is not None and fail["step"] == 2 and fail["screenshot"].endswith("step_2.png")
    replayed = replayer.replay(lambda act, entry: act["action"])
    assert [r["replayed"] for r in replayed] == ["launch", "click_element"]


def test_executor_3x_failure_and_auto_draft(tmp_path):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    driver._fail_targets.add("坏按钮")
    ex = GuiAgentExecutor(
        driver=driver,
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: {"action": "click_element", "target": "坏按钮", "confidence": 0.9},
    )
    out = ex.run("点坏按钮", task_id="fail3")
    # 不再数到第 3 步就判死：会重试，只有连续 12 步毫无推进才交人工。
    # 配了大模型时先换路（见下一条用例），这条只验证"死路最终仍会停"。
    assert out.status == "ask_human" and out.steps >= 6 and "没有任何推进" in out.result

    # Ad-hoc success creates a draft skill
    driver2 = SimDesktop()
    steps = iter([
        {"action": "hotkey", "keys": "ctrl+s", "confidence": 0.95},
        {"action": "done", "result": "saved", "confidence": 1.0},
    ])
    ex2 = GuiAgentExecutor(driver=driver2, skills=lib, log_root=tmp_path / "logs", fast_decide=lambda _ctx: next(steps))
    out2 = ex2.run("保存文档", task_id="adhoc1")
    assert out2.status == "done" and out2.draft_skill == "auto_adhoc1"
    assert lib.get("auto_adhoc1").status == "draft"


def test_credential_vault_never_leaks_plaintext(tmp_path):
    vault = CredentialVault(tmp_path / "vault.enc")
    secret = "UltraSecretPass!999"
    vault.store("portal", username="bob", password=secret)
    assert secret not in (tmp_path / "vault.enc").read_text(encoding="utf-8")
    assert vault.resolve("portal", "password") == secret

    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    steps = iter([
        {"action": "fill_credentials", "service": "portal", "field": "password", "into": "密码框", "confidence": 0.95},
        {"action": "done", "result": "ok", "confidence": 1.0},
    ])
    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs", fast_decide=lambda _ctx: next(steps), vault=vault)
    out = ex.run("登录 portal", task_id="cred1")
    assert out.status == "done"
    assert ("fill_credentials", secret) in driver.history
    log_text = (tmp_path / "logs" / "task_cred1" / "steps.jsonl").read_text(encoding="utf-8")
    assert secret not in log_text


def test_safety_human_takeover_and_sensitive_whitelist():
    safety = SafetyMonitor(takeover_px_threshold=50)
    safety.set_expected_cursor((100, 100))
    assert not safety.check_human_activity((110, 110))
    assert safety.check_human_activity((250, 250))
    assert safety.paused_by_human

    assert is_sensitive_action(AgentAction(action="click_element", target="删除文件", confidence=0.95))
    assert is_sensitive_action(AgentAction(action="click_element", target="确认付款", confidence=0.95))
    assert not is_sensitive_action(AgentAction(action="hotkey", keys="ctrl+l", confidence=0.95))


def test_benchmark_16_tasks_all_pass(tmp_path):
    report = run_benchmark(tmp_path / "bench")
    assert report["total"] >= 15
    assert report["success_rate"] == 1.0, report["results"]


def test_wal_checkpointing_and_crash_resume(tmp_path):
    from visor.gui_agent import TaskCheckpointer

    cp = TaskCheckpointer(tmp_path / "checkpoints")
    cp.record_start("t1", "测试任务", 1, "launch", {"app": "chrome"})
    cp.record_finish("t1", "测试任务", 1, "launch", {"app": "chrome"}, status="completed", observation="ok")
    cp.record_start("t1", "测试任务", 2, "click_element", {"target": "提交"})
    summary = cp.resume_summary("t1")
    assert summary["found"] is True
    assert len(summary["completed_steps"]) == 1
    assert summary["in_flight"] is not None and summary["in_flight"].step_index == 2


def test_bounded_memory_budget_and_episodic_recall(tmp_path):
    from visor.gui_agent import BoundedMemory, EpisodicMemory

    mem = BoundedMemory(tmp_path / "MEMORY.md", budget=90, warn_at=0.8)
    ok, _ = mem.add("Chrome 默认使用 Ctrl+L 聚焦地址栏")
    assert ok
    ok2, msg2 = mem.add("这是一条非常长非常长非常长非常长非常长非常长非常长非常长非常长非常长的记忆条目")
    assert not ok2 and "上限" in msg2
    assert mem.replace("Ctrl+L", "用 Ctrl+L 聚焦地址栏")[0]
    assert mem.recall("Ctrl+L")

    ep = EpisodicMemory(tmp_path / "episodic.json")
    ep.record(goal="打开 Chrome 搜索新闻", target_app="Chrome", skill_name="browser_find_info", params={"url": "https://news.ycombinator.com"})
    matched = ep.find_match("Chrome 搜索新闻")
    assert matched is not None and matched["skill_name"] == "browser_find_info"


def test_progressive_disclosure_and_4tier_locator(tmp_path):
    from visor.gui_agent import ElementResolver, LocatedElement

    lib = SkillLibrary(tmp_path / "skills")
    idx = lib.skills_index()
    assert "browser_find_info:" in idx
    assert "steps:" not in idx
    assert "steps:" in lib.skill_view("browser_find_info")

    resolver = ElementResolver(
        uia_finder=lambda _t: None,
        ocr_finder=lambda t: LocatedElement(tier="ocr", name=t, cx=320, cy=180),
    )
    res = resolver.resolve("保存")
    assert res.found and res.element is not None and res.element.tier == "ocr"
    assert res.element.cx == 320 and len(res.attempts) == 2


def test_3tier_risk_blocks_catastrophic_commands(tmp_path):
    from visor.gui_agent import RiskLevel, classify_risk

    level, _ = classify_risk(AgentAction(action="type_text", text="format c:", into="cmd", confidence=0.95))
    assert level == RiskLevel.BLOCKED

    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    ex = GuiAgentExecutor(
        driver=driver,
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: {"action": "type_text", "text": "vssadmin delete shadows", "into": "cmd", "confidence": 0.95},
    )
    out = ex.run("清理系统", task_id="blocked1")
    assert out.status == "blocked"
    assert not driver.history


def test_executor_integrates_checkpoint_episodic_and_ime(tmp_path):
    from visor.gui_agent import BoundedMemory, ElementResolver, EpisodicMemory, LocatedElement, TaskCheckpointer

    lib = SkillLibrary(tmp_path / "skills")
    cp = TaskCheckpointer(tmp_path / "cp")
    ep = EpisodicMemory(tmp_path / "ep.json")
    mem = BoundedMemory(tmp_path / "MEMORY.md")
    mem.add("优先用快捷键")
    resolver = ElementResolver(uia_finder=lambda t: LocatedElement(tier="uia", name=t, cx=10, cy=20))
    driver = SimDesktop()
    steps = iter([{"action": "done", "result": "ok", "confidence": 1.0}])
    ex = GuiAgentExecutor(
        driver=driver,
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: next(steps),
        checkpointer=cp,
        episodic=ep,
        memory=mem,
        resolver=resolver,
    )
    out = ex.run("打开 Chrome 网站搜索价格并提取内容", task_id="int1", skill_params={"url": "https://example.org", "keyword": "price", "topic": "价格"})
    assert out.status == "done" and out.used_skill == "browser_find_info"
    assert cp.resume_summary("int1")["completed_steps"]
    assert ep.find_match("Chrome 搜索价格") is not None


def test_windows_driver_launch_focuses_existing_window_without_spawning(monkeypatch):
    from types import SimpleNamespace
    from visor.gui_agent import windows_driver as wd

    focused = []
    spawned = []
    monkeypatch.setattr(wd, "Desktop", lambda: SimpleNamespace(
        physical_pixels=lambda: None,
        user=SimpleNamespace(IsIconic=lambda h: False, ShowWindow=lambda *a: None, SetForegroundWindow=lambda h: focused.append(h)),
    ))
    monkeypatch.setattr(wd, "_find_window", lambda _d, pred: [(99, "QQ.exe", "QQ")] if pred(99, "QQ.exe", "QQ") else [])
    monkeypatch.setattr(wd.subprocess, "Popen", lambda *a, **kw: spawned.append(a))

    drv = wd.WindowsDesktopDriver()
    ok, note = drv.execute(AgentAction(action="launch", app_name="QQ", confidence=0.95))
    assert ok and "focused existing QQ.exe" in note
    assert focused == [99] and not spawned


def test_parameterized_skill_not_matched_without_params_and_baidu_phrase(tmp_path):
    from visor.desktop_agent import _baidu_search_query
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=True)
    # browser_find_info has {url}/{keyword}/{topic} placeholders so match() without params must skip it
    assert not lib.match("找到 chrome 浏览器 nodeseek 的 tab 搜索 CloudCone")
    assert lib.match("打开 Chrome 网站搜索价格并提取内容", params={"url": "https://example.org", "keyword": "price", "topic": "价格"})

    assert _baidu_search_query("去百度帮我搜一下gemini怎么取消jio重新订阅正价pro，并返回全部内容") == "gemini怎么取消jio重新订阅正价pro"
    assert _baidu_search_query("打开百度，搜索一下当前美元的汇率") == "当前美元的汇率"


def test_ocr_find_strips_ui_suffix_and_never_hijacks_qq_to_chrome(monkeypatch):
    from types import SimpleNamespace
    from visor.gui_agent import windows_driver as wd

    clicked = []
    chrome_calls = []
    monkeypatch.setattr(wd, "Desktop", lambda: SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: "QQ.exe",
        user=SimpleNamespace(GetForegroundWindow=lambda: 77),
    ))
    monkeypatch.setattr(wd, "_click_point", lambda _d, x, y: clicked.append((x, y)))
    monkeypatch.setattr(wd, "find_chrome_tab", lambda *a: chrome_calls.append(a) or ("", {}))

    drv = wd.WindowsDesktopDriver()
    drv._ocr_rows = [("繁花云|下一站（95）", (320, 50, 474, 86))]
    elem = drv._ocr_find("繁花云|下一站（95）群聊标签")
    assert elem is not None and (elem.cx, elem.cy) == (397, 68)

    ok, _ = drv.execute(AgentAction(action="click_element", target="繁花云|下一站（95）群聊标签", confidence=0.8))
    assert ok and clicked == [(397, 68)] and not chrome_calls

    # Missing target inside QQ must NOT trigger Chrome tab switching
    ok2, _ = drv.execute(AgentAction(action="click_element", target="不存在的QQ按钮", confidence=0.8))
    assert not ok2 and not chrome_calls


def test_click_chrome_tab_extracts_clean_keyword_before_ocr(monkeypatch):
    from types import SimpleNamespace
    from visor.gui_agent import windows_driver as wd

    seen = []
    clicked = []
    monkeypatch.setattr(wd, "Desktop", lambda: SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: "powershell.exe",
        user=SimpleNamespace(GetForegroundWindow=lambda: 1),
    ))
    monkeypatch.setattr(wd, "_click_point", lambda _d, x, y: clicked.append((x, y)))
    def fake_find(_desk, cand, _stop):
        seen.append(cand)
        if cand == "NodeSeek-搜索":
            return "已切到已有标签页", {"url": "https://www.nodeseek.com/search?q=CloudCone"}
        return "", {}
    monkeypatch.setattr(wd, "find_chrome_tab", fake_find)

    drv = wd.WindowsDesktopDriver()
    drv._ocr_rows = [("NodeSeek-搜索", (10, 10, 50, 20))]
    ok, note = drv.execute(AgentAction(action="click_element", target="Chrome 标签页 [3] NodeSeek-搜索", confidence=0.9))
    assert ok and "已切到" in note and seen == ["NodeSeek-搜索"] and not clicked


def test_extract_content_not_blocked_by_sensitive_word_and_terminal_hotkey_guarded(monkeypatch):
    from types import SimpleNamespace
    from visor.gui_agent import RiskLevel, classify_risk, windows_driver as wd

    # Read-only extract_content mentioning "不要发送" must be SAFE
    level, _ = classify_risk(AgentAction(action="extract_content", instruction="提取最新消息（不要发送任何内容）", confidence=0.9))
    assert level == RiskLevel.SAFE

    # Browser shortcut ctrl+3 must not be sent while PowerShell is foreground
    sent = []
    monkeypatch.setattr(wd, "Desktop", lambda: SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: "powershell.exe",
        user=SimpleNamespace(GetForegroundWindow=lambda: 1),
    ))
    monkeypatch.setattr(wd, "_send_combo", lambda *a: sent.append(a))
    drv = wd.WindowsDesktopDriver()
    ok, msg = drv.execute(AgentAction(action="hotkey", keys="ctrl+3", confidence=0.9))
    assert not ok and "不是 Chrome" in msg and not sent


def test_windows_driver_emits_mouse_key_traces_and_verifies_foreground(monkeypatch):
    from types import SimpleNamespace
    from visor.gui_agent import windows_driver as wd

    fg_state = {"hwnd": 10}
    clicked = []
    sent_keys = []
    monkeypatch.setattr(wd, "Desktop", lambda: SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: "chrome.exe" if fg_state["hwnd"] == 10 else "notepad++.exe",
        window_title=lambda h: "Chrome" if h == 10 else "*新文件1 - Notepad++",
        cursor=lambda: (100, 100),
        region=lambda h: (200, 100, 1000, 700) if h == 88 else None,
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: fg_state.__setitem__("hwnd", h),
            GetForegroundWindow=lambda: fg_state["hwnd"],
        ),
    ))
    monkeypatch.setattr(wd, "_find_window", lambda _d, pred: [(88, "notepad++.exe", "*新文件1 - Notepad++")] if pred(88, "notepad++.exe", "*新文件1 - Notepad++") else [])
    monkeypatch.setattr(wd, "_click_point", lambda _d, x, y: (clicked.append((x, y)), (100, 100))[1])
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: sent_keys.append(keys))
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _txt: True)

    traces = []
    drv = wd.WindowsDesktopDriver(on_input=traces.append)
    ok_launch, note_launch = drv.execute(AgentAction(action="launch", app_name="notepad++", confidence=0.95))
    assert ok_launch and "focused existing notepad++.exe" in note_launch
    assert clicked == [(700, 415)]
    assert any("鼠标移动" in ev for ev in traces) and any("左键点击" in ev for ev in traces)

    traces.clear()
    ok_type, _ = drv.execute(AgentAction(action="type_text", text="1. CloudCone", into="编辑区", enter=False, confidence=0.95))
    assert ok_type and ("CTRL", "V") in sent_keys
    assert any("按键 CTRL+V" in ev for ev in traces)

    # If Windows blocks SetForegroundWindow and GetForegroundWindow stays 10, launch must report failure cleanly
    fg_state["hwnd"] = 10
    monkeypatch.setattr(wd, "Desktop", lambda: SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: "chrome.exe",
        window_title=lambda _h: "Chrome",
        cursor=lambda: (100, 100),
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: 10,
        ),
    ))
    drv2 = wd.WindowsDesktopDriver()
    ok_fail, note_fail = drv2.execute(AgentAction(action="launch", app_name="notepad++", confidence=0.95))
    assert not ok_fail and "未能切到前台" in note_fail


def test_qq_spatial_zoning_and_search_result_cleaners():
    from visor.gui_agent.windows_driver import clean_baidu_doc, clean_nodeseek_doc, format_qq_ocr

    qq_rows = [
        ("繁花云|下一站（95）", (380, 40, 620, 70)),
        ("群公告：上周旧维护通知", (1650, 200, 1880, 230)),
        ("测试群B", (120, 220, 220, 250)),
        ("张三", (420, 250, 470, 275)),
        ("之前的消息内容", (420, 290, 580, 315)),
        ("管理员", (420, 740, 490, 765)),
        ("今天晚点发布新优惠节点", (420, 775, 760, 805)),
    ]
    out_qq = format_qq_ocr(qq_rows, (0, 0, 1920, 1080))
    assert "【顶部当前群标题】" in out_qq and "繁花云|下一站（95）" in out_qq
    latest_block = out_qq.split("【>>> 最底部最新消息", 1)[1].split("【右侧栏", 1)[0]
    assert "今天晚点发布新优惠节点" in latest_block
    assert "上周旧维护通知" not in latest_block

    baidu_out = clean_baidu_doc({
        "url": "https://www.baidu.com/s?wd=gemini",
        "title": "gemini_百度搜索",
        "document_text": "百度一下\n正在搜索\nGemini 取消 Jio 重新订阅 Pro 步骤\n首先在 Google Play 取消\n热搜榜\n1 某明星八卦\n大家还在搜\n无关词",
        "links": [
            {"name": "百度热搜", "url": "https://top.baidu.com/board"},
            {"name": "Gemini 正价 Pro 续费指南", "url": "https://www.baidu.com/link?url=abc"},
        ],
    })
    assert "Gemini 取消 Jio 重新订阅 Pro 步骤" in baidu_out
    assert "某明星八卦" not in baidu_out and "top.baidu.com" not in baidu_out
    assert "Gemini 正价 Pro 续费指南" in baidu_out

    ns_out = clean_nodeseek_doc({
        "url": "https://www.nodeseek.com/search?q=CloudCone",
        "title": "NodeSeek-搜索",
        "document_text": "NodeSeekbeta\n日常\n技术\nCloudCone 黑五特价整理",
        "links": [
            {"name": "NodeSeekbeta", "url": "https://www.nodeseek.com/"},
            {"name": "CloudCone 黑五机器实测", "url": "https://www.nodeseek.com/post-12345-1"},
        ],
    })
    assert "1. CloudCone 黑五机器实测" in ns_out and "NodeSeekbeta" not in ns_out


def test_executor_logs_timings_input_events_and_learning_lifecycle(tmp_path):
    from visor.gui_agent import BoundedMemory, EpisodicMemory, VerificationResult

    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    ep = EpisodicMemory(tmp_path / "ep.json")
    mem = BoundedMemory(tmp_path / "MEMORY.md")

    class InstrumentedDriver(SimDesktop):
        def __init__(self):
            super().__init__()
            self._ev = []
            self.last_timings = {"tabs_s": 0.01, "uia_s": 0.02, "ocr_s": 0.03}

        def reset_timings(self):
            self.last_timings = {"tabs_s": 0.01, "uia_s": 0.02, "ocr_s": 0.03}

        def drain_events(self):
            ev = list(self._ev)
            self._ev.clear()
            return ev

        def execute(self, action, *, secret_value=None):
            self._ev.append(f"🖱️ 鼠标移动 (10,10) -> (50,50) [{action.target or action.app_name}]")
            return super().execute(action, secret_value=secret_value)

    seen_events = []
    steps = iter([
        {"action": "launch", "app_name": "chrome", "confidence": 0.95},
        {"action": "done", "result": "completed", "confidence": 1.0},
    ])
    ex = GuiAgentExecutor(
        driver=InstrumentedDriver(),
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: next(steps),
        episodic=ep,
        memory=mem,
        on_event=seen_events.append,
    )
    out = ex.run("在 Chrome 测试学习日志", task_id="learn1")
    assert out.status == "done" and out.draft_skill == "auto_learn1"
    assert any("沉淀技能草稿" in e for e in out.learning_events)
    assert any("更新情景记忆" in e for e in out.learning_events)
    assert ep.find_match("在 Chrome 测试学习日志") is not None
    assert mem.recall("测试学习日志")
    assert any("[经验学习]" in e for e in seen_events)

    log_rows = TaskReplayer(tmp_path / "logs" / "task_learn1").load_steps()
    assert log_rows[0]["timings"]["obs_s"] >= 0.0 and "input_events" in log_rows[0]
    assert "learning" in log_rows[1]

    # Next similar run recalls draft skill + episodic + MEMORY.md and logs Step 1 recall
    seen_events2 = []
    captured_ctx = []
    steps2 = iter([{"action": "done", "result": "completed2", "confidence": 1.0}])

    def decider2(ctx):
        captured_ctx.append(ctx["text"])
        return next(steps2)

    ex2 = GuiAgentExecutor(
        driver=InstrumentedDriver(),
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=decider2,
        episodic=ep,
        memory=mem,
        on_event=seen_events2.append,
    )
    out2 = ex2.run("在 Chrome 测试学习日志", task_id="learn2")
    assert out2.status == "done"
    assert any("召回历史经验草稿" in e for e in seen_events2)
    assert any("召回长期记忆" in e for e in seen_events2)
    assert "auto_learn1" in captured_ctx[0] and "命中相关经验" in captured_ctx[0]
    assert ActionVerifier().verify(
        AgentAction(action="launch", app_name="chrome", confidence=0.95),
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.ones((10, 10, 3), dtype=np.uint8) * 100,
        ok_exec=False,
        exec_note="未能切到前台",
    ) == VerificationResult(passed=False, reason="未能切到前台", similarity=0.0)


def test_grab_desktop_bgr_works_and_records_diagnostics(monkeypatch):
    from visor.gui_agent import windows_driver as wd

    class _FakeSct:
        monitors = [{"left": 0, "top": 0, "width": 8, "height": 6}, {"left": 0, "top": 0, "width": 8, "height": 6}]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def grab(self, mon):
            return np.full((mon["height"], mon["width"], 4), 42, dtype=np.uint8)

    monkeypatch.setattr(wd.mss, "MSS", _FakeSct)
    frame = wd.grab_desktop_bgr()
    assert frame is not None and frame.shape == (6, 8, 3) and wd.last_grab_error() == ""

    class _FailSct(_FakeSct):
        def grab(self, mon):
            raise wd.mss.exception.ScreenShotError("BitBlt test error")

    monkeypatch.setattr(wd.mss, "MSS", _FailSct)
    monkeypatch.setattr(wd, "_grab_gdi_srccopy", lambda _mon: None)
    monkeypatch.setattr(wd, "print_window_bgr", lambda _hwnd: None)
    assert wd.grab_desktop_bgr() is None
    assert "BitBlt test error" in wd.last_grab_error() and "session=" in wd.last_grab_error()


def test_on_step_callback_survives_done_meta_action(tmp_path):
    """回归：scripts/run_real_20_with_video.py 每个任务都挂 on_step，
    done 分支里构造 VerificationResult 时曾因少一个 import 全批 NameError。"""
    from visor.gui_agent import VerificationResult

    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    steps = iter([
        {"action": "launch", "app_name": "chrome", "confidence": 0.95},
        {"action": "done", "result": "已完成", "confidence": 1.0},
    ])
    calls = []
    ex = GuiAgentExecutor(
        driver=SimDesktop(),
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: next(steps),
        on_step=lambda idx, act, ver, note, elapsed: calls.append((idx, act.action, ver, note)),
    )
    out = ex.run("打开浏览器后结束", task_id="onstep1")
    assert out.status == "done" and out.steps == 2
    assert [c[0] for c in calls] == [1, 2]
    assert calls[-1][1] == "done"
    assert isinstance(calls[-1][2], VerificationResult) and calls[-1][2].passed


def test_on_step_callback_survives_done_meta_action(tmp_path):
    """回归：scripts/run_real_20_with_video.py 每个任务都挂 on_step，
    done 分支里构造 VerificationResult 时曾因少一个 import 全批 NameError。"""
    from visor.gui_agent import VerificationResult

    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    steps = iter([
        {"action": "launch", "app_name": "chrome", "confidence": 0.95},
        {"action": "done", "result": "已完成", "confidence": 1.0},
    ])
    calls = []
    ex = GuiAgentExecutor(
        driver=SimDesktop(),
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: next(steps),
        on_step=lambda idx, act, ver, note, elapsed: calls.append((idx, act.action, ver, note)),
    )
    out = ex.run("打开浏览器后结束", task_id="onstep1")
    assert out.status == "done" and out.steps == 2
    assert [c[0] for c in calls] == [1, 2]
    assert calls[-1][1] == "done"
    assert isinstance(calls[-1][2], VerificationResult) and calls[-1][2].passed


def test_repeated_failures_ask_big_model_to_switch_instead_of_aborting(tmp_path):
    """本地模型连续失败时不放弃任务：把证据交给大模型换路，最终照样能完成。"""
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    driver._fail_targets.add("坏按钮")
    seen_last_result: list[str] = []

    def deep(ctx):
        seen_last_result.append(ctx["fields"]["last_action_result"])
        if any("好按钮" in s for s in ctx["fields"]["completed_steps"]):
            return {"action": "done", "result": "换路成功", "confidence": 1.0}
        return {"action": "click_element", "target": "好按钮", "confidence": 0.95}

    ex = GuiAgentExecutor(
        driver=driver,
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: {"action": "click_element", "target": "坏按钮", "confidence": 0.9},
        deepseek_decide=deep,
    )
    out = ex.run("点坏按钮", task_id="switch1")
    assert out.status == "done", out
    assert out.escalations >= 2
    # 大模型拿到的必须是"第几步、做了什么、为什么失败"，不是一句笼统的失败
    assert seen_last_result and "第 " in seen_last_result[0] and "坏按钮" in seen_last_result[0]
    assert any("换路" in e or "大模型" in e for e in out.learning_events)


def test_executor_has_no_hard_step_cap_by_default(tmp_path):
    out = GuiAgentExecutor(
        driver=SimDesktop(),
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: {"action": "done", "result": "ok", "confidence": 1.0},
    )
    assert out.max_steps is None


def test_repeated_failures_ask_big_model_to_switch_instead_of_aborting(tmp_path):
    """本地模型连续失败时不放弃任务：把证据交给大模型换路，最终照样能完成。"""
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = SimDesktop()
    driver._fail_targets.add("坏按钮")
    seen_last_result: list[str] = []

    def deep(ctx):
        seen_last_result.append(ctx["fields"]["last_action_result"])
        if any("好按钮" in s for s in ctx["fields"]["completed_steps"]):
            return {"action": "done", "result": "换路成功", "confidence": 1.0}
        return {"action": "click_element", "target": "好按钮", "confidence": 0.95}

    ex = GuiAgentExecutor(
        driver=driver,
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: {"action": "click_element", "target": "坏按钮", "confidence": 0.9},
        deepseek_decide=deep,
    )
    out = ex.run("点坏按钮", task_id="switch1")
    assert out.status == "done", out
    assert out.escalations >= 2
    # 大模型拿到的必须是"第几步、做了什么、为什么失败"，不是一句笼统的失败
    assert seen_last_result and "第 " in seen_last_result[0] and "坏按钮" in seen_last_result[0]
    assert any("换路" in e or "大模型" in e for e in out.learning_events)


def test_executor_has_no_hard_step_cap_by_default(tmp_path):
    out = GuiAgentExecutor(
        driver=SimDesktop(),
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: {"action": "done", "result": "ok", "confidence": 1.0},
    )
    assert out.max_steps is None
