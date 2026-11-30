"""Tests for autonomous Self-Evolution Engine (trace distillation, reflection, auto-promotion, memory consolidation, API)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from autogame.config import AppConfig
from autogame.executor import DryRunExecutor
from autogame.gui_agent import (
    AgentAction,
    BoundedMemory,
    EpisodicMemory,
    GuiAgentExecutor,
    SelfEvolver,
    SkillLibrary,
    build_action_candidates,
    distill_trajectory,
)
from autogame.server.app import create_app
from autogame.server.hub import Hub
from autogame.vision.pipeline import VisionPipeline


@dataclass
class _MiniDriver:
    window: str = "QQ"
    _tick: int = 0
    _fail_first: bool = False

    def active_window(self) -> str:
        return self.window

    def screenshot(self) -> np.ndarray:
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        frame[:, :, 1] = (self._tick * 53) % 255
        return frame

    def observe_elements(self) -> list[str]:
        return [f"前台窗口: qq.exe ({self.window})"]

    def state(self) -> dict[str, Any]:
        return {"tick": self._tick}

    def execute(self, action: AgentAction, *, secret_value: str | None = None) -> tuple[bool, str]:
        if self._fail_first:
            self._fail_first = False
            return False, "mock first failure"
        self._tick += 1
        return True, f"ok:{action.action}"

    def release_all(self) -> None:
        pass

    def cursor_pos(self) -> tuple[int, int]:
        return (50, 50)


def test_distill_trajectory_prunes_all_waste_patterns():
    records = [
        {"step": 1, "verification": "passed", "latency_ms": 500, "action": {"action": "launch", "app_name": "chrome", "confidence": 0.95}},
        {"step": 2, "verification": "failed", "latency_ms": 4000, "action": {"action": "click_element", "target": "baidu 标签页", "confidence": 0.9}},
        {"step": 3, "verification": "passed", "latency_ms": 600, "action": {"action": "hotkey", "keys": "ctrl+l", "confidence": 0.9}},
        {"step": 4, "verification": "passed", "latency_ms": 2000, "action": {"action": "type_text", "text": "https://www.baidu.com", "into": "地址栏", "enter": True, "confidence": 0.95}},
        {"step": 5, "verification": "passed", "latency_ms": 1500, "action": {"action": "wait_until", "condition": "page_loaded", "confidence": 0.9}},
        {"step": 6, "verification": "passed", "latency_ms": 800, "action": {"action": "click_element", "target": "繁花云|下一站", "confidence": 0.9}},
        {"step": 7, "verification": "passed", "latency_ms": 800, "action": {"action": "click_element", "target": "繁花云|下一站", "confidence": 0.9}},
        {"step": 8, "verification": "passed", "latency_ms": 900, "action": {"action": "extract_content", "instruction": "读内容", "confidence": 0.9}},
        {"step": 9, "verification": "passed", "latency_ms": 900, "action": {"action": "extract_content", "instruction": "再读一次", "confidence": 0.9}},
        {"step": 10, "verification": "passed", "latency_ms": 500, "action": {"action": "launch", "app_name": "notepad++", "confidence": 0.95}},
        {"step": 11, "verification": "passed", "latency_ms": 500, "action": {"action": "click_element", "target": "NodeSeek 标签页", "confidence": 0.9}},
        {"step": 12, "verification": "passed", "latency_ms": 500, "action": {"action": "launch", "app_name": "notepad++", "confidence": 0.95}},
        {"step": 13, "verification": "passed", "latency_ms": 100, "action": {"action": "done", "result": "ok", "confidence": 1.0}},
    ]
    optimal, wasted, _ = distill_trajectory(records)
    # Kept: launch(chrome), type_text(baidu), click(繁花云), extract_content, launch(notepad++) = 5 optimal steps!
    assert len(optimal) == 5
    assert [a.action for a in optimal] == ["launch", "type_text", "click_element", "extract_content", "launch"]
    # Pruned: failed click, redundant ctrl+l, redundant wait_until, dup click, dup extract, bounce click + dup launch = 7 wasted!
    assert len(wasted) == 7
    reasons = " ".join(w.reason for w in wasted)
    assert "失败" in reasons and "Ctrl+L" in reasons and "重复" in reasons and "折返" in reasons


def test_self_evolver_online_distills_reflects_promotes_and_consolidates(tmp_path):
    skills = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    ep = EpisodicMemory(tmp_path / "episodic.json")
    mem = BoundedMemory(tmp_path / "MEMORY.md", budget=320, warn_at=0.75)

    # Pre-fill memory close to ceiling to verify auto-consolidation
    for i in range(6):
        mem.add(f"[Chrome] 旧条目 {i}: launch(chrome) -> click(a)")
    assert mem.stats()[1] > 180

    reflect_calls = []

    def fake_reflector(payload):
        reflect_calls.append(payload)
        return {
            "summary": "省去多余等待与重复点击，直接提取完成",
            "success_rules": ["进入目标群后直接 extract_content，无需二次点击"],
            "avoid_rules": [{"app": "QQ", "action": "重复点击群名", "why": "已在目标群内", "instead": "直接 extract_content"}],
        }

    evolver = SelfEvolver(
        skills=skills,
        episodic=ep,
        memory=mem,
        reflector=fake_reflector,
        history_dir=tmp_path,
        auto_promote_runs=2,
    )

    # Run 1: Dirty trajectory (1 failure + 1 redundant wait_until -> distilled down to 2 optimal SAFE steps!)
    drv1 = _MiniDriver(_fail_first=True)
    seq1 = iter([
        {"action": "click_element", "target": "坏元素", "confidence": 0.9},
        {"action": "click_element", "target": "繁花云|下一站", "confidence": 0.9},
        {"action": "extract_content", "instruction": "读取消息", "confidence": 0.9},
        {"action": "extract_content", "instruction": "再次读取", "confidence": 0.9},
        {"action": "done", "result": "消息已读", "confidence": 1.0},
    ])
    ex1 = GuiAgentExecutor(
        driver=drv1,
        skills=skills,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: next(seq1),
        episodic=ep,
        memory=mem,
        evolver=evolver,
        max_steps=10,
    )
    out1 = ex1.run("查看繁花云最新消息", task_id="qq_clean")
    assert out1.status == "done"
    assert out1.evolution["raw_steps"] == 4
    assert out1.evolution["optimal_steps"] == 2  # pruned failed click + dup extract!
    assert len(reflect_calls) == 1
    assert out1.evolution["lessons_added"] >= 2
    assert any("[自我进化]" in e for e in out1.learning_events)
    # Distilled draft skill has only 2 clean steps (NOT 4!)
    card1 = skills.get("auto_qq_clean")
    assert card1 is not None and len(card1.steps) == 2 and card1.status == "draft"
    # Lessons persisted from reflection
    recalled = ep.recall_lessons("查看繁花云最新消息", "QQ")
    assert any("进化捷径" in x["summary"] for x in recalled["success"])
    assert any("进化避坑" in x["summary"] for x in recalled["failure"])

    # Run 2: Second clean run with same task_id -> reaches 2 successes -> SAFE zero-param skill auto-promotes to active!
    drv2 = _MiniDriver()
    seq2 = iter([
        {"action": "click_element", "target": "繁花云|下一站", "confidence": 0.9},
        {"action": "extract_content", "instruction": "读取消息", "confidence": 0.9},
        {"action": "done", "result": "消息已读", "confidence": 1.0},
    ])
    ex2 = GuiAgentExecutor(
        driver=drv2,
        skills=skills,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: next(seq2),
        episodic=ep,
        memory=mem,
        evolver=evolver,
        max_steps=8,
    )
    out2 = ex2.run("查看繁花云最新消息", task_id="qq_clean")
    assert out2.status == "done"
    assert out2.evolution["skill_promoted"] == "auto_qq_clean"
    assert skills.get("auto_qq_clean").status == "active"
    # Clean run (0 waste) did NOT waste another cloud reflection call!
    assert len(reflect_calls) == 1

    # Safety iron law: skill with CONFIRM_REQUIRED action must NEVER auto-promote
    ep.record(goal="清理旧安装包", target_app="Explorer", skill_name="auto_del")
    ep.record(goal="清理旧安装包", target_app="Explorer", skill_name="auto_del")
    ev_danger = evolver.evolve_after_run(
        task_id="del",
        goal="清理旧安装包",
        status="done",
        step_records=[
            {"step": 1, "verification": "passed", "latency_ms": 200, "action": {"action": "click_element", "target": "删除文件", "confidence": 0.95}},
        ],
        draft_skill_name="auto_del",
    )
    assert ev_danger.skill_promoted == ""
    assert skills.get("auto_del").status == "draft"


def test_offline_batch_evolution_and_server_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    logs_dir = tmp_path / "real_videos" / "logs"
    t1 = logs_dir / "task_01_demo"
    t1.mkdir(parents=True)
    (t1 / "steps.jsonl").write_text(
        "\n".join([
            json.dumps({"step": 1, "verification": "passed", "latency_ms": 300, "action": {"action": "launch", "app_name": "chrome", "confidence": 0.95}}),
            json.dumps({"step": 2, "verification": "passed", "latency_ms": 300, "action": {"action": "hotkey", "keys": "ctrl+l", "confidence": 0.9}}),
            json.dumps({"step": 3, "verification": "passed", "latency_ms": 800, "action": {"action": "type_text", "text": "https://www.baidu.com", "into": "地址栏", "enter": True, "confidence": 0.95}}),
            json.dumps({"step": 4, "verification": "passed", "latency_ms": 100, "action": {"action": "done", "result": "ok", "confidence": 1.0}}),
        ]),
        encoding="utf-8",
    )

    cfg = AppConfig()
    cfg.server.require_token = True
    cfg.server.token = "tok123"
    hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
    app = create_app(cfg, hub, "<html></html>", profile=None)
    client = TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-Token": "tok123"})

    r_run = client.post("/api/evolution/run", json={"logs_root": str(logs_dir), "use_llm": False})
    assert r_run.status_code == 200
    body = r_run.json()
    assert body["ok"] and body["tasks_analyzed"] == 1
    assert body["total_wasted_steps"] == 1  # pruned redundant ctrl+l
    assert Path(body["report_path"]).exists()

    r_hist = client.get("/api/evolution/history")
    assert r_hist.status_code == 200
    hbody = r_hist.json()
    assert hbody["ok"] and hbody["count"] >= 1


def test_qq_already_in_target_group_skips_reclick_and_tab_not_found_fails_fast(monkeypatch):
    from autogame.gui_agent import windows_driver as wd

    # 1. QQ header ALREADY matches "繁花云|下一站（95）" -> must NOT offer clicking sidebar again; offer extract directly!
    ctx_in_qq = {
        "fields": {
            "active_window": "QQ",
            "completed_steps": ["launch(qq) -> ok", "click_element(繁花云|下一站) -> ok"],
            "opencv_observations": [
                "前台窗口: QQ.exe (QQ)",
                "QQ空间分区识别:\n【顶部当前群标题】\n繁花云|下一站（95）",
                "QQ左侧会话列表（精确读取）: QQ邮箱提醒@(161,115) | 繁花云|下一站@(170,372)",
            ],
            "last_action_result": "passed: clicked 繁花云|下一站",
        }
    }
    _, _, acts_qq = build_action_candidates("帮我看看qq群，繁华云 的最新消息", ctx_in_qq)
    assert all(a.get("action") != "click_element" or "繁花云" not in str(a.get("target", "")) for a in acts_qq.values())
    assert "extract" in acts_qq

    # 2. WindowsDesktopDriver click_element("baidu 标签页") when tab doesn't exist fails fast (no random OCR click!)
    fg = {"hwnd": 10, "exe": "chrome.exe", "title": "NodeSeek - Google Chrome"}
    clicks = []
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (500, 500),
        region=lambda _h: (0, 0, 1920, 1080),
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(wd, "find_chrome_tab", lambda _d, _c, _e: ("未找到", {}))
    monkeypatch.setattr(wd, "_click_point", lambda _d, x, y: (clicks.append((x, y)), (500, 500))[1])
    drv = wd.WindowsDesktopDriver()
    drv._ocr_rows = [("baidu", (988, 65, 1020, 77))]
    ok, note = drv.execute(AgentAction(action="click_element", target="baidu 标签页", confidence=0.9))
    assert ok is False and "地址栏" in note and clicks == []


def test_no_active_tab_reclick_stale_substeps_skipped_and_safe_promotion_guard(tmp_path):
    from autogame.gui_agent import SubStep

    # 1. When Chrome is ALREADY on NodeSeek-搜索, router must NOT offer clicking NodeSeek-搜索 tab again!
    ctx_on_ns = {
        "fields": {
            "active_window": "NodeSeek-搜索 - Google Chrome",
            "completed_steps": ["launch(chrome) -> ok", "click_element(NodeSeek-搜索 标签页) -> ok"],
            "opencv_observations": [
                "前台窗口: chrome.exe (NodeSeek-搜索 - Google Chrome)",
                "当前网页URL: https://www.nodeseek.com/search?q=CloudCone",
                "Chrome(530080)标签页: [8]NodeSeek-搜索 | [9]Google Gemini",
            ],
            "last_action_result": "passed",
        }
    }
    _, _, acts_ns = build_action_candidates(
        "找到chrome浏览器 nodeseek的tab，通过网站的搜索功能 通过 关键词 CloudCone 进行搜索，然后把结果的前10条标题放到notepad++里面",
        ctx_on_ns,
    )
    assert all("标签页" not in str(a.get("target", "")) for a in acts_ns.values())
    assert "extract" in acts_ns

    # 2. Stale decomposed substeps (already-foreground launch, duplicate baidu URL, redundant wait_until) are auto-skipped!
    @dataclass
    class _NavDriver:
        window: str = "NodeSeek-搜索 - Google Chrome"
        url: str = "https://www.nodeseek.com/search?q=CloudCone"
        executed: list[AgentAction] = field(default_factory=list)
        _t: int = 0

        def active_window(self) -> str:
            return self.window

        def screenshot(self) -> np.ndarray:
            f = np.zeros((16, 16, 3), dtype=np.uint8)
            f[:, :, 0] = (self._t * 47) % 255
            return f

        def observe_elements(self) -> list[str]:
            return [f"前台窗口: chrome.exe ({self.window})", f"当前网页URL: {self.url}"]

        def state(self) -> dict[str, Any]:
            return {"active_window": self.window, "url": self.url, "tick": self._t}

        def execute(self, action: AgentAction, *, secret_value: str | None = None) -> tuple[bool, str]:
            self.executed.append(action)
            self._t += 1
            if action.action == "type_text" and "baidu.com" in action.text:
                self.url = "https://www.baidu.com/"
                self.window = "百度一下 - Google Chrome"
            if action.action == "launch" and action.app_name == "notepad++":
                self.window = "*新文件1 - Notepad++"
            return True, f"ok:{action.action}"

        def release_all(self) -> None:
            pass

        def cursor_pos(self) -> tuple[int, int]:
            return (10, 10)

    drv = _NavDriver()
    # Decomposer includes redundant steps: duplicate launch(chrome), duplicate type_text(baidu), redundant wait_until after enter, redundant launch(notepad++) + wait_until!
    substeps = [
        SubStep("切Chrome", {"action": "launch", "app_name": "chrome", "confidence": 0.95}),  # already chrome -> SKIP!
        SubStep("开百度", {"action": "type_text", "text": "https://www.baidu.com", "into": "地址栏", "enter": True, "confidence": 0.95}),
        SubStep("重复开百度", {"action": "type_text", "text": "https://www.baidu.com", "into": "地址栏", "enter": True, "confidence": 0.95}),  # already baidu -> SKIP!
        SubStep("多余等待", {"action": "wait_until", "condition": "page_loaded", "confidence": 0.9}),  # right after enter -> SKIP!
        SubStep("切Notepad++", {"action": "launch", "app_name": "notepad++", "confidence": 0.95}),
        SubStep("本地编辑器多余等待", {"action": "wait_until", "condition": "page_loaded", "confidence": 0.9}),  # right after notepad++ -> SKIP!
        SubStep("重复切Notepad++", {"action": "launch", "app_name": "notepad++", "confidence": 0.95}),  # already notepad++ -> SKIP!
    ]
    ex = GuiAgentExecutor(
        driver=drv,
        skills=SkillLibrary(tmp_path / "sk", seed_defaults=False),
        log_root=tmp_path / "lg",
        fast_decide=lambda _ctx: {"action": "done", "result": "零冗余完成", "confidence": 1.0},
        decomposer=lambda _g, _c: list(substeps),
        max_steps=10,
    )
    out = ex.run("去百度搜一下测试，然后把结果放到notepad++里面", task_id="skip_stale")
    assert out.status == "done"
    # Only the 2 genuinely needed steps executed (type_text baidu + launch notepad++); all 5 stale substeps skipped!
    assert [a.action for a in drv.executed] == ["type_text", "launch"]
    assert any("自动跳过冗余子步骤" in e for e in out.learning_events)

    # 3. SelfEvolver must NOT auto-promote complex tasks OR state-dependent [launch, extract] shortcuts!
    skills = SkillLibrary(tmp_path / "sk2", seed_defaults=False)
    ep = EpisodicMemory(tmp_path / "ep2.json")
    ev = SelfEvolver(skills=skills, episodic=ep, history_dir=tmp_path, auto_promote_runs=2)

    for _ in range(3):
        ep.record(goal="帮我看看qq群，繁华云 的最新消息", target_app="QQ", skill_name="auto_qq_lucky")
    r_lucky = ev.evolve_after_run(
        task_id="qq_lucky",
        goal="帮我看看qq群，繁华云 的最新消息",
        status="done",
        step_records=[
            {"step": 1, "verification": "passed", "latency_ms": 200, "action": {"action": "launch", "app_name": "qq", "confidence": 0.9}},
            {"step": 2, "verification": "passed", "latency_ms": 200, "action": {"action": "extract_content", "instruction": "读", "confidence": 0.9}},
        ],
        draft_skill_name="auto_qq_lucky",
    )
    assert r_lucky.skill_promoted == "" and skills.get("auto_qq_lucky").status == "draft"

    for _ in range(3):
        ep.record(goal="打开Chrome查资料然后写入Notepad++", target_app="Notepad++", skill_name="auto_complex")
    r_comp = ev.evolve_after_run(
        task_id="complex",
        goal="打开Chrome查资料然后写入Notepad++",
        status="done",
        step_records=[
            {"step": 1, "verification": "passed", "latency_ms": 200, "action": {"action": "launch", "app_name": "chrome", "confidence": 0.9}},
            {"step": 2, "verification": "passed", "latency_ms": 200, "action": {"action": "click_element", "target": "节点", "confidence": 0.9}},
        ],
        draft_skill_name="auto_complex",
    )
    assert r_comp.skill_promoted == "" and skills.get("auto_complex").status == "draft"


def test_save_as_dialog_and_windows_settings_deep_uri_fixes(monkeypatch):
    from autogame.gui_agent import windows_driver as wd

    # 1. Router in Save As dialog offers direct full-path filename save (no duplicate Ctrl+S or random file clicks!)
    g6 = "在Notepad++里新建一个文件，写入今天的会议纪要并保存到桌面为meeting.txt"
    ctx_save = {
        "fields": {
            "active_window": "另存为",
            "completed_steps": ["launch(notepad++) -> ok", "type_text(会议纪要) -> typed 263 chars", "hotkey(ctrl+s) -> ok"],
            "opencv_observations": [
                "前台窗口: notepad++.exe (另存为)",
                "屏幕OCR文字: 文件名(N):@(100,450) | 新建文本文档.txt@(267,268)",
            ],
            "last_action_result": "passed: hotkey ctrl+s",
        }
    }
    _, _, acts_save = build_action_candidates(g6, ctx_save)
    assert "save_filename" in acts_save
    assert acts_save["save_filename"]["into"] == "文件名输入框"
    assert acts_save["save_filename"]["text"].endswith("meeting.txt")
    assert "Desktop" in acts_save["save_filename"]["text"]
    assert "hotkey_save" not in acts_save

    # 2. WindowsDesktopDriver typing into Save As filename uses Alt+N + Ctrl+A + Ctrl+V + Enter
    #    and MUST NOT fail with "没有出现修改标记"!
    fg = {"hwnd": 88, "exe": "notepad++.exe", "title": "另存为"}
    sent = []
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (200, 200),
        region=lambda _h: (100, 100, 900, 600),
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: sent.append(keys))
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _t: True)

    drv = wd.WindowsDesktopDriver()
    ok_save, note_save = drv.execute(
        AgentAction(action="type_text", text=r"C:\Users\seal\Desktop\meeting.txt", into="文件名输入框", enter=True, confidence=0.95)
    )
    assert ok_save is True, note_save
    assert ("ALT", "N") in sent and ("CTRL", "A") in sent and ("CTRL", "V") in sent and ("ENTER",) in sent

    # 3. Windows Settings: deep URI ms-settings:network-wifi when not open; NEVER re-launch when already open;
    #    clean done_with_info strips internal hint suffix!
    g20 = "帮我打开系统设置里的网络和Internet，查看当前连接的Wi-Fi名称"
    ctx_before_set = {
        "fields": {
            "active_window": "Desktop",
            "completed_steps": [],
            "opencv_observations": ["前台窗口: explorer.exe (Desktop)"],
            "last_action_result": "无",
        }
    }
    _, _, acts_set1 = build_action_candidates(g20, ctx_before_set)
    assert "launch_settings" in acts_set1 and acts_set1["launch_settings"]["app_name"] == "ms-settings:network-wifi"

    ctx_in_set_ocr = {
        "fields": {
            "active_window": "设置",
            "completed_steps": ["launch(ms-settings:network-wifi) -> ok", "extract_content() -> OCR: WLAN 2 开"],
            "opencv_observations": ["前台窗口: ApplicationFrameHost.exe (设置)", "屏幕OCR文字: WLAN 2@(200,200) | 显示可用网络@(200,280)"],
            "last_action_result": "passed: OCR: WLAN 2 开 显示可用网络（信息已获取，请据此完成下一步操作或直接 done 汇总答复）",
        }
    }
    _, _, acts_set2 = build_action_candidates(g20, ctx_in_set_ocr)
    assert "launch_settings" not in acts_set2
    # Must NOT dump raw OCR or mistake adapter "WLAN 2" for a Wi-Fi SSID; query real OS network state first!
    assert "sys_network_info" in acts_set2 and acts_set2["sys_network_info"]["query"] == "network"

    ctx_in_set_net = {
        "fields": {
            "active_window": "设置",
            "completed_steps": ["launch(ms-settings:network-wifi) -> ok", "system_info(network) -> 【网络状态】Wi-Fi：未连接"],
            "opencv_observations": ["前台窗口: ApplicationFrameHost.exe (设置)"],
            "last_action_result": "passed: 【网络状态】主机名：PC ｜ 本机 IP：10.0.0.1 ｜ Wi-Fi：当前未连接（信息已获取，请据此完成下一步操作或直接 done 汇总答复）",
        }
    }
    _, _, acts_set3 = build_action_candidates(g20, ctx_in_set_net)
    assert "done_with_info" in acts_set3
    assert "信息已获取" not in acts_set3["done_with_info"]["result"]
