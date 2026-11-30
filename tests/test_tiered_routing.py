"""Tests for 3-tier latency-first task routing:
Program Direct (0ms) -> Local Decision Model (chinese-decision-0.8b / Ollama, ms) -> Cloud Big Model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from autogame.config import AppConfig, ArbiterModelConfig, ArbiterSelectorConfig
from autogame.desktop_agent import plan_next_action
from autogame.executor import DryRunExecutor
from autogame.gui_agent import (
    AgentAction,
    GuiAgentExecutor,
    SkillCard,
    SkillLibrary,
    SubStep,
    analyze_complexity,
    build_action_candidates,
    make_local_decider,
    make_task_decomposer,
)
from autogame.server.app import create_app
from autogame.server.hub import Hub
from autogame.vision.pipeline import VisionPipeline


@dataclass
class _FakeDriver:
    window: str = "Desktop"
    obs: list[str] = field(default_factory=list)
    executed: list[AgentAction] = field(default_factory=list)
    _state: dict[str, Any] = field(default_factory=lambda: {"tick": 0})
    _fail_next: bool = False

    def active_window(self) -> str:
        return self.window

    def screenshot(self) -> np.ndarray:
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        frame[:, :, 0] = (self._state["tick"] * 37) % 255
        return frame

    def observe_elements(self) -> list[str]:
        return list(self.obs)

    def state(self) -> dict[str, Any]:
        return dict(self._state)

    def execute(self, action: AgentAction, *, secret_value: str | None = None) -> tuple[bool, str]:
        self.executed.append(action)
        if self._fail_next:
            self._fail_next = False
            return False, "mock failure"
        self._state["tick"] += 1
        if action.action == "system_info":
            return True, f"【系统时间】2026-11-27 10:00:00 (query={action.query})"
        if action.action == "office_tool":
            return True, f"【核算】{action.query} = 600"
        if action.action == "launch":
            self.window = f"{action.app_name}.exe"
            if action.app_name.lower() == "qq":
                self.obs = [
                    "前台窗口: QQ.exe (QQ)",
                    "QQ空间分区识别:\n【顶部当前群标题】\n繁花云|下一站",
                    "QQ左侧会话列表（精确读取）: 繁花云|下一站@(150,200)",
                ]
            else:
                self.obs = [
                    f"前台窗口: {action.app_name}.exe ({action.app_name})",
                    "Chrome标签页(2): [1]NodeSeek 首页 | [2]GitHub",
                ]
            return True, f"launched {action.app_name}"
        if action.action == "click_element":
            return True, f"clicked {action.target}"
        if action.action == "extract_content":
            return True, "【已提取】繁花云最新群消息：晚上 8 点开会"
        return True, f"ok:{action.action}"

    def release_all(self) -> None:
        pass

    def cursor_pos(self) -> tuple[int, int]:
        return (100, 100)


# ═══════════════════════ 1. Complexity Analyzer (<1ms) ═══════════════════════

def test_analyze_complexity_tiers(tmp_path):
    # Trivial (program direct 0ms)
    for goal, expected_action in (
        ("现在几点了", "system_info"),
        ("查一下我电脑C盘还剩多少可用空间", "system_info"),
        ("查系统状态", "system_info"),
        ("算一下 (120 + 80) * 3", "office_tool"),
        ("读取文档 report.docx", "office_tool"),
        ("分析表格 sales.csv", "office_tool"),
        ("支持哪些游戏方案", "game_hud"),
        ("看看现在开了什么游戏", "game_hud"),
    ):
        res = analyze_complexity(goal)
        assert res.tier == "trivial", f"{goal} should be trivial, got {res}"
        assert res.direct_actions and res.direct_actions[0].action == expected_action

    # Zero-parameter active skill counts as trivial
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    lib.save(
        SkillCard(
            name="quick_save_doc",
            description="快速保存文档",
            triggers=["快速保存", "存盘"],
            steps=[{"action": "hotkey", "keys": "ctrl+s", "confidence": 0.95}],
            status="active",
        )
    )
    res_skill = analyze_complexity("帮我快速保存当前文档", skills=lib)
    assert res_skill.tier == "trivial"
    assert res_skill.direct_actions[0].action == "hotkey"

    # Simple (single-stage -> local model first)
    for goal in (
        "帮我看看qq群，繁华云 的最新消息",
        "关闭当前弹窗",
        "检查当前游戏血量",
    ):
        res = analyze_complexity(goal)
        assert res.tier == "simple", f"{goal} should be simple, got {res}"

    # Complex (multi-app / chained -> 1-shot cloud decomposition)
    for goal in (
        "找到chrome浏览器 nodeseek的tab，通过网站的搜索功能 通过 关键词 CloudCone 进行搜索，然后把结果的前10条标题放到notepad++里面",
        "去淘宝搜一下机械键盘 青轴，按销量排序后把前5个商品名称和价格整理出来",
        "查一下C盘空间然后发给老板",
        "在微信里查一下合同报价，然后打开Excel填入A2并保存",
    ):
        res = analyze_complexity(goal)
        assert res.tier == "complex", f"{goal} should be complex, got {res}"


# ═══════════════════════ 2. Trivial: Program Direct -> Local Review (0 Cloud Calls) ═══════════════════════

def test_trivial_program_direct_then_local_review_zero_cloud(tmp_path, monkeypatch):
    local_calls = 0

    def fake_select_action(cfg, scenario, criteria, question=""):
        nonlocal local_calls
        local_calls += 1
        assert "done_with_info" in criteria
        return {"action": "done_with_info", "confidence": 0.92, "margin": 0.78, "reason": "信息已齐全"}

    monkeypatch.setattr("autogame.gui_agent.router.select_action", fake_select_action)

    laya_cfg = ArbiterSelectorConfig(
        provider="chinese_decision",
        base_url="http://127.0.0.1:8787",
        model="chinese-decision-0.8b",
    )
    local_decider = make_local_decider(laya_cfg)
    assert local_decider is not None

    def cloud_must_not_run(_ctx):
        raise AssertionError("简单直达任务不应调用云端大模型！")

    drv = _FakeDriver()
    ex = GuiAgentExecutor(
        driver=drv,
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=local_decider,
        deepseek_decide=cloud_must_not_run,
        auto_program_direct=True,
        max_steps=6,
    )
    out = ex.run("现在几点了")
    assert out.status == "done"
    assert "2026-11-27" in out.result
    assert out.complexity == "trivial"
    assert out.route_stats["program_direct"] == 1
    assert out.route_stats["local_model"] == 1
    assert out.route_stats["cloud_escalate"] == 0
    assert out.route_stats["cloud_decompose"] == 0
    assert local_calls == 1


def test_trivial_headless_pure_program_finishes_cleanly(tmp_path):
    drv = _FakeDriver()
    ex = GuiAgentExecutor(
        driver=drv,
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=None,
        deepseek_decide=None,
        auto_program_direct=True,
        max_steps=5,
    )
    out = ex.run("算一下 (120 + 80) * 3")
    assert out.status == "done"
    assert "600" in out.result
    assert out.complexity == "trivial"
    assert out.route_stats["program_direct"] == 1
    assert out.route_stats["cloud_escalate"] == 0


# ═══════════════════════ 3. Simple: Local Decision Model First + Escalate Only When Uncertain ═══════════════════════

def test_simple_local_model_succeeds_without_cloud(tmp_path, monkeypatch):
    picks = iter([
        {"action": "launch_qq", "confidence": 0.91, "margin": 0.70, "reason": "先切QQ"},
        {"action": "extract", "confidence": 0.88, "margin": 0.62, "reason": "读取最新消息"},
        {"action": "done_with_info", "confidence": 0.94, "margin": 0.80, "reason": "已拿到消息"},
    ])

    monkeypatch.setattr(
        "autogame.gui_agent.router.select_action",
        lambda cfg, scenario, criteria, question="": next(picks),
    )

    laya_cfg = ArbiterSelectorConfig(
        provider="chinese_decision",
        base_url="http://127.0.0.1:8787",
        model="chinese-decision-0.8b",
    )
    local_decider = make_local_decider(laya_cfg)

    def cloud_must_not_run(_ctx):
        raise AssertionError("本地模型能独立完成，不应触发云端大模型！")

    drv = _FakeDriver(window="Desktop", obs=["前台窗口: explorer.exe (Desktop)"])
    ex = GuiAgentExecutor(
        driver=drv,
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=local_decider,
        deepseek_decide=cloud_must_not_run,
        auto_program_direct=True,
        max_steps=8,
    )
    out = ex.run("帮我看看qq群，繁华云 的最新消息")
    assert out.status == "done"
    assert "晚上 8 点开会" in out.result
    assert out.complexity == "simple"
    assert out.route_stats["local_model"] == 3
    assert out.route_stats["cloud_escalate"] == 0


def test_simple_local_uncertain_or_error_escalates_cleanly_to_cloud(tmp_path, monkeypatch):
    # First call: low margin -> escalate; second call: network error -> escalate
    calls = {"n": 0}

    def flaky_select(cfg, scenario, criteria, question=""):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"action": "escalate", "confidence": 0.40, "margin": 0.10, "reason": "无法判断"}
        raise RuntimeError("local model offline")

    monkeypatch.setattr("autogame.gui_agent.router.select_action", flaky_select)

    laya_cfg = ArbiterSelectorConfig(
        provider="chinese_decision",
        base_url="http://127.0.0.1:8787",
        model="chinese-decision-0.8b",
    )
    local_decider = make_local_decider(laya_cfg)

    cloud_steps = iter([
        {"action": "launch", "app_name": "qq", "confidence": 0.92},
        {"action": "done", "result": "已由云端兜底完成", "confidence": 0.95},
    ])
    drv = _FakeDriver(window="Desktop", obs=["前台窗口: explorer.exe (Desktop)"])
    ex = GuiAgentExecutor(
        driver=drv,
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=local_decider,
        deepseek_decide=lambda _ctx: next(cloud_steps),
        auto_program_direct=True,
        max_steps=8,
    )
    out = ex.run("帮我看看qq群，繁华云 的最新消息")
    assert out.status == "done"
    assert out.result == "已由云端兜底完成"
    assert out.escalations == 2
    assert out.route_stats["local_model"] == 0
    assert out.route_stats["cloud_escalate"] == 2


# ═══════════════════════ 4. Complex: 1-Shot Cloud Decompose -> Program + Local Model ═══════════════════════

def test_complex_task_one_shot_decompose_then_program_and_local(tmp_path, monkeypatch):
    decompose_calls = 0

    def fake_chat(endpoint, system_prompt, user_prompt):
        nonlocal decompose_calls
        decompose_calls += 1
        # Include one illegal coordinate action to confirm safety validation strips it cleanly
        return """```json
        {
          "steps": [
            {"desc": "启动或切换到 Chrome 浏览器", "action": {"action": "launch", "app_name": "chrome", "confidence": 0.95}},
            {"desc": "点击 NodeSeek 标签页", "action": {"action": "click_element", "x": 100, "y": 200}},
            {"desc": "切换到 Notepad++", "action": {"action": "launch", "app_name": "notepad++", "confidence": 0.95}},
            {"desc": "写入标题到 Notepad++", "action": {"action": "type_text", "text": "1. CloudCone", "into": "编辑区", "confidence": 0.95}},
            {"desc": "提取确认结果", "action": {"action": "extract_content", "instruction": "确认已写入", "confidence": 0.92}}
          ]
        }
        ```"""

    local_choices = iter([
        {"action": "tab_0", "confidence": 0.90, "margin": 0.68, "reason": "切换到 NodeSeek 标签"},
        {"action": "done_with_info", "confidence": 0.93, "margin": 0.77, "reason": "所有子步骤已完成"},
    ])

    monkeypatch.setattr("autogame.gui_agent.router.chat", fake_chat)
    monkeypatch.setattr(
        "autogame.gui_agent.router.select_action",
        lambda cfg, scenario, criteria, question="": next(local_choices),
    )

    planner_cfg = ArbiterModelConfig(
        provider="openai",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
        api_key="test-key",
    )
    laya_cfg = ArbiterSelectorConfig(
        provider="chinese_decision",
        base_url="http://127.0.0.1:8787",
        model="chinese-decision-0.8b",
    )
    decomposer = make_task_decomposer(planner_cfg)
    local_decider = make_local_decider(laya_cfg)
    assert decomposer is not None and local_decider is not None

    def cloud_step_must_not_run(_ctx):
        raise AssertionError("拆解后每一步均由程序和本地模型完成，不应再升级云端！")

    drv = _FakeDriver(window="Desktop", obs=["前台窗口: explorer.exe (Desktop)"])
    ex = GuiAgentExecutor(
        driver=drv,
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=local_decider,
        deepseek_decide=cloud_step_must_not_run,
        decomposer=decomposer,
        auto_program_direct=True,
        max_steps=12,
    )
    goal = "找到chrome浏览器 nodeseek的tab，搜索关键词 CloudCone，然后把结果放到notepad++里面"
    out = ex.run(goal)
    assert out.status == "done"
    assert out.complexity == "complex"
    assert decompose_calls == 1
    assert out.route_stats["cloud_decompose"] == 1
    assert out.route_stats["program_direct"] == 4  # launch chrome + launch notepad++ + type_text + extract_content
    assert out.route_stats["local_model"] == 2     # tab_0 (coord action stripped!) + done_with_info
    assert out.route_stats["cloud_escalate"] == 0
    assert any(a.action == "click_element" and "NodeSeek" in a.target for a in drv.executed)


def test_build_action_candidates_blocks_premature_done_when_substeps_remain():
    ctx = {
        "fields": {
            "active_window": "chrome.exe",
            "completed_steps": ["extract_content -> ok"],
            "opencv_observations": ["前台窗口: chrome.exe (Chrome)"],
            "last_action_result": "passed: 【已提取】一些内容",
        },
        "remaining_substeps": 2,
    }
    _, criteria, _ = build_action_candidates("打开浏览器提取并写入记事本", ctx, current_substep="切到记事本")
    assert "done_with_info" not in criteria
    assert "launch_notepad" in criteria
    assert "escalate" in criteria


# ═══════════════════════ 5. desktop_agent.plan_next_action L1 Local First ═══════════════════════

def test_desktop_agent_plan_next_action_uses_l1_chinese_decision_first(monkeypatch):
    cfg = AppConfig()
    cfg.decision.arbiter.laya = ArbiterSelectorConfig(
        provider="chinese_decision",
        base_url="http://127.0.0.1:8787",
        model="chinese-decision-0.8b",
    )
    cfg.decision.arbiter.planner = ArbiterModelConfig(
        provider="openai",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
        api_key="test-key",
    )

    chat_calls = {"n": 0}

    def fake_cloud_chat(endpoint, sys_p, user_p):
        chat_calls["n"] += 1
        return '{"op": "wait", "reason": "云端兜底"}'

    monkeypatch.setattr("autogame.desktop_agent.chat", fake_cloud_chat)

    # Case A: local chinese-decision-0.8b picks find_tab directly -> 0 cloud chat calls
    monkeypatch.setattr(
        "autogame.decision.llm_client.select_action",
        lambda ep, scen, crit, question="": {
            "action": "tab_nodeseek",
            "confidence": 0.89,
            "margin": 0.65,
            "reason": "切标签页",
        },
    )
    act, src = plan_next_action(
        cfg,
        goal="找到 nodeseek 标签页并搜索 CloudCone",
        plan=["切到 nodeseek 标签页", "搜索 CloudCone"],
        exe="chrome.exe",
        title="新标签页 - Google Chrome",
        elements=[[1, "搜索", 200, 200]],
        collected=[],
        clipboard_preview="",
        history=[],
        missing=["目标网页未在前台"],
        url="https://www.google.com/",
    )
    assert act is not None and act["op"] == "find_tab" and act["keyword"] == "nodeseek"
    assert src == "l1:chinese-decision-0.8b"
    assert chat_calls["n"] == 0

    # Case B: local chooses "escalate" -> cleanly falls through to cloud planner
    monkeypatch.setattr(
        "autogame.decision.llm_client.select_action",
        lambda ep, scen, crit, question="": {
            "action": "escalate",
            "confidence": 0.70,
            "margin": 0.40,
            "reason": "交给云端",
        },
    )
    act2, src2 = plan_next_action(
        cfg,
        goal="找到 nodeseek 标签页并搜索 CloudCone",
        plan=["切到 nodeseek 标签页"],
        exe="chrome.exe",
        title="新标签页 - Google Chrome",
        elements=[[1, "搜索", 200, 200]],
        collected=[],
        clipboard_preview="",
        history=[],
        missing=["目标网页未在前台"],
        url="https://www.google.com/",
    )
    assert act2 is not None and act2["op"] == "wait"
    assert src2 == "model:deepseek-chat"
    assert chat_calls["n"] == 1

    # Case C: dead_paths filters out find_tab:nodeseek so local cannot repeat dead action
    captured_criteria: dict[str, str] = {}

    def inspect_criteria(ep, scen, crit, question=""):
        captured_criteria.clear()
        captured_criteria.update(crit)
        return {"action": "escalate", "confidence": 0.8, "margin": 0.5, "reason": "skip dead"}

    monkeypatch.setattr("autogame.decision.llm_client.select_action", inspect_criteria)
    plan_next_action(
        cfg,
        goal="找到 nodeseek 标签页并搜索 CloudCone",
        exe="chrome.exe",
        title="新标签页",
        elements=[[1, "搜索", 200, 200]],
        collected=[],
        clipboard_preview="",
        history=[],
        dead=["find_tab:nodeseek"],
        url="https://www.google.com/",
    )
    assert "tab_nodeseek" not in captured_criteria


# ═══════════════════════ 6. Server /api/router/analyze Endpoint ═══════════════════════

def test_server_router_analyze_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    cfg = AppConfig()
    cfg.server.require_token = True
    cfg.server.token = "tok123"
    cfg.decision.arbiter.laya = ArbiterSelectorConfig(
        provider="chinese_decision",
        base_url="http://10.0.0.103:8787",
        model="chinese-decision-0.8b",
    )
    cfg.decision.arbiter.planner = ArbiterModelConfig(
        provider="openai",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
    )
    hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
    app = create_app(cfg, hub, "<html></html>", profile=None)
    client = TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-Token": "tok123"})

    r_triv = client.post("/api/router/analyze", json={"goal": "现在几点了"})
    assert r_triv.status_code == 200
    d_triv = r_triv.json()
    assert d_triv["ok"] and d_triv["tier"] == "trivial"
    assert d_triv["local_model"]["model"] == "chinese-decision-0.8b"
    assert d_triv["cloud_model"]["model"] == "deepseek-chat"

    r_simp = client.post("/api/router/analyze", json={"goal": "帮我看看qq群，繁华云 的最新消息"})
    assert r_simp.status_code == 200 and r_simp.json()["tier"] == "simple"

    r_comp = client.post(
        "/api/router/analyze",
        json={"goal": "去淘宝搜一下机械键盘 青轴，按销量排序后把前5个商品名称和价格整理出来"},
    )
    assert r_comp.status_code == 200 and r_comp.json()["tier"] == "complex"

    r_empty = client.post("/api/router/analyze", json={"goal": ""})
    assert r_empty.status_code == 400


# ═══════════════════════ 7. Real-Run Regression Fixes (Keyword, 2x Repeat/Cycle, Live Learning, Clean Mouse) ═══════════════════════

def test_keyword_extraction_never_picks_ui_nouns():
    from autogame.gui_agent.router import _extract_quoted_or_keyword

    g1 = "找到chrome浏览器 nodeseek的tab，通过网站的搜索功能 通过 关键词 CloudCone 进行搜索，然后把结果的前10条标题放到notepad++里面"
    assert _extract_quoted_or_keyword(g1) == "CloudCone"
    assert _extract_quoted_or_keyword("定位搜索框或搜索图标") == ""
    assert _extract_quoted_or_keyword("在搜索框中输入关键词") == ""
    assert _extract_quoted_or_keyword("去淘宝搜一下机械键盘 青轴，按销量排序后把前5个商品名称和价格整理出来") == "机械键盘 青轴"

    # Substep prose must NOT override the real keyword from the user's original goal,
    # modal focused input must be preferred over header trigger, and notepad++ must NOT be suggested before extracting results!
    ctx = {
        "fields": {
            "active_window": "NodeSeek-搜索 - Google Chrome",
            "completed_steps": ["launch(chrome) -> ok"],
            "opencv_observations": [
                "前台窗口: chrome.exe (NodeSeek-搜索 - Google Chrome)",
                "网页输入框: Enter your search te[现有内容:空]@(1228,149) | 搜索 全部 帖子...[已聚焦][现有内容:空]@(728,436)",
            ],
            "last_action_result": "passed: clicked 搜索框",
        },
        "avoid_sigs": [],
    }
    _, criteria, actions = build_action_candidates(g1, ctx, current_substep="在搜索框中输入关键词并回车")
    assert "type_input" in actions
    assert actions["type_input"]["text"] == "CloudCone"
    assert "搜索 全部 帖子" in actions["type_input"]["into"]
    assert "launch_npp" not in criteria


def test_repeat_and_cycle_limit_2_escalates_immediately_to_cloud(tmp_path):
    # Part A: Single identical action repeated 2 times -> escalate immediately to cloud
    drv = _FakeDriver(window="Chrome")
    cloud_calls = []

    def cloud_recover(ctx):
        cloud_calls.append(ctx["fields"]["last_action_result"])
        return {"action": "done", "result": "大模型接管打破单步重复", "confidence": 1.0}

    ex = GuiAgentExecutor(
        driver=drv,
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: {"action": "click_element", "target": "刷新按钮", "confidence": 0.9},
        deepseek_decide=cloud_recover,
        max_steps=10,
    )
    out = ex.run("刷新后读取内容", task_id="rep2")
    assert out.status == "done" and out.result == "大模型接管打破单步重复"
    assert out.steps == 3  # step1 + step2 (hits limit 2 -> cloud queues done) + step3 (done)
    assert cloud_calls and "重复" in cloud_calls[0]

    # Part B: Multi-step cycle repeated 2 rounds (notepad++ <-> chrome <-> click) -> broken after 2nd round
    drv2 = _FakeDriver(window="Desktop")
    cycle_seq = [
        {"action": "launch", "app_name": "notepad++", "confidence": 0.9},
        {"action": "launch", "app_name": "chrome", "confidence": 0.9},
        {"action": "click_element", "target": "搜索框", "confidence": 0.9},
    ]
    idx = {"i": 0}

    def looping_local(_ctx):
        act = cycle_seq[idx["i"] % len(cycle_seq)]
        idx["i"] += 1
        return act

    cloud_cyc_calls = []

    def cloud_break_cycle(ctx):
        cloud_cyc_calls.append(ctx["fields"]["last_action_result"])
        return {"action": "done", "result": "大模型打破多步死循环", "confidence": 1.0}

    ex2 = GuiAgentExecutor(
        driver=drv2,
        skills=SkillLibrary(tmp_path / "skills2", seed_defaults=False),
        log_root=tmp_path / "logs2",
        fast_decide=looping_local,
        deepseek_decide=cloud_break_cycle,
        max_steps=15,
    )
    out2 = ex2.run("搜索并写入", task_id="cyc2")
    assert out2.status == "done" and out2.result == "大模型打破多步死循环"
    assert out2.steps == 7  # 3 * 2 cycle steps + 1 cloud done step (NEVER 34 steps!)
    assert cloud_cyc_calls and "多步循环" in cloud_cyc_calls[0]


def test_realtime_success_and_failure_learning_persists_and_guides_next_task(tmp_path):
    from autogame.gui_agent import BoundedMemory, EpisodicMemory

    ep = EpisodicMemory(tmp_path / "episodic.json")
    mem = BoundedMemory(tmp_path / "MEMORY.md")

    # Run 1: Step 1 fails, Step 2 recovers -> BOTH recorded immediately in real time!
    drv1 = _FakeDriver(window="NodeSeek - Google Chrome")
    drv1._fail_next = True
    seq1 = iter([
        {"action": "click_element", "target": "顶部假搜索框", "confidence": 0.9},
        {"action": "done", "result": "完成1", "confidence": 1.0},
    ])
    deep1 = iter([
        {"action": "click_element", "target": "弹窗搜索框", "confidence": 0.95},
    ])
    ex1 = GuiAgentExecutor(
        driver=drv1,
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: next(seq1),
        deepseek_decide=lambda _ctx: next(deep1),
        episodic=ep,
        memory=mem,
        max_steps=8,
    )
    out1 = ex1.run("在 NodeSeek 搜索 CloudCone", task_id="rt1")
    assert out1.status == "done"
    assert any("实时记录失败教训" in e for e in out1.learning_events)
    assert any("实时记录成功经验" in e for e in out1.learning_events)
    assert ep.lessons_path.exists()

    # Run 2: Next similar task recalls BOTH historical success and failure lessons on Step 1!
    seen_prompt = []
    drv2 = _FakeDriver(window="NodeSeek - Google Chrome")

    def inspect_prompt(ctx):
        seen_prompt.append(ctx["text"])
        return {"action": "done", "result": "参考历史经验一次完成", "confidence": 1.0}

    ex2 = GuiAgentExecutor(
        driver=drv2,
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=inspect_prompt,
        episodic=ep,
        memory=mem,
        max_steps=5,
    )
    out2 = ex2.run("在 NodeSeek 搜索 CloudCone 最新帖", task_id="rt2")
    assert out2.status == "done"
    assert any("召回历史实时经验" in e for e in out2.learning_events)
    assert seen_prompt
    assert "✅ 成功经验" in seen_prompt[0]
    assert "⚠️ 失败教训" in seen_prompt[0]
    assert "顶部假搜索框" in seen_prompt[0]
    assert "弹窗搜索框" in seen_prompt[0]


def test_driver_no_fake_mouse_moves_on_programmatic_focus_and_tab_switch(monkeypatch):
    from autogame.gui_agent import windows_driver as wd

    fg = {"hwnd": 10, "exe": "chrome.exe", "title": "Google Gemini - Google Chrome"}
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
    mouse_actions = []
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(wd, "_find_window", lambda _d, _pred: [(10, "chrome.exe", "Google Gemini - Google Chrome")])
    monkeypatch.setattr(wd, "_click_point", lambda _d, x, y: (mouse_actions.append(("click", x, y)), (500, 500))[1])
    monkeypatch.setattr(wd, "smooth_move", lambda _d, x, y, **kw: (mouse_actions.append(("move", x, y)), (500, 500))[1])
    monkeypatch.setattr(
        wd,
        "find_chrome_tab",
        lambda _d, cand, _ev: ("已切到已有标签页第 8 个标签「之前看谁说Gemini」", {"name": "之前看谁说Gemini", "url": "https://www.nodeseek.com/post-1"}),
    )

    drv = wd.WindowsDesktopDriver()

    # 1. Programmatic Chrome focus must NOT perform fake hover/click
    ok, _ = drv.execute(AgentAction(action="launch", app_name="chrome", confidence=0.95))
    assert ok and mouse_actions == []

    # 2. UIA URL-based tab switch ("nodeseek" not in any tab title, e.g. post title "之前看谁说Gemini")
    #    must NOT do a fake trailing mouse click even when tab coordinates ARE cached!
    drv._chrome_tab_coords = {"之前看谁说Gemini": (643, 28), "GitHub": (720, 28)}
    ok2, note2 = drv.execute(AgentAction(action="click_element", target="nodeseek 标签页", confidence=0.9))
    assert ok2 and "已切到已有标签页" in note2
    assert mouse_actions == []

    # 3. Direct title match on foreground Chrome DOES genuinely click the tab once (no redundant UIA switch)
    drv._chrome_tab_coords = {"NodeSeek-搜索": (720, 28)}
    ok3, note3 = drv.execute(AgentAction(action="click_element", target="NodeSeek-搜索 标签页", confidence=0.9))
    assert ok3 and "鼠标点击切换" in note3
    assert mouse_actions == [("click", 720, 28)]


def test_driver_modal_search_input_and_submit_url_verification(monkeypatch):
    from autogame.gui_agent import windows_driver as wd

    fg = {"hwnd": 10, "exe": "chrome.exe", "title": "NodeSeek-搜索 - Google Chrome"}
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
    clicks = []
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(wd, "_click_point", lambda _d, x, y: (clicks.append((x, y)), (500, 500))[1])
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: None)
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _t: True)

    drv = wd.WindowsDesktopDriver()
    drv.search_wait_s = 0.25
    # Simulate NodeSeek with header trigger (1228,149) AND open focused modal input (728,436)
    doc_state = {
        "url": "https://www.nodeseek.com/search?q=%E6%A1%86%E4%B8%AD%E8%BE%93%E5%85%A5",
        "focused_input": {"name": "搜索 全部 帖子...", "id": "42"},
        "inputs": [
            {"name": "Enter your search term", "value": "", "cx": 1228, "cy": 149},
            {"name": "搜索 全部 帖子...", "value": "", "cx": 728, "cy": 436},
        ],
    }
    monkeypatch.setattr(drv, "_read_chrome_doc", lambda hwnd, fresh=False: dict(doc_state))

    # 1. _uia_find prefers the focused modal input (728,436), NOT the top-bar trigger (1228,149)
    hit = drv._uia_find("搜索框 Enter your search term")
    assert hit is not None and (hit.cx, hit.cy) == (728, 436)

    # 2. type_text skips re-clicking top-bar trigger when modal input is already focused,
    #    AND fails honestly when URL stays stuck on old query instead of fake-passing!
    ok_stuck, note_stuck = drv.execute(
        AgentAction(action="type_text", text="CloudCone", into="搜索框 Enter your search term", enter=True, confidence=0.9)
    )
    assert clicks == []  # did NOT click (1228, 149) to dismiss the modal!
    assert ok_stuck is False and "URL 仍未变化" in note_stuck

    # 3. When search submission navigates to q=CloudCone, type_text passes cleanly!
    calls = {"n": 0}

    def navigating_doc(hwnd, fresh=False):
        calls["n"] += 1
        d = dict(doc_state)
        if fresh:
            d["url"] = "https://www.nodeseek.com/search?q=CloudCone"
        return d

    monkeypatch.setattr(drv, "_read_chrome_doc", navigating_doc)
    ok_nav, _ = drv.execute(
        AgentAction(action="type_text", text="CloudCone", into="搜索框 Enter your search term", enter=True, confidence=0.9)
    )
    assert ok_nav is True


# ═══════════════════════ 8. Real-Run 5 Regressions (Tab #8, Fuzzy Match, Loading Wait, Notepad++ Click/Synth, Baidu Site Gate) ═══════════════════════

def test_tab_8_found_on_first_try_and_baidu_never_searches_on_nodeseek():
    from autogame.gui_agent import fuzzy_text_score

    # 1. Fuzzy intersection matching (human language vs UI text)
    assert fuzzy_text_score("繁华云", "繁花云|下一站") >= 0.65
    assert fuzzy_text_score("nodeseek", "NodeSeek-搜索") >= 0.90
    assert fuzzy_text_score("百度", "gemini怎么取消jio - 百度搜索") >= 0.90

    # 2. Tab #8 ("NodeSeek-搜索") must NOT be truncated by [:6] — matched immediately on first try!
    tabs_12 = (
        "Chrome(530080)标签页: "
        "[1]127.0.0.1:13080 | [2]DeepSeek | [3]Tab3 | [4]RakSmart | [5]DeepSeek | "
        "[6]DeepSeek | [7]autogame | [8]NodeSeek-搜索 | [9]Google Gemini | [10]Google Gemini"
    )
    ctx_t1 = {
        "fields": {
            "active_window": "节点科学家 - Google Chrome",
            "completed_steps": ["launch(chrome) -> ok"],
            "opencv_observations": [
                "前台窗口: chrome.exe (节点科学家 - Google Chrome)",
                "当前网页URL: http://192.168.0.112:5666/app/Harness/dsh/",
                tabs_12,
            ],
            "last_action_result": "passed",
        }
    }
    _, crit1, acts1 = build_action_candidates(
        "找到chrome浏览器 nodeseek的tab，通过网站的搜索功能 通过 关键词 CloudCone 进行搜索，然后把结果的前10条标题放到notepad++里面",
        ctx_t1,
    )
    assert "tab_7" in acts1 and "NodeSeek-搜索" in acts1["tab_7"]["target"]
    assert "type_input" not in acts1  # must NOT type into wrong site!

    # 3. Task 3 ("去百度搜gemini...") while Chrome is sitting on NodeSeek:
    #    MUST NOT type into NodeSeek search box, MUST NOT match Google Gemini tab, MUST NOT declare done!
    ctx_t3 = {
        "fields": {
            "active_window": "NodeSeek-搜索 - Google Chrome",
            "completed_steps": ["launch(chrome) -> ok"],
            "opencv_observations": [
                "前台窗口: chrome.exe (NodeSeek-搜索 - Google Chrome)",
                "当前网页URL: https://www.nodeseek.com/search?q=CloudCone",
                "网页输入框: Enter your search te[现有内容:空]@(1228,149)",
                tabs_12,
            ],
            "last_action_result": "passed: 【帖子列表】NodeHatch",
        }
    }
    _, crit3, acts3 = build_action_candidates(
        "去百度帮我搜一下gemini怎么取消jio重新订阅正价pro，并返回全部内容",
        ctx_t3,
    )
    assert "type_input" not in acts3
    assert "done_with_info" not in acts3
    assert "extract" not in acts3
    assert all("Gemini" not in str(a.get("target", "")) for a in acts3.values())
    # Direct 1-step URL open (type_text into="地址栏" already sends Ctrl+L automatically!)
    assert "type_target_url" in acts3
    assert acts3["type_target_url"]["text"] == "https://www.baidu.com"
    assert "find_site_tab" not in acts3


def test_qq_wrong_chat_blocks_premature_done_and_fuzzy_matches_group():
    # QQ is on "QQ邮箱提醒", NOT "繁华云" -> must NOT offer done_with_info; offers Ctrl+F or typing group name!
    ctx_wrong = {
        "fields": {
            "active_window": "QQ",
            "completed_steps": ["launch(qq) -> ok", "hotkey(ctrl+f) -> ok", "extract_content() -> 【顶部当前群标题】QQ邮箱提醒"],
            "opencv_observations": [
                "前台窗口: QQ.exe (QQ)",
                "QQ空间分区识别:\n【顶部当前群标题】\nQQ邮箱提醒",
                "QQ左侧会话列表（精确读取）: QQ邮箱提醒@(161,115) | 阿里云计算@(194,137)",
            ],
            "last_action_result": "passed: 【顶部当前群标题】QQ邮箱提醒\nStackSocial",
        }
    }
    _, _, acts_wrong = build_action_candidates("帮我看看qq群，繁华云 的最新消息", ctx_wrong)
    assert "done_with_info" not in acts_wrong
    assert "qq_ctrl_f" in acts_wrong

    # When sidebar shows homophone "繁花云|下一站", fuzzy intersection matches it directly!
    ctx_fuzzy = {
        "fields": {
            "active_window": "QQ",
            "completed_steps": ["launch(qq) -> ok"],
            "opencv_observations": [
                "前台窗口: QQ.exe (QQ)",
                "QQ左侧会话列表（精确读取）: QQ邮箱提醒@(161,115) | 繁花云|下一站@(180,220)",
            ],
            "last_action_result": "passed",
        }
    }
    _, _, acts_fuzzy = build_action_candidates("帮我看看qq群，繁华云 的最新消息", ctx_fuzzy)
    assert "qq_1" in acts_fuzzy and acts_fuzzy["qq_1"]["target"] == "繁花云|下一站"


def test_notepad_editor_click_and_synthesis_escalation_and_loading_wait(monkeypatch):
    from autogame.gui_agent import windows_driver as wd

    # 1. In Notepad++ needing 10-title synthesis, 0.8B escalates straight to cloud (no random OCR clicks!)
    ctx_npp = {
        "fields": {
            "active_window": "*新文件1 - Notepad++",
            "completed_steps": ["extract_content -> 1. CloudCone..."],
            "opencv_observations": [
                "前台窗口: notepad++.exe (*新文件1 - Notepad++)",
                "屏幕OCR文字: Normaltextfile@(62,502)",
            ],
            "last_action_result": "passed: focused notepad++.exe",
        }
    }
    _, crit_npp, acts_npp = build_action_candidates(
        "找到chrome浏览器 nodeseek的tab，搜索CloudCone，然后把结果的前10条标题放到notepad++里面",
        ctx_npp,
    )
    assert acts_npp == {} and list(crit_npp.keys()) == ["escalate"]

    # 2. WindowsDesktopDriver click_element("Notepad++ 编辑区") succeeds directly via editor client rect
    fg = {"hwnd": 88, "exe": "notepad++.exe", "title": "*新文件1 - Notepad++"}
    clicks = []
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (100, 100),
        region=lambda _h: (200, 100, 1000, 700),
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(wd, "_click_point", lambda _d, x, y: (clicks.append((x, y)), (100, 100))[1])
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: None)
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _t: True)

    drv = wd.WindowsDesktopDriver()
    ok_ed, note_ed = drv.execute(AgentAction(action="click_element", target="Notepad++ 编辑区", confidence=0.9))
    assert ok_ed is True and "editor_area" in note_ed and clicks == [(700, 415)]

    # 3. Foreground OCR filtering: background PowerShell OCR outside Notepad++ rect is excluded from observe_elements()
    monkeypatch.setattr(wd, "_find_window", lambda _d, _pred: [])
    monkeypatch.setattr(drv, "_scan_ocr", lambda **_k: [
        ("Normaltextfile", (240, 500, 360, 520)),          # inside Notepad++ (200..1200)
        ("器nodeseekä5tab PowerShell", (1500, 400, 1800, 430)),  # outside (background PowerShell)
    ])
    obs_text = "\n".join(drv.observe_elements())
    assert "Normaltextfile" in obs_text
    assert "器nodeseekä5tab" not in obs_text

    # 4. Loading-aware search wait: URL changes on 3rd poll (slow website loading) -> still PASSES!
    fg.update(hwnd=10, exe="chrome.exe", title="NodeSeek-搜索 - Google Chrome")
    poll_n = {"n": 0}

    def delayed_nav_doc(hwnd, fresh=False):
        poll_n["n"] += 1
        url = (
            "https://www.nodeseek.com/search?q=CloudCone"
            if poll_n["n"] >= 4
            else "https://www.nodeseek.com/search?q=old"
        )
        return {
            "url": url,
            "focused_input": {"name": "搜索 全部 帖子...", "id": "42"},
            "inputs": [{"name": "搜索 全部 帖子...", "value": "", "cx": 728, "cy": 436}],
        }

    drv.search_wait_s = 2.5
    monkeypatch.setattr(drv, "_read_chrome_doc", delayed_nav_doc)
    ok_slow, _ = drv.execute(
        AgentAction(action="type_text", text="CloudCone", into="搜索 全部 帖子...", enter=True, confidence=0.9)
    )
    assert ok_slow is True and poll_n["n"] >= 4


# ═══════════════════════ 9. Smooth-Path Fixes (No Bounce-Back, No Re-Search, No Accessibility Junk, Full QQ Sidebar) ═══════════════════════

def test_smooth_path_no_notepad_bounce_no_research_no_baidu_junk_no_dup_extract(monkeypatch):
    from autogame.gui_agent import windows_driver as wd

    g1 = "找到chrome浏览器 nodeseek的tab，通过网站的搜索功能 通过 关键词 CloudCone 进行搜索，然后把结果的前10条标题放到notepad++里面"

    # 1. After type_text(CloudCone) in Chrome -> extract -> launch(notepad++),
    #    Chrome's type_text MUST NOT trick editor_written=True; Notepad++ must NOT jump back to Chrome tabs!
    ctx_after_npp = {
        "fields": {
            "active_window": "新文件11 - Notepad++",
            "completed_steps": [
                "launch(chrome) -> ok",
                "click_element(NodeSeek 标签页) -> ok",
                "type_text(CloudCone) -> typed 9 chars",
                "extract_content() -> 1. 出cloudcone小鸡",
                "launch(notepad++) -> focused existing notepad++.exe",
            ],
            "opencv_observations": [
                "前台窗口: notepad++.exe (新文件11 - Notepad++)",
                "Chrome(530080)标签页: [8]NodeSeek-搜索",
            ],
            "last_action_result": "passed: focused existing notepad++.exe",
        }
    }
    _, crit_npp, acts_npp = build_action_candidates(g1, ctx_after_npp)
    assert acts_npp == {} and list(crit_npp.keys()) == ["escalate"]

    # 2. On NodeSeek when URL ALREADY has q=CloudCone, MUST NOT offer type_input again!
    ctx_already_searched = {
        "fields": {
            "active_window": "NodeSeek-搜索 - Google Chrome",
            "completed_steps": ["launch(chrome) -> ok", "type_text(CloudCone) -> typed 9 chars"],
            "opencv_observations": [
                "前台窗口: chrome.exe (NodeSeek-搜索 - Google Chrome)",
                "当前网页URL: https://www.nodeseek.com/search?q=CloudCone",
                "网页输入框: Enter your search te[现有内容:空]@(1228,149)",
            ],
            "last_action_result": "passed: typed 9 chars",
        }
    }
    _, _, acts_ns = build_action_candidates(g1, ctx_already_searched)
    assert "type_input" not in acts_ns
    assert "extract" in acts_ns

    # 3. On Baidu search results page: skip accessibility link ("盲人用户进入读屏幕") and skip duplicate extract!
    g3 = "去百度帮我搜一下gemini怎么取消jio重新订阅正价pro，并返回全部内容"
    ctx_baidu_res = {
        "fields": {
            "active_window": "gemini怎么取消jio_百度搜索 - Google Chrome",
            "completed_steps": [
                "launch(chrome) -> ok",
                "type_text(https://www.baidu.com) -> ok",
                "type_text(gemini怎么取消jio重新订阅正价pro) -> ok",
            ],
            "opencv_observations": [
                "前台窗口: chrome.exe (gemini怎么取消jio_百度搜索 - Google Chrome)",
                "当前网页URL: https://www.baidu.com/s?wd=gemini%E6%80%8E%E4%B9%88%E5%8F%96%E6%B6%88jio",
                "网页可见链接: 欢迎进入 百度一下，你就知道，盲人用户进入读屏幕@(847,167)",
            ],
            "last_action_result": "passed: typed 22 chars",
        }
    }
    _, _, acts_b1 = build_action_candidates(g3, ctx_baidu_res)
    assert all("盲人用户" not in str(a.get("target", "")) for a in acts_b1.values())
    assert "extract" in acts_b1

    # Immediately after extract_content on Baidu, MUST NOT offer duplicate extract!
    ctx_baidu_done = {
        "fields": {
            **ctx_baidu_res["fields"],
            "completed_steps": ctx_baidu_res["fields"]["completed_steps"] + ["extract_content() -> 【搜索结果摘要】"],
            "last_action_result": "passed: URL: https://www.baidu.com/s?wd=gemini\n【搜索结果摘要】步骤如下",
        }
    }
    _, _, acts_b2 = build_action_candidates(g3, ctx_baidu_done)
    assert "extract" not in acts_b2
    assert "done_with_info" in acts_b2

    # 4. QQ sidebar keeps 15+ real chats (filters out icon rail noise & timestamps so item #13 is NOT truncated!)
    fg = {"hwnd": 30, "exe": "qq.exe", "title": "QQ"}
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (100, 100),
        region=lambda _h: (0, 0, 1200, 800),
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(wd, "_find_window", lambda _d, _pred: [])
    drv = wd.WindowsDesktopDriver()
    monkeypatch.setattr(drv, "_scan_ocr", lambda **_k: [("QQ邮箱提醒", (400, 30, 500, 50))])
    noisy_left = [
        ("0", (20, 60, 40, 80)),
        ("0", (20, 100, 40, 120)),
        ("11:02", (260, 110, 300, 130)),
        ("Q搜索", (90, 60, 160, 80)),
    ] + [(f"群聊{i}", (120, 100 + i * 25, 240, 120 + i * 25)) for i in range(1, 14)] + [
        ("繁花云|下一站", (120, 460, 240, 480)),
    ]
    monkeypatch.setattr(drv, "_qq_left_list", lambda _h: noisy_left)
    qq_obs = "\n".join(drv.observe_elements())
    assert "繁花云|下一站" in qq_obs
    assert "11:02@" not in qq_obs
