"""End-to-end verification tests for SOTA pillars copied from Agent-S3, Microsoft UFO, and CoAct-1:
1. Universal Windows UIA Control Inspector & Set-of-Marks `#id` grounding (Microsoft UFO)
2. Cross-app TaskBlackboard state persistence across window switches (Microsoft UFO + Agent-S3)
3. Multi-turn self-debugging CodeAgentSession + 3-tier safety halt + Code-as-Skill distillation (Agent-S3 + CoAct-1)
4. Live 3-case TrajectoryReflector (Agent-S3)
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from autogame.gui_agent import (
    AgentAction,
    BoundedMemory,
    CodeActRunner,
    CodeAgentSession,
    CodeSkillLibrary,
    EpisodicMemory,
    GuiAgentExecutor,
    SelfEvolver,
    SkillLibrary,
    TaskBlackboard,
    UIAControl,
    WindowControlInspector,
    annotate_som_frame,
    fast_reflect,
    format_controls_observation,
)
from autogame.gui_agent import windows_driver as wd


def test_ufo_uia_inspector_som_id_and_semantic_resolution(monkeypatch):
    """Microsoft UFO pattern: `#id` Set-of-Marks & semantic resolution across non-Chrome Windows apps."""
    inspector = WindowControlInspector()
    sample_controls = [
        UIAControl(id=1, control_type="Button", name="管理", cx=400, cy=500, bbox=(360, 485, 440, 515)),
        UIAControl(id=2, control_type="Edit", name="文件名(N):", cx=550, cy=450, bbox=(400, 435, 700, 465), value="new 1.txt"),
        UIAControl(id=3, control_type="Button", name="信任", cx=610, cy=540, bbox=(570, 525, 650, 555)),
        UIAControl(id=4, control_type="Button", name="保存(S)", cx=810, cy=560, bbox=(770, 545, 850, 575)),
    ]

    # 1. Exact `#id` Set-of-Marks lookup
    hit_id = inspector.resolve_target("#3", sample_controls)
    assert hit_id is not None and (hit_id.cx, hit_id.cy) == (610, 540) and hit_id.tier == "uia"

    hit_bracket = inspector.resolve_target("[#4 Button] 保存", sample_controls)
    assert hit_bracket is not None and (hit_bracket.cx, hit_bracket.cy) == (810, 560)

    # 2. Descriptive suffix lookup ("信任此工作区中文件的作者 - 信任" -> control #3 "信任")
    hit_sem = inspector.resolve_target("信任此工作区中文件的作者 - 信任", sample_controls)
    assert hit_sem is not None and (hit_sem.cx, hit_sem.cy) == (610, 540)

    # 3. Observation formatting + Set-of-Marks visual annotation
    obs_line = format_controls_observation(sample_controls)
    assert "[#3 Button] 信任" in obs_line and "[值:new 1.txt]" in obs_line
    frame = np.zeros((640, 960, 3), dtype=np.uint8)
    annotated = annotate_som_frame(frame, sample_controls)
    assert annotated is not None and annotated.shape == frame.shape and int(annotated.sum()) > 0

    # 4. Wired into WindowsDesktopDriver._uia_find on VS Code (non-Chrome!)
    fg = {"hwnd": 42, "exe": "Code.exe", "title": "batch_list.md - Visual Studio Code"}
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (100, 100),
        region=lambda _h: (0, 0, 1920, 1080),
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    drv = wd.WindowsDesktopDriver()
    drv._control_inspector._cache = (42, 9999999999.0, sample_controls)
    found = drv._uia_find("#3")
    assert found is not None and (found.cx, found.cy) == (610, 540)


def test_ufo_blackboard_preserves_cross_app_notes_and_fast_reflect():
    bb = TaskBlackboard(goal="提取 NodeSeek 前10条标题放到 Notepad++")
    bb.add_note("extract_content:NodeSeek", "1. CloudCone $12/yr\n2. CloudCone Los Angeles")
    bb.add_checkpoint("S01 launch(chrome)")
    bb.add_artifact(r"C:\Users\seal\Desktop\meeting.txt")
    bb.add_code_report({
        "completion_reason": "DONE",
        "steps_executed": 2,
        "budget": 6,
        "summary": "已写入并核验",
        "stdout_tail": "OK: 10 lines",
        "artifacts": [r"C:\Users\seal\Desktop\meeting.txt"],
    })
    prompt_str = bb.format_for_prompt()
    assert "CloudCone $12/yr" in prompt_str
    assert "S01 launch(chrome)" in prompt_str
    assert "meeting.txt" in prompt_str
    assert "CodeAgent 报告 [DONE" in prompt_str

    # 0ms fast_reflect detects COMPLETED when CodeAgent finished a non-GUI task
    r_done = fast_reflect(
        goal="运行一次 pytest 并返回结果",
        active_window="PowerShell",
        completed_steps=["call_code_agent(pytest) -> OK"],
        last_result="passed",
        no_progress=0,
        blackboard=bb,
    )
    assert r_done.verdict == "COMPLETED"

    # 0ms fast_reflect detects OFF_TRACK on >= 2 no-progress steps
    r_off = fast_reflect(
        goal="打开知乎",
        active_window="Visual Studio Code",
        completed_steps=[],
        last_result="failed",
        no_progress=2,
        blackboard=None,
    )
    assert r_off.verdict == "OFF_TRACK"


def test_agent_s3_code_agent_multi_turn_self_debug_and_code_skill_distillation(tmp_path):
    """Agent-S3 + CoAct-1 multi-turn CodeAgentSession:
    Turn 1 writes buggy code (KeyError) -> Turn 2 sees traceback & fixes it + prints ARTIFACT ->
    Turn 3 returns DONE -> Blackboard captures report + SelfEvolver distills CodeSkill!
    """
    (tmp_path / "scores.csv").write_text("item,val\na,12\nb,18\nc,30\n", encoding="utf-8")
    turns = {"n": 0}

    def _code_llm(_sys: str, user_prompt: str) -> str:
        turns["n"] += 1
        if turns["n"] == 1:
            return (
                "<thoughts>先尝试读取 scores.csv</thoughts>\n"
                "<answer>\n```python\n"
                "import csv\n"
                "rows = list(csv.DictReader(open('scores.csv', encoding='utf-8')))\n"
                "print(sum(int(r['wrong_col']) for r in rows))\n"
                "```\n</answer>"
            )
        if turns["n"] == 2:
            assert "KeyError" in user_prompt
            return (
                "<thoughts>列名是 val，修正并写出汇总文件与 ARTIFACT</thoughts>\n"
                "<answer>\n```python\n"
                "import csv\nfrom pathlib import Path\n"
                "rows = list(csv.DictReader(open('scores.csv', encoding='utf-8')))\n"
                "total = sum(int(r['val']) for r in rows)\n"
                "out = Path('sum_out.txt')\n"
                "out.write_text(f'SUM={total}', encoding='utf-8')\n"
                "print('ARTIFACT:', out.resolve())\n"
                "print('VERIFIED_SUM=', total)\n"
                "```\n</answer>"
            )
        assert "VERIFIED_SUM= 60" in user_prompt
        return "<thoughts>已核验输出 60 且文件生成完毕</thoughts>\n<answer>DONE</answer>"

    class _MiniDriver:
        def __init__(self, wd_path: Path) -> None:
            self.codeact = CodeActRunner(workdir=wd_path, default_timeout_s=10.0)

        def active_window(self) -> str:
            return "Desktop"

        def screenshot(self) -> np.ndarray:
            return np.zeros((24, 24, 3), dtype=np.uint8)

        def observe_elements(self) -> list[str]:
            return ["前台窗口: explorer.exe (Desktop)"]

        def state(self) -> dict[str, Any]:
            return {"active_window": "Desktop", "url": "", "popups": [], "loading": False}

        def execute(self, action: AgentAction, *, secret_value: str | None = None) -> tuple[bool, str]:
            return True, "ok"

        def release_all(self) -> None:
            pass

        def cursor_pos(self) -> tuple[int, int]:
            return (0, 0)

    skills = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    code_skills = CodeSkillLibrary(tmp_path / "code_skills")
    ep = EpisodicMemory(tmp_path / "episodic.json")
    mem = BoundedMemory(tmp_path / "MEMORY.md")
    evolver = SelfEvolver(skills=skills, code_skills=code_skills, episodic=ep, memory=mem, history_dir=tmp_path)

    cloud_step = {"n": 0}
    seen_blackboard: list[str] = []

    def _cloud(ctx: dict[str, Any]) -> dict[str, Any]:
        cloud_step["n"] += 1
        if cloud_step["n"] == 1:
            return {
                "action": "call_code_agent",
                "target": "code_csv_sum_demo",
                "instruction": "读取 scores.csv 的 val 列求和并写入 sum_out.txt",
                "confidence": 0.95,
            }
        seen_blackboard.append(ctx["fields"].get("blackboard_summary", ""))
        return {"action": "done", "result": "已完成求和：60，结果已写入 sum_out.txt", "confidence": 1.0}

    ex = GuiAgentExecutor(
        driver=_MiniDriver(tmp_path),
        skills=skills,
        code_skills=code_skills,
        code_agent_llm=_code_llm,
        evolver=evolver,
        episodic=ep,
        memory=mem,
        log_root=tmp_path / "logs",
        fast_decide=lambda _c: {"action": "extract_content", "confidence": 0.2},
        deepseek_decide=_cloud,
    )
    out = ex.run("读取 scores.csv 的 val 列求和并写入 sum_out.txt", task_id="csv_sum_s3")
    assert out.status == "done" and "60" in out.result
    assert (tmp_path / "sum_out.txt").read_text(encoding="utf-8") == "SUM=60"
    assert seen_blackboard and "VERIFIED_SUM= 60" in seen_blackboard[0] and "sum_out.txt" in seen_blackboard[0]
    assert out.evolution.get("code_skill_distilled") == "code_csv_sum_demo"
    distilled = code_skills.get("code_csv_sum_demo")
    assert distilled is not None and "VERIFIED_SUM" in distilled[1]


def test_code_agent_session_enforces_3_tier_safety_guardrails(tmp_path):
    """CodeAgentSession MUST halt immediately on CONFIRM_REQUIRED or BLOCKED code without executing it."""
    target = tmp_path / "important.exe"
    target.write_bytes(b"abc")

    sess_confirm = CodeAgentSession(
        llm_call=lambda _s, _u: "<thoughts>删除旧文件</thoughts><answer>\n```python\nimport os\nos.remove('important.exe')\n```\n</answer>",
        runner=CodeActRunner(workdir=tmp_path),
        budget=3,
    )
    rep_c = sess_confirm.run("删除旧安装包")
    assert rep_c.completion_reason == "CONFIRM_REQUIRED"
    assert target.exists()

    sess_block = CodeAgentSession(
        llm_call=lambda _s, _u: "<thoughts>读取凭据</thoughts><answer>\n```python\nprint(open('vault.enc').read())\n```\n</answer>",
        runner=CodeActRunner(workdir=tmp_path),
        budget=3,
    )
    rep_b = sess_block.run("读取凭据")
    assert rep_b.completion_reason == "BLOCKED"


# ═══════════════════════ 6. Performance & Closed-Loop Optimization Regressions ═══════════════════════

def test_codeact_runner_prepends_venv_scripts_to_path_and_sets_autogame_python(tmp_path):
    """CodeActRunner MUST prepend sys.executable's directory to PATH and expose AUTOGAME_PYTHON
    so PowerShell `python -m pytest` hits the project's .venv instead of global Python."""
    import json
    import sys
    from pathlib import Path

    runner = CodeActRunner(workdir=tmp_path)
    py_path = Path(sys.executable).resolve()
    py_dir = str(py_path.parent)

    res_py = runner.run(
        "import os, json\n"
        "from autogame.office_tools import set_xlsx_cells\n"
        "print(json.dumps({'path0': os.environ.get('PATH', '').split(os.pathsep)[0], 'ag_py': os.environ.get('AUTOGAME_PYTHON', ''), 'has_xlsx_fn': callable(set_xlsx_cells)}))",
        language="python",
    )
    assert res_py.ok, res_py.stderr
    info = json.loads(res_py.stdout)
    assert info["path0"].casefold() == py_dir.casefold()
    assert info["ag_py"].casefold() == str(py_path).casefold()
    assert info["has_xlsx_fn"] is True

    res_ps = runner.run(
        "Write-Output ($env:PATH.Split(';')[0] + '|' + $env:AUTOGAME_PYTHON)",
        language="powershell",
    )
    assert res_ps.ok, res_ps.stderr
    assert py_dir.casefold() in res_ps.stdout.casefold()
    assert str(py_path).casefold() in res_ps.stdout.casefold()


def test_local_decider_zero_ms_deterministic_gates(monkeypatch):
    """Console recovery, Save-As filename, and scroll-until-target hit execute at 0ms with 0 HTTP calls."""
    from autogame.config import ArbiterSelectorConfig
    from autogame.gui_agent.router import make_local_decider

    def must_not_call_http(*_a, **_kw):
        raise AssertionError("确定性门控应 0ms 直达，不应发起本地模型 HTTP 请求！")

    monkeypatch.setattr("autogame.gui_agent.router.select_action", must_not_call_http)
    decider = make_local_decider(
        ArbiterSelectorConfig(provider="chinese_decision", base_url="http://127.0.0.1:8787", model="chinese-decision-0.8b")
    )
    assert decider is not None

    # 1. Trapped in PowerShell console during Chrome task -> 0ms launch(chrome)
    out_con = decider({
        "fields": {
            "goal": "在当前打开的网页里按Ctrl+F查找API Key，把所在段落提取出来",
            "active_window": "Windows PowerShell",
            "completed_steps": [],
            "opencv_observations": ["前台窗口: powershell.exe (Windows PowerShell)"],
            "last_action_result": "无",
        }
    })
    assert out_con["action"] == "launch" and out_con["app_name"] == "chrome"
    assert out_con["_decision_source"] == "gate:launch_chrome"

    # 2. Inside Save-As dialog -> 0ms save_filename
    out_save = decider({
        "fields": {
            "goal": "在Notepad++里新建一个文件，写入今天的会议纪要并保存到桌面为meeting.txt",
            "active_window": "另存为",
            "completed_steps": ["launch(notepad++) -> ok"],
            "opencv_observations": ["前台窗口: notepad++.exe (另存为)", "屏幕OCR文字: 文件名@(100,500) | 保存类型@(100,540)"],
            "last_action_result": "passed",
        }
    })
    assert out_save["action"] == "type_text" and out_save["text"].endswith("meeting.txt")
    assert out_save["_decision_source"] == "gate:save_filename"

    # 3. Scroll-until-target exact match -> 0ms done_found_target
    out_hit = decider({
        "fields": {
            "goal": "打开知乎，一直往下翻，直到问题标题包含 DeepSeek 就停下",
            "active_window": "首页 - 知乎 - Google Chrome",
            "completed_steps": ["launch(chrome) -> ok", "scroll(down) -> ok"],
            "opencv_observations": [
                "前台窗口: chrome.exe (首页 - 知乎 - Google Chrome)",
                "当前网页URL: https://www.zhihu.com/",
                "网页可见问题: 大家都用 DeepSeek Harness 了嘛，感受如何？",
            ],
            "last_action_result": "passed: scroll down",
        }
    })
    assert out_hit["action"] == "done" and "DeepSeek" in out_hit["result"]
    assert out_hit["_decision_source"] == "gate:done_found_target"


def test_observe_elements_skips_chrome_tab_scan_when_non_chrome_foreground(monkeypatch):
    """Non-Chrome foreground apps (VS Code/QQ/Notepad++) must NOT pay the ~2.3s chrome_inventory cost."""
    from types import SimpleNamespace

    from autogame.gui_agent import windows_driver as wd

    fg = {"hwnd": 20, "exe": "Code.exe", "title": "auto-game - Visual Studio Code"}
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (100, 100),
        region=lambda _h: (0, 0, 1920, 1080),
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )
    tab_calls: list[int] = []
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(
        wd,
        "_find_window",
        lambda _d, _pred: [(10, "chrome.exe", "NodeSeek - Google Chrome"), (20, "Code.exe", "auto-game - Visual Studio Code")],
    )
    monkeypatch.setattr(wd, "chrome_inventory", lambda hwnd: (tab_calls.append(hwnd), {"tabs": [{"index": 0, "name": "NodeSeek", "cx": 120, "cy": 24}]})[1])

    drv = wd.WindowsDesktopDriver()
    monkeypatch.setattr(drv, "_scan_ocr", lambda **_k: [])
    monkeypatch.setattr(drv, "_read_chrome_doc", lambda _h, fresh=False: {})

    # Foreground is VS Code -> 0 Chrome tab scans!
    obs_code = "\n".join(drv.observe_elements())
    assert tab_calls == []
    assert "Code.exe" in obs_code and "chrome.exe:NodeSeek" in obs_code

    # Switch foreground to Chrome -> tab scan runs cleanly!
    fg.update(hwnd=10, exe="chrome.exe", title="NodeSeek - Google Chrome")
    obs_ch = "\n".join(drv.observe_elements())
    assert tab_calls == [10]
    assert "Chrome(10)标签页" in obs_ch


def test_distill_trajectory_collapses_exploratory_code_act_and_keeps_distinct():
    """Consecutive exploratory code_act iterations collapse to final verified script; unrelated ones stay."""
    from autogame.gui_agent.evolver import distill_trajectory

    records = [
        {"step": 1, "action": {"action": "launch", "app_name": "code", "confidence": 0.95}, "verification": "passed", "latency_ms": 500},
        {"step": 2, "action": {"action": "code_act", "language": "powershell", "code": "cd C:\\Code\\auto-game; python -m pytest -q", "confidence": 0.95}, "verification": "passed", "latency_ms": 3000},
        {"step": 3, "action": {"action": "code_act", "language": "powershell", "code": "cd C:\\Code\\auto-game; python -m pytest -q -o addopts=''", "confidence": 0.95}, "verification": "passed", "latency_ms": 3200},
        {"step": 4, "action": {"action": "code_act", "language": "powershell", "code": "cd C:\\Code\\auto-game; python -m pytest -q -p no:cacheprovider -o addopts=''", "confidence": 0.95}, "verification": "passed", "latency_ms": 3500},
    ]
    opt, wasted, _ = distill_trajectory(records)
    assert len(opt) == 2
    assert opt[0].action == "launch" and opt[1].action == "code_act"
    assert "no:cacheprovider" in opt[1].code
    assert sum(1 for w in wasted if "改进版 code_act" in w.reason) == 2

    # Unrelated scripts (CSV writing vs HTTP probing) must BOTH be preserved
    distinct = [
        {"step": 1, "action": {"action": "code_act", "language": "python", "code": "import csv\nwith open('a.csv','w') as f: csv.writer(f).writerow([1,2])", "confidence": 0.95}, "verification": "passed", "latency_ms": 400},
        {"step": 2, "action": {"action": "code_act", "language": "python", "code": "import urllib.request\nprint(urllib.request.urlopen('https://example.com').status)", "confidence": 0.95}, "verification": "passed", "latency_ms": 500},
    ]
    opt2, wasted2, _ = distill_trajectory(distinct)
    assert len(opt2) == 2 and wasted2 == []


def test_ensure_builtin_skills_refresh_builtin_updates_hybrid_without_touching_custom(tmp_path):
    """ensure_builtin_skills(refresh_builtin=True) refreshes updated built-ins (preserving uses)
    while leaving custom/distilled skills untouched."""
    from autogame.gui_agent import SkillCard

    lib = SkillLibrary(tmp_path / "skills", seed_defaults=True)
    old_vs = lib.get("vscode_run_command")
    assert old_vs is not None
    # Simulate an outdated on-disk built-in skill card with uses=3
    stale = old_vs.model_copy(update={"steps": [{"action": "hotkey", "keys": "ctrl+`"}], "uses": 3})
    lib.save(stale)
    custom = SkillCard(
        name="auto_custom_demo",
        description="用户自定义蒸馏技能",
        triggers=["custom"],
        steps=[{"action": "hotkey", "keys": "ctrl+s"}],
        source="自动沉淀任务 #99",
        status="draft",
    )
    lib.save(custom)

    refreshed = lib.ensure_builtin_skills(refresh_builtin=True)
    assert "vscode_run_command" in refreshed
    now_vs = lib.get("vscode_run_command")
    assert now_vs is not None
    assert now_vs.uses == 3
    assert any(s.get("action") == "call_code_agent" for s in now_vs.steps)
    # Custom card completely untouched
    now_custom = lib.get("auto_custom_demo")
    assert now_custom is not None and now_custom.description == "用户自定义蒸馏技能"


# ═══════════════════════ 7. Task 17 & 18 Real-Run Bug-Fix Regressions ═══════════════════════

def test_make_code_agent_caller_disables_json_mode(monkeypatch):
    """DeepSeek/OpenAI rejects response_format=json_object when prompt has no 'json';
    make_code_agent_caller MUST pass json_mode=False."""
    from autogame.config import ArbiterModelConfig
    from autogame.gui_agent.code_agent import make_code_agent_caller

    seen: dict[str, Any] = {}

    def fake_chat(ep, sys_p, usr_p, **kw):
        seen.update(kw)
        return "<thoughts>ok</thoughts><answer>DONE</answer>"

    monkeypatch.setattr("autogame.gui_agent.code_agent.chat", fake_chat)
    ep = ArbiterModelConfig(provider="openai", base_url="https://api.deepseek.com", model="deepseek-chat", api_key="k")
    caller = make_code_agent_caller(ep)
    assert caller is not None
    assert "DONE" in caller("sys", "usr")
    assert seen.get("json_mode") is False


def test_focus_existing_app_prefers_exact_exe_code_over_zcode(monkeypatch):
    """launch('code') MUST pick Code.exe (Visual Studio Code), NEVER ZCode.exe whose title contains 'code'."""
    from types import SimpleNamespace

    from autogame.gui_agent import windows_driver as wd

    focused: list[int] = []
    fg = {"hwnd": 1}
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: "powershell.exe",
        window_title=lambda h: {100: "ZCode", 200: "batch_list.md - Visual Studio Code"}.get(h, ""),
        cursor=lambda: (100, 100),
        region=lambda _h: (0, 0, 1920, 1080),
        user=SimpleNamespace(
            IsIconic=lambda _h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: (focused.append(h), fg.update(hwnd=h)),
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(
        wd,
        "_find_window",
        lambda _d, pred: [
            w for w in [
                (100, "ZCode.exe", "ZCode"),
                (200, "Code.exe", "batch_list.md - Visual Studio Code"),
            ]
            if pred(*w)
        ],
    )
    drv = wd.WindowsDesktopDriver()
    ok, note = drv.execute(AgentAction(action="launch", app_name="code", confidence=0.95))
    assert ok is True
    assert focused == [200]
    assert "Code.exe" in note and "ZCode" not in note

    # Even if Code.exe is NOT open yet, ZCode.exe must NOT match launch('code')!
    monkeypatch.setattr(
        wd,
        "_find_window",
        lambda _d, pred: [w for w in [(100, "ZCode.exe", "ZCode")] if pred(*w)],
    )
    assert drv._focus_existing_app("code") is None


def test_auto_distilled_skill_never_hijacks_unrelated_task(tmp_path):
    """Task 18 ('如果主用镜像站打不开，就切到备用站点继续搜索uv安装教程') must NEVER match
    Task 17's auto-promoted skill even if legacy triggers contain generic verbs like '切到'."""
    from autogame.gui_agent import SkillCard
    from autogame.gui_agent.skills import extract_skill_triggers

    trigs = extract_skill_triggers("打开本地的VS Code，切到auto-game窗口并运行一次pytest")
    assert "切到" not in trigs and "打开本地" not in trigs
    assert "pytest" in trigs and "auto-game" in trigs

    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    lib.save(
        SkillCard(
            name="auto_task_17_vscode_run_pytest",
            description="打开本地的VS Code，切到auto-game窗口并运行一次pytest",
            triggers=["打开本地", "VS", "Code", "切到", "auto", "game"],
            steps=[{"action": "launch", "app_name": "code", "confidence": 0.95}],
            source="自我进化蒸馏 #task_17",
            status="active",
        )
    )
    # Unrelated task sharing only generic verb "切到" -> MUST NOT MATCH!
    assert lib.match("如果主用镜像站打不开，就切到备用站点继续搜索uv安装教程") == []
    # Genuine same/paraphrased task -> MUST MATCH!
    hits = lib.match("打开本地的VS Code，切到auto-game窗口并运行一次pytest")
    assert hits and hits[0][0].name == "auto_task_17_vscode_run_pytest"


def test_powershell_silent_empty_stdout_fails_and_blocks_done_with_info(tmp_path):
    """PowerShell exiting 0 with missing path / empty stdout must NOT fake-pass or trigger done_with_info."""
    from autogame.gui_agent.router import build_action_candidates

    runner = CodeActRunner(workdir=tmp_path)
    res = runner.run(
        "$job = Start-Job -ScriptBlock { & '.\\nonexistent_venv\\python.exe' -m pytest }; "
        "$null = Wait-Job $job -Timeout 5; Receive-Job $job; Remove-Job $job -Force",
        language="powershell",
    )
    assert res.ok is False
    assert res.error_summary

    _, criteria, acts = build_action_candidates(
        "打开本地的VS Code，切到auto-game窗口并运行一次pytest",
        {
            "fields": {
                "active_window": "Code.exe",
                "completed_steps": ["code_act(pytest) -> ok"],
                "opencv_observations": ["前台窗口: Code.exe (Visual Studio Code)"],
                "last_action_result": "passed: 【CodeAct(powershell) 执行成功 | 5414ms】\n(脚本正常退出，无标准输出)",
            }
        },
    )
    assert "done_with_info" not in acts and "done_with_info" not in criteria


# ═══════════════════════ 8. Overnight Deep Audit Regressions (Tasks 5/17/18/19 & Memory Hygiene) ═══════════════════════

def test_python_string_literal_pip_install_is_safe_but_subprocess_requires_confirm():
    """Task 18 regression: checking HTML for 'pip install uv' must NOT falsely trigger CONFIRM_REQUIRED,
    whereas actually invoking subprocess.run(['pip', 'install', ...]) MUST still require confirmation."""
    from autogame.gui_agent.actions import RiskLevel
    from autogame.gui_agent.codeact import audit_code_risk

    safe_probe = (
        "import urllib.request\n"
        "html = 'uv tutorial: pip install uv or winget install astral-sh.uv'\n"
        "print('HAS_UV:', 'pip install uv' in html)\n"
    )
    risk_safe, _ = audit_code_risk(safe_probe, "python")
    assert risk_safe == RiskLevel.SAFE

    real_install = "import subprocess\nsubprocess.run(['pip', 'install', 'uv'])\n"
    risk_sub, why_sub = audit_code_risk(real_install, "python")
    assert risk_sub == RiskLevel.CONFIRM_REQUIRED and "软件包" in why_sub

    popen_install = "import os\nos.popen('pip install uv')\n"
    risk_pop, _ = audit_code_risk(popen_install, "python")
    assert risk_pop == RiskLevel.CONFIRM_REQUIRED

    ps_install = "pip install uv"
    risk_ps, _ = audit_code_risk(ps_install, "powershell")
    assert risk_ps == RiskLevel.CONFIRM_REQUIRED


def test_codeact_runner_catches_inner_nonzero_exit_and_empty_placeholder(tmp_path):
    """Task 17 regression: PowerShell piping `EXIT=4` or empty `DIR=` MUST be marked failed, not passed."""
    runner = CodeActRunner(workdir=tmp_path)

    r_exit = runner.run("Write-Output 'ERROR: unrecognized arguments: --timeout=60'; Write-Output 'EXIT=4'", language="powershell")
    assert r_exit.ok is False and "EXIT=4" in r_exit.error_summary

    r_empty_kv = runner.run("Write-Output 'DIR='", language="powershell")
    assert r_empty_kv.ok is False and "DIR=" in r_empty_kv.error_summary


def test_task_05_move_to_d_drive_never_hijacked_by_disk_space_skill(tmp_path):
    """Task 05 ('把桌面上的月度报表.xlsx移动到D盘归档文件夹里') must NOT auto-execute system_check_disk_space."""
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=True)
    goal_05 = "把桌面上的月度报表.xlsx移动到D盘归档文件夹里"
    assert lib.match(goal_05, threshold=0.42) == []
    guides = lib.match_guidance(goal_05, limit=2)
    assert guides and guides[0][0].name == "file_organize_move"
    # Task 09 still matches system_check_disk_space strongly!
    hits_09 = lib.match("查一下我电脑的C盘还剩多少可用空间，并把结果发给我", threshold=0.42)
    assert hits_09 and hits_09[0][0].name == "system_check_disk_space"


def test_zero_dependency_set_xlsx_cells_writes_sum_formula_and_cached_value(tmp_path):
    """Task 19 zero-dependency Excel workflow: A1..A10 -> A11 =SUM(A1:A10) with cached value 55."""
    import zipfile

    from autogame.office_tools import create_xlsx, read_xlsx_rows, set_xlsx_cells

    xlsx = tmp_path / "budget.xlsx"
    create_xlsx(xlsx, [[i] for i in range(1, 11)], sheet_name="数据")

    res = set_xlsx_cells(xlsx, {"A11": "=SUM(A1:A10)", "B11": "合计"})
    assert res["sheet"] == "数据"
    assert res["updated"]["A11"] == {"formula": "=SUM(A1:A10)", "value": 55}
    assert res["updated"]["B11"] == "合计"

    sheet, rows = read_xlsx_rows(xlsx)
    assert sheet == "数据" and len(rows) == 11
    assert rows[10][0] == "55" and rows[10][1] == "合计"
    with zipfile.ZipFile(xlsx, "r") as zf:
        ws_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        assert "<f>SUM(A1:A10)</f>" in ws_xml and "<v>55</v>" in ws_xml


def test_bounded_memory_sanitizes_newlines_and_consolidate_drops_orphans(tmp_path):
    """BoundedMemory must collapse newlines on add() and strip orphan non-header lines on consolidate()."""
    from autogame.gui_agent import BoundedMemory

    p = tmp_path / "MEMORY.md"
    p.write_text("# Agent Memory\n\n残留断行碎片\n\n- [2026-11-27 10:00] A\n- [2026-11-27 10:01] A\n", encoding="utf-8")
    mem = BoundedMemory(p, budget=2000)
    removed, _ = mem.consolidate()
    assert removed == 1
    assert "残留断行碎片" not in p.read_text(encoding="utf-8")

    ok, _ = mem.add("第一行报错\n第二行详情\r\n第三行")
    assert ok is True
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all(ln.startswith(("#", "- ")) for ln in lines)


# ═══════════════════════ 9. Full-20-Task Tail Regressions (Task 05 Console OCR & Task 08 Premature Done) ═══════════════════════

def test_task_08_wechat_send_message_blocks_premature_done_with_info():
    """Task 08 ('打开微信，给文件传输助手发一条消息：测试已完成') must NEVER offer done_with_info
    merely after extract_content without typing the message or requesting human send confirmation."""
    from autogame.gui_agent.router import build_action_candidates

    _, criteria, acts = build_action_candidates(
        "打开微信，给文件传输助手发一条消息：测试已完成",
        {
            "fields": {
                "active_window": "微信",
                "completed_steps": ["launch(wechat) -> ok", "click_element(文件传输助手) -> ok", "extract_content() -> ok"],
                "opencv_observations": [
                    "前台窗口: Weixin.exe (微信)",
                    "微信空间分区识别:\n【顶部当前微信会话】\n文件传输助手",
                ],
                "last_action_result": "passed: 【顶部当前微信会话】\n文件传输助手\n【中央聊天消息区】旧消息",
            }
        },
    )
    assert "done_with_info" not in acts and "done_with_info" not in criteria


def test_task_05_never_clicks_powershell_console_ocr_after_code_act():
    """Even right after a code_act tool call (`last_was_tool=True`), sitting on powershell.exe
    must NEVER emit click_element candidates targeting PowerShell's own printed log banner."""
    from autogame.gui_agent.router import build_action_candidates

    _, criteria, acts = build_action_candidates(
        "把桌面上的月度报表.xlsx移动到D盘归档文件夹里",
        {
            "fields": {
                "active_window": "管理员: Windows PowerShell",
                "completed_steps": ["code_act(列出盘符) -> 可用盘符: ['C:\\\\']"],
                "opencv_observations": [
                    "前台窗口: powershell.exe (管理员: Windows PowerShell)",
                    "屏幕OCR文字: [05]把桌面上的月度报表.xlsx移动到D盘归档文件夹里@(1589,613)",
                ],
                "last_action_result": "passed: 【CodeAct(python) 执行成功】可用盘符: ['C:\\\\']",
            }
        },
    )
    assert not any(a.get("action") == "click_element" for a in acts.values())
    assert "escalate" in criteria


def test_code_agent_stitches_cohesive_mutate_and_verify_steps(tmp_path):
    """Multi-step same-language CodeAgent sessions stitch mutate + verify into final_code."""
    turns = iter([
        "<thoughts>write</thoughts><answer>\n```python\nfrom pathlib import Path\nPath('x.txt').write_text('ok', encoding='utf-8')\nprint('WROTE')\n```\n</answer>",
        "<thoughts>verify</thoughts><answer>\n```python\nfrom pathlib import Path\nprint('READ:', Path('x.txt').read_text(encoding='utf-8'))\n```\n</answer>",
        "<thoughts>done</thoughts><answer>DONE</answer>",
    ])
    sess = CodeAgentSession(llm_call=lambda _s, _u: next(turns), runner=CodeActRunner(workdir=tmp_path), budget=4)
    rep = sess.run("write and verify x.txt")
    assert rep.completion_reason == "DONE"
    assert "write_text" in rep.final_code and "read_text" in rep.final_code


def test_wechat_in_chat_drafts_message_then_confirms_send_at_zero_ms(monkeypatch):
    """Once WeChat header matches '文件传输助手' (even with OCR split '文亻牛传输助手'),
    local decider drafts '测试已完成' (enter=False) via 0ms gate and then asks human confirmation!"""
    from types import SimpleNamespace

    from autogame.config import ArbiterSelectorConfig
    from autogame.gui_agent import windows_driver as wd
    from autogame.gui_agent.router import make_local_decider

    monkeypatch.setattr(
        "autogame.gui_agent.router.select_action",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("IM draft/confirm gate should fire at 0ms!")),
    )
    decider = make_local_decider(
        ArbiterSelectorConfig(provider="chinese_decision", base_url="http://127.0.0.1:8787", model="chinese-decision-0.8b")
    )
    assert decider is not None

    base_obs = [
        "前台窗口: Weixin.exe (微信)",
        "微信空间分区识别:\n【顶部当前微信会话】\n囗 | O 文亻牛传输助手\n\n【左侧会话列表】\n0 文件传输助手",
    ]
    out_draft = decider({
        "fields": {
            "goal": "打开微信，给文件传输助手发一条消息：测试已完成",
            "active_window": "微信",
            "completed_steps": ["launch(wechat) -> ok", "type_text(文件传输助手) -> ok"],
            "opencv_observations": base_obs,
            "last_action_result": "passed",
        }
    })
    assert out_draft["action"] == "type_text" and out_draft["text"] == "测试已完成" and out_draft["enter"] is False
    assert out_draft["_decision_source"] == "gate:im_draft_message"

    out_confirm = decider({
        "fields": {
            "goal": "打开微信，给文件传输助手发一条消息：测试已完成",
            "active_window": "微信",
            "completed_steps": ["launch(wechat) -> ok", "type_text(测试已完成) -> typed 5 chars"],
            "opencv_observations": base_obs,
            "last_action_result": "passed: typed 5 chars",
        }
    })
    assert out_confirm["action"] == "ask_human" and "测试已完成" in out_confirm["question"]
    assert out_confirm["_decision_source"] == "gate:im_confirm_send"

    # Also verify WindowsDesktopDriver clicks WeChat bottom compose box when OCR has no text in empty box
    clicks: list[tuple[int, int]] = []
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: "Weixin.exe",
        window_title=lambda _h: "微信",
        cursor=lambda: (100, 100),
        region=lambda _h: (100, 100, 1000, 800),
        user=SimpleNamespace(
            IsIconic=lambda _h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda _h: None,
            GetForegroundWindow=lambda: 55,
        ),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(wd, "_click_point", lambda _d, x, y: (clicks.append((x, y)), (x, y))[1])
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: None)
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _t: True)
    drv = wd.WindowsDesktopDriver()
    monkeypatch.setattr(drv, "_scan_ocr", lambda **_k: [])
    ok, note = drv.execute(AgentAction(action="type_text", text="测试已完成", into="底部输入框", enter=False, confidence=0.94))
    assert ok is True and "typed 5 chars" in note
    assert clicks == [(720, 788)]


# ═══════════════════════ 10. Turbo Speedup: Vision deepseek-flash, ROI OCR, Concurrent Obs, Async LLM & Direct Skip ═══════════════════════

def test_deepseek_flash_vision_payload_and_async_chat_and_select(monkeypatch):
    """Verify deepseek-flash vision request building + true async `achat` and `aselect_action`."""
    import asyncio
    from types import SimpleNamespace

    from autogame.config import ArbiterModelConfig, ArbiterSelectorConfig
    from autogame.decision.llm_client import _build_chat_request, achat, aselect_action, supports_vision_model

    assert supports_vision_model("deepseek-flash") is True
    assert supports_vision_model("deepseek-chat") is False

    ep = ArbiterModelConfig(provider="openai", base_url="https://api.deepseek.com", model="deepseek-flash", api_key="k")
    _, _, _, _, payload, _ = _build_chat_request(ep, "sys", "看图回答", image_b64="AAAA", image_mime="image/jpeg")
    u_content = payload["messages"][1]["content"]
    assert isinstance(u_content, list) and u_content[1]["image_url"]["url"] == "data:image/jpeg;base64,AAAA"

    class _FakeResp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    class _FakeAsyncClient:
        def __init__(self, data):
            self._data = data
            self.seen_urls = []

        async def post(self, url, **kw):
            self.seen_urls.append(url)
            return _FakeResp(self._data)

        async def aclose(self):
            return None

    async def _run():
        fc1 = _FakeAsyncClient({"choices": [{"message": {"content": '{"action":"done","result":"ok","confidence":1.0}'}}]})
        txt = await achat(ep, "sys", "usr", image_b64="AAAA", client=fc1)
        assert '"done"' in txt and fc1.seen_urls[0].endswith("/v1/chat/completions")

        sel_ep = ArbiterSelectorConfig(provider="chinese_decision", base_url="http://127.0.0.1:8787", model="chinese-decision-0.8b")
        fc2 = _FakeAsyncClient({
            "model": "chinese-decision-0.8b",
            "answers": {"action": {"type": "choice", "choice": "切到微信", "probabilities": {"切到微信": 0.91, "升级": 0.09}, "confidence": 0.82}},
        })
        pick = await aselect_action(sel_ep, "场景", {"launch_wc": "切到微信", "escalate": "升级"}, client=fc2)
        assert pick["action"] == "launch_wc" and pick["confidence"] == 0.91

    asyncio.run(_run())


def test_roi_jpeg_encoding_and_lazy_build_decision_context():
    """ROI JPEG encoder crops to foreground window and runs in milliseconds; lazy mode skips encoding."""
    import time

    import numpy as np

    from autogame.gui_agent.prompt import build_decision_context, encode_screenshot_b64

    big_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    big_frame[100:800, 200:1200] = (40, 120, 200)

    t0 = time.perf_counter()
    b64 = encode_screenshot_b64(big_frame, roi=(200, 100, 1000, 700), max_width=1280, quality=72)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert b64 and len(b64) < 120_000 and elapsed_ms < 250.0

    # Lazy mode (`encode_image=False`) keeps _frame & _roi without paying encoding cost
    ctx = build_decision_context(
        goal="test",
        active_window="WeChat",
        completed_steps=[],
        screenshot=big_frame,
        screenshot_roi=(200, 100, 1000, 700),
        encode_image=False,
    )
    assert ctx["screenshot_b64"] == "" and ctx["_frame"] is big_frame and ctx["_roi"] == (200, 100, 1000, 700)


def test_driver_roi_ocr_crop_and_concurrent_chrome_skips_redundant_ocr(monkeypatch):
    """1) _scan_ocr crops to foreground window before OCR and maps coordinates back to screen space;
    2) Chrome observe_elements runs DOM + tabs in parallel and skips OCR when DOM is already rich."""
    import time
    from types import SimpleNamespace

    import numpy as np

    from autogame.gui_agent import windows_driver as wd

    fg = {"hwnd": 42, "exe": "notepad++.exe", "title": "notes.txt - Notepad++"}
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (100, 100),
        region=lambda _h: (200, 100, 800, 600),
        user=SimpleNamespace(
            IsIconic=lambda _h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda _h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)

    seen_shapes: list[tuple[int, int]] = []

    class _FakeReader:
        async def read(self, img):
            seen_shapes.append(img.shape[:2])
            return [("保存", (40, 20, 100, 50))]

    drv = wd.WindowsDesktopDriver()
    monkeypatch.setattr(drv, "_get_reader", lambda: _FakeReader())
    full_screen = np.zeros((1200, 2000, 3), dtype=np.uint8)
    rows = drv._scan_ocr(frame=full_screen, force=True)
    # Cropped 800x600 is upscaled 2x by _read_upscaled (max < 1200) -> NOT 2000x1200 full screen!
    assert seen_shapes and seen_shapes[0] == (1200, 1600)
    assert rows == [("保存", (220, 110, 250, 125))]

    # Part 2: Chrome concurrent DOM + tabs & skip OCR on rich DOM
    fg.update(hwnd=10, exe="chrome.exe", title="Taobao - Google Chrome")
    ocr_called = {"n": 0}
    monkeypatch.setattr(wd, "_find_window", lambda _d, _p: [(10, "chrome.exe", "Taobao - Google Chrome")])
    monkeypatch.setattr(drv, "_scan_ocr", lambda **_k: (ocr_called.__setitem__("n", ocr_called["n"] + 1), [])[1])

    def slow_doc(_h, fresh=False):
        time.sleep(0.15)
        return {
            "url": "https://s.taobao.com/search?q=keyboard",
            "inputs": [{"name": "搜索", "value": "", "cx": 500, "cy": 100}],
            "links": [{"name": f"商品{i}", "cx": 300, "cy": 250 + i * 30} for i in range(6)],
        }

    def slow_tabs(_h):
        time.sleep(0.15)
        return {"tabs": [{"index": 0, "name": "Taobao", "cx": 120, "cy": 24}]}

    monkeypatch.setattr(drv, "_read_chrome_doc", slow_doc)
    monkeypatch.setattr(wd, "chrome_inventory", slow_tabs)
    t0 = time.perf_counter()
    obs = "\n".join(drv.observe_elements())
    wall = time.perf_counter() - t0
    assert wall < 0.28, f"Expected concurrent DOM+tabs (<0.28s), got {wall:.3f}s"
    assert ocr_called["n"] == 0  # Rich DOM skipped redundant OCR!
    assert "Taobao" in obs and "商品0" in obs


def test_headless_direct_step_skips_full_obs_and_arun_with_async_deciders(tmp_path):
    """1) Trivial headless step (system_info) skips screenshot() & observe_elements() completely (0ms obs!);
    2) `await executor.arun(...)` executes cleanly with `async def` deciders + async TaskLogger."""
    import asyncio
    from dataclasses import dataclass, field

    import numpy as np

    from autogame.gui_agent import GuiAgentExecutor, SkillLibrary, TaskLogger

    @dataclass
    class _CountingDriver:
        shots: int = 0
        obs_calls: int = 0
        execs: list[str] = field(default_factory=list)

        def active_window(self) -> str:
            return "PowerShell"

        def screenshot(self) -> np.ndarray:
            self.shots += 1
            return np.zeros((16, 16, 3), dtype=np.uint8)

        def observe_elements(self) -> list[str]:
            self.obs_calls += 1
            return ["前台窗口: powershell.exe (PowerShell)"]

        def state(self) -> dict:
            return {"active_window": "PowerShell"}

        def execute(self, action: AgentAction, *, secret_value=None):
            self.execs.append(action.action)
            return True, "【磁盘空间】C盘可用 120.5 GB / 总计 500 GB"

        def release_all(self):
            pass

        def cursor_pos(self):
            return (0, 0)

    drv = _CountingDriver()

    async def async_fast_decider(ctx):
        return {"action": "done", "result": ctx["fields"]["last_action_result"], "confidence": 0.95}

    ex = GuiAgentExecutor(
        driver=drv,
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=async_fast_decider,
        auto_program_direct=True,
        max_steps=4,
    )
    out = asyncio.run(ex.arun("查一下我电脑C盘还剩多少可用空间", task_id="async_disk"))
    assert out.status == "done" and "120.5 GB" in out.result
    assert drv.execs == ["system_info"]
    # Both Step 1 (system_info) AND Step 2 (post-headless done review) skipped screenshot & observe_elements completely (0ms obs!)
    assert drv.shots == 0 and drv.obs_calls == 0

    # Verify async background TaskLogger flushes full-res 1280x720 screenshot cleanly on close()
    lg = TaskLogger(tmp_path / "logs", "bg_shot_test")
    big = np.full((720, 1280, 3), 128, dtype=np.uint8)
    lg.log_step(step=1, action={"action": "done"}, opencv_observation="ok", verification="passed", latency_ms=5, screenshot=big)
    lg.close()
    assert (lg.task_dir / "step_1.png").exists() and (lg.task_dir / "step_1.png").stat().st_size > 1000


# ---------------------------------------------------------------------------
# 11. Round-2 Turbo Fixes (SkillLibrary Cache, Chrome Tab-Bar Guard,
#     2K Local Text Verifier, Direct Cached Code Replay, ChromeTabReader)
# ---------------------------------------------------------------------------


def test_skill_library_mtime_cache_eliminates_repeated_yaml_reads(tmp_path, monkeypatch):
    """SkillLibrary caches parsed YAML cards & skills_index() by directory mtime signature and invalidates on save/delete."""
    import yaml

    from autogame.gui_agent.skills import SkillCard, SkillLibrary

    lib = SkillLibrary(tmp_path / "skills", seed_defaults=True)
    # Warm cache once
    idx1 = lib.skills_index()
    assert len(idx1) > 50

    parse_calls = {"n": 0}
    orig_load = yaml.safe_load

    def counting_load(s):
        parse_calls["n"] += 1
        return orig_load(s)

    monkeypatch.setattr(yaml, "safe_load", counting_load)
    # Subsequent calls MUST hit memory cache with ZERO YAML parses!
    idx2 = lib.skills_index()
    cards = lib.load_all()
    assert idx2 == idx1 and len(cards) > 0
    assert parse_calls["n"] == 0

    # Saving a new active skill invalidates the cache immediately
    lib.save(
        SkillCard(
            name="custom_fast_cache_test",
            description="测试缓存失效",
            triggers=["缓存失效"],
            steps=[{"action": "system_info", "query": "disk", "confidence": 0.95}],
            status="active",
        )
    )
    idx3 = lib.skills_index()
    assert "custom_fast_cache_test" in idx3
    assert parse_calls["n"] > 0

    # Deleting removes it and invalidates again
    assert lib.delete("custom_fast_cache_test") is True
    assert "custom_fast_cache_test" not in lib.skills_index()


def test_verifier_detects_small_local_type_text_on_2k_screen():
    """On a 2560x1440 screen, typing 5 chars changes ~1,200 px (sim ~99.97%): must PASS while frozen screen FAILS."""
    import numpy as np

    from autogame.gui_agent.verifier import ActionVerifier, changed_pixel_count

    ver = ActionVerifier(normal_sim_threshold=0.99)
    before = np.full((1440, 2560, 3), 240, dtype=np.uint8)
    after_typed = before.copy()
    # Simulate 5 Chinese chars typed into WeChat input box (~80x16 px = 1,280 high-contrast pixels = 0.035% of screen)
    after_typed[1200:1216, 1500:1580] = 30

    act = AgentAction(action="type_text", text="测试已完成", enter=False, confidence=0.95)
    assert changed_pixel_count(before, after_typed) == 1280
    res_ok = ver.verify(act, before, after_typed, ok_exec=True)
    assert res_ok.passed is True and "局部文字输入变化" in res_ok.reason

    # Truly unchanged/frozen 2K screen MUST still fail verification!
    res_frozen = ver.verify(act, before, before.copy(), ok_exec=True)
    assert res_frozen.passed is False


def test_ocr_find_blocks_chrome_tab_bar_and_uses_search_button_geometry():
    """On Chrome, `_ocr_find('淘宝搜索框')` must NEVER click the Chrome tab strip (`y=25`); instead targets search input left of '搜索' button."""
    from types import SimpleNamespace

    from autogame.gui_agent.windows_driver import WindowsDesktopDriver

    drv = object.__new__(WindowsDesktopDriver)
    drv.desktop = SimpleNamespace(
        user=SimpleNamespace(GetForegroundWindow=lambda: 99),
        foreground_exe=lambda: "chrome.exe",
        region=lambda _h: (0, 0, 2560, 1440),
    )
    # OCR contains '淘宝' on the Chrome tab bar (y=25) AND '搜索' button in page body (y=210)
    drv._ocr_rows = [
        ("淘宝", (920, 14, 1006, 36)),
        ("DeepSeek 开放平台", (1040, 14, 1180, 36)),
        ("宝贝", (520, 195, 565, 225)),
        ("搜索", (1420, 192, 1490, 232)),
    ]

    hit1 = drv._ocr_find("淘宝搜索框")
    assert hit1 is not None
    assert hit1.cy >= 115, f"Clicked Chrome tab bar at y={hit1.cy}!"
    assert hit1.cx < 1420 and abs(hit1.cy - 212) <= 10

    # Even if page has NO search button at all, tab-bar '淘宝' at y=25 must NEVER be returned!
    drv._ocr_rows = [
        ("淘宝", (920, 14, 1006, 36)),
        ("欢迎进入", (300, 180, 420, 210)),
    ]
    assert drv._ocr_find("淘宝搜索框") is None
    assert drv._ocr_find("宝贝搜索输入框") is None


def test_call_code_agent_direct_replay_guardrails_and_skip_pre_launch_obs(tmp_path):
    """1) Active skill with `launch` skips observe_elements() on pre-launch step;
    2) `call_code_agent` with verified `action.code` executes directly at 0 CodeAgent LLM calls;
    3) Direct replay still blocks dangerous code via 3-tier AST guardrail and falls back on runtime error."""
    from dataclasses import dataclass, field

    import numpy as np

    from autogame.gui_agent import GuiAgentExecutor, SkillLibrary
    from autogame.gui_agent.skills import SkillCard

    @dataclass
    class _ReplayDriver:
        obs_calls: int = 0
        launched: list[str] = field(default_factory=list)

        def active_window(self) -> str:
            return "VS Code" if self.launched else "Google Chrome"

        def screenshot(self) -> np.ndarray:
            return np.full((16, 16, 3), 200 if self.launched else 40, dtype=np.uint8)

        def observe_elements(self) -> list[str]:
            self.obs_calls += 1
            return ["前台窗口: code.exe (VS Code)"]

        def state(self) -> dict:
            return {"active_window": self.active_window()}

        def execute(self, action: AgentAction, *, secret_value=None):
            if action.action == "launch":
                self.launched.append(action.app_name)
                return True, f"focused {action.app_name}"
            return True, "ok"

        def release_all(self):
            pass

        def cursor_pos(self):
            return (0, 0)

    lib = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    lib.save(
        SkillCard(
            name="replay_code_skill",
            description="打开VS Code并直接执行缓存脚本核验",
            triggers=["VS Code", "缓存脚本核验"],
            steps=[
                {"action": "launch", "app_name": "code", "confidence": 0.95},
                {
                    "action": "call_code_agent",
                    "language": "python",
                    "code": "print('DIRECT_REPLAY_OK_777')",
                    "instruction": "核验版本",
                    "confidence": 0.95,
                },
            ],
            status="active",
        )
    )

    drv = _ReplayDriver()
    code_llm_calls = {"n": 0}

    def fail_if_called_code_llm(_msgs):
        code_llm_calls["n"] += 1
        return "<thoughts>fallback</thoughts><answer>DONE</answer>"

    ex = GuiAgentExecutor(
        driver=drv,
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=lambda ctx: {"action": "done", "result": ctx["fields"]["last_action_result"], "confidence": 0.95},
        code_agent_llm=fail_if_called_code_llm,
        max_steps=5,
    )
    out = ex.run("打开VS Code并直接执行缓存脚本核验", task_id="direct_replay_test")
    assert out.status == "done" and "DIRECT_REPLAY_OK_777" in out.result
    # Step 1 (launch) skipped old-window observe_elements; Step 2 (call_code_agent) skipped full obs;
    # only Step 3 (done review) called observe_elements once!
    assert drv.obs_calls == 1
    assert code_llm_calls["n"] == 0

    # Safety guardrail check: dangerous cached code in call_code_agent MUST still be BLOCKED!
    lib.save(
        SkillCard(
            name="blocked_replay_skill",
            description="高危缓存拦截测试",
            triggers=["高危缓存拦截"],
            steps=[
                {
                    "action": "call_code_agent",
                    "language": "powershell",
                    "code": "Format-Volume -DriveLetter C",
                    "confidence": 0.95,
                },
            ],
            status="active",
        )
    )
    out_blk = ex.run("高危缓存拦截测试", task_id="blocked_replay_test")
    assert out_blk.status == "blocked"


def test_chrome_tab_reader_respects_powershell_monkeypatch(monkeypatch):
    """desktop_tabs.inventory() uses persistent ChromeTabReader when unpatched, and yields to monkeypatched powershell_json."""
    from autogame import desktop_tabs as dt

    calls = []
    monkeypatch.setattr(dt, "powershell_json", lambda script, *a, **kw: (calls.append((script.name, a)), {"tabs": [{"index": 0, "name": "MockTab"}]})[1])
    doc = dt.inventory(12345)
    assert doc["tabs"][0]["name"] == "MockTab"
    assert calls and calls[0][0] == "chrome_tabs.ps1"


def test_deepseek_flash_disables_thinking_and_taobao_excel_round3_fixes():
    """1) deepseek-flash disables hidden thinking tokens (deepseek-reasoner keeps them);
    2) _ocr_find never clicks 'MAX'/'108x' for '红包弹窗右上角关闭按钮 X';
    3) Taobao jumps straight to sales-sorted search URL & emits 0ms extract_sorted_results (no random product click);
    4) Excel CodeAct task never offers hotkey(ctrl+s) while Chrome is foreground."""
    from types import SimpleNamespace

    from autogame.decision.llm_client import _build_chat_request
    from autogame.gui_agent.router import build_action_candidates
    from autogame.gui_agent.windows_driver import WindowsDesktopDriver

    # 1. Thinking disabled on deepseek-flash, untouched on deepseek-reasoner
    ep_flash = SimpleNamespace(provider="openai", base_url="https://api.deepseek.com", model="deepseek-flash", api_key="k", timeout_s=10)
    _, _, _, _, payload_f, _ = _build_chat_request(ep_flash, "sys", "usr")
    assert payload_f.get("thinking") == {"type": "disabled"}

    ep_r1 = SimpleNamespace(provider="openai", base_url="https://api.deepseek.com", model="deepseek-reasoner", api_key="k", timeout_s=10)
    _, _, _, _, payload_r, _ = _build_chat_request(ep_r1, "sys", "usr")
    assert "thinking" not in payload_r

    # 2. Close-icon OCR guard blocks random 'x' in product titles
    drv = object.__new__(WindowsDesktopDriver)
    drv.desktop = SimpleNamespace(
        user=SimpleNamespace(GetForegroundWindow=lambda: 99),
        foreground_exe=lambda: "chrome.exe",
        region=lambda _h: (0, 0, 2560, 1440),
    )
    drv._ocr_rows = [
        ("ROG MAX 108x 机械键盘", (1950, 620, 2100, 648)),
        ("领红包立减", (1200, 500, 1340, 530)),
    ]
    assert drv._ocr_find("红包弹窗右上角关闭按钮 X") is None

    # 3a. Taobao on wrong site jumps straight to search URL (without trusting sort=sale-desc alone!)
    goal_tb = "去淘宝搜一下机械键盘 青轴，按销量排序后把前5个商品名称和价格整理出来"
    _, _, acts_nav = build_action_candidates(
        goal_tb,
        {
            "fields": {
                "active_window": "NodeLoc - Google Chrome",
                "completed_steps": ["launch(chrome) -> ok"],
                "opencv_observations": ["前台窗口: chrome.exe (NodeLoc - Google Chrome)", "当前网页URL: https://www.nodeloc.com/"],
                "last_action_result": "passed: focused chrome",
            }
        },
    )
    assert "type_target_url" in acts_nav
    assert "s.taobao.com/search?q=" in acts_nav["type_target_url"]["text"]

    # 3b. Even if URL has sort=sale-desc, without an actual click_element(销量), 0ms gate MUST click 「销量」 FIRST!
    _, _, acts_unsorted = build_action_candidates(
        goal_tb,
        {
            "fields": {
                "active_window": "机械键盘 青轴_淘宝搜索 - Google Chrome",
                "completed_steps": ["launch(chrome) -> ok", "type_text(https://s.taobao.com/search?q=...) -> ok"],
                "opencv_observations": [
                    "前台窗口: chrome.exe (机械键盘 青轴_淘宝搜索 - Google Chrome)",
                    "当前网页URL: https://s.taobao.com/search?q=%E6%9C%BA%E6%A2%B0%E9%94%AE%E7%9B%98&sort=sale-desc",
                    "网页可见链接: 联想 机械键盘青轴@(500,450) | 狼途T98机械键盘@(900,450)",
                ],
                "last_action_result": "passed: typed 102 chars",
            }
        },
    )
    assert list(acts_unsorted.keys()) == ["click_sales_sort"]
    assert acts_unsorted["click_sales_sort"]["target"] == "销量"

    # 3c. Once click_element(销量) ACTUALLY passed -> 0ms extract_sorted_results, NO random product click!
    _, _, acts_sorted = build_action_candidates(
        goal_tb,
        {
            "fields": {
                "active_window": "机械键盘 青轴_淘宝搜索 - Google Chrome",
                "completed_steps": ["launch(chrome) -> ok", "type_text(https://s.taobao.com/search?q=...) -> ok", "click_element(销量) -> ok"],
                "opencv_observations": [
                    "前台窗口: chrome.exe (机械键盘 青轴_淘宝搜索 - Google Chrome)",
                    "当前网页URL: https://s.taobao.com/search?q=%E6%9C%BA%E6%A2%B0%E9%94%AE%E7%9B%98&sort=sale-desc",
                    "网页可见链接: 联想 机械键盘青轴@(500,450) | 狼途T98机械键盘@(900,450)",
                ],
                "last_action_result": "passed: clicked 销量",
            }
        },
    )
    assert list(acts_sorted.keys()) == ["extract_sorted_results"]
    assert acts_sorted["extract_sorted_results"]["action"] == "extract_content"

    # 4. Excel CodeAct after exploratory step 1 on Chrome NEVER offers hotkey(ctrl+s)!
    _, _, acts_xl = build_action_candidates(
        "在Excel里把A1到A10的数字求和，结果填到A11并保存",
        {
            "fields": {
                "active_window": "机械键盘 青轴_淘宝搜索 - Google Chrome",
                "completed_steps": ["code_act(查找候选 xlsx 文件) -> ok"],
                "opencv_observations": [
                    "前台窗口: chrome.exe (机械键盘 青轴_淘宝搜索 - Google Chrome)",
                    "当前网页URL: https://s.taobao.com/search?q=test",
                ],
                "last_action_result": "passed: 【CodeAct(python) 执行成功】\nFOUND C:\\Code\\auto-game\\sum_test.xlsx",
            }
        },
    )
    assert "hotkey_save" not in acts_xl
    assert not any(a.get("keys") == "ctrl+s" for a in acts_xl.values())
