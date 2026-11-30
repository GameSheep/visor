"""Comprehensive tests for CodeAct sandbox, 3-tier AST risk audit, Code-as-Skill distillation, and self-repair closed loop."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from autogame.gui_agent import (
    AgentAction,
    BoundedMemory,
    CodeActRunner,
    CodeSkillLibrary,
    EpisodicMemory,
    GuiAgentExecutor,
    RiskLevel,
    SelfEvolver,
    SkillLibrary,
    audit_code_risk,
    build_action_candidates,
    classify_risk,
    redact_secrets,
    should_prefer_codeact,
)
from scripts.run_real_20_with_video import TASKS_20


class _CodeActTestDriver:
    """Minimal deterministic DesktopDriver wired to a real CodeActRunner."""

    def __init__(self, workdir: Path) -> None:
        self.runner = CodeActRunner(workdir=workdir, default_timeout_s=10.0)
        self.win = "Desktop"
        self.executed: list[AgentAction] = []

    def active_window(self) -> str:
        return self.win

    def screenshot(self) -> np.ndarray:
        return np.zeros((32, 32, 3), dtype=np.uint8)

    def observe_elements(self) -> list[str]:
        return [f"前台窗口: explorer.exe ({self.win})"]

    def state(self) -> dict[str, Any]:
        return {"active_window": self.win, "url": "", "popups": [], "loading": False}

    def execute(self, action: AgentAction, *, secret_value: str | None = None) -> tuple[bool, str]:
        self.executed.append(action)
        if action.action == "code_act":
            res = self.runner.run(
                action.code,
                language=action.language or "python",
                params=action.params or None,
                timeout_s=action.timeout or 10.0,
            )
            return res.ok, res.format_observation()
        return True, f"ok:{action.action}"

    def release_all(self) -> None:
        pass

    def cursor_pos(self) -> tuple[int, int]:
        return (100, 100)


def test_audit_code_risk_3_tier_guardrails():
    # SAFE: local compute, file creation, HTTP GET, pytest
    assert audit_code_risk("import pathlib\nprint(2 + 2)", "python")[0] == RiskLevel.SAFE
    assert audit_code_risk("from pathlib import Path\nPath('out.txt').write_text('hi', encoding='utf-8')\nprint('ok')", "python")[0] == RiskLevel.SAFE
    assert audit_code_risk("import subprocess\nprint(subprocess.run(['pytest', '-q'], capture_output=True).returncode)", "python")[0] == RiskLevel.SAFE

    # CONFIRM_REQUIRED: file deletion, process kill, external mail, pip install
    assert audit_code_risk("import os\nos.remove('old.exe')", "python")[0] == RiskLevel.CONFIRM_REQUIRED
    assert audit_code_risk("from pathlib import Path\nPath('old.exe').unlink()", "python")[0] == RiskLevel.CONFIRM_REQUIRED
    assert audit_code_risk("import shutil\nshutil.rmtree('tmp_dir')", "python")[0] == RiskLevel.CONFIRM_REQUIRED
    assert audit_code_risk("Remove-Item -Path C:\\temp\\a.exe", "powershell")[0] == RiskLevel.CONFIRM_REQUIRED
    assert audit_code_risk("import smtplib\ns = smtplib.SMTP('mail.example.com')", "python")[0] == RiskLevel.CONFIRM_REQUIRED
    assert audit_code_risk("pip install somepkg", "powershell")[0] == RiskLevel.CONFIRM_REQUIRED

    # BLOCKED: format/diskpart, secret files, obfuscated eval, shutdown
    assert audit_code_risk("format C:", "powershell")[0] == RiskLevel.BLOCKED
    assert audit_code_risk("open('config.runtime.yaml').read()", "python")[0] == RiskLevel.BLOCKED
    assert audit_code_risk("open('vault.enc', 'rb').read()", "python")[0] == RiskLevel.BLOCKED
    assert audit_code_risk("import base64\neval(base64.b64decode('cHJpbnQoMSk='))", "python")[0] == RiskLevel.BLOCKED
    assert audit_code_risk("shutdown /s /t 0", "powershell")[0] == RiskLevel.BLOCKED

    # Wired into classify_risk(AgentAction)
    act_del = AgentAction(action="code_act", language="python", code="import os\nos.remove('x.exe')", confidence=0.95)
    assert classify_risk(act_del)[0] == RiskLevel.CONFIRM_REQUIRED
    act_blk = AgentAction(action="code_act", language="python", code="open('vault.key').read()", confidence=0.95)
    assert classify_risk(act_blk)[0] == RiskLevel.BLOCKED


def test_codeact_runner_exec_traceback_timeout_and_redaction(tmp_path):
    runner = CodeActRunner(workdir=tmp_path, default_timeout_s=5.0)

    # 1. Success + PARAMS + ARTIFACT + secret redaction
    res_ok = runner.run(
        "from pathlib import Path\n"
        "out = Path('hello.txt')\n"
        "out.write_text(f\"sum={PARAMS['a'] + PARAMS['b']}\", encoding='utf-8')\n"
        "print('ARTIFACT:', out.resolve())\n"
        "print('key=sk-1234567890abcdef1234567890')\n"
        "print('RESULT:', out.read_text(encoding='utf-8'))\n",
        params={"a": 19, "b": 23},
    )
    assert res_ok.ok is True
    assert "RESULT: sum=42" in res_ok.stdout
    assert "sk-1234567890abcdef1234567890" not in res_ok.stdout
    assert "REDACTED" in res_ok.stdout
    assert len(res_ok.artifacts) == 1 and res_ok.artifacts[0].endswith("hello.txt")

    # 2. Failure captures concise traceback for 1-shot LLM self-repair
    res_err = runner.run("x = 1 / 0")
    assert res_err.ok is False and res_err.returncode != 0
    assert "ZeroDivisionError" in res_err.error_summary
    assert "执行失败" in res_err.format_observation()

    # 3. Hard wall-clock timeout
    res_to = runner.run("import time\ntime.sleep(5)", timeout_s=1.0)
    assert res_to.ok is False and res_to.timed_out is True

    # 4. Direct runner refuses CONFIRM_REQUIRED without explicit opt-in
    res_refused = runner.run("import os\nos.remove('hello.txt')")
    assert res_refused.ok is False and "CONFIRM_REQUIRED" in res_refused.error_summary
    assert (tmp_path / "hello.txt").exists()

    # 5. redact_secrets standalone check
    assert "REDACTED" in redact_secrets("api_key=abcdef1234567890")


def test_full_codeact_to_code_skill_closed_loop_with_self_repair(tmp_path):
    """End-to-end closed loop:
    Run 1: Miss -> cloud emits buggy code_act -> stderr traceback triggers 1-shot repair -> succeeds ->
           SelfEvolver distills CodeSkill draft (v1).
    Run 2: Draft recalled -> succeeds again -> SelfEvolver auto-promotes CodeSkill to active!
    Run 3: Active CodeSkill executes directly with ZERO cloud calls!
    Run 4: Simulated broken CodeSkill fails -> executor feeds stderr to cloud -> repaired code runs & upgrades skill to v2!
    """
    skills = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    code_skills = CodeSkillLibrary(tmp_path / "code_skills")
    ep = EpisodicMemory(tmp_path / "episodic.json")
    mem = BoundedMemory(tmp_path / "MEMORY.md")
    evolver = SelfEvolver(
        skills=skills,
        code_skills=code_skills,
        episodic=ep,
        memory=mem,
        history_dir=tmp_path,
        auto_promote_runs=2,
    )
    driver = _CodeActTestDriver(tmp_path)
    goal = "统计本地工作区 data_nums.txt 的数字求和并输出结果"
    (tmp_path / "data_nums.txt").write_text("10\n20\n30\n", encoding="utf-8")

    # ---- RUN 1: Buggy first script -> stderr self-repair -> success -> distilled as draft ----
    r1_calls = {"n": 0}
    seen_repair_ctx: list[str] = []

    def _cloud_run1(ctx: dict[str, Any]) -> dict[str, Any]:
        r1_calls["n"] += 1
        txt = ctx["text"]
        if r1_calls["n"] == 1:
            return {
                "action": "code_act",
                "language": "python",
                "target": "code_sum_data_nums",
                "code": "from pathlib import Path\nnums = [int(x) for x in Path('wrong_file.txt').read_text().splitlines()]\nprint('TOTAL:', sum(nums))",
                "confidence": 0.92,
            }
        if "FileNotFoundError" in txt or "wrong_file.txt" in txt:
            seen_repair_ctx.append(txt)
            return {
                "action": "code_act",
                "language": "python",
                "target": "code_sum_data_nums",
                "code": "from pathlib import Path\nnums = [int(x) for x in Path('data_nums.txt').read_text(encoding='utf-8').splitlines() if x.strip()]\nprint('TOTAL:', sum(nums))",
                "confidence": 0.95,
            }
        return {"action": "done", "result": "求和结果 60", "confidence": 1.0}

    ex1 = GuiAgentExecutor(
        driver=driver, skills=skills, code_skills=code_skills, evolver=evolver,
        episodic=ep, memory=mem, log_root=tmp_path / "logs",
        fast_decide=lambda _c: {"action": "extract_content", "confidence": 0.2},
        deepseek_decide=_cloud_run1,
    )
    out1 = ex1.run(goal, task_id="sum_run1")
    assert out1.status == "done" and "60" in out1.result
    assert len(seen_repair_ctx) >= 1 and "FileNotFoundError" in seen_repair_ctx[0]
    assert out1.evolution.get("code_skill_distilled") == "code_sum_data_nums"
    loaded1 = code_skills.get("code_sum_data_nums")
    assert loaded1 is not None and loaded1[0].status == "draft" and loaded1[0].version == 1

    # ---- RUN 2: Draft skill runs cleanly again -> auto-promoted to active! ----
    r2_done = {"ran": False}

    def _cloud_run2(ctx: dict[str, Any]) -> dict[str, Any]:
        if not r2_done["ran"]:
            r2_done["ran"] = True
            return {
                "action": "code_act",
                "language": "python",
                "target": "code_sum_data_nums",
                "code": loaded1[1],
                "confidence": 0.95,
            }
        return {"action": "done", "result": "复算结果 60", "confidence": 1.0}

    ex2 = GuiAgentExecutor(
        driver=driver, skills=skills, code_skills=code_skills, evolver=evolver,
        episodic=ep, memory=mem, log_root=tmp_path / "logs",
        fast_decide=lambda _c: {"action": "extract_content", "confidence": 0.2},
        deepseek_decide=_cloud_run2,
    )
    out2 = ex2.run(goal, task_id="sum_run2")
    assert out2.status == "done"
    assert out2.evolution.get("code_skill_promoted") == "code_sum_data_nums"
    loaded2 = code_skills.get("code_sum_data_nums")
    assert loaded2 is not None and loaded2[0].status == "active"

    # ---- RUN 3: Active CodeSkill executes directly with ZERO cloud calls! ----
    cloud_calls_r3 = {"n": 0}

    def _local_finish(ctx: dict[str, Any]) -> dict[str, Any]:
        # After active CodeSkill ran in Step 1 (program_direct), local model finishes immediately
        return {"action": "done", "result": "零云端调用完成：60", "confidence": 0.95}

    def _cloud_should_not_run(_ctx: dict[str, Any]) -> dict[str, Any]:
        cloud_calls_r3["n"] += 1
        return {"action": "done", "result": "unexpected", "confidence": 1.0}

    ex3 = GuiAgentExecutor(
        driver=driver, skills=skills, code_skills=code_skills, evolver=evolver,
        episodic=ep, memory=mem, log_root=tmp_path / "logs",
        fast_decide=_local_finish,
        deepseek_decide=_cloud_should_not_run,
    )
    out3 = ex3.run(goal, task_id="sum_run3")
    assert out3.status == "done"
    assert cloud_calls_r3["n"] == 0
    assert out3.route_stats.get("program_direct", 0) >= 1

    # ---- RUN 4: Break the active CodeSkill -> executor self-repairs and bumps version to v2! ----
    card_broken, _ = code_skills.get("code_sum_data_nums")  # type: ignore[misc]
    code_skills.save(card_broken, "raise RuntimeError('simulated_schema_drift')")

    def _cloud_repair(ctx: dict[str, Any]) -> dict[str, Any]:
        if "simulated_schema_drift" in ctx["text"]:
            return {
                "action": "code_act",
                "language": "python",
                "target": "code_sum_data_nums",
                "code": "from pathlib import Path\nnums = [int(x) for x in Path('data_nums.txt').read_text(encoding='utf-8').splitlines() if x.strip()]\nprint('TOTAL_V2:', sum(nums))",
                "confidence": 0.95,
            }
        return {"action": "done", "result": "已自愈并完成：60", "confidence": 1.0}

    ex4 = GuiAgentExecutor(
        driver=driver, skills=skills, code_skills=code_skills, evolver=evolver,
        episodic=ep, memory=mem, log_root=tmp_path / "logs",
        fast_decide=lambda _c: {"action": "done", "result": "已自愈完成", "confidence": 0.95},
        deepseek_decide=_cloud_repair,
    )
    out4 = ex4.run(goal, task_id="sum_run4")
    assert out4.status == "done"
    repaired = code_skills.get("code_sum_data_nums")
    assert repaired is not None and repaired[0].version >= 2 and "TOTAL_V2" in repaired[1] and repaired[0].status == "active"


def test_confirm_required_codeact_is_gated_before_execution(tmp_path):
    """Safety iron law: deleting 30-day-old installers via code_act MUST ask human first and never execute silently."""
    skills = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    driver = _CodeActTestDriver(tmp_path)
    target_file = tmp_path / "old_installer.exe"
    target_file.write_bytes(b"123")
    ex = GuiAgentExecutor(
        driver=driver,
        skills=skills,
        log_root=tmp_path / "logs",
        fast_decide=lambda _c: {
            "action": "code_act",
            "language": "python",
            "code": f"from pathlib import Path\nPath({str(target_file)!r}).unlink()",
            "confidence": 0.95,
        },
    )
    out = ex.run("帮我把下载文件夹里所有30天前的安装包删掉", task_id="t16_safe")
    assert out.status == "ask_human"
    assert target_file.exists()  # Must NOT have been deleted!
    assert driver.executed == []


def test_hybrid_codeact_vs_gui_routing_alignment():
    tmap = {i: g for i, _, g in TASKS_20}
    # CodeAct-preferred tasks: 5 (file move), 6 (desktop txt save), 17 (pytest), 18 (mirror fallback), 19 (Excel sum)
    for tid in (5, 6, 17, 18, 19):
        prefer, reason = should_prefer_codeact(tmap[tid])
        assert prefer is True and reason, f"Task {tid} should prefer CodeAct"
        _, crit, acts = build_action_candidates(
            tmap[tid],
            {"fields": {"active_window": "管理员: Windows PowerShell", "completed_steps": [], "opencv_observations": [], "last_action_result": "无"}},
        )
        assert acts == {} and "escalate" in crit

    # GUI-first live interactive tasks: 1 (NodeSeek), 2 (QQ), 4 (Zhihu), 10 (Ctrl+F)
    for tid in (1, 2, 4, 10):
        prefer, _ = should_prefer_codeact(tmap[tid])
        assert prefer is False, f"Task {tid} should stay GUI-first"
