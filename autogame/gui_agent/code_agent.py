"""Multi-turn self-correcting CodeAgent sub-session.

Adapted directly from Agent-S3 (`gui_agents/s3/agents/code_agent.py`) and
Salesforce CoAct-1 (`coact/operator_agent.py` + `coact/coding_agent.py`):
- Runs a dedicated, tight multi-turn Python/PowerShell coding loop (`budget=6` default)
  with ZERO GUI screenshot/OCR/tab-scan overhead between coding iterations.
- Follows Agent-S3's incremental pattern:
    Step 1: Inspect environment / locate target files / probe URLs
    Step 2: Execute / transform / compute / run tests
    Step 3: Print final verification output -> signal `DONE` (or `FAIL` cleanly)
- Enforces `autogame`'s 3-tier AST safety guardrail (`SAFE / CONFIRM_REQUIRED / BLOCKED`)
  on EVERY generated code block BEFORE execution (never bypasses human approval!).
- Returns a structured `CodeSessionReport` that writes directly to `TaskBlackboard` and
  feeds `SelfEvolver` -> `CodeSkillLibrary` (`Code-as-Skill` distillation).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from ..decision.llm_client import chat
from .actions import RiskLevel
from .codeact import CodeActRunner, audit_code_risk

log = logging.getLogger(__name__)

CODE_AGENT_SYSTEM_PROMPT = r"""你是一个专注于 Windows 本地编程执行的 CodeAgent（借鉴 Agent-S3 & CoAct-1 架构），拥有有限步数预算来高效完成任务。

# 核心规范
1. 每次只输出**一个**可执行代码块（```python ... ``` 或 ```powershell ... ```），或输出 `DONE`（已完成并核验）或 `FAIL`（无法用代码完成，交回 GUI）。
2. 采用高效率推进思路（尽量 1~2 步完成，不要把同一件事拆成多个碎步）：
   - 探测多个镜像站/网址时，在 **1 个脚本**里用短超时（`timeout=6`）批量检测并直接提取结果；
   - 文件移动/Excel 修改可在 **1 个脚本**内完成「读取→修改/移动→回读核验→打印 `ARTIFACT: <绝对路径>`」；
   - 返回 DONE 前确保已在 stdout 打印最终核验结果（如测试汇总、计算值、提取文本或 `ARTIFACT:`）。
3. 严禁硬编码假设路径不存在或跳过报错：看到 stderr 报错栈后，下一轮直接修补代码重试；严禁对 `C:\` 或 `C:\Users` 做全盘递归 `Get-ChildItem -Recurse`（当前工作目录即 `AUTOGAME_WORKDIR`）。
4. 表格/文档修改必须保留原格式：本机 `.venv` 已内置零依赖 `autogame.office_tools`（已自动在 `sys.path` 中，无需安装 `openpyxl`），直接调用：
   - `from autogame.office_tools import read_xlsx_rows, create_xlsx, set_xlsx_cells`
   - `res = set_xlsx_cells(path, {"A11": "=SUM(A1:A10)"}, sheet_name="")`（原地写入公式并自动计算缓存 `<v>` 值，返回 `{"path", "sheet", "updated"}`）
   文本文件使用 UTF-8 编码。
5. 涉及删除文件、卸载软件、修改注册表或外发邮件等敏感操作时，系统会自动拦截交人工确认，不要尝试绕过。
6. Python 脚本中自带 `PARAMS` 字典、`AUTOGAME_WORKDIR` 与 `AUTOGAME_PYTHON` 环境变量，且项目虚拟环境（`.venv`）已自动置顶到 `PATH`（直接运行 `python -m pytest -q --no-cov` 即可，注意未安装 `pytest-timeout`，禁止传 `--timeout=` 参数；若项目含上千用例且任务只要求“运行一次 pytest”，优先运行核心测试套件如 `tests/test_agent.py tests/test_arbiter.py tests/test_atomic.py tests/test_task.py` 或限时 25s 避免空等 90s 超时）；每一步脚本都是独立进程，请写完整可独立运行的代码。

# 输出格式（严格遵守）
<thoughts>
简明分析当前进度与本步思路。
</thoughts>
<answer>
以下四选一：
```python
# 你的 Python 代码
```
或
```powershell
# 你的 PowerShell 代码
```
或
DONE
或
FAIL
</answer>"""


@dataclass
class CodeSessionStep:
    step: int
    thoughts: str
    language: str
    code: str
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    duration_ms: int


@dataclass
class CodeSessionReport:
    task_instruction: str
    completion_reason: str  # DONE | FAIL | BUDGET_EXHAUSTED | CONFIRM_REQUIRED | BLOCKED
    steps_executed: int
    budget: int
    summary: str
    final_code: str = ""
    final_language: str = "python"
    stdout_tail: str = ""
    artifacts: list[str] = field(default_factory=list)
    risk_reason: str = ""
    history: list[CodeSessionStep] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_instruction": self.task_instruction,
            "completion_reason": self.completion_reason,
            "steps_executed": self.steps_executed,
            "budget": self.budget,
            "summary": self.summary,
            "final_code": self.final_code,
            "final_language": self.final_language,
            "stdout_tail": self.stdout_tail[:1200],
            "artifacts": list(self.artifacts),
            "risk_reason": self.risk_reason,
        }


def parse_code_agent_response(raw: str) -> tuple[str, str, str, str]:
    """Parse `<thoughts>` & `<answer>` and extract `(signal, language, code, thoughts)`."""
    text = str(raw or "").strip()
    thoughts = ""
    answer = text
    m_t = re.search(r"<thoughts>(.*?)</thoughts>", text, re.DOTALL | re.IGNORECASE)
    if m_t:
        thoughts = m_t.group(1).strip()
    m_a = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if m_a:
        answer = m_a.group(1).strip()

    ans_upper = re.sub(r"[`*_.\s!！]+", "", answer).upper()
    if ans_upper == "DONE":
        return "DONE", "", "", thoughts
    if ans_upper == "FAIL":
        return "FAIL", "", "", thoughts

    m_py = re.search(r"```python\s*(.*?)```", answer, re.DOTALL | re.IGNORECASE)
    if m_py:
        return "CODE", "python", m_py.group(1).strip(), thoughts
    m_ps = re.search(r"```(?:powershell|ps1)\s*(.*?)```", answer, re.DOTALL | re.IGNORECASE)
    if m_ps:
        return "CODE", "powershell", m_ps.group(1).strip(), thoughts
    m_any = re.search(r"```(?:\w*)\s*(.*?)```", answer, re.DOTALL)
    if m_any:
        return "CODE", "python", m_any.group(1).strip(), thoughts
    return "NONE", "", "", thoughts


def make_code_agent_caller(planner_endpoint: Any) -> Callable[[str, str], str] | None:
    """Create a multi-turn LLM caller backed by the cloud planner endpoint."""
    if (
        planner_endpoint is None
        or not getattr(planner_endpoint, "base_url", "")
        or not getattr(planner_endpoint, "model", "")
        or getattr(planner_endpoint, "provider", "") == "chinese_decision"
    ):
        return None

    def _call(system_prompt: str, user_prompt: str) -> str:
        # CodeAgent returns <thoughts>/<answer> with fenced ```python/```powershell blocks, NOT JSON!
        return chat(planner_endpoint, system_prompt, user_prompt, json_mode=False)

    return _call


class CodeAgentSession:
    """Dedicated multi-turn self-debugging coding agent (Agent-S3 + CoAct-1 pattern)."""

    def __init__(
        self,
        *,
        llm_call: Callable[[str, str], str],
        runner: CodeActRunner | None = None,
        budget: int = 6,
        step_timeout_s: float = 45.0,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.llm_call = llm_call
        self.runner = runner or CodeActRunner()
        self.budget = max(1, min(15, int(budget)))
        self.step_timeout_s = max(5.0, min(120.0, float(step_timeout_s)))
        self.on_event = on_event

    def _emit(self, msg: str) -> None:
        if callable(self.on_event):
            self.on_event(msg)

    def run(
        self,
        instruction: str,
        *,
        environment_context: str = "",
        reference_code: str = "",
        params: dict[str, Any] | None = None,
    ) -> CodeSessionReport:
        """Execute up to `budget` tight coding-and-verification turns without GUI overhead."""
        history: list[CodeSessionStep] = []
        transcript_lines: list[str] = [
            f"【任务指令】\n{instruction}",
            f"【工作目录】{self.runner.workdir}",
        ]
        if environment_context.strip():
            transcript_lines.append(f"【当前桌面与环境上下文】\n{environment_context[:900]}")
        if reference_code.strip():
            transcript_lines.append(f"【历史参考代码技能（可复用或修补）】\n```python\n{reference_code[:900]}\n```")

        artifacts: list[str] = []
        last_ok_code = ""
        last_ok_lang = "python"
        last_stdout = ""
        completion_reason = ""
        risk_reason = ""

        for step_no in range(1, self.budget + 1):
            prompt = "\n\n".join(transcript_lines) + f"\n\n请输出第 {step_no}/{self.budget} 步（若已核验完成请直接返回 DONE）："
            try:
                raw = self.llm_call(CODE_AGENT_SYSTEM_PROMPT, prompt)
            except Exception as exc:  # noqa: BLE001
                completion_reason = "FAIL"
                risk_reason = f"CodeAgent 模型调用失败: {type(exc).__name__}: {str(exc)[:140]}"
                break

            signal, lang, code, thoughts = parse_code_agent_response(raw)
            if signal == "DONE":
                completion_reason = "DONE"
                self._emit(f"[CodeAgent] 第 {step_no} 步核验完成 (DONE)")
                break
            if signal == "FAIL":
                completion_reason = "FAIL"
                self._emit(f"[CodeAgent] 第 {step_no} 步判定需交回 GUI 处理 (FAIL)")
                break
            if signal != "CODE" or not code:
                transcript_lines.append(
                    f"[Step {step_no} 格式纠正] 未检测到代码块或 DONE/FAIL，请严格使用 <answer>```python ... ```</answer> 或 DONE。"
                )
                continue

            # 3-tier AST risk audit BEFORE running anything!
            risk, why = audit_code_risk(code, lang)
            if risk == RiskLevel.BLOCKED:
                completion_reason = "BLOCKED"
                risk_reason = why
                self._emit(f"[CodeAgent] 第 {step_no} 步高危代码被拦截: {why}")
                break
            if risk == RiskLevel.CONFIRM_REQUIRED:
                completion_reason = "CONFIRM_REQUIRED"
                risk_reason = why
                last_ok_code = code
                last_ok_lang = lang
                self._emit(f"[CodeAgent] 第 {step_no} 步含敏感操作需人工确认: {why}")
                break

            res = self.runner.run(code, language=lang, params=params, timeout_s=self.step_timeout_s)
            self._emit(
                f"💻 [CodeAgent {step_no}/{self.budget}] {lang} -> "
                f"{'OK' if res.ok else f'ERR({res.returncode})'} ({res.duration_ms}ms)"
            )
            step_rec = CodeSessionStep(
                step=step_no,
                thoughts=thoughts[:240],
                language=lang,
                code=code,
                ok=res.ok,
                returncode=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
                duration_ms=res.duration_ms,
            )
            history.append(step_rec)
            for art in res.artifacts:
                if art not in artifacts:
                    artifacts.append(art)
            if res.ok:
                last_ok_code = code
                last_ok_lang = lang
                if res.stdout.strip():
                    last_stdout = res.stdout.strip()

            obs_text = res.format_observation(max_chars=1600)
            transcript_lines.append(
                f"### Step {step_no} ({lang})\n```{lang}\n{code[:1200]}\n```\n{obs_text}"
            )
            # Keep transcript bounded over multi-turn sessions
            if len(transcript_lines) > 10:
                transcript_lines = transcript_lines[:2] + transcript_lines[-8:]

        if not completion_reason:
            completion_reason = "BUDGET_EXHAUSTED"

        ok_steps = [s for s in history if s.ok]
        # If CodeAgent ran 2-3 cohesive steps of the same language (e.g. mutate + verify),
        # stitch them into final_code so distilled CodeSkills remain self-contained!
        distilled_code = last_ok_code
        if (
            completion_reason == "DONE"
            and 2 <= len(ok_steps) <= 3
            and len({s.language for s in ok_steps}) == 1
        ):
            combined = "\n\n# --- step ---\n".join(s.code.strip() for s in ok_steps if s.code.strip())
            if len(combined) <= 4000:
                distilled_code = combined
                last_ok_lang = ok_steps[-1].language
        summary_parts = [f"共执行 {len(history)} 步（成功 {len(ok_steps)} 步），结束状态={completion_reason}"]
        if risk_reason:
            summary_parts.append(f"原因={risk_reason}")
        if artifacts:
            summary_parts.append(f"产物={', '.join(artifacts[:4])}")
        if last_stdout:
            first_lines = " | ".join(ln.strip() for ln in last_stdout.splitlines()[:4] if ln.strip())
            summary_parts.append(f"输出={first_lines[:220]}")

        return CodeSessionReport(
            task_instruction=instruction,
            completion_reason=completion_reason,
            steps_executed=len(history),
            budget=self.budget,
            summary="；".join(summary_parts),
            final_code=distilled_code,
            final_language=last_ok_lang,
            stdout_tail=last_stdout[-1500:],
            artifacts=artifacts,
            risk_reason=risk_reason,
            history=history,
        )
