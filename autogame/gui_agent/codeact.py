"""CodeAct (Code-as-Action) sandbox runner, AST risk auditor, and Code-as-Skill library.

Synthesizes four core research paradigms into `autogame.gui_agent`:
1. CodeAct / Code-as-Agent-Harness:
   - Execute short Python/PowerShell scripts as first-class actions with structured
     stdout/stderr/returncode/traceback feedback instead of fragile multi-turn GUI clicks.
2. Code-as-Skill (SoK: Agentic Skills, arXiv:2602.20867):
   - Dynamically explore via `code_act` -> verify -> distill into reusable parameterized
     Python code-skills on disk (`code_skills/<name>.py` + `<name>.json`) -> 0-LLM reuse
     on future matching tasks -> traceback-driven auto-repair & version bump on failure.
3. OSWorld-MCP / WindowsWorld Hybrid Execution:
   - Seamless coexistence with GUI actions (`click_element`, `type_text`, `launch`, etc.)
     plus deterministic exit-code & checkpoint verification.
4. Cline / Observer AI Local Guardrails:
   - 3-tier AST + regex risk auditing (SAFE / CONFIRM_REQUIRED / BLOCKED),
     wall-clock timeout, secret redaction in logs, and zero silent destructive ops.
"""
from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .actions import RiskLevel

CodeLanguage = Literal["python", "powershell"]

# ---------------------------------------------------------------- Secret Redaction

_SECRET_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "sk-***REDACTED***"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"), "gh_***REDACTED***"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{25,}\b"), "AIza***REDACTED***"),
    (re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{12,}['\"]?"), r"\1=***REDACTED***"),
)


def redact_secrets(text: str) -> str:
    """Redact accidental secret/API-key patterns from CodeAct stdout/stderr before logging or LLM feedback."""
    out = str(text or "")
    for pat, repl in _SECRET_REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


# ---------------------------------------------------------------- 3-Tier AST + Regex Risk Auditor

_BLOCKED_CODE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bformat\s+[a-z]:|\b(?:Format-Volume|Clear-Disk)\b", re.IGNORECASE), "禁止磁盘格式化或清空命令"),
    (re.compile(r"\bdiskpart\b", re.IGNORECASE), "禁止 diskpart 分区操作"),
    (re.compile(r"\bbcdedit\b", re.IGNORECASE), "禁止修改系统引导配置"),
    (re.compile(r"\bvssadmin\s+delete\s+shadows\b", re.IGNORECASE), "禁止删除卷影副本"),
    (re.compile(r"\breg\s+delete\s+hklm\b", re.IGNORECASE), "禁止删除 HKLM 注册表"),
    (re.compile(r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(/|~|\.\.|c:\\windows|c:/windows)", re.IGNORECASE), "禁止高危递归删除系统目录"),
    (re.compile(r"(?:rmtree|Remove-Item)[^\n]{0,80}(?:c:\\\\?windows|c:/windows|program files|system32)", re.IGNORECASE), "禁止删除系统核心目录"),
    (re.compile(r"\b(?:shutdown|Stop-Computer|Restart-Computer)\b", re.IGNORECASE), "禁止关机或重启系统"),
    (re.compile(r"(?:vault\.enc|vault\.key|config\.runtime\.yaml|\.ssh[/\\]id_|Login Data|CredRead)", re.IGNORECASE), "禁止访问凭据库或私钥文件"),
    (re.compile(r"(?:-EncodedCommand|-enc\s+[A-Za-z0-9+/=]{16,}|Set-ExecutionPolicy\s+Bypass)", re.IGNORECASE), "禁止混淆或绕过执行策略"),
    (re.compile(r"\b(?:eval|exec)\s*\([^)]*base64", re.IGNORECASE), "禁止执行 base64 混淆代码"),
    (re.compile(r"\bVirtualAlloc\b|\bCreateRemoteThread\b", re.IGNORECASE), "禁止底层内存注入调用"),
)

_CONFIRM_CODE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:Remove-Item|del\s+/|rmdir|rd\s+/s)\b", re.IGNORECASE), "脚本包含文件/目录删除操作"),
    (re.compile(r"\b(?:taskkill|Stop-Process)\b", re.IGNORECASE), "脚本包含强制结束进程操作"),
    (re.compile(r"\b(?:reg\s+add|reg\s+delete|Set-ItemProperty\s+.*HK(?:LM|CU)|netsh\b|sc\s+config)\b", re.IGNORECASE), "脚本包含系统设置或注册表修改"),
    (re.compile(r"\b(?:pip\s+install|pip\s+uninstall|winget\s+install|choco\s+install)\b", re.IGNORECASE), "脚本包含软件包安装/卸载"),
    (re.compile(r"\b(?:Send-MailMessage|smtplib)\b", re.IGNORECASE), "脚本包含外部邮件发送操作"),
)

_PYTHON_CONFIRM_CALLS: dict[str, str] = {
    "os.remove": "删除文件 (os.remove)",
    "os.unlink": "删除文件 (os.unlink)",
    "os.rmdir": "删除目录 (os.rmdir)",
    "os.removedirs": "递归删除目录 (os.removedirs)",
    "os.kill": "终止系统进程 (os.kill)",
    "shutil.rmtree": "递归删除目录 (shutil.rmtree)",
    "send2trash.send2trash": "删除文件到回收站",
    "winreg.SetValue": "修改 Windows 注册表",
    "winreg.SetValueEx": "修改 Windows 注册表",
    "winreg.DeleteKey": "删除 Windows 注册表项",
    "winreg.DeleteValue": "删除 Windows 注册表值",
}

_PYTHON_CONFIRM_METHODS: dict[str, str] = {
    "unlink": "删除文件 (Path.unlink)",
    "rmdir": "删除目录 (Path.rmdir)",
}

_PYTHON_BLOCKED_CALLS: dict[str, str] = {
    "eval": "动态 eval 执行",
    "exec": "动态 exec 执行",
}


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def audit_code_risk(code: str, language: str = "python") -> tuple[RiskLevel, str]:
    """Static AST + regex 3-tier risk audit for CodeAct snippets (SAFE / CONFIRM_REQUIRED / BLOCKED)."""
    src = str(code or "").strip()
    if not src:
        return RiskLevel.BLOCKED, "空代码脚本不可执行"
    if len(src) > 12000:
        return RiskLevel.CONFIRM_REQUIRED, f"代码过长（{len(src)} 字符），需人工确认后再执行"

    for pat, why in _BLOCKED_CODE_PATTERNS:
        if pat.search(src):
            return RiskLevel.BLOCKED, f"高危代码拦截：{why}"

    lang = (language or "python").strip().casefold()
    if lang == "python":
        try:
            tree = ast.parse(src)
        except SyntaxError:
            # Syntax error is not a security bypass; let runner report traceback cleanly for LLM self-repair
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in ("smtplib",):
                            return RiskLevel.CONFIRM_REQUIRED, f"脚本导入外发敏感模块 {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    if (node.module or "") in ("smtplib",):
                        return RiskLevel.CONFIRM_REQUIRED, f"脚本导入外发敏感模块 {node.module}"
                elif isinstance(node, ast.Call):
                    full = _dotted_name(node.func)
                    attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""
                    if full in _PYTHON_BLOCKED_CALLS:
                        # Allow simple literal eval only if not obfuscated; block dynamic eval/exec by default
                        return RiskLevel.BLOCKED, f"高危代码拦截：禁止使用 {_PYTHON_BLOCKED_CALLS[full]}"
                    if full in _PYTHON_CONFIRM_CALLS:
                        return RiskLevel.CONFIRM_REQUIRED, f"脚本包含敏感操作：{_PYTHON_CONFIRM_CALLS[full]}"
                    if attr in _PYTHON_CONFIRM_METHODS:
                        return RiskLevel.CONFIRM_REQUIRED, f"脚本包含敏感操作：{_PYTHON_CONFIRM_METHODS[attr]}"
                    # Check subprocess / os.popen calls containing destructive CLI commands
                    if full in (
                        "os.system",
                        "os.popen",
                        "subprocess.run",
                        "subprocess.Popen",
                        "subprocess.check_output",
                        "subprocess.call",
                        "subprocess.check_call",
                    ):
                        arg_txt = " ".join(
                            c.value for c in ast.walk(node)
                            if isinstance(c, ast.Constant) and isinstance(c.value, str)
                        )
                        for pat, why in _BLOCKED_CODE_PATTERNS:
                            if pat.search(arg_txt):
                                return RiskLevel.BLOCKED, f"子进程高危命令拦截：{why}"
                        for pat, why in _CONFIRM_CODE_PATTERNS:
                            if pat.search(arg_txt):
                                return RiskLevel.CONFIRM_REQUIRED, f"子进程包含敏感命令：{why}"
        else:
            # SyntaxError fallback: conservatively apply shell confirm patterns on raw source
            for pat, why in _CONFIRM_CODE_PATTERNS:
                if pat.search(src):
                    return RiskLevel.CONFIRM_REQUIRED, why
    else:
        for pat, why in _CONFIRM_CODE_PATTERNS:
            if pat.search(src):
                return RiskLevel.CONFIRM_REQUIRED, why

    return RiskLevel.SAFE, ""


# ---------------------------------------------------------------- Controlled CodeAct Runner

@dataclass
class CodeActResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    duration_ms: int
    language: str = "python"
    timed_out: bool = False
    error_summary: str = ""
    artifacts: list[str] = field(default_factory=list)

    def format_observation(self, max_chars: int = 2400) -> str:
        """Render concise, actionable observation for the next agent step (or LLM self-repair)."""
        if self.ok:
            body = self.stdout.strip() or "(脚本正常退出，无标准输出)"
            header = f"【CodeAct({self.language}) 执行成功 | {self.duration_ms}ms】"
            if self.artifacts:
                header += f" 产物: {', '.join(self.artifacts[:5])}"
            return f"{header}\n{body[:max_chars]}"
        err = self.error_summary or self.stderr.strip() or f"exit_code={self.returncode}"
        parts = [f"【CodeAct({self.language}) 执行失败 | exit={self.returncode} | {self.duration_ms}ms】"]
        if self.timed_out:
            parts.append("原因: 执行超时，请缩小扫描范围或增加超时控制")
        parts.append(f"错误定位:\n{err[:1400]}")
        if self.stdout.strip():
            parts.append(f"已有输出:\n{self.stdout.strip()[:600]}")
        return "\n".join(parts)[:max_chars]


def _extract_error_summary(stderr: str) -> str:
    """Distill Python/PowerShell traceback to the failing line + exception for 1-shot LLM repair."""
    lines = [ln.rstrip() for ln in str(stderr or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    if any("Traceback (most recent call last)" in ln for ln in lines):
        # Keep the last file/line frame and final exception line
        return "\n".join(lines[-6:])
    return "\n".join(lines[:6])


def _extract_artifacts(stdout: str) -> list[str]:
    """Detect `ARTIFACT: <path>` markers emitted by scripts for process-aware verification."""
    out: list[str] = []
    for ln in str(stdout or "").splitlines():
        m = re.match(r"^\s*ARTIFACT:\s*(.+)$", ln.strip(), re.IGNORECASE)
        if m:
            out.append(m.group(1).strip())
    return out


class CodeActRunner:
    """Controlled subprocess executor for Python & PowerShell CodeAct scripts."""

    def __init__(
        self,
        *,
        workdir: str | Path | None = None,
        python_exe: str | None = None,
        default_timeout_s: float = 20.0,
        max_timeout_s: float = 120.0,
        max_stdout_chars: int = 4000,
        max_stderr_chars: int = 2000,
    ) -> None:
        self.workdir = Path(workdir).resolve() if workdir else Path.cwd().resolve()
        self.python_exe = python_exe or sys.executable
        self.default_timeout_s = float(default_timeout_s)
        self.max_timeout_s = float(max_timeout_s)
        self.max_stdout_chars = int(max_stdout_chars)
        self.max_stderr_chars = int(max_stderr_chars)

    def run(
        self,
        code: str,
        *,
        language: str = "python",
        params: dict[str, Any] | None = None,
        timeout_s: float | None = None,
        allow_confirm_level: bool = False,
    ) -> CodeActResult:
        """Audit and execute a CodeAct snippet inside a bounded subprocess."""
        lang = (language or "python").strip().casefold()
        if lang not in ("python", "powershell"):
            return CodeActResult(
                ok=False, returncode=-2, stdout="", stderr=f"不支持的脚本语言: {language}",
                duration_ms=0, language=lang, error_summary=f"仅支持 python 或 powershell，收到 {language}",
            )

        risk, why = audit_code_risk(code, lang)
        if risk == RiskLevel.BLOCKED or (risk == RiskLevel.CONFIRM_REQUIRED and not allow_confirm_level):
            return CodeActResult(
                ok=False, returncode=-3, stdout="", stderr=why, duration_ms=0,
                language=lang, error_summary=f"[{risk.value}] {why}",
            )

        budget = min(self.max_timeout_s, max(1.0, float(timeout_s or self.default_timeout_s)))
        env = dict(os.environ)
        py_path = Path(self.python_exe).resolve()
        py_dir = str(py_path.parent)
        cur_path = env.get("PATH", "")
        if py_dir and not cur_path.casefold().startswith(py_dir.casefold()):
            env["PATH"] = f"{py_dir}{os.pathsep}{cur_path}" if cur_path else py_dir
        env["AUTOGAME_PYTHON"] = str(py_path)
        if py_path.parent.name.casefold() in ("scripts", "bin") and (py_path.parent.parent / "pyvenv.cfg").exists():
            env["VIRTUAL_ENV"] = str(py_path.parent.parent)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["AUTOGAME_WORKDIR"] = str(self.workdir)
        project_root = str(Path(__file__).resolve().parents[2])
        cur_pypath = env.get("PYTHONPATH", "")
        py_entries = [str(self.workdir), project_root]
        for entry in reversed(py_entries):
            if entry and entry.casefold() not in cur_pypath.casefold():
                cur_pypath = f"{entry}{os.pathsep}{cur_pypath}" if cur_pypath else entry
        env["PYTHONPATH"] = cur_pypath
        env["AUTOGAME_PARAMS_JSON"] = json.dumps(params or {}, ensure_ascii=False)

        suffix = ".py" if lang == "python" else ".ps1"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        t0 = time.perf_counter()
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=suffix, prefix="autogame_codeact_", encoding="utf-8", delete=False
            ) as fh:
                if lang == "python":
                    # Inject convenient PARAMS dict, workdir/repo sys.path, & UTF-8 stdout setup
                    fh.write(
                        "import json as _ag_json, os as _ag_os, sys as _ag_sys\n"
                        "for _ag_p in (_ag_os.environ.get('AUTOGAME_WORKDIR', ''),):\n"
                        "    if _ag_p and _ag_p not in _ag_sys.path:\n"
                        "        _ag_sys.path.insert(0, _ag_p)\n"
                        "if hasattr(_ag_sys.stdout, 'reconfigure'):\n"
                        "    try: _ag_sys.stdout.reconfigure(encoding='utf-8', errors='replace')\n"
                        "    except Exception: pass\n"
                        "PARAMS = _ag_json.loads(_ag_os.environ.get('AUTOGAME_PARAMS_JSON', '{}'))\n"
                    )
                else:
                    fh.write("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n")
                fh.write(code)
                fh.write("\n")
                tmp_path = Path(fh.name)

            if lang == "python":
                cmd = [self.python_exe, "-u", str(tmp_path)]
            else:
                cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", f"& {{ {code} }}"]

            proc = subprocess.run(
                cmd,
                cwd=str(self.workdir),
                env=env,
                capture_output=True,
                timeout=budget,
                creationflags=creationflags,
            )
            dur = int((time.perf_counter() - t0) * 1000)
            stdout = redact_secrets((proc.stdout or b"").decode("utf-8", errors="replace"))[: self.max_stdout_chars]
            stderr = redact_secrets((proc.stderr or b"").decode("utf-8", errors="replace"))[: self.max_stderr_chars]
            ok = proc.returncode == 0
            err_sum = ""
            # PowerShell often exits 0 on non-terminating errors (e.g. missing .\venv path inside Start-Job)
            # or when piping `cmd 2>&1 | Select-Object ...; Write-Output "EXIT=$LASTEXITCODE"`.
            m_inner_exit = re.search(r"(?m)^\s*(?:EXIT|EXITCODE)\s*=\s*([1-9]\d*)\s*$", stdout)
            if ok and lang == "powershell" and not stdout.strip():
                if stderr.strip():
                    ok = False
                    err_sum = _extract_error_summary(stderr)
                elif re.search(r"\b(?:pytest|unittest|write-output|write-host|echo|python)\b", code, re.IGNORECASE):
                    ok = False
                    err_sum = "PowerShell 脚本退出码为 0 但无任何标准输出（请检查 .venv 路径拼写，避免 Start-Job 吞掉错误流）"
            elif ok and m_inner_exit:
                ok = False
                err_lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()][-6:]
                err_sum = f"子命令返回非零退出码 EXIT={m_inner_exit.group(1)}:\n" + "\n".join(err_lines)
            elif ok and re.search(r"(?:unrecognized arguments:|ERROR:\s*usage:|DIR_NOT_FOUND)", stdout):
                ok = False
                err_lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()][-6:]
                err_sum = "命令参数或路径错误:\n" + "\n".join(err_lines)
            elif ok and re.fullmatch(r"\s*[A-Z_]{2,16}\s*=\s*", stdout):
                ok = False
                err_sum = f"脚本仅输出空占位值 ({stdout.strip()})，未找到目标目录或未产生有效结果"
            elif not ok:
                err_sum = _extract_error_summary(stderr)
            return CodeActResult(
                ok=ok,
                returncode=int(proc.returncode),
                stdout=stdout,
                stderr=stderr,
                duration_ms=dur,
                language=lang,
                error_summary=err_sum,
                artifacts=_extract_artifacts(stdout),
            )
        except subprocess.TimeoutExpired as exc:
            dur = int((time.perf_counter() - t0) * 1000)
            out_b = exc.stdout if isinstance(exc.stdout, bytes) else (exc.stdout or "").encode("utf-8", "replace")
            err_b = exc.stderr if isinstance(exc.stderr, bytes) else (exc.stderr or "").encode("utf-8", "replace")
            return CodeActResult(
                ok=False,
                returncode=-1,
                stdout=redact_secrets(out_b.decode("utf-8", errors="replace"))[: self.max_stdout_chars],
                stderr=redact_secrets(err_b.decode("utf-8", errors="replace"))[: self.max_stderr_chars],
                duration_ms=dur,
                language=lang,
                timed_out=True,
                error_summary=f"脚本运行超过 {budget:.1f}s 超时中断",
            )
        except Exception as exc:  # noqa: BLE001
            dur = int((time.perf_counter() - t0) * 1000)
            return CodeActResult(
                ok=False,
                returncode=-1,
                stdout="",
                stderr=f"{type(exc).__name__}: {exc}",
                duration_ms=dur,
                language=lang,
                error_summary=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass


# ---------------------------------------------------------------- Code-as-Skill Library

class CodeSkillCard(BaseModel):
    """Metadata for a distilled, executable Code-as-Skill asset (`<name>.py` + `<name>.json`)."""

    name: str
    description: str
    triggers: list[str] = Field(default_factory=list)
    language: CodeLanguage = "python"
    params_schema: dict[str, str] = Field(default_factory=dict)
    assertions: list[str] = Field(default_factory=list)
    risk: str = RiskLevel.SAFE.value
    status: Literal["draft", "active"] = "draft"
    version: int = 1
    uses: int = 0
    successes: int = 1
    failures: int = 0
    last_error: str = ""
    code_hash: str = ""
    source_task_id: str = ""
    created: str = Field(default_factory=lambda: dt.date.today().isoformat())
    updated: str = Field(default_factory=lambda: dt.date.today().isoformat())


def _tokenize_zh_en(text: str) -> set[str]:
    low = str(text or "").casefold()
    toks = set(re.findall(r"[a-z0-9_]{2,}", low))
    cjk = re.findall(r"[\u4e00-\u9fff]", low)
    toks.update(cjk)
    for i in range(len(cjk) - 1):
        toks.add(cjk[i] + cjk[i + 1])
    return toks


def _score_code_skill(goal: str, card: CodeSkillCard) -> float:
    from .skills import _GENERIC_TRIGGER_STOPS, _semantic_tokens

    low = str(goal or "").casefold()
    trig = 0.0
    for t in card.triggers:
        tl = str(t or "").strip().casefold()
        if tl and tl not in _GENERIC_TRIGGER_STOPS and tl in low:
            trig += 0.32 if len(tl) >= 2 else 0.18
    gt = _tokenize_zh_en(goal)
    st = _tokenize_zh_en(" ".join([card.description, *card.triggers]))
    overlap = len(gt & st) / max(1, len(st))
    # Require non-zero semantic overlap so generic words never hijack unrelated goals
    g_sem = _semantic_tokens(goal)
    c_sem = _semantic_tokens(card.description)
    if c_sem and (len(g_sem & c_sem) / max(1, len(c_sem))) < 0.25:
        return 0.0
    return round(min(1.0, trig + 0.65 * overlap), 4)


def _safe_slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]", "_", str(name or "").strip()).strip("_")
    return s[:64] or "code_skill"


class CodeSkillLibrary:
    """Disk-backed Code-as-Skill store supporting distillation, matching, promotion, and auto-repair."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _meta_path(self, name: str) -> Path:
        return self.directory / f"{_safe_slug(name)}.json"

    def _code_path(self, name: str, language: str = "python") -> Path:
        ext = ".ps1" if (language or "").casefold() == "powershell" else ".py"
        return self.directory / f"{_safe_slug(name)}{ext}"

    def save(self, card: CodeSkillCard, code: str) -> tuple[Path, Path]:
        risk, _ = audit_code_risk(code, card.language)
        card.risk = risk.value
        if risk != RiskLevel.SAFE:
            # Non-SAFE scripts can NEVER be auto-activated without human approval
            card.status = "draft"
        card.code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
        card.updated = dt.date.today().isoformat()
        cpath = self._code_path(card.name, card.language)
        mpath = self._meta_path(card.name)
        cpath.write_text(code.rstrip() + "\n", encoding="utf-8")
        mpath.write_text(json.dumps(card.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return mpath, cpath

    def get(self, name: str) -> tuple[CodeSkillCard, str] | None:
        mp = self._meta_path(name)
        if not mp.exists():
            return None
        try:
            card = CodeSkillCard(**json.loads(mp.read_text(encoding="utf-8")))
            cp = self._code_path(card.name, card.language)
            code = cp.read_text(encoding="utf-8") if cp.exists() else ""
            return card, code
        except Exception:  # noqa: BLE001
            return None

    def list_all(self, *, include_drafts: bool = True) -> list[CodeSkillCard]:
        out: list[CodeSkillCard] = []
        for mp in sorted(self.directory.glob("*.json")):
            try:
                card = CodeSkillCard(**json.loads(mp.read_text(encoding="utf-8")))
                if include_drafts or card.status == "active":
                    out.append(card)
            except Exception:  # noqa: BLE001
                continue
        return out

    def match(
        self,
        goal: str,
        *,
        threshold: float = 0.55,
        include_drafts: bool = False,
    ) -> list[tuple[CodeSkillCard, str, float]]:
        """Find matching executable Code-Skills sorted by relevance."""
        scored: list[tuple[CodeSkillCard, str, float]] = []
        for card in self.list_all(include_drafts=include_drafts):
            if card.risk != RiskLevel.SAFE.value:
                continue
            sc = _score_code_skill(goal, card)
            if sc >= threshold:
                loaded = self.get(card.name)
                if loaded and loaded[1].strip():
                    scored.append((loaded[0], loaded[1], sc))
        scored.sort(key=lambda item: (item[0].status == "active", item[2], item[0].successes), reverse=True)
        return scored

    def distill_from_run(
        self,
        *,
        name: str,
        goal: str,
        code: str,
        language: CodeLanguage = "python",
        task_id: str = "",
        auto_promote_runs: int = 2,
        params_schema: dict[str, str] | None = None,
    ) -> tuple[CodeSkillCard, bool]:
        """Save or evolve a verified CodeAct script into a reusable Code-Skill.

        Returns `(card, promoted_now)`.
        """
        from .skills import extract_skill_triggers

        risk, _ = audit_code_risk(code, language)
        slug = _safe_slug(name)
        existing = self.get(slug)
        triggers = extract_skill_triggers(goal, limit=8)
        promoted_now = False
        if existing is not None:
            card, old_code = existing
            card.successes += 1
            card.last_error = ""
            if code.strip() != old_code.strip():
                card.version += 1
            if risk == RiskLevel.SAFE and card.status == "draft" and card.successes >= max(1, auto_promote_runs):
                card.status = "active"
                promoted_now = True
            self.save(card, code)
            return card, promoted_now

        status: Literal["draft", "active"] = (
            "active" if (risk == RiskLevel.SAFE and auto_promote_runs <= 1) else "draft"
        )
        promoted_now = status == "active"
        card = CodeSkillCard(
            name=slug,
            description=goal[:100],
            triggers=triggers,
            language=language,
            params_schema=params_schema or {},
            risk=risk.value,
            status=status,
            version=1,
            uses=0,
            successes=1,
            source_task_id=task_id,
        )
        self.save(card, code)
        return card, promoted_now

    def record_execution(self, name: str, *, ok: bool, error: str = "") -> None:
        loaded = self.get(name)
        if loaded is None:
            return
        card, code = loaded
        card.uses += 1
        if ok:
            card.successes += 1
            card.last_error = ""
        else:
            card.failures += 1
            card.last_error = str(error or "")[:240]
            # Demote flaky active skill back to draft after repeated failures so LLM can repair it
            if card.failures >= 3 and card.status == "active":
                card.status = "draft"
        self.save(card, code)

    def repair_skill(self, name: str, new_code: str, *, language: CodeLanguage | None = None) -> CodeSkillCard | None:
        """Replace a broken Code-Skill's code with a repaired verified version and bump version."""
        loaded = self.get(name)
        if loaded is None:
            return None
        card, _old = loaded
        if language:
            card.language = language
        risk, _ = audit_code_risk(new_code, card.language)
        card.version += 1
        card.successes += 1
        card.failures = 0
        card.last_error = ""
        if risk == RiskLevel.SAFE:
            card.status = "active"
        self.save(card, new_code)
        return card


def should_prefer_codeact(goal: str) -> tuple[bool, str]:
    """Heuristic OSWorld-MCP hybrid gate: detect when CodeAct is faster & more reliable than pure GUI clicking."""
    g = str(goal or "").strip()
    low = g.casefold()
    # Live visual / messaging / scroll / video / browser-tab tasks stay GUI-first
    if any(k in low for k in ("qq群", "微信", "wechat", "nodeseek", "知乎", "bilibili", "b站", "淘宝", "京东", "打游戏", "刷图", "血蓝", "ctrl+f")):
        return False, ""
    if any(k in low for k in ("pytest", "unittest", "运行测试", "跑测试", "命令行", "终端", "python脚本", "脚本")):
        return True, "开发/命令行测试任务适合 CodeAct 直接执行并校验退出码"
    if any(k in low for k in ("镜像站", "备用站点", "接口", "api", "抓取", "批量下载", "uv安装教程")):
        return True, "多站点探测/回退检索适合 CodeAct 用 Python HTTP 探测并提取结果"
    if any(k in low for k in ("excel", ".xlsx", ".csv", "求和", "单元格", "a1到a10")):
        return True, "表格计算/写入适合 CodeAct 用 Python 精确处理，零错算"
    if any(k in low for k in ("移动到", "归档文件夹", "批量重命名", "30天前", "整理文件夹", "保存到桌面为")):
        return True, "本地文件读写/移动/归档适合 CodeAct 精确操作并校验产物"
    return False, ""
