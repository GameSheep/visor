"""OSWorld / OSWorld-V2 style Desktop Environment abstraction, Set-of-Mark observation, and State Evaluator.

Provides three clean primitives missing from ad-hoc GUI loops:
1. `ObservationMode` (`screenshot`, `a11y_tree`, `screenshot_a11y`, `som`) & `DesktopObservation`:
   unifies raw screenshot, UIA accessibility tree, and Set-of-Mark (`#1`, `#2`, ...) visual overlay.
2. `DesktopEnvironment`: reproducible Gym-like `reset() / observe() / step(action) / evaluate(checks)`
   wrapper around any `DesktopDriver` (real Windows driver or `SimDesktop`).
3. `StateEvaluator` & `EvalCheck`: programmatic underlying-system state verification (files,
   spreadsheets via zero-dependency `office_tools`, URLs, windows, stdout) rather than blindly
   trusting an LLM's self-reported `done` message.
"""
from __future__ import annotations

import enum
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .actions import AgentAction
from .uia_inspector import UIAControl, annotate_som_frame
from .verifier import ActionVerifier, VerificationResult


class ObservationMode(str, enum.Enum):
    SCREENSHOT = "screenshot"
    A11Y_TREE = "a11y_tree"
    SCREENSHOT_A11Y = "screenshot_a11y"
    SOM = "som"


@dataclass
class DesktopObservation:
    """Multimodal desktop snapshot following OSWorld's observation-space specification."""

    mode: ObservationMode
    active_window: str = ""
    url: str = ""
    frame: np.ndarray | None = None
    som_frame: np.ndarray | None = None
    a11y_controls: list[UIAControl] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    roi: tuple[int, int, int, int] | None = None
    timestamp: float = field(default_factory=time.time)

    @property
    def visual_frame(self) -> np.ndarray | None:
        """Return Set-of-Mark annotated frame when available in SOM mode, else raw frame."""
        if self.mode == ObservationMode.SOM and self.som_frame is not None:
            return self.som_frame
        return self.frame


@dataclass
class EvalCheck:
    """Single deterministic state assertion (OSWorld-V2 programmatic evaluator)."""

    kind: str  # file_exists | file_not_exists | file_contains | file_regex | xlsx_cell_equals | url_contains | window_contains | result_contains | custom
    target: str = ""
    expected: Any = ""
    sheet: str = ""
    weight: float = 1.0
    name: str = ""
    predicate: Callable[[dict[str, Any]], tuple[bool, str]] | None = None


@dataclass
class EvalCheckResult:
    name: str
    kind: str
    passed: bool
    detail: str
    weight: float = 1.0


@dataclass
class EvalReport:
    """Aggregate programmatic evaluation result."""

    passed: bool
    score: float  # 0.0 .. 1.0 weighted pass ratio
    passed_count: int
    total_count: int
    results: list[EvalCheckResult] = field(default_factory=list)

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        failed = [f"{r.name}: {r.detail}" for r in self.results if not r.passed]
        tail = f" | 失败项: {'；'.join(failed[:3])}" if failed else ""
        return f"[{status}] {self.passed_count}/{self.total_count} (score={self.score:.2f}){tail}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": round(self.score, 4),
            "passed_count": self.passed_count,
            "total_count": self.total_count,
            "results": [
                {"name": r.name, "kind": r.kind, "passed": r.passed, "detail": r.detail, "weight": r.weight}
                for r in self.results
            ],
        }


class StateEvaluator:
    """Programmatic post-task evaluator inspecting real OS/file/app state (OSWorld-V2 paradigm)."""

    @staticmethod
    def evaluate(
        checks: Sequence[EvalCheck],
        *,
        context: dict[str, Any] | None = None,
    ) -> EvalReport:
        ctx = dict(context or {})
        results: list[EvalCheckResult] = []
        total_w = 0.0
        earned_w = 0.0

        for i, chk in enumerate(checks, 1):
            label = chk.name or f"{chk.kind}({chk.target or chk.expected})"
            ok = False
            detail = ""
            try:
                if chk.kind == "file_exists":
                    p = Path(chk.target)
                    ok = p.exists() and p.is_file()
                    detail = f"存在 ({p.stat().st_size}B)" if ok else f"文件不存在: {p}"
                elif chk.kind == "file_not_exists":
                    p = Path(chk.target)
                    ok = not p.exists()
                    detail = "已确认不存在" if ok else f"文件仍存在: {p}"
                elif chk.kind == "file_contains":
                    p = Path(chk.target)
                    if not p.is_file():
                        ok, detail = False, f"文件不存在: {p}"
                    else:
                        txt = p.read_text(encoding="utf-8", errors="ignore")
                        needle = str(chk.expected)
                        ok = needle in txt
                        detail = f"包含「{needle[:30]}」" if ok else f"未包含「{needle[:30]}」"
                elif chk.kind == "file_regex":
                    p = Path(chk.target)
                    if not p.is_file():
                        ok, detail = False, f"文件不存在: {p}"
                    else:
                        txt = p.read_text(encoding="utf-8", errors="ignore")
                        ok = bool(re.search(str(chk.expected), txt, re.MULTILINE))
                        detail = "正则匹配通过" if ok else f"未匹配正则: {chk.expected}"
                elif chk.kind == "xlsx_cell_equals":
                    from ..office_tools import read_xlsx_rows

                    # target format: "<path>::<CELL>" (e.g. "sum_test.xlsx::A11")
                    if "::" not in chk.target:
                        ok, detail = False, "xlsx_cell_equals 需要 target='路径::单元格'（如 sum.xlsx::A11）"
                    else:
                        fpath, cell_ref = chk.target.rsplit("::", 1)
                        m = re.fullmatch(r"([A-Za-z]+)(\d+)", cell_ref.strip())
                        if not m:
                            ok, detail = False, f"非法单元格坐标: {cell_ref}"
                        else:
                            col_str, row_num = m.group(1).upper(), int(m.group(2))
                            col_idx = 0
                            for ch in col_str:
                                col_idx = col_idx * 26 + (ord(ch) - ord("A") + 1)
                            col_idx -= 1
                            _sheet, rows = read_xlsx_rows(fpath, sheet_name=chk.sheet)
                            actual = (
                                rows[row_num - 1][col_idx]
                                if 1 <= row_num <= len(rows) and 0 <= col_idx < len(rows[row_num - 1])
                                else None
                            )
                            ok = str(actual).strip() == str(chk.expected).strip()
                            if not ok:
                                try:
                                    ok = abs(float(actual) - float(chk.expected)) < 1e-6
                                except (TypeError, ValueError):
                                    pass
                            detail = f"{cell_ref}={actual} (期望 {chk.expected})"
                elif chk.kind == "url_contains":
                    cur_url = str(ctx.get("url") or "")
                    needle = str(chk.expected or chk.target)
                    ok = needle.casefold() in cur_url.casefold()
                    detail = f"URL={cur_url[:80]}"
                elif chk.kind == "window_contains":
                    win = str(ctx.get("active_window") or "")
                    needle = str(chk.expected or chk.target)
                    ok = needle.casefold() in win.casefold()
                    detail = f"active_window={win[:60]}"
                elif chk.kind == "result_contains":
                    res_txt = str(ctx.get("result") or "")
                    needle = str(chk.expected or chk.target)
                    ok = needle.casefold() in res_txt.casefold()
                    detail = f"result 命中「{needle[:30]}」" if ok else f"result 未包含「{needle[:30]}」"
                elif chk.kind == "custom" and callable(chk.predicate):
                    ok, detail = chk.predicate(ctx)
                else:
                    ok, detail = False, f"未知校验类型: {chk.kind}"
            except Exception as exc:  # noqa: BLE001
                ok, detail = False, f"校验异常: {type(exc).__name__}: {exc}"

            w = max(0.0, float(chk.weight))
            total_w += w
            if ok:
                earned_w += w
            results.append(EvalCheckResult(name=label, kind=chk.kind, passed=ok, detail=detail, weight=w))

        passed_n = sum(1 for r in results if r.passed)
        total_n = len(results)
        score = (earned_w / total_w) if total_w > 0 else (1.0 if total_n == 0 else 0.0)
        return EvalReport(
            passed=(passed_n == total_n),
            score=score,
            passed_count=passed_n,
            total_count=total_n,
            results=results,
        )


def driver_cached_controls(driver: Any) -> list[UIAControl]:
    """Safely fetch the latest cached UIA controls from a WindowsDesktopDriver (zero extra IPC)."""
    insp = getattr(driver, "_control_inspector", None)
    if insp is None:
        return []
    cache = getattr(insp, "_cache", None)
    if isinstance(cache, tuple) and len(cache) >= 3 and isinstance(cache[2], list):
        return list(cache[2])
    return []


class DesktopEnvironment:
    """Gym-like OSWorld environment wrapper over `DesktopDriver` + `ActionVerifier` + `StateEvaluator`."""

    def __init__(
        self,
        driver: Any,
        *,
        mode: ObservationMode = ObservationMode.SCREENSHOT_A11Y,
        verifier: ActionVerifier | None = None,
    ) -> None:
        self.driver = driver
        self.mode = mode
        self.verifier = verifier or ActionVerifier()
        self.goal: str = ""
        self.step_count: int = 0
        self.last_observation: DesktopObservation | None = None

    def reset(self, goal: str = "", *, mode: ObservationMode | None = None) -> DesktopObservation:
        self.goal = str(goal or "")
        self.step_count = 0
        if mode is not None:
            self.mode = mode
        if hasattr(self.driver, "reset_timings"):
            self.driver.reset_timings()
        obs = self.observe()
        self.last_observation = obs
        return obs

    def observe(self, *, mode: ObservationMode | None = None) -> DesktopObservation:
        use_mode = mode or self.mode
        need_frame = use_mode in (ObservationMode.SCREENSHOT, ObservationMode.SCREENSHOT_A11Y, ObservationMode.SOM)
        need_a11y = use_mode in (ObservationMode.A11Y_TREE, ObservationMode.SCREENSHOT_A11Y, ObservationMode.SOM)

        frame = self.driver.screenshot() if need_frame else None
        obs_lines = self.driver.observe_elements() if need_a11y else []
        state = self.driver.state() if hasattr(self.driver, "state") else {}
        win = self.driver.active_window() if hasattr(self.driver, "active_window") else str(state.get("active_window") or "")
        roi = self.driver.foreground_rect() if hasattr(self.driver, "foreground_rect") else None
        controls = driver_cached_controls(self.driver) if need_a11y else []
        som_frame = annotate_som_frame(frame, controls) if (use_mode == ObservationMode.SOM and frame is not None and controls) else None

        snap = DesktopObservation(
            mode=use_mode,
            active_window=win,
            url=str(state.get("url") or ""),
            frame=frame,
            som_frame=som_frame,
            a11y_controls=controls,
            observations=list(obs_lines),
            state=dict(state),
            roi=roi,
        )
        self.last_observation = snap
        return snap

    def step(
        self,
        action: AgentAction,
        *,
        secret_value: str | None = None,
    ) -> tuple[DesktopObservation, float, bool, dict[str, Any]]:
        """Execute one structured action and return `(next_obs, reward, done, info)`."""
        self.step_count += 1
        before = self.last_observation or self.observe()
        if action.action in ("done", "ask_human"):
            return before, (1.0 if action.action == "done" else 0.0), True, {
                "verification": VerificationResult(passed=True, reason="终态动作", similarity=1.0),
                "exec_note": action.result or action.question,
                "status": action.action,
            }

        ok_exec, exec_note = self.driver.execute(action, secret_value=secret_value)
        after = self.observe()
        ver = self.verifier.verify(
            action,
            before.frame,
            after.frame,
            before_state=before.state,
            after_state=after.state,
            timed_out=(action.action == "wait_until" and not ok_exec),
            ok_exec=ok_exec,
            exec_note=exec_note,
        )
        reward = 0.2 if ver.passed else -0.25
        return after, reward, False, {
            "ok_exec": ok_exec,
            "exec_note": exec_note,
            "verification": ver,
            "step": self.step_count,
        }

    def evaluate(self, checks: Sequence[EvalCheck], *, result_text: str = "") -> EvalReport:
        cur = self.last_observation or self.observe()
        return StateEvaluator.evaluate(
            checks,
            context={
                "active_window": cur.active_window,
                "url": cur.url,
                "state": cur.state,
                "result": result_text,
                "steps": self.step_count,
            },
        )
