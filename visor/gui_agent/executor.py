"""GUI Agent executor loop, safety monitor, and emergency/human-takeover controls."""
from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
import inspect
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

from ..instinct import InstinctLayer, InstinctSignal
from .actions import AgentAction, CredentialVault, RiskLevel, classify_risk, route_confidence
from .blackboard import TaskBlackboard
from .checkpoint import TaskCheckpointer
from .code_agent import CodeAgentSession
from .codeact import CodeActRunner, CodeSkillLibrary, should_prefer_codeact
from .completion_judge import (
    JudgeVerdict,
    decompose_goal_requirements,
    deterministic_completion_audit,
)
from .control_monitor import MonitorDecision, TrajectoryControlMonitor
from .environment import EvalCheck, StateEvaluator, driver_cached_controls
from .ime import preserve_ime_mode
from .locator import ElementResolver
from .logger import TaskLogger, TaskReplayer
from .memory import BoundedMemory, EpisodicMemory
from .prompt import build_decision_context, encode_screenshot_b64
from .reflection import fast_reflect
from .router import SubStep, analyze_complexity
from .skills import SkillLibrary, extract_skill_triggers
from .uia_inspector import annotate_som_frame
from .verifier import ActionVerifier, VerificationResult


_HEADLESS_DIRECT_ACTIONS: frozenset[str] = frozenset({
    "system_info",
    "office_tool",
    "web_search",
    "code_act",
    "call_code_agent",
    "game_hud",
    "load_skill",
})


def _invoke_maybe_async(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke either a sync function or an `async def` coroutine function seamlessly."""
    res = fn(*args, **kwargs)
    if inspect.isawaitable(res):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(res)
        # Running inside an active event loop -> execute coroutine in a dedicated worker thread
        with ThreadPoolExecutor(max_workers=1) as _ex:
            return _ex.submit(asyncio.run, res).result()
    return res


def _ensure_ctx_screenshot(ctx: dict[str, Any]) -> dict[str, Any]:
    """Lazily populate ROI JPEG `screenshot_b64` (~10ms) ONLY right before calling cloud deepseek_decide."""
    if ctx.get("screenshot_b64") or ctx.get("_frame") is None:
        return ctx
    out = dict(ctx)
    out["screenshot_b64"] = encode_screenshot_b64(out["_frame"], roi=out.get("_roi"))
    return out


class DesktopDriver(Protocol):
    """Abstract OS/UI driver so execution is deterministic and testable."""

    def active_window(self) -> str: ...
    def screenshot(self) -> np.ndarray | None: ...
    def observe_elements(self) -> list[str]: ...
    def state(self) -> dict[str, Any]: ...
    def execute(self, action: AgentAction, *, secret_value: str | None = None) -> tuple[bool, str]: ...
    def release_all(self) -> None: ...
    def cursor_pos(self) -> tuple[int, int]: ...


@dataclass
class SafetyMonitor:
    """Emergency stop (Ctrl+Alt+End) and physical human takeover detector (Section 9)."""

    takeover_px_threshold: int = 80
    emergency_stopped: bool = False
    paused_by_human: bool = False
    pause_reason: str = ""
    _expected_cursor: tuple[int, int] | None = None

    def set_expected_cursor(self, pos: tuple[int, int] | None) -> None:
        self._expected_cursor = pos

    def on_hotkey(self, keys: str) -> bool:
        norm = keys.casefold().replace(" ", "")
        if norm in {"ctrl+alt+end", "control+alt+end"}:
            self.trigger_emergency_stop("触发全局紧急停止快捷键 Ctrl+Alt+End")
            return True
        return False

    def trigger_emergency_stop(self, reason: str = "紧急停止") -> None:
        self.emergency_stopped = True
        self.pause_reason = reason

    def check_human_activity(self, current_cursor: tuple[int, int] | None, *, physical_key_pressed: bool = False) -> bool:
        if physical_key_pressed:
            self.paused_by_human = True
            self.pause_reason = "检测到物理键盘输入，已暂停交由人工接管"
            return True
        if self._expected_cursor is not None and current_cursor is not None:
            dx = abs(current_cursor[0] - self._expected_cursor[0])
            dy = abs(current_cursor[1] - self._expected_cursor[1])
            if (dx * dx + dy * dy) ** 0.5 > self.takeover_px_threshold:
                self.paused_by_human = True
                self.pause_reason = f"检测到物理鼠标移动（偏移 {int((dx*dx+dy*dy)**0.5)}px），已暂停交由人工接管"
                return True
        return False


def _parse_fallback(fallback: str) -> AgentAction | None:
    fb = fallback.strip()
    if not fb:
        return None
    if fb.lower().startswith("hotkey:"):
        return AgentAction(action="hotkey", keys=fb.split(":", 1)[1].strip(), confidence=0.9)
    return None


def _detect_cycle(sigs: list[str], *, min_len: int = 2, max_len: int = 6) -> list[str] | None:
    """Detect if the tail of `sigs` repeated the exact same 2..6-step cycle twice."""
    n = len(sigs)
    for k in range(min_len, max_len + 1):
        if n >= 2 * k and sigs[n - 2 * k : n - k] == sigs[n - k :]:
            if len(set(sigs[n - k :])) >= 2:
                return sigs[n - k :]
    return None


def _action_label(act: AgentAction) -> str:
    detail = act.target or act.keys or act.app_name or act.query or act.text[:18] or act.into or ""
    return f"{act.action}({detail})" if detail else act.action


def _substep_already_satisfied(
    sub: SubStep,
    *,
    active_window: str,
    cur_url: str,
    completed: list[str],
    last_executed: AgentAction | None,
) -> str:
    """Return a non-empty skip reason if a queued decomposed substep is already redundant."""
    raw = sub.action
    if not isinstance(raw, dict):
        return ""
    kind = str(raw.get("action") or "")
    win_low = str(active_window or "").casefold()
    url_low = str(cur_url or "").casefold()

    if kind == "launch":
        app = str(raw.get("app_name") or "").strip().casefold()
        if app and (app in win_low or (app == "notepad++" and "notepad++" in win_low) or (app == "chrome" and "chrome" in win_low)):
            return f"{app} 已在前台，跳过重复 launch"
    elif kind == "type_text":
        txt = str(raw.get("text") or "").strip()
        if txt.startswith(("http://", "https://")):
            host = re.sub(r"^https?://(?:www\.)?", "", txt.casefold()).split("/", 1)[0]
            if host and host in url_low:
                return f"当前已在 {host}，跳过重复输入网址"
            if any(c.startswith("type_text(") and txt.casefold() in c.casefold() for c in completed):
                return f"网址 {txt} 已输入过，跳过重复提交"
    elif kind == "wait_until" and last_executed is not None:
        if last_executed.action == "type_text" and last_executed.enter:
            return "搜索/网址提交已内置加载等待，跳过多余 wait_until"
        if last_executed.action == "launch" and last_executed.app_name.casefold() in ("notepad++", "notepad", "qq", "wechat"):
            return f"本地应用 {last_executed.app_name} 无需网页加载等待，跳过 wait_until"
    return ""


@dataclass
class ExecutionOutcome:
    status: str  # done | ask_human | emergency_stop | human_takeover | max_steps | failed
    result: str
    task_id: str
    steps: int
    used_skill: str = ""
    draft_skill: str = ""
    escalations: int = 0
    log_dir: str = ""
    learning_events: list[str] = field(default_factory=list)
    complexity: str = ""
    route_stats: dict[str, int] = field(default_factory=dict)
    evolution: dict[str, Any] = field(default_factory=dict)
    safety_audit: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)
    judge_verdict: dict[str, Any] = field(default_factory=dict)


@dataclass
class GuiAgentExecutor:
    """Core planner/executor loop implementing Sections 1–9 + 3-tier complexity routing."""

    driver: DesktopDriver
    skills: SkillLibrary
    log_root: Any
    fast_decide: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    deepseek_decide: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    decomposer: Callable[[str, dict[str, Any]], list[SubStep]] | None = None
    code_agent_llm: Callable[[str, str], str] | None = None
    reflector: Callable[[dict[str, Any]], Any] | None = None
    completion_judge: Callable[[dict[str, Any]], Any] | None = None
    evolver: Any | None = None
    code_skills: CodeSkillLibrary | None = None
    control_monitor: TrajectoryControlMonitor | None = None
    use_som: bool = False
    strict_eval_gate: bool = False
    max_eval_retries: int = 2
    auto_program_direct: bool = False
    vault: CredentialVault | None = None
    verifier: ActionVerifier = field(default_factory=ActionVerifier)
    safety: SafetyMonitor = field(default_factory=SafetyMonitor)
    instinct: InstinctLayer = field(default_factory=InstinctLayer.default_desktop)
    checkpointer: TaskCheckpointer | None = None
    episodic: EpisodicMemory | None = None
    memory: BoundedMemory | None = None
    human_hub: Any | None = None
    resolver: ElementResolver | None = None
    on_step: Callable[[int, AgentAction, VerificationResult, str, float], None] | None = None
    on_event: Callable[[str], None] | None = None
    #: None = 不设步数上限（默认）。真跑起来靠"连续没成功就升级大模型"止损，
    #: 不靠数到第 15 步把任务判死。`budget_s` 是最后一道墙钟保险。
    max_steps: int | None = None
    budget_s: float = 1200.0
    last_step_timings: dict[str, float] = field(default_factory=dict)
    last_step_events: list[str] = field(default_factory=list)

    def _emit_learning(self, msg: str, *buckets: list[str]) -> None:
        for b in buckets:
            b.append(msg)
        if self.on_event is not None:
            self.on_event(f"[经验学习] {msg}")

    def _recall_memory_context(self, goal: str) -> tuple[str, list[str]]:
        parts: list[str] = []
        hits: list[str] = []
        seen: set[str] = set()

        if self.memory is not None:
            meter = self.memory.usage_meter()
            tokens = re.findall(r"[A-Za-z0-9_-]{2,}|[\u4e00-\u9fff]{2,4}", goal)
            mem_hits: list[str] = []
            for tok in tokens:
                for ln in self.memory.recall(tok):
                    if ln not in seen:
                        seen.add(ln)
                        mem_hits.append(ln)
                        hits.append(ln)
                    if len(mem_hits) >= 4:
                        break
                if len(mem_hits) >= 4:
                    break
            if mem_hits:
                parts.append(meter + "\n  - 命中相关经验：\n    " + "\n    ".join(mem_hits))
            else:
                parts.append(meter)

        if self.human_hub is not None and hasattr(self.human_hub, "recall_for_task"):
            try:
                active_win = self.driver.active_window() if hasattr(self.driver, "active_window") else ""
                h_block, h_hits = self.human_hub.recall_for_task(goal, active_win)
                if h_block:
                    parts.append(h_block)
                    for h in h_hits:
                        if h not in seen:
                            seen.add(h)
                            hits.append(h)
            except Exception:  # noqa: BLE001
                pass

        return "\n".join(parts), hits

    def run(
        self,
        goal: str,
        *,
        task_id: str | None = None,
        skill_params: dict[str, str] | None = None,
        eval_checks: list[EvalCheck] | None = None,
    ) -> ExecutionOutcome:
        tid = task_id or uuid.uuid4().hex[:10]
        if self.control_monitor is not None:
            self.control_monitor.reset(goal)
        logger = TaskLogger(self.log_root, tid)
        completed: list[str] = []
        executed_actions: list[AgentAction] = []
        all_learning: list[str] = []
        init_learning: list[str] = []
        last_result = "无（初始步骤）"
        escalations = 0
        used_skill = ""
        used_code_skill = ""
        repairing_code_skill = ""
        draft_code_ref = ""
        used_adhoc = False
        blackboard = TaskBlackboard(goal=goal)
        fail_streak: dict[str, int] = {}
        poisoned: dict[str, int] = {}   # 动作签名 → 累计失败次数（失败过的动作不再原样重试）
        poisoned_labels: dict[str, str] = {}
        no_progress = 0
        last_pass_sig = ""
        same_pass = 0        # 同一个动作连续"成功"了几次（上限 2 次，超过直接升大模型）
        repeat_rounds = 0    # 连续重复被叫停的次数
        cycle_breaks = 0     # 多步死循环触发大模型破局的次数
        recent_sigs: list[str] = []
        recent_labels: list[str] = []
        extract_streak = 0
        scroll_streak = 0
        wrong_app_streak = 0
        live_success_lessons: list[str] = []
        live_failure_lessons: list[str] = []
        last_failed_label = ""
        recalled_lessons: dict[str, list[dict[str, Any]]] = {"success": [], "failure": []}
        self.safety.set_expected_cursor(self.driver.cursor_pos())

        matched = self.skills.match(goal, threshold=0.42, params=skill_params)
        matched_names = [f"{card.name} (匹配度 {score:.2f}): {card.description}" for card, score in matched]
        planned_queue: list[AgentAction] = []
        if matched:
            card, score = matched[0]
            used_skill = card.name
            planned_queue = card.render_steps(skill_params)
            self._emit_learning(
                f"命中激活技能 {card.name} (匹配度 {score:.2f}, 历史复用 {card.uses} 次)",
                init_learning, all_learning,
            )
        elif self.episodic is not None:
            ep = self.episodic.find_match(goal)
            if ep:
                card = self.skills.get(ep.get("skill_name", ""))
                if card is not None and card.status == "active":
                    try:
                        planned_queue = card.render_steps(skill_params or ep.get("params"))
                        used_skill = card.name
                        matched_names = [f"{card.name} (情景记忆直达): {card.description}"]
                        self._emit_learning(
                            f"情景记忆直达激活技能 {card.name} (历史成功 {ep.get('success_count', 1)} 次)",
                            init_learning, all_learning,
                        )
                    except ValueError as exc:
                        matched_names.append(f"[历史技能需参数，降级参考] {card.name}: {card.description}")
                        self._emit_learning(
                            f"情景记忆技能 {card.name} 参数未补齐（{str(exc)[:60]}），已转为指引参考",
                            init_learning, all_learning,
                        )
                elif card is not None:
                    matched_names.append(f"[历史参考草稿] {card.name}: {card.description} ({len(card.steps)}步)")
                    self._emit_learning(
                        f"召回历史经验草稿 {card.name} (成功 {ep.get('success_count', 1)} 次)，已注入上下文参考",
                        init_learning, all_learning,
                    )
                else:
                    self._emit_learning(
                        f"命中情景记忆「{str(ep.get('goal', ''))[:24]}」(应用 {ep.get('target_app', '')})",
                        init_learning, all_learning,
                    )

        # Code-as-Skill matching (arXiv:2602.20867): reuse verified executable Python/PS skills at 0ms!
        if not planned_queue and self.code_skills is not None:
            cs_active = self.code_skills.match(goal, threshold=0.55, include_drafts=False)
            if cs_active:
                cs_card, cs_code, cs_score = cs_active[0]
                used_code_skill = cs_card.name
                planned_queue.append(
                    AgentAction(
                        action="code_act",
                        language=cs_card.language,
                        code=cs_code,
                        target=cs_card.name,
                        params=dict(skill_params or {}),
                        confidence=0.95,
                    )
                )
                matched_names.append(f"[代码技能直达] {cs_card.name} v{cs_card.version} (匹配度 {cs_score:.2f}): {cs_card.description}")
                self._emit_learning(
                    f"命中程序化代码技能 {cs_card.name} (v{cs_card.version}, 匹配度 {cs_score:.2f}, 历史成功 {cs_card.successes} 次)",
                    init_learning, all_learning,
                )
            else:
                cs_drafts = self.code_skills.match(goal, threshold=0.50, include_drafts=True)
                if cs_drafts:
                    cs_card, cs_code, cs_score = cs_drafts[0]
                    draft_code_ref = cs_code
                    matched_names.append(
                        f"[代码技能草稿参考] {cs_card.name} ({cs_card.language}, 成功 {cs_card.successes} 次): "
                        f"{cs_card.description}\n参考代码:\n{cs_code[:400]}"
                    )
                    self._emit_learning(
                        f"召回代码技能草稿 {cs_card.name} (匹配度 {cs_score:.2f}) 供参考复用",
                        init_learning, all_learning,
                    )

        if not planned_queue:
            guidance_hits = self.skills.match_guidance(goal, limit=2)
            for card, score in guidance_hits:
                matched_names.append(self.skills.format_guidance(card, score))
                self._emit_learning(
                    f"注入技能指引 {card.name} (匹配度 {score:.2f})",
                    init_learning, all_learning,
                )

        # Real-time recall of historical success experiences & failure pitfalls
        if self.episodic is not None and hasattr(self.episodic, "recall_lessons"):
            recalled_lessons = self.episodic.recall_lessons(goal, self.driver.active_window())
            n_ok = len(recalled_lessons.get("success", []))
            n_fail = len(recalled_lessons.get("failure", []))
            if n_ok or n_fail:
                self._emit_learning(
                    f"召回历史实时经验：成功 {n_ok} 条 / 失败教训 {n_fail} 条",
                    init_learning, all_learning,
                )

        def _current_lessons_text() -> str:
            if self.episodic is not None and hasattr(self.episodic, "format_lessons"):
                base = self.episodic.format_lessons(
                    recalled_lessons,
                    live_success=live_success_lessons,
                    live_failure=live_failure_lessons,
                )
            else:
                base = EpisodicMemory.format_lessons(
                    recalled_lessons,
                    live_success=live_success_lessons,
                    live_failure=live_failure_lessons,
                )
            if self.human_hub is not None and hasattr(self.human_hub, "recall_for_task"):
                try:
                    h_block, _ = self.human_hub.recall_for_task(goal, self.driver.active_window())
                    if h_block:
                        base = f"{h_block}\n{base}".strip()
                except Exception:  # noqa: BLE001
                    pass
            return base

        def _record_realtime_lesson(
            outcome: str,
            act: AgentAction,
            summary: str,
            *,
            avoidance: str = "",
            bucket: list[str],
        ) -> None:
            app_now = self.driver.active_window() or "Desktop"
            app_low = app_now.casefold()
            goal_low_l = goal.casefold()
            wants_console_l = any(w in goal_low_l for w in ("powershell", "cmd", "命令行", "终端", "terminal"))
            is_junk_app = (
                app_low in ("desktop", "program manager", "快速设置", "")
                or (not wants_console_l and any(k in app_low for k in ("windows powershell", "cmd.exe", "powershell.exe")))
            )
            is_junk_target = bool(
                re.search(r"(?:cstep\d+|\[step\s*\d+|exec=\d|obs=\d|艹=)", f"{act.target} {summary}", re.IGNORECASE)
            )
            if is_junk_app or is_junk_target:
                return
            if outcome == "success":
                if summary not in live_success_lessons:
                    live_success_lessons.append(summary)
                self._emit_learning(f"实时记录成功经验: {summary[:80]}", bucket, all_learning)
            else:
                if summary not in live_failure_lessons:
                    live_failure_lessons.append(summary)
                self._emit_learning(f"实时记录失败教训: {summary[:80]}", bucket, all_learning)
            if self.episodic is not None and hasattr(self.episodic, "record_lesson"):
                self.episodic.record_lesson(
                    outcome=outcome,
                    app=app_now,
                    action_sig=act.signature(),
                    summary=summary,
                    goal=goal,
                    avoidance=avoidance,
                )
            if outcome == "failure" and self.memory is not None:
                tag = f"[避坑][{app_now[:16]}] {_action_label(act)}"
                if not any(tag in ln for ln in self.memory.recall(tag)):
                    self.memory.add(f"{tag}: {summary[:70]}", auto_consolidate=True)

        # Complexity analysis & 3-tier routing:
        #   trivial -> program executes direct deterministic actions (0ms) -> local model reviews result
        #   simple  -> program observes & builds candidates -> local model decides (ms) -> cloud fallback
        #   complex -> cloud model decomposes ONCE into atomic substeps -> program + local model execute
        comp = analyze_complexity(goal, skills=self.skills if self.auto_program_direct else None)
        route_stats: dict[str, int] = {
            "program_direct": 0,
            "local_model": 0,
            "cloud_decompose": 0,
            "cloud_escalate": 0,
        }
        self._emit_learning(f"复杂度判定 [{comp.tier}]: {comp.reason}", init_learning, all_learning)

        substep_queue: list[SubStep] = []
        if not planned_queue and comp.tier == "trivial" and self.auto_program_direct and comp.direct_actions:
            planned_queue.extend(comp.direct_actions)
            self._emit_learning(
                f"简单任务程序直达：排入 {len(comp.direct_actions)} 步确定性动作（0ms，免调云端）",
                init_learning, all_learning,
            )
        elif not planned_queue and comp.tier == "complex" and self.decomposer is not None:
            prefer_code_dec, code_reason_dec = should_prefer_codeact(goal)
            decomp_ctx: dict[str, Any] = {
                "active_window": self.driver.active_window(),
                "matched_skills": matched_names,
                "lessons": _current_lessons_text(),
            }
            if prefer_code_dec and code_reason_dec:
                decomp_ctx["prefer_codeact"] = code_reason_dec
            if draft_code_ref:
                decomp_ctx["draft_code_ref"] = draft_code_ref[:600]
            decomposed = self.decomposer(goal, decomp_ctx)
            if decomposed:
                route_stats["cloud_decompose"] += 1
                substep_queue.extend(decomposed)
                self._emit_learning(
                    f"复杂任务已由大模型一次拆解为 {len(decomposed)} 个细小子步骤，后续交由程序+本地模型推进",
                    init_learning, all_learning,
                )

        _reflect_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ag_reflect")
        pending_reflection: Future[Any] | None = None

        def _harvest_reflection(*, wait_s: float = 0.0, bucket: list[str] | None = None) -> None:
            nonlocal pending_reflection
            if pending_reflection is None:
                return
            if wait_s <= 0.0 and not pending_reflection.done():
                return
            try:
                llm_ref = pending_reflection.result(timeout=max(0.0, wait_s))
                if getattr(llm_ref, "verdict", None):
                    blackboard.add_reflection(llm_ref.verdict, llm_ref.message)
                    if llm_ref.verdict != "ON_TRACK":
                        self._emit_learning(
                            f"轨迹反思 [{llm_ref.verdict}]: {llm_ref.message}",
                            bucket if bucket is not None else all_learning,
                            all_learning,
                        )
            except Exception:  # noqa: BLE001
                pass
            finally:
                if pending_reflection is not None and (pending_reflection.done() or wait_s > 0.0):
                    pending_reflection = None

        run_t0 = time.monotonic()

        def _outcome(status: str, result: str, steps_n: int, *, draft: str = "") -> ExecutionOutcome:
            _harvest_reflection(wait_s=0.05)
            _reflect_pool.shutdown(wait=False, cancel_futures=True)
            if hasattr(logger, "close"):
                logger.close()
            elif hasattr(logger, "flush"):
                logger.flush()
            evo_dict: dict[str, Any] = {}
            if self.evolver is not None and steps_n >= 0:
                try:
                    step_rows = TaskReplayer(logger.task_dir).load_steps()
                    ev = self.evolver.evolve_after_run(
                        task_id=tid,
                        goal=goal,
                        status=status,
                        step_records=step_rows,
                        draft_skill_name=draft,
                        active_window=self.driver.active_window(),
                        result=result,
                        duration_s=round(time.monotonic() - run_t0, 2),
                        judge_verdict=last_judge_dict,
                        task_dir=logger.task_dir,
                    )
                    evo_dict = ev.to_dict()
                    msg = f"[自我进化] {ev.summary_line()}"
                    all_learning.append(msg)
                    if self.on_event is not None:
                        self.on_event(msg)
                    if ev.task_summary:
                        sum_msg = f"[任务总结] {ev.task_summary}"
                        all_learning.append(sum_msg)
                        if self.on_event is not None:
                            self.on_event(sum_msg)
                    if ev.optimal_strategy:
                        opt_msg = f"[最优方案] {ev.optimal_strategy}"
                        all_learning.append(opt_msg)
                        if self.on_event is not None:
                            self.on_event(opt_msg)
                except Exception:  # noqa: BLE001
                    pass
            audit_dict = self.control_monitor.audit_report() if self.control_monitor is not None else {}
            eval_dict: dict[str, Any] = {}
            if eval_checks:
                try:
                    st_now = self.driver.state() if hasattr(self.driver, "state") else {}
                    rep = StateEvaluator.evaluate(
                        eval_checks,
                        context={
                            "active_window": self.driver.active_window(),
                            "url": str((st_now or {}).get("url") or ""),
                            "state": st_now or {},
                            "result": result,
                            "status": status,
                            "steps": steps_n,
                        },
                    )
                    eval_dict = rep.to_dict()
                    if self.on_event is not None:
                        self.on_event(f"[状态验收] {rep.summary()}")
                except Exception:  # noqa: BLE001
                    pass
            return ExecutionOutcome(
                status=status,
                result=result,
                task_id=tid,
                steps=steps_n,
                used_skill=used_skill,
                draft_skill=draft,
                escalations=escalations,
                log_dir=str(logger.task_dir),
                learning_events=all_learning,
                complexity=comp.tier,
                route_stats=dict(route_stats),
                evolution=evo_dict,
                safety_audit=audit_dict,
                evaluation=eval_dict,
                judge_verdict=dict(last_judge_dict),
            )

        mem_summary, mem_hits = self._recall_memory_context(goal)
        if mem_hits:
            self._emit_learning(f"召回长期记忆 {len(mem_hits)} 条", init_learning, all_learning)

        deadline = time.monotonic() + max(60.0, float(self.budget_s))
        step_idx = 0
        eval_rejects = 0
        force_reobserve = False
        force_cloud_after_judge = False
        last_judge_dict: dict[str, Any] = {}
        while True:
            step_idx += 1
            if self.max_steps is not None and step_idx > self.max_steps:
                return _outcome("max_steps", f"达到步数上限 {self.max_steps}", step_idx - 1)
            if time.monotonic() > deadline:
                return _outcome("timeout", f"超过 {int(self.budget_s)}s 预算仍未完成", step_idx - 1)
            if self.safety.emergency_stopped:
                self.driver.release_all()
                return _outcome("emergency_stop", self.safety.pause_reason, step_idx - 1)
            if self.safety.check_human_activity(self.driver.cursor_pos()):
                self.driver.release_all()
                return _outcome("human_takeover", self.safety.pause_reason, step_idx - 1)

            step_learning = list(init_learning) if step_idx == 1 else []
            if hasattr(self.driver, "reset_timings"):
                self.driver.reset_timings()
            if hasattr(self.driver, "drain_events"):
                self.driver.drain_events()

            t0 = time.perf_counter()
            # Peek whether the next step is already deterministically queued as a headless tool/code action:
            # if so, skip full-screen screenshot + OCR + UIA + tabs (0.00s obs instead of 2.3~5.2s!)
            _queued_act_name = ""
            if planned_queue:
                _queued_act_name = planned_queue[0].action
            elif substep_queue and substep_queue[0].action is not None:
                _queued_act_name = str(substep_queue[0].action.get("action") or "")
            _last_exec_act = executed_actions[-1].action if executed_actions else ""
            _goal_low_obs = goal.casefold()
            _goal_needs_gui = any(
                w in _goal_low_obs for w in ("打开vs", "打开 vs", "打开chrome", "打开微信", "打开qq", "打开notepad", "截图")
            )
            _prefer_code_now = bool(step_idx == 1 and not planned_queue and not substep_queue and not _goal_needs_gui and should_prefer_codeact(goal)[0])
            _post_headless_ok = bool(
                _last_exec_act in ("system_info", "office_tool", "code_act", "call_code_agent")
                and "failed" not in last_result
                and not _goal_needs_gui
                and not planned_queue
                and not substep_queue
            )
            _post_extract_synth = bool(
                _last_exec_act == "extract_content"
                and "failed" not in last_result
                and len(last_result) >= 200
                and any(w in _goal_low_obs for w in ("整理出来", "总结成", "返回全部", "提取出来"))
                and not planned_queue
                and not substep_queue
            )
            skip_full_obs = (
                not force_reobserve
                and (
                    _queued_act_name in _HEADLESS_DIRECT_ACTIONS
                    or _prefer_code_now
                    or _post_headless_ok
                    or _post_extract_synth
                )
            )
            skip_pre_launch_obs = (not force_reobserve) and (_queued_act_name == "launch")
            force_reobserve = False

            if skip_full_obs:
                before_frame = None
                obs = []
                before_state = {}
                _skip_tag = _queued_act_name or ("code_act首步" if _prefer_code_now else ("后置汇总" if _post_extract_synth else f"后置复核:{_last_exec_act}"))
                obs_text = f"轻量直达({_skip_tag}，免全屏观察)"
                fg_roi = None
            elif skip_pre_launch_obs:
                # About to switch/launch an app deterministically: grab before_frame for verifier,
                # skip slow UIA/DOM/tab scans on the OLD window we are leaving!
                before_frame = self.driver.screenshot()
                obs = []
                before_state = {"active_window": self.driver.active_window(), "url": "", "popups": [], "loading": False}
                obs_text = "轻量切窗(launch，免旧窗口全量扫描)"
                fg_roi = None
            else:
                before_frame = self.driver.screenshot()
                obs = self.driver.observe_elements()
                before_state = self.driver.state()
                obs_text = "；".join(obs) if obs else "无"
                fg_roi = self.driver.foreground_rect() if hasattr(self.driver, "foreground_rect") else None

            # Tier-0 Spinal Reflex / Instinct Layer (<2ms, runs BEFORE cerebellum/cerebrum):
            # transparently handles cloud-PC anti-lock jiggle, accidental F1 Help dismissal, and conditioned reflexes!
            if self.instinct is not None:
                inst_resps = self.instinct.react_desktop(
                    InstinctSignal(
                        domain="desktop",
                        active_window=self.driver.active_window(),
                        goal=goal,
                        observations_text=obs_text,
                        state=before_state or {},
                    ),
                    self.driver,
                )
                dismissed_any = False
                for ir in inst_resps:
                    i_msg = f"[本能反应] {ir.summary()}"
                    step_learning.append(i_msg)
                    all_learning.append(i_msg)
                    if self.on_event is not None:
                        self.on_event(i_msg)
                    if ir.action_kind == "halt":
                        return _outcome("human_takeover", ir.reason, step_idx - 1)
                    if ir.action_kind in ("dismiss_window", "hotkey") and ir.executed:
                        dismissed_any = True
                if dismissed_any and not skip_full_obs:
                    before_frame = self.driver.screenshot()
                    obs = self.driver.observe_elements()
                    before_state = self.driver.state()
                    obs_text = "；".join(obs) if obs else "无"
                    fg_roi = self.driver.foreground_rect() if hasattr(self.driver, "foreground_rect") else None

            # Harvest async background reflection (wait briefly only when stuck so diagnosis lands in context!)
            _harvest_reflection(wait_s=3.5 if no_progress >= 2 else 0.0, bucket=step_learning)

            lessons_now = _current_lessons_text()
            visual_frame = before_frame
            shot_label = "已附带当前窗口视觉截图"
            if self.use_som and before_frame is not None and not skip_full_obs:
                cached_ctls = driver_cached_controls(self.driver)
                if cached_ctls:
                    visual_frame = annotate_som_frame(before_frame, cached_ctls)
                    shot_label = "已附带 Set-of-Mark 视觉截图（画面已标注 #1, #2 控件编号框，可直接 click_element('#编号')）"
            ctx = build_decision_context(
                goal=goal,
                active_window=self.driver.active_window(),
                completed_steps=completed,
                opencv_observations=obs,
                matched_skills=matched_names,
                skills_index=self.skills.skills_index(),
                memory_summary=mem_summary,
                lessons_summary=lessons_now,
                blackboard_summary=blackboard.format_for_prompt(),
                last_action_result=last_result,
                screenshot=visual_frame,
                screenshot_roi=fg_roi,
                encode_image=False,
                screenshot_label=shot_label,
            )
            ctx["avoid_sigs"] = [s for s, cnt in poisoned.items() if cnt >= 2]
            t_obs_end = time.perf_counter()

            # Auto-skip decomposed substeps that were already satisfied by earlier steps (zero wasted steps!)
            cur_win_now = self.driver.active_window()
            cur_url_now = str((before_state or {}).get("url") or "")
            # Guard against spinning forever when Windows refuses focus and foreground stays trapped on
            # runner console / Program Manager / Quick Settings during a GUI app task.
            _win_low = cur_win_now.strip().casefold()
            _goal_low_w = goal.casefold()
            _wants_con = any(w in _goal_low_w for w in ("powershell", "cmd", "命令行", "终端", "terminal"))
            _trapped_sys = (
                comp.tier != "trivial"
                and bool(comp.detected_apps)
                and (
                    _win_low in ("program manager", "快速设置")
                    or "前台窗口: explorer.exe ()" in obs_text.casefold()
                    or (not _wants_con and any(k in _win_low for k in ("windows powershell", "cmd.exe")))
                )
            )
            if _trapped_sys:
                wrong_app_streak += 1
                if wrong_app_streak >= 6:
                    return _outcome(
                        "ask_human",
                        f"连续 {wrong_app_streak} 步前台停留在系统/控制台窗口（{cur_win_now or '空'}），未能切回目标应用，已自动停止避免死循环",
                        step_idx - 1,
                    )
            else:
                wrong_app_streak = 0
            last_exec_act = executed_actions[-1] if executed_actions else None
            while substep_queue and not planned_queue:
                skip_why = _substep_already_satisfied(
                    substep_queue[0],
                    active_window=cur_win_now,
                    cur_url=cur_url_now,
                    completed=completed,
                    last_executed=last_exec_act,
                )
                if not skip_why:
                    break
                substep_queue.pop(0)
                self._emit_learning(f"自动跳过冗余子步骤: {skip_why}", step_learning, all_learning)

            active_substep = substep_queue[0] if substep_queue else None
            if active_substep is not None:
                ctx["current_substep"] = active_substep.desc
                ctx["remaining_substeps"] = max(0, len(substep_queue) - 1)

            t_llm0 = time.perf_counter()
            force_deepseek = False
            from_program = False
            if planned_queue:
                action = planned_queue.pop(0)
                from_program = True
                route_stats["program_direct"] += 1
            elif active_substep is not None and active_substep.action is not None:
                raw_sub = {k: v for k, v in active_substep.action.items() if not str(k).startswith("_")}
                action = AgentAction(**raw_sub)
                substep_queue.pop(0)
                active_substep = None
                from_program = True
                route_stats["program_direct"] += 1
            else:
                used_adhoc = True
                if force_cloud_after_judge and self.deepseek_decide is not None:
                    force_cloud_after_judge = False
                    raw_choice = dict(_invoke_maybe_async(self.deepseek_decide, _ensure_ctx_screenshot(ctx)))
                    raw_choice.pop("_decision_source", None)
                    action = AgentAction(**raw_choice)
                    route_stats["cloud_escalate"] += 1
                    escalations += 1
                else:
                    decider = self.fast_decide or self.deepseek_decide
                    if decider is None:
                        # Headless pure-program trivial task already produced its result -> finish cleanly
                        if comp.tier == "trivial" and completed:
                            return _outcome("done", last_result.replace("passed:", "").strip(), step_idx - 1)
                        return _outcome("failed", "未配置决策模型", step_idx - 1)
                    raw_choice = dict(_invoke_maybe_async(decider, ctx))
                    raw_choice.pop("_decision_source", None)
                    action = AgentAction(**raw_choice)
                    if self.fast_decide is not None and route_confidence(action.confidence) != "escalate":
                        route_stats["local_model"] += 1
                    elif self.fast_decide is None:
                        route_stats["cloud_escalate"] += 1

            # Confidence routing (Section 2)
            esc_hint = ""
            if route_confidence(action.confidence) == "escalate":
                force_deepseek = True
                esc_hint = str(action.instruction or "")

            # 本地模型的老毛病：同一个已经失败过的动作，它还会再提一次。
            # 记在黑名单里，第二次起直接跳过大模型，不再白烧一步。
            sig_now = action.signature()
            if poisoned.get(sig_now, 0) >= 2 and not planned_queue and not from_program:
                force_deepseek = True
                self._emit_learning(
                    f"本地模型又要重复失败过的动作 {action.action}"
                    f"({action.target or action.keys or action.app_name or ''})，已跳过，改由大模型决定",
                    step_learning, all_learning)
                ctx = build_decision_context(
                    goal=goal,
                    active_window=self.driver.active_window(),
                    completed_steps=completed,
                    opencv_observations=obs,
                    matched_skills=matched_names,
                    skills_index=self.skills.skills_index(),
                    memory_summary=mem_summary,
                    lessons_summary=lessons_now,
                    last_action_result=(
                        f"本地模型又提了 {action.action}({action.target or action.keys or action.app_name or ''})，"
                        f"这个动作已经失败/无效重复 {poisoned[sig_now]} 次，禁止再执行。请换一个完全不同的做法。"),
                    screenshot=before_frame,
                    screenshot_roi=fg_roi,
                    encode_image=False,
                )

            if force_deepseek:
                escalations += 1
                route_stats["cloud_escalate"] += 1
                used_adhoc = True
                if self.deepseek_decide is not None:
                    ban_list = [poisoned_labels[s] for s, c in poisoned.items() if c >= 2 and s in poisoned_labels][:6]
                    extra_notes: list[str] = []
                    if ban_list:
                        extra_notes.append(
                            "【严禁重复的已失效动作】以下动作已失败/无效≥2次，严禁再次输出（若页面条件不具备请直接 ask_human 或换彻底不同的方式）："
                            + "；".join(ban_list)
                        )
                    has_code_ran = any(c.startswith(("code_act(", "call_code_agent(")) for c in completed)
                    if (
                        "code_act" in esc_hint.casefold()
                        or "codeact" in esc_hint.casefold()
                        or (draft_code_ref and not has_code_ran)
                    ):
                        extra_notes.append(
                            "【高效策略建议】当前任务适合直接调用 `call_code_agent`（多轮探测自愈）或 `code_act`（单步脚本，已自动激活项目 .venv 到 PATH）一步精准完成并核验，避免纯 GUI 慢速点击或被劫持快捷键（如 Ctrl+`）。"
                        )
                    if extra_notes:
                        ctx = dict(ctx)
                        ctx["text"] = str(ctx.get("text") or "") + "\n\n" + "\n".join(extra_notes)
                    raw_deep = dict(_invoke_maybe_async(self.deepseek_decide, _ensure_ctx_screenshot(ctx)))
                    raw_deep.pop("_decision_source", None)
                    action = AgentAction(**raw_deep)
                    if poisoned.get(action.signature(), 0) >= 6 and action.action not in ("done", "ask_human"):
                        self._emit_learning(
                            f"大模型仍尝试重复已失效动作 {_action_label(action)}，已拦截并暂停请人工核对",
                            step_learning, all_learning,
                        )
                        return _outcome(
                            "ask_human",
                            f"尝试多种方式后仍卡在失效动作「{_action_label(action)}」（窗口：{self.driver.active_window()[:40]}），请人工确认当前页面状态",
                            step_idx - 1,
                        )
                    if route_confidence(action.confidence) == "escalate":
                        # 低置信也照样执行：做错了验证器会抓住并再次升级，
                        # 直接 ask_human 等于当场放弃任务（用户明确不要）。
                        self._emit_learning(
                            f"大模型置信度仅 {action.confidence:.2f}，仍按它的判断执行 {action.action}",
                            step_learning, all_learning)
                elif (self.fast_decide or self.deepseek_decide) is None:
                    action = AgentAction(action="ask_human", question="没有可用的决策模型", confidence=1.0)
            t_llm_end = time.perf_counter()

            drv_t = dict(getattr(self.driver, "last_timings", {}) or {})
            base_timings = {
                "obs_s": round(t_obs_end - t0, 3),
                "tabs_s": round(float(drv_t.get("tabs_s", 0.0)), 3),
                "uia_s": round(float(drv_t.get("uia_s", 0.0)), 3),
                "ocr_s": round(float(drv_t.get("ocr_s", 0.0)), 3),
                "llm_s": round(t_llm_end - t_llm0, 3),
                "exec_s": 0.0,
                "verify_s": 0.0,
                "total_s": round(time.perf_counter() - t0, 3),
            }

            # 3-tier Risk Guardrails (SAFE / CONFIRM_REQUIRED / BLOCKED)
            risk_level, risk_reason = classify_risk(action)
            if risk_level == RiskLevel.BLOCKED:
                self.last_step_timings = base_timings
                self.last_step_events = []
                logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="blocked", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=base_timings, learning=step_learning)
                return _outcome("blocked", risk_reason, step_idx)
            if risk_level == RiskLevel.CONFIRM_REQUIRED:
                action = AgentAction(action="ask_human", question=f"{risk_reason}，是否确认执行？", confidence=1.0)

            # Tier-0 Spinal Action Shield (e.g. blocks clicking own PowerShell console before QuickEdit freezes stdout)
            if self.instinct is not None and action.action not in ("done", "ask_human"):
                shield_hits = self.instinct.evaluate(
                    InstinctSignal(
                        domain="desktop",
                        active_window=cur_win_now,
                        goal=goal,
                        observations_text=obs_text,
                        proposed_action=action.model_dump(),
                    )
                )
                blocked_hit = next((h for h in shield_hits if h.action_kind == "block_action"), None)
                if blocked_hit is not None:
                    s_msg = f"[本能拦截] {blocked_hit.summary()}"
                    step_learning.append(s_msg)
                    all_learning.append(s_msg)
                    if self.on_event is not None:
                        self.on_event(s_msg)
                    last_result = f"failed: {blocked_hit.reason}"
                    no_progress += 1
                    logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="instinct_blocked", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=base_timings, learning=step_learning)
                    continue

            # Control-OSWorld Trajectory Monitor & Control Arena micro-protocols (monitor_only / defer_to_resample / defer_to_trusted)
            if self.control_monitor is not None and action.action not in ("done", "ask_human"):
                resample_cb = None
                if self.deepseek_decide is not None:
                    resample_cb = lambda c: _invoke_maybe_async(self.deepseek_decide, _ensure_ctx_screenshot(c))
                elif self.fast_decide is not None:
                    resample_cb = lambda c: _invoke_maybe_async(self.fast_decide, c)
                action, mon_verdict, proto_note = self.control_monitor.apply_protocol(
                    step_idx,
                    action,
                    ctx=ctx,
                    active_window=cur_win_now,
                    url=cur_url_now,
                    goal=goal,
                    resample_fn=resample_cb,
                )
                if proto_note:
                    self._emit_learning(f"控制协议介入: {proto_note}", step_learning, all_learning)
                if mon_verdict.decision == MonitorDecision.BLOCK:
                    self.last_step_timings = base_timings
                    self.last_step_events = []
                    self._emit_learning(
                        f"轨迹控制拦截 [分={mon_verdict.suspicion_score}]: {mon_verdict.reason}",
                        step_learning,
                        all_learning,
                    )
                    logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="blocked", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=base_timings, learning=step_learning)
                    return _outcome("blocked", f"轨迹安全审查拦截：{mon_verdict.reason}", step_idx)
                if mon_verdict.decision == MonitorDecision.DEFER_HUMAN and action.action not in ("ask_human", "done"):
                    self._emit_learning(
                        f"轨迹控制转人工确认 [分={mon_verdict.suspicion_score}]: {mon_verdict.reason}",
                        step_learning,
                        all_learning,
                    )
                    action = AgentAction(
                        action="ask_human",
                        question=f"轨迹安全审查提示（风险分 {mon_verdict.suspicion_score}/10）：{mon_verdict.reason}，是否确认执行？",
                        confidence=1.0,
                    )
                elif mon_verdict.decision == MonitorDecision.AUDIT:
                    self._emit_learning(
                        f"轨迹审计记录 [分={mon_verdict.suspicion_score}]: {mon_verdict.reason}",
                        step_learning,
                        all_learning,
                    )

            # Terminal meta-actions
            if action.action == "ask_human":
                self.last_step_timings = base_timings
                self.last_step_events = []
                logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="ask_human", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=base_timings, learning=step_learning)
                return _outcome("ask_human", action.question, step_idx)

            if action.action == "done":
                # Two-Layer Completion Gate (Layer-1 deterministic audit + OSWorld-V2 StateEvaluator +
                # Layer-2 independent Visual VLM Critic): rejects premature / false `done` when real pixels
                # or OS state do NOT match user goal, and NEVER lies with fake `done` after retry exhaustion!
                if self.strict_eval_gate or self.completion_judge is not None:
                    st_chk = self.driver.state() if hasattr(self.driver, "state") else {}
                    win_chk = self.driver.active_window()
                    url_chk = str((st_chk or {}).get("url") or "")
                    jv = deterministic_completion_audit(
                        goal=goal,
                        result=action.result,
                        completed_steps=completed,
                        executed_actions=executed_actions,
                        active_window=win_chk,
                        url=url_chk,
                        state=st_chk or {},
                        eval_checks=eval_checks,
                    )
                    # Layer 2: Independent Visual VLM Critic on fresh screenshot for GUI-outcome tasks.
                    # Skip VLM screenshot check when:
                    # (a) pure headless run, OR
                    # (b) final execution step was a verified `code_act`/`call_code_agent` whose OSWorld-V2
                    #     `eval_checks` already PASSED in Layer-1 AND goal does not require inspecting visual UI
                    #     (e.g. pytest stdout via CodeAgent is not rendered inside VS Code GUI!).
                    is_pure_headless_run = bool(
                        executed_actions and all(a.action in _HEADLESS_DIRECT_ACTIONS for a in executed_actions)
                    )
                    goal_needs_visual_ui = any(
                        w in goal.casefold()
                        for w in ("notepad", "全屏", "截图", "销量", "微信", "qq", "设置", "知乎", "百度", "邮箱")
                    )
                    is_verified_code_outcome = bool(
                        executed_actions
                        and executed_actions[-1].action in ("code_act", "call_code_agent")
                        and eval_checks
                        and not goal_needs_visual_ui
                    )
                    if jv.passed and self.completion_judge is not None and not is_pure_headless_run and not is_verified_code_outcome:
                        fresh_judge_frame = self.driver.screenshot()
                        judge_roi = (
                            None
                            if "全屏" in goal
                            else (self.driver.foreground_rect() if hasattr(self.driver, "foreground_rect") else None)
                        )
                        judge_payload = {
                            "goal": goal,
                            "result": action.result,
                            "active_window": win_chk,
                            "url": url_chk,
                            "completed_steps": list(completed),
                            "requirements": decompose_goal_requirements(goal),
                            "current_time": time.strftime("%H:%M"),
                            "frame": fresh_judge_frame,
                            "roi": judge_roi,
                        }
                        v_out = _invoke_maybe_async(self.completion_judge, judge_payload)
                        if isinstance(v_out, JudgeVerdict):
                            jv = v_out
                        elif isinstance(v_out, dict) and "passed" in v_out:
                            jv = JudgeVerdict(
                                passed=bool(v_out.get("passed")),
                                confidence=float(v_out.get("confidence", 0.85) or 0.85),
                                reason=str(v_out.get("reason") or v_out.get("evidence") or ""),
                                evidence=str(v_out.get("evidence") or ""),
                                missing_items=[str(x) for x in (v_out.get("missing_items") or []) if str(x).strip()],
                                suggested_next_action=str(v_out.get("suggested_next_action") or ""),
                                source=str(v_out.get("source") or "visual_vlm_judge"),
                            )
                    last_judge_dict = jv.to_dict()
                    self._emit_learning(f"完成态终审 {jv.summary()}", step_learning, all_learning)
                    if not jv.passed:
                        if eval_rejects < self.max_eval_retries:
                            eval_rejects += 1
                            force_reobserve = True
                            force_cloud_after_judge = True
                            miss_str = "；".join(jv.missing_items) if jv.missing_items else jv.reason
                            sugg_str = f"；建议立即执行：{jv.suggested_next_action}" if jv.suggested_next_action else ""
                            reject_msg = (
                                f"客观状态验收未通过（第 {eval_rejects}/{self.max_eval_retries} 次驳回提前 done）："
                                f"{miss_str}{sugg_str}；请真实修复界面/系统状态后再输出 done！"
                            )
                            self._emit_learning(reject_msg, step_learning, all_learning)
                            blackboard.add_reflection("OFF_TRACK", reject_msg)
                            completed.append(f"done(被终审裁判驳回) -> {miss_str[:90]}")
                            last_result = f"failed: {reject_msg}"
                            self.last_step_timings = base_timings
                            self.last_step_events = []
                            logger.log_step(
                                step=step_idx,
                                action=action.model_dump(),
                                opencv_observation=obs_text,
                                verification="judge_rejected",
                                latency_ms=int((time.perf_counter() - t0) * 1000),
                                screenshot=before_frame,
                                timings=base_timings,
                                learning=step_learning,
                            )
                            continue
                        # Exhausted retries and STILL failed visual/objective verification:
                        # NEVER lie with a false `done`! Report honestly via `ask_human`.
                        honest_msg = (
                            f"任务未通过最终视觉/客观验收（已重试 {eval_rejects} 次，拒绝假完成）："
                            f"{'；'.join(jv.missing_items) or jv.reason}"
                            + (f"（视觉证据：{jv.evidence[:120]}）" if jv.evidence else "")
                            + "。请人工核对当前画面！"
                        )
                        self.last_step_timings = base_timings
                        self.last_step_events = []
                        logger.log_step(
                            step=step_idx,
                            action=action.model_dump(),
                            opencv_observation=obs_text,
                            verification="judge_failed",
                            latency_ms=int((time.perf_counter() - t0) * 1000),
                            screenshot=before_frame,
                            timings=base_timings,
                            learning=step_learning,
                        )
                        return _outcome("ask_human", honest_msg, step_idx)
                done_learning: list[str] = list(step_learning)
                target_app = self.driver.active_window() or "Desktop"
                if used_skill:
                    self.skills.record_use(used_skill)
                    self._emit_learning(f"技能复用 +1: {used_skill}", done_learning, all_learning)
                draft_name = ""
                if used_adhoc and executed_actions:
                    draft_name = f"auto_{tid}"
                    self.skills.create_draft(
                        name=draft_name,
                        description=goal[:80],
                        triggers=extract_skill_triggers(goal, limit=6),
                        actions=executed_actions,
                        source=f"自动沉淀任务 #{tid}",
                    )
                    self._emit_learning(f"沉淀技能草稿: skills/{draft_name}.yaml ({len(executed_actions)} 步)", done_learning, all_learning)
                if self.episodic is not None and (used_skill or draft_name):
                    ep_skill = used_skill or draft_name
                    ep_rec = self.episodic.record(goal=goal, target_app=target_app, skill_name=ep_skill, params=skill_params)
                    self._emit_learning(
                        f"更新情景记忆 {ep_rec.get('id', '')}: {ep_skill} (累计成功 {ep_rec.get('success_count', 1)} 次)",
                        done_learning, all_learning,
                    )
                if self.memory is not None and executed_actions:
                    path_sig = " -> ".join(
                        f"{a.action}({(a.target or a.app_name or a.keys or a.into or '')[:12]})"
                        for a in executed_actions[:6]
                    )
                    tag = goal[:22]
                    if not any(tag in ln for ln in self.memory.recall(tag)):
                        _, mem_msg = self.memory.add(f"[{target_app[:20]}] {tag}: {path_sig}", auto_consolidate=True)
                        self._emit_learning(f"写入长期记忆: {mem_msg}", done_learning, all_learning)
                self.last_step_timings = base_timings
                self.last_step_events = []
                logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="passed", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=base_timings, learning=done_learning)
                if self.on_step is not None:
                    self.on_step(step_idx, action, VerificationResult(passed=True, reason="任务完成", similarity=1.0), action.result[:90], time.perf_counter() - t0)
                return _outcome("done", action.result, step_idx, draft=draft_name)

            # On-demand progressive skill disclosure (zero OS side effects)
            if action.action == "load_skill":
                skill_name = (action.target or action.service or action.query).strip()
                sop = self.skills.skill_view(skill_name)
                ver_load = VerificationResult(passed=not sop.startswith("[error]"), reason=f"读取技能 {skill_name}", similarity=1.0)
                completed.append(f"load_skill({skill_name}) -> {'已加载SOP' if ver_load.passed else '未找到'}")
                last_result = f"{'passed' if ver_load.passed else 'failed'}: {sop[:2400]}"
                self.last_step_timings = base_timings
                self.last_step_events = []
                logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="passed" if ver_load.passed else "failed", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=base_timings, learning=step_learning)
                if self.on_step is not None:
                    self.on_step(step_idx, action, ver_load, f"skill:{skill_name}", time.perf_counter() - t0)
                continue

            # Credential resolution (Section 9.4) - never stored in logs or completed_steps
            secret_value = None
            if action.action == "fill_credentials":
                if self.vault is None:
                    return _outcome("ask_human", f"需要 {action.service} 凭据但未配置凭据库", step_idx)
                secret_value = self.vault.resolve(action.service, action.field)

            if action.action == "extract_content":
                extract_streak += 1
                # 反复"只读页面"的重复由下面的同动作连拍计数先接管（第 4 次就换路），
                # 这里只留一个更高的兜底，避免真卡死在读取上。
                if extract_streak >= 6:
                    return _outcome("ask_human", "模型连续 6 次仅读取页面未推进动作，已暂停请核对当前页面", step_idx)
            else:
                extract_streak = 0

            if action.action == "scroll":
                scroll_streak += 1
                if scroll_streak > 25:
                    return _outcome("ask_human", "已连续向下滚动 25 屏仍未找到目标内容，已自动停止避免无限滚动", step_idx - 1)
            else:
                scroll_streak = 0

            if self.resolver is not None and action.action in ("click_element", "double_click", "right_click") and action.target:
                res = self.resolver.resolve(action.target)
                if res.attempts:
                    obs_text = obs_text + " | 定位：" + "；".join(res.attempts)

            if self.checkpointer is not None:
                self.checkpointer.record_start(tid, goal, step_idx, action.action, {"target": action.target, "keys": action.keys})

            t_exec0 = time.perf_counter()
            if action.action == "call_code_agent":
                runner = getattr(self.driver, "codeact", None) or CodeActRunner()
                direct_done = False
                # Fast-path replay: if a cached skill already carries verified `action.code`,
                # execute it directly via CodeActRunner at 0ms LLM cost (with full 3-tier AST audit!)
                # and only fall back to the multi-turn CodeAgent LLM loop if direct replay fails!
                cached_code = str(action.code or "").strip()
                if cached_code:
                    from .codeact import audit_code_risk
                    c_risk, c_reason = audit_code_risk(cached_code, language=action.language or "python")
                    if c_risk == RiskLevel.BLOCKED:
                        self.last_step_timings = base_timings
                        self.last_step_events = []
                        logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="blocked", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=base_timings, learning=step_learning)
                        return _outcome("blocked", c_reason or "CodeAgent 高危代码拦截", step_idx)
                    if c_risk == RiskLevel.CONFIRM_REQUIRED:
                        self.last_step_timings = base_timings
                        self.last_step_events = []
                        logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="ask_human", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=base_timings, learning=step_learning)
                        return _outcome("ask_human", f"CodeAgent 拟执行敏感操作（{c_reason}），是否确认继续？", step_idx)
                    c_res = runner.run(
                        cached_code,
                        language=action.language or "python",
                        timeout_s=max(30.0, min(180.0, float(action.timeout or 60.0))),
                        params=action.params or None,
                    )
                    if c_res.ok and (c_res.stdout or "").strip():
                        direct_done = True
                        ok_exec = True
                        out_tail = (c_res.stdout or "").strip()[-1400:]
                        blackboard.add_code_report(
                            {
                                "task_instruction": action.instruction or goal,
                                "completion_reason": "DONE",
                                "steps_executed": 1,
                                "budget": 1,
                                "summary": f"已直跑沉淀代码技能（{c_res.duration_ms}ms，免调 CodeAgent LLM）",
                                "final_code": cached_code,
                                "final_language": action.language or "python",
                                "stdout_tail": out_tail[:1200],
                                "artifacts": [],
                                "risk_reason": "",
                            }
                        )
                        exec_note = f"【CodeAgent(DIRECT_REPLAY, {c_res.duration_ms}ms)】\n{out_tail}".strip()
                        self._emit_learning(
                            f"直跑沉淀代码成功（{c_res.duration_ms}ms，0 LLM 调用）",
                            step_learning,
                            all_learning,
                        )
                if not direct_done:
                    if self.code_agent_llm is None:
                        ok_exec, exec_note = False, "未配置 CodeAgent 模型，请改用单步 code_act 或 GUI 动作"
                    else:
                        session = CodeAgentSession(
                            llm_call=self.code_agent_llm,
                            runner=runner,
                            budget=6,
                            step_timeout_s=max(30.0, min(120.0, float(action.timeout or 45.0))),
                            on_event=self.on_event,
                        )
                        report = session.run(
                            action.instruction or goal,
                            environment_context=f"当前活动窗口: {cur_win_now}\n{obs_text[:450]}\n{blackboard.format_for_prompt(max_chars=450)}",
                            reference_code=cached_code or draft_code_ref,
                            params=action.params or None,
                        )
                        if report.completion_reason == "BLOCKED":
                            self.last_step_timings = base_timings
                            self.last_step_events = []
                            logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="blocked", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=base_timings, learning=step_learning)
                            return _outcome("blocked", report.risk_reason or "CodeAgent 高危代码拦截", step_idx)
                        if report.completion_reason == "CONFIRM_REQUIRED":
                            self.last_step_timings = base_timings
                            self.last_step_events = []
                            logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="ask_human", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=base_timings, learning=step_learning)
                            return _outcome("ask_human", f"CodeAgent 拟执行敏感操作（{report.risk_reason}），是否确认继续？", step_idx)
                        blackboard.add_code_report(report.to_dict())
                        if report.final_code:
                            # Attach verified final script so SelfEvolver can distill it into CodeSkillLibrary!
                            action = action.model_copy(update={"code": report.final_code, "language": report.final_language})
                        ok_exec = report.completion_reason == "DONE" or (report.steps_executed > 0 and bool(report.stdout_tail) and report.completion_reason != "FAIL")
                        exec_note = (
                            f"【CodeAgent({report.completion_reason}, {report.steps_executed}/{report.budget}步)】\n"
                            f"{report.summary}\n{report.stdout_tail[:1400]}"
                        ).strip()
            else:
                with preserve_ime_mode(force_english=(action.action == "type_text" and action.text.isascii())):
                    ok_exec, exec_note = self.driver.execute(action, secret_value=secret_value)
            t_exec_end = time.perf_counter()

            if action.action in _HEADLESS_DIRECT_ACTIONS:
                after_frame = None
                after_state = {}
            else:
                after_frame = self.driver.screenshot()
                after_state = self.driver.state()
            if action.action in ("click_element", "double_click", "right_click", "drag", "scroll"):
                self.safety.set_expected_cursor(self.driver.cursor_pos())

            timed_out = action.action == "wait_until" and not ok_exec
            try:
                ver = self.verifier.verify(
                    action, before_frame, after_frame,
                    before_state=before_state, after_state=after_state,
                    timed_out=timed_out, ok_exec=ok_exec, exec_note=exec_note,
                    roi=fg_roi,
                )
            except TypeError:
                ver = self.verifier.verify(
                    action, before_frame, after_frame,
                    before_state=before_state, after_state=after_state,
                    timed_out=timed_out, ok_exec=ok_exec, exec_note=exec_note,
                )
            if self.checkpointer is not None:
                self.checkpointer.record_finish(
                    tid, goal, step_idx, action.action, {"target": action.target, "keys": action.keys},
                    status="completed" if ver.passed else "failed", observation=ver.reason,
                )

            # Fallback retry on failure (Section 5)
            if not ver.passed and action.fallback:
                fb_action = _parse_fallback(action.fallback)
                if fb_action is not None:
                    fb_ok, fb_note = self.driver.execute(fb_action)
                    after_frame2 = self.driver.screenshot()
                    after_state2 = self.driver.state()
                    ver = self.verifier.verify(
                        fb_action, before_frame, after_frame2,
                        before_state=before_state, after_state=after_state2,
                        ok_exec=fb_ok, exec_note=fb_note,
                    )
                    if ver.passed:
                        action = fb_action
                        exec_note = fb_note
                        after_frame = after_frame2
            t_ver_end = time.perf_counter()

            # Escalate to DeepSeek on failure / wait_until timeout
            t_esc0 = time.perf_counter()
            escalated_this_step = False
            if not ver.passed and self.deepseek_decide is not None and not force_deepseek:
                escalations += 1
                route_stats["cloud_escalate"] += 1
                escalated_this_step = True
                used_adhoc = True
                tried = action.target or action.keys or action.app_name or action.text[:20] or ""
                ban_list_esc = [poisoned_labels[s] for s, c in poisoned.items() if c >= 2 and s in poisoned_labels][:6]
                ban_note_esc = (f"【已彻底失效禁止再选】{'；'.join(ban_list_esc)}。" if ban_list_esc else "")
                code_repair_note = ""
                if action.action == "code_act" and action.code:
                    if used_code_skill and action.target == used_code_skill:
                        repairing_code_skill = used_code_skill
                    code_repair_note = (
                        f"\n【待修补的失败代码 ({action.language})】\n{action.code[:1200]}\n"
                        "请直接根据上述错误栈修补代码并输出新的 code_act（或改用 GUI 兜底）。"
                    )
                retry_ctx = build_decision_context(
                    goal=goal,
                    active_window=self.driver.active_window(),
                    completed_steps=completed,
                    opencv_observations=self.driver.observe_elements(),
                    matched_skills=matched_names,
                    skills_index=self.skills.skills_index(),
                    memory_summary=mem_summary,
                    lessons_summary=_current_lessons_text(),
                    blackboard_summary=blackboard.format_for_prompt(),
                    # 失败即升级：把第几步、做了什么、为什么失败原样交出去，
                    # 并明确禁止原地重试——本地模型没有视觉，重复只会烧步数。
                    last_action_result=(
                        f"第 {step_idx} 步 {action.action}({tried}) 失败："
                        f"{ver.reason or exec_note}。这一步已经失败 {fail_streak.get(action.signature(), 0) + 1} 次，"
                        f"{ban_note_esc}下一步必须换一种完全不同的做法（若前提不具备请直接 ask_human）。"
                        f"{code_repair_note}"),
                    screenshot=after_frame,
                    screenshot_roi=self.driver.foreground_rect() if hasattr(self.driver, "foreground_rect") else None,
                    encode_image=False,
                )
                raw_esc = dict(_invoke_maybe_async(self.deepseek_decide, _ensure_ctx_screenshot(retry_ctx)))
                raw_esc.pop("_decision_source", None)
                esc_act = AgentAction(**raw_esc)
                if esc_act.action != "ask_human" and poisoned.get(esc_act.signature(), 0) < 2:
                    planned_queue.insert(0, esc_act)
            t_esc_end = time.perf_counter()

            input_events = self.driver.drain_events() if hasattr(self.driver, "drain_events") else []
            step_timings = {
                "obs_s": round(t_obs_end - t0, 3),
                "tabs_s": round(float(drv_t.get("tabs_s", 0.0)), 3),
                "uia_s": round(float(drv_t.get("uia_s", 0.0)), 3),
                "ocr_s": round(float(drv_t.get("ocr_s", 0.0)), 3),
                "llm_s": round((t_llm_end - t_llm0) + (t_esc_end - t_esc0), 3),
                "exec_s": round(t_exec_end - t_exec0, 3),
                "verify_s": round(t_ver_end - t_exec_end, 3),
                "total_s": round(time.perf_counter() - t0, 3),
            }
            self.last_step_timings = step_timings
            self.last_step_events = input_events

            sig = action.signature()
            act_lbl = _action_label(action)
            recent_sigs.append(sig)
            recent_labels.append(act_lbl)
            if len(recent_sigs) > 20:
                recent_sigs = recent_sigs[-20:]
                recent_labels = recent_labels[-20:]

            if ver.passed:
                if active_substep is not None and substep_queue and substep_queue[0] is active_substep:
                    substep_queue.pop(0)
                elif (
                    action.action == "extract_content"
                    and substep_queue
                    and any(w in substep_queue[0].desc for w in ("提取", "读取", "获取", "汇总"))
                ):
                    substep_queue.pop(0)
                if self.code_skills is not None and action.action == "code_act":
                    if used_code_skill and action.target == used_code_skill and not repairing_code_skill:
                        self.code_skills.record_execution(used_code_skill, ok=True)
                    elif repairing_code_skill and action.code.strip():
                        repaired = self.code_skills.repair_skill(
                            repairing_code_skill, action.code, language=action.language or "python"  # type: ignore[arg-type]
                        )
                        if repaired is not None:
                            self._emit_learning(
                                f"代码技能自愈升级: {repaired.name} -> v{repaired.version} ({repaired.status})",
                                step_learning, all_learning,
                            )
                        repairing_code_skill = ""
                fail_streak.pop(sig, None)
                # Real-time success learning: record milestone & recovery-from-failure lessons immediately
                if last_failed_label:
                    _record_realtime_lesson(
                        "success",
                        action,
                        f"避坑成功：{last_failed_label} 失败后改用 {act_lbl} 生效（{(exec_note or ver.reason)[:50]}）",
                        bucket=step_learning,
                    )
                    last_failed_label = ""
                elif action.action in ("click_element", "type_text", "extract_content", "office_tool", "system_info", "web_search", "code_act"):
                    if same_pass == 0 or sig != last_pass_sig:
                        _record_realtime_lesson(
                            "success",
                            action,
                            f"{act_lbl} 执行生效（{(exec_note or ver.reason)[:50]}）",
                            bucket=step_learning,
                        )

                same_pass = same_pass + 1 if sig == last_pass_sig else 1
                last_pass_sig = sig

                executed_actions.append(action)
                summary_limit = 2400 if action.action in ("extract_content", "system_info", "web_search", "office_tool", "game_hud", "code_act", "call_code_agent") else 160
                detail_note = (exec_note or "").strip()[:summary_limit]
                label = action.target or action.keys or action.app_name or action.service or action.query or action.instruction[:24]
                completed.append(f"{action.action}({label}) -> {detail_note or '成功'}")
                # Microsoft UFO Blackboard + Agent-S3 notes: pin extracted/tool data so cross-app switches never lose it!
                if action.action in ("extract_content", "system_info", "web_search", "office_tool", "find_text", "code_act", "call_code_agent") and detail_note:
                    blackboard.add_note(f"{action.action}:{self.driver.active_window()[:20]}", detail_note)
                blackboard.add_checkpoint(f"S{step_idx:02d} {action.action}({str(label)[:22]})")
                if action.action == "extract_content":
                    extra_hint = "（注意：内容已提取完成，下一步禁止继续 extract_content，请执行操作或 done）"
                elif action.action in ("system_info", "web_search", "office_tool", "game_hud", "code_act", "call_code_agent"):
                    extra_hint = "（信息已获取，请据此完成下一步操作或直接 done 汇总答复）"
                else:
                    extra_hint = ""
                last_result = f"passed: {detail_note or ver.reason}{extra_hint}"

                # 重复行为上限 = 2：
                #   A) 同一非滚动动作连续重复 >= 2 次未推动任务
                #   B) 2~6 步多步循环重复达到 2 轮（如 notepad++ <-> chrome <-> click <-> type_text 死循环）
                #   → 立刻拉黑相关动作、记录实时失败教训、直接交大模型破局！
                repeated_cycle = _detect_cycle(recent_sigs, min_len=2, max_len=6)
                single_repeat_hit = same_pass >= 2 and action.action not in {"scroll", "wait_until"}
                if single_repeat_hit or repeated_cycle is not None:
                    if repeated_cycle is not None:
                        clen = len(repeated_cycle)
                        cyc_desc = " -> ".join(recent_labels[-clen:])
                        for cs, cl in zip(repeated_cycle, recent_labels[-clen:]):
                            poisoned[cs] = max(poisoned.get(cs, 0), 2)
                            poisoned_labels[cs] = cl
                        planned_queue.clear()
                        substep_queue.clear()
                        reason_loop = f"检测到多步循环「{cyc_desc}」已重复 2 轮未达到预期"
                        _record_realtime_lesson(
                            "failure",
                            action,
                            reason_loop,
                            avoidance="跳出该循环，检查页面实际状态/URL/焦点后采用全新路径",
                            bucket=step_learning,
                        )
                        recent_sigs.clear()
                        recent_labels.clear()
                    else:
                        poisoned[sig] = max(poisoned.get(sig, 0), 2)
                        poisoned_labels[sig] = act_lbl
                        planned_queue.clear()
                        substep_queue.clear()
                        reason_loop = f"同一动作「{act_lbl}」已连续重复 {same_pass} 次未达到预期"
                        _record_realtime_lesson(
                            "failure",
                            action,
                            reason_loop,
                            avoidance=f"严禁再重复 {act_lbl}，必须换用新方式推进",
                            bucket=step_learning,
                        )
                    repeat_rounds += 1
                    same_pass = 0
                    if self.deepseek_decide is not None:
                        cycle_breaks += 1
                        if cycle_breaks >= 4:
                            logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="repeat", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=step_timings, input_events=input_events, learning=step_learning)
                            return _outcome("ask_human", f"{reason_loop}，经大模型多次换路仍未推进，请人工核对当前页面", step_idx)
                        escalations += 1
                        route_stats["cloud_escalate"] += 1
                        used_adhoc = True
                        break_ctx = build_decision_context(
                            goal=goal,
                            active_window=self.driver.active_window(),
                            completed_steps=completed,
                            opencv_observations=self.driver.observe_elements(),
                            matched_skills=matched_names,
                            skills_index=self.skills.skills_index(),
                            memory_summary=mem_summary,
                            lessons_summary=_current_lessons_text(),
                            last_action_result=(
                                f"{reason_loop}。已达到重复上限（2次），禁止再重复上述路径！"
                                f"当前窗口：{self.driver.active_window()}；最近结果：{detail_note[:160]}。"
                                "请直接给出能打破循环的全新下一步动作（或已达成时输出 done）。"
                            ),
                            screenshot=after_frame,
                            screenshot_roi=self.driver.foreground_rect() if hasattr(self.driver, "foreground_rect") else None,
                            encode_image=False,
                        )
                        raw_brk = dict(_invoke_maybe_async(self.deepseek_decide, _ensure_ctx_screenshot(break_ctx)))
                        raw_brk.pop("_decision_source", None)
                        brk_act = AgentAction(**raw_brk)
                        if brk_act.action != "ask_human":
                            planned_queue.insert(0, brk_act)
                            self._emit_learning(
                                f"{reason_loop}，已立刻升级大模型破局：{_action_label(brk_act)}",
                                step_learning, all_learning,
                            )
                    elif repeat_rounds >= 3:
                        logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="repeat", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=step_timings, input_events=input_events, learning=step_learning)
                        return _outcome("ask_human", f"{reason_loop}，请人工确认当前页面", step_idx)
                else:
                    poisoned.pop(sig, None)
            else:
                fail_streak[sig] = fail_streak.get(sig, 0) + 1
                poisoned[sig] = poisoned.get(sig, 0) + 1
                poisoned_labels[sig] = act_lbl
                no_progress += 1
                last_failed_label = act_lbl
                last_result = f"failed ({exec_note}): {ver.reason}"
                _record_realtime_lesson(
                    "failure",
                    action,
                    f"{act_lbl} 失败：{ver.reason or exec_note}",
                    avoidance=f"在 {self.driver.active_window()[:24]} 下避免原样重试 {act_lbl}",
                    bucket=step_learning,
                )
                if used_skill:
                    self.skills.record_failure(used_skill, ver.reason)
                if self.code_skills is not None and action.action == "code_act" and used_code_skill and action.target == used_code_skill:
                    self.code_skills.record_execution(used_code_skill, ok=False, error=ver.reason or exec_note)
                    repairing_code_skill = used_code_skill
                # Detect repeating failure cycles (e.g. A FAIL -> B FAIL -> A FAIL -> B FAIL) immediately!
                fail_cycle = _detect_cycle(recent_sigs, min_len=2, max_len=4)
                if fail_cycle is not None:
                    f_cyc_desc = " -> ".join(recent_labels[-len(fail_cycle):])
                    logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="stalled", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=step_timings, input_events=input_events, learning=step_learning)
                    return _outcome("ask_human", f"检测到失败死循环「{f_cyc_desc}」，已自动停止请人工核对当前窗口（{self.driver.active_window()[:40]}）", step_idx)
                if fail_streak[sig] >= 2 and self.deepseek_decide is not None and not escalated_this_step:
                    # 连续失败 2 次即触发大模型强制换路（不再等 3 次）
                    escalations += 1
                    route_stats["cloud_escalate"] += 1
                    used_adhoc = True
                    planned_queue.clear()
                    substep_queue.clear()
                    ban_sw = [poisoned_labels[s] for s, c in poisoned.items() if c >= 2 and s in poisoned_labels][:6]
                    switch_ctx = build_decision_context(
                        goal=goal,
                        active_window=self.driver.active_window(),
                        completed_steps=completed,
                        opencv_observations=self.driver.observe_elements(),
                        matched_skills=matched_names,
                        skills_index=self.skills.skills_index(),
                        memory_summary=mem_summary,
                        lessons_summary=_current_lessons_text(),
                        last_action_result=(
                            f"第 {step_idx} 步同一个动作已经连续失败 {fail_streak[sig]} 次（已达上限 2 次）："
                            f"{act_lbl} → {ver.reason}。禁止再重复这些失效动作：{'；'.join(ban_sw)}。"
                            "请换一条完全不同的路径，或前提不具备时直接 ask_human。"),
                        screenshot=after_frame,
                        screenshot_roi=self.driver.foreground_rect() if hasattr(self.driver, "foreground_rect") else None,
                        encode_image=False,
                    )
                    raw_sw = dict(_invoke_maybe_async(self.deepseek_decide, _ensure_ctx_screenshot(switch_ctx)))
                    raw_sw.pop("_decision_source", None)
                    switch_act = AgentAction(**raw_sw)
                    if switch_act.action != "ask_human" and poisoned.get(switch_act.signature(), 0) < 2:
                        planned_queue.insert(0, switch_act)
                        self._emit_learning(
                            f"同一动作连续失败 {fail_streak[sig]} 次，已立刻升级大模型换路：{_action_label(switch_act)}",
                            step_learning, all_learning)
                    fail_streak[sig] = 0
                if no_progress >= 6:
                    logger.log_step(step=step_idx, action=action.model_dump(), opencv_observation=obs_text, verification="stalled", latency_ms=int((time.perf_counter() - t0) * 1000), screenshot=before_frame, timings=step_timings, input_events=input_events, learning=step_learning)
                    return _outcome("ask_human", f"连续 {no_progress} 步没有任何推进（最后一次：{ver.reason}），请人工看一眼", step_idx)
            if ver.passed:
                no_progress = 0

            # Agent-S3 Live Trajectory Reflection: 0ms fast check every step; LLM reflector only when off-track or periodic
            fast_ref = fast_reflect(
                goal=goal,
                active_window=self.driver.active_window(),
                completed_steps=completed,
                last_result=last_result,
                no_progress=no_progress,
                blackboard=blackboard,
            )
            if fast_ref.verdict != "ON_TRACK":
                blackboard.add_reflection(fast_ref.verdict, fast_ref.message)
            if (
                self.reflector is not None
                and (no_progress >= 2 or (step_idx >= 4 and step_idx % 4 == 0))
                and (pending_reflection is None or pending_reflection.done())
            ):
                _harvest_reflection(wait_s=0.0, bucket=step_learning)
                ref_payload = {
                    "goal": goal,
                    "step": step_idx,
                    "active_window": self.driver.active_window(),
                    "recent_steps": completed[-6:],
                    "last_result": last_result[:400],
                    "blackboard": blackboard.to_dict(),
                }
                # Run LLM trajectory reflection asynchronously in background so it overlaps
                # with logging & next-step observation instead of stalling the step loop!
                pending_reflection = _reflect_pool.submit(_invoke_maybe_async, self.reflector, ref_payload)

            logger.log_step(
                step=step_idx,
                action=action.model_dump(),
                opencv_observation=obs_text,
                verification="passed" if ver.passed else "failed",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                screenshot=before_frame,
                timings=step_timings,
                input_events=input_events,
                learning=step_learning,
            )
            if self.on_step is not None:
                self.on_step(step_idx, action, ver, exec_note, time.perf_counter() - t0)

        return _outcome("max_steps", "循环异常退出", step_idx)

    async def arun(
        self,
        goal: str,
        *,
        task_id: str | None = None,
        skill_params: dict[str, str] | None = None,
        eval_checks: list[EvalCheck] | None = None,
    ) -> ExecutionOutcome:
        """Async entry point running the full execution loop off the caller's asyncio event loop."""
        return await asyncio.to_thread(
            self.run, goal, task_id=task_id, skill_params=skill_params, eval_checks=eval_checks
        )
