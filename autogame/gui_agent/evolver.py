"""Autonomous Self-Evolution Engine for GUI Agent trajectories.

Replaces manual "paste logs -> analyze wasted steps -> fix lessons/skills" with a closed loop:
  1. Deterministic Trace Distillation (0ms):
     - Audits every finished task's step log (`steps.jsonl` or live trace)
     - Detects & prunes wasted steps (failures, A<->B bounce cycles, duplicate clicks/extracts,
       redundant Ctrl+L before address-bar typing, redundant waits after loading-aware submit)
     - Computes efficiency score (`optimal_steps / raw_steps`)
  2. Golden Skill Optimization & Safe Auto-Promotion:
     - Parameterizes dynamic search keywords (`{keyword}`) when safe, or saves exact optimal steps
     - Replaces bloated drafts with strictly shorter verified trajectories ("越跑越短")
     - Auto-promotes verified SAFE zero-param skills after >= 2 clean runs so future runs skip LLM
  3. Post-Mortem LLM Reflection (at most 1 cloud call, ONLY when task failed or waste >= 2 steps):
     - Extracts high-level root causes, reusable shortcuts, and pitfall avoidance rules
     - Persists directly into `EpisodicMemory` lessons & `BoundedMemory` (with auto-consolidation)
  4. Offline Batch Audit (`evolve_from_logs`):
     - Scans all `steps.jsonl` logs across tasks, aggregates recurring waste patterns, and writes
       a human-readable `evolution_report.md` + `evolution_history.jsonl`.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..decision.llm_client import chat, extract_json
from .actions import AgentAction, RiskLevel, classify_risk
from .codeact import CodeSkillLibrary
from .memory import BoundedMemory, EpisodicMemory
from .router import _extract_chat_target, _extract_quoted_or_keyword, _target_site_for_goal, analyze_complexity
from .skills import SkillLibrary, extract_skill_triggers

log = logging.getLogger(__name__)


@dataclass
class WasteItem:
    step: int
    action: str
    reason: str
    latency_ms: int = 0


@dataclass
class EvolutionResult:
    task_id: str
    goal: str
    status: str
    raw_steps: int
    optimal_steps: int
    efficiency: float
    wasted: list[WasteItem] = field(default_factory=list)
    distilled_actions: list[AgentAction] = field(default_factory=list)
    skill_updated: str = ""
    skill_promoted: str = ""
    code_skill_distilled: str = ""
    code_skill_promoted: str = ""
    lessons_added: int = 0
    memory_pruned: int = 0
    reflection_summary: str = ""
    task_summary: str = ""
    optimal_strategy: str = ""
    inferred_rules: list[str] = field(default_factory=list)
    summary_path: str = ""
    champion_decision: str = ""
    bottlenecks: list[str] = field(default_factory=list)

    def summary_line(self) -> str:
        pct = int(round(self.efficiency * 100))
        parts = [
            f"步数 {self.raw_steps} -> 最优 {self.optimal_steps} (有效率 {pct}%)",
            f"识别冗余 {len(self.wasted)} 处",
        ]
        if self.champion_decision in ("baseline", "promoted"):
            parts.append(f"策略判定 {self.champion_decision}")
        if self.lessons_added:
            parts.append(f"新增进化规则 {self.lessons_added} 条")
        if self.code_skill_promoted:
            parts.append(f"晋升代码技能 {self.code_skill_promoted}")
        elif self.code_skill_distilled:
            parts.append(f"沉淀代码技能 {self.code_skill_distilled}")
        if self.skill_promoted:
            parts.append(f"晋升最优技能 {self.skill_promoted}")
        elif self.skill_updated:
            parts.append(f"精简技能草稿 {self.skill_updated} ({self.optimal_steps}步)")
        if self.memory_pruned:
            parts.append(f"整理长期记忆 -{self.memory_pruned} 条")
        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "task_id": self.task_id,
            "goal": self.goal[:120],
            "status": self.status,
            "raw_steps": self.raw_steps,
            "optimal_steps": self.optimal_steps,
            "efficiency": round(self.efficiency, 3),
            "wasted": [{"step": w.step, "action": w.action, "reason": w.reason, "latency_ms": w.latency_ms} for w in self.wasted],
            "skill_updated": self.skill_updated,
            "skill_promoted": self.skill_promoted,
            "code_skill_distilled": self.code_skill_distilled,
            "code_skill_promoted": self.code_skill_promoted,
            "lessons_added": self.lessons_added,
            "memory_pruned": self.memory_pruned,
            "reflection_summary": self.reflection_summary,
            "task_summary": self.task_summary,
            "optimal_strategy": self.optimal_strategy,
            "inferred_rules": list(self.inferred_rules),
            "summary_path": self.summary_path,
            "champion_decision": self.champion_decision,
            "bottlenecks": list(self.bottlenecks),
        }


def _short_act(act: AgentAction) -> str:
    d = act.target or act.keys or act.app_name or act.query or act.text[:20] or act.into or ""
    return f"{act.action}({d})" if d else act.action


def _code_tokens(code: str) -> set[str]:
    """Extract normalized identifier/command tokens to detect iterative code_act refinements."""
    return set(re.findall(r"[a-z_][a-z0-9_.\-]{2,}", str(code or "").casefold()))


def distill_trajectory(
    step_records: list[dict[str, Any]],
) -> tuple[list[AgentAction], list[WasteItem], list[str]]:
    """Deterministically prune wasted/redundant steps from a recorded step list.

    Returns: (optimal_actions, waste_items, bottleneck_notes)
    """
    passed_items: list[tuple[int, AgentAction, int]] = []
    wasted: list[WasteItem] = []
    bottlenecks: list[str] = []

    for rec in step_records:
        step_no = int(rec.get("step") or 0)
        ver = str(rec.get("verification") or "")
        lat = int(rec.get("latency_ms") or 0)
        raw_act = rec.get("action") or {}
        if not isinstance(raw_act, dict) or not raw_act.get("action"):
            continue
        try:
            act = AgentAction(**{k: v for k, v in raw_act.items() if not str(k).startswith("_")})
        except Exception:  # noqa: BLE001
            continue
        if act.action in ("done", "ask_human", "load_skill"):
            continue
        if ver != "passed":
            wasted.append(WasteItem(step=step_no, action=_short_act(act), reason=f"执行失败({ver})", latency_ms=lat))
            continue
        if lat >= 12000:
            bottlenecks.append(f"Step {step_no} {_short_act(act)} 耗时 {lat / 1000:.1f}s")
        passed_items.append((step_no, act, lat))

    # Pass 1: Collapse A <-> B bounce segments (e.g., launch(notepad++) -> click(tab) -> ... -> launch(notepad++))
    #         If an app-switch or tab-switch returns to the exact same signature later with only failed/redundant
    #         work in between, keep the clean tail.
    pruned: list[tuple[int, AgentAction, int]] = []
    for idx, (sno, act, lat) in enumerate(passed_items):
        # 1. Consecutive duplicate action (same signature twice in a row)
        if pruned and pruned[-1][1].signature() == act.signature() and act.action not in ("scroll",):
            wasted.append(WasteItem(step=sno, action=_short_act(act), reason="连续重复同一动作", latency_ms=lat))
            continue
        # 2. Duplicate extract_content back-to-back
        if pruned and pruned[-1][1].action == "extract_content" and act.action == "extract_content":
            wasted.append(WasteItem(step=sno, action=_short_act(act), reason="重复提取同一页面内容", latency_ms=lat))
            continue
        # 3. Redundant hotkey(ctrl+l) right before type_text(into="地址栏")
        if (
            act.action == "type_text"
            and act.into.strip().casefold() in ("地址栏", "url", "address")
            and pruned
            and pruned[-1][1].action == "hotkey"
            and pruned[-1][1].keys.casefold().replace(" ", "") == "ctrl+l"
        ):
            old_sno, old_act, old_lat = pruned.pop()
            wasted.append(WasteItem(step=old_sno, action=_short_act(old_act), reason="多余 Ctrl+L（地址栏输入已内置聚焦）", latency_ms=old_lat))
        # 4. Redundant wait_until right after loading-aware type_text(..., enter=True)
        if (
            act.action == "wait_until"
            and pruned
            and pruned[-1][1].action == "type_text"
            and pruned[-1][1].enter
        ):
            wasted.append(WasteItem(step=sno, action=_short_act(act), reason="多余等待（搜索提交已内置加载等待）", latency_ms=lat))
            continue
        # 5. Redundant wait_until right after hotkey(ctrl+l)
        if (
            act.action == "wait_until"
            and pruned
            and pruned[-1][1].action == "hotkey"
            and pruned[-1][1].keys.casefold().replace(" ", "") == "ctrl+l"
        ):
            wasted.append(WasteItem(step=sno, action=_short_act(act), reason="聚焦地址栏后无需等待加载", latency_ms=lat))
            continue
        # 6. Window-switch ping-pong: launch(X) -> ... (no type_text / extract) -> launch(X)
        if act.action == "launch" and any(p[1].action == "launch" and p[1].app_name.casefold() == act.app_name.casefold() for p in pruned):
            last_same = max(i for i, p in enumerate(pruned) if p[1].action == "launch" and p[1].app_name.casefold() == act.app_name.casefold())
            between = pruned[last_same + 1 :]
            if between and not any(b[1].action in ("type_text", "office_tool", "system_info") for b in between):
                for b_sno, b_act, b_lat in between:
                    wasted.append(WasteItem(step=b_sno, action=_short_act(b_act), reason="无效切窗折返步骤", latency_ms=b_lat))
                pruned = pruned[: last_same + 1]
                wasted.append(WasteItem(step=sno, action=_short_act(act), reason="折返后重复切回同一窗口", latency_ms=lat))
                continue
        # 7. Consecutive exploratory code_act iterations (same language & overlapping tokens -> keep final verified script)
        if (
            act.action == "code_act"
            and pruned
            and pruned[-1][1].action == "code_act"
            and (pruned[-1][1].language or "python").casefold() == (act.language or "python").casefold()
        ):
            t_prev = _code_tokens(pruned[-1][1].code)
            t_curr = _code_tokens(act.code)
            overlap = len(t_prev & t_curr) / max(1, min(len(t_prev), len(t_curr))) if (t_prev and t_curr) else 0.0
            if overlap >= 0.35:
                old_sno, old_act, old_lat = pruned.pop()
                wasted.append(WasteItem(step=old_sno, action=_short_act(old_act), reason="被后续改进版 code_act 替代", latency_ms=old_lat))
        pruned.append((sno, act, lat))

    return [p[1] for p in pruned], wasted, bottlenecks


_REFLECT_SYSTEM = """你是通用智能体的「任务复盘与最优方案架构师」。每次任务结束（无论成功、绕路、合规拦截还是失败），你都要做一次精准复盘，并基于已摸清的界面/站点/系统规律，给出下次执行同类任务的最优方案。
只返回一个 JSON 对象：
{
  "summary": "1~2句客观总结本轮执行结果、耗时瓶颈或拦截原因（<=80字）",
  "optimal_strategy": "下次执行同类任务一步步直达的最优方案（<=140字）",
  "inferred_rules": ["本轮摸清的软件/网站/系统规律（最多2条，每条<=60字）"],
  "success_rules": ["下次可直接复用的高效做法（最多2条，每条<=60字）"],
  "avoid_rules": [
    {"app": "Chrome或QQ或Notepad++等", "action": "导致绕路的动作简述", "why": "为什么无效", "instead": "下次应该直接怎么做"}
  ]
}
规则：
1. 必须基于真实日志里的步骤与结果，绝不空泛说教，绝不把失败包装成成功；
2. 即使本轮一次做对，也要提炼出可复用的最优方案和关键规律；
3. 优先把多步绕路压缩成 1 步（例如：无目标标签直接地址栏输入网址；QQ 已进入目标群直接提取；本地文件/数据计算优先 CodeAct）；
4. avoid_rules 最多 2 条，只写最痛的绕路；无绕路则为空数组。"""


def make_postmortem_reflector(planner_endpoint: Any) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    """Create a 1-shot cloud post-mortem reflector for SelfEvolver."""
    if (
        planner_endpoint is None
        or not getattr(planner_endpoint, "base_url", "")
        or not getattr(planner_endpoint, "model", "")
        or getattr(planner_endpoint, "provider", "") == "chinese_decision"
    ):
        return None

    def _reflect(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            raw = chat(planner_endpoint, _REFLECT_SYSTEM, json.dumps(payload, ensure_ascii=False))
            parsed = extract_json(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception as exc:  # noqa: BLE001
            log.warning("自我进化复盘调用失败（%s），仅保留确定性蒸馏结果", type(exc).__name__)
            return {}

    return _reflect


class SelfEvolver:
    """Closed-loop online & offline trajectory optimizer for GuiAgentExecutor."""

    def __init__(
        self,
        *,
        skills: SkillLibrary,
        code_skills: CodeSkillLibrary | None = None,
        episodic: EpisodicMemory | None = None,
        memory: BoundedMemory | None = None,
        reflector: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        history_dir: str | Path | None = None,
        auto_promote_runs: int = 2,
        always_reflect: bool = False,
        strategy_evolver: Any | None = None,
    ) -> None:
        self.skills = skills
        self.code_skills = code_skills
        self.episodic = episodic
        self.memory = memory
        self.reflector = reflector
        self.history_dir = Path(history_dir) if history_dir else Path(skills.directory).parent
        self.auto_promote_runs = max(2, int(auto_promote_runs))
        self.always_reflect = bool(always_reflect)
        self.strategy_evolver = strategy_evolver

    @property
    def history_path(self) -> Path:
        return self.history_dir / "evolution_history.jsonl"

    @property
    def report_path(self) -> Path:
        return self.history_dir / "evolution_report.md"

    @property
    def summaries_path(self) -> Path:
        return self.history_dir / "task_summaries.md"

    def _parameterize_actions(self, goal: str, actions: list[AgentAction]) -> tuple[list[AgentAction], bool]:
        """If the goal's search keyword matches a typed literal, replace with `{keyword}` so skill generalizes."""
        kw = _extract_quoted_or_keyword(goal)
        if not kw or len(kw) < 2:
            return actions, False
        changed = False
        out: list[AgentAction] = []
        for a in actions:
            if a.action == "type_text" and a.text.strip() == kw:
                data = a.model_dump()
                data["text"] = "{keyword}"
                out.append(AgentAction(**data))
                changed = True
            else:
                out.append(a)
        return out, changed

    def evolve_after_run(
        self,
        *,
        task_id: str,
        goal: str,
        status: str,
        step_records: list[dict[str, Any]],
        draft_skill_name: str = "",
        active_window: str = "",
        result: str = "",
        duration_s: float = 0.0,
        judge_verdict: dict[str, Any] | None = None,
        task_dir: str | Path | None = None,
    ) -> EvolutionResult:
        """Run automatic post-task distillation, skill optimization, reflection, and memory hygiene."""
        raw_steps = len([
            r for r in step_records
            if isinstance(r.get("action"), dict) and r["action"].get("action") not in ("done", "ask_human", "load_skill")
        ])
        optimal_actions, wasted, bottlenecks = distill_trajectory(step_records)
        opt_n = len(optimal_actions)
        eff = (opt_n / raw_steps) if raw_steps > 0 else 1.0

        res = EvolutionResult(
            task_id=task_id,
            goal=goal,
            status=status,
            raw_steps=raw_steps,
            optimal_steps=opt_n,
            efficiency=min(1.0, eff),
            wasted=wasted,
            distilled_actions=optimal_actions,
            bottlenecks=bottlenecks,
        )

        # 1. Auto-consolidate BoundedMemory if near ceiling (>= 78%) so learning never stalls
        if self.memory is not None:
            _, used, budget = self.memory.stats()
            if used >= int(budget * 0.78):
                pruned_n, _ = self.memory.consolidate()
                res.memory_pruned = pruned_n

        # 2. Distill & optimize skill card (shorter optimal steps replace bloated drafts!)
        if status == "done" and optimal_actions:
            sname = draft_skill_name or f"auto_{task_id}"
            existing = self.skills.get(sname)
            all_safe = all(classify_risk(a)[0] == RiskLevel.SAFE for a in optimal_actions)
            param_actions, has_params = self._parameterize_actions(goal, optimal_actions)
            triggers = extract_skill_triggers(goal, limit=6)

            # Replace existing draft whenever we have a shorter (or first) distilled trajectory
            if existing is None or len(param_actions) <= len(existing.steps):
                card = self.skills.create_draft(
                    name=sname,
                    description=goal[:80],
                    triggers=triggers,
                    actions=param_actions,
                    source=f"自我进化蒸馏 #{task_id} ({raw_steps}步->{opt_n}步)",
                )
                if existing is not None:
                    card.uses = existing.uses
                    card.status = existing.status
                    self.skills.save(card)
                res.skill_updated = sname

            # Safe auto-promotion:
            # - Only non-complex, zero-param, 100% SAFE skills with >= auto_promote_runs verified successes
            # - If goal names a specific chat group or website, require an actual click/type navigation step
            #   (don't promote a lucky [launch, extract_content] shortcut that only worked because the chat/tab was already open!)
            card_now = self.skills.get(sname)
            tier_now = analyze_complexity(goal).tier
            needs_nav_target = bool(_extract_chat_target(goal) or _target_site_for_goal(goal))
            has_nav_step = any(a.action in ("click_element", "type_text") for a in optimal_actions)
            if (
                card_now is not None
                and card_now.status == "draft"
                and all_safe
                and not has_params
                and tier_now != "complex"
                and (not needs_nav_target or has_nav_step)
            ):
                ep_count = 0
                if self.episodic is not None:
                    ep_hit = next((e for e in self.episodic._load() if e.get("skill_name") == sname), None)
                    ep_count = int((ep_hit or {}).get("success_count", 0))
                if ep_count >= self.auto_promote_runs and opt_n >= 1 and opt_n <= 8:
                    self.skills.promote_draft(sname)
                    res.skill_promoted = sname

            # 2b. Code-as-Skill Programmatic Experience Distillation (arXiv:2602.20867):
            #     If a verified SAFE `code_act` script succeeded in this run, distill it into an executable
            #     CodeSkill asset so future similar tasks run in milliseconds with 0 LLM calls!
            if self.code_skills is not None:
                from .codeact import audit_code_risk
                code_steps = [
                    a for a in optimal_actions
                    if a.action in ("code_act", "call_code_agent")
                    and a.code.strip()
                    and "Get-ChildItem -Path C:\\Users" not in a.code
                    and audit_code_risk(a.code, a.language or "python")[0] == RiskLevel.SAFE
                ]
                if code_steps:
                    best_code_act = code_steps[-1]
                    cs_name = best_code_act.target if (best_code_act.target and best_code_act.target.startswith("code_")) else f"code_{task_id}"
                    cs_card, cs_promoted = self.code_skills.distill_from_run(
                        name=cs_name,
                        goal=goal,
                        code=best_code_act.code,
                        language=best_code_act.language or "python",  # type: ignore[arg-type]
                        task_id=task_id,
                        auto_promote_runs=self.auto_promote_runs,
                    )
                    res.code_skill_distilled = cs_card.name
                    if cs_promoted:
                        res.code_skill_promoted = cs_card.name

        # 3. Deterministic lessons from repeated waste patterns (0ms, no LLM needed!)
        lessons_added = 0
        if self.episodic is not None and hasattr(self.episodic, "record_lesson"):
            for w in wasted[:3]:
                if any(k in w.reason for k in ("重复", "折返", "多余", "失败")):
                    self.episodic.record_lesson(
                        outcome="failure",
                        app=active_window or "Desktop",
                        action_sig=f"waste:{w.action}",
                        summary=f"进化复盘发现冗余步骤：{w.action}（{w.reason}）",
                        goal=goal,
                        avoidance="跳过该冗余动作，直接执行下一步有效操作",
                    )
                    lessons_added += 1

        # 4. Post-task LLM reflection & optimal-strategy synthesis
        #    When `always_reflect=True`, EVERY finished task (even 1-step or clean wins) gets an LLM summary & optimal plan!
        #    Otherwise (cost-saving mode), LLM runs on failures or waste >= 2 while clean runs still get deterministic summary.
        needs_reflection = self.always_reflect or status != "done" or len(wasted) >= 2
        if needs_reflection and self.reflector is not None and (self.always_reflect or raw_steps >= 2 or status != "done"):
            compact_trace = []
            for r in step_records[:25]:
                a = r.get("action") or {}
                if not isinstance(a, dict):
                    continue
                compact_trace.append({
                    "step": r.get("step"),
                    "action": a.get("action"),
                    "target": (a.get("target") or a.get("app_name") or a.get("keys") or a.get("text", "")[:24]),
                    "ver": r.get("verification"),
                    "ms": r.get("latency_ms"),
                })
            ref = self.reflector({
                "goal": goal,
                "status": status,
                "duration_s": round(float(duration_s), 2),
                "raw_steps": raw_steps,
                "optimal_steps": opt_n,
                "optimal_path": [_short_act(a) for a in optimal_actions[:10]],
                "result_preview": str(result or "")[:300],
                "judge_verdict": dict(judge_verdict or {}),
                "wasted": [{"step": w.step, "action": w.action, "reason": w.reason} for w in wasted[:8]],
                "trace": compact_trace,
            })
            if isinstance(ref, dict):
                res.reflection_summary = str(ref.get("summary") or "").strip()[:180]
                res.optimal_strategy = str(ref.get("optimal_strategy") or "").strip()[:240]
                res.inferred_rules = [
                    str(x).strip()[:100]
                    for x in (ref.get("inferred_rules") or [])
                    if str(x).strip()
                ][:3]
                if self.episodic is not None and hasattr(self.episodic, "record_lesson"):
                    for s_rule in (ref.get("success_rules") or [])[:2]:
                        txt = str(s_rule or "").strip()
                        if txt:
                            self.episodic.record_lesson(
                                outcome="success",
                                app=active_window or "Desktop",
                                action_sig=f"evolve_ok:{txt[:40]}",
                                summary=f"[进化捷径] {txt}",
                                goal=goal,
                            )
                            lessons_added += 1
                    for ir in res.inferred_rules[:2]:
                        self.episodic.record_lesson(
                            outcome="success",
                            app=active_window or "Desktop",
                            action_sig=f"evolve_rule:{ir[:40]}",
                            summary=f"[规律总结] {ir}",
                            goal=goal,
                        )
                        lessons_added += 1
                    for a_rule in (ref.get("avoid_rules") or [])[:2]:
                        if not isinstance(a_rule, dict):
                            continue
                        app_r = str(a_rule.get("app") or active_window or "Desktop")
                        act_r = str(a_rule.get("action") or "").strip()
                        why_r = str(a_rule.get("why") or "").strip()
                        ins_r = str(a_rule.get("instead") or "").strip()
                        if act_r or why_r:
                            self.episodic.record_lesson(
                                outcome="failure",
                                app=app_r,
                                action_sig=f"evolve_avoid:{act_r[:40]}",
                                summary=f"[进化避坑] {act_r}：{why_r}",
                                goal=goal,
                                avoidance=ins_r,
                            )
                            lessons_added += 1
                if self.memory is not None and (res.optimal_strategy or res.reflection_summary):
                    mem_note = res.optimal_strategy or res.reflection_summary
                    self.memory.add(f"[进化最优] {goal[:18]}: {mem_note[:75]}", auto_consolidate=True)

        # 5. Universal Post-Task Summary (ALWAYS generated for EVERY task — 0 exceptions!)
        path_preview = " -> ".join(_short_act(a) for a in optimal_actions[:6]) or "直达终态"
        if not res.task_summary:
            if res.reflection_summary:
                res.task_summary = res.reflection_summary
            elif status == "done":
                res.task_summary = (
                    f"任务已完成（{raw_steps}步 -> 最优{opt_n}步，有效率 {int(round(res.efficiency * 100))}%，"
                    f"耗时 {duration_s:.1f}s）；有效链路：{path_preview}。"
                )
            elif status == "ask_human":
                res.task_summary = (
                    f"任务在 {raw_steps} 步（{duration_s:.1f}s）后合规停机请求人工确认：{str(result or '')[:90]}。"
                )
            else:
                res.task_summary = (
                    f"任务以 `{status}` 结束（{raw_steps}步，冗余 {len(wasted)} 处，耗时 {duration_s:.1f}s），"
                    f"主要问题：{wasted[0].reason if wasted else str(result or '未完成')[:60]}。"
                )
        if not res.optimal_strategy:
            if status == "done" and optimal_actions:
                res.optimal_strategy = f"下次直接复用蒸馏后的 {opt_n} 步最优链路：{path_preview}"
            elif wasted:
                res.optimal_strategy = f"跳过冗余步骤（{wasted[0].action}: {wasted[0].reason}），按最短链路执行"
            elif status == "ask_human":
                res.optimal_strategy = "保持安全/前置校验，缺前提或涉高危动作时尽早 1~3 步明确询问用户"
            else:
                res.optimal_strategy = "结合失败节点换用直达工具或 CodeAct，避免同类重试"
        if not res.inferred_rules and wasted:
            res.inferred_rules = [f"避免在 {active_window or '当前窗口'} 中触发「{w.action}」({w.reason})" for w in wasted[:2]]

        # 6. Champion / Challenger ledger + per-task post_task_summary.md + rolling task_summaries.md
        try:
            from ..strategy_evolver import RunTelemetry, StrategyEvolver

            se = self.strategy_evolver or StrategyEvolver(
                self.history_dir / "strategy_evolution",
                strategist_llm=None,  # LLM summary already computed above without double-billing!
            )
            is_code_only = bool(optimal_actions and all(a.action in ("code_act", "call_code_agent", "system_info") for a in optimal_actions))
            base_score = (100.0 * res.efficiency - len(wasted) * 4.0 - min(30.0, float(duration_s) * 0.15)) if status == "done" else (
                35.0 if status == "ask_human" else max(-50.0, -10.0 - len(wasted) * 3.0)
            )
            tel = RunTelemetry(
                task_id=task_id,
                goal=goal,
                status=status,
                domain="code" if is_code_only else "desktop",
                score=round(base_score, 3),
                duration_s=round(float(duration_s), 2),
                steps=raw_steps,
                metrics={
                    "raw_steps": raw_steps,
                    "optimal_steps": opt_n,
                    "efficiency": round(res.efficiency, 3),
                    "wasted_steps": len(wasted),
                    "judge_passed": (judge_verdict or {}).get("passed"),
                },
                events=[f"Step {w.step} {w.action}: {w.reason}" for w in wasted[:6]],
                result_preview=str(result or "")[:240],
            )
            per_task_md = (Path(task_dir) / "post_task_summary.md") if task_dir else None
            rep, champ = se.summarize_and_record(
                task_id,
                tel,
                summary_file=None,
                propose_next=False,
            )
            # Persist the richer LLM/distilled summary directly into post_task_summary.md & rolling task_summaries.md
            rep.summary = res.task_summary
            rep.optimal_plan = res.optimal_strategy
            rep.inferred_rules = list(res.inferred_rules)
            if res.reflection_summary:
                rep.source = "llm_postmortem_reflector"
            if champ.optimal_plan != res.optimal_strategy and rep.decision in ("baseline", "promoted"):
                champ.optimal_plan = res.optimal_strategy
                se._save_champion(task_id, champ)
            if per_task_md is not None:
                per_task_md.parent.mkdir(parents=True, exist_ok=True)
                per_task_md.write_text(rep.to_markdown(), encoding="utf-8")
                res.summary_path = str(per_task_md)
            else:
                res.summary_path = str(se.task_dir(task_id) / "latest_summary.md")
            res.champion_decision = rep.decision
        except Exception as exc:  # noqa: BLE001
            log.debug("StrategyEvolver 归档跳过: %s", exc)

        self._append_task_summary_md(res)
        res.lessons_added = lessons_added
        self._append_history(res)
        return res

    def _append_task_summary_md(self, res: EvolutionResult) -> None:
        """Append one concise Markdown block per finished task to `task_summaries.md`."""
        try:
            self.history_dir.mkdir(parents=True, exist_ok=True)
            is_new = not self.summaries_path.exists()
            with self.summaries_path.open("a", encoding="utf-8") as fh:
                if is_new:
                    fh.write("# 全任务自动总结与最优方案库\n\n")
                fh.write(
                    f"## [{time.strftime('%Y-%m-%d %H:%M:%S')}] {res.task_id} (`{res.status}` | {res.raw_steps}→{res.optimal_steps}步)\n"
                    f"- **目标**：{res.goal}\n"
                    f"- **任务总结**：{res.task_summary}\n"
                    f"- **最优方案**：{res.optimal_strategy}\n"
                )
                if res.inferred_rules:
                    fh.write(f"- **摸清规律**：{'；'.join(res.inferred_rules)}\n")
                fh.write("\n")
        except OSError:
            pass

    def _append_history(self, res: EvolutionResult) -> None:
        try:
            self.history_dir.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(res.to_dict(), ensure_ascii=False) + "\n")
        except OSError:
            pass

    def load_history(self, limit: int = 30) -> list[dict[str, Any]]:
        if not self.history_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for ln in self.history_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except ValueError:
                continue
        return rows[-limit:]

    def evolve_from_logs(self, logs_root: str | Path) -> dict[str, Any]:
        """Offline batch evolution: scan all `task_*/steps.jsonl` and produce an aggregated report."""
        root = Path(logs_root)
        results: list[EvolutionResult] = []
        if root.exists():
            for steps_file in sorted(root.glob("task_*/steps.jsonl")):
                tid = steps_file.parent.name.removeprefix("task_")
                rows: list[dict[str, Any]] = []
                for ln in steps_file.read_text(encoding="utf-8").splitlines():
                    try:
                        rows.append(json.loads(ln))
                    except ValueError:
                        continue
                if not rows:
                    continue
                last_act = (rows[-1].get("action") or {}).get("action", "")
                st = "done" if last_act == "done" else "incomplete"
                goal_hint = tid
                # Try to recover goal text from existing skill draft or episodic memory
                draft = self.skills.get(f"auto_{tid}")
                if draft is not None and draft.description:
                    goal_hint = draft.description
                ev = self.evolve_after_run(
                    task_id=tid,
                    goal=goal_hint,
                    status=st,
                    step_records=rows,
                    draft_skill_name=f"auto_{tid}",
                )
                results.append(ev)

        report_md = self._render_report(results)
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(report_md, encoding="utf-8")
        return {
            "tasks_analyzed": len(results),
            "avg_efficiency": round(sum(r.efficiency for r in results) / max(1, len(results)), 3),
            "total_wasted_steps": sum(len(r.wasted) for r in results),
            "report_path": str(self.report_path),
            "results": [r.to_dict() for r in results],
        }

    @staticmethod
    def _render_report(results: list[EvolutionResult]) -> str:
        lines = [
            "# GUI 智能体自我进化报告\n",
            f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')} | 复盘任务数：{len(results)}\n",
            "| 任务 | 状态 | 原始步数 | 蒸馏最优步数 | 有效率 | 冗余步 | 进化结论 |\n",
            "|---|---|---:|---:|---:|---:|---|\n",
        ]
        for r in results:
            note = r.reflection_summary or (r.wasted[0].reason if r.wasted else "路径已达最优")
            lines.append(
                f"| {r.task_id[:28]} | {r.status} | {r.raw_steps} | {r.optimal_steps} | "
                f"{int(round(r.efficiency * 100))}% | {len(r.wasted)} | {note[:48]} |\n"
            )
        return "".join(lines)
