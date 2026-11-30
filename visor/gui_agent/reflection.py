"""Live Trajectory Reflection module (3-case verdict: OFF_TRACK / ON_TRACK / COMPLETED).

Adapted from Agent-S3 (`gui_agents/s3/agents/worker.py._generate_reflection` &
`PROCEDURAL_MEMORY.REFLECTION_ON_TRAJECTORY`):
- Layer 1 (0ms Deterministic Fast Reflector): runs every step to catch app drift,
  repeated failures, A<->B loops, or already-completed Blackboard milestones with zero latency.
- Layer 2 (LLM Trajectory Reflector): invoked ONLY when stuck/failed or periodically on long runs,
  preserving Agent-S3's strict 3-case contract (diagnose *why* off-track without micromanaging,
  and recognize CodeAgent file/process edits as legitimate progress).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Literal

from ..decision.llm_client import chat, extract_json
from .blackboard import TaskBlackboard

log = logging.getLogger(__name__)

ReflectionVerdict = Literal["ON_TRACK", "OFF_TRACK", "COMPLETED"]

REFLECTION_SYSTEM_PROMPT = """你是桌面智能体的轨迹反思专家（借鉴 Agent-S3 REFLECTION_ON_TRAJECTORY）。
你会收到任务目标、最近执行轨迹、当前活动窗口与共享黑板状态。
注意：系统内置了 CodeAgent，文件改写、窗口重启或脚本输出均属于正常合法结果，不要误判为出错。

你必须严格输出 JSON，判定为以下三种情况之一：
{
  "verdict": "OFF_TRACK | ON_TRACK | COMPLETED",
  "message": "简明扼要的反思结论（<=80字）"
}
规则：
1. OFF_TRACK：轨迹出现原地踏步、失败循环、停在无关窗口/页面或偏离目标，明确指出**为什么偏离**（不要强行指定单一具体按钮）。
2. ON_TRACK：进展正常，简短确认继续推进即可。
3. COMPLETED：从黑板结果、CodeAgent 核验输出或页面状态判断任务已实质完成，提醒执行器立即收尾输出 done。"""


@dataclass
class ReflectionResult:
    verdict: ReflectionVerdict
    message: str
    source: str = "deterministic"  # deterministic | llm


def fast_reflect(
    *,
    goal: str,
    active_window: str,
    completed_steps: list[str],
    last_result: str,
    no_progress: int,
    blackboard: TaskBlackboard | None = None,
) -> ReflectionResult:
    """0ms deterministic trajectory check covering the highest-signal off-track & completion cues."""
    if no_progress >= 2:
        return ReflectionResult(
            verdict="OFF_TRACK",
            message=f"已连续 {no_progress} 步未产生有效推进（当前窗口：{active_window[:28] or '未知'}），请切换思路、改用 code_act/call_code_agent 或在前提缺失时 ask_human。",
            source="deterministic",
        )
    if blackboard is not None and blackboard.has_verified_code_done():
        goal_low = goal.casefold()
        needs_gui_open = any(k in goal_low for k in ("notepad++", "截图", "全屏", "知乎", "qq", "微信"))
        if not needs_gui_open:
            return ReflectionResult(
                verdict="COMPLETED",
                message="CodeAgent 已核验完成并在黑板写入结果与产物，可直接汇总信息并输出 done。",
                source="deterministic",
            )
    if "未找到" in last_result or "failed" in last_result.casefold():
        return ReflectionResult(
            verdict="OFF_TRACK",
            message=f"上一步执行受阻（{last_result[:70]}），优先检查窗口焦点、改用 UIA `#编号` 控件或换用 CodeAgent。",
            source="deterministic",
        )
    return ReflectionResult(verdict="ON_TRACK", message="轨迹推进正常，继续执行。", source="deterministic")


def make_trajectory_reflector(
    planner_endpoint: Any,
) -> Callable[[dict[str, Any]], ReflectionResult] | None:
    """Create an optional LLM-backed 3-case TrajectoryReflector for stuck/long-horizon runs."""
    if (
        planner_endpoint is None
        or not getattr(planner_endpoint, "base_url", "")
        or not getattr(planner_endpoint, "model", "")
        or getattr(planner_endpoint, "provider", "") == "chinese_decision"
    ):
        return None

    def _reflect(payload: dict[str, Any]) -> ReflectionResult:
        try:
            raw = chat(planner_endpoint, REFLECTION_SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False))
            parsed = extract_json(raw)
            if isinstance(parsed, dict):
                v = str(parsed.get("verdict") or "ON_TRACK").strip().upper()
                if v not in ("ON_TRACK", "OFF_TRACK", "COMPLETED"):
                    v = "ON_TRACK"
                msg = str(parsed.get("message") or "").strip()[:140] or "继续推进"
                return ReflectionResult(verdict=v, message=msg, source="llm")  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            log.warning("轨迹反思模型调用失败（%s），回退规则反思", type(exc).__name__)
        return ReflectionResult(verdict="ON_TRACK", message="继续推进", source="deterministic")

    return _reflect
