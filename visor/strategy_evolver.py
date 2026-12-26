"""Universal Post-Task Summarizer & Dual-Brain Strategy Evolver (Games + General Tasks).

Closes the "Explore -> Telemetry -> LLM Optimal Strategy Analysis -> A/B Verify -> Promote/Rollback" loop:

1. **Universal Post-Task Summarization (for EVERY task, not only games)**:
   - Summarizes every completed/stopped task (`RunTelemetry` -> `TaskSummaryReport`), extracting:
     - `summary`: what happened & objective outcome
     - `inferred_rules`: rules/mechanics discovered during execution
     - `what_worked` & `bottlenecks`: concrete wins vs wasted time/crashes/retries
     - `optimal_plan`: the distilled best-known approach for next time
   - Persists human-readable Markdown ledgers (`EVOLUTION.md` + `post_task_summary.md`) and
     structured JSONL (`evolution_log.jsonl`) + `champion.json`, and optionally syncs into
     `GameExperienceStore` and `BoundedMemory`.

2. **Champion / Challenger Strategy Evolution (Fast-Loop Execution + Slow-Brain LLM Coach)**:
   - After each episode (e.g., racing lap, strategy match, or multi-step desktop workflow),
     the slow-brain LLM (`make_universal_strategist_llm`) inspects structured telemetry +
     champion vs challenger history and proposes an improved strategy (`candidate_params`
     clamped to safe bounds and/or AST-audited Python policy hints).
   - Runs A/B verification against the real/simulated environment:
     - Strictly higher objective score -> **PROMOTE** as new Champion
     - Equal/lower score -> **ROLLBACK** to Champion and log the failed hypothesis so the
       LLM avoids repeating dead-end experiments.
   - Supports distilling champion trajectories directly into `ReturnConditionedLinearPolicy`
     (`visor/game_rl.py`) for 5μs CPU-only execution.

3. **Built-in `MiniKartTrackEnv`**:
   - Zero-dependency, pure-CPU 4-sector drift karting environment (Straight -> Hairpin -> S-Curve
     -> Fast Sweep -> Final Straight) with realistic wall collisions, drift boost charging, and
     nitro deployment, enabling instant closed-loop verification of self-evolution without a GPU.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

from .decision.llm_client import chat, extract_json
from .game_rl import ReturnConditionedLinearPolicy
from .game_runtime import ExperienceReplayBuffer, GameExperienceEntry, GameExperienceStore

if TYPE_CHECKING:
    from .gui_agent.memory import BoundedMemory

log = logging.getLogger(__name__)


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", str(name or "task").strip()).strip("_")
    return slug[:64] or "task"


# ---------------------------------------------------------------------------
# 1. Data Models: RunTelemetry, TaskSummaryReport, ChampionStrategy
# ---------------------------------------------------------------------------


@dataclass
class RunTelemetry:
    """Normalized post-run record shared across desktop GUI tasks, code tasks, and game episodes."""

    task_id: str
    goal: str
    status: str  # done | ask_human | failed | timeout | completed | crashed
    domain: str = "desktop"  # desktop | code | game
    score: float = 0.0  # higher is strictly better (e.g. -lap_time_s, win_rate*100, efficiency*100)
    duration_s: float = 0.0
    steps: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)
    strategy_version: int = 0
    strategy_params: dict[str, Any] = field(default_factory=dict)
    result_preview: str = ""
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskSummaryReport:
    """Structured post-task summary & optimal-strategy synthesis produced after EVERY run."""

    task_id: str
    goal: str
    domain: str
    status: str
    score: float
    summary: str
    optimal_plan: str
    inferred_rules: list[str] = field(default_factory=list)
    what_worked: list[str] = field(default_factory=list)
    bottlenecks: list[str] = field(default_factory=list)
    candidate_params: dict[str, Any] = field(default_factory=dict)
    candidate_hypothesis: str = ""
    decision: str = "recorded"  # baseline | promoted | rolled_back | recorded
    score_delta: float = 0.0
    champion_score: float = 0.0
    strategy_version: int = 0
    source: str = "deterministic_summarizer"
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"# 任务复盘与最优方案总结：{self.task_id}",
            "",
            f"- **时间**：{self.timestamp} | **领域**：`{self.domain}` | **状态**：`{self.status}`",
            f"- **目标**：{self.goal}",
            f"- **客观评分**：`{self.score:.3f}`（冠军分 `{self.champion_score:.3f}`，变化 `{self.score_delta:+.3f}`，判定：`{self.decision}`）",
            f"- **分析来源**：`{self.source}`",
            "",
            "## 一、本轮执行总结",
            self.summary or "已完成执行并归档记录。",
            "",
            "## 二、最优执行方案（供下次直接复用）",
            self.optimal_plan or "保持当前有效路径。",
            "",
        ]
        if self.inferred_rules:
            lines.append("## 三、本轮摸清的规律 / 规则")
            lines.extend(f"- {r}" for r in self.inferred_rules)
            lines.append("")
        if self.what_worked:
            lines.append("## 四、有效做法")
            lines.extend(f"- {w}" for w in self.what_worked)
            lines.append("")
        if self.bottlenecks:
            lines.append("## 五、瓶颈与翻车点")
            lines.extend(f"- {b}" for b in self.bottlenecks)
            lines.append("")
        if self.candidate_params:
            lines.append("## 六、下一轮候选调优参数")
            lines.append(f"- **调优假设**：{self.candidate_hypothesis or '针对本轮瓶颈微调控制参数'}")
            lines.append(f"- **参数**：`{json.dumps(self.candidate_params, ensure_ascii=False)}`")
            lines.append("")
        return "\n".join(lines)


@dataclass
class ChampionStrategy:
    """Persisted best-known strategy for a game or recurring task."""

    name: str
    goal: str
    domain: str = "game"
    version: int = 0
    best_score: float = -1e18
    params: dict[str, Any] = field(default_factory=dict)
    optimal_plan: str = ""
    inferred_rules: list[str] = field(default_factory=list)
    runs_total: int = 0
    promotions: int = 0
    rollbacks: int = 0
    updated_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 2. Slow-Brain LLM Strategist & Deterministic Fallback Summarizer
# ---------------------------------------------------------------------------

_UNIVERSAL_STRATEGIST_SYSTEM = """你是通用智能体与游戏 AI 的「赛后总工程师兼策略进化教练」（Slow-Brain Strategist）。
无论刚结束的是一局赛车/策略游戏，还是一个桌面/代码任务，你都要做 3 件事：
1. 用 1~2 句话客观总结本轮执行结果（绝不美化失败）。
2. 从遥测数据、分段耗时、撞墙/失误事件或冗余步骤中，反推出环境的真实规律（inferred_rules）与当前最优执行方案（optimal_plan）。
3. 如果输入中提供了 `param_bounds`（可调参数范围），必须结合历史冠军成绩和最近失败实验，给出一个有明确因果依据的下一轮候选参数 `candidate_params`（每个数值严格落在 `[min, max]` 区间内），力求在下一轮刷新冠军分！

输出严格 JSON（禁止多余文本）：
{
  "summary": "1~2句客观总结本轮表现与成绩（<=100字）",
  "optimal_plan": "基于目前所有已知规律归纳出的最优执行方案（<=160字）",
  "inferred_rules": ["摸清的环境/游戏/界面规律1", "规律2"],
  "what_worked": ["本轮有效做法1"],
  "bottlenecks": ["本轮主要耗时/撞墙/失误瓶颈1"],
  "candidate_hypothesis": "为什么下一轮这样改参数/策略会更优（<=80字）",
  "candidate_params": {"仅当输入包含 param_bounds 时填写具体数值参数": 0.5}
}"""


def make_universal_strategist_llm(
    endpoint: Any,
) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    """Build a slow-brain LLM strategist backed by any configured chat endpoint (e.g. deepseek-flash)."""
    if (
        endpoint is None
        or not getattr(endpoint, "base_url", "")
        or not getattr(endpoint, "model", "")
        or getattr(endpoint, "provider", "") == "chinese_decision"
    ):
        return None

    def _strategize(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            raw = chat(
                endpoint,
                _UNIVERSAL_STRATEGIST_SYSTEM,
                json.dumps(payload, ensure_ascii=False),
                temperature=0.2,
                json_mode=True,
            )
            parsed = extract_json(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception as exc:  # noqa: BLE001
            log.warning("通用策略进化 LLM 调用失败（%s），自动回退确定性总结", type(exc).__name__)
            return {}

    return _strategize


def clamp_params(
    raw_params: dict[str, Any],
    base_params: dict[str, Any],
    param_bounds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Merge and clamp candidate numeric parameters safely into declared `[lo, hi]` bounds."""
    out = dict(base_params)
    if not isinstance(raw_params, dict):
        return out
    bounds = param_bounds or {}
    for k, v in raw_params.items():
        if bounds and k not in bounds:
            continue
        if isinstance(v, bool):
            out[k] = v
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv):
            continue
        if k in bounds:
            lo, hi = bounds[k]
            fv = max(float(lo), min(float(hi), fv))
        out[k] = round(fv, 4)
    return out


def deterministic_task_summary(
    telemetry: RunTelemetry,
    *,
    champion: ChampionStrategy | None = None,
    param_bounds: dict[str, tuple[float, float]] | None = None,
    recent_runs: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Zero-latency deterministic fallback summarizer & heuristic parameter proposer."""
    metrics = telemetry.metrics or {}
    events = list(telemetry.events or [])
    crashes = int(metrics.get("crashes", 0) or 0)
    wasted_n = int(metrics.get("wasted_steps", 0) or 0)
    lap_s = metrics.get("lap_time_s")

    what_worked: list[str] = []
    bottlenecks: list[str] = []
    rules: list[str] = []

    if telemetry.status in ("done", "completed"):
        what_worked.append(
            f"在 {telemetry.steps} 步 / {telemetry.duration_s:.1f}s 内达成目标（评分 {telemetry.score:.2f}）"
        )
    else:
        bottlenecks.append(f"本轮未完全闭环（状态={telemetry.status}，共 {telemetry.steps} 步）")

    if crashes > 0:
        bottlenecks.append(f"共发生 {crashes} 次撞墙/失控惩罚，明显拖慢速度")
        rules.append("急弯入弯速度过高或漂移触发过晚会导致撞墙停顿，应提前减速并尽早入漂")
    if wasted_n > 0:
        bottlenecks.append(f"存在 {wasted_n} 步冗余或失败重试步骤")
        rules.append("优先复用已验证捷径与零延迟门控，跳过重复探测和无效点击")
    if metrics.get("nitro_wasted", 0) or (metrics.get("nitro_used", 0) == 0 and telemetry.domain == "game"):
        bottlenecks.append("氮气资源未在长直道充分利用")
        rules.append("在直道且集气已满时应尽早释放氮气提升均速")
    for ev in events[:3]:
        if any(k in ev for k in ("撞墙", "失败", "超时", "未通过", "冗余", "卡住")):
            if ev not in bottlenecks:
                bottlenecks.append(ev[:90])

    if lap_s is not None:
        summary = (
            f"本轮单圈耗时 {float(lap_s):.2f}s（撞墙 {crashes} 次，氮气 {metrics.get('nitro_used', 0)} 次，"
            f"综合分 {telemetry.score:.2f}）。"
        )
    else:
        summary = (
            f"任务「{telemetry.goal[:36]}」以 `{telemetry.status}` 结束，"
            f"共 {telemetry.steps} 步、耗时 {telemetry.duration_s:.1f}s，客观评分 {telemetry.score:.2f}。"
        )

    optimal_plan = (
        champion.optimal_plan
        if champion and champion.optimal_plan and champion.best_score >= telemetry.score
        else (
            "保持当前已验证的高效执行路径"
            if not bottlenecks
            else f"针对「{bottlenecks[0][:40]}」提前规避并压缩冗余操作，复跑验证成绩提升。"
        )
    )

    cand_params: dict[str, Any] = {}
    cand_hyp = ""
    if param_bounds and telemetry.strategy_params:
        base = dict(champion.params if (champion and champion.params) else telemetry.strategy_params)
        cand_params = dict(base)
        # Domain-aware deterministic hill-climbing for racing / numeric control params
        # Supports BOTH MiniKartTrackEnv keys AND real SuperTuxKart `STK_PARAM_BOUNDS` keys!
        if crashes > 0:
            if "drift_curvature_thresh" in cand_params:
                cand_params["drift_curvature_thresh"] = float(cand_params["drift_curvature_thresh"]) - 0.14
            if "corner_brake_gain" in cand_params:
                cand_params["corner_brake_gain"] = float(cand_params["corner_brake_gain"]) + 0.16
            if "steer_gain" in cand_params:
                cand_params["steer_gain"] = float(cand_params["steer_gain"]) + (0.06 if "kd_damp" in cand_params else 0.12)
            if "kd_damp" in cand_params:
                cand_params["kd_damp"] = float(cand_params["kd_damp"]) + 0.12
            if "lookahead_px" in cand_params:
                cand_params["lookahead_px"] = float(cand_params["lookahead_px"]) + 2.0
            if "max_hold_ms" in cand_params:
                cand_params["max_hold_ms"] = float(cand_params["max_hold_ms"]) - 8.0
            if "deadzone" in cand_params:
                cand_params["deadzone"] = float(cand_params["deadzone"]) - 0.005
            cand_hyp = "本轮发生撞墙/偏离，增大阻尼与前瞻距离并缩短单次按键上限以提升过弯稳定性"
        else:
            # Zero crashes: push straight-line speed, sharper corner response & tighter lookahead
            if "base_throttle" in cand_params:
                cand_params["base_throttle"] = float(cand_params["base_throttle"]) + 0.08
            if "nitro_straight_thresh" in cand_params:
                cand_params["nitro_straight_thresh"] = float(cand_params["nitro_straight_thresh"]) - 0.15
            if "corner_brake_gain" in cand_params:
                cand_params["corner_brake_gain"] = float(cand_params["corner_brake_gain"]) - 0.06
            if "lookahead_px" in cand_params:
                cand_params["lookahead_px"] = float(cand_params["lookahead_px"]) - 1.5
            if "max_hold_ms" in cand_params:
                cand_params["max_hold_ms"] = float(cand_params["max_hold_ms"]) + 6.0
            if "kd_damp" in cand_params:
                cand_params["kd_damp"] = float(cand_params["kd_damp"]) - 0.08
            if "local_model_weight" in cand_params:
                cand_params["local_model_weight"] = float(cand_params["local_model_weight"]) + 0.04
            cand_hyp = "已实现零撞墙，适度收紧前瞻并释放转向节奏/油门上限以继续压低单圈耗时"
        # Perturb slightly if identical to an already-tried parameter vector
        tried = {json.dumps(r.get("strategy_params") or {}, sort_keys=True) for r in recent_runs}
        tried.add(json.dumps(clamp_params(telemetry.strategy_params, base, param_bounds), sort_keys=True))
        cand_params = clamp_params(cand_params, base, param_bounds)
        if json.dumps(cand_params, sort_keys=True) in tried:
            bounds = list(param_bounds.items())
            offset = len(recent_runs) % len(bounds)
            steps = (0.12, -0.10) if len(recent_runs) % 2 == 0 else (-0.10, 0.12)
            for pk, (lo, hi) in bounds[offset:] + bounds[:offset]:
                alternatives = (
                    {**cand_params, pk: round(max(lo, min(hi, float(cand_params.get(pk, (lo + hi) / 2.0)) + step * (hi - lo))), 4)}
                    for step in steps
                )
                alternative = next((params for params in alternatives if json.dumps(params, sort_keys=True) not in tried), None)
                if alternative is not None:
                    cand_params = alternative
                    break

    return {
        "summary": summary,
        "optimal_plan": optimal_plan,
        "inferred_rules": rules[:3],
        "what_worked": what_worked[:3],
        "bottlenecks": bottlenecks[:4],
        "candidate_hypothesis": cand_hyp,
        "candidate_params": cand_params,
    }


# ---------------------------------------------------------------------------
# 3. StrategyEvolver: Universal Post-Task Summary + Champion/Challenger Loop
# ---------------------------------------------------------------------------


class StrategyEvolver:
    """Universal post-task summarizer and Champion/Challenger evolutionary coach.

    Works for BOTH:
    - Any one-shot desktop/code task (guarantees a structured post-task summary + optimal plan
      saved to disk and synced into long-term memory after EVERY run).
    - Iterative games / continuous control tasks (`evolve_loop`: explores -> summarizes telemetry ->
      LLM proposes improved strategy -> verifies challenger -> promotes if strictly better or
      rolls back + records pitfall -> optionally distills into fast CPU RL policy).
    """

    def __init__(
        self,
        root_dir: str | Path = "logs/strategy_evolution",
        *,
        strategist_llm: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        experience_store: GameExperienceStore | None = None,
        memory: BoundedMemory | None = None,
        task_dirs: dict[str, Path] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.strategist_llm = strategist_llm
        self.experience_store = experience_store
        self.memory = memory
        self._task_dirs = dict(task_dirs or {})

    def task_dir(self, name: str) -> Path:
        d = self._task_dirs.get(name, self.root_dir / _safe_slug(name))
        d.mkdir(parents=True, exist_ok=True)
        return d

    def load_champion(self, name: str, *, goal: str = "", domain: str = "game") -> ChampionStrategy:
        p = self.task_dir(name) / "champion.json"
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return ChampionStrategy(**data)
            except Exception:  # noqa: BLE001
                pass
        return ChampionStrategy(name=name, goal=goal, domain=domain)

    def _save_champion(self, name: str, champ: ChampionStrategy) -> None:
        p = self.task_dir(name) / "champion.json"
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(champ.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    def load_history(self, name: str, limit: int = 30) -> list[dict[str, Any]]:
        p = self.task_dir(name) / "evolution_log.jsonl"
        if not p.exists():
            return []
        rows: list[dict[str, Any]] = []
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except ValueError:
                continue
        return rows[-limit:]

    def summarize_and_record(
        self,
        name: str,
        telemetry: RunTelemetry,
        *,
        param_bounds: dict[str, tuple[float, float]] | None = None,
        summary_file: str | Path | None = None,
        propose_next: bool = True,
    ) -> tuple[TaskSummaryReport, ChampionStrategy]:
        """Summarize ANY finished run (desktop/code/game), update Champion/Rollback state, and persist Markdown."""
        champ = self.load_champion(name, goal=telemetry.goal, domain=telemetry.domain)
        if not champ.goal and telemetry.goal:
            champ.goal = telemetry.goal
        history = self.load_history(name, limit=12)

        # 1. Champion vs Challenger objective comparison
        prev_best = champ.best_score
        champ.runs_total += 1
        if champ.version == 0 or prev_best <= -1e17:
            decision = "baseline"
            score_delta = 0.0
            champ.version = 1
            champ.best_score = float(telemetry.score)
            if telemetry.strategy_params:
                champ.params = dict(telemetry.strategy_params)
        elif telemetry.score > prev_best + 1e-6:
            decision = "promoted"
            score_delta = round(float(telemetry.score) - float(prev_best), 4)
            champ.version += 1
            champ.promotions += 1
            champ.best_score = float(telemetry.score)
            if telemetry.strategy_params:
                champ.params = dict(telemetry.strategy_params)
        else:
            decision = "rolled_back" if telemetry.strategy_params else "recorded"
            score_delta = round(float(telemetry.score) - float(prev_best), 4)
            if decision == "rolled_back":
                champ.rollbacks += 1

        # 2. Slow-brain LLM analysis (with deterministic fallback)
        source = "deterministic_summarizer"
        llm_out: dict[str, Any] = {}
        if self.strategist_llm is not None:
            payload: dict[str, Any] = {
                "telemetry": telemetry.to_dict(),
                "decision_this_round": decision,
                "score_delta_vs_champion": score_delta,
                "champion": champ.to_dict(),
                "recent_history": [
                    {
                        "round": i + 1,
                        "status": r.get("status"),
                        "score": r.get("score"),
                        "decision": r.get("decision"),
                        "params": r.get("strategy_params"),
                        "bottlenecks": (r.get("bottlenecks") or [])[:2],
                    }
                    for i, r in enumerate(history[-6:])
                ],
            }
            if param_bounds and propose_next:
                payload["param_bounds"] = {k: [lo, hi] for k, (lo, hi) in param_bounds.items()}
            try:
                raw_llm = self.strategist_llm(payload)
                if isinstance(raw_llm, dict) and (raw_llm.get("summary") or raw_llm.get("optimal_plan")):
                    llm_out = raw_llm
                    source = "llm_strategist"
            except Exception as exc:  # noqa: BLE001
                log.warning("strategist_llm 执行异常（%s），使用确定性总结", type(exc).__name__)

        det_out = deterministic_task_summary(
            telemetry,
            champion=champ,
            param_bounds=param_bounds if propose_next else None,
            recent_runs=history,
        )

        summary_txt = str(llm_out.get("summary") or det_out["summary"]).strip()[:240]
        optimal_plan = str(llm_out.get("optimal_plan") or det_out["optimal_plan"]).strip()[:320]
        inferred_rules = [
            str(x).strip()[:120]
            for x in (llm_out.get("inferred_rules") or det_out["inferred_rules"])
            if str(x).strip()
        ][:4]
        what_worked = [
            str(x).strip()[:120]
            for x in (llm_out.get("what_worked") or det_out["what_worked"])
            if str(x).strip()
        ][:4]
        bottlenecks = [
            str(x).strip()[:120]
            for x in (llm_out.get("bottlenecks") or det_out["bottlenecks"])
            if str(x).strip()
        ][:4]

        cand_params: dict[str, Any] = {}
        cand_hyp = ""
        if propose_next and param_bounds:
            base_for_next = dict(champ.params or telemetry.strategy_params)
            raw_cand = llm_out.get("candidate_params") if isinstance(llm_out.get("candidate_params"), dict) else {}
            if raw_cand:
                cand_params = clamp_params(raw_cand, base_for_next, param_bounds)
                cand_hyp = str(llm_out.get("candidate_hypothesis") or "LLM 基于赛后遥测生成的候选最优参数").strip()[:160]
            else:
                cand_params = clamp_params(det_out.get("candidate_params") or {}, base_for_next, param_bounds)
                cand_hyp = str(det_out.get("candidate_hypothesis") or "").strip()[:160]

        # Update champion knowledge with newly discovered rules & optimal plan
        if decision in ("baseline", "promoted") or not champ.optimal_plan:
            champ.optimal_plan = optimal_plan
        for r in inferred_rules:
            if r not in champ.inferred_rules:
                champ.inferred_rules.append(r)
        champ.inferred_rules = champ.inferred_rules[-12:]
        champ.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self._save_champion(name, champ)

        report = TaskSummaryReport(
            task_id=telemetry.task_id,
            goal=telemetry.goal,
            domain=telemetry.domain,
            status=telemetry.status,
            score=round(float(telemetry.score), 4),
            summary=summary_txt,
            optimal_plan=optimal_plan,
            inferred_rules=inferred_rules,
            what_worked=what_worked,
            bottlenecks=bottlenecks,
            candidate_params=cand_params,
            candidate_hypothesis=cand_hyp,
            decision=decision,
            score_delta=score_delta,
            champion_score=round(float(champ.best_score), 4),
            strategy_version=champ.version,
            source=source,
        )

        # 3. Persist JSONL history + per-task Markdown + Evolution Ledger Markdown
        tdir = self.task_dir(name)
        log_row = report.to_dict()
        log_row["strategy_params"] = dict(telemetry.strategy_params)
        log_row["metrics"] = dict(telemetry.metrics)
        with (tdir / "evolution_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(log_row, ensure_ascii=False) + "\n")

        if summary_file is not None:
            sf = Path(summary_file)
            sf.parent.mkdir(parents=True, exist_ok=True)
            sf.write_text(report.to_markdown(), encoding="utf-8")
        else:
            (tdir / "latest_summary.md").write_text(report.to_markdown(), encoding="utf-8")

        self._write_evolution_markdown(name, champ, self.load_history(name, limit=40))

        # 4. Sync distilled wisdom into GameExperienceStore & BoundedMemory
        if self.experience_store is not None:
            outcome = "win" if decision in ("baseline", "promoted") and telemetry.status in ("done", "completed") else (
                "pitfall" if decision == "rolled_back" else "neutral"
            )
            reward = 1.0 if decision == "promoted" else (-0.6 if decision == "rolled_back" else 0.3)
            lesson_text = (
                f"{summary_txt} | 最优方案：{optimal_plan[:90]}"
                if outcome != "pitfall"
                else f"参数尝试退步({score_delta:+.2f})已回滚：{bottlenecks[0] if bottlenecks else summary_txt}"
            )
            self.experience_store.record(
                GameExperienceEntry(
                    game=name,
                    scene=telemetry.domain,
                    situation=telemetry.goal[:60],
                    action_taken=json.dumps(telemetry.strategy_params, ensure_ascii=False)[:80] or telemetry.task_id,
                    outcome=outcome,
                    lesson=lesson_text[:180],
                    reward=reward,
                )
            )
            self.experience_store.consolidate_markdown(name)

        if self.memory is not None and optimal_plan:
            tag = f"[最优策略][{name[:16]}]"
            entry = f"{tag} {optimal_plan[:85]}"
            if not any(tag in ln and optimal_plan[:24] in ln for ln in self.memory.recall(tag)):
                self.memory.add(entry, auto_consolidate=True)

        return report, champ

    def _write_evolution_markdown(
        self,
        name: str,
        champ: ChampionStrategy,
        rows: list[dict[str, Any]],
    ) -> Path:
        lines = [
            f"# 双脑自进化策略档案：{name}",
            "",
            f"- **目标**：{champ.goal}",
            f"- **当前冠军版本**：`v{champ.version}` | **历史最高分**：`{champ.best_score:.3f}` | "
            f"**总轮次**：{champ.runs_total}（晋升 {champ.promotions} / 回滚 {champ.rollbacks}）",
            f"- **冠军最优方案**：{champ.optimal_plan or '待总结'}",
        ]
        if champ.params:
            lines.append(f"- **冠军最优参数**：`{json.dumps(champ.params, ensure_ascii=False)}`")
        lines.append("")
        if champ.inferred_rules:
            lines.append("## 摸清的规律与避坑准则")
            lines.extend(f"- {r}" for r in champ.inferred_rules)
            lines.append("")
        lines.append("## 逐轮进化对比")
        lines.append("| 轮次 | 状态 | 评分 | 相对冠军 | 判定 | 来源 | 核心总结 |")
        lines.append("|---:|---|---:|---:|---|---|---|")
        for i, r in enumerate(rows, 1):
            lines.append(
                f"| {i} | `{r.get('status', '')}` | `{float(r.get('score', 0.0)):.3f}` | "
                f"`{float(r.get('score_delta', 0.0)):+.3f}` | `{r.get('decision', '')}` | "
                f"`{r.get('source', '')}` | {str(r.get('summary', ''))[:64]} |"
            )
        lines.append("")
        out_path = self.task_dir(name) / "EVOLUTION.md"
        tmp = out_path.with_name(out_path.name + ".tmp")
        tmp.write_text("\n".join(lines), encoding="utf-8")
        os.replace(tmp, out_path)
        return out_path

    def evolve_loop(
        self,
        name: str,
        goal: str,
        runner: Callable[[dict[str, Any], int], RunTelemetry],
        *,
        initial_params: dict[str, Any],
        param_bounds: dict[str, tuple[float, float]],
        rounds: int = 5,
        replay_buffer: ExperienceReplayBuffer | None = None,
        policy: ReturnConditionedLinearPolicy | None = None,
    ) -> dict[str, Any]:
        """Run a full autonomous Champion/Challenger evolutionary optimization loop.

        Round 1 executes `initial_params` as baseline. Each subsequent round tests the
        LLM/heuristic challenger `candidate_params`, promotes strict improvements, and
        rolls back regressions while preserving every round's post-task summary.
        """
        cur_params = clamp_params(initial_params, initial_params, param_bounds)
        reports: list[TaskSummaryReport] = []
        champ = self.load_champion(name, goal=goal, domain="game")

        for r_idx in range(1, max(1, int(rounds)) + 1):
            tel = runner(dict(cur_params), r_idx)
            tel.strategy_params = dict(cur_params)
            tel.strategy_version = r_idx
            report, champ = self.summarize_and_record(
                name,
                tel,
                param_bounds=param_bounds,
                propose_next=(r_idx < rounds),
            )
            reports.append(report)
            if report.candidate_params:
                cur_params = dict(report.candidate_params)
            else:
                cur_params = dict(champ.params or cur_params)

        distill_metrics: dict[str, Any] = {}
        if replay_buffer is not None and policy is not None and len(replay_buffer) >= 4:
            distill_metrics = policy.train_offline_dt(replay_buffer, epochs=25)

        return {
            "name": name,
            "rounds": len(reports),
            "initial_score": reports[0].score if reports else 0.0,
            "best_score": champ.best_score,
            "improvement": round(champ.best_score - (reports[0].score if reports else 0.0), 4),
            "champion": champ.to_dict(),
            "reports": [r.to_dict() for r in reports],
            "evolution_md": str(self.task_dir(name) / "EVOLUTION.md"),
            "distill_metrics": distill_metrics,
        }

    @staticmethod
    def audit_policy_code(code: str, language: str = "python") -> tuple[bool, str]:
        """Safety gate: verify any LLM-synthesized policy code passes 3-tier AST audit as SAFE."""
        from .gui_agent.actions import RiskLevel
        from .gui_agent.codeact import audit_code_risk

        risk, reason = audit_code_risk(code, language=language)
        if risk != RiskLevel.SAFE:
            return False, f"策略代码安全审计未通过（{risk.value}）：{reason}"
        return True, "SAFE"


# ---------------------------------------------------------------------------
# 4. Zero-GPU Pure-CPU 2D Drift Karting Telemetry Environment (Verification Demo)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackSegment:
    name: str
    length_m: float
    curvature: float  # 0.0 = straight, 0.4 = medium bend, 0.85 = sharp hairpin
    safe_speed_no_drift: float
    safe_speed_with_drift: float


DEFAULT_KART_TRACK: tuple[TrackSegment, ...] = (
    TrackSegment("直道起步", length_m=220.0, curvature=0.05, safe_speed_no_drift=80.0, safe_speed_with_drift=80.0),
    TrackSegment("弯道#1-180度发夹弯", length_m=160.0, curvature=0.82, safe_speed_no_drift=34.0, safe_speed_with_drift=56.0),
    TrackSegment("中段直道", length_m=260.0, curvature=0.08, safe_speed_no_drift=85.0, safe_speed_with_drift=85.0),
    TrackSegment("弯道#2-连续S弯", length_m=190.0, curvature=0.64, safe_speed_no_drift=44.0, safe_speed_with_drift=64.0),
    TrackSegment("弯道#3-高速大弯", length_m=170.0, curvature=0.48, safe_speed_no_drift=55.0, safe_speed_with_drift=70.0),
    TrackSegment("终点冲刺直道", length_m=240.0, curvature=0.03, safe_speed_no_drift=90.0, safe_speed_with_drift=90.0),
)

KART_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "base_throttle": (0.45, 1.00),          # Straight-line throttle target (max speed = 78 * base_throttle)
    "drift_curvature_thresh": (0.25, 0.95), # Curvature >= thresh engages drift (higher safe corner speed + charges nitro!)
    "corner_brake_gain": (0.00, 0.70),      # How aggressively kart slows for sharp curvature
    "nitro_straight_thresh": (0.05, 0.50),  # Fire nitro when curvature <= thresh and nitro_charge >= 1.0
    "steer_gain": (0.30, 1.00),             # Lateral tracking accuracy (reduces cornering slip penalty)
}


class MiniKartTrackEnv:
    """Deterministic, pure-CPU 4-corner drift karting simulator with realistic physics & segment telemetry.

    Designed specifically to test and demonstrate dual-brain self-evolution:
    - Naive survival params crash on sharp hairpins, lose 3.5s per wall hit, and hoard nitro.
    - Tuning `drift_curvature_thresh`, `corner_brake_gain`, `base_throttle`, `nitro_straight_thresh`,
      and `steer_gain` via `StrategyEvolver` + LLM Coach eliminates crashes, triggers drift boost,
      fires nitro on straights, and slashes lap time from ~45s down to ~18s!
    """

    def __init__(self, track: Sequence[TrackSegment] = DEFAULT_KART_TRACK) -> None:
        self.track = tuple(track)

    def run_lap(
        self,
        params: dict[str, Any],
        round_idx: int = 1,
        *,
        replay_buffer: ExperienceReplayBuffer | None = None,
    ) -> RunTelemetry:
        throttle = max(0.45, min(1.0, float(params.get("base_throttle", 0.72))))
        drift_th = max(0.25, min(0.95, float(params.get("drift_curvature_thresh", 0.88))))
        brake_gain = max(0.0, min(0.70, float(params.get("corner_brake_gain", 0.05))))
        nitro_th = max(0.05, min(0.50, float(params.get("nitro_straight_thresh", 0.06))))
        steer_gain = max(0.30, min(1.0, float(params.get("steer_gain", 0.55))))

        dt = 0.25
        speed = 24.0
        nitro_charge = 0.2
        nitro_timer = 0.0
        total_time = 0.0
        crashes = 0
        nitro_used = 0
        drift_ticks = 0
        steps = 0
        events: list[str] = []
        segment_times: dict[str, float] = {}
        speed_samples: list[float] = []

        for seg in self.track:
            pos = 0.0
            seg_t = 0.0
            seg_crashes = 0
            while pos < seg.length_m and total_time < 120.0:
                steps += 1
                drifting = seg.curvature >= drift_th
                # Target speed governed by throttle, corner slowdown, drift boost, and active nitro
                target_v = 76.0 * throttle * max(0.32, 1.0 - brake_gain * seg.curvature)
                if nitro_timer > 0.0:
                    target_v += 22.0
                    nitro_timer = max(0.0, nitro_timer - dt)
                elif nitro_charge >= 1.0 and seg.curvature <= nitro_th:
                    nitro_charge -= 1.0
                    nitro_timer = 2.5
                    nitro_used += 1
                    events.append(f"[{total_time:.1f}s] {seg.name}: 释放氮气加速")
                    target_v += 22.0

                # Smooth longitudinal acceleration / braking
                accel = 26.0 if target_v >= speed else -34.0
                speed = max(8.0, speed + max(-34.0 * dt, min(26.0 * dt, target_v - speed)))

                # Drift charges nitro and raises cornering speed limit (modulated by steer_gain)
                steer_factor = 0.88 + 0.16 * steer_gain
                if drifting:
                    drift_ticks += 1
                    nitro_charge = min(2.0, nitro_charge + 0.16 * seg.curvature)
                    safe_v = seg.safe_speed_with_drift * steer_factor
                else:
                    safe_v = seg.safe_speed_no_drift * steer_factor

                # Wall collision check if entering corner faster than safe limit
                step_reward = (speed / 95.0) * 0.25
                action_label = "nitro" if nitro_timer > 2.25 else ("drift" if drifting else "cruise")
                if speed > safe_v + 2.5:
                    crashes += 1
                    seg_crashes += 1
                    events.append(
                        f"[{total_time:.1f}s] {seg.name}(曲率={seg.curvature:.2f}): "
                        f"车速 {speed:.1f} > 安全极限 {safe_v:.1f}（{'漂移中' if drifting else '未漂移'}）→ 撞墙停顿 3.2s"
                    )
                    total_time += 3.2
                    seg_t += 3.2
                    speed = 12.0
                    nitro_timer = 0.0
                    step_reward = -1.5
                else:
                    # Slight off-line drag if steer_gain is too low on bends
                    eff_speed = speed * (1.0 - 0.12 * seg.curvature * (1.0 - steer_gain))
                    pos += eff_speed * dt
                    total_time += dt
                    seg_t += dt

                speed_samples.append(speed)
                if replay_buffer is not None:
                    vec = [seg.curvature, speed / 100.0, nitro_charge / 2.0, 1.0 if drifting else 0.0] + [0.0] * 28
                    replay_buffer.push(
                        {"visual_vec": vec, "segment": seg.name, "speed": round(speed, 1)},
                        action_label,
                        step_reward,
                        {"visual_vec": vec, "segment": seg.name},
                        done=(pos >= seg.length_m and seg is self.track[-1]),
                    )
            segment_times[seg.name] = round(seg_t, 2)
            if seg_crashes == 0 and seg.curvature >= 0.45:
                events.append(f"{seg.name}: 零撞墙顺利通过（耗时 {seg_t:.2f}s）")

        avg_speed = sum(speed_samples) / max(1, len(speed_samples))
        # Objective score: higher is strictly better (negative lap time minus crash penalty)
        score = round(100.0 - total_time - crashes * 2.5, 3)
        return RunTelemetry(
            task_id=f"kart_lap_{round_idx:02d}",
            goal="跑完卡丁车 4 弯赛道，零撞墙并尽量压低单圈时间",
            status="completed",
            domain="game",
            score=score,
            duration_s=round(total_time, 2),
            steps=steps,
            metrics={
                "lap_time_s": round(total_time, 2),
                "crashes": crashes,
                "avg_speed": round(avg_speed, 1),
                "nitro_used": nitro_used,
                "nitro_wasted": round(nitro_charge, 2),
                "drift_ticks": drift_ticks,
                "segment_times": segment_times,
            },
            events=events[:12],
            strategy_version=round_idx,
            strategy_params=dict(params),
            result_preview=f"单圈 {total_time:.2f}s | 撞墙 {crashes} 次 | 氮气 {nitro_used} 次 | 均速 {avg_speed:.1f}",
        )
