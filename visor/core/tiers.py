"""True 3-Tier Cognitive Architecture for Visor Core v2.

  Tier 0 (Instinct & Verified Habits, <5 ms CPU):
    - Unbypassable wall/stall reflex escape (never waits for cloud)
    - Zero-latency replay of proven, high-win-rate visual habits

  Tier 1 (Fast Calibrated Decider, ~145 ms Local 0.8B via /v1/decide):
    - Uses local `chinese-decision-0.8b` calibrated choice probabilities + margin
    - Chooses tactical primitives among non-blacklisted candidates OR escalates
      automatically whenever confidence/margin is below threshold

  Tier 2 (Async Visual Reasoning Brain, ~1-2 s Cloud VLM):
    - Game-agnostic universal spatial prompt (ZERO game-specific hardcoding!)
    - Receives side-by-side BEFORE | NOW image + hard physical telemetry
    - Protected by Stale-Scene Guard and Anti-Repeat Echo-Chamber Veto
"""

from __future__ import annotations

import base64
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from ..decision.llm_client import chat as llm_chat
from ..decision.llm_client import extract_json, select_action
from ..decision.opencode_go import (
    OPENCODE_GO_BASE_URL,
    OPENCODE_GO_MODEL,
    is_deepseek_url,
    is_opencode_url,
)
from .actuator import normalize_hid_key
from .contracts import (
    ActionEpisode,
    ActionKind,
    BehaviorBias,
    CoreConfig,
    ExpectedEffect,
    PrimitiveAction,
    StrategyDirective,
    TierDecision,
    VisualObservation,
)
from .memory import ExperienceStore
from .vision import compose_before_after_jpeg, compose_timeline_jpeg

log = logging.getLogger(__name__)

_ALLOWED_KINDS: set[str] = {
    "walk_forward",
    "step_back",
    "turn_left",
    "turn_right",
    "strafe_left",
    "strafe_right",
    "back_and_turn_left",
    "back_and_turn_right",
    "click_norm",
    "right_click_norm",
    "press_key",
    "scan_around",
    "wait",
    "stop",
    "done",
}

_DEFAULT_EFFECT: dict[str, ExpectedEffect] = {
    "walk_forward": "forward_motion",
    "step_back": "backward_motion",
    "strafe_left": "lateral_motion",
    "strafe_right": "lateral_motion",
    "turn_left": "turn_left",
    "turn_right": "turn_right",
    "back_and_turn_left": "turn_left",
    "back_and_turn_right": "turn_right",
    "scan_around": "turn_right",
    "click_norm": "ui_change",
    "right_click_norm": "ui_change",
    "press_key": "ui_change",
    "wait": "none",
    "stop": "none",
    "done": "none",
}

_UNIVERSAL_VLM_SYSTEM_PROMPT = (
    "你是一个只看屏幕画面、用键盘鼠标控制角色的第三人称游戏玩家（纯视觉代练）。"
    "你没有任何游戏数据、坐标或小地图，唯一的信息来源是截图。\n"
    "每一轮你会收到一张时间条拼图（可能 1~6 格，按从左到右、从上到下时间顺序）："
    "第一格 T+0.0s 是你上次做决定时的画面，中间格是执行期间每隔约 0.45 秒的画面，"
    "最后一格 NOW 是当前实时画面；每格顶部标注了时刻以及当时/期间正在按的键和动作结果。"
    "此外还有上一段实际按键记录、历史记录、你之前写下的短期目标。\n"
    "程序完全按真实时间执行你的指令（按住几秒就按几秒）：\n"
    "- walk_forward 按住 W 前进 duration_s 秒；step_back 按住 S 后退；strafe_left / strafe_right 按住 Q / E 左右平移；\n"
    "- turn_left / turn_right 按住 ← / → 原地转向 duration_s 秒（把 angle_deg 填 0，只用秒数表达转多久；"
    "键盘转向大约每秒 40~50°，转 90° 要按住约 2 秒——这只是参考，实际转了多少看中间格到 NOW 的画面连续变化）；\n"
    "- press_key 点按一次 key（如 Space / F / Tab / L / Esc / One）；"
    "click_norm / right_click_norm 用鼠标点击 target_norm=[u,v]（0~1，相对 NOW 画面）；wait 等待；done 目标已完成。\n"
    "判断原则：\n"
    "1. 顺着时间条从 T0 看到 NOW，逐格对比：上一段按键到底让画面发生了什么（视角转了多少/原地没动/前进了一段/被挡住停住）？"
    "连续多格没变化就是没生效；画面逐渐推近是前进了；画面大幅换了方向是转过了。"
    "不要假设命令一定生效，也不要假设它没生效——用时间条里的画面说话。\n"
    "2. 像人一样有目的、有连续性：维护一个明确的短期目标（subgoal），并用 plan_steps 一次给出接下来 1~3 步"
    "（程序会连续执行，中途不再问你）。例如“右转 2 秒对准门口，再前进 1.5 秒”。"
    "只要画面没有推翻计划，就顺着计划继续推进；不要每步随机换方向，不要左右小幅来回抖，也不要对着同一面墙反复按前进。\n"
    "3. 在室内 / 地下室 / 房间里：你的首要目标是找到出口（门、门框、拱门、走廊开口、向上的楼梯）。"
    "看不到出口时原地转一圈找：每次按住转向键 1~2 秒（约 60~90°），看清新朝向的画面再继续转，直到看到出口或楼梯；"
    "只转 20~30° 就以为转过了会永远困在屋里。看到出口 / 楼梯就对准它走过去，出门后沿通道继续走到室外。\n"
    "4. 走不动时：若收到“撞墙刹停”或时间条末尾几格几乎没变化，立即停止朝同一方向硬顶——先 step_back 短退，"
    "再换一个明显不同的方向（大幅转向或平移）走一段；同一方向连续受阻两次就必须换路。\n"
    "5. 野外 / 任务：朝开阔地或道路、或画面里可见的目标（NPC、怪物、任务物品、建筑入口）前进；"
    "需要交互时走近后用 click_norm / right_click_norm 点目标，或 press_key(F)。"
    "总目标若比较笼统，就自己定具体可执行的短期目标并坚持到完成，再换下一个。\n"
    "只输出严格单行 JSON（禁止 markdown 代码块与任何多余文字）：\n"
    '{"observation":"对照时间条 T0→NOW：上一段按键后画面实际发生了什么 + NOW 里能看到什么",'
    '"diagnosis":"原因判断（为什么没走通 / 该往哪走）",'
    '"subgoal":"当前短期目标（例如：向右转对准门口，然后穿过去）",'
    '"behavior_bias":"default|explore_left|explore_right|advance_straight|retreat_and_reroute|interact_target|seek_elevation|cautious_recover",'
    '"kind":"walk_forward|step_back|turn_left|turn_right|strafe_left|strafe_right|back_and_turn_left|back_and_turn_right|click_norm|right_click_norm|press_key|scan_around|wait|done",'
    '"angle_deg":0,'
    '"duration_s":1.2,'
    '"target_norm":null,'
    '"key":null,'
    '"expected_effect":"forward_motion|backward_motion|lateral_motion|turn_left|turn_right|ui_change|scene_change|none",'
    '"plan_steps":null,'
    '"learned_rule":"一句话可复用经验",'
    '"ttl_steps":4,'
    '"reason":"一句话依据"}\n'
    "字段约束：\n"
    "- 转向（turn_left / turn_right）：angle_deg 固定填 0，只用 duration_s（0.3~4.0 秒）表示按住转向键的时长。\n"
    "- duration_s 取 0.2~4.0 秒；walk_forward 通常 0.5~2.5 秒。\n"
    "- target_norm 仅用于 click_norm / right_click_norm，归一化坐标 [u,v]（0~1，对应 NOW 格子的位置）。\n"
    "- plan_steps 可选（null 或 1~4 步数组，每步含 kind / duration_s / angle_deg / target_norm / key / expected_effect），"
    "程序按顺序连续执行，适合“先转向对准门口、再前进”这类连贯行动。\n"
    "- 若「当前画面禁止重复的失败动作」里列出了某个动作，不要在这个画面再次使用它，换一种做法。"
)


def load_dotenv_simple(env_path: str | Path = ".env") -> dict[str, str]:
    """Minimal zero-dependency .env parser (reads key=value without exposing secrets)."""
    out: dict[str, str] = {}
    p = Path(env_path)
    if not p.exists():
        return out
    try:
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except OSError:
        pass
    return out


# =====================================================================
# THE SINGLE Unified Safe Candidate Pool (shared across Tier 0 / 1 / 2)
# =====================================================================


def build_safe_candidates(
    obs: VisualObservation,
    cfg: CoreConfig,
    *,
    blacklisted: set[str],
    current_subgoal: str = "",
    just_blocked: bool = False,
    consecutive_blocks: int = 0,
    last_blocked_kind: str | None = None,
    last_turn_kind: str = "",
    turn_reversals: int = 0,
    consecutive_turns: int = 0,
    behavior_bias: BehaviorBias = "default",
) -> list[tuple[str, str, PrimitiveAction]]:
    """Single source of truth for safe, non-blacklisted tactical candidates.

    Ordered from highest priority (#1 = deterministic safe choice when VLM is
    vetoed/errored/offline) to lowest. Both Tier 0 fallback and Tier 1 (0.8B)
    read from THIS ONE pool so separate controllers can NEVER fight each other.
    """
    sub = current_subgoal or "推进目标"

    # ---------------- DESKTOP MODE ----------------
    if cfg.control_mode == "desktop":
        return [
            (
                "wait",
                "桌面模式保持安全停候，等待视觉大模型定位界面元素",
                PrimitiveAction(
                    kind="wait",
                    duration_s=0.60,
                    expected_effect="none",
                    subgoal=sub,
                    reason="统一安全池(desktop): 保持安全停候，不盲点屏幕",
                    source_tier=0,
                    confidence=0.60,
                ),
            )
        ]

    # ---------------- 2D TOP-DOWN / ISOMETRIC MODE ----------------
    if cfg.control_mode == "2d":
        all_2d: dict[ActionKind, tuple[str, ExpectedEffect]] = {
            "walk_forward": ("向上方(W)短步移动，推进当前2D子目标并核验位移", "forward_motion"),
            "step_back": ("向下方(S)短步移动或从上方障碍退开", "backward_motion"),
            "strafe_left": ("向左侧(A)横向移动绕过障碍或前往左侧通路", "lateral_motion"),
            "strafe_right": ("向右侧(D)横向移动绕过障碍或前往右侧通路", "lateral_motion"),
        }
        if just_blocked:
            if last_blocked_kind == "walk_forward":
                order_2d: tuple[ActionKind, ...] = (
                    ("strafe_right", "strafe_left", "step_back")
                    if obs.corridor.open_side == "right"
                    else ("strafe_left", "strafe_right", "step_back")
                )
            elif last_blocked_kind == "step_back":
                order_2d = ("strafe_right", "strafe_left", "walk_forward")
            elif last_blocked_kind == "strafe_left":
                order_2d = ("walk_forward", "step_back", "strafe_right")
            elif last_blocked_kind == "strafe_right":
                order_2d = ("walk_forward", "step_back", "strafe_left")
            else:
                order_2d = ("strafe_left", "strafe_right", "step_back", "walk_forward")
        else:
            if behavior_bias == "explore_right":
                order_2d = ("strafe_right", "walk_forward", "step_back", "strafe_left")
            elif behavior_bias == "explore_left":
                order_2d = ("strafe_left", "walk_forward", "step_back", "strafe_right")
            elif behavior_bias in ("retreat_and_reroute", "cautious_recover"):
                order_2d = ("step_back", "strafe_right", "strafe_left", "walk_forward")
            else:
                order_2d = ("walk_forward", "strafe_right", "strafe_left", "step_back")

        out_2d: list[tuple[str, str, PrimitiveAction]] = []
        dur_2d = 0.85 if consecutive_blocks <= 1 else 1.10
        for kind in order_2d:
            if just_blocked and kind == last_blocked_kind:
                continue
            desc, eff = all_2d[kind]
            act = PrimitiveAction(
                kind=kind,
                duration_s=dur_2d,
                expected_effect=eff,
                subgoal="2D绕障脱困" if just_blocked else sub,
                reason=f"统一安全池(2D): {kind}" + (f"(连堵{consecutive_blocks}次)" if just_blocked else ""),
                source_tier=0,
                confidence=0.85 if just_blocked else 0.70,
            )
            if act.signature() not in blacklisted:
                out_2d.append((kind, desc, act))
        if not out_2d:
            out_2d.append(
                (
                    "wait",
                    "2D四个方向均在冷却，短暂等待",
                    PrimitiveAction(
                        kind="wait",
                        duration_s=0.50,
                        expected_effect="none",
                        subgoal="2D冷却等待",
                        reason="统一安全池(2D): 四向冷却，短暂等待",
                        source_tier=0,
                        confidence=0.50,
                    ),
                )
            )
        return out_2d

    # ---------------- 3D FIRST/THIRD-PERSON MODE ----------------
    wall_clipped = obs.motion.wall_clip_score >= cfg.wall_clip_threshold
    c = obs.corridor
    esc_angle = 65.0 if consecutive_blocks <= 1 else (95.0 if consecutive_blocks == 2 else 135.0)
    oscillating = (turn_reversals >= 2 or consecutive_turns >= 6) and not just_blocked

    # Open side priority: cooperate with active VLM behavior_bias first, then pure-vision corridor
    if behavior_bias == "explore_right":
        side_order = ("right", "left")
    elif behavior_bias == "explore_left":
        side_order = ("left", "right")
    elif c.open_side == "right":
        side_order = ("right", "left")
    else:
        side_order = ("left", "right")

    raw_pool: list[tuple[str, str, PrimitiveAction]] = []

    if behavior_bias in ("retreat_and_reroute", "cautious_recover") and not oscillating:
        # Cooperate with VLM retreat/reroute directive before pushing forward again
        for side in side_order:
            rkind: ActionKind = "back_and_turn_left" if side == "left" else "back_and_turn_right"
            zh = "左" if side == "left" else "右"
            raw_pool.append(
                (
                    rkind,
                    f"配合大模型策略({behavior_bias})，先短退再向{zh}转向重选安全路线",
                    PrimitiveAction(
                        kind=rkind,
                        duration_s=0.90,
                        angle_deg=75.0,
                        expected_effect="turn_left" if side == "left" else "turn_right",
                        subgoal=sub,
                        reason=f"统一安全池(配合{behavior_bias}): 短退向{zh}转75°改道",
                        source_tier=0,
                        confidence=0.85,
                    ),
                )
            )

    if oscillating:
        # Unidirectional breakout sweep: keep turning in last_turn_kind direction, exclude ping-pong reversal
        sweep_side = "right" if last_turn_kind == "turn_right" else "left"
        sweep_kind: ActionKind = "turn_right" if sweep_side == "right" else "turn_left"
        raw_pool.append(
            (
                sweep_kind,
                f"已连续原地摆动，单向大转95度({sweep_kind})打破死锁并寻找开阔通道",
                PrimitiveAction(
                    kind=sweep_kind,
                    duration_s=0.65,
                    angle_deg=95.0,
                    expected_effect=sweep_kind,
                    subgoal="打破原地摆动寻找新通路",
                    reason=f"统一安全池(破摆动): 单向大转95°({sweep_kind})",
                    source_tier=0,
                    confidence=0.90,
                ),
            )
        )

    if not just_blocked and not wall_clipped and not c.center_blocked:
        raw_pool.append(
            (
                "walk_forward",
                "正前方道路畅通无阻挡，继续沿当前子目标短步前进并核验位移",
                PrimitiveAction(
                    kind="walk_forward",
                    duration_s=1.2,
                    expected_effect="forward_motion",
                    subgoal=sub,
                    reason="统一安全池: 前方畅通，短步前移并实时核验",
                    source_tier=0,
                    confidence=0.75,
                ),
            )
        )

    if just_blocked or wall_clipped:
        # When blocked or clipped into a wall, prioritize short-step-back + decisive turn
        for side in side_order:
            bkind: ActionKind = "back_and_turn_left" if side == "left" else "back_and_turn_right"
            zh = "左" if side == "left" else "右"
            raw_pool.append(
                (
                    bkind,
                    f"已贴墙或前进受阻，先短退再向{zh}大幅转{esc_angle:.0f}度脱困",
                    PrimitiveAction(
                        kind=bkind,
                        duration_s=0.95,
                        angle_deg=esc_angle,
                        expected_effect="turn_left" if side == "left" else "turn_right",
                        subgoal="绕障脱困",
                        reason=f"统一安全池(脱困): 短退并向{zh}转{esc_angle:.0f}°(连堵{max(1, consecutive_blocks)}次)",
                        source_tier=0,
                        confidence=0.92,
                    ),
                )
            )

    for side in side_order:
        tkind: ActionKind = "turn_left" if side == "left" else "turn_right"
        if oscillating and tkind != ("turn_right" if last_turn_kind == "turn_right" else "turn_left"):
            continue
        zh = "左" if side == "left" else "右"
        raw_pool.append(
            (
                tkind,
                f"正前方受阻或{zh}侧更开阔，向{zh}平滑转向约60度对准开阔通道",
                PrimitiveAction(
                    kind=tkind,
                    duration_s=0.50,
                    angle_deg=60.0,
                    expected_effect="turn_left" if side == "left" else "turn_right",
                    subgoal=sub,
                    reason=f"统一安全池: 向{zh}转60°寻找通路",
                    source_tier=0,
                    confidence=0.70,
                ),
            )
        )

    if not just_blocked and not wall_clipped:
        for side in side_order:
            bkind2: ActionKind = "back_and_turn_left" if side == "left" else "back_and_turn_right"
            zh = "左" if side == "left" else "右"
            raw_pool.append(
                (
                    bkind2,
                    f"贴近墙角时先短暂后退再向{zh}大幅转90度脱困",
                    PrimitiveAction(
                        kind=bkind2,
                        duration_s=0.95,
                        angle_deg=90.0,
                        expected_effect="turn_left" if side == "left" else "turn_right",
                        subgoal="绕障脱困",
                        reason=f"统一安全池: 短退并向{zh}转90°脱困",
                        source_tier=0,
                        confidence=0.75,
                    ),
                )
            )

    # Deduplicate by cid and remove ALL blacklisted actions in one place
    seen_cids: set[str] = set()
    out_3d: list[tuple[str, str, PrimitiveAction]] = []
    for cid, desc, act in raw_pool:
        if cid in seen_cids or act.signature() in blacklisted:
            continue
        seen_cids.add(cid)
        out_3d.append((cid, desc, act))

    if not out_3d:
        out_3d.append(
            (
                "scan_around",
                "所有常规方向均在冷却，大幅环视110度寻找新通路",
                PrimitiveAction(
                    kind="scan_around",
                    duration_s=0.75,
                    angle_deg=110.0,
                    expected_effect="turn_right",
                    subgoal="大幅环视脱困",
                    reason="统一安全池(兜底): 常规方向均在冷却，大幅环视110°",
                    source_tier=0,
                    confidence=0.55,
                ),
            )
        )
    return out_3d


# =====================================================================
# Tier 0: Verified Habit Replay & Unified Pool Safe Fallback (<5 ms)
# =====================================================================


class Tier0Instinct:
    """Zero-latency habit replay + deterministic #1 selection from the unified safe pool."""

    def __init__(self, cfg: CoreConfig) -> None:
        self._cfg = cfg

    def recall_habit(
        self,
        obs: VisualObservation,
        store: ExperienceStore,
        *,
        goal: str,
        just_blocked: bool = False,
    ) -> TierDecision:
        """Recall a proven, non-blacklisted visual habit ONLY when path isn't blocked/wall-clipped."""
        t0 = time.perf_counter()
        if just_blocked:
            return TierDecision(tier=0, action=None, escalate=True, reason="刚发生物理受阻，跳过旧习惯直复")
        habit, sim = store.recall_habit(goal, obs.fingerprint)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if habit is None:
            return TierDecision(tier=0, action=None, escalate=True, reason="无匹配已验证习惯", latency_ms=dt_ms)
        # Dynamic obstacle safety guard: never replay a cached walk_forward straight into a closed wall!
        if (
            self._cfg.control_mode == "3d"
            and habit.action.kind == "walk_forward"
            and obs.motion.wall_clip_score >= self._cfg.wall_clip_threshold
        ):
            return TierDecision(
                tier=0,
                action=None,
                escalate=True,
                reason=f"动态贴墙保护(clip={obs.motion.wall_clip_score:.2f})，跳过缓存前进习惯",
                latency_ms=dt_ms,
            )
        recalled = PrimitiveAction(
            kind=habit.action.kind,
            duration_s=habit.action.duration_s,
            angle_deg=habit.action.angle_deg,
            target_norm=habit.action.target_norm,
            key=habit.action.key,
            expected_effect=habit.action.expected_effect,
            subgoal=habit.action.subgoal,
            reason=f"Tier0复用已验证习惯#{habit.habit_id}(sim={sim:.2f}, 胜{habit.wins}/{habit.wins + habit.fails})",
            source_tier=0,
            confidence=min(0.99, sim),
        )
        return TierDecision(
            tier=0,
            action=recalled,
            escalate=False,
            reason=recalled.reason,
            latency_ms=dt_ms,
            meta={"habit_id": habit.habit_id, "sim": round(sim, 3)},
        )

    def recall_playbook(
        self,
        obs: VisualObservation,
        store: ExperienceStore,
        *,
        goal: str,
        trigger_kind: str,
    ) -> TierDecision:
        """Recall a 1-shot VLM-taught Playbook so Tier 0 handles recurring situations with 0 VLM calls."""
        t0 = time.perf_counter()
        pb, sim = store.recall_playbook(goal, obs.fingerprint, trigger_kind)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if pb is None or not pb.directive.plan_steps:
            return TierDecision(tier=0, action=None, escalate=True, reason="无匹配已学策略剧本", latency_ms=dt_ms)
        first = pb.directive.plan_steps[0]
        if (
            self._cfg.control_mode == "3d"
            and first.kind == "walk_forward"
            and obs.motion.wall_clip_score >= self._cfg.wall_clip_threshold
        ):
            return TierDecision(
                tier=0,
                action=None,
                escalate=True,
                reason=f"动态贴墙保护(clip={obs.motion.wall_clip_score:.2f})，跳过直走剧本",
                latency_ms=dt_ms,
            )
        return TierDecision(
            tier=0,
            action=first,
            escalate=False,
            reason=(
                f"Tier0直复已学剧本#{pb.playbook_id}[{pb.trigger_kind}]"
                f"(sim={sim:.2f}, {len(pb.directive.plan_steps)}步, bias={pb.directive.behavior_bias}): "
                f"{pb.directive.subgoal or first.reason}"
            ),
            latency_ms=dt_ms,
            directive=pb.directive,
            meta={"playbook_id": pb.playbook_id, "sim": round(sim, 3), "trigger_kind": pb.trigger_kind},
        )

    def select_safe_action(
        self,
        obs: VisualObservation,
        store: ExperienceStore,
        *,
        current_subgoal: str = "",
        just_blocked: bool = False,
        consecutive_blocks: int = 0,
        last_blocked_kind: str | None = None,
        last_turn_kind: str = "",
        turn_reversals: int = 0,
        consecutive_turns: int = 0,
        behavior_bias: BehaviorBias = "default",
    ) -> TierDecision:
        """Pick the #1 deterministic safe action from THE SAME unified candidate pool."""
        t0 = time.perf_counter()
        blacklisted = set(store.blacklisted_actions_here(obs.fingerprint))
        pool = build_safe_candidates(
            obs,
            self._cfg,
            blacklisted=blacklisted,
            current_subgoal=current_subgoal,
            just_blocked=just_blocked,
            consecutive_blocks=consecutive_blocks,
            last_blocked_kind=last_blocked_kind,
            last_turn_kind=last_turn_kind,
            turn_reversals=turn_reversals,
            consecutive_turns=consecutive_turns,
            behavior_bias=behavior_bias,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        cid, _, act = pool[0]
        return TierDecision(
            tier=0,
            action=act,
            escalate=False,
            reason=act.reason,
            latency_ms=dt_ms,
            meta={"pool_choice": cid, "pool_size": len(pool)},
        )

    def decide(
        self,
        obs: VisualObservation,
        store: ExperienceStore,
        *,
        goal: str,
        just_blocked: bool,
        consecutive_blocks: int,
        last_escape_side: str | None = None,
        last_blocked_kind: str | None = None,
    ) -> TierDecision:
        """Convenience facade (kept compatible for unit callers): habit recall -> safe escape."""
        if not just_blocked:
            return self.recall_habit(obs, store, goal=goal, just_blocked=False)
        if self._cfg.control_mode == "desktop":
            return TierDecision(
                tier=0,
                action=None,
                escalate=True,
                reason="桌面模式不触发物理撞墙脱困，升级视觉大模型重判界面",
                meta={"reflex_exhausted": True},
            )
        return self.select_safe_action(
            obs,
            store,
            just_blocked=True,
            consecutive_blocks=consecutive_blocks,
            last_blocked_kind=last_blocked_kind,
        )


# =====================================================================
# Tier 1: Local 0.8B Calibrated Decision Model (~145 ms via /v1/decide)
# =====================================================================


class Tier1LocalDecider:
    """Fast calibrated tactical selector backed by local `chinese-decision-0.8b`."""

    def __init__(
        self,
        cfg: CoreConfig,
        *,
        decide_fn: Callable[[str, dict[str, str], str], dict[str, Any]] | None = None,
    ) -> None:
        self._cfg = cfg
        self._decide_fn = decide_fn
        self._backoff_until: float = 0.0
        self.calls: int = 0
        self.decisions_accepted: int = 0
        self.escalations: int = 0
        self.errors: int = 0

    def available(self, now: float | None = None) -> bool:
        if not self._cfg.local_decider_enabled:
            return False
        now = time.monotonic() if now is None else now
        return now >= self._backoff_until

    def decide(
        self,
        obs: VisualObservation,
        store: ExperienceStore,
        *,
        goal: str,
        current_subgoal: str,
        recent_episodes: list[ActionEpisode],
        need_visual_grounding: bool = False,
        active_directive: StrategyDirective | None = None,
    ) -> TierDecision:
        """Select a tactical primitive or escalate cleanly to Tier 2 VLM."""
        if not self.available():
            return TierDecision(tier=1, action=None, escalate=True, reason="本机0.8B暂不可用，直接升级Tier2")

        # When we have never seen this goal's visual layout yet (cold start with no subgoal),
        # let Tier 2 VLM establish the first visual subgoal instead of guessing blindly.
        if need_visual_grounding:
            self.escalations += 1
            return TierDecision(tier=1, action=None, escalate=True, reason="冷启动或异常状态，先由Tier2视觉大模型定标")

        bias: BehaviorBias = active_directive.behavior_bias if active_directive is not None else "default"
        blacklisted = set(store.blacklisted_actions_here(obs.fingerprint))
        candidates, action_map = self._build_candidates(obs, blacklisted, current_subgoal, behavior_bias=bias)
        if len(candidates) <= 1:
            self.escalations += 1
            return TierDecision(tier=1, action=None, escalate=True, reason="可用战术候选不足，升级Tier2")

        scenario = self._build_scenario(
            obs,
            goal,
            current_subgoal,
            recent_episodes,
            blacklisted,
            store.prompt_lessons(4),
            active_directive=active_directive,
        )
        question = "基于当前纯视觉路况与最近动作反馈，下一步最合理且不会撞墙的操作是什么？"

        t0 = time.perf_counter()
        try:
            self.calls += 1
            if self._decide_fn is not None:
                res = self._decide_fn(scenario, candidates, question)
            else:
                client_cfg = SimpleNamespace(
                    base_url=self._cfg.local_decider_url,
                    model=self._cfg.local_decider_model,
                    timeout_s=self._cfg.local_decider_timeout_s,
                )
                res = select_action(client_cfg, scenario, candidates, question=question)
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            self._backoff_until = time.monotonic() + 8.0
            dt_ms = (time.perf_counter() - t0) * 1000.0
            log.warning("Tier1 0.8B 调用失败(%s)，退避 8s 并升级 Tier2", exc)
            return TierDecision(tier=1, action=None, escalate=True, reason=f"0.8B不可达:{exc}", latency_ms=dt_ms)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        choice = str(res.get("action", "escalate_vlm"))
        conf = float(res.get("confidence", 0.0))
        margin = float(res.get("margin", 0.0))

        if choice == "escalate_vlm" or choice not in action_map:
            self.escalations += 1
            return TierDecision(
                tier=1,
                action=None,
                escalate=True,
                reason=f"0.8B主动升级视觉大模型(conf={conf:.2f}, margin={margin:.2f})",
                latency_ms=dt_ms,
                meta={"choice": choice, "conf": round(conf, 3), "margin": round(margin, 3)},
            )

        if conf < self._cfg.local_decider_min_conf or margin < self._cfg.local_decider_min_margin:
            self.escalations += 1
            return TierDecision(
                tier=1,
                action=None,
                escalate=True,
                reason=f"0.8B置信度不足({choice} conf={conf:.2f}<{self._cfg.local_decider_min_conf}, margin={margin:.2f})，升级Tier2",
                latency_ms=dt_ms,
                meta={"choice": choice, "conf": round(conf, 3), "margin": round(margin, 3)},
            )

        base_action = action_map[choice]
        chosen = PrimitiveAction(
            kind=base_action.kind,
            duration_s=base_action.duration_s,
            angle_deg=base_action.angle_deg,
            expected_effect=base_action.expected_effect,
            subgoal=current_subgoal or base_action.subgoal,
            reason=f"Tier1(0.8B conf={conf:.2f}/m={margin:.2f}): {candidates[choice][:48]}",
            source_tier=1,
            confidence=conf,
        )
        self.decisions_accepted += 1
        return TierDecision(
            tier=1,
            action=chosen,
            escalate=False,
            reason=chosen.reason,
            latency_ms=dt_ms,
            meta={"choice": choice, "conf": round(conf, 3), "margin": round(margin, 3)},
        )

    def _build_candidates(
        self,
        obs: VisualObservation,
        blacklisted: set[str],
        current_subgoal: str,
        *,
        behavior_bias: BehaviorBias = "default",
    ) -> tuple[dict[str, str], dict[str, PrimitiveAction]]:
        """Read directly from THE SINGLE unified candidate pool (no duplicate candidate logic!)."""
        if self._cfg.control_mode == "desktop":
            return {"escalate_vlm": "桌面界面操作需要视觉大模型识别具体按钮与弹窗位置"}, {}

        pool = build_safe_candidates(
            obs,
            self._cfg,
            blacklisted=blacklisted,
            current_subgoal=current_subgoal,
            just_blocked=False,
            behavior_bias=behavior_bias,
        )
        candidates: dict[str, str] = {}
        action_map: dict[str, PrimitiveAction] = {}
        for cid, desc, act in pool:
            if cid == "wait":
                continue
            candidates[cid] = desc
            action_map[cid] = act

        candidates["escalate_vlm"] = "局面复杂、需要识别具体目标/门洞/NPC/弹窗界面，或不确定方向，立即升级呼叫视觉大模型看图决策"
        return candidates, action_map

    def _build_scenario(
        self,
        obs: VisualObservation,
        goal: str,
        subgoal: str,
        recent: list[ActionEpisode],
        blacklisted: set[str],
        lessons: list[str],
        *,
        active_directive: StrategyDirective | None = None,
    ) -> str:
        recent_txt = "无"
        if recent:
            parts = [f"{e.action.signature()}->{e.verdict}({e.detail[:24]})" for e in recent[-3:]]
            recent_txt = "；".join(parts)
        blk_txt = ", ".join(sorted(blacklisted)) if blacklisted else "无"
        lesson_txt = " | ".join(lessons) if lessons else "无"
        dir_txt = ""
        if active_directive is not None:
            dir_txt = (
                f"当前大模型下发行为方向：{active_directive.behavior_bias}"
                f"（{active_directive.diagnosis or active_directive.subgoal}）\n"
            )
        return (
            f"总目标：{goal}\n"
            f"当前子目标：{subgoal or '推进探索'}\n"
            f"{dir_txt}"
            f"实时纯视觉状态：{obs.summary_text()}\n"
            f"最近动作核验：{recent_txt}\n"
            f"当前画面已失败禁选动作：{blk_txt}\n"
            f"历史提炼经验：{lesson_txt}"
        )


# =====================================================================
# Tier 2: Async Cloud Multimodal VLM Brain (Before/After + Hard Truth)
# =====================================================================


@dataclass
class _PendingVLMResult:
    sent_obs: VisualObservation
    action: PrimitiveAction | None
    observation_text: str
    raw_json: dict[str, Any]
    latency_ms: float
    directive: StrategyDirective | None = None
    generation: int = 0
    error: str = ""


class Tier2VisionBrain:
    """Async non-blocking VLM planner with Before/After proof & echo-chamber guards."""

    def __init__(
        self,
        cfg: CoreConfig,
        *,
        env_path: str | Path = ".env",
        vlm_fn: Callable[[str, str, str], str] | None = None,
    ) -> None:
        self._cfg = cfg
        self._vlm_fn = vlm_fn
        self._base_url, self._api_key, self._model = self._resolve_endpoint(cfg, env_path)

        self._lock = threading.Lock()
        self._busy = False
        self._pending: _PendingVLMResult | None = None
        self._last_dispatch_at: float = -100.0
        self._call_times: list[float] = []

        self.calls: int = 0
        self.ok: int = 0
        self.errors: int = 0
        self.stale_drops: int = 0
        self.vetoes: int = 0

    @staticmethod
    def _resolve_endpoint(cfg: CoreConfig, env_path: str | Path) -> tuple[str, str, str]:
        fenv = load_dotenv_simple(env_path)

        def _get(key: str) -> str:
            return (os.environ.get(key) or fenv.get(key) or "").strip()

        base_url = (cfg.vlm_base_url or _get("VISOR_VLM_BASE_URL")).rstrip("/")
        opencode_key = _get("OPENCODE_API_KEY")
        deepseek_key = _get("DEEPSEEK_API_KEY")
        # 显式指定的端点决定用哪家的 Key：不能把 OpenCode Key 发给 api.deepseek.com，反之亦然。
        if base_url and is_deepseek_url(base_url):
            opencode_key = ""
        elif base_url and is_opencode_url(base_url):
            deepseek_key = ""
        api_key = (
            cfg.vlm_api_key
            or _get("VISOR_VLM_API_KEY")
            or opencode_key
            or deepseek_key
            or _get("DASHSCOPE_API_KEY")
        )
        if not base_url:
            if opencode_key:
                base_url = OPENCODE_GO_BASE_URL
            elif deepseek_key:
                base_url = "https://api.deepseek.com"
            elif _get("DASHSCOPE_API_KEY"):
                base_url = "https://dashscope.aliyuncs.com/compatible-mode"
        # `visor.decision.llm_client.chat` 负责把基地址补成 /chat/completions
        # （已带 /v1 或已是完整路径都不会重复拼接），这里保留原样。
        base_url = base_url.rstrip("/")
        if is_opencode_url(base_url):
            default_model = OPENCODE_GO_MODEL
        elif is_deepseek_url(base_url):
            default_model = "deepseek-flash"
        else:
            default_model = "qwen-vl-plus"
        model = cfg.vlm_model or _get("VISOR_VLM_MODEL") or default_model
        return base_url, api_key, model

    @property
    def configured(self) -> bool:
        return self._vlm_fn is not None or bool(self._base_url and self._api_key and self._model)

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    def in_cooldown(self, now: float) -> bool:
        """True when VLM is enabled/configured and only waiting out min_interval_s."""
        if not self._cfg.vlm_enabled or not self.configured:
            return False
        with self._lock:
            if self._busy:
                return False
            recent = [t for t in self._call_times if now - t <= 60.0]
            if len(recent) >= self._cfg.vlm_max_calls_per_min:
                return False
            return (now - self._last_dispatch_at) < self._cfg.vlm_min_interval_s

    def can_dispatch(self, now: float, *, force: bool = False) -> bool:
        if not self._cfg.vlm_enabled or not self.configured:
            return False
        with self._lock:
            if self._busy:
                return False
            if not force and (now - self._last_dispatch_at) < self._cfg.vlm_min_interval_s:
                return False
            recent = [t for t in self._call_times if now - t <= 60.0]
            self._call_times = recent
            # Emergency stuck/loop rescue (`force=True`) gets +12 burst headroom so the bot
            # never gets starved of VLM help right when unable to proceed!
            quota = self._cfg.vlm_max_calls_per_min + (12 if force else 0)
            return len(recent) < quota

    def build_user_prompt(
        self,
        *,
        goal: str,
        current_subgoal: str,
        obs: VisualObservation,
        recent_episodes: list[ActionEpisode],
        blacklisted: list[str],
        lessons: list[str],
        stall_streak: int,
        stuck_alert: str = "",
        rhythm_text: str = "",
        active_directive_text: str = "",
    ) -> str:
        verdict_txt = {
            "SUCCESS": "正常完成",
            "BLOCKED": "被撞墙刹停(没走通)",
            "NO_EFFECT": "画面没有变化",
            "INTERRUPTED": "被打断",
            "UNCERTAIN": "结果未明",
        }
        rec_lines = []
        for e in recent_episodes[-4:]:
            rec_lines.append(
                f"  - #{e.episode_id} {e.action.short_label()} -> {e.verdict} {verdict_txt.get(e.verdict, '')}"
            )
        rec_block = "\n".join(rec_lines) if rec_lines else "  - （刚启动，还没有执行过动作）"
        # A run of turns without any translation deserves a hint, but scanning for an exit is
        # legitimate — the reminder tells the model to finish the sweep and only then walk.
        turn_kinds = {"turn_left", "turn_right", "back_and_turn_left", "back_and_turn_right", "scan_around"}
        if len(recent_episodes) >= 2 and all(e.action.kind in turn_kinds for e in recent_episodes[-2:]):
            rec_block += (
                "\n  - [提示] 已连续原地转向 2 次还没有前移：若是在环顾找出口，请每次转 1~2 秒继续看完整一圈；"
                "看到门/出口/楼梯就对准它走过去。"
            )
        blk_block = ", ".join(blacklisted) if blacklisted else "无"
        ls_block = "; ".join(lessons) if lessons else "无"
        mode_hint = {
            "3d": "3d 第三人称：前进=walk_forward，后退=step_back，平移=strafe_left/strafe_right，转向=turn_left/turn_right(angle_deg 填 0，duration_s 为按住秒数)，交互=click_norm/right_click_norm/press_key",
            "2d": "2d（俯视/斜45°平面）：无3D镜头旋转，请用 walk_forward/step_back/strafe_left/strafe_right 或 click_norm/right_click_norm/press_key，禁止输出 turn_left/turn_right",
            "desktop": "desktop（通用桌面/界面操作）：请优先使用 click_norm/right_click_norm/press_key/wait/done",
        }.get(self._cfg.control_mode, self._cfg.control_mode)
        alert_line = f"【紧急卡滞/异常诊断】{stuck_alert}\n" if stuck_alert else ""
        rhythm_line = f"【近期行为节奏统计】{rhythm_text}\n" if rhythm_text else ""
        dir_line = f"【你之前的判断】{active_directive_text}\n" if active_directive_text else ""
        return (
            f"【总目标】{goal}\n"
            f"【当前短期目标】{current_subgoal or '尚未建立，请从右图 NOW 自己定一个具体目标'}\n"
            f"【操作模式】{mode_hint}\n"
            f"{dir_line}"
            f"{alert_line}"
            f"{rhythm_line}"
            f"【连续受阻计数】{stall_streak} 次\n"
            f"【当前画面禁止重复的失败动作】{blk_block}\n"
            f"【上一段按键与最近记录】\n{rec_block}\n"
            f"【之前学到的经验】{ls_block}\n"
            "附图是时间条拼图：按从左到右、从上到下时间顺序，第一格是你上次决定时的画面，最后一格 NOW 是当前实时画面，"
            "中间格是执行期间每隔约 0.45 秒的采样；每格顶部标注了相对时刻与动作/结果。"
            "请顺着时间条判断上一段按键的实际效果：先在 observation 说清画面实际变化，"
            "再定 subgoal，并用 plan_steps 给出接下来 1~3 步（或只给主动作）。"
        )

    def query_sync(
        self,
        *,
        before_frame: np.ndarray | None,
        current_frame: np.ndarray,
        timeline: list[tuple[np.ndarray, str]] | None = None,
        obs: VisualObservation,
        goal: str,
        current_subgoal: str,
        recent_episodes: list[ActionEpisode],
        blacklisted: list[str],
        lessons: list[str],
        stall_streak: int,
        generation: int = 0,
        stuck_alert: str = "",
        rhythm_text: str = "",
        active_directive_text: str = "",
        audit_dir: Path | None = None,
        call_seq: int = 0,
    ) -> _PendingVLMResult:
        """Execute one multimodal VLM call synchronously (used by background thread & live tests)."""
        if timeline:
            jpeg = compose_timeline_jpeg(
                [pair[0] for pair in timeline], [pair[1] for pair in timeline]
            )
        else:
            jpeg = compose_before_after_jpeg(before_frame, current_frame)
        img_b64 = base64.b64encode(jpeg).decode("ascii")
        user_prompt = self.build_user_prompt(
            goal=goal,
            current_subgoal=current_subgoal,
            obs=obs,
            recent_episodes=recent_episodes,
            blacklisted=blacklisted,
            lessons=lessons,
            stall_streak=stall_streak,
            stuck_alert=stuck_alert,
            rhythm_text=rhythm_text,
            active_directive_text=active_directive_text,
        )
        t0 = time.perf_counter()
        raw_text = ""
        data: dict[str, Any] = {}
        action: PrimitiveAction | None = None
        directive: StrategyDirective | None = None
        try:
            if self._vlm_fn is not None:
                raw_text = self._vlm_fn(_UNIVERSAL_VLM_SYSTEM_PROMPT, user_prompt, img_b64)
            else:
                client_cfg = SimpleNamespace(
                    provider="openai",
                    base_url=self._base_url,
                    model=self._model,
                    api_key=self._api_key,
                    timeout_s=self._cfg.vlm_timeout_s,
                )
                raw_text = llm_chat(
                    client_cfg,
                    _UNIVERSAL_VLM_SYSTEM_PROMPT,
                    user_prompt,
                    temperature=0.1,
                    json_mode=True,
                    image_b64=img_b64,
                )
            data = extract_json(raw_text)
            action, directive = self._parse_directive(data, frame_w=obs.width, frame_h=obs.height)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.ok += 1
            if audit_dir is not None and call_seq > 0:
                self._write_audit_snapshot(
                    audit_dir,
                    call_seq,
                    jpeg,
                    stuck_alert,
                    data=data,
                    latency_ms=dt_ms,
                    user_prompt=user_prompt,
                    raw_text=raw_text,
                    action=action,
                    directive=directive,
                    is_timeline=bool(timeline),
                )
            return _PendingVLMResult(
                sent_obs=obs,
                action=action,
                observation_text=str(data.get("observation") or ""),
                raw_json=data,
                latency_ms=dt_ms,
                directive=directive,
                generation=generation,
            )
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            log.warning("Tier2 VLM 调用异常: %s", exc)
            if audit_dir is not None and call_seq > 0:
                self._write_audit_snapshot(
                    audit_dir,
                    call_seq,
                    jpeg,
                    stuck_alert,
                    data=data,
                    latency_ms=dt_ms,
                    user_prompt=user_prompt,
                    raw_text=raw_text,
                    action=action,
                    directive=directive,
                    is_timeline=bool(timeline),
                    error=str(exc),
                )
            return _PendingVLMResult(
                sent_obs=obs,
                action=None,
                observation_text="",
                raw_json={},
                latency_ms=dt_ms,
                generation=generation,
                error=str(exc),
            )

    @staticmethod
    def _write_audit_snapshot(
        audit_dir: Path,
        call_seq: int,
        jpeg: bytes,
        stuck_alert: str,
        *,
        data: dict[str, Any],
        latency_ms: float,
        user_prompt: str = "",
        raw_text: str = "",
        action: PrimitiveAction | None = None,
        directive: StrategyDirective | None = None,
        is_timeline: bool = False,
        error: str = "",
    ) -> None:
        """Write everything about ONE cloud-VLM call in human-readable form.

        <run>/vlm_calls/_system_prompt.txt  exact system prompt (same for every call)
        <run>/vlm_calls/call_012.md         exact user prompt + image name + raw reply + parsed plan
        <run>/vlm_calls/trace.txt           one compact line per call (grep-able summary)
        <run>/vlm_12.jpg                    the labelled timeline (or legacy BEFORE|NOW) image actually sent (ring of 25)
        <run>/vlm_log.jsonl                 machine-readable record (same data, one JSON per line)
        """
        try:
            audit_dir.mkdir(parents=True, exist_ok=True)
            calls_dir = audit_dir / "vlm_calls"
            calls_dir.mkdir(parents=True, exist_ok=True)
            slot = ((call_seq - 1) % 25) + 1
            img_name = f"vlm_{slot:02d}.jpg"
            (audit_dir / img_name).write_bytes(jpeg)
            stamp = time.strftime("%H:%M:%S")
            if directive is not None and directive.plan_steps:
                plan_txt = " → ".join(a.short_label() for a in directive.plan_steps)
            elif action is not None:
                plan_txt = action.short_label()
            else:
                plan_txt = "(未解析出动作)"
            subgoal = directive.subgoal if directive else (action.subgoal if action else "")
            observation = str(data.get("observation") or "")

            sys_file = calls_dir / "_system_prompt.txt"
            if not sys_file.exists():
                sys_file.write_text(_UNIVERSAL_VLM_SYSTEM_PROMPT, encoding="utf-8")

            img_note = (
                "时间条：从左上到右下时间顺序 T0 起点 → 中间采样 → NOW 当前；每格顶部标注时刻与动作/结果"
                if is_timeline
                else "左 = BEFORE 上次决定时；右 = NOW 执行完上一段按键后"
            )
            body = [
                f"# DeepSeek 调用 #{call_seq}  {stamp}  耗时 {latency_ms:.0f} ms",
                f"图片: {img_name} （{img_note}）",
                f"触发: {stuck_alert or '常规决策（无异常）'}",
                "",
                "## 发给 DeepSeek 的 User Prompt",
                "",
                user_prompt,
                "",
                "## DeepSeek 原始回复",
                "",
                raw_text or "(空)",
                "",
                "## 解析结果",
                "",
                f"- 短期目标: {subgoal}",
                f"- 执行步骤: {plan_txt}",
            ]
            if error:
                body.append(f"- 错误: {error}")
            (calls_dir / f"call_{call_seq:03d}.md").write_text("\n".join(body) + "\n", encoding="utf-8")

            with (calls_dir / "trace.txt").open("a", encoding="utf-8") as f:
                f.write(
                    f"#{call_seq:03d} {stamp} {latency_ms / 1000:.2f}s | 目标: {subgoal or '-'} | "
                    f"执行: {plan_txt} | 看图: {observation[:70]}\n"
                )

            import json as _json

            rec = {
                "seq": call_seq,
                "time": stamp,
                "img": img_name,
                "prompt_file": f"vlm_calls/call_{call_seq:03d}.md",
                "latency_ms": round(latency_ms, 0),
                "stuck_alert": stuck_alert,
                "plan": plan_txt,
                "raw_text": raw_text,
                "raw": data,
            }
            if error:
                rec["error"] = error
            with (audit_dir / "vlm_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(_json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def dispatch_async(
        self,
        *,
        before_frame: np.ndarray | None,
        current_frame: np.ndarray,
        timeline: list[tuple[np.ndarray, str]] | None = None,
        obs: VisualObservation,
        goal: str,
        current_subgoal: str,
        recent_episodes: list[ActionEpisode],
        blacklisted: list[str],
        lessons: list[str],
        stall_streak: int,
        now: float,
        force: bool = False,
        generation: int = 0,
        stuck_alert: str = "",
        rhythm_text: str = "",
        active_directive_text: str = "",
        audit_dir: Path | None = None,
    ) -> bool:
        """Fire a non-blocking background VLM call; returns True if dispatched."""
        if not self.can_dispatch(now, force=force):
            return False
        with self._lock:
            self._busy = True
            self._last_dispatch_at = now
            self._call_times.append(now)
            self.calls += 1
            call_seq = self.calls

        bf_copy = before_frame.copy() if before_frame is not None else None
        cf_copy = current_frame.copy()
        tl_copy = [(pair[0].copy(), pair[1]) for pair in timeline] if timeline else None
        ep_copy = list(recent_episodes[-4:])
        blk_copy = list(blacklisted)
        ls_copy = list(lessons)

        def _worker() -> None:
            res = self.query_sync(
                before_frame=bf_copy,
                current_frame=cf_copy,
                timeline=tl_copy,
                obs=obs,
                goal=goal,
                current_subgoal=current_subgoal,
                recent_episodes=ep_copy,
                blacklisted=blk_copy,
                lessons=ls_copy,
                stall_streak=stall_streak,
                generation=generation,
                stuck_alert=stuck_alert,
                rhythm_text=rhythm_text,
                active_directive_text=active_directive_text,
                audit_dir=audit_dir,
                call_seq=call_seq,
            )
            with self._lock:
                self._pending = res
                self._busy = False

        threading.Thread(target=_worker, name="visor-core-vlm", daemon=True).start()
        return True

    def poll(
        self,
        current_obs: VisualObservation,
        store: ExperienceStore,
        *,
        expected_generation: int | None = None,
        last_turn_kind: str = "",
        turn_reversals: int = 0,
    ) -> TierDecision | None:
        """Check if an async VLM reply arrived, applying Generation, Stale-Scene, Blacklist & Ping-Pong guards."""
        with self._lock:
            res = self._pending
            self._pending = None
        if res is None:
            return None
        if res.error or res.action is None:
            return TierDecision(
                tier=2,
                action=None,
                escalate=False,
                reason=f"Tier2 VLM返回失败: {res.error}",
                latency_ms=res.latency_ms,
                meta={"vlm_error": True},
            )

        # Guard 0: Plan-Generation Check — drop pre-collision async replies immediately!
        if expected_generation is not None and res.generation != expected_generation:
            self.stale_drops += 1
            return TierDecision(
                tier=2,
                action=None,
                escalate=False,
                reason=f"丢弃跨代过期VLM响应(gen={res.generation}!=cur={expected_generation})",
                latency_ms=res.latency_ms,
                meta={"stale_drop": True, "generation_mismatch": True},
            )

        # Guard 1: Stale-Scene Check — discard if view already changed substantially while thinking
        sim = current_obs.fingerprint.similarity(res.sent_obs.fingerprint)
        if sim < self._cfg.vlm_stale_sim_threshold:
            self.stale_drops += 1
            return TierDecision(
                tier=2,
                action=None,
                escalate=False,
                reason=f"丢弃过期VLM响应(画面已变 sim={sim:.2f}<{self._cfg.vlm_stale_sim_threshold})",
                latency_ms=res.latency_ms,
                meta={"stale_drop": True, "sim": round(sim, 3)},
            )

        # Guard 2: Anti-Repeat Echo-Chamber Veto — never repeat a blacklisted action!
        is_blk, blk_reason = store.is_action_blacklisted(current_obs.fingerprint, res.action.signature())
        if is_blk:
            self.vetoes += 1
            return TierDecision(
                tier=2,
                action=None,
                escalate=False,
                reason=f"否决VLM重复失败动作 {res.action.signature()} ({blk_reason})",
                latency_ms=res.latency_ms,
                meta={"vetoed": True, "vetoed_sig": res.action.signature()},
            )

        # Guard 3: Anti-Ping-Pong Veto — stop repeated left<->right oscillation without movement
        action = res.action
        if self._cfg.control_mode == "3d" and turn_reversals >= 1:
            reversing = (
                (last_turn_kind == "turn_left" and res.action.kind == "turn_right")
                or (last_turn_kind == "turn_right" and res.action.kind == "turn_left")
            )
            # A second reversal can mean we overshot a narrow opening.
            # Sample the midpoint before resorting to the full escape sweep.
            # Stay within the same short-turn blacklist bucket (<60 degrees).
            if reversing and turn_reversals == 1 and 30 <= action.angle_deg < 60:
                action = replace(action, angle_deg=action.angle_deg / 2)
            elif reversing and turn_reversals >= 2:
                self.vetoes += 1
                return TierDecision(
                    tier=2,
                    action=None,
                    escalate=False,
                    reason=f"否决VLM原地左右往复摆动({last_turn_kind}->{res.action.kind}, 往复{turn_reversals}次)",
                    latency_ms=res.latency_ms,
                    meta={"vetoed": True, "oscillation_veto": True},
                )

        return TierDecision(
            tier=2,
            action=action,
            escalate=False,
            reason=f"Tier2(VLM {res.latency_ms:.0f}ms): {res.action.reason}",
            latency_ms=res.latency_ms,
            directive=res.directive,
            meta={
                "observation": res.observation_text,
                "diagnosis": res.directive.diagnosis if res.directive else "",
                "behavior_bias": res.directive.behavior_bias if res.directive else "default",
                "learned_rule": res.directive.learned_rule if res.directive else "",
                "raw": res.raw_json,
            },
        )

    @classmethod
    def _parse_directive(
        cls,
        data: dict[str, Any],
        *,
        frame_w: int = 0,
        frame_h: int = 0,
    ) -> tuple[PrimitiveAction, StrategyDirective]:
        """Parse both primary action and rich ongoing behavioral directive + optional multi-step plan."""
        if not isinstance(data, dict):
            data = {}
        primary = cls._parse_action(data, frame_w=frame_w, frame_h=frame_h)

        valid_biases = {
            "default",
            "explore_left",
            "explore_right",
            "advance_straight",
            "retreat_and_reroute",
            "interact_target",
            "seek_elevation",
            "cautious_recover",
        }
        bias_raw = str(data.get("behavior_bias") or data.get("behavior_direction") or "default").strip().lower()
        bias: BehaviorBias = bias_raw if bias_raw in valid_biases else "default"  # type: ignore[assignment]

        raw_steps = data.get("plan_steps")
        steps: list[PrimitiveAction] = []
        if isinstance(raw_steps, list) and raw_steps:
            for item in raw_steps[:4]:
                if isinstance(item, dict) and item.get("kind"):
                    merged = {
                        "subgoal": data.get("subgoal") or "",
                        "reason": item.get("reason") or data.get("reason") or "",
                        **item,
                    }
                    steps.append(cls._parse_action(merged, frame_w=frame_w, frame_h=frame_h))
        if not steps:
            steps = [primary]
        else:
            primary = steps[0]

        ttl = int(max(1, min(10, round(cls._safe_float(data.get("ttl_steps"), 4.0)))))
        directive = StrategyDirective(
            diagnosis=str(data.get("diagnosis") or "")[:160],
            subgoal=str(data.get("subgoal") or primary.subgoal or "")[:100],
            behavior_bias=bias,
            plan_steps=tuple(steps),
            learned_rule=str(data.get("learned_rule") or "")[:160],
            stop_condition=str(data.get("stop_condition") or "")[:100],
            ttl_steps=ttl,
            source_tier=2,
        )
        return primary, directive

    @staticmethod
    def _safe_float(val: Any, default: float) -> float:
        if val is None or isinstance(val, bool):
            return default
        if isinstance(val, (int, float)):
            f = float(val)
            return f if math.isfinite(f) else default
        if isinstance(val, str):
            m = re.search(r"[-+]?\d+(?:\.\d+)?", val)
            if m:
                try:
                    f = float(m.group(0))
                    return f if math.isfinite(f) else default
                except ValueError:
                    return default
        return default

    @classmethod
    def _parse_action(
        cls,
        data: dict[str, Any],
        *,
        frame_w: int = 0,
        frame_h: int = 0,
    ) -> PrimitiveAction:
        if not isinstance(data, dict):
            data = {}
        kind_raw = str(data.get("kind") or "wait").strip().lower()
        kind: ActionKind = kind_raw if kind_raw in _ALLOWED_KINDS else "wait"  # type: ignore[assignment]
        duration_s = cls._safe_float(data.get("duration_s"), 1.1)
        duration_s = max(0.15, min(4.0, duration_s))
        angle_deg = cls._safe_float(data.get("angle_deg"), 0.0)
        angle_deg = max(0.0, min(180.0, abs(angle_deg)))
        # Turns are expressed either as a calibrated angle (legacy) or as a plain timed key
        # hold (angle_deg = 0, duration_s = seconds to hold the turn key). The pilot prompt
        # asks for timed holds because the VLM reads how far it actually turned off the next
        # frame itself. Only back_and_turn_* keeps an angle requirement (their phase 2 is a turn).
        if kind in ("back_and_turn_left", "back_and_turn_right") and angle_deg < 15.0:
            angle_deg = 65.0

        tn = data.get("target_norm")
        target_norm: tuple[float, float] | None = None
        if isinstance(tn, (list, tuple)) and len(tn) == 2:
            raw_u = cls._safe_float(tn[0], -1.0)
            raw_v = cls._safe_float(tn[1], -1.0)
            if 0.0 <= raw_u <= 1.0 and 0.0 <= raw_v <= 1.0:
                target_norm = (max(0.02, min(0.98, raw_u)), max(0.02, min(0.98, raw_v)))
            elif (
                frame_w > 1
                and frame_h > 1
                and 0.0 <= raw_u <= float(frame_w)
                and 0.0 <= raw_v <= float(frame_h)
            ):
                # Auto-normalize if a VLM returns pixel coordinates instead of [0..1]
                target_norm = (
                    max(0.02, min(0.98, raw_u / float(frame_w))),
                    max(0.02, min(0.98, raw_v / float(frame_h))),
                )

        key_raw = data.get("key")
        key = normalize_hid_key(str(key_raw)) if key_raw else None
        if kind == "press_key" and key is None:
            kind = "wait"

        eff_raw = str(data.get("expected_effect") or "").strip().lower()
        valid_effs = {
            "forward_motion",
            "backward_motion",
            "lateral_motion",
            "turn_left",
            "turn_right",
            "ui_change",
            "scene_change",
            "none",
        }
        # Expected effect of deterministic primitives is defined by the physical action itself.
        # Letting the VLM override it (e.g. tagging back_and_turn_right as backward_motion) made
        # the verifier grade only the back-step and declare SUCCESS even when the turn never
        # happened — a core reason the bot kept walking into the same wall.
        if kind in _DEFAULT_EFFECT:
            expected_effect: ExpectedEffect = _DEFAULT_EFFECT[kind]
        else:
            expected_effect = eff_raw if eff_raw in valid_effs else "none"  # type: ignore[assignment]

        return PrimitiveAction(
            kind=kind,
            duration_s=duration_s,
            angle_deg=angle_deg,
            target_norm=target_norm,
            key=key,
            expected_effect=expected_effect,
            subgoal=str(data.get("subgoal") or "")[:80],
            reason=str(data.get("reason") or "")[:120] or str(data.get("observation") or "")[:120],
            source_tier=2,
            confidence=0.85,
        )
