"""Unified Self-Learning Experience Store & Session Distiller for Visor Core v2.

Directly fixes all 5 failure modes found in the legacy 5-stack audit:
  1. Uses wall-clock `time.time()` everywhere (never `time.monotonic()` on disk).
  2. Uses crash-safe atomic JSON writes (`visor.atomic.atomic_write_json`).
  3. Anti-repeat failure blacklist blocks repeating the same failed action at a
     visually similar scene across ALL tiers (Tier 0, Tier 1, Tier 2).
  4. Verified Habit promotion with strict counter-example auto-demotion (no
     zombie 0-win recipes; instant withdrawal when a skin/map changes).
  5. Post-run SessionDistiller prunes dead entries, extracts concise textual
     lessons for 0.8B / VLM prompts, and writes honest truth-metric reports.
"""

from __future__ import annotations

import difflib
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..atomic import atomic_write_json, atomic_write_text, load_json_tolerant
from .contracts import (
    ActionEpisode,
    AnomalyKind,
    CoreConfig,
    PrimitiveAction,
    StrategyDirective,
    VisualFingerprint,
)

log = logging.getLogger(__name__)

_BACKOFF_STEPS_S = (12.0, 35.0, 90.0, 300.0)


def _normalize_goal_key(goal: str) -> str:
    txt = " ".join((goal or "").strip().lower().split())
    return txt[:80] or "default"


def _char_bigrams(text: str) -> set[str]:
    compact = "".join(ch for ch in text if ch.isalnum())
    if len(compact) < 2:
        return {compact} if compact else set()
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def _goals_compatible(stored_key: str, query_key: str) -> bool:
    """Allow exact match, generic habits, or high bigram overlap for rephrased goals."""
    if stored_key == query_key or stored_key == "generic":
        return True
    a = _char_bigrams(stored_key)
    b = _char_bigrams(query_key)
    if not a or not b:
        return False
    inter = len(a & b)
    union = len(a | b)
    return (inter / max(1, union)) >= 0.45 or (inter / min(len(a), len(b))) >= 0.60


@dataclass
class FailureEntry:
    """Short-term anti-repeat record for one (visual scene, action signature)."""

    scene_fp: VisualFingerprint
    action_sig: str
    fail_count: int = 1
    first_fail_at: float = 0.0
    last_fail_at: float = 0.0
    cooldown_until: float = 0.0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_fp": self.scene_fp.to_dict(),
            "action_sig": self.action_sig,
            "fail_count": self.fail_count,
            "first_fail_at": round(self.first_fail_at, 3),
            "last_fail_at": round(self.last_fail_at, 3),
            "cooldown_until": round(self.cooldown_until, 3),
            "detail": self.detail[:120],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FailureEntry":
        return cls(
            scene_fp=VisualFingerprint.from_dict(d.get("scene_fp", {})),
            action_sig=str(d.get("action_sig", "")),
            fail_count=int(d.get("fail_count", 1)),
            first_fail_at=float(d.get("first_fail_at", 0.0)),
            last_fail_at=float(d.get("last_fail_at", 0.0)),
            cooldown_until=float(d.get("cooldown_until", 0.0)),
            detail=str(d.get("detail", "")),
        )


@dataclass
class HabitEntry:
    """Verified, transferable pure-vision habit with counter-example demotion."""

    habit_id: int
    goal_key: str
    scene_fp: VisualFingerprint
    action: PrimitiveAction
    wins: int = 0
    fails: int = 0
    consecutive_fails: int = 0
    created_at: float = 0.0
    last_used_at: float = 0.0
    summary: str = ""

    @property
    def win_rate(self) -> float:
        total = self.wins + self.fails
        return (self.wins / total) if total > 0 else 0.0

    @property
    def net_score(self) -> float:
        return float(self.wins) - 2.0 * float(self.fails)

    def to_dict(self) -> dict[str, Any]:
        return {
            "habit_id": self.habit_id,
            "goal_key": self.goal_key,
            "scene_fp": self.scene_fp.to_dict(),
            "action": self.action.to_dict(),
            "wins": self.wins,
            "fails": self.fails,
            "consecutive_fails": self.consecutive_fails,
            "created_at": round(self.created_at, 3),
            "last_used_at": round(self.last_used_at, 3),
            "summary": self.summary[:120],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HabitEntry":
        return cls(
            habit_id=int(d.get("habit_id", 0)),
            goal_key=str(d.get("goal_key", "default")),
            scene_fp=VisualFingerprint.from_dict(d.get("scene_fp", {})),
            action=PrimitiveAction.from_dict(d.get("action", {})),
            wins=int(d.get("wins", 0)),
            fails=int(d.get("fails", 0)),
            consecutive_fails=int(d.get("consecutive_fails", 0)),
            created_at=float(d.get("created_at", 0.0)),
            last_used_at=float(d.get("last_used_at", 0.0)),
            summary=str(d.get("summary", "")),
        )


@dataclass
class PlaybookEntry:
    """One-shot verified VLM resolution replayed by Tier 0 next time (0 VLM calls!)."""

    playbook_id: int
    goal_key: str
    trigger_kind: str
    scene_fp: VisualFingerprint
    directive: StrategyDirective
    wins: int = 1
    fails: int = 0
    consecutive_fails: int = 0
    created_at: float = 0.0
    last_used_at: float = 0.0
    last_replayed_at: float = 0.0

    @property
    def win_rate(self) -> float:
        total = self.wins + self.fails
        return (self.wins / total) if total > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "playbook_id": self.playbook_id,
            "goal_key": self.goal_key,
            "trigger_kind": self.trigger_kind,
            "scene_fp": self.scene_fp.to_dict(),
            "directive": self.directive.to_dict(),
            "wins": self.wins,
            "fails": self.fails,
            "consecutive_fails": self.consecutive_fails,
            "created_at": round(self.created_at, 3),
            "last_used_at": round(self.last_used_at, 3),
            "last_replayed_at": round(self.last_replayed_at, 3),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PlaybookEntry":
        return cls(
            playbook_id=int(d.get("playbook_id", 0)),
            goal_key=str(d.get("goal_key", "default")),
            trigger_kind=str(d.get("trigger_kind", "any")),
            scene_fp=VisualFingerprint.from_dict(d.get("scene_fp", {})),
            directive=StrategyDirective.from_dict(d.get("directive", {})),
            wins=int(d.get("wins", 1)),
            fails=int(d.get("fails", 0)),
            consecutive_fails=int(d.get("consecutive_fails", 0)),
            created_at=float(d.get("created_at", 0.0)),
            last_used_at=float(d.get("last_used_at", 0.0)),
            last_replayed_at=float(d.get("last_replayed_at", 0.0)),
        )


@dataclass
class DistillationReport:
    """Truth-metrics summary produced after a run or distillation cycle."""

    run_id: str
    goal: str
    total_episodes: int
    success_count: int
    blocked_count: int
    no_effect_count: int
    tier0_count: int
    tier1_count: int
    tier2_count: int
    vlm_calls: int
    local_08b_calls: int
    habit_recalls: int
    repeat_vetoes: int
    habits_promoted: int
    habits_demoted: int
    zombies_pruned: int
    playbook_recalls: int = 0
    playbooks_learned: int = 0
    playbooks_demoted: int = 0
    rhythm_interventions: int = 0
    uncertain_count: int = 0
    lessons: list[str] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return self.success_count / max(1, self.total_episodes)

    @property
    def blocked_rate(self) -> float:
        return self.blocked_count / max(1, self.total_episodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "goal": self.goal,
            "total_episodes": self.total_episodes,
            "success_count": self.success_count,
            "blocked_count": self.blocked_count,
            "no_effect_count": self.no_effect_count,
            "uncertain_count": self.uncertain_count,
            "success_rate": round(self.success_rate, 3),
            "blocked_rate": round(self.blocked_rate, 3),
            "tier0_count": self.tier0_count,
            "tier1_count": self.tier1_count,
            "tier2_count": self.tier2_count,
            "vlm_calls": self.vlm_calls,
            "local_08b_calls": self.local_08b_calls,
            "habit_recalls": self.habit_recalls,
            "repeat_vetoes": self.repeat_vetoes,
            "habits_promoted": self.habits_promoted,
            "habits_demoted": self.habits_demoted,
            "zombies_pruned": self.zombies_pruned,
            "playbook_recalls": self.playbook_recalls,
            "playbooks_learned": self.playbooks_learned,
            "playbooks_demoted": self.playbooks_demoted,
            "rhythm_interventions": self.rhythm_interventions,
            "lessons": list(self.lessons),
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Visor Core 运行复盘报告 ({self.run_id})",
            "",
            f"- **目标**: {self.goal}",
            f"- **动作闭环总数**: {self.total_episodes} "
            f"(成功 {self.success_count} / 撞墙受阻 {self.blocked_count} / 无效 {self.no_effect_count} / 待大模型判定 {self.uncertain_count})",
            f"- **动作成功率**: {self.success_rate * 100:.1f}% | **撞墙受阻率**: {self.blocked_rate * 100:.1f}%",
            f"- **三层分层占比**: Tier 0 本能/习惯 = {self.tier0_count} | "
            f"Tier 1 本机0.8B = {self.tier1_count} (调用 {self.local_08b_calls} 次) | "
            f"Tier 2 云端VLM = {self.tier2_count} (调用 {self.vlm_calls} 次)",
            f"- **自学习闭环**: 习惯命中 {self.habit_recalls} 次 | 策略剧本直复 {self.playbook_recalls} 次 "
            f"(新学 {self.playbooks_learned} / 降级 {self.playbooks_demoted}) | "
            f"节奏/异常介入 {self.rhythm_interventions} 次 | 拦截重复犯错 {self.repeat_vetoes} 次 | "
            f"新晋升习惯 {self.habits_promoted} | 反例降级 {self.habits_demoted} | 清理僵尸 {self.zombies_pruned}",
            "",
            "## 提炼经验",
        ]
        if self.lessons:
            for item in self.lessons:
                lines.append(f"- {item}")
        else:
            lines.append("- （本轮暂无新增抽象教训）")
        return "\n".join(lines) + "\n"


class ExperienceStore:
    """Persistent, self-pruning pure-vision experience memory."""

    def __init__(
        self,
        path: str | Path,
        cfg: CoreConfig,
        *,
        max_habits: int = 200,
        max_failures: int = 120,
        max_lessons: int = 12,
    ) -> None:
        self.path = Path(path)
        self._cfg = cfg
        self._max_habits = max_habits
        self._max_failures = max_failures
        self._max_lessons = max_lessons

        self._next_habit_id: int = 1
        self._next_playbook_id: int = 1
        self.habits: list[HabitEntry] = []
        self.playbooks: list[PlaybookEntry] = []
        self.failures: list[FailureEntry] = []
        self.lessons: list[str] = []
        self._dirty: bool = False
        self.habits_promoted_session: int = 0
        self.habits_demoted_session: int = 0
        self.playbooks_learned_session: int = 0
        self.playbooks_demoted_session: int = 0

        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        data = load_json_tolerant(self.path, default={})
        if not isinstance(data, dict):
            return
        self._next_habit_id = int(data.get("next_habit_id", 1))
        self._next_playbook_id = int(data.get("next_playbook_id", 1))
        self.habits = [HabitEntry.from_dict(x) for x in data.get("habits", []) if isinstance(x, dict)]
        self.playbooks = [PlaybookEntry.from_dict(x) for x in data.get("playbooks", []) if isinstance(x, dict)]
        self.failures = [FailureEntry.from_dict(x) for x in data.get("failures", []) if isinstance(x, dict)]
        self.lessons = [str(x) for x in data.get("lessons", []) if str(x).strip()][: self._max_lessons]
        self._prune_expired_failures(time.time())

    def save(self, *, force: bool = False) -> None:
        if not force and not self._dirty:
            return
        now = time.time()
        self._prune_expired_failures(now)
        payload = {
            "version": 2,
            "saved_at": round(now, 3),
            "next_habit_id": self._next_habit_id,
            "next_playbook_id": self._next_playbook_id,
            "habits": [h.to_dict() for h in self.habits],
            "playbooks": [p.to_dict() for p in self.playbooks],
            "failures": [f.to_dict() for f in self.failures],
            "lessons": list(self.lessons[: self._max_lessons]),
        }
        atomic_write_json(self.path, payload, indent=2)
        self._dirty = False

    # ---------------- Anti-Repeat Failure Memory ----------------

    def _prune_expired_failures(self, now_wall: float) -> None:
        # Keep failure memory up to 30 min past cooldown for pattern recall, drop older
        self.failures = [f for f in self.failures if now_wall < f.cooldown_until + 600.0]
        if len(self.failures) > self._max_failures:
            self.failures.sort(key=lambda x: x.last_fail_at, reverse=True)
            self.failures = self.failures[: self._max_failures]

    def is_action_blacklisted(
        self,
        fp: VisualFingerprint,
        action_sig: str,
        *,
        now_wall: float | None = None,
    ) -> tuple[bool, str]:
        now = time.time() if now_wall is None else now_wall
        for entry in self.failures:
            if entry.action_sig != action_sig:
                continue
            if now >= entry.cooldown_until:
                continue
            sim = fp.similarity(entry.scene_fp)
            if sim >= self._cfg.failure_sim:
                rem = max(1.0, entry.cooldown_until - now)
                return True, f"相似画面(sim={sim:.2f})曾失败{entry.fail_count}次，冷却剩{rem:.0f}s: {entry.detail}"
        return False, ""

    def blacklisted_actions_here(
        self,
        fp: VisualFingerprint,
        *,
        now_wall: float | None = None,
    ) -> list[str]:
        now = time.time() if now_wall is None else now_wall
        blocked: list[str] = []
        for entry in self.failures:
            if now < entry.cooldown_until and fp.similarity(entry.scene_fp) >= self._cfg.failure_sim:
                if entry.action_sig not in blocked:
                    blocked.append(entry.action_sig)
        return blocked

    def _record_failure(self, fp: VisualFingerprint, action_sig: str, detail: str, now: float) -> None:
        for entry in self.failures:
            if entry.action_sig == action_sig and fp.similarity(entry.scene_fp) >= self._cfg.failure_sim:
                entry.fail_count += 1
                entry.last_fail_at = now
                backoff = _BACKOFF_STEPS_S[min(entry.fail_count - 1, len(_BACKOFF_STEPS_S) - 1)]
                entry.cooldown_until = now + backoff
                entry.detail = detail[:120]
                self._dirty = True
                return
        self.failures.append(
            FailureEntry(
                scene_fp=fp,
                action_sig=action_sig,
                fail_count=1,
                first_fail_at=now,
                last_fail_at=now,
                cooldown_until=now + _BACKOFF_STEPS_S[0],
                detail=detail[:120],
            )
        )
        self._dirty = True

    def _clear_failure(self, fp: VisualFingerprint, action_sig: str) -> None:
        before = len(self.failures)
        self.failures = [
            f for f in self.failures
            if not (f.action_sig == action_sig and fp.similarity(f.scene_fp) >= self._cfg.failure_sim)
        ]
        if len(self.failures) != before:
            self._dirty = True

    # ---------------- Verified Habit Recall & Learning ----------------

    def recall_habit(
        self,
        goal: str,
        fp: VisualFingerprint,
        *,
        now_wall: float | None = None,
    ) -> tuple[HabitEntry | None, float]:
        """Find best promoted, non-blacklisted habit matching current visual scene."""
        now = time.time() if now_wall is None else now_wall
        gkey = _normalize_goal_key(goal)
        best: HabitEntry | None = None
        best_score = -1.0
        best_sim = 0.0

        for h in self.habits:
            if not _goals_compatible(h.goal_key, gkey):
                continue
            if h.consecutive_fails > 0:
                continue
            if h.wins < self._cfg.habit_min_wins or h.win_rate < self._cfg.habit_min_win_rate:
                continue
            sim = fp.similarity(h.scene_fp)
            if sim < self._cfg.habit_recall_sim:
                continue
            blacklisted, _ = self.is_action_blacklisted(fp, h.action.signature(), now_wall=now)
            if blacklisted:
                continue
            # Prefer higher similarity + proven win rate
            score = sim * 0.70 + h.win_rate * 0.30
            if score > best_score:
                best_score = score
                best = h
                best_sim = sim

        if best is not None:
            best.last_used_at = now
            self._dirty = True
        return best, best_sim

    def record_episode(self, ep: ActionEpisode, *, recalled_habit_id: int | None = None) -> None:
        """Update failure memory and habit confidence from ONE verified episode."""
        now = ep.wall_time or time.time()
        sig = ep.action.signature()
        gkey = _normalize_goal_key(ep.goal)

        if ep.verdict in ("BLOCKED", "NO_EFFECT"):
            # Critical fix: if the agent moved freely down a corridor and hit a wall
            # at the END (`before_fp` differs from `after_fp`), blacklist `after_fp`
            # (where the wall actually sits) instead of wrongly blaming open `before_fp`!
            moved_before_block = (
                ep.verdict == "BLOCKED"
                and ep.action.kind in ("walk_forward", "step_back", "strafe_left", "strafe_right")
                and ep.before_fp.similarity(ep.after_fp) < self._cfg.failure_sim
            )
            fail_fp = ep.after_fp if moved_before_block else ep.before_fp
            self._record_failure(fail_fp, sig, ep.detail, now)
            # Counter-example auto-demotion: immediately punish any matching habit!
            for h in self.habits:
                matched_id = (recalled_habit_id is not None and h.habit_id == recalled_habit_id)
                matched_sim = (
                    h.action.signature() == sig
                    and fail_fp.similarity(h.scene_fp) >= self._cfg.failure_sim
                )
                if matched_id or matched_sim:
                    was_active = (
                        h.consecutive_fails == 0
                        and h.wins >= self._cfg.habit_min_wins
                        and h.win_rate >= self._cfg.habit_min_win_rate
                    )
                    h.fails += 1
                    h.consecutive_fails += 1
                    h.last_used_at = now
                    if was_active:
                        self.habits_demoted_session += 1
                    self._dirty = True
            return

        if ep.verdict != "SUCCESS":
            return

        # Verified success clears any stale failure blacklist at this visual scene
        self._clear_failure(ep.before_fp, sig)

        # Don't memorize trivial wait/stop OR standalone pure turns as Tier 0 auto-habits:
        # standalone turn_left <-> turn_right can lock into a self-reinforcing 2-cycle oscillation!
        if ep.action.kind in ("wait", "stop", "done", "turn_left", "turn_right", "scan_around", "back_and_turn_left", "back_and_turn_right"):
            return

        # Reinforce matching habit if one exists
        for h in self.habits:
            if (
                _goals_compatible(h.goal_key, gkey)
                and h.action.signature() == sig
                and ep.before_fp.similarity(h.scene_fp) >= self._cfg.habit_recall_sim
            ):
                was_promoted = (h.wins >= self._cfg.habit_min_wins and h.win_rate >= self._cfg.habit_min_win_rate)
                h.wins += 1
                h.consecutive_fails = 0
                h.last_used_at = now
                now_promoted = (h.wins >= self._cfg.habit_min_wins and h.win_rate >= self._cfg.habit_min_win_rate)
                if not was_promoted and now_promoted:
                    self.habits_promoted_session += 1
                self._dirty = True
                return

        # Otherwise create a new candidate habit (starts at wins=1; needs >=2 to promote to Tier 0!)
        promoted_action = PrimitiveAction(
            kind=ep.action.kind,
            duration_s=ep.action.duration_s,
            angle_deg=ep.action.angle_deg,
            target_norm=ep.action.target_norm,
            key=ep.action.key,
            expected_effect=ep.action.expected_effect,
            subgoal=ep.action.subgoal,
            reason=f"复用已验证经验: {ep.action.reason[:50]}",
            source_tier=0,
            confidence=0.90,
        )
        entry = HabitEntry(
            habit_id=self._next_habit_id,
            goal_key=gkey,
            scene_fp=ep.before_fp,
            action=promoted_action,
            wins=1,
            fails=0,
            consecutive_fails=0,
            created_at=now,
            last_used_at=now,
            summary=ep.action.reason[:100] or ep.detail[:100],
        )
        self._next_habit_id += 1
        self.habits.append(entry)
        self._evict_if_full()
        self._dirty = True

    def _evict_if_full(self) -> None:
        if len(self.habits) <= self._max_habits:
            return
        # Evict lowest net_score, then OLDEST wall-clock last_used_at (never evicts newest!)
        self.habits.sort(key=lambda h: (h.net_score, h.last_used_at))
        self.habits = self.habits[len(self.habits) - self._max_habits :]

    def prompt_lessons(self, limit: int = 5) -> list[str]:
        return list(self.lessons[-limit:])

    def add_lesson_realtime(self, lesson: str) -> None:
        """Immediately record a concise learned rule during runtime (near-duplicates dropped)."""
        clean = " ".join((lesson or "").strip().split())[:140]
        if not clean:
            return
        norm = re.sub(r"[\s，。、；;,.!！?？:：]+", "", clean)
        for old in self.lessons:
            old_norm = re.sub(r"[\s，。、；;,.!！?？:：]+", "", old)
            if norm == old_norm or norm in old_norm or old_norm in norm:
                return
            if difflib.SequenceMatcher(None, norm, old_norm).ratio() >= 0.72:
                return
        self.lessons.append(clean)
        self.lessons = self.lessons[-self._max_lessons :]
        self._dirty = True

    # ---------------- One-Shot Verified VLM Playbooks ----------------

    def recall_playbook(
        self,
        goal: str,
        fp: VisualFingerprint,
        trigger_kind: str,
        *,
        now_wall: float | None = None,
    ) -> tuple[PlaybookEntry | None, float]:
        """Recall a VLM-taught Playbook handled ONCE before, so Tier 0 runs it with 0 VLM calls!"""
        now = time.time() if now_wall is None else now_wall
        gkey = _normalize_goal_key(goal)
        best: PlaybookEntry | None = None
        best_score = -1.0
        best_sim = 0.0

        for pb in self.playbooks:
            if pb.consecutive_fails > 0 or pb.wins < 1:
                continue
            if not _goals_compatible(pb.goal_key, gkey):
                continue
            if pb.trigger_kind != trigger_kind and pb.trigger_kind != "any":
                continue
            if not pb.directive.plan_steps:
                continue
            # Anti-loop cooldown prevents a Playbook from firing back-to-back in a loop
            if pb.last_replayed_at > 0.0 and (now - pb.last_replayed_at) < self._cfg.playbook_cooldown_s:
                continue
            sim = fp.similarity(pb.scene_fp)
            if sim < self._cfg.playbook_recall_sim:
                continue
            first_sig = pb.directive.plan_steps[0].signature()
            is_blk, _ = self.is_action_blacklisted(fp, first_sig, now_wall=now)
            if is_blk:
                continue
            score = sim * 0.72 + pb.win_rate * 0.28
            if score > best_score:
                best_score = score
                best = pb
                best_sim = sim

        if best is not None:
            best.last_used_at = now
            best.last_replayed_at = now
            self._dirty = True
        return best, best_sim

    def record_vlm_resolution(
        self,
        *,
        goal: str,
        trigger_kind: AnomalyKind | str,
        entry_fp: VisualFingerprint,
        directive: StrategyDirective,
        verified_steps: list[PrimitiveAction],
        now_wall: float | None = None,
    ) -> PlaybookEntry | None:
        """Real-time one-shot learning: save a verified VLM solution & lesson immediately!

        Next time the agent hits the same visual situation, Tier 0 replays this Playbook
        without calling the VLM again. Standalone pure turns on non-anomaly frames are
        skipped to preserve anti-oscillation safety.
        """
        now = time.time() if now_wall is None else now_wall
        # Always persist real-time learned rule immediately when VLM provided one
        rule_txt = directive.learned_rule.strip()
        if not rule_txt and directive.diagnosis.strip() and directive.subgoal.strip():
            rule_txt = f"{directive.diagnosis.strip()} -> {directive.subgoal.strip()}"
        if rule_txt:
            self.add_lesson_realtime(rule_txt)

        if not verified_steps:
            if self._dirty:
                self.save()
            return None

        # Filter out trivial wait/stop/done steps
        meaningful = [s for s in verified_steps if s.kind not in ("wait", "stop", "done")]
        if not meaningful:
            if self._dirty:
                self.save()
            return None

        # Only memorize a Playbook when it actually resolved an anomaly (trigger_kind != "none")
        # OR executed an interactive click/key — never turn routine `walk_forward` into permanent rules!
        is_routine_move_only = (
            str(trigger_kind or "none") == "none"
            and all(s.kind in ("walk_forward", "step_back", "strafe_left", "strafe_right") for s in meaningful)
        )
        if is_routine_move_only:
            if self._dirty:
                self.save()
            return None

        # Never memorize pure-turn-only sequences as Playbooks (turning alone can reinforce
        # spin loops; multi-step plans with walk/escape/click ARE memorized immediately!)
        if all(s.kind in ("turn_left", "turn_right", "scan_around") for s in meaningful):
            if self._dirty:
                self.save()
            return None

        gkey = _normalize_goal_key(goal)
        trig = str(trigger_kind or "none")
        frozen_steps = tuple(
            PrimitiveAction(
                kind=s.kind,
                duration_s=s.duration_s,
                angle_deg=s.angle_deg,
                target_norm=s.target_norm,
                key=s.key,
                expected_effect=s.expected_effect,
                subgoal=s.subgoal or directive.subgoal,
                reason=f"复用已学策略: {s.reason[:48] or directive.subgoal[:48]}",
                source_tier=0,
                confidence=0.92,
            )
            for s in meaningful[:4]
        )
        learned_dir = StrategyDirective(
            diagnosis=directive.diagnosis,
            subgoal=directive.subgoal,
            behavior_bias=directive.behavior_bias,
            plan_steps=frozen_steps,
            learned_rule=rule_txt,
            stop_condition=directive.stop_condition,
            ttl_steps=directive.ttl_steps,
            source_tier=0,
        )

        # Update existing matching Playbook if one already covers this (goal, trigger, scene)
        for pb in self.playbooks:
            if (
                _goals_compatible(pb.goal_key, gkey)
                and pb.trigger_kind == trig
                and entry_fp.similarity(pb.scene_fp) >= self._cfg.playbook_recall_sim
            ):
                pb.directive = learned_dir
                pb.wins += 1
                pb.consecutive_fails = 0
                pb.last_used_at = now
                self._dirty = True
                self.save()
                return pb

        pb = PlaybookEntry(
            playbook_id=self._next_playbook_id,
            goal_key=gkey,
            trigger_kind=trig,
            scene_fp=entry_fp,
            directive=learned_dir,
            wins=1,
            fails=0,
            consecutive_fails=0,
            created_at=now,
            last_used_at=now,
            last_replayed_at=0.0,
        )
        self._next_playbook_id += 1
        self.playbooks.append(pb)
        if len(self.playbooks) > 120:
            self.playbooks.sort(key=lambda p: (p.wins - 2 * p.fails, p.last_used_at))
            self.playbooks = self.playbooks[-120:]
        self.playbooks_learned_session += 1
        self._dirty = True
        self.save()
        return pb

    def reinforce_playbook(self, playbook_id: int, *, now_wall: float | None = None) -> None:
        now = time.time() if now_wall is None else now_wall
        for pb in self.playbooks:
            if pb.playbook_id == playbook_id:
                pb.wins += 1
                pb.consecutive_fails = 0
                pb.last_used_at = now
                self._dirty = True
                return

    def demote_playbook(self, playbook_id: int, *, now_wall: float | None = None) -> None:
        """One-strike instant auto-demotion when a replayed Playbook fails."""
        now = time.time() if now_wall is None else now_wall
        for pb in self.playbooks:
            if pb.playbook_id == playbook_id:
                was_active = pb.consecutive_fails == 0 and pb.wins >= 1
                pb.fails += 1
                pb.consecutive_fails += 1
                pb.last_used_at = now
                if was_active:
                    self.playbooks_demoted_session += 1
                self._dirty = True
                self.save()
                return

    # ---------------- Post-Run Distillation ----------------

    def distill_session(
        self,
        *,
        run_id: str,
        goal: str,
        episodes: list[ActionEpisode],
        vlm_calls: int,
        local_08b_calls: int,
        habit_recalls: int,
        repeat_vetoes: int,
        playbook_recalls: int = 0,
        rhythm_interventions: int = 0,
        report_dir: Path | None = None,
    ) -> DistillationReport:
        """Prune zombie entries, extract concise lessons, save memory, write report."""
        before_n = len(self.habits)
        # Prune zombie entries: 0-win with >=2 fails OR poor win rate (<35%) with >=4 trials
        self.habits = [
            h for h in self.habits
            if not ((h.wins == 0 and h.fails >= 2) or (h.wins + h.fails >= 4 and h.win_rate < 0.35))
        ]
        # Prune consistently broken Playbooks (failed >=2 times consecutively with <40% win rate)
        before_pb = len(self.playbooks)
        self.playbooks = [
            p for p in self.playbooks
            if not (p.consecutive_fails >= 2 and p.win_rate < 0.40)
        ]
        zombies_pruned = (before_n - len(self.habits)) + (before_pb - len(self.playbooks))

        # Extract concise actionable lessons from session episodes
        fail_counter: Counter[str] = Counter()
        win_counter: Counter[str] = Counter()
        for ep in episodes:
            if ep.verdict in ("BLOCKED", "NO_EFFECT"):
                fail_counter[ep.action.signature()] += 1
            elif ep.verdict == "SUCCESS":
                win_counter[ep.action.signature()] += 1

        new_lessons: list[str] = []
        for sig, cnt in fail_counter.most_common(3):
            if cnt >= 2:
                new_lessons.append(f"高频受阻动作 `{sig}` 失败 {cnt} 次：遇阻时应立即先短退再大幅转向开阔侧，勿重复直撞。")
        for sig, cnt in win_counter.most_common(2):
            if cnt >= 2 and sig not in ("wait", "stop"):
                new_lessons.append(f"高频有效动作 `{sig}` 验证成功 {cnt} 次，可在同类视觉场景优先复用。")

        for ls in new_lessons:
            self.add_lesson_realtime(ls)
        self.lessons = self.lessons[-self._max_lessons :]
        self._dirty = True
        self.save(force=True)

        report = DistillationReport(
            run_id=run_id,
            goal=goal,
            total_episodes=len(episodes),
            success_count=sum(1 for e in episodes if e.verdict == "SUCCESS"),
            blocked_count=sum(1 for e in episodes if e.verdict == "BLOCKED"),
            no_effect_count=sum(1 for e in episodes if e.verdict == "NO_EFFECT"),
            tier0_count=sum(1 for e in episodes if e.action.source_tier == 0),
            tier1_count=sum(1 for e in episodes if e.action.source_tier == 1),
            tier2_count=sum(1 for e in episodes if e.action.source_tier == 2),
            vlm_calls=vlm_calls,
            local_08b_calls=local_08b_calls,
            habit_recalls=habit_recalls,
            repeat_vetoes=repeat_vetoes,
            habits_promoted=self.habits_promoted_session,
            habits_demoted=self.habits_demoted_session,
            zombies_pruned=zombies_pruned,
            playbook_recalls=playbook_recalls,
            playbooks_learned=self.playbooks_learned_session,
            playbooks_demoted=self.playbooks_demoted_session,
            uncertain_count=sum(1 for e in episodes if e.verdict == "UNCERTAIN"),
            rhythm_interventions=rhythm_interventions,
            lessons=list(self.lessons[-6:]),
        )

        if report_dir is not None:
            report_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(report_dir / "metrics.json", report.to_dict(), indent=2)
            atomic_write_text(report_dir / "report.md", report.to_markdown())
            atomic_write_json(
                report_dir / "episodes.json",
                [e.to_dict() for e in episodes],
                indent=2,
            )
        return report
