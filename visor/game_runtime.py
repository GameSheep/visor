"""Unified Game Agent Runtime synthesizing four open-source game-control paradigms:

1. OpenRA-RL (Async latency-tolerant bridge):
   - `DropOldestChannel[T]`: bounded latest-state queue so slow LLM inference NEVER freezes a
     25-60Hz game loop or acts on stale buffered frames.
   - `SemanticActionRegistry` + `export_mcp_tools()` / `dispatch_mcp_tool()`: exposes high-level
     semantic game macro-actions via standard MCP tool schemas instead of raw millisecond clicks.
2. Open Game Agent (MCP + human-readable Markdown cross-session tactical memory):
   - `GameExperienceStore`: persists win/loss lessons per game in readable `<game_slug>.md`
     with situational retrieval by scene/HUD/tags for prompt augmentation.
3. Royale-RL (CV state features + Experience Replay Buffer + staged curriculum):
   - `ExperienceReplayBuffer`: circular transition store with returns-to-go calculation,
     reward-magnitude prioritized sampling, and JSONL offline export for sequence/RL training.
   - `CurriculumManager`: staged skill curriculum with rolling win-rate/reward auto-advance
     and regression auto-demote.
4. SerpentAI (Modular GamePlugin scaffold):
   - `GamePlugin` & `AsyncGameEnv`: window attach -> HUD/CV state extraction -> Gymnasium-like
     `reset() / observe() / step()` with hot-swappable `rule | rl_policy | llm_memory | hybrid`
     controller backends.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import asdict, dataclass, field
import enum
import json
import math
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Generic, Sequence, TypeVar

import numpy as np

from .game_rl import VisualStateEncoder, cosine_similarity
from .game_tools import analyze_game_hud

T = TypeVar("T")


# ---------------------------------------------------------------------------
# 1. Latency-Tolerance Tiering & OpenRA-RL DropOldest Async Channel
# ---------------------------------------------------------------------------


class GameLatencyTier(str, enum.Enum):
    """Classify games by decision-cycle latency tolerance."""

    TURN_BASED = "turn_based"          # 回合制/卡牌/解谜：直接用 LLM + Markdown 记忆 + 语义动作
    STRATEGY_SLOW = "strategy_slow"    # RTS/经营/模拟：异步 DropOldest 通道 + 语义宏动作 + MCP
    REALTIME_ACTION = "realtime_action"  # ARPG/MOBA/动作：高频本地视觉/规则/RL 策略 + 低频战略顾问


_PRESET_TO_TIER: dict[str, GameLatencyTier] = {
    "turn_based": GameLatencyTier.TURN_BASED,
    "webgame_idle": GameLatencyTier.STRATEGY_SLOW,
    "sandbox_survival": GameLatencyTier.STRATEGY_SLOW,
    "moba_rts": GameLatencyTier.STRATEGY_SLOW,
    "tli_pc": GameLatencyTier.REALTIME_ACTION,
    "arpg_diablo": GameLatencyTier.REALTIME_ACTION,
    "wow": GameLatencyTier.REALTIME_ACTION,
    "action_3d": GameLatencyTier.REALTIME_ACTION,
    "fps_tps": GameLatencyTier.REALTIME_ACTION,
}


def recommend_latency_tier(game_or_preset: str) -> GameLatencyTier:
    """Recommend the right control architecture tier for a given game name or preset id."""
    low = str(game_or_preset or "").strip().casefold()
    if low in _PRESET_TO_TIER:
        return _PRESET_TO_TIER[low]
    if any(k in low for k in ("杀戮尖塔", "slay", "炉石", "hearthstone", "星穹铁道", "starrail", "文明", "civ", "棋", "回合", "turn")):
        return GameLatencyTier.TURN_BASED
    if any(k in low for k in ("红警", "openra", "星际", "帝国", "皇室战争", "royale", "策略", "rts", "模拟", "经营", "页游", "九梦")):
        return GameLatencyTier.STRATEGY_SLOW
    return GameLatencyTier.REALTIME_ACTION


class DropOldestChannel(Generic[T]):
    """OpenRA-RL style single-slot DropOldest channel bridging high-FPS capture and slow LLM/RL consumers.

    Producers (25-60Hz game frame loop) never block; if the consumer (e.g. a 1.5s LLM call)
    hasn't read the previous snapshot yet, the stale snapshot is overwritten immediately so
    decisions ALWAYS act on the freshest game state.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._has_value = False
        self._value: T | None = None
        self._seq: int = 0
        self._updated_at: float = 0.0
        self._dropped: int = 0

    def publish(self, item: T) -> int:
        """Publish the newest state snapshot without blocking; overwrites unread stale item."""
        with self._cond:
            if self._has_value:
                self._dropped += 1
            self._value = item
            self._has_value = True
            self._seq += 1
            self._updated_at = time.monotonic()
            self._cond.notify_all()
            return self._seq

    def get_latest(self, timeout_s: float | None = 0.0) -> T | None:
        """Pop the freshest available snapshot (wait up to `timeout_s` if currently empty)."""
        with self._cond:
            if not self._has_value and (timeout_s is None or timeout_s > 0):
                self._cond.wait(timeout=timeout_s)
            if not self._has_value:
                return None
            val = self._value
            self._has_value = False
            return val

    def peek(self) -> tuple[T | None, float]:
        """Non-destructively read the latest published value and its age in milliseconds."""
        with self._cond:
            if self._seq == 0:
                return None, 0.0
            age_ms = max(0.0, (time.monotonic() - self._updated_at) * 1000.0)
            return self._value, round(age_ms, 2)

    async def aget_latest(self, timeout_s: float = 2.0) -> T | None:
        """Async consumer entrypoint that never blocks the caller's asyncio event loop."""
        return await asyncio.to_thread(self.get_latest, timeout_s)

    @property
    def dropped_count(self) -> int:
        with self._cond:
            return self._dropped

    @property
    def sequence(self) -> int:
        with self._cond:
            return self._seq


# ---------------------------------------------------------------------------
# 2. OpenRA-RL Semantic Macro-Actions & MCP Tool Exposure
# ---------------------------------------------------------------------------


@dataclass
class SemanticAction:
    """High-level game macro-action exposed to LLM/RL policies and MCP clients."""

    name: str
    description: str
    handler: Callable[..., dict[str, Any]]
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    cooldown_s: float = 0.0
    category: str = "gameplay"

    def to_mcp_tool(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


class SemanticActionRegistry:
    """Registry of high-level game macro-actions with per-action cooldown & MCP export/dispatch."""

    def __init__(self) -> None:
        self._actions: dict[str, SemanticAction] = {}
        self._last_used: dict[str, float] = {}
        self._lock = threading.Lock()

    def register(self, action: SemanticAction) -> None:
        with self._lock:
            self._actions[action.name] = action

    def list_actions(self) -> list[SemanticAction]:
        with self._lock:
            return list(self._actions.values())

    def export_mcp_tools(self) -> list[dict[str, Any]]:
        """Export all registered macro-actions as standard MCP `tools/list` definitions."""
        return [a.to_mcp_tool() for a in self.list_actions()]

    def dispatch_mcp_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a semantic macro-action by MCP tool name with cooldown enforcement."""
        with self._lock:
            act = self._actions.get(name)
            if act is None:
                return {"ok": False, "error": f"未知游戏语义动作: {name}"}
            now = time.monotonic()
            rem = act.cooldown_s - (now - self._last_used.get(name, 0.0))
            if act.cooldown_s > 0 and rem > 0:
                return {"ok": False, "cooldown_remaining_s": round(rem, 2), "error": f"{name} 冷却中（剩余 {rem:.2f}s）"}
            self._last_used[name] = now
        try:
            res = act.handler(**dict(arguments or {}))
            if isinstance(res, dict):
                res.setdefault("ok", True)
                return res
            return {"ok": True, "result": res}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# 3. Open Game Agent: Human-Readable Markdown Cross-Session Game Memory
# ---------------------------------------------------------------------------


@dataclass
class GameExperienceEntry:
    """Single tactical experience persisted in Markdown and indexed for hybrid text+visual recall."""

    game: str
    scene: str
    situation: str
    action_taken: str
    outcome: str  # win | loss | progress | pitfall
    lesson: str
    reward: float = 0.0
    tags: list[str] = field(default_factory=list)
    visual_vec: list[float] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_markdown_block(self) -> str:
        tag_str = ", ".join(self.tags) if self.tags else "general"
        return (
            f"### [{self.timestamp}] ({self.outcome.upper()} | r={self.reward:+.2f}) 场景: {self.scene}\n"
            f"- **局面**: {self.situation}\n"
            f"- **动作**: {self.action_taken}\n"
            f"- **经验**: {self.lesson}\n"
            f"- **标签**: `{tag_str}`\n"
        )


def _slugify_game(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "_", str(name or "default_game").strip()).strip("_")
    return slug[:48] or "default_game"


def _tok(text: str) -> set[str]:
    return set(re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}", str(text or "").casefold()))


class GameExperienceStore:
    """Open-Game-Agent-inspired cross-session tactical memory stored as readable Markdown + JSONL index."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def markdown_path(self, game: str) -> Path:
        return self.root_dir / f"{_slugify_game(game)}.md"

    def _index_path(self, game: str) -> Path:
        return self.root_dir / f"{_slugify_game(game)}.jsonl"

    def record(self, entry: GameExperienceEntry) -> Path:
        """Append a tactical lesson to both the readable Markdown journal and searchable JSONL index."""
        md_path = self.markdown_path(entry.game)
        idx_path = self._index_path(entry.game)
        with self._lock:
            if not md_path.exists():
                md_path.write_text(f"# 游戏跨局经验库：{entry.game}\n\n", encoding="utf-8")
            with md_path.open("a", encoding="utf-8") as fh:
                fh.write(entry.to_markdown_block() + "\n")
            with idx_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        return md_path

    def load_entries(self, game: str) -> list[GameExperienceEntry]:
        idx_path = self._index_path(game)
        if not idx_path.exists():
            return []
        entries: list[GameExperienceEntry] = []
        for ln in idx_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                data = json.loads(ln)
                if isinstance(data, dict):
                    entries.append(GameExperienceEntry(**data))
            except Exception:  # noqa: BLE001
                continue
        return entries

    def recall(
        self,
        game: str,
        query: str,
        *,
        scene: str = "",
        visual_vec: Sequence[float] | np.ndarray | None = None,
        limit: int = 4,
    ) -> list[GameExperienceEntry]:
        """Hybrid BM25-IDF text + Visual-Embedding cosine similarity recall (Open Game Agent)."""
        entries = self.load_entries(game)
        if not entries:
            return []
        q_toks = _tok(f"{scene} {query}")
        scene_low = scene.strip().casefold()
        has_vis = visual_vec is not None and len(visual_vec) > 0

        # Compute lightweight document frequencies for BM25-like IDF weighting
        doc_toks_list = [
            _tok(f"{e.scene} {e.situation} {e.action_taken} {e.lesson} {' '.join(e.tags)}")
            for e in entries
        ]
        n_docs = len(entries)
        df: dict[str, int] = {}
        for dt in doc_toks_list:
            for tk in dt:
                df[tk] = df.get(tk, 0) + 1

        scored: list[tuple[float, GameExperienceEntry]] = []
        for e, e_toks in zip(entries, doc_toks_list):
            text_score = 0.0
            if q_toks and e_toks:
                shared = q_toks & e_toks
                if shared:
                    idf_sum = sum(math.log((n_docs + 1.5) / (df.get(tk, 1) + 0.5)) + 0.5 for tk in shared)
                    idf_max = sum(math.log((n_docs + 1.5) / (df.get(tk, 1) + 0.5)) + 0.5 for tk in q_toks)
                    text_score = idf_sum / max(1e-6, idf_max)

            vis_score = 0.0
            if has_vis and e.visual_vec and len(e.visual_vec) == len(visual_vec):
                vis_score = max(0.0, cosine_similarity(visual_vec, e.visual_vec))

            scene_bonus = 0.30 if (scene_low and scene_low in e.scene.casefold()) else 0.0
            outcome_bonus = 0.12 if e.outcome in ("win", "pitfall") else 0.0
            if has_vis and q_toks:
                score = 0.50 * text_score + 0.40 * vis_score + scene_bonus + outcome_bonus
            elif has_vis:
                score = 0.75 * vis_score + scene_bonus + outcome_bonus
            else:
                score = 0.65 * text_score + scene_bonus + outcome_bonus
            if score > 0.0 or (not q_toks and not has_vis):
                scored.append((score, e))
        scored.sort(key=lambda x: (x[0], x[1].timestamp), reverse=True)
        return [e for _, e in scored[: max(1, limit)]]

    def consolidate_markdown(self, game: str, *, max_recent: int = 30) -> dict[str, int]:
        """Deduplicate entries and rewrite `<game>.md` into Winning Strategies, Pitfalls, and Recent Log."""
        entries = self.load_entries(game)
        if not entries:
            return {"total": 0, "wins": 0, "pitfalls": 0}
        deduped: list[GameExperienceEntry] = []
        seen: set[tuple[str, str, str]] = set()
        for e in reversed(entries):
            sig = (e.scene.casefold(), e.action_taken.casefold()[:40], e.lesson.casefold()[:50])
            if sig not in seen:
                seen.add(sig)
                deduped.append(e)
        deduped.reverse()

        wins = [e for e in deduped if e.outcome == "win" or e.reward >= 0.5]
        pitfalls = [e for e in deduped if e.outcome in ("loss", "pitfall") or e.reward <= -0.3]
        recent = deduped[-max(1, int(max_recent)) :]

        lines = [f"# 游戏跨局经验库：{game}", ""]
        if wins:
            lines.append("## 🏆 已验证致胜策略")
            for w in sorted(wins, key=lambda x: x.reward, reverse=True)[:10]:
                lines.append(f"- **[{w.scene}]** {w.situation} → `{w.action_taken}` ⇒ {w.lesson} (r={w.reward:+.2f})")
            lines.append("")
        if pitfalls:
            lines.append("## ⚠️ 高频翻车教训")
            for p in sorted(pitfalls, key=lambda x: x.reward)[:10]:
                lines.append(f"- **[{p.scene}]** {p.situation} → 避免 `{p.action_taken}`：{p.lesson} (r={p.reward:+.2f})")
            lines.append("")
        lines.append("## 📝 近期对局日志")
        lines.append("")
        for e in recent:
            lines.append(e.to_markdown_block())

        md_path = self.markdown_path(game)
        with self._lock:
            tmp = md_path.with_name(md_path.name + ".tmp")
            tmp.write_text("\n".join(lines), encoding="utf-8")
            os.replace(tmp, md_path)
        return {"total": len(deduped), "wins": len(wins), "pitfalls": len(pitfalls)}

    def delete_entries(
        self,
        game: str,
        *,
        predicate: Callable[[GameExperienceEntry], bool],
    ) -> int:
        """Delete entries matching `predicate` from `<game>.jsonl` and rebuild `<game>.md` atomically."""
        idx_path = self._index_path(game)
        if not idx_path.exists():
            return 0
        with self._lock:
            entries = self.load_entries(game)
            kept = [e for e in entries if not predicate(e)]
            removed = len(entries) - len(kept)
            if removed <= 0:
                return 0
            tmp = idx_path.with_name(idx_path.name + ".tmp")
            text = "\n".join(json.dumps(asdict(e), ensure_ascii=False) for e in kept)
            tmp.write_text((text + "\n") if text else "", encoding="utf-8")
            os.replace(tmp, idx_path)
        self.consolidate_markdown(game)
        return removed

    def format_for_prompt(
        self,
        game: str,
        query: str,
        *,
        scene: str = "",
        visual_vec: Sequence[float] | np.ndarray | None = None,
        limit: int = 4,
    ) -> str:
        """Render recalled cross-session lessons into a compact prompt section for LLM/MCP agents."""
        hits = self.recall(game, query, scene=scene, visual_vec=visual_vec, limit=limit)
        if not hits:
            return ""
        lines = [f"【{game} 跨局战术记忆（召回 {len(hits)} 条）】"]
        for h in hits:
            lines.append(
                f"- [{h.outcome.upper()}|场景:{h.scene}] 局面={h.situation[:40]} -> 动作={h.action_taken[:30]} => {h.lesson[:70]}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Royale-RL: Experience Replay Buffer & Curriculum Manager
# ---------------------------------------------------------------------------


@dataclass
class Transition:
    """Single RL / Decision-Transformer step transition."""

    state: dict[str, Any]
    action: str
    reward: float
    next_state: dict[str, Any]
    done: bool
    return_to_go: float = 0.0
    stage: str = ""
    timestamp: float = field(default_factory=time.time)


class ExperienceReplayBuffer:
    """Bounded prioritized replay buffer with Decision-Transformer returns-to-go and JSONL offline export."""

    def __init__(self, capacity: int = 10_000, *, seed: int | None = None) -> None:
        self.capacity = max(1, int(capacity))
        self._buf: deque[Transition] = deque(maxlen=self.capacity)
        self._ep_buf: list[Transition] = []
        self._rng = random.Random(seed)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def push(
        self,
        state: dict[str, Any],
        action: str,
        reward: float,
        next_state: dict[str, Any],
        done: bool,
        *,
        stage: str = "",
        gamma: float = 0.99,
    ) -> Transition:
        tr = Transition(
            state=dict(state),
            action=str(action),
            reward=float(reward),
            next_state=dict(next_state),
            done=bool(done),
            stage=str(stage),
        )
        with self._lock:
            self._ep_buf.append(tr)
            if done:
                # Back-propagate discounted returns-to-go across the finished episode
                rtg = 0.0
                for item in reversed(self._ep_buf):
                    rtg = item.reward + gamma * rtg
                    item.return_to_go = round(rtg, 4)
                self._ep_buf.clear()
            self._buf.append(tr)
        return tr

    def sample(self, batch_size: int, *, prioritized: bool = True) -> list[Transition]:
        with self._lock:
            items = list(self._buf)
        if not items or batch_size <= 0:
            return []
        k = min(int(batch_size), len(items))
        if not prioritized:
            return self._rng.sample(items, k)
        # Priority proportional to |reward| + |return_to_go| + epsilon (without replacement via weighted draw)
        weights = [abs(t.reward) + 0.25 * abs(t.return_to_go) + 0.1 for t in items]
        chosen: list[Transition] = []
        pool = list(items)
        w_pool = list(weights)
        for _ in range(k):
            idx = self._rng.choices(range(len(pool)), weights=w_pool, k=1)[0]
            chosen.append(pool.pop(idx))
            w_pool.pop(idx)
        return chosen

    def save_jsonl(self, path: str | Path) -> int:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            items = list(self._buf)
        with out.open("w", encoding="utf-8") as fh:
            for tr in items:
                fh.write(json.dumps(asdict(tr), ensure_ascii=False) + "\n")
        return len(items)

    def load_jsonl(self, path: str | Path) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        loaded = 0
        with self._lock:
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    data = json.loads(ln)
                    if isinstance(data, dict):
                        self._buf.append(Transition(**data))
                        loaded += 1
                except Exception:  # noqa: BLE001
                    continue
        return loaded


@dataclass
class CurriculumStage:
    """One curriculum training stage (e.g. Stage 1 basics -> Stage 2 combos -> Stage 3 full match)."""

    name: str
    description: str
    allowed_actions: tuple[str, ...] = ()
    advance_win_rate: float = 0.70
    demote_win_rate: float = 0.25
    min_episodes: int = 5


class CurriculumManager:
    """Royale-RL style staged curriculum manager with automatic mastery promotion & regression fallback."""

    def __init__(self, stages: Sequence[CurriculumStage], *, window: int = 10) -> None:
        if not stages:
            raise ValueError("CurriculumManager requires at least one CurriculumStage")
        self.stages: list[CurriculumStage] = list(stages)
        self.stage_index: int = 0
        self.window = max(2, int(window))
        self._recent_wins: deque[float] = deque(maxlen=self.window)
        self._recent_rewards: deque[float] = deque(maxlen=self.window)
        self.history: list[str] = []

    @property
    def current_stage(self) -> CurriculumStage:
        return self.stages[self.stage_index]

    def record_episode(self, *, won: bool, total_reward: float = 0.0) -> dict[str, Any]:
        self._recent_wins.append(1.0 if won else 0.0)
        self._recent_rewards.append(float(total_reward))
        st = self.current_stage
        n = len(self._recent_wins)
        win_rate = sum(self._recent_wins) / max(1, n)
        avg_reward = sum(self._recent_rewards) / max(1, n)
        transition = "stay"

        if n >= st.min_episodes:
            if win_rate >= st.advance_win_rate and self.stage_index < len(self.stages) - 1:
                old_name = st.name
                self.stage_index += 1
                self._recent_wins.clear()
                self._recent_rewards.clear()
                transition = "advanced"
                self.history.append(f"晋级: {old_name} -> {self.current_stage.name} (win_rate={win_rate:.0%})")
            elif win_rate <= st.demote_win_rate and self.stage_index > 0:
                old_name = st.name
                self.stage_index -= 1
                self._recent_wins.clear()
                self._recent_rewards.clear()
                transition = "demoted"
                self.history.append(f"回退: {old_name} -> {self.current_stage.name} (win_rate={win_rate:.0%})")

        return {
            "stage": self.current_stage.name,
            "stage_index": self.stage_index,
            "win_rate": round(win_rate, 3),
            "avg_reward": round(avg_reward, 3),
            "transition": transition,
        }


# ---------------------------------------------------------------------------
# 5. SerpentAI + OpenRA-RL: Modular GamePlugin & AsyncGameEnv
# ---------------------------------------------------------------------------


class GamePlugin:
    """SerpentAI-inspired modular plugin binding a game window, visual parser, macro-actions, reflexes, and rule policy."""

    game_id: str = "generic_game"
    display_name: str = "Generic Game"
    window_keywords: tuple[str, ...] = ()
    latency_tier: GameLatencyTier = GameLatencyTier.STRATEGY_SLOW

    def __init__(self) -> None:
        self._encoder = VisualStateEncoder()

    def extract_state(self, frame: np.ndarray | None) -> dict[str, Any]:
        """Parse raw frame into compact structured state + 32-dim normalized visual embedding."""
        hud = analyze_game_hud(frame)
        enc = getattr(self, "_encoder", None)
        if enc is None:
            enc = VisualStateEncoder()
            self._encoder = enc
        vis_vec = enc.encode(frame, hud=hud)
        return {
            "game": self.game_id,
            "screen_state": hud.get("state", "unknown"),
            "brightness": hud.get("brightness", 0.0),
            "hp_ratio": hud.get("hp_ratio_est"),
            "mp_ratio": hud.get("mp_ratio_est"),
            "visual_vec": [round(float(x), 4) for x in vis_vec.tolist()],
            "summary": hud.get("summary", ""),
        }

    def register_actions(self, registry: SemanticActionRegistry) -> None:
        """Override in game plugins to register semantic macro-actions."""
        registry.register(
            SemanticAction(
                name="noop",
                description="保持当前状态并继续观察一帧",
                handler=lambda: {"ok": True, "action": "noop"},
            )
        )

    def reflex_policy(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        """Optional <5ms safety reflex checked on every high-FPS tick (e.g. emergency potion/dodge on low HP)."""
        return None

    def rule_policy(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Fast 0ms rule/heuristic fallback controller."""
        return "noop", {}

    def compute_reward(self, prev_state: dict[str, Any], next_state: dict[str, Any]) -> float:
        """Dense reward shaping between consecutive parsed states (override per game)."""
        p_hp = prev_state.get("hp_ratio")
        n_hp = next_state.get("hp_ratio")
        if isinstance(p_hp, (int, float)) and isinstance(n_hp, (int, float)):
            return round(float(n_hp) - float(p_hp), 4)
        return 0.0


@dataclass
class QueuedOrder:
    action_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    remaining_repeats: int = 1
    interval_s: float = 0.0
    next_due: float = 0.0


class AsyncGameEnv:
    """Gymnasium + OpenRA-RL style async game environment with dual-rate reflex/macro tick engine & pluggable backends."""

    def __init__(
        self,
        plugin: GamePlugin,
        *,
        frame_provider: Callable[[], np.ndarray | None],
        experience_store: GameExperienceStore | None = None,
        replay_buffer: ExperienceReplayBuffer | None = None,
        curriculum: CurriculumManager | None = None,
        controller_mode: str = "hybrid",  # rule | rl_policy | llm_memory | hybrid
        rl_policy: Callable[[dict[str, Any]], tuple[str, dict[str, Any]]] | None = None,
        llm_policy: Callable[[dict[str, Any], str, list[dict[str, Any]]], tuple[str, dict[str, Any]]] | None = None,
        instinct: Any | None = None,
    ) -> None:
        from .instinct import InstinctLayer

        self.plugin = plugin
        self.frame_provider = frame_provider
        self.channel: DropOldestChannel[dict[str, Any]] = DropOldestChannel()
        self.registry = SemanticActionRegistry()
        self.plugin.register_actions(self.registry)
        self.experience_store = experience_store
        self.replay_buffer = replay_buffer or ExperienceReplayBuffer(capacity=4096)
        self.curriculum = curriculum
        self.controller_mode = controller_mode
        self.rl_policy = rl_policy
        self.llm_policy = llm_policy
        self.instinct = instinct if instinct is not None else InstinctLayer.default_game()

        self._stop_evt = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._reflex_stop_evt = threading.Event()
        self._reflex_thread: threading.Thread | None = None
        self._order_lock = threading.Lock()
        self._order_queue: deque[QueuedOrder] = deque()
        self.reflex_triggers: int = 0
        self.orders_executed: int = 0
        self._last_state: dict[str, Any] = {}
        self.step_count: int = 0

    def queue_macro_order(
        self,
        action_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        repeat: int = 1,
        interval_s: float = 0.05,
    ) -> None:
        """Enqueue a durable multi-tick semantic order executed by the high-FPS tick loop (OpenRA-RL style)."""
        with self._order_lock:
            self._order_queue.append(
                QueuedOrder(
                    action_name=action_name,
                    arguments=dict(arguments or {}),
                    remaining_repeats=max(1, int(repeat)),
                    interval_s=max(0.0, float(interval_s)),
                    next_due=time.monotonic(),
                )
            )

    def start_reflex_loop(self, *, hz: float = 15.0) -> None:
        """Start high-FPS non-blocking reflex + queued-macro executor decoupled from slow LLM inference."""
        if self._reflex_thread is not None and self._reflex_thread.is_alive():
            return
        self._reflex_stop_evt.clear()
        interval = 1.0 / max(1.0, float(hz))

        def _tick() -> None:
            from .games.control import StableSignal
            from .instinct import InstinctSignal

            frame_stability = StableSignal()
            while not self._reflex_stop_evt.is_set():
                t0 = time.perf_counter()
                try:
                    snap, _age = self.channel.peek()
                    if snap is None:
                        snap = self.observe(fresh=False)
                    now_m = time.monotonic()
                    cur_vec = tuple(round(float(x), 2) for x in (snap.get("visual_vec") or ())[:6]) if isinstance(snap, dict) else None
                    stable_for = frame_stability.observe(cur_vec, now=now_m)
                    stale_s = stable_for if cur_vec else 0.0

                    # 1. Tier-0 Spinal InstinctLayer (<2ms: low-HP survival, danger dodge, wall-stuck reset, conditioned reflexes)
                    inst_fired = False
                    if self.instinct is not None and isinstance(snap, dict):
                        def _dispatch_if_registered(aname: str, aargs: dict[str, Any]) -> dict[str, Any]:
                            if self.registry.get(aname) is None:
                                return {"ok": False, "unregistered": aname}
                            return self.registry.dispatch_mcp_tool(aname, aargs)

                        sig = InstinctSignal(
                            domain="game",
                            active_window=self.plugin.display_name,
                            state=snap,
                            hp_ratio=snap.get("hp_ratio"),
                            speed=snap.get("speed"),
                            stale_frame_s=stale_s,
                            timestamp=now_m,
                        )
                        ir = self.instinct.react_game(sig, dispatcher=_dispatch_if_registered)
                        if ir is not None and ir.executed and "unregistered" not in ir.exec_detail:
                            self.reflex_triggers += 1
                            inst_fired = True

                    # 2. Plugin-specific high-FPS reflex fallback
                    if not inst_fired:
                        reflex = self.plugin.reflex_policy(snap) if snap else None
                        if reflex is not None:
                            r_name, r_args = reflex
                            res = self.registry.dispatch_mcp_tool(r_name, r_args)
                            if res.get("ok"):
                                self.reflex_triggers += 1
                                inst_fired = True

                    if not inst_fired:
                        # 3. Drain next due queued semantic macro order
                        due_order: QueuedOrder | None = None
                        now = time.monotonic()
                        with self._order_lock:
                            if self._order_queue and now >= self._order_queue[0].next_due:
                                due_order = self._order_queue[0]
                                due_order.remaining_repeats -= 1
                                if due_order.remaining_repeats <= 0:
                                    self._order_queue.popleft()
                                else:
                                    due_order.next_due = now + due_order.interval_s
                        if due_order is not None:
                            self.step(due_order.action_name, due_order.arguments)
                            self.orders_executed += 1
                except Exception:  # noqa: BLE001
                    pass
                rem = interval - (time.perf_counter() - t0)
                if rem > 0:
                    self._reflex_stop_evt.wait(rem)

        self._reflex_thread = threading.Thread(target=_tick, name=f"game_reflex_{self.plugin.game_id}", daemon=True)
        self._reflex_thread.start()

    def stop_reflex_loop(self) -> None:
        self._reflex_stop_evt.set()
        if self._reflex_thread is not None:
            self._reflex_thread.join(timeout=1.0)
            self._reflex_thread = None

    def close(self) -> None:
        self.stop_reflex_loop()
        self.stop_capture_loop()

    def start_capture_loop(self, *, fps: float = 15.0) -> None:
        """Start background high-FPS frame parser pushing into DropOldestChannel (never stalls on LLM!)."""
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return
        self._stop_evt.clear()
        interval = 1.0 / max(1.0, float(fps))

        def _pump() -> None:
            while not self._stop_evt.is_set():
                t0 = time.perf_counter()
                try:
                    frame = self.frame_provider()
                    state = self.plugin.extract_state(frame)
                    self.channel.publish(state)
                except Exception:  # noqa: BLE001
                    pass
                rem = interval - (time.perf_counter() - t0)
                if rem > 0:
                    self._stop_evt.wait(rem)

        self._capture_thread = threading.Thread(target=_pump, name=f"game_cap_{self.plugin.game_id}", daemon=True)
        self._capture_thread.start()

    def stop_capture_loop(self) -> None:
        self._stop_evt.set()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=1.0)
            self._capture_thread = None

    def set_controller_mode(self, mode: str) -> None:
        if mode not in {"rule", "rl_policy", "llm_memory", "hybrid"}:
            raise ValueError(f"Unsupported controller_mode: {mode}")
        self.controller_mode = mode

    def reset(self) -> dict[str, Any]:
        self.step_count = 0
        state = self.observe(fresh=True)
        self._last_state = state
        return state

    def observe(self, *, fresh: bool = False) -> dict[str, Any]:
        if not fresh:
            snap = self.channel.get_latest(timeout_s=0.0)
            if snap is not None:
                return snap
        frame = self.frame_provider()
        state = self.plugin.extract_state(frame)
        self.channel.publish(state)
        return state

    def decide(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Select the next semantic macro-action using the active controller backend."""
        allowed = set(self.curriculum.current_stage.allowed_actions) if (self.curriculum and self.curriculum.current_stage.allowed_actions) else None
        mode = self.controller_mode

        action_name, args = "noop", {}
        if mode == "rl_policy" and self.rl_policy is not None:
            action_name, args = self.rl_policy(state)
        elif mode == "llm_memory" and self.llm_policy is not None:
            mem_prompt = (
                self.experience_store.format_for_prompt(
                    self.plugin.game_id,
                    str(state.get("summary") or state),
                    scene=str(state.get("screen_state") or ""),
                    visual_vec=state.get("visual_vec"),
                )
                if self.experience_store is not None
                else ""
            )
            action_name, args = self.llm_policy(state, mem_prompt, self.registry.export_mcp_tools())
        elif mode == "hybrid":
            # High-speed tier uses rule/RL first; slow/turn-based tier prefers LLM+memory when available
            if self.plugin.latency_tier == GameLatencyTier.REALTIME_ACTION:
                if self.rl_policy is not None:
                    action_name, args = self.rl_policy(state)
                else:
                    action_name, args = self.plugin.rule_policy(state)
            elif self.llm_policy is not None:
                mem_prompt = (
                    self.experience_store.format_for_prompt(
                        self.plugin.game_id,
                        str(state.get("summary") or state),
                        scene=str(state.get("screen_state") or ""),
                        visual_vec=state.get("visual_vec"),
                    )
                    if self.experience_store is not None
                    else ""
                )
                action_name, args = self.llm_policy(state, mem_prompt, self.registry.export_mcp_tools())
            else:
                action_name, args = self.plugin.rule_policy(state)
        else:
            action_name, args = self.plugin.rule_policy(state)

        if allowed is not None and action_name not in allowed:
            return self.plugin.rule_policy(state)
        return action_name, dict(args or {})

    def step(
        self,
        action_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        done: bool = False,
    ) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Execute a semantic macro-action, compute reward, and record into ReplayBuffer."""
        self.step_count += 1
        prev_state = dict(self._last_state or self.observe())
        exec_res = self.registry.dispatch_mcp_tool(action_name, arguments)
        next_state = self.observe(fresh=True)
        reward = self.plugin.compute_reward(prev_state, next_state)
        if not exec_res.get("ok", False):
            reward -= 0.1
        stage_name = self.curriculum.current_stage.name if self.curriculum else ""
        self.replay_buffer.push(prev_state, action_name, reward, next_state, done, stage=stage_name)
        self._last_state = next_state
        return next_state, reward, done, {"exec": exec_res, "step": self.step_count, "dropped_frames": self.channel.dropped_count}

    def export_mcp_tools(self) -> list[dict[str, Any]]:
        return self.registry.export_mcp_tools()

    def finish_episode(
        self,
        *,
        won: bool,
        score: float,
        duration_s: float = 0.0,
        metrics: dict[str, Any] | None = None,
        events: Sequence[str] = (),
        strategy_params: dict[str, Any] | None = None,
        goal: str = "",
        evolver: Any | None = None,
        param_bounds: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, Any]:
        """Close an episode: update CurriculumManager and ALWAYS run StrategyEvolver post-episode summary."""
        out: dict[str, Any] = {"won": bool(won), "score": float(score), "steps": self.step_count}
        if self.curriculum is not None:
            out["curriculum"] = self.curriculum.record_episode(won=won, total_reward=score)
        if evolver is not None:
            from .strategy_evolver import RunTelemetry

            tel = RunTelemetry(
                task_id=f"{self.plugin.game_id}_{int(time.time())}",
                goal=goal or f"游玩并优化 {self.plugin.display_name}",
                status="completed" if won else "failed",
                domain="game",
                score=float(score),
                duration_s=float(duration_s),
                steps=self.step_count,
                metrics=dict(metrics or {}),
                events=list(events or ()),
                strategy_params=dict(strategy_params or {}),
            )
            rep, champ = evolver.summarize_and_record(
                self.plugin.game_id,
                tel,
                param_bounds=param_bounds,
            )
            out["summary_report"] = rep.to_dict()
            out["champion"] = champ.to_dict()
        return out
