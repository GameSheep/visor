"""Unified Human-Teaching & Live-Update Knowledge Bridge (`HumanKnowledgeHub`).

Bridges the web `/settings` teaching UI (human experience notes, game playbooks,
and live supplemental instructions) directly into ALL three tiers of the neural
automation architecture — working seamlessly BOTH with and without a legacy game
`profile`:

  - **Tier-2 Cerebrum (Brain)**:
    * `BoundedMemory` (`MEMORY.md`, auto-consolidated, deduplicated)
    * `EpisodicMemory` (`episodic_lessons.json`, immediately recalled in planner prompts)
    * `GameExperienceStore` (`game_memory/<scope>.md` & `.jsonl`)
    * `StrategyEvolver` (`strategy_evolution/<scope>/champion.json` + `EVOLUTION.md`)
  - **Tier-1 Cerebellum (Fast Recall)**:
    * `recall_for_task(goal, active_window)` injects matching human notes + `game-guides.json`
      directly into `GuiAgentExecutor` context in <1ms.
  - **Tier-0 Spinal Cord (Optional Safe Conditioned Reflex)**:
    * When explicitly requested with a whitelisted non-destructive hotkey/action,
      promotes a human-taught rule directly into `InstinctLayer` (`conditioned_reflexes.json`).
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from . import paths
from .atomic import atomic_write_json, atomic_write_text, load_json_tolerant
from .game_guides import guide_for, read_guides, save_guide
from .game_runtime import GameExperienceEntry, GameExperienceStore
from .instinct import InstinctLayer, _SAFE_CONDITIONED_HOTKEYS
from .strategy_evolver import StrategyEvolver

if TYPE_CHECKING:
    from .gui_agent.memory import BoundedMemory, EpisodicMemory

_PROHIBIT_WORDS = ("不要", "禁止", "别点", "别按", "避免", "切勿", "严禁", "不要点击", "不要按")
_DEFAULT_KNOWLEDGE_REL = "logs/real_videos"


def default_knowledge_root(cfg: Any = None) -> Path:
    """Resolve the unified knowledge root shared by `/settings` API and desktop/game runners."""
    neural = getattr(cfg, "neural", None)
    raw = str(getattr(neural, "knowledge_dir", "") or "").strip() or _DEFAULT_KNOWLEDGE_REL
    return paths.resolve(raw)


def _norm_scope(scope: str) -> str:
    clean = re.sub(r"[\r\n]+", " ", str(scope or "")).strip()[:60]
    return clean or "通用"


def _extract_tokens(text: str) -> set[str]:
    toks = re.findall(r"[A-Za-z0-9_-]{2,}|[\u4e00-\u9fff]{2,4}", str(text or "").casefold())
    stop = {"打开", "然后", "帮我", "请问", "一下", "这个", "那个", "通用", "遇到", "需要", "操作"}
    return {t for t in toks if t not in stop}


def _extract_keywords_from_when(when: str, extra: Sequence[str] = ()) -> list[str]:
    out: list[str] = []
    for k in extra:
        s = str(k or "").strip().casefold()
        if s and s not in out:
            out.append(s)
    if out:
        return out[:6]
    # Split clauses / pull salient phrases from `when`
    parts = [p.strip() for p in re.split(r"[，,。；;、/|]+", str(when or "")) if len(p.strip()) >= 2]
    for p in parts:
        clean = p.casefold()[:32]
        if clean and clean not in out:
            out.append(clean)
    if not out and str(when or "").strip():
        out.append(str(when).strip().casefold()[:32])
    return out[:4]


@dataclass
class HumanNote:
    """One human-taught experience, live supplement, or conditioned reflex rule."""

    id: str
    scope: str = "通用"
    when: str = ""
    todo: str = ""
    kind: str = "experience"  # experience | supplement | instinct
    instinct_keys: str = ""
    instinct_reflex_name: str = ""
    enabled: bool = True
    source: str = "web_settings"
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    updated_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HumanKnowledgeHub:
    """Single source of truth for human experience teaching and live incremental updates."""

    def __init__(
        self,
        root_dir: str | Path | None = None,
        *,
        cfg: Any = None,
        episodic: "EpisodicMemory | None" = None,
        memory: "BoundedMemory | None" = None,
        experience_store: GameExperienceStore | None = None,
        instinct: InstinctLayer | None = None,
        strategy_evolver: StrategyEvolver | None = None,
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else default_knowledge_root(cfg)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.notes_path = self.root_dir / "human_notes.json"
        self.markdown_path = self.root_dir / "HUMAN_TEACHING.md"
        self.reflex_store_path = self.root_dir / "conditioned_reflexes.json"
        self._lock = threading.Lock()
        self._episodic = episodic
        self._memory = memory
        self._experience_store = experience_store
        self._instinct = instinct
        self._strategy_evolver = strategy_evolver

    # ------------------------------------------------------------------ Lazy Tier Stores

    @property
    def episodic(self) -> "EpisodicMemory":
        if self._episodic is None:
            from .gui_agent.memory import EpisodicMemory

            self._episodic = EpisodicMemory(self.root_dir / "episodic.json")
        return self._episodic

    @property
    def memory(self) -> "BoundedMemory":
        if self._memory is None:
            from .gui_agent.memory import BoundedMemory

            self._memory = BoundedMemory(self.root_dir / "MEMORY.md")
        return self._memory

    @property
    def experience_store(self) -> GameExperienceStore:
        if self._experience_store is None:
            self._experience_store = GameExperienceStore(self.root_dir / "game_memory")
        return self._experience_store

    @property
    def instinct(self) -> InstinctLayer:
        if self._instinct is None:
            self._instinct = InstinctLayer.default_desktop(store_path=self.reflex_store_path)
        return self._instinct

    @property
    def strategy_evolver(self) -> StrategyEvolver:
        if self._strategy_evolver is None:
            self._strategy_evolver = StrategyEvolver(
                self.root_dir / "strategy_evolution",
                experience_store=self.experience_store,
                memory=self.memory,
            )
        return self._strategy_evolver

    # ------------------------------------------------------------------ Note Storage

    def _load_notes(self) -> list[HumanNote]:
        raw = load_json_tolerant(self.notes_path, default=[])
        if not isinstance(raw, list):
            return []
        notes: list[HumanNote] = []
        for item in raw:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            try:
                notes.append(HumanNote(
                    id=str(item["id"]),
                    scope=_norm_scope(str(item.get("scope") or "通用")),
                    when=str(item.get("when") or "").strip(),
                    todo=str(item.get("todo") or "").strip(),
                    kind=str(item.get("kind") or "experience"),
                    instinct_keys=str(item.get("instinct_keys") or ""),
                    instinct_reflex_name=str(item.get("instinct_reflex_name") or ""),
                    enabled=bool(item.get("enabled", True)),
                    source=str(item.get("source") or "web_settings"),
                    created_at=str(item.get("created_at") or ""),
                    updated_at=str(item.get("updated_at") or ""),
                ))
            except Exception:  # noqa: BLE001
                continue
        return notes

    def _save_notes(self, notes: list[HumanNote]) -> None:
        atomic_write_json(self.notes_path, [n.to_dict() for n in notes])
        self._render_markdown(notes)

    def _render_markdown(self, notes: list[HumanNote]) -> None:
        grouped: dict[str, list[HumanNote]] = {}
        for n in notes:
            if n.enabled:
                grouped.setdefault(n.scope, []).append(n)
        lines = [
            "# 人工经验总结与即时补充知识库",
            "",
            f"- 更新时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"- 生效条目：{sum(len(v) for v in grouped.values())} 条",
            "",
        ]
        for scope, items in grouped.items():
            lines.append(f"## {scope}")
            for it in items:
                tag = {"supplement": "即时补充", "instinct": "本能反射"}.get(it.kind, "人工经验")
                extra = f" 〔本能键: `{it.instinct_keys}`〕" if it.instinct_keys else ""
                lines.append(f"- **[{tag}]** 当「{it.when}」时 → {it.todo}{extra} _({it.updated_at})_")
            lines.append("")
        atomic_write_text(self.markdown_path, "\n".join(lines))

    def list_notes(self, *, scope: str = "", include_disabled: bool = False) -> list[dict[str, Any]]:
        notes = self._load_notes()
        if not include_disabled:
            notes = [n for n in notes if n.enabled]
        if scope.strip():
            sc = scope.strip().casefold()
            notes = [n for n in notes if n.scope.casefold() == sc]
        return [n.to_dict() for n in reversed(notes)]

    # ------------------------------------------------------------------ 3-Tier Propagation

    def _propagate_to_memory(self, tag_prefix: str, content: str) -> bool:
        """Upsert a tagged entry in MEMORY.md without accumulating stale duplicates."""
        existing = self.memory.recall(tag_prefix)
        if existing:
            ok, _ = self.memory.replace(tag_prefix, content)
            if ok:
                return True
        ok, _ = self.memory.add(content, auto_consolidate=True)
        return ok

    def _propagate_to_champion(self, scope: str, rule_line: str, *, optimal_hint: str = "") -> None:
        champ = self.strategy_evolver.load_champion(scope, goal=f"{scope} 玩法与执行策略", domain="game")
        clean_rule = re.sub(r"\s+", " ", rule_line).strip()[:180]
        if clean_rule and clean_rule not in champ.inferred_rules:
            champ.inferred_rules.append(clean_rule)
            champ.inferred_rules = champ.inferred_rules[-20:]
        if optimal_hint and not champ.optimal_plan:
            champ.optimal_plan = optimal_hint[:240]
        champ.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self.strategy_evolver._save_champion(scope, champ)
        self._refresh_champion_markdown(scope, champ)

    def _refresh_champion_markdown(self, scope: str, champ: Any) -> None:
        md_path = self.strategy_evolver.task_dir(scope) / "EVOLUTION.md"
        marker = "\n## 人类经验与即时补充规则\n"
        if md_path.exists():
            # Keep existing evolution history while refreshing rules cleanly via appendix block
            text = md_path.read_text(encoding="utf-8")
            head = text.split(marker, 1)[0].rstrip()
        else:
            head = f"# 任务进化档案：{scope}\n\n- **目标**：{champ.goal}\n- **当前最优方案**：{champ.optimal_plan or '待多轮演化验证'}"
        rule_lines = [f"- {r}" for r in (champ.inferred_rules or [])[-12:]]
        block = marker + ("\n".join(rule_lines) if rule_lines else "- 暂无") + "\n"
        atomic_write_text(md_path, head + "\n" + block)

    # ------------------------------------------------------------------ Public Write Operations

    def add_or_update_note(
        self,
        when: str,
        todo: str,
        *,
        scope: str = "通用",
        note_id: str = "",
        kind: str = "experience",
        promote_instinct: bool = False,
        instinct_keys: str = "",
        trigger_keywords: Sequence[str] = (),
        source: str = "web_settings",
    ) -> dict[str, Any]:
        """Record/update a human-taught rule and immediately propagate it to all 3 tiers."""
        w = re.sub(r"[\r\n]+", " ", str(when or "")).strip()[:200]
        t = re.sub(r"[\r\n]+", " ", str(todo or "")).strip()[:400]
        if len(w) < 2 or len(t) < 2:
            raise ValueError("「触发场景」和「应对动作」都至少写 2 个字")
        sc = _norm_scope(scope)
        clean_kind = kind if kind in ("experience", "supplement", "instinct") else "experience"
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        keys_norm = str(instinct_keys or "").strip().casefold().replace(" ", "")
        want_instinct = bool(promote_instinct or clean_kind == "instinct" or keys_norm)

        with self._lock:
            notes = self._load_notes()
            target_note: HumanNote | None = None
            if note_id:
                target_note = next((n for n in notes if n.id == note_id), None)
            if target_note is None:
                # Deduplicate exact same (scope, when) so live edits update cleanly
                target_note = next(
                    (n for n in notes if n.scope.casefold() == sc.casefold() and n.when.casefold() == w.casefold()),
                    None,
                )
            if target_note is None:
                target_note = HumanNote(
                    id=f"hn_{uuid.uuid4().hex[:8]}",
                    scope=sc,
                    when=w,
                    todo=t,
                    kind=clean_kind,
                    source=source,
                    created_at=now,
                    updated_at=now,
                )
                notes.append(target_note)
            else:
                target_note.scope = sc
                target_note.when = w
                target_note.todo = t
                target_note.kind = clean_kind
                target_note.enabled = True
                target_note.updated_at = now
                if source:
                    target_note.source = source

            propagated: list[str] = []

            # 1) Brain: BoundedMemory (MEMORY.md)
            mem_tag = f"[人工经验:{target_note.id}]"
            mem_entry = f"{mem_tag}[{sc}] 当「{w[:48]}」→ {t[:96]}"
            if self._propagate_to_memory(mem_tag, mem_entry):
                propagated.append("MEMORY.md")

            # 2) Brain: EpisodicMemory (real-time prompt recall)
            self.episodic.record_lesson(
                outcome="success",
                app=sc,
                action_sig=f"human_note:{target_note.id}",
                summary=f"[人工教授][{sc}] 当「{w}」时 → {t}",
                goal=f"{sc} {w} {t}",
                avoidance="",
            )
            if any(pw in t for pw in _PROHIBIT_WORDS):
                self.episodic.record_lesson(
                    outcome="failure",
                    app=sc,
                    action_sig=f"human_taboo:{target_note.id}",
                    summary=f"[人工禁忌][{sc}] {w}：{t}",
                    goal=f"{sc} {w}",
                    avoidance=t[:140],
                )
            propagated.append("episodic_lessons.json")

            # 3) Game Tactical Memory (Open-Game-Agent Markdown store)
            self.experience_store.record(GameExperienceEntry(
                game=sc,
                scene="human_teaching",
                situation=w,
                action_taken=t[:90],
                outcome="pitfall" if any(pw in t for pw in _PROHIBIT_WORDS) else "win",
                reward=-0.6 if any(pw in t for pw in _PROHIBIT_WORDS) else 1.0,
                lesson=f"[人工经验] 当「{w}」时 → {t}",
                tags=["human_teaching", clean_kind, source, f"note:{target_note.id}"],
            ))
            self.experience_store.consolidate_markdown(sc)
            propagated.append(f"game_memory/{sc}.md")

            # 4) StrategyEvolver Champion rules
            self._propagate_to_champion(sc, f"[人工经验] {w} → {t}")
            propagated.append(f"strategy_evolution/{sc}")

            # 5) Optional Tier-0 Spinal Cord Conditioned Reflex (strict safety whitelist!)
            instinct_ok = False
            instinct_msg = ""
            if want_instinct:
                if not keys_norm:
                    instinct_msg = "未指定安全本能按键，已仅写入大脑经验库"
                else:
                    r_name = f"human_{target_note.id}"
                    kws = _extract_keywords_from_when(w, trigger_keywords)
                    win_kws = () if sc == "通用" else (sc.casefold(),)
                    action_kind = "jiggle_mouse" if keys_norm == "jiggle_mouse" else "hotkey"
                    payload = {"dx": 3} if action_kind == "jiggle_mouse" else {"keys": keys_norm}
                    instinct_ok, instinct_msg = self.instinct.promote_conditioned_reflex(
                        r_name,
                        trigger_keywords=kws,
                        action_kind=action_kind,
                        payload=payload,
                        domain="desktop",
                        reason=f"人工固化本能[{sc}]：{w} → {t}",
                        window_keywords=win_kws,
                        cooldown_s=6.0,
                        preempt_step=False,
                    )
                    if instinct_ok:
                        target_note.instinct_keys = keys_norm
                        target_note.instinct_reflex_name = r_name
                        propagated.append(f"conditioned_reflexes.json:{r_name}")

            self._save_notes(notes)

        return {
            "ok": True,
            "note": target_note.to_dict(),
            "file": self.markdown_path.name,
            "markdown_path": str(self.markdown_path),
            "propagated": propagated,
            "instinct_promoted": instinct_ok,
            "instinct_message": instinct_msg,
        }

    def delete_note(self, note_id: str) -> dict[str, Any]:
        clean_id = str(note_id or "").strip()
        if not clean_id:
            return {"ok": False, "error": "note_id 不能为空"}
        with self._lock:
            notes = self._load_notes()
            found = next((n for n in notes if n.id == clean_id), None)
            if found is None:
                return {"ok": False, "error": f"未找到经验条目 {clean_id}"}
            notes = [n for n in notes if n.id != clean_id]
            self._save_notes(notes)
            # 1) Clean MEMORY.md entry if present
            self.memory.replace(f"[人工经验:{clean_id}]", "")
            # 2) Clean EpisodicMemory lessons (both normal note & taboo pitfall)
            episodic_removed = self.episodic.delete_lessons_by_sig(
                {f"human_note:{clean_id}", f"human_taboo:{clean_id}"}
            )
            # 3) Clean GameExperienceStore entries & re-consolidate Markdown
            note_tag = f"note:{clean_id}"
            expected_lesson = f"[人工经验] 当「{found.when}」时 → {found.todo}"
            exp_removed = self.experience_store.delete_entries(
                found.scope,
                predicate=lambda e: (
                    note_tag in (e.tags or [])
                    or (e.scene == "human_teaching" and e.situation == found.when and e.lesson == expected_lesson)
                ),
            )
            # 4) Clean StrategyEvolver champion inferred_rules & refresh EVOLUTION.md
            champ_rule_removed = False
            expected_rule = re.sub(r"\s+", " ", f"[人工经验] {found.when} → {found.todo}").strip()[:180]
            champ_path = self.strategy_evolver.task_dir(found.scope) / "champion.json"
            if champ_path.exists():
                champ = self.strategy_evolver.load_champion(found.scope, domain="game")
                before_rules = list(champ.inferred_rules or [])
                kept_rules = [r for r in before_rules if r != expected_rule]
                if len(kept_rules) != len(before_rules):
                    champ.inferred_rules = kept_rules
                    champ.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
                    self.strategy_evolver._save_champion(found.scope, champ)
                    self._refresh_champion_markdown(found.scope, champ)
                    champ_rule_removed = True
            # 5) Clean optional Tier-0 conditioned reflex
            reflex_removed = False
            if found.instinct_reflex_name:
                reflex_removed, _ = self.instinct.remove_conditioned_reflex(found.instinct_reflex_name)
        return {
            "ok": True,
            "deleted_id": clean_id,
            "reflex_removed": reflex_removed,
            "episodic_removed": episodic_removed,
            "experience_removed": exp_removed,
            "champion_rule_removed": champ_rule_removed,
        }

    def delete_reflex(self, reflex_name: str) -> dict[str, Any]:
        clean = str(reflex_name or "").strip()
        ok, msg = self.instinct.remove_conditioned_reflex(clean)
        if ok:
            with self._lock:
                notes = self._load_notes()
                changed = False
                for n in notes:
                    if n.instinct_reflex_name == clean:
                        n.instinct_reflex_name = ""
                        n.instinct_keys = ""
                        changed = True
                if changed:
                    self._save_notes(notes)
        return {"ok": ok, "message": msg, "name": clean}

    def sync_game_guide(self, game: str, text: str) -> dict[str, Any]:
        """Propagate a saved `/api/game-guides` entry into all 3-tier knowledge stores."""
        sc = _norm_scope(game)
        body = str(text or "").strip()
        mem_tag = f"[玩法说明:{sc}]"
        propagated: list[str] = []

        if not body:
            self.memory.replace(mem_tag, "")
            return {"ok": True, "scope": sc, "cleared": True, "propagated": ["MEMORY.md(cleared)"]}

        compact = re.sub(r"\s+", " ", body)[:160]
        if self._propagate_to_memory(mem_tag, f"{mem_tag} {compact}"):
            propagated.append("MEMORY.md")

        self.episodic.record_lesson(
            outcome="success",
            app=sc,
            action_sig=f"game_guide:{sc}",
            summary=f"[玩法说明][{sc}] {compact}",
            goal=f"{sc} 玩法 攻略 操作偏好 {compact[:80]}",
        )
        propagated.append("episodic_lessons.json")

        # Parse bullet / sentence lines into GameExperienceStore & ChampionStrategy
        clauses = [
            re.sub(r"^[-*•\d.、)\s]+", "", ln).strip()
            for ln in re.split(r"[\r\n]+", body)
            if len(ln.strip()) >= 2
        ]
        if not clauses:
            clauses = [compact]
        for clause in clauses[:6]:
            is_taboo = any(pw in clause for pw in _PROHIBIT_WORDS)
            self.experience_store.record(GameExperienceEntry(
                game=sc,
                scene="game_guide",
                situation=f"{sc} 玩法规范",
                action_taken=clause[:90],
                outcome="pitfall" if is_taboo else "win",
                reward=-0.5 if is_taboo else 0.9,
                lesson=f"[人工玩法说明] {clause[:160]}",
                tags=["game_guide", "human_teaching"],
            ))
            self._propagate_to_champion(sc, f"[玩法说明] {clause[:140]}", optimal_hint=compact)
        self.experience_store.consolidate_markdown(sc)
        propagated.append(f"game_memory/{sc}.md")
        propagated.append(f"strategy_evolution/{sc}")

        return {"ok": True, "scope": sc, "clauses": len(clauses), "propagated": propagated}

    def append_supplement(
        self,
        target: str,
        supplement_text: str,
        *,
        category: str = "strategy",
        update_guide: bool = True,
        promote_instinct: bool = False,
        instinct_keys: str = "",
    ) -> dict[str, Any]:
        """Live supplemental update: append new human guidance WITHOUT erasing prior knowledge."""
        sc = _norm_scope(target)
        clean_text = re.sub(r"[\r\n]+", " ", str(supplement_text or "")).strip()[:600]
        if len(clean_text) < 2:
            raise ValueError("补充内容至少需要 2 个字")

        guide_updated = False
        if update_guide:
            guides = read_guides()
            prev = str(guides.get(sc) or "").strip()
            stamp = time.strftime("%m-%d %H:%M")
            add_line = f"[补充 {stamp}] {clean_text}"
            combined = f"{prev}\n{add_line}".strip() if prev else add_line
            if len(combined) > 3000:
                combined = combined[-3000:]
            save_guide(sc, combined)
            guide_updated = True

        cat_label = {
            "strategy": "策略优化",
            "pitfall": "避坑修正",
            "rule": "规律补充",
            "instinct": "快捷本能",
        }.get(str(category or "strategy"), str(category or "策略优化"))

        res = self.add_or_update_note(
            when=f"{sc} · {cat_label}（{time.strftime('%m-%d %H:%M')}）",
            todo=clean_text,
            scope=sc,
            kind="instinct" if promote_instinct else "supplement",
            promote_instinct=promote_instinct,
            instinct_keys=instinct_keys,
            source="supplement",
        )
        res["guide_updated"] = guide_updated
        res["category"] = category
        return res

    # ------------------------------------------------------------------ Fast <1ms Recall for Executor

    def recall_for_task(
        self,
        goal: str,
        active_window: str = "",
        *,
        limit: int = 6,
    ) -> tuple[str, list[str]]:
        """Fast (<1ms) retrieval of matching human-taught rules & game guides for planner prompts."""
        hay = f"{goal} {active_window}".casefold()
        q_toks = _extract_tokens(hay)
        hits: list[str] = []
        seen: set[str] = set()

        # 1) Match game-guides.json
        try:
            guides = read_guides()
            matched_guide = guide_for(f"{goal} {active_window}", guides)
            if matched_guide:
                compact_g = re.sub(r"\s+", " ", matched_guide).strip()[:280]
                line = f"[玩法说明] {compact_g}"
                hits.append(line)
                seen.add(line)
        except Exception:  # noqa: BLE001
            pass

        # 2) Match structured HumanNotes (scope match + token match + general rules)
        notes = [n for n in self._load_notes() if n.enabled]
        scored: list[tuple[float, HumanNote]] = []
        for n in notes:
            sc_low = n.scope.casefold()
            score = 0.0
            if sc_low != "通用" and sc_low in hay:
                score += 3.0
            elif sc_low == "通用":
                score += 0.6
            n_toks = _extract_tokens(f"{n.scope} {n.when} {n.todo}")
            overlap = len(q_toks & n_toks)
            score += overlap * 1.2
            if score >= 0.6:
                scored.append((score, n))

        scored.sort(key=lambda x: (x[0], x[1].updated_at), reverse=True)
        for _, n in scored:
            if len(hits) >= max(1, int(limit)):
                break
            tag = "即时补充" if n.kind == "supplement" else "人工经验"
            line = f"[{tag}][{n.scope}] 当「{n.when[:48]}」→ {n.todo[:120]}"
            if line not in seen:
                seen.add(line)
                hits.append(line)

        if not hits:
            return "", []
        block = "【人工教授经验与玩法说明】\n  - " + "\n  - ".join(hits)
        return block, hits

    # ------------------------------------------------------------------ Unified Overview for /settings UI

    def overview(self, *, summary_limit: int = 10) -> dict[str, Any]:
        """Aggregate all 3-tier knowledge & evolution artifacts for `/api/teaching/overview`."""
        notes = self.list_notes()
        guides = read_guides()
        conditioned = self.instinct.list_conditioned_specs()
        instinct_stats = self.instinct.stats()

        champions_by_name: dict[str, dict[str, Any]] = {}
        champion_paths = sorted(self.root_dir.glob("strategy_evolution/*/champion.json"))
        champion_paths.extend(sorted(self.root_dir.glob("games/*/*/*/champion.json")))
        for cp in champion_paths:
            try:
                data = json.loads(cp.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if isinstance(data, dict):
                name = str(data.get("name") or cp.parent.name)
                champions_by_name[name] = {
                    "slug": cp.parent.name,
                    "name": name,
                    "domain": data.get("domain") or "game",
                    "best_score": data.get("best_score", 0.0),
                    "rounds_completed": int(data.get("runs_total", data.get("rounds_completed", 0)) or 0),
                    "runs_total": int(data.get("runs_total", data.get("rounds_completed", 0)) or 0),
                    "optimal_plan": str(data.get("optimal_plan") or "")[:240],
                    "inferred_rules": list(data.get("inferred_rules") or [])[-8:],
                    "updated_at": data.get("updated_at") or "",
                }
        champions = list(champions_by_name.values())
        champions.sort(key=lambda x: str(x.get("updated_at") or ""), reverse=True)

        # Recent post-task summaries from evolution_history.jsonl
        recent_summaries: list[dict[str, Any]] = []
        hist_path = self.root_dir / "evolution_history.jsonl"
        if hist_path.exists():
            rows: list[dict[str, Any]] = []
            for ln in hist_path.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except ValueError:
                    continue
            for r in reversed(rows[-max(1, int(summary_limit)) :]):
                recent_summaries.append({
                    "ts": r.get("ts") or r.get("timestamp") or "",
                    "task_id": r.get("task_id") or "",
                    "goal": str(r.get("goal") or "")[:80],
                    "status": r.get("status") or "",
                    "efficiency": r.get("efficiency", 0.0),
                    "task_summary": str(r.get("task_summary") or r.get("reflection_summary") or "")[:200],
                    "optimal_strategy": str(r.get("optimal_strategy") or "")[:200],
                    "inferred_rules": list(r.get("inferred_rules") or [])[:4],
                })

        mem_n, mem_used, mem_budget = self.memory.stats()
        return {
            "ok": True,
            "knowledge_root": str(self.root_dir),
            "safe_instinct_hotkeys": sorted(_SAFE_CONDITIONED_HOTKEYS),
            "notes": notes,
            "guides": guides,
            "conditioned_reflexes": conditioned,
            "instinct_stats": instinct_stats,
            "champions": champions,
            "recent_summaries": recent_summaries,
            "memory_stats": {
                "entries": mem_n,
                "used_chars": mem_used,
                "budget_chars": mem_budget,
                "usage_meter": self.memory.usage_meter(),
            },
        }
