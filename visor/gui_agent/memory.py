"""Bounded long-term memory and episodic trajectory recall (uiu-agent/learning.py & episodic_memory.py)."""
from __future__ import annotations

import difflib
import json
import os
import re
import time
from pathlib import Path
from typing import Any


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class BoundedMemory:
    """Hermes-style curated MEMORY.md with hard character budget & consolidation prompt."""

    def __init__(self, path: str | Path, *, budget: int = 3000, warn_at: float = 0.8) -> None:
        self.path = Path(path)
        self.budget = budget
        self.warn_at = warn_at

    def stats(self) -> tuple[int, int, int]:
        if not self.path.exists():
            return 0, 0, self.budget
        lines = self.path.read_text(encoding="utf-8").splitlines()
        entries = [ln for ln in lines if ln.startswith("- ")]
        used = sum(len(ln) + 1 for ln in entries)
        return len(entries), used, self.budget

    def usage_meter(self) -> str:
        n, used, budget = self.stats()
        if n == 0:
            return "（记忆 0%，空）"
        pct = min(999, int(used * 100 / max(1, budget)))
        return f"（记忆 {pct}% · {used}/{budget} 字符 · {n} 条；超 {int(self.warn_at * 100)}% 先合并再新增）"

    def consolidate(self, *, keep_ratio: float = 0.65) -> tuple[int, str]:
        """Deduplicate and trim oldest low-signal entries when MEMORY.md approaches budget."""
        if not self.path.exists():
            return 0, "记忆文件为空"
        lines = self.path.read_text(encoding="utf-8").splitlines()
        # Preserve only genuine markdown headers (discard accidental orphan multi-line fragments)
        header = [ln for ln in lines if ln.startswith("#")]
        entries = [ln for ln in lines if ln.startswith("- ")]
        before = len(entries)
        # 1. Deduplicate by normalized content (strip timestamp prefix "- [YYYY-MM-DD HH:MM] ")
        deduped: list[str] = []
        seen_body: set[str] = set()
        for ln in reversed(entries):
            body = re.sub(r"^- \[\d{4}-\d{2}-\d{2} \d{2}:\d{2}\]\s*", "", ln).strip()
            norm_b = re.sub(r"\s+", " ", body).casefold()[:60]
            if norm_b not in seen_body:
                seen_body.add(norm_b)
                deduped.append(ln)
        deduped.reverse()
        # 2. If still above keep_ratio * budget, prioritize [避坑] & recent entries
        target_chars = int(self.budget * keep_ratio)
        while len(deduped) > 4 and sum(len(x) + 1 for x in deduped) > target_chars:
            # Drop oldest non-pitfall entry first; if all are pitfall, drop oldest
            drop_idx = next((i for i, x in enumerate(deduped) if "[避坑]" not in x), 0)
            deduped.pop(drop_idx)
        removed = before - len(deduped)
        if removed > 0:
            body_out = ("\n".join(header).rstrip() or "# Agent Memory") + "\n\n" + "\n".join(deduped) + "\n"
            _atomic_write_text(self.path, body_out)
        return removed, f"记忆整理完成：合并清理 {removed} 条，保留 {len(deduped)} 条"

    def add(self, content: str, *, auto_consolidate: bool = False) -> tuple[bool, str]:
        text = re.sub(r"[\r\n]+", " ", str(content or "")).strip()
        if not text:
            return False, "记忆内容不能为空"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            _atomic_write_text(self.path, "# Agent Memory\n\n")
        n, used, budget = self.stats()
        entry = f"- [{time.strftime('%Y-%m-%d %H:%M')}] {text}\n"
        if used + len(entry) > budget or (used / max(1, budget)) >= self.warn_at:
            if auto_consolidate:
                self.consolidate()
                n, used, budget = self.stats()
            if used + len(entry) > budget or (used / max(1, budget)) >= self.warn_at:
                return False, f"记忆已达上限（{used}/{budget} 字符），请先用 replace 合并旧条目"
        cur = self.path.read_text(encoding="utf-8") if self.path.exists() else "# Agent Memory\n\n"
        _atomic_write_text(self.path, cur + entry)
        return True, f"已写入记忆（{n + 1} 条）"

    def recall(self, query: str = "") -> list[str]:
        if not self.path.exists():
            return []
        entries = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
        if not query.strip():
            return entries
        q = query.casefold()
        return [ln for ln in entries if q in ln.casefold()]

    def replace(self, old_substring: str, new_content: str) -> tuple[bool, str]:
        if not self.path.exists():
            return False, "记忆文件不存在"
        lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
        replaced = False
        out = []
        for ln in lines:
            if not replaced and ln.startswith("- ") and old_substring in ln:
                cleaned_new = re.sub(r"[\r\n]+", " ", str(new_content or "")).strip()
                if cleaned_new:
                    out.append(f"- [{time.strftime('%Y-%m-%d %H:%M')}] {cleaned_new}\n")
                replaced = True
            else:
                out.append(ln)
        if not replaced:
            return False, f"未找到包含「{old_substring}」的条目"
        _atomic_write_text(self.path, "".join(out))
        return True, "已更新记忆条目"


def _keywords(text: str) -> list[str]:
    tokens = re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z0-9_-]{2,}", text.lower())
    stop = {"打开", "然后", "帮我", "请问", "一下", "这个", "那个", "修改", "操作"}
    return [t for t in tokens if t not in stop]


class EpisodicMemory:
    """Indexes verified successful episodes and real-time success/failure lessons."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.lessons_path = self.path.with_name(f"{self.path.stem}_lessons.json")

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self, items: list[dict[str, Any]]) -> None:
        _atomic_write_text(self.path, json.dumps(items, ensure_ascii=False, indent=2))

    def _load_lessons(self) -> list[dict[str, Any]]:
        if not self.lessons_path.exists():
            return []
        try:
            data = json.loads(self.lessons_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_lessons(self, items: list[dict[str, Any]]) -> None:
        # Keep most recent / highest-signal 200 lessons
        if len(items) > 200:
            items = sorted(items, key=lambda x: (int(x.get("hits", 1)), str(x.get("last_seen", ""))), reverse=True)[:200]
        _atomic_write_text(self.lessons_path, json.dumps(items, ensure_ascii=False, indent=2))

    def delete_lessons_by_sig(self, action_sigs: set[str] | list[str]) -> int:
        """Purge all lessons whose `action_sig` matches any key in `action_sigs`."""
        sigs = {str(s) for s in action_sigs if s}
        if not sigs or not self.lessons_path.exists():
            return 0
        store = self._load_lessons()
        kept = [it for it in store if str(it.get("action_sig", "")) not in sigs]
        removed = len(store) - len(kept)
        if removed > 0:
            self._save_lessons(kept)
        return removed

    def record_lesson(
        self,
        *,
        outcome: str,
        app: str,
        action_sig: str,
        summary: str,
        goal: str = "",
        avoidance: str = "",
    ) -> dict[str, Any]:
        """Real-time persistence of both successful patterns and failure pitfalls."""
        kind = "success" if str(outcome).lower() == "success" else "failure"
        app_clean = str(app or "Desktop").strip()[:48]
        sig_clean = str(action_sig or "").strip()[:120]
        sum_clean = str(summary or "").strip()[:220]
        avoid_clean = str(avoidance or "").strip()[:160]
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        kws = _keywords(f"{goal} {app_clean} {sum_clean}")

        store = self._load_lessons()
        existing = next(
            (
                it for it in store
                if it.get("outcome") == kind
                and str(it.get("app", "")).casefold() == app_clean.casefold()
                and str(it.get("action_sig", "")) == sig_clean
            ),
            None,
        )
        if existing is not None:
            existing["hits"] = int(existing.get("hits", 1)) + 1
            existing["last_seen"] = now
            if sum_clean:
                existing["summary"] = sum_clean
            if avoid_clean:
                existing["avoidance"] = avoid_clean
            existing["keywords"] = sorted(set(existing.get("keywords", []) + kws))[:24]
            self._save_lessons(store)
            return existing

        rec = {
            "id": f"les_{kind[0]}_{int(time.time())}_{len(store) + 1}",
            "outcome": kind,
            "app": app_clean,
            "action_sig": sig_clean,
            "summary": sum_clean,
            "avoidance": avoid_clean,
            "goal_hint": str(goal or "").strip()[:60],
            "keywords": sorted(set(kws))[:24],
            "hits": 1,
            "last_seen": now,
        }
        store.append(rec)
        self._save_lessons(store)
        return rec

    def recall_lessons(
        self,
        goal: str,
        app: str = "",
        *,
        limit_success: int = 3,
        limit_failure: int = 3,
    ) -> dict[str, list[dict[str, Any]]]:
        """Recall relevant historical success experiences and failure pitfalls."""
        store = self._load_lessons()
        if not store:
            return {"success": [], "failure": []}
        q_tokens = set(_keywords(f"{goal} {app}"))
        app_low = str(app or "").casefold()
        goal_low = str(goal or "").casefold()

        scored_ok: list[tuple[float, dict[str, Any]]] = []
        scored_fail: list[tuple[float, dict[str, Any]]] = []
        for it in store:
            it_kws = set(it.get("keywords", []))
            it_app = str(it.get("app", "")).casefold()
            overlap = len(q_tokens & it_kws) / max(1, min(len(q_tokens), len(it_kws))) if (q_tokens and it_kws) else 0.0
            app_match = 0.35 if (it_app and (it_app in app_low or it_app in goal_low or (app_low and app_low in it_app))) else 0.0
            hits_bonus = min(0.20, 0.04 * int(it.get("hits", 1)))
            evolve_bonus = 0.14 if str(it.get("summary", "")).startswith("[进化") else 0.0
            score = 0.65 * overlap + app_match + hits_bonus + evolve_bonus
            if score >= 0.22:
                if it.get("outcome") == "success":
                    scored_ok.append((score, it))
                else:
                    scored_fail.append((score, it))

        scored_ok.sort(key=lambda x: (x[0], x[1].get("last_seen", "")), reverse=True)
        scored_fail.sort(key=lambda x: (x[0], x[1].get("last_seen", "")), reverse=True)
        return {
            "success": [x[1] for x in scored_ok[:limit_success]],
            "failure": [x[1] for x in scored_fail[:limit_failure]],
        }

    @staticmethod
    def format_lessons(
        recalled: dict[str, list[dict[str, Any]]] | None = None,
        *,
        live_success: list[str] | None = None,
        live_failure: list[str] | None = None,
    ) -> str:
        """Render combined historical + real-time success and failure lessons for LLM/router prompts."""
        ok_lines: list[str] = []
        fail_lines: list[str] = []
        seen: set[str] = set()

        for msg in (live_success or [])[-4:]:
            if msg and msg not in seen:
                seen.add(msg)
                ok_lines.append(f"[本任务有效] {msg}")
        for it in (recalled or {}).get("success", []):
            txt = f"[{it.get('app', '')}] {it.get('summary', '')} (验证 {it.get('hits', 1)} 次)"
            if txt not in seen:
                seen.add(txt)
                ok_lines.append(txt)

        for msg in (live_failure or [])[-5:]:
            if msg and msg not in seen:
                seen.add(msg)
                fail_lines.append(f"[本任务避坑] {msg}")
        for it in (recalled or {}).get("failure", []):
            av = f"；改法：{it['avoidance']}" if it.get("avoidance") else ""
            txt = f"[{it.get('app', '')}] {it.get('summary', '')}{av} (踩坑 {it.get('hits', 1)} 次)"
            if txt not in seen:
                seen.add(txt)
                fail_lines.append(txt)

        parts: list[str] = []
        if ok_lines:
            parts.append("✅ 成功经验（优先参考复用）：\n  - " + "\n  - ".join(ok_lines))
        if fail_lines:
            parts.append("⚠️ 失败教训（严禁重复踩坑）：\n  - " + "\n  - ".join(fail_lines))
        return "\n".join(parts)

    def record(self, *, goal: str, target_app: str, skill_name: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        store = self._load()
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        kws = _keywords(f"{goal} {target_app}")
        existing = next((ep for ep in store if ep.get("skill_name") == skill_name and ep.get("goal") == goal.strip()), None)
        if existing:
            existing["success_count"] = int(existing.get("success_count", 1)) + 1
            existing["last_run"] = now
            existing["keywords"] = sorted(set(existing.get("keywords", []) + kws))
            if params:
                existing["params"] = params
            self._save(store)
            return existing
        ep = {
            "id": f"ep_{int(time.time())}_{len(store) + 1}",
            "goal": goal.strip(),
            "target_app": target_app.strip(),
            "skill_name": skill_name.strip(),
            "params": params or {},
            "keywords": kws,
            "success_count": 1,
            "last_run": now,
        }
        store.append(ep)
        self._save(store)
        return ep

    def find_match(self, query: str, *, min_score: float = 0.45) -> dict[str, Any] | None:
        store = self._load()
        if not store:
            return None
        q = query.lower().strip()
        q_tokens = set(_keywords(q))
        best_score, best_ep = 0.0, None
        for ep in store:
            kws = set(ep.get("keywords", []))
            app = str(ep.get("target_app", "")).lower()
            token_score = len(q_tokens & kws) / max(1, len(kws)) if kws else 0.0
            seq_score = difflib.SequenceMatcher(None, q, str(ep.get("goal", "")).lower()).ratio()
            app_bonus = 0.25 if (app and app in q) else 0.0
            score = 0.5 * token_score + 0.35 * seq_score + app_bonus
            if score >= min_score and score > best_score:
                best_score, best_ep = score, ep
        return best_ep
