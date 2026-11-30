"""YAML-backed reusable skill library (Section 6) with categorized built-in skills and SOP guidance."""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from .actions import AgentAction
from .builtin_skills import build_builtin_skill_dicts

CATEGORY_LABELS: dict[str, str] = {
    "web": "网页检索与采集",
    "email": "邮件收发与回复",
    "messaging": "即时通讯与回信息",
    "guide": "游戏攻略与教程",
    "game": "游戏操作与辅助",
    "time": "时间与日期",
    "system": "系统诊断与设置",
    "office": "文件、办公与开发",
    "recovery": "异常处理与安全",
    "productivity": "效率与提醒",
    "general": "通用技能",
}


class SkillCard(BaseModel):
    name: str
    description: str
    category: str = "general"
    triggers: list[str] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    param_hints: dict[str, str] = Field(default_factory=dict)
    steps: list[dict[str, Any]] = Field(default_factory=list)
    guidance: list[str] = Field(default_factory=list)
    error_handling: list[Any] = Field(default_factory=list)
    success_criteria: str = ""
    created: str = Field(default_factory=lambda: dt.date.today().isoformat())
    source: str = ""
    uses: int = 0
    status: Literal["active", "draft"] = "active"
    failures: list[str] = Field(default_factory=list)

    def required_params(self) -> list[str]:
        """Return ordered unique template parameter names referenced in steps (skipping literal code/result bodies)."""
        found: list[str] = []
        seen: set[str] = set()
        for raw in self.steps:
            for k, v in raw.items():
                if k in ("code", "result"):
                    continue
                if isinstance(v, str):
                    for m in re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", v):
                        if m not in seen:
                            seen.add(m)
                            found.append(m)
        return found

    def render_steps(self, params: dict[str, str] | None = None) -> list[AgentAction]:
        """Instantiate template parameters like {url} into validated AgentActions.

        Never interpolates `{var}` inside literal source `code` or `result` fields so Python
        f-strings (e.g. `f'passed={passed}'`) stored in auto-distilled code skills run cleanly.
        """
        params = params or {}
        rendered: list[AgentAction] = []
        for raw in self.steps:
            item = dict(raw)
            if "app" in item and "app_name" not in item:
                item["app_name"] = item.pop("app")
            item.setdefault("confidence", 0.9)
            for k, v in list(item.items()):
                if k in ("code", "result"):
                    continue
                if isinstance(v, str):
                    for pk, pv in params.items():
                        v = v.replace("{" + pk + "}", pv)
                    if re.search(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}", v):
                        raise ValueError(f"技能 {self.name} 缺少模板参数: {v}")
                    item[k] = v
            rendered.append(AgentAction(**item))
        return rendered


_GENERIC_TRIGGER_STOPS: frozenset[str] = frozenset({
    "打开", "打开本地", "切到", "切换", "如果", "然后", "并且", "继续", "帮我", "查看", "看看",
    "查一下", "运行", "一次", "一下", "一个", "当前", "本地", "窗口", "页面", "网页", "文件",
    "内容", "结果", "里面", "并把", "提取", "出来", "返回", "全部", "进行", "通过", "使用",
    "找到", "点击", "输入", "搜索", "查找", "开始", "完成", "直接", "自动", "继续搜索",
})

_TRIGGER_SPLIT_RE = re.compile(
    r"[\s,，。！？；：、（）()【】\[\]「」\"'<>|/\\]+"
    r"|(?:打开本地|打开|切换到|切到|切换|如果|然后|并且|以及|或者|继续|帮我|查一下|查看|看看|并把|把|就|并|的|了|在|里|到|为|运行|一次|一下|一个|窗口|页面|网页|本地|结果|内容)"
)


def extract_skill_triggers(goal: str, limit: int = 8) -> list[str]:
    """Extract domain-specific trigger anchors from a goal, filtering generic verbs/fillers."""
    out: list[str] = []
    seen: set[str] = set()
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.+-]{1,}", str(goal or "")):
        tl = tok.casefold()
        if tl not in seen and len(tok) >= 2:
            seen.add(tl)
            out.append(tok)
    for seg in _TRIGGER_SPLIT_RE.split(str(goal or "")):
        seg_cjk = re.sub(r"[A-Za-z0-9_.+\-\s]+", "", seg).strip()
        if len(seg_cjk) >= 2:
            chunk = seg_cjk[:8]
            cl = chunk.casefold()
            if cl not in _GENERIC_TRIGGER_STOPS and cl not in seen:
                seen.add(cl)
                out.append(chunk)
    return out[:limit]


def _semantic_tokens(text: str) -> set[str]:
    """2+ char ASCII identifiers and non-generic CJK bigrams (no single-character CJK noise)."""
    low = str(text or "").casefold()
    toks = set(re.findall(r"[a-z0-9][a-z0-9_.+-]{1,}", low))
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", low):
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _GENERIC_TRIGGER_STOPS:
                toks.add(bg)
    return toks


def _tokens(text: str) -> set[str]:
    low = text.casefold()
    words = set(re.findall(r"[a-z0-9_]+", low))
    cjk = re.findall(r"[\u4e00-\u9fff]", low)
    words.update(cjk)
    for i in range(len(cjk) - 1):
        words.add(cjk[i] + cjk[i + 1])
    return words


def _score_match(task: str, skill: SkillCard) -> float:
    task_low = task.casefold()
    trigger_score = 0.0
    for t in skill.triggers:
        if not t:
            continue
        tl = t.casefold()
        if tl in _GENERIC_TRIGGER_STOPS:
            continue
        if tl in task_low:
            # Multi-char domain trigger carries stronger signal than a 1-char generic verb
            trigger_score += 0.35 if len(tl) >= 2 else 0.22
    t_tokens = _tokens(task)
    s_tokens = _tokens(" ".join([skill.description, *skill.triggers]))
    overlap = len(t_tokens & s_tokens) / max(1, len(s_tokens))
    score = min(1.0, trigger_score + 0.65 * overlap)
    return round(score, 4)


BUILTIN_SKILLS: tuple[SkillCard, ...] = tuple(SkillCard(**spec) for spec in build_builtin_skill_dicts())
DEFAULT_BROWSER_SKILL: SkillCard = next(c for c in BUILTIN_SKILLS if c.name == "browser_find_info")


class SkillLibrary:
    """Manages YAML skill cards on disk with matching, SOP guidance, drafting, and promotion."""

    def __init__(self, directory: str | Path, *, seed_defaults: bool = True) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._dir_sig: tuple[tuple[str, int, int], ...] | None = None
        self._all_cards_cache: list[SkillCard] = []
        self._index_cache: dict[bool, str] = {}
        if seed_defaults and not any(self.directory.glob("*.yaml")):
            for card in BUILTIN_SKILLS:
                self.save(card)

    def _invalidate_cache(self) -> None:
        self._dir_sig = None
        self._all_cards_cache = []
        self._index_cache.clear()

    def _compute_dir_sig(self) -> tuple[tuple[str, int, int], ...]:
        sig: list[tuple[str, int, int]] = []
        for p in sorted(self.directory.glob("*.yaml")):
            try:
                st = p.stat()
                sig.append((p.name, st.st_mtime_ns, st.st_size))
            except OSError:
                continue
        return tuple(sig)

    def ensure_builtin_skills(self, *, refresh_builtin: bool = False) -> list[str]:
        """Seed missing built-in skills; optionally refresh untouched built-in cards on upgrade."""
        updated: list[str] = []
        for card in BUILTIN_SKILLS:
            path = self._path(card.name)
            if not path.exists():
                self.save(card)
                updated.append(card.name)
            elif refresh_builtin:
                existing = self.get(card.name)
                if existing is not None and existing.source == "内置核心技能库" and (
                    existing.steps != card.steps
                    or existing.guidance != card.guidance
                    or existing.description != card.description
                    or existing.triggers != card.triggers
                ):
                    refreshed = card.model_copy(update={"uses": existing.uses, "created": existing.created})
                    self.save(refreshed)
                    updated.append(card.name)
        return updated

    def _path(self, name: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", name).strip("_") or "skill"
        return self.directory / f"{safe}.yaml"

    def save(self, skill: SkillCard) -> Path:
        path = self._path(skill.name)
        path.write_text(yaml.safe_dump(skill.model_dump(), allow_unicode=True, sort_keys=False), encoding="utf-8")
        self._invalidate_cache()
        return path

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if path.exists():
            path.unlink()
            self._invalidate_cache()
            return True
        return False

    def load_all(self, *, include_drafts: bool = False) -> list[SkillCard]:
        sig = self._compute_dir_sig()
        if sig != self._dir_sig:
            cards: list[SkillCard] = []
            for p in sorted(self.directory.glob("*.yaml")):
                data = yaml.safe_load(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    cards.append(SkillCard(**data))
            self._all_cards_cache = cards
            self._dir_sig = sig
            self._index_cache.clear()
        if include_drafts:
            return list(self._all_cards_cache)
        return [c for c in self._all_cards_cache if c.status == "active"]

    def get(self, name: str) -> SkillCard | None:
        p = self._path(name)
        if not p.exists():
            return None
        return SkillCard(**yaml.safe_load(p.read_text(encoding="utf-8")))

    def categories(self, *, include_drafts: bool = False) -> dict[str, int]:
        counts: dict[str, int] = {}
        for card in self.load_all(include_drafts=include_drafts):
            counts[card.category] = counts.get(card.category, 0) + 1
        return counts

    def list_by_category(self, category: str | None = None, *, include_drafts: bool = False) -> list[SkillCard]:
        cards = self.load_all(include_drafts=include_drafts)
        if not category:
            return cards
        cat = category.strip().casefold()
        return [c for c in cards if c.category.casefold() == cat]

    def match(
        self,
        task: str,
        *,
        threshold: float = 0.35,
        params: dict[str, str] | None = None,
    ) -> list[tuple[SkillCard, float]]:
        """Return directly runnable skills whose template placeholders are satisfied."""
        scored = []
        t_sem = _semantic_tokens(task)
        for card in self.load_all(include_drafts=False):
            try:
                card.render_steps(params)
            except ValueError:
                continue
            score = _score_match(task, card)
            is_auto = card.name.startswith("auto_") or card.source.startswith(("自动沉淀", "自我进化"))
            if is_auto:
                # Auto-distilled skills MUST clear strict semantic overlap to prevent cross-task hijacking!
                s_sem = _semantic_tokens(card.description)
                sem_ov = len(t_sem & s_sem) / max(1, len(s_sem)) if s_sem else 0.0
                if score < max(threshold, 0.72) or sem_ov < 0.40:
                    continue
            if score >= threshold:
                scored.append((card, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def match_guidance(
        self,
        task: str,
        *,
        threshold: float = 0.28,
        limit: int = 3,
    ) -> list[tuple[SkillCard, float]]:
        """Retrieve relevant skills as SOP guidance even when template parameters are not pre-filled."""
        scored: list[tuple[SkillCard, float]] = []
        for card in self.load_all(include_drafts=False):
            score = _score_match(task, card)
            if score >= threshold:
                scored.append((card, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, limit)]

    def format_guidance(self, card: SkillCard, score: float | None = None) -> str:
        """Format a skill card into a compact, actionable SOP for LLM decision context."""
        score_tag = f" (匹配度 {score:.2f})" if score is not None else ""
        cat_label = CATEGORY_LABELS.get(card.category, card.category)
        step_briefs: list[str] = []
        for s in card.steps[:8]:
            act = s.get("action", "")
            detail = (
                s.get("app_name")
                or s.get("app")
                or s.get("target")
                or s.get("keys")
                or s.get("query")
                or s.get("into")
                or s.get("condition")
                or ""
            )
            step_briefs.append(f"{act}({detail})" if detail else act)
        lines = [f"[技能参考] {card.name} [{cat_label}]{score_tag}: {card.description}"]
        if card.preconditions:
            lines.append("  前置: " + "；".join(card.preconditions[:2]))
        if step_briefs:
            lines.append("  参考流程: " + " -> ".join(step_briefs))
        if card.guidance:
            lines.append("  判断要点: " + "；".join(card.guidance[:3]))
        if card.error_handling:
            errs = []
            for item in card.error_handling[:2]:
                if isinstance(item, dict):
                    errs.extend(f"{k}=>{v}" for k, v in item.items())
                else:
                    errs.append(str(item))
            if errs:
                lines.append("  异常处理: " + "；".join(errs))
        if card.success_criteria:
            lines.append("  验收标准: " + card.success_criteria)
        return "\n".join(lines)

    def record_use(self, name: str) -> None:
        card = self.get(name)
        if card is not None:
            card.uses += 1
            self.save(card)

    def record_failure(self, name: str, reason: str) -> None:
        card = self.get(name)
        if card is not None:
            card.failures.append(f"{dt.datetime.now().isoformat(timespec='seconds')}: {reason}")
            self.save(card)

    def create_draft(
        self,
        *,
        name: str,
        description: str,
        triggers: list[str],
        actions: list[AgentAction],
        source: str,
        success_criteria: str = "任务执行成功",
        category: str = "general",
    ) -> SkillCard:
        steps = []
        for act in actions:
            if act.action in ("done", "ask_human", "load_skill"):
                continue
            dumped = {k: v for k, v in act.model_dump().items() if v not in ("", False, None) or k in ("action", "confidence")}
            if act.action == "fill_credentials":
                dumped.pop("text", None)
            steps.append(dumped)
        card = SkillCard(
            name=name,
            category=category,
            description=description,
            triggers=triggers,
            steps=steps,
            success_criteria=success_criteria,
            source=source,
            status="draft",
        )
        self.save(card)
        return card

    def promote_draft(self, name: str) -> SkillCard:
        card = self.get(name)
        if card is None:
            raise KeyError(f"技能 {name} 不存在")
        card.status = "active"
        self.save(card)
        return card

    def skills_index(self, *, include_drafts: bool = False) -> str:
        """Progressive disclosure: compact name + 1-line description index for prompts (mtime-cached)."""
        cards = self.load_all(include_drafts=include_drafts)
        cached = self._index_cache.get(include_drafts)
        if cached is not None:
            return cached
        if not cards:
            rendered = "（暂无可用技能）"
        else:
            rendered = "\n".join(
                f"- {c.name}: [{CATEGORY_LABELS.get(c.category, c.category)}] {c.description[:100]}"
                for c in cards
            )
        self._index_cache[include_drafts] = rendered
        return rendered

    def skill_view(self, name: str) -> str:
        """Progressive disclosure: load full skill YAML/SOP on demand."""
        card = self.get(name)
        if card is None:
            return f"[error] 未知技能: {name}"
        return yaml.safe_dump(card.model_dump(), allow_unicode=True, sort_keys=False)
