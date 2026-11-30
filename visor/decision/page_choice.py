"""网页 OCR 有多个可执行选项时，优先命中本地经验，其次简单决策模型，复杂情况交由大模型处理并定期总结。"""
import asyncio
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import time

from .llm_client import chat, extract_json, select_action

log = logging.getLogger(__name__)


def _exp_key(guide, context, labels):
    raw = json.dumps({
        "guide": sha256((guide or "").encode("utf-8")).hexdigest()[:12],
        "context": list(context),
        "labels": list(labels),
    }, ensure_ascii=False, sort_keys=True)
    return sha256(raw.encode("utf-8")).hexdigest()[:24]


class PageExperience:
    """网页/桌面决策的本地经验库：累计成功经验，减少重复模型调用并定期总结。"""

    def __init__(self, path: Path | None = None, *, verify_hits: int = 2, summary_every: int = 10):
        self.path = Path(path) if path else None
        self.verify_hits = max(1, verify_hits)
        self.summary_every = max(1, summary_every)
        self.entries: dict[str, dict] = {}
        self.stats = {"l0_hits": 0, "model_calls": 0, "verified": 0}
        self._dirty_ops = 0
        if self.path and self.path.exists():
            try:
                doc = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    self.entries = dict(doc.get("entries") or {})
                    self.stats.update(doc.get("stats") or {})
            except (OSError, ValueError, TypeError):
                log.warning("读取网页经验库失败，将从空库开始：%s", self.path)

    def lookup(self, guide, context, labels, *, strict_labels: bool = True):
        key = _exp_key(guide, context, labels)
        entry = self.entries.get(key)
        if not entry:
            return None
        action = entry.get("action")
        if strict_labels and action not in labels:
            return None
        if int(entry.get("hits", 0)) >= self.verify_hits and int(entry.get("misses", 0)) < int(entry.get("hits", 0)):
            entry["hits"] = int(entry.get("hits", 0)) + 1
            entry["last_used"] = time.time()
            self.stats["l0_hits"] = int(self.stats.get("l0_hits", 0)) + 1
            self._maybe_summarize()
            return action
        return None

    def record(self, guide, context, labels, action, *, source="model", strict_labels: bool = True):
        if strict_labels and action not in labels:
            return
        key = _exp_key(guide, context, labels)
        entry = self.entries.get(key)
        now = time.time()
        if entry and entry.get("action") == action:
            entry["last_used"] = now
            entry["source"] = source
        else:
            self.entries[key] = {
                "action": action,
                "context": list(context),
                "labels": list(labels),
                "hits": 0,
                "misses": 0,
                "source": source,
                "created": now,
                "last_used": now,
            }
        self.stats["model_calls"] = int(self.stats.get("model_calls", 0)) + 1
        self._maybe_summarize()

    def feedback(self, guide, context, labels, action, *, succeeded: bool):
        key = _exp_key(guide, context, labels)
        entry = self.entries.get(key)
        if not entry or entry.get("action") != action:
            return
        if succeeded:
            was_verified = int(entry.get("hits", 0)) >= self.verify_hits
            entry["hits"] = int(entry.get("hits", 0)) + 1
            if not was_verified and entry["hits"] >= self.verify_hits:
                self.stats["verified"] = sum(
                    1 for e in self.entries.values() if int(e.get("hits", 0)) >= self.verify_hits
                )
                log.info("经验晋升 | 「%s」已连续生效 %d 次，后续同类页面将直接本地执行（免调模型）",
                         action, entry["hits"])
        else:
            entry["misses"] = int(entry.get("misses", 0)) + 1
            if entry["misses"] >= 2:
                self.entries.pop(key, None)
        entry["last_used"] = time.time()
        self._maybe_summarize()

    def _maybe_summarize(self):
        self._dirty_ops += 1
        if self._dirty_ops >= self.summary_every:
            self.summarize()

    def summarize(self) -> dict:
        self._dirty_ops = 0
        # 清理长期未命中且未晋升的零散记录，保留已验证的高频经验
        if len(self.entries) > 500:
            ranked = sorted(
                self.entries.items(),
                key=lambda kv: (int(kv[1].get("hits", 0)) >= self.verify_hits,
                                int(kv[1].get("hits", 0)),
                                float(kv[1].get("last_used", 0.0))),
                reverse=True,
            )
            self.entries = dict(ranked[:400])
        verified = sum(1 for e in self.entries.values() if int(e.get("hits", 0)) >= self.verify_hits)
        l0_hits = int(self.stats.get("l0_hits", 0))
        model_calls = int(self.stats.get("model_calls", 0))
        total = l0_hits + model_calls
        ratio = (l0_hits / total * 100.0) if total else 0.0
        summary = {
            "total_entries": len(self.entries),
            "verified_entries": verified,
            "l0_hits": l0_hits,
            "model_calls": model_calls,
            "local_ratio_pct": round(ratio, 1),
        }
        if total:
            log.info("经验总结 | 累计规则 %d 条（已验证免模型 %d 条）| 本地命中 %d 次 / 模型 %d 次（免模型率 %.1f%%）",
                     summary["total_entries"], verified, l0_hits, model_calls, ratio)
        self.save(summary)
        return summary

    def save(self, summary: dict | None = None):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "entries": self.entries,
            "stats": self.stats,
            "summary": summary or {
                "total_entries": len(self.entries),
                "verified_entries": sum(
                    1 for e in self.entries.values() if int(e.get("hits", 0)) >= self.verify_hits
                ),
            },
            "updated": time.time(),
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)


def choose_page_action(cfg, labels, context, guide=""):
    options = {f"a{i}": text for i, text in enumerate(labels)}
    options["others"] = "证据不足，继续观察"
    state = "推进当前游戏任务，优先对话和主线。画面任务文字：" + "；".join(context)
    if guide:
        state += "\n用户玩法说明（优先于默认目标；若候选均不符合请选择 others）：\n" + guide
    request = json.dumps({"state": state, "options": options}, ensure_ascii=False)
    system = '选择推进任务的一项，只返回 JSON，含 action（候选 ID）和 confidence（0 到 1）。'
    question = "推进当前游戏任务，优先对话和主线；候选都不合适时选「证据不足，继续观察」。"
    for endpoint in (cfg.laya, cfg.planner):
        started = time.monotonic()
        try:
            if endpoint.provider == "chinese_decision":
                reply = select_action(endpoint, state, options, question=question)
            else:
                reply = extract_json(chat(endpoint, system, request))
            action = reply.get("action")
            confidence = reply.get("confidence")
            if (action in options and action != "others" and type(confidence) in (int, float)
                    and cfg.min_confidence <= confidence <= 1):
                log.info("模型判断 | %s 选「%s」 | 置信度 %.2f，门槛 %.2f，耗时 %.2fs",
                         endpoint.model, options[action], confidence, cfg.min_confidence, time.monotonic()-started)
                return options[action]
            reason = ("选择继续观察" if action == "others" else
                      "选项不在清单" if action not in options else "置信度不足或无效")
            log.info("模型判断 | %s 未采纳：%s，返回置信度 %s，门槛 %.2f", endpoint.model,
                     reason, confidence if type(confidence) in (float, int) else "未知", cfg.min_confidence)
        except Exception as exc:
            log.warning("网页决策 %s 不可用（%s）", endpoint.model, type(exc).__name__)
    return None


class PageDecision:
    def __init__(self, cfg, guide="", *, experience: PageExperience | None = None):
        self.cfg = cfg.model_copy(update={"mode": cfg.webgame_mode or cfg.mode})
        self.guide = guide
        self.experience = experience
        self.signature = None
        self.task = None
        self.result = None
        self.retry_at = 0.0
        self.epoch = self.pending_epoch = 0
        self._last_query: tuple[tuple[str, ...], tuple[str, ...], str] | None = None

    def confirm_progress(self, *, succeeded: bool):
        """上一次决策点击后画面是否推进：用于把模型判断沉淀为本地免模型经验。"""
        if self.experience is None or self._last_query is None:
            return
        context, labels, action = self._last_query
        self.experience.feedback(self.guide, context, labels, action, succeeded=succeeded)
        self._last_query = None

    def observe(self, choices, rows, *, require_model=False):
        labels = tuple(text for text, _ in choices)
        context = tuple(t[:70] for t, _ in rows if any(k in t for k in ("任务", "主线", "目标"))
                        or (self.guide and len(t) >= 2 and t in self.guide))[:8]
        needs_selection = bool(choices) and (len(choices) > 1 or require_model or self.guide)
        signature = (tuple(choices), context) if needs_selection else None
        if signature != self.signature:
            self.epoch += 1
            self.signature = signature
            self.result = None
            self.retry_at = 0
            if self.experience is not None and needs_selection and len(set(labels)) == len(labels):
                cached = self.experience.lookup(self.guide, context, labels)
                if cached:
                    log.info("本地经验命中 | 直接选择「%s」（免模型）", cached)
                    self.result = cached
                    self._last_query = (context, labels, cached)
        if self.task and self.task.done():
            result = self.task.result()
            if self.pending_epoch == self.epoch:
                self.result = result
                self.retry_at = time.monotonic() + max(5, self.cfg.cooldown_s)
                if result and self.experience is not None:
                    self.experience.record(self.guide, context, labels, result)
                    self._last_query = (context, labels, result)
            else:
                log.info("画面复核 | 请求期间选项或任务文字已变化，丢弃旧结果")
            self.task = None
        if not needs_selection:
            return next(iter(choices), None)
        # 同名按钮无法仅凭文字确定位置。
        if len(set(labels)) != len(labels) or len(labels) > 24 or self.cfg.mode == "off":
            return None
        if self.result:
            if self.cfg.mode == "shadow":
                return None
            return next((row for row in choices if row[0] == self.result), None)
        if self.task is None and time.monotonic() >= self.retry_at:
            log.info("请求判断 | 候选 %s | 任务线索 %s | %s",
                     "、".join(labels), "；".join(context) or "未识别到",
                     "已应用用户玩法说明" if self.guide else "采用默认推进目标")
            self.pending_epoch = self.epoch
            self.task = asyncio.create_task(asyncio.to_thread(choose_page_action, self.cfg, labels, context, self.guide))
        return None
