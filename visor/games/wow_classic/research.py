"""Quest research uses only text observed in the configured on-screen quest region.

Supports both the lightweight `lookup(quest, key) -> set[str]` API (kept 100% compatible)
and `lookup_structured(quest, key) -> dict` returning targets, quest kind, item sources,
and landmark/direction hints via DeepSeek web search.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from visor.decision.model_io import post_json


def _call_deepseek_web(prompt: str, key: str) -> str:
    model = os.getenv("WOW_DEEPSEEK_MODEL", "deepseek-flash")
    result = post_json(
        httpx.post,
        "https://api.deepseek.com/chat/completions",
        provider="openai",
        model=model,
        headers={"Authorization": "Bearer " + key},
        payload={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "tools": [{"type": "deepseek_web_search"}],
            "thinking": {"type": "disabled"},
            "stream": False,
        },
        timeout=25,
    )
    content = result["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("查询结果没有文本")  # noqa: TRY004
    return content


def lookup(quest: str, key: str) -> set[str]:
    prompt = (
        "联网核对魔兽世界原版1.12这条任务目标。只给出当前需要击杀或可掉落所需物品的怪物，"
        "使用任务文字的语言。完成的目标或无法确认时返回空列表。输出 JSON 对象，"
        "唯一字段 targets 为完整怪物名的字符串数组。任务栏内容如下：\n" + quest
    )
    content = _call_deepseek_web(prompt, key)
    match = re.search(r"\{[^{}]*\}", content)
    if not match:
        raise ValueError("查询结果缺少目标列表")
    names = json.loads(match.group()).get("targets")
    if not isinstance(names, list):
        raise ValueError("查询结果缺少目标列表")  # noqa: TRY004
    return {
        name.strip()
        for name in names[:16]
        if isinstance(name, str) and 0 < len(name.strip()) <= 64
    }


def lookup_structured(quest: str, key: str) -> dict[str, Any]:
    """Structured DeepSeek web query for unknown quests, items, NPCs, and landmarks."""
    prompt = (
        "联网核对魔兽世界经典旧世 1.12 任务信息，严格输出一个 JSON 对象，包含字段："
        "targets（字符串数组：完整怪物名或来源名）、"
        "quest_kind（kill|collect_drop|world_object|use_item|talk_deliver|explore_event_timed|escort_defend|named_elite_drop|unknown）、"
        "landmarks（字符串数组：相关地标/子区域/营地名）、"
        "giver、receiver（接取与交付 NPC 名）、target_state（any|alive|dead|weakened|location）、"
        "notes（简短注意事项，例如是否需要虚弱目标、护送、钥匙或精英建议组队）。"
        "无法确认的字段填空数组或空字符串。任务文字如下：\n" + quest
    )
    content = _call_deepseek_web(prompt, key)
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if not match:
        raise ValueError("查询结果缺少结构化 JSON")
    data = json.loads(match.group())
    targets = [
        s.strip() for s in (data.get("targets") or [])[:16]
        if isinstance(s, str) and 0 < len(s.strip()) <= 64
    ]
    landmarks = [
        s.strip() for s in (data.get("landmarks") or [])[:12]
        if isinstance(s, str) and 0 < len(s.strip()) <= 64
    ]
    kind = str(data.get("quest_kind") or "unknown").strip()
    notes = str(data.get("notes") or "").strip()[:240]
    return {
        "targets": targets,
        "quest_kind": kind,
        "landmarks": landmarks,
        "notes": notes,
        "giver": str(data.get("giver") or "")[:64],
        "receiver": str(data.get("receiver") or "")[:64],
        "target_state": data.get("target_state"),
    }
