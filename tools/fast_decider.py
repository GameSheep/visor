#!/usr/bin/env python3
"""fast_decider.py —— 20ms 级本地决策路由（规则 + 字符 n-gram 分类器）。

为什么不是更小的 LLM：
  0.5B 模型在 8745HS 上做一次前向也要几十到几百毫秒，20ms 内跑不完。
  但这个决策的本质是"从固定清单里选一个"——分类问题，不是生成问题。
  分类器在 CPU 上是亚毫秒级，HTTP 往返也只有几毫秒。

  LLM 不消失：置信度不够时这里返回 others，arbiter 会按原逻辑升级到 planner。

它做什么：
  输入和 laya 完全一样（现在的情况 + 可用动作清单 + 最近做过什么），
  输出 {"action","params","confidence","reason"}。
    - 硬规则先判：未识别界面→esc、拾取框→pickup、光柱→approach、
      被围→attack、结算→rechallenge、闲置→explore
    - 规则没命中：字符 n-gram + 逻辑回归在样例上兜底
    - 置信度不足 / 选中的动作当前不可用 → others

怎么接（二选一）：
  1) HTTP：先把 config.yaml 里 arbiter.laya.base_url 指过来
       python tools/fast_decider.py --serve --port 11500
       laya:
         provider: ollama          # 或 openai
         base_url: http://127.0.0.1:11500
         model: fast-router        # 名字随便，服务端不看
  2) 代码：
       from tools.fast_decider import FastDecider
       d = FastDecider()
       d.decide(situation, available=["pickup", ...])

两套契约都支持：
  - laya 固定动作清单：POST /api/chat、/v1/chat/completions、/decide
  - 任意候选选择：     POST /v1/decide
      {"scenario":"...", "question":"...", "candidates":["...","..."]}

自测：
  python tools/fast_decider.py --bench 3000
  python tools/fast_decider.py --decide '{"in_game":true,"pillars":2,"summary":"有 2 个光柱"}'
  python tools/fast_decider.py --choose '{"scenario":"血量低于20%，Boss读条全屏大招",
                                          "question":"最优操作？",
                                          "candidates":["翻滚闪避","硬扛贪刀","喝药回血"]}'
"""

import argparse
import json
import math
import re
import time
from typing import Any

# ---------------------------------------------------------------------------
# 动作元数据（与 visor/decision/actions.py 的 id 对齐；只用于兜底清单）
# ---------------------------------------------------------------------------

ACTION_IDS = (
    "pickup", "approach_nearest", "attack_nearest", "explore", "navigate",
    "rechallenge", "esc", "wait", "reset_stage",
)

_DANGER_WORDS = (
    "被围", "围住", "围攻", "挨打", "被打", "掉血", "血在掉", "血少",
    "血不多", "残血", "危险", "快死", "贴脸", "追着", "扛不住",
)


# ---------------------------------------------------------------------------
# 输入归一化
# ---------------------------------------------------------------------------

def _num(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _truthy(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() not in ("", "0", "false", "no", "none", "off")
    return bool(v)


def _pick(sit: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in sit and sit[k] not in (None, ""):
            return sit[k]
    return default


def _signals(sit: dict[str, Any]) -> dict[str, Any]:
    """把中英文两套字段名归一成一组数字。"""
    return {
        "summary": str(_pick(sit, "summary", "摘要", default="") or ""),
        "in_game": _truthy(_pick(sit, "in_game", "在战斗界面", default=True)),
        "gate": str(_pick(sit, "gate_reason", "门禁", default="") or ""),
        "pillars": int(_num(_pick(sit, "掉落光柱", "pillars", default=0))),
        "monsters": int(_num(_pick(sit, "怪物", "monsters", default=0))),
        "aframe": _truthy(_pick(sit, "脚下有拾取框", "脚下有拾取提示", "aframe", default=False)),
        "idle": _num(_pick(sit, "闲置秒数", "idle_s", default=0)),
    }


def _text_of(sit: dict[str, Any]) -> str:
    """分类器的输入：所有字段拼成一段，中文 summary 权重最高（放最后便于阅读）。"""
    parts = [f"{k}:{v}" for k, v in sit.items() if k != "summary"]
    parts.append(str(sit.get("summary", "")))
    return " ".join(parts)


def _out(action: str, conf: float, reason: str, source: str) -> dict[str, Any]:
    return {
        "action": action,
        "params": {"frames": 3} if action == "wait" else {},
        "confidence": round(float(conf), 3),
        "reason": reason,
        "source": source,
    }


# ---------------------------------------------------------------------------
# 第一层：硬规则
# ---------------------------------------------------------------------------

def _rule(sig: dict[str, Any], text: str, avail: list[str] | None) -> tuple[str, float, str] | None:
    def ok(a: str) -> bool:
        return avail is None or a in avail

    if not sig["in_game"]:
        if ok("esc"):
            gate = sig["gate"] or "未识别"
            return "esc", 0.93, f"不在战斗界面（{gate}），先按 ESC 回到可识别界面"
        return None

    if sig["aframe"] and ok("pickup"):
        return "pickup", 0.96, "脚下有拾取提示，先按拾取"

    danger = any(w in text for w in _DANGER_WORDS)
    if sig["monsters"] > 0 and danger and ok("attack_nearest"):
        return "attack_nearest", 0.90, "有怪且出现被攻击信号，先清怪"
    if sig["pillars"] > 0 and ok("approach_nearest"):
        return "approach_nearest", 0.90, "视野内有掉落光柱，先靠近"
    if sig["monsters"] > 0 and ok("attack_nearest"):
        return "attack_nearest", 0.84, "附近有怪，先处理威胁"
    if ("再次挑战" in text or "结算" in text) and ok("rechallenge"):
        return "rechallenge", 0.90, "结算界面可以再次挑战，继续刷图"
    if sig["idle"] >= 8 and ok("explore"):
        return "explore", 0.82, "闲置较久且视野内没有目标，换区域探索"
    return None


# ---------------------------------------------------------------------------
# 训练样例：合成组合 + 手写边界情况
# ---------------------------------------------------------------------------

def _synthetic_seed() -> list[tuple[dict[str, Any], str]]:
    """按规则生成覆盖组合，主要教分类器认得各种 summary 写法。"""
    rows: list[tuple[dict[str, Any], str]] = []
    for p in (0, 1, 3):
        for m in (0, 1, 3):
            for af in (False, True):
                for idle in (0.0, 3.0, 15.0):
                    for danger in (False, True):
                        if danger and m == 0:
                            continue  # 没怪谈不上被围
                        parts = ["在战斗界面"]
                        parts.append(f"掉落光柱 {p} 个" if p else "视野内没有掉落光柱")
                        parts.append(f"附近怪物 {m} 只" if m else "附近没有怪物")
                        if af:
                            parts.append("脚下有拾取提示")
                        if danger:
                            parts.append("正在被围，血在掉")
                        if idle >= 10:
                            parts.append(f"已经闲置 {int(idle)} 秒")
                        sit = {
                            "in_game": True,
                            "summary": "，".join(parts),
                            "掉落光柱": p,
                            "怪物": m,
                            "脚下有拾取框": af,
                            "闲置秒数": idle,
                        }
                        if af:
                            action = "pickup"
                        elif danger and m > 0:
                            action = "attack_nearest"
                        elif p > 0:
                            action = "approach_nearest"
                        elif m > 0:
                            action = "attack_nearest"
                        elif idle >= 8:
                            action = "explore"
                        else:
                            action = "wait"
                        rows.append((sit, action))
    return rows


#: 手写样例：覆盖固定规则覆盖不到的说法，尤其是"清单里没有能做的事" → others
_HAND_SEED: list[tuple[dict[str, Any], str]] = [
    # ---- 不在战斗界面 / 门禁 ----
    ({"in_game": False, "gate_reason": "unmatched", "summary": "不在战斗界面（门禁：unmatched），画面没认出来"}, "esc"),
    ({"in_game": False, "gate_reason": "skillbar", "summary": "技能栏挡住了画面，认不出战斗区域"}, "esc"),
    ({"in_game": False, "gate_reason": "dialog", "summary": "弹出了一个确认对话框"}, "esc"),
    ({"in_game": False, "gate_reason": "menu", "summary": "打开了背包/菜单界面"}, "esc"),
    ({"in_game": False, "summary": "画面全黑，像在加载"}, "wait"),
    # ---- 拾取 ----
    ({"in_game": True, "aframe": True, "summary": "脚下有拾取提示，旁边还有 2 只怪"}, "pickup"),
    ({"in_game": True, "aframe": True, "pillars": 3, "summary": "光柱很多，脚边正好有一个"}, "pickup"),
    ({"in_game": True, "summary": "地上有东西，但脚下没有拾取提示"}, "approach_nearest"),
    # ---- 光柱 ----
    ({"in_game": True, "pillars": 2, "summary": "视野里有 2 个掉落光柱"}, "approach_nearest"),
    ({"in_game": True, "pillars": 1, "monsters": 1, "summary": "有光柱也有怪，但没在挨打"}, "approach_nearest"),
    ({"in_game": True, "pillars": 5, "summary": "满屏光柱，先捡东西"}, "approach_nearest"),
    # ---- 战斗 ----
    ({"in_game": True, "monsters": 3, "summary": "被 3 只怪围住，血在掉"}, "attack_nearest"),
    ({"in_game": True, "monsters": 1, "summary": "怪贴脸了，先打它"}, "attack_nearest"),
    ({"in_game": True, "monsters": 2, "summary": "附近有怪，暂时安全"}, "attack_nearest"),
    ({"in_game": True, "monsters": 1, "summary": "有只怪追着我打"}, "attack_nearest"),
    # ---- 结算 / 刷图循环 ----
    ({"in_game": True, "summary": "结算界面，出现『再次挑战』按钮"}, "rechallenge"),
    ({"in_game": True, "summary": "通关了，可以再次挑战"}, "rechallenge"),
    ({"in_game": True, "summary": "失败结算，画面有再次挑战"}, "rechallenge"),
    # ---- 导航 ----
    ({"in_game": True, "nav_enabled": True, "summary": "小地图上任务标记在右边，需要找路过去"}, "navigate"),
    ({"in_game": True, "nav_enabled": True, "summary": "当前区域没东西了，按小地图去下一个点"}, "navigate"),
    # ---- 探索 / 等待 ----
    ({"in_game": True, "idle_s": 15, "summary": "在战斗界面，没光柱没怪，闲了 15 秒"}, "explore"),
    ({"in_game": True, "summary": "卡在墙角，一直走不动"}, "explore"),
    ({"in_game": True, "idle_s": 3, "summary": "刚清完怪，画面稳定，等刷新"}, "wait"),
    ({"in_game": True, "summary": "刚进图，先观察一下"}, "wait"),
    # ---- 重开（少用，risk=risky）----
    ({"in_game": True, "summary": "卡死在不可恢复的死亡循环，只能重开一局"}, "reset_stage"),
    # ---- others：清单里确实没有能解决当前局面的动作 ----
    ({"in_game": True, "summary": "背包满了，不知道怎么处理"}, "others"),
    ({"in_game": True, "summary": "血很少，但附近没有怪也没有药"}, "others"),
    ({"in_game": True, "summary": "任务要求交物品，清单里没有这个动作"}, "others"),
    ({"in_game": True, "summary": "想打开属性面板看装备"}, "others"),
    ({"in_game": True, "summary": "角色死亡，等待复活倒计时"}, "others"),
    ({"in_game": True, "summary": "商店界面，想买东西"}, "others"),
    ({"in_game": True, "summary": "怪物太强打不过，需要回城补给"}, "others"),
    ({"in_game": True, "summary": "需要和 NPC 对话接任务"}, "others"),
    ({"in_game": True, "summary": "地上有东西但不是掉落光柱，也没拾取提示"}, "others"),
    ({"in_game": True, "summary": "输入法弹出，游戏没反应"}, "others"),
    ({"in_game": True, "summary": "需要组队/切换角色，现有动作都做不了"}, "others"),
    ({"in_game": True, "summary": "不知道该干嘛，画面里什么目标都没有"}, "others"),
]


def _load_jsonl(path: str) -> list[tuple[dict[str, Any], str]]:
    """扩展训练集：每行 {"situation": {...}, "action": "pickup"}。"""
    rows: list[tuple[dict[str, Any], str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sit = obj.get("situation") or obj.get("现在的情况") or {}
            action = str(obj.get("action") or "").strip()
            if action in ACTION_IDS or action == "others":
                rows.append((sit, action))
    return rows


# ---------------------------------------------------------------------------
# 决策器
# ---------------------------------------------------------------------------

class FastDecider:
    """规则优先，模型兜底；不确定就 others。"""

    def __init__(self, extra_jsonl: str | None = None, threshold: float = 0.50) -> None:
        rows = _synthetic_seed() + _HAND_SEED
        if extra_jsonl:
            rows += _load_jsonl(extra_jsonl)
        self.threshold = threshold
        self.n_train = len(rows)

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
        except ImportError as e:  # noqa: BLE001
            raise SystemExit(
                "缺少 scikit-learn：pip install scikit-learn\n"
                f"（{e}）"
            ) from e

        texts = [_text_of(sit) for sit, _ in rows]
        labels = [action for _, action in rows]

        self._vec = TfidfVectorizer(
            analyzer="char", ngram_range=(1, 3), max_features=12000, sublinear_tf=True,
        )
        X = self._vec.fit_transform(texts)
        self._clf = LogisticRegression(max_iter=500, C=4.0, class_weight="balanced")
        self._clf.fit(X, labels)
        self._classes = list(self._clf.classes_)

    def decide(self, situation: dict[str, Any] | None, available: list[str] | None = None,
               history: str = "") -> dict[str, Any]:
        sit = dict(situation or {})
        if history:
            sit["history"] = history
        avail = list(available) if available else None

        sig = _signals(sit)
        text = _text_of(sit)

        rule = _rule(sig, text, avail)
        if rule is not None:
            action, conf, reason = rule
            return _out(action, conf, reason, "rule")

        proba = self._clf.predict_proba(self._vec.transform([text]))[0]
        order = proba.argsort()[::-1]
        for idx in order:
            label = self._classes[int(idx)]
            p = float(proba[int(idx)])
            if label == "others":
                break
            if avail is not None and label not in avail:
                continue
            if p >= self.threshold:
                return _out(label, p, f"分类器最像 {label}（{p:.0%}）", "model")
            break

        top = self._classes[int(order[0])]
        return _out("others", float(proba[int(order[0])]),
                    f"没有把握（最像 {top}），升级给大模型", "model")


# ---------------------------------------------------------------------------
# 请求解析：同时认 laya 的原始 JSON 和 OpenAI/Ollama 的 messages
# ---------------------------------------------------------------------------

_ACTION_LINE = re.compile(r"^\s*-\s*([a-z_]+)\s*[（(]", re.M)


def _parse_user(user: Any) -> dict[str, Any]:
    """返回 {kind, situation, available, history}。

    kind=action 才是 laya 动作选择；其他请求一律不猜，交给原模型。
    """
    obj = user
    if isinstance(user, str):
        try:
            obj = json.loads(user)
        except Exception:
            return {"kind": "text", "situation": {"summary": user[:800]},
                    "available": None, "history": ""}
    if not isinstance(obj, dict):
        return {"kind": "text", "situation": {"summary": str(obj)[:800]},
                "available": None, "history": ""}

    laya_keys = ("现在的情况", "你可以做的动作（只能从这里选）", "你可以做的动作",
                 "situation", "actions")
    kind = "action" if any(k in obj for k in laya_keys) else "text"

    sit = obj.get("现在的情况") or obj.get("situation") or {}
    if not isinstance(sit, dict):
        sit = {"summary": str(sit)}

    raw_actions = (obj.get("你可以做的动作（只能从这里选）")
                   or obj.get("你可以做的动作") or obj.get("actions"))
    if isinstance(raw_actions, str):
        avail = _ACTION_LINE.findall(raw_actions) or None
    elif isinstance(raw_actions, list):
        avail = [str(x) for x in raw_actions]
    else:
        avail = None

    history = str(obj.get("最近做过什么") or obj.get("history") or "")
    return {"kind": kind, "situation": sit, "available": avail, "history": history}


def _answer(messages: list[dict[str, Any]]) -> dict[str, Any]:
    user = ""
    for m in reversed(messages or []):
        if m.get("role") == "user":
            user = m.get("content", "")
            break
    parsed = _parse_user(user)
    if parsed["kind"] != "action":
        return _out("others", 0.0, "fast router 只处理动作选择，交给原模型", "guard")
    return _call_decider(parsed)


_DECIDER: FastDecider | None = None


def _call_decider(parsed: dict[str, Any]) -> dict[str, Any]:
    global _DECIDER
    if _DECIDER is None:
        _DECIDER = FastDecider()
    return _DECIDER.decide(parsed["situation"], parsed["available"], parsed["history"])


# ---------------------------------------------------------------------------
# /v1/decide：场景 + 自由文本候选项 → 概率分布
#
# 和上面 laya 的固定动作清单不同，这里候选是任意中文短语，没法用 9 类分类器。
# 做法是：从场景里认局面，从候选里认动作类型，再用一张策略表打分。
# 微观上就是查关键词 + 几十次浮点运算，比 0.8B 模型省掉 5 个数量级的计算。
# 代价：只认表里有的局面和动作类型；认不出来时给低置信度，交给上层决定。
# ---------------------------------------------------------------------------

_STATE_WORDS: dict[str, tuple[str, ...]] = {
    "big_hit": ("读条", "蓄力", "高伤", "全屏", "大招", "秒杀", "爆发", "致命", "重击", "aoe"),
    "surrounded": ("被围", "围攻", "包围", "多只怪", "一群怪", "怪堆", "被怪围"),
    "boss_low": ("boss残血", "boss快死", "boss丝血", "残血boss", "首领残血"),
    "loot": ("掉落", "光柱", "战利品", "拾取", "舔包"),
    "no_threat": ("没有怪", "没怪", "没有敌人", "安全", "没目标", "无事可做", "视野空旷"),
    "menu": ("菜单", "背包", "商店", "结算", "对话框", "设置界面", "任务面板"),
    "unknown_screen": ("未识别", "弹窗", "卡住", "卡死", "画面全黑", "黑屏", "加载中"),
    "idle": ("闲置", "等刷新", "没反应", "发呆", "站了很久"),
}

_ACTION_WORDS: dict[str, tuple[str, ...]] = {
    "dodge": ("翻滚", "闪避", "躲避", "闪身", "位移", "后撤", "走位", "拉开距离", "绕后", "格挡", "弹反"),
    "heal": ("回血", "大药", "药水", "喝药", "治疗", "恢复", "补血", "吃药", "绷带"),
    "attack": ("攻击", "输出", "贪刀", "硬扛", "硬抗", "普攻", "平a", "技能", "开打",
               "打怪", "打boss", "继续打", "砍", "击杀", "斩杀"),
    "loot": ("拾取", "捡", "光柱", "战利品", "掉落", "靠近", "舔包", "摸尸"),
    "flee": ("逃跑", "撤离", "回城", "脱战", "跑路", "溜走"),
    "wait": ("等待", "观察", "原地", "不动", "站桩", "等刷新", "观望"),
    "interact": ("交互", "对话", "开启", "关闭", "esc", "确认", "取消", "点击", "按键", "打开"),
    "reset": ("重开", "重置", "放弃"),
    "explore": ("探索", "换区域", "找路", "移动", "游走", "去下一个"),
}

# (局面, 动作类型) -> 加分/扣分。命中多个局面就累加。
_POLICY: dict[tuple[str, str], float] = {
    ("low_hp", "dodge"): 0.55,
    ("low_hp", "heal"): 0.90,
    ("low_hp", "flee"): 0.60,
    ("low_hp", "attack"): -0.50,
    ("low_hp", "wait"): -0.30,
    ("low_hp", "loot"): -0.20,
    ("big_hit", "dodge"): 0.90,
    ("big_hit", "heal"): 0.20,
    ("big_hit", "attack"): -0.60,
    ("big_hit", "wait"): -0.40,
    ("big_hit", "loot"): -0.50,
    ("surrounded", "dodge"): 0.60,
    ("surrounded", "attack"): 0.50,
    ("surrounded", "flee"): 0.50,
    ("surrounded", "heal"): 0.20,
    ("surrounded", "wait"): -0.50,
    ("boss_low", "attack"): 0.90,
    ("boss_low", "dodge"): 0.20,
    ("boss_low", "heal"): 0.20,
    ("loot", "loot"): 0.90,
    ("loot", "attack"): 0.10,
    ("loot", "explore"): 0.20,
    ("no_threat", "loot"): 0.40,
    ("no_threat", "explore"): 0.70,
    ("no_threat", "wait"): 0.30,
    ("no_threat", "attack"): -0.30,
    ("menu", "interact"): 0.90,
    ("menu", "attack"): -0.80,
    ("menu", "wait"): -0.30,
    ("unknown_screen", "interact"): 0.80,
    ("unknown_screen", "wait"): -0.20,
    ("idle", "explore"): 0.70,
    ("idle", "wait"): 0.30,
    ("idle", "attack"): -0.20,
}


_NEGATIONS = ("没有", "没", "无", "不会", "不再", "未")


def _has(text: str, word: str) -> bool:
    """词命中，但排除"没有读条""不会再被围"这类否定说法。"""
    start = 0
    while True:
        i = text.find(word, start)
        if i < 0:
            return False
        if not any(n in text[max(0, i - 4):i] for n in _NEGATIONS):
            return True
        start = i + len(word)


def _detect_states(text: str) -> set[str]:
    t = text.lower()
    states: set[str] = set()
    if (re.search(r"(生命值|血量|hp).{0,8}(?<!不)(低于|不足|少于|只剩|不到|很低|太低|不多)", t)
            or any(_has(t, k) for k in ("残血", "血少", "濒死", "低血量", "没血"))):
        states.add("low_hp")
    if re.search(r"boss.{0,4}(残血|快死|丝血|血不多)|(残血|快死|丝血).{0,4}boss", t):
        states.add("boss_low")
    for state, words in _STATE_WORDS.items():
        if any(_has(t, w) for w in words):
            states.add(state)
    return states


def _action_hits(candidate: str) -> dict[str, int]:
    c = candidate.lower()
    hits: dict[str, int] = {}
    for typ, words in _ACTION_WORDS.items():
        n = sum(1 for w in words if w in c)
        if n:
            hits[typ] = n
    return hits


def _char_overlap(a: str, b: str) -> float:
    """字符二元组 Jaccard：只做很小的语义兜底，不指望它单独决定。"""
    def grams(s: str) -> set[str]:
        s = re.sub(r"\s+", "", s)
        return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) > 1 else set(s)
    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def choose(scenario: str, question: str, candidates: list[str]) -> dict[str, Any]:
    """返回与 chinese-decision-0.8b 相同形状的响应。"""
    t0 = time.perf_counter()
    if not candidates:
        raise ValueError("candidates 不能为空")

    text = f"{scenario} {question}"
    states = _detect_states(text)

    scores: list[float] = []
    for cand in candidates:
        s = _char_overlap(text, cand) * 0.3
        hits = _action_hits(cand)
        if not hits:
            s += 0.05  # 认不出的候选给一点点先验，避免全 0 时概率完全均匀
        for typ, n in hits.items():
            for state in states:
                s += _POLICY.get((state, typ), 0.0) * n
        scores.append(s)

    # softmax 成概率；T 越小越尖锐
    T = 0.5
    m = max(scores)
    exps = [math.exp((s - m) / T) for s in scores]
    total = sum(exps) or 1.0
    probs = [e / total for e in exps]

    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    top = order[0]
    second = order[1] if len(order) > 1 else None
    confidence = probs[top] - (probs[second] if second is not None else 0.0)

    return {
        "model": "fast-decider-local",
        "answers": {
            "action": {
                "type": "choice",
                "probabilities": {c: round(p, 6) for c, p in zip(candidates, probs)},
                "confidence": round(confidence, 6),
                "choice": candidates[top],
            }
        },
        "usage": {
            "input_tokens": len(scenario) + len(question) + sum(len(c) for c in candidates),
            "output_tokens": 0,
        },
        "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        "source": "policy" if states else "overlap",
    }


# ---------------------------------------------------------------------------
# HTTP 服务：/v1/decide + /decide + Ollama /api/chat + OpenAI /v1/chat/completions
# ---------------------------------------------------------------------------

def make_app(decider: FastDecider | None):
    from fastapi import FastAPI, HTTPException, Request

    global _DECIDER
    _DECIDER = decider
    app = FastAPI(title="fast-decider", version="1.1")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True,
                "train": _DECIDER.n_train if _DECIDER is not None else None,
                "actions": list(ACTION_IDS),
                "threshold": _DECIDER.threshold if _DECIDER is not None else None}

    @app.post("/v1/decide")
    async def v1_decide(req: Request) -> dict[str, Any]:
        """与 chinese-decision-0.8b 相同的契约：场景 + 候选 → 概率分布。"""
        body = await req.json()
        cands = body.get("candidates") or []
        if not isinstance(cands, list) or not cands:
            raise HTTPException(status_code=400, detail="candidates 不能为空")
        return choose(str(body.get("scenario") or ""),
                      str(body.get("question") or ""),
                      [str(c) for c in cands])

    @app.post("/decide")
    async def decide(req: Request) -> dict[str, Any]:
        body = await req.json()
        if body.get("candidates"):
            return choose(str(body.get("scenario") or ""),
                          str(body.get("question") or ""),
                          [str(c) for c in body["candidates"]])
        parsed = _parse_user(body)
        if parsed["kind"] != "action":
            # 允许直接传 {"situation": {...}, "available": [...]}
            parsed = _parse_user({"situation": body.get("situation", body),
                                  "actions": body.get("available") or body.get("actions"),
                                  "history": body.get("history", "")})
        return _call_decider(parsed)

    @app.post("/api/chat")
    async def ollama_chat(req: Request) -> dict[str, Any]:
        body = await req.json()
        msg = _answer(body.get("messages") or [])
        return {
            "model": body.get("model", "fast-router"),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "message": {"role": "assistant", "content": json.dumps(msg, ensure_ascii=False)},
            "done": True, "done_reason": "stop",
            "prompt_eval_count": 0, "eval_count": 0,
        }

    @app.post("/v1/chat/completions")
    async def openai_chat(req: Request) -> dict[str, Any]:
        body = await req.json()
        msg = _answer(body.get("messages") or [])
        return {
            "id": f"fast-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "fast-router"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(msg, ensure_ascii=False)},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    return app


def serve(decider: FastDecider | None, host: str, port: int) -> None:
    import uvicorn
    uvicorn.run(make_app(decider), host=host, port=port, log_level="warning")


# ---------------------------------------------------------------------------
# 基准
# ---------------------------------------------------------------------------

_BENCH_CASES: list[dict[str, Any]] = [
    {"in_game": True, "aframe": True, "summary": "脚下有拾取提示，旁边 2 只怪"},
    {"in_game": True, "pillars": 2, "summary": "视野里有 2 个掉落光柱"},
    {"in_game": True, "monsters": 3, "summary": "被 3 只怪围住，血在掉"},
    {"in_game": True, "idle_s": 15, "summary": "没光柱没怪，闲了 15 秒"},
    {"in_game": False, "gate_reason": "unmatched", "summary": "画面没认出来"},
    {"in_game": True, "summary": "结算界面，出现再次挑战按钮"},
    {"in_game": True, "summary": "背包满了，不知道怎么处理"},
    {"in_game": True, "summary": "刚清完怪，画面稳定，等刷新"},
]

_BENCH_AVAIL = list(ACTION_IDS)


def bench(decider: FastDecider, n: int = 3000) -> None:
    for _ in range(50):  # 预热，把 sklearn 的首次分配排除掉
        decider.decide(_BENCH_CASES[0], _BENCH_AVAIL)
    lat: list[float] = []
    for i in range(n):
        sit = _BENCH_CASES[i % len(_BENCH_CASES)]
        t = time.perf_counter()
        decider.decide(sit, _BENCH_AVAIL)
        lat.append((time.perf_counter() - t) * 1000.0)
    lat.sort()

    def pct(p: float) -> float:
        return lat[min(len(lat) - 1, int(len(lat) * p))]

    print(f"训练样例 {decider.n_train} 条，动作 {len(ACTION_IDS)} 个")
    print(f"单次决策 {n} 次：mean {sum(lat) / len(lat):.3f} ms | "
          f"p50 {pct(0.50):.3f} | p95 {pct(0.95):.3f} | p99 {pct(0.99):.3f} | "
          f"max {lat[-1]:.3f} ms")
    print("\n样例输出：")
    for sit in _BENCH_CASES:
        r = decider.decide(sit, _BENCH_AVAIL)
        print(f"  {sit['summary'][:24]:<26} -> {r['action']:<16} "
              f"{r['confidence']:.2f}  [{r['source']}]")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    import sys
    try:  # Windows 控制台默认可能是 GBK，中文会花屏
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(description="20ms 本地决策路由")
    ap.add_argument("--serve", action="store_true", help="启动 HTTP 服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11500)
    ap.add_argument("--bench", type=int, default=0, help="跑 N 次基准（默认 2000）")
    ap.add_argument("--decide", default="", help="对一段 JSON 做一次决策")
    ap.add_argument("--choose", default="",
                    help='场景选择：{"scenario":...,"question":...,"candidates":[...]}')
    ap.add_argument("--extra", default="", help="额外训练集 JSONL")
    ap.add_argument("--threshold", type=float, default=0.50, help="低于此置信度返回 others")
    args = ap.parse_args()

    # /v1/decide 走纯策略打分，不加载 sklearn；
    # 只有 laya 动作选择（/api/chat 等）才在第一次请求时构建分类器。
    if args.serve:
        print("服务启动：/v1/decide 零加载；/api/chat 首次调用时再加载分类器")
        serve(None, args.host, args.port)
        return

    if args.choose:
        obj = json.loads(args.choose)
        print(json.dumps(choose(str(obj.get("scenario") or ""),
                                str(obj.get("question") or ""),
                                [str(c) for c in (obj.get("candidates") or [])]),
                         ensure_ascii=False, indent=2))
        return

    t0 = time.perf_counter()
    decider = FastDecider(args.extra or None, threshold=args.threshold)
    print(f"初始化 {decider.n_train} 条样例，耗时 {(time.perf_counter() - t0) * 1000:.0f} ms")

    if args.decide:
        parsed = _parse_user(json.loads(args.decide))
        if parsed["kind"] != "action":
            parsed = _parse_user({"situation": parsed["situation"],
                                  "history": parsed["history"]})
        print(json.dumps(_call_decider(parsed), ensure_ascii=False, indent=2))
    else:
        bench(decider, args.bench or 2000)


if __name__ == "__main__":
    main()
