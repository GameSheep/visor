"""现场教学：把「刚才那个是宝箱，下次走近有交互提示再按 E」变成一条待验证规则。

## 这一层要解决什么

玩家不想编辑配置。他想在游戏里说一句"这个箱子能开"，然后下次路过时看到程序
自己开。中间要跨过四道坎，缺任何一道都会变成"看起来学会了，其实没学会"：

1. **"刚才"是哪一帧** —— 语音转写比开口晚几秒，所以按**开口时间**去找画面，
   不是按转写到达的时间。找不到含目标的历史画面时，明确请他下次指认。
2. **教的是什么** —— 从话里拆出四件事：见到什么（对象）、什么时候能动手
   （前提）、做什么（动作）、怎样算成功（结果）。缺哪项只问哪项。
3. **算不算学会** —— 先存成 `pending`（待验证）。只有在真实画面里试过一次、
   看到约定的成功标志，才升成 `verified`。一次成功只证明这次现场有效。
4. **会不会影响别的游戏** —— 规则按 profile（游戏）分开存。在游戏 A 教"按 E"、
   在游戏 B 教"点鼠标"，两份互不影响；撤销 A 不会动 B。

## 状态与证据

    draft（草稿，跨轮次可补充，不参与决策）
      → pending（已确认，等下一次相遇）
      → verified（试过、看到成功标志）
      → 失败的尝试不改状态，只追加一条 evidence

修改规则会产生新版本并退回 `pending` —— 改过的规则没在新画面上验过，
不能继续冒充"已验证"。`undo` 恢复上一版本，同样退回 `pending`。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

log = logging.getLogger(__name__)

STATUS_DRAFT = "draft"
STATUS_PENDING = "pending"
STATUS_VERIFIED = "verified"

#: 找不到"刚才"时往回看多久。60 秒够覆盖"打了一半才想起来教"的情况，
#: 再长就变成在猜了。
LOOKBACK_S = 60.0

#: 同一件物体持续留在画面里只尝试一次 —— 按 40px 内算同一个。
SAME_TARGET_PX = 40

#: 发键之后等多久看不到成功标志就判"没效果"（帧数，不是秒）。
WAIT_FRAMES = 10

#: 教学句的识别。短句 + 出现"这个/那个/刚才"才当成教学，避免把闲聊当教学。
_TEACH_HINTS = ("刚才", "这个", "那个", "这是", "那是", "记住", "以后", "下次")
#: "那个**是**宝箱" / "这个**叫**机关" —— 有系动词时取它后面的名词，最准。
_COPULA = re.compile(r"(?:是|叫|就是)\s*([\u4e00-\u9fa5A-Za-z]{1,8})")
#: 没有系动词时退回"这个/那个 + 名词"（"这个箱子能开"）。
_PRONOUN = re.compile(r"(?:这个|那个|这只|那只|这|那)\s*([\u4e00-\u9fa5A-Za-z]{1,8})")
#: 名词后面常跟的动词/助词。截断它们，"箱子能开" → "箱子"。
_NOUN_STOP = re.compile(r"[，,。；;！!？?\s]|能|可以|会|要|是|的|打开|开|按|用|再|就")

#: 动作：按 X 键 / 按 X / 点击 / 点一下
_KEY_RE = re.compile(r"按\s*([A-Za-z]|[0-9]|空格|回车|左键|右键|鼠标左键|鼠标右键)")
_CLICK_RE = re.compile(r"(?:点击|点一下|单击|双击)")

#: 前提：有交互提示 / 看到 A框 / 走近
_PROMPT_RE = re.compile(r"(?:有|出现|看到)(?:了)?(交互提示|提示|a框|名字标签|标签)")
_NEAR_RE = re.compile(r"(?:走近|靠近|走到跟前|到跟前)")

#: 成功：箱盖打开 / 消失 / 变成 X
_SUCCESS_RE = re.compile(r"(?:打开后的?|打开以后|之后出现)(?:箱盖|盖子|盖)|(?:箱盖|盖子)打开|消失了?|没了")

_KEY_ALIASES = {"空格": "space", "回车": "enter", "左键": "left", "右键": "right",
                "鼠标左键": "left", "鼠标右键": "right"}


def _now() -> float:
    return time.time()


def looks_like_teaching(text: str) -> bool:
    """这句话是在教东西，还是在聊天？

    只有"指代 + 对象/动作"同时出现才算。宁可漏教（交给模型追问一句），
    也不要把闲聊当成规则存下来 —— 存错一条规则，之后每次路过都会动手。
    """
    t = str(text or "").strip()
    if not t or len(t) > 40:
        return False
    if not any(h in t for h in _TEACH_HINTS):
        return False
    return bool(_COPULA.search(t) or _PRONOUN.search(t) or _KEY_RE.search(t)
                or "交互提示" in t)


# ===========================================================================
# 规则
# ===========================================================================

@dataclass
class Rule:
    """一条教学规则。`game` 是 profile id —— 跨游戏隔离就靠它。"""

    target: str = ""
    action: dict = field(default_factory=dict)
    when: str = ""
    success: str = ""
    tpl: str = ""
    text: str = ""
    game: str = ""
    id: str = ""
    status: str = STATUS_DRAFT
    version: int = 1
    samples: list[dict] = field(default_factory=list)   # [{"path": ..., "rect": [...]}]
    evidence: list[dict] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0

    def key(self) -> tuple:
        """内容指纹：重复确认同一次教学，不该多存一份。"""
        return (self.target, self.when, json.dumps(self.action, sort_keys=True,
                                                  ensure_ascii=False), self.success)

    def describe(self) -> str:
        act = self.action.get("key") or self.action.get("op", "")
        when = f"有{self.when}时" if self.when else "看到就"
        succ = f"，{self.success}算成功" if self.success else ""
        return f"看到{self.target} → {when}{act}{succ}"

    def to_dict(self) -> dict:
        return {"id": self.id, "game": self.game, "target": self.target,
                "action": dict(self.action), "when": self.when,
                "success": self.success, "tpl": self.tpl, "text": self.text,
                "status": self.status, "version": self.version,
                "samples": [dict(s) for s in self.samples],
                "created_at": self.created_at, "updated_at": self.updated_at,
                "describe": self.describe()}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Rule":
        d = d or {}
        return cls(target=str(d.get("target") or ""),
                   action=dict(d.get("action") or {}),
                   when=str(d.get("when") or ""),
                   success=str(d.get("success") or ""),
                   tpl=str(d.get("tpl") or ""), text=str(d.get("text") or ""),
                   game=str(d.get("game") or ""), id=str(d.get("id") or ""),
                   status=str(d.get("status") or STATUS_DRAFT),
                   version=int(d.get("version") or 1),
                   samples=[dict(s) for s in (d.get("samples") or ())],
                   created_at=float(d.get("created_at") or 0.0),
                   updated_at=float(d.get("updated_at") or 0.0))


def make_rule_id(game: str, target: str, action: dict) -> str:
    raw = f"{game}|{target}|{json.dumps(action, sort_keys=True, ensure_ascii=False)}"
    return "r_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


# ===========================================================================
# 存盘：一规则一文件，按游戏分目录
# ===========================================================================

class RuleStore:
    """规则文件在 `profiles/<id>/teaching/`。**换游戏就是换目录**，不靠字段过滤。"""

    def __init__(self, profile: Any) -> None:
        self.profile = profile
        self.game = str(getattr(profile, "id", "") or "")
        self.dir = Path(profile.root) / "teaching"

    def path(self, rid: str) -> Path:
        return self.dir / f"{rid}.json"

    def _read(self, rid: str) -> dict | None:
        p = self.path(rid)
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            log.warning("教学规则读不出来，跳过: %s", p, exc_info=True)
            return None

    def get(self, rid: str) -> Rule | None:
        d = self._read(rid)
        if d is None:
            return None
        rule = Rule.from_dict(d.get("rule"))
        rule.evidence = [dict(e) for e in (d.get("evidence") or ())]
        return rule

    def load_all(self) -> list[Rule]:
        if not self.dir.is_dir():
            return []
        out: list[Rule] = []
        for p in sorted(self.dir.glob("r_*.json")):
            r = self.get(p.stem)
            if r is not None:
                out.append(r)
        return out

    def save(self, rule: Rule) -> Rule:
        """存盘。内容变了 → 版本 +1 并退回待验证；内容没变 → 只合并证据。"""
        rule.game = self.game
        rule.id = rule.id or make_rule_id(self.game, rule.target, rule.action)
        rule.updated_at = _now()
        rule.created_at = rule.created_at or rule.updated_at

        old = self._read(rule.id)
        history: list[dict] = list((old or {}).get("history") or ())
        if old is not None:
            prev = Rule.from_dict(old.get("rule"))
            if prev.key() != rule.key():
                history.append(prev.to_dict())
                rule.version = max(prev.version + 1, rule.version + 1)
                rule.status = STATUS_PENDING      # 改过就得重新验
                rule.evidence = []
            else:
                rule.version = prev.version
                rule.created_at = prev.created_at
                rule.evidence = [dict(e) for e in (old.get("evidence") or ())] + \
                    [e for e in rule.evidence if e not in (old.get("evidence") or ())]
        self.dir.mkdir(parents=True, exist_ok=True)
        body = {"game": self.game, "rule": rule.to_dict(), "history": history,
                "evidence": rule.evidence}
        p = self.path(rule.id)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return rule

    def add_evidence(self, rule: Rule, record: dict) -> Rule:
        rule.evidence.append({"at": _now(), **record})
        self.dir.mkdir(parents=True, exist_ok=True)
        old = self._read(rule.id) or {"game": self.game, "rule": rule.to_dict(),
                                      "history": []}
        old["evidence"] = rule.evidence
        old["rule"] = rule.to_dict()
        p = self.path(rule.id)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return rule

    def undo(self, rid: str) -> Rule | None:
        """撤销上一次教学。

        有历史版本 → 恢复上一版并退回待验证；只有一版 → 这条教学本来就没有
        "上一版"，撤销的含义就是**撤回这次教学**（删掉），而不是假装成功。
        """
        d = self._read(rid)
        if not d:
            return None
        history = list(d.get("history") or ())
        if not history:
            removed = Rule.from_dict(d.get("rule"))
            removed.status = STATUS_DRAFT
            self.remove(rid)
            return removed
        prev = Rule.from_dict(history.pop())
        prev.status = STATUS_PENDING
        prev.version = int(d["rule"].get("version") or 1) + 1
        prev.evidence = []
        prev.updated_at = _now()
        body = {"game": self.game, "rule": prev.to_dict(), "history": history,
                "evidence": []}
        p = self.path(rid)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return prev

    def remove(self, rid: str) -> bool:
        p = self.path(rid)
        if not p.is_file():
            return False
        p.unlink()
        return True


# ===========================================================================
# 从一句话里拆出"见到什么 / 何时动手 / 做什么 / 怎样算成功"
# ===========================================================================

def parse_instruction(text: str) -> dict:
    """纯函数：一句话 → 规则字段 + 还缺什么。"""
    raw = str(text or "")
    t = raw.strip()

    target = ""
    m = _COPULA.search(t) or _PRONOUN.search(t)
    if m:
        # "那个是宝箱" → 宝箱；"这个箱子能开" → 箱子（在动词前截断）
        target = _NOUN_STOP.split(m.group(1))[0]
        target = re.sub(r"^(?:个|只|块|扇)", "", target)

    action: dict = {}
    km = _KEY_RE.search(t)
    if km:
        key = km.group(1)
        key = _KEY_ALIASES.get(key, key.lower())
        action = {"op": "key_tap", "key": key}
    elif _CLICK_RE.search(t):
        action = {"op": "mouse_click", "button": "left"}

    when = ""
    pm = _PROMPT_RE.search(t)
    if pm:
        when = pm.group(1).upper() if pm.group(1).lower() == "a框" else pm.group(1)
    elif _NEAR_RE.search(t):
        when = "走近"

    success = ""
    sm = _SUCCESS_RE.search(t)
    if sm:
        success = sm.group(0)

    missing: list[str] = []
    ask = ""
    if not target:
        missing.append("target")
        ask = "你说的是哪个东西？指一下画面上的它，或者说出名字。"
    elif not action:
        missing.append("action")
        ask = f"看到{target}以后要按什么？按哪个键，还是点它？"
    elif not success:
        missing.append("success")
        ask = f"按下去之后，怎样算{target}真的开了？"

    return {"text": raw, "target": target, "action": action, "when": when,
            "success": success, "missing": missing, "ask": ask}


# ===========================================================================
# 一堂课：绑定"刚才"、指认、确认
# ===========================================================================

class LessonSession:
    """一次教学的会话。可以跨对话轮次补充，完成前不参与游戏决策。"""

    def __init__(self, store: RuleStore, *, clock: Callable[[], float] = _now) -> None:
        self.store = store
        self.clock = clock
        self.draft: Rule | None = None
        self.spoken_at: float = 0.0
        self.candidates: list[dict] = []
        self.need_point = False
        self.ask = ""

    # ---------------- 开场 ----------------

    def open(self, text: str, *, spoken_at: float | None = None,
             frames: Iterable[dict] | None = None) -> dict:
        """记录话语与画面引用。`spoken_at` 是**开口时间**，不是转写到达时间。"""
        spoken_at = self.clock() if spoken_at is None else float(spoken_at)
        parsed = parse_instruction(text)
        rule = Rule(target=parsed["target"], action=dict(parsed["action"]),
                    when=parsed["when"], success=parsed["success"],
                    text=parsed["text"], game=self.store.game,
                    status=STATUS_DRAFT, created_at=self.clock())
        rule.id = make_rule_id(self.store.game, rule.target, rule.action) if rule.target else ""

        self.draft = rule
        self.spoken_at = spoken_at
        self.candidates = self._pick_frames(frames or (), spoken_at)
        self.need_point = not self.candidates
        self.ask = parsed["ask"]
        if self.need_point and not self.ask:
            self.ask = (f"刚才画面上没有{rule.target or '它'}。下次它出现时，"
                        "指一下它，我就能记住。")

        return {"ok": True, "draft": rule.to_dict(), "candidates": self.candidates,
                "need_point": self.need_point, "missing": parsed["missing"],
                "ask": self.ask, "spoken_at": spoken_at}

    def _pick_frames(self, frames: Iterable[dict], spoken_at: float) -> list[dict]:
        """取开口时间之前 LOOKBACK_S 内的画面，最近的在前面。

        只往回看不往后看：语音转写晚到几秒时，"开口那一刻"的画面可能已经
        过去了，而**之后**的画面不是玩家说"刚才"时看到的。
        """
        out: list[dict] = []
        for f in frames:
            try:
                ts = float(f.get("ts") or 0.0)
            except (TypeError, ValueError):
                continue
            if spoken_at - LOOKBACK_S <= ts <= spoken_at + 1.0:
                out.append({"path": str(f.get("path") or ""), "ts": ts,
                            "age_s": round(spoken_at - ts, 1)})
        out.sort(key=lambda f: abs(f["age_s"]))
        return out

    # ---------------- 指认 ----------------

    def point(self, rect: list[int], *, frame_path: str = "") -> dict:
        """玩家在截图上点一下（或框一块）。样本复制进本游戏的教学目录。"""
        if self.draft is None:
            return {"ok": False, "error": "还没有在教的东西"}
        path = frame_path or (self.candidates[0]["path"] if self.candidates else "")
        if not path or not Path(path).is_file():
            return {"ok": False, "error": "找不到那张画面，请下次它出现时再指一次"}

        rid = self.draft.id or make_rule_id(self.store.game, self.draft.target,
                                            self.draft.action)
        self.draft.id = rid
        dest_dir = self.store.dir / rid
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"sample{len(self.draft.samples) + 1}.png"
        try:
            self._crop(path, rect, dest)
        except Exception as e:  # noqa: BLE001
            log.exception("样本裁剪失败")
            return {"ok": False, "error": f"裁剪样本失败：{e}"}

        self.draft.samples.append({"path": str(dest), "rect": [int(v) for v in rect],
                                   "source": str(path)})
        self.draft.tpl = dest.name
        self.need_point = False
        return {"ok": True, "samples": [dict(s) for s in self.draft.samples],
                "tpl": self.draft.tpl}

    @staticmethod
    def _crop(src: str, rect: list[int], dest: Path) -> None:
        import cv2
        import numpy as np

        img = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("读不出画面")
        x, y, w, h = (int(v) for v in rect)
        x, y = max(0, x), max(0, y)
        sub = img[y:y + max(1, h), x:x + max(1, w)]
        if sub.size == 0:
            raise ValueError("选区是空的")
        ok, buf = cv2.imencode(".png", sub)
        if not ok:
            raise ValueError("编码失败")
        buf.tofile(str(dest))

    # ---------------- 确认 ----------------

    def confirm(self) -> dict:
        """保存为待验证规则。同一句话确认两次只存一份。"""
        if self.draft is None:
            return {"ok": False, "error": "还没有在教的东西"}
        missing = []
        if not self.draft.target:
            missing.append("target")
        if not self.draft.action:
            missing.append("action")
        if not self.draft.success:
            missing.append("success")
        if missing:
            return {"ok": False, "missing": missing,
                    "error": "还差一项：" + "、".join(
                        {"target": "教的是哪个东西", "action": "要按什么",
                         "success": "怎样算成功"}[m] for m in missing)}
        if not self.draft.samples and not self.draft.tpl:
            return {"ok": False, "missing": ["sample"],
                    "error": f"还没有{self.draft.target}的画面样本，先指一下它"}

        self.draft.status = STATUS_PENDING
        saved = self.store.save(self.draft)
        self.draft = saved
        return {"ok": True, "rule": saved.to_dict(),
                "message": f"记住了：{saved.describe()}。下次遇到就试一次，"
                           "看到成功标志才算数。"}


# ===========================================================================
# 试用与复核
# ===========================================================================

class LessonRuntime:
    """在正常运行里试用一条规则，并从后续画面复核结果。

    三个"不许"：
      - 前提不满足**不许**动手（"有交互提示再按 E" → 没有提示就不按）；
      - 同一件物体**只试一次**（它一直留在画面里，不该被连按十次）；
      - 看不到成功标志**不许**当成成功（只记"这次没验成"，状态不变）。
    """

    def __init__(self, rule: Rule, store: RuleStore | None = None, *,
                 find: Callable[[Any], list[dict]] | None = None,
                 success: Callable[[Any], bool] | None = None,
                 executor: Any = None, max_wait_frames: int = WAIT_FRAMES) -> None:
        self.rule = rule
        self.store = store
        self.find = find
        self.success = success
        self.executor = executor
        self.max_wait_frames = int(max_wait_frames)
        self.halted = False
        self._attempted: list[tuple[int, int]] = []
        self._waiting: dict | None = None
        self._waited = 0
        self.events: list[dict] = []

    def halt(self) -> None:
        """「现在停」优先于一切教学动作 —— 草稿和规则都保留。"""
        self.halted = True

    def _event(self, name: str, **detail) -> dict:
        e = {"event": name, "rule": self.rule.id, **detail}
        self.events.append(e)
        return e

    def on_scene(self, scene: Any, frame: Any = None) -> list[dict]:
        if self.halted:
            return []

        # 1) 正在等结果：先看成功标志，再判"没效果"
        if self._waiting is not None:
            self._waited += 1
            if self.success is not None and self.success(scene):
                self._finish("success", "看到成功标志")
                return [self.events[-1]]
            if self._waited >= self.max_wait_frames:
                self._finish("no_effect", f"{self._waited} 帧内没看到成功标志")
                return [self.events[-1]]
            return []

        if self.find is None:
            return []
        boxes = [b for b in (self.find(frame) or ()) if b]
        if not boxes:
            return []
        if len(boxes) > 1:
            # 两个长得一样的东西：不猜，重新观察（猜错就是开错箱子）
            return [self._event("ambiguous", count=len(boxes))]

        box = boxes[0]
        cx = int(box.get("x", 0) + box.get("w", 0) / 2)
        cy = int(box.get("y", 0) + box.get("h", 0) / 2)
        if any(abs(cx - ax) <= SAME_TARGET_PX and abs(cy - ay) <= SAME_TARGET_PX
               for ax, ay in self._attempted):
            return []                      # 这件已经试过了，别连按
        if not self._prompt_ready(scene):
            return [self._event("waiting_prompt", box=[cx, cy])]

        self._attempted.append((cx, cy))
        self._waiting = {"box": [cx, cy]}
        self._waited = 0
        cmd = dict(self.rule.action)
        if cmd.get("op") == "mouse_click" and cmd.get("x") is None:
            cmd.update({"x": cx, "y": cy})
        if self.executor is not None:
            from .protocol import Command
            try:
                ok = self.executor.execute(Command(**cmd))
            except Exception:  # noqa: BLE001
                log.exception("教学动作发送失败")
                ok = False
            if ok is False:
                # 发不出去 = 这次没试成，别假装成功
                self._finish("send_failed", "执行器拒绝了这条命令")
                return [self.events[-1]]
        return [self._event("action_sent", action=cmd)]

    def _prompt_ready(self, scene: Any) -> bool:
        """规则要求"有交互提示"时，画面里必须真有提示。"""
        if "提示" not in self.rule.when:
            return True
        return bool(getattr(scene, "aframe", None) or getattr(scene, "ground_labels", None))

    def _finish(self, result: str, why: str) -> None:
        self._waiting = None
        record = {"result": result, "why": why, "rule_version": self.rule.version}
        if result == "success":
            self.rule.status = STATUS_VERIFIED
        if self.store is not None:
            self.store.add_evidence(self.rule, record)
        self._event(result, why=why)

    def snapshot(self) -> dict:
        return {"rule": self.rule.id, "describe": self.rule.describe(),
                "status": self.rule.status, "halted": self.halted,
                "attempted": len(self._attempted),
                "waiting": self._waiting is not None}


# ===========================================================================
# 门面：页面和对话共用同一课
# ===========================================================================

class LessonDesk:
    """一台机器上"正在教的那一课"+ 已保存规则。

    为什么要有这一层：对话（打字/语音）和页面上的点击必须落在**同一课**上，
    否则玩家在页面上点了箱子，对话里却说"还没指认"。
    """

    def __init__(self, profile: Any, *, clock: Callable[[], float] = _now) -> None:
        self.profile = profile
        self.store = RuleStore(profile)
        self.session: LessonSession | None = None
        self.runtimes: dict[str, LessonRuntime] = {}
        self.clock = clock

    # ---------------- 教学 ----------------

    def start(self, text: str, *, spoken_at: float | None = None,
              frames: Iterable[dict] | None = None) -> dict:
        sess = LessonSession(self.store, clock=self.clock)
        out = sess.open(text, spoken_at=spoken_at, frames=frames or ())
        self.session = sess
        return out

    def point(self, rect: list[int], *, frame_path: str = "") -> dict:
        if self.session is None:
            return {"ok": False, "error": "还没有在教的东西"}
        return self.session.point(rect, frame_path=frame_path)

    def confirm(self) -> dict:
        if self.session is None:
            return {"ok": False, "error": "还没有在教的东西"}
        out = self.session.confirm()
        if out.get("ok"):
            self.session = None
        return out

    def cancel(self) -> None:
        self.session = None

    def draft(self) -> dict | None:
        return self.session.draft.to_dict() if self.session and self.session.draft else None

    # ---------------- 规则 ----------------

    def rules(self) -> list[dict]:
        return [r.to_dict() for r in self.store.load_all()]

    def undo(self, rid: str) -> dict:
        back = self.store.undo(rid)
        if back is None:
            return {"ok": False, "error": "没有这条教学"}
        self.runtimes.pop(rid, None)
        return {"ok": True, "rule": back.to_dict(),
                "message": f"撤回了「{back.target}」那条，回到上一版（待验证）。"}

    # ---------------- 运行时 ----------------

    def arm(self, rid: str, runtime: LessonRuntime) -> None:
        self.runtimes[rid] = runtime

    @staticmethod
    def _default_finder(rule: Rule) -> Callable[[Any], list[dict]]:
        """Build an OpenCV template matcher from the rule's saved crop samples."""
        tpl_paths: list[Path] = []
        if rule.tpl:
            tpl_paths.append(Path(rule.tpl))
        for s in rule.samples:
            sp = s.get("path")
            if sp:
                tpl_paths.append(Path(sp))

        def _find(frame: Any) -> list[dict]:
            if frame is None:
                return []
            try:
                import cv2
                import numpy as np
            except ImportError:
                return []
            if not isinstance(frame, np.ndarray) or frame.ndim < 2:
                return []
            fh, fw = frame.shape[:2]
            hits: list[dict] = []
            for tp in tpl_paths:
                if not tp.is_file():
                    continue
                tpl = cv2.imdecode(np.fromfile(str(tp), dtype=np.uint8), cv2.IMREAD_COLOR)
                if tpl is None:
                    continue
                th, tw = tpl.shape[:2]
                if th <= 0 or tw <= 0 or th > fh or tw > fw:
                    continue
                res = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val >= 0.80:
                    hits.append({"x": int(max_loc[0]), "y": int(max_loc[1]), "w": int(tw), "h": int(th), "score": float(max_val)})
                    break
            return hits

        return _find

    @staticmethod
    def _default_success(rule: Rule, finder: Callable[[Any], list[dict]]) -> Callable[[Any], bool]:
        """Default verifier: succeeds when target disappears or expected ground/state cue changes."""
        want_gone = any(w in (rule.success or "") for w in ("消失", "没了", "打开", "盖"))
        last_frame: list[Any] = [None]

        def _check(scene: Any) -> bool:
            if want_gone and last_frame[0] is not None:
                return len(finder(last_frame[0])) == 0
            if getattr(scene, "ground_labels", None):
                return True
            return False

        _check._frame_ref = last_frame  # type: ignore[attr-defined]
        return _check

    def ensure_armed(self, executor: Any = None) -> int:
        """Auto-arm all `pending` rules in RuleStore that are not yet armed in `self.runtimes`."""
        armed = 0
        for rule in self.store.load_all():
            if rule.status != STATUS_PENDING:
                continue
            if rule.id in self.runtimes:
                continue
            finder = self._default_finder(rule)
            verifier = self._default_success(rule, finder)
            self.runtimes[rule.id] = LessonRuntime(
                rule,
                self.store,
                find=finder,
                success=verifier,
                executor=executor,
            )
            armed += 1
        return armed

    def on_scene(self, scene: Any, frame: Any = None, *, executor: Any = None) -> list[dict]:
        """Feed live `(scene, frame)` into all armed LessonRuntimes so pending rules get verified."""
        self.ensure_armed(executor=executor)
        events: list[dict] = []
        for rt in list(self.runtimes.values()):
            if rt.halted:
                continue
            frame_ref = getattr(rt.success, "_frame_ref", None)
            if isinstance(frame_ref, list) and frame_ref:
                frame_ref[0] = frame
            if executor is not None and rt.executor is None:
                rt.executor = executor
            evs = rt.on_scene(scene, frame)
            if evs:
                events.extend(evs)
        return events

    def halt(self) -> None:
        """「现在停」：所有规则停手。草稿与已保存规则都保留。"""
        for rt in self.runtimes.values():
            rt.halt()

    def snapshot(self) -> dict:
        d = self.draft()
        return {"teaching": bool(d), "draft": d,
                "rules": self.rules(),
                "runtime": [rt.snapshot() for rt in self.runtimes.values()]}
