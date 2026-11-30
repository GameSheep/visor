"""卡死判定：同一个可见目标反复点、画面却没有推进时，把这条路封死并给出替代路径。

为什么必须单独一层：OCR 每帧给同一个按钮不同的编号和中心坐标，按「动作 JSON」判重
永远判不出来——16:23 那次同一个「搜索（/或ctrl+/）」被点了 12 次，每次 id 和坐标都
不一样，所以旧的重试计数每次都被重置成 1。

判定用的是两件人眼直接能看到的事：
1. **目标文字**（不是 id、不是坐标）：同一个标签点第二次就该警觉，第三次必须拒绝；
2. **有没有推进**（条目数、交付文件、网址、剪贴板），加上对比前后两帧 OCR 的重合度，
   用来告诉模型「画面 96% 相同，没有出现输入框」——而不是让它继续猜。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re

#: 同一个可见目标做两次没有推进就封路：一个按钮点两下都没反应，第三下不会不一样。
MAX_SAME_TARGET = 2
#: 连续这么多步没有任何领域推进（条目/交付/网址/剪贴板都没动），就收工别空转。
MAX_NO_PROGRESS = 6
#: 三条路都封了还在试，说明这个现场做不了，直接停。
MAX_DEAD_TARGETS = 3

#: 可以「封死」的动作类别。collect/paste 是推进类，不参与。
_SEALABLE = ("click:", "type:", "key:", "find:", "open:", "switch:")

_WORD = re.compile(r"[\W_]+", re.UNICODE)
_SHORTCUT = re.compile(r"(?<![a-z])(ctrl|alt|shift)\s*\+\s*([a-z0-9/.,;'\[\]])(?![a-z0-9])", re.I)
_BARE_SLASH = re.compile(r"[（(]\s*/\s*(?:或|or)\s*ctrl", re.I)


def norm(text: str) -> str:
    """只留下真正的字：OCR 的标点、空格、全角符号每帧都在抖，不能算变化。"""
    return _WORD.sub("", str(text or "").lower())


@dataclass
class PageDiff:
    """两帧 OCR 的对比结果。"""

    similarity: float = 1.0
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        """算「画面真的变了」：重合度掉下去，或者冒出好几行新内容。"""
        return self.similarity < 0.82 or len(self.added) >= 4

    def describe(self) -> str:
        if not self.added and not self.removed:
            return f"画面与上一步 {self.similarity:.0%} 相同"
        bits = []
        if self.added:
            bits.append("新增 " + "、".join(x[:18] for x in self.added[:3]))
        if self.removed:
            bits.append("消失 " + "、".join(x[:18] for x in self.removed[:2]))
        return f"画面变化 {1 - self.similarity:.0%}（{'；'.join(bits)}）"


def compare(before: list[str], after: list[str], *, limit: int = 4) -> PageDiff:
    """对比前后两帧 OCR 文本，返回重合度与新增/消失的行。"""
    left = {norm(t) for t in before if len(norm(t)) >= 2}
    right = {norm(t) for t in after if len(norm(t)) >= 2}
    union = left | right
    if not union:
        return PageDiff(1.0)
    shared = len(left & right)
    added_norm = right - left
    removed_norm = left - right
    added = []
    for text in after:
        key = norm(text)
        if key in added_norm and len(key) >= 3 and text.strip() and text not in added:
            added.append(str(text).strip())
        if len(added) >= limit:
            break
    removed = []
    for text in before:
        key = norm(text)
        if key in removed_norm and len(key) >= 3 and text.strip() and text not in removed:
            removed.append(str(text).strip())
        if len(removed) >= limit:
            break
    return PageDiff(shared / len(union), added, removed)


def shortcuts(texts: list[str]) -> list[str]:
    """从页面文字里认出快捷键提示，例如「搜索（/或ctrl+/）」→ CTRL+/。

    这类提示贴在界面上就是给用户看的，模型却常常只看见「搜索」两个字，
    于是把入口当按钮反复点。把它单独列出来，模型才知道还有键盘这条路。
    """
    found: list[str] = []
    for text in texts:
        raw = str(text or "")
        for match in _SHORTCUT.finditer(raw):
            keys = f"{match.group(1).upper()}+{match.group(2).upper()}"
            if keys not in found:
                found.append(keys)
        if _BARE_SLASH.search(raw) and "/" not in found:
            found.append("/")
    return found


def _label_of(act: dict, elements) -> str:
    eid = act.get("id")
    for el in elements or ():
        if el and el[0] == eid:
            return str(el[1])
    return f"#{eid}"


def target_of(act: dict, elements=()) -> str:
    """动作的语义指纹：点击按「看到的那行字」算，不按 id 和坐标算。

    同一个标签在不同帧里的 id 和中心坐标都会变（OCR 框合并宽度不同），
    只有文字是稳定的。
    """
    op = str(act.get("op") or "")
    if op == "click_text":
        return "click:" + (norm(_label_of(act, elements)) or f"#{act.get('id')}")
    if op == "type_text":
        return "type:" + norm(str(act.get("text") or ""))[:40]
    if op == "hotkey":
        return "key:" + "+".join(str(k).upper() for k in (act.get("keys") or []))
    if op == "read_page":
        return "key:CTRL+C"
    if op == "find_tab":
        return "find:" + norm(str(act.get("keyword") or ""))
    if op == "open_site":
        return "open:" + norm(str(act.get("url") or ""))
    if op == "switch_window":
        return "switch:" + norm(str(act.get("target") or ""))
    return op or "unknown"


@dataclass
class Judgment:
    """一步动作之后的判定结论。"""

    note: str = ""
    dead: str = ""          # 非空表示这一步把某条路封了
    stop: bool = False
    attempts: int = 0


class StallGuard:
    """按「目标 + 是否推进」判卡死，把重复无效动作在底层掐掉。"""

    def __init__(self, *, max_same: int = MAX_SAME_TARGET,
                 max_no_progress: int = MAX_NO_PROGRESS):
        self.max_same = max_same
        self.max_no_progress = max_no_progress
        self._attempts: Counter[str] = Counter()
        self._dead: dict[str, int] = {}      # 目标 → 试了几次才封的
        self._names: dict[str, str] = {}     # 目标 → 屏幕上原本那行字（给日志看）
        self._refused: Counter[str] = Counter()
        self._no_progress = 0
        self._site = ""

    # ── 现场切换 ───────────────────────────────────────────────
    def bind(self, site: str) -> None:
        """网址变了就是新现场：封过的目标要解开（新页面的「下一页」是新的）。"""
        if site != self._site:
            self._site = site
            self._attempts.clear()
            self._dead.clear()
            self._names.clear()
            self._refused.clear()

    # ── 查询 ─────────────────────────────────────────────────
    @property
    def no_progress(self) -> int:
        return self._no_progress

    @property
    def dead_count(self) -> int:
        return len(self._dead)

    def _read(self, target: str) -> str:
        """日志里要写屏幕上那行字，不能写去标点后的指纹。"""
        kind, _, rest = target.partition(":")
        names = {"click": "点击", "type": "输入", "key": "按键", "find": "找标签页",
                 "open": "打开网址", "switch": "切窗口"}
        return f"{names.get(kind, kind)}「{self._names.get(target, rest)[:24]}」"

    def dead_reason(self, target: str) -> str:
        tries = self._dead.get(target)
        if not tries:
            return ""
        return f"{self._read(target)}试了 {tries} 次都没推进，这条路封了，不再执行"

    def dead_labels(self) -> list[str]:
        return [f"{self._read(t)}（{n} 次）" for t, n in self._dead.items()]

    # ── 判定 ─────────────────────────────────────────────────
    def judge(self, target: str, *, progress: bool, diff: PageDiff | None = None,
              hint: str = "", label: str = "") -> Judgment:
        """登记一步的结果。`progress` 是这个动作有没有带来真实推进。"""
        if not target:
            return Judgment()
        if label:
            self._names.setdefault(target, label)
        name = self._read(target)
        if progress:
            # 这个目标确实推进了，它自己的计数清零（分页按钮可以一直用），
            # 但别的已封目标不解封——否则「读一次剪贴板」就能把死路重新打开。
            self._attempts.pop(target, None)
            self._dead.pop(target, None)
            self._refused.pop(target, None)
            self._no_progress = 0
            return Judgment(note=f"{name}生效：{diff.describe() if diff else '有进展'}")

        self._no_progress += 1
        if diff is not None and diff.similarity < 0.55:
            # 画面被换掉一大半：这个动作确实生效了，只是还没能推进验收条件
            # （站内 SPA 换页常常不改网址）。不能把它算成「点了没反应」。
            self._attempts.pop(target, None)
        if target.startswith(_SEALABLE):
            self._attempts[target] += 1
        attempts = self._attempts.get(target, 0)
        seen = diff.describe() if diff else "画面没有可用变化"
        note = f"{name}第 {attempts or 1} 次没有推进：{seen}"
        dead = ""
        if target.startswith(_SEALABLE) and attempts >= self.max_same:
            self._dead[target] = attempts
            dead = self.dead_reason(target)
            self._attempts.pop(target, None)   # 交给 _dead 记，别两边各算一次
            note = dead + _advice(target, hint)
        stop = self._no_progress >= self.max_no_progress or self.dead_count >= MAX_DEAD_TARGETS
        return Judgment(note=note, dead=dead, stop=stop, attempts=attempts)

    def refusal(self, target: str, hint: str = "") -> tuple[str, bool]:
        """已被封死的目标又被选中：拒绝执行；第二次仍选它就直接收工。"""
        self._refused[target] += 1
        note = (self.dead_reason(target) or f"{self._read(target)}已封") + _advice(target, hint)
        if self._refused[target] >= 2:
            note += "（同一个入口第二次被选中，停止，不再空转）"
            return note, True
        return note, False


def _advice(target: str, hint: str) -> str:
    """封路时给一条能立刻照做的替代做法。"""
    kind = target.partition(":")[0]
    if kind == "click":
        if hint:
            keys = [k for k in hint.split("+") if k]
            if keys == ["/"]:
                return '。改用 hotkey {"op":"hotkey","keys":["/"]} 或直接 type_text 把关键词送进已聚焦的输入框'
            payload = ",".join(f'"{k}"' for k in keys)
            return f'。页面上写着快捷键 {hint}，改用 hotkey {{"op":"hotkey","keys":[{payload}]}}'
        return ("。换一条路：点同一区域里别的元素（图标/输入框），"
                "或用 hotkey 走键盘，不要再用同一个标签文字")
    if kind == "find":
        return "。改用 open_site 带上完整网址，不要再按关键词找"
    if kind == "open":
        return "。改用 find_tab 切到已开的标签，或先 switch_window"
    if kind == "type":
        return "。先确认输入框真的有焦点：点一次输入框，再输入"
    if kind == "key":
        return "。这个键没起作用：改用 click_text 进到目标区域，或先切页再读"
    if kind == "switch":
        return "。确认窗口标题里真的含有这个名字，或改用 find_tab 按站点找"
    return ""
