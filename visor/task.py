"""一句话 → 本次任务单；以及"按结算计数、到数就停"的执行器。

## 为什么需要这一层

玩家说「刷三局 K7，只捡金色，第三局打完就停」，现有指令匹配只会因为句子里
出现了 K7 而选中「刷 K7」这个玩法 —— 局数、拾取限制、停止条件全丢。对玩家
来说最糟的不是没听懂，而是**只听懂一部分却显示匹配成功**：他会以为整句话都
生效了，然后看着它捡了不该捡的东西、或者刷到天亮。

所以这里把一句话拆成两件事，分别负责：

1. **玩法**：复用 `groups.route`，认「刷 K7」是哪一组步骤。
2. **本次约束**：`TaskSpec` —— 地图 / 局数 / 拾取规则 / 停止条件 / 原话。

约束只对本次任务生效。玩家明确说「以后都这样」才写进默认偏好；这一版只记
「上次那套」，供「照上次再刷两把」复用（`last_task.json`）。

## 一句话里的每一项都要有去向

| 玩家说法 | 执行含义 |
| --- | --- |
| 去 K7 刷三把 | 地图 K7；完成 3 局 |
| 只捡金色 | 本次任务排除其他颜色（`PickupRule.only`） |
| 金色优先，其他也捡 | 排序靠前，但其他颜色仍可捡（`priority`） |
| 打完这把就停 | 本局结算后停，不点「再次挑战」 |
| 现在停 | 立刻停，不再发后续动作 |
| 照上次那套，再刷两把 | 复用上次的玩法与拾取，局数改成 2 |

遇到「只捡值钱的」这种还没有定义的要求，**不猜也不开跑**：把已明确的地图和
局数留在 `TaskSpec` 里，只追问「值钱」这一项。
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: 颜色词 → 引擎里的颜色名（Pillar.color）。长的在前：先认「金色」再认「金」。
_COLOR_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gold", ("金色", "黄金", "金", "黄色", "黄", "gold")),
    ("pink", ("粉紫色", "粉红色", "粉色", "粉", "紫色", "紫", "pink")),
    ("red", ("红色", "红", "red")),
    ("white", ("白色", "白", "white")),
)
_COLOR_NAMES = {"gold": "金色", "pink": "粉色", "red": "红色", "white": "白色"}

#: 还没有对应定义的说法。出现这些词又没给颜色时，只追问这一项。
_VAGUE = ("值钱", "值钱货", "好东西", "贵", "稀有", "高级", "好货")

#: 局数：阿拉伯数字或中文数字 + 量词。「三把」「三局」「三次」等价。
_CN_NUM = {"零": 0, "一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_ROUND_RE = re.compile(r"(\d+|[零一二两三四五六七八九十]+)\s*(?:把|局|次|轮|趟)")

#: 立刻停。这些是"别等了"，必须在下一帧之前生效。
_NOW_STOP = ("现在停", "立刻停", "马上停", "立即停", "现在就停", "马上停下")

#: 本局结算后停。
_AFTER_ROUND = re.compile(
    r"(?:打完|刷完|结束|搞定|收工)(?:这|本)?(?:把|局|次|轮)"
    r"|这(?:把|局|次|轮)(?:打完|刷完|结束)")

_ONLY_RE = re.compile(r"只(?:捡|拾|拿|要|取|收)")
_PRIORITY_RE = re.compile(r"优先")
_ALL_WORDS = ("都捡", "全捡", "啥都捡", "什么颜色都", "不看颜色", "颜色不限", "全都捡")

#: 句子里的地图提示。「K7」「k7」这类直接抄出来；其余靠命中的组名。
#: 不用 `\b`：中文和字母之间没有词边界，「刷三局K7」里 `\bK` 匹配不上。
_MAP_RE = re.compile(r"[kK]\s*(\d+)")

#: 玩法句的动作词。没有它就不当"开跑"处理 —— 「K7 怎么打」是在问问题。
_PLAY_VERBS = ("刷", "打", "跑", "搬砖", "farm", "挂机", "练级", "带图", "开图")


def normalize(text: str) -> str:
    """全角转半角、去空白、小写。保留标点 —— 拆子句时还要用。"""
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.sub(r"[\s\u3000]+", "", s)


def _number(raw: str) -> int | None:
    if raw.isdigit():
        return int(raw)
    if raw.startswith("十"):
        return 10 + sum(_CN_NUM.get(c, 0) for c in raw[1:])
    val = sum(_CN_NUM.get(c, 0) for c in raw)
    return val or None


def colors_in(text: str) -> tuple[str, ...]:
    """一句话里提到的颜色（按出现顺序去重）。"""
    found: list[tuple[int, str]] = []
    for name, words in _COLOR_WORDS:
        for w in words:
            i = text.find(w)
            if i >= 0:
                found.append((i, name))
                break
    out: list[str] = []
    for _, name in sorted(found):
        if name not in out:
            out.append(name)
    return tuple(out)


@dataclass(frozen=True)
class PickupRule:
    """本次任务的拾取规则。

    `only` 和 `priority` 是两件事，不能混：「只捡金色」要在**选目标之前**就把
    其他颜色排除掉（画面里只有粉色时它应该继续走位）；「金色优先」只是排序
    靠前，其他颜色仍然可捡。
    """

    mode: str = "all"                      # all / only / priority
    colors: tuple[str, ...] = ()

    def allows(self, color: str) -> bool:
        if self.mode != "only" or not self.colors:
            return True
        return str(color or "").lower() in self.colors

    def rank(self, color: str) -> int:
        """排序键：0 = 本次任务优先的颜色，1 = 其他。"""
        if self.mode == "priority" and self.colors:
            return 0 if str(color or "").lower() in self.colors else 1
        return 0

    def describe(self) -> str:
        names = "、".join(_COLOR_NAMES.get(c, c) for c in self.colors)
        if self.mode == "only" and names:
            return f"只捡{names}"
        if self.mode == "priority" and names:
            return f"{names}优先，其他也捡"
        return "都捡"

    def to_dict(self) -> dict:
        return {"mode": self.mode, "colors": list(self.colors)}

    @classmethod
    def from_dict(cls, d: dict | None) -> "PickupRule":
        d = d or {}
        return cls(mode=str(d.get("mode") or "all"),
                   colors=tuple(str(c) for c in (d.get("colors") or ())))


@dataclass
class TaskSpec:
    """本次任务：玩法 + 约束。原话也要留着，方便复核漏了什么。"""

    text: str = ""
    group_id: str = ""
    group_name: str = ""
    map: str = ""
    rounds: int | None = None
    pickup: PickupRule = field(default_factory=PickupRule)
    stop: str = ""                  # "" / after_round / now
    unknowns: list[dict] = field(default_factory=list)
    reused: bool = False
    source: str = "text"            # text / voice / button / last

    @property
    def rounds_label(self) -> str:
        return f"{self.rounds} 局" if self.rounds else "局数不限"

    def plan(self) -> str:
        """一行任务说明。玩家一眼能看出它有没有听错。"""
        head = f"刷 {self.map}" if self.map else (self.group_name or "任务")
        bits = [head, f"共 {self.rounds_label}" if self.rounds else "局数不限",
                self.pickup.describe()]
        if self.rounds:
            bits.append(f"第 {self.rounds} 局结算后停")
        elif self.stop == "after_round":
            bits.append("这局结算后停")
        return " · ".join(bits)

    def to_dict(self) -> dict:
        return {"text": self.text, "group_id": self.group_id,
                "group_name": self.group_name, "map": self.map,
                "rounds": self.rounds, "pickup": self.pickup.to_dict(),
                "stop": self.stop, "unknowns": list(self.unknowns),
                "reused": self.reused, "source": self.source,
                "plan": self.plan()}

    @classmethod
    def from_dict(cls, d: dict | None) -> "TaskSpec":
        d = d or {}
        rounds = d.get("rounds")
        return cls(text=str(d.get("text") or ""), group_id=str(d.get("group_id") or ""),
                   group_name=str(d.get("group_name") or ""),
                   map=str(d.get("map") or ""),
                   rounds=int(rounds) if rounds else None,
                   pickup=PickupRule.from_dict(d.get("pickup")),
                   stop=str(d.get("stop") or ""),
                   unknowns=list(d.get("unknowns") or ()),
                   reused=bool(d.get("reused")), source=str(d.get("source") or "text"))


# ===========================================================================
# 解析
# ===========================================================================

def _pickup_rule(t: str) -> tuple[PickupRule | None, list[dict]]:
    """从句子里读出拾取规则。

    返回 `None` 表示**这句话没说**拾取的事 —— 和"明确说都捡"是两回事：
    前者要沿用上次的规则（「照上次那套」），后者要把它改回都捡。
    """
    unknown: list[dict] = []
    colors = colors_in(t)

    if any(w in t for w in _ALL_WORDS):
        return PickupRule("all"), unknown

    if _ONLY_RE.search(t):
        if colors:
            return PickupRule("only", colors), unknown
        vague = next((w for w in _VAGUE if w in t), "")
        if vague:
            unknown.append({
                "what": vague,
                "ask": f"你说的「{vague}」，是指金色掉落吗？",
                "hint": "gold",
            })
            return None, unknown
        return None, unknown

    if _PRIORITY_RE.search(t) and colors:
        return PickupRule("priority", colors), unknown

    return None, unknown


def parse_task(text: str, groups: list[Any], world: Any = None,
               last: TaskSpec | None = None) -> tuple[TaskSpec, Any]:
    """一句话 → (任务单, 路由结果)。认不出玩法时任务单也保留已读到的约束。"""
    from .groups import route as route_groups

    raw = str(text or "")
    t = normalize(raw)
    match = route_groups(raw, groups, world)
    spec = TaskSpec(text=raw, source="text")
    if match.group is not None:
        spec.group_id = match.group.id
        spec.group_name = match.group.name

    # 「照上次那套」：先套用上次的玩法与拾取，本次只改说出口的部分
    if last is not None and any(w in t for w in ("照上次", "跟上次", "上次那套",
                                                 "老样子", "和上次一样", "还是上次")):
        spec.reused = True
        spec.group_id = spec.group_id or last.group_id
        spec.group_name = spec.group_name or last.group_name
        spec.map = last.map
        spec.pickup = last.pickup
        spec.source = "last"

    m = _MAP_RE.search(t)
    if m:
        spec.map = f"K{m.group(1)}"

    # 「照上次那套」时句子里往往没有组名，得按上次记下的组 id 找回来
    if spec.reused and match.group is None and spec.group_id:
        for g in groups:
            if g.id == spec.group_id or g.name == spec.group_name:
                match.group, match.score, match.why = g, 1.0, "照上次那套"
                break

    rm = _ROUND_RE.search(t)
    if rm:
        spec.rounds = _number(rm.group(1))

    rule, spec.unknowns = _pickup_rule(t)
    if rule is not None:
        spec.pickup = rule

    if any(w in t for w in _NOW_STOP):
        spec.stop = "now"
    elif _AFTER_ROUND.search(t):
        spec.stop = "after_round"
    elif spec.rounds:
        # 「第三局结束就停」里的"就停"由局数本身承担；没有局数时才算"这局停"
        spec.stop = ""
    return spec, match


def looks_like_play(text: str, match: Any) -> bool:
    """这句话是不是"开始玩"，而不是在问问题。

    判据是三条同时成立：路由认出了组、句子里有动作词、没有疑问词。
    少一条就不自动开跑 —— 把「K7 怎么打」当成开跑，比不认更糟。
    """
    t = normalize(text)
    if match is None or match.group is None:
        return False
    if any(w in t for w in ("吗", "怎么", "为什么", "为啥", "什么", "多少", "呢", "?", "？")):
        return False
    return any(v in t for v in _PLAY_VERBS) or len(t) <= 12


# ===========================================================================
# 上次那套（跨会话复用）
# ===========================================================================

def last_task_path(profile: Any) -> Path:
    return Path(profile.root) / "last_task.json"


def load_last_task(profile: Any) -> TaskSpec | None:
    p = last_task_path(profile)
    if not p.is_file():
        return None
    try:
        return TaskSpec.from_dict(json.loads(p.read_text(encoding="utf-8")))
    except Exception:  # noqa: BLE001
        log.warning("上次任务读不出来，忽略: %s", p, exc_info=True)
        return None


def save_last_task(profile: Any, spec: TaskSpec) -> Path:
    p = last_task_path(profile)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(spec.to_dict(), ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return p


# ===========================================================================
# 执行：按结算计数，到数就停
# ===========================================================================

class TaskRunner:
    """把一组步骤包成"有局数、有停止条件"的任务。

    `GroupRunner` 只会闷头往下走（点完再次挑战就跳回第 2 步，永远不停）。
    这一层负责三件它不该知道的事：

    1. **一局怎么算完成**：看到「进入本局 → 战斗 → 本局结算」才加一。结算画面
       连续出现几十帧只加一次 —— 否则一局会被数成十几局。
    2. **到数停在哪**：达到目标局数时，在点「再次挑战」**之前**停下。停手不是
       "让组自己走完"，而是这一层直接结束任务、把 `hub.ui_task` 交回去。
    3. **"打完这把停"**：允许当前这局打完，结算后停，不进入下一局。

    启动时人已经站在上次的结算页上，那一屏不算新任务的一局（`_counted=True`），
    否则刚喊"刷三局"就会先白送一局。
    """

    wants_scene = True

    def __init__(self, spec: TaskSpec, runner: Any, *, fsm: Any = None,
                 on_finish: Any = None) -> None:
        self.spec = spec
        self.runner = runner
        self.fsm = fsm
        self._on_finish = on_finish
        self.rounds_done = 0
        self.pending_stop = False      # 打完这把停
        self.stop_reason = ""
        self.done = False
        self.failed = ""
        self.log: list[dict] = []
        self._in_round = False
        self._counted = False
        self._first_scene = True
        self._started_at_settlement = False

    # ---------------- hub 需要的形状 ----------------

    @property
    def name(self) -> str:
        return self.spec.plan()

    @property
    def steps(self) -> list[Any]:
        return self.runner.steps

    @property
    def step_i(self) -> int:
        return int(getattr(self.runner, "step_i", 0))

    def tick(self, frame, ts_ms: int) -> list[str]:  # noqa: ANN001
        return self._tick(frame, ts_ms, None)

    def tick_frame(self, scene: Any, frame) -> list[str]:  # noqa: ANN001
        return self._tick(frame, int(getattr(scene, "ts_ms", 0) or 0), scene)

    # ---------------- 主循环 ----------------

    def _tick(self, frame, ts_ms: int, scene: Any) -> list[str]:  # noqa: ANN001
        if self.done:
            return []
        if scene is not None:
            self._observe(scene)
        # 达到局数（或本局该收尾）且下一步就是「再次挑战」→ 不点，直接结束
        if self._should_finish_before_next():
            self._finish(self.stop_reason or "已到目标局数")
            return []

        cmds = self.runner.tick_frame(scene, frame)
        if self.runner.done or self.runner.failed:
            reason = getattr(self.runner, "failed", "") or ""
            self._finish(reason)
            return cmds
        # 这一步刚推进到「再次挑战」，下一帧才会点 —— 在这里拦住
        if self._should_finish_before_next():
            self._finish(self.stop_reason or "已到目标局数")
        return cmds

    def _observe(self, scene: Any) -> None:
        """看一帧，维护"在局内 / 已结算"两个状态。"""
        in_game = bool(getattr(scene, "in_game", False))
        settlement = (not in_game and getattr(scene, "rechallenge", None) is not None)

        if self._first_scene:
            self._first_scene = False
            if settlement:
                # 启动时就在上次的结算页：那一屏不是这次任务打出来的
                self._started_at_settlement = True
                self._counted = True
                self.log.append({"t": getattr(scene, "ts_ms", 0),
                                 "event": "start_at_settlement"})

        if in_game:
            self._in_round = True
            self._counted = False
            return

        if not settlement or self._counted:
            return

        self._counted = True
        if not self._in_round:
            # 没见过进图就出现的结算页：可能是断线重连后回到的旧结算，不计数
            self.log.append({"t": getattr(scene, "ts_ms", 0),
                             "event": "settlement_unverified"})
            return
        self._in_round = False
        self.rounds_done += 1
        self.log.append({"t": getattr(scene, "ts_ms", 0), "event": "round_done",
                         "rounds_done": self.rounds_done})
        if self.spec.rounds and self.rounds_done >= self.spec.rounds:
            self.stop_reason = f"已完成 {self.rounds_done}/{self.spec.rounds} 局，停在结算页"
        elif self.pending_stop:
            self.stop_reason = f"这局打完了（{self.rounds_done} 局），按你说的停"

    def _should_finish_before_next(self) -> bool:
        if self.done:
            return False
        if self.spec.stop == "now":
            return True
        if not (self.stop_reason or self._reached()):
            return False
        # 只有站在「再次挑战」这一步上才需要拦；其它步骤照常跑完
        return self._at_rechallenge()

    def _reached(self) -> bool:
        return bool(self.spec.rounds and self.rounds_done >= self.spec.rounds)

    def _at_rechallenge(self) -> bool:
        steps = self.steps
        i = self.step_i
        if not steps or i >= len(steps):
            return False
        step = steps[i]
        return str(getattr(step, "builtin", "") or "") == "rechallenge"

    # ---------------- 外部指令 ----------------

    def finish_round(self) -> dict:
        """「打完这把就停」：本局正常打完，结算后不再进下一局。"""
        self.pending_stop = True
        self.log.append({"t": 0, "event": "finish_round_requested"})
        if not self._in_round and self._counted:
            # 已经站在结算页：这局其实已经打完了，直接收
            self._finish(f"这局打完了（{self.rounds_done} 局），按你说的停")
        return {"ok": True, "pending_stop": True, "rounds_done": self.rounds_done}

    def finish_now(self, reason: str = "用户喊停") -> None:
        self._finish(reason)

    # ---------------- 收尾 ----------------

    def _finish(self, reason: str) -> None:
        if self.done:
            return
        self.done = True
        self.failed = reason if reason and not self._reached() and "停" not in reason else ""
        self.stop_reason = reason
        self.log.append({"t": 0, "event": "done" if not self.failed else "fail",
                         "reason": reason, "rounds_done": self.rounds_done})
        if self._on_finish is not None:
            try:
                self._on_finish(self)
            except Exception:  # noqa: BLE001
                log.exception("任务收尾回调失败")

    def status(self) -> dict:
        base = self.runner.status()
        base.update({
            "task": self.spec.plan(),
            "rounds_done": self.rounds_done,
            "rounds_target": self.spec.rounds,
            "pickup": self.spec.pickup.describe(),
            "pending_stop": self.pending_stop,
            "stop_reason": self.stop_reason,
            "started_at_settlement": self._started_at_settlement,
            "done": self.done,
            "failed": self.failed,
            "log": (self.log + list(base.get("log") or []))[-12:],
        })
        return base


# ===========================================================================
# 启动：打字、语音、页面按钮共用这一个函数
# ===========================================================================

def start_task(profile: Any, hub: Any, text: str, *, force: bool = False,
               source: str = "text", spec: TaskSpec | None = None) -> dict:
    """检查并启动任务。**三个入口都走这里**，否则同一句话会得到不同结果。

    返回给玩家的只有三种结果：
      - 已经开始：`ok=True`，`message` 说明局数、拾取、停止条件
      - 需要教一次：`ok=False` + `gaps`（缺哪个模板）
      - 需要处理现场：`ok=False` + `error`（急停 / 执行器未连接 / 模式不允许）
    另外"只捡值钱的"这类还没有定义的要求，返回 `ok=False` + `ask`，并且
    `spec` 里保留已经听清的地图和局数。
    """
    from . import groups as gp
    from .decision.fsm import State

    world = gp.load_world(profile)
    all_groups = gp.load_groups(profile)
    if spec is None:
        spec, match = parse_task(text, all_groups, world, last=load_last_task(profile))
    else:
        spec, match = spec, gp.route(spec.text or text, all_groups, world)
        spec.source = source

    result = match.to_dict()
    result.update({"spec": spec.to_dict(), "plan": spec.plan()})

    if match.group is None:
        return {**result, "ok": False, "routed": False,
                "error": f"没认出要跑哪一组：{match.why}"}
    result["routed"] = True
    spec.group_id, spec.group_name = match.group.id, match.group.name
    result["spec"] = spec.to_dict()

    if spec.unknowns:
        ask = spec.unknowns[0]
        return {**result, "ok": False, "need": ask["what"], "ask": ask["ask"],
                "error": f"{ask['ask']}（地图和局数我先记着：{spec.map or match.group.name}"
                         f"，{spec.rounds_label}）"}

    templates = gp.group_templates_dir(profile)
    gaps = match.group.gaps(world, templates)
    if gaps and not force:
        return {**result, "ok": False, "ready": False, "gaps": gaps,
                "error": "这一组还缺东西，跑不了：" + "；".join(gaps[:3])}
    if hub is None or hub.executor is None:
        return {**result, "ok": False, "error": "执行器未连接"}

    # 已经有一个带局数的任务在跑：重复提交不能把进度打回第一局。
    current = getattr(hub, "ui_task", None)
    if isinstance(current, TaskRunner) and not current.done:
        same_play = (current.spec.group_id == match.group.id
                     and current.spec.pickup == spec.pickup)
        if same_play and current.spec.rounds == spec.rounds:
            return {**result, "ok": True, "ready": True, "already": True,
                    "rounds": spec.rounds, "rounds_done": current.rounds_done,
                    "message": f"已经在跑了：{current.spec.plan()}"
                               f"（已完成 {current.rounds_done} 局），不重复启动"}
        if same_play and spec.rounds:
            # 「再加两局」：同一个玩法只改目标局数，已经打的局数不重来
            current.spec.rounds = spec.rounds
            current.spec.text = spec.text
            return {**result, "ok": True, "ready": True, "adjusted": True,
                    "rounds": spec.rounds, "rounds_done": current.rounds_done,
                    "message": f"目标改成 {spec.rounds} 局"
                               f"（已完成 {current.rounds_done} 局），接着跑"}
        # 换成另一张图/另一种玩法：先把旧的停干净，再说新的
        current.finish_now("换成新任务")

    if hub.fsm.state == State.PANIC:
        return {**result, "ok": False, "error": "现在是急停状态，先解除急停再喊"}
    gate = getattr(hub.executor, "action_gate", None)
    if gate is not None and not gate():
        return {**result, "ok": False, "error": "当前模式不允许操作，请先恢复运行"}
    if hub.fsm.state == State.PAUSED:
        hub.fsm.start()

    fsm = hub.fsm
    if hasattr(fsm, "set_pickup_rule"):
        fsm.set_pickup_rule(spec.pickup.mode, spec.pickup.colors)

    runner = gp.GroupRunner(match.group, world, templates,
                            executor=hub.executor, fsm=fsm)

    def _cleanup(_task: TaskRunner) -> None:
        if hasattr(fsm, "set_pickup_rule"):
            fsm.set_pickup_rule("all", ())

    task = TaskRunner(spec, runner, fsm=fsm, on_finish=_cleanup)
    hub.ui_task = task
    save_last_task(profile, spec)
    return {**result, "ready": True, "steps": len(runner.steps),
            "rounds": spec.rounds, "pickup": spec.pickup.describe(),
            "message": f"开始{spec.plan()}"}
