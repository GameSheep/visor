"""模态 UI 遮挡（ESC 主菜单 / 界面设置 / 世界地图 / 死亡弹窗）的视觉恢复与经验记忆。

灯条读不到（``snap is None``）时主循环仍然拿着画面帧。此前这段只靠 LLM 教练每 20s
盲发一次 ESC / stop_all：ESC 一旦打开游戏主菜单或设置界面，全屏变暗把灯条盖住，
画面就再也回不到可读状态，教练下一次又建议 ESC，形成开/关菜单的死循环。

这里把 ``screen_state.detect_screen_context`` 的纯 OpenCV 模态检测接到灯条丢失分支，
并给每种界面类型记一笔持久经验（存进 ``ExperienceMemory.ui_modals``）：

- 第一次遇到某类界面：按默认动作顺序（主菜单点「返回游戏」、设置页按 ESC）尝试；
- 动作后 1s 内界面消失记为成功，同界面仍在记为失败并记账，下一次自动换备选动作；
- 第二次（含下次启动）遇到同一界面：按胜-负胜出的已验证动作直接执行，不再试错，
  也不再让 LLM 教练介入发 ESC。

动作以相对坐标 / 键名记账（``click:0.50,0.65`` / ``key:ESC``），与分辨率无关。
"""

from __future__ import annotations

from dataclasses import dataclass, field

DISMISSABLE_MODALS: tuple[str, ...] = ("game_menu", "system_options", "world_map", "death_popup")

# 相对坐标量化到 2% 网格：不同分辨率下同一按钮应落在同一个 key 上。
_COORD_GRID = 0.02

UI_MODAL_FALLBACK_VERIFY_S = 1.0
UI_MODAL_QUIET_S = 1.5


@dataclass
class ModalDecision:
    """一次 observe() 的结论：要发的动作、是否只是等待、以及刚落账的经验。"""

    command: dict | None = None
    hold: bool = False
    modal: str = ""
    action_key: str = ""
    source: str = ""  # "experience" | "default" | ""
    wins: int = 0
    fails: int = 0
    learned_modal: str = ""
    learned: tuple[str, bool] | None = None
    learn_counts: tuple[int, int] = field(default=(0, 0))
    extra: dict = field(default_factory=dict)


def _rel_key(x: float, y: float, fw: int, fh: int) -> str:
    fx = round(round(x / max(1, fw) / _COORD_GRID) * _COORD_GRID, 2)
    fy = round(round(y / max(1, fh) / _COORD_GRID) * _COORD_GRID, 2)
    return f"click:{fx:.2f},{fy:.2f}"


def _key_cmd(key: str) -> dict:
    return {"op": "key_tap", "key": key, "hold_ms": 70}


def modal_candidates(sctx, shape) -> list[tuple[str, dict]]:
    """按默认优先顺序给出该模态的关闭动作（key 用于记账，dict 是可下发命令）。"""
    fh, fw = int(shape[0]), int(shape[1])
    modal = getattr(sctx, "ui_modal", "none")
    click = None
    xy = getattr(sctx, "click_xy", None)
    if xy is not None:
        x = max(0, min(fw - 1, int(round(float(xy[0])))))
        y = max(0, min(fh - 1, int(round(float(xy[1])))))
        click = (
            _rel_key(x, y, fw, fh),
            {"op": "mouse_click", "hold_ms": 60, "button": "left", "x": x, "y": y},
        )
    esc = ("key:ESC", _key_cmd("ESC"))
    if modal == "game_menu":
        return [c for c in (click, esc) if c is not None]
    if modal == "system_options":
        return [c for c in (esc, click) if c is not None]
    if modal == "world_map":
        return [("key:M", _key_cmd("M")), esc]
    if modal == "death_popup":
        return [c for c in (click, esc) if c is not None]
    return []


class UIModalMemory:
    """界面类型 -> 动作的胜/负台账（持久化进 experiences.json 的 ui_modals 字段）。"""

    VERSION = 1

    def __init__(self, modals: dict | None = None) -> None:
        self.modals: dict[str, dict[str, dict]] = {}
        if isinstance(modals, dict):
            for modal, acts in modals.items():
                if not isinstance(acts, dict):
                    continue
                clean: dict[str, dict] = {}
                for key, st in acts.items():
                    if not isinstance(st, dict):
                        continue
                    wins = max(0, int(st.get("wins", 0) or 0))
                    fails = max(0, int(st.get("fails", 0) or 0))
                    if wins + fails > 0:
                        clean[str(key)] = {"wins": wins, "fails": fails}
                if clean:
                    self.modals[str(modal)] = clean

    def choose(self, modal: str, candidates: list[tuple[str, dict]]):
        """挑分数最高的候选（wins - 2*fails）；同分按候选默认顺序。"""
        if not candidates:
            return None
        stats = self.modals.get(modal, {})
        best = None
        for key, cmd in candidates:
            st = stats.get(key, {})
            wins = int(st.get("wins", 0))
            fails = int(st.get("fails", 0))
            score = wins - 2 * fails
            if best is None or score > best[0]:
                best = (score, key, cmd, wins, fails)
        if best is None:
            return None
        _, key, cmd, wins, fails = best
        source = "experience" if (wins + fails) > 0 else "default"
        return key, cmd, source, wins, fails

    def record(self, modal: str, action_key: str, success: bool) -> tuple[int, int]:
        stats = self.modals.setdefault(modal, {})
        st = stats.setdefault(action_key, {"wins": 0, "fails": 0})
        if success:
            st["wins"] = int(st.get("wins", 0)) + 1
        else:
            st["fails"] = int(st.get("fails", 0)) + 1
        return int(st["wins"]), int(st["fails"])

    def dump(self) -> dict:
        return {
            "version": self.VERSION,
            "modals": {m: {k: dict(v) for k, v in acts.items()} for m, acts in self.modals.items()},
        }

    @classmethod
    def from_dict(cls, data) -> "UIModalMemory":
        if not isinstance(data, dict):
            return cls()
        modals = data.get("modals", data)
        return cls(modals if isinstance(modals, dict) else None)


class ModalRecovery:
    """有状态的运行时恢复机：发一次动作 -> 验证窗口 -> 记成功/失败 -> 必要时换备选。"""

    def __init__(self, memory: UIModalMemory, verify_s: float = UI_MODAL_FALLBACK_VERIFY_S,
                 quiet_s: float = UI_MODAL_QUIET_S) -> None:
        self.memory = memory
        self.verify_s = max(0.1, float(verify_s))
        self.quiet_s = max(0.0, float(quiet_s))
        self.pending: tuple[str, str, float] | None = None
        self.quiet_until = -1e9

    def observe(self, sctx, shape, now: float) -> ModalDecision:
        modal_raw = getattr(sctx, "ui_modal", "none") if sctx is not None else "none"
        modal = modal_raw if modal_raw in DISMISSABLE_MODALS else "none"
        out = ModalDecision()

        if self.pending is not None:
            p_modal, p_key, p_at = self.pending
            if modal != p_modal:
                wins, fails = self.memory.record(p_modal, p_key, True)
                out.learned_modal, out.learned, out.learn_counts = p_modal, (p_key, True), (wins, fails)
                self.pending = None
                if modal == "none":
                    self.quiet_until = now + self.quiet_s
                    out.hold = True
                    return out
            elif now - p_at < self.verify_s:
                out.hold = True
                return out
            else:
                wins, fails = self.memory.record(p_modal, p_key, False)
                out.learned_modal, out.learned, out.learn_counts = p_modal, (p_key, False), (wins, fails)
                self.pending = None

        if modal == "none":
            # 刚成功关掉界面：留一小段安静期，等画面/灯条刷新，不马上叫教练发命令。
            if now < self.quiet_until:
                out.hold = True
            return out

        cands = modal_candidates(sctx, shape)
        chosen = self.memory.choose(modal, cands)
        if chosen is None:
            return out
        key, cmd, source, wins, fails = chosen
        self.pending = (modal, key, now)
        out.command = cmd
        out.modal = modal
        out.action_key = key
        out.source = source
        out.wins = wins
        out.fails = fails
        return out
