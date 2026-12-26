"""Policy for live observations, independent of the two historical quest replays."""

import math
from dataclasses import dataclass
from enum import IntEnum

from visor.protocol import Command


class Lamp(IntEnum):
    READY = 1
    COMBAT = 2
    CRITICAL = 3
    NEED_FOOD = 4
    FRIEND = 5
    CORPSE = 6
    QUEST_ENEMY = 7
    IS_TARGET = 8
    ELIGIBLE_ENEMY = 9
    DEAD_TARGET = 10
    CONTEXT_ACTION = 11
    CLICK_TO_MOVE = 12
    TARGET_ATTACKS_US = 13
    HOVER_ATTACKS_US = 14
    NEED_WATER = 15
    HEARTBEAT = 16
    DIALOG = 25
    HOSTILE_TARGET = 26
    SERVICE_WINDOW = 27
    INVENTORY_WINDOW = 28
    QUEST_OBJECT = 29


@dataclass
class FieldController:
    probe: tuple | None = None
    corpse_point: tuple | None = None
    scan: int = 0
    turns: int = 0
    attempts: int = 0
    last_interaction: tuple | None = None
    last_mode: int = 0
    mode_repeats: int = 0
    next_action: float = 0
    rest_until: float = 0
    pull_until: float = 0
    following_pull: bool = False
    pull_armed: bool = False

    def step(self, row, objects, now, *, grind=False, cursor=None):
        flags = (False,) + row.bits
        if (
            not flags[Lamp.READY]
            or flags[Lamp.SERVICE_WINDOW]
            or flags[Lamp.INVENTORY_WINDOW]
        ):
            self.probe = None
            return "等待可操作的角色界面", None
        if now < self.next_action:
            return "等待动作反馈", None
        mode = next((i for i in range(1, 9) if flags[16 + i]), 0)
        if flags[17] and flags[18]:
            mode = 10
        elif flags[17] and flags[19]:
            mode = 11
        if mode != self.last_mode:
            self.mode_repeats = 0
            self.last_mode = mode
        if flags[Lamp.COMBAT]:
            self.rest_until = 0
            if flags[Lamp.CRITICAL]:
                self.probe = None
                if mode in (10, 11) and self.mode_repeats < 2:
                    self.mode_repeats += 1
                    self.next_action = now + 1.5
                    return "紧急防御或治疗", Command(
                        op="mouse_click", x=row.cell(mode)[0], y=row.center[1]
                    )
                return "生命危急，停机接管", None
        if self.following_pull and flags[Lamp.COMBAT]:
            self.following_pull = False
            self.next_action = now + 0.6
            return "将已接战的目标引离原位", Command(op="key_tap", key="S", hold_ms=400)
        if (
            flags[Lamp.CONTEXT_ACTION]
            and not mode
            and self.pull_armed
            and not flags[Lamp.COMBAT]
            and flags[Lamp.IS_TARGET]
            and flags[Lamp.QUEST_ENEMY]
            and self.corpse_point == cursor
            and not any(
                kind == "enemy" and 12 < math.dist(cursor, (x, y)) < 85
                for kind, x, y in objects
            )
        ):
            self.pull_armed = False
            self.following_pull = True
            self.pull_until = now + 2
            self.next_action = now + 0.45
            return "单体远程开怪", Command(
                op="mouse_click", x=row.cell(9)[0], y=row.center[1]
            )
        if mode in (1, 2, 3, 4, 5, 6, 7, 8):
            if mode in (7, 8) and now < self.rest_until:
                return "等待进食或饮水恢复", None
            if mode in (1, 2, 3) and self.mode_repeats >= 6:
                return "窗口反复无进展，停机接管", None
            if mode in (7, 8):
                self.rest_until = now + 18
            self.mode_repeats += 1
            self.probe = None
            self.next_action = now + (1.5 if mode >= 4 else 0.6)
            return (
                "拾取",
                "任务交互",
                "关闭对话",
                "普攻",
                "收尾技能",
                "单体技能",
                "进食",
                "饮水",
            )[mode - 1], Command(op="mouse_click", x=row.cell(mode)[0], y=row.center[1])
        if flags[Lamp.DIALOG]:
            return "等待任务或拾取窗口更新", None
        if now < self.rest_until and not flags[Lamp.COMBAT]:
            return "等待恢复", None
        if (flags[Lamp.NEED_FOOD] or flags[Lamp.NEED_WATER]) and not flags[Lamp.COMBAT]:
            return "等待资源恢复或补给", None
        if not flags[Lamp.CLICK_TO_MOVE]:
            return "请在魔兽界面选项开启点击移动", None
        if now < self.pull_until and not flags[Lamp.COMBAT]:
            return "等待接近或进入战斗", None

        enemies = [(x, y) for kind, x, y in objects if kind == "enemy"]
        if self.probe:
            kind, x, y = self.probe
            self.probe = None
            verified = cursor == (x, y)
            close_add = any(12 < math.hypot(x - ex, y - ey) < 85 for ex, ey in enemies)
            hostile = flags[Lamp.QUEST_ENEMY] or (grind and flags[Lamp.ELIGIBLE_ENEMY])
            if flags[Lamp.COMBAT]:
                hostile = flags[Lamp.HOVER_ATTACKS_US] and flags[Lamp.ELIGIBLE_ENEMY]
            valid = (
                kind == "corpse"
                and flags[Lamp.CORPSE]
                and flags[Lamp.IS_TARGET]
                or kind == "object"
                and flags[Lamp.QUEST_OBJECT]
                and not flags[Lamp.COMBAT]
                or kind == "quest"
                and flags[Lamp.FRIEND]
                and not flags[Lamp.COMBAT]
                or kind == "enemy"
                and hostile
                and (flags[Lamp.COMBAT] or not close_add)
            )
            if verified and valid:
                token = (kind, x // 20, y // 20)
                self.attempts = (
                    self.attempts + 1 if self.last_interaction == token else 1
                )
                self.last_interaction = token
                if self.attempts > 4:
                    return "交互持续无反馈，停机接管", None
                self.next_action = now + 0.8
                if kind == "enemy":
                    self.corpse_point = (x, y)
                    if (
                        not flags[Lamp.IS_TARGET]
                        and not flags[Lamp.COMBAT]
                        and flags[Lamp.QUEST_ENEMY]
                    ):
                        self.pull_armed = True
                        self.scan = 0
                        return "选中已确认的任务怪", Command(op="mouse_click", x=x, y=y)
                    self.pull_armed = False
                    self.pull_until = now + 3
                    self.following_pull = not flags[Lamp.COMBAT]
                if kind == "corpse":
                    self.corpse_point = None
                self.turns = 0
                return "接近并交互 " + kind, Command(
                    op="mouse_click", button="right", x=x, y=y
                )
        if (
            flags[Lamp.COMBAT]
            and flags[Lamp.TARGET_ATTACKS_US]
            and flags[Lamp.HOSTILE_TARGET]
        ):
            return "观察当前交战目标", None
        pool = list(objects)
        if flags[Lamp.DEAD_TARGET] and self.corpse_point:
            pool.insert(0, ("corpse", *self.corpse_point))
        if (
            flags[Lamp.DEAD_TARGET]
            and cursor
            and flags[Lamp.CORPSE]
            and flags[Lamp.IS_TARGET]
        ):
            pool.insert(0, ("corpse", *cursor))
        if pool and self.scan < len(pool):
            self.probe = pool[self.scan]
            self.scan += 1
            self.next_action = now + 0.3
            return "悬停核对" + self.probe[0], Command(
                op="mouse_move", x=self.probe[1], y=self.probe[2]
            )
        self.scan = 0
        if self.turns >= 16:
            return "周围未找到可确认的目标，停机接管", None
        self.turns += 1
        self.next_action = now + 0.55
        return "转向观察周围", Command(op="key_tap", key="RIGHT", hold_ms=240)
