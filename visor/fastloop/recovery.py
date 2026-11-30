"""出界恢复：刹车 → 倒车 → 转向 → 再判断 → 重置。

赛车出界后最糟的不是撞一下，而是"车在赛道外，快环还在按参考轨打方向"。
这里用一个确定性状态机接管几秒钟：

    brake（刹车） → reverse（倒车） → steer（向中心修正） → settle（看结果）
      ↳ 还在界外：再来一轮（最多 max_cycles）
      ↳ 还不行：reset（按游戏重置键）→ 冷却
      ↳ 回到赛道：交还普通控制

所有键和时长都可配；`reset_key` 留空表示不按重置。恢复期间不跑普通控制器。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from .actuator import KeyActuator

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecoveryConfig:
    enabled: bool = True
    brake_key: str = "down"
    reverse_key: str = "s"
    reset_key: str = "r"
    steer_left_key: str = "left"
    steer_right_key: str = "right"
    brake_ms: int = 350
    reverse_ms: int = 900
    steer_ms: int = 500
    settle_s: float = 0.4
    reset_ms: int = 250
    cooldown_s: float = 1.5
    max_cycles: int = 2


class OffroadRecovery:
    def __init__(self, cfg: RecoveryConfig, actuator: KeyActuator,
                 clock=time.perf_counter) -> None:
        self.cfg = cfg
        self.actuator = actuator
        self._clock = clock
        self.active = False
        self.phase = "idle"
        self._until = 0.0
        self._started_at = 0.0
        self._next_allowed = 0.0
        self._cycles = 0
        self.activations = 0
        self.resets = 0

    def update(self, error: float, offroad: bool) -> bool:
        """推进恢复。返回 True 表示这一拍由恢复接管，普通控制器不要动手。"""
        now = self._clock()
        if not self.active:
            if not offroad:
                return False
            if now < self._next_allowed:
                return True
            self.active = True
            self._started_at = now
            self._cycles = 0
            self.activations += 1
            self._enter("brake", self.cfg.brake_ms / 1000.0, self.cfg.brake_key, now)
            return True

        if now < self._until:
            return True

        if self.phase == "brake":
            self._enter("reverse", self.cfg.reverse_ms / 1000.0,
                        self.cfg.reverse_key, now)
            return True
        if self.phase == "reverse":
            key = self._steer_key(error)
            if key:
                self._enter("steer", self.cfg.steer_ms / 1000.0, key, now)
            else:
                self._enter("settle", self.cfg.settle_s, None, now)
            return True
        if self.phase == "steer":
            self._enter("settle", self.cfg.settle_s, None, now)
            return True
        if self.phase == "settle":
            if not offroad:
                self._finish(now)
                return True
            self._cycles += 1
            if self._cycles < self.cfg.max_cycles:
                self._enter("brake", self.cfg.brake_ms / 1000.0,
                            self.cfg.brake_key, now)
            elif self.cfg.reset_key:
                self._enter("reset", self.cfg.reset_ms / 1000.0,
                            self.cfg.reset_key, now)
                self.resets += 1
            else:
                self._finish(now)
            return True
        if self.phase == "reset":
            self._finish(now)
            return True

        self._finish(now)
        return True

    def stop(self) -> None:
        self.active = False
        self.phase = "idle"
        self._until = 0.0

    def status(self) -> dict:
        return {"active": self.active, "phase": self.phase,
                "cycles": self._cycles, "activations": self.activations,
                "resets": self.resets}

    def _enter(self, phase: str, seconds: float, key: str | None, now: float) -> None:
        self.phase = phase
        self._until = now + max(0.0, seconds)
        if key and seconds > 0:
            self.actuator.press(key, int(round(min(seconds, 1.0) * 1000.0)))

    def _finish(self, now: float) -> None:
        self.active = False
        self.phase = "idle"
        self._until = 0.0
        self._next_allowed = now + self.cfg.cooldown_s

    def _steer_key(self, error: float) -> str | None:
        if error > 0:
            return self.cfg.steer_right_key or None
        if error < 0:
            return self.cfg.steer_left_key or None
        return None
