"""快环主循环：观测 → 控制 → 按键，15~30Hz。

这个循环刻意和 `server` / FSM 解耦：赛车需要的是低延迟闭环，不是 1Hz 的
决策节拍。慢环（模型复盘、在线分析）在另一个进程里跑，不阻塞这里。

用法：

    loop = FastLoop(source, controller, actuator, control_hz=20)
    loop.run_for(60)

`run_steps()` 用固定观测序列驱动，便于回放和单测；`run_for()` 按真实节拍跑。
"""

from __future__ import annotations

import logging
import math
import time
from typing import Callable, Iterable

from .actuator import KeyActuator
from .controller import SteerCommand, SteerController
from .observation import StateEstimator, SteerObservation
from .recovery import OffroadRecovery

log = logging.getLogger(__name__)

_UNSET = object()


class FastLoop:
    def __init__(self, source: StateEstimator, controller: SteerController,
                 actuator: KeyActuator, *, control_hz: float = 20.0,
                 clock=time.perf_counter,
                 on_tick: Callable[[SteerObservation | None, SteerCommand | None], None] | None = None,
                 recovery: OffroadRecovery | None = None) -> None:
        if control_hz <= 0:
            raise ValueError("control_hz 必须为正数")
        self.source = source
        self.controller = controller
        self.actuator = actuator
        self.control_hz = float(control_hz)
        self.period = 1.0 / self.control_hz
        self._clock = clock
        self._on_tick = on_tick
        self.recovery = recovery
        self._last_tick: float | None = None
        self._released = True
        self._stop = False
        self.last_command: SteerCommand | None = None
        self.last_observation: SteerObservation | None = None
        self.ticks = 0
        self.commands = 0
        self.left = 0
        self.right = 0
        self.stale = 0
        self.offroad = 0
        self.errors = 0
        self.hold_ms_sum = 0
        self.max_hold_ms = 0

    # ---------------- 单拍 ----------------

    def tick(self, observation: SteerObservation | None | object = _UNSET,
             *, dt: float | None = None) -> SteerCommand | None:
        now = self._clock()
        if dt is None:
            dt = self.period if self._last_tick is None else now - self._last_tick
            if not math.isfinite(dt) or dt <= 0:
                dt = self.period
            # 系统卡顿时不要用 1 秒的 dt 去乘角速度，否则一拍打满舵
            dt = min(max(dt, self.period * 0.25), self.period * 3.0)
        self._last_tick = now
        self.ticks += 1

        if observation is _UNSET:
            observation = self.source.latest()
        if observation is None:
            self.stale += 1
            self._release()
            self._notify(None, None)
            return None
        if self.recovery is not None:
            try:
                controlling = self.recovery.update(
                    observation.lateral_error, observation.offroad)
            except Exception:  # noqa: BLE001
                self.errors += 1
                log.exception("快环恢复脚本异常")
                controlling = False
            if controlling:
                if observation.offroad:
                    self.offroad += 1
                # 恢复脚本刚按下刹车/倒车/重置，不能在这里松掉。
                # 标记为"有键在按"，等恢复结束后的普通控制再决定松/按。
                self._released = False
                self._notify(observation, None)
                return None
        if not observation.valid or observation.offroad:
            if observation.offroad:
                self.offroad += 1
            else:
                self.stale += 1
            self._release()
            self._notify(observation, None)
            return None

        self.last_observation = observation
        try:
            command = self.controller.update(observation, dt)
        except Exception:  # noqa: BLE001
            self.errors += 1
            log.exception("快环控制器异常")
            self._release()
            self._notify(observation, None)
            return None

        if command is None:
            self._release()
            self.last_command = None
            self._notify(observation, None)
            return None

        try:
            self.actuator.press(command.key, command.hold_ms)
        except Exception:  # noqa: BLE001
            self.errors += 1
            log.exception("快环下发按键失败")
            self._release()
            self._notify(observation, None)
            return None

        self._released = False
        self.last_command = command
        self.commands += 1
        self.hold_ms_sum += command.hold_ms
        self.max_hold_ms = max(self.max_hold_ms, command.hold_ms)
        if command.key == self.controller.cfg.right_key:
            self.right += 1
        else:
            self.left += 1
        self._notify(observation, command)
        return command

    def _notify(self, observation: SteerObservation | None,
                command: SteerCommand | None) -> None:
        if self._on_tick is None:
            return
        try:
            self._on_tick(observation, command)
        except Exception:  # noqa: BLE001
            self.errors += 1
            log.exception("快环 on_tick 回调失败")

    def _release(self) -> None:
        if self._released:
            return
        try:
            self.actuator.release()
        except Exception:  # noqa: BLE001
            self.errors += 1
            log.exception("快环松键失败")
        self._released = True

    # ---------------- 批量 / 实时 ----------------

    def run_steps(self, steps: int,
                  observations: Iterable[SteerObservation | None] | None = None) -> list[SteerCommand | None]:
        """按固定节拍推进 `steps` 拍。有 observations 时优先使用。"""
        iterator = iter(observations) if observations is not None else None
        out: list[SteerCommand | None] = []
        for _ in range(max(0, int(steps))):
            obs = next(iterator, None) if iterator is not None else _UNSET
            out.append(self.tick(obs, dt=self.period))
        return out

    def run_for(self, seconds: float) -> None:
        """按真实控制频率跑指定秒数。Ctrl+C 会正常退出并松键。"""
        if seconds <= 0:
            return
        deadline = self._clock() + float(seconds)
        next_tick = self._clock()
        try:
            while not self._stop and self._clock() < deadline:
                self.tick()
                next_tick += self.period
                delay = next_tick - self._clock()
                if delay > 0:
                    self._sleep_until(next_tick)
                else:
                    next_tick = self._clock()
        except KeyboardInterrupt:
            log.info("快环收到中断，松键退出")
        finally:
            self._release()

    def stop(self) -> None:
        self._stop = True

    def close(self) -> None:
        self._release()
        self.actuator.close()

    def stats(self) -> dict:
        avg = (self.hold_ms_sum / self.commands) if self.commands else 0.0
        stats = {
            "ticks": self.ticks,
            "commands": self.commands,
            "left": self.left,
            "right": self.right,
            "stale": self.stale,
            "offroad": self.offroad,
            "errors": self.errors,
            "avg_hold_ms": round(avg, 1),
            "max_hold_ms": self.max_hold_ms,
        }
        if self.recovery is not None:
            stats["recovery"] = self.recovery.status()
        return stats

    def _sleep_until(self, deadline: float) -> None:
        """睡到绝对时刻；最后 1ms 自旋，避免 sleep 精度把节拍拉长。"""
        while True:
            left = deadline - self._clock()
            if left <= 0:
                return
            if left > 0.002:
                time.sleep(left - 0.001)
            else:
                while self._clock() < deadline:
                    pass
                return
