"""转向控制器：横向误差 → 「按哪个键、按多少毫秒」。

控制律是低通后的 PD + 前馈：

    ω = Kp·e + Kd·de/dt + Kff·feedforward
    Δψ = clamp(ω, ±ω_max) · dt
    hold_ms = plant.hold_ms_for(Δψ, speed)

为什么要低通和限幅：单帧检测的横向误差会跳，直接乘大 Kp 就是「画龙」。
低通把噪声压掉，slew_rate 限制每一拍角速度的变化，deadband 防止在中心线
附近来回点键。三者叠加，比单纯调小 Kp 更能保住过弯响应。

输出是 `SteerCommand(key, hold_ms)`：执行层只认这个契约，不关心控制器里
用的是 PD 还是纯追踪。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .observation import SteerObservation
from .plant import SteerPlant


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


@dataclass(frozen=True)
class SteerConfig:
    """控制器参数。默认值面向 15~20Hz 的键盘转向。"""

    #: 横向误差（归一化）→ 期望角速度（rad/s）
    kp: float = 2.2
    #: 误差微分增益。默认偏大：键盘转向有死区和延迟，kd 太小会来回过冲
    kd: float = 0.85
    #: 前馈角速度增益。观测里的 feedforward 已经是 rad/s
    kff: float = 1.0
    #: 航向误差 → 归一化误差的折算系数
    k_heading: float = 0.6
    #: 期望角速度上限（rad/s）
    max_yaw_rate: float = 3.0
    #: 角速度每拍最大变化（rad/s²），0 = 不限
    slew_rate: float = 8.0
    #: 误差低通的新样本权重（0~1）。越小越稳、越大越跟手
    error_lpf: float = 0.35
    #: 中心死区（归一化）。低于此值不按键
    deadband: float = 0.02
    #: 一拍最小有效航向变化（rad）。太小就不发，避免高频点键
    min_delta_yaw: float = 0.002
    #: 观测置信度门槛
    min_confidence: float = 0.3
    #: 单次按压上限（毫秒）。None = 一个控制周期
    max_hold_ms: float | None = None
    left_key: str = "left"
    right_key: str = "right"


@dataclass(frozen=True)
class SteerCommand:
    """一拍转向输出。`key` 为空表示这一拍不需要动。"""

    key: str
    hold_ms: int
    delta_yaw: float
    yaw_rate: float
    error: float
    speed: float


class SteerController:
    """带状态的低通 PD + 前馈控制器。"""

    def __init__(self, plant: SteerPlant, cfg: SteerConfig | None = None) -> None:
        self.plant = plant
        self.cfg = cfg or SteerConfig()
        self._error = 0.0
        self._last_error: float | None = None
        self._last_yaw_rate = 0.0

    def reset(self) -> None:
        self._error = 0.0
        self._last_error = None
        self._last_yaw_rate = 0.0

    def update(self, obs: SteerObservation | None, dt: float) -> SteerCommand | None:
        """推进一拍。`dt` 是实际控制周期（秒）。"""
        if obs is None or not obs.valid or obs.offroad:
            return None
        if obs.confidence < self.cfg.min_confidence:
            return None
        if not math.isfinite(dt) or dt <= 0:
            return None

        raw = float(obs.lateral_error) + self.cfg.k_heading * float(obs.heading_error)
        if not math.isfinite(raw):
            return None
        raw = _clamp(raw, -2.0, 2.0)
        if abs(raw) < self.cfg.deadband:
            raw = 0.0

        alpha = _clamp(self.cfg.error_lpf, 0.0, 1.0)
        self._error += alpha * (raw - self._error)

        if self._last_error is None:
            derivative = 0.0
        else:
            derivative = (self._error - self._last_error) / dt
            derivative = _clamp(derivative, -10.0, 10.0)
        self._last_error = self._error

        yaw_rate = (self.cfg.kp * self._error
                    + self.cfg.kd * derivative
                    + self.cfg.kff * float(obs.feedforward))
        if not math.isfinite(yaw_rate):
            return None
        yaw_rate = _clamp(yaw_rate, -self.cfg.max_yaw_rate, self.cfg.max_yaw_rate)

        if self.cfg.slew_rate > 0:
            max_step = self.cfg.slew_rate * dt
            yaw_rate = _clamp(yaw_rate,
                              self._last_yaw_rate - max_step,
                              self._last_yaw_rate + max_step)
        self._last_yaw_rate = yaw_rate

        if abs(yaw_rate) < 1e-6:
            return None

        delta_yaw = yaw_rate * dt
        if abs(delta_yaw) < self.cfg.min_delta_yaw:
            return None
        hold = self.plant.hold_ms_for(delta_yaw, obs.speed)
        cap = self.cfg.max_hold_ms if self.cfg.max_hold_ms is not None else dt * 1000.0
        if cap > 0:
            hold = min(hold, int(round(cap)))
        if hold < self.plant.dead_ms:
            # 被周期上限压到游戏感知不到的时长，发出去只会制造"按了没反应"
            return None

        return SteerCommand(
            key=self.cfg.right_key if delta_yaw > 0 else self.cfg.left_key,
            hold_ms=hold,
            delta_yaw=delta_yaw,
            yaw_rate=yaw_rate,
            error=self._error,
            speed=float(obs.speed),
        )
