"""转向被控对象：按住时长 → 航向变化。

键盘转向不是「按一下转固定角度」，而是按住期间持续积累角速度：

    Δψ ≈ K(speed) · ∫ u(t) dt      u ∈ {-1, 0, +1}

所以控制器不能只输出「左 / 右」，要输出「这次按多少毫秒」。这个模型就是
把「毫秒」换算成「航向变化」的地方，参数由 `tools/steer_calibrate.py`
用真实按键样本拟合，不靠猜。

单位约定：
  - `delta_yaw`：弧度，正 = 向右转。
  - `speed`：标定样本里的速度单位，只要训练/推理一致即可（像素/秒、km/h …）。
  - `hold_ms`：按键按住的毫秒数。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _field(sample: Any, name: str) -> float:
    if isinstance(sample, Mapping):
        return float(sample[name])
    return float(getattr(sample, name))


@dataclass(frozen=True)
class SteerPlant:
    """一条赛道的转向对象模型。

    默认值只是「能跑起来」的起点，真正上机前必须用
    `tools/steer_calibrate.py` 标定一次。默认 `speed_exponent=0.5`
    表示速度翻倍、同样按住时长的转向量变成约 1.41 倍。
    """

    #: 参考速度下，每秒按住带来的航向变化（rad/s）
    gain_rad_per_s: float = 1.2
    #: 标定速度基准
    ref_speed: float = 100.0
    #: K(speed) ∝ (speed / ref_speed) ** speed_exponent
    speed_exponent: float = 0.5
    #: 小于这个按压时长，游戏/固件基本不认
    dead_ms: float = 10.0
    #: 单次按压上限，防止异常输入把键按住几秒
    max_hold_ms: float = 500.0
    #: 速度低于此值按「未知」处理，退回参考速度
    min_speed: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.gain_rad_per_s) or self.gain_rad_per_s <= 0:
            raise ValueError("gain_rad_per_s 必须为正数")
        if not math.isfinite(self.ref_speed) or self.ref_speed <= 0:
            raise ValueError("ref_speed 必须为正数")
        if not math.isfinite(self.speed_exponent):
            raise ValueError("speed_exponent 必须是有限数")
        if not math.isfinite(self.dead_ms) or self.dead_ms < 0:
            raise ValueError("dead_ms 不能为负")
        if (not math.isfinite(self.max_hold_ms)
                or self.max_hold_ms < self.dead_ms):
            raise ValueError("max_hold_ms 不能小于 dead_ms")

    def speed_factor(self, speed: float) -> float:
        """速度对转向增益的缩放。未知速度（<=0 / 非有限）按参考速度。"""
        try:
            s = float(speed)
        except (TypeError, ValueError):
            return 1.0
        if not math.isfinite(s) or s <= 0:
            return 1.0
        return (max(s, self.min_speed) / self.ref_speed) ** self.speed_exponent

    def gain(self, speed: float) -> float:
        """当前速度下的转向增益（rad / 每秒按住）。"""
        return self.gain_rad_per_s * self.speed_factor(speed)

    def hold_ms_for(self, delta_yaw: float, speed: float) -> int:
        """把期望的航向变化换算成按压时长。

        返回 0 表示不需要按。小于 `dead_ms` 的请求会被抬到 `dead_ms`
        —— 游戏根本感知不到更短的按压，发出去只会让人误以为"已经修正了"。
        """
        try:
            delta = abs(float(delta_yaw))
        except (TypeError, ValueError):
            return 0
        if not math.isfinite(delta) or delta <= 0:
            return 0
        gain = self.gain(speed)
        if not math.isfinite(gain) or gain <= 0:
            return 0
        raw = self.dead_ms + delta / gain * 1000.0
        return int(round(_clamp(raw, self.dead_ms, self.max_hold_ms)))

    def delta_yaw_for(self, hold_ms: float, speed: float) -> float:
        """按住 `hold_ms` 预期产生多少航向变化（弧度，正值）。"""
        try:
            hold = float(hold_ms)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(hold) or hold <= 0:
            return 0.0
        effective = _clamp(hold, 0.0, self.max_hold_ms) - self.dead_ms
        if effective <= 0:
            return 0.0
        return self.gain(speed) * effective / 1000.0

    def model_delta(self, hold_ms: float, speed: float) -> float:
        """与 `delta_yaw_for` 同义，给校准工具做误差对比用。"""
        return self.delta_yaw_for(hold_ms, speed)

    @classmethod
    def fit(
        cls,
        samples: Iterable[Any],
        *,
        ref_speed: float | None = None,
        dead_ms: float | None = None,
        max_hold_ms: float | None = None,
    ) -> "SteerPlant":
        """从 `(speed, hold_ms, yaw_delta)` 样本拟合增益与速度指数。

        用对数空间线性回归：

            log K = log a + b · log(speed / ref)

        `dead_ms` 不参与拟合（样本不足时它和增益会互相抵消），沿用传入值。
        没有有效样本时返回默认模型，而不是抛错——工具会提示"样本不够"。
        """
        base = cls()
        dead = base.dead_ms if dead_ms is None else float(dead_ms)
        cap = base.max_hold_ms if max_hold_ms is None else float(max_hold_ms)

        rows: list[tuple[float, float]] = []  # (speed, K)
        for sample in samples:
            try:
                speed = _field(sample, "speed")
                hold = _field(sample, "hold_ms")
                yaw = _field(sample, "yaw_delta")
            except (KeyError, AttributeError, TypeError, ValueError):
                continue
            effective = hold - dead
            if speed <= 0 or effective <= 0 or yaw <= 0:
                continue
            if not all(math.isfinite(v) for v in (speed, effective, yaw)):
                continue
            # effective 是毫秒，gain 的单位是 rad/秒，这里先换算再取对数
            rows.append((speed, yaw / effective * 1000.0))

        if len(rows) < 2:
            return cls(dead_ms=dead, max_hold_ms=cap)

        ref = float(ref_speed) if ref_speed and ref_speed > 0 else math.exp(
            sum(math.log(s) for s, _ in rows) / len(rows))
        xs = [math.log(s / ref) for s, _ in rows]
        ys = [math.log(k) for _, k in rows]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        var_x = sum((x - mean_x) ** 2 for x in xs)
        if var_x <= 1e-12:
            exponent = 0.0
        else:
            exponent = sum((x - mean_x) * (y - mean_y)
                           for x, y in zip(xs, ys)) / var_x
            exponent = _clamp(exponent, -2.0, 2.0)
        gain = math.exp(mean_y - exponent * mean_x)

        return cls(
            gain_rad_per_s=max(1e-6, gain),
            ref_speed=ref,
            speed_exponent=exponent,
            dead_ms=dead,
            max_hold_ms=cap,
        )

    def residual_rmse(self, samples: Iterable[Any]) -> float:
        """模型对样本的 RMSE（弧度）。校准工具用来看拟合是不是离谱。"""
        errors: list[float] = []
        for sample in samples:
            try:
                speed = _field(sample, "speed")
                hold = _field(sample, "hold_ms")
                yaw = _field(sample, "yaw_delta")
            except (KeyError, AttributeError, TypeError, ValueError):
                continue
            if yaw <= 0 or hold <= 0:
                continue
            errors.append(self.delta_yaw_for(hold, speed) - yaw)
        if not errors:
            return 0.0
        return math.sqrt(sum(e * e for e in errors) / len(errors))
