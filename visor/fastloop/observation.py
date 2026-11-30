"""快环的观测契约。

感知层（视觉伺服、光流、小地图巡检）把画面翻译成这一个结构，控制器只认它。
这样换感知方案不用动控制律，控制器也能在回放/仿真里单独测试。

符号约定（全链路统一）：
  - `lateral_error > 0`：赛道中心在右边 → 应该向右打方向。
  - `heading_error > 0`：车头需要向右修正（期望航向 - 当前航向）。
  - `feedforward > 0`：这一拍额外需要的向右角速度（rad/s）。
  - `offroad=True`：已经出界，快环立刻松键，交给恢复脚本。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Mapping, Protocol


@dataclass(frozen=True)
class SteerObservation:
    """一拍观测。默认值表示「在路中间、方向正确、速度未知」。"""

    #: 归一化横向误差，[-1, 1]。正 = 中心在右
    lateral_error: float = 0.0
    #: 航向误差（弧度）。正 = 需要向右修正
    heading_error: float = 0.0
    #: 当前速度，单位与 SteerPlant 标定一致；<=0 表示未知
    speed: float = 0.0
    #: 前馈角速度（rad/s）。赛道脚本里的弯道基础转向量
    feedforward: float = 0.0
    #: 感知置信度 [0, 1]，低于控制器门槛时这一拍不动
    confidence: float = 1.0
    #: 观测是否有效（黑屏/遮挡/识别失败时为 False）
    valid: bool = True
    #: 已出界
    offroad: bool = False
    #: 来自哪一帧，调试/去重用
    seq: int = 0

    def with_seq(self, seq: int) -> "SteerObservation":
        return replace(self, seq=seq)


class StateEstimator(Protocol):
    """快环观测源：每次 `latest()` 返回最新一拍，没有新数据返回 None。"""

    def latest(self) -> SteerObservation | None: ...


class ReplayEstimator:
    """回放观测 —— 用于测试、离线验证和控制器调参。

    每次 `latest()` 推进一条；用完后返回 None。观测可以是
    `SteerObservation`，也可以是同名字段的 dict。
    """

    def __init__(self, observations: Iterable[SteerObservation | Mapping[str, object]]) -> None:
        self._items: list[SteerObservation] = [
            o if isinstance(o, SteerObservation) else SteerObservation(**o)  # type: ignore[arg-type]
            for o in observations
        ]
        self._index = 0

    def latest(self) -> SteerObservation | None:
        if self._index >= len(self._items):
            return None
        item = self._items[self._index]
        self._index += 1
        return item

    @property
    def remaining(self) -> int:
        return max(0, len(self._items) - self._index)

    def reset(self) -> None:
        self._index = 0


class SequenceEstimator(ReplayEstimator):
    """`ReplayEstimator` 的别名，语义更清楚。"""


class ConstantEstimator:
    """固定观测 —— 手工试方向盘、演示用。"""

    def __init__(self, observation: SteerObservation) -> None:
        self._observation = observation

    def latest(self) -> SteerObservation | None:
        return self._observation
