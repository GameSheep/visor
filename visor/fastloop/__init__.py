"""快环：30fps 采集 + 15~30Hz 连续转向控制。

和刷图 FSM 的分工：
  - 慢环（现有 server/FSM）：识别局面、规划、复盘，1Hz 级；
  - 快环（本包）：把「往哪打、打多久」做成连续控制，20Hz 级。

入口：
    SteerPlant      按住时长 ↔ 航向变化的被控对象
    SteerController 低通 PD + 前馈 → `{key, hold_ms}`
    FastLoop        观测 → 控制 → 执行的主循环
    CaptureThread   30fps 采集线程
"""

from .actuator import (
    Actuation,
    ExecutorKeyActuator,
    KeyActuator,
    RecordingActuator,
    build_fast_executor,
)
from .capture import (
    CaptureThread,
    Frame,
    FrameStateSource,
    SequenceCapture,
    VideoCaptureSource,
)
from .controller import SteerCommand, SteerConfig, SteerController
from .loop import FastLoop
from .perception import PerceptionWorker
from .observation import (
    ConstantEstimator,
    ReplayEstimator,
    SequenceEstimator,
    StateEstimator,
    SteerObservation,
)
from .plant import SteerPlant
from .recovery import OffroadRecovery, RecoveryConfig
from .settings import (
    controller_from_config,
    plant_from_config,
    recovery_from_config,
)

__all__ = [
    "Actuation", "CaptureThread", "ConstantEstimator", "ExecutorKeyActuator",
    "FastLoop", "Frame", "FrameStateSource", "KeyActuator", "PerceptionWorker",
    "RecordingActuator", "ReplayEstimator", "SequenceCapture",
    "SequenceEstimator", "StateEstimator", "SteerCommand", "VideoCaptureSource",
    "SteerConfig", "SteerController", "SteerObservation", "SteerPlant",
    "OffroadRecovery", "RecoveryConfig",
    "build_fast_executor", "controller_from_config", "plant_from_config",
    "recovery_from_config",
]
