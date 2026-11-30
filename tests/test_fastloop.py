"""快环：转向模型、控制器、执行契约与采集环。"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from visor.config import ExecutorConfig, FastLoopConfig
from visor.fastloop import (
    CaptureThread,
    ExecutorKeyActuator,
    FastLoop,
    Frame,
    FrameStateSource,
    OffroadRecovery,
    RecordingActuator,
    RecoveryConfig,
    ReplayEstimator,
    SteerConfig,
    SteerController,
    SteerObservation,
    SteerPlant,
    build_fast_executor,
    recovery_from_config,
)
from visor.fastloop.observation import ConstantEstimator
from visor.fastloop.settings import controller_from_config, plant_from_config


def obs(error: float = 0.0, speed: float = 100.0, **kw) -> SteerObservation:
    return SteerObservation(lateral_error=error, speed=speed, **kw)


# ---------------------------------------------------------------- SteerPlant

def test_plant_hold_and_delta_roundtrip():
    plant = SteerPlant()
    hold = plant.hold_ms_for(0.12, 120.0)
    back = plant.delta_yaw_for(hold, 120.0)
    assert back == pytest.approx(0.12, abs=0.002)
    assert hold >= plant.dead_ms


def test_plant_speed_factor_increases_yaw():
    plant = SteerPlant(speed_exponent=0.5)
    slow = plant.delta_yaw_for(50, 50.0)
    fast = plant.delta_yaw_for(50, 200.0)
    assert fast > slow > 0


def test_plant_small_request_still_has_dead_ms():
    plant = SteerPlant(dead_ms=12)
    assert plant.hold_ms_for(1e-9, 100.0) == 12
    assert plant.delta_yaw_for(12, 100.0) == 0.0


def test_plant_fit_recovers_gain_and_exponent():
    truth = SteerPlant(gain_rad_per_s=2.0, ref_speed=100.0,
                       speed_exponent=0.5, dead_ms=10.0)
    samples = [
        {"speed": speed, "hold_ms": hold,
         "yaw_delta": truth.delta_yaw_for(hold, speed)}
        for speed in (50.0, 100.0, 200.0)
        for hold in (20.0, 40.0, 80.0)
    ]
    fitted = SteerPlant.fit(samples, ref_speed=100.0, dead_ms=10.0)
    assert fitted.gain_rad_per_s == pytest.approx(2.0, rel=0.02)
    assert fitted.speed_exponent == pytest.approx(0.5, abs=0.02)
    assert fitted.residual_rmse(samples) < 1e-6


def test_plant_fit_without_enough_samples_returns_default():
    fitted = SteerPlant.fit([{"speed": 0, "hold_ms": 0, "yaw_delta": 0}])
    assert fitted.gain_rad_per_s == SteerPlant().gain_rad_per_s


@pytest.mark.parametrize("kwargs", [
    {"gain_rad_per_s": 0}, {"ref_speed": 0}, {"dead_ms": -1},
    {"dead_ms": 20, "max_hold_ms": 10},
])
def test_plant_rejects_invalid_config(kwargs):
    with pytest.raises(ValueError):
        SteerPlant(**kwargs)


# ------------------------------------------------------------- SteerController

def controller(**cfg) -> SteerController:
    base = dict(kp=2.5, kd=0.0, kff=1.0, slew_rate=0.0,
                error_lpf=1.0, deadband=0.02, min_delta_yaw=0.0005)
    base.update(cfg)
    return SteerController(SteerPlant(), SteerConfig(**base))


def test_controller_positive_error_steers_right():
    cmd = controller().update(obs(0.3), 0.05)
    assert cmd is not None
    assert cmd.key == "right"
    assert cmd.hold_ms > 0


def test_controller_negative_error_steers_left():
    cmd = controller().update(obs(-0.3), 0.05)
    assert cmd is not None
    assert cmd.key == "left"


def test_controller_heading_error_adds_to_correction():
    cmd = controller(k_heading=0.6).update(
        obs(0.0, heading_error=0.3), 0.05)
    assert cmd is not None and cmd.key == "right"


def test_controller_deadband_does_nothing():
    assert controller().update(obs(0.01), 0.05) is None


def test_controller_larger_error_presses_longer():
    a = controller().update(obs(0.10), 0.05)
    b = controller().update(obs(0.30), 0.05)
    assert a is not None and b is not None
    assert b.hold_ms > a.hold_ms


def test_controller_caps_hold_to_control_period():
    cmd = controller(max_hold_ms=25).update(obs(1.0), 0.05)
    assert cmd is not None
    assert cmd.hold_ms <= 25


def test_controller_slew_limits_yaw_rate():
    cmd = controller(slew_rate=2.0).update(obs(1.0), 0.05)
    assert cmd is not None
    assert abs(cmd.yaw_rate) <= 2.0 * 0.05 + 1e-6


def test_controller_ignores_invalid_observation():
    ctl = controller()
    assert ctl.update(None, 0.05) is None
    assert ctl.update(obs(0.5, valid=False), 0.05) is None
    assert ctl.update(obs(0.5, offroad=True), 0.05) is None
    assert ctl.update(obs(0.5, confidence=0.0), 0.05) is None
    assert ctl.update(obs(0.5), 0.0) is None


def test_controller_reset_clears_state():
    ctl = controller()
    assert ctl.update(obs(0.8), 0.05) is not None
    ctl.reset()
    assert ctl._error == 0.0  # noqa: SLF001 —— 只验证状态确实清空


def test_default_gains_are_damped_in_simple_lateral_model():
    """默认 kp/kd 不应该把一次横向偏移变成来回画龙。"""
    plant = SteerPlant(speed_exponent=0.0)
    ctl = SteerController(plant, SteerConfig(kff=0.0))
    lateral, heading = 1.0, 0.05
    history: list[float] = []
    for _ in range(160):  # 8s @ 20Hz
        cmd = ctl.update(SteerObservation(
            lateral_error=-lateral / 3.5, heading_error=-heading, speed=100.0), 0.05)
        if cmd is not None:
            heading += math.copysign(
                plant.delta_yaw_for(cmd.hold_ms, 100.0), cmd.delta_yaw)
        lateral += 30.0 * math.sin(heading) * 0.05
        history.append(lateral)
    assert min(history) > -0.25      # 反向过冲不超过 25cm
    assert abs(history[-1]) < 0.10   # 8 秒内收敛


# ------------------------------------------------------------------- FastLoop

def test_loop_replay_commands_and_stats():
    source = ReplayEstimator([obs(0.4), obs(0.2), obs(0.0), obs(-0.2), obs(-0.4)])
    actuator = RecordingActuator()
    loop = FastLoop(source, controller(), actuator, control_hz=20)
    result = loop.run_steps(5)
    assert loop.ticks == 5
    assert loop.commands == sum(c is not None for c in result)
    assert loop.left > 0 and loop.right > 0
    assert loop.stats()["commands"] == loop.commands
    loop.close()


def test_loop_releases_when_observation_disappears():
    source = ReplayEstimator([obs(0.5)])
    actuator = RecordingActuator()
    loop = FastLoop(source, controller(), actuator, control_hz=20)
    loop.run_steps(1)
    assert loop.commands == 1
    loop.run_steps(1)          # 观测用完
    assert loop.stale == 1
    assert actuator.releases == 1
    loop.close()


def test_loop_offroad_releases_and_counts():
    source = ReplayEstimator([obs(0.0, offroad=True)])
    actuator = RecordingActuator()
    loop = FastLoop(source, controller(), actuator, control_hz=20)
    assert loop.run_steps(1)[0] is None
    assert loop.offroad == 1
    assert loop.commands == 0
    loop.close()


def test_loop_constant_source_with_explicit_missing():
    loop = FastLoop(ConstantEstimator(obs(0.3)),
                    controller(), RecordingActuator(), control_hz=20)
    assert loop.tick() is not None
    assert loop.tick(None) is None
    assert loop.stale == 1
    loop.close()


# ------------------------------------------------------------- Frame pipeline

class FakeCapture:
    def __init__(self, frame: Frame | None) -> None:
        self.frame = frame
        self.grabs = 0

    def grab(self):
        self.grabs += 1
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def latest(self):
        return self.frame

    def close(self):
        pass


def test_frame_state_source_dedups_and_rejects_stale():
    now = 100.0
    frame = Frame(seq=1, image=np.zeros((4, 4, 3), dtype=np.uint8),
                  timestamp=now - 1.0)  # 1 秒前的帧
    source = FrameStateSource(FakeCapture(frame), lambda _img: obs(0.1),
                              max_age_ms=150, clock=lambda: now)
    assert source.latest() is None
    assert source.stale == 1

    fresh = Frame(seq=2, image=np.zeros((4, 4, 3), dtype=np.uint8),
                  timestamp=now)
    source2 = FrameStateSource(FakeCapture(fresh), lambda _img: obs(0.1),
                               max_age_ms=150, clock=lambda: now)
    first = source2.latest()
    assert first is not None and first.seq == 2
    assert source2.latest() is None  # 同一帧不重复决策


def test_capture_thread_keeps_latest_frame():
    class FakeCamera:
        def __init__(self):
            self.n = 0
            self.closed = False

        def grab(self):
            self.n += 1
            return np.full((2, 2, 3), self.n, dtype=np.uint8)

        def close(self):
            self.closed = True

    cam = FakeCamera()
    thread = CaptureThread(fps=100, factory=lambda *_: cam).start()
    try:
        deadline = time.time() + 2.0
        while thread.latest() is None and time.time() < deadline:
            time.sleep(0.01)
        frame = thread.latest()
        assert frame is not None
        assert thread.frames >= 1
        assert frame.image.shape == (2, 2, 3)
    finally:
        thread.stop()
    assert cam.closed


# ---------------------------------------------------------- Executor actuator

class FakeExecutor:
    actuates = True

    def __init__(self) -> None:
        self.commands: list[tuple[str, str | None]] = []

    def execute(self, cmd) -> bool:
        self.commands.append((cmd.op, cmd.key))
        return True

    def close(self) -> None:
        pass


def test_executor_actuator_presses_and_releases_with_hold():
    fake = FakeExecutor()
    actuator = ExecutorKeyActuator(fake, poll_s=0.001)
    try:
        actuator.press("left", 50)
        time.sleep(0.01)
        actuator.press("right", 50)   # 打断左键
        assert actuator.wait_idle(1.0)
    finally:
        actuator.close()
    ops = [c for c in fake.commands if c[0] in ("key_down", "key_up")]
    assert ("key_down", "left") in ops
    assert ("key_up", "left") in ops
    assert ("key_down", "right") in ops
    assert ("key_up", "right") in ops
    assert ops[-2:] == [("key_down", "right"), ("key_up", "right")]


class TimedExecutor:
    actuates = True

    def __init__(self) -> None:
        self.events: list[tuple[float, str]] = []

    def execute(self, cmd) -> bool:
        self.events.append((time.perf_counter(), cmd.op))
        return True

    def close(self) -> None:
        pass


def test_executor_actuator_hold_duration_is_accurate():
    """按住时长不能被 queue.wait 的 ~15ms 粒度拉长。"""
    fake = TimedExecutor()
    actuator = ExecutorKeyActuator(fake, poll_s=0.002)
    try:
        actuator.press("left", 40)
        assert actuator.wait_idle(1.0)
    finally:
        actuator.close()
    down = [t for t, op in fake.events if op == "key_down"][0]
    up = [t for t, op in fake.events if op == "key_up"][0]
    assert 0.020 <= up - down <= 0.080


def test_build_fast_executor_disables_arpg_limits_and_mash():
    ex = build_fast_executor(ExecutorConfig(backend="dryrun"))
    try:
        assert ex.cfg.min_action_interval_ms == 0
        assert ex.cfg.max_actions_per_sec == 120
        assert ex.cfg.mash.enabled is False
    finally:
        ex.close()


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def test_offroad_recovery_runs_brake_reverse_steer_and_reset():
    clock = FakeClock()
    actuator = RecordingActuator()
    cfg = RecoveryConfig(
        brake_ms=100, reverse_ms=200, steer_ms=100, settle_s=0.1,
        reset_ms=50, cooldown_s=1.0, max_cycles=2,
    )
    recovery = OffroadRecovery(cfg, actuator, clock=clock)

    assert recovery.update(0.5, True) is True          # brake
    clock.advance(0.11)
    assert recovery.update(0.5, True) is True          # reverse
    clock.advance(0.21)
    assert recovery.update(0.5, True) is True          # steer right
    clock.advance(0.11)
    assert recovery.update(0.5, True) is True          # settle
    clock.advance(0.11)
    assert recovery.update(0.5, True) is True          # 第二轮 brake
    clock.advance(0.11)
    assert recovery.update(0.5, True) is True          # 第二轮 reverse
    clock.advance(0.21)
    assert recovery.update(0.5, True) is True          # 第二轮 steer
    clock.advance(0.11)
    assert recovery.update(0.5, True) is True          # settle
    clock.advance(0.11)
    assert recovery.update(0.5, True) is True          # 用完轮数 → reset
    clock.advance(0.06)
    assert recovery.update(0.5, True) is True          # 冷却中，仍接管
    assert recovery.active is False
    assert recovery.resets == 1

    keys = [event.key for event in actuator.events]
    assert keys == ["down", "s", "right", "down", "s", "right", "r"]


def test_offroad_recovery_returns_control_when_back_on_track():
    clock = FakeClock()
    recovery = OffroadRecovery(RecoveryConfig(
        brake_ms=50, reverse_ms=50, steer_ms=50, settle_s=0.05), RecordingActuator(),
        clock=clock)
    recovery.update(0.0, True)
    for _ in range(4):
        clock.advance(0.06)
        recovery.update(0.0, False)
    assert recovery.active is False
    assert recovery.update(0.0, False) is False


class FakeRecovery:
    def __init__(self) -> None:
        self.calls: list[tuple[float, bool]] = []

    def update(self, error: float, offroad: bool) -> bool:
        self.calls.append((error, offroad))
        return offroad

    def status(self) -> dict:
        return {"fake": True}


def test_loop_delegates_offroad_to_recovery():
    source = ReplayEstimator([SteerObservation(offroad=True)])
    recovery = FakeRecovery()
    loop = FastLoop(source, controller(), RecordingActuator(),
                    recovery=recovery)  # type: ignore[arg-type]
    assert loop.run_steps(1)[0] is None
    assert loop.commands == 0
    assert loop.offroad == 1
    assert recovery.calls == [(0.0, True)]
    assert loop.stats()["recovery"] == {"fake": True}
    loop.close()


def test_fastloop_config_bridges_to_components():
    cfg = FastLoopConfig(
        control_hz=30, left_key="a", right_key="d",
        plant={"gain_rad_per_s": 2.0, "dead_ms": 12.0},
        controller={"kp": 4.0, "max_hold_ms": 30.0},
    )
    plant = plant_from_config(cfg)
    assert plant.gain_rad_per_s == 2.0
    assert plant.dead_ms == 12.0
    ctl = controller_from_config(cfg)
    assert ctl.cfg.kp == 4.0
    assert ctl.cfg.max_hold_ms == 30.0
    assert (ctl.cfg.left_key, ctl.cfg.right_key) == ("a", "d")

    rec_cfg = FastLoopConfig(
        left_key="a", right_key="d",
        recovery={"brake_key": "space", "reverse_key": "s2",
                  "reset_key": "", "max_cycles": 3},
    )
    rec = recovery_from_config(rec_cfg)
    assert rec.brake_key == "space"
    assert rec.reverse_key == "s2"
    assert rec.reset_key == ""
    assert rec.max_cycles == 3
    assert (rec.steer_left_key, rec.steer_right_key) == ("a", "d")
