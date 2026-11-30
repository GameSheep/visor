"""视觉示教：参考轨加载、ORB 匹配、感知线程与逐拍回调。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from visor.fastloop import (
    FastLoop,
    Frame,
    PerceptionWorker,
    RecordingActuator,
    ReplayEstimator,
    SteerConfig,
    SteerController,
    SteerObservation,
    SteerPlant,
)
from visor.fastloop.reference import (
    ReferenceServoConfig,
    ReferenceServoEstimator,
    ReferenceTrack,
)


def _write_frame(path: Path, seed: int, width: int = 400, height: int = 240) -> None:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (7, 7), 0)
    cv2.imwrite(str(path), img)


def _track(tmp_path: Path, n: int = 4, width: int = 400) -> Path:
    root = tmp_path / "ref"
    root.mkdir()
    entries = []
    for i in range(n):
        name = f"{i:06d}.png"
        _write_frame(root / name, seed=100 + i, width=width)
        entries.append({"image": name, "target": [0.5, 0.35], "speed": 80.0})
    (root / "index.json").write_text(json.dumps(entries), encoding="utf-8")
    return root


def _shifted(path: Path, dx: int) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    matrix = np.float32([[1, 0, dx], [0, 1, 0]])
    return cv2.warpAffine(img, matrix, (img.shape[1], img.shape[0]),
                          borderMode=cv2.BORDER_REFLECT)


def test_reference_track_loads_metadata(tmp_path):
    root = _track(tmp_path, n=3)
    track = ReferenceTrack.load(root, width=400)
    assert len(track) == 3
    assert track.width == 400
    assert track.keyframes[0].target == (0.5, 0.35)
    assert track.keyframes[0].speed == 80.0
    assert track.keyframes[0].descriptors is not None


def test_reference_estimator_right_shift_positive_error(tmp_path):
    root = _track(tmp_path)
    track = ReferenceTrack.load(root, width=400)
    estimator = ReferenceServoEstimator(track, ReferenceServoConfig(width=400))
    estimator.reset(1)

    observation = estimator.estimate(_shifted(root / "000001.png", 10))

    assert observation is not None
    assert observation.valid
    assert observation.lateral_error > 0.01
    assert observation.confidence > 0
    assert estimator.last_index == 1


def test_reference_estimator_left_shift_negative_error(tmp_path):
    root = _track(tmp_path)
    track = ReferenceTrack.load(root, width=400)
    estimator = ReferenceServoEstimator(track, ReferenceServoConfig(width=400))
    estimator.reset(1)

    observation = estimator.estimate(_shifted(root / "000001.png", -10))

    assert observation is not None
    assert observation.lateral_error < -0.01


def test_reference_estimator_returns_none_on_blank(tmp_path):
    root = _track(tmp_path)
    estimator = ReferenceServoEstimator(
        ReferenceTrack.load(root, width=400), ReferenceServoConfig(width=400))

    blank = np.zeros((240, 400, 3), dtype=np.uint8)
    assert estimator.estimate(blank) is None
    assert estimator._misses >= 1  # noqa: SLF001


def test_reference_estimator_marks_offroad_after_consecutive_large_errors(tmp_path):
    root = _track(tmp_path)
    cfg = ReferenceServoConfig(width=400, offroad_error=0.02, offroad_frames=2)
    estimator = ReferenceServoEstimator(ReferenceTrack.load(root, width=400), cfg)
    frame = _shifted(root / "000000.png", 30)

    first = estimator.estimate(frame)
    second = estimator.estimate(frame)

    assert first is not None and second is not None
    assert first.offroad is False
    assert second.offroad is True


class TickingCapture:
    def __init__(self, *, stale_s: float = 0.0) -> None:
        self.seq = 0
        self.stale_s = stale_s

    def latest(self) -> Frame:
        self.seq += 1
        return Frame(seq=self.seq,
                     image=np.zeros((8, 8, 3), dtype=np.uint8),
                     timestamp=time.perf_counter() - self.stale_s)


def test_perception_worker_publishes_observation():
    worker = PerceptionWorker(
        TickingCapture(), lambda frame: SteerObservation(lateral_error=0.2),
        max_age_ms=200, poll_s=0.001).start()
    try:
        deadline = time.time() + 2
        while worker.latest() is None and time.time() < deadline:
            time.sleep(0.01)
        obs = worker.latest()
        assert obs is not None and obs.lateral_error == 0.2
        assert worker.stats()["frames"] >= 1
    finally:
        worker.stop()


class EstimatorObject:
    """和视觉估计器一样用 `.estimate(frame)`，不是可调用对象。"""

    last_index = 0
    last_inliers = 0

    def estimate(self, frame):
        return SteerObservation(lateral_error=-0.15)


def test_perception_worker_accepts_estimate_method():
    worker = PerceptionWorker(
        TickingCapture(), EstimatorObject(), max_age_ms=200, poll_s=0.001).start()
    try:
        deadline = time.time() + 2
        while worker.latest() is None and time.time() < deadline:
            time.sleep(0.01)
        obs = worker.latest()
        assert obs is not None and obs.lateral_error == -0.15
    finally:
        worker.stop()


def test_perception_worker_drops_stale_frames():
    worker = PerceptionWorker(
        TickingCapture(stale_s=1.0),
        lambda frame: SteerObservation(lateral_error=0.2),
        max_age_ms=50, poll_s=0.001).start()
    try:
        deadline = time.time() + 2
        while worker.stats()["stale"] == 0 and time.time() < deadline:
            time.sleep(0.01)
        assert worker.latest() is None
        assert worker.stats()["stale"] >= 1
    finally:
        worker.stop()


def _controller() -> SteerController:
    return SteerController(SteerPlant(), SteerConfig(
        kp=2.5, kd=0.0, slew_rate=0.0, error_lpf=1.0, deadband=0.02))


def test_fastloop_on_tick_reports_observation_and_command():
    calls: list[tuple] = []
    loop = FastLoop(
        ReplayEstimator([SteerObservation(lateral_error=0.3, speed=100)]),
        _controller(), RecordingActuator(),
        on_tick=lambda obs, cmd: calls.append((obs, cmd)),
    )
    loop.run_steps(1)
    assert len(calls) == 1
    assert calls[0][0] is not None
    assert calls[0][1] is not None
    loop.close()


def test_reference_estimator_reports_lost_as_offroad(tmp_path):
    root = _track(tmp_path)
    cfg = ReferenceServoConfig(width=400, lost_offroad_after=2)
    estimator = ReferenceServoEstimator(ReferenceTrack.load(root, width=400), cfg)
    blank = np.zeros((240, 400, 3), dtype=np.uint8)

    assert estimator.estimate(blank) is None
    lost = estimator.estimate(blank)
    assert lost is not None and lost.offroad is True


def test_reference_track_rejects_bad_roi(tmp_path):
    root = _track(tmp_path)
    with pytest.raises(ValueError):
        ReferenceTrack.load(root, roi=(0.5, 0.0, 0.2, 1.0))


def test_reference_estimator_width_mismatch_is_rejected(tmp_path):
    root = _track(tmp_path)
    track = ReferenceTrack.load(root, width=400)
    with pytest.raises(ValueError):
        ReferenceServoEstimator(track, ReferenceServoConfig(width=320))
