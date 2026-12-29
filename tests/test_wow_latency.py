"""Frame ownership, measurement reuse and dispatch ordering without desktop input."""
from types import SimpleNamespace
import threading

import numpy as np

from scripts import wow_bot
from tools.wow_run_report import frame_stats
from visor.agent.capture import MsseCapture
from visor.games.status_lamps import _cap_masks
from visor.games.wow_classic import lamp_state
from visor.games.wow_classic.camera_io import LatestFrameCamera
from visor.games.wow_classic.clean_bot import BotStep
from visor.protocol import Command


def test_mss_conversion_preserves_bgr_and_does_not_borrow_next_buffer():
    raw = np.random.default_rng(5).integers(256, size=(35, 77, 4), dtype=np.uint8)
    capture = object.__new__(MsseCapture)
    capture._bbox = {}
    capture._sct = SimpleNamespace(grab=lambda _: raw)
    frame = capture.grab()
    assert frame.flags.c_contiguous and not np.shares_memory(raw, frame)
    np.testing.assert_array_equal(frame, raw[:, :, :3])
    raw.fill(0)
    assert frame.any()


def test_colour_masks_match_strict_signed_thresholds_on_strided_pixels():
    image = np.random.default_rng(3).integers(256, size=(240, 401, 3), dtype=np.uint8)
    roi = image[:, :381]
    roi[0, :6] = [(95, 0, 255), (96, 40, 96), (96, 41, 96),
                  (255, 95, 0), (96, 96, 40), (96, 96, 41)]
    pink, cyan = _cap_masks(roi)
    b, g, r = roi.astype(np.int16).transpose(2, 0, 1)
    np.testing.assert_array_equal(pink > 0, (r-g > 55) & (b-g > 55) & (r > 95) & (b > 95))
    np.testing.assert_array_equal(cyan > 0, (g-r > 55) & (b-r > 55) & (g > 95) & (b > 95))


def test_minimap_cache_expires_on_new_tick_even_when_buffer_is_reused():
    calls = []

    @lamp_state._once_per_frame
    def read(image):
        calls.append(int(image[0, 0]))
        return calls[-1] or None

    frame = np.zeros((2, 2), dtype=np.uint8)
    with lamp_state.frame_measurements(frame):
        assert read(frame) is None and read(frame) is None
        assert read(np.ones_like(frame)) == 1
    frame.fill(2)
    with lamp_state.frame_measurements(frame):
        assert read(frame) == read(frame) == 2
    assert calls == [0, 1, 2]


def test_camera_waits_for_new_id_and_keeps_prior_frame_stable():
    from queue import Queue
    stream = Queue()
    cam = LatestFrameCamera(SimpleNamespace(read=lambda: stream.get(), release=lambda: None)).start()
    first = np.full((320, 420, 3), 12, dtype=np.uint8)
    try:
        stream.put((True, first))
        borrowed, fid, captured = cam.read_latest(timeout=2, copy=False)
        assert fid == 1 and np.shares_memory(first, borrowed) and not borrowed.flags.writeable
        assert cam.read_latest(after_id=fid, timeout=0) == (None, 0, 0.)
        owned, same_id, same_time = cam.read_latest(timeout=0)
        owned.fill(99)
        assert (same_id, same_time) == (fid, captured) and first[0, 0, 0] == 12
        stream.put((True, np.full_like(first, 77)))
        fresh, next_id, later = cam.read_latest(after_id=fid, timeout=2, copy=False)
        assert next_id > fid and later >= captured
        assert fresh[0, 0, 0] == 77 and borrowed[0, 0, 0] == 12
    finally:
        cam._stop.set()
        stream.put((False, None))
        cam.close()


def test_camera_close_wakes_a_waiting_consumer():
    cam = LatestFrameCamera(SimpleNamespace(release=lambda: None))
    results = []
    reader = threading.Thread(target=lambda: results.append(cam.read_latest(timeout=5)), daemon=True)
    reader.start()
    cam.close()
    reader.join(1)
    assert results == [(None, 0, 0.)]


def test_tick_charges_processing_once_and_does_not_catch_up(monkeypatch):
    delays = []
    clock = SimpleNamespace(monotonic=lambda: 5.125, sleep=delays.append)
    monkeypatch.setattr(wow_bot, "time", clock)
    wow_bot._wait_next_tick(5, .25)
    wow_bot._wait_next_tick(5, .125)
    wow_bot._wait_next_tick(5, .06)
    assert delays == [.125]


def test_release_does_not_wait_for_an_inter_command_delay(monkeypatch):
    events = []
    monkeypatch.setattr(wow_bot, "time", SimpleNamespace(monotonic=lambda: 5., sleep=events.append))
    res = BotStep("WAIT", "", [Command(op="key_up", key="W"), Command(op="stop_all")])
    wow_bot._emit_batch(lambda cmd: events.append(cmd.op), None, res, None, None, None, pc=True)
    assert events == ["key_up", "stop_all"]


def test_pc_loop_dispatches_before_debug_jpeg_and_preserves_receipts(monkeypatch, tmp_path):
    from tools.wow_latency_bench import frames, replay
    from tools.wow_run_report import action_timeline, load_sessions

    order = []
    actual_emit = wow_bot._emit_batch
    actual_raw = wow_bot._DebugFrameRecorder.raw

    def emit(send, logger, *args, **kwargs):
        receipt = actual_emit(send, logger, *args, **kwargs)
        if receipt["completed"]:
            order.append((logger.step_id, "input"))
        return receipt

    def raw(self, image, run, step):
        order.append((step, "jpeg"))
        return actual_raw(self, image, run, step)

    monkeypatch.setattr(wow_bot, "_emit_batch", emit)
    monkeypatch.setattr(wow_bot._DebugFrameRecorder, "raw", raw)
    replay(list(frames()), tmp_path)
    assert order[:2] == [(1, "input"), (1, "jpeg")]
    actions = action_timeline(load_sessions(tmp_path / "log.jsonl")[0])
    assert actions and all(row["status"] == "completed" for row in actions)


def test_runtime_report_counts_one_dispatch_per_frame_and_host_cpu():
    steps = [dict(host_wall_s=10, host_cpu_s=8, decode_ms=1),
             dict(host_wall_s=12, host_cpu_s=11, decode_ms=2)]

    def action(step, delay, state="COMBAT", status="completed"):
        return dict(action_plan=dict(source_step=step, captured_at=2, state=state),
                    action_receipt=dict(started_at=2+delay, status=status))

    stats = frame_stats(steps, [action(1, .1), action(1, .02), action(2, .04),
                                action(3, .5, "AUX"), action(4, .6, status="cancelled")])
    assert stats["cpu_cores"] == 1.5 and stats["p95_ms"]["decode_ms"] == 2
    assert stats["dispatch_frames"] == 2 and stats["dispatch_p95_ms"] == 40
    assert frame_stats([{}], [])["cpu_cores"] is None
