"""End-to-end & unit tests for synced WoW gameplay demo recorder and offline analyzer."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

from tests.test_wow_replay_vision_fixes import _draw_shaded_wow_minimap_arrow
from tools.wow_analyze_demo import analyze_demo
from tools.wow_record_demo import InputTracker, RawMouseObserver


def test_input_tracker_records_holds_clicks_and_raw_camera_turns() -> None:
    tr = InputTracker()

    # Press W and RMB, drag camera right by +120px while holding RMB
    e1 = tr.update(
        100,
        keys_now={"W"},
        mouse_now={"RMB"},
        cursor_xy=(640, 480),
        client_wh=(1280, 960),
        raw_dx=40,
        raw_dy=-6,
    )
    assert any(e["type"] == "key_down" and e["key"] == "W" for e in e1)
    assert any(e["type"] == "mouse_down" and e["button"] == "RMB" and e["nxy"] == [0.5, 0.5] for e in e1)

    e2 = tr.update(
        150,
        keys_now={"W"},
        mouse_now={"RMB"},
        cursor_xy=(640, 480),
        client_wh=(1280, 960),
        raw_dx=80,
        raw_dy=2,
        raw_wheel=1,
    )
    assert any(e["type"] == "mouse_turn" and e["button"] == "RMB" and e["dx"] == 120 and e["dy"] == -4 for e in e2)
    assert any(e["type"] == "mouse_wheel" and e["delta"] == 1 for e in e2)

    deltas = tr.consume_frame_deltas()
    assert deltas == {"rmb_dx": 120, "rmb_dy": -4, "lmb_dx": 0, "lmb_dy": 0, "wheel": 1}

    # Release W and RMB at t=450 -> exact hold_ms = 350
    e3 = tr.update(
        450,
        keys_now=set(),
        mouse_now=set(),
        cursor_xy=(640, 480),
        client_wh=(1280, 960),
    )
    ku = next(e for e in e3 if e["type"] == "key_up" and e["key"] == "W")
    mu = next(e for e in e3 if e["type"] == "mouse_up" and e["button"] == "RMB")
    assert ku["hold_ms"] == 350
    assert mu["hold_ms"] == 350

    # Focus loss cleanly releases held keys
    tr.update(500, keys_now={"W", "D"}, mouse_now={"LMB"}, cursor_xy=(100, 100), client_wh=(1280, 960))
    rel = tr.release_all(620, reason="focus_lost")
    assert len(rel) == 3 and all(e["hold_ms"] == 120 and e["reason"] == "focus_lost" for e in rel)
    assert tr.held_keys == [] and tr.held_mouse == []


def test_raw_mouse_observer_registers_cleanly_on_windows() -> None:
    if sys.platform != "win32":
        return
    obs = RawMouseObserver()
    try:
        ok = obs.start(timeout=2.0)
        assert ok is True, f"RawMouseObserver failed on Windows: {obs.error}"
        dx, dy, wh = obs.drain()
        assert isinstance(dx, int) and isinstance(dy, int) and isinstance(wh, int)
    finally:
        obs.close()


def test_analyze_demo_end_to_end_calibrates_turns_and_renders_annotated_video(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo-test"
    demo_dir.mkdir(parents=True, exist_ok=True)
    fps = 10.0
    w, h = 1280, 960
    writer = cv2.VideoWriter(str(demo_dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()

    # Build 20 synthetic outdoor frames:
    #   frames 0..9 : smooth W walk at heading 90 deg (no turn)
    #   frames 10..14: D keyboard turn at +18 deg/frame (+180 deg/s)
    #   frames 15..19: RMB mouse turn with rmb_dx=+60 px & +18 deg/frame (~30 deg / 100px)
    frame_recs = []
    hdg = 90.0
    for i in range(20):
        frame = np.full((h, w, 3), (48, 78, 52), dtype=np.uint8)
        # Mild sky strip at top so OpenCV corridor sees open horizon
        frame[: int(h * 0.25), :] = (165, 130, 105)
        keys: list[str] = []
        mouse: list[str] = []
        rmb_dx = 0
        if i < 10:
            keys = ["W"]
        elif i < 15:
            keys = ["W", "D"]
            hdg = (hdg + 18.0) % 360.0
        else:
            keys = ["W"]
            mouse = ["RMB"]
            rmb_dx = 60
            hdg = (hdg + 18.0) % 360.0
        _draw_shaded_wow_minimap_arrow(frame, hdg)
        writer.write(frame)
        frame_recs.append(
            {
                "frame_idx": i,
                "t_ms": int(i * 100),
                "w": w,
                "h": h,
                "keys": keys,
                "mouse": mouse,
                "cursor": [640, 480],
                "rmb_dx": rmb_dx,
                "rmb_dy": 0,
                "lmb_dx": 0,
                "lmb_dy": 0,
                "wheel": 0,
            }
        )
    writer.release()

    (demo_dir / "frames.jsonl").write_text(
        "\n".join(json.dumps(r) for r in frame_recs) + "\n", encoding="utf-8"
    )
    (demo_dir / "events.jsonl").write_text(
        json.dumps({"t_ms": 500, "type": "bookmark", "index": 1, "frame_idx": 5}) + "\n",
        encoding="utf-8",
    )
    (demo_dir / "meta.json").write_text(
        json.dumps({"fps": fps, "frames": len(frame_recs), "video_wh": [w, h]}),
        encoding="utf-8",
    )

    summary = analyze_demo(demo_dir, render_video=True, use_depth=False)
    assert summary["processed_frames"] == 20
    hp = summary["human_movement_profile"]
    assert hp["w_walk_pct"] == 100.0
    assert hp["ad_key_turn_pct"] == 25.0
    assert hp["w_plus_rmb_steer_pct"] == 25.0
    # Simulated A/D turn rate is 180 deg/s; simulated RMB sensitivity is 30 deg / 100px
    assert hp["ad_turn_rate_median_dps"] is not None
    assert 130.0 <= hp["ad_turn_rate_median_dps"] <= 230.0, hp
    assert hp["rmb_deg_per_100px_median"] is not None
    assert 20.0 <= hp["rmb_deg_per_100px_median"] <= 42.0, hp

    # Artifacts & bookmark frame exported cleanly
    assert (demo_dir / "analysis" / "summary.json").is_file()
    assert (demo_dir / "analysis" / "summary.md").is_file()
    assert (demo_dir / "analysis" / "timeline.jsonl").is_file()
    assert (demo_dir / "analysis" / "annotated.mp4").is_file()
    assert any((demo_dir / "analysis" / "mismatches").glob("*user_bookmark.jpg"))


def test_full_telemetry_keyframes_sha256_raw_backup_and_addon_backup(tmp_path: Path) -> None:
    """Verify rich telemetry capture, lossless keyframe triggers, immutable SHA-256 raw backup,
    and timestamped non-destructive addon backup in install_addon()."""
    from scripts.wow_leveler import install_addon
    from tests.test_wow_leveler import _encode_bits
    from tools.wow_record_demo import (
        _detect_keyframe_reason,
        _lamp_to_dict,
        _sha256_file,
        write_raw_archive_manifest,
    )
    from visor.games.status_lamps import encode_compact_v3_rows

    # 1) Full 50+ field VisorField v3 telemetry extraction directly from raw frame
    r0 = [False] * 29
    r0[0] = True   # ready
    r0[1] = True   # combat
    r0[15] = True  # beat
    r0[24] = True  # dialog_open
    r0[25] = True  # target_attackable
    r1 = _encode_bits(32560, 16) + _encode_bits(round(30.5 / 100.0 * 4095), 12) + _encode_bits(round(66.2 / 100.0 * 4095), 12)
    r2 = _encode_bits(78, 7) + _encode_bits(52, 7) + _encode_bits(4, 5)
    r3 = _encode_bits(7, 6) + _encode_bits(61, 7) + _encode_bits(44, 7) + _encode_bits(6, 6) + [False, False, True, True, True, False, False, True, True, True]
    row_a, row_b = encode_compact_v3_rows(
        [
            r0, r1, r2, r3,
            _encode_bits(173, 8) + _encode_bits(3, 4),
            _encode_bits(197, 8) + _encode_bits(25, 8),
            _encode_bits(165, 8) + _encode_bits(12, 5) + [True, False, False],
            _encode_bits(212, 8) + [False] * 38,
            _encode_bits(176, 8) + _encode_bits(6, 6) + _encode_bits(3, 4) + [True, True] + _encode_bits(2, 3) + [True],
            _encode_bits(178, 8) + [False] * 24,
            _encode_bits(179, 8) + _encode_bits(4, 6) + _encode_bits(42, 7) + [True, True, False],
            _encode_bits(181, 8) + _encode_bits(0, 3) + _encode_bits(0, 2) + [True, True, True],
            _encode_bits(182, 8) + _encode_bits(10, 8) + [False] * 16,
            _encode_bits(183, 8) + _encode_bits(0, 7) + [False] + _encode_bits(4, 4) + _encode_bits(2, 4) + _encode_bits(9, 7) + [False],
        ]
    )
    raw_frame = np.full((960, 1280, 3), (40, 50, 42), dtype=np.uint8)
    for i in range(len(row_a)):
        cx = 598 + i * 6
        raw_frame[3:9, cx : cx + 6] = row_a[i]
        raw_frame[12:18, cx : cx + 6] = row_b[i]

    td = _lamp_to_dict(raw_frame)
    assert td is not None
    assert len(td) >= 45, f"Expected rich 45+ field telemetry dict, got {len(td)}"
    assert td["hp"] == 78 and td["pwr"] == 52 and td["lvl"] == 7 and td["xp"] == 61
    assert td["combat"] is True and td["dialog_open"] is True and td["melee"] is True
    assert td["tgt_q"] is True and td["qdone"] is True and td["err"] == "F"
    assert td["bags"] == 12 and td["q_rem"] == 4 and td["stock"] == [4, 2, 9]

    # 2) Keyframe triggers catch bookmarks, state transitions, clicks, and periodic snapshots
    assert _detect_keyframe_reason(
        frame_idx=0, now=1.0, last_kf_at=0.0, last_click_kf_at=0.0, keyframe_sec=4.0,
        bookmarked_since_frame=False, clicked_since_frame=False, lamp_prev=None, lamp_now=None,
    ) == "session_start"
    assert _detect_keyframe_reason(
        frame_idx=10, now=2.0, last_kf_at=1.9, last_click_kf_at=0.0, keyframe_sec=4.0,
        bookmarked_since_frame=True, clicked_since_frame=False, lamp_prev=td, lamp_now=td,
    ) == "bookmark"
    td_idle = dict(td, combat=False)
    assert _detect_keyframe_reason(
        frame_idx=11, now=2.1, last_kf_at=2.0, last_click_kf_at=0.0, keyframe_sec=4.0,
        bookmarked_since_frame=False, clicked_since_frame=False, lamp_prev=td_idle, lamp_now=td,
    ) == "combat_enter"
    assert _detect_keyframe_reason(
        frame_idx=12, now=2.2, last_kf_at=2.1, last_click_kf_at=1.0, keyframe_sec=4.0,
        bookmarked_since_frame=False, clicked_since_frame=True, lamp_prev=td, lamp_now=td,
    ) == "mouse_click"
    assert _detect_keyframe_reason(
        frame_idx=50, now=6.5, last_kf_at=2.0, last_click_kf_at=2.0, keyframe_sec=4.0,
        bookmarked_since_frame=False, clicked_since_frame=False, lamp_prev=td, lamp_now=td,
    ) == "periodic"

    # 3) SHA-256 raw archive manifest stays 100% intact before and after analyze_demo()
    arc = tmp_path / "demo-raw-archive"
    (arc / "raw_keyframes").mkdir(parents=True)
    cv2.imwrite(str(arc / "raw_keyframes" / "kf_000000_0ms_session_start.png"), raw_frame)
    wr = cv2.VideoWriter(str(arc / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1280, 960))
    wr.write(raw_frame)
    wr.release()
    (arc / "frames.jsonl").write_text(
        json.dumps({"frame_idx": 0, "t_ms": 0, "keys": ["W"], "mouse": [], "lamp": td, "keyframe_reason": "session_start"}) + "\n",
        encoding="utf-8",
    )
    (arc / "events.jsonl").write_text("", encoding="utf-8")
    (arc / "keyframes.jsonl").write_text(
        json.dumps({"frame_idx": 0, "t_ms": 0, "reason": "session_start", "path": "raw_keyframes/kf_000000_0ms_session_start.png"}) + "\n",
        encoding="utf-8",
    )
    meta = {"session_name": "demo-raw-archive", "fps": 10.0, "frames": 1, "keyframes": 1, "events": 0, "active_duration_s": 0.1}
    (arc / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    chk = write_raw_archive_manifest(arc, meta)
    assert chk.is_file() and (arc / "README_RAW_ARCHIVE.txt").is_file()
    before_hashes = {
        line.split("  ", 1)[1]: line.split("  ", 1)[0]
        for line in chk.read_text(encoding="utf-8").splitlines()
        if "  " in line
    }
    assert "video.mp4" in before_hashes and "frames.jsonl" in before_hashes
    assert "raw_keyframes/kf_000000_0ms_session_start.png" in before_hashes

    summary = analyze_demo(arc, render_video=False, use_depth=False)
    assert summary["telemetry_coverage"]["has_sha256_manifest"] is True
    assert summary["telemetry_coverage"]["combat_frames"] == 1
    assert summary["telemetry_coverage"]["dialog_frames"] == 1
    assert summary["telemetry_coverage"]["lossless_keyframes_by_reason"]["session_start"] == 1
    # Verify every single raw file hash is byte-for-byte unchanged after analysis!
    for rel, expected_sha in before_hashes.items():
        assert _sha256_file(arc / rel) == expected_sha, f"Raw backup file was mutated: {rel}"

    # 4) install_addon() creates non-destructive timestamped backups under _backups/
    fake_wow = tmp_path / "FakeWoW"
    fake_wow.mkdir()
    (fake_wow / "WoW.exe").write_bytes(b"MZ")
    old_dir = fake_wow / "Interface" / "AddOns" / "VisorField"
    old_dir.mkdir(parents=True)
    (old_dir / "VisorField.lua").write_text("-- original v2 backup content", encoding="utf-8")
    dst = install_addon(str(fake_wow))
    assert (dst / "VisorField.lua.bak").read_text(encoding="utf-8") == "-- original v2 backup content"
    baks = list((dst / "_backups").glob("VisorField.lua.*.bak"))
    assert len(baks) == 1 and baks[0].read_text(encoding="utf-8") == "-- original v2 backup content"
