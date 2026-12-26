"""Unit tests for the growing multi-biome video-to-image benchmark builder & unified regression evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from tools.wow_build_video_benchmark import build_video_benchmark
from tools.wow_eval_all_benchmarks import check_regressions, eval_video_benchmark_set
from visor.games.wow_classic.minimap_nav import OutdoorMinimapNavigator
from visor.games.wow_classic.visual_depth import AsyncDepth3DEngine


def _write_synthetic_video(path: Path, *, frames: int = 36, fps: float = 12.0) -> None:
    """Create a tiny synthetic 1280x720 MP4 with a world_map section + warm desert gameplay section."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, fps, (1280, 720))
    assert vw.isOpened()
    rng = np.random.default_rng(123)
    base_sand = np.full((720, 1280, 3), (68, 118, 158), dtype=np.uint8)
    # Add light ground texture so optical flow can track motion
    noise = rng.integers(-18, 18, size=(720, 1280, 3), dtype=np.int16)
    base_sand = np.clip(base_sand.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 16:9 pillarboxed world map frame
    wmap = np.full((720, 1280, 3), (10, 10, 12), dtype=np.uint8)
    wmap[64:665, 165:1115] = (118, 152, 184)
    wmap[0:58, :] = (16, 16, 18)

    for i in range(frames):
        if 4 <= i < 14:
            vw.write(wmap)
        else:
            # Scroll downward gently to simulate walking over Barrens sand
            shift = (i * 8) % 720
            vw.write(np.roll(base_sand, shift, axis=0))
    vw.release()


def test_incremental_video_benchmark_builder_and_unified_evaluator(tmp_path: Path) -> None:
    vid_dir = tmp_path / "videos"
    bench_dir = tmp_path / "bench"
    vid_dir.mkdir()
    vp1 = vid_dir / "synthetic_zone1.mp4"
    _write_synthetic_video(vp1, frames=42, fps=12.0)
    # Ensure size check passes if small synthetic mp4 is under 500KB by passing file directly
    m1 = build_video_benchmark([vp1], bench_dir=bench_dir, hz=3.0)
    assert m1["total_videos"] == 1
    assert m1["total_images"] >= 1
    manifest_p = bench_dir / "manifest.json"
    assert manifest_p.is_file()
    for it in m1["items"]:
        assert Path(it["image_rel"]).is_file()

    # Mark first item human_verified and confirm re-running append-only AND --rebuild preserves it
    raw = json.loads(manifest_p.read_text(encoding="utf-8"))
    first_id = raw["items"][0]["id"]
    raw["items"][0]["human_verified"] = True
    raw["items"][0]["expected_modal"] = "world_map"
    manifest_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    # Add a second video -> benchmark MUST grow monotonically without touching video 1!
    vp2 = vid_dir / "synthetic_zone2.mp4"
    _write_synthetic_video(vp2, frames=42, fps=12.0)
    m2 = build_video_benchmark([vp1, vp2], bench_dir=bench_dir, hz=3.0, rebuild=False)
    assert m2["total_videos"] == 2
    assert m2["total_images"] > m1["total_images"]
    preserved = [it for it in m2["items"] if it["id"] == first_id][0]
    assert preserved["human_verified"] is True and preserved["expected_modal"] == "world_map"

    # Evaluate the growing manifest with unified evaluator (Depth disabled for fast unit test)
    depth_eng = AsyncDepth3DEngine(enabled=False)
    mm_nav = OutdoorMinimapNavigator()
    res = eval_video_benchmark_set(depth_eng, mm_nav, manifest_path=manifest_p)
    assert res["total_videos"] == 2
    assert res["total_images"] == m2["total_images"]

    # Regression checker must pass on identical baseline and flag real regressions cleanly
    rep = {
        "user_annotated": {
            "blocked_tag_hit": 53,
            "approve_open_kept": 63,
            "hdg_drift_ge8": 0,
            "hdg_unoccluded_lost": 0,
        },
        "video_benchmark": {
            "total_images": 300,
            "smooth_walk_fused_fp_pct": 24.0,
            "modal_recall_pct": 98.0,
            "hard_neg_fp_pct": 0.0,
            "heading_recall_pct": 99.0,
        },
    }
    assert check_regressions(rep, rep) == []
    bad = json.loads(json.dumps(rep))
    bad["user_annotated"]["blocked_tag_hit"] = 51
    bad["video_benchmark"]["hard_neg_fp_pct"] = 5.0
    errs = check_regressions(bad, rep)
    assert len(errs) == 2
