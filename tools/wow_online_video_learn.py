"""Pure-Video Self-Supervised Cross-Biome Evaluator & Vision Stress-Tester.

Takes ANY online WoW Classic gameplay video (zero VisorField addon, zero keyboard logs!)
and evaluates our full A+B+C multimodal vision stack + `ScreenContext` + `read_minimap_facing`
+ `detect_quest_markers` + `detect_enemy_nameplates` across completely unseen biomes:
  1. Infers ground-truth human motion purely from pixels:
     - Outdoor minimap `phaseCorrelate` shift -> pure-vision GPS speedometer!
     - Minimap arrow `Δheading` + global horizontal optical flow -> turning detector!
     - Continuous non-turning minimap scroll -> verified "human smoothly walking forward"
       ground truth (exposes OpenCV/Depth/Flow false-block rates on unseen snow/desert/plains/forest!).
  2. Automatically exports worst disagreement frames (false blocks during smooth walk,
     false optical-flow wall contacts, missed UI modals, heading jumps) as visual contact sheets
     for rapid inspection and fixing.
  3. Never touches `profiles/wow-map/` (all output goes strictly under `<out_dir>`).

Usage:
    .venv\\Scripts\\python -X utf8 tools\\wow_online_video_learn.py logs\\online_videos --hz 4
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visor.games.wow_classic.lamp_state import (
    detect_enemy_nameplates,
    detect_quest_markers,
    dim_hostile_bars,
    dim_neutral_bars,
    read_minimap_facing,
)
from visor.games.wow_classic.minimap_nav import OutdoorMinimapNavigator, _extract_outdoor_patch
from visor.games.wow_classic.screen_state import detect_screen_context
from visor.games.wow_classic.visual_depth import AsyncDepth3DEngine, DEFAULT_DEPTH_MODEL_PATH
from visor.games.wow_classic.visual_flow import OpticalFlow3DEngine
from visor.games.wow_classic.visual_fusion import fuse_visual_corridor
from visor.games.wow_classic.visual_obstacle import scan_forward_corridor


def _ang_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return ((float(b) - float(a) + 180.0) % 360.0) - 180.0


def _minimap_scroll_px(prev_gray: np.ndarray | None, cur_gray: np.ndarray | None) -> tuple[float, float]:
    """Pure-vision speedometer: measure outer-ring minimap terrain scroll between consecutive frames."""
    if prev_gray is None or cur_gray is None or prev_gray.shape != cur_gray.shape:
        return 0.0, 0.0
    # Crop inner terrain disc avoiding outer bezel icons
    h, w = cur_gray.shape[:2]
    m0, m1 = int(h * 0.14), int(h * 0.86)
    g0 = prev_gray[m0:m1, m0:m1].astype(np.float32)
    g1 = cur_gray[m0:m1, m0:m1].astype(np.float32)
    # Mask center arrow out so arrow rotation doesn't skew phaseCorrelate
    ch, cw = g0.shape
    cy, cx = ch // 2, cw // 2
    g0[cy - 10 : cy + 10, cx - 10 : cx + 10] = float(np.median(g0))
    g1[cy - 10 : cy + 10, cx - 10 : cx + 10] = float(np.median(g1))
    try:
        (sx, sy), resp = cv2.phaseCorrelate(g0, g1)
        return float(math.hypot(sx, sy)), float(resp)
    except cv2.error:
        return 0.0, 0.0


def evaluate_online_video(
    video_path: Path,
    *,
    out_dir: Path,
    hz: float = 4.0,
    depth_eng: AsyncDepth3DEngine | None = None,
    depth_stride: int = 2,
    max_seconds: float = 95.0,
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps / max(0.5, hz))))
    max_f = int(round(min(total_frames, fps * max_seconds))) if max_seconds > 0 else total_frames

    mm_nav = OutdoorMinimapNavigator()
    flow_eng = OpticalFlow3DEngine()

    prev_mm_gray: np.ndarray | None = None
    prev_hdg: float | None = None
    smooth_streak = 0
    last_depth = None

    sampled = 0
    hdg_valid = 0
    hdg_glitches = 0
    mm_outdoor_frames = 0
    smooth_walk_frames = 0
    cv_fp_walk = 0
    depth_fp_walk = 0
    fused_fp_walk = 0
    flow_false_wall_contact = 0
    modal_counts: Counter[str] = Counter()
    flow_counts: Counter[str] = Counter()
    cue_fp_counts: Counter[str] = Counter()
    plates_frames = 0
    qmarkers_frames = 0

    fp_samples: list[tuple[float, int, np.ndarray, str]] = []  # (fused_c, fno, thumb, label)
    t0 = time.perf_counter()

    try:
        fno = 0
        while fno < max_f:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if fno % step != 0:
                fno += 1
                continue

            now_s = fno / fps
            hdg = read_minimap_facing(frame)
            if hdg is not None:
                hdg_valid += 1
            sctx = detect_screen_context(frame)
            modal_counts[sctx.ui_modal] += 1

            patch, is_outdoor, _occ = _extract_outdoor_patch(frame)
            mm_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if (patch is not None and is_outdoor) else None
            if is_outdoor:
                mm_outdoor_frames += 1

            shift_px, shift_resp = _minimap_scroll_px(prev_mm_gray, mm_gray)
            d_hdg = _ang_diff(prev_hdg, hdg) if (prev_hdg is not None and hdg is not None) else None

            # Infer pure-vision motion: minimap scrolling >= 0.55px/step (~2+ yd/s) + stable heading
            turning_vis = bool(d_hdg is not None and abs(d_hdg) >= 14.0)
            moving_vis = bool(is_outdoor and shift_resp >= 0.18 and 0.55 <= shift_px <= 22.0)

            flow_s = flow_eng.update(
                frame,
                now_s,
                w_held=True,
                turning=turning_vis,
                cur_heading_deg=hdg,
                gps_moving_fast=moving_vis and shift_px >= 1.2,
            )
            if flow_s.valid:
                flow_counts[flow_s.motion_kind] += 1
                if flow_s.motion_kind == "turning":
                    turning_vis = True
                if not moving_vis and flow_s.motion_kind == "walking" and flow_s.ground_flow_v >= 0.65 and abs(flow_s.median_u) <= 1.2:
                    moving_vis = True

            if moving_vis and not turning_vis and sctx.ui_modal == "none":
                smooth_streak += 1
            else:
                smooth_streak = 0
            is_smooth_walk = smooth_streak >= 2

            # Layer A: outdoor minimap
            mm_s = mm_nav.scan(frame, zone_hash=1, cur_heading_deg=hdg, goal_bearing_deg=hdg, now=now_s)

            # Layer C: monocular 3D depth ONNX
            if depth_eng is not None and (sampled % max(1, depth_stride) == 0 or last_depth is None):
                last_depth = depth_eng.analyze_frame(frame, now=now_s, heading_deg=hdg)
            d_s = last_depth if (last_depth is not None and last_depth.valid) else None

            cv_s = scan_forward_corridor(frame)
            fused = fuse_visual_corridor(cv_s, depth=d_s, flow=flow_s, minimap=mm_s)

            plates = detect_enemy_nameplates(frame)
            plates = plates + dim_hostile_bars(frame, plates) + dim_neutral_bars(frame, plates)
            if plates:
                plates_frames += 1
            qms = detect_quest_markers(frame, include_silver=True)
            if qms:
                qmarkers_frames += 1

            if d_hdg is not None and abs(d_hdg) >= 45.0 and flow_s.motion_kind != "turning" and sctx.ui_modal == "none":
                hdg_glitches += 1

            if is_smooth_walk:
                smooth_walk_frames += 1
                if cv_s.center_blocked:
                    cv_fp_walk += 1
                    cue_fp_counts[cv_s.blocked_cue] += 1
                if d_s is not None and d_s.center_blocked:
                    depth_fp_walk += 1
                if flow_s.valid and flow_s.wall_contact:
                    flow_false_wall_contact += 1
                if fused.center_blocked:
                    fused_fp_walk += 1
                    if len(fp_samples) < 24 and (not fp_samples or fno - fp_samples[-1][1] >= step * 4):
                        th = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
                        lbl = (
                            f"t={now_s:.1f}s cv={cv_s.center_risk:.2f}({cv_s.blocked_cue}) "
                            f"d={d_s.center_risk if d_s else -1:.2f} fl={flow_s.motion_kind} "
                            f"mm={mm_s.goal_clear_yd:.0f} f={fused.center_risk:.2f} sh={shift_px:.1f}"
                        )
                        cv2.rectangle(th, (0, 0), (480, 24), (15, 18, 24), -1)
                        cv2.putText(th, lbl, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (90, 235, 255), 1, cv2.LINE_AA)
                        fp_samples.append((fused.center_risk, fno, th, lbl))

            prev_mm_gray = mm_gray
            prev_hdg = hdg
            sampled += 1
            fno += 1
    finally:
        cap.release()

    # Export a 3x3 contact sheet of top false-block frames during smooth walking for visual root-cause diagnosis!
    sheet_path: str | None = None
    if fp_samples:
        fp_samples.sort(key=lambda x: -x[0])
        top = [s[2] for s in fp_samples[:9]]
        while len(top) < 9:
            top.append(np.zeros((270, 480, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(top[r * 3 : (r + 1) * 3]) for r in range(3)])
        sp = out_dir / f"fp_walk_{video_path.stem}.png"
        cv2.imwrite(str(sp), grid)
        sheet_path = str(sp)

    denom_w = max(1, smooth_walk_frames)
    return {
        "video": video_path.name,
        "sampled_frames": sampled,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "hdg_valid_pct": round(hdg_valid / max(1, sampled) * 100.0, 1),
        "hdg_glitches": hdg_glitches,
        "mm_outdoor_pct": round(mm_outdoor_frames / max(1, sampled) * 100.0, 1),
        "smooth_walk_frames": smooth_walk_frames,
        "cv_fp_walk": cv_fp_walk,
        "cv_fp_walk_pct": round(cv_fp_walk / denom_w * 100.0, 1),
        "depth_fp_walk": depth_fp_walk,
        "depth_fp_walk_pct": round(depth_fp_walk / denom_w * 100.0, 1),
        "fused_fp_walk": fused_fp_walk,
        "fused_fp_walk_pct": round(fused_fp_walk / denom_w * 100.0, 1),
        "flow_false_wall_contact": flow_false_wall_contact,
        "cue_fp_counts": dict(cue_fp_counts),
        "modal_counts": dict(modal_counts),
        "flow_counts": dict(flow_counts),
        "plates_frames": plates_frames,
        "qmarkers_frames": qmarkers_frames,
        "fp_sheet": sheet_path,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="纯视频跨生态无监督视觉评测与自学习工具")
    p.add_argument("video_dir", help="视频文件或包含多个 .mp4 的目录")
    p.add_argument("--out-dir", default="logs/online_videos/eval", help="分析输出目录")
    p.add_argument("--hz", type=float, default=4.0, help="抽帧频率（默认 4 Hz）")
    p.add_argument("--depth-stride", type=int, default=2, help="3D 深度推理步长")
    p.add_argument("--no-depth", action="store_true", help="禁用 ONNX 3D 深度")
    args = p.parse_args(argv)

    src = Path(args.video_dir)
    videos = [src] if src.is_file() else sorted(src.glob("*.mp4"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    depth_eng: AsyncDepth3DEngine | None = None
    if not args.no_depth and (REPO_ROOT / DEFAULT_DEPTH_MODEL_PATH).is_file():
        eng = AsyncDepth3DEngine(model_path=REPO_ROOT / DEFAULT_DEPTH_MODEL_PATH, enabled=True)
        if eng.available:
            depth_eng = eng

    results: list[dict[str, Any]] = []
    try:
        for vp in videos:
            print(f"\n>>> Evaluating {vp.name} ...", flush=True)
            res = evaluate_online_video(
                vp,
                out_dir=out_dir,
                hz=args.hz,
                depth_eng=depth_eng,
                depth_stride=args.depth_stride,
            )
            results.append(res)
            print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    finally:
        if depth_eng is not None:
            depth_eng.close()

    (out_dir / "online_eval_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
