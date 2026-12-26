"""Offline Analyzer for Synced WoW Human Demonstrations (`tools/wow_record_demo.py`).

Consumes a recorded demo directory (`video.mp4`, `frames.jsonl`, `events.jsonl`, `meta.json`)
and runs our full A+B+C multimodal vision stack + `ScreenContext` + human-vs-bot comparison:
  - Layer A: `OutdoorMinimapNavigator` (360-deg clearance + self-supervised preview learning
             from verified human forward walking, saved strictly inside `<demo>/analysis/`).
  - Layer B: `OpticalFlow3DEngine` (real continuous video flow: walking/turning/wall_contact/slide).
  - Layer C: `AsyncDepth3DEngine` (local ONNX Depth Anything V2 Small, configurable stride).
  - Fusion : `fuse_visual_corridor()` + `ScreenContext` + `dim_neutral_bars` + `read_minimap_facing`.

Produces inside `<demo_dir>/analysis/`:
  - `summary.json` & `summary.md` : Human walking/turning calibration (`A/D deg/s`, `RMB deg/100px`),
                                    vision alignment metrics, false-block rate, heading stability.
  - `timeline.jsonl`              : Per-frame synced human input + vision verdicts.
  - `mismatches/`                 : Automatically extracted key disagreement & bookmark frames.
  - `annotated.mp4` (optional)    : Replay video with live Human Keycap HUD + Bot Vision Overlay.

Usage:
    .venv\\Scripts\\python -X utf8 tools\\wow_analyze_demo.py logs\\demos\\demo-20261217-093000
    .venv\\Scripts\\python -X utf8 tools\\wow_analyze_demo.py logs\\demos\\demo-20261217-093000 --video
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
    read_minimap_objective_bearing,
)
from visor.games.wow_classic.minimap_nav import OutdoorMinimapNavigator
from visor.games.wow_classic.screen_state import ScreenContext, detect_screen_context
from visor.games.wow_classic.tirisfal_route import dist_yards
from visor.games.wow_classic.visual_depth import AsyncDepth3DEngine, DEFAULT_DEPTH_MODEL_PATH, Depth3DScan
from visor.games.wow_classic.visual_flow import FlowObstacleScan, OpticalFlow3DEngine
from visor.games.wow_classic.visual_fusion import fuse_visual_corridor
from visor.games.wow_classic.visual_obstacle import VisualCorridorScan, scan_forward_corridor


def _ang_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return ((float(b) - float(a) + 180.0) % 360.0) - 180.0


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def _draw_human_hud(
    vis: np.ndarray,
    *,
    frec: dict[str, Any],
    hdg: float | None,
    flow: FlowObstacleScan | None,
    depth: Depth3DScan | None,
    mm_clr: float,
    scan: VisualCorridorScan,
    sctx: ScreenContext,
) -> np.ndarray:
    """Draw a compact bottom-left Human Keycap HUD + top telemetry strip onto an overlay frame."""
    h, w = vis.shape[:2]
    keys = set(frec.get("keys") or [])
    mouse = set(frec.get("mouse") or [])
    rmb_dx = int(frec.get("rmb_dx") or 0)
    cursor = frec.get("cursor")

    # Compact translucent keycap panel at bottom-left above action bar
    px0, py0 = int(w * 0.015), int(h * 0.72)
    px1, py1 = int(w * 0.27), int(h * 0.90)
    sub = vis[py0:py1, px0:px1]
    cv2.addWeighted(np.full_like(sub, (18, 22, 28)), 0.78, sub, 0.22, 0.0, sub)
    cv2.rectangle(vis, (px0, py0), (px1, py1), (95, 110, 130), 1)

    cv2.putText(
        vis,
        f"HUMAN INPUT  t={int(frec.get('t_ms', 0)) / 1000.0:.1f}s",
        (px0 + 8, py0 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (210, 225, 240),
        1,
        cv2.LINE_AA,
    )

    # Virtual keycaps (Q W E / A S D / SPC / LMB / RMB)
    caps = [
        ("Q", 0, 0), ("W", 1, 0), ("E", 2, 0), ("LMB", 3.4, 0),
        ("A", 0, 1), ("S", 1, 1), ("D", 2, 1), ("RMB", 3.4, 1),
    ]
    cw, ch_k = 34, 24
    bx_base, by_base = px0 + 10, py0 + 28
    for lbl, col_i, row_i in caps:
        active = (lbl in keys) or (lbl in mouse)
        kx0 = int(bx_base + col_i * (cw + 5))
        ky0 = int(by_base + row_i * (ch_k + 5))
        kw = 50 if lbl in ("LMB", "RMB") else cw
        fill = (65, 210, 110) if active else (42, 48, 56)
        tcol = (12, 18, 12) if active else (185, 195, 205)
        cv2.rectangle(vis, (kx0, ky0), (kx0 + kw, ky0 + ch_k), fill, -1)
        cv2.rectangle(vis, (kx0, ky0), (kx0 + kw, ky0 + ch_k), (125, 135, 150), 1)
        cv2.putText(vis, lbl, (kx0 + 8, ky0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, tcol, 1, cv2.LINE_AA)

    other_keys = sorted((keys - {"W", "A", "S", "D", "Q", "E"}) | (mouse - {"LMB", "RMB"}))
    extra_txt = f"Keys:{'+'.join(other_keys) or '-'}  RMB_dx:{rmb_dx:+d}"
    cv2.putText(vis, extra_txt, (px0 + 10, py1 - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 225, 150), 1, cv2.LINE_AA)

    fl_txt = f"Flow:{flow.motion_kind}({flow.center_risk:.2f})" if (flow and flow.valid) else "Flow:-"
    dp_txt = f"D3D:{depth.center_risk:.2f}" if (depth and depth.valid) else "D3D:-"
    hdg_txt = f"Hdg:{hdg:.0f}" if hdg is not None else ("Hdg:OCC" if sctx.minimap_occluded else "Hdg:-")
    cv2.putText(
        vis,
        f"{hdg_txt} | MM:{mm_clr:.0f}yd | {dp_txt}",
        (px0 + 10, py1 - 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (170, 220, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"{fl_txt} | Fused:{scan.center_risk:.2f}({'BLK' if scan.center_blocked else 'OK'})",
        (px0 + 10, py1 - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (95, 120, 250) if scan.center_blocked else (110, 235, 145),
        1,
        cv2.LINE_AA,
    )

    # Cursor crosshair when mouse button clicked
    if isinstance(cursor, list) and len(cursor) == 2 and (mouse or rmb_dx != 0):
        cx, cy = int(cursor[0]), int(cursor[1])
        ccol = (60, 220, 255) if "RMB" in mouse else (85, 240, 110)
        cv2.circle(vis, (cx, cy), 10, ccol, 2, cv2.LINE_AA)
        cv2.drawMarker(vis, (cx, cy), ccol, cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
    return vis


def analyze_demo(
    demo_dir: Path,
    *,
    render_video: bool = False,
    depth_stride: int = 2,
    use_depth: bool = True,
    max_frames: int = 0,
    max_mismatch_exports: int = 24,
) -> dict[str, Any]:
    """Run full offline multimodal & human-vs-bot analysis on a recorded demo folder."""
    demo_dir = Path(demo_dir)
    video_path = demo_dir / "video.mp4"
    frames_path = demo_dir / "frames.jsonl"
    events_path = demo_dir / "events.jsonl"
    meta_path = demo_dir / "meta.json"

    if not video_path.is_file():
        raise FileNotFoundError(f"找不到录像文件: {video_path}")
    if not frames_path.is_file():
        raise FileNotFoundError(f"找不到帧时间线: {frames_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    frame_recs = _load_jsonl(frames_path)
    events = _load_jsonl(events_path)

    out_dir = demo_dir / "analysis"
    mm_dir = out_dir / "mismatches"
    out_dir.mkdir(parents=True, exist_ok=True)
    mm_dir.mkdir(parents=True, exist_ok=True)

    # Optional workbench overlay helper for annotated video rendering
    render_overlay_fn = None
    if render_video:
        from tools.wow_review_workbench import _render_overlay_image

        render_overlay_fn = _render_overlay_image

    # Initialize A+B+C engines (strictly isolated — NEVER writes to profiles/wow-map/)
    mm_nav = OutdoorMinimapNavigator()
    flow_eng = OpticalFlow3DEngine()
    depth_eng: AsyncDepth3DEngine | None = None
    if use_depth and (REPO_ROOT / DEFAULT_DEPTH_MODEL_PATH).is_file():
        eng = AsyncDepth3DEngine(model_path=REPO_ROOT / DEFAULT_DEPTH_MODEL_PATH, enabled=True)
        if eng.available:
            depth_eng = eng

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        if depth_eng is not None:
            depth_eng.close()
        raise RuntimeError(f"无法打开视频: {video_path}")

    fps = float(meta.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 12.0)
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ann_writer: cv2.VideoWriter | None = None
    ann_video_path = out_dir / "annotated.mp4"
    if render_video and vw > 0 and vh > 0:
        ann_writer = cv2.VideoWriter(str(ann_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))

    bookmark_frames = {int(ev["frame_idx"]) for ev in events if ev.get("type") == "bookmark" and "frame_idx" in ev}

    # Counters & calibration accumulators
    key_counts: Counter[str] = Counter()
    mouse_counts: Counter[str] = Counter()
    modal_counts: Counter[str] = Counter()
    flow_kind_counts: Counter[str] = Counter()
    keyframe_reason_counts: Counter[str] = Counter()
    lamp_err_counts: Counter[str] = Counter()

    key_turn_rates_dps: list[float] = []     # |Δhdg| / Δt while holding A/D/LEFT/RIGHT (no RMB)
    rmb_deg_per_100px: list[float] = []      # Δhdg / (rmb_dx / 100) while dragging RMB (no A/D)
    w_frames = 0
    w_rmb_frames = 0
    ad_frames = 0
    qe_frames = 0
    s_frames = 0
    jump_frames = 0
    lamp_frames = 0
    combat_frames = 0
    dialog_frames = 0
    xp_gain_events = 0
    quest_progress_events = 0
    prev_lamp_xp: int | None = None
    prev_lamp_qrem: int | None = None

    smooth_walk_frames = 0
    false_block_on_smooth_walk = 0
    false_flow_contact_on_smooth_walk = 0
    heading_glitch_frames = 0
    turn_avoid_total = 0
    turn_avoid_side_match = 0
    npc_ready_frames = 0
    melee_mob_frames = 0
    dim_neutral_frames = 0

    mismatches: list[dict[str, Any]] = []
    exported_mismatches = 0

    prev_hdg: float | None = None
    prev_t_ms: int | None = None
    prev_pos: tuple[float, float] | None = None
    smooth_walk_streak = 0
    last_depth: Depth3DScan | None = None
    timeline_path = out_dir / "timeline.jsonl"

    t_start = time.perf_counter()
    processed = 0

    try:
        with timeline_path.open("w", encoding="utf-8") as f_tl:
            for idx, frec in enumerate(frame_recs):
                if max_frames > 0 and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                t_ms = int(frec.get("t_ms") or round(idx * 1000.0 / fps))
                now_s = t_ms / 1000.0
                dt_s = ((t_ms - prev_t_ms) / 1000.0) if prev_t_ms is not None else (1.0 / fps)

                keys = set(frec.get("keys") or [])
                mouse = set(frec.get("mouse") or [])
                rmb_dx = int(frec.get("rmb_dx") or 0)
                rmb_dy = int(frec.get("rmb_dy") or 0)
                lamp = frec.get("lamp") if isinstance(frec.get("lamp"), dict) else None

                # Human movement style stats
                w_held = ("W" in keys) or ("UP" in keys) or ("LMB" in mouse and "RMB" in mouse)
                ad_held = bool(keys & {"A", "D", "LEFT", "RIGHT"})
                qe_held = bool(keys & {"Q", "E"})
                s_held = ("S" in keys) or ("DOWN" in keys)
                rmb_turn = ("RMB" in mouse) and (abs(rmb_dx) >= 4)
                turning_now = ad_held or rmb_turn

                for k in keys:
                    key_counts[k] += 1
                for m in mouse:
                    mouse_counts[m] += 1
                if w_held:
                    w_frames += 1
                    if "RMB" in mouse:
                        w_rmb_frames += 1
                if ad_held:
                    ad_frames += 1
                if qe_held:
                    qe_frames += 1
                if s_held:
                    s_frames += 1
                if "SPACE" in keys:
                    jump_frames += 1

                # Lamp GPS speed & rich telemetry tracking if present
                pos_now: tuple[float, float] | None = None
                inst_speed_yps: float | None = None
                zone_hash = 0
                if frec.get("keyframe_reason"):
                    keyframe_reason_counts[str(frec["keyframe_reason"])] += 1
                if lamp is not None:
                    lamp_frames += 1
                    if lamp.get("combat"):
                        combat_frames += 1
                    if lamp.get("dialog_open"):
                        dialog_frames += 1
                    if lamp.get("err"):
                        lamp_err_counts[str(lamp["err"])] += 1
                    cur_xp = lamp.get("xp")
                    if prev_lamp_xp is not None and cur_xp is not None and int(cur_xp) != prev_lamp_xp:
                        xp_gain_events += 1
                    if cur_xp is not None:
                        prev_lamp_xp = int(cur_xp)
                    cur_qrem = lamp.get("q_rem")
                    if prev_lamp_qrem is not None and cur_qrem is not None and int(cur_qrem) != prev_lamp_qrem:
                        quest_progress_events += 1
                    if cur_qrem is not None:
                        prev_lamp_qrem = int(cur_qrem)
                    if lamp.get("x") is not None and lamp.get("y") is not None and lamp.get("has_coords", True):
                        pos_now = (float(lamp["x"]), float(lamp["y"]))
                        zone_hash = int(lamp.get("zone") or 0)
                        if prev_pos is not None and 0.04 <= dt_s <= 1.2:
                            inst_speed_yps = dist_yards(prev_pos[0], prev_pos[1], pos_now[0], pos_now[1]) / dt_s

                # Track smooth forward human walking streak (strong walkable ground truth!)
                if w_held and not s_held and not turning_now and (inst_speed_yps is None or inst_speed_yps >= 3.0):
                    smooth_walk_streak += 1
                else:
                    smooth_walk_streak = 0
                is_smooth_walk = smooth_walk_streak >= max(4, int(round(fps * 0.6)))

                # --- Run Vision Stack (A + B + C + ScreenContext + Heading) ---
                # Prefer lossless live-recorded heading when present, fall back to video frame read
                hdg = frec.get("hdg") if frec.get("hdg") is not None else read_minimap_facing(frame)
                rim_obj = (
                    frec.get("rim_obj")
                    if frec.get("rim_obj") is not None
                    else read_minimap_objective_bearing(frame)
                )
                sctx = detect_screen_context(frame)
                modal_counts[sctx.ui_modal] += 1
                if sctx.near_quest_npc:
                    npc_ready_frames += 1
                if sctx.near_attackable_mob:
                    melee_mob_frames += 1

                plates = detect_enemy_nameplates(frame)
                dim_h = dim_hostile_bars(frame, plates)
                dim_n = dim_neutral_bars(frame, plates + dim_h)
                if dim_n:
                    dim_neutral_frames += 1
                all_plates = plates + dim_h + dim_n
                qms = detect_quest_markers(frame, include_silver=True)

                # Layer A: Outdoor minimap (self-learns ONLY in memory from verified smooth walk)
                mm_scan = mm_nav.scan(
                    frame,
                    zone_hash=zone_hash or 1,
                    cur_heading_deg=hdg,
                    goal_bearing_deg=hdg,
                    pos=pos_now,
                    now=now_s,
                    allow_walk_learn=bool(is_smooth_walk and pos_now is not None),
                )

                # Layer B: Continuous Optical Flow 3D
                if dt_s > 1.5:
                    flow_eng.reset()
                flow_scan = flow_eng.update(
                    frame,
                    now_s,
                    w_held=w_held,
                    turning=turning_now,
                    cur_heading_deg=hdg,
                    gps_moving_fast=bool(inst_speed_yps is not None and inst_speed_yps >= 2.5),
                    pos=pos_now,
                )
                if flow_scan.valid:
                    flow_kind_counts[flow_scan.motion_kind] += 1

                # Layer C: Monocular 3D Depth ONNX (every depth_stride frames)
                if depth_eng is not None and (idx % max(1, depth_stride) == 0 or last_depth is None):
                    last_depth = depth_eng.analyze_frame(frame, now=now_s, heading_deg=hdg)
                d_scan = last_depth if (last_depth is not None and last_depth.valid) else None

                # Baseline OpenCV + Multimodal Fusion
                rel_obj = _ang_diff(hdg, rim_obj)
                cv_scan = scan_forward_corridor(frame, desired_rel_deg=float(rel_obj or 0.0))
                fused = fuse_visual_corridor(
                    cv_scan,
                    depth=d_scan,
                    flow=flow_scan,
                    minimap=mm_scan,
                    desired_rel_deg=float(rel_obj or 0.0),
                )

                # --- Calibrate Human Turning Rates & Detect Disagreements ---
                d_hdg = _ang_diff(prev_hdg, hdg) if (prev_hdg is not None and hdg is not None and 0.03 <= dt_s <= 0.6) else None
                if d_hdg is not None:
                    # Keyboard A/D turn rate calibration
                    if ad_held and not rmb_turn and abs(d_hdg) >= 2.0 and dt_s >= 0.04:
                        dps = abs(d_hdg) / dt_s
                        if 40.0 <= dps <= 360.0:
                            key_turn_rates_dps.append(dps)
                    # Mouse RMB turn sensitivity calibration
                    if rmb_turn and not ad_held and abs(rmb_dx) >= 12 and abs(d_hdg) >= 2.0:
                        if (d_hdg > 0 and rmb_dx > 0) or (d_hdg < 0 and rmb_dx < 0):
                            deg100 = abs(d_hdg) / (abs(rmb_dx) / 100.0)
                            if 5.0 <= deg100 <= 240.0:
                                rmb_deg_per_100px.append(deg100)

                frame_flags: list[str] = []
                if idx in bookmark_frames:
                    frame_flags.append("user_bookmark")

                if is_smooth_walk and sctx.ui_modal == "none" and not sctx.near_quest_npc:
                    smooth_walk_frames += 1
                    if fused.center_blocked:
                        false_block_on_smooth_walk += 1
                        frame_flags.append("false_block_on_smooth_walk")
                    if flow_scan.valid and flow_scan.wall_contact:
                        false_flow_contact_on_smooth_walk += 1
                        frame_flags.append("false_wall_contact_flow")

                if d_hdg is not None and abs(d_hdg) >= 40.0 and not turning_now and not sctx.minimap_occluded:
                    heading_glitch_frames += 1
                    frame_flags.append("heading_glitch")

                if fused.center_blocked and sctx.ui_modal == "none" and not sctx.near_quest_npc:
                    human_dir = 0
                    if ("D" in keys or "RIGHT" in keys or rmb_dx >= 15) and not ("A" in keys or "LEFT" in keys):
                        human_dir = 1
                    elif ("A" in keys or "LEFT" in keys or rmb_dx <= -15) and not ("D" in keys or "RIGHT" in keys):
                        human_dir = -1
                    if human_dir != 0 and abs(fused.best_steer_deg) >= 12.0:
                        turn_avoid_total += 1
                        bot_dir = 1 if fused.best_steer_deg > 0 else -1
                        if bot_dir == human_dir:
                            turn_avoid_side_match += 1
                        else:
                            frame_flags.append("turn_side_mismatch")

                # Export disagreement / bookmark frame for quick human/AI review
                if frame_flags:
                    mm_rec = {
                        "frame_idx": idx,
                        "t_ms": t_ms,
                        "flags": frame_flags,
                        "keys": sorted(keys),
                        "mouse": sorted(mouse),
                        "rmb_dx": rmb_dx,
                        "hdg": hdg,
                        "d_hdg": None if d_hdg is None else round(d_hdg, 1),
                        "cv_c": round(cv_scan.center_risk, 3),
                        "depth_c": round(d_scan.center_risk, 3) if d_scan else None,
                        "flow_kind": flow_scan.motion_kind if flow_scan.valid else None,
                        "mm_clr": round(mm_scan.goal_clear_yd, 1) if mm_scan.valid else None,
                        "fused_c": round(fused.center_risk, 3),
                        "fused_blk": bool(fused.center_blocked),
                        "fused_steer": fused.best_steer_deg,
                        "ui_modal": sctx.ui_modal,
                    }
                    mismatches.append(mm_rec)
                    if exported_mismatches < max_mismatch_exports and (
                        "user_bookmark" in frame_flags
                        or exported_mismatches == 0
                        or idx - mismatches[-2]["frame_idx"] >= int(round(fps * 1.5))
                        if len(mismatches) >= 2
                        else True
                    ):
                        tag = frame_flags[0]
                        shot_name = f"f{idx:05d}_{t_ms}ms_{tag}.jpg"
                        cv2.imwrite(str(mm_dir / shot_name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                        mm_rec["image"] = f"mismatches/{shot_name}"
                        exported_mismatches += 1

                # Render annotated video frame if requested
                if ann_writer is not None and render_overlay_fn is not None:
                    ov = render_overlay_fn(frame, fused, qms, all_plates, sctx=sctx)
                    ov = _draw_human_hud(
                        ov,
                        frec=frec,
                        hdg=hdg,
                        flow=flow_scan,
                        depth=d_scan,
                        mm_clr=mm_scan.goal_clear_yd if mm_scan.valid else 0.0,
                        scan=fused,
                        sctx=sctx,
                    )
                    ann_writer.write(ov)

                # Write compact per-frame timeline entry
                tl_entry = {
                    "frame_idx": idx,
                    "t_ms": t_ms,
                    "keys": sorted(keys),
                    "mouse": sorted(mouse),
                    "rmb_dx": rmb_dx,
                    "hdg": hdg,
                    "cv_c": round(cv_scan.center_risk, 3),
                    "d_c": round(d_scan.center_risk, 3) if d_scan else None,
                    "flow": flow_scan.motion_kind if flow_scan.valid else None,
                    "mm_clr": round(mm_scan.goal_clear_yd, 1) if mm_scan.valid else None,
                    "f_c": round(fused.center_risk, 3),
                    "f_blk": bool(fused.center_blocked),
                    "f_st": fused.best_steer_deg,
                    "modal": sctx.ui_modal,
                    "npc": bool(sctx.near_quest_npc),
                    "mob": bool(sctx.near_attackable_mob),
                    "flags": frame_flags,
                }
                f_tl.write(json.dumps(tl_entry, ensure_ascii=False) + "\n")

                prev_hdg = hdg
                prev_t_ms = t_ms
                prev_pos = pos_now
                processed += 1
    finally:
        cap.release()
        if ann_writer is not None:
            ann_writer.release()
        if depth_eng is not None:
            depth_eng.close()

    # Save isolated minimap preview model if any self-supervised walk samples were collected
    mm_preview_path: str | None = None
    if mm_nav.updates > 0:
        p_mm = out_dir / "minimap_learned_preview.json"
        mm_nav.save(p_mm)
        mm_preview_path = str(p_mm)

    elapsed_s = time.perf_counter() - t_start
    denom = max(1, processed)
    summary: dict[str, Any] = {
        "demo_dir": str(demo_dir),
        "processed_frames": processed,
        "fps": fps,
        "elapsed_analysis_s": round(elapsed_s, 2),
        "depth_enabled": depth_eng is not None,
        "human_movement_profile": {
            "w_walk_pct": round(w_frames / denom * 100.0, 1),
            "w_plus_rmb_steer_pct": round(w_rmb_frames / denom * 100.0, 1),
            "ad_key_turn_pct": round(ad_frames / denom * 100.0, 1),
            "qe_strafe_pct": round(qe_frames / denom * 100.0, 1),
            "s_backstep_pct": round(s_frames / denom * 100.0, 1),
            "jump_pct": round(jump_frames / denom * 100.0, 1),
            "ad_turn_rate_median_dps": round(float(np.median(key_turn_rates_dps)), 1) if key_turn_rates_dps else None,
            "ad_turn_samples": len(key_turn_rates_dps),
            "rmb_deg_per_100px_median": round(float(np.median(rmb_deg_per_100px)), 1) if rmb_deg_per_100px else None,
            "rmb_turn_samples": len(rmb_deg_per_100px),
            "top_keys": key_counts.most_common(12),
            "mouse_buttons": dict(mouse_counts),
        },
        "vision_alignment": {
            "smooth_walk_frames": smooth_walk_frames,
            "false_block_on_smooth_walk": false_block_on_smooth_walk,
            "false_block_rate_pct": round(false_block_on_smooth_walk / max(1, smooth_walk_frames) * 100.0, 2),
            "false_flow_contact_on_smooth_walk": false_flow_contact_on_smooth_walk,
            "turn_avoid_total": turn_avoid_total,
            "turn_avoid_side_match": turn_avoid_side_match,
            "turn_avoid_side_match_pct": round(turn_avoid_side_match / max(1, turn_avoid_total) * 100.0, 1),
            "heading_glitch_frames": heading_glitch_frames,
            "ui_modal_counts": dict(modal_counts),
            "flow_kind_counts": dict(flow_kind_counts),
            "near_quest_npc_frames": npc_ready_frames,
            "near_attackable_mob_frames": melee_mob_frames,
            "dim_neutral_bar_frames": dim_neutral_frames,
            "minimap_walk_updates": mm_nav.updates,
            "minimap_preview_path": mm_preview_path,
        },
        "telemetry_coverage": {
            "lamp_frames": lamp_frames,
            "combat_frames": combat_frames,
            "dialog_frames": dialog_frames,
            "xp_gain_events": xp_gain_events,
            "quest_progress_events": quest_progress_events,
            "lamp_error_counts": dict(lamp_err_counts),
            "lossless_keyframes_by_reason": dict(keyframe_reason_counts),
            "has_sha256_manifest": (demo_dir / "checksums.sha256").is_file(),
        },
        "mismatches_total": len(mismatches),
        "mismatches_exported": exported_mismatches,
        "annotated_video": str(ann_video_path) if render_video and ann_video_path.is_file() else None,
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "mismatches.json").write_text(json.dumps(mismatches, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact Chinese Markdown summary report
    hp = summary["human_movement_profile"]
    va = summary["vision_alignment"]
    md_lines = [
        f"# WoW 真人示范回放分析报告 — {demo_dir.name}",
        "",
        f"- 分析帧数：`{processed}` 帧（{fps:.0f} fps，分析耗时 `{elapsed_s:.1f}s`）",
        f"- 深度模型 (Layer C)：`{'ONNX Depth Anything V2 Small' if summary['depth_enabled'] else '未启用'}`",
        "",
        "## 1. 真人行走与转向方式画像",
        f"- 前进 (`W`/双键)：`{hp['w_walk_pct']}%`（其中按住右键微调方向：`{hp['w_plus_rmb_steer_pct']}%`）",
        f"- 键盘转向 (`A/D/方向键`)：`{hp['ad_key_turn_pct']}%` | 侧移 (`Q/E`)：`{hp['qe_strafe_pct']}%` | 后退 (`S`)：`{hp['s_backstep_pct']}%` | 跳跃：`{hp['jump_pct']}%`",
        f"- 标定键盘转速 (`A/D`)：`{hp['ad_turn_rate_median_dps']} deg/s`（样本 {hp['ad_turn_samples']}）",
        f"- 标定右键拖镜头灵敏度：`{hp['rmb_deg_per_100px_median']} deg / 100px`（样本 {hp['rmb_turn_samples']}）",
        f"- 高频按键：`{hp['top_keys']}`",
        "",
        "## 2. A+B+C 视觉与真人行为一致性",
        f"- 真人顺畅直走段（`{va['smooth_walk_frames']}` 帧）误报阻挡：**`{va['false_block_on_smooth_walk']}` 帧（`{va['false_block_rate_pct']}%`）**",
        f"- 真人顺畅直走段光流误报顶墙：**`{va['false_flow_contact_on_smooth_walk']}` 帧**",
        f"- 遇阻转向方向与真人一致率：**`{va['turn_avoid_side_match']}/{va['turn_avoid_total']}`（`{va['turn_avoid_side_match_pct']}%`）**",
        f"- 非转向时小地图朝向异常跳变（>40°）：**`{va['heading_glitch_frames']}` 帧**",
        f"- 语义检出：贴脸 NPC `{va['near_quest_npc_frames']}` 帧 | 近战可攻击目标 `{va['near_attackable_mob_frames']}` 帧 | 淡化中立血条 `{va['dim_neutral_bar_frames']}` 帧",
        f"- 导出重点/分歧截图：`{exported_mismatches}` 张 → `{mm_dir}`",
    ]
    if summary["annotated_video"]:
        md_lines.append(f"- 对照叠加视频：`{summary['annotated_video']}`")
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="分析 WoW 真人示范录像与同步键鼠轨迹")
    p.add_argument("demo_dir", help="wow_record_demo.py 生成的录制目录（含 video.mp4 与 frames.jsonl）")
    p.add_argument("--video", action="store_true", help="同时生成叠加真人按键与 A+B+C 视觉判断的 annotated.mp4")
    p.add_argument("--depth-stride", type=int, default=2, help="3D 深度模型推理间隔帧数（默认每 2 帧一次）")
    p.add_argument("--no-depth", action="store_true", help="禁用 ONNX 3D 深度（仅跑 OpenCV + 光流 + 小地图）")
    p.add_argument("--max-frames", type=int, default=0, help="最多分析多少帧（0=全量）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = analyze_demo(
        Path(args.demo_dir),
        render_video=bool(args.video),
        depth_stride=max(1, int(args.depth_stride)),
        use_depth=not bool(args.no_depth),
        max_frames=max(0, int(args.max_frames)),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
