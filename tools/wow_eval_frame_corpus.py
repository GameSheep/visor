"""Evaluate the A+B+C multimodal vision stack over the dense video frame corpus and
compare its program commands against pure-video human-motion ground truth.

For each video, consecutive sampled frames (2 Hz) are fed through:
  - `detect_screen_context` (UI modal / screen state command)
  - `read_minimap_facing` (heading command)
  - `OpticalFlow3DEngine` (temporal 3D contact / turning cue)
  - `OutdoorMinimapNavigator` (2D outdoor minimap clearance)
  - `scan_forward_corridor` (OpenCV 2D corridor)
  - `AsyncDepth3DEngine` (monocular 3D depth, optional/optional stride)
  - `fuse_visual_corridor` (A+B and A+B+C fusion)

Video-derived ground truth (no addon, no keyboard log):
  - Human smooth forward walk = minimap terrain scroll rate >= 2.2 px/s with valid
    phase-correlation response, stable arrow heading (|Δheading| <= 14°), no modal,
    sustained for 2 consecutive intervals.
  - During verified smooth walking the correct program command is "advance"
    (not blocked / no backstep). Any block prediction is counted as a false block.
  - Arrow heading glitch = detected |Δheading| >= 45° while optical flow is not turning
    and no modal is open.

Outputs under `<out_dir>`:
  - `summary.json` aggregate + per-video metrics
  - `report.md` readable Chinese report
  - `frame_results.csv` one row per frame (program commands vs video ref)
  - `mismatch_smooth_walk.csv` all false-block frames during verified smooth walk
  - `fp_walk_samples.png` visual contact sheet of worst false-block cases

Usage:
    .venv\\Scripts\\python -X utf8 tools\\wow_eval_frame_corpus.py
    .venv\\Scripts\\python -X utf8 tools\\wow_eval_frame_corpus.py --no-depth --limit 200
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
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

from visor.games.wow_classic.lamp_state import read_minimap_facing
from visor.games.wow_classic.minimap_nav import OutdoorMinimapNavigator, _extract_outdoor_patch
from visor.games.wow_classic.screen_state import detect_screen_context
from visor.games.wow_classic.visual_depth import AsyncDepth3DEngine, DEFAULT_DEPTH_MODEL_PATH
from visor.games.wow_classic.visual_flow import OpticalFlow3DEngine
from visor.games.wow_classic.visual_fusion import fuse_visual_corridor
from visor.games.wow_classic.visual_obstacle import scan_forward_corridor

DEFAULT_CORPUS_DIR = Path("logs/video_frames_corpus")
# Video ground-truth thresholds (scaled to per-second rates for arbitrary sampling dt)
MM_SCROLL_RATE_MIN = 2.2  # px/s on minimap terrain (matches 0.55px @ 0.25s)
MM_SCROLL_RATE_MAX = 88.0
MM_RESP_MIN = 0.16
TURN_DHDG_DEG = 14.0
GLITCH_DHDG_DEG = 45.0


def _ang_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return ((float(b) - float(a) + 180.0) % 360.0) - 180.0


def _minimap_scroll_px(prev_gray: np.ndarray | None, cur_gray: np.ndarray | None) -> tuple[float, float]:
    if prev_gray is None or cur_gray is None or prev_gray.shape != cur_gray.shape:
        return 0.0, 0.0
    h, w = cur_gray.shape[:2]
    m0, m1 = int(h * 0.14), int(h * 0.86)
    g0 = prev_gray[m0:m1, m0:m1].astype(np.float32)
    g1 = cur_gray[m0:m1, m0:m1].astype(np.float32)
    ch, cw = g0.shape
    cy, cx = ch // 2, cw // 2
    g0[cy - 10 : cy + 10, cx - 10 : cx + 10] = float(np.median(g0))
    g1[cy - 10 : cy + 10, cx - 10 : cx + 10] = float(np.median(g1))
    try:
        (sx, sy), resp = cv2.phaseCorrelate(g0, g1)
        return float(math.hypot(sx, sy)), float(resp)
    except cv2.error:
        return 0.0, 0.0


def evaluate_frame_corpus(
    corpus_dir: Path,
    *,
    out_dir: Path,
    use_depth: bool = True,
    depth_stride: int = 1,
    limit: int = 0,
    max_seconds_per_video: float = 0.0,
    export_sheets: bool = True,
) -> dict[str, Any]:
    manifest_path = corpus_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        raise RuntimeError(f"corpus manifest not found: {manifest_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    meta_by_video: dict[str, dict[str, Any]] = {}
    n_lines = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        it = json.loads(line)
        by_video[str(it.get("video", ""))].append(it)
        meta_by_video.setdefault(str(it.get("video", "")), it)
        n_lines += 1
    for v in by_video:
        by_video[v].sort(key=lambda r: float(r.get("t_s") or 0.0))

    depth_eng: AsyncDepth3DEngine | None = None
    if use_depth and (REPO_ROOT / DEFAULT_DEPTH_MODEL_PATH).is_file():
        eng = AsyncDepth3DEngine()
        if eng.available:
            depth_eng = eng
        else:
            print("[WARN] depth model unavailable, running without depth", flush=True)

    mm_nav = OutdoorMinimapNavigator()
    t0 = time.perf_counter()
    processed = 0

    per_video: dict[str, dict[str, Any]] = {}
    agg = Counter()
    modal_counts: Counter[str] = Counter()
    flow_counts: Counter[str] = Counter()
    cue_fp_counts: Counter[str] = Counter()
    mismatch_rows: list[dict[str, Any]] = []
    fp_thumbs: list[tuple[float, np.ndarray]] = []

    rows_csv: list[list[Any]] = []
    csv_header = [
        "video", "t_s", "frame_idx", "modal", "heading_deg", "d_hdg",
        "mm_shift_px", "mm_resp", "mm_outdoor", "is_smooth_walk", "smooth_streak",
        "flow_kind", "flow_wall_contact", "flow_center_risk",
        "cv_blocked", "cv_risk", "cv_cue",
        "ab_blocked", "ab_risk", "abc_blocked", "abc_risk", "abc_need_backstep",
        "depth_risk", "mm_goal_clear_yd",
        "video_ref_cmd", "program_cmd", "agree",
    ]

    try:
        for vi, (vid, items) in enumerate(sorted(by_video.items()), 1):
            meta = meta_by_video.get(vid, {})
            st: dict[str, Any] = {
                "biome": meta.get("biome", vid),
                "batch": meta.get("batch", ""),
                "title": (meta.get("title") or "")[:80],
                "bvid": meta.get("bvid", ""),
                "images": 0,
                "modal_frames": 0,
                "smooth_walk_frames": 0,
                "strict_walk_frames": 0,
                "strict_cv_fp": 0,
                "strict_abc_fp": 0,
                "walk_cv_fp": 0,
                "walk_ab_fp": 0,
                "walk_abc_fp": 0,
                "walk_abc_backstep": 0,
                "walk_flow_contact_fp": 0,
                "walk_modal_fp": 0,
                "heading_valid": 0,
                "heading_glitches": 0,
                "all_cv_blocked": 0,
                "all_ab_blocked": 0,
                "all_abc_blocked": 0,
                "all_need_backstep": 0,
            }
            flow_eng = OpticalFlow3DEngine()
            mm_nav.reset_temporal()
            prev_mm_gray: np.ndarray | None = None
            prev_hdg: float | None = None
            prev_t: float | None = None
            smooth_streak = 0
            last_depth = None
            vid_idx = 0

            for it in items:
                t_s = float(it.get("t_s") or 0.0)
                if max_seconds_per_video > 0 and t_s > max_seconds_per_video:
                    break
                img_rel = it.get("image_rel", "")
                img = cv2.imread(str(img_rel if Path(img_rel).is_absolute() else REPO_ROOT / img_rel))
                if img is None:
                    continue
                if limit > 0 and processed >= limit:
                    break
                vid_idx += 1
                dt = (t_s - prev_t) if prev_t is not None else 0.0
                dt_ok = 0.05 <= dt <= 0.60

                sctx = detect_screen_context(img)
                hdg = read_minimap_facing(img)
                patch, is_outdoor, _occ = _extract_outdoor_patch(img)
                mm_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if (patch is not None and is_outdoor) else None
                mm_shift, mm_resp = _minimap_scroll_px(prev_mm_gray if dt_ok else None, mm_gray)
                d_hdg = _ang_diff(prev_hdg, hdg) if (prev_hdg is not None and hdg is not None and dt_ok) else None

                scroll_rate = (mm_shift / max(0.05, dt)) if dt_ok else 0.0
                moving_vis = bool(
                    dt_ok
                    and is_outdoor
                    and mm_resp >= MM_RESP_MIN
                    and MM_SCROLL_RATE_MIN <= scroll_rate <= MM_SCROLL_RATE_MAX
                )
                turning_vis = bool(d_hdg is not None and abs(d_hdg) >= TURN_DHDG_DEG)

                fl = flow_eng.update(
                    img,
                    t_s,
                    w_held=(sctx.ui_modal == "none"),
                    turning=turning_vis,
                    cur_heading_deg=hdg,
                    gps_moving_fast=moving_vis,
                )
                if fl.valid:
                    flow_counts[fl.motion_kind] += 1
                    if fl.motion_kind == "turning":
                        turning_vis = True
                    if (
                        dt_ok
                        and not moving_vis
                        and fl.motion_kind == "walking"
                        and fl.ground_flow_v >= 0.65
                        and abs(fl.median_u) <= 1.2
                    ):
                        moving_vis = True

                if moving_vis and not turning_vis and sctx.ui_modal == "none":
                    smooth_streak += 1
                else:
                    smooth_streak = 0
                is_smooth_walk = smooth_streak >= 2

                mm_s = mm_nav.scan(img, zone_hash=1, cur_heading_deg=hdg, goal_bearing_deg=hdg, now=t_s)

                d_s = None
                if depth_eng is not None and (vid_idx % max(1, depth_stride) == 0 or last_depth is None):
                    cand = depth_eng.analyze_frame(img, now=t_s, heading_deg=hdg)
                    if cand.valid:
                        last_depth = cand
                if last_depth is not None and (t_s - float(getattr(last_depth, "captured_at", -1e9))) <= 1.2:
                    d_s = last_depth

                cv_s = scan_forward_corridor(img)
                ab = fuse_visual_corridor(cv_s, depth=None, flow=fl, minimap=mm_s)
                abc = fuse_visual_corridor(cv_s, depth=d_s, flow=fl, minimap=mm_s)

                if sctx.ui_modal != "none":
                    modal_counts[sctx.ui_modal] += 1
                    st["modal_frames"] += 1
                if hdg is not None:
                    agg["hdg_valid"] += 1
                    st["heading_valid"] += 1
                if d_hdg is not None and abs(d_hdg) >= GLITCH_DHDG_DEG and fl.motion_kind != "turning" and sctx.ui_modal == "none":
                    agg["hdg_glitches"] += 1
                    st["heading_glitches"] += 1

                cv_blk = bool(cv_s.center_blocked)
                ab_blk = bool(ab.center_blocked)
                abc_blk = bool(abc.center_blocked)
                abc_back = bool(abc.need_backstep)
                strict_walk = bool(
                    is_smooth_walk
                    and hdg is not None
                    and d_hdg is not None
                    and abs(d_hdg) <= 12.0
                    and smooth_streak >= 3
                )
                if strict_walk:
                    agg["strict_walk_frames"] += 1
                    st["strict_walk_frames"] += 1
                    if cv_blk:
                        agg["strict_cv_fp"] += 1
                        st["strict_cv_fp"] += 1
                    if abc_blk:
                        agg["strict_abc_fp"] += 1
                        st["strict_abc_fp"] += 1
                if cv_blk:
                    st["all_cv_blocked"] += 1
                if ab_blk:
                    st["all_ab_blocked"] += 1
                if abc_blk:
                    st["all_abc_blocked"] += 1
                if abc_back:
                    st["all_need_backstep"] += 1
                if cv_blk:
                    agg["all_cv_blocked"] += 1
                if ab_blk:
                    agg["all_ab_blocked"] += 1
                if abc_blk:
                    agg["all_abc_blocked"] += 1
                if abc_back:
                    agg["all_need_backstep"] += 1

                video_ref_cmd = "smooth_walk" if is_smooth_walk else "unlabeled"
                program_cmd = "block" if abc_blk else ("backstep" if abc_back else "advance")
                agree: Any = ""
                if is_smooth_walk:
                    agg["smooth_walk_frames"] += 1
                    st["smooth_walk_frames"] += 1
                    if cv_blk:
                        agg["walk_cv_fp"] += 1
                        st["walk_cv_fp"] += 1
                        cue_fp_counts[str(cv_s.blocked_cue)] += 1
                    if ab_blk:
                        agg["walk_ab_fp"] += 1
                        st["walk_ab_fp"] += 1
                    if abc_blk:
                        agg["walk_abc_fp"] += 1
                        st["walk_abc_fp"] += 1
                    if abc_back:
                        agg["walk_abc_backstep"] += 1
                        st["walk_abc_backstep"] += 1
                    if fl.valid and fl.wall_contact:
                        agg["walk_flow_contact_fp"] += 1
                        st["walk_flow_contact_fp"] += 1
                    if sctx.ui_modal != "none":
                        agg["walk_modal_fp"] += 1
                        st["walk_modal_fp"] += 1
                    agree = int(not (abc_blk or abc_back))
                    if abc_blk or abc_back:
                        agg["walk_abc_disagree"] += 1
                        row = {
                            "video": vid,
                            "t_s": t_s,
                            "modal": sctx.ui_modal,
                            "heading_deg": None if hdg is None else round(float(hdg), 1),
                            "mm_shift_px": round(mm_shift, 2),
                            "mm_resp": round(mm_resp, 3),
                            "flow_kind": fl.motion_kind,
                            "cv_blocked": cv_blk,
                            "cv_risk": round(float(cv_s.center_risk), 3),
                            "cv_cue": str(cv_s.blocked_cue),
                            "ab_blocked": ab_blk,
                            "ab_risk": round(float(ab.center_risk), 3),
                            "abc_blocked": abc_blk,
                            "abc_risk": round(float(abc.center_risk), 3),
                            "abc_need_backstep": abc_back,
                            "depth_risk": None if d_s is None else round(float(d_s.center_risk), 3),
                            "mm_goal_clear_yd": round(float(mm_s.goal_clear_yd), 1),
                            "image_rel": img_rel,
                        }
                        mismatch_rows.append(row)
                        if len(fp_thumbs) < 12 and abc_blk:
                            th = cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)
                            lbl = (
                                f"{vid[:22]} t={t_s:.1f}s cv={cv_s.center_risk:.2f}({cv_s.blocked_cue}) "
                                f"ab={ab.center_risk:.2f} abc={abc.center_risk:.2f} "
                                f"d={-1 if d_s is None else d_s.center_risk:.2f} fl={fl.motion_kind}"
                            )
                            cv2.rectangle(th, (0, 0), (480, 24), (15, 18, 24), -1)
                            cv2.putText(th, lbl, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (90, 235, 255), 1, cv2.LINE_AA)
                            fp_thumbs.append((float(abc.center_risk), th))

                rows_csv.append([
                    vid, t_s, it.get("frame_idx"), sctx.ui_modal,
                    "" if hdg is None else round(float(hdg), 1),
                    "" if d_hdg is None else round(float(d_hdg), 1),
                    round(mm_shift, 2), round(mm_resp, 3), int(bool(is_outdoor)),
                    int(is_smooth_walk), smooth_streak,
                    fl.motion_kind, int(bool(fl.wall_contact)), round(float(fl.center_risk), 3),
                    int(cv_blk), round(float(cv_s.center_risk), 3), str(cv_s.blocked_cue),
                    int(ab_blk), round(float(ab.center_risk), 3),
                    int(abc_blk), round(float(abc.center_risk), 3), int(abc_back),
                    "" if d_s is None else round(float(d_s.center_risk), 3),
                    round(float(mm_s.goal_clear_yd), 1),
                    video_ref_cmd, program_cmd, agree,
                ])

                st["images"] += 1
                processed += 1
                agg["frames"] += 1
                prev_mm_gray = mm_gray
                prev_hdg = hdg
                prev_t = t_s

                if processed % 500 == 0:
                    el = time.perf_counter() - t0
                    print(
                        f"  ... {processed} frames | {vi}/{len(by_video)} videos | {processed/max(0.1,el):.1f} fps | "
                        f"walk={agg['smooth_walk_frames']} abc_fp={agg['walk_abc_fp']}",
                        flush=True,
                    )
                if limit > 0 and processed >= limit:
                    break

            if vid_idx > 0:
                per_video[vid] = st
            if limit > 0 and processed >= limit:
                break
    finally:
        if depth_eng is not None:
            depth_eng.close()

    elapsed = time.perf_counter() - t0
    frames = int(agg["frames"])
    walk = int(agg["smooth_walk_frames"])
    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_dir": str(corpus_dir),
        "out_dir": str(out_dir),
        "depth_enabled": bool(depth_eng is not None),
        "depth_stride": depth_stride,
        "total_frames_available": n_lines,
        "frames_evaluated": frames,
        "videos_evaluated": len(per_video),
        "elapsed_s": round(elapsed, 1),
        "fps_processed": round(frames / max(0.1, elapsed), 1),
        "modal_counts": dict(sorted(modal_counts.items())),
        "flow_counts": dict(sorted(flow_counts.items())),
        "cue_fp_counts": dict(sorted(cue_fp_counts.items())),
        "heading_valid_pct": round(100.0 * agg["hdg_valid"] / max(1, frames), 1),
        "heading_glitches": int(agg["hdg_glitches"]),
        "all_frames": {
            "cv_blocked_pct": round(100.0 * agg["all_cv_blocked"] / max(1, frames), 1),
            "ab_blocked_pct": round(100.0 * agg["all_ab_blocked"] / max(1, frames), 1),
            "abc_blocked_pct": round(100.0 * agg["all_abc_blocked"] / max(1, frames), 1),
            "abc_need_backstep_pct": round(100.0 * agg["all_need_backstep"] / max(1, frames), 1),
        },
        "smooth_walk": {
            "frames": walk,
            "cv_fp": int(agg["walk_cv_fp"]),
            "cv_fp_pct": round(100.0 * agg["walk_cv_fp"] / max(1, walk), 1),
            "ab_fp": int(agg["walk_ab_fp"]),
            "ab_fp_pct": round(100.0 * agg["walk_ab_fp"] / max(1, walk), 1),
            "abc_fp": int(agg["walk_abc_fp"]),
            "abc_fp_pct": round(100.0 * agg["walk_abc_fp"] / max(1, walk), 1),
            "abc_backstep": int(agg["walk_abc_backstep"]),
            "abc_backstep_pct": round(100.0 * agg["walk_abc_backstep"] / max(1, walk), 1),
            "abc_disagree": int(agg["walk_abc_disagree"]),
            "flow_contact_fp": int(agg["walk_flow_contact_fp"]),
            "modal_fp": int(agg["walk_modal_fp"]),
        },
        "strict_smooth_walk": {
            "note": "heading valid + |d_hdg|<=12deg + streak>=3 (less label noise than loose smooth_walk)",
            "frames": int(agg["strict_walk_frames"]),
            "cv_fp": int(agg["strict_cv_fp"]),
            "cv_fp_pct": round(100.0 * agg["strict_cv_fp"] / max(1, agg["strict_walk_frames"]), 1),
            "abc_fp": int(agg["strict_abc_fp"]),
            "abc_fp_pct": round(100.0 * agg["strict_abc_fp"] / max(1, agg["strict_walk_frames"]), 1),
        },
        "per_video": dict(sorted(per_video.items())),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out_dir / "frame_results.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(csv_header)
        w.writerows(rows_csv)

    with (out_dir / "mismatch_smooth_walk.csv").open("w", encoding="utf-8", newline="") as fh:
        cols = list(mismatch_rows[0].keys()) if mismatch_rows else [
            "video", "t_s", "modal", "heading_deg", "mm_shift_px", "mm_resp", "flow_kind",
            "cv_blocked", "cv_risk", "cv_cue", "ab_blocked", "ab_risk", "abc_blocked", "abc_risk",
            "abc_need_backstep", "depth_risk", "mm_goal_clear_yd", "image_rel",
        ]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in mismatch_rows:
            w.writerow(r)

    sheet_path = None
    if export_sheets and fp_thumbs:
        fp_thumbs.sort(key=lambda x: -x[0])
        top = [t for _, t in fp_thumbs[:12]]
        cols_n = 3
        rows_n = max(1, (len(top) + cols_n - 1) // cols_n)
        blank = np.zeros((270, 480, 3), dtype=np.uint8)
        while len(top) < rows_n * cols_n:
            top.append(blank)
        grid = np.vstack([np.hstack(top[r * cols_n : (r + 1) * cols_n]) for r in range(rows_n)])
        sheet_path = out_dir / "fp_walk_samples.png"
        cv2.imwrite(str(sheet_path), grid)
        summary["fp_sheet"] = str(sheet_path)

    # Chinese markdown report
    sw = summary["smooth_walk"]
    lines = [
        "# 密集视频抽帧 vs 程序命令对照测试报告",
        "",
        f"- 生成时间: {summary['evaluated_at']}",
        f"- 测试视频数: **{summary['videos_evaluated']}** / 语料库 {len(by_video)} 段",
        f"- 测试图片数: **{frames}** 张 (语料库共 {n_lines} 张)",
        f"- 耗时: {summary['elapsed_s']}s ({summary['fps_processed']} 帧/秒) | 深度模型: {'开启' if summary['depth_enabled'] else '关闭'} stride={depth_stride}",
        f"- 屏幕弹窗分布: `{summary['modal_counts']}`",
        f"- 光流状态分布: `{summary['flow_counts']}`",
        f"- 小地图朝向可读率: **{summary['heading_valid_pct']}%**, 朝向跳变(>=45°非转向): **{summary['heading_glitches']}**",
        "",
        "## 平滑直行帧命令对照（视频真值：人正顺畅前进 → 程序应给 advance）",
        "",
        "| 方案 | 误判阻挡帧 | 误判率 |",
        "| --- | --- | --- |",
        f"| 纯 OpenCV 2D (`center_blocked`) | {sw['cv_fp']}/{sw['frames']} | **{sw['cv_fp_pct']}%** |",
        f"| A+B 融合(无深度) | {sw['ab_fp']}/{sw['frames']} | **{sw['ab_fp_pct']}%** |",
        f"| A+B+C 融合(含深度) | {sw['abc_fp']}/{sw['frames']} | **{sw['abc_fp_pct']}%** |",
        f"| 其中融合 `need_backstep` | {sw['abc_backstep']}/{sw['frames']} | {sw['abc_backstep_pct']}% |",
        "",
        f"- 视频验证平滑直行帧总数: **{sw['frames']}** 张",
        f"- 命令不一致帧数 (程序给 block/backstep): **{sw['abc_disagree']}** 张",
        f"- 直行时辅助层误报: 光流壁接触 `{sw['flow_contact_fp']}` | 弹窗误报 `{sw['modal_fp']}`",
        f"- 严格真值子集（朝向可读且 |Δ朝向|≤12°、连续≥3 帧）: {summary['strict_smooth_walk']['frames']} 帧，"
        f"OpenCV 假阻挡 {summary['strict_smooth_walk']['cv_fp']} ({summary['strict_smooth_walk']['cv_fp_pct']}%)，"
        f"A+B+C 假阻挡 {summary['strict_smooth_walk']['abc_fp']} ({summary['strict_smooth_walk']['abc_fp_pct']}%)",
        "",
        "## 全帧命令分布",
        "",
        f"- OpenCV 阻挡率: {summary['all_frames']['cv_blocked_pct']}%",
        f"- A+B 融合阻挡率: {summary['all_frames']['ab_blocked_pct']}%",
        f"- A+B+C 融合阻挡率: {summary['all_frames']['abc_blocked_pct']}% / 需后退率 {summary['all_frames']['abc_need_backstep_pct']}%",
        "",
        "## 分视频明细（按平滑直行假阻挡率排序）",
        "",
        "| 视频 | 帧数 | 直行帧 | OpenCV 假阻挡 | A+B 假阻挡 | A+B+C 假阻挡 | 朝向跳变 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    ranked = sorted(
        per_video.items(),
        key=lambda kv: (
            -(kv[1]["walk_abc_fp"] / max(1, kv[1]["smooth_walk_frames"])),
            -kv[1]["smooth_walk_frames"],
        ),
    )
    for vid, st in ranked:
        w = max(1, st["smooth_walk_frames"])
        lines.append(
            f"| {vid} | {st['images']} | {st['smooth_walk_frames']} | "
            f"{st['walk_cv_fp']} ({100.0*st['walk_cv_fp']/w:.0f}%) | "
            f"{st['walk_ab_fp']} ({100.0*st['walk_ab_fp']/w:.0f}%) | "
            f"{st['walk_abc_fp']} ({100.0*st['walk_abc_fp']/w:.0f}%) | {st['heading_glitches']} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"\n[DONE] frames={frames} videos={len(per_video)} elapsed={elapsed:.1f}s\n"
        f"  smooth_walk={walk} | cv_fp={sw['cv_fp']} ({sw['cv_fp_pct']}%) -> "
        f"ab_fp={sw['ab_fp']} ({sw['ab_fp_pct']}%) -> abc_fp={sw['abc_fp']} ({sw['abc_fp_pct']}%)\n"
        f"  heading_valid={summary['heading_valid_pct']}% glitches={summary['heading_glitches']}\n"
        f"  report -> {out_dir / 'report.md'}",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate dense frame corpus: program vision vs video ground truth.")
    ap.add_argument("--corpus-dir", default=str(DEFAULT_CORPUS_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_CORPUS_DIR / "eval"))
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--depth-stride", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    args = ap.parse_args()
    evaluate_frame_corpus(
        Path(args.corpus_dir),
        out_dir=Path(args.out_dir),
        use_depth=not args.no_depth,
        depth_stride=args.depth_stride,
        limit=args.limit,
        max_seconds_per_video=args.max_seconds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
