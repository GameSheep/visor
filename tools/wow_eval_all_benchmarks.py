"""Unified All-Dataset Vision Regression Evaluator (Tirisfal 209 + Growing Multi-Biome Video Benchmark).

Never regresses on just the original 209 Tirisfal screenshots — automatically evaluates:
  1. Part A: All user-annotated screenshots (`logs/wow-review-feedback*.json`, currently 209 images)
  2. Part B: Every image in the growing multi-biome video benchmark (`logs/video_benchmark/manifest.json`),
     including paired `prev -> curr` optical-flow + A+B+C 3-sensor fusion evaluation, modal recall,
     hard-negative false-modal rejection, minimap heading recall & drift, and combat/quest cues.

Usage:
    .venv\\Scripts\\python -X utf8 tools\\wow_eval_all_benchmarks.py
    .venv\\Scripts\\python -X utf8 tools\\wow_eval_all_benchmarks.py --save-baseline
    .venv\\Scripts\\python -X utf8 tools\\wow_eval_all_benchmarks.py --check-regression
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visor.games.wow_classic.lamp_state import (
    detect_enemy_nameplates,
    detect_quest_markers,
    read_minimap_facing,
)
from visor.games.wow_classic.minimap_nav import OutdoorMinimapNavigator
from visor.games.wow_classic.screen_state import detect_screen_context
from visor.games.wow_classic.visual_depth import AsyncDepth3DEngine
from visor.games.wow_classic.visual_flow import OpticalFlow3DEngine
from visor.games.wow_classic.visual_fusion import fuse_visual_corridor
from visor.games.wow_classic.visual_obstacle import scan_forward_corridor

FEEDBACK_FILES = [
    Path("logs/wow-review-feedback-20261215-round1.json"),
    Path("logs/wow-review-feedback.json"),
]
DEFAULT_BENCH_DIR = Path("logs/video_benchmark")


def _ang_diff_abs(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return abs(((float(b) - float(a) + 180.0) % 360.0) - 180.0)


def eval_user_annotated_set(
    depth_eng: AsyncDepth3DEngine,
    mm_nav: OutdoorMinimapNavigator,
    *,
    feedback_files: list[Path] = FEEDBACK_FILES,
) -> dict[str, Any]:
    """Evaluate all user-annotated screenshots (currently 209 Tirisfal images)."""
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for fp in feedback_files:
        if not fp.is_file():
            continue
        d = json.loads(fp.read_text(encoding="utf-8-sig"))
        for item_id, item in (d.get("items") or {}).items():
            if not isinstance(item, dict):
                continue
            rel = item.get("image_rel", "")
            img = cv2.imread(rel)
            if img is None:
                continue
            hdg = read_minimap_facing(img)
            cv_s = scan_forward_corridor(img)
            d_s = depth_eng.analyze_frame(img, now=1.0, heading_deg=hdg) if depth_eng.available else None
            mm_nav.reset_temporal()
            m_s = mm_nav.scan(img, zone_hash=32560, cur_heading_deg=hdg, goal_bearing_deg=hdg, now=1.0)
            fused = fuse_visual_corridor(cv_s, depth=d_s, minimap=m_s)
            sc_ctx = detect_screen_context(img)
            rows.append(
                {
                    "id": item_id,
                    "name": Path(rel).name,
                    "status": item.get("status", ""),
                    "tags": item.get("tags") or [],
                    "rec_new_c": item.get("new_center_risk"),
                    "rec_new_hdg": item.get("new_heading"),
                    "cur_hdg": None if hdg is None else round(float(hdg), 1),
                    "cv_blk": bool(cv_s.center_blocked),
                    "fused_blk": bool(fused.center_blocked),
                    "fused_back": bool(fused.need_backstep),
                    "screen_kind": sc_ctx.ui_modal,
                    "screen_non_nav": bool(sc_ctx.blocks_navigation),
                    "near_quest_npc": bool(sc_ctx.near_quest_npc),
                    "friendly_ring_close": bool(sc_ctx.friendly_ring_close),
                    "near_attackable_mob": bool(sc_ctx.near_attackable_mob),
                    "mm_occ": bool(sc_ctx.minimap_occluded),
                    "sctx_ms": sc_ctx.elapsed_ms,
                }
            )
    dt = time.perf_counter() - t0
    blk_rows = [r for r in rows if "这里应判阻挡" in r["tags"]]
    app_with_c = [r for r in rows if r["status"] == "approve" and r["rec_new_c"] is not None]
    app_open = [r for r in app_with_c if r["rec_new_c"] < 0.62]
    app_blk = [r for r in app_with_c if r["rec_new_c"] >= 0.62]
    hdg_rows = [r for r in rows if "朝向仍不准" in r["tags"]]
    hdg_drift_8 = sum(
        1
        for r in hdg_rows
        if (diff := _ang_diff_abs(r["cur_hdg"], r["rec_new_hdg"])) is not None and diff >= 8.0
    )
    hdg_unocc_lost = sum(1 for r in hdg_rows if r["cur_hdg"] is None and not r["mm_occ"])
    return {
        "total_images": len(rows),
        "elapsed_s": round(dt, 1),
        "blocked_tag_hit": sum(1 for r in blk_rows if r["fused_blk"]),
        "blocked_tag_total": len(blk_rows),
        "approve_open_kept": sum(1 for r in app_open if not r["fused_blk"]),
        "approve_open_total": len(app_open),
        "approve_blk_kept": sum(1 for r in app_blk if r["fused_blk"]),
        "approve_blk_total": len(app_blk),
        "hdg_drift_ge8": hdg_drift_8,
        "hdg_unoccluded_lost": hdg_unocc_lost,
        "hdg_tag_total": len(hdg_rows),
        "near_quest_npc_hits": sum(1 for r in rows if r["near_quest_npc"]),
        "friendly_ring_hits": sum(1 for r in rows if r["friendly_ring_close"]),
        "near_attackable_mob_hits": sum(1 for r in rows if r["near_attackable_mob"]),
        "avg_sctx_ms": round(sum(r["sctx_ms"] for r in rows) / max(1, len(rows)), 2),
    }


def eval_video_benchmark_set(
    depth_eng: AsyncDepth3DEngine,
    mm_nav: OutdoorMinimapNavigator,
    *,
    manifest_path: Path,
) -> dict[str, Any]:
    """Evaluate every image in the growing multi-biome video benchmark manifest."""
    if not manifest_path.is_file():
        return {"total_images": 0, "total_videos": 0, "error": f"manifest not found: {manifest_path}"}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = [it for it in (manifest.get("items") or []) if isinstance(it, dict)]
    t0 = time.perf_counter()

    # Aggregate counters
    walk_total = walk_cv_fp = walk_depth_fp = walk_fused_fp = 0
    modal_tot: dict[str, int] = defaultdict(int)
    modal_hit: dict[str, int] = defaultdict(int)
    hard_neg_tot = hard_neg_fp = 0
    hdg_tot = hdg_hit = hdg_drift_12 = 0
    cue_tot = cue_hit = 0
    sctx_ms_sum = 0.0
    evaluated = 0

    per_video: dict[str, dict[str, Any]] = {}

    for it in items:
        img = cv2.imread(it["image_rel"])
        if img is None:
            continue
        evaluated += 1
        vid = str(it.get("video", "unknown"))
        vstat = per_video.setdefault(
            vid,
            {
                "biome": it.get("biome", vid),
                "batch": it.get("batch", ""),
                "images": 0,
                "walk_tot": 0,
                "walk_cv_fp": 0,
                "walk_fused_fp": 0,
                "modal_tot": 0,
                "modal_hit": 0,
                "neg_tot": 0,
                "neg_fp": 0,
                "hdg_tot": 0,
                "hdg_hit": 0,
                "hdg_drift": 0,
            },
        )
        vstat["images"] += 1
        cats = set(it.get("categories") or [])

        sc_ctx = detect_screen_context(img)
        sctx_ms_sum += sc_ctx.elapsed_ms
        hdg = read_minimap_facing(img)

        # 1) Modal recall checks
        for mkind in ("world_map", "quest_dialog", "quest_log"):
            if f"modal_{mkind}" in cats:
                modal_tot[mkind] += 1
                vstat["modal_tot"] += 1
                if sc_ctx.ui_modal == mkind:
                    modal_hit[mkind] += 1
                    vstat["modal_hit"] += 1

        # 2) Hard-negative false-modal check
        if "no_modal_hard_neg" in cats or it.get("expected_modal") == "none":
            if "no_modal_hard_neg" in cats:
                hard_neg_tot += 1
                vstat["neg_tot"] += 1
                if sc_ctx.ui_modal != "none":
                    hard_neg_fp += 1
                    vstat["neg_fp"] += 1

        # 3) Minimap heading recall & drift check
        if "heading_stable" in cats:
            hdg_tot += 1
            vstat["hdg_tot"] += 1
            if hdg is not None:
                hdg_hit += 1
                vstat["hdg_hit"] += 1
                ref_h = it.get("ref_heading_deg")
                diff = _ang_diff_abs(ref_h, hdg)
                if diff is not None and diff >= 12.0:
                    hdg_drift_12 += 1
                    vstat["hdg_drift"] += 1

        # 4) Combat nameplate / quest marker cue recall
        if "combat_or_quest_cue" in cats:
            cue_tot += 1
            plates = detect_enemy_nameplates(img)
            qms = [m for m in detect_quest_markers(img) if m.actionable]
            if plates or qms:
                cue_hit += 1

        # 5) Smooth-walk A+B+C 3-sensor fusion check (using paired prev_image_rel -> OpticalFlow3DEngine!)
        if "smooth_walk_open" in cats:
            walk_total += 1
            vstat["walk_tot"] += 1
            cv_s = scan_forward_corridor(img)
            d_s = depth_eng.analyze_frame(img, now=1.0, heading_deg=hdg) if depth_eng.available else None
            mm_nav.reset_temporal()
            m_s = mm_nav.scan(img, cur_heading_deg=hdg, goal_bearing_deg=hdg, now=1.0)
            fl_s = None
            prev_rel = it.get("prev_image_rel")
            if prev_rel:
                prev_img = cv2.imread(prev_rel)
                if prev_img is not None:
                    dt_pair = max(0.05, min(0.50, float(it.get("t_s", 1.0)) - float(it.get("prev_t_s") or 0.67)))
                    fl_eng = OpticalFlow3DEngine()
                    fl_eng.update(prev_img, now=1.0, w_held=True, cur_heading_deg=hdg)
                    fl_s = fl_eng.update(img, now=1.0 + dt_pair, w_held=True, cur_heading_deg=hdg)
            fused = fuse_visual_corridor(cv_s, depth=d_s, flow=fl_s, minimap=m_s)
            if cv_s.center_blocked:
                walk_cv_fp += 1
                vstat["walk_cv_fp"] += 1
            if d_s is not None and d_s.valid and d_s.center_blocked:
                walk_depth_fp += 1
            if fused.center_blocked:
                walk_fused_fp += 1
                vstat["walk_fused_fp"] += 1

    dt = time.perf_counter() - t0
    total_modal = sum(modal_tot.values())
    total_modal_hit = sum(modal_hit.values())

    return {
        "total_videos": len(per_video),
        "total_images": evaluated,
        "elapsed_s": round(dt, 1),
        "avg_sctx_ms": round(sctx_ms_sum / max(1, evaluated), 2),
        "smooth_walk_total": walk_total,
        "smooth_walk_cv_fp": walk_cv_fp,
        "smooth_walk_cv_fp_pct": round(100.0 * walk_cv_fp / max(1, walk_total), 1),
        "smooth_walk_depth_fp": walk_depth_fp,
        "smooth_walk_depth_fp_pct": round(100.0 * walk_depth_fp / max(1, walk_total), 1),
        "smooth_walk_fused_fp": walk_fused_fp,
        "smooth_walk_fused_fp_pct": round(100.0 * walk_fused_fp / max(1, walk_total), 1),
        "modal_total": total_modal,
        "modal_hit": total_modal_hit,
        "modal_recall_pct": round(100.0 * total_modal_hit / max(1, total_modal), 1),
        "modal_by_kind": {k: {"hit": modal_hit[k], "total": modal_tot[k]} for k in sorted(modal_tot)},
        "hard_neg_total": hard_neg_tot,
        "hard_neg_fp": hard_neg_fp,
        "hard_neg_fp_pct": round(100.0 * hard_neg_fp / max(1, hard_neg_tot), 1),
        "heading_total": hdg_tot,
        "heading_hit": hdg_hit,
        "heading_recall_pct": round(100.0 * hdg_hit / max(1, hdg_tot), 1),
        "heading_drift_ge12": hdg_drift_12,
        "cue_total": cue_tot,
        "cue_hit": cue_hit,
        "cue_recall_pct": round(100.0 * cue_hit / max(1, cue_tot), 1),
        "per_video": dict(sorted(per_video.items())),
    }


def check_regressions(report: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Compare current unified report against saved baseline; return list of regression messages."""
    errs: list[str] = []
    ua = report.get("user_annotated") or {}
    ua_b = baseline.get("user_annotated") or {}
    if ua.get("total_images", 0) == ua_b.get("total_images", 0):
        if ua.get("blocked_tag_hit", 0) < ua_b.get("blocked_tag_hit", 0):
            errs.append(f"Tirisfal blocked_tag_hit regressed: {ua.get('blocked_tag_hit')} < {ua_b.get('blocked_tag_hit')}")
        if ua.get("approve_open_kept", 0) < ua_b.get("approve_open_kept", 0):
            errs.append(f"Tirisfal approve_open_kept regressed: {ua.get('approve_open_kept')} < {ua_b.get('approve_open_kept')}")
    else:
        # Compare hit rates when raw debug frames rotated out of disk
        b_blk_rate = ua.get("blocked_tag_hit", 0) / max(1, ua.get("blocked_tag_total", 1))
        b_blk_ref = ua_b.get("blocked_tag_hit", 0) / max(1, ua_b.get("blocked_tag_total", 1))
        if b_blk_rate < b_blk_ref:
            errs.append(f"Tirisfal blocked_tag rate regressed: {ua.get('blocked_tag_hit')}/{ua.get('blocked_tag_total')} < {b_blk_ref:.1%}")
        o_rate = ua.get("approve_open_kept", 0) / max(1, ua.get("approve_open_total", 1))
        o_ref = ua_b.get("approve_open_kept", 0) / max(1, ua_b.get("approve_open_total", 1))
        if o_rate < o_ref:
            errs.append(f"Tirisfal approve_open rate regressed: {ua.get('approve_open_kept')}/{ua.get('approve_open_total')} < {o_ref:.1%}")
    if ua.get("hdg_drift_ge8", 0) > ua_b.get("hdg_drift_ge8", 0):
        errs.append(f"Tirisfal hdg_drift_ge8 regressed: {ua.get('hdg_drift_ge8')} > {ua_b.get('hdg_drift_ge8')}")
    if ua.get("hdg_unoccluded_lost", 0) > ua_b.get("hdg_unoccluded_lost", 0):
        errs.append(f"Tirisfal hdg_unoccluded_lost regressed: {ua.get('hdg_unoccluded_lost')} > {ua_b.get('hdg_unoccluded_lost')}")

    vb = report.get("video_benchmark") or {}
    vb_b = baseline.get("video_benchmark") or {}
    if vb_b.get("total_images", 0) > 0 and vb.get("total_images", 0) >= vb_b.get("total_images", 0):
        if vb.get("smooth_walk_fused_fp_pct", 0.0) > vb_b.get("smooth_walk_fused_fp_pct", 100.0) + 2.5:
            errs.append(
                f"Multi-biome smooth_walk_fused_fp_pct regressed: "
                f"{vb.get('smooth_walk_fused_fp_pct')}% > {vb_b.get('smooth_walk_fused_fp_pct')}% + 2.5%"
            )
        if vb.get("modal_recall_pct", 0.0) < vb_b.get("modal_recall_pct", 0.0) - 3.0:
            errs.append(
                f"Multi-biome modal_recall_pct regressed: "
                f"{vb.get('modal_recall_pct')}% < {vb_b.get('modal_recall_pct')}% - 3.0%"
            )
        if vb.get("hard_neg_fp_pct", 0.0) > vb_b.get("hard_neg_fp_pct", 0.0) + 2.0:
            errs.append(
                f"Multi-biome hard_neg_fp_pct regressed: "
                f"{vb.get('hard_neg_fp_pct')}% > {vb_b.get('hard_neg_fp_pct')}% + 2.0%"
            )
        if vb.get("heading_recall_pct", 0.0) < vb_b.get("heading_recall_pct", 0.0) - 3.0:
            errs.append(
                f"Multi-biome heading_recall_pct regressed: "
                f"{vb.get('heading_recall_pct')}% < {vb_b.get('heading_recall_pct')}% - 3.0%"
            )
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description="Run unified vision regression across Tirisfal 209 + all video benchmark images.")
    ap.add_argument("--bench-dir", default=str(DEFAULT_BENCH_DIR))
    ap.add_argument("--save-baseline", action="store_true", help="Save current metrics as baseline_metrics.json")
    ap.add_argument("--check-regression", action="store_true", help="Fail with exit code 2 if metrics regressed vs baseline")
    args = ap.parse_args()

    bench_dir = Path(args.bench_dir)
    manifest_path = bench_dir / "manifest.json"
    baseline_path = bench_dir / "baseline_metrics.json"
    report_path = bench_dir / "last_eval_report.json"

    depth_eng = AsyncDepth3DEngine()
    mm_nav = OutdoorMinimapNavigator()
    try:
        ua = eval_user_annotated_set(depth_eng, mm_nav)
        vb = eval_video_benchmark_set(depth_eng, mm_nav, manifest_path=manifest_path)
    finally:
        depth_eng.close()

    total_all = int(ua["total_images"]) + int(vb.get("total_images", 0))
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_all_images": total_all,
        "user_annotated": ua,
        "video_benchmark": vb,
    }
    bench_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"==========================================================================")
    print(f" 全量视觉回归汇总 | 总评测图片: {total_all} 张 (人工标注 {ua['total_images']} + 视频抽取 {vb.get('total_images', 0)} / {vb.get('total_videos', 0)} 段视频)")
    print(f"==========================================================================")
    print(f"\n[A] 人工标注提瑞斯法集 ({ua['total_images']} 张, {ua['elapsed_s']}s, avg screen_ctx={ua['avg_sctx_ms']}ms):")
    print(f"  这里应判阻挡        : {ua['blocked_tag_hit']}/{ua['blocked_tag_total']}")
    print(f"  approve 原判可通保持: {ua['approve_open_kept']}/{ua['approve_open_total']}")
    print(f"  approve 原判阻挡保持: {ua['approve_blk_kept']}/{ua['approve_blk_total']}")
    print(f"  朝向偏移>=8° / 未遮挡丢失: {ua['hdg_drift_ge8']}/{ua['hdg_tag_total']} | {ua['hdg_unoccluded_lost']}")
    print(
        f"  语义命中 (NPC/绿圈/可打怪): "
        f"{ua['near_quest_npc_hits']} / {ua['friendly_ring_hits']} / {ua['near_attackable_mob_hits']}"
    )

    if vb.get("total_images", 0) > 0:
        print(
            f"\n[B] 持续增长的多地貌视频图库 ({vb['total_images']} 张, 覆盖 {vb['total_videos']} 段视频, "
            f"{vb['elapsed_s']}s, avg screen_ctx={vb['avg_sctx_ms']}ms):"
        )
        print(
            f"  平滑直行假阻挡 (OpenCV -> Depth -> 融合): "
            f"{vb['smooth_walk_cv_fp_pct']}% ({vb['smooth_walk_cv_fp']}/{vb['smooth_walk_total']}) -> "
            f"{vb['smooth_walk_depth_fp_pct']}% -> "
            f"{vb['smooth_walk_fused_fp_pct']}% ({vb['smooth_walk_fused_fp']}/{vb['smooth_walk_total']})"
        )
        print(f"  弹窗召回率 ({vb['modal_hit']}/{vb['modal_total']} = {vb['modal_recall_pct']}%): {vb['modal_by_kind']}")
        print(f"  难负样本误报弹窗 (沙漠/黑边/暗雾): {vb['hard_neg_fp']}/{vb['hard_neg_total']} ({vb['hard_neg_fp_pct']}%)")
        print(
            f"  小地图稳定朝向召回 / 偏移>=12°: "
            f"{vb['heading_hit']}/{vb['heading_total']} ({vb['heading_recall_pct']}%) | drift={vb['heading_drift_ge12']}"
        )
        print(f"  战斗血条/任务感叹号召回: {vb['cue_hit']}/{vb['cue_total']} ({vb['cue_recall_pct']}%)")
        print("\n  分视频明细:")
        for vid, st in vb["per_video"].items():
            w_str = f"{st['walk_cv_fp']}->{st['walk_fused_fp']}/{st['walk_tot']}" if st["walk_tot"] else "-"
            m_str = f"{st['modal_hit']}/{st['modal_tot']}" if st["modal_tot"] else "-"
            n_str = f"{st['neg_fp']}/{st['neg_tot']}" if st["neg_tot"] else "-"
            h_str = f"{st['hdg_hit']}/{st['hdg_tot']}(d={st['hdg_drift']})" if st["hdg_tot"] else "-"
            print(
                f"    {vid:26s} [{st['batch']:6s}] img={st['images']:2d} | walk_fp={w_str:9s} | "
                f"modal={m_str:5s} | neg_fp={n_str:5s} | hdg={h_str}"
            )

    if args.save_baseline:
        baseline_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[SAVED] Baseline metrics updated -> {baseline_path}")

    if args.check_regression and baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        errs = check_regressions(report, baseline)
        if errs:
            print("\n[REGRESSION FAILED]:")
            for e in errs:
                print(f"  - {e}")
            return 2
        print("\n[OK] Zero regressions against saved baseline!")

    print(f"\nReport written -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
