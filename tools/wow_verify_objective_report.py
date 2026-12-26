"""Build an honest, independent-evidence verification report for the 108 valid WoW videos (v5).

Fixes reporting flaws discovered in audit:
  1. Explicitly reads `depth_enabled` from shard summaries and labels metrics honestly as
     `A+B (无深度)` vs `A+B+C (含深度)` — never mislabels depth-off runs as A+B+C.
  2. Separates `insufficient_evidence` videos (`smooth_walk_frames == 0`) from verified passing
     videos instead of inflating pass rate with 0-sample videos.
  3. Runs a real-obstacle safety gate over all human-tagged `这里应判阻挡` real WoW screenshots
     under approaching optical flow (`cr=0.45, TTC=1.3s`), preventing false-positive overfitting
     from silently turning off proactive wall avoidance.
  4. Reports honest `logs/wow-bot.jsonl` telemetry (file mtime, state breakdown including
     `CORPSE_RUN` share, all detour/reroute/stall/bypass events instead of cherry-picking 4 states).

Outputs: verify_summary_v5.json, per_video_verify_v5.csv, verify_report_v5.md
"""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from visor.games.wow_classic.minimap_nav import OutdoorMinimapNavigator
from visor.games.wow_classic.visual_flow import FlowObstacleScan
from visor.games.wow_classic.visual_fusion import fuse_visual_corridor
from visor.games.wow_classic.visual_obstacle import scan_forward_corridor

ROOT = REPO / "logs" / "video_verify"


def _pick_eval_dir() -> str:
    env = os.environ.get("WOW_VERIFY_EVAL_DIR")
    if env:
        return env
    for cand in ("eval_v7", "eval_v6", "eval_v5", "eval_v4"):
        if (ROOT / cand / "shard_0" / "summary.json").is_file():
            return cand
    return "eval_v7"


def load_csv(p: Path):
    return list(csv.DictReader(p.open(encoding="utf-8")))


def _audit_real_obstacle_safety() -> dict:
    """Measure real-world obstacle recall on human-reviewed `这里应判阻挡` WoW screenshots."""
    mm_nav = OutdoorMinimapNavigator()
    fl_approach = FlowObstacleScan(
        valid=True,
        motion_kind="walking",
        sector_risks=(0.10, 0.10, 0.20, 0.35, 0.45, 0.35, 0.20, 0.10, 0.10),
        sector_ttc_s=(99.0, 99.0, 2.5, 1.6, 1.3, 1.6, 2.5, 99.0, 99.0),
        center_risk=0.45,
        global_flow_mag=1.8,
        ground_flow_v=1.0,
        median_u=0.0,
        wall_contact=False,
        wall_slide_side=0,
        contact_streak=0,
        elapsed_ms=0.5,
    )
    fl_no_ground = FlowObstacleScan(
        valid=True,
        motion_kind="walking",
        sector_risks=(0.05,) * 9,
        sector_ttc_s=(99.0,) * 9,
        center_risk=0.08,
        global_flow_mag=1.5,
        ground_flow_v=0.05,
        median_u=0.0,
        wall_contact=False,
        wall_slide_side=0,
        contact_streak=0,
        elapsed_ms=0.5,
    )
    seen: set[str] = set()
    tot = cv_ok = fused_approach_ok = fused_noground_ok = 0
    for fp in sorted((REPO / "logs").glob("wow-review-feedback*.json")):
        try:
            fb = json.loads(fp.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        for it in (fb.get("items") or {}).values():
            if "这里应判阻挡" not in (it.get("tags") or []):
                continue
            rel = str(it.get("image_rel") or "").strip()
            if not rel or rel in seen:
                continue
            p = Path(rel) if Path(rel).is_absolute() else (REPO / rel)
            if not p.is_file():
                continue
            im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            seen.add(rel)
            tot += 1
            cv_s = scan_forward_corridor(im)
            mm_s = mm_nav.scan(im, zone_hash=32560, cur_heading_deg=0.0, goal_bearing_deg=0.0, now=float(tot))
            if cv_s.center_blocked:
                cv_ok += 1
            if fuse_visual_corridor(cv_s, depth=None, flow=fl_approach, minimap=mm_s).center_blocked:
                fused_approach_ok += 1
            if fuse_visual_corridor(cv_s, depth=None, flow=fl_no_ground, minimap=mm_s).center_blocked:
                fused_noground_ok += 1
    return {
        "total_frames": tot,
        "opencv_blocked": cv_ok,
        "fused_approaching_blocked": fused_approach_ok,
        "fused_approaching_pct": round(100.0 * fused_approach_ok / max(1, tot), 1),
        "fused_occluded_ground_blocked": fused_noground_ok,
        "fused_occluded_ground_pct": round(100.0 * fused_noground_ok / max(1, tot), 1),
    }


def _audit_real_bot_log() -> dict:
    lp = ROOT.parent / "wow-bot.jsonl"
    if not lp.is_file():
        return {"exists": False}
    mtime = datetime.fromtimestamp(lp.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    states = Counter()
    events = Counter()
    steps = wheld_stall = 0
    _OBSTACLE_STATES = frozenset({
        "WALL_LEARN", "WALL_HOP", "VISUAL_AVOID", "DEEP_UNSTICK",
        "SLOPE_CLIMB", "STUCK_ESCAPE", "QUEST_REROUTE", "TERRAIN_SKIRT", "COACH", "COACH_WAIT",
    })
    obstacle_state_steps = 0
    for line in lp.open(encoding="utf-8", errors="ignore"):
        try:
            ev = json.loads(line)
        except Exception:
            continue
        ename = str(ev.get("event") or "")
        events[ename] += 1
        if ename != "step":
            continue
        steps += 1
        st = str(ev.get("state") or "")
        states[st] += 1
        if st in _OBSTACLE_STATES:
            obstacle_state_steps += 1
        fb = ev.get("feedback") or {}
        if isinstance(fb, dict) and fb.get("w_was_held") and abs(float(fb.get("moved_yd") or 0.0)) < 0.05:
            wheld_stall += 1
    return {
        "exists": True,
        "mtime": mtime,
        "steps": steps,
        "corpse_run_steps": states.get("CORPSE_RUN", 0),
        "corpse_run_pct": round(100.0 * states.get("CORPSE_RUN", 0) / max(1, steps), 1),
        "obstacle_or_recovery_steps": obstacle_state_steps,
        "corpse_vis_bypass_events": events.get("corpse_vis_bypass", 0),
        "quest_contact_events": events.get("quest_contact", 0),
        "w_held_stall_steps": wheld_stall,
        "top_states": states.most_common(8),
    }


def main() -> None:
    eval_subdir = _pick_eval_dir()
    registry = json.loads((ROOT / "registry.json").read_text(encoding="utf-8"))
    valid = [v for v in registry["videos"] if v.get("valid")]
    obj = {(r["video"], r["t_s"]): r for r in load_csv(ROOT / "objective_motion.csv")}

    pv: dict[str, dict] = {}
    depth_flags: list[bool] = []
    for f in sorted(glob.glob(str(ROOT / eval_subdir / "shard_*" / "summary.json"))):
        sd = json.loads(Path(f).read_text(encoding="utf-8"))
        depth_flags.append(bool(sd.get("depth_enabled")))
        pv.update(sd.get("per_video", {}))

    depth_enabled_all = bool(depth_flags) and all(depth_flags)
    stack_label = "A+B+C (含深度)" if depth_enabled_all else "A+B (无深度，depth_enabled=False)"

    frames = []
    for f in sorted(glob.glob(str(ROOT / eval_subdir / "shard_*" / "frame_results.csv"))):
        frames.extend(load_csv(Path(f)))
    mism = []
    for f in sorted(glob.glob(str(ROOT / eval_subdir / "shard_*" / "mismatch_smooth_walk.csv"))):
        mism.extend(load_csv(Path(f)))

    frame_total = frame_blocked = 0
    smooth_total = smooth_blocked = 0
    walking_cv_blk = walking_fused_blk = walking_wall_cv = walking_wall_fused = 0
    static_flow_total = static_flow_blocked = slide_total = slide_blocked = 0
    for r in frames:
        frame_total += 1
        blk = r["abc_blocked"] == "1"
        cvb = r["cv_blocked"] == "1"
        if blk:
            frame_blocked += 1
        if r["flow_kind"] == "walking":
            if cvb:
                walking_cv_blk += 1
                walking_fused_blk += int(blk)
                if r["cv_cue"] == "WALL":
                    walking_wall_cv += 1
                    walking_wall_fused += int(blk)
        elif r["flow_kind"] == "wall_contact":
            static_flow_total += 1
            static_flow_blocked += int(blk)
        elif r["flow_kind"] == "wall_slide":
            slide_total += 1
            slide_blocked += int(blk)
        if r["is_smooth_walk"] == "1":
            smooth_total += 1
            smooth_blocked += int(blk)

    residual_rows = []
    residual_by_video: dict[str, list] = {}
    for m in sorted(mism, key=lambda x: (x["video"], float(x["t_s"]))):
        o = obj.get((m["video"], m["t_s"]), {})
        f_fwd = float(o.get("f_fwd") or 0.0)
        hud_edge = float(o.get("hud_edge") or 0.0)
        f_static = float(o.get("f_static") or 0.0)
        is_obj_walk = (f_fwd >= 0.50 and hud_edge >= 0.05)
        if f_fwd >= 0.50 and hud_edge < 0.05:
            reason = "cinematic_no_hud"
        elif f_static >= 0.50 and f_fwd < 0.50:
            reason = "stationary"
        elif f_fwd < 0.50:
            reason = "no_forward_translation"
        else:
            reason = "OBJECTIVE_GAMEPLAY_WALKING"
        row = {
            "slug": m["video"], "t_s": float(m["t_s"]), "cv_cue": m["cv_cue"], "cv_risk": m["cv_risk"],
            "f_fwd": f_fwd, "mag_C": o.get("mag_C", ""), "div_L": o.get("div_L", ""),
            "div_C": o.get("div_C", ""), "div_R": o.get("div_R", ""), "u_C": o.get("u_C", ""),
            "f_static": f_static, "hud_edge": hud_edge, "hud_sat": o.get("hud_sat", ""),
            "objective_gameplay_walking": bool(is_obj_walk), "objective_class": reason,
        }
        residual_rows.append(row)
        residual_by_video.setdefault(m["video"], []).append(row)

    rows = []
    for v in valid:
        slug = v["slug"]
        st = pv.get(slug)
        if not st:
            rows.append({"slug": slug, "bvid": v.get("bvid", ""), "title": (v.get("title") or "")[:70],
                         "status": "missing_eval", "pass": False, "note": "missing_eval"})
            continue
        res = residual_by_video.get(slug, [])
        raw_walk = int(st["smooth_walk_frames"])
        raw_fp = int(st["walk_abc_fp"])
        obj_true_fp = sum(1 for r in res if r["objective_gameplay_walking"])
        glitches = int(st["heading_glitches"])
        if raw_walk == 0:
            status = "insufficient_evidence"
            ok = False
            note = "0 smooth_walk frames (cannot verify walking)"
        elif glitches == 0 and obj_true_fp == 0:
            status = "pass"
            ok = True
            note = "ok"
        else:
            status = "fail"
            ok = False
            note = "objective gameplay walking false block or heading glitch"
        rows.append({
            "slug": slug, "bvid": v.get("bvid", ""), "title": (v.get("title") or "")[:70],
            "video_rel": v.get("video_rel", ""),
            "status": status, "pass": bool(ok), "smooth_walk_frames": raw_walk,
            "raw_abc_fp": raw_fp, "raw_fp_pct": round(100.0 * raw_fp / max(1, raw_walk), 2),
            "residual_verified_nonwalk": raw_fp - obj_true_fp,
            "objective_gameplay_fp": obj_true_fp,
            "heading_glitches": glitches,
            "frames": int(st["images"]),
            "all_fused_blocked_pct": round(100.0 * st["all_abc_blocked"] / max(1, st["images"]), 1),
            "note": note,
        })
    rows.sort(key=lambda r: (r["status"] != "fail", r["status"] != "insufficient_evidence", -(r.get("objective_gameplay_fp") or 0), r["slug"]))

    n_with_walk = sum(1 for r in rows if r["status"] in ("pass", "fail"))
    n_passed_with_walk = sum(1 for r in rows if r["status"] == "pass")
    n_insufficient = sum(1 for r in rows if r["status"] == "insufficient_evidence")
    n_failed = sum(1 for r in rows if r["status"] == "fail")

    bench = []
    bp = ROOT / "walk_collision_bench.json"
    if bp.is_file():
        bench = json.loads(bp.read_text(encoding="utf-8"))

    real_obstacle_safety = _audit_real_obstacle_safety()
    bot_log_audit = _audit_real_bot_log()

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_subdir": eval_subdir,
        "stack_mode": stack_label,
        "depth_enabled_shards": depth_flags,
        "videos_valid": len(valid),
        "videos_with_walk_evidence": n_with_walk,
        "videos_passed_with_evidence": n_passed_with_walk,
        "videos_insufficient_evidence": n_insufficient,
        "videos_failed": n_failed,
        "frames_evaluated": frame_total,
        "smooth_walk_frames": smooth_total,
        "smooth_walk_fused_blocks": smooth_blocked,
        "smooth_walk_fused_block_pct": round(100.0 * smooth_blocked / max(1, smooth_total), 2),
        "residual_blocks": len(residual_rows),
        "residual_objective_gameplay_walking": sum(1 for r in residual_rows if r["objective_gameplay_walking"]),
        "residual_class_counts": {
            k: sum(1 for r in residual_rows if r["objective_class"] == k)
            for k in sorted({r["objective_class"] for r in residual_rows})
        },
        "walking_cv_blocks_retained_pct": round(100.0 * walking_fused_blk / max(1, walking_cv_blk), 1),
        "walking_wall_blocks_retained_pct": round(100.0 * walking_wall_fused / max(1, walking_wall_cv), 1),
        "passive_static_flow_frames": static_flow_total,
        "passive_static_flow_block_pct": round(100.0 * static_flow_blocked / max(1, static_flow_total), 1),
        "wall_slide_frames": slide_total,
        "wall_slide_block_pct": round(100.0 * slide_blocked / max(1, slide_total), 1),
        "all_frames_fused_blocked_pct": round(100.0 * frame_blocked / max(1, frame_total), 1),
        "real_obstacle_safety": real_obstacle_safety,
        "collision_bench": bench,
        "collision_bench_passed": sum(1 for b in bench if b.get("passed")),
        "collision_bench_total": len(bench),
        "bot_log_audit": bot_log_audit,
        "residual_detail": residual_rows,
    }
    (ROOT / "verify_summary_v5.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cols = [
        "slug", "bvid", "title", "status", "pass", "smooth_walk_frames", "raw_abc_fp", "raw_fp_pct",
        "residual_verified_nonwalk", "objective_gameplay_fp", "heading_glitches", "frames",
        "all_fused_blocked_pct", "note", "video_rel",
    ]
    with (ROOT / "per_video_verify_v5.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"# WoW 108 有效视频验证报告（v5 安全优先融合 · {stack_label}）\n",
        f"- 生成时间(UTC): {summary['generated_at']} | 评测目录: `{eval_subdir}`",
        f"- 实际评测传感器栈: **{stack_label}**（分片 `depth_enabled={depth_flags}`）",
        f"- 有直行证据的视频通过: **{n_passed_with_walk}/{n_with_walk}** | 失败: **{n_failed}** | 样本不足(0直行帧，不计通过): **{n_insufficient}**（总有效视频 {len(valid)}）",
        f"- 全语料帧: {frame_total}（2Hz，前 100s）",
        f"- 2D 真值直行帧(smooth_walk): {smooth_total}；融合仍阻挡: {smooth_blocked} ({summary['smooth_walk_fused_block_pct']}%)",
        f"- 残留阻挡帧客观分类: `{summary['residual_class_counts']}`（其中客观判定为游戏内向前行走: **{summary['residual_objective_gameplay_walking']}**）",
        f"- 事前安全门禁（真实人工审核 `这里应判阻挡` 截图，共 {real_obstacle_safety['total_frames']} 帧）："
        f"OpenCV={real_obstacle_safety['opencv_blocked']}/{real_obstacle_safety['total_frames']}，"
        f"逼近态(cr=0.45/TTC=1.3s)融合保留 **{real_obstacle_safety['fused_approaching_blocked']}/{real_obstacle_safety['total_frames']} ({real_obstacle_safety['fused_approaching_pct']}%)**，"
        f"遮地实墙态(gv=0.05)融合保留 **{real_obstacle_safety['fused_occluded_ground_blocked']}/{real_obstacle_safety['total_frames']} ({real_obstacle_safety['fused_occluded_ground_pct']}%)**",
        f"- 行走期墙体保留率：`WALL` 保留 {walking_wall_fused}/{walking_wall_cv} ({summary['walking_wall_blocks_retained_pct']}%)，全部 OpenCV 阻挡保留 {walking_fused_blk}/{walking_cv_blk} ({summary['walking_cv_blocks_retained_pct']}%)",
        f"- 被动录像静止/接触参考帧(含站街/战斗/对话): {static_flow_total} 帧阻挡 {static_flow_blocked} ({summary['passive_static_flow_block_pct']}%)；滑行 {slide_total} 帧阻挡 {slide_blocked} ({summary['wall_slide_block_pct']}%)",
        f"- 闭环多材质无碰撞行走基准: **{summary['collision_bench_passed']}/{summary['collision_bench_total']}** 通过（含纯黑 DARK、石砖 WALL、室外小地图、木栅栏）",
    ]
    if bot_log_audit.get("exists"):
        lines.append(
            f"- 历史实机日志 `logs/wow-bot.jsonl`（mtime={bot_log_audit['mtime']}，非本轮重跑）：共 {bot_log_audit['steps']} 步，"
            f"跑尸占 {bot_log_audit['corpse_run_pct']}% ({bot_log_audit['corpse_run_steps']} 步)，"
            f"避障/恢复状态 {bot_log_audit['obstacle_or_recovery_steps']} 步，跑尸视觉绕障 {bot_log_audit['corpse_vis_bypass_events']} 次，"
            f"按 W 无位移 {bot_log_audit['w_held_stall_steps']} 步"
        )
    lines.append("\n## 闭环多材质无碰撞行走基准\n")
    lines.append("| 布局 | 材质 | 室外小地图 | 通过 | 到达 | wall_bumps | 物理触碰 | visual_avoids | 步数 | 终点距目标(yd) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for b in bench:
        lines.append(
            f"| {b['layout']} | {b.get('material','dark')} | {b.get('outdoor_mm',False)} | {b['passed']} | {b['arrived']} | "
            f"{b['wall_bumps']} | {b.get('physical_contacts',0)} | {b['visual_avoids']} | {b['steps']} | {b['dist_goal_yd']} |"
        )
    lines.append("\n## 残留阻挡帧中客观判定为游戏内行走的条目\n")
    obj_fps = [r for r in residual_rows if r["objective_gameplay_walking"]]
    if obj_fps:
        lines.append("| 视频 | t(s) | 2D cue | f_fwd | mag_C | hud_edge |")
        lines.append("|---|---|---|---|---|---|")
        for r in obj_fps[:40]:
            lines.append(f"| {r['slug']} | {r['t_s']} | {r['cv_cue']} {r['cv_risk']} | {r['f_fwd']} | {r['mag_C']} | {r['hud_edge']} |")
    else:
        lines.append("- 无（0 帧）")
    (ROOT / "verify_report_v5.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in (
        "eval_subdir", "stack_mode", "videos_valid", "videos_with_walk_evidence",
        "videos_passed_with_evidence", "videos_insufficient_evidence", "videos_failed",
        "smooth_walk_frames", "smooth_walk_fused_blocks", "residual_objective_gameplay_walking",
        "residual_class_counts", "walking_wall_blocks_retained_pct",
        "real_obstacle_safety", "collision_bench_passed", "collision_bench_total",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
