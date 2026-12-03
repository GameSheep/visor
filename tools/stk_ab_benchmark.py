"""Paired live A/B benchmark for STK actuator dynamics & holdout unseen-track validation.

Starts every OFF and ON arm from the exact same shared memory snapshot (`corner_speeds.json`,
`geometry_policy.npz`, `actuator_dynamics.json`) with `freeze_shared=True`, alternates
execution order (`OFF->ON`, `ON->OFF`, ...) across tracks, includes a dedicated holdout track
never tuned during development, and saves aligned pre-departure causal timelines plus
same-window turn-angle calibration reports.

Usage:
  python -m tools.stk_ab_benchmark
  python -m tools.stk_ab_benchmark --tracks lighthouse snowmountain hacienda --holdout cornfield_crossing
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2

from visor.atomic import atomic_write_json
from visor.games.control import build_transfer_scoreboard
from visor.games.supertuxkart.driver import run_stk_evolution

SHARED_FILES = ("corner_speeds.json", "geometry_policy.npz", "actuator_dynamics.json", "object_effects.json")


def _copy_snapshot(src_shared: Path, dst_shared: Path) -> list[str]:
    dst_shared.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in SHARED_FILES:
        src = src_shared / name
        if src.exists():
            shutil.copyfile(src, dst_shared / name)
            copied.append(name)
    return copied


def _compact_arm_record(arm: str, pair_idx: int, order_pos: int, row: dict[str, Any], root: Path) -> dict[str, Any]:
    m = row["metrics"]
    verified = m.get("finish_screen_verified") is True
    timed_out = (not verified) and (not bool(m.get("aborted", False)))
    return {
        "arm": arm,
        "pair": pair_idx,
        "order": order_pos,
        "verified": verified,
        "timed_out": timed_out,
        "seconds": m.get("finish_time_s"),
        "rescues": m.get("crashes"),
        "departures": m.get("off_track"),
        "outside_route_pct": m.get("outside_route_pct"),
        "counter_steers": m.get("counter_steers"),
        "heading_rms_deg": m.get("heading_rms_deg"),
        "repeat_error_rate": m.get("repeat_error_rate", 0.0),
        "focus_pauses": m.get("focus_pauses", 0),
        "interrupted": m.get("aborted", False),
        "decision": row.get("decision"),
        "use_dynamics": m.get("use_dynamics"),
        "feasibility_mode": m.get("feasibility_mode"),
        "dynamics_ticks": m.get("dynamics_active_ticks", 0),
        "dynamics_predicted_ticks": m.get("dynamics_predicted_ticks", 0),
        "dynamics_changed_cmd_ticks": m.get("dynamics_changed_cmd_ticks", 0),
        "dynamics_calibration": m.get("dynamics_calibration"),
        "action_outcome_summary": m.get("action_outcome_summary"),
        "shadow_warn_ticks": m.get("shadow_warn_ticks", 0),
        "shadow_divergence_ticks": m.get("shadow_divergence_ticks", 0),
        "corner_warning_audit": m.get("corner_warning_audit"),
        "early_coast_summary": m.get("early_coast_summary"),
        "departure_summary": m.get("departure_summary"),
        "arm_dir": str(root),
    }


def _summarize_track_pair(a_runs: list[dict[str, Any]], b_runs: list[dict[str, Any]]) -> dict[str, Any]:
    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 3) if vals else None

    def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
        clean_times = [float(r["seconds"]) for r in runs if r["verified"] and not r["focus_pauses"] and isinstance(r.get("seconds"), (int, float))]
        out_vals = [float(r["outside_route_pct"]) for r in runs if isinstance(r.get("outside_route_pct"), (int, float))]
        norm_c = [
            float((r.get("corner_warning_audit") or {}).get("mean_normal_corner_s"))
            for r in runs
            if isinstance((r.get("corner_warning_audit") or {}).get("mean_normal_corner_s"), (int, float))
        ]
        return {
            "runs": len(runs),
            "first_unattended_pass": bool(runs and runs[0]["verified"] and not runs[0]["focus_pauses"]),
            "verified_passes": sum(bool(r["verified"] and not r["focus_pauses"]) for r in runs),
            "timeouts": sum(bool(r.get("timed_out")) for r in runs),
            "total_rescues": sum(int(r.get("rescues") or 0) for r in runs),
            "total_departures": sum(int(r.get("departures") or 0) for r in runs),
            "mean_clean_s": _mean(clean_times),
            "mean_outside_pct": _mean(out_vals),
            "mean_normal_corner_s": _mean(norm_c),
        }

    sa, sb = _agg(a_runs), _agg(b_runs)
    delta_s = (
        round(sb["mean_clean_s"] - sa["mean_clean_s"], 3)
        if sa["mean_clean_s"] is not None and sb["mean_clean_s"] is not None
        else None
    )
    delta_out = (
        round(sb["mean_outside_pct"] - sa["mean_outside_pct"], 3)
        if sa["mean_outside_pct"] is not None and sb["mean_outside_pct"] is not None
        else None
    )
    delta_norm_c = (
        round(sb["mean_normal_corner_s"] - sa["mean_normal_corner_s"], 3)
        if sa["mean_normal_corner_s"] is not None and sb["mean_normal_corner_s"] is not None
        else None
    )
    return {
        "arm_a": sa,
        "arm_b": sb,
        "delta_b_minus_a": {
            "clean_s": delta_s,
            "outside_pct": delta_out,
            "rescues": sb["total_rescues"] - sa["total_rescues"],
            "departures": sb["total_departures"] - sa["total_departures"],
            "timeouts": sb["timeouts"] - sa["timeouts"],
            "normal_corner_s": delta_norm_c,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="dynamics", choices=["dynamics", "early_coast"],
                        help="Paired A/B experiment: `dynamics` (OFF vs ON) or `early_coast` (both dynamics ON: shadow vs early_coast)")
    parser.add_argument("--train", default="sandtrack", help="Source track used to capture the shared memory snapshot")
    parser.add_argument("--snapshot", type=Path, default=None, help="Optional existing shared snapshot dir (contains actuator_dynamics.json)")
    parser.add_argument("--tracks", nargs="+", default=["lighthouse", "snowmountain", "hacienda"], help="Validation tracks for paired A/B runs")
    parser.add_argument("--holdout", default="cornfield_crossing", help="Dedicated unseen holdout track never tuned during development (empty to skip)")
    parser.add_argument("--pairs", type=int, default=1, help="Independent cold-start alternating A/B pairs per track (default 1)")
    parser.add_argument("--train-attempts", type=int, default=2, help="Max source attempts to capture a verified snapshot")
    parser.add_argument("--seconds", type=float, default=150.0, help="Per-attempt time budget in seconds")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.out is None:
        prefix = "ab-coast" if args.experiment == "early_coast" else "ab"
        args.out = Path("logs/stk") / time.strftime(f"{prefix}-%Y%m%d-%H%M%S")

    arm_a, arm_b = ("shadow", "early_coast") if args.experiment == "early_coast" else ("off", "on")

    eval_tracks = list(args.tracks)
    holdout = str(args.holdout or "").strip()
    if holdout and holdout not in eval_tracks:
        eval_tracks.append(holdout)
    if args.pairs < 1 or args.seconds <= 0 or not eval_tracks:
        parser.error("provide at least one evaluation track and positive --pairs / --seconds")

    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    report_path = args.out / "report_ab.json"
    print(report_path.resolve(), flush=True)

    # Phase 1: Capture or reuse shared snapshot
    if args.snapshot is not None:
        snapshot_dir = args.snapshot
    else:
        train_root = args.out / f"source_{args.train}"
        snapshot_dir = train_root / "games" / "supertuxkart"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        captured = False
        for att in range(1, args.train_attempts + 1):
            with (train_root / f"train-{att}.log").open("w", encoding="utf-8") as stream:
                res = run_stk_evolution(
                    track=args.train,
                    laps=1,
                    rounds=1,
                    round_max_s=args.seconds,
                    launch_fresh=True,
                    knowledge_root=train_root,
                    freeze_shared=False,
                    use_dynamics=True,
                    feasibility_mode="shadow",
                    enable_visual_learning=False,
                    on_log=lambda line: print(line, file=stream, flush=True),
                )
            row = res["results"][0]
            m = row["metrics"]
            print(f"[source {args.train} #{att}] verified={m.get('finish_screen_verified')} s={m.get('finish_time_s')} dyn_samples={m.get('dynamics_samples')}", flush=True)
            if m.get("aborted"):
                return 130
            if m.get("finish_screen_verified") is True and (snapshot_dir / "actuator_dynamics.json").exists():
                captured = True
                break
        if not captured:
            print("Failed to capture verified source snapshot with actuator_dynamics.json; aborting.", flush=True)
            return 1

    report: dict[str, Any] = {
        "experiment": args.experiment,
        "protocol": "independent_cold_start_pairs",
        "arm_a": arm_a,
        "arm_b": arm_b,
        "source": args.train,
        "snapshot_dir": str(snapshot_dir.resolve()),
        "tracks": list(args.tracks),
        "holdout": holdout or None,
        "pairs_per_track": args.pairs,
        "runs": {arm_a: {}, arm_b: {}},
        "paired_tracks": {},
    }

    # Phase 2: Alternating paired cold-start runs from identical snapshot copies
    for t_idx, track in enumerate(eval_tracks):
        a_list = report["runs"][arm_a].setdefault(track, [])
        b_list = report["runs"][arm_b].setdefault(track, [])
        for pair_idx in range(1, args.pairs + 1):
            order = (arm_a, arm_b) if ((t_idx + pair_idx) % 2 == 1) else (arm_b, arm_a)
            for order_pos, arm in enumerate(order, start=1):
                arm_root = args.out / f"{track}_p{pair_idx}_{arm}"
                _copy_snapshot(snapshot_dir, arm_root / "games" / "supertuxkart")
                arm_use_dyn = True if args.experiment == "early_coast" else (arm == "on")
                arm_feas = "early_coast" if (args.experiment == "early_coast" and arm == "early_coast") else "shadow"
                with (arm_root / "run.log").open("w", encoding="utf-8") as stream:
                    res = run_stk_evolution(
                        track=track,
                        laps=1,
                        rounds=1,
                        round_max_s=args.seconds,
                        launch_fresh=True,
                        knowledge_root=arm_root,
                        freeze_shared=True,
                        use_dynamics=arm_use_dyn,
                        feasibility_mode=arm_feas,
                        enable_visual_learning=False,
                        on_log=lambda line: print(line, file=stream, flush=True),
                    )
                rec = _compact_arm_record(arm, pair_idx, order_pos, res["results"][0], arm_root)
                (b_list if arm == arm_b else a_list).append(rec)
                dep_diag = (rec.get("departure_summary") or {}).get("first_diagnosis") or "clean"
                cwa = rec.get("corner_warning_audit") or {}
                ec = rec.get("early_coast_summary") or {}
                print(
                    f"[{track}{' (HOLDOUT)' if track == holdout else ''} p{pair_idx} {arm.upper()}] "
                    f"ver={rec['verified']} s={rec['seconds']} res={rec['rescues']} dep={rec['departures']} "
                    f"out={rec['outside_route_pct']}% warn(tp={cwa.get('true_positive',0)},fp={cwa.get('false_positive',0)},fn={cwa.get('false_negative',0)}) "
                    f"coast(n={ec.get('interventions',0)},s={ec.get('total_coast_s',0.0)}) | {dep_diag}",
                    flush=True,
                )
                report["paired_tracks"][track] = _summarize_track_pair(a_list, b_list)
                report[f"scoreboard_{arm_a}"] = build_transfer_scoreboard(report["runs"][arm_a], fallback_attempt_s=args.seconds)
                report[f"scoreboard_{arm_b}"] = build_transfer_scoreboard(report["runs"][arm_b], fallback_attempt_s=args.seconds)
                if holdout and holdout in report["runs"][arm_a] and holdout in report["runs"][arm_b]:
                    report["holdout_comparison"] = {
                        "track": holdout,
                        arm_a: report["runs"][arm_a][holdout],
                        arm_b: report["runs"][arm_b][holdout],
                        "summary": report["paired_tracks"].get(holdout),
                    }
                atomic_write_json(report_path, report, indent=2)
                if rec["interrupted"]:
                    return 130

    print(f"\n=== PAIRED A/B SCOREBOARD ({args.experiment}: {arm_a} vs {arm_b}) ===", flush=True)
    print(f"{arm_a.upper():11s}:", json.dumps(report.get(f"scoreboard_{arm_a}"), ensure_ascii=False), flush=True)
    print(f"{arm_b.upper():11s}:", json.dumps(report.get(f"scoreboard_{arm_b}"), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
