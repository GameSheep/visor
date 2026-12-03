"""Cold-start STK transfer benchmark. Run with python -m tools.stk_transfer."""
import argparse
import json
import shutil
import time
from pathlib import Path

import cv2

from visor.atomic import atomic_write_json
from visor.games.control import build_transfer_scoreboard
from visor.games.supertuxkart.driver import run_stk_evolution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="sandtrack")
    parser.add_argument("--tracks", nargs="+", default=["lighthouse", "snowmountain", "hacienda"])
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=150)
    parser.add_argument("--out", type=Path, default=Path("logs/stk") / time.strftime("transfer-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    tracks = [args.train, *args.tracks]
    if (len(set(tracks)) != len(tracks) or any(Path(t).name != t or t in (".", "..", "") for t in tracks)
            or args.attempts < 1 or args.seconds <= 0):
        parser.error("provide distinct track IDs and a positive attempt/time budget")
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    report = {"source": args.train, "targets": args.tracks, "attempt_limit": args.attempts, "runs": {}}
    path = args.out / "report.json"
    print(path.resolve(), flush=True)
    for track in tracks:
        root = args.out / track
        shared = root / "games" / "supertuxkart"
        shared.mkdir(parents=True)
        if track != args.train:
            for name in ("corner_speeds.json", "geometry_policy.npz", "actuator_dynamics.json", "object_effects.json"):
                source = args.out / args.train / "games" / "supertuxkart" / name
                if source.exists():
                    shutil.copyfile(source, shared / name)
        runs = report["runs"][track] = []
        for attempt in range(1, args.attempts + 1):
            with (root / f"attempt-{attempt}.log").open("w", encoding="utf8") as stream:
                res = run_stk_evolution(track=track, laps=1, rounds=1, round_max_s=args.seconds,
                                        launch_fresh=True, knowledge_root=root, freeze_shared=track != args.train,
                                        enable_visual_learning=False, on_log=lambda line: print(line, file=stream, flush=True))
            row = res["results"][0]
            m = row["metrics"]
            verified = m.get("finish_screen_verified") is True
            runs.append(dict(attempt=attempt, verified=verified, seconds=m.get("finish_time_s"),
                             rescues=m.get("crashes"), departures=m.get("off_track"),
                             transfer_ticks=m.get("corner_transfer_ticks", 0),
                             dynamics_ticks=m.get("dynamics_active_ticks", 0),
                             dynamics_samples=m.get("dynamics_samples", 0),
                             counter_steers=m.get("counter_steers"),
                             heading_rms_deg=m.get("heading_rms_deg"),
                             outside_route_pct=m.get("outside_route_pct"),
                             repeat_error_rate=m.get("repeat_error_rate", 0.0),
                             decision=row["decision"],
                             focus_pauses=m.get("focus_pauses", 0), interrupted=m.get("aborted", False)))
            print(track, runs[-1], flush=True)
            debug = shared / "tracks" / track / "debug"
            for f in debug.glob("round_1_*.png"):
                dest = root / f"attempt-{attempt}-{f.name}"
                f.replace(dest)
            results = [report["runs"].get(t, []) for t in args.tracks]
            report["first_passes"] = sum(bool(r and r[0]["verified"] and not r[0]["focus_pauses"]) for r in results)
            report["unattended_passes"] = sum(any(a["verified"] and not a["focus_pauses"] for a in r) for r in results)
            report["scoreboard"] = build_transfer_scoreboard(
                {t: report["runs"].get(t, []) for t in args.tracks},
                fallback_attempt_s=args.seconds,
            )
            atomic_write_json(path, report, indent=2)
            if runs[-1]["interrupted"]:
                return 130
            if verified and (track != args.train or (shared / "corner_speeds.json").exists()):
                break
        if track == args.train and not (shared / "corner_speeds.json").exists():
            print("No verified source corner samples; benchmark stopped.", flush=True)
            return 1
    if "scoreboard" in report:
        print("SCOREBOARD", json.dumps(report["scoreboard"], ensure_ascii=False), flush=True)
    return int(report["unattended_passes"] < len(args.tracks))


if __name__ == "__main__":
    raise SystemExit(main())
