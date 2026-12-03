"""Offline probe: run the OpenCV road-corridor detector on saved frames and draw what it decided.

Usage:
    python tools/probe_road.py <image> [<image> ...] [--out dir]

Outputs an annotated copy next to the source (``*_probe.png``) showing, per depth slice,
the chosen center (green dot), the tracked band edges (cyan ticks) and the resulting
near/mid/far offsets, so a human can see whether the corridor really sits on the road.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visor.games.supertuxkart.driver import STKRoadCorridorDetector  # noqa: E402


def annotate(frame: np.ndarray, det: STKRoadCorridorDetector, info: dict) -> np.ndarray:
    h, w = frame.shape[:2]
    sx, sy = w / det.WORK_W, h / det.WORK_H
    out = frame.copy()
    for (cy, xl, cx, xr) in info["road_corridor_pts"]:
        Y = int(round(cy * sy / 1.6))
        cv2.line(out, (int(xl * sx / 1.6), Y), (int(xr * sx / 1.6), Y), (255, 200, 0), 1)
        cv2.circle(out, (int(cx * sx / 1.6), Y), 3, (0, 255, 0), -1)
    if info.get("road_band_pts"):
        for (Y, xl, xr) in info["road_band_pts"]:
            cv2.line(out, (int(xl * sx), int(Y * sy)), (int(xr * sx), int(Y * sy)), (0, 128, 255), 1)
    txt = (
        f"n={info['road_offset_near']:+.2f} m={info['road_offset_mid']:+.2f} "
        f"f={info['road_offset_far']:+.2f} dir={info['road_dir_deg']:+.0f} "
        f"conf={info['road_conf']:.2f} lat={info.get('road_lat_ratio', 0.0):+.2f} "
        f"off={info.get('road_under_kart', 0.0):.2f}"
    )
    cv2.putText(out, txt, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, txt, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    det = STKRoadCorridorDetector()
    outdir = Path(args.out) if args.out else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
    for p in args.images:
        frame = cv2.imread(p)
        if frame is None:
            print(f"!! cannot read {p}")
            continue
        info = det.detect(frame)
        print(f"== {Path(p).name}: { {k: v for k, v in info.items() if not isinstance(v, list)} }")
        vis = annotate(frame, det, info)
        dst = (outdir or Path(p).parent) / (Path(p).stem + "_probe.png")
        cv2.imwrite(str(dst), vis)
        print(f"   -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
