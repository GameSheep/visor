"""Objective per-frame video motion evidence for truth auditing.

For every sampled frame in the verification corpus, re-extracts the outdoor minimap patch and
measures the minimap terrain scroll (phase correlation) between consecutive 2 Hz frames.
A genuine forward-walking moment must show *sustained, high-quality* minimap terrain scroll
(player position actually translates on the world map), not a single noisy correlation spike.

Output: logs/video_verify/truth_evidence.csv
"""
from __future__ import annotations

import csv
import glob
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from visor.games.wow_classic.minimap_nav import _extract_outdoor_patch

ROOT = REPO / "logs" / "video_verify"


def _scroll(prev_gray, cur_gray):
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


def _run_video(args):
    video, items = args
    out = []
    prev_gray = None
    prev_t = None
    for it in items:
        t_s = float(it["t_s"])
        img = cv2.imread(str(REPO / it["image_rel"]))
        if img is None:
            continue
        patch, is_outdoor, _occ = _extract_outdoor_patch(img)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if (patch is not None and is_outdoor) else None
        dt = (t_s - prev_t) if prev_t is not None else 0.0
        dt_ok = 0.05 <= dt <= 0.60
        shift, resp = _scroll(prev_gray if dt_ok else None, gray)
        rate = (shift / dt) if dt_ok else 0.0
        # player-arrow heading readability is included for context (cheap import inside worker)
        out.append({
            "video": video, "t_s": t_s, "frame_idx": it.get("frame_idx"),
            "dt": round(dt, 3), "outdoor": int(bool(is_outdoor)), "mm_shift": round(shift, 3),
            "mm_resp": round(resp, 4), "mm_rate": round(rate, 2),
        })
        prev_gray = gray
        prev_t = t_s
    return out


def main() -> None:
    by_video = defaultdict(list)
    for mp in sorted(glob.glob(str(ROOT / "corpus" / "shard_*" / "manifest.jsonl"))):
        for line in Path(mp).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                it = json.loads(line)
            except Exception:
                continue
            by_video[it["video"]].append(it)
    for v in by_video:
        by_video[v].sort(key=lambda r: float(r["t_s"]))
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_run_video, [(v, items) for v, items in sorted(by_video.items())]):
            rows.extend(res)
    cols = ["video", "t_s", "frame_idx", "dt", "outdoor", "mm_shift", "mm_resp", "mm_rate"]
    out_csv = ROOT / "truth_evidence.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("frames", len(rows), "videos", len(by_video), "->", out_csv)


if __name__ == "__main__":
    main()
