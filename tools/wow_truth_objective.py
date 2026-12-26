"""Independent, native-fps objective motion evidence for every sampled video frame.

Uses the SOURCE mp4 (30 fps), NOT the bot's vision stack, to measure whether the world
camera is translating forward (player running) during the +-0.45s around each 2 Hz corpus
frame, plus simple HUD presence features computed from the saved corpus frame:

  - ground optical flow (Farneback on 320x240 gray, consecutive native frames)
  - radial divergence about the focus of expansion in LEFT / CENTER / RIGHT lower zones
  - f_fwd = fraction of native frame pairs with all three ground zones expanding & moving
  - f_static = fraction of pairs with median ground flow < 0.25 px (standing / idle)
  - hud_sat / hud_edge = colour saturation and horizontal edge density of the bottom action-bar band

Output: logs/video_verify/objective_motion.csv
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "logs" / "video_verify"
W, H = 320, 240
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RX = xx - W / 2.0
RY = yy - H * 0.52
RN = np.hypot(RX, RY) + 1e-6
UX = RX / RN
UY = RY / RN
ZONES = {"L": (125, 230, 10, 95), "C": (125, 230, 105, 215), "R": (125, 230, 220, 310)}


def hud_features(img_path: str):
    im = cv2.imread(img_path)
    if im is None:
        return "", ""
    h, w = im.shape[:2]
    band = im[int(h * 0.86) : int(h * 0.995), int(w * 0.22) : int(w * 0.78)]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    sat = float(((hsv[..., 1] > 70) & (hsv[..., 2] > 80)).mean())
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    edge = float((np.abs(np.diff(gray.astype(np.int16), axis=1)) > 18).mean())
    return round(sat, 3), round(edge, 3)


def _run_video(args):
    video, items, video_abs = args
    cap = cv2.VideoCapture(video_abs)
    if not cap.isOpened():
        return [{"video": video, "t_s": it["t_s"], "frame_idx": it["frame_idx"], "error": "no_video"} for it in items]
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # pair metrics at frame index i (flow between i-1 and i)
    pair_t = []
    metrics = {"mag_C": [], "div_L": [], "div_C": [], "div_R": [], "mag_L": [], "mag_R": [], "u_C": []}
    prev = None
    idx = 0
    max_t = max(float(it["t_s"]) for it in items)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx / fps > max_t + 0.8:
            break
        g = cv2.cvtColor(cv2.resize(frame, (W, H)), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            u = fl[..., 0]
            v = fl[..., 1]
            mag = np.hypot(u, v)
            div = u * UX + v * UY
            for k, (y0, y1, x0, x1) in ZONES.items():
                metrics["mag_" + k].append(float(np.median(mag[y0:y1, x0:x1])))
                metrics["div_" + k].append(float(np.median(div[y0:y1, x0:x1])))
                if k == "C":
                    metrics["u_C"].append(abs(float(np.median(u[y0:y1, x0:x1]))))
            pair_t.append(idx / fps)
        prev = g
        idx += 1
    cap.release()
    pair_t = np.asarray(pair_t, dtype=np.float32)
    arr = {k: np.asarray(v, dtype=np.float32) for k, v in metrics.items()}
    out = []
    for it in items:
        t = float(it["t_s"])
        mask = (pair_t >= t - 0.45) & (pair_t <= t + 0.45)
        n = int(mask.sum())
        row = {"video": video, "t_s": it["t_s"], "frame_idx": it["frame_idx"], "n_pairs": n}
        if n == 0:
            row.update({"error": "no_pairs"})
            out.append(row)
            continue
        mL = arr["mag_L"][mask]; mC = arr["mag_C"][mask]; mR = arr["mag_R"][mask]
        dL = arr["div_L"][mask]; dC = arr["div_C"][mask]; dR = arr["div_R"][mask]
        uC = arr["u_C"][mask]
        fwd = (mL > 0.6) & (mC > 0.6) & (mR > 0.6) & (dL > 0.3) & (dC > 0.3) & (dR > 0.3)
        row.update({
            "mag_C": round(float(np.median(mC)), 3),
            "div_L": round(float(np.median(dL)), 3),
            "div_C": round(float(np.median(dC)), 3),
            "div_R": round(float(np.median(dR)), 3),
            "u_C": round(float(np.median(uC)), 3),
            "f_fwd": round(float(fwd.mean()), 3),
            "f_static": round(float((mC < 0.25).mean()), 3),
            "outdoor_patch": int(it.get("outdoor", 0)) if "outdoor" in it else "",
        })
        sat, edge = hud_features(str(REPO / it["image_rel"]))
        row["hud_sat"] = sat
        row["hud_edge"] = edge
        out.append(row)
    return out


def main():
    reg = json.loads((ROOT / "registry.json").read_text(encoding="utf-8"))
    vabs = {v["slug"]: v["video_abs"] for v in reg["videos"]}
    by_video = {}
    for mp in sorted(glob.glob(str(ROOT / "corpus" / "shard_*" / "manifest.jsonl"))):
        for line in Path(mp).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                it = json.loads(line)
            except Exception:
                continue
            by_video.setdefault(it["video"], []).append(it)
    tasks = []
    for v, items in sorted(by_video.items()):
        items.sort(key=lambda r: float(r["t_s"]))
        tasks.append((v, items, vabs.get(v, "")))
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_run_video, tasks):
            rows.extend(res)
    cols = [
        "video", "t_s", "frame_idx", "n_pairs", "mag_C", "div_L", "div_C", "div_R", "u_C",
        "f_fwd", "f_static", "hud_sat", "hud_edge", "error",
    ]
    out_csv = ROOT / "objective_motion.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("rows", len(rows), "videos", len(tasks), "->", out_csv)


if __name__ == "__main__":
    main()
