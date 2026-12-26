"""Incremental Multi-Biome Video-to-Image Regression Benchmark Builder.

Extracts diverse, deduplicated, self-supervised keyframes (plus 0.33s-earlier companion
frames for optical-flow / 3-sensor fusion replay) from every gameplay video under
`logs/online_videos/` (or any additional `--video-dir` such as personal recordings) into a
permanent, monotonically growing image benchmark under `logs/video_benchmark/`.

Key guarantees:
  - Append-only by default: already-indexed videos and any human-verified overrides
    (`human_verified=True`) in `manifest.json` are preserved untouched.
  - Never touches `profiles/wow-map/` or `logs/wow-review-feedback*.json`.
  - Produces a visual audit contact sheet (`logs/video_benchmark/audit_sample.png`) so
    extracted labels can be visually verified immediately.

Usage:
    .venv\\Scripts\\python -X utf8 tools\\wow_build_video_benchmark.py
    .venv\\Scripts\\python -X utf8 tools\\wow_build_video_benchmark.py --rebuild
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visor.games.wow_classic.lamp_state import (
    detect_enemy_nameplates,
    detect_quest_markers,
    read_minimap_facing,
)
from visor.games.wow_classic.minimap_nav import _extract_outdoor_patch
from visor.games.wow_classic.screen_state import detect_screen_context
from visor.games.wow_classic.visual_flow import OpticalFlow3DEngine

DEFAULT_VIDEO_ROOT = Path("logs/online_videos")
DEFAULT_BENCH_DIR = Path("logs/video_benchmark")

# Known non-gameplay intro cutscene windows to exclude from smooth_walk_open ground truth
_SKIP_WALK_BEFORE_S: dict[str, float] = {
    "elwynn_forest_bili": 10.0,  # Intro camera flyover over Northshire Abbey walls/trees
}

# Known biome / client tags for clean reporting (auto-falls back to stem for new videos)
_VIDEO_META: dict[str, dict[str, str]] = {
    "mulgore_plains": {"biome": "mulgore_plains", "stage": "starter_plains", "batch": "batch1"},
    "dun_morogh_bili": {"biome": "dun_morogh_snow", "stage": "starter_snow", "batch": "batch1"},
    "elwynn_forest_bili": {"biome": "elwynn_forest", "stage": "starter_forest", "batch": "batch1"},
    "barrens_desert_bili": {"biome": "barrens_dusk_fog", "stage": "barrens_early", "batch": "batch1"},
    "crossroads_barrens_bili": {"biome": "crossroads_barrens", "stage": "leveling_12_20", "batch": "batch2"},
    "crossroads_questing_yt": {"biome": "crossroads_vanilla", "stage": "leveling_12_20", "batch": "batch2"},
    "loch_modan_bili": {"biome": "loch_modan_hills", "stage": "leveling_12_18", "batch": "batch2"},
    "silverpine_forest_bili": {"biome": "undercity_silverpine", "stage": "leveling_10_18", "batch": "batch2"},
    "westfall_leveling_bili": {"biome": "westfall_wheat", "stage": "leveling_14_19", "batch": "batch2"},
    "duskwood_night_bili": {"biome": "duskwood_night", "stage": "leveling_20_28", "batch": "batch3"},
    "dustwallow_marsh_bili": {"biome": "dustwallow_marsh", "stage": "leveling_35_42", "batch": "batch3"},
    "felwood_bili": {"biome": "felwood_mounted", "stage": "leveling_48_54", "batch": "batch3"},
    "thousand_needles_bili": {"biome": "shimmering_flats", "stage": "leveling_28_35", "batch": "batch3"},
    "ungoro_jungle_bili": {"biome": "ungoro_crystal_cave", "stage": "leveling_48_55", "batch": "batch3"},
}


def _ang_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return ((float(b) - float(a) + 180.0) % 360.0) - 180.0


def _minimap_scroll_px(prev_gray: np.ndarray | None, cur_gray: np.ndarray | None) -> tuple[float, float]:
    if prev_gray is None or cur_gray is None or prev_gray.shape != cur_gray.shape:
        return 0.0, 0.0
    h, _ = cur_gray.shape[:2]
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


def _rel_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _hard_neg_score(frame: np.ndarray) -> float:
    """Prioritize hard-negative gameplay scenes (parchment-like desert sand, 4:3 pillarboxes, dark fog)."""
    img = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    parch = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 29)
        & (hsv[:, :, 1] >= 46)
        & (hsv[:, :, 1] <= 195)
        & (hsv[:, :, 2] >= 95)
        & (hsv[:, :, 2] <= 240)
    )
    p_frac = float(parch.mean())
    l_blk = float((gray[:, :10] < 18).mean())
    r_blk = float((gray[:, -10:] < 18).mean())
    pbox_bonus = 0.6 if min(l_blk, r_blk) >= 0.70 else 0.0
    dark_bonus = 0.3 if float(gray.mean()) < 55.0 else 0.0
    return p_frac + pbox_bonus + dark_bonus


def extract_video_keyframes(
    video_path: Path,
    *,
    bench_dir: Path,
    hz: float = 3.0,
    max_seconds: float = 95.0,
    jpeg_quality: int = 96,
) -> list[dict[str, Any]]:
    """Extract diverse, self-supervised keyframes + companion flow frames from one video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps / max(0.5, hz))))
    max_f = int(round(min(total_frames, fps * max_seconds))) if max_seconds > 0 else total_frames
    stem = video_path.stem
    meta = _VIDEO_META.get(stem, {"biome": stem, "stage": "leveling_custom", "batch": "custom"})
    skip_walk_s = _SKIP_WALK_BEFORE_S.get(stem, 2.0)

    flow_eng = OpticalFlow3DEngine()
    prev_mm_gray: np.ndarray | None = None
    prev_hdg: float | None = None
    prev_frame: np.ndarray | None = None
    prev_t: float | None = None
    prev_modal: str = "none"

    # Collect lightweight frame records & keep candidate frames in memory (compact: only at 3Hz -> ~270 frames
    # would be ~700MB if all kept! Instead keep ONLY candidate frames per bucket on the fly!).
    bucket_limits: dict[str, tuple[int, float]] = {
        # bucket -> (max_count, min_spacing_s)
        "smooth_walk_open": (10, 2.6),
        "modal_world_map": (4, 2.5),
        "modal_quest_dialog": (4, 2.5),
        "modal_quest_log": (3, 2.5),
        "no_modal_hard_neg": (5, 4.5),
        "heading_stable": (7, 3.2),
        "combat_or_quest_cue": (4, 4.5),
    }
    bucket_times: dict[str, list[float]] = {k: [] for k in bucket_limits}
    # Selected keyframes keyed by timestamp bucket (merge buckets within 1.0s onto same frame!)
    selected: list[dict[str, Any]] = []

    def _can_add(bucket: str, t_s: float) -> bool:
        lim, min_gap = bucket_limits[bucket]
        ts = bucket_times[bucket]
        if len(ts) >= lim:
            return False
        return all(abs(t_s - x) >= min_gap for x in ts)

    def _register(
        t_s: float,
        frame_idx: int,
        frame: np.ndarray,
        p_frame: np.ndarray | None,
        p_t: float | None,
        bucket: str,
        info: dict[str, Any],
    ) -> None:
        bucket_times[bucket].append(t_s)
        # Merge buckets ONLY when they fire on the EXACT SAME video frame (`frame_idx`),
        # so every label (`expected_modal`, `ref_heading_deg`, `smooth_walk_open`) matches
        # the saved image pixels 100% with zero timestamp or turn-angle skew!
        for rec in selected:
            if rec["frame_idx"] == frame_idx:
                if bucket not in rec["categories"]:
                    rec["categories"].append(bucket)
                if rec["_prev"] is None and p_frame is not None:
                    rec["_prev"] = p_frame.copy()
                    rec["prev_t_s"] = round(float(p_t), 3) if p_t is not None else None
                for k, v in info.items():
                    if v is not None and rec.get(k) is None:
                        rec[k] = v
                return
        selected.append(
            {
                "t_s": round(t_s, 3),
                "frame_idx": int(frame_idx),
                "prev_t_s": round(float(p_t), 3) if p_t is not None else None,
                "categories": [bucket],
                "_frame": frame.copy(),
                "_prev": p_frame.copy() if p_frame is not None else None,
                **info,
            }
        )

    f_idx = 0
    while f_idx < max_f:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if f_idx % step != 0:
            f_idx += 1
            continue

        t_s = f_idx / fps
        ctx = detect_screen_context(frame)
        hdg = read_minimap_facing(frame)
        dhdg = _ang_diff(prev_hdg, hdg)
        mm_patch, mm_out, _ = _extract_outdoor_patch(frame)
        mm_gray = cv2.cvtColor(mm_patch, cv2.COLOR_BGR2GRAY) if (mm_out and mm_patch is not None) else None
        mm_shift, mm_resp = _minimap_scroll_px(prev_mm_gray, mm_gray)

        # Track optical flow with continuous feed
        fl = flow_eng.update(
            frame,
            now=t_s,
            w_held=(ctx.ui_modal == "none"),
            turning=bool(dhdg is not None and abs(dhdg) > 7.5),
            cur_heading_deg=hdg,
        )

        # 1) Modal buckets (require 2 consecutive matching ticks to avoid single-frame transition blur!)
        if ctx.ui_modal in ("world_map", "quest_dialog", "quest_log") and ctx.ui_modal == prev_modal:
            mb = f"modal_{ctx.ui_modal}"
            if _can_add(mb, t_s):
                _register(
                    t_s,
                    f_idx,
                    frame,
                    prev_frame,
                    prev_t,
                    mb,
                    {
                        "expected_modal": ctx.ui_modal,
                        "ref_heading_deg": round(float(hdg), 1) if hdg is not None else None,
                    },
                )

        # 2) Verified human smooth forward walk (pure-video ground truth)
        is_turning = bool(
            (dhdg is not None and abs(dhdg) > 8.0)
            or (fl.valid and fl.motion_kind == "turning")
        )
        human_walking_smooth = bool(
            t_s >= skip_walk_s
            and ctx.ui_modal == "none"
            and prev_modal == "none"
            and prev_frame is not None
            and not is_turning
            and (
                (mm_out and mm_shift >= 0.55 and mm_resp >= 0.14)
                or (fl.valid and fl.motion_kind == "walking" and fl.ground_flow_v >= 0.65 and fl.global_flow_mag >= 1.1)
            )
        )
        if human_walking_smooth and _can_add("smooth_walk_open", t_s):
            _register(
                t_s,
                f_idx,
                frame,
                prev_frame,
                prev_t,
                "smooth_walk_open",
                {
                    "expected_modal": "none",
                    "mm_scroll_px": round(mm_shift, 2),
                    "ref_heading_deg": round(float(hdg), 1) if hdg is not None else None,
                },
            )

        # 3) Stable minimap heading ground truth (consecutive ticks agree within 12 deg -> real arrow!)
        if (
            ctx.ui_modal == "none"
            and hdg is not None
            and prev_hdg is not None
            and dhdg is not None
            and abs(dhdg) <= 12.0
            and _can_add("heading_stable", t_s)
        ):
            _register(
                t_s,
                f_idx,
                frame,
                prev_frame,
                prev_t,
                "heading_stable",
                {
                    "expected_modal": "none",
                    "ref_heading_deg": round(float(hdg), 1),
                    "mm_is_outdoor": bool(mm_out),
                },
            )

        # 4) Hard-negative non-modal gameplay frames (desert sand, 4:3 pillarboxes, dark fog)
        if ctx.ui_modal == "none" and prev_modal == "none" and t_s >= 3.0:
            hn_score = _hard_neg_score(frame)
            if hn_score >= 0.25 and _can_add("no_modal_hard_neg", t_s):
                _register(
                    t_s,
                    f_idx,
                    frame,
                    prev_frame,
                    prev_t,
                    "no_modal_hard_neg",
                    {
                        "expected_modal": "none",
                        "hard_neg_score": round(hn_score, 3),
                        "ref_heading_deg": round(float(hdg), 1) if hdg is not None else None,
                    },
                )

        # 5) Combat nameplates or actionable quest markers in active gameplay
        if ctx.ui_modal == "none" and t_s >= 3.0 and _can_add("combat_or_quest_cue", t_s):
            plates = detect_enemy_nameplates(frame)
            qms = [m for m in detect_quest_markers(frame) if m.actionable]
            if plates or qms:
                _register(
                    t_s,
                    f_idx,
                    frame,
                    prev_frame,
                    prev_t,
                    "combat_or_quest_cue",
                    {
                        "expected_modal": "none",
                        "ref_plates": len(plates),
                        "ref_qmarkers": len(qms),
                        "ref_heading_deg": round(float(hdg), 1) if hdg is not None else None,
                    },
                )

        prev_mm_gray = mm_gray
        prev_hdg = hdg
        prev_frame = frame
        prev_t = t_s
        prev_modal = ctx.ui_modal
        f_idx += 1

    cap.release()

    # Persist selected keyframes + companion prev frames to disk
    frames_dir = bench_dir / "frames" / stem
    prev_dir = bench_dir / "prev_frames" / stem
    frames_dir.mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)

    selected.sort(key=lambda r: r["t_s"])
    records: list[dict[str, Any]] = []
    for rec in selected:
        t_ms = int(round(rec["t_s"] * 1000))
        # Save main benchmark frames as LOSSLESS PNG so tiny 720p minimap arrows & thin UI strokes
        # suffer ZERO double-compression chroma loss and match live MSS screen capture bit-for-bit!
        img_name = f"{stem}_t{t_ms:06d}.png"
        img_path = frames_dir / img_name
        cv2.imwrite(str(img_path), rec["_frame"], [cv2.IMWRITE_PNG_COMPRESSION, 3])

        prev_rel: str | None = None
        if rec["_prev"] is not None:
            # Companion prev frame is only used by 160x90 grayscale OpticalFlow3DEngine -> compact JPG
            p_path = prev_dir / f"{stem}_t{t_ms:06d}_prev.jpg"
            cv2.imwrite(str(p_path), rec["_prev"], [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
            prev_rel = _rel_posix(p_path)

        item_id = f"{stem}:{t_ms:06d}"
        out_rec: dict[str, Any] = {
            "id": item_id,
            "video": stem,
            "video_rel": _rel_posix(video_path),
            "biome": meta["biome"],
            "stage": meta["stage"],
            "batch": meta["batch"],
            "t_s": rec["t_s"],
            "prev_t_s": rec.get("prev_t_s"),
            "frame_idx": rec["frame_idx"],
            "image_rel": _rel_posix(img_path),
            "prev_image_rel": prev_rel,
            "categories": sorted(rec["categories"]),
            "expected_modal": rec.get("expected_modal", "none"),
            "ref_heading_deg": rec.get("ref_heading_deg"),
            "mm_scroll_px": rec.get("mm_scroll_px"),
            "mm_is_outdoor": rec.get("mm_is_outdoor"),
            "ref_plates": rec.get("ref_plates"),
            "ref_qmarkers": rec.get("ref_qmarkers"),
            "human_verified": False,
        }
        records.append(out_rec)
    return records


def build_audit_contact_sheet(items: list[dict[str, Any]], out_path: Path, *, max_tiles: int = 24) -> Path | None:
    """Create a visual verification grid sampling diverse videos & categories."""
    if not items:
        return None
    # Pick 1-2 representative frames per video covering modals + smooth_walk_open
    by_vid: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_vid.setdefault(it["video"], []).append(it)
    picks: list[dict[str, Any]] = []
    # First pass: grab one modal or smooth_walk_open per video
    for v in sorted(by_vid):
        cand = [x for x in by_vid[v] if any(c.startswith("modal_") for c in x["categories"])]
        if cand:
            picks.append(cand[0])
        walk = [x for x in by_vid[v] if "smooth_walk_open" in x["categories"]]
        if walk:
            picks.append(walk[len(walk) // 2])
    picks = picks[:max_tiles]
    if not picks:
        return None
    cols = 4
    rows_n = (len(picks) + cols - 1) // cols
    tw, th = 320, 180
    grid = np.zeros((rows_n * th, cols * tw, 3), dtype=np.uint8)
    for idx, it in enumerate(picks):
        r, c = divmod(idx, cols)
        img = cv2.imread(it["image_rel"])
        if img is None:
            continue
        tile = cv2.resize(img, (tw, th))
        cv2.rectangle(tile, (0, 0), (tw, 22), (0, 0, 0), -1)
        cats = ",".join(x.replace("smooth_walk_open", "walk").replace("modal_", "M:").replace("heading_stable", "hdg").replace("no_modal_hard_neg", "neg").replace("combat_or_quest_cue", "cue") for x in it["categories"])
        lbl = f"{it['video'][:14]} {it['t_s']:.0f}s [{cats[:24]}]"
        cv2.putText(tile, lbl, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
        grid[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    return out_path


def build_video_benchmark(
    video_roots: list[Path],
    *,
    bench_dir: Path = DEFAULT_BENCH_DIR,
    hz: float = 3.0,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Incrementally scan all videos and update `bench_dir/manifest.json`."""
    bench_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bench_dir / "manifest.json"

    existing_items: dict[str, dict[str, Any]] = {}
    indexed_videos: set[str] = set()
    if manifest_path.is_file() and not rebuild:
        prev_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for it in prev_data.get("items") or []:
            if isinstance(it, dict) and it.get("id"):
                existing_items[it["id"]] = it
                indexed_videos.add(str(it.get("video", "")))
    elif manifest_path.is_file() and rebuild:
        # Even on --rebuild, preserve human_verified overrides!
        prev_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for it in prev_data.get("items") or []:
            if isinstance(it, dict) and it.get("human_verified") and it.get("id"):
                existing_items[it["id"]] = it

    videos: list[Path] = []
    for root in video_roots:
        if root.is_file() and root.suffix.lower() in (".mp4", ".mkv", ".avi", ".mov"):
            videos.append(root)
        elif root.is_dir():
            for vp in sorted(root.rglob("*.mp4")):
                if any(part.startswith(("_", ".")) for part in vp.relative_to(root).parts[:-1]):
                    continue
                if vp.stat().st_size >= 500_000:
                    videos.append(vp)

    added_videos = 0
    added_items = 0
    for vp in videos:
        stem = vp.stem
        if (not rebuild) and stem in indexed_videos:
            continue
        print(f">>> Extracting keyframes from {vp} ...", flush=True)
        recs = extract_video_keyframes(vp, bench_dir=bench_dir, hz=hz)
        added_videos += 1
        for rec in recs:
            iid = rec["id"]
            if iid in existing_items and existing_items[iid].get("human_verified"):
                continue
            existing_items[iid] = rec
            added_items += 1
        print(f"    +{len(recs)} images ({Counter(c for r in recs for c in r['categories'])})", flush=True)

    all_items = sorted(existing_items.values(), key=lambda r: (r.get("batch", ""), r.get("video", ""), r.get("t_s", 0.0)))
    cat_counts = Counter(c for it in all_items for c in (it.get("categories") or []))
    vid_counts = Counter(it.get("video", "") for it in all_items)

    manifest = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_videos": len(vid_counts),
        "total_images": len(all_items),
        "category_counts": dict(sorted(cat_counts.items())),
        "video_counts": dict(sorted(vid_counts.items())),
        "items": all_items,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    audit_path = build_audit_contact_sheet(all_items, bench_dir / "audit_sample.png")
    print(
        f"\n[OK] Video benchmark manifest updated -> {manifest_path}\n"
        f"     Videos: {len(vid_counts)} (+{added_videos} new) | Images: {len(all_items)} (+{added_items} new)\n"
        f"     Categories: {dict(sorted(cat_counts.items()))}\n"
        f"     Audit sheet: {audit_path}"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build/grow multi-biome image benchmark from gameplay videos.")
    ap.add_argument(
        "video_roots",
        nargs="*",
        default=[str(DEFAULT_VIDEO_ROOT)],
        help="One or more video files or directories to scan recursively (default: logs/online_videos).",
    )
    ap.add_argument("--bench-dir", default=str(DEFAULT_BENCH_DIR))
    ap.add_argument("--hz", type=float, default=3.0)
    ap.add_argument("--rebuild", action="store_true", help="Re-extract all videos (preserving human_verified items).")
    args = ap.parse_args()

    build_video_benchmark(
        [Path(p) for p in args.video_roots],
        bench_dir=Path(args.bench_dir),
        hz=args.hz,
        rebuild=args.rebuild,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
