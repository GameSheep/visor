"""Extend the verification corpus for weak-evidence videos: sample frames in [start_s, end_s].

Reads `logs/video_verify/registry.json` + existing eval summaries, selects valid videos whose
`smooth_walk_frames` is below `--min-walk`, and extracts 2 Hz JPEG frames (same manifest schema
as `wow_build_frame_corpus.py`) into `logs/video_verify/ext/shard_<k>/`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import glob
import json
from pathlib import Path
import sys
import time

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ROOT = REPO_ROOT / "logs" / "video_verify"


def _write_jpeg(path: Path, frame, quality: int) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]))
    except cv2.error:
        return False


def _process(args):
    v, out_dir_str, start_s, end_s, fps, quality = args
    slug = v["slug"]
    src = Path(v["video_abs"])
    out_dir = Path(out_dir_str)
    frames_dir = out_dir / "frames" / slug
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return {"slug": slug, "frames": 0, "error": "open_failed"}
    vfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(vfps / max(0.5, fps))))
    start_f = int(round(vfps * start_s))
    max_f = int(round(vfps * end_s))
    if total_frames > 0:
        max_f = min(max_f, total_frames)
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        f_idx = start_f
    else:
        f_idx = 0
    items = []
    prev_item = None
    selected = 0
    t0 = time.perf_counter()
    while f_idx < max_f:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if (f_idx - start_f) % step != 0:
            f_idx += 1
            continue
        t_s = round(f_idx / vfps, 3)
        t_ms = int(round(t_s * 1000))
        img_name = f"{slug}_t{t_ms:06d}.jpg"
        img_path = frames_dir / img_name
        if not _write_jpeg(img_path, frame, quality):
            f_idx += 1
            continue
        rel_img = img_path.relative_to(REPO_ROOT).as_posix()
        h, w = frame.shape[:2]
        item = {
            "id": f"{slug}:{t_ms:06d}",
            "video": slug,
            "video_rel": v["video_rel"],
            "biome": v.get("title", "")[:60] or slug,
            "stage": "verify_ext",
            "batch": "ext",
            "bvid": v.get("bvid", ""),
            "title": (v.get("title") or "")[:80],
            "keyword": v.get("keyword", ""),
            "source_url": "",
            "t_s": t_s,
            "frame_idx": int(f_idx),
            "image_rel": rel_img,
            "prev_image_rel": prev_item["image_rel"] if prev_item else None,
            "prev_frame_idx": prev_item["frame_idx"] if prev_item else None,
            "prev_t_s": prev_item["t_s"] if prev_item else None,
            "width": w,
            "height": h,
        }
        items.append(item)
        prev_item = item
        selected += 1
        f_idx += 1
    cap.release()
    return {"slug": slug, "frames": selected, "elapsed_s": round(time.perf_counter() - t0, 1), "items": items}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-walk", type=int, default=6)
    ap.add_argument("--start-seconds", type=float, default=100.0)
    ap.add_argument("--end-seconds", type=float, default=360.0)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--quality", type=int, default=88)
    args = ap.parse_args()

    registry = json.loads((ROOT / "registry.json").read_text(encoding="utf-8"))
    valid = [v for v in registry["videos"] if v.get("valid")]
    pv: dict[str, dict] = {}
    for pat in ("eval_v3/shard_*/summary.json", "eval/shard_*/summary.json"):
        for f in sorted(glob.glob(str(ROOT / pat))):
            try:
                pv.update(json.loads(Path(f).read_text(encoding="utf-8")).get("per_video", {}))
            except Exception:
                pass
    weak = []
    for v in valid:
        st = pv.get(v["slug"])
        wf = int(st.get("smooth_walk_frames", 0)) if st else 0
        if wf < args.min_walk:
            weak.append(v)
    print(f"[extend] valid={len(valid)} weak(<{args.min_walk} walk frames)={len(weak)}", flush=True)
    if not weak:
        return
    shards = max(1, args.shards)
    groups = [weak[i::shards] for i in range(shards)]
    # round-robin is fine; keep contiguous for locality
    groups = [weak[i * len(weak) // shards : (i + 1) * len(weak) // shards] for i in range(shards)]

    for gi, group in enumerate(groups):
        out_dir = ROOT / "ext" / f"shard_{gi}"
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest.jsonl"
        existing = []
        done = set()
        if manifest_path.is_file():
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    it = json.loads(line)
                    existing.append(it)
                    done.add(it["video"])
        todo = [v for v in group if v["slug"] not in done]
        if not todo:
            continue
        tasks = [(v, str(out_dir), args.start_seconds, args.end_seconds, args.fps, args.quality) for v in todo]
        t0 = time.perf_counter()
        new_items = []
        with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(tasks)))) as ex:
            for res in ex.map(_process, tasks):
                if res.get("error"):
                    print(f"[extend] {res['slug']}: {res['error']}", flush=True)
                    continue
                new_items.extend(res["items"])
                print(f"[extend] {res['slug']}: {res['frames']} frames in {res['elapsed_s']}s", flush=True)
        all_items = existing + new_items
        all_items.sort(key=lambda r: (str(r.get("video", "")), float(r.get("t_s") or 0.0)))
        with manifest_path.open("w", encoding="utf-8") as fh:
            for it in all_items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
        summary = {
            "schema_version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "fps": args.fps,
            "start_seconds": args.start_seconds,
            "end_seconds": args.end_seconds,
            "videos": len(set(it["video"] for it in all_items)),
            "images": len(all_items),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[extend] shard_{gi} done: {summary['videos']} videos / {summary['images']} frames in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
