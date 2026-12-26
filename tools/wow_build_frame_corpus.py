"""Dense frame corpus extractor for video-vs-program comparison tests.

Extracts uniform frames (default 2 Hz for up to 70s per video -> ~140 images/video)
from every gameplay video under `logs/online_videos/` into `logs/video_frames_corpus/`,
storing compact JPEG (4:4:4 chroma to preserve tiny minimap arrows) plus a JSONL manifest
with frame timing and predecessor links for optical-flow / minimap-scroll ground truth.

Append-only: already indexed videos are skipped; existing frames/manifest are preserved.

Usage:
    .venv\\Scripts\\python -X utf8 tools\\wow_build_frame_corpus.py
    .venv\\Scripts\\python -X utf8 tools\\wow_build_frame_corpus.py --fps 2.0 --max-seconds 70
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_VIDEO_ROOT = Path("logs/online_videos")
DEFAULT_CORPUS_DIR = Path("logs/video_frames_corpus")
SKIP_DIR_PREFIXES = ("_", ".")


def _rel_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_catalog(video_roots: list[Path]) -> dict[str, dict[str, Any]]:
    """Map video stem -> catalog metadata if available (title/bvid/keyword)."""
    meta: dict[str, dict[str, Any]] = {}
    candidates = [
        Path("logs/online_videos/leveling_batch4_catalog.json"),
        Path("logs/online_videos/catalog_candidates.json"),
    ]
    for cp in candidates:
        if not cp.is_file():
            continue
        try:
            d = json.loads(cp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k, v in (d.get("done") or {}).items():
            if isinstance(v, dict):
                slug = v.get("slug") or ""
                if slug:
                    meta.setdefault(slug, {
                        "bvid": v.get("bvid") or k,
                        "title": v.get("title", ""),
                        "author": v.get("author", ""),
                        "keyword": v.get("keyword", ""),
                        "source_url": v.get("url", ""),
                    })
        for it in d.get("items") or []:
            if isinstance(it, dict) and it.get("bvid"):
                slug = f"lv_{it['bvid']}"
                meta.setdefault(slug, {
                    "bvid": it["bvid"],
                    "title": it.get("title", ""),
                    "author": it.get("author", ""),
                    "keyword": it.get("keyword", ""),
                    "source_url": it.get("url", ""),
                })
    return meta


def _video_meta(stem: str, catalog: dict[str, dict[str, Any]]) -> dict[str, Any]:
    c = catalog.get(stem)
    if c:
        return {
            "bvid": c.get("bvid", ""),
            "title": c.get("title", ""),
            "author": c.get("author", ""),
            "keyword": c.get("keyword", ""),
            "source_url": c.get("source_url", ""),
            "batch": "batch4",
            "biome": stem,
            "stage": "leveling_online",
        }
    batch = "batch1"
    if "batch2" in str(c) or stem in {
        "crossroads_barrens_bili", "crossroads_questing_yt", "loch_modan_bili",
        "silverpine_forest_bili", "westfall_leveling_bili",
    }:
        batch = "batch2"
    elif stem in {
        "duskwood_night_bili", "dustwallow_marsh_bili", "felwood_bili",
        "thousand_needles_bili", "ungoro_jungle_bili",
    }:
        batch = "batch3"
    return {
        "bvid": "",
        "title": "",
        "author": "",
        "keyword": "",
        "source_url": "",
        "batch": batch,
        "biome": stem,
        "stage": "leveling_online",
    }


def _write_jpeg(path: Path, img: Any, quality: int = 92) -> bool:
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    # 4:4:4 chroma subsampling preserves tiny minimap arrow chroma; fallback silently if unsupported
    try:
        if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR") and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444"):
            params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
        return bool(cv2.imwrite(str(path), img, params))
    except Exception:
        return bool(cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]))


def build_frame_corpus(
    video_roots: list[Path],
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    fps: float = 2.0,
    max_seconds: float = 70.0,
    jpeg_quality: int = 92,
    rebuild: bool = False,
) -> dict[str, Any]:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = corpus_dir / "manifest.jsonl"
    frames_root = corpus_dir / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    existing_items: list[dict[str, Any]] = []
    indexed_videos: set[str] = set()
    if manifest_path.is_file() and not rebuild:
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                it = json.loads(line)
            except Exception:
                continue
            existing_items.append(it)
            indexed_videos.add(str(it.get("video", "")))

    videos: list[Path] = []
    seen_stems: set[str] = set()
    for root in video_roots:
        if root.is_file() and root.suffix.lower() == ".mp4":
            cands = [root]
        elif root.is_dir():
            cands = []
            for vp in sorted(root.rglob("*.mp4")):
                if any(part.startswith(SKIP_DIR_PREFIXES) for part in vp.relative_to(root).parts[:-1]):
                    continue
                if vp.stat().st_size >= 400_000:
                    cands.append(vp)
        else:
            cands = []
        for vp in cands:
            stem = vp.stem
            if stem in seen_stems:
                continue
            seen_stems.add(stem)
            videos.append(vp)

    catalog = _load_catalog(video_roots)
    new_items: list[dict[str, Any]] = []
    added_videos = 0
    t_all = time.perf_counter()
    for vi, vp in enumerate(videos, 1):
        stem = vp.stem
        if (not rebuild) and stem in indexed_videos:
            continue
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            print(f"[{vi}/{len(videos)}] OPEN FAILED: {vp}", flush=True)
            continue
        vfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(vfps / max(0.5, fps))))
        max_f = int(round(min(total_frames if total_frames > 0 else 10**9, vfps * max_seconds)))
        out_dir = frames_root / stem
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = _video_meta(stem, catalog)
        video_rel = _rel_posix(vp)

        # todo: skip every frame until sampling points? cv2 sequential read required up to max_f
        f_idx = 0
        selected = 0
        prev_item: dict[str, Any] | None = None
        t0 = time.perf_counter()
        while f_idx < max_f:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if f_idx % step != 0:
                f_idx += 1
                continue
            t_s = round(f_idx / vfps, 3)
            t_ms = int(round(t_s * 1000))
            h, w = frame.shape[:2]
            img_name = f"{stem}_t{t_ms:06d}.jpg"
            img_path = out_dir / img_name
            if not _write_jpeg(img_path, frame, jpeg_quality):
                f_idx += 1
                continue
            item = {
                "id": f"{stem}:{t_ms:06d}",
                "video": stem,
                "video_rel": video_rel,
                "biome": meta["biome"],
                "stage": meta["stage"],
                "batch": meta["batch"],
                "bvid": meta["bvid"],
                "title": meta["title"],
                "keyword": meta["keyword"],
                "source_url": meta["source_url"],
                "t_s": t_s,
                "frame_idx": int(f_idx),
                "image_rel": _rel_posix(img_path),
                "prev_image_rel": prev_item["image_rel"] if prev_item else None,
                "prev_frame_idx": prev_item["frame_idx"] if prev_item else None,
                "prev_t_s": prev_item["t_s"] if prev_item else None,
                "width": w,
                "height": h,
            }
            new_items.append(item)
            prev_item = item
            selected += 1
            f_idx += 1
        cap.release()
        added_videos += 1
        print(
            f"[{vi}/{len(videos)}] {stem}: {selected} frames @ {fps}Hz in {time.perf_counter()-t0:.1f}s "
            f"({w if 'w' in dir() else '?'}x{h if 'h' in dir() else '?'})",
            flush=True,
        )

    all_items = existing_items + new_items
    all_items.sort(key=lambda r: (str(r.get("video", "")), float(r.get("t_s") or 0.0)))
    if new_items or not manifest_path.is_file():
        with manifest_path.open("w", encoding="utf-8") as fh:
            for it in all_items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    vid_counts = Counter(it.get("video", "") for it in all_items)
    summary = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "fps": fps,
        "max_seconds": max_seconds,
        "total_videos": len(vid_counts),
        "total_images": len(all_items),
        "added_videos": added_videos,
        "added_images": len(new_items),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "video_counts": dict(sorted(vid_counts.items())),
    }
    (corpus_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n[OK] Frame corpus: {summary['total_images']} images / {summary['total_videos']} videos "
        f"(+{summary['added_images']} images / +{summary['added_videos']} videos in {summary['elapsed_s']}s)",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract dense uniform frame corpus from gameplay videos.")
    ap.add_argument("video_roots", nargs="*", default=[str(DEFAULT_VIDEO_ROOT)])
    ap.add_argument("--corpus-dir", default=str(DEFAULT_CORPUS_DIR))
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-seconds", type=float, default=70.0)
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    build_frame_corpus(
        [Path(p) for p in args.video_roots],
        corpus_dir=Path(args.corpus_dir),
        fps=args.fps,
        max_seconds=args.max_seconds,
        jpeg_quality=args.jpeg_quality,
        rebuild=args.rebuild,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
