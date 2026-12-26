"""Extract 2 Hz frame corpora for every valid video in the verification registry.

Shards the valid video list across CPU workers; each shard writes to
`logs/video_verify/corpus/shard_<k>/{manifest.jsonl,frames/,summary.json}`.
Incremental: videos already present in any shard manifest are skipped.

Usage:
    .venv/Scripts/python.exe -X utf8 tools/wow_verify_build.py [--workers 6] [--fps 2.0] [--max-seconds 100]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

VERIFY_DIR = REPO_ROOT / "logs" / "video_verify"
CORPUS_ROOT = VERIFY_DIR / "corpus"


def _existing_videos() -> set[str]:
    seen: set[str] = set()
    for man in CORPUS_ROOT.glob("shard_*/manifest.jsonl"):
        try:
            for line in man.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen.add(str(json.loads(line).get("video", "")))
        except Exception:
            continue
    return seen


def _run_shard(shard_idx: int, shard_files: list[str], fps: float, max_seconds: float) -> tuple[int, int, float]:
    from wow_build_frame_corpus import build_frame_corpus

    t0 = time.perf_counter()
    out_dir = CORPUS_ROOT / f"shard_{shard_idx}"
    build_frame_corpus(
        [Path(p) for p in shard_files],
        corpus_dir=out_dir,
        fps=fps,
        max_seconds=max_seconds,
        jpeg_quality=92,
        rebuild=False,
    )
    return shard_idx, len(shard_files), time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build frame corpora for valid verification videos.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-seconds", type=float, default=100.0)
    args = ap.parse_args()

    reg_path = VERIFY_DIR / "registry.json"
    if not reg_path.is_file():
        from wow_video_registry import build_registry

        build_registry()
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    valid = [v for v in reg["videos"] if v.get("valid")]
    existing = _existing_videos()
    todo = [v for v in valid if v["slug"] not in existing]
    print(f"[build] valid={len(valid)} existing={len(valid)-len(todo)} todo={len(todo)}", flush=True)

    # find first free shard index
    start_shard = 0
    while (CORPUS_ROOT / f"shard_{start_shard}").exists():
        start_shard += 1

    n = max(1, min(args.workers, len(todo)))
    shards: list[list[str]] = [[] for _ in range(n)]
    for i, v in enumerate(todo):
        shards[i % n].append(v["video_abs"])

    CORPUS_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n) as ex:
        futs = [
            ex.submit(_run_shard, start_shard + k, files, args.fps, args.max_seconds)
            for k, files in enumerate(shards)
            if files
        ]
        for fut in as_completed(futs):
            k, cnt, el = fut.result()
            print(f"[build] shard_{k} done: {cnt} videos in {el:.1f}s", flush=True)
    print(f"[build] ALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
