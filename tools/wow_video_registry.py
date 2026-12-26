"""Unified registry of local WoW classic-era gameplay videos for walk verification.

Scans every locally available `lv_<BV>.mp4` clip (from the 10-agent web corpus and the
earlier online_videos batches), de-duplicates by BV id, attaches catalog metadata, and
classifies each clip as *valid* (1.12 / 经典旧世 / 乌龟服 / 硬核服 leveling / questing /
grinding real-gameplay footage) or excluded (other expansions, retail, cinematics, talking
guides, other games, UI showcases...).

Output: logs/video_verify/registry.json
    {
      "generated_at": ...,
      "source_files": N,
      "videos": [
        {"slug","bvid","title","author","keyword","video_rel","video_abs","duration_s",
         "size_mb","valid": bool, "exclude_reason": str, "corpus_dir": str|null}
      ]
    }

Usage:
    .venv/Scripts/python.exe -X utf8 tools/wow_video_registry.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "logs" / "video_verify" / "registry.json"

# Non-1.12 eras / other clients / retail systems
_EXP_BAD = re.compile(
    r"70-80|80级|70级|1-80|1-110|110级|1-70级|时光服|巫妖王|WLK|TBC|燃烧的远征|远征|"
    r"熊猫人|MOP|德拉诺|军团|争霸|暗影国度|巨龙时代|地心|正式服|赛季服|探索赛季|1-70|"
    r"1\.18|1\.17|逍遥魔兽",
    re.I,
)
# Not live gameplay footage (talking guides / cinematic edits / non-game showcases)
_NON_GAMEPLAY = re.compile(
    r"电影演绎|单机版|攻略|教学|指南|指引|配装|天赋|职业介绍|职业排行|职业.*推荐|"
    r"新手引[导]?|讲解|详解|解说|盘点|排行|速看|资讯|版本更新|更新后|原声|音乐|回忆|"
    r"纪念|CG|动画|片头|开场|壁纸|直播回放|录播|合集|低配置|爬山|场景，没有之一|套装|"
    r"好还是|哪个|装备选择|装备整理|各职业练级状况|手把手|教你",
    re.I,
)
_OTHER_GAME = re.compile(r"冒险岛|炉石|暗黑|星际|DOTA|英雄联盟|原神|我的世界", re.I)


def classify(title: str) -> tuple[bool, str]:
    t = title or ""
    if _OTHER_GAME.search(t):
        return False, "other_game"
    if _EXP_BAD.search(t):
        return False, "other_expansion_or_client"
    if _NON_GAMEPLAY.search(t):
        return False, "non_gameplay_or_guide"
    return True, ""


def _load_metadata() -> dict[str, dict]:
    meta: dict[str, dict] = {}
    base = REPO_ROOT / "logs"
    # 10-agent catalog states (highest priority: curated titles)
    for i in range(1, 11):
        p = base / "agents" / f"agent_{i:02d}" / "catalog_state.json"
        if p.is_file():
            try:
                st = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            for bvid, info in (st.get("done") or {}).items():
                if isinstance(info, dict):
                    meta.setdefault(bvid, dict(info, _source=f"agent_{i:02d}"))
    # Older online batches
    for fn in (
        "leveling_batch4_catalog.json",
        "catalog_curated.json",
        "catalog_candidates.json",
        "catalog_snapshot1.json",
        "catalog_probe.json",
    ):
        p = base / "online_videos" / fn
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for bvid, info in (d.get("done") or {}).items():
            if isinstance(info, dict):
                meta.setdefault(bvid, dict(info, _source=fn))
        for it in d.get("items") or []:
            if isinstance(it, dict) and it.get("bvid"):
                meta.setdefault(it["bvid"], dict(it, _source=fn))
    return meta


def _scan_videos() -> dict[str, str]:
    """bvid -> preferred abs path (agent copies first, then online_videos)."""
    found: dict[str, str] = {}
    patterns = [
        "logs/agents/agent_*/videos/lv_BV*.mp4",
        "logs/online_videos/leveling_batch*/lv_BV*.mp4",
        "logs/online_videos/**/lv_BV*.mp4",
    ]
    for pat in patterns:
        for p in sorted(glob.glob(str(REPO_ROOT / pat), recursive=True)):
            m = re.match(r"lv_(BV[0-9A-Za-z]+)\.mp4$", os.path.basename(p))
            if not m:
                continue
            bvid = m.group(1)
            if bvid in found:
                continue
            if os.path.getsize(p) < 400_000:
                continue
            found[bvid] = os.path.abspath(p)
    return found


def build_registry() -> dict:
    meta = _load_metadata()
    files = _scan_videos()
    rows = []
    for bvid, path in sorted(files.items()):
        m = meta.get(bvid, {})
        title = (m.get("title") or "").strip()
        valid, reason = classify(title)
        if not title:
            valid, reason = False, "missing_title"
        rows.append(
            {
                "slug": f"lv_{bvid}",
                "bvid": bvid,
                "title": title,
                "author": m.get("author", ""),
                "keyword": m.get("keyword", ""),
                "video_rel": Path(path).relative_to(REPO_ROOT).as_posix(),
                "video_abs": path,
                "duration_s": m.get("source_duration_s") or m.get("duration_s") or 0,
                "size_mb": round(os.path.getsize(path) / 1e6, 2),
                "valid": bool(valid),
                "exclude_reason": reason,
            }
        )
    reg = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_files": len(files),
        "valid_count": sum(1 for r in rows if r["valid"]),
        "excluded_count": sum(1 for r in rows if not r["valid"]),
        "videos": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    return reg


def load_registry(path: Path | None = None) -> dict:
    p = path or OUT_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Build unified WoW classic video verification registry.")
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()
    reg = build_registry()
    print(f"[OK] registry -> {args.out}")
    print(f"    source files={reg['source_files']} valid={reg['valid_count']} excluded={reg['excluded_count']}")
    for r in reg["videos"]:
        if not r["valid"]:
            print(f"    [EXCLUDED {r['exclude_reason']}] {r['bvid']} {r['title'][:56]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
