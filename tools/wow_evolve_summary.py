"""CLI for WoW Classic Offline Experience Summarizer & Distiller.

Usage:
    .venv\\Scripts\\python tools\\wow_evolve_summary.py
    .venv\\Scripts\\python tools\\wow_evolve_summary.py --out logs/wow-session-summary.md
    .venv\\Scripts\\python tools\\wow_evolve_summary.py --apply
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visor.games.wow_classic.experience_distiller import generate_session_summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="WoW 1.12 离线自学习经验总结与蒸馏工具")
    p.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录")
    p.add_argument("--out", default="", help="输出 Markdown 摘要文件路径")
    p.add_argument("--json", action="store_true", help="输出原始 JSON 结构而非 Markdown")
    p.add_argument(
        "--apply",
        action="store_true",
        help="将蒸馏结果安全写回 profiles/wow-map/experiences.json（自动先创建 .bak 备份）",
    )
    args = p.parse_args(argv)

    out_path = Path(args.out) if args.out else None
    report, md = generate_session_summary(args.root, out_path=out_path, apply_distill=bool(args.apply))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(md)
    if out_path is not None:
        print(f"\n[已写入] {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
