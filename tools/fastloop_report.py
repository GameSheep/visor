#!/usr/bin/env python3
"""fastloop_report.py —— 把快环逐拍日志整理成"给在线模型看"的分析包。

它不调用模型，只做三件事：
  1. 统计命令率、平均按压时长、盲区/出界片段；
  2. 按时间窗口从录像里截关键帧；
  3. 生成 report.json + prompt.md，连同截图一起发给你选的在线模型。

用法：
    python tools/fastloop_report.py --log logs/fastloop.jsonl --out reports/lap1
    python tools/fastloop_report.py --log logs/fastloop.jsonl --video lap.mp4 \
        --out reports/lap1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _runs(rows: list[dict], predicate, *, min_len: int = 1) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = None
    for i, row in enumerate(rows):
        if predicate(row):
            if start is None:
                start = i
        elif start is not None:
            if i - start >= min_len:
                out.append((start, i - 1))
            start = None
    if start is not None and len(rows) - start >= min_len:
        out.append((start, len(rows) - 1))
    return out


def _summarize(rows: list[dict]) -> dict:
    commands = [r["cmd"] for r in rows if r.get("cmd")]
    holds = [c.get("hold_ms", 0) for c in commands]
    return {
        "ticks": len(rows),
        "commands": len(commands),
        "command_rate": round(len(commands) / max(1, len(rows)), 3),
        "left": sum(1 for c in commands if c.get("key") == "left"),
        "right": sum(1 for c in commands if c.get("key") == "right"),
        "avg_hold_ms": round(sum(holds) / len(holds), 1) if holds else 0.0,
        "max_hold_ms": max(holds) if holds else 0,
        "blind_ticks": sum(1 for r in rows if r.get("obs") is None),
        "offroad_ticks": sum(1 for r in rows if (r.get("obs") or {}).get("offroad")),
    }


def _events(rows: list[dict], fps: float) -> list[dict]:
    events: list[dict] = []
    groups = [
        ("offroad", _runs(rows, lambda r: bool((r.get("obs") or {}).get("offroad")))),
        ("blind", _runs(rows, lambda r: r.get("obs") is None, min_len=3)),
    ]
    commands = [r["cmd"]["hold_ms"] for r in rows if r.get("cmd")]
    max_hold = max(commands) if commands else 0
    if max_hold > 0:
        threshold = max(1, int(max_hold * 0.9))
        groups.append(("saturation", _runs(
            rows, lambda r: bool(r.get("cmd")) and r["cmd"].get("hold_ms", 0) >= threshold,
            min_len=3)))

    seen: set[tuple[str, int]] = set()
    for kind, runs in groups:
        for a, b in runs[:8]:
            key = (kind, a)
            if key in seen:
                continue
            seen.add(key)
            events.append({
                "kind": kind,
                "start_tick": a,
                "end_tick": b,
                "start_s": round(a / max(1.0, fps), 3),
                "duration_s": round((b - a + 1) / max(1.0, fps), 3),
                "obs": rows[a].get("obs"),
                "cmd": rows[a].get("cmd"),
            })
    events.sort(key=lambda e: e["start_tick"])
    return events


def _extract_frames(video: Path, events: list[dict], out_dir: Path) -> None:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"打不开录像，跳过截图：{video}")
        return
    for i, event in enumerate(events, start=1):
        cap.set(cv2.CAP_PROP_POS_MSEC, event["start_s"] * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        name = f"event_{i:02d}_{event['kind']}.jpg"
        cv2.imwrite(str(out_dir / name), frame)
        event["frame"] = name
    cap.release()


def _prompt(summary: dict, events: list[dict], source: str) -> str:
    lines = [
        "# 快环回放分析请求",
        "",
        f"数据来源：{source}",
        "",
        "## 汇总",
        "",
        "```json",
        json.dumps(summary, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 事件窗口",
        "",
    ]
    if not events:
        lines.append("没有检测到出界、盲区或长时间打满方向。")
    for i, event in enumerate(events, start=1):
        lines.append(
            f"### {i}. {event['kind']} · t={event['start_s']}s · "
            f"{event['duration_s']}s")
        if event.get("frame"):
            lines.append(f"截图：`{event['frame']}`")
        lines.append("```json")
        lines.append(json.dumps({"obs": event["obs"], "cmd": event["cmd"]},
                                ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")
    lines += [
        "## 请按以下结构回答",
        "",
        "1. 每个事件最可能的原因（按证据，不要猜游戏机制）；",
        "2. 属于感知、控制参数、恢复策略还是按键/延迟问题；",
        "3. 给出可执行的修改建议：只改 config 字段的优先，其次才是代码；",
        "4. 如果需要新增规则，写成 `when ... -> do ...` 的形式。",
        "",
        "不要建议训练模型；我们只做参数/规则/参考轨层面的调整。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, required=True, help="run_fastloop.py --log 的输出")
    ap.add_argument("--video", type=Path, default=None, help="回放用的录像（可选）")
    ap.add_argument("--out", type=Path, required=True, help="分析包输出目录")
    ap.add_argument("--fps", type=float, default=20.0, help="控制频率，用于 tick→秒")
    args = ap.parse_args()

    rows = _load(args.log)
    if not rows:
        print("日志是空的")
        return 2
    summary = _summarize(rows)
    events = _events(rows, args.fps)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.video:
        _extract_frames(args.video, events, args.out)

    report = {"summary": summary, "events": events}
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "prompt.md").write_text(
        _prompt(summary, events, str(args.log)), encoding="utf-8")

    print(f"汇总：{summary}")
    print(f"事件：{len(events)} 个")
    print(f"分析包：{args.out}")
    print(f"下一步：把 {args.out} 里的 prompt.md + 截图发给在线模型。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
