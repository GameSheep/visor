"""Per-session report for logs/wow-bot.jsonl — answers "did it actually go anywhere?".

Usage:
    python tools/wow_run_report.py                 # last session
    python tools/wow_run_report.py --all           # every session in the log
    python tools/wow_run_report.py --log logs/wow-bot.jsonl --all

Metrics per session (the three that matter):
    * 净位移   — straight-line distance from start to end position, in yards
    * 轨迹长   — total path length walked, in yards (should be ~= 净位移 when healthy)
    * 累计转角 — sum of |heading change| per step; a spinning bot burns hundreds of degrees
                 per minute while standing still (2026-12-09 23:00 run: 2485 deg / 49 s)
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
from pathlib import Path

AX, AY = 45.19, 30.125  # TIRISFAL_YARDS_PER_UNIT


def load(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def split_sessions(rows: list[dict]) -> list[list[dict]]:
    # New logs may span a rotation or reattach after losing focus. An attach
    # is only a session boundary for old files that had no run_id.
    sessions = []
    by_id = {}
    cur = None
    for r in rows:
        key = r.get("run_id")
        if key:
            if key not in by_id:
                by_id[key] = []
                sessions.append(by_id[key])
            cur = by_id[key]
        elif r.get("event") == "attach":
            cur = []
            sessions.append(cur)
        if cur is not None:
            cur.append(r)
    return [s for s in sessions if any(r.get("event") == "step" for r in s)]


def load_sessions(path: Path, *, all_runs=False):
    rotated = path.with_name(path.name + ".1")
    archives = sorted((path.parent / "archive").glob(path.name + ".*"))
    parts = []
    for segment in [path, rotated, *reversed(archives)]:
        if not segment.exists():
            continue
        rows = load(segment)
        parts.append(rows)
        if not all_runs and rows:
            last = next((r for part in parts for r in reversed(part)
                         if r.get("event") == "step"), None)
            if last and (any(r.get("event") == "attach" and not r.get("step_id") and
                             r.get("run_id") == last.get("run_id") for r in rows)
                         or (last.get("run_id") and rows[0].get("run_id") != last["run_id"])):
                break
    return split_sessions([r for part in reversed(parts) for r in part])


def session_stats(sess: list[dict]) -> dict:
    steps = [r for r in sess if r.get("event") == "step"]
    pts = [(r["snap"]["x"], r["snap"]["y"]) for r in steps if (r.get("snap") or {}).get("x") is not None]
    path = sum(math.hypot((pts[i][0] - pts[i - 1][0]) * AX, (pts[i][1] - pts[i - 1][1]) * AY) for i in range(1, len(pts)))
    net = math.hypot((pts[-1][0] - pts[0][0]) * AX, (pts[-1][1] - pts[0][1]) * AY) if pts else 0.0
    rot = 0.0
    prev = None
    for r in steps:
        h = (r.get("diag") or {}).get("hdg")
        if h is None:
            continue
        if prev is not None:
            rot += abs((h - prev + 180.0) % 360.0 - 180.0)
        prev = h
    try:
        t0 = dt.datetime.fromisoformat(steps[0]["ts"])
        t1 = dt.datetime.fromisoformat(steps[-1]["ts"])
        dur = (t1 - t0).total_seconds()
    except (KeyError, ValueError):
        dur = 0.0
    states = collections.Counter(r.get("state") for r in steps)
    first, last = steps[0].get("snap") or {}, steps[-1].get("snap") or {}
    # Ghost telemetry reuses the XP bits for corpse coordinates.
    live_xp = [r["snap"]["xp"] for r in steps if (r.get("snap") or {}).get("xp") is not None
               and not r["snap"].get("ghost") and not r["snap"].get("dead")]
    scout = [r for r in sess if r.get("event") == "vlm_scout"]
    plans = [(r.get("diag") or {}).get("plan") or {} for r in steps]
    worst = max(plans, key=lambda p: p.get("stalled_s", 0))
    legs = collections.Counter(p["waypoint"] for p in plans if p.get("waypoint"))
    angles = collections.Counter(r["rel_deg"] for r in scout
                                 if r.get("action") == "quest_bypass" and r.get("rel_deg") is not None)
    return dict(
        worst=worst, legs=legs, angles=angles,
        bypasses=sum(r.get("event") == "quest_bypass" for r in sess),
        results=[r for r in sess if r.get("event") == "bypass_result"],
        receipts=sum(r.get("event") == "input_result" for r in sess),
        interrupted=sum(r.get("event") == "input_interrupted" for r in sess),
        batches=sum(bool(r.get("cmds")) for r in steps),
        detailed=any(r.get("detailed") for r in sess),
        start=steps[0].get("ts", "?"),
        end=steps[-1].get("ts", "?"),
        dur=dur,
        steps=len(steps),
        net=net,
        path=path,
        rot=rot,
        kills=max((r.get("kills") or 0) for r in steps),
        lvl=(first.get("lvl"), last.get("lvl")),
        quests=(first.get("quests"), last.get("quests")),
        rem=(first.get("q_rem"), last.get("q_rem")),
        xp=(live_xp[0], live_xp[-1]) if live_xp else (None, None),
        states=states,
        vlm=len(scout),
        vlm_dropped=sum(1 for r in scout if r.get("action") == "discarded_stale_turn"),
        pos_range=(
            (min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts))
            if pts
            else (0, 0, 0, 0)
        ),
        pick=_pick_totals(steps),
        idle=_idle_stretches(steps),
    )


def _pick_totals(steps: list[dict]) -> dict:
    """Cumulative target-picking counters live in diag.gates; the max per session is the total."""
    keys = ("tabs", "picked", "q_pick", "q_skip", "far", "high", "miss", "add_retreats")
    out = dict.fromkeys(keys, 0)
    for r in steps:
        g = (r.get("diag") or {}).get("gates") or {}
        for k in keys:
            v = g.get(k)
            if isinstance(v, (int, float)):
                out[k] = max(out[k], int(v))
    return out


def _idle_stretches(steps: list[dict], *, window_s: float = 8.0, span_yd: float = 4.0) -> list[dict]:
    """Find spans where we are NOT fighting yet barely move -> pure wasted time.

    Combat legitimately stands still (swing timers), so COMBAT/WAIT-only windows are ignored.
    This is what caught the 165s "hunting a doorway that does not exist" in Deathknell fog.
    """
    busy = {"COMBAT", "ENGAGE", "LOOT", "DIALOG", "QUEST_NPC", "SETUP", "DONE"}
    rows = []
    for r in steps:
        snap = r.get("snap") or {}
        if snap.get("x") is None or not r.get("ts"):
            continue
        try:
            t = dt.datetime.fromisoformat(r["ts"]).timestamp()
        except ValueError:
            continue
        rows.append((t, snap["x"], snap["y"], r.get("state") or "?"))
    if not rows:
        return []
    t0 = rows[0][0]
    buckets: dict[int, list] = {}
    for t, x, y, st in rows:
        buckets.setdefault(int((t - t0) // window_s), []).append((x, y, st))
    hits = []
    for b, items in sorted(buckets.items()):
        moving = [i for i in items if i[2] not in busy]
        # A bucket only counts when the bot is supposed to be travelling, not trading blows.
        if len(moving) < max(4, int(len(items) * 0.5)):
            continue
        xs = [i[0] for i in items]
        ys = [i[1] for i in items]
        span = math.hypot((max(xs) - min(xs)) * AX, (max(ys) - min(ys)) * AY)
        if span < span_yd:
            hits.append((b, span, collections.Counter(i[2] for i in moving).most_common(1)[0][0]))
    # merge consecutive buckets
    out: list[dict] = []
    for b, span, st in hits:
        if out and b - out[-1]["last_b"] <= 1:
            out[-1]["last_b"] = b
            out[-1]["span"] = max(out[-1]["span"], span)
            out[-1]["states"].add(st)
        else:
            out.append(dict(first_b=b, last_b=b, span=span, states={st}))
    for s in out:
        s["sec"] = (s["last_b"] - s["first_b"] + 1) * window_s
        s["at_s"] = s["first_b"] * window_s
    return [s for s in out if s["sec"] >= window_s * 2]


def verdict(s: dict) -> str:
    if s["steps"] < 10 or s["dur"] <= 0:
        return "样本太短"
    rpm = s["rot"] / (s["dur"] / 60.0)
    eff = s["net"] / max(s["path"], 1e-9)
    flags = []
    if rpm > 1800:
        flags.append("打转严重")
    elif rpm > 900:
        flags.append("转角偏高")
    if s["path"] > 30 and eff < 0.35:
        flags.append("来回走/无净进展")
    if (s["lvl"][0] == s["lvl"][1] and s["quests"][0] == s["quests"][1] and s["kills"] == 0
            and s["xp"][0] == s["xp"][1] and s["rem"][0] == s["rem"][1]):
        flags.append("零收益")
    return "、".join(flags) if flags else "正常"


def show(s: dict, idx: int) -> None:
    dur = f"{s['dur']:.0f}s" if s["dur"] else "?"
    print(f"\n--- 会话{idx}  {s['start']} → {s['end']}  ({dur}, {s['steps']} 步)")
    print(f"    净位移 {s['net']:6.1f} 码 | 轨迹 {s['path']:6.1f} 码 | 直线效率 {s['net'] / max(s['path'], 1e-9) * 100:5.0f}%")
    print(f"    累计转角 {s['rot']:6.0f}° ({s['rot'] / max(s['dur'] / 60.0, 1e-9):5.0f}°/分)   → {verdict(s)}")
    print(
        f"    lvl {s['lvl'][0]}→{s['lvl'][1]}  xp {s['xp'][0]}→{s['xp'][1]}"
        f"  任务 {s['quests'][0]}→{s['quests'][1]}  剩余目标 {s['rem'][0]}→{s['rem'][1]}  击杀 {s['kills']}"
    )
    print(f"    VLM {s['vlm']} 次(丢弃 {s['vlm_dropped']})  活动范围 x {s['pos_range'][0]:.1f}~{s['pos_range'][1]:.1f} y {s['pos_range'][2]:.1f}~{s['pos_range'][3]:.1f}")
    top = ", ".join(f"{k} {v}" for k, v in s["states"].most_common(5))
    print(f"    状态: {top}")
    esc = s["states"].get("STUCK_ESCAPE", 0)
    if esc:
        print(f"    兜底脱困 {esc} 次（净位移<7码累计 6/14/26s 硬转 100°/150°/180°）")
    pk = s["pick"]
    if pk["tabs"] or pk["picked"]:
        print(
            f"    选怪: TAB {pk['tabs']} 次 → 选定 {pk['picked']}（任务怪 {pk['q_pick']}）"
            f" | 放弃: 任务怪优先跳过 {pk['q_skip']}、太远 {pk['far']}、等级偏高 {pk['high']}、没扫到 {pk['miss']}"
        )
    if pk["add_retreats"]:
        print(f"    仇恨: 被多怪围攻而主动脱战 {pk['add_retreats']} 次")
    idle = s.get("idle") or []
    if idle:
        total = sum(i["sec"] for i in idle)
        share = total / max(s["dur"], 1e-9) * 100
        worst = sorted(idle, key=lambda i: -i["sec"])[:3]
        detail = "；".join(
            f"{i['sec']:.0f}s@{i['at_s']:.0f}s({'/'.join(sorted(i['states']))})" for i in worst
        )
        print(f"    非战斗原地磨 {total:.0f}s（占 {share:.0f}%）→ {detail}")
    if s["legs"]:
        leg, count = s["legs"].most_common(1)[0]
        worst = s["worst"]
        print(f"    最常停留路点 {leg}（{count} 步），最长无进展 {worst.get('stalled_s', 0):.1f} 秒"
              f"（{worst.get('waypoint')}），绕行 {s['bypasses']} 次")
    if s["angles"]:
        print("    已采纳的相对转角 " + "，".join(f"{angle:+g}° × {n}" for angle, n in s["angles"].most_common()))
    if s["detailed"]:
        print(f"    有输入的决策 {s['batches']} 批，执行器返回 {s['receipts']} 批，中断 {s['interrupted']} 批")
    for r in s["results"]:
        if r.get("gain_yd") is not None:
            print(f"    第 {r['from_step']} 步 {r['source']} 绕行 {r['elapsed_s']:.1f} 秒"
                  f"，原路点距离 {r['start_yd']:.1f} → {r['end_yd']:.1f} 码，净靠近 {r['gain_yd']:+.1f} 码")
    if s["dur"] > 20 and s["net"] < 15 and esc == 0 and not s["bypasses"]:
        print("    净位移不足15码，未记录到任务绕行或脱困动作")


def _fmt_trace(trace: list[dict]) -> str:
    parts = []
    for rec in trace:
        bits = [f"{k}={v}" for k, v in rec.items() if k not in ("g", "ok")]
        mark = "" if "ok" not in rec else ("✓" if rec["ok"] else "✗")
        parts.append(f"{rec['g']}{mark}(" + ",".join(bits) + ")")
    return " -> ".join(parts)


def explain(sess: list[dict], tail: int = 40) -> None:
    """Timeline view: for each step, the numbers that drove it and the gates that vetoed it."""
    steps = [r for r in sess if r.get("event") == "step"]
    if not steps:
        print("该会话没有 step 记录")
        return
    picks = steps[-tail:]
    print(f"\n=== 决策时间线（最后 {len(picks)} 步 / 共 {len(steps)} 步）")
    print("时间         状态           航向   距目标  CV中/左/右    指令")
    for r in picks:
        d = r.get("diag") or {}
        hdg = d.get("hdg")
        goal = d.get("vlm_goal") or {}
        cv = d.get("cv_scan") or {}
        cmds = r.get("cmds") or []
        cmd_s = " ".join(
            f"{c.get('op','')}:{c.get('key') or c.get('button') or ''}"
            + (f"@{c['hold_ms']}ms" if c.get("hold_ms") else "")
            for c in cmds[:3]
        ) or "—"
        hdg_s = f"{hdg:6.1f}" if hdg is not None else "   ---"
        gd = (r.get("nav") or {}).get("waypoint_yd")
        if gd is None:
            gd = (d.get("plan") or {}).get("distance_yd", goal.get("dist_yd"))
        gd_s = f"{gd:5.1f}" if gd is not None else "  ---"
        print(
            f"{r.get('ts','?')[11:]} {r.get('state',''):<14} {hdg_s} {gd_s} "
            f"{cv.get('c', 0):.2f}/{cv.get('l', 0):.2f}/{cv.get('r', 0):.2f}  {cmd_s}"
        )
        fb = r.get("feedback")
        if fb:
            print(f"              上一步 #{fb['after_step']} 后 {fb['dt_ms']}ms"
                  f"  位移 {fb['moved_yd']}码  实测转角 {fb['turn_deg']}°  靠近原路点 {fb['wp_gain_yd']}码")
        line = r.get("why") or _fmt_trace(d.get("trace") or [])
        if line:
            print(f"              ↳ {line}")
        drop = d.get("goal_drop") or {}
        if drop:
            print(f"              目标已清: {drop.get('reason')} ({drop.get('kind')} · {drop.get('desc')})")
        if r.get("reason"):
            print(f"              说明: {r['reason']}")


def veto_summary(sess: list[dict]) -> None:
    """Aggregate the reasons the bot REFUSED to act — usually where the root cause hides."""
    steps = [r for r in sess if r.get("event") == "step"]
    vetoes: collections.Counter = collections.Counter()
    for r in steps:
        for rec in (r.get("diag") or {}).get("trace") or ():
            if rec.get("ok") is False:
                vetoes[f"{rec.get('g')} · {rec.get('veto') or rec.get('why') or '未通过'}"] += 1
    if not vetoes:
        print("\n（该会话没有记录否决原因，可能是旧版日志）")
        return
    total = sum(vetoes.values())
    print(f"\n=== 否决/未通过原因 TOP（共 {total} 次）—— 先看这里定位根因")
    for name, cnt in vetoes.most_common(12):
        print(f"  {cnt:5d}  {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/wow-bot.jsonl")
    ap.add_argument("--all", action="store_true", help="列出全部会话（默认只看最后一次）")
    ap.add_argument("--explain", action="store_true", help="打印决策时间线 + 否决原因汇总")
    ap.add_argument("--tail", type=int, default=40, help="--explain 时打印最后 N 步（默认 40）")
    args = ap.parse_args()

    path = Path(args.log)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    if not path.exists():
        raise SystemExit(f"找不到日志: {path}")

    sessions = load_sessions(path, all_runs=args.all)
    if not sessions:
        raise SystemExit("日志里没有可分析的会话")
    picked = list(enumerate(sessions, 1)) if args.all else [(len(sessions), sessions[-1])]
    for idx, sess in picked:
        show(session_stats(sess), idx)
        if args.explain:
            veto_summary(sess)
            explain(sess, tail=args.tail)


if __name__ == "__main__":
    main()
