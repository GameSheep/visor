"""Offline P0 evidence extraction. Never infer bot success from a human demo."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

TEMPLATES = Path(__file__).resolve().parents[1] / "docs/p0"


def _read(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError):
            pass
    return {}


def _records(path, issues):
    if not path.exists():
        issues.append(f"缺少 {path.name}")
        return
    with path.open(encoding="utf-8", errors="replace") as stream:
        for i, line in enumerate(stream, 1):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and isinstance(obj.get("t_ms"), (int, float)):
                    yield obj
                    continue
            except ValueError:
                pass
            issues.append(f"{path.name} 第 {i} 行无效")


def _p95(values):
    return round(float(np.percentile(values, 95)), 2) if values else None


def _performance(samples, name):
    seconds = elapsed = 0.0
    rss = []
    prev = None
    for sample in samples:
        item = sample.get(name, {})
        if not sample.get("active") or "cpu_s" not in item:
            prev = None
            continue
        rss.append(item["rss_mib"])
        if prev and prev[1]["pid"] == item["pid"]:
            dt = (sample["t_ms"] - prev[0]) / 1000
            if dt > 0 and item["cpu_s"] >= prev[1]["cpu_s"]:
                seconds += item["cpu_s"] - prev[1]["cpu_s"]
                elapsed += dt
        prev = sample["t_ms"], item
    return dict(samples=len(rss), observed_s=round(elapsed, 2),
                cpu_s=round(seconds, 3) if elapsed else None,
                cores=round(seconds / elapsed, 3) if elapsed else None, rss_p95=_p95(rss))


def _timeline(folder, meta, env, issues):
    points, pauses, timestamps, grabs = [], [], [], []
    counts = Counter()
    keys = Counter()
    for e in _records(folder / "events.jsonl", issues):
        kind = e.get("type")
        counts[kind] += 1
        if kind == "key_down":
            keys[e.get("key")] += 1
        if kind in ("bookmark", "session_pause", "session_resume", "capture_empty"):
            if kind.startswith("session_"):
                pauses.append(e["t_ms"])
            label = {"bookmark": "手动标记", "session_pause": "暂停", "session_resume": "继续",
                     "capture_empty": "空帧"}[kind]
            points.append((e["t_ms"], label, str(e.get("reason", e.get("index", ""))), None))
    fps = meta.get("fps") or env.get("target_fps") or 12
    first = last = prev = None
    lamps = quests = 0
    missing_since = None
    missing_reported = False
    last_time = None
    intervals = []
    missed = 0
    spans = {}
    for i, rec in enumerate(_records(folder / "frames.jsonl", issues)):
        t = rec.get("grab_at_ms", rec["t_ms"])
        timestamps.append(t)
        if "grab_ms" in rec:
            grabs.append(rec["grab_ms"])
        if last_time is not None:
            dt = t - last_time
            if bisect_right(pauses, t) != bisect_right(pauses, last_time):
                prev = missing_since = None
                missing_reported = False
                spans.clear()
            elif dt > 0:
                intervals.append(dt)
                missed += max(0, round(dt * fps / 1000) - 1)
                if dt > max(500, 3000 / fps):
                    points.append((t, "采集间隔过长", f"{dt} ms", None))
                    spans.clear()
                    prev = missing_since = None
                    missing_reported = False
            else:
                issues.append(f"第 {i} 帧时间未递增")
        last_time = t
        lamp = rec.get("lamp") or {}
        position = None
        if lamp.get("v2") and lamp.get("has_coords") and "W" in rec.get("keys", []):
            position = (lamp.get("zone"), lamp.get("x"), lamp.get("y"))
        for label, value, threshold in (("画面接近全黑", rec.get("near_black"), 3000),
                                        ("持续前进但坐标未变", position, 5000)):
            if not value:
                spans.pop(label, None)
            elif label not in spans or spans[label][0] != value:
                spans[label] = value, t, False
            else:
                _, start, flagged = spans[label]
                if not flagged and t - start >= threshold:
                    points.append((start, label, f"至少 {threshold // 1000} 秒，需复核", lamp.get("q_key")))
                    spans[label] = value, start, True
        if not lamp.get("v2"):
            prev = None
            if missing_since is None:
                missing_since = t
            if t - missing_since >= 3000 and not missing_reported and env.get("lamp", True):
                points.append((missing_since, "灯条缺失", "连续至少 3 秒无法核验状态", None))
                missing_reported = True
            continue
        missing_since = None
        missing_reported = False
        lamps += 1
        quests += int(bool(lamp.get("q_rows")))
        if first is None:
            first = lamp
        last = lamp
        q = lamp.get("q_key")

        def note(label, detail=""):
            points.append((t, label, detail, q))

        if prev is not None:
            if lamp.get("error_seq") is not None and lamp.get("error_seq") != prev.get("error_seq"):
                note("游戏错误", str(lamp.get("error_kind")))
            for field, label in (("dead", "死亡标志出现"), ("ghost", "进入幽灵状态"),
                                 ("low_durability", "低耐久"), ("hp_critical", "低生命")):
                if lamp.get(field) and not prev.get(field):
                    note(label)
            if (prev.get("dead") or prev.get("ghost")) and not (lamp.get("dead") or lamp.get("ghost")):
                note("死亡标志消失", "需核对复活和离险")
            if lamp.get("bags") == 0 and (prev.get("bags") or 0) > 0:
                note("背包空位归零")
            if (lamp.get("combat") and lamp.get("inventory_panel")
                    and not (prev.get("combat") and prev.get("inventory_panel"))):
                note("背包与战斗同时出现")
            if lamp.get("combat") != prev.get("combat"):
                note("进入战斗" if lamp.get("combat") else "离开战斗")
            if lamp.get("q_rows") and prev.get("q_rows"):
                if q != prev.get("q_key"):
                    note("任务键变化", f"{prev.get('q_key')} → {q}")
                elif q and lamp.get("q_rem") != prev.get("q_rem"):
                    note("任务剩余变化", f"{prev.get('q_rem')} → {lamp.get('q_rem')}")
            if (lamp.get("reward_seq") is not None and prev.get("reward_seq") is not None
                    and lamp["reward_seq"] != prev["reward_seq"]):
                note("奖励序号变化", "需核对交付对象和下一任务")
        prev = lamp
    if lamps == 0:
        issues.append("未取得有效 V2/V3 灯条，任务、生命和背包状态需看录像")
    if meta.get("frames") != len(timestamps) or meta.get("events") != sum(counts.values()):
        issues.append("日志行数与封盘记录不一致")
    if not counts["key_down"] and not counts["mouse_down"]:
        issues.append("未记录按键或鼠标按下")
    timeline = []
    for t, label, detail, q in sorted(points, key=lambda x: x[0]):
        frame = min(bisect_left(timestamps, t), len(timestamps) - 1)
        timeline.append(dict(t_ms=t, frame=frame if frame >= 0 else None,
                             video_s=round(frame / fps, 3) if frame >= 0 else None,
                             kind=label, detail=detail, quest=q))
    return dict(frames=len(timestamps), lamps=lamps, quest_frames=quests, first=first, last=last,
                lamp_pct=round(100 * lamps / len(timestamps), 1) if timestamps else 0,
                fps=round(1000 / mean(intervals), 2) if intervals else None,
                grab_p95_ms=_p95(grabs), interval_p95_ms=_p95(intervals), estimated_misses=missed,
                keys=dict(keys.most_common()), counts=dict(counts), timeline=timeline)


def _csv(path, template, rows):
    with (TEMPLATES / (template + "-template.csv")).open(encoding="utf-8-sig") as src:
        fields = next(csv.reader(src))
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] if row.get(k) is not None else "NA" for k in fields})


def _export(folder, report):
    a = folder / "analysis"
    env, meta = report["environment"], report["meta"]
    name = folder.name
    first = report.get("first") or {}
    common = dict(run_id=name, scenario=env.get("scenario"), baseline_or_candidate="human_demo")
    _csv(a / "runs.csv", "runs", [dict(**common, source="human", build=env.get("build"),
         track="P0-human", level=first.get("lvl"), zone=first.get("zone"),
         time_limit_s=(env.get("max_minutes") or 0) * 60,
         start_xy=f"{first['x']},{first['y']}" if first.get("has_coords") else None,
         start_count=first.get("q_rem") if first.get("q_rows") else None,
         screen_px="x".join(map(str, meta.get("video_wh") or [])) or None,
         backend="mss", recorder="wow_p0", tool_versions=env.get("opencv"),
         clock_ref="perf_counter ms", run_folder=name, model_config="none")])
    _csv(a / "events.csv", "events", (
        dict(run_id=name, event_id=i, source="human", clock="t_ms", timestamp=row["t_ms"],
             observed_after=f"q_key={row['quest']}" if row["quest"] is not None else None,
             event_type=row["kind"], reason=row["detail"], outcome="review",
             clip_ref=f"video.mp4 @ {row['video_s']}s" if row["video_s"] is not None else None)
        for i, row in enumerate(report["timeline"], 1)))
    # Bot-only metrics must stay NA. Game and recorder costs have their own table.
    comparison = dict(**common, wall_s=meta.get("wall_s"), started=int(bool(report["frames"])),
                      eligible=0, end_reason=meta.get("stop_reason"), capture_fps=report["fps"],
                      verdict=report["status"], missing_fields=" | ".join(report["issues"]),
                      evidence_ref=f"{name}/analysis/report.html")
    _csv(a / "comparisons.csv", "comparisons", [comparison])
    row = dict(run_id=name, scenario=env.get("scenario"), build=env.get("build"),
               started_at=meta.get("started_at"), active_s=meta.get("active_duration_s"),
               resolution=meta.get("video_wh"), target_fps=env.get("target_fps"),
               capture_fps=report["fps"], grab_p95_ms=report["grab_p95_ms"],
               interval_p95_ms=report["interval_p95_ms"], lamp_pct=report["lamp_pct"],
               quest_frames=report["quest_frames"], status=report["status"])
    for proc, metrics in report["performance"].items():
        row.update({proc + "_" + k: v for k, v in metrics.items()})
    with (a / "session.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, list(row))
        writer.writeheader()
        writer.writerow(row)


def _aggregate(folder):
    history = []
    for path in sorted(folder.parent.glob("*/analysis/comparisons.csv")):
        with path.open(encoding="utf-8-sig", newline="") as source:
            history.extend(csv.DictReader(source))
    _csv(folder.parent / "comparisons.csv", "comparisons", history)

    sessions = []
    for path in sorted(folder.parent.glob("*/analysis/session.csv")):
        with path.open(encoding="utf-8-sig", newline="") as source:
            sessions.extend(csv.DictReader(source))
    with (folder.parent / "sessions.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, list(sessions[-1]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sessions)


def _show(value):
    return escape(str(value)) if value is not None else "NA"


def _html(folder, r):
    env, meta = r["environment"], r["meta"]
    warnings = "".join(f"<li>{escape(i)}</li>" for i in r["issues"]) or "<li>未发现采集缺项</li>"
    rows = ""
    for key, title in (("game", "游戏"), ("recorder", "录制器")):
        m = r["performance"][key]
        rows += f"<tr><td>{title}</td>" + "".join(
            f"<td>{_show(m[k])}</td>" for k in ("samples", "observed_s", "cpu_s", "cores", "rss_p95")) + "</tr>"
    timeline = "".join(
        f"<tr><td>{e['t_ms']/1000:.2f}</td><td>{_show(e['video_s'])}</td>"
        f"<td>{escape(e['kind'])}</td><td>{_show(e['detail'])}</td><td>{_show(e['quest'])}</td></tr>"
        for e in r["timeline"][:500])
    links = " · ".join(f'<a href="{p}">{p}</a>' for p in (
        "../video.mp4", "../raw_keyframes/", "../events.jsonl", "../frames.jsonl",
        "../performance.jsonl", "../environment.json", "../error.log", "../checksums.sha256",
        "runs.csv", "events.csv", "comparisons.csv", "report.json", "../../sessions.csv")
        if (folder / "analysis" / p).exists())
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>P0 · {escape(folder.name)}</title>
<style>body{{margin:4% auto;max-width:980px;padding:0 20px;font:16px/1.7 "Microsoft YaHei",sans-serif;
background:#f4f7fa;color:#192e43}}section{{background:white;padding:12px 24px;margin:18px 0;border-radius:12px}}
h2,a,strong{{color:#006958}}table{{border-collapse:collapse;width:100%;text-align:left}}
td,th{{border-bottom:1px solid #dae1eb;padding:7px}}li{{color:#913c12}}p{{overflow-wrap:anywhere}}</style>
<strong>WoW / P0　{escape(folder.name)}</strong><h1>真人示范 · {escape(r['status'])}</h1>
<p>版本 {_show(env.get('build'))}　结束原因 {_show(meta.get('stop_reason'))}　
总时长 {_show(meta.get('wall_s'))} 秒　有效录制 {_show(meta.get('active_duration_s'))} 秒</p>
<section><h2>证据完整性</h2><ul>{warnings}</ul>
<p>录像 {r['video_frames']} 帧，帧日志 {r['frames']} 条，灯条覆盖 {r['lamp_pct']}%，任务条 {r['quest_frames']} 帧。
按键按下 {r['counts'].get('key_down',0)} 次，鼠标按下 {r['counts'].get('mouse_down',0)} 次。</p>
<p>需看录像核对接取、推进、交付、下一任务和恢复结果。真人演示不计入自主成功率，无法评估机器人决策延迟、模型请求或游戏渲染帧时间。</p></section>
<section><h2>性能</h2>
<p>采集 {_show(r['fps'])} / {_show(env.get('target_fps'))} FPS　抓屏 P95 {_show(r['grab_p95_ms'])} ms　
帧间隔 P95 {_show(r['interval_p95_ms'])} ms　估算漏采 {r['estimated_misses']} 帧</p>
<table><tr><th>进程</th><th>样本</th><th>观测秒</th><th>CPU 秒</th><th>平均核数</th><th>工作集 P95 MiB</th></tr>{rows}</table>
<p>只统计录制期间的进程采样。平均核数为同一进程相邻有效样本 CPU 秒增量之和除以观测秒数。NA 表示证据不足。</p></section>
<section><h2>异常与关键事件 · {len(r['timeline'])}</h2>
<p>按录像秒定位到邻近帧。暂停与掉帧会改变时间对应关系。此处最多展示 500 条，完整记录见 events.csv。</p>
<table><tr><th>实际秒</th><th>录像秒</th><th>事件</th><th>详情</th><th>任务键</th></tr>{timeline}</table></section>
<p>{links}</p></html>"""


def build_report(folder: Path) -> Path:
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    env, meta = _read(folder / "environment.json"), _read(folder / "meta.json")
    issues = []
    data = _timeline(folder, meta, env, issues)
    samples = list(_records(folder / "performance.jsonl", issues))
    perf = {name: _performance(samples, name) for name in ("game", "recorder")}
    if not meta or (folder / "error.log").exists():
        issues.append("未正常封盘，请核对原始文件和错误日志")
    if meta.get("stop_reason") in ("low_disk", "time_limit"):
        issues.append("磁盘或时长达到限制，请检查任务是否截断")
    if not meta.get("raw_mouse_available"):
        issues.append("没有原生鼠标位移数据")
    if any(not m["observed_s"] for m in perf.values()):
        issues.append("进程性能采样不足")
    if data["lamps"] and not data["quest_frames"]:
        issues.append("未读到任务条，需人工核对任务进度")
    if data["counts"].get("capture_empty"):
        issues.append("出现空帧，详见事件表")
    if any(e["kind"] == "画面接近全黑" for e in data["timeline"]):
        issues.append("存在连续暗帧，请检查加载画面或改用窗口模式")
    video_frames = 0
    video = folder / "video.mp4"
    if video.is_file():
        cap = cv2.VideoCapture(str(video))
        try:
            if cap.isOpened() and cap.read()[0]:
                video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
    if not video_frames or video_frames != data["frames"]:
        issues.append("录像缺失、无法读取或与帧日志数量不符")
    status = "无有效录像" if not video_frames else ("采集有缺项" if issues else "待人工复核")
    report = dict(**data, meta=meta, environment=env, performance=perf, issues=issues,
                  status=status, video_frames=video_frames)
    _export(folder, report)
    try:
        _aggregate(folder)
    except (OSError, UnicodeError, csv.Error) as exc:
        issues.append(f"跨局表更新失败，请关闭占用后重新生成。{exc}")
        print(issues[-1])
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    page = out / "report.html"
    page.write_text(_html(folder, report), encoding="utf-8")
    return page
