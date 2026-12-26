"""Offline Experience Summarizer & Distiller for WoW 1.12 CleanBot.

Closes the missing offline reflection loop:
  1. Summarizes `logs/wow-bot.jsonl` (+ rotated `.1`), `logs/wow-evolution-backlog.jsonl`,
     `profiles/wow-map/{experiences,vision_memory,obstacles}.json`, and `logs/wow-review-feedback*.json`
     into actionable per-session metrics, stuck hotspots, and memory health diagnostics.
  2. Safely distills `experiences.json` by transferring corroborated failure evidence into
     `PolicyMemory` / `FailureMemory`, repairing legacy monotonic timestamps, and pruning
     0-win zombie recipes without losing winning recipes (dry-run by default; atomic + `.bak`
     when `apply=True`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Iterable

from .experience_coach import ExperienceMemory
from .tirisfal_route import dist_yards
from .transfer_memory import classify_situation, policy_key


def _iter_jsonl(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8-sig", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    yield obj


def _cluster_points(
    points: list[tuple[int, float, float, str]],
    *,
    radius_yd: float = 25.0,
) -> list[dict[str, Any]]:
    """Cluster `(zone, x, y, label)` observations into spatially independent hotspots."""
    clusters: list[dict[str, Any]] = []
    for zone, x, y, label in points:
        if not (0.0 < x < 100.0 and 0.0 < y < 100.0):
            continue
        matched = None
        for c in clusters:
            if c["zone"] == zone and dist_yards(c["x"], c["y"], x, y, zone_hash=zone) <= radius_yd:
                matched = c
                break
        if matched is None:
            clusters.append(
                {
                    "zone": zone,
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "count": 1,
                    "labels": Counter({label: 1}),
                }
            )
        else:
            n = matched["count"]
            matched["x"] = round((matched["x"] * n + x) / (n + 1), 2)
            matched["y"] = round((matched["y"] * n + y) / (n + 1), 2)
            matched["count"] = n + 1
            matched["labels"][label] += 1
    clusters.sort(key=lambda c: c["count"], reverse=True)
    out: list[dict[str, Any]] = []
    for c in clusters[:12]:
        out.append(
            {
                "zone": c["zone"],
                "x": c["x"],
                "y": c["y"],
                "count": c["count"],
                "top_labels": c["labels"].most_common(3),
            }
        )
    return out


def analyze_bot_logs(log_paths: Iterable[Path | str]) -> dict[str, Any]:
    """Summarize WoW bot JSONL telemetry (states, VLM recall rate, learning events, stuck hotspots)."""
    paths = [Path(p) for p in log_paths if Path(p).is_file()]
    events = Counter()
    states = Counter()
    stuck_pts: list[tuple[int, float, float, str]] = []
    max_kills = 0
    max_deaths = 0
    max_level = 0
    total_lines = 0
    run_ids: set[str] = set()
    learning_events = Counter()
    _LEARNING_NAMES = frozenset(
        {
            "vlm_scout",
            "vlm_recall",
            "vlm_skip",
            "vlm_evict",
            "recipe_verified",
            "recovery_veto",
            "policy_override",
            "policy_transfer",
            "habit_lesson",
            "habit_transfer",
            "bypass_lesson",
            "bypass_transfer",
            "bypass_memory",
            "zone_scale_calibrated",
            "memory_checkpoint",
        }
    )

    for row in _iter_jsonl(paths):
        total_lines += 1
        ev = str(row.get("event") or "")
        events[ev] += 1
        if row.get("run_id"):
            run_ids.add(str(row["run_id"]))
        if ev in _LEARNING_NAMES:
            learning_events[ev] += 1
        if ev == "step":
            st = str(row.get("state") or "")
            states[st] += 1
            max_kills = max(max_kills, int(row.get("kills") or 0))
            max_deaths = max(max_deaths, int(row.get("deaths") or 0))
            snap = row.get("snap") or {}
            if isinstance(snap, dict):
                max_level = max(max_level, int(snap.get("level") or snap.get("lvl") or 0))
                if st in ("WALL_LEARN", "SLOPE_CLIMB", "COACH", "STUCK_ESCAPE", "DEEP_UNSTICK"):
                    pos = snap.get("pos")
                    zh = int(snap.get("zone") or snap.get("zone_hash") or 0)
                    px_v = pos[0] if isinstance(pos, (list, tuple)) and len(pos) == 2 else snap.get("x")
                    py_v = pos[1] if isinstance(pos, (list, tuple)) and len(pos) == 2 else snap.get("y")
                    if px_v is not None and py_v is not None:
                        try:
                            stuck_pts.append((zh, float(px_v), float(py_v), st))
                        except (TypeError, ValueError):
                            pass
        elif ev in ("quest_contact", "quest_route_stalled"):
            pos = row.get("pos")
            if isinstance(pos, (list, tuple)) and len(pos) == 2:
                try:
                    stuck_pts.append((int(row.get("zone") or 32560), float(pos[0]), float(pos[1]), ev))
                except (TypeError, ValueError):
                    pass

    vlm_scout = learning_events["vlm_scout"]
    vlm_recall = learning_events["vlm_recall"]
    vlm_total = vlm_scout + vlm_recall
    recall_rate = round(vlm_recall / vlm_total, 4) if vlm_total > 0 else 0.0

    return {
        "files": [str(p) for p in paths],
        "total_lines": total_lines,
        "runs": len(run_ids),
        "steps": events["step"],
        "max_level": max_level,
        "max_kills": max_kills,
        "max_deaths": max_deaths,
        "top_states": states.most_common(12),
        "learning_events": dict(learning_events),
        "vlm_recall_rate": recall_rate,
        "stuck_hotspots": _cluster_points(stuck_pts, radius_yd=25.0)[:8],
    }


def analyze_evolution_backlog(backlog_path: Path | str) -> dict[str, Any]:
    """Cluster and summarize `logs/wow-evolution-backlog.jsonl` tickets."""
    p = Path(backlog_path)
    if not p.is_file():
        return {"exists": False, "total": 0, "wins": 0, "fails": 0, "win_rate": 0.0, "by_policy": [], "hotspots": []}

    total = wins = fails = 0
    by_key: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {"wins": 0, "fails": 0, "sample_diagnosis": ""}
    )
    fail_pts: list[tuple[int, float, float, str]] = []
    last_ts = ""

    for row in _iter_jsonl([p]):
        total += 1
        ok = bool(row.get("verified_success"))
        if ok:
            wins += 1
        else:
            fails += 1
        ts = str(row.get("ts") or "")
        if ts > last_ts:
            last_ts = ts
        anom = str(row.get("anomaly") or "UNKNOWN")
        pol = policy_key(str(row.get("plan_type") or ""), row.get("plan_args") or {})
        sit = classify_situation(row.get("recent_states") or [])
        bucket = by_key[(anom, pol, sit)]
        if ok:
            bucket["wins"] += 1
        else:
            bucket["fails"] += 1
            pos = row.get("pos")
            if isinstance(pos, (list, tuple)) and len(pos) == 2:
                try:
                    fail_pts.append((int(row.get("zone_hash") or 0), float(pos[0]), float(pos[1]), f"{anom}:{pol}"))
                except (TypeError, ValueError):
                    pass
        if not bucket["sample_diagnosis"] and row.get("diagnosis"):
            bucket["sample_diagnosis"] = str(row["diagnosis"])[:80]

    policy_rows = []
    for (anom, pol, sit), st in by_key.items():
        n = st["wins"] + st["fails"]
        policy_rows.append(
            {
                "anomaly": anom,
                "policy": pol,
                "situation": sit,
                "wins": st["wins"],
                "fails": st["fails"],
                "win_rate": round(st["wins"] / n, 3) if n else 0.0,
                "sample_diagnosis": st["sample_diagnosis"],
            }
        )
    policy_rows.sort(key=lambda r: (r["fails"], -r["wins"]), reverse=True)

    return {
        "exists": True,
        "path": str(p),
        "total": total,
        "wins": wins,
        "fails": fails,
        "win_rate": round(wins / total, 4) if total else 0.0,
        "last_ts": last_ts,
        "by_policy": policy_rows[:15],
        "hotspots": _cluster_points(fail_pts, radius_yd=25.0)[:8],
    }


def analyze_memory_health(
    exp_path: Path | str,
    vmem_path: Path | str,
    obs_path: Path | str,
) -> dict[str, Any]:
    """Read-only health inspection of persisted WoW memory stores."""
    out: dict[str, Any] = {}

    ep = Path(exp_path)
    if ep.is_file():
        data = json.loads(ep.read_text(encoding="utf-8-sig"))
        recipes = data.get("recipes") or []
        zero_win = sum(1 for r in recipes if int(r.get("wins", 0)) == 0)
        verified = sum(1 for r in recipes if r.get("verified_since_upgrade"))
        monotonic_ts = sum(1 for r in recipes if 0.0 < float(r.get("last_used_at", 0.0)) < 1_000_000_000.0)
        tot_w = sum(int(r.get("wins", 0)) for r in recipes)
        tot_f = sum(int(r.get("fails", 0)) for r in recipes)
        out["experiences"] = {
            "exists": True,
            "version": data.get("version"),
            "recipes": len(recipes),
            "zero_win_recipes": zero_win,
            "verified_since_upgrade": verified,
            "monotonic_timestamps": monotonic_ts,
            "total_wins": tot_w,
            "total_fails": tot_f,
            "win_rate": round(tot_w / max(1, tot_w + tot_f), 4),
            "detours": len(data.get("detours") or []),
            "habits": len(data.get("habits") or []),
            "policies": len(data.get("policies") or []),
            "local_failures": len(data.get("local_failures") or []),
        }
    else:
        out["experiences"] = {"exists": False}

    vp = Path(vmem_path)
    if vp.is_file():
        vdata = json.loads(vp.read_text(encoding="utf-8-sig"))
        scenes = vdata.get("scenes") or []
        mobs = vdata.get("mobs") or []
        s_wins = sum(int(s.get("wins", 0)) for s in scenes)
        s_legacy = sum(int(s.get("legacy_wins", 0)) for s in scenes)
        s_mono = sum(1 for s in scenes if 0.0 < float(s.get("last_used_at", 0.0)) < 1_000_000_000.0)
        s_z0 = sum(1 for s in scenes if int(s.get("zone_hash", 0)) == 0)
        avoid_mobs = [m.get("label") or m.get("mob_id") for m in mobs if m.get("combat_style") == "avoid"]
        out["vision_memory"] = {
            "exists": True,
            "version": vdata.get("version"),
            "scenes": len(scenes),
            "scene_wins": s_wins,
            "scene_legacy_wins": s_legacy,
            "monotonic_timestamps": s_mono,
            "untagged_zone_scenes": s_z0,
            "mobs": len(mobs),
            "avoid_mobs": avoid_mobs,
        }
    else:
        out["vision_memory"] = {"exists": False}

    op = Path(obs_path)
    if op.is_file():
        odata = json.loads(op.read_text(encoding="utf-8-sig"))
        zones = odata.get("zones") or {}
        out["obstacles"] = {
            "exists": True,
            "version": odata.get("version", 1),
            "zone_hash": odata.get("zone_hash", 0),
            "zone_count": len(zones) if zones else (1 if odata.get("zone_hash") else 0),
            "blocked": len(odata.get("blocked") or []),
            "blocked_edges": len(odata.get("blocked_edges") or []),
            "free": len(odata.get("free") or []),
            "extra_meta_keys": sorted((odata.get("extra_meta") or {}).keys()),
        }
    else:
        out["obstacles"] = {"exists": False}

    return out


def analyze_review_feedback(feedback_paths: Iterable[Path | str]) -> dict[str, Any]:
    """Aggregate human review verdicts & fix tags from `logs/wow-review-feedback*.json`."""
    files = [Path(p) for p in feedback_paths if Path(p).is_file()]
    statuses = Counter()
    tags = Counter()
    total_items = 0
    for p in files:
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        items = data.get("items") or {}
        if not isinstance(items, dict):
            continue
        for item in items.values():
            if not isinstance(item, dict):
                continue
            total_items += 1
            st = str(item.get("status") or "pending")
            statuses[st] += 1
            for tg in item.get("tags") or []:
                tags[str(tg)] += 1
    return {
        "files": [str(p) for p in files],
        "reviewed_items": total_items,
        "statuses": dict(statuses),
        "top_tags": tags.most_common(12),
    }


def distill_experience_memory(
    exp_path: Path | str,
    *,
    backlog_path: Path | str | None = None,
    apply: bool = False,
    backup: bool = True,
    max_recipes: int = 160,
    max_zero_win_age_s: float = 7 * 86400.0,
) -> dict[str, Any]:
    """Distill `experiences.json`: migrate failure evidence to `PolicyMemory` and prune 0-win zombies.

    Safe by default (`apply=False` is strictly read-only dry-run). When `apply=True`, writes a
    timestamped `.bak` backup before atomically replacing `exp_path`.
    """
    ep = Path(exp_path)
    if not ep.is_file():
        return {"exists": False, "applied": False, "before_recipes": 0, "after_recipes": 0}

    mem = ExperienceMemory()
    mem.load(ep)
    before_recipes = len(mem.recipes)
    before_policies = len(mem.policies.trials)
    before_zero_win = sum(1 for r in mem.recipes if r.wins == 0)

    # 1. Seed PolicyMemory from backlog tickets when situation tags exist and policy memory is sparse
    promoted_from_backlog = 0
    if backlog_path is not None and Path(backlog_path).is_file():
        for row in _iter_jsonl([Path(backlog_path)]):
            zh = int(row.get("zone_hash") or 0)
            pos = row.get("pos")
            if not zh or not isinstance(pos, (list, tuple)) or len(pos) != 2:
                continue
            try:
                px, py = float(pos[0]), float(pos[1])
            except (TypeError, ValueError):
                continue
            anom = str(row.get("anomaly") or "")
            pol = policy_key(str(row.get("plan_type") or ""), row.get("plan_args") or {})
            sit = classify_situation(row.get("recent_states") or [])
            ok = bool(row.get("verified_success"))
            if anom and pol:
                before_n = len(mem.policies.trials)
                mem.policies.record(zh, anom, sit, pol, (px, py), ok)
                if len(mem.policies.trials) > before_n:
                    promoted_from_backlog += 1

    # 2. Deduplicate redundant 0-win recipes at the exact same (zone, anomaly, policy, ~25 yd site)
    #    keeping all winning recipes untouched and keeping at most 1 representative 0-win entry per site.
    winners = [r for r in mem.recipes if r.wins > 0]
    losers = [r for r in mem.recipes if r.wins == 0]
    kept_losers = []
    seen_loser_sites: dict[tuple[int, str, str], list[tuple[float, float]]] = defaultdict(list)
    deduped_losers = 0
    for r in reversed(losers):
        key = (r.zone_hash, r.anomaly_kind, policy_key(r.plan_type, r.plan_args))
        pts = seen_loser_sites[key]
        if 0.0 < r.x < 100.0 and 0.0 < r.y < 100.0 and any(
            dist_yards(r.x, r.y, px, py, zone_hash=r.zone_hash) < 25.0 for px, py in pts
        ):
            deduped_losers += 1
            continue
        if 0.0 < r.x < 100.0 and 0.0 < r.y < 100.0:
            pts.append((r.x, r.y))
        kept_losers.append(r)
    kept_losers.reverse()
    mem.recipes = winners + kept_losers

    # 3. Apply TTL + capacity pruning (never drops winners before losers)
    pruned_ttl = mem.prune_recipes(
        max_recipes=max_recipes,
        max_zero_win_age_s=max_zero_win_age_s,
    )

    after_recipes = len(mem.recipes)
    after_zero_win = sum(1 for r in mem.recipes if r.wins == 0)
    backup_path = ""

    if apply:
        if backup:
            ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
            bpath = ep.with_name(f"{ep.name}.{ts_tag}.bak")
            shutil.copy2(ep, bpath)
            backup_path = str(bpath)
        mem.path = ep
        mem.save(ep)

    return {
        "exists": True,
        "path": str(ep),
        "applied": bool(apply),
        "backup_path": backup_path,
        "before_recipes": before_recipes,
        "after_recipes": after_recipes,
        "before_zero_win": before_zero_win,
        "after_zero_win": after_zero_win,
        "deduped_same_site_losers": deduped_losers,
        "pruned_ttl_or_cap": pruned_ttl,
        "before_policies": before_policies,
        "after_policies": len(mem.policies.trials),
        "promoted_from_backlog": promoted_from_backlog,
    }


def generate_session_summary(
    repo_root: Path | str,
    *,
    out_path: Path | str | None = None,
    apply_distill: bool = False,
) -> tuple[dict[str, Any], str]:
    """Generate a full offline self-learning & session summary report + Markdown."""
    root = Path(repo_root)
    log_files = [root / "logs" / "wow-bot.jsonl", root / "logs" / "wow-bot.jsonl.1"]
    backlog_file = root / "logs" / "wow-evolution-backlog.jsonl"
    exp_file = root / "profiles" / "wow-map" / "experiences.json"
    vmem_file = root / "profiles" / "wow-map" / "vision_memory.json"
    obs_file = root / "profiles" / "wow-map" / "obstacles.json"
    fb_files = sorted((root / "logs").glob("wow-review-feedback*.json"))

    logs_stat = analyze_bot_logs(log_files)
    backlog_stat = analyze_evolution_backlog(backlog_file)
    mem_stat = analyze_memory_health(exp_file, vmem_file, obs_file)
    fb_stat = analyze_review_feedback(fb_files)
    distill_stat = distill_experience_memory(
        exp_file,
        backlog_path=backlog_file,
        apply=apply_distill,
        backup=True,
    )

    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "logs": logs_stat,
        "backlog": backlog_stat,
        "memory_health": mem_stat,
        "review_feedback": fb_stat,
        "distill": distill_stat,
    }

    lines = [
        f"# WoW Classic 自学习与运行经验总结 ({report['generated_at']})",
        "",
        "## 1. 实机日志遥测汇总",
        f"- 日志文件：`{len(logs_stat['files'])}` 个，共 `{logs_stat['total_lines']}` 行，`{logs_stat['steps']}` 步",
        f"- 最高等级：`Lv.{logs_stat['max_level']}` | 最高击杀：`{logs_stat['max_kills']}` | 最高死亡：`{logs_stat['max_deaths']}`",
        f"- VLM 复用率：`{logs_stat['vlm_recall_rate'] * 100:.1f}%` "
        f"(scout={logs_stat['learning_events'].get('vlm_scout', 0)}, "
        f"recall={logs_stat['learning_events'].get('vlm_recall', 0)}, "
        f"skip={logs_stat['learning_events'].get('vlm_skip', 0)})",
        f"- 迁移/习惯事件：`{ {k: v for k, v in logs_stat['learning_events'].items() if k not in ('vlm_scout', 'vlm_recall', 'vlm_skip')} }`",
        "",
        "### 高频卡顿热点 (25 yd 聚类)",
    ]
    if logs_stat["stuck_hotspots"]:
        for h in logs_stat["stuck_hotspots"]:
            lbls = ", ".join(f"{k}:{v}" for k, v in h["top_labels"])
            lines.append(f"- Zone `{h['zone']}` `({h['x']}, {h['y']})` — `{h['count']}` 次 ({lbls})")
    else:
        lines.append("- 无显著卡顿热点")

    lines.extend(
        [
            "",
            "## 2. 进化工单库 (`wow-evolution-backlog.jsonl`)",
            f"- 工单总数：`{backlog_stat['total']}` | 验证成功：`{backlog_stat['wins']}` | 失败：`{backlog_stat['fails']}` | 胜率：`{backlog_stat['win_rate'] * 100:.1f}%`",
        ]
    )
    if backlog_stat["by_policy"]:
        lines.append("| 异常类型 | 策略 | 场景 | 胜 | 负 | 胜率 |")
        lines.append("|---|---|---|---:|---:|---:|")
        for r in backlog_stat["by_policy"][:10]:
            lines.append(
                f"| `{r['anomaly']}` | `{r['policy']}` | `{r['situation']}` | {r['wins']} | {r['fails']} | {r['win_rate']*100:.0f}% |"
            )

    lines.extend(["", "## 3. 持久化记忆体检"])
    ex = mem_stat["experiences"]
    if ex.get("exists"):
        lines.append(
            f"- **ExperienceMemory** (v{ex['version']}): `{ex['recipes']}` 条方案（0胜僵尸 `{ex['zero_win_recipes']}` 条，"
            f"旧单调时钟 `{ex['monotonic_timestamps']}` 条），胜率 `{ex['win_rate']*100:.1f}%`，"
            f"detours=`{ex['detours']}` / habits=`{ex['habits']}` / policies=`{ex['policies']}` / local_failures=`{ex['local_failures']}`"
        )
    vm = mem_stat["vision_memory"]
    if vm.get("exists"):
        lines.append(
            f"- **VisualSceneMemory** (v{vm['version']}): `{vm['scenes']}` 场景（新胜={vm['scene_wins']} / 旧胜={vm['scene_legacy_wins']} / "
            f"旧单调时钟={vm['monotonic_timestamps']} / 无区号={vm['untagged_zone_scenes']}），`{vm['mobs']}` 怪物（规避={vm['avoid_mobs']}）"
        )
    ob = mem_stat["obstacles"]
    if ob.get("exists"):
        lines.append(
            f"- **LocalOccupancyGrid** (v{ob['version']}): `{ob['zone_count']}` 区域，"
            f"blocked=`{ob['blocked']}` / edges=`{ob['blocked_edges']}` / free=`{ob['free']}` / meta=`{ob['extra_meta_keys']}`"
        )

    lines.extend(
        [
            "",
            "## 4. 人工审核反馈汇总",
            f"- 审核条目：`{fb_stat['reviewed_items']}` | 状态分布：`{fb_stat['statuses']}`",
            f"- 高频修复标签：`{fb_stat['top_tags'][:8]}`",
            "",
            "## 5. 离线经验蒸馏结果" + ("（已落盘）" if apply_distill else "（演练预览，加 `--apply` 生效）"),
            f"- 方案数：`{distill_stat.get('before_recipes', 0)}` -> `{distill_stat.get('after_recipes', 0)}` "
            f"(同点0胜去重 `{distill_stat.get('deduped_same_site_losers', 0)}` 条，过期/超限清理 `{distill_stat.get('pruned_ttl_or_cap', 0)}` 条)",
            f"- PolicyMemory 跨点策略样本：`{distill_stat.get('before_policies', 0)}` -> `{distill_stat.get('after_policies', 0)}` "
            f"(从工单库回灌 `{distill_stat.get('promoted_from_backlog', 0)}` 条)",
            "",
        ]
    )

    md = "\n".join(lines)
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        tmp = op.with_name(op.name + ".tmp")
        tmp.write_text(md, encoding="utf-8")
        os.replace(tmp, op)
    return report, md
