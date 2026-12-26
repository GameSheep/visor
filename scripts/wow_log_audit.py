"""Audit retained WoW sessions across rotations by local calendar date."""
import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from types import SimpleNamespace
import json
from pathlib import Path


def replay_step(bot, row):
    """Replay only the planner, using captured sensor fields. Never emit input."""
    s = row.get("snap") or {}
    if not s.get("v2") or s.get("ghost") or s.get("dead"):
        return "excluded"
    snap = SimpleNamespace(
        x=s.get("x"), y=s.get("y"), has_coords=bool(s.get("x") and s.get("y")),
        v2_ready=True, player_dead=False, player_ghost=False,
        zone_hash=s.get("zone"), level=s.get("lvl"), combat=s.get("combat"),
        quest_count=s.get("quests",0), quest_key=s.get("q_key"), quest_remaining=s.get("q_rem"),
        objective_kill=s.get("q_objective_kill"), objective_stage2=s.get("q_stage2"),
        quest_strip_present=s.get("q_rows"), quest_kill_pending=s.get("q_kill"),
        quest_incomplete=s.get("q_n"), quest_min_level=s.get("q_lvl"),
        any_quest_complete=s.get("qdone"), mission_code=s.get("mission"),
        turnin_code=s.get("turnin_code"),
    )
    bot._update_quest_plan(snap, datetime.fromisoformat(row["ts"]).timestamp())
    return f"{snap.quest_key}/{bot.quest_phase}/{bot.field_type}"


def audit(folder, start, end, *, replay=False):
    bots = {}
    if replay:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from visor.games.wow_classic.clean_bot import CleanBot
        from visor.games.wow_classic.nav_graph import NavGraph

    segments = sorted((folder / "archive").glob("wow-bot.jsonl.*"))
    segments += [folder/"wow-bot.jsonl.1", folder/"wow-bot.jsonl", folder/"wow-evolution-backlog.jsonl"]
    sessions = defaultdict(lambda: dict(events=Counter(), states=Counter(), reasons=Counter(),
                                        steps=0, tabs=0, skipped=0, bypass_no_gain=0, anomalies=[]))
    anomalies = defaultdict(Counter)
    invalid = Counter()
    files = {}
    for path in segments:
        if not path.is_file():
            continue
        files[str(path)] = 0
        with path.open("rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    day = date.fromisoformat(row["ts"][:10])
                except (ValueError, TypeError, KeyError):
                    invalid[str(path)] += 1
                    continue
                if not start <= day <= end:
                    continue
                files[str(path)] += 1
                if "anomaly" in row:
                    anomalies[day.isoformat()][row["anomaly"]] += 1
                    continue
                item = sessions[row.get("run_id","unknown")]
                event = row.get("event", "unknown")
                item["events"][event] += 1
                if event == "stop":
                    item["stop"] = {k:row.get(k) for k in ("ts","kills","deaths","reason")}
                if event == "input_result":
                    item["skipped"] += row.get("skipped",0)
                if event == "bypass_result" and row.get("gain_yd") is not None:
                    item["bypass_no_gain"] += int(row["gain_yd"] <= 0)
                if event == "quest_plan" and row.get("phase") == "objective" and not row.get("field"):
                    item["anomalies"].append(dict(step=row.get("step_id"), missing_field=row.get("key")))
                if event != "step":
                    continue
                if replay:
                    key = row.get("run_id","unknown")
                    if key not in bots:
                        bots[key] = CleanBot(NavGraph(),mode="quest",vision_first=True,target_level=10)
                    plan = replay_step(bots[key],row)
                    item.setdefault("planner_replay", Counter())[plan] += 1
                item["steps"] += 1
                item.setdefault("first_step",row.get("step_id"))
                item["last_step"] = row.get("step_id")
                item["states"][row.get("state","?")] += 1
                item["reasons"][row.get("reason","?")] += 1
                item["tabs"] += sum(c.get("key")=="TAB" for c in row.get("cmds",[]))
    for item in sessions.values():
        item["top_reasons"] = item.pop("reasons").most_common(8)
    return dict(start=str(start), end=str(end), files=files, invalid=invalid,
                sessions=sessions, anomalies=anomalies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--replay", action="store_true", help="只重放任务规划，不发送输入")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be positive")
    report = audit(args.logs, args.end-timedelta(days=args.days-1), args.end, replay=args.replay)
    result = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(result+"\n",encoding="utf-8")
    else:
        print(result)
