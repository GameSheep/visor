"""Replay field evidence from a retained session. No input and no persistent map writes."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from visor.games.wow_classic.field_yield import FieldYield
from visor.games.wow_classic.clean_bot import HUNT_SPOTS
from visor.games.wow_classic.quest_strategy import HUNT_KEYS, Ranking, RotationEvidence


def steps(folder, prefix):
    files=sorted((folder/"archive").glob("wow-bot.jsonl.*"))
    files.extend([folder/"wow-bot.jsonl.1",folder/"wow-bot.jsonl"])
    run=None
    last=-1
    for path in files:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if prefix not in line:
                    continue
                row=json.loads(line)
                if row.get("event")!="step" or not row.get("run_id","").startswith(prefix):
                    continue
                if run and run!=row["run_id"]:
                    raise ValueError("Multiple runs matched. Use a longer run ID.")
                run=row["run_id"]
                if row["step_id"]<=last:
                    raise ValueError("Overlapping or unordered logs")
                last=row["step_id"]
                yield row


def replay(rows):
    plan=FieldYield()
    previous=None
    deaths=[]
    last_alive=None
    dry=[]
    evaluated=set()
    checked=0
    mismatches=[]
    count=0
    for row in rows:
        count+=1
        s=row["snap"]
        t=datetime.fromisoformat(row["ts"]).timestamp()
        snap=SimpleNamespace(v2_ready=s.get("v2"),player_dead=s.get("dead"),player_ghost=s.get("ghost"),
            zone_hash=s.get("zone"),level=s.get("lvl"),xp_pct=s.get("xp"),quest_key=s.get("q_key"),
            objective_stage2=s.get("q_stage2"),quest_remaining=s.get("q_rem"),combat=s.get("combat"),
            x=s.get("x"),y=s.get("y"),turnin_code=s.get("turnin_code"),
            has_coords=bool(s.get("x") and s.get("y")),
            target_on_me=(row.get("sensors") or {}).get("target_on_me"),
            has_live_hostile_target=s.get("tgt_atk") and (s.get("tgt_hp") or 0)>0)
        events=[]
        if previous:
            kills=row["kills"]-previous["kills"]
            if kills>0:
                events.append(dict(event="combat_xp_kill",count=kills))
            if row["deaths"]>previous["deaths"] and last_alive:
                zone,pos,lv=last_alive
                plan.danger(zone,pos,t,lv,True)
                deaths.append(dict(step=row["step_id"],pos=pos,risk=round(plan.risk(zone,pos,t,lv),2)))
        if snap.v2_ready and not snap.player_dead and not snap.player_ghost and s.get("x") and s.get("y"):
            last_alive=snap.zone_hash,(s["x"],s["y"]),snap.level
        plan.observe(snap,None,None,(previous or row)["state"],t,events)
        trace=(row.get("diag") or {}).get("rotation")
        if trace:
            checked+=1
            result=RotationEvidence(**trace["inputs"]).decide()
            if vars(result)!=trace["result"] or (result.index is not None and row["state"]!="QUEST_REROUTE"):
                mismatches.append(row["step_id"])
            if result.index is not None:
                plan.dry_kills=0
                plan.next_rotation=t+90
        elif (plan.dry_kills>=3 and snap.quest_key and snap.quest_remaining
              and not snap.combat and not snap.player_dead and not snap.player_ghost):
            # Old captures lack the current exclusion set. A veto can still
            # be proven, but never manufacture a successful decision.
            field=HUNT_KEYS.get(snap.quest_key)
            if field=="young_spider" and snap.objective_stage2:
                field="night_spider"
            spots=HUNT_SPOTS.get(field,())
            route=(row.get("nav") or {}).get("route") or []
            index=next((i for i,p in enumerate(spots) if route and tuple(route[-1][1:])==p),None)
            busy=row["state"] if row["state"] in ("WAIT","REST","LOOT","DIALOG") else "missing_evidence"
            evidence=RotationEvidence.capture(plan,snap,field,spots,index,t,Ranking({},{}),busy)
            result=evidence.decide()
            stamp=(snap.quest_key,plan.objective_at,result.reason)
            if result.reason!="not_due" and stamp not in evaluated:
                evaluated.add(stamp)
                dry.append(dict(step=row["step_id"],quest=snap.quest_key,remaining=snap.quest_remaining,
                                state=row["state"],reason=result.reason,
                                nearest_yd=round(min(evidence.distances),1) if evidence.distances else None))
        previous=row
    if not count:
        raise ValueError("No matching steps")
    return dict(run=previous["run_id"],steps=count,observed_s=round(plan.clock,1),
                scan_s=round(plan.totals["SCAN"],1),corpse_run_s=round(plan.totals["CORPSE_RUN"],1),
                death_risk=deaths,legacy_checks=dry,decisions_replayed=checked,mismatches=mismatches)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_prefix")
    parser.add_argument("--logs",type=Path,default=ROOT/"logs")
    args=parser.parse_args()
    print(json.dumps(replay(steps(args.logs,args.run_prefix)),indent=2))
