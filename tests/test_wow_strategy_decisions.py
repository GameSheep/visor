"""Cross-tick contracts for the live quest loop, including negative evidence."""
from dataclasses import replace
import json
from random import Random

import pytest

from tests.test_wow_repair_camp import camp
from visor.games.wow_classic.clean_bot import HUNT_SPOTS
from visor.games.wow_classic.field_yield import FieldYield, Sample
from visor.games.wow_classic.quest_strategy import rank, RotationEvidence
from scripts.wow_yield_replay import replay


def scenario():
    bot,s,frame = camp()
    s = replace(s,quest_count=3,quest_remaining=2,alternate_key=69,turnin_code=0,
                combat_credits=1,any_quest_complete=False,target_attackable=False)
    bot.step(s,frame,1)
    bot.step(s,frame,2)
    return bot,s,frame


def stalled():
    bot,s,frame = scenario()
    bot.yields.clock = 200
    for i in range(len(HUNT_SPOTS["scarlet"])):
        bot.yields.samples[bot.yields.key(s,"scarlet",i)] = Sample(seconds=1000,deaths=4)
    return bot,s,frame


@pytest.mark.parametrize("next_key,remaining",[(9,0),(0,0),(69,7)])
def test_completion_is_credited_once_before_plan_change(next_key,remaining):
    bot,s,frame = scenario()
    key = bot.yields.key(s,"scarlet",bot.field_index)
    done = replace(s,quest_key=next_key,quest_remaining=remaining,turnin_code=6,any_quest_complete=True)
    for t in (3,4,5):
        bot.step(done,frame,t)
    assert bot.quest_phase=="turnin"
    assert bot.yields.samples[key].progress==1
    assert sum(v.progress for v in bot.yields.samples.values())==1


def test_switch_cannot_steal_a_bundled_delivery():
    bot,s,frame = stalled()
    ready = replace(s,turnin_code=4,any_quest_complete=True)
    for t in (3,4,5):
        result = bot.step(ready,frame,t)
        assert bot.yields.pending is None
        assert not any(c.op=="mouse_click" and c.x==s.cell(29)[0] for c in result.commands)
    bot.step(ready,frame,94)
    assert bot.active_turnin==4 and bot.quest_phase=="turnin"


def test_delivery_cancels_pending_even_if_review_is_never_called():
    bot,s,frame = stalled()
    bot.step(s,frame,3)
    assert bot.yields.pending
    bot.step(replace(s,turnin_code=6,any_quest_complete=True,quest_remaining=0),frame,4)
    assert bot.yields.pending is None and bot.active_turnin==6


def test_unreachable_best_does_not_veto_real_switch():
    bot,s,frame = stalled()
    key = bot.yields.key(s,"scarlet",4)
    bot.yields.samples[key]=Sample(seconds=30,xp=20)
    bot.field_attempts.cool(HUNT_SPOTS["scarlet"][4],(s.x,s.y),2)
    result = bot.step(s,frame,3)
    assert bot.yields.pending and result.commands[-1].x==s.cell(29)[0]


def test_short_gap_preserves_patience_but_never_invents_a_local_success():
    bot,s,frame = stalled()
    bot.yields.dry_kills=2
    bot.interrupt_observation()
    bot.step(replace(s,alternate_key=0),frame,100)
    assert bot.yields.clock-bot.yields.objective_at>=199
    assert bot.yields.dry_kills==2
    bot.interrupt_observation()
    bot.step(replace(s,quest_remaining=1,xp_pct=s.xp_pct+5),frame,110)
    assert bot.yields.dry_kills==0
    assert not any(v.progress or v.xp for v in bot.yields.samples.values())


def test_unrelated_delivery_and_ocr_bounce_do_not_inflate_progress():
    bot,s,frame=scenario()
    for i,n in enumerate([1,2,1]):
        bot.step(replace(s,quest_remaining=n),frame,3+i)
    bot.step(replace(s,turnin_code=4,any_quest_complete=True,quest_key=0,quest_remaining=0),frame,6)
    assert sum(v.progress for v in bot.yields.samples.values())==1


def test_danger_does_not_reset_when_restarting_but_expires(tmp_path):
    p=FieldYield()
    path=tmp_path/"yield.json"
    p.danger(32560,(36,68),100,6,True)
    p.save(path,now=160,wall=10000)
    q=FieldYield()
    q.load(path,now=5,wall=10120)
    assert q.risk(32560,(36,68),5,6)==pytest.approx(.9)
    assert q.risk(32560,(36,68),1625,6)==0


def test_recorded_decision_replays_and_detects_a_changed_result():
    bot,s,frame = scenario()
    bot.yields.clock=100
    bot.yields.dry_kills=3
    step=bot.step(s,frame,3)
    assert step.state=="QUEST_REROUTE"
    row=json.loads(json.dumps(dict(run_id="offline",step_id=10,ts="2026-12-13 21:00:00",
        snap=s.to_summary(),state=step.state,diag=bot.last_diag,kills=0,deaths=0)))
    assert row["diag"]["rotation"]["result"]["index"]==bot.field_index
    report=replay([row])
    assert report["decisions_replayed"]==1 and not report["mismatches"]
    row["diag"]["rotation"]["result"]["index"]=0
    assert replay([row])["mismatches"]==[10]


def test_last_drop_changes_next_session_destination(tmp_path):
    bot,s,frame=scenario()
    first=bot.field_index
    bot.step(replace(s,quest_key=0,quest_remaining=0,turnin_code=6,any_quest_complete=True),frame,3)
    path=tmp_path/"yield.json"
    bot.yields.save(path)
    x,y=HUNT_SPOTS["scarlet"][1]
    for learned in (False,True):
        other,_,_=camp()
        if learned:
            other.yields.load(path)
        other.step(replace(s,x=x,y=y),frame,5)
        assert other.field_index==(first if learned else 1)


def test_old_log_cannot_report_success_without_executable_evidence():
    rows=[]
    for t in range(100):
        rows.append(dict(ts=f"2026-12-13 21:{t//60:02}:{t%60:02}",run_id="offline",
            step_id=t,kills=3 if t>=95 else 0,deaths=0,state="LOOT",
            snap=dict(v2=True,zone=32560,lvl=6,xp=30,x=37.7,y=65.49,q_key=57,q_rem=1)))
    report=replay(rows)
    assert not report["decisions_replayed"]
    assert report["legacy_checks"][0]["reason"]=="outside_field"


def test_switch_keeps_cooling_spots_excluded_when_returning():
    bot,s,frame=stalled()
    bot.field_attempts.cool(HUNT_SPOTS["scarlet"][0],(s.x,s.y),2)
    bot.step(s,frame,3)
    switched=replace(s,quest_key=69,alternate_key=9,objective_kill=True)
    bot.step(switched,frame,4)
    assert bot.yields.pending is None and bot.field_type=="skeleton"
    assert 0 not in bot._ranking(switched,"scarlet",4).scores
    bot.step(s,frame,5)
    assert bot.field_index!=0
    assert 0 in bot._ranking(s,"scarlet",93).scores


def test_last_kill_and_level_up_belong_to_prior_level():
    bot,s,frame = scenario()
    before=bot.yields.key(s,"scarlet",bot.field_index)
    bot.step(replace(s,level=s.level+1,xp_pct=0,quest_key=0,quest_remaining=0,
                     turnin_code=6,any_quest_complete=True),frame,3)
    assert bot.yields.samples[before].progress==1


def test_stale_delivery_pulse_cannot_repeat_a_credit():
    bot,s,frame=scenario()
    p=bot.yields
    for t,delivery in enumerate((6,0,6),3):
        p.observe(replace(s,turnin_code=delivery),"scarlet",0,"SCAN",t,[])
    assert sum(v.progress for v in p.samples.values())==1


def test_randomized_rotation_selects_highest_eligible_score_and_round_trips():
    rng=Random(204825)
    _,s,_=scenario()
    spots=HUNT_SPOTS["scarlet"]
    reasons=set()
    for _ in range(10000):
        p=FieldYield()
        p.clock=rng.randint(80,240)
        p.dry_kills=rng.randrange(2,7)
        idx=rng.randrange(5)
        x,y=spots[idx]
        snap=replace(s,x=x+rng.uniform(-.75,.75),y=y+rng.uniform(-.8,.8),
                     combat=rng.random()<.1,target_on_me=rng.random()<.1)
        blocked=[(spot,None,100) for spot in spots if rng.random()<.25]
        dense={j:100 for j in range(5) if rng.random()<.2}
        for _ in range(rng.randrange(4)):
            p.danger(s.zone_hash,rng.choice(spots),1,s.level,True)
        ranking=rank(p,snap,"scarlet",spots,10,blocked,dense)
        ev=RotationEvidence.capture(p,snap,"scarlet",spots,idx,10,ranking,None)
        decision=ev.decide()
        assert RotationEvidence(**json.loads(json.dumps(vars(ev)))).decide()==decision
        reasons.add(decision.reason)
        allowed=[i for i in range(5) if i!=idx and i not in dense
                 and (spots[i],None,100) not in blocked and ev.risks[i]<1.4]
        if p.clock<90 or p.dry_kills<3 or snap.combat or snap.target_on_me or ev.distances[idx]>30 or not allowed:
            assert decision.index is None
        else:
            assert decision.index in allowed
            assert ranking.scores[decision.index]==max(p.score(snap,"scarlet",i,spots[i],10) for i in allowed)
    assert reasons=={"rotate","not_due","target","outside_field","no_safe_alternative"}
