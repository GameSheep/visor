"""Failures isolated in the Dec 11–13 operational logs."""
from dataclasses import replace
from datetime import date
import json

from scripts.wow_bot import _JsonlLog
from scripts.wow_log_audit import audit
from tools.wow_run_report import load_sessions
from tests.test_wow_ghost_recovery import ghost
from tests.test_wow_repair_camp import camp, plate
from visor.games.wow_classic.quest_navigation import GhostProgress


def test_one_missing_neighbour_preserves_strafe_direction_and_progress():
    bot,snap,frame = camp()
    target = replace(snap,target_attackable=True,target_is_quest=True)
    bars = [plate(760),plate(850)]
    bot._plate_list = lambda *_: bars
    bot._heading = lambda *_: 0
    bot.step(target,frame,1)
    assert bot.step(target,frame,1.3).commands[-1].key == "Q"
    moved = replace(target,x=target.x-.04)
    bars.pop()
    assert not bot.step(moved,frame,1.8).commands
    bars.append(plate(850))
    assert bot.step(moved,frame,2.1).commands[-1].key == "Q"
    assert bot.camp.flank.distance > 1
    bars[:] = [plate(640)]
    assert not bot.step(moved,frame,2.6).commands
    assert bot.step(moved,frame,2.9).commands[-1].key == "W"


def test_persistent_pack_checks_opposite_view_before_more_strafing():
    bot,snap,frame = camp()
    bot._plate_list = lambda *_: [plate(530),plate(600)]
    bot._heading = lambda *_: 0
    bot.step(snap,frame,1)
    bot.camp.flank.distance = 7.5
    assert bot.step(snap,frame,2).commands[-1].key == "RIGHT"
    assert bot.step(snap,frame,3).commands[-1].key == "LEFT"


def test_unchanged_highlight_waits_then_repositions_after_three_turns():
    bot,snap,frame = camp()
    target = replace(snap,target_attackable=True,target_is_quest=True)
    bot._plate_list = lambda *_: [plate(910)]
    bot._heading = lambda *_: 0
    for t in (1,2,3):
        assert bot.step(target,frame,t).commands[-1].key == "RIGHT"
        assert not bot.step(target,frame,t+.45).commands
    step = bot.step(target,frame,4)
    assert not any(c.key in ("W","RIGHT","LEFT") for c in step.commands)
    assert any(e["event"]=="camp_abort" and e["aim_stalled"] and e["aim_turns"]==3
               for e in bot.vision_events)
    assert bot.step(target,frame,4.3).commands[-1].key=="Q"


def test_improving_highlight_does_not_wait_for_timeout():
    bot,snap,frame = camp()
    target = replace(snap,target_attackable=True,target_is_quest=True)
    bars = [plate(1020)]
    bot._plate_list = lambda *_: bars
    assert bot.step(target,frame,1).commands[-1].key == "RIGHT"
    bars[:] = [plate(805)]
    assert bot.step(target,frame,1.5).commands[-1].key == "RIGHT"
    bars[:] = [plate(660)]
    assert bot.step(target,frame,2).commands[-1].key == "W"
    assert bot.camp.aim_turns == 0


def test_melee_with_previous_range_error_does_not_walk_through_target():
    bot,snap,frame = camp()
    target = replace(snap,target_attackable=True,target_is_quest=True,target_in_melee=True)
    bot._plate_list = lambda *_: [plate(640)]
    for t in (1,1.6,2.4):
        assert not bot.step(replace(target,err_range=True),frame,t).commands
    assert bot.step(target,frame,2.7).state=="ENGAGE"
    assert not bot.camp.steps


def test_los_before_first_step_has_bounded_wait_and_no_blind_turn():
    bot,snap,frame = camp()
    target = replace(snap,target_attackable=True,target_is_quest=True,err_los=True)
    bot._plate_list = lambda *_: [plate(900)]
    assert not bot.step(target,frame,1).commands
    assert not bot.step(target,frame,2.5).commands
    assert not any(c.key for c in bot.step(target,frame,3).commands)
    assert any(e["event"]=="camp_abort" and e["conflict"] for e in bot.vision_events)
    assert bot.step(target,frame,3.3).commands[-1].key in ("Q","E")


def test_rotation_reassembles_all_steps_and_counts_bad_records(tmp_path):
    path = tmp_path/"wow-bot.jsonl"
    log = _JsonlLog(path, max_mb=.000001)
    try:
        for step in range(1, 6):
            log.step_id = step
            log.write(event="step", cmds=[dict(key="TAB")])
    finally:
        log.close()
    path.write_bytes(b'{"truncated"')
    day = date.today()
    report = audit(tmp_path,day,day)
    item = report["sessions"][log.run_id]
    assert (item["steps"],item["first_step"],item["last_step"],item["tabs"]) == (5,1,5,5)
    assert report["invalid"] == {str(path):1}
    lines = [json.loads(p.read_text("utf8")) for p in (tmp_path/"archive").iterdir()]
    assert sorted(r["step_id"] for r in lines) == [1,2,3,4]
    assert [r["step_id"] for r in load_sessions(path)[0]] == [1,2,3,4,5]


def test_unknown_item_stays_anchored_and_switches_to_mapped_objective():
    bot, snap, frame = camp()
    snap = replace(snap, quest_key=87, quest_remaining=1, any_quest_complete=True,
                   target_attackable=False, target_is_quest=False)
    bot.step(snap,frame,1)
    assert bot.unmapped_key == (snap.zone_hash,87,1)
    bot.step(replace(snap,x=38.25),frame,3)
    assert bot.quest_route[-1].tag == "objective_probe"
    assert (bot.quest_route[-1].x,bot.quest_route[-1].y) == (snap.x,snap.y)
    attack = replace(snap, combat=True, target_attackable=True, target_on_me=True, target_in_melee=True)
    assert bot.step(attack,frame,4).state=="COMBAT"
    # A transient selection on leaving combat must not redirect the probe.
    bot.step(replace(snap,quest_key=57),frame,12)
    assert bot.plan_key == 87 and bot.work_order is None
    assert bot.quest_state.waiting == "changed_task"
    # Once the log actually shrinks and the new identity is stable, retire
    # the old probe and route to the mapped objective as before.
    changed = replace(snap, quest_key=57, quest_count=snap.quest_count-1)
    bot.step(changed, frame, 13)
    assert bot.plan_key == 87
    bot.step(changed, frame, 14)
    assert bot.quest_state.resume["result"] == "replaced"
    assert bot.field_type=="messenger"
    assert not any(n.tag=="objective_probe" for n in bot.quest_route)


def test_unknown_item_does_not_let_identical_scenery_extend_deadline():
    bot, snap, frame = camp()
    snap = replace(snap, quest_key=87, quest_remaining=1, target_is_quest=False)
    bot.step(snap,frame,1)
    bot.step(snap,frame,47)
    assert bot.quest_route[-1].tag=="objective_probe"
    pos = bot.quest_route[-1]
    bot.step(snap,frame,72)
    assert bot.quest_spawn_cooling[bot._quest_cell(pos.x,pos.y)]>72
    bot.step(snap,frame,73)
    assert bot.quest_route[-1]!=pos


def test_arren_return_gate_preserves_delivery_and_rejoins_from_west():
    bot, snap, frame = camp()
    snap = replace(snap, x=36.09,y=68.52, turnin_code=6, quest_remaining=0)
    bot.step(snap,frame,1)
    assert bot.quest_route[-1].tag=="npc_arren"
    assert any(n.tag=="east_gate" and n.x==33.28 for n in bot.quest_route)
    bot.quest_route = bot.quest_route[-1:]
    north = replace(snap,x=32.63,y=65.35)
    bot.step(north,frame,3)
    bot.quest_travel.attempts = 2
    bot.step(north,frame,17)
    assert bot.quest_route[0].tag=="arren_return"
    assert bot.quest_route[-1].tag=="npc_arren"
    assert (31.82,65.18) in [(n.x,n.y) for n in bot.quest_route]


def test_ghost_route_timeout_retries_twice_then_waits_for_new_evidence():
    bot,snap,frame=ghost()
    events=[]
    for t in range(1,245):
        result=bot.step(snap,frame,t)
        events.extend(e["event"] for e in bot.vision_events)
    assert events.count("corpse_replan")==2
    assert not result.commands and bot.ghost_progress.paused
    bot.step(replace(snap,corpse_x=27.4),frame,246)
    assert not bot.ghost_progress.paused and bot.quest_route[-1].x==27.4


def test_ghost_replan_checks_other_side_first():
    a,b=GhostProgress(0,0),GhostProgress(0,0,reverse=True)
    for progress in (a,b):
        progress.aim((32,65),(33,65),0)
    assert a.aim((32,65),(33,65),9)[1]>65>b.aim((32,65),(33,65),9)[1]


def test_facing_error_uses_highlight_and_never_steps_into_the_wrong_direction():
    bot,snap,frame=camp()
    bot._plate_list=lambda *_:[dict(plate(900,140),dim=True),plate(340)]
    target=replace(snap,target_is_quest=True,target_attackable=True,err_facing=True)
    step=bot._handle_engage(target,frame,1,1280,960)
    assert [c.key for c in step.commands]==["LEFT"]


def test_separate_range_errors_rearm_once_and_keep_selection():
    bot, snap, frame = camp()
    bot._plate_list = lambda *_: [plate(640)]
    target = replace(snap, target_attackable=True, target_is_quest=True, target_in_melee=True,
                     strike_seq=7)
    assert bot.step(target,frame,1).state == "ENGAGE"
    far = replace(target,target_in_melee=False,err_range=True,strike_seq=0)
    assert bot.step(far,frame,1.7).commands[-1].hold_ms==100
    assert bot.camp.received
    assert not bot.step(far,frame,2.2).commands
    assert bot.step(replace(target,x=35.87,strike_seq=0),frame,3).state=="ENGAGE"
    assert bot.step(replace(far,x=35.87),frame,3.8).commands[-1].key=="W"
    assert not bot.step(far,frame,4.4).commands
    assert bot.camp.corrections==2
    assert bot.step(replace(target,x=35.89),frame,5.5).state=="ENGAGE"
    assert bot.step(target,frame,8).state=="SCAN"
    assert any(e["event"]=="camp_abort" and e["received"] for e in bot.vision_events)


def test_nonvision_ghost_does_not_click_at_33_yards():
    from visor.games.wow_classic.lamp_state import CommandCell
    from tests.test_wow_ghost_recovery import clicked
    bot, snap, frame = ghost()
    bot.vision_first=False
    snap=replace(snap,x=29.06,y=65.03,corpse_x=28.33,corpse_y=64.96)
    step=bot.step(snap,frame,1)
    assert step.state=="CORPSE_RUN" and not clicked(step,snap,CommandCell.RELEASE_OR_REZ)
    assert clicked(bot.step(replace(snap,x=28.7),frame,3),snap,CommandCell.RELEASE_OR_REZ)


def test_rotation_only_expires_old_automatic_segments(tmp_path):
    import time
    archive = tmp_path/"archive"
    archive.mkdir()
    old = archive/f"wow-bot.jsonl.{time.time_ns()-8*86400*10**9}"
    export = archive/"wow-bot.jsonl.manual"
    recent = archive/f"wow-bot.jsonl.{time.time_ns()-3*86400*10**9}"
    for p in (old,export,recent):
        p.write_text("{}")
    log = _JsonlLog(tmp_path/"wow-bot.jsonl", max_mb=.000001)
    try:
        log.write(event="step")
    finally:
        log.close()
    assert not old.exists() and export.exists() and recent.exists()


def test_read_across_reattachment_and_truncated_first_session(tmp_path):
    log = tmp_path/"wow-bot.jsonl"
    def part(path, rows):
        path.write_text("".join(json.dumps(dict(run_id=k,step_id=i,event=e))+"\n"
                                for k,i,e in rows))
    part(log.with_suffix(".jsonl.1"),[("one",88,"step"),("two",1,"step")])
    part(log,[("two",2,"attach"),("two",3,"step")])
    sessions = load_sessions(log,all_runs=True)
    assert [len(r) for r in sessions] == [1,3]
    assert load_sessions(log)[-1]==sessions[-1]


def test_disengagement_cannot_teach_a_fake_kill(monkeypatch):
    from unittest.mock import Mock
    bot, snap, frame = camp()
    remember = Mock()
    monkeypatch.setattr(bot.visual_memory, "remember_mob", remember)
    first = replace(snap,combat=True,target_on_me=True,target_in_melee=True,
                    target_attackable=True,combat_credits=10)
    bot.step(first,frame,1)
    bot.combat_target_fp = (1,2,3)
    bot.step(replace(snap,combat_credits=10),frame,3)
    remember.assert_not_called()
    assert bot.last_kill_seen_at==0
    bot.step(first,frame,7)
    bot.combat_target_fp = (1,2,3)
    bot.step(replace(snap,combat_credits=11),frame,10)
    assert remember.call_count==1 and remember.call_args.kwargs["killed"]
    assert bot.last_kill_seen_at==10


def test_chapel_stairs_cannot_be_shortcut_by_visible_marker(monkeypatch):
    from pathlib import Path
    from visor.games.wow_classic.clean_bot import CleanBot
    from visor.games.wow_classic.nav_graph import NavGraph
    _, snap, frame = camp()
    graph = NavGraph.load(Path(__file__).resolve().parents[1]/"profiles/wow-map/tirisfal.json")
    bot = CleanBot(graph,mode="quest")
    bot.setup_done=True
    snap = replace(snap,x=31.50,y=66.23,turnin_code=2,any_quest_complete=True)
    monkeypatch.setattr(bot,"_visible_quest_markers",lambda *_: [object()])
    monkeypatch.setattr(bot,"_heading",lambda *_: 273)
    step=bot._handle_quest(snap,frame,3,1280,960)
    assert [c.key for c in step.commands]==["SPACE","W"]
    assert not bot.w_held


def test_missing_strip_immediately_releases_walk_once():
    from scripts.wow_bot import _pause_for_lost_strip
    from unittest.mock import Mock
    bot,_,_ = camp()
    bot.w_held=True
    emitted=[]
    log=Mock()
    _pause_for_lost_strip(bot,emitted.append,log,"strip_missing",1)
    _pause_for_lost_strip(bot,emitted.append,log,"v2_missing",2)
    assert not bot.w_held and [(c.op,c.key) for c in emitted]==[("key_up","W")]
    assert log.write.call_args.kwargs["stopped"]


def test_failed_release_is_not_reported_as_a_success():
    import pytest
    from scripts.wow_bot import _pause_for_lost_strip
    from unittest.mock import Mock
    bot,_,_=camp()
    bot.w_held=True
    log=Mock()
    with pytest.raises(RuntimeError):
        _pause_for_lost_strip(bot,lambda _: False,log,"v2_missing",1)
    assert bot.w_held and not log.write.called
