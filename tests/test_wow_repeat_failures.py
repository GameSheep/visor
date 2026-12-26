"""Failed actions should not regain permission by acquiring a fresh ID."""
from dataclasses import replace
import json

import numpy as np

from tests.test_wow_quest_navigation import scenario
from tests.test_wow_repair_camp import camp
from visor.games.wow_classic import clean_bot, failure_memory
from visor.games.wow_classic.clean_bot import NavNode
from visor.games.wow_classic.experience_coach import (
    ExperienceMemory, ExperienceRecipe, ProgressAnomaly, project_visual_objective,
)
from visor.games.wow_classic.indoor_slam import IndoorSlamPlan
from visor.games.wow_classic.quest_navigation import IndoorTrail, QuestTravel
from visor.games.wow_classic.visual_memory import VisualFingerprint, VisualSceneMemory
from visor.games.wow_classic.visual_obstacle import VisualCorridorScan


def proposal(s,uid):
    a=ProgressAnomaly("NO_XP_PROGRESS",s.zone_hash,s.x,s.y,s.level,s.xp_pct,s.quest_count,0,[],"",1)
    r=ExperienceRecipe(uid,s.zone_hash,a.kind,s.x,s.y,24,"macro_keys",
                       {"keys":[["E",580]]},"diagnosis "+uid)
    return r,a


def test_new_ids_after_restart_are_vetoed_and_verified_alternative_is_used(tmp_path):
    path=tmp_path/"actions.json"
    bot,s,frame=camp()
    bot.experiences=ExperienceMemory(path)
    r,a=proposal(s,"first")
    for n in range(2):
        r.recipe_id=str(n)
        bot.experiences=ExperienceMemory(path)
        res=bot._activate_experience_recipe(r,a,s,1,1280,960,replayed=False)
        assert any(c.key=="E" for c in res.commands)
        bot._verify_active_experience(replace(s,xp_pct=s.xp_pct+1),22)
        r,a=proposal(s,"new")
    bot.experiences=ExperienceMemory(path)
    res=bot._activate_experience_recipe(r,a,s,30,1280,960,replayed=False)
    assert not res.commands and bot.coach_active_recipe is None
    assert bot.vision_events[-1]["event"]=="recovery_veto"
    other=replace(r,recipe_id="other",plan_args={"keys":[["Q",580]]})
    bot.experiences.record_outcome(other,succeeded=True,now=40)
    res=bot._activate_experience_recipe(r,a,s,50,1280,960,replayed=False)
    assert [c.key for c in res.commands]==["Q"]
    bot._verify_active_experience(replace(s,quest_remaining=s.quest_remaining-1),71)
    assert other.wins==2


def test_repeated_failure_backoff_and_positive_reverification(tmp_path,monkeypatch):
    stamp=[10000.]
    monkeypatch.setattr(failure_memory.time,"time",lambda:stamp[0])
    _,s,_=camp()
    r,a=proposal(s,"new")
    path=tmp_path/"points.json"
    for i in range(2):
        mem=ExperienceMemory(path)
        mem.record_outcome(replace(r,recipe_id=str(i)),succeeded=False,now=i)
    mem=ExperienceMemory(path)
    assert mem.veto(r,a)
    assert not mem.veto(r,replace(a,x=a.x+1))
    assert not mem.veto(r,replace(a,zone_hash=99))
    stamp[0]+=301
    assert not mem.veto(r,a)
    mem.record_outcome(r,succeeded=False,now=302)
    stamp[0]+=301
    assert mem.veto(r,a)
    stamp[0]+=600
    assert not mem.veto(r,a)
    mem.record_outcome(replace(r,recipe_id="fresh"),succeeded=True,now=1203)
    assert not ExperienceMemory(path).failures.items


def test_old_duplicates_migrate_once_without_resetting_expiry(tmp_path):
    _,s,_=camp()
    path=tmp_path/"legacy.json"
    r,a=proposal(s,"new")
    path.write_text(json.dumps(dict(recipes=[replace(r,recipe_id=str(i),fails=1).to_dict()
                                             for i in range(3)])),encoding="utf-8")
    mem=ExperienceMemory(path)
    assert len(mem.recipes)==3 and mem.veto(r,a)
    mem.save()
    assert ExperienceMemory(path).veto(r,a).stamp==mem.veto(r,a).stamp


def test_waypoint_timeout_is_remembered_across_route_reset_and_restart(tmp_path):
    path=tmp_path/"exp.json"
    bot,s,frame=scenario()
    bot.experiences=ExperienceMemory(path)
    bot.step(s,frame,1)
    assert bot._quest_bypass(s,2,315,15,"vision")
    wp=bot.quest_travel.waypoint
    assert wp is not None
    bot._navigate_quest(s,frame,11,"test")
    assert any(e["event"]=="bypass_memory" for e in bot.vision_events)
    bot,s,frame=scenario()
    bot.experiences=ExperienceMemory(path)
    bot.quest_travel=QuestTravel(waypoint=wp)
    assert not bot._quest_bypass(s,12,320,15,"local")
    assert bot._quest_bypass(s,12,135,15,"local")
    bot.quest_travel=QuestTravel(waypoint=(wp[0]+1,wp[1]))
    assert bot._quest_bypass(s,12,320,15,"local")


def test_failed_spot_not_reselected_on_next_start(tmp_path):
    path=tmp_path/"exp.json"
    bot,s,frame=camp()
    bot.experiences=ExperienceMemory(path)
    bot.step(s,frame,1)
    old=bot.field_index
    bot._skip_hunt_spot(s,2,"blocked")
    other,s,frame=camp()
    other.experiences=ExperienceMemory(path)
    other.step(s,frame,3)
    assert other.field_index is not None and other.field_index!=old
    assert old not in other._ranking(s,"scarlet",3).scores


def test_wrong_direction_and_unrelated_xp_cannot_validate_a_quest_fix(tmp_path):
    bot,s,frame=camp()
    bot.experiences=ExperienceMemory(tmp_path/"exp.json")
    r,a=proposal(s,"wrong_turn")
    r.anomaly_kind=a.kind="SMALL_AREA_STUCK"
    bot._activate_experience_recipe(r,a,s,1,1280,960,replayed=False)
    bot._verify_active_experience(replace(s,x=s.x-1,xp_pct=s.xp_pct+1),22)
    assert r.wins==0 and r.fails==1


def test_duplicate_legacy_losses_do_not_erase_a_local_winner(tmp_path):
    _,s,_=camp()
    r,a=proposal(s,"win")
    path=tmp_path/"legacy.json"
    recipes=[replace(r,wins=3,verified_since_upgrade=True)]
    recipes.extend(replace(r,recipe_id=str(i),fails=1) for i in range(3))
    path.write_text(json.dumps(dict(recipes=[v.to_dict() for v in recipes])),encoding="utf-8")
    mem=ExperienceMemory(path)
    assert mem.lookup(a).recipe_id=="win"


def test_revalidated_bypass_clears_its_own_penalty(tmp_path,monkeypatch):
    stamp=[10000.]
    monkeypatch.setattr(failure_memory.time,"time",lambda:stamp[0])
    path=tmp_path/"exp.json"
    bot,s,frame=scenario()
    bot.experiences=ExperienceMemory(path)
    bot.step(s,frame,1)
    wp=bot.quest_travel.waypoint
    proposal=(s.x,s.y,359)
    bot._settle_bypass(s,bot.quest_travel,proposal,False,"collision")
    assert not bot._quest_bypass(s,2,2,10,"local")
    stamp[0]+=91
    assert bot._quest_bypass(s,100,2,10,"local")
    bot.quest_route=[NavNode(id=-1,x=wp[0],y=wp[1],tag="test_gate"),
                     NavNode(id=-2,x=wp[0]+1,y=wp[1],tag="test_end")]
    bot._navigate_quest(replace(s,x=wp[0],y=wp[1]),frame,101,"test")
    assert any(e.get("reason")=="waypoint_reached" for e in bot.vision_events)
    assert not ExperienceMemory(path).failures.find(s.zone_hash,bot._bypass_action(wp),(s.x,s.y),359)


def test_dropped_vlm_goal_evicts_scene_entry_and_blocks_immediate_recall(monkeypatch):
    bot, s, frame = scenario()
    bot.mode = "grind"
    bot.vision_first = True
    bot.visual_memory = VisualSceneMemory()
    fp = VisualFingerprint(
        np.eye(3, dtype=np.float32)[0],
        np.eye(3, dtype=np.float32)[0],
        np.eye(3, dtype=np.float32)[0],
    )
    monkeypatch.setattr(clean_bot, "compute_scene_fingerprint", lambda f: fp)
    ent = bot.visual_memory.remember_scene(
        fp, mode="grind", kind="road_explore", rel_deg=-35.0, dist_yd=25.0,
        priority=60, description="fence_trap", heading_deg=84.0, now=1.0,
    )
    ent.wins = 1  # matches real log step 7111 sc_187 (wins=1)
    obj = project_visual_objective(
        cur_x=s.x, cur_y=s.y, cur_heading_deg=84.0, rel_deg=-35.0, dist_yd=25.0,
        kind="road_explore", description="fence_trap", source="vlm", now=1.0,
        memory_entry_id=ent.entry_id, source_frame_fp=fp,
    )
    bot.set_visual_objective(obj, snap=s)
    # Trigger stuck_pocket_L2 at t=16s (well past the 5.5s scene_trial window!).
    bot.stuck_anchor_pos = (s.x, s.y)
    bot.stuck_last_seen_at = 15.0
    bot.stuck_active_s = 14.5
    bot.stuck_level_applied = 1
    cmds = []
    step = bot._stuck_guard(s, 84.0, None, 16.0, cmds, obj, motion=1.0, frame=None)
    assert step is not None and step.state == "STUCK_ESCAPE"
    assert bot.visual_objective is None
    assert any(e["event"] == "vlm_evict" and e["entry_id"] == ent.entry_id and e["evicted"]
               for e in bot.vision_events)
    assert not bot.visual_memory.scenes

    # Even if another scene still exists in memory, mid-escape ticks must NOT recall pre-escape views!
    ent2 = bot.visual_memory.remember_scene(
        fp, mode="grind", kind="road_explore", rel_deg=-20.0, dist_yd=25.0,
        priority=60, description="other_scene", heading_deg=84.0, now=16.0,
    )
    ent2.wins = 3
    bot.vision_events.clear()
    bot._trigger_vision_scout(frame, s, 84.0, 16.5, allow_vlm=False)
    assert bot.visual_objective is None
    assert not any(e["event"] == "vlm_recall" for e in bot.vision_events)


def test_visual_avoid_and_vision_detour_turn_same_direction_without_spin_fight(monkeypatch):
    bot, s, frame = scenario()
    bot.mode = "walk"
    bot.vision_first = True
    # Goal due east (90 deg), body currently facing 170 deg (already near goal+78=168 deg!)
    goal = project_visual_objective(
        cur_x=s.x, cur_y=s.y, cur_heading_deg=90.0, rel_deg=0.0, dist_yd=45.0,
        kind="road_explore", description="east", source="vlm", now=1.0,
    )
    bot.set_visual_objective(goal, snap=s)
    dead_scan = VisualCorridorScan(True, (.95,) * 9, .95, .92, .45, True, True, 7, 78.0, .45, 1.0, 0.0)
    monkeypatch.setattr(clean_bot, "scan_forward_corridor", lambda *a, **kw: dead_scan)
    heading = 170.0
    bot._heading = lambda f, t: heading

    st = bot._handle_vision_first(s, frame, 5.0, 1280, 960)
    assert st.state == "VISUAL_AVOID"
    turn_cmd = next(c for c in st.commands if c.key in ("LEFT", "RIGHT"))
    # Turn command direction MUST agree with angle_diff(cur_hdg, vision_detour_heading)!
    want_err = clean_bot.angle_diff_deg(heading, bot.vision_detour_heading)
    assert abs(want_err) >= 22.0
    assert (turn_cmd.key == "RIGHT") == (want_err > 0.0)
    # Apply the turn -> next VISION_DETOUR tick must NOT fight back in the opposite direction!
    sign = 1 if turn_cmd.key == "RIGHT" else -1
    heading = (heading + sign * turn_cmd.hold_ms * bot.turn_rate_dps / 1000.0) % 360.0
    remaining = clean_bot.angle_diff_deg(heading, bot.vision_detour_heading)
    assert abs(remaining) < abs(want_err)


def test_indoor_slam_turn_lock_stops_ping_pong_and_breaks_wall_spin(monkeypatch):
    bot, s, frame = scenario()
    bot.mode = "quest"
    bot.indoor_search = True
    wp = NavNode(id=-1, x=s.x + 1.0, y=s.y, kind="road", tag="outside")
    # Frontier alternates 135 <-> 315 based on heading, reproducing real log steps 2233..2254.
    def fake_update(*a, **kw):
        brg = 135.0 if heading < 20.0 or heading > 300.0 else 315.0
        return IndoorSlamPlan(active=True, occluded=False, target_bearing_deg=brg, target_kind="door_tip",
                              target_world=(0.0, 0.0), visited_count=100, unvisited_px=5,
                              dist_to_target_yd=12.0, px_per_yd=2.0, elapsed_ms=1.0)
    monkeypatch.setattr(bot.indoor_slam, "update", fake_update)
    monkeypatch.setattr(bot.indoor_slam, "hit_direction",
                        lambda x, y, h, now: abs(clean_bot.angle_diff_deg(h, 350.0)) < 30
                        or abs(clean_bot.angle_diff_deg(h, 57.0)) < 30)
    heading = 350.0
    keys = []
    for i in range(6):
        cmds = []
        st = bot._handle_indoor_door_exit(frame=frame, snap=s, wp=wp, cur_heading=heading,
                                          now=10.0 + i * 0.5, label="出门", cmds=cmds)
        assert st is not None and st.state == "INDOOR_SLAM"
        turn = next((c for c in st.commands if c.key in ("LEFT", "RIGHT")), None)
        if turn:
            keys.append(turn.key)
            heading = (heading + (1 if turn.key == "RIGHT" else -1) * turn.hold_ms * bot.turn_rate_dps / 1000.0) % 360.0
        if abs(clean_bot.angle_diff_deg(heading, 135.0)) <= 20.0:
            break
    # Must turn monotonically RIGHT to 135 deg in <= 3 steps instead of oscillating RIGHT/LEFT!
    assert keys and all(k == "RIGHT" for k in keys)
    assert abs(clean_bot.angle_diff_deg(heading, 135.0)) <= 25.0

    # If surrounded on all sides (wall_ahead always True), spin-breaker fires by the 5th turn!
    bot2, s2, frame2 = scenario()
    bot2.indoor_search = True
    monkeypatch.setattr(bot2.indoor_slam, "update",
                        lambda *a, **kw: IndoorSlamPlan(active=True, occluded=False, target_bearing_deg=180.0,
                                                        target_kind="door_tip", target_world=(0.0, 0.0),
                                                        visited_count=10, unvisited_px=2,
                                                        dist_to_target_yd=8.0, px_per_yd=2.0, elapsed_ms=1.0))
    monkeypatch.setattr(bot2.indoor_slam, "hit_direction", lambda *a, **kw: True)
    escaped = False
    for i in range(6):
        bot2.vision_events.clear()
        bot2._handle_indoor_door_exit(frame=frame2, snap=s2, wp=wp, cur_heading=0.0,
                                      now=20.0 + i * 0.5, label="出门", cmds=[])
        if any(e["event"] == "indoor_wall_escape" for e in bot2.vision_events):
            escaped = True
            break
    assert escaped


def test_camp_abort_stalled_repositions_then_skips_spot_and_records_failure(tmp_path, monkeypatch):
    bot, s, frame = camp()
    bot.experiences = ExperienceMemory(tmp_path / "exp.json")
    bot.step(s, frame, 1.0)
    old_idx = bot.field_index
    assert old_idx is not None
    plate = {"cx": 640, "cy": 400, "bw": 48, "bh": 8, "err": 2.0, "near": 0.4, "dim": False}
    monkeypatch.setattr(bot, "_plate_list", lambda f, t: [plate])
    s_live = replace(s, target_attackable=True, target_dead=False,
                     target_hp_pct=100, target_is_quest=True,
                     target_suitable=True, target_in_follow=True, target_in_melee=False)

    # 1st stalled approach (3 steps, 0 yd moved) -> repositions via flank instead of repeating same line.
    bot.camp.steps = 3
    bot.camp.approach_start = (s_live.x, s_live.y)
    bot.vision_events.clear()
    st1 = bot._camp_step(s_live, frame, 10.0, 2.0, "test")
    assert st1.state == "SCAN" and bot.camp.flank is not None
    assert bot.camp.stall_streak == 1
    assert any(e["event"] == "camp_abort" and e["stalled"] and e["stall_streak"] == 1
               for e in bot.vision_events)

    # 2nd consecutive stalled approach at the same spot -> cools spot, records FailureMemory, switches spot!
    bot.camp.flank = None
    bot.camp.blocked_until = 0.0
    bot.camp.steps = 3
    bot.camp.approach_start = (s_live.x, s_live.y)
    bot.vision_events.clear()
    st2 = bot._camp_step(s_live, frame, 15.0, 2.0, "test")
    assert st2.state == "QUEST_REROUTE"
    assert bot.field_index != old_idx
    assert any(e["event"] == "field_skip" for e in bot.vision_events)
    assert ExperienceMemory(tmp_path / "exp.json").failures.items


def test_indoor_trail_recall_prunes_legacy_closed_loops():
    from visor.games.wow_classic.local_map import LocalOccupancyGrid

    grid = LocalOccupancyGrid()
    trail = IndoorTrail(zone=32560)
    # Exact closed-loop structure seen in real log step 2238: starts and ends at (32.23, 66.25).
    loop_pts = [
        (32.23, 66.25), (32.28, 66.18), (32.38, 66.18), (32.45, 66.18),
        (32.38, 66.20), (32.31, 66.18), (32.38, 66.18), (32.33, 66.25),
        (32.31, 66.35), (32.23, 66.35), (32.23, 66.25), (32.23, 66.25),
    ]
    grid.exit_routes["32560:32.2:66.3"] = dict(zone=32560, points=loop_pts)
    assert trail.recall(grid, (32.26, 66.25)) == []

    # A valid route with a mid-room excursion compacts cleanly to the direct exit path.
    valid_pts = [(32.10, 66.25), (32.20, 66.25), (32.30, 66.35), (32.21, 66.25), (32.50, 66.25)]
    grid.exit_routes["32560:32.5:66.3"] = dict(zone=32560, points=valid_pts)
    recalled = trail.recall(grid, (32.11, 66.25))
    assert recalled == [(32.10, 66.25), (32.21, 66.25), (32.50, 66.25)]
