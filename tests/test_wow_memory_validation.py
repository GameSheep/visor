"""Evidence required before changing an old navigation or combat habit."""
from dataclasses import replace
import json

import numpy as np
import pytest

from tests.test_wow_repair_camp import camp
from visor.games.wow_classic.experience_coach import (
    ExperienceMemory, ExperienceRecipe, ProgressAnomaly, VisualObjective,
)
from visor.games.wow_classic.local_map import LocalOccupancyGrid
from visor.games.wow_classic.visual_memory import VisualSceneMemory, VisualFingerprint


def fingerprint(i=0):
    a = np.eye(3,dtype=np.float32)[i]
    return VisualFingerprint(a,a,a)


def test_legacy_collisions_split_without_losing_pixels_or_reusing_ids(tmp_path):
    path = tmp_path/"vision.json"
    path.write_text(json.dumps(dict(
        version=1,
        scenes=[dict(entry_id="sc_570",wins=9,fp_data=fingerprint(i).to_compact()) for i in (0,1)],
        mobs=[dict(mob_id="mob_182",fp_data=fingerprint(i).to_compact()) for i in (0,1)])))
    mem=VisualSceneMemory(path)
    assert len(mem._scene_fps)==len(mem._mob_fps)==2
    assert all(e.legacy_wins==9 and e.wins==0 for e in mem.scenes)
    a,b=mem.scenes
    assert mem.match_scene(fingerprint(0),mode="grind")[0] is a
    assert mem.match_scene(fingerprint(1),mode="grind")[0] is b
    mem.record_scene_outcome(a.entry_id,success=False)
    assert mem.scenes==[b]
    high=mem._seq
    mem.save()
    again=VisualSceneMemory(path)
    assert again.scenes==[b] and again._next_id("sc")==f"sc_{high+1}"


def trial():
    bot,snap,_=camp()
    mem=bot.visual_memory=VisualSceneMemory()
    ent=mem.remember_scene(fingerprint(),mode="quest",kind="avoid_terrain",rel_deg=0,
                           heading_deg=90,dist_yd=20,priority=70,description="east")
    obj=VisualObjective("east","avoid_terrain","east","opencv_memory",36.4,68.25,90,20)
    bot.vision_detour_heading=90
    bot._begin_scene_trial(ent.entry_id,obj,snap,0)
    return bot,snap,ent


@pytest.mark.parametrize("walking,dx,expected",[
    (False,0,"unknown"), (True,0,"failed"), (True,.05,"verified"),
    (True,-.05,"unknown"), (False,.05,"unknown"), (True,1.,"unknown")])
def test_only_measured_forward_progress_counts(walking,dx,expected):
    bot,snap,ent=trial()
    bot.w_held=walking
    for t in range(1,6):
        bot._observe_scene_trial(replace(snap,x=snap.x+t*dx),t)
    assert ent.wins==int(expected=="verified")
    assert ent.fails==int(expected=="failed")
    assert not bot.active_scene_mem_id
    bot._record_scene_mem_failure(5)
    assert ent.fails==int(expected=="failed")


def test_interruption_and_different_goal_do_not_reward_prior_scene():
    bot,snap,ent=trial()
    bot.w_held=True
    bot._observe_scene_trial(replace(snap,combat=True),1)
    bot._observe_scene_trial(replace(snap,x=snap.x+.2),3)
    assert not bot.active_scene_mem_id and ent.wins==ent.fails==0


def test_only_directed_crossing_is_forgotten_and_survives_restart(tmp_path):
    grid=LocalOccupancyGrid()
    edge=(10,10,11,10)
    rev=(11,10,10,10)
    grid.blocked_edges={edge:10,rev:20}
    a,b=grid.to_map(10,10),grid.to_map(11,10)
    grid.observe_crossing(*a,0,walking=True)
    grid.observe_crossing(*b,.55,walking=True)
    assert grid.observe_crossing(*b,.7,walking=True)==edge
    grid.save(tmp_path/"map.json")
    assert LocalOccupancyGrid.load(tmp_path/"map.json").blocked_edges=={rev:20}


@pytest.mark.parametrize("case",["detour","gap","jitter","teleport","release"])
def test_unverified_edges_survive(case):
    grid=LocalOccupancyGrid()
    edge=(10,10,11,10)
    grid.blocked_edges[edge]=1
    a,b=grid.to_map(10,10),grid.to_map(11,10)
    if case=="jitter":
        mid=(a[0]+b[0])/2
        a,b=(mid-.005,a[1]),(mid+.005,a[1])
    grid.observe_crossing(*a,0,walking=True)
    if case=="detour":
        grid.observe_crossing(*grid.to_map(10,11),.4,walking=True)
    t={"gap":1.1,"teleport":.01,"detour":.95}.get(case,.55)
    grid.observe_crossing(*b,t,walking=case!="release")
    grid.observe_crossing(*b,t+.1,walking=True)
    assert edge in grid.blocked_edges


def test_failed_astar_cannot_erase_unrelated_map_history():
    grid=LocalOccupancyGrid()
    grid.blocked={(3,3):1,(9,9):2}
    grid.blocked_edges={(10,10,11,10):3}
    grid.plan(31,66,35,68,max_expansions=0)
    assert grid.blocked=={(3,3):1,(9,9):2}
    assert grid.blocked_edges=={(10,10,11,10):3} and not grid.dirty


def test_single_bad_position_or_interrupted_capture_cannot_clear_wall():
    grid=LocalOccupancyGrid()
    wall=(10,10)
    grid.blocked[wall]=1
    xy=grid.to_map(*wall)
    assert not grid.observe_position(*xy,1,valid=True)
    grid.observe_position(*xy,1.1,valid=False)
    assert not grid.observe_position(*xy,1.2,valid=True)
    assert not grid.observe_position(*xy,5,valid=True)
    assert wall in grid.blocked
    assert grid.observe_position(*xy,5.3,valid=True)==wall
    assert wall not in grid.blocked


def test_many_old_wins_do_not_override_repeated_new_failures(tmp_path):
    mem=ExperienceMemory(tmp_path/"exp.json")
    rec=ExperienceRecipe("r",42,"SMALL_AREA_STUCK",31,66,10,"clear_and_unstuck",{},"old",wins=30)
    anomaly=ProgressAnomaly(rec.anomaly_kind,42,31,66,6,0,1,0,[],"",5)
    mem.record_outcome(rec,succeeded=False,now=1)
    assert mem.lookup(anomaly) is rec
    mem.record_outcome(rec,succeeded=False,now=2)
    assert ExperienceMemory(mem.path).lookup(anomaly) is None


def test_new_combat_data_can_correct_old_danger_label():
    mem=VisualSceneMemory()
    fp=fingerprint()
    m=mem.remember_mob(fp,died=True)
    assert m.combat_style=="avoid"
    mem.remember_mob(fp,combat_style="melee")
    assert m.combat_style=="avoid"
    for loss in (20,10,15):
        mem.remember_mob(fp,killed=True,hp_loss=loss)
    assert m.avg_hp_loss==15 and m.combat_style=="cautious"
    for _ in range(2):
        mem.remember_mob(fp,killed=True,hp_loss=12)
    assert m.combat_style=="melee"
