"""Tests for high-priority, non-blocking async VLM spatial navigation (doorways, 1F scan, 2F/basement stairs)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from tests.test_wow_clean_bot import _draw_golden_bang, _draw_minimap_arrow
from tests.test_wow_leveler import _make_v2_frame
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.experience_coach import (
    QuestAccessMemory,
    QuestSpatialJournal,
    WoWLLMCoach,
    compose_vlm_image,
    project_visual_objective,
)
from visor.games.wow_classic.lamp_state import decode_lamp_frame
from visor.games.wow_classic.nav_graph import NavGraph
from scripts.wow_bot import _format_vision_event


def _silvermoon_turnin_frame(*, x: float = 48.99, y: float = 85.30, hdg: float = 231.0) -> np.ndarray:
    frame = _make_v2_frame(x=x, y=y, level=3, xp=47, quests=2, quest_complete=True)
    _draw_minimap_arrow(frame, hdg)
    return frame


def _silvermoon_turnin_snap(frame: np.ndarray, *, guide_x: float = 49.01, guide_y: float = 86.11):
    return replace(
        decode_lamp_frame(frame),
        zone_hash=54321,
        any_quest_complete=True,
        guide_x=guide_x,
        guide_y=guide_y,
        target_attackable=False,
    )


def _wait_scout_done(coach: WoWLLMCoach, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while coach.is_scout_busy() and time.monotonic() < deadline:
        time.sleep(0.01)


def test_async_vlm_never_freezes_bot_and_preempts_immediately_even_over_blocked_grid_and_heading_turn():
    """Reproduces the exact 2026-12-21 21:59 Silvermoon building bug:
    - While VLM is thinking in background, bot keeps running (NO QUEST_WAIT freeze!).
    - Even if the bot turns +75 deg locally while VLM thinks AND the doorway cell is marked
      blocked on the 2D obstacle grid, the moment VLM returns `enter_doorway (-40 deg)` the bot
      IMMEDIATELY preempts local detour and steers into the doorway!
    """
    started = threading.Event()
    release = threading.Event()
    calls: list[dict] = []

    def slow_vlm(ctx, frame):
        calls.append(ctx)
        started.set()
        release.wait(timeout=3.0)
        return {
            "found": True,
            "kind": "enter_doorway",
            "rel_deg": -40.0,
            "dist_yd": 14.0,
            "priority": 130,
            "is_indoor": False,
            "floor_hint": "outside",
            "hypothesis": "屋外贴白墙未见NPC，左侧有石阶与拱门入口，先进屋查看一楼",
            "description": "向左偏40度踏上石阶进入建筑拱门",
        }

    coach = WoWLLMCoach(api_key="", base_url="", scout_fn=slow_vlm, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach, mode="quest", vision_first=True)
    bot.setup_done = True

    f0 = _silvermoon_turnin_frame(x=48.99, y=85.30, hdg=231.0)
    s0 = _silvermoon_turnin_snap(f0)

    # Mark the projected doorway area as blocked on the 2D grid (what caused legacy `kept_quest_plan`!)
    bot.grid.mark_blocked_ahead(48.99, 85.30, 191.0)

    # Tick 1: approach begins; Tick 2 at t=3.0 (near target <=32yd with no 3D marker for >=1.8s)
    # dispatches VLM asynchronously WITHOUT stopping the bot!
    r1 = bot.step(s0, f0, now=1.0)
    assert r1.state == "QUEST_HUB"
    r2 = bot.step(s0, f0, now=3.0)
    assert started.wait(timeout=2.0), "Async quest VLM should dispatch early near hidden NPC!"
    assert r2.state != "QUEST_WAIT", f"Bot must keep running while VLM thinks, got {r2}"
    assert calls[0]["request_tag"] == "quest_nav"
    assert "spatial_journal" in calls[0]

    # While VLM is STILL thinking, bot keeps running (never freezes in "等待识别绕行方向"!)
    # AND even rotates +75 deg away (231 -> 306 deg)
    f_turned = _silvermoon_turnin_frame(x=48.96, y=85.32, hdg=306.0)
    s_turned = _silvermoon_turnin_snap(f_turned)
    r_mid = bot.step(s_turned, f_turned, now=4.0)
    assert "等待识别" not in r_mid.reason, f"Bot must NOT freeze waiting for VLM, got {r_mid}"
    r_mid2 = bot.step(s_turned, f_turned, now=4.3)
    assert r_mid2.state == "QUEST_HUB", f"Bot must stay actively steering while VLM thinks, got {r_mid2}"
    assert bot.coach.is_scout_busy()

    # Now VLM finishes! Even when the real live facing is still 306 deg (+75 deg off original 231 deg),
    # on the VERY NEXT tick the bot immediately adopts `enter_doorway` and turns LEFT toward the
    # world-anchored doorway bearing (~191 deg)!
    release.set()
    _wait_scout_done(coach)
    r_after = bot.step(s_turned, f_turned, now=6.0)
    assert bot.vlm_directive is not None
    assert bot.vlm_directive.kind == "enter_doorway"
    assert r_after.state == "VLM_DIRECTIVE"
    assert any(c.op == "key_tap" and c.key == "LEFT" for c in r_after.commands), f"got {r_after}"
    scout_evs = [e for e in bot.vision_events if e.get("event") == "vlm_scout"]
    assert scout_evs and scout_evs[-1]["action"] == "vlm_directive:enter_doorway"
    dir_evs = [e for e in bot.vision_events if e.get("event") == "vlm_directive_start"]
    assert dir_evs and "VLM高优指令接管" in _format_vision_event(dir_evs[-1])


def test_multi_floor_spatial_deduction_outside_to_door_to_1f_scan_to_2f_stairs_and_memory(tmp_path: Path):
    """End-to-end cognitive chain:
    1) Outside -> VLM orders `enter_doorway` -> bot walks through door.
    2) Inside 1F -> VLM orders `scan_interior` (2 steps) -> no yellow marker found ->
       `quest_journal` automatically marks `1F` checked and passes `checked_floors=['1F']` to VLM!
    3) VLM sees `1F` already checked -> deduces 2F -> orders `climb_stairs` ->
       bot climbs stairs -> 3D golden '?' appears -> bot immediately interacts AND saves
       the learned building-access path into `QuestAccessMemory` for next visit!
    """
    ctxs: list[dict] = []
    stage = {"n": 0}

    def multi_stage_vlm(ctx, frame):
        ctxs.append(ctx)
        stage["n"] += 1
        n = stage["n"]
        if n == 1:
            return {
                "found": True,
                "kind": "enter_doorway",
                "rel_deg": 0.0,
                "dist_yd": 8.0,
                "is_indoor": False,
                "floor_hint": "outside",
                "hypothesis": "屋外看不到NPC，正前方是大门，先进屋看一楼",
                "description": "直行进入大门",
            }
        if n == 2:
            return {
                "found": True,
                "kind": "scan_interior",
                "rel_deg": 0.0,
                "dist_yd": 6.0,
                "is_indoor": True,
                "floor_hint": "1F",
                "scan_dir": 1,
                "scan_steps": 2,
                "hypothesis": "已进入一楼大厅，环视四周寻找任务NPC或楼梯",
                "description": "原地向右环视一楼",
            }
        # Stage 3: VLM receives checked_floors containing "1F" -> deduces 2F stairs!
        return {
            "found": True,
            "kind": "climb_stairs",
            "rel_deg": 0.0,
            "dist_yd": 10.0,
            "is_indoor": True,
            "floor_hint": "2F_up",
            "hypothesis": "一楼已排查无NPC，推测在二楼，沿前方楼梯上二楼",
            "description": "直行上二楼楼梯",
        }

    coach = WoWLLMCoach(api_key="", base_url="", scout_fn=multi_stage_vlm, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach, mode="quest", vision_first=True)
    bot.quest_access_memory = QuestAccessMemory(path=tmp_path / "quest_access.json")
    bot.setup_done = True

    # 1) Outside: trigger VLM #1 (enter_doorway)
    f0 = _silvermoon_turnin_frame(x=49.00, y=85.30, hdg=180.0)
    s0 = _silvermoon_turnin_snap(f0)
    bot.step(s0, f0, now=1.0)
    bot.step(s0, f0, now=3.0)
    _wait_scout_done(coach)

    # Adopt enter_doorway & walk inside
    r_enter = bot.step(s0, f0, now=3.5)
    assert r_enter.state == "VLM_DIRECTIVE" and bot.vlm_directive.kind == "enter_doorway"
    assert any(c.op == "key_down" and c.key == "W" for c in r_enter.commands)

    # Arrive inside building (moved ~8.5 yd South) -> completes enter_doorway & fires VLM #2!
    f_in = _silvermoon_turnin_frame(x=49.00, y=85.56, hdg=180.0)
    s_in = _silvermoon_turnin_snap(f_in)
    bot.step(s_in, f_in, now=6.0)
    _wait_scout_done(coach)
    assert len(ctxs) == 2

    # 2) Adopt scan_interior (2 turns), find nothing -> automatically marks 1F checked & fires VLM #3!
    r_scan1 = bot.step(s_in, f_in, now=6.5)
    assert r_scan1.state == "VLM_DIRECTIVE" and bot.vlm_directive.kind == "scan_interior"
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in r_scan1.commands)
    r_scan2 = bot.step(s_in, f_in, now=7.5)
    assert r_scan2.state == "VLM_DIRECTIVE" and bot.vlm_directive.steps_done == 2
    # Next tick sees scan_steps_remaining == 0 -> records 1F checked & dispatches VLM #3!
    bot.step(s_in, f_in, now=8.6)
    _wait_scout_done(coach)
    assert len(ctxs) == 3
    sj3 = ctxs[2]["spatial_journal"]
    assert "1F" in sj3["checked_floors"], f"Expected 1F in checked_floors, got {sj3}"
    assert any("1F" in h for h in sj3["checked_history"])

    # 3) Adopt climb_stairs -> walk up -> golden marker appears on 2F -> instant interact & memory save!
    r_stairs = bot.step(s_in, f_in, now=9.2)
    assert r_stairs.state == "VLM_DIRECTIVE" and bot.vlm_directive.kind == "climb_stairs"

    f_2f = _silvermoon_turnin_frame(x=49.01, y=85.85, hdg=180.0)
    _draw_golden_bang(f_2f, 640, 320, height=34)
    s_2f = _silvermoon_turnin_snap(f_2f)
    r_npc = bot.step(s_2f, f_2f, now=10.5)
    assert r_npc.state == "QUEST_NPC", f"Spotting 3D marker during climb_stairs must interact, got {r_npc}"
    assert bot.vlm_directive is None

    # QuestAccessMemory MUST wait until the real quest dialog opens (snap.mode == 2), NOT raw glints!
    reloaded_pre = QuestAccessMemory(path=tmp_path / "quest_access.json")
    assert reloaded_pre.recall(54321, (49.01, 86.11)) is None

    s_dlg = replace(s_2f, mode=2, dialog_open=True)
    bot.step(s_dlg, f_2f, now=11.5)

    # Verify persistent building-access memory saved on real dialog open and recalled on future visits!
    reloaded = QuestAccessMemory(path=tmp_path / "quest_access.json")
    hint = reloaded.recall(54321, (49.01, 86.11))
    assert hint is not None
    assert hint["floor_hint"] == "2F_up"
    assert "enter_doorway" in hint["steps"] and "climb_stairs" in hint["steps"]
    assert hint["wins"] == 1


def test_vlm_available_never_freezes_30s_after_five_local_attempts():
    calls = {"n": 0}
    done = threading.Event()

    def replan_vlm(ctx, frame):
        calls["n"] += 1
        done.set()
        return {
            "found": True,
            "kind": "circle_building",
            "rel_deg": -75.0,
            "dist_yd": 15.0,
            "hypothesis": "连续改道受阻，绕去建筑左侧找正门",
            "description": "左转75度绕楼找大门",
        }

    coach = WoWLLMCoach(api_key="", base_url="", scout_fn=replan_vlm, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach, mode="quest", vision_first=True)
    bot.setup_done = True

    f = _silvermoon_turnin_frame(x=48.99, y=85.30, hdg=231.0)
    s = _silvermoon_turnin_snap(f)
    bot.step(s, f, now=1.0)
    bot.quest_travel.attempts = 5
    bot.quest_travel.progress_at = 1.0
    bot.quest_travel.replan_at = 1.0

    r = bot.step(s, f, now=15.0)
    assert bot.quest_retry_at == 0.0, "Must NEVER impose a 30s QUEST_WAIT freeze when VLM is available!"
    assert done.wait(timeout=2.0) and calls["n"] == 1
    assert r.state != "QUEST_WAIT"


def test_compose_vlm_image_preserves_aspect_and_adds_minimap_tracker_sidebar():
    sample_raw = Path(r"c:\Code\auto-game\logs\debug-frames\raw\quest-20261221-215908-589852-0000119.jpg")
    if sample_raw.is_file():
        frame = cv2.imread(str(sample_raw))
    else:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    plain = compose_vlm_image(frame, include_minimap_zoom=False)
    assert plain.shape == (540, 960, 3)
    with_sidebar = compose_vlm_image(frame, include_minimap_zoom=True)
    assert with_sidebar.shape == (540, 960 + 4 + 260, 3)


def test_world_vlm_goal_has_higher_weight_and_overrides_local_detour():
    done = threading.Event()

    def high_prio_vlm(ctx, frame):
        done.set()
        return {
            "found": True,
            "kind": "quest_area",
            "rel_deg": 20.0,
            "dist_yd": 45.0,
            "priority": 120,
            "hypothesis": "右前方发现任务怪营地",
            "description": "右偏20度直奔任务怪区",
        }

    coach = WoWLLMCoach(api_key="", base_url="", scout_fn=high_prio_vlm, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach, mode="grind", vision_first=True)
    bot.setup_done = True

    f = _make_v2_frame(x=32.50, y=69.00, level=4)
    _draw_minimap_arrow(f, 90.0)
    snap = decode_lamp_frame(f)
    # Pre-install an older non-VLM objective + a provisional local detour
    old_obj = project_visual_objective(
        cur_x=32.50, cur_y=69.00, cur_heading_deg=90.0, rel_deg=0.0, dist_yd=60.0,
        kind="road_explore", description="旧探索目标", source="opencv_beacon", now=1.0, priority=100,
    )
    bot.now = 1.0
    bot.set_visual_objective(old_obj, snap=snap)
    bot.vision_detour_heading = 20.0
    bot.vision_detour_until = 20.0

    # Trigger async VLM scout & verify immediate replacement + detour clear on return
    assert bot.coach.request_visual_scout_async(
        f, cur_x=32.50, cur_y=69.00, cur_heading_deg=90.0, level=4, quests=0, mode="grind", now=5.0
    )
    assert done.wait(timeout=2.0)
    _wait_scout_done(coach)
    bot.step(snap, f, now=6.0)
    assert bot.visual_objective is not None
    assert bot.visual_objective.source == "vlm"
    assert bot.visual_objective.kind == "quest_area"
    assert bot.vision_detour_heading is None, "High-priority VLM goal should immediately clear stale local detour!"


def test_vlm_directive_physical_stall_nudges_then_replans():
    calls = {"n": 0}
    done = threading.Event()

    def replan_vlm(ctx, frame):
        calls["n"] += 1
        done.set()
        return {
            "found": True,
            "kind": "circle_building",
            "rel_deg": 90.0,
            "dist_yd": 12.0,
            "hypothesis": "门框受物理阻挡，改向右侧绕行",
            "description": "向右转90度绕开障碍",
        }

    coach = WoWLLMCoach(api_key="", base_url="", scout_fn=replan_vlm, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach, mode="quest", vision_first=True)
    bot.setup_done = True

    f = _silvermoon_turnin_frame(x=49.00, y=85.30, hdg=180.0)
    s = _silvermoon_turnin_snap(f)
    bot.step(s, f, now=1.0)
    obj = project_visual_objective(
        cur_x=49.00, cur_y=85.30, cur_heading_deg=180.0, rel_deg=0.0, dist_yd=12.0,
        kind="enter_doorway", description="直走上台阶", source="vlm", now=2.0, request_tag="quest_nav",
    )
    bot._adopt_vlm_spatial_directive(obj, s, f, now=2.0, hub_plan=True)

    # Walk starts at t=2.1
    r1 = bot.step(s, f, now=2.1)
    assert r1.state == "VLM_DIRECTIVE" and bot.w_held
    # Physically stuck at exact same GPS for 1.8s -> gentle jump + sidestep nudge!
    r2 = bot.step(s, f, now=3.9)
    assert r2.state == "VLM_DIRECTIVE"
    assert any(c.op == "key_tap" and c.key == "SPACE" for c in r2.commands)
    # Still physically stuck another 1.8s -> aborts directive, logs into journal, and fires async VLM replan!
    r3 = bot.step(s, f, now=5.8)
    assert r3.state == "VLM_DIRECTIVE"
    assert bot.vlm_directive is None
    assert done.wait(timeout=2.0) and calls["n"] == 1
    assert any("物理阻挡" in h for h in bot.quest_journal.checked_history)


def test_spatial_directive_adopted_even_when_vlm_sets_found_false():
    """Live VLM models often set `found=false` ('NPC not spotted yet') while issuing `enter_doorway`."""
    done = threading.Event()

    def vlm_found_false(ctx, frame):
        done.set()
        return {
            "found": False,
            "keep_current": False,
            "kind": "enter_doorway",
            "rel_deg": -38.0,
            "dist_yd": 12.0,
            "priority": 130,
            "is_indoor": False,
            "floor_hint": "1F",
            "hypothesis": "屋外未见黄标，先走上左侧石阶进入拱门查1楼",
            "description": "左偏38度走上石阶进入拱门",
        }

    coach = WoWLLMCoach(api_key="", base_url="", scout_fn=vlm_found_false, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach, mode="quest", vision_first=True)
    bot.setup_done = True

    f = _silvermoon_turnin_frame(x=48.99, y=85.30, hdg=231.0)
    s = _silvermoon_turnin_snap(f)
    bot.step(s, f, now=1.0)
    bot.step(s, f, now=3.0)
    assert done.wait(timeout=2.0)
    _wait_scout_done(coach)
    r = bot.step(s, f, now=4.0)
    assert bot.vlm_directive is not None and bot.vlm_directive.kind == "enter_doorway"
    assert r.state == "VLM_DIRECTIVE"


def test_empty_1f_vetoes_bystander_approach_and_accepts_exit_building_for_2f_stairs():
    """Once 1F is checked empty with 0 real markers, refuse repeated approach_npc on bystanders and
    accept exit_building -> mark exited_empty_1f so next VLM call hunts exterior 2F stairs."""
    coach = WoWLLMCoach(api_key="", base_url="", scout_fn=lambda ctx, fr: {"found": False}, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach, mode="quest", vision_first=True)
    bot.setup_done = True

    f = _silvermoon_turnin_frame(x=49.04, y=86.03, hdg=180.0)
    s = _silvermoon_turnin_snap(f)
    bot.step(s, f, now=1.0)
    bot.quest_journal.sync_target(54321, (49.01, 86.11), "交任务", now=1.0)
    bot.quest_journal.is_indoor = True
    bot.quest_journal.floor_hint = "1F"
    bot.quest_journal.mark_floor_checked("1F", "1F大厅无黄标")

    bystander = project_visual_objective(
        cur_x=49.04, cur_y=86.03, cur_heading_deg=180.0, rel_deg=-8.0, dist_yd=6.0,
        kind="approach_npc", description="走近长椅旁无黄标难民", source="vlm", now=2.0, request_tag="quest_nav",
    )
    act = bot._adopt_vlm_spatial_directive(bystander, s, f, now=2.2, hub_plan=True)
    assert act == "veto_empty_1f_repeat"
    assert bot.vlm_directive is None

    exit_obj = project_visual_objective(
        cur_x=49.04, cur_y=86.03, cur_heading_deg=180.0, rel_deg=-45.0, dist_yd=12.0,
        kind="exit_building", description="朝左侧明亮拱门走出1楼大厅找二楼楼梯", source="vlm", now=3.0, request_tag="quest_nav",
    )
    act2 = bot._adopt_vlm_spatial_directive(exit_obj, s, f, now=3.2, hub_plan=True)
    assert act2 == "vlm_directive:exit_building"
    assert bot.vlm_directive is not None and bot.vlm_directive.kind == "exit_building"

    # Simulate completing exit_building -> journal records exited_empty_1f=True
    bot.quest_journal.record_outcome(kind="exit_building", succeeded=True, detail="走出大门", pos=(49.30, 85.45), now=6.0, indoor_now=False)
    assert bot.quest_journal.exited_empty_1f is True
    ctx = bot.quest_journal.to_context_dict(
        pos=(49.30, 85.45), target_dist_yd=18.0, target_bearing_deg=200.0, cur_heading_deg=135.0,
        indoor_minimap=False, visible_markers=0,
    )
    assert ctx["exited_empty_1f_seek_stairs"] is True
    assert "urgent_rule" in ctx


def test_real_silvermoon_hall_rejects_gold_bench_markers_and_occluded_minimap_arrow():
    from visor.games.wow_classic.lamp_state import detect_quest_markers, read_minimap_facing

    raw_dir = Path(r"c:\Code\auto-game\logs\debug-frames\raw")
    bench_frames = [
        raw_dir / "quest-20261221-222256-949660-0000074.jpg",
        raw_dir / "quest-20261221-222256-949660-0000078.jpg",
        raw_dir / "quest-20261221-222256-949660-0000082.jpg",
    ]
    for p in bench_frames:
        if p.is_file():
            img = cv2.imread(str(p))
            assert detect_quest_markers(img) == [], f"False golden bench marker on {p.name}"

    occluded_frames = [
        raw_dir / "quest-20261221-222256-949660-0000072.jpg",
        raw_dir / "quest-20261221-222256-949660-0000100.jpg",
        raw_dir / "quest-20261221-222256-949660-0000154.jpg",
        raw_dir / "quest-20261221-222256-949660-0000174.jpg",
    ]
    for p in occluded_frames:
        if p.is_file():
            img = cv2.imread(str(p))
            assert read_minimap_facing(img) is None, f"Occluded ?-over-arrow should return None on {p.name}"

    clear_frames = [
        raw_dir / "quest-20261221-222256-949660-0000001.jpg",
        raw_dir / "quest-20261221-222256-949660-0000040.jpg",
        raw_dir / "quest-20261221-222256-949660-0000055.jpg",
    ]
    for p in clear_frames:
        if p.is_file():
            img = cv2.imread(str(p))
            assert read_minimap_facing(img) is not None, f"Clear outdoor arrow must still read on {p.name}"


def test_indoor_minimap_truth_prevents_fake_outside_state_and_ramp_handoff_prevents_uturn():
    """While minimap is still black-void indoor, `exit_building` must NOT mark `outside`/`exited_empty_1f`;
    tiny 9x15 glints must NOT interrupt VLM_DIRECTIVE; and 1s relay handoff must NOT whip a -99 deg U-turn."""
    j = QuestSpatialJournal()
    j.sync_target(34528, (49.01, 86.11), "交任务", now=1.0)
    j.is_indoor = True
    j.floor_hint = "1F"
    j.record_vlm_directive(
        kind="exit_building", rel_deg=-150.0, dist_yd=14.0, compass_bearing_deg=47.0,
        hypothesis="走出大厅", floor_hint="outside", is_indoor=True, pos=(49.06, 86.25),
        now=2.0, indoor_minimap=True,
    )
    assert j.is_indoor is True and j.floor_hint == "1F"
    j.record_outcome(kind="exit_building", succeeded=True, detail="前进12码", pos=(49.3, 86.6), now=5.0, indoor_now=True)
    assert j.is_indoor is True and j.exited_empty_1f is False
    ctx = j.to_context_dict(
        pos=(49.3, 86.6), target_dist_yd=18.0, target_bearing_deg=310.0, cur_heading_deg=47.0,
        indoor_minimap=True, visible_markers=0,
    )
    assert ctx["minimap_indoor_confirmed"] is True and ctx["floor_hint"] == "1F"

    # Tiny 9x15 glint on 0000180.jpg must NOT abort an active enter_doorway directive
    raw_180 = Path(r"c:\Code\auto-game\logs\debug-frames\raw\quest-20261221-223350-980178-0000180.jpg")
    coach_busy = WoWLLMCoach(api_key="", base_url="", scout_fn=lambda c, fr: {"found": False}, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach_busy, mode="quest", vision_first=True)
    bot.setup_done = True
    f = _silvermoon_turnin_frame(x=49.50, y=86.90, hdg=47.0)
    s = _silvermoon_turnin_snap(f)
    if raw_180.is_file():
        img180 = cv2.imread(str(raw_180))
        s180 = replace(s, x=49.50, y=85.64)
        obj = project_visual_objective(
            cur_x=49.50, cur_y=85.64, cur_heading_deg=235.0, rel_deg=2.0, dist_yd=14.0,
            kind="enter_doorway", description="进拱门", source="vlm", now=2.0, request_tag="quest_nav",
        )
        bot.quest_phase = "turnin"
        act180 = bot._adopt_vlm_spatial_directive(obj, s180, img180, now=2.0, hub_plan=True)
        assert act180 == "vlm_directive:enter_doorway"
        step = bot._execute_vlm_directive(s180, img180, now=2.5, w=img180.shape[1], h=img180.shape[0])
        assert step is not None and step.state == "VLM_DIRECTIVE"

    # Handoff relay while next VLM is busy indoors must NOT issue a big LEFT U-turn back to 1F!
    started = threading.Event()
    release = threading.Event()

    def slow_next(c, fr):
        started.set()
        release.wait(timeout=3.0)
        return {"found": True, "kind": "climb_stairs", "rel_deg": 5.0, "dist_yd": 10.0, "description": "继续沿坡道上二楼"}

    bot2 = CleanBot(NavGraph(), coach=WoWLLMCoach(api_key="", base_url="", scout_fn=slow_next, backlog_path=None), mode="quest", vision_first=True)
    bot2.setup_done = True
    bot2.quest_phase = "turnin"
    bot2.step(s, f, now=1.0)
    bot2.quest_journal.is_indoor = True
    assert bot2._dispatch_quest_spatial_vlm(s, f, now=2.0, trigger="arrived_ramp", force=True)
    assert started.wait(timeout=2.0)
    bot2.vlm_handoff_until = 4.0
    r_handoff = bot2.step(s, f, now=2.4)
    release.set()
    assert r_handoff.state == "VLM_DIRECTIVE"
    assert not any(c.op == "key_tap" and c.key in ("LEFT", "RIGHT") for c in r_handoff.commands), f"Must not whip U-turn during handoff: {r_handoff}"


def test_2247_blue_crystal_strip_decode_and_tick1_indoor_turnin_with_occluded_arrow():
    """Reproduces both 2026-12-21 22:47 live bugs directly on real frames:
    1) `strip-lost-0000014.jpg` (Silvermoon blue glowing crystal overlapping cyan right cap) MUST decode!
    2) Starting ALREADY INDOORS on the 2F ramp (`0000080.jpg`, minimap arrow occluded by yellow '?')
       MUST enter `turnin` on Tick 1 (never trapped in `kill` -> `INDOOR_SLAM`) AND immediately fire VLM
       using local relative gyro so `rel_deg` turns execute cleanly!
    """
    from visor.games.wow_classic.lamp_state import decode_lamp_frame

    raw_dir = Path(r"c:\Code\auto-game\logs\debug-frames\raw")
    p14 = raw_dir / "strip-lost-20261221-224708-815440-0000014.jpg"
    if p14.is_file():
        s14 = decode_lamp_frame(cv2.imread(str(p14)), robust=True)
        assert s14 is not None and s14.v2_ready and s14.any_quest_complete

    p80 = raw_dir / "quest-20261221-224708-815440-0000080.jpg"
    if p80.is_file():
        im80 = cv2.imread(str(p80))
        s80 = decode_lamp_frame(im80, robust=True)
        assert s80 is not None
        called = threading.Event()

        def vlm_fn(ctx, fr):
            called.set()
            return {
                "found": True,
                "kind": "climb_stairs",
                "rel_deg": -25.0,
                "dist_yd": 10.0,
                "floor_hint": "2F_up",
                "is_indoor": True,
                "hypothesis": "已在二楼走廊，向左前方绕过柱子找二楼NPC",
                "description": "左偏25度前进10码探索二楼",
            }

        coach = WoWLLMCoach(api_key="", base_url="", scout_fn=vlm_fn, backlog_path=None)
        bot = CleanBot(NavGraph(), coach=coach, mode="quest", vision_first=True)
        bot.setup_done = True
        r1 = bot.step(s80, im80, now=1.0)
        assert bot.quest_phase == "turnin", f"Must enter turnin on Tick 1 indoors, got {bot.quest_phase}"
        assert not bot.indoor_search, "Must NOT drop into INDOOR_SLAM!"
        assert called.wait(timeout=2.0), f"Must immediately dispatch VLM indoors even with occluded arrow! r1={r1}"
        _wait_scout_done(coach)
        r2 = bot.step(s80, im80, now=3.0)
        assert r2.state == "VLM_DIRECTIVE" and bot.vlm_directive is not None
        assert bot.vlm_directive.kind == "climb_stairs"
        assert any(c.op == "key_tap" and c.key == "LEFT" for c in r2.commands)

    # Also verify relative-gyro VLM launch when minimap arrow IS completely occluded by yellow '?' (0000100.jpg)
    p100 = raw_dir / "quest-20261221-222256-949660-0000100.jpg"
    if p100.is_file():
        im100 = cv2.imread(str(p100))
        s100 = decode_lamp_frame(im100, robust=True)
        if s100 is not None:
            called2 = threading.Event()
            coach2 = WoWLLMCoach(
                api_key="", base_url="",
                scout_fn=lambda c, fr: (called2.set() or {"found": True, "kind": "exit_building", "rel_deg": -35.0, "dist_yd": 12.0, "is_indoor": True, "description": "左偏35度出门"}),
                backlog_path=None,
            )
            bot2 = CleanBot(NavGraph(), coach=coach2, mode="quest", vision_first=True)
            bot2.setup_done = True
            for t in (1.0, 1.7, 2.4):
                bot2.step(s100, im100, now=t)
            assert bot2.quest_phase == "turnin" and called2.wait(timeout=2.0)
            _wait_scout_done(coach2)
            r_occ = bot2.step(s100, im100, now=3.2)
            assert r_occ.state == "VLM_DIRECTIVE" and bot2.vlm_directive.heading_relative is True
            assert any(c.op == "key_tap" and c.key == "LEFT" for c in r_occ.commands)
