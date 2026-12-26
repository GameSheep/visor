"""Regression tests for 3-day real-log replay & 180-frame visual audit fixes (Dec 11-14)."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import threading

import cv2
import numpy as np

from tests.test_wow_clean_bot import _draw_minimap_arrow
from tests.test_wow_history_replay import _make_v2_frame
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.experience_coach import (
    ExperienceRecipe,
    ProgressAnomaly,
    WoWLLMCoach,
    project_visual_objective,
)
from visor.games.wow_classic.lamp_state import (
    decode_lamp_frame,
    detect_minimap_pivot,
    read_minimap_facing,
    read_minimap_objective_bearing,
)
from visor.games.wow_classic.nav_graph import NavGraph, NavNode
from visor.games.wow_classic.visual_obstacle import VisualCorridorScan, scan_forward_corridor

REPO_ROOT = Path(__file__).resolve().parents[1]


def _draw_shaded_wow_minimap_arrow(frame: np.ndarray, heading_deg: float) -> None:
    """Draw a realistic WoW 1.12 outdoor arrow: bright right bevel, shaded left bevel, dark-navy pivot disc."""
    cx, cy = 1280 - 107, 113
    frame[cy - 24 : cy + 24, cx - 24 : cx + 24] = (32, 46, 36)
    rad = math.radians(heading_deg)
    fwd = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float32)
    right = np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)

    tip = np.array([cx, cy], dtype=np.float32) + fwd * 8.5
    base_l = np.array([cx, cy], dtype=np.float32) - fwd * 4.0 - right * 5.2
    base_r = np.array([cx, cy], dtype=np.float32) - fwd * 4.0 + right * 5.2
    pivot = np.array([cx, cy], dtype=np.float32) - fwd * 2.5

    # Left half shaded darker (112, below 136 threshold -> triggered +120 deg flip in v1!)
    left_tri = np.round([tip, pivot, base_l]).astype(np.int32)
    cv2.fillConvexPoly(frame, left_tri, (116, 118, 120))
    # Right half brightly lit metallic bevel
    right_tri = np.round([tip, base_r, pivot]).astype(np.int32)
    cv2.fillConvexPoly(frame, right_tri, (208, 206, 204))
    # Dark-navy circular pivot disc at base (real WoW 1.12 RGB: R~26, G~32, B~68)
    cv2.circle(frame, (int(round(pivot[0])), int(round(pivot[1]))), 3, (68, 32, 26), -1)


def test_minimap_arrow_dark_navy_pivot_eliminates_rear_corner_flip_and_bias():
    # 1. Synthetic shaded 3D arrow across all 360 degrees: zero +120 flips, zero +20 bias
    for expected in range(0, 360, 30):
        frame = np.full((960, 1280, 3), (32, 46, 36), dtype=np.uint8)
        _draw_shaded_wow_minimap_arrow(frame, float(expected))
        got = read_minimap_facing(frame)
        assert got is not None, f"Arrow lost at {expected} deg"
        err = abs(((got - expected + 180.0) % 360.0) - 180.0)
        assert err <= 14.0, f"Shaded arrow bias/flip at {expected}: got={got}, err={err:.1f}"

    # 2. Tiny 3px chromatic fringe next to synthetic white dot must NOT beat the real 45px blue tail
    f_fringe = np.full((960, 1280, 3), (40, 50, 40), dtype=np.uint8)
    _draw_minimap_arrow(f_fringe, 80.0)
    # Paint a 2x2 blue chromatic artifact touching the white tip (1181, 117)
    f_fringe[115:117, 1182:1184] = (200, 90, 40)
    got_fringe = read_minimap_facing(f_fringe)
    assert got_fringe is not None
    assert abs(((got_fringe - 80.0 + 180.0) % 360.0) - 180.0) <= 10.0

    # 3. Real Dec 13 raw screenshots that previously suffered +120 deg flips (when present locally)
    real_cases = [
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0012441.jpg", 6.0, 20.0),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0012411.jpg", 318.0, 20.0),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0011657.jpg", 172.0, 20.0),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0012518.jpg", 7.0, 20.0),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0011489.jpg", 114.0, 20.0),
    ]
    for rel, exp, tol in real_cases:
        p = REPO_ROOT / rel
        if p.is_file():
            got_r = read_minimap_facing(cv2.imread(str(p)))
            assert got_r is not None
            err_r = abs(((got_r - exp + 180.0) % 360.0) - 180.0)
            assert err_r <= tol, f"{rel}: expected ~{exp}, got {got_r} (err={err_r:.1f})"


def test_gps_updates_est_heading_while_untrusted_even_when_raw_minimap_present():
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True)
    bot.setup_done = True
    bot.w_held = True
    bot.minimap_arrow_untrusted_until = 40.0
    bot.est_heading = None
    # Raw minimap reading IS fresh (previously caused `elif` to skip est_heading = gps_h!)
    bot.last_minimap_raw = 195.0
    bot.last_minimap_raw_at = 10.0

    f1 = _make_v2_frame(x=30.38, y=72.20, level=6)
    f2 = _make_v2_frame(x=30.38, y=72.30, level=6)  # +3.0 yd due South (180 deg)
    bot._update_gps(decode_lamp_frame(f1), 10.0)
    bot._update_gps(decode_lamp_frame(f2), 10.5)

    assert bot.est_heading is not None
    assert abs(((bot.est_heading - 180.0 + 180.0) % 360.0) - 180.0) <= 5.0


def _make_indoor_minimap_frame(x: float, y: float, arrow_deg: float | None) -> np.ndarray:
    """Create a 1280x960 frame with a dark indoor minimap corridor extending North."""
    frame = _make_v2_frame(x=x, y=y, level=6)
    cx, cy = 1280 - 110, 116
    cv2.circle(frame, (cx, cy), 76, (5, 5, 5), -1)
    # Grey indoor room + north corridor
    cv2.rectangle(frame, (cx - 16, cy - 42), (cx + 16, cy + 16), (110, 110, 110), -1)
    if arrow_deg is not None:
        from visor.games.wow_classic.lamp_state import _indoor_arrow_template

        tpl = _indoor_arrow_template(int(round(arrow_deg)) % 360, size=21)
        mask = (tpl > 0.5).astype(np.uint8) * 215
        acx, acy = 1280 - 107, 113
        roi = frame[acy - 10 : acy + 11, acx - 10 : acx + 11]
        for ch in range(3):
            roi[:, :, ch] = np.maximum(roi[:, :, ch], mask)
    return frame


def test_indoor_slam_recovers_heading_or_turns_off_wall_instead_of_deadlocking():
    wp = NavNode(id=1, x=32.0, y=66.0, kind="road")

    # Case A: Untrusted minimap with stable indoor arrow (pure-vision mode, quest_route=[])
    bot_a = CleanBot(NavGraph(), mode="quest", vision_first=True)
    bot_a.setup_done = True
    bot_a.minimap_arrow_untrusted_until = 50.0
    bot_a.est_heading = None
    frame_a = _make_indoor_minimap_frame(30.38, 72.31, arrow_deg=200.0)
    snap_a = decode_lamp_frame(frame_a)
    # Step 1: initial forward probe hits wall (position stays frozen at 30.38, 72.31)
    s1 = bot_a._handle_indoor_door_exit(
        frame=frame_a, snap=snap_a, wp=wp, cur_heading=bot_a._heading(frame_a, 10.0), now=10.0, label="出门", cmds=[]
    )
    assert s1 is not None and s1.state == "INDOOR_SLAM" and bot_a.w_held
    # After >=0.75s with zero displacement, bot releases W to let stationary recovery lock!
    s2 = bot_a._handle_indoor_door_exit(
        frame=frame_a, snap=snap_a, wp=wp, cur_heading=bot_a._heading(frame_a, 10.85), now=10.85, label="出门", cmds=[]
    )
    assert s2 is not None and not bot_a.w_held and "停步" in s2.reason
    # Two subsequent stationary frames recover heading cleanly before the 25s timeout!
    assert bot_a._heading(frame_a, 11.05) is None
    assert bot_a._heading(frame_a, 11.25) is None
    rec_hdg = bot_a._heading(frame_a, 11.45)
    assert rec_hdg is not None and abs(((rec_hdg - 200.0 + 180.0) % 360.0) - 180.0) <= 12.0
    assert bot_a.minimap_arrow_untrusted_until == 0.0

    # Case B: Arrow genuinely unreadable (None) and character is pressed against a wall (moved=0)
    bot_b = CleanBot(NavGraph(), mode="quest", vision_first=True)
    bot_b.setup_done = True
    frame_b = _make_indoor_minimap_frame(30.38, 72.31, arrow_deg=None)
    snap_b = decode_lamp_frame(frame_b)
    bot_b._handle_indoor_door_exit(
        frame=frame_b, snap=snap_b, wp=wp, cur_heading=None, now=10.0, label="出门", cmds=[]
    )
    s_turn = bot_b._handle_indoor_door_exit(
        frame=frame_b, snap=snap_b, wp=wp, cur_heading=None, now=10.9, label="出门", cmds=[]
    )
    assert s_turn is not None and s_turn.state == "INDOOR_SLAM"
    assert not bot_b.w_held
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in s_turn.commands)
    assert any(e.get("event") == "indoor_cal_turn" for e in bot_b.vision_events)


def test_full_height_cliff_and_v_crevice_detected_without_clear_false_positives():
    # 1. Synthetic full-height unbroken cliff (moderate vr ~ 1.20, identical texture mid->top, zero sky)
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:960, 0:1280]
    tex = (
        np.sin(xx / 14.0) * 14.0
        + np.sin(xx / 31.0 + yy / 48.0) * 10.0
        + rng.normal(0, 3.0, (960, 1280))
    )
    cliff = np.zeros((960, 1280, 3), dtype=np.uint8)
    cliff[:, :, 0] = np.clip(45 + tex, 20, 120).astype(np.uint8)
    cliff[:, :, 1] = np.clip(82 + tex, 30, 150).astype(np.uint8)
    cliff[:, :, 2] = np.clip(64 + tex, 25, 130).astype(np.uint8)
    sc_cliff = scan_forward_corridor(cliff)
    assert sc_cliff.valid and sc_cliff.center_blocked and sc_cliff.center_risk >= 0.70

    # 2. Real Dec 13 raw cliff/V-crevice stuck frames (previously missed!) + open clear controls
    real_stuck = [
        "logs/debug-frames/raw/quest-20261213-204825-871207-0011878.jpg",
        "logs/debug-frames/raw/quest-20261213-204825-871207-0012079.jpg",
        "logs/debug-frames/raw/quest-20261213-204825-871207-0011679.jpg",
        "logs/debug-frames/raw/quest-20261213-204825-871207-0012653.jpg",
    ]
    for rel in real_stuck:
        p = REPO_ROOT / rel
        if p.is_file():
            sc = scan_forward_corridor(cv2.imread(str(p)))
            assert sc.valid and sc.center_blocked, f"{rel} should be BLOCKED, got {sc}"

    for rel in ("logs/wow-chapel-door-0.png", "logs/wow-chapel-leg-02.png"):
        p = REPO_ROOT / rel
        if p.is_file():
            sc = scan_forward_corridor(cv2.imread(str(p)))
            assert sc.valid and not sc.center_blocked, f"{rel} should stay CLEAR, got {sc}"


def _make_left_wall_right_open_frame() -> np.ndarray:
    """Frame with a solid dark vertical wall on the left half and flat horizontal grass on the right."""
    frame = np.zeros((960, 1280, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:960, 0:1280]
    # Horizontal foreshortened green grass across entire frame
    h_tex = (np.sin(yy / 5.0) * 14.0).astype(np.int16)
    frame[:, :, 0] = np.clip(38 + h_tex, 15, 110).astype(np.uint8)
    frame[:, :, 1] = np.clip(84 + h_tex, 30, 140).astype(np.uint8)
    frame[:, :, 2] = np.clip(46 + h_tex, 15, 110).astype(np.uint8)
    # Pitch-dark vertical rock wall on LEFT half (x < 680, y < 680)
    v_tex = (np.sin(xx[:680, :680] / 4.0) * 10.0).astype(np.int16)
    frame[:680, :680, 0] = np.clip(12 + v_tex, 4, 24).astype(np.uint8)
    frame[:680, :680, 1] = np.clip(14 + v_tex, 4, 26).astype(np.uint8)
    frame[:680, :680, 2] = np.clip(16 + v_tex, 4, 28).astype(np.uint8)
    return frame


def test_stuck_guard_and_coach_refresh_stale_visual_scan_before_choosing_side():
    live_frame = _make_left_wall_right_open_frame()
    live_scan = scan_forward_corridor(live_frame)
    assert live_scan.valid and live_scan.left_risk > live_scan.right_risk + 0.25

    stale_scan = VisualCorridorScan(
        valid=True,
        sector_risks=(0.05, 0.05, 0.05, 0.05, 0.85, 0.95, 0.95, 0.95, 0.95),
        center_risk=0.85,
        left_risk=0.05,
        right_risk=0.95,
        center_blocked=True,
        dead_end=False,
        best_sector=1,
        best_steer_deg=-33.0,
        best_sector_risk=0.05,
        elapsed_ms=1.0,
    )

    # 1. _stuck_guard must refresh stale scan from live_frame and turn RIGHT (away from left wall!)
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True)
    bot.setup_done = True
    bot.last_visual_scan = stale_scan
    bot.stuck_anchor_pos = (33.48, 71.50)
    bot.stuck_active_s = 6.5
    bot.stuck_last_seen_at = 10.0
    snap = replace(decode_lamp_frame(_make_v2_frame(x=33.48, y=71.50, level=6)))
    step = bot._stuck_guard(snap, 0.0, stale_scan, 10.2, [], None, motion=0.2, frame=live_frame)
    assert step is not None and step.state == "STUCK_ESCAPE"
    assert bot.last_visual_scan is not stale_scan
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in step.commands)

    # 2. COACH clear_and_unstuck must also refresh stale scan from live_frame and turn RIGHT!
    bot2 = CleanBot(NavGraph(), mode="quest", vision_first=True)
    bot2.setup_done = True
    bot2.est_heading = 0.0
    bot2.last_visual_scan = stale_scan
    recipe = ExperienceRecipe(
        recipe_id="r_test",
        anomaly_kind="NO_XP_PROGRESS",
        zone_hash=snap.zone_hash,
        x=33.48,
        y=71.50,
        radius_yd=20.0,
        diagnosis="test unstuck",
        plan_type="clear_and_unstuck",
        plan_args={},
        source="llm",
    )
    anom = ProgressAnomaly("NO_XP_PROGRESS", snap.zone_hash, 33.48, 71.50, 6, 34, 2, 16, ["SLOPE_CLIMB"], "test", 10.0)
    c_step = bot2._activate_experience_recipe(recipe, anom, snap, 10.0, 1280, 960, replayed=False, frame=live_frame)
    assert c_step.state == "COACH"
    assert bot2.last_visual_scan is not stale_scan
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in c_step.commands)
    assert bot2.next_action_at >= 10.8  # waits for 150-deg escape turn to settle


def test_fast_advancing_stride_ignores_brief_two_frame_visual_blip(monkeypatch):
    bot = CleanBot(NavGraph(), mode="walk", vision_first=True)
    bot.setup_done = True
    bot.w_held = True
    bot.recent_speed_yps = 6.2
    bot.terrain.kind = "advancing"

    blip = VisualCorridorScan(
        valid=True,
        sector_risks=(0.2, 0.2, 0.2, 0.3, 0.78, 0.3, 0.2, 0.2, 0.2),
        center_risk=0.78,
        left_risk=0.23,
        right_risk=0.23,
        center_blocked=True,
        dead_end=False,
        best_sector=3,
        best_steer_deg=-11.0,
        best_sector_risk=0.3,
        elapsed_ms=1.0,
    )
    monkeypatch.setattr("visor.games.wow_classic.clean_bot.scan_forward_corridor", lambda *a, **k: blip)

    for i, t in enumerate((1.0, 1.2, 1.4), start=1):
        f = _make_v2_frame(x=34.0 + i * 0.04, y=67.0, level=6)
        _draw_minimap_arrow(f, 90.0)
        st = bot.step(decode_lamp_frame(f), f, now=t)
        assert st.state == "VISION_EXPLORE", f"Transient frame {i} while running at 6.2 yd/s should not break stride: {st}"

    # On the 4th consecutive blocked frame, proactive VISUAL_AVOID engages cleanly
    f4 = _make_v2_frame(x=34.16, y=67.0, level=6)
    _draw_minimap_arrow(f4, 90.0)
    st4 = bot.step(decode_lamp_frame(f4), f4, now=1.6)
    assert st4.state == "VISUAL_AVOID", f"streak={bot.visual_block_streak} st4={st4}"


def test_vlm_scout_deferred_during_active_turn_and_same_tick_big_turn_with_stale_backoff():
    calls = {"n": 0}
    done = threading.Event()

    def fake_scout(ctx, frame):
        calls["n"] += 1
        done.set()
        return {
            "found": True,
            "kind": "road_explore",
            "rel_deg": 0.0,
            "dist_yd": 40.0,
            "priority": 60,
            "description": "沿前方开阔路前进",
        }

    coach = WoWLLMCoach(api_key="", base_url="", scout_fn=fake_scout, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach, mode="grind", vision_first=True)
    bot.setup_done = True

    # 1. While actively mid-turn (turn_busy_until > now), background scout must NOT dispatch
    f0 = _make_v2_frame(x=33.50, y=71.09, level=6)
    _draw_minimap_arrow(f0, 0.0)
    bot.turn_busy_until = 5.0
    assert not bot._trigger_vision_scout(f0, decode_lamp_frame(f0), 0.0, now=4.9, allow_vlm=True)
    assert calls["n"] == 0

    # 2. On a tick where Step 9 executes a >48 deg heading turn toward an objective, VLM must NOT fire pre-turn
    bot.turn_busy_until = 0.0
    bot.turn_predicted_until = 0.0
    goal = project_visual_objective(
        cur_x=33.50,
        cur_y=71.09,
        cur_heading_deg=90.0,
        rel_deg=0.0,
        dist_yd=50.0,
        kind="road_explore",
        description="向东前进",
        source="vlm",
        now=10.0,
    )
    bot.set_visual_objective(goal, snap=decode_lamp_frame(f0))
    bot.last_vision_scout_at = -100.0
    f_pre = _make_v2_frame(x=33.50, y=71.09, level=6)
    _draw_minimap_arrow(f_pre, 0.0)  # 90 deg away from East goal -> triggers big RIGHT turn!
    r_turn = bot.step(decode_lamp_frame(f_pre), f_pre, now=10.0)
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in r_turn.commands)
    assert calls["n"] == 0, "Must not dispatch VLM on a tick that immediately turns >48 deg"

    # 3. Once facing the goal and turn has settled, VLM fires cleanly on the post-turn view
    f_post = _make_v2_frame(x=33.50, y=71.09, level=6)
    _draw_minimap_arrow(f_post, 88.0)
    bot.step(decode_lamp_frame(f_post), f_post, now=12.0)
    assert done.wait(timeout=2.0) and calls["n"] == 1

    # 4. Repeated discarded_stale_turn backs off non-forced scout interval
    bot.vlm_stale_streak = 3
    bot.last_vision_scout_at = 20.0
    bot.visual_objective = None
    assert not bot._trigger_vision_scout(f_post, decode_lamp_frame(f_post), 88.0, now=23.0, allow_vlm=True)
    assert bot._trigger_vision_scout(f_post, decode_lamp_frame(f_post), 88.0, now=27.0, allow_vlm=True)


def test_opencv_multicue_cliffs_walls_pinches_and_approved_open_paths():
    """Verify multi-band OpenCV perception on user-reviewed frames (steep cliffs, crypt wall,
    V-pinch crevice, dark canopy/branches) while keeping approved open corridors & H45 clear controls safe."""
    # Real Session 8 frames flagged during user review (run when local debug frames exist)
    dead_end_cases = [
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0011470.jpg", "CLIFF"),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0011489.jpg", "CLIFF"),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0011601.jpg", "WALL"),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0011884.jpg", "DARK"),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0012096.jpg", "CLIFF"),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0012417.jpg", "CLIFF"),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0012646.jpg", "CLIFF"),
        ("logs/debug-frames/raw/quest-20261213-204825-871207-0012653.jpg", "CLIFF"),
    ]
    for rel, expected_cue in dead_end_cases:
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        sc = scan_forward_corridor(cv2.imread(str(p)))
        assert sc.center_blocked, f"Missed user-flagged obstacle on {rel}: {sc}"
        assert sc.dead_end, f"Expected full dead-end on {rel} instead of nudging into wall: {sc}"
        assert sc.blocked_cue == expected_cue, f"Unexpected cue on {rel}: got {sc.blocked_cue}, want {expected_cue}"

    # V-crevice pinch (s8_11835): pinched center blocked -> steers LEFT into open valley
    p_pinch = REPO_ROOT / "logs/debug-frames/raw/quest-20261213-204825-871207-0011835.jpg"
    if p_pinch.is_file():
        sc_p = scan_forward_corridor(cv2.imread(str(p_pinch)))
        assert sc_p.center_blocked and sc_p.blocked_cue == "PINCH" and sc_p.best_steer_deg < -25.0

    # User-approved open straight/side corridors must NOT regress into false dead-ends
    for rel in (
        "logs/debug-frames/raw/quest-20261213-204825-871207-0011561.jpg",
        "logs/debug-frames/raw/quest-20261213-204825-871207-0011831.jpg",
        "logs/debug-frames/raw/quest-20261213-204825-871207-0012450.jpg",
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            sc = scan_forward_corridor(cv2.imread(str(p)))
            assert not sc.center_blocked, f"Approved open path falsely blocked on {rel}: {sc}"

    for rel in (
        "logs/debug-frames/raw/quest-20261213-204825-871207-0011531.jpg",
        "logs/debug-frames/raw/quest-20261213-204825-871207-0011663.jpg",
        "logs/debug-frames/raw/quest-20261213-204825-871207-0012127.jpg",
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            sc = scan_forward_corridor(cv2.imread(str(p)))
            assert sc.center_blocked and not sc.dead_end and sc.best_steer_deg < 0.0, (
                f"Approved left bypass regressed on {rel}: {sc}"
            )

    # All 6 H45 clear controls must stay completely clear
    for rel in (
        "logs/wow-chapel-door-0.png",
        "logs/wow-chapel-leg-02.png",
        "logs/wow-chapel-leg-04.png",
        "logs/wow-zombie-loop-050.png",
        "logs/wow-zombie-loop-100.png",
        "logs/wow-turnin-shots/20261206-230536/walk-01-31.55-66.18.jpg",
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            sc = scan_forward_corridor(cv2.imread(str(p)))
            assert not sc.center_blocked, f"H45 clear control falsely blocked on {rel}: {sc}"


def test_minimap_rim_objective_arrow_and_pivot_detection():
    """OpenCV reads both the player arrow navy pivot and the inner-rim objective/POI tracking arrow."""
    # Synthetic rim tracking arrow test (independent of local screenshots)
    syn = np.full((960, 1280, 3), 24, dtype=np.uint8)
    _draw_shaded_wow_minimap_arrow(syn, 180.0)
    cx, cy = 1280 - 107, 113
    expected_obj = 35.0
    rx = int(round(cx + 72.0 * math.sin(math.radians(expected_obj))))
    ry = int(round(cy - 72.0 * math.cos(math.radians(expected_obj))))
    cv2.circle(syn, (rx, ry), 6, (185, 185, 185), -1)
    cv2.circle(syn, (rx, ry), 3, (115, 58, 52), -1)  # dark navy/blue core inside silver rim arrow
    got_obj = read_minimap_objective_bearing(syn)
    assert got_obj is not None
    err = abs(((got_obj - expected_obj + 180.0) % 360.0) - 180.0)
    assert err <= 4.0, f"expected={expected_obj}, got={got_obj}"

    piv = detect_minimap_pivot(syn)
    assert piv is not None and math.hypot(piv[0] - cx, piv[1] - cy) <= 10.0

    # Real Session 8 frames with rim tracking arrow + H45 control without rim arrow
    p1 = REPO_ROOT / "logs/debug-frames/raw/quest-20261213-204825-871207-0011526.jpg"
    p2 = REPO_ROOT / "logs/debug-frames/raw/quest-20261213-204825-871207-0011912.jpg"
    p_none = REPO_ROOT / "logs/wow-chapel-door-0.png"
    if p1.is_file():
        b1 = read_minimap_objective_bearing(cv2.imread(str(p1)))
        assert b1 is not None and abs(((b1 - 1.5 + 180.0) % 360.0) - 180.0) <= 6.0, f"11526 rim_obj={b1}"
    if p2.is_file():
        b2 = read_minimap_objective_bearing(cv2.imread(str(p2)))
        assert b2 is not None and abs(((b2 - 31.0 + 180.0) % 360.0) - 180.0) <= 6.0, f"11912 rim_obj={b2}"
    if p_none.is_file():
        assert read_minimap_objective_bearing(cv2.imread(str(p_none))) is None


def test_dead_end_cliff_turns_immediately_toward_minimap_objective():
    """On a dead-end cliff wall (0.72+ risk), CleanBot reacts on tick 1 without walking into the cliff
    and biases its +-82 deg turn toward the minimap rim objective arrow instead of away from it."""
    p = REPO_ROOT / "logs/debug-frames/raw/quest-20261213-204825-871207-0011470.jpg"
    if not p.is_file():
        return
    img = cv2.imread(str(p))
    snap = decode_lamp_frame(img)
    assert snap is not None

    bot = CleanBot(NavGraph(), mode="walk", vision_first=True)
    bot.setup_done = True
    bot.w_held = True
    bot.est_heading = 92.9
    bot.est_heading_at = 100.0
    bot.last_minimap_raw = 92.9
    bot.last_minimap_raw_at = 100.0
    bot.last_acquire_at = 100.0

    # Facing East (92.9 deg) into a steep cliff wall while minimap rim objective is North (3.1 deg -> -90 deg LEFT):
    # Bot must IMMEDIATELY release W and turn LEFT (~82 deg) on tick 1!
    res = bot.step(snap, img, now=100.0)
    assert res.state == "VISUAL_AVOID", f"Expected immediate dead-end VISUAL_AVOID, got {res}"
    assert any(c.op == "key_up" and c.key == "W" for c in res.commands), res.commands
    assert any(c.op == "key_tap" and c.key == "LEFT" and (c.hold_ms or 0) >= 300 for c in res.commands), res.commands
    assert "陡坡山壁" in res.reason and "死胡同" in res.reason


def test_screen_context_detects_modal_uis_death_popup_red_error_and_target_rings():
    """Round 2 user review fixes: detect modal menus, options, world map, death popup, quest dialogs,
    center-top red error text, close/behind combat target rings, and minimap clock occlusion."""
    from visor.games.wow_classic.screen_state import detect_screen_context

    cases = [
        ("logs/wow-awakening-complete-after.png", "quest_dialog"),
        ("logs/wow-awakening-dialog-after.png", "quest_dialog"),
        ("logs/wow-quest-destination-before.png", "quest_log"),
        ("logs/wow-ctm-save-after.png", "game_menu"),
        ("logs/wow-interface-before.png", "game_menu"),
        ("logs/wow-ctm-enable-after.png", "system_options"),
        ("logs/wow-interface-after.png", "system_options"),
        ("logs/wow-chapel-map-02-after.png", "world_map"),
        ("logs/wow-recovery-check-after.png", "death_popup"),
    ]
    for rel, expected_modal in cases:
        p = REPO_ROOT / rel
        if p.is_file():
            ctx = detect_screen_context(cv2.imread(str(p)))
            assert ctx.ui_modal == expected_modal, f"{rel}: expected {expected_modal}, got {ctx}"
            assert ctx.blocks_navigation is True

    # Red error text + melee/behind target rings + minimap clock occlusion
    p_c1 = REPO_ROOT / "logs/wow-combat-close-1.png"
    if p_c1.is_file():
        ctx = detect_screen_context(cv2.imread(str(p_c1)))
        assert ctx.ui_modal == "none"
        assert ctx.red_error_text is True
        assert ctx.target_melee_close is True and ctx.target_behind is True
        assert ctx.minimap_occluded is True

    p_err = REPO_ROOT / "logs/wow-zombie-loop-205.png"
    if p_err.is_file():
        ctx = detect_screen_context(cv2.imread(str(p_err)))
        assert ctx.ui_modal == "none" and ctx.red_error_text is True

    # Zero modal false positives on normal outdoor Session 8 gameplay
    p_s8 = REPO_ROOT / "logs/debug-frames/raw/quest-20261213-204825-871207-0011531.jpg"
    if p_s8.is_file():
        ctx = detect_screen_context(cv2.imread(str(p_s8)))
        assert ctx.ui_modal == "none" and ctx.minimap_occluded is False


def test_four_type_quest_markers_and_right_edge_gold_bang_steering():
    """Round 2 review fixes (lh_015 & ti_012): distinguish gold '!' / gold '?' / silver '?'
    and detect right-edge yellow '!' so CleanBot turns RIGHT toward available quest NPCs."""
    from visor.games.wow_classic.lamp_state import detect_quest_markers

    p_ti = REPO_ROOT / "logs/wow-turnin-shots/20261206-231420/gaveup-01-30.89-66.20.jpg"
    if p_ti.is_file():
        img = cv2.imread(str(p_ti))
        ms = detect_quest_markers(img, include_silver=True)
        kinds = {m.kind for m in ms}
        assert "gold_bang" in kinds, f"ti_012 right-edge yellow '!' missed: {ms}"
        assert "silver_qmark" in kinds, f"ti_012 center silver '?' missed: {ms}"
        gb = next(m for m in ms if m.kind == "gold_bang")
        assert gb.cx > img.shape[1] * 0.88 and gb.actionable is True

        # CleanBot must steer RIGHT toward the right-edge yellow '!' instead of turning LEFT away!
        snap = decode_lamp_frame(img)
        assert snap is not None
        bot = CleanBot(NavGraph(), mode="walk", vision_first=True)
        bot.setup_done = True
        bot.est_heading = 282.6
        bot.est_heading_at = 100.0
        bot.last_minimap_raw = 282.6
        bot.last_minimap_raw_at = 100.0
        bot.last_acquire_at = 100.0
        res = bot.step(snap, img, now=100.0)
        assert any(c.op == "key_tap" and c.key == "RIGHT" for c in res.commands), res

    p_npc = REPO_ROOT / "logs/wow-chapel-npc-02-after.png"
    if p_npc.is_file():
        ms = detect_quest_markers(cv2.imread(str(p_npc)), include_silver=True)
        assert any(m.kind == "gold_qmark" for m in ms), ms


def test_stone_walls_open_edge_escape_and_doorframe_backstep():
    """Round 2 obstacle fixes: same-color stone chapel walls (lh_049..051), wide-open right entrance
    in dead-end (lh_007), steep left hillside (lh_031), and nose-jam doorway backstep (lh_009/058/060)."""
    for rel in ("logs/wow-chapel-next-06.png", "logs/wow-chapel-next-07.png", "logs/wow-chapel-next-08.png"):
        p = REPO_ROOT / rel
        if p.is_file():
            sc = scan_forward_corridor(cv2.imread(str(p)))
            assert sc.center_blocked and sc.blocked_cue == "WALL", f"{rel}: got {sc}"

    p_edge = REPO_ROOT / "logs/wow-chapel-align-after.png"
    if p_edge.is_file():
        sc = scan_forward_corridor(cv2.imread(str(p_edge)))
        assert sc.center_blocked and sc.best_steer_deg > 0.0, f"lh_007 should steer RIGHT into open entrance: {sc}"

    for rel in ("logs/wow-chapel-center-after.png", "logs/wow-chapel-realign-1.png", "logs/wow-chapel-room-after.png"):
        p = REPO_ROOT / rel
        if p.is_file():
            sc = scan_forward_corridor(cv2.imread(str(p)))
            assert sc.center_blocked and sc.need_backstep is True, f"{rel} should set need_backstep=True: {sc}"

    p_hill = REPO_ROOT / "logs/wow-chapel-gate-01-before.png"
    if p_hill.is_file():
        sc = scan_forward_corridor(cv2.imread(str(p_hill)))
        assert sc.sector_risks[0] >= 0.78 and sc.sector_cues[0] == "CLIFF", sc


