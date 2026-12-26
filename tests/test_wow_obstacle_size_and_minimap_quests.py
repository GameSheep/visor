"""Tests for obstacle-size-aware avoidance (Problem 1) and pure-OpenCV minimap quest pins (Problems 2 & 3)."""

from __future__ import annotations

import cv2
import numpy as np

from visor.games.status_lamps import LampRow
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.experience_coach import VisualObjective
from visor.games.wow_classic.lamp_state import LampSnapshot
from visor.games.wow_classic.minimap_quests import (
    MinimapDotCluster,
    MinimapPin,
    MinimapQuestScan,
    detect_minimap_quest_pins,
)
from visor.games.wow_classic.visual_obstacle import VisualCorridorScan, analyze_obstacle_extent


def _base_snap(**over) -> LampSnapshot:
    r0 = LampRow(tuple([True] + [False] * 28), (640, 12), 10.0, (940, 12))
    kw = dict(
        row0=r0, ready=True, combat=False, hp_critical=False, need_food=False,
        hover_friendly=False, hover_corpse=False, hover_quest_enemy=False,
        hover_is_target=False, hover_suitable=False, target_dead=False,
        context_action=False, auto_interact=True, target_on_me=False,
        hover_on_me=False, need_water=False, beat=True, mode=0,
        dialog_open=False, target_attackable=False, service_panel=False,
        inventory_panel=False, object_needed=False,
        v2_ready=True, zone_hash=34528, x=48.3, y=85.9, has_coords=True,
        level=3, hp_pct=100, power_pct=100, quest_count=1,
        quest_strip_present=True, quest_remaining=12, mission_code=11,
    )
    kw.update(over)
    return LampSnapshot(**kw)


def _synth_minimap_frame(
    *,
    with_qmark: tuple[int, int] | None = None,
    with_bangs: list[tuple[int, int]] | None = None,
    with_dots: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Build a synthetic 1920x1080 frame with a textured top-right minimap and crisp pins."""
    frame = np.full((1080, 1920, 3), (38, 66, 52), dtype=np.uint8)
    # Minimap centered around (1799, 127) matching default detect_minimap_pivot anchor (w - 107*1.125, 113*1.125)
    cx, cy = 1800, 127
    rad = 104
    # Textured olive terrain inside minimap
    rng = np.random.default_rng(42)
    tex = rng.integers(-14, 15, (rad * 2, rad * 2, 3), dtype=np.int16)
    base = np.full((rad * 2, rad * 2, 3), (35, 78, 56), dtype=np.int16)
    mm = np.clip(base + tex, 0, 255).astype(np.uint8)
    frame[cy - rad : cy + rad, cx - rad : cx + rad] = mm
    # Draw navy player arrow pivot at (cx, cy) so detect_minimap_pivot locks exactly onto (cx, cy)
    cv2.circle(frame, (cx, cy), 4, (105, 50, 42), -1)

    # Yellow '?' turn-in icon (hooked top + open left cavity + bottom dot + black outline)
    if with_qmark is not None:
        qx, qy = cx + with_qmark[0], cy + with_qmark[1]
        cv2.rectangle(frame, (qx - 6, qy - 9), (qx + 6, qy + 9), (12, 12, 12), -1)
        # Top arch
        cv2.rectangle(frame, (qx - 4, qy - 7), (qx + 4, qy - 4), (15, 225, 245), -1)
        # Right hook curving down (leaving left cavity empty at rows -3..+2!)
        cv2.rectangle(frame, (qx + 1, qy - 4), (qx + 4, qy + 1), (15, 225, 245), -1)
        cv2.rectangle(frame, (qx - 1, qy), (qx + 2, qy + 3), (15, 225, 245), -1)
        # Bottom dot
        cv2.rectangle(frame, (qx - 1, qy + 5), (qx + 2, qy + 7), (15, 225, 245), -1)

    # Yellow '!' available quest icon (narrow solid vertical stem + dot + black outline)
    for dx, dy in (with_bangs or []):
        bx, by = cx + dx, cy + dy
        cv2.rectangle(frame, (bx - 4, by - 10), (bx + 4, by + 10), (12, 12, 12), -1)
        cv2.rectangle(frame, (bx - 2, by - 8), (bx + 2, by + 3), (15, 225, 245), -1)
        cv2.rectangle(frame, (bx - 2, by + 6), (bx + 2, by + 8), (15, 225, 245), -1)

    # Tiny ringed cyan quest-objective dots ('密密麻麻的小点')
    for dx, dy in (with_dots or []):
        px, py = cx + dx, cy + dy
        cv2.circle(frame, (px, py), 4, (10, 10, 10), -1)
        cv2.circle(frame, (px, py), 2, (215, 235, 110), -1)

    return frame


def test_obstacle_size_scales_turn_angle_and_clearance_steps():
    # 1) Small obstacle (1 blocked sector: thin tree/post) -> small turn & short 3-4 step walk
    r_small = (0.15, 0.15, 0.18, 0.25, 0.72, 0.20, 0.15, 0.15, 0.15)
    span, wfrac, sz, turn, steps, ws, wyd = analyze_obstacle_extent(
        r_small, center_risk=0.72, left_risk=0.19, right_risk=0.17,
        center_blocked=True, dead_end=False, best_steer_deg=22.0,
    )
    assert sz == "small" and span == 1
    assert 22.0 <= abs(turn) <= 42.0 and 2 <= steps <= 5 and 6.0 <= wyd <= 12.0

    # 2) Medium obstacle (4 blocked sectors: wagon/statue on left-center, right open) -> medium turn RIGHT & 5-8 steps
    r_med = (0.20, 0.30, 0.78, 0.85, 0.82, 0.65, 0.22, 0.18, 0.20)
    span, wfrac, sz, turn, steps, ws, wyd = analyze_obstacle_extent(
        r_med, center_risk=0.82, left_risk=0.64, right_risk=0.35,
        center_blocked=True, dead_end=False, best_steer_deg=33.0,
    )
    assert sz == "medium" and span == 4 and turn > 0
    assert 38.0 <= turn <= 68.0 and 5 <= steps <= 9 and 12.0 <= wyd <= 20.0

    # 3) Large obstacle (7 blocked sectors: wide building wall blocking left+center, only far right open)
    r_large = (0.85, 0.90, 0.90, 0.88, 0.88, 0.82, 0.76, 0.32, 0.28)
    span, wfrac, sz, turn, steps, ws, wyd = analyze_obstacle_extent(
        r_large, center_risk=0.88, left_risk=0.89, right_risk=0.63,
        center_blocked=True, dead_end=False, best_steer_deg=44.0,
    )
    assert sz == "large" and span == 7 and turn > 0
    assert 62.0 <= turn <= 96.0 and 9 <= steps <= 14 and wyd >= 20.0

    # 4) Huge / dead-end (9/9 blocked: nose jammed in wall) -> wide escape turn >= 108 deg
    r_huge = (0.90,) * 9
    span, wfrac, sz, turn, steps, ws, wyd = analyze_obstacle_extent(
        r_huge, center_risk=0.90, left_risk=0.90, right_risk=0.88,
        center_blocked=True, dead_end=True, best_steer_deg=82.0,
    )
    assert sz == "huge" and span == 9 and abs(turn) >= 108.0 and steps >= 9


def test_visual_avoid_never_turns_into_blocked_wall_and_uses_obstacle_size(monkeypatch):
    """Regression for row [354]: left=0.86 (wall), right=0.36 (open), goal behind-left -> MUST turn RIGHT!"""
    bot = CleanBot(mode="quest", vision_first=True)
    bot.setup_done = True
    bot.est_heading = 265.0
    bot.visual_block_streak = 2
    bot.visual_objective = VisualObjective(
        objective_id="test_wall_354", kind="mob_camp",
        target_x=50.5, target_y=88.5, compass_bearing_deg=140.0,
        est_dist_yd=20.0, description="test", source="guide",
        created_at=90.0, expires_at=200.0,
    )
    large_scan = VisualCorridorScan(
        valid=True,
        sector_risks=(0.88, 0.88, 0.86, 0.84, 0.88, 0.72, 0.34, 0.28, 0.30),
        center_risk=0.88, left_risk=0.86, right_risk=0.36,
        center_blocked=True, dead_end=False,
        best_sector=7, best_steer_deg=33.0, best_sector_risk=0.28,
        elapsed_ms=4.0, blocked_cue="WALL",
        obstacle_blocked_sectors=6, obstacle_width_frac=0.667,
        obstacle_size_class="large", recommended_turn_deg=76.0,
        recommended_walk_steps=12, recommended_walk_s=4.4, recommended_walk_yd=28.2,
    )
    monkeypatch.setattr(bot, "_heading", lambda frame, now: 265.0)
    monkeypatch.setattr(bot, "_scan_corridor", lambda *a, **kw: large_scan)
    monkeypatch.setattr(bot, "_plate_list", lambda frame, now: [])
    monkeypatch.setattr(bot, "_visible_quest_markers", lambda *a, **kw: [])

    snap = _base_snap(x=50.6, y=87.0)
    frame = np.full((1080, 1920, 3), 50, dtype=np.uint8)
    step = bot._handle_vision_first(snap, frame, now=100.0, w=1920, h=1080)
    assert step.state == "VISUAL_AVOID"
    turn_cmds = [c for c in step.commands if c.op == "key_tap" and c.key in ("LEFT", "RIGHT")]
    assert turn_cmds and turn_cmds[0].key == "RIGHT", f"Must turn RIGHT away from left=0.86 wall, got {step.commands}"
    assert "大障" in step.reason and "步" in step.reason
    assert bot.vision_detour_until >= 104.0, "Large building detour must hold long enough (~4.4s) to clear it"


def test_minimap_detects_yellow_qmark_bang_and_dense_quest_dots():
    # Place '?' SE (+32, +28), '!' NW (-28, -22), and 12 dense cyan dots in NE (+40..+72, -62..-24) + 1 SW outlier
    ne_dots = [
        (42, -55), (50, -48), (58, -56), (64, -44), (48, -36), (56, -32),
        (66, -36), (44, -44), (54, -42), (62, -50), (70, -46), (52, -60),
    ]
    sw_outlier = [(-68, 60)]
    frame = _synth_minimap_frame(
        with_qmark=(32, 28),
        with_bangs=[(-28, -22)],
        with_dots=ne_dots + sw_outlier,
    )
    scan = detect_minimap_quest_pins(frame)
    assert scan.valid is True
    assert scan.nearest_turnin is not None, "Must detect yellow '?' turn-in on minimap"
    assert 115.0 <= scan.nearest_turnin.bearing_deg <= 155.0
    assert scan.nearest_available is not None, "Must detect yellow '!' available quest on minimap"
    assert 295.0 <= scan.nearest_available.bearing_deg <= 345.0
    assert scan.mob_cluster is not None, "Must detect dense cluster of minimap quest dots"
    assert scan.mob_cluster.dot_count >= 10
    assert 25.0 <= scan.mob_cluster.bearing_deg <= 75.0, f"Dense NE cluster bearing wrong: {scan.mob_cluster}"


def test_clean_bot_uses_minimap_qmark_bang_and_mob_dots_for_quest_navigation():
    bot = CleanBot(mode="quest", vision_first=True)
    # 1) Yellow '?' turn-in on minimap overrides open kill quest when completed quest is nearby (<= 55 yd)
    bot.last_mm_quests = MinimapQuestScan(
        valid=True,
        turnins=(MinimapPin("turnin", 1820, 210, 120.0, 20.0, 21.0),),
        availables=(MinimapPin("available", 1775, 180, 340.0, 15.0, 16.0),),
        mob_cluster=MinimapDotCluster(1840, 170, 65.0, 52.0, 48.0, 11, 36),
        total_dots=36,
    )
    bot.last_mm_quests_at = 100.0
    snap_done = _base_snap(any_quest_complete=True, quest_count=2, quest_remaining=12)
    assert bot._needs_delivery(snap_done) is True

    # 2) Nearby yellow '!' available quest generates a minimap_bang quest_npc objective
    snap_open = _base_snap(any_quest_complete=False, quest_count=1, quest_remaining=12)
    obj_bang = bot._mission_anchor_fallback(snap_open, now=100.0)
    assert obj_bang is not None and obj_bang.source == "minimap_bang" and "黄叹号" in obj_bang.description

    # 3) After that '!' spot is cooled, falls through to the dense 11-dot minimap quest-mob cluster!
    bot._cool_mm_pin(obj_bang.target_x, obj_bang.target_y, now=100.0)
    obj_dots = bot._mission_anchor_fallback(snap_open, now=100.1)
    assert obj_dots is not None and obj_dots.source == "minimap_dots" and "11点" in obj_dots.description
