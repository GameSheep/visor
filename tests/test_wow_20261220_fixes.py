"""Regression tests for all issues uncovered in the 2026-12-20 13:55 live run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from tests.test_wow_multimodal_vision import _make_minimap_frame
from tests.test_wow_repair_camp import camp, plate
from visor.games.wow_classic.combat_pacing import CombatPacing
from visor.games.wow_classic.minimap_nav import OutdoorMinimapNavigator, ZoneMinimapModel
from visor.games.wow_classic.tirisfal_route import dist_yards
from visor.games.wow_classic.visual_depth import Depth3DScan
from visor.games.wow_classic.visual_flow import FlowObstacleScan
from visor.games.wow_classic.visual_fusion import fuse_visual_corridor
from visor.games.wow_classic.visual_learner import FEATURE_DIM, SectorTraversabilityModel
from visor.games.wow_classic.visual_obstacle import VisualCorridorScan
from visor.games.wow_classic.visual_structure import (
    StructuralMemory,
    extract_structural_signature,
)


def test_facing_error_wakes_wait_beats_stalemate_and_turns_decisively():
    """Back-to-mob facing errors must wake WAIT immediately, beat 4.5s stalemate, turn ~140 deg
    on try #1, combine RIGHT + S on try #2 (never pure S with zero turn), and auto-follow-up
    at 1.75s when a slow 2H swing has not re-emitted UI_ERROR_MESSAGE yet."""
    bot, snap, frame = camp()
    bot._plate_list = lambda *_: [plate(640)]
    mob = replace(
        snap,
        combat=True,
        target_on_me=True,
        target_in_melee=True,
        target_attackable=True,
        target_hp_pct=100,
        err_facing=True,
        error_seq=1,
        error_kind=1,
        target_seq=11,
    )

    # 1) Wake up immediately even if next_action_at is still 0.45s in the future!
    bot.next_action_at = 10.45
    bot.turn_busy_until = 9.0
    step1 = bot.step(mob, frame, 10.0)
    assert step1.state == "COMBAT"
    right_cmds = [c for c in step1.commands if c.op == "key_tap" and c.key == "RIGHT"]
    assert right_cmds and right_cmds[0].hold_ms >= 540, f"Turn #1 too small: {step1.commands}"

    # 2) Even if 5.0s stalemate elapsed, a fresh err_facing takes priority and combines RIGHT + S!
    bot.combat_progress_at = 5.0
    mob2 = replace(mob, error_seq=2)
    step2 = bot.step(mob2, frame, 12.0)
    assert step2.state == "COMBAT"
    keys2 = [c.key for c in step2.commands if c.op == "key_tap"]
    assert "RIGHT" in keys2 and "S" in keys2, f"Turn #2 must turn AND backstep: {step2.commands}"

    # 3) Fast 1.75s follow-up when err_facing cleared during a slow 3.6s 2H swing with 0 HP drop!
    mob3 = replace(mob, target_seq=12, error_seq=3)
    s_first = bot.step(mob3, frame, 20.0)
    assert any(c.key == "RIGHT" for c in s_first.commands)
    assert bot.combat_facing_errs == 1
    mob3_quiet = replace(mob3, err_facing=False)
    s_follow = bot.step(mob3_quiet, frame, 21.85)
    keys_f = [c.key for c in s_follow.commands if c.op == "key_tap"]
    assert "RIGHT" in keys_f and "S" in keys_f, f"Expected 1.75s follow-up turn: {s_follow}"


def test_addon_lua_matches_all_facing_phrases_and_short_lamp():
    lua = Path("visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    for kw in ("面对", "面朝", "背对", "前方", "in front", "behind"):
        assert kw in lua
    assert "VF.errFacingUntil=now+0.9" in lua


def test_minimap_nav_learns_walkable_samples_at_live_4_5hz_foot_speed():
    """Live scan() runs every ~0.22s (~1.54 yd/tick on foot). Cumulative walk anchor must
    accumulate travel to >=11 px behind the arrow and flip model_ready=True within seconds."""
    # Start from a legacy unbalanced zone model (pos=73, neg=0, bias=2.12 — exact 2026-12-20 file)
    legacy = ZoneMinimapModel(
        weights=[0.06, 0.17, -0.28, 0.33, 0.61, 0.48, 0.28, 0.0],
        bias=2.12,
        pos_count=73,
        neg_count=0,
    )
    nav = OutdoorMinimapNavigator(models={32560: legacy})
    frame = _make_minimap_frame(wall_east=True, water_north=False)

    # Walk North-West at realistic 7 yd/s sampled every 0.22s (~1.54 yd/tick) for 4.5s
    x, y = 65.0, 51.0
    t = 100.0
    last_scan = None
    for _ in range(22):
        last_scan = nav.scan(
            frame,
            zone_hash=32560,
            cur_heading_deg=315.0,
            pos=(x, y),
            aspect=(36.0, 24.0),
            now=t,
            allow_walk_learn=True,
        )
        t += 0.22
        x -= 1.09 / 36.0
        y -= 1.09 / 24.0

    m = nav.models[32560]
    assert m.neg_count >= 3, f"Walkable samples never accumulated at 4.5 Hz: neg={m.neg_count}"
    assert m.ready and last_scan is not None and last_scan.model_ready
    assert m.bias > -2.0, f"Single-class replay must not smash bias to -3.5: bias={m.bias}"


def test_visual_fusion_rescues_close_tree_trunk_while_still_vetoing_flat_fog():
    """f0046 regression: Depth 3D sees a close tree trunk (risk=1.0, close=0.75..0.94, open left
    flank) while OpenCV reports 0.03 OPEN and Flow is still 'walking' 0.0. Fusion must rescue
    the tree trunk and steer left, while still vetoing uniform flat-fog hallucinations."""
    cv_open = VisualCorridorScan(
        valid=True,
        sector_risks=(0.01, 0.02, 0.02, 0.01, 0.03, 0.03, 0.94, 0.28, 0.37),
        center_risk=0.03,
        left_risk=0.02,
        right_risk=0.42,
        center_blocked=False,
        dead_end=False,
        best_sector=4,
        best_steer_deg=0.0,
        best_sector_risk=0.03,
        elapsed_ms=2.0,
        sector_cues=("OPEN", "OPEN", "OPEN", "OPEN", "OPEN", "OPEN", "CLIFF", "OPEN", "OPEN"),
    )
    flow_walk = FlowObstacleScan(
        valid=True,
        motion_kind="walking",
        global_flow_mag=0.85,
        median_u=0.0,
        wall_contact=False,
        wall_slide_side=0,
        center_risk=0.0,
        sector_risks=(0.0,) * 9,
        contact_streak=0,
        elapsed_ms=2.0,
        ground_flow_v=0.45,
        sector_ttc_s=(8.0,) * 9,
    )
    depth_tree = Depth3DScan(
        valid=True,
        sector_risks=(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.36, 0.36),
        sector_closeness=(0.28, 0.28, 0.28, 0.26, 0.75, 0.89, 0.94, 0.0, 0.0),
        center_risk=1.0,
        left_risk=0.0,
        right_risk=0.79,
        center_blocked=True,
        dead_end=False,
        best_steer_deg=-26.0,
        open_valley_deg=-26.0,
        dropoff_ahead=False,
        slope_steepness=0.85,
    )
    fused_tree = fuse_visual_corridor(cv_open, depth=depth_tree, flow=flow_walk)
    assert fused_tree.center_blocked and fused_tree.center_risk >= 0.85
    assert fused_tree.best_steer_deg < -8.0, f"Must steer left around tree trunk: {fused_tree}"

    # Uniform flat-fog hallucination (identical across all 9 sectors, moderate closeness) stays vetoed!
    depth_fog = Depth3DScan(
        valid=True,
        sector_risks=(0.95,) * 9,
        sector_closeness=(0.68,) * 9,
        center_risk=0.95,
        left_risk=0.95,
        right_risk=0.95,
        center_blocked=True,
        dead_end=True,
        best_steer_deg=-82.0,
        open_valley_deg=None,
        dropoff_ahead=False,
        slope_steepness=0.95,
    )
    cv_all_open = replace(cv_open, sector_risks=(0.02,) * 9, sector_cues=("OPEN",) * 9)
    fused_fog = fuse_visual_corridor(cv_all_open, depth=depth_fog, flow=flow_walk)
    assert not fused_fog.center_blocked and not fused_fog.dead_end

    # Flat-fog with UI-masked s7/s8 == 0.0 (real WoW quest tracker mask!) must ALSO stay vetoed!
    depth_fog_ui_masked = replace(
        depth_fog,
        sector_risks=(0.82, 0.85, 0.85, 0.80, 0.82, 0.84, 0.86, 0.0, 0.0),
        sector_closeness=(0.56, 0.56, 0.56, 0.54, 0.55, 0.56, 0.58, 0.0, 0.0),
        center_risk=0.82,
    )
    fused_fog_ui = fuse_visual_corridor(cv_all_open, depth=depth_fog_ui_masked, flow=flow_walk)
    assert not fused_fog_ui.center_blocked and not fused_fog_ui.dead_end


def test_sector_model_online_update_resists_negative_skew():
    """150 consecutive clear forward_walk updates must not crush bias to -3.0."""
    X_pos = np.full((15, FEATURE_DIM), 1.0, dtype=np.float32)
    X_neg = np.full((15, FEATURE_DIM), -1.0, dtype=np.float32)
    X = np.vstack([X_pos, X_neg])
    y = np.array([1.0] * 15 + [0.0] * 15, dtype=np.float32)
    model = SectorTraversabilityModel.fit(X, y)
    for _ in range(150):
        model.online_update(np.full(FEATURE_DIM, -0.5, dtype=np.float32), 0.0)
    assert model.bias >= -1.25
    assert float(model.predict_proba(np.full(FEATURE_DIM, 1.0, dtype=np.float32))) >= 0.70


def test_structural_memory_rejects_open_hill_st1_overmatching():
    """Open rolling hillsides must classify as open_field (not steep_slope), and legacy
    zero-occupancy road_explore habits (like st_1) must never recall."""
    open_hill = VisualCorridorScan(
        valid=True,
        sector_risks=(0.10, 0.05, 0.03, 0.02, 0.02, 0.02, 0.03, 0.05, 0.08),
        center_risk=0.02,
        left_risk=0.03,
        right_risk=0.03,
        center_blocked=False,
        dead_end=False,
        best_sector=4,
        best_steer_deg=0.0,
        best_sector_risk=0.02,
        elapsed_ms=1.5,
        slope_continuity=0.68,
        corridor_width=9,
    )
    sig = extract_structural_signature(open_hill)
    assert sig is not None and sig.archetype == "open_field"

    legacy_st1 = {
        "habit_id": "st_1",
        "mode": "quest",
        "kind": "road_explore",
        "archetype": "steep_slope",
        "goal_bucket": "none",
        "canon_rel_deg": 25.0,
        "dist_yd": 40.0,
        "priority": 70,
        "vec": [0.25, 0.044, 0.007, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.972, 1.0, 0.617, 0.0, 0.0, 0.0],
        "wins": 11,
        "fails": 0,
        "uses": 20,
        "win_sites": [[32560.0, 61.0, 53.0], [32560.0, 65.0, 48.0]],
        "fail_sites": [],
    }
    mem = StructuralMemory([legacy_st1])
    assert len(mem.habits) == 0


def test_unmapped_probe_marches_outward_without_octagon_and_engages_safe_mob():
    """Consecutive empty objective_probe arrivals must drift straight outward (>150 yd in 8 hops)
    instead of rotating +47 deg into a closed 37-yd octagon, and safe-level in-range mobs after
    >=18s idle must be engaged rather than ignored."""
    bot, snap, frame = camp()
    base = replace(
        snap,
        quest_key=124,
        quest_remaining=7,
        target_is_quest=False,
        target_attackable=False,
        quest_count=1,
        combat_credits=0,
        level=7,
    )
    bot.step(base, frame, 1.0)
    bot.step(base, frame, 46.0)
    start = bot.unmapped_origin
    t = 47.0
    cur = start
    for _ in range(8):
        goal = (bot.quest_route[-1].x, bot.quest_route[-1].y)
        cur = goal
        res_arr = bot.step(replace(base, x=cur[0], y=cur[1]), frame, t)
        assert res_arr.state == "SCAN"
        t += 0.5
        res_next = bot.step(replace(base, x=cur[0], y=cur[1]), frame, t)
        assert res_next.state == "QUEST_REROUTE"
        t += 1.0

    net_yd = dist_yards(*start, *cur)
    assert net_yd >= 180.0, f"Probe still looping instead of marching outward: net={net_yd:.1f} yd"

    # Safe-level Lv.6 mob in range after >=18s without kills must be engaged, not ignored!
    bot.last_combat_kill_at = 0.0
    bat = replace(
        base,
        x=cur[0],
        y=cur[1],
        target_attackable=True,
        target_in_follow=True,
        target_level=6,
        target_hp_pct=100,
        hp_pct=100,
    )
    res_eng = bot.step(bat, frame, t + 1.0)
    assert res_eng.state == "ENGAGE", f"Ignored safe-level mob during unmapped probe: {res_eng}"


def test_stale_tick_plates_expire_and_warrior_rest_threshold_relaxed():
    bot, snap, frame = camp()
    bot.tick_plates = [plate(640)]
    bot.last_plates_cache = [(640, 360, 80, 10)]
    bot.tick_plates_at = 10.0
    bot.step(snap, frame, 10.6)
    assert bot.tick_plates == [] and bot.last_plates_cache == []

    # Non-mana Warrior should NOT sit at 78% HP in open field, and rests at 60% up to 88%
    pace = CombatPacing(mana=False)
    hp_min, hp_goal, mp_min, mp_goal = pace.limits(50, 85, camp=False)
    assert hp_min == 68 and hp_goal == 88 and mp_min == 0 and mp_goal == 0
