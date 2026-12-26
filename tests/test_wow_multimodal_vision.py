"""Comprehensive tests for A+B+C multimodal vision fusion:
  - Layer A: Self-supervised 2D Outdoor Minimap Reader & Navigator (`minimap_nav.py`)
  - Layer B: Continuous-Video Optical Flow 3D Engine (`visual_flow.py`)
  - Layer C: Async Monocular 3D Depth ONNX Engine (`visual_depth.py`)
  - Fusion & CleanBot integration (`visual_fusion.py`, `clean_bot.py`)
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import cv2
import numpy as np

from tests.test_wow_quest_plan import scenario
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.minimap_nav import (
    MinimapNavScan,
    OutdoorMinimapNavigator,
    _compute_minimap_features_and_prior,
    _extract_outdoor_patch,
)
from visor.games.wow_classic.visual_depth import (
    DEFAULT_DEPTH_MODEL_PATH,
    AsyncDepth3DEngine,
    Depth3DScan,
    analyze_depth_map,
)
from visor.games.wow_classic.visual_flow import FlowObstacleScan, OpticalFlow3DEngine
from visor.games.wow_classic.visual_fusion import fuse_visual_corridor
from visor.games.wow_classic.visual_obstacle import VisualCorridorScan


def _make_minimap_frame(
    *,
    w: int = 1280,
    h: int = 960,
    bg_bgr: tuple[int, int, int] = (75, 130, 165),  # warm yellow desert road/plain
    wall_bgr: tuple[int, int, int] = (45, 58, 128),  # dark terracotta cliff/building
    wall_east: bool = True,
    water_north: bool = False,
    indoor: bool = False,
) -> np.ndarray:
    """Render a 1280x960 frame with a crisp outdoor (or indoor) minimap in the exact WoW ROI."""
    frame = np.full((h, w, 3), (40, 45, 50), dtype=np.uint8)
    cx, cy, rad = w - 110, 116, 76
    yy, xx = np.ogrid[:h, :w]
    in_disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= (rad - 2) ** 2

    if indoor:
        frame[in_disc] = (6, 6, 6)
        # Small grey room in center
        in_room = (np.abs(xx - cx) <= 14) & (np.abs(yy - cy) <= 14)
        frame[in_room] = (90, 90, 90)
        return frame

    rng = np.random.default_rng(23)
    noise = rng.integers(-6, 7, size=(h, w, 1), dtype=np.int16)
    base = np.full((h, w, 3), bg_bgr, dtype=np.int16) + noise
    frame[in_disc] = np.clip(base, 0, 255).astype(np.uint8)[in_disc]

    if wall_east:
        # Solid mountain/building wall covering East half (x >= cx + 16, y in [cy - 50, cy + 50])
        east_wall = in_disc & (xx >= cx + 16) & (yy >= cy - 52) & (yy <= cy + 52)
        wpatch = np.full((h, w, 3), wall_bgr, dtype=np.int16) + rng.integers(-12, 13, size=(h, w, 1), dtype=np.int16)
        frame[east_wall] = np.clip(wpatch, 0, 255).astype(np.uint8)[east_wall]
        # Sharp dark cliff/roof border line along x = cx + 16
        border = in_disc & (xx >= cx + 14) & (xx <= cx + 18) & (yy >= cy - 52) & (yy <= cy + 52)
        frame[border] = (20, 22, 28)

    if water_north:
        # Smooth deep-blue lake covering North band (y <= cy - 18)
        lake = in_disc & (yy <= cy - 18)
        frame[lake] = (158, 92, 34)  # BGR deep blue water

    # Player arrow at center
    cv2.circle(frame, (cx, cy), 4, (235, 235, 235), -1)
    return frame


def test_minimap_nav_learns_zone_terrain_and_routes_around_obstacles(tmp_path: Path) -> None:
    """Layer A: OutdoorMinimapNavigator must detect water/buildings zero-shot, self-learn
    arbitrary biome palettes online from GPS walk/wall feedback, route via 2D Dijkstra,
    persist cleanly, and ignore indoor black-void minimaps."""
    nav = OutdoorMinimapNavigator()

    # 1) Indoor black-void minimap must NOT be claimed as outdoor
    indoor_f = _make_minimap_frame(indoor=True)
    sc_in = nav.scan(indoor_f, zone_hash=32560, cur_heading_deg=0.0, now=1.0)
    assert not sc_in.valid and not sc_in.is_outdoor

    # 2) Zero-shot blue water lake detection in North
    lake_f = _make_minimap_frame(wall_east=False, water_north=True)
    sc_lake = nav.scan(lake_f, zone_hash=88001, cur_heading_deg=0.0, goal_bearing_deg=0.0, now=2.0)
    assert sc_lake.valid and sc_lake.is_outdoor
    assert sc_lake.ray_clear_yd[0] < 18.0, f"North lake missed: {sc_lake.ray_clear_yd[0]}"
    assert sc_lake.ray_clear_yd[18] > 30.0, f"South open ground falsely blocked: {sc_lake.ray_clear_yd[18]}"
    assert sc_lake.goal_blocked and sc_lake.suggested_bearing_deg is not None

    # 3) Self-supervised learning on a bright yellow desert biome with terracotta East cliff
    desert_f = _make_minimap_frame(wall_east=True, water_north=False)
    zone = 99100
    t = 10.0
    # Feed 4 walkable GPS moves along North-West open plain + 4 blocked contacts facing East (90 deg)
    nav.scan(desert_f, zone_hash=zone, cur_heading_deg=315.0, pos=(50.0, 50.0), now=t, allow_walk_learn=False)
    for i in range(4):
        t += 1.0
        # Walk ~6 yd NW (dx = -4.2 yd, dy = -4.2 yd)
        px = 50.0 - (i + 1) * 0.14
        py = 50.0 - (i + 1) * 0.18
        nav.scan(desert_f, zone_hash=zone, cur_heading_deg=315.0, pos=(px, py), now=t, allow_walk_learn=True)
    for i in range(4):
        t += 5.0
        pos_i = (50.0, 50.0 + i * 0.2)
        nav.scan(desert_f, zone_hash=zone, cur_heading_deg=90.0, pos=pos_i, now=t, allow_walk_learn=False)
        assert nav.record_blocked_ahead(zone, pos_i, 90.0, t + 0.1, dist_ahead_yd=12.0)

    sc_learned = nav.scan(
        desert_f, zone_hash=zone, cur_heading_deg=90.0, goal_bearing_deg=90.0, pos=(49.0, 49.0), now=t + 1.0
    )
    assert sc_learned.valid and sc_learned.model_ready
    assert sc_learned.ray_clear_yd[9] < 16.0, f"East cliff not learned: {sc_learned.ray_clear_yd[9]}"
    assert sc_learned.ray_clear_yd[27] > 30.0, f"West open plain falsely blocked: {sc_learned.ray_clear_yd[27]}"
    assert sc_learned.goal_blocked and sc_learned.suggested_bearing_deg is not None
    assert len(sc_learned.forward_sector_risks) == 9

    # 4) JSON persistence round-trip
    out_p = tmp_path / "minimap_model.json"
    nav.save(out_p)
    assert not nav.dirty
    loaded = OutdoorMinimapNavigator.load(out_p)
    assert zone in loaded.models and loaded.models[zone].ready


def test_optical_flow_3d_looming_turn_rejection_and_wall_contact() -> None:
    """Layer B: OpticalFlow3DEngine must detect skin-invariant looming on approaching obstacles,
    suppress pure camera turns, and flag immediate wall contact / lateral wall grinding."""
    rng = np.random.default_rng(11)
    tex = cv2.GaussianBlur(rng.integers(25, 220, size=(720, 1280, 3), dtype=np.uint8), (9, 9), 0)

    def _zoom_left(img: np.ndarray, scale: float) -> np.ndarray:
        h, w = img.shape[:2]
        cx, cy = w * 0.5, h * 0.31
        M = np.array([[scale, 0.0, cx * (1.0 - scale)], [0.0, scale, cy * (1.0 - scale)]], dtype=np.float32)
        zoomed = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        out = img.copy()
        out[:, : int(w * 0.58)] = zoomed[:, : int(w * 0.58)]
        return out

    eng = OpticalFlow3DEngine()
    f0 = tex
    f1 = _zoom_left(f0, 1.07)
    f2 = _zoom_left(f1, 1.07)
    eng.update(f0, 1.0, w_held=True)
    eng.update(f1, 1.1, w_held=True)
    s_loom = eng.update(f2, 1.2, w_held=True)
    assert s_loom.valid and s_loom.motion_kind == "walking"
    assert s_loom.sector_risks[4] >= 0.45 and s_loom.sector_ttc_s[4] < 1.8
    assert max(s_loom.sector_risks[6:]) <= 0.10, f"Open right side falsely alarmed: {s_loom.sector_risks}"

    # Pure camera turn -> zero risk
    eng.reset()
    eng.update(f0, 2.0, w_held=True)
    s_turn = eng.update(np.roll(f0, -34, axis=1), 2.1, w_held=True)
    assert s_turn.valid and s_turn.motion_kind == "turning"
    assert max(s_turn.sector_risks) == 0.0

    # Wall contact (W held, identical frames) -> wall_contact + elevated center risk
    eng.reset()
    eng.update(f0, 3.0, w_held=True)
    eng.update(f0, 3.1, w_held=True)
    eng.update(f0, 3.2, w_held=True)
    s_hit = eng.update(f0, 3.3, w_held=True)
    assert s_hit.valid and s_hit.wall_contact and s_hit.contact_streak >= 2
    assert s_hit.center_risk >= 0.55

    # Lateral wall slide (small uniform horizontal drift, zero radial expansion)
    eng.reset()
    eng.update(f0, 4.0, w_held=True)
    s_slide = eng.update(np.roll(f0, -10, axis=1), 4.1, w_held=True)
    assert s_slide.valid and s_slide.motion_kind in ("wall_slide", "turning")


def test_depth_3d_geometry_and_graceful_fallback(tmp_path: Path) -> None:
    """Layer C: Pure 3D depth geometry must separate open roads, flank walls, full-screen close
    vertical walls, and drop-offs; missing ONNX file must degrade gracefully with zero errors."""
    sz = 112
    yy = np.linspace(0.0, 1.0, sz, dtype=np.float32)[:, None]

    # 1) Open flat road (smooth receding disparity from 0.25 at horizon to 2.5 at foreground)
    d_open = np.repeat(0.25 + 2.25 * yy, sz, axis=1)
    s_open = analyze_depth_map(d_open, apply_ui_mask=False)
    assert s_open.valid and not s_open.center_blocked and not s_open.dead_end

    # 2) Close vertical wall covering left + center (constant high disparity 2.2), deep open valley on right
    d_flank = d_open.copy()
    d_flank[:, : int(sz * 0.62)] = 2.20
    s_flank = analyze_depth_map(d_flank, apply_ui_mask=False)
    assert s_flank.valid and s_flank.center_blocked and not s_flank.dead_end
    assert s_flank.left_risk > s_flank.right_risk + 0.35
    assert s_flank.open_valley_deg is not None and s_flank.open_valley_deg > 10.0

    # 3) Full-screen flat vertical cliff right in front of nose (high p5/p95, no upward recession)
    d_wall = np.full((sz, sz), 1.40, dtype=np.float32) + np.linspace(0.0, 0.12, sz, dtype=np.float32)[:, None]
    s_wall = analyze_depth_map(d_wall, apply_ui_mask=False)
    assert s_wall.valid and s_wall.center_blocked and s_wall.dead_end

    # 4) Cliff drop-off ahead (foreground center plunges deep while sides stay close)
    d_drop = d_open.copy()
    d_drop[int(sz * 0.60) :, int(sz * 0.38) : int(sz * 0.62)] = 0.25
    s_drop = analyze_depth_map(d_drop, apply_ui_mask=False)
    assert s_drop.valid and s_drop.dropoff_ahead

    # 5) Graceful fallback when ONNX weights are absent
    missing = AsyncDepth3DEngine(model_path=tmp_path / "does_not_exist.onnx")
    assert not missing.available
    missing.submit(np.zeros((720, 1280, 3), dtype=np.uint8), 1.0)
    assert not missing.latest(1.1).valid
    missing.close()

    # 6) Optional live ONNX verification if quantized weights + real raw WoW frames exist locally
    valley_p = Path("logs/debug-frames/raw/quest-20261213-204825-871207-0011453.jpg")
    cliff_p = Path("logs/debug-frames/raw/quest-20261215-215617-075220-0000184.jpg")
    if DEFAULT_DEPTH_MODEL_PATH.is_file() and valley_p.is_file() and cliff_p.is_file():
        eng = AsyncDepth3DEngine(model_path=DEFAULT_DEPTH_MODEL_PATH)
        try:
            assert eng.available
            v_img = cv2.imread(str(valley_p))
            c_img = cv2.imread(str(cliff_p))
            dv = eng.analyze_frame(v_img, now=1.0)
            dc = eng.analyze_frame(c_img, now=2.0)
            assert (
                dv.valid
                and not dv.center_blocked
                and dv.center_risk <= 0.10
                and dv.sector_risks[0] >= 0.45
                and dv.sector_risks[8] >= 0.30
            )
            assert dc.valid and dc.center_blocked and dc.dead_end

            # Verify non-blocking background thread completes and serves latest()
            eng.submit(c_img, 3.0, heading_deg=90.0)
            got = None
            for _ in range(40):
                got = eng.latest(3.1, cur_heading_deg=92.0)
                if got.valid:
                    break
                time.sleep(0.025)
            assert got is not None and got.valid and got.dead_end
            # Heading mismatch > 20 deg must invalidate stale depth frame
            assert not eng.latest(3.1, cur_heading_deg=140.0).valid
        finally:
            eng.close()


def test_multimodal_fusion_and_cleanbot_abc_integration() -> None:
    """Fusion layer must:
      1. Pass through cv_scan unchanged when A/B/C are inactive.
      2. Catch smooth walls OpenCV missed via Depth 3D or Optical Flow + Minimap fallback (J1900).
      3. Relieve OpenCV muddy-grass false alarms when Depth 3D sees a deep open valley.
      4. Wire cleanly into CleanBot (minimap 360-deg passmap feed, blocked learning, diag, close).
    """
    base_open = VisualCorridorScan(
        valid=True,
        sector_risks=(0.15,) * 9,
        center_risk=0.15,
        left_risk=0.15,
        right_risk=0.15,
        center_blocked=False,
        dead_end=False,
        best_sector=4,
        best_steer_deg=0.0,
        best_sector_risk=0.15,
        elapsed_ms=2.0,
        sector_cues=("OPEN",) * 9,
    )
    # 1) No extra layers -> identical pass-through
    assert fuse_visual_corridor(base_open) == base_open

    # 2) Depth 3D catches smooth close wall that OpenCV missed (center 0.15 -> blocked!)
    depth_wall = Depth3DScan(
        valid=True,
        sector_risks=(0.90, 0.90, 0.90, 0.90, 0.88, 0.85, 0.10, 0.05, 0.05),
        sector_closeness=(0.85, 0.85, 0.85, 0.85, 0.82, 0.78, 0.20, 0.15, 0.15),
        center_risk=0.88,
        left_risk=0.90,
        right_risk=0.33,
        center_blocked=True,
        dead_end=False,
        best_steer_deg=35.0,
        open_valley_deg=35.0,
        dropoff_ahead=False,
        slope_steepness=0.90,
    )
    f_wall = fuse_visual_corridor(base_open, depth=depth_wall)
    assert f_wall.center_blocked and f_wall.best_steer_deg > 10.0

    # 3) Depth 3D relieves OpenCV false grass/mud alarm in an open valley
    base_false_alarm = replace(
        base_open,
        sector_risks=(0.85, 0.75, 0.80, 0.85, 0.88, 0.82, 0.80, 0.85, 0.85),
        center_risk=0.88,
        center_blocked=True,
        sector_cues=("CLIFF",) * 9,
    )
    depth_valley = Depth3DScan(
        valid=True,
        sector_risks=(0.65, 0.35, 0.08, 0.02, 0.00, 0.04, 0.30, 0.78, 0.82),
        sector_closeness=(0.65, 0.45, 0.25, 0.20, 0.18, 0.22, 0.45, 0.72, 0.75),
        center_risk=0.00,
        left_risk=0.15,
        right_risk=0.37,
        center_blocked=False,
        dead_end=False,
        best_steer_deg=0.0,
        open_valley_deg=0.0,
        dropoff_ahead=False,
        slope_steepness=0.05,
    )
    f_valley = fuse_visual_corridor(base_false_alarm, depth=depth_valley)
    assert not f_valley.center_blocked and f_valley.center_risk <= 0.38

    # 4) J1900 fallback (no Depth 3D): Optical Flow + Learned Minimap rescue
    flow_hit = FlowObstacleScan(
        valid=True,
        motion_kind="walking",
        sector_risks=(0.75, 0.78, 0.80, 0.82, 0.84, 0.70, 0.0, 0.0, 0.0),
        sector_ttc_s=(0.9, 0.9, 0.8, 0.8, 0.7, 1.1, 99.0, 99.0, 99.0),
        center_risk=0.84,
        global_flow_mag=3.2,
        ground_flow_v=2.0,
        median_u=0.1,
        wall_contact=False,
        wall_slide_side=0,
        contact_streak=0,
        elapsed_ms=0.8,
    )
    mm_hit = MinimapNavScan(
        valid=True,
        is_outdoor=True,
        occluded=False,
        ray_clear_yd=(10.0,) * 36,
        ray_near_risk=(0.80,) * 36,
        ray_mid_risk=(0.80,) * 36,
        forward_sector_risks=(0.80, 0.80, 0.80, 0.82, 0.85, 0.75, 0.10, 0.08, 0.08),
        goal_clear_yd=10.0,
        goal_blocked=True,
        suggested_bearing_deg=130.0,
        best_open_bearing_deg=130.0,
        model_ready=True,
    )
    f_j1900 = fuse_visual_corridor(base_open, depth=None, flow=flow_hit, minimap=mm_hit)
    assert f_j1900.center_blocked and f_j1900.best_steer_deg > 10.0

    # 5) End-to-end CleanBot wiring: minimap scan -> passmap + blocked learning + close()
    _, snap_base, _ = scenario()
    snap = replace(snap_base, zone_hash=99200, x=50.0, y=50.0, has_coords=True, ready=True, combat=False)
    bot = CleanBot(mode="quest", vision_first=True)
    desert_f = _make_minimap_frame(wall_east=True)
    bot.est_heading = 90.0
    bot.w_held = True
    bot._update_multimodal_perception(snap, desert_f, 10.0, minimap_hdg=90.0, walking=True)
    assert bot.last_minimap_scan is not None and bot.last_minimap_scan.valid
    assert bot._record_corridor_blocked(snap, 90.0, 10.5, "wall_pin", frame=desert_f) is False or bot.minimap_nav.updates >= 1
    assert bot.minimap_nav.updates >= 1
    bot.interrupt_observation()
    bot.close()


def test_round6_dimmed_neutral_bars_friendly_ring_closeup_npc_and_unbiased_heading() -> None:
    """Round 6 209-image review audit fixes:
      1. Unbiased dark-navy pivot heading: no CCW bevel-shading drag on synthetic & real arrows.
      2. Unselected dimmed neutral yellow nameplate bars (`dim_neutral_bars`) detected cleanly
         with zero false positives on grass/cliffs, and wired into ScreenContext + CleanBot.
      3. Close-up friendly NPC green ground ring (`friendly_ring_close`) and giant golden quest
         marker (`near_quest_npc`) suppress bogus obstacle steering cleanly (<10ms).
      4. Safety-first fusion preserves `need_backstep` doorway gaps and rejects overhanging canopies.
    """
    from visor.games.wow_classic.lamp_state import (
        detect_enemy_nameplates,
        dim_neutral_bars,
        read_minimap_facing,
    )
    from visor.games.wow_classic.screen_state import detect_screen_context

    # 1) Synthetic olive-gold dimmed neutral nameplate bar with dark 1-2px border (matches WoW 1.12)
    f_bar = np.full((960, 1280, 3), (38, 66, 52), dtype=np.uint8)
    # Dark border + olive-gold bar at center-front melee band (x=470..602, y=268..276)
    cv2.rectangle(f_bar, (468, 266), (604, 277), (12, 14, 14), -1)
    cv2.rectangle(f_bar, (470, 269), (602, 275), (16, 105, 110), -1)
    assert detect_enemy_nameplates(f_bar) == []
    dim_hits = dim_neutral_bars(f_bar, [])
    assert len(dim_hits) == 1, f"Dimmed neutral bar missed: {dim_hits}"
    ctx_bar = detect_screen_context(f_bar)
    assert ctx_bar.ui_modal == "none"
    assert ctx_bar.near_attackable_mob is True
    assert ctx_bar.near_mob_rel_deg is not None and abs(ctx_bar.near_mob_rel_deg) <= 15.0

    # Pure grass/olive noise with no dark-bordered horizontal bar must NOT trigger dim_neutral_bars
    rng = np.random.default_rng(7)
    f_grass = np.zeros((960, 1280, 3), dtype=np.uint8)
    f_grass[:, :, 0] = rng.integers(10, 35, size=(960, 1280), dtype=np.uint8)
    f_grass[:, :, 1] = rng.integers(80, 125, size=(960, 1280), dtype=np.uint8)
    f_grass[:, :, 2] = rng.integers(85, 130, size=(960, 1280), dtype=np.uint8)
    assert dim_neutral_bars(f_grass, []) == []

    # 2) Synthetic friendly NPC selected (green target frame + green ground ring in front)
    f_fr = np.full((960, 1280, 3), (35, 42, 40), dtype=np.uint8)
    # Target unit frame green name plate + green HP bar at standard 1280x960 top-left coords
    f_fr[31:53, 369:502] = (20, 165, 30)
    f_fr[55:70, 369:502] = (20, 175, 25)
    # Hollow bright-green ground selection ring directly ahead of player
    cv2.ellipse(f_fr, (610, 580), (96, 48), 0, 0, 360, (35, 225, 45), 10)
    ctx_fr = detect_screen_context(f_fr)
    assert ctx_fr.target_kind == "friendly"
    assert ctx_fr.target_ring_color == "green"
    assert ctx_fr.friendly_ring_close is True
    assert ctx_fr.near_quest_npc is True
    assert ctx_fr.target_melee_close is False and ctx_fr.near_attackable_mob is False

    # 3) Doorway backstep gap preservation in fusion: depth/minimap must NOT erase need_backstep
    cv_door = VisualCorridorScan(
        valid=True,
        sector_risks=(0.88, 0.85, 0.90, 0.95, 0.92, 0.94, 0.08, 0.82, 0.88),
        center_risk=0.92,
        left_risk=0.90,
        right_risk=0.61,
        center_blocked=True,
        dead_end=False,
        best_sector=6,
        best_steer_deg=36.0,
        best_sector_risk=0.08,
        elapsed_ms=2.0,
        sector_cues=("WALL", "WALL", "WALL", "WALL", "WALL", "WALL", "OPEN", "WALL", "WALL"),
        need_backstep=True,
    )
    depth_dead = Depth3DScan(
        valid=True,
        sector_risks=(0.95,) * 9,
        sector_closeness=(0.92,) * 9,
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
    fused_door = fuse_visual_corridor(cv_door, depth=depth_dead)
    assert fused_door.need_backstep is True
    assert fused_door.best_steer_deg > 15.0 and fused_door.sector_risks[6] <= 0.25

    # 4) Overhanging tree canopy at top of depth map must NOT trigger flat-cliff false wall
    sz = 112
    yy = np.linspace(0.0, 1.0, sz, dtype=np.float32)[:, None]
    d_canopy = np.repeat(0.20 + 2.10 * yy, sz, axis=1)
    # Close tree canopy hanging in top 25% of frame while middle/horizon remains open and distant
    d_canopy[: int(sz * 0.28), :] = 1.95
    s_canopy = analyze_depth_map(d_canopy, apply_ui_mask=False)
    assert s_canopy.valid and not s_canopy.center_blocked

    # 5) Real user-annotated screenshots verification (when present locally)
    p_ctm = Path("logs/wow-ctm-test-0.png")
    p_z115 = Path("logs/wow-zombie-loop-115.png")
    p_exit = Path("logs/wow-exit-turn-0.png")
    p_npc = Path("logs/wow-awakening-dialog-before.png")
    p_h = Path("logs/debug-frames/raw/quest-20261213-204825-871207-0011943.jpg")
    if p_ctm.is_file():
        img = cv2.imread(str(p_ctm))
        assert len(dim_neutral_bars(img, [])) >= 1
        ctx = detect_screen_context(img)
        assert ctx.near_attackable_mob is True and ctx.target_kind == "neutral"
    if p_z115.is_file():
        img = cv2.imread(str(p_z115))
        assert len(dim_neutral_bars(img, [])) >= 1
        ctx = detect_screen_context(img)
        assert ctx.near_attackable_mob is True
    if p_exit.is_file():
        ctx = detect_screen_context(cv2.imread(str(p_exit)))
        assert ctx.friendly_ring_close is True and ctx.near_quest_npc is True and ctx.minimap_occluded is True
    if p_npc.is_file():
        ctx = detect_screen_context(cv2.imread(str(p_npc)))
        assert ctx.near_quest_npc is True and ctx.friendly_ring_close is False
    if p_h.is_file():
        hdg = read_minimap_facing(cv2.imread(str(p_h)))
        assert hdg is not None and 213.5 <= hdg <= 220.0, f"Expected unbiased ~215-217 deg, got {hdg}"


def test_round7_cross_biome_online_video_generalization() -> None:
    """Round 7 multi-biome online gameplay learning fixes:
      1. `locate_minimap_circle()` + `read_minimap_facing()` auto-adapt to 16:9 (1280x720) non-stock
         UI scale AND isolate the player arrow on bright white snow terrain via its dark outline ring.
      2. `detect_screen_context()` recognizes 16:9 full-screen World Map (including Questie overlays)
         and rejects warm low-contrast red-desert dusk scenes as false `game_menu`/`death_popup`.
      3. `fuse_visual_corridor()` 3-sensor live-video consensus relieves cross-biome 2D false blocks,
         vetoes monocular flat-fog depth hallucinations during verified smooth walking, relieves
         open darkened doorways under building roofs, and still blocks real walls when static or in contact.
    """
    from visor.games.wow_classic.lamp_state import locate_minimap_circle, read_minimap_facing
    from visor.games.wow_classic.screen_state import detect_screen_context

    # 1a) 16:9 1280x720 custom UI-scale circular minimap at non-stock center (1214, 72, r=52)
    f169 = np.full((720, 1280, 3), (38, 56, 36), dtype=np.uint8)
    mm_cx, mm_cy, mm_r = 1214, 72, 52
    cv2.circle(f169, (mm_cx, mm_cy), mm_r + 4, (55, 78, 92), -1)
    cv2.circle(f169, (mm_cx, mm_cy), mm_r, (42, 72, 48), -1)
    cv2.circle(f169, (mm_cx, mm_cy), mm_r, (145, 168, 182), 2)
    # Draw small-scale player arrow pointing East (90 deg): white triangle + compact navy pivot
    pts_east = np.array([[mm_cx + 8, mm_cy], [mm_cx - 2, mm_cy - 4], [mm_cx - 2, mm_cy + 4]], np.int32)
    cv2.fillConvexPoly(f169, pts_east, (215, 215, 215))
    cv2.circle(f169, (mm_cx - 3, mm_cy), 2, (92, 44, 34), -1)
    loc = locate_minimap_circle(f169)
    assert loc is not None
    assert abs(loc[0] - mm_cx) <= 4.0 and abs(loc[1] - mm_cy) <= 4.0 and abs(loc[2] - mm_r) <= 5.0
    hdg_e = read_minimap_facing(f169)
    assert hdg_e is not None and abs(((hdg_e - 90.0 + 180.0) % 360.0) - 180.0) <= 15.0, f"got {hdg_e}"

    # 1b) Bright white snow minimap (Dun Morogh): white arrow ringed by dark outline pointing North (0 deg)
    f_snow = np.full((720, 1280, 3), (170, 172, 174), dtype=np.uint8)
    cv2.circle(f_snow, (mm_cx, mm_cy), mm_r + 3, (95, 105, 115), -1)
    cv2.circle(f_snow, (mm_cx, mm_cy), mm_r, (176, 178, 180), -1)
    cv2.circle(f_snow, (mm_cx, mm_cy), mm_r, (45, 55, 65), 2)
    # Dark 1px outline around North-pointing arrow + white interior tip + dark tail core
    pts_outer = np.array([[mm_cx, mm_cy - 7], [mm_cx - 5, mm_cy + 5], [mm_cx + 5, mm_cy + 5]], np.int32)
    cv2.polylines(f_snow, [pts_outer], True, (42, 44, 46), 2)
    pts_inner = np.array([[mm_cx, mm_cy - 5], [mm_cx - 3, mm_cy + 1], [mm_cx + 3, mm_cy + 1]], np.int32)
    cv2.fillConvexPoly(f_snow, pts_inner, (208, 210, 212))
    cv2.circle(f_snow, (mm_cx, mm_cy + 3), 2, (28, 30, 36), -1)
    hdg_n = read_minimap_facing(f_snow)
    assert hdg_n is not None and abs(((hdg_n - 0.0 + 180.0) % 360.0) - 180.0) <= 20.0, f"got {hdg_n}"

    # 2a) 16:9 World Map with black pillarbox sides & warm parchment map center
    f_wmap = np.full((720, 1280, 3), (10, 10, 12), dtype=np.uint8)
    # Warm parchment map region in center (x=140..1140, y=60..660) with dark top title bar
    f_wmap[68:665, 165:1115] = (118, 152, 184)
    f_wmap[0:58, :] = (16, 16, 18)
    ctx_wm = detect_screen_context(f_wmap)
    assert ctx_wm.ui_modal == "world_map" and ctx_wm.blocks_navigation is True

    # 2b) Barrens red-desert warm dusk scene (uniform warm orange/red sand + brown sky) must NOT
    #     trigger false `game_menu` or `death_popup`
    f_barrens = np.full((720, 1280, 3), (38, 66, 118), dtype=np.uint8)
    f_barrens[0:290, :] = (58, 86, 134)
    f_barrens[290:720, :] = (32, 62, 112)
    ctx_br = detect_screen_context(f_barrens)
    assert ctx_br.ui_modal == "none" and ctx_br.blocks_navigation is False

    # 3) Fusion 3-sensor live-video consensus tests
    flow_walk = FlowObstacleScan(
        valid=True,
        motion_kind="walking",
        sector_risks=(0.05,) * 9,
        sector_ttc_s=(99.0,) * 9,
        center_risk=0.05,
        global_flow_mag=2.2,
        ground_flow_v=1.6,
        median_u=0.1,
        wall_contact=False,
        wall_slide_side=0,
        contact_streak=0,
        elapsed_ms=0.7,
    )
    flow_hit = FlowObstacleScan(
        valid=True,
        motion_kind="wall_contact",
        sector_risks=(0.1, 0.1, 0.2, 0.4, 0.85, 0.4, 0.2, 0.1, 0.1),
        sector_ttc_s=(99.0, 99.0, 99.0, 2.0, 0.6, 2.0, 99.0, 99.0, 99.0),
        center_risk=0.85,
        global_flow_mag=0.2,
        ground_flow_v=0.05,
        median_u=0.0,
        wall_contact=True,
        wall_slide_side=0,
        contact_streak=2,
        elapsed_ms=0.7,
    )
    mm_open = MinimapNavScan(
        valid=True,
        is_outdoor=True,
        occluded=False,
        ray_clear_yd=(28.0,) * 36,
        ray_near_risk=(0.05,) * 36,
        ray_mid_risk=(0.05,) * 36,
        forward_sector_risks=(0.05,) * 9,
        goal_clear_yd=28.0,
        goal_blocked=False,
        suggested_bearing_deg=0.0,
        best_open_bearing_deg=0.0,
        model_ready=True,
    )

    # 3a) Cross-biome snow/plains 2D false block relieved by Depth(0.16) + Flow(walking) + Minimap(28yd)
    cv_fp = VisualCorridorScan(
        valid=True,
        sector_risks=(0.2, 0.3, 0.4, 0.88, 0.94, 0.88, 0.3, 0.2, 0.2),
        center_risk=0.94,
        left_risk=0.53,
        right_risk=0.46,
        center_blocked=True,
        dead_end=False,
        best_sector=0,
        best_steer_deg=-68.0,
        best_sector_risk=0.2,
        elapsed_ms=2.0,
        sector_cues=("OPEN", "OPEN", "OPEN", "CLIFF", "WALL", "CLIFF", "OPEN", "OPEN", "OPEN"),
        need_backstep=False,
    )
    depth_clear = Depth3DScan(
        valid=True,
        sector_risks=(0.12, 0.14, 0.15, 0.16, 0.16, 0.16, 0.15, 0.14, 0.12),
        sector_closeness=(0.22,) * 9,
        center_risk=0.16,
        left_risk=0.15,
        right_risk=0.15,
        center_blocked=False,
        dead_end=False,
        best_steer_deg=0.0,
        open_valley_deg=0.0,
        dropoff_ahead=False,
        slope_steepness=0.1,
    )
    f_relieved = fuse_visual_corridor(cv_fp, depth=depth_clear, flow=flow_walk, minimap=mm_open)
    assert not f_relieved.center_blocked and f_relieved.center_risk <= 0.40
    # Same frame with NO flow (static image) must stay strictly blocked!
    f_static = fuse_visual_corridor(cv_fp, depth=depth_clear, flow=None, minimap=mm_open)
    assert f_static.center_blocked

    # 3b) Barrens flat-fog depth hallucination (`d=0.95, dead_end=True`) vetoed by OpenCV(0.02) + Flow(walking)
    cv_open = VisualCorridorScan(
        valid=True,
        sector_risks=(0.02,) * 9,
        center_risk=0.02,
        left_risk=0.02,
        right_risk=0.02,
        center_blocked=False,
        dead_end=False,
        best_sector=4,
        best_steer_deg=0.0,
        best_sector_risk=0.02,
        elapsed_ms=2.0,
        sector_cues=("OPEN",) * 9,
    )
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
    f_fog_veto = fuse_visual_corridor(cv_open, depth=depth_fog, flow=flow_walk, minimap=mm_open)
    assert not f_fog_veto.center_blocked and not f_fog_veto.dead_end
    # Static image OR wall_contact flow MUST still let Depth rescue OpenCV!
    assert fuse_visual_corridor(cv_open, depth=depth_fog, flow=None, minimap=mm_open).center_blocked
    assert fuse_visual_corridor(cv_open, depth=depth_fog, flow=flow_hit, minimap=mm_open).center_blocked

    # 3c) Darkened open doorway under building roof (`cv=DARK 1.00, mm=6yd roof, depth=0.00 close=0.03, flow=walking`)
    cv_dark_door = replace(cv_fp, sector_cues=("WALL", "WALL", "WALL", "DARK", "DARK", "BAR", "WALL", "WALL", "WALL"))
    depth_doorway = replace(depth_clear, sector_risks=(0.5, 0.5, 0.4, 0.0, 0.0, 0.2, 0.5, 0.5, 0.5), sector_closeness=(0.4, 0.4, 0.3, 0.08, 0.03, 0.15, 0.4, 0.4, 0.4), center_risk=0.0)
    mm_roof = replace(mm_open, forward_sector_risks=(0.8,) * 9, goal_clear_yd=5.8, goal_blocked=True)
    f_door_open = fuse_visual_corridor(cv_dark_door, depth=depth_doorway, flow=flow_walk, minimap=mm_roof)
    assert not f_door_open.center_blocked and f_door_open.center_risk <= 0.40

    # 4) Batch 2 leveling-stage fixes (Crossroads/Westfall/Loch Modan/Silverpine):
    # 4a) Warm Barrens ochre sand with red dirt/HUD tint near bottom-left must NOT false-alarm quest_dialog
    f_sand = np.full((720, 1280, 3), (78, 128, 168), dtype=np.uint8)
    f_sand[460:520, 20:220] = (28, 38, 165)  # red tint in bottom-left band
    ctx_sand = detect_screen_context(f_sand)
    assert ctx_sand.ui_modal == "none", f"Barrens sand false modal: {ctx_sand.ui_modal}"

    # 4b) 16:9 narrow small-UI left quest dialog with dark-ink text lines MUST trigger quest_dialog
    f_ndlg = np.full((720, 1280, 3), (45, 72, 48), dtype=np.uint8)
    f_ndlg[85:395, 6:220] = (122, 164, 198)  # warm parchment panel
    f_ndlg[85:395, 220:250] = (32, 34, 38)   # dark UI border
    for yy in range(125, 340, 16):
        f_ndlg[yy : yy + 5, 22:195] = (36, 36, 38)  # dark ink quest text rows
    f_ndlg[375:415, 18:115] = (24, 28, 156)  # crimson accept button
    ctx_ndlg = detect_screen_context(f_ndlg)
    assert ctx_ndlg.ui_modal == "quest_dialog", f"16:9 narrow quest_dialog missed: {ctx_ndlg.ui_modal}"

    # 4c) Centered windowed World Map (Loch Modan / Undercity) with dark title bar MUST trigger world_map
    f_winwm = np.full((720, 1280, 3), (40, 58, 42), dtype=np.uint8)
    f_winwm[24:92, 260:1020] = (22, 24, 28)   # dark top title bar
    f_winwm[92:525, 285:995] = (112, 152, 188)  # centered warm parchment map
    ctx_winwm = detect_screen_context(f_winwm)
    assert ctx_winwm.ui_modal == "world_map", f"Centered windowed world_map missed: {ctx_winwm.ui_modal}"

    # 4d) Barrens warm red-dirt 720p minimap where H.264 chroma bleed desaturates the tiny 3x3 navy tail
    #     into a neutral dark pivot core touching the white arrow tip pointing South (180 deg)
    f_redmm = np.full((720, 1280, 3), (58, 92, 134), dtype=np.uint8)
    cv2.circle(f_redmm, (mm_cx, mm_cy), mm_r + 3, (64, 82, 96), -1)
    cv2.circle(f_redmm, (mm_cx, mm_cy), mm_r, (74, 114, 156), -1)
    cv2.circle(f_redmm, (mm_cx, mm_cy), mm_r, (148, 168, 182), 2)
    pts_south = np.array([[mm_cx, mm_cy + 7], [mm_cx - 3, mm_cy - 1], [mm_cx + 3, mm_cy - 1]], np.int32)
    cv2.fillConvexPoly(f_redmm, pts_south, (186, 188, 192))
    cv2.circle(f_redmm, (mm_cx, mm_cy - 3), 2, (48, 50, 54), -1)  # neutral dark desaturated pivot
    hdg_s = read_minimap_facing(f_redmm)
    assert hdg_s is not None and abs(((hdg_s - 180.0 + 180.0) % 360.0) - 180.0) <= 20.0, f"got {hdg_s}"

    # 4e) Deep receding indoor/Undercity archway (`WALL` cue, `depth=0.00, cls=0.08, mm=9yd, flow=walking`)
    cv_arch = replace(cv_fp, sector_cues=("WALL",) * 9)
    depth_arch = replace(depth_clear, sector_risks=(0.4, 0.4, 0.2, 0.0, 0.0, 0.0, 0.2, 0.4, 0.4), sector_closeness=(0.35, 0.3, 0.2, 0.1, 0.08, 0.1, 0.2, 0.3, 0.35), center_risk=0.0)
    f_arch = fuse_visual_corridor(cv_arch, depth=depth_arch, flow=flow_walk, minimap=mm_roof)
    assert not f_arch.center_blocked and f_arch.center_risk <= 0.40

    # 5) Batch 3 mid-to-late leveling fixes (Felwood mount / Duskwood / Un'Goro / Thousand Needles):
    # 5a) Borderless full-height windowed World Map (Leatrix Maps, Felwood 82s / Duskwood 12s)
    f_bmap = np.full((720, 1280, 3), (38, 66, 42), dtype=np.uint8)
    f_bmap[4:718, 130:1150] = (114, 152, 186)  # full-height parchment map with sharp vertical borders
    cv2.rectangle(f_bmap, (130, 4), (1150, 718), (18, 20, 24), 4)
    ctx_bmap = detect_screen_context(f_bmap)
    assert ctx_bmap.ui_modal == "world_map", f"Borderless windowed map missed: {ctx_bmap.ui_modal}"

    # 5a-neg) 4:3 gameplay inside 16:9 black video pillarboxes over muddy brown swamp + live bottom action bar
    #         must NOT falsely trigger `world_map`!
    f_pbox = np.full((720, 1280, 3), (62, 102, 138), dtype=np.uint8)
    f_pbox[:, :150] = (0, 0, 0)
    f_pbox[:, 1130:] = (0, 0, 0)
    # Active colorful bottom skill icons (high luminance variance)
    for ix in range(280, 880, 24):
        f_pbox[680:715, ix : ix + 12] = (230, 210, 190)
        f_pbox[680:715, ix + 12 : ix + 24] = (20, 25, 30)
    ctx_pbox = detect_screen_context(f_pbox)
    assert ctx_pbox.ui_modal == "none", f"4:3 pillarbox gameplay false world_map: {ctx_pbox.ui_modal}"

    # 5b) 16:9 two-column Quest Log (dark left quest list + warm inked parchment right description)
    f_qlog2 = np.full((720, 1280, 3), (32, 46, 38), dtype=np.uint8)
    f_qlog2[95:500, 18:290] = (20, 22, 26)      # dark left quest-list column
    f_qlog2[95:500, 298:595] = (118, 156, 190)  # warm parchment right description page
    for yy in range(135, 445, 18):
        f_qlog2[yy : yy + 5, 318:565] = (32, 34, 36)  # dark ink quest description lines
    ctx_qlog2 = detect_screen_context(f_qlog2)
    assert ctx_qlog2.ui_modal == "quest_log", f"16:9 two-column quest_log missed: {ctx_qlog2.ui_modal}"

    # 5c) Mounted fast perspective flat-ground scroll (`v(y)` grows linearly from horizon to feet)
    #     must NOT trigger false center-sector TTC looming (`center_risk <= 0.15`)!
    rng_g = np.random.default_rng(42)
    gtex = cv2.GaussianBlur(rng_g.integers(30, 210, size=(720, 1280, 3), dtype=np.uint8), (9, 9), 0)
    map_x, map_y = np.meshgrid(np.arange(1280, dtype=np.float32), np.arange(720, dtype=np.float32))
    # Perspective ground speed: ~4 px/tick near upper band, ~20 px/tick at foreground feet
    dy_persp = 2.0 + 22.0 * np.clip((map_y - 90.0) / 520.0, 0.0, 1.0)
    g_f1 = cv2.remap(gtex, map_x, np.clip(map_y - dy_persp, 0, 719), cv2.INTER_LINEAR)
    g_f2 = cv2.remap(g_f1, map_x, np.clip(map_y - dy_persp, 0, 719), cv2.INTER_LINEAR)
    eng_m = OpticalFlow3DEngine()
    eng_m.update(gtex, 10.0, w_held=True)
    eng_m.update(g_f1, 10.1, w_held=True)
    s_mount = eng_m.update(g_f2, 10.2, w_held=True)
    assert s_mount.valid and s_mount.motion_kind == "walking"
    assert s_mount.center_risk <= 0.15, f"Mounted flat ground scroll false-alarmed TTC: {s_mount.center_risk}"
