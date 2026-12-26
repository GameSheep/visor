"""Safety-first A+B+C visual perception fusion & flow relief regression tests (v5).

Invariants verified:
  1. Calm smooth cruising over open ground (`motion_kind="walking"`, `ground_flow_v >= 0.25`,
     safe TTC >= 1.40 s, low radial looming) relieves 2D OpenCV false alarms without turning off
     proactive wall avoidance.
  2. Strict per-cue looming ceilings (NO outdoor-minimap 0.85 backdoor):
       - `WALL`: <= 0.34 / 0.38 so approaching architectural/stone/fence walls stay blocked.
       - `DARK`: <= 0.38 / 0.42 AND requires a readable non-contradicting outdoor minimap (H45 safe).
       - `CLIFF` / `BAR` / `PINCH` / `OPEN`: <= 0.44 / 0.48.
  3. Zero ground-plane scroll (`ground_flow_v < 0.25`) or imminent collision (`TTC < 1.40 s`)
     keeps the block even before physical `wall_contact`.
  4. Layer C (Depth 3D) supremacy: Depth-confirmed close walls and `dropoff_ahead` cliff edges
     can NEVER be erased to OPEN by Layer B optical flow relief.
  5. Door-jamb `need_backstep` is preserved unless explicitly cleared by 3-sensor Depth consensus.
"""

from __future__ import annotations

from dataclasses import replace

from visor.games.wow_classic.minimap_nav import MinimapNavScan
from visor.games.wow_classic.visual_depth import Depth3DScan
from visor.games.wow_classic.visual_flow import FlowObstacleScan
from visor.games.wow_classic.visual_fusion import fuse_visual_corridor
from visor.games.wow_classic.visual_obstacle import VisualCorridorScan


def _cv_partial() -> VisualCorridorScan:
    return VisualCorridorScan(
        valid=True,
        sector_risks=(0.30, 0.30, 0.50, 0.70, 0.84, 0.60, 0.40, 0.30, 0.20),
        center_risk=0.84,
        left_risk=0.50,
        right_risk=0.43,
        center_blocked=True,
        dead_end=False,
        best_sector=1,
        best_steer_deg=-33.0,
        best_sector_risk=0.30,
        elapsed_ms=2.0,
        sector_cues=("OPEN", "OPEN", "CLIFF", "CLIFF", "CLIFF", "CLIFF", "OPEN", "OPEN", "OPEN"),
        blocked_cue="CLIFF",
    )


def _flow_clean() -> FlowObstacleScan:
    return FlowObstacleScan(
        valid=True,
        motion_kind="walking",
        sector_risks=(0.05,) * 9,
        sector_ttc_s=(99.0,) * 9,
        center_risk=0.08,
        global_flow_mag=2.0,
        ground_flow_v=1.6,
        median_u=0.05,
        wall_contact=False,
        wall_slide_side=0,
        contact_streak=0,
        elapsed_ms=0.6,
    )


def _mm(*, model_ready: bool, goal_clear: float, goal_blocked: bool = False,
        fwd_center: float = 0.05) -> MinimapNavScan:
    risks = tuple(fwd_center if i == 4 else 0.05 for i in range(9))
    return MinimapNavScan(
        valid=True,
        is_outdoor=True,
        occluded=False,
        ray_clear_yd=(goal_clear,) * 36,
        ray_near_risk=(0.05,) * 36,
        ray_mid_risk=(0.05,) * 36,
        forward_sector_risks=risks,
        goal_clear_yd=goal_clear,
        goal_blocked=goal_blocked,
        suggested_bearing_deg=0.0,
        best_open_bearing_deg=0.0,
        model_ready=model_ready,
    )


def _depth_wall(*, dropoff: bool = False, center_risk: float = 0.90) -> Depth3DScan:
    return Depth3DScan(
        valid=True,
        sector_risks=(0.4, 0.6, 0.82, 0.88, center_risk, 0.88, 0.82, 0.6, 0.4),
        sector_closeness=(0.4, 0.6, 0.82, 0.90, 0.92, 0.90, 0.82, 0.6, 0.4),
        center_risk=center_risk,
        left_risk=0.77,
        right_risk=0.77,
        center_blocked=center_risk >= 0.62,
        dead_end=center_risk >= 0.72,
        best_steer_deg=-82.0,
        open_valley_deg=-82.0,
        slope_steepness=0.80,
        dropoff_ahead=dropoff,
        elapsed_ms=45.0,
        captured_at=1.0,
    )


def test_flow_clean_walk_relieves_2d_block() -> None:
    # Fresh/unlearned minimap (model_ready False) must not veto a clean ground-scrolling walk.
    fused = fuse_visual_corridor(_cv_partial(), depth=None, flow=_flow_clean(), minimap=_mm(model_ready=False, goal_clear=0.0))
    assert not fused.center_blocked
    assert fused.center_risk <= 0.34
    assert fused.sector_cues[4] == "OPEN"
    assert fused.blocked_cue == "OPEN"

    # No minimap at all: same rescue for non-DARK cues.
    fused2 = fuse_visual_corridor(_cv_partial(), depth=None, flow=_flow_clean(), minimap=None)
    assert not fused2.center_blocked and fused2.center_risk <= 0.34

    # Learned minimap clearly open ahead (>=16 yd): rescue.
    fused3 = fuse_visual_corridor(_cv_partial(), depth=None, flow=_flow_clean(), minimap=_mm(model_ready=True, goal_clear=28.0))
    assert not fused3.center_blocked

    # Full-width 2D false alarm while smoothly cruising over open ground (low looming, high gv): relieved.
    dead = replace(
        _cv_partial(),
        sector_risks=(0.88, 0.90, 0.90, 0.88, 0.86, 0.88, 0.90, 0.90, 0.88),
        center_risk=0.86,
        left_risk=0.89,
        right_risk=0.88,
        dead_end=True,
    )
    fused_dead = fuse_visual_corridor(dead, depth=None, flow=_flow_clean(), minimap=None)
    assert not fused_dead.center_blocked and fused_dead.center_risk <= 0.34


def test_flow_looming_low_ground_scroll_or_short_ttc_keeps_block() -> None:
    mm_out = _mm(model_ready=False, goal_clear=0.0)

    # 1. WALL cue MUST keep strict <=0.34 ceiling EVEN when outdoor minimap is visible (no 0.85 backdoor!).
    wall = replace(
        _cv_partial(),
        sector_cues=("OPEN", "OPEN", "WALL", "WALL", "WALL", "WALL", "OPEN", "OPEN", "OPEN"),
        blocked_cue="WALL",
    )
    wall_approaching = replace(
        _flow_clean(),
        center_risk=0.40,
        sector_risks=(0.05, 0.05, 0.05, 0.20, 0.40, 0.20, 0.05, 0.05, 0.05),
    )
    assert fuse_visual_corridor(wall, depth=None, flow=wall_approaching, minimap=mm_out).center_blocked
    # Calm open-road WALL false alarm (cr=0.08, gv=1.6, TTC=99s) is still relieved.
    assert not fuse_visual_corridor(wall, depth=None, flow=_flow_clean(), minimap=mm_out).center_blocked

    # 2. CLIFF/BAR/PINCH approaching above 0.44 ceiling keeps block even with outdoor minimap.
    cliff_approaching = replace(
        _flow_clean(),
        center_risk=0.46,
        sector_risks=(0.05, 0.05, 0.05, 0.25, 0.46, 0.25, 0.05, 0.05, 0.05),
    )
    assert fuse_visual_corridor(_cv_partial(), depth=None, flow=cliff_approaching, minimap=mm_out).center_blocked

    # 3. Solid wall occluding forward ground (ground_flow_v < 0.25) keeps block BEFORE contact!
    no_ground = replace(_flow_clean(), ground_flow_v=0.05)
    assert fuse_visual_corridor(wall, depth=None, flow=no_ground, minimap=mm_out).center_blocked
    assert fuse_visual_corridor(_cv_partial(), depth=None, flow=no_ground, minimap=mm_out).center_blocked

    # 4. Short Time-to-Collision (TTC < 1.40 s) keeps block even if EMA center_risk is still low!
    short_ttc = replace(
        _flow_clean(),
        center_risk=0.25,
        sector_risks=(0.05, 0.05, 0.05, 0.15, 0.25, 0.15, 0.05, 0.05, 0.05),
        sector_ttc_s=(99.0, 99.0, 99.0, 2.0, 1.15, 2.0, 99.0, 99.0, 99.0),
    )
    assert fuse_visual_corridor(_cv_partial(), depth=None, flow=short_ttc, minimap=mm_out).center_blocked

    # 5. Wall contact / slide / turning / idle never count as smooth walking.
    for kind, extra in (
        ("wall_contact", {"wall_contact": True, "contact_streak": 2}),
        ("wall_slide", {}),
        ("turning", {}),
        ("idle", {}),
    ):
        fl = replace(_flow_clean(), motion_kind=kind, **extra)
        assert fuse_visual_corridor(_cv_partial(), depth=None, flow=fl, minimap=mm_out).center_blocked


def test_depth_3d_wall_and_dropoff_supremacy_over_flow_relief() -> None:
    mm_out = _mm(model_ready=False, goal_clear=0.0)
    wall = replace(
        _cv_partial(),
        sector_cues=("OPEN", "OPEN", "WALL", "WALL", "WALL", "WALL", "OPEN", "OPEN", "OPEN"),
        blocked_cue="WALL",
    )
    # 1. Triple-confirmed CV WALL + Depth 3D WALL + dropoff + walking flow -> MUST stay blocked!
    d_wall = _depth_wall(dropoff=True, center_risk=0.92)
    fused = fuse_visual_corridor(wall, depth=d_wall, flow=_flow_clean(), minimap=mm_out)
    assert fused.center_blocked and fused.center_risk >= 0.84

    # 2. Even if OpenCV is blind (OPEN) and flow is smooth walking, Depth dropoff_ahead MUST block!
    cv_open = VisualCorridorScan(
        valid=True,
        sector_risks=(0.10,) * 9,
        center_risk=0.10,
        left_risk=0.10,
        right_risk=0.10,
        center_blocked=False,
        dead_end=False,
        best_sector=4,
        best_steer_deg=0.0,
        best_sector_risk=0.10,
        elapsed_ms=2.0,
        sector_cues=("OPEN",) * 9,
        blocked_cue="OPEN",
    )
    fused_drop = fuse_visual_corridor(cv_open, depth=d_wall, flow=_flow_clean(), minimap=mm_out)
    assert fused_drop.center_blocked and fused_drop.center_risk >= 0.76


def test_learned_minimap_and_doorframe_backstep_keep_block() -> None:
    # Learned minimap says the way ahead is blocked / narrow: veto the rescue.
    assert fuse_visual_corridor(
        _cv_partial(), depth=None, flow=_flow_clean(), minimap=_mm(model_ready=True, goal_clear=8.0, goal_blocked=True)
    ).center_blocked
    assert fuse_visual_corridor(
        _cv_partial(), depth=None, flow=_flow_clean(), minimap=_mm(model_ready=True, goal_clear=20.0, fwd_center=0.85)
    ).center_blocked

    # Door-jamb nose-jam (`need_backstep=True`) on a WALL/DARK doorframe is NOT wiped out by flow alone!
    door_wall = replace(
        _cv_partial(),
        need_backstep=True,
        sector_cues=("OPEN", "OPEN", "WALL", "WALL", "WALL", "WALL", "OPEN", "OPEN", "OPEN"),
        blocked_cue="WALL",
    )
    assert fuse_visual_corridor(door_wall, depth=None, flow=None, minimap=None).center_blocked
    assert fuse_visual_corridor(door_wall, depth=None, flow=_flow_clean(), minimap=None).center_blocked

    # Only when Depth 3D ALSO confirms open air ahead (dr<=0.24, closeness<=0.48) can a WALL door-jam be cleared.
    depth_open = Depth3DScan(
        valid=True,
        sector_risks=(0.10,) * 9,
        sector_closeness=(0.25,) * 9,
        center_risk=0.10,
        left_risk=0.10,
        right_risk=0.10,
        center_blocked=False,
        dead_end=False,
        best_steer_deg=0.0,
        open_valley_deg=0.0,
        slope_steepness=0.05,
        dropoff_ahead=False,
        elapsed_ms=30.0,
        captured_at=1.0,
    )
    assert not fuse_visual_corridor(door_wall, depth=depth_open, flow=_flow_clean(), minimap=None).center_blocked


def test_dark_center_never_relieved_by_flow_alone() -> None:
    dark = replace(
        _cv_partial(),
        sector_risks=(0.40, 0.45, 0.50, 0.55, 0.84, 0.60, 0.60, 0.55, 0.50),
        center_risk=0.84,
        sector_cues=("OPEN", "OPEN", "CLIFF", "CLIFF", "DARK", "CLIFF", "CLIFF", "CLIFF", "CLIFF"),
        blocked_cue="DARK",
    )
    # No readable minimap (indoor/underground/H45 synthetic): safety block stays.
    fused_no_mm = fuse_visual_corridor(dark, depth=None, flow=_flow_clean(), minimap=None)
    assert fused_no_mm.center_blocked and fused_no_mm.blocked_cue == "DARK"
    # Learned minimap reports blocked/close ahead: stays blocked.
    assert fuse_visual_corridor(
        dark, depth=None, flow=_flow_clean(), minimap=_mm(model_ready=True, goal_clear=6.0, goal_blocked=True)
    ).center_blocked
    # Readable non-contradicting outdoor minimap + calm ground-scrolling flow: relieved.
    fused_mm = fuse_visual_corridor(
        dark, depth=None, flow=_flow_clean(), minimap=_mm(model_ready=False, goal_clear=0.0)
    )
    assert not fused_mm.center_blocked
    # Outdoor minimap patch present even without heading arrow: still counts as outdoor scene.
    patch_only = MinimapNavScan(
        valid=True, is_outdoor=True, occluded=False, forward_sector_risks=(),
        goal_clear_yd=0.0, goal_blocked=False, model_ready=False,
    )
    assert not fuse_visual_corridor(dark, depth=None, flow=_flow_clean(), minimap=patch_only).center_blocked
    # Indoor minimap: stays blocked.
    indoor = MinimapNavScan(valid=True, is_outdoor=False, occluded=False, forward_sector_risks=(), model_ready=False)
    assert fuse_visual_corridor(dark, depth=None, flow=_flow_clean(), minimap=indoor).center_blocked
    # Flow looming above DARK ceiling (0.38) keeps block even with outdoor minimap.
    dark_looming = replace(_flow_clean(), center_risk=0.45, sector_risks=(0.05, 0.05, 0.05, 0.05, 0.45, 0.05, 0.05, 0.05, 0.05))
    assert fuse_visual_corridor(dark, depth=None, flow=dark_looming, minimap=_mm(model_ready=False, goal_clear=0.0)).center_blocked


def test_no_sensor_static_caller_still_unchanged() -> None:
    base = _cv_partial()
    assert fuse_visual_corridor(base) == base
