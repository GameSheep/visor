"""Unified A+B+C Multi-Modal Visual Perception Fusion (Minimap 2D + Optical Flow 3D + Depth 3D).

Combines all four complementary visual sources into one standard `VisualCorridorScan`:
  - Base: Classic skin-adaptive OpenCV corridor scan (`visual_obstacle.py`)
  - Layer A: 2D Top-Down Outdoor Minimap self-supervised terrain map (`minimap_nav.py`, 360 deg, 20-40 yd)
  - Layer B: Continuous-Video Optical Flow / Motion-Parallax 3D (`visual_flow.py`, <1 ms, looming & contact)
  - Layer C: Async Monocular 3D Depth ONNX (`visual_depth.py`, ~95 ms async on PC, auto-disabled on slow CPU)

Design guarantees:
  - Graceful hardware tiering: PC runs A+B+C; low-power J1900 automatically runs A+B; static
    single-frame callers with no extra sensors receive `cv_scan` bit-for-bit unchanged.
  - Preserves `cv_scan.sector_features` unmodified so online self-calibration never self-drifts.
"""

from __future__ import annotations

from dataclasses import replace

from .minimap_nav import MinimapNavScan
from .visual_depth import Depth3DScan
from .visual_flow import FlowObstacleScan
from .visual_obstacle import VisualCorridorScan, _select_vfh_steer, analyze_obstacle_extent


def fuse_visual_corridor(
    cv_scan: VisualCorridorScan,
    *,
    depth: Depth3DScan | None = None,
    flow: FlowObstacleScan | None = None,
    minimap: MinimapNavScan | None = None,
    desired_rel_deg: float = 0.0,
    prefer_side: int = 0,
    block_threshold: float = 0.62,
    dead_end_threshold: float = 0.72,
) -> VisualCorridorScan:
    """Fuse OpenCV baseline with available Depth 3D, Optical Flow 3D, and Outdoor Minimap 2D."""
    has_depth = bool(depth is not None and depth.valid and len(depth.sector_risks) == 9)
    has_flow = bool(
        flow is not None
        and flow.valid
        and len(flow.sector_risks) == 9
        and flow.motion_kind in ("walking", "wall_contact", "wall_slide")
    )
    has_mm = bool(
        minimap is not None
        and minimap.valid
        and minimap.is_outdoor
        and len(minimap.forward_sector_risks) == 9
    )

    if not cv_scan.valid or (not has_depth and not has_flow and not has_mm):
        return cv_scan

    risks = [float(r) for r in cv_scan.sector_risks]
    cues = list(cv_scan.sector_cues) if len(cv_scan.sector_cues) == 9 else ["OPEN"] * 9

    # Layer C: Monocular 3D Depth — Safety-First Asymmetric Fusion:
    #   1) Additive rescue: high-confidence 3D walls/cliffs/drop-offs boost risk (catches smooth
    #      dirt/sand/snow walls & re-skinned cliffs where 2D color/edge OpenCV is blind), EXCEPT
    #      when live-video Optical Flow smooth walking + wide-open OpenCV jointly prove a monocular
    #      flat-fog / featureless-snow depth hallucination.
    #   2) Strict multi-sensor relief:
    #      - Static / no-flow: ONLY relieve a grass-slope `CLIFF` false alarm when Depth sees a
    #        genuinely deep receding valley (`dr<=0.08`, `cls<=0.30`) AND Outdoor Minimap agrees.
    #      - Live-video 3-sensor consensus: when Optical Flow confirms smooth non-contact walking
    #        AND Depth confirms empty open space (`dr<=0.10`, `cls<=0.36`), relieve cross-biome 2D
    #        false alarms (flowers, tall avatars, sunlit stairs, and darkened open doorways under
    #        building roofs where top-down 2D minimap only sees the roof).
    mm_confirms_open_ahead = bool(
        (not has_mm)
        or (minimap is not None and minimap.goal_clear_yd >= 20.0)
    )
    flow_confirms_smooth_walk = bool(
        has_flow
        and flow is not None
        and flow.motion_kind == "walking"
        and flow.center_risk <= 0.32
        and flow.contact_streak == 0
    )
    preserve_door_gap = bool(cv_scan.need_backstep)
    if (
        preserve_door_gap
        and has_depth
        and depth is not None
        and not depth.dropoff_ahead
        and len(depth.sector_closeness) == 9
        and (
            (
                flow_confirms_smooth_walk
                and depth.center_risk <= 0.24
                and float(depth.sector_closeness[4]) <= 0.48
            )
            or (
                # Unanimous wide-open 3D meadow/field across 3+ forward sectors: clearly NOT a
                # close doorframe pillar (real doorframe pillars show depth_c >= 0.65 & close >= 0.50).
                (not has_flow or (flow is not None and flow.contact_streak == 0 and flow.motion_kind != "wall_contact"))
                and depth.center_risk <= 0.14
                and float(depth.sector_closeness[4]) <= 0.35
                and sum(
                    1
                    for idx in range(1, 7)
                    if float(depth.sector_risks[idx]) <= 0.15 and float(depth.sector_closeness[idx]) <= 0.35
                ) >= 3
            )
        )
    ):
        # You cannot be jammed against a solid close doorframe pillar that Depth sees as wide-open air.
        preserve_door_gap = False

    relieved_open_sectors: set[int] = set()
    depth_fog_suppressed = False
    if has_depth and depth is not None:
        # Measure lateral 3D contrast across inner unmasked playfield sectors (s1..s6) only:
        # outer sectors s7..s8 are often UI-masked to 0.0 (quest tracker / minimap), which must
        # NOT create fake 0.0..0.95 contrast on uniform flat-fog frames!
        if len(depth.sector_risks) == 9 and len(depth.sector_closeness) == 9:
            active_idx = [i for i in range(1, 7) if float(depth.sector_closeness[i]) > 0.02]
        else:
            active_idx = []
        if len(active_idx) >= 3:
            depth_risk_span = float(
                max(depth.sector_risks[i] for i in active_idx)
                - min(depth.sector_risks[i] for i in active_idx)
            )
            depth_min_close = float(min(depth.sector_closeness[i] for i in active_idx))
        else:
            depth_risk_span = 0.0
            depth_min_close = (
                float(min(depth.sector_closeness)) if len(depth.sector_closeness) == 9 else 0.0
            )
        for si in range(9):
            dr = float(depth.sector_risks[si])
            cr = risks[si]
            fr_i = float(flow.sector_risks[si]) if (has_flow and flow is not None) else 0.0
            mr_i = float(minimap.forward_sector_risks[si]) if (has_mm and minimap is not None) else 0.0
            close_i = float(depth.sector_closeness[si]) if len(depth.sector_closeness) == 9 else 0.0
            # Flat-fog hallucinations cover the entire horizon uniformly (tiny risk span & uniform
            # moderate closeness). Real localized 3D obstacles (tree trunks, pillars, rocks) show
            # sharp lateral depth contrast or ultra-close proximity and must NEVER be vetoed!
            is_flat_fog_candidate = (
                depth_risk_span < 0.30
                and close_i < 0.74
                and (close_i - depth_min_close) < 0.25
            )
            # Do not smear a sharp 3D open doorway sector next to a jammed doorframe pillar
            if preserve_door_gap and cr <= 0.35:
                continue
            if dr >= 0.72:
                if (
                    is_flat_fog_candidate
                    and flow_confirms_smooth_walk
                    and cr <= 0.42
                    and cues[si] == "OPEN"
                    and fr_i <= 0.35
                    and (not has_mm or mr_i <= 0.35)
                ):
                    # Monocular flat-fog / sloping-hill hallucination vetoed by
                    # simultaneous OpenCV open ground + Optical Flow smooth forward walk.
                    if si == 4:
                        depth_fog_suppressed = True
                    continue
                # Unmistakable close 3D obstacle rescues OpenCV blind spots
                risks[si] = max(cr, dr * 0.94)
                if cues[si] == "OPEN":
                    cues[si] = "CLIFF"
            elif dr >= 0.50 and cr < 0.62:
                if (
                    is_flat_fog_candidate
                    and flow_confirms_smooth_walk
                    and cr <= 0.42
                    and cues[si] == "OPEN"
                    and fr_i <= 0.35
                    and (not has_mm or mr_i <= 0.35)
                ):
                    continue
                # Corroborated moderate 3D obstacle lifts borderline risk
                risks[si] = max(cr, 0.55 * dr + 0.45 * cr)
            elif (
                not preserve_door_gap
                and not depth.dropoff_ahead
                and dr <= 0.14
                and len(depth.sector_closeness) == 9
                and float(depth.sector_closeness[si]) <= 0.35
                and cr >= block_threshold
                and cues[si] != "DARK"
                and (not has_flow or (flow is not None and flow.contact_streak == 0 and flow.motion_kind != "wall_contact"))
                and (
                    (dr <= 0.08 and float(depth.sector_closeness[si]) <= 0.30 and cues[si] == "CLIFF" and cr < 0.92 and mm_confirms_open_ahead and (not has_mm or mr_i <= 0.22))
                    or (
                        # Neural 3D Depth consensus across neighboring sectors (e.g. Eversong high-contrast
                        # sunlit grass + colorful trees where 2D Sobel fires 0.90-1.00 while Depth 3D sees
                        # wide open flat meadow 0.00-0.14 across multiple sectors!). Never fires on real
                        # walls/cliffs/fences where Depth sees dr >= 0.70 & closeness >= 0.50.
                        sum(
                            1
                            for nb in range(max(0, si - 1), min(9, si + 2))
                            if float(depth.sector_risks[nb]) <= 0.15 and float(depth.sector_closeness[nb]) <= 0.35
                        ) >= 2
                        and (not has_mm or not minimap.model_ready or mr_i <= 0.35)
                    )
                )
            ):
                # Multi-sensor confirmed deep open valley / sunlit meadow relieves 2D texture false alarm
                risks[si] = min(cr, 0.36)
                cues[si] = "OPEN"
                relieved_open_sectors.add(si)
            elif (
                flow_confirms_smooth_walk
                and not preserve_door_gap
                and dr <= 0.24
                and len(depth.sector_closeness) == 9
                and float(depth.sector_closeness[si]) <= 0.46
                and cr >= block_threshold
                and (
                    (not has_mm)
                    or (minimap is not None and minimap.goal_clear_yd >= 16.0)
                    or (
                        dr <= 0.08
                        and float(depth.sector_closeness[si]) <= 0.14
                        and fr_i <= 0.20
                    )
                    or (
                        cues[si] == "DARK"
                        and dr <= 0.10
                        and float(depth.sector_closeness[si]) <= 0.18
                        and fr_i <= 0.20
                    )
                )
            ):
                # 3-sensor live-video consensus (Depth open + Optical Flow smooth walk + Minimap open
                # or 3D open doorway under a roof) relieves cross-biome 2D false alarms cleanly!
                risks[si] = min(cr, 0.34)
                cues[si] = "OPEN"
                relieved_open_sectors.add(si)
        if depth.dropoff_ahead:
            risks[4] = max(risks[4], 0.76)
            cues[4] = "CLIFF"

    # Layer B: Multi-Frame Optical Flow 3D (purely additive looming TTC + rapid wall contact/slide)
    if has_flow and flow is not None:
        for si in range(9):
            fr = float(flow.sector_risks[si])
            if fr >= 0.46:
                # Never let non-contact fast-mount ground expansion override an open 3D Depth corridor
                if (
                    flow.motion_kind == "walking"
                    and flow.contact_streak == 0
                    and has_depth
                    and depth is not None
                    and float(depth.sector_risks[si]) <= 0.18
                    and len(depth.sector_closeness) == 9
                    and float(depth.sector_closeness[si]) <= 0.42
                ):
                    continue
                risks[si] = max(risks[si], 0.82 * fr + 0.18 * risks[si])
                if risks[si] >= block_threshold and cues[si] == "OPEN":
                    cues[si] = "WALL"
        if flow.contact_streak >= 2:
            risks[4] = max(risks[4], float(flow.center_risk))
            if risks[4] >= block_threshold and cues[4] == "OPEN":
                cues[4] = "WALL"

    # Layer B rescue v5 (safety-first A+B live-video relief):
    # When Optical Flow genuinely proves smooth cruising over open ground (walking, real downward
    # ground scroll `ground_flow_v >= 0.12`, no wall contact/slide, no imminent TTC < 1.40 s,
    # low radial looming), AND neither Depth 3D nor the outdoor minimap contradicts it, relieve
    # 2D OpenCV false alarms (grass tufts, sunlit slopes, road textures) without disabling
    # proactive wall avoidance!
    #
    # Hard safety invariants (never bypassed):
    #   1. Depth 3D supremacy: if Layer C sees a close 3D wall/cliff/dropoff (not fog-vetoed),
    #      Layer B MUST NEVER overwrite it to OPEN.
    #   2. Real forward ground scroll (`ground_flow_v >= 0.12`) & safe TTC (`sector_ttc_s[4] >= 1.40`):
    #      a solid wall occluding the playfield (gv ~ 0.01..0.05) or rapidly looming (<1.4s) stays blocked.
    #   3. Strict per-cue looming ceilings (NO outdoor-minimap 0.85 backdoor!):
    #      - `WALL`: <= 0.34 / 0.38 so real architectural/stone/fence walls stay blocked well before impact.
    #      - `DARK`: <= 0.38 / 0.42 AND requires a readable non-contradicting outdoor minimap (H45 safe).
    #      - `CLIFF` / `BAR` / `PINCH` / `OPEN`: <= 0.44 / 0.48 to relieve terrain-texture false alarms
    #        while keeping genuine approaching obstacles blocked.
    #   4. Door-jamb `need_backstep` protection stays intact unless cleared by 3-sensor Depth consensus.
    mm_present_outdoor = bool(
        has_mm
        or (
            minimap is not None
            and minimap.valid
            and minimap.is_outdoor
        )
    )
    center_cue = str(cv_scan.blocked_cue) if str(cv_scan.blocked_cue) != "OPEN" else str(cv_scan.sector_cues[4])
    center_cue_is_dark = center_cue == "DARK" or str(cv_scan.sector_cues[4]) == "DARK"
    if center_cue_is_dark:
        flow_center_ceiling = 0.38
        flow_s4_ceiling = 0.42
    elif center_cue == "WALL":
        flow_center_ceiling = 0.34
        flow_s4_ceiling = 0.38
    else:
        flow_center_ceiling = 0.44
        flow_s4_ceiling = 0.48

    flow_ttc_safe = bool(
        flow is not None
        and (
            len(flow.sector_ttc_s) != 9
            or float(flow.sector_ttc_s[4]) >= 1.40
        )
    )
    flow_confirms_clear_walk = bool(
        has_flow
        and flow is not None
        and flow.motion_kind == "walking"
        and not flow.wall_contact
        and flow.contact_streak == 0
        and float(flow.ground_flow_v) >= 0.12
        and flow_ttc_safe
        and flow.center_risk <= flow_center_ceiling
        and len(flow.sector_risks) == 9
        and float(flow.sector_risks[4]) <= flow_s4_ceiling
    )
    # Only keep `need_backstep` door-jamb lock in A+B mode when the cue is an actual wall/dark jamb
    # or flow does not prove strong open-ground cruising (prevents outdoor grass/cliff edges beside
    # an open road from locking the bot into backstep while still protecting real doorframe jams!).
    door_jamb_lock = bool(
        preserve_door_gap
        and (
            center_cue in ("WALL", "DARK")
            or not flow_confirms_clear_walk
            or flow is None
            or float(flow.ground_flow_v) < 0.35
            or flow.center_risk > 0.25
        )
    )
    depth_blocks_center = bool(
        has_depth
        and depth is not None
        and (
            depth.dropoff_ahead
            or (
                not depth_fog_suppressed
                and (
                    depth.center_blocked
                    or (len(depth.sector_risks) == 9 and float(depth.sector_risks[4]) >= 0.50)
                )
            )
        )
    )
    mm_no_contradiction = bool(
        not has_mm
        or minimap is None
        or not getattr(minimap, "model_ready", False)
        or (
            minimap.goal_clear_yd >= 16.0
            and not minimap.goal_blocked
            and len(minimap.forward_sector_risks) == 9
            and float(minimap.forward_sector_risks[4]) <= 0.40
        )
    )
    dark_relief_ok = True
    if center_cue_is_dark:
        dark_relief_ok = bool(mm_present_outdoor and mm_no_contradiction)
    if (
        flow_confirms_clear_walk
        and not depth_blocks_center
        and not door_jamb_lock
        and mm_no_contradiction
        and dark_relief_ok
        and block_threshold <= risks[4]
    ):
        risks[4] = min(risks[4], 0.34)
        cues[4] = "OPEN"

    # Layer A: Top-Down 2D Outdoor Minimap (additive 20-40 yd anticipation; never vetoes a 3D wall
    # and never smears a building roof over an open 3D doorway gap!)
    if has_mm and minimap is not None:
        w_mm = 0.34 if minimap.model_ready else 0.16
        for si in range(9):
            mr = float(minimap.forward_sector_risks[si])
            cr = risks[si]
            # Never overwrite an open 3D doorway gap right beside a close wall/pillar,
            # nor a live-video Depth+Flow confirmed open doorway/field corridor
            if si in relieved_open_sectors:
                continue
            if cv_scan.center_blocked and cv_scan.sector_risks[si] <= 0.35:
                continue
            if mr > cr:
                risks[si] = (1.0 - w_mm) * cr + w_mm * mr
                if minimap.model_ready and mr >= 0.74:
                    risks[si] = max(risks[si], 0.66)
                    if cues[si] == "OPEN":
                        cues[si] = "CLIFF"

    fused_risks = tuple(round(min(1.0, max(0.0, r)), 3) for r in risks)
    fused_cues = tuple(cues)
    center_risk = fused_risks[4]
    left_risk = round(float(sum(fused_risks[1:4]) / 3.0), 3)
    right_risk = round(float(sum(fused_risks[5:8]) / 3.0), 3)
    center_blocked = center_risk >= block_threshold

    eff = [
        0.65 * fused_risks[i] + 0.35 * 0.5 * (fused_risks[max(0, i - 1)] + fused_risks[min(8, i + 1)])
        for i in range(9)
    ]
    dead_end = center_blocked and (min(fused_risks[1:8]) >= dead_end_threshold or min(eff[1:8]) >= 0.58)
    if (
        has_depth
        and depth is not None
        and depth.dead_end
        and not depth_fog_suppressed
        and center_risk >= 0.72
        and not preserve_door_gap
    ):
        dead_end = True

    best_run, cur_run = 0, 0
    for r in fused_risks:
        if r < 0.58:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
        else:
            cur_run = 0

    best_i, best_steer = _select_vfh_steer(
        fused_risks,
        center_blocked=center_blocked,
        dead_end=dead_end,
        desired_rel_deg=desired_rel_deg,
        prefer_side=prefer_side,
    )

    need_backstep = (
        center_blocked
        and (not dead_end)
        and center_risk >= 0.88
        and max(fused_risks[3], fused_risks[5]) >= 0.85
        and min(fused_risks) <= 0.35
        and abs(best_steer) >= 22.0
    )
    obs_span, obs_wfrac, obs_size, rec_turn, rec_steps, rec_walk_s, rec_walk_yd = analyze_obstacle_extent(
        fused_risks,
        center_risk=center_risk,
        left_risk=left_risk,
        right_risk=right_risk,
        center_blocked=center_blocked,
        dead_end=dead_end,
        best_steer_deg=best_steer,
        prefer_side=prefer_side,
    )

    return replace(
        cv_scan,
        sector_risks=fused_risks,
        center_risk=center_risk,
        left_risk=left_risk,
        right_risk=right_risk,
        center_blocked=center_blocked,
        dead_end=dead_end,
        best_sector=best_i,
        best_steer_deg=best_steer,
        best_sector_risk=fused_risks[best_i],
        sector_cues=fused_cues,
        blocked_cue=fused_cues[4] if center_blocked else "OPEN",
        corridor_width=best_run,
        need_backstep=need_backstep,
        obstacle_blocked_sectors=obs_span,
        obstacle_width_frac=obs_wfrac,
        obstacle_size_class=obs_size,
        recommended_turn_deg=rec_turn,
        recommended_walk_steps=rec_steps,
        recommended_walk_s=rec_walk_s,
        recommended_walk_yd=rec_walk_yd,
    )
