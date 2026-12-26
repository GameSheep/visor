"""Tests for skin/biome/lighting/heading/mirror-invariant OpenCV vision and online calibration."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np

from scripts.wow_bot import _format_vision_event
from tests.test_wow_quest_plan import scenario
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.experience_coach import (
    ExperienceMemory,
    WoWLLMCoach,
    project_visual_objective,
)
from visor.games.wow_classic.lamp_state import LampSnapshot
from visor.games.wow_classic.visual_learner import SectorTraversabilityModel
from visor.games.wow_classic.visual_memory import (
    VisualSceneMemory,
    compute_scene_fingerprint,
)
from visor.games.wow_classic.visual_obstacle import (
    scan_doorway_opening,
    scan_forward_corridor,
)
from visor.games.wow_classic.visual_structure import (
    StructuralMemory,
    extract_structural_signature,
    structural_similarity,
)


# Four radically different visual palettes / lighting conditions (BGR tuples)
BIOME_SKINS: dict[str, dict[str, tuple[int, int, int]]] = {
    "tirisfal_dark": {
        "sky": (128, 122, 118),
        "ground_a": (44, 38, 42),
        "ground_b": (34, 30, 34),
        "wall_a": (62, 54, 58),
        "wall_b": (24, 22, 26),
        "interior": (34, 32, 36),
        "exterior": (98, 138, 92),
    },
    "barrens_desert": {
        "sky": (225, 192, 140),
        "ground_a": (106, 152, 186),
        "ground_b": (94, 138, 172),
        "wall_a": (72, 108, 156),
        "wall_b": (42, 66, 102),
        "interior": (44, 48, 54),
        "exterior": (125, 186, 225),  # bright yellow ochre desert, zero green!
    },
    "dun_morogh_snow": {
        "sky": (236, 212, 186),
        "ground_a": (196, 190, 184),
        "ground_b": (178, 174, 170),
        "wall_a": (108, 102, 96),
        "wall_b": (56, 52, 48),
        "interior": (42, 40, 44),
        "exterior": (228, 224, 220),  # bright white snow courtyard, zero green!
    },
    "elwynn_forest": {
        "sky": (230, 196, 148),
        "ground_a": (66, 112, 74),
        "ground_b": (56, 98, 62),
        "wall_a": (62, 78, 96),
        "wall_b": (32, 40, 52),
        "interior": (38, 36, 36),
        "exterior": (82, 154, 92),
    },
}


def _render_corridor_scene(
    skin_name: str,
    layout: str,
    *,
    w: int = 1280,
    h: int = 720,
) -> np.ndarray:
    """Render a synthetic 3D-like WoW playfield frame under arbitrary biome palette & lighting.

    Layouts:
      - `open_road`: open ground plane + bright sky across all sectors
      - `wall_left_gap_right`: tall stone/cliff wall covering left + center (x=0..0.64w), open flank on right
      - `wall_right_gap_left`: exact left-right mirror (wall covering center + right x=0.36w..w, open flank on left)
      - `dead_end`: full-width close cliff/masonry wall blocking sky and all sectors
    """
    pal = BIOME_SKINS[skin_name]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * 0.34)

    # 1. Sky gradient (smooth bright region above horizon)
    sky = np.asarray(pal["sky"], dtype=np.float32)
    for y in range(horizon):
        t = y / max(1, horizon)
        col = np.clip(sky * (1.02 - 0.10 * t), 0, 255).astype(np.uint8)
        img[y, :] = col

    # 2. Ground plane with subtle horizontal perspective banding (gy >= gx like walkable grass/sand/snow)
    ga = np.asarray(pal["ground_a"], dtype=np.float32)
    gb = np.asarray(pal["ground_b"], dtype=np.float32)
    yy = np.arange(horizon, h, dtype=np.float32)[:, None]
    stripe = 0.5 + 0.5 * np.sin((yy - horizon) * 0.28)
    # Subtle depth brightening toward foreground
    depth = 0.90 + 0.12 * ((yy - horizon) / max(1.0, h - horizon))
    ground_rows = np.clip((ga * stripe + gb * (1.0 - stripe)) * depth, 0, 255).astype(np.uint8)
    img[horizon:, :] = ground_rows[:, None, :]

    # Add light organic ground speckle (deterministic, low amplitude so ground stays smooth)
    rng = np.random.default_rng(17)
    noise = rng.integers(-4, 5, size=(h - horizon, w, 1), dtype=np.int16)
    img[horizon:] = np.clip(img[horizon:].astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def _paint_wall(x0: int, x1: int, y0: int, y1: int) -> None:
        wa = np.asarray(pal["wall_a"], dtype=np.float32)
        wb = np.asarray(pal["wall_b"], dtype=np.float32)
        xx = np.arange(x0, x1, dtype=np.float32)[None, :]
        # Strong vertical pillar/stone fluting (gx > gy), classic 3D vertical wall signature
        ribs = 0.5 + 0.5 * np.sin(xx * 0.22)
        # Vertical dark seams every 36 px
        seams = ((np.arange(x0, x1) % 36) < 4).astype(np.float32)[None, :]
        block = wa * (0.55 + 0.45 * ribs[:, :, None]) * (1.0 - 0.55 * seams[:, :, None]) + wb * (
            0.45 * seams[:, :, None]
        )
        wall_patch = np.repeat(np.clip(block, 0, 255).astype(np.uint8), y1 - y0, axis=0)
        # Faint masonry mortar lines so wall is textured vertically and structurally distinct
        for my in range(0, y1 - y0, 44):
            wall_patch[my : min(y1 - y0, my + 2), :] = np.clip(
                wall_patch[my : min(y1 - y0, my + 2), :].astype(np.int16) - 18, 0, 255
            ).astype(np.uint8)
        img[y0:y1, x0:x1] = wall_patch

    if layout == "wall_left_gap_right":
        _paint_wall(0, int(w * 0.63), int(h * 0.08), int(h * 0.62))
    elif layout == "wall_right_gap_left":
        _paint_wall(int(w * 0.37), w, int(h * 0.08), int(h * 0.62))
    elif layout == "dead_end":
        _paint_wall(0, w, 0, int(h * 0.66))
    elif layout != "open_road":
        raise ValueError(f"Unknown layout: {layout}")

    return img


def _render_doorway_scene(skin_name: str, *, w: int = 1280, h: int = 720) -> np.ndarray:
    """Render a dim interior wall with a framed bright doorway opening to a biome exterior."""
    pal = BIOME_SKINS[skin_name]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    interior = np.asarray(pal["interior"], dtype=np.uint8)
    exterior = np.asarray(pal["exterior"], dtype=np.uint8)

    # Interior dark walls everywhere
    img[:, :] = interior
    # Vertical wainscoting texture on left and right walls
    for x in range(0, w, 28):
        img[:, x : min(w, x + 3)] = np.clip(interior.astype(np.int16) - 10, 0, 255).astype(np.uint8)

    # Central doorway opening: x in [0.43w, 0.57w], y in [0.22h, 0.68h]
    dx0, dx1 = int(w * 0.43), int(w * 0.57)
    dy0, dy1 = int(h * 0.22), int(h * 0.68)
    # Bright sky in upper doorway + biome ground in lower doorway
    split = int(h * 0.44)
    img[dy0:split, dx0:dx1] = np.asarray(pal["sky"], dtype=np.uint8)
    img[split:dy1, dx0:dx1] = exterior
    # Dark interior floor beneath the doorway
    img[dy1:, :] = np.clip(interior.astype(np.int16) + 6, 0, 255).astype(np.uint8)
    return img


def _snap(
    x: float,
    y: float,
    *,
    zone_hash: int = 32560,
    combat: bool = False,
    ready: bool = True,
) -> LampSnapshot:
    _, base, _ = scenario()
    return replace(
        base,
        ready=ready,
        v2_ready=True,
        has_coords=True,
        zone_hash=zone_hash,
        x=x,
        y=y,
        hp_pct=100,
        power_pct=100,
        combat=combat,
        level=3,
    )


def test_cross_biome_corridor_perception_and_mirror_structural_invariance() -> None:
    """OpenCV corridor scan + StructuralSignature must recognize the same 3D layout across
    dark Tirisfal, bright yellow Barrens, bright white snow, green forest, and L/R mirror."""
    sigs_left: dict[str, object] = {}
    sigs_mirror: dict[str, object] = {}

    for skin in BIOME_SKINS:
        open_img = _render_corridor_scene(skin, "open_road")
        sc_open = scan_forward_corridor(open_img, include_features=True)
        assert sc_open.valid, f"{skin} open_road invalid"
        assert not sc_open.center_blocked, f"{skin} open_road falsely blocked: {sc_open}"
        assert not sc_open.dead_end, f"{skin} open_road falsely dead_end: {sc_open}"

        dead_img = _render_corridor_scene(skin, "dead_end")
        sc_dead = scan_forward_corridor(dead_img)
        assert sc_dead.valid and sc_dead.center_blocked and sc_dead.dead_end, (
            f"{skin} dead_end missed: {sc_dead}"
        )

        wall_l = _render_corridor_scene(skin, "wall_left_gap_right")
        sc_l = scan_forward_corridor(wall_l, include_features=True)
        assert sc_l.valid and sc_l.center_blocked, f"{skin} wall_left not blocked: {sc_l}"
        assert sc_l.left_risk > sc_l.right_risk + 0.15, f"{skin} wall_left asymmetry failed: {sc_l}"
        assert sc_l.best_steer_deg > 10.0, f"{skin} wall_left should steer right: {sc_l}"
        sig_l = extract_structural_signature(sc_l)
        assert sig_l is not None and sig_l.mirror_sign == 1
        assert sig_l.archetype in ("wall_with_flank", "doorway_gap", "steep_slope")
        sigs_left[skin] = sig_l

        wall_r = _render_corridor_scene(skin, "wall_right_gap_left")
        sc_r = scan_forward_corridor(wall_r, include_features=True)
        assert sc_r.valid and sc_r.center_blocked, f"{skin} wall_right not blocked: {sc_r}"
        assert sc_r.right_risk > sc_r.left_risk + 0.15, f"{skin} wall_right asymmetry failed: {sc_r}"
        assert sc_r.best_steer_deg < -10.0, f"{skin} wall_right should steer left: {sc_r}"
        sig_r = extract_structural_signature(sc_r)
        assert sig_r is not None and sig_r.mirror_sign == -1
        sigs_mirror[skin] = sig_r

    # Dark Tirisfal wall-left matches bright yellow Barrens, bright snow, and mirrored forest!
    base = sigs_left["tirisfal_dark"]
    for other_skin in ("barrens_desert", "dun_morogh_snow", "elwynn_forest"):
        sim_same = structural_similarity(
            base.archetype, base.vec, base.goal_bucket,
            sigs_left[other_skin].archetype, sigs_left[other_skin].vec, sigs_left[other_skin].goal_bucket,
        )
        sim_mir = structural_similarity(
            base.archetype, base.vec, base.goal_bucket,
            sigs_mirror[other_skin].archetype, sigs_mirror[other_skin].vec, sigs_mirror[other_skin].goal_bucket,
        )
        assert sim_same >= 0.85, f"tirisfal -> {other_skin} sim too low: {sim_same}"
        assert sim_mir >= 0.85, f"tirisfal -> mirrored {other_skin} sim too low: {sim_mir}"


def test_doorway_opening_detects_non_green_desert_and_snow_biomes() -> None:
    """Interior doorway detection must work when looking out onto yellow desert or white snow,
    not only green grass."""
    for skin in ("elwynn_forest", "barrens_desert", "dun_morogh_snow"):
        frame = _render_doorway_scene(skin)
        door = scan_doorway_opening(frame)
        assert door.valid and door.found, f"{skin} doorway missed: {door}"
        assert door.is_framed_doorway, f"{skin} framed doorway missed: {door}"
        assert abs(door.door_angle_deg) <= 12.0, f"{skin} doorway angle off-center: {door}"


def test_structural_memory_cross_skin_zone_heading_mirror_and_local_veto(tmp_path: Path) -> None:
    """End-to-end CleanBot transfer:
    1. Distills verified avoid_terrain habits from 2 independent sites in dark Tirisfal (zone 32560, hdg 0 deg).
    2. Single site does NOT prematurely generalize to a new zone.
    3. Reloaded in a new bot in bright yellow Barrens (zone 99005, hdg 225 deg) with a left-right
       MIRRORED wall layout: raw pixel memory misses, StructuralMemory recalls and un-mirrors +52 -> -52 deg.
    4. Local failure immediately vetoes the recalled habit at that site without poisoning other sites.
    5. Non-transferable kinds (quest_npc / mob_camp) never leak into StructuralMemory.
    """
    vmem_path = tmp_path / "vision_memory.json"
    vmem = VisualSceneMemory(vmem_path)
    coach = WoWLLMCoach(base_url="", api_key="", backlog_path=None)
    bot = CleanBot(mode="quest", vision_first=True, visual_memory=vmem, coach=coach)

    tirisfal_wall_l = _render_corridor_scene("tirisfal_dark", "wall_left_gap_right")
    barrens_wall_r = _render_corridor_scene("barrens_desert", "wall_right_gap_left")
    fp_tir = compute_scene_fingerprint(tirisfal_wall_l)
    fp_bar = compute_scene_fingerprint(barrens_wall_r)
    assert fp_tir is not None and fp_bar is not None

    # Helper: simulate VLM adoption + verified physical progress along detour (+52 deg from heading 0)
    def _teach_site(site_x: float, site_y: float, t0: float, kind: str = "avoid_terrain") -> None:
        snap0 = _snap(site_x, site_y, zone_hash=32560)
        bot.last_visual_scan = bot._scan_corridor(tirisfal_wall_l)
        bot.last_visual_scan_at = t0
        bot.last_scout_structural_sig = bot._current_structural_signature(
            tirisfal_wall_l, 0.0, scan=bot.last_visual_scan, include_door=True
        )
        bot.last_scout_structural_at = t0
        obj = project_visual_objective(
            cur_x=site_x,
            cur_y=site_y,
            cur_heading_deg=0.0,
            rel_deg=52.0,
            dist_yd=24.0,
            kind=kind,
            description="左侧高墙，向右绕行",
            source="vlm",
            now=t0,
            priority=115 if kind == "avoid_terrain" else 90,
            source_frame_fp=fp_tir,
        )
        assert obj is not None
        if kind == "avoid_terrain":
            bot.vision_detour_heading = obj.compass_bearing_deg
            bot.vision_detour_until = t0 + 10.0
            bot._begin_scene_trial(
                "v_seed", obj, snap0, t0, structural_sig=bot.last_scout_structural_sig
            )
        else:
            bot.set_visual_objective(obj, snap=snap0)
            bot._begin_scene_trial(
                "v_npc", obj, snap0, t0, structural_sig=bot.last_scout_structural_sig
            )
        bot.w_held = True
        rad = math.radians(obj.compass_bearing_deg)
        sx, sy = bot.grid.aspect
        # Walk 4 seconds along compass bearing (+52 deg -> ~12 yards)
        for step_i in range(1, 5):
            t_cur = t0 + step_i * 1.0
            dist_step = step_i * 3.0
            nx = site_x + dist_step * math.sin(rad) / sx
            ny = site_y - dist_step * math.cos(rad) / sy
            bot._observe_scene_trial(_snap(nx, ny, zone_hash=32560), t_cur)
        bot.vision_detour_heading = None
        bot.vision_detour_until = 0.0
        bot.clear_visual_objective("test_done")

    # 1) Non-transferable quest_npc must NEVER enter StructuralMemory
    _teach_site(28.0, 62.0, 10.0, kind="quest_npc")
    assert len(vmem.structural.habits) == 0

    # 2) Site 1 verified avoid_terrain -> stored with 1 site, must NOT generalize to new zone yet
    _teach_site(30.0, 62.0, 30.0, kind="avoid_terrain")
    assert len(vmem.structural.habits) == 1
    assert len(vmem.structural.habits[0].win_sites) == 1
    assert vmem.structural.habits[0].canon_rel_deg == 52.0

    bot_probe = CleanBot(mode="quest", vision_first=True, visual_memory=vmem, coach=coach)
    snap_new = _snap(45.0, 50.0, zone_hash=99005)
    bot_probe._trigger_vision_scout(
        barrens_wall_r, snap_new, 225.0, 100.0, force=True, allow_vlm=False
    )
    assert bot_probe.structural_recalls == 0, "Single-site structural habit must not transfer yet"

    # 3) Site 2 (>24 yd away in zone 32560) verified -> now 2 independent sites!
    _teach_site(34.0, 62.0, 120.0, kind="avoid_terrain")
    assert len(vmem.structural.habits) == 1
    assert len(vmem.structural.habits[0].win_sites) == 2
    assert vmem.structural.habits[0].wins == 2

    # Save & reload v3 vision_memory.json into a fresh bot instance
    vmem.save(vmem_path)
    reloaded = VisualSceneMemory(vmem_path)
    assert len(reloaded.structural.habits) == 1

    # Confirm raw pixel match misses completely in the re-skinned mirrored new zone
    assert (
        reloaded.match_scene(
            fp_bar, mode="quest", heading_deg=225.0, zone_hash=99005, now=200.0
        )
        is None
    )

    # Fresh bot in bright yellow Barrens (zone 99005), facing SW (225 deg), L/R MIRRORED wall!
    bot2 = CleanBot(mode="quest", vision_first=True, visual_memory=reloaded, coach=coach)
    bot2._trigger_vision_scout(
        barrens_wall_r, snap_new, 225.0, 200.0, force=True, allow_vlm=False
    )
    assert bot2.structural_recalls == 1
    recall_ev = [e for e in bot2.vision_events if e.get("event") == "structural_recall"]
    assert len(recall_ev) == 1
    assert recall_ev[0]["mirrored"] is True
    # Original learned +52 deg (right open); mirrored scene has left open -> un-mirrored to -52 deg!
    assert abs(recall_ev[0]["rel_deg"] - (-52.0)) <= 1.0
    assert bot2.vision_detour_heading is not None
    expected_hdg = (225.0 - 52.0) % 360.0
    assert abs(bot2.vision_detour_heading - expected_hdg) <= 1.5
    assert bot2.active_structural_id == reloaded.structural.habits[0].habit_id

    # 4) Local counterexample: recalled detour fails at (45.0, 50.0) -> local veto!
    bot2._record_scene_mem_failure(202.0, reason="SLOPE_CLIMB", snap=snap_new)
    evict_ev = [e for e in bot2.vision_events if e.get("event") == "structural_evict"]
    assert len(evict_ev) == 1
    assert evict_ev[0]["evicted"] is False  # wins=2, fails=1 -> retained globally, vetoed locally
    # Immediately retrying at the same new spot must NOT recall the failed habit
    bot2.vision_detour_heading = None
    bot2.vision_detour_until = 0.0
    bot2.recent_failed_scene_ids.clear()  # prove StructuralMemory's own fail_sites enforces local veto
    bot2._trigger_vision_scout(
        barrens_wall_r, snap_new, 225.0, 220.0, force=True, allow_vlm=False
    )
    assert bot2.structural_recalls == 1, "Local fail_site must block re-recall at same spot"

    # Yet at a third distant spot (>24 yd away), the still-winning habit can still transfer
    snap_far = _snap(55.0, 50.0, zone_hash=99005)
    bot2._trigger_vision_scout(
        barrens_wall_r, snap_far, 225.0, 230.0, force=True, allow_vlm=False
    )
    assert bot2.structural_recalls == 2


def test_online_corridor_self_calibration_and_interruption_safety(tmp_path: Path) -> None:
    """CleanBot must self-calibrate OpenCV sector traversability online from verified
    straight-line GPS motion, reject combat/turning interruptions, stay strictly bounded,
    and persist cleanly via .npz."""
    model = SectorTraversabilityModel()
    assert not model.ready
    bot = CleanBot(mode="quest", vision_first=True, corridor_model=model)

    walk_frame = _render_corridor_scene("barrens_desert", "open_road")
    wall_frame = _render_corridor_scene("barrens_desert", "dead_end")
    base_walk = scan_forward_corridor(walk_frame)
    base_wall = scan_forward_corridor(wall_frame)
    assert base_walk.valid and base_wall.valid

    # 1) Interrupted probe (combat or sharp heading turn) must produce ZERO updates
    bot.w_held = True
    bot.est_heading = 90.0
    bot._observe_corridor_calibration(_snap(30.0, 50.0, zone_hash=99005), walk_frame, 10.0, minimap_hdg=90.0, walking=True)
    assert bot.corridor_probe is not None
    # Combat interrupts -> probe cleared without calibration
    bot._observe_corridor_calibration(_snap(30.2, 50.0, zone_hash=99005, combat=True), walk_frame, 10.8, minimap_hdg=90.0, walking=True)
    assert bot.corridor_probe is None
    assert bot.vision_calibrations == 0

    # Turn > 15 deg mid-walk -> probe cleared without calibration
    bot._observe_corridor_calibration(_snap(30.0, 50.0, zone_hash=99005), walk_frame, 12.0, minimap_hdg=90.0, walking=True)
    assert bot.corridor_probe is not None
    bot._observe_corridor_calibration(_snap(30.2, 50.0, zone_hash=99005), walk_frame, 12.8, minimap_hdg=130.0, walking=True)
    assert bot.vision_calibrations == 0

    # 2) Feed 3 verified clear straight walks (heading 90 deg = +x) and 3 verified wall pins
    t = 20.0
    sx, _ = bot.grid.aspect
    for i in range(3):
        x0 = 20.0 + i * 2.0
        bot.last_visual_scan = None
        bot.last_corridor_feat_at = -100.0
        bot._observe_corridor_calibration(_snap(x0, 50.0, zone_hash=99005), walk_frame, t, minimap_hdg=90.0, walking=True)
        assert bot.corridor_probe is not None
        t += 0.8
        bot._observe_corridor_calibration(
            _snap(x0 + 4.0 / sx, 50.0, zone_hash=99005), walk_frame, t, minimap_hdg=92.0, walking=True
        )
        t += 1.0
    assert model.trained_neg == 3
    assert model.trained_pos == 0
    assert not model.ready, "Model must remain inactive until both positive and negative samples >= 3"

    for i in range(3):
        x0 = 40.0 + i * 2.0
        bot.last_visual_scan = None
        bot.last_corridor_feat_at = -100.0
        bot._observe_corridor_calibration(_snap(x0, 50.0, zone_hash=99005), wall_frame, t, minimap_hdg=90.0, walking=True)
        assert bot.corridor_probe is not None
        t += 1.4
        bot._observe_corridor_calibration(_snap(x0 + 0.002, 50.0, zone_hash=99005), wall_frame, t, minimap_hdg=90.0, walking=True)
        t += 1.0

    assert model.trained_pos == 3
    assert model.trained_neg == 3
    assert model.ready
    assert model.dirty
    assert bot.vision_calibrations == 6
    cal_events = [e for e in bot.vision_events if e.get("event") == "vision_calibrated"]
    assert len(cal_events) == 6
    assert cal_events[-1]["ready"] is True

    # 3) Live inference via _scan_corridor shifts risk in the right direction within +-max_residual
    cal_walk = bot._scan_corridor(walk_frame)
    cal_wall = bot._scan_corridor(wall_frame)
    assert cal_walk.center_risk <= base_walk.center_risk + 1e-6
    assert cal_wall.center_risk >= base_wall.center_risk - 1e-6
    assert abs(cal_walk.center_risk - base_walk.center_risk) <= model.max_residual + 0.005
    assert abs(cal_wall.center_risk - base_wall.center_risk) <= model.max_residual + 0.005

    # 4) Persistence round-trip (.npz)
    npz_path = tmp_path / "sector_model.npz"
    model.save(npz_path)
    assert not model.dirty
    loaded = SectorTraversabilityModel.load(npz_path)
    assert loaded.ready
    assert loaded.trained_pos == 3 and loaded.trained_neg == 3
    f_walk = scan_forward_corridor(walk_frame, include_features=True).sector_features[4]
    f_wall = scan_forward_corridor(wall_frame, include_features=True).sector_features[4]
    assert float(loaded.predict_proba(np.asarray(f_wall, dtype=np.float32))) > float(
        loaded.predict_proba(np.asarray(f_walk, dtype=np.float32))
    )


def test_wow_bot_formats_new_structural_and_calibration_events() -> None:
    events = [
        {
            "event": "structural_recall",
            "habit_id": "st_1",
            "archetype": "wall_with_flank",
            "sim": 0.94,
            "mirrored": True,
            "sites": 3,
            "wins": 4,
            "kind": "avoid_terrain",
            "rel_deg": -52.0,
            "dist_yd": 24.0,
            "description": "右侧高墙，向左绕行",
        },
        {
            "event": "structural_lesson",
            "habit_id": "st_1",
            "archetype": "wall_with_flank",
            "sites": 2,
            "kind": "avoid_terrain",
            "gain_yd": 9.4,
            "source": "distilled",
        },
        {
            "event": "structural_evict",
            "habit_id": "st_1",
            "reason": "SLOPE_CLIMB",
            "evicted": False,
        },
        {
            "event": "vision_calibrated",
            "label": 1,
            "reason": "wall_pin",
            "prior_risk": 0.35,
            "new_prob": 0.61,
            "pos_n": 3,
            "neg_n": 3,
            "ready": True,
        },
    ]
    for ev in events:
        line = _format_vision_event(ev)
        assert "[视觉事件]" not in line, f"Fallback formatter hit for {ev}: {line}"


def test_structural_similarity_rejects_distinct_3d_archetypes() -> None:
    """Negative control: occupancy normalization and +-1 sector tolerance must NEVER
    collapse genuinely different 3D layouts (pillar vs flank-wall vs dead-end vs corridor)."""
    from visor.games.wow_classic.visual_obstacle import VisualCorridorScan

    def _scan(risks: tuple[float, ...], *, dead: bool = False, cw: int = 3) -> VisualCorridorScan:
        return VisualCorridorScan(
            valid=True,
            sector_risks=risks,
            center_risk=risks[4],
            left_risk=sum(risks[1:4]) / 3.0,
            right_risk=sum(risks[5:8]) / 3.0,
            center_blocked=risks[4] >= 0.62,
            dead_end=dead,
            best_sector=8,
            best_steer_deg=35.0,
            best_sector_risk=min(risks),
            elapsed_ms=1.0,
            corridor_width=cw,
        )

    wall_flank = extract_structural_signature(
        _scan((0.95, 0.95, 0.95, 0.95, 0.92, 0.88, 0.15, 0.10, 0.10), cw=3)
    )
    pillar = extract_structural_signature(
        _scan((0.10, 0.10, 0.15, 0.25, 0.90, 0.25, 0.15, 0.10, 0.10), cw=4)
    )
    dead_end = extract_structural_signature(
        _scan((0.95,) * 9, dead=True, cw=0)
    )
    corridor = extract_structural_signature(
        _scan((0.92, 0.90, 0.85, 0.20, 0.15, 0.20, 0.85, 0.90, 0.92), cw=3)
    )
    open_f = extract_structural_signature(
        _scan((0.10,) * 9, cw=9)
    )
    assert wall_flank and pillar and dead_end and corridor and open_f
    assert wall_flank.archetype == "wall_with_flank"
    assert pillar.archetype == "pillar_center"
    assert dead_end.archetype == "dead_end_wall"
    assert corridor.archetype == "narrow_corridor"
    assert open_f.archetype == "open_field"

    assert structural_similarity(
        wall_flank.archetype, wall_flank.vec, wall_flank.goal_bucket,
        pillar.archetype, pillar.vec, pillar.goal_bucket,
    ) == 0.0
    assert structural_similarity(
        wall_flank.archetype, wall_flank.vec, wall_flank.goal_bucket,
        corridor.archetype, corridor.vec, corridor.goal_bucket,
    ) == 0.0
    assert structural_similarity(
        wall_flank.archetype, wall_flank.vec, wall_flank.goal_bucket,
        dead_end.archetype, dead_end.vec, dead_end.goal_bucket,
    ) < 0.70

    mem = StructuralMemory()
    assert mem.remember(open_f, mode="quest", kind="avoid_terrain", rel_deg=45.0, dist_yd=20.0, priority=110) is None


def test_real_wow_fixture_reskin_breaks_pixel_memory_but_keeps_structural_match() -> None:
    """On real committed WoW Classic screenshots, hue/brightness re-skinning drops raw pixel
    similarity below recall threshold while OpenCV corridor + StructuralSignature stay invariant."""
    import cv2
    from visor.games.wow_classic.visual_memory import fingerprint_similarity

    fixtures = [
        Path("tests/fixtures/frames/img_060_user_farm_f1800.png"),
        Path("tests/fixtures/frames/img_080_user_farm_f2400.png"),
    ]
    for p in fixtures:
        assert p.is_file(), f"Missing fixture {p}"
        img = cv2.imread(str(p))
        assert img is not None
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + 65.0) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.15, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.7 + 35.0, 0, 255)
        reskinned = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        fp0 = compute_scene_fingerprint(img)
        fp1 = compute_scene_fingerprint(reskinned)
        assert fp0 is not None and fp1 is not None
        assert fingerprint_similarity(fp0, fp1) < 0.87, f"Expected pixel match to drop on {p.name}"

        sc0 = scan_forward_corridor(img)
        sc1 = scan_forward_corridor(reskinned)
        assert sc0.valid and sc0.center_blocked
        assert sc1.valid and sc1.center_blocked
        sig0 = extract_structural_signature(sc0)
        sig1 = extract_structural_signature(sc1)
        assert sig0 is not None and sig1 is not None
        sim = structural_similarity(
            sig0.archetype, sig0.vec, sig0.goal_bucket,
            sig1.archetype, sig1.vec, sig1.goal_bucket,
        )
        assert sim >= 0.85, f"Structural match failed on reskinned {p.name}: {sim}"


def test_dropped_structural_goal_penalizes_and_vetoes_habit() -> None:
    """When a recalled road_explore structural habit leads to an unreachable dropped goal,
    _penalize_dropped_scene must record failure and locally veto the structural habit."""
    vmem = VisualSceneMemory()
    bot = CleanBot(mode="quest", vision_first=True, visual_memory=vmem)
    frame_a = _render_corridor_scene("tirisfal_dark", "wall_left_gap_right")
    frame_b = _render_corridor_scene("dun_morogh_snow", "wall_right_gap_left")
    sig_a = extract_structural_signature(scan_forward_corridor(frame_a))
    assert sig_a is not None
    # Seed a 2-site verified road_explore structural habit
    h = vmem.structural.remember(
        sig_a, mode="quest", kind="road_explore", rel_deg=48.0, dist_yd=35.0, priority=80,
        description="绕墙探索主路", zone_hash=32560, pos=(30.0, 62.0), verified=True,
    )
    vmem.structural.remember(
        sig_a, mode="quest", kind="road_explore", rel_deg=48.0, dist_yd=35.0, priority=80,
        description="绕墙探索主路", zone_hash=32560, pos=(35.0, 62.0), verified=True,
    )
    assert h is not None and len(h.win_sites) == 2

    snap = _snap(48.0, 52.0, zone_hash=77701)
    bot._trigger_vision_scout(frame_b, snap, 180.0, 50.0, force=True, allow_vlm=False)
    assert bot.visual_objective is not None
    assert bot.visual_objective.source == "structural_memory"
    assert bot.visual_objective.structural_habit_id == h.habit_id

    # Simulate goal dropped as unreachable -> structural habit penalized + locally vetoed
    bot._penalize_dropped_scene(bot.visual_objective, 60.0, "obstacle_unreachable")
    evict = [e for e in bot.vision_events if e.get("event") == "structural_evict"]
    assert len(evict) == 1 and evict[0]["habit_id"] == h.habit_id
    assert h.fails == 1
    assert len(h.fail_sites) == 1

