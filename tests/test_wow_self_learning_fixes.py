"""Regression & unit tests for all P0, P1-A, and P1-B WoW self-learning fixes.

Strictly uses `tmp_path` so real user memory under `profiles/wow-map/` is never modified.
"""

from __future__ import annotations

from dataclasses import replace
import json
import time

import cv2
import numpy as np
import pytest

from visor.games.wow_classic.clean_bot import CleanBot, NavNode
from visor.games.wow_classic.experience_coach import (
    ExperienceMemory,
    ExperienceRecipe,
    ProgressAnomaly,
)
from visor.games.wow_classic.experience_distiller import (
    analyze_bot_logs,
    analyze_evolution_backlog,
    distill_experience_memory,
    generate_session_summary,
)
from visor.games.wow_classic.failure_memory import action_key
from tests.test_wow_quest_navigation import scenario
from visor.games.wow_classic.local_map import LocalOccupancyGrid, MAX_FREE_PER_ZONE
from visor.games.wow_classic.nav_graph import NavGraph
from visor.games.wow_classic.passability import PassabilityMap
from visor.games.wow_classic.tirisfal_route import (
    ZONE_YARDS_PER_UNIT,
    ZoneScaleCalibrator,
    dist_yards,
    zone_yards_per_unit,
)
from visor.games.wow_classic.visual_learner import (
    FEATURE_DIM,
    LabeledSectorSample,
    SectorTraversabilityModel,
    extract_sector_features,
    train_and_validate,
)
from visor.games.wow_classic.visual_memory import VisualFingerprint, VisualSceneMemory
from visor.games.wow_classic.visual_obstacle import scan_forward_corridor


def _make_fp(seed: int) -> VisualFingerprint:
    rng = np.random.default_rng(seed)
    g = rng.normal(size=96).astype(np.float32)
    g /= max(1e-6, float(np.linalg.norm(g)))
    e = rng.normal(size=96).astype(np.float32)
    e /= max(1e-6, float(np.linalg.norm(e)))
    c = rng.uniform(0.0, 1.0, size=24).astype(np.float32)
    c /= max(1e-6, float(np.linalg.norm(c)))
    return VisualFingerprint(gray=g, edge=e, color=c)


def _make_snap(**kwargs):
    _, base_snap, _ = scenario()
    vals = dict(
        v2_ready=True,
        ready=True,
        has_coords=True,
        zone_hash=32560,
        x=31.0,
        y=66.0,
        level=4,
        xp_pct=20,
        hp_pct=100,
        power_pct=100,
        combat=False,
        player_dead=False,
        player_ghost=False,
        mode=0,
        quest_count=2,
        free_bag_slots=8,
    )
    vals.update(kwargs)
    return replace(base_snap, **vals)


def test_visual_memory_wall_clock_lru_zone_isolation_and_mob_hits(tmp_path):
    path = tmp_path / "vision_memory.json"
    # Craft a legacy v2 file full of monotonic-uptime timestamps (like real 2.6e6 data!)
    max_scenes = VisualSceneMemory().max_scenes
    legacy_scenes = []
    for i in range(max_scenes):
        fp = _make_fp(1000 + i)
        legacy_scenes.append(
            {
                "entry_id": f"old_{i}",
                "mode": "quest",
                "kind": "road_explore",
                "rel_deg": 0.0,
                "dist_yd": 40.0,
                "priority": 80,
                "description": f"old_{i}",
                "heading_deg": 90.0,
                "zone_hash": 32560,
                "is_quest_mob": False,
                "combat_style": "melee",
                "wins": 0,
                "legacy_wins": 2,
                "fails": 0,
                "last_used_at": 2_600_000.0 + i,  # legacy uptime seconds!
                "fp_data": fp.to_compact(),
            }
        )
    path.write_text(
        json.dumps({"version": 2, "last_id": 200, "scenes": legacy_scenes, "mobs": []}),
        encoding="utf-8",
    )

    mem = VisualSceneMemory(path)
    # All legacy monotonic timestamps must be converted to historical wall-clock (> 1e9)
    assert all(s.last_used_at >= 1_000_000_000.0 for s in mem.scenes)

    # Now add a brand-new post-reboot scene (passing small monotonic now=12.0!).
    # Under the old bug, 12.0 < 2.6e6 caused the NEW scene to be immediately evicted!
    fresh_fp = _make_fp(9999)
    fresh = mem.remember_scene(
        fresh_fp,
        mode="quest",
        kind="mob_camp",
        rel_deg=15.0,
        dist_yd=35.0,
        priority=90,
        description="fresh_post_reboot",
        heading_deg=90.0,
        zone_hash=32560,
        now=12.0,
    )
    assert fresh is not None
    assert any(s.entry_id == fresh.entry_id for s in mem.scenes), "Fresh scene must NOT be evicted by ancient legacy scenes!"
    assert fresh.last_used_at >= 1_000_000_000.0

    # Zone isolation: matching from a different zone must NOT recall a zone-32560 scene!
    mem.record_scene_outcome(fresh.entry_id, success=True)
    assert mem.match_scene(fresh_fp, mode="quest", heading_deg=90.0, zone_hash=32560, now=20.0) is not None
    assert mem.match_scene(fresh_fp, mode="quest", heading_deg=90.0, zone_hash=99001, now=20.0) is None

    # Legacy-only scene recall softens cleanly from 0.92 -> 0.90 when legacy_wins > 0 and fails == 0
    old_entry = mem.scenes[0]
    ofp = VisualFingerprint.from_compact(old_entry.fp_data)
    assert ofp is not None
    ortho = _make_fp(7777)
    # Build query with cosine similarity ~0.91 across gray & edge, and matching color hist
    og = ortho.gray - float(np.dot(ortho.gray, ofp.gray)) * ofp.gray
    og /= max(1e-6, float(np.linalg.norm(og)))
    oe = ortho.edge - float(np.dot(ortho.edge, ofp.edge)) * ofp.edge
    oe /= max(1e-6, float(np.linalg.norm(oe)))
    q_fp = VisualFingerprint(
        gray=(0.905 * ofp.gray + np.sqrt(1.0 - 0.905**2) * og).astype(np.float32),
        edge=(0.905 * ofp.edge + np.sqrt(1.0 - 0.905**2) * oe).astype(np.float32),
        color=ofp.color.copy(),
    )
    hit_legacy = mem.match_scene(q_fp, mode="quest", heading_deg=90.0, zone_hash=32560, now=25.0)
    assert hit_legacy is not None and hit_legacy[0].entry_id == old_entry.entry_id

    # remember_mob must NOT inflate self.mob_hits on writes!
    mob_fp = _make_fp(5555)
    mem.remember_mob(mob_fp, label="Scarlet", killed=True, hp_loss=10.0, zone_hash=32560, now=30.0)
    mem.remember_mob(mob_fp, label="Scarlet", killed=True, hp_loss=12.0, zone_hash=32560, now=35.0)
    assert mem.mob_hits == 0
    assert mem.match_mob(mob_fp, zone_hash=32560, now=40.0) is not None
    assert mem.mob_hits == 1
    assert mem.match_mob(mob_fp, zone_hash=99001, now=41.0) is None


def test_passability_observe_pose_resets_on_zone_or_distance():
    pm = PassabilityMap()
    pm.observe_pose(31.0, 66.0, 32560)
    pm.mark(90.0, 10.0, blocked=True, weight=1.0)
    assert pm.blockedness(90.0, 10.0) > 0.5
    # Small 5 yd step in same zone -> keeps memory
    assert pm.observe_pose(31.1, 66.0, 32560) is False
    assert pm.blockedness(90.0, 10.0) > 0.5
    # Moving >= 22 yd away -> resets stale world-bearing walls
    assert pm.observe_pose(31.8, 66.0, 32560) is True
    assert pm.blockedness(90.0, 10.0) == 0.0 and pm.resets == 1
    # Zone transition -> resets immediately even at identical coords
    pm.mark(180.0, 20.0, blocked=True, weight=1.0)
    assert pm.observe_pose(31.8, 66.0, 99002) is True
    assert pm.blockedness(180.0, 20.0) == 0.0 and pm.resets == 2


def test_zone_scale_calibrator_and_multi_zone_local_map(tmp_path):
    test_zone = 88123
    ZONE_YARDS_PER_UNIT.pop(test_zone, None)
    try:
        cal = ZoneScaleCalibrator(run_speed_yps=7.0)
        # Simulate unknown zone with true scale (30.0, 20.0) yd/unit (3:2 ratio)
        # Walking east (heading=90) at 7.0 yd/s -> dx = 7.0/30.0 = 0.23333 u/s
        calibrated = None
        x = 40.0
        t = 10.0
        for _ in range(5):
            cal.observe(test_zone, x, 50.0, 90.0, t, walking=True)
            t += 2.0
            x += (7.0 * 2.0) / 30.0
            res = cal.observe(test_zone, x, 50.0, 90.0, t, walking=True)
            if res is not None:
                calibrated = res
        assert calibrated is not None
        assert abs(calibrated[0] - 30.0) < 0.8 and abs(calibrated[1] - 20.0) < 0.6
        assert zone_yards_per_unit(test_zone) == calibrated
        assert abs(dist_yards(40.0, 50.0, 41.0, 50.0, zone_hash=test_zone) - calibrated[0]) < 0.2

        # Multi-zone LocalOccupancyGrid isolation + atomic v2 persistence + extra_meta
        grid = LocalOccupancyGrid(zone_hash=32560)
        c1 = grid.mark_blocked_ahead(31.0, 66.0, 90.0)
        assert c1 in grid.blocked
        assert grid.switch_zone(test_zone) is True
        assert grid.zone_hash == test_zone
        assert c1 not in grid.blocked  # zero cross-zone pollution!
        c2 = grid.mark_blocked_ahead(40.0, 50.0, 0.0)
        assert c2 in grid.blocked

        # Free-cell pruning cap check
        for i in range(MAX_FREE_PER_ZONE + 600):
            grid.free[(i, 0)] = i + 1
        grid.extra_meta["turn_rate_dps"] = 165.5
        save_path = tmp_path / "obstacles.json"
        grid.save(save_path)
        assert not save_path.with_name("obstacles.json.tmp").exists()

        reloaded = LocalOccupancyGrid.load(save_path)
        assert reloaded.zone_hash == test_zone
        assert len(reloaded.free) <= MAX_FREE_PER_ZONE
        assert c2 in reloaded.blocked
        assert reloaded.extra_meta["turn_rate_dps"] == 165.5
        assert reloaded.switch_zone(32560) is True
        assert c1 in reloaded.blocked and c2 not in reloaded.blocked
    finally:
        ZONE_YARDS_PER_UNIT.pop(test_zone, None)


def test_clean_bot_persists_learned_state_and_unstarves_stuck_in_state(tmp_path):
    grid = LocalOccupancyGrid(zone_hash=32560)
    bot = CleanBot(NavGraph(), grid=grid, mode="quest", vision_first=True)
    bot.turn_rate_dps = 162.4
    bot.quest_spawn_cells[9] = {(35.5, 68.2): 4.0}
    bot.export_learned_state()
    p = tmp_path / "obs.json"
    grid.save(p)

    bot2 = CleanBot(NavGraph(), grid=LocalOccupancyGrid.load(p), mode="quest", vision_first=True)
    assert abs(bot2.turn_rate_dps - 162.4) < 0.05
    assert 9 in bot2.quest_spawn_cells and (35.5, 68.2) in bot2.quest_spawn_cells[9]

    # Unstarved ProgressMonitor: frozen COMBAT for >40s MUST trigger STUCK_IN_STATE even when
    # combat=True AND hub_plan=True!
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    snap_combat = _make_snap(combat=True, hp_pct=80, target_hp_pct=100)
    bot2.last_step_state = "COMBAT"
    bot2.progress_monitor.state_stuck_window_s = 10.0
    bot2.progress_monitor.trigger_cooldown_s = 5.0
    assert bot2._tick_experience_coach(snap_combat, frame, 100.0, 640, 480, hub_plan=True) is None
    rescue = bot2._tick_experience_coach(snap_combat, frame, 112.0, 640, 480, hub_plan=True)
    assert rescue is not None and rescue.state in ("COACH", "COACH_WAIT")
    assert bot2.coach_interventions == 1


def test_failure_memory_heading_aware_and_wall_stuck_hop_credit(tmp_path):
    rec = ExperienceRecipe(
        "r1", 32560, "SMALL_AREA_STUCK", 31.0, 66.0, 24.0,
        "set_objective", {"rel_deg": 45.0, "kind": "road_explore"}, "try right",
    )
    k_north = action_key(rec, heading_deg=0.0)
    k_south = action_key(rec, heading_deg=180.0)
    assert k_north != k_south

    # wall_hop win credit must fire once forward >= 1.8 yd even if w_held was momentarily False
    bot = CleanBot(NavGraph(), mode="grind", vision_first=True)
    bot.experiences = ExperienceMemory(tmp_path / "exp.json")
    bot.w_held = False
    bot.hop_trial = (32560, "blocked/steep=False/push=True", (31.0, 66.0), 90.0, 10.0)
    # Move 3 yards east (~3/45.19 = 0.0664 map units) after 0.8s
    bot._observe_obstacle_trials(_make_snap(x=31.0 + 3.0 / 45.19, y=66.0), 10.8)
    assert bot.hop_trial is None
    assert any(t.family == "wall_hop" and t.success for t in bot.experiences.habits.trials)


def test_experience_memory_pruning_and_distiller_roundtrip(tmp_path):
    exp_path = tmp_path / "experiences.json"
    backlog_path = tmp_path / "backlog.jsonl"
    now_wall = time.time()
    # 5 duplicate 0-win recipes at same site + 1 winner + 1 expired 0-win zombie
    recipes = [
        ExperienceRecipe(f"dup_{i}", 32560, "NO_XP_PROGRESS", 31.0 + i * 0.01, 66.0, 24.0,
                         "clear_and_unstuck", {}, "dup fail", fails=2, last_used_at=now_wall - 60).to_dict()
        for i in range(5)
    ]
    recipes.append(
        ExperienceRecipe("old_zombie", 32560, "NO_XP_PROGRESS", 45.0, 66.0, 24.0,
                         "macro_keys", {"keys": [["E", 200]]}, "stale", fails=1,
                         last_used_at=now_wall - 14 * 86400).to_dict()
    )
    recipes.append(
        ExperienceRecipe("keeper_win", 32560, "SMALL_AREA_STUCK", 35.0, 66.0, 24.0,
                         "detour_xy", {"x": 36.0, "y": 66.0}, "worked", wins=3, fails=0,
                         verified_since_upgrade=True, last_used_at=now_wall - 30).to_dict()
    )
    exp_path.write_text(json.dumps({"version": 4, "recipes": recipes}), encoding="utf-8")
    backlog_path.write_text(
        json.dumps({
            "ts": "2026-12-13 10:00:00",
            "anomaly": "NO_XP_PROGRESS",
            "zone_hash": 32560,
            "pos": [31.0, 66.0],
            "recent_states": ["VISION_DETOUR"],
            "plan_type": "clear_and_unstuck",
            "plan_args": {},
            "verified_success": False,
        }) + "\n",
        encoding="utf-8",
    )

    dry = distill_experience_memory(exp_path, backlog_path=backlog_path, apply=False)
    assert dry["applied"] is False
    assert dry["deduped_same_site_losers"] == 4
    assert dry["pruned_ttl_or_cap"] == 1
    assert dry["after_recipes"] == 2  # 1 representative loser + 1 keeper_win
    assert dry["promoted_from_backlog"] == 1
    # Dry-run must NOT modify file
    assert len(json.loads(exp_path.read_text(encoding="utf-8"))["recipes"]) == 7

    applied = distill_experience_memory(exp_path, backlog_path=backlog_path, apply=True, backup=True)
    assert applied["applied"] is True and applied["backup_path"]
    saved = ExperienceMemory(exp_path)
    assert len(saved.recipes) == 2
    assert any(r.recipe_id == "keeper_win" for r in saved.recipes)
    assert len(saved.policies.trials) == 1

    # Verify session summary writer on synthetic layout
    (tmp_path / "logs").mkdir()
    (tmp_path / "profiles" / "wow-map").mkdir(parents=True)
    (tmp_path / "logs" / "wow-bot.jsonl").write_text(
        json.dumps({"event": "step", "state": "SLOPE_CLIMB", "kills": 3, "deaths": 1,
                    "snap": {"lvl": 5, "zone": 32560, "x": 31.2, "y": 66.1}}) + "\n",
        encoding="utf-8",
    )
    out_md = tmp_path / "logs" / "summary.md"
    rep, md = generate_session_summary(tmp_path, out_path=out_md)
    assert out_md.is_file() and "Lv.5" in md
    assert rep["logs"]["max_level"] == 5 and rep["logs"]["max_kills"] == 3


def test_visual_learner_train_validate_save_load_and_bounded_blend(tmp_path):
    rng = np.random.default_rng(42)
    samples: list[LabeledSectorSample] = []
    for i in range(30):
        # Clear samples: low base risk, high sky, low vertical edge ratio
        f_clear = np.clip(rng.normal(loc=0.15, scale=0.05, size=FEATURE_DIM), 0.0, 1.0)
        f_clear[2] = 0.7  # sky
        samples.append(LabeledSectorSample(tuple(float(v) for v in f_clear), 0.0, "physical_gps"))
        # Blocked samples: high base risk, zero sky, strong vertical edge ratio
        f_blk = np.clip(rng.normal(loc=0.82, scale=0.05, size=FEATURE_DIM), 0.0, 1.0)
        f_blk[2] = 0.0  # no sky
        samples.append(LabeledSectorSample(tuple(float(v) for v in f_blk), 1.0, "review_tag"))

    res = train_and_validate(samples, folds=5, min_cv_accuracy=0.85)
    assert res["accepted"] is True and res["cv_accuracy"] >= 0.95
    model: SectorTraversabilityModel = res["model"]
    assert model is not None

    mp = tmp_path / "sector_model.npz"
    model.save(mp)
    loaded = SectorTraversabilityModel.load(mp)
    probs = loaded.predict_proba(np.asarray([samples[0].features, samples[1].features], dtype=np.float32))
    assert probs[0] < 0.2 and probs[1] > 0.8

    # Synthetic textured frame verifies feature extraction + bounded residual blend + zero-diff default
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:480, 0:640]
    frame[:, :, 0] = ((xx * 3 + yy * 2) % 90 + 40).astype(np.uint8)
    frame[:, :, 1] = ((xx * 5 + yy) % 80 + 50).astype(np.uint8)
    frame[:, :, 2] = ((xx + yy * 4) % 70 + 35).astype(np.uint8)
    feats = extract_sector_features(frame)
    assert feats is not None and feats.shape == (9, FEATURE_DIM)
    base_scan = scan_forward_corridor(frame)
    blend_scan = scan_forward_corridor(frame, learned_model=loaded)
    assert base_scan.valid and blend_scan.valid
    # Residual adjustment is strictly bounded by +-max_residual
    for a, b in zip(base_scan.sector_risks, blend_scan.sector_risks):
        assert abs(a - b) <= loaded.max_residual + 0.005
