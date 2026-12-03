from pathlib import Path

import cv2
import numpy as np

from visor.games.artifacts import GameArtifacts
from visor.games.control import (
    ActionOutcomeTracker,
    ExcursionMonitor,
    StableSignal,
    build_transfer_scoreboard,
    clamp_params,
)
from visor.games.dynamics import ActuatorDynamicsModel
from visor.games.effects import MatchedOutcomeBaseline, ObjectEffectLearner, visual_signature
from visor.games.navigation import fit_projected_loop, inner_passage, plateau_weight


def test_matched_controls_separate_normal_acceleration_from_pickup_and_transfer(tmp_path):
    baseline = MatchedOutcomeBaseline(("speed",), 0.5)
    for t in range(4):
        baseline.observe(t, {"speed": 4}, "drive", clear=True, stratum=2)
        baseline.observe(t + 0.5, {"speed": 6}, "drive", clear=True, stratum=2)
        baseline.observe(t + 0.6, {}, "drive", clear=False)
    assert baseline.expected("drive", 2) == {"speed": 2}
    assert not baseline.expected("brake", 2)
    assert baseline.variation("drive", 2) == {"speed": 0}
    model = ObjectEffectLearner(tmp_path / "effects.json")
    meta = dict(action_context="drive", comparison_fields=baseline.fields,
                expected_delta=baseline.expected("drive", 2))
    for key, gain in (("decal", 0), ("orb", 0.22)):
        for start in (10, 12):
            model.observe_contact(now=start, key=key, state_before={"speed": 4, "resource": 0.4},
                                  wait_s=0.5, context="scene-a", meta=meta)
            model.update(start + 0.5, {"speed": 6, "resource": 0.4 + gain}, action_context="drive")
    model.save_verified()
    fresh = ObjectEffectLearner(model.path)
    assert fresh.classify("decal", context="scene-b") == "neutral"
    assert fresh.should_seek("orb", context="scene-b")
    model.observe_contact(now=20, key="interrupted", state_before={"speed": 6}, wait_s=0.5, meta=meta)
    model.update(20.2, {"speed": 5}, action_context="brake")
    assert not model.update(20.5, {"speed": 3}, action_context="drive")
    assert model.classify("interrupted") == "unknown"
    for key, start in (("first", 30.0), ("second", 30.1)):
        model.observe_contact(now=start, key=key, state_before={"speed": 4, "resource": 0.4},
                              wait_s=0.5, meta=meta)
    assert not model.update(30.6, {"speed": 6, "resource": 0.7}, action_context="drive")
    model.observe_contact(now=40, key="variable", state_before={"speed": 4}, wait_s=0.5,
                          meta={**meta, "variation": {"speed": 0.8}})
    event, = model.update(40.5, {"speed": 7.6}, action_context="drive")
    assert abs(event["deltas"]["d_speed"] - 0.8) < 0.001
    assert event["reward"] == 0


def test_broad_ribbon_alignment_uses_outline_when_the_center_has_no_edge():
    points = np.array([(0, 0), (36, -3), (63, -22), (81, -12), (109, 8), (116, 45),
                       (79, 71), (41, 64), (15, 77), (-8, 52), (-18, 31)], dtype=np.float32)
    halfwidths = np.full(len(points), 6.5, dtype=np.float32)
    heights = np.zeros_like(halfwidths)
    projected = (points - points.min(axis=0)) * 0.83 + (13, 42)
    tone = np.full((179, 140), 0.48, dtype=np.float32)
    cv2.polylines(tone, [np.rint(projected).astype(np.int32)], True, 0.72, 9)
    center_support = np.zeros_like(tone)
    matched = fit_projected_loop(points, halfwidths, heights, center_support=center_support, tone=tone)
    assert matched is not None
    assert np.max(np.abs(matched.points - projected)) < 4.0
    assert fit_projected_loop(points, halfwidths, heights, center_support=center_support, tone=np.full_like(tone, 0.78)) is None


def test_game_scene_import_keeps_existing_files_and_other_scopes_separate(tmp_path: Path):
    legacy = tmp_path / "strategy_evolution" / "old"
    legacy.mkdir(parents=True)
    legacy_file = legacy / "champion.json"
    legacy_file.write_text("old", encoding="utf-8")
    racing = GameArtifacts(tmp_path, "racing")
    track = racing.scene("tracks", "coast")
    combat = GameArtifacts(tmp_path, "combat")
    room = combat.scene("maps", "coast")

    GameArtifacts.import_legacy(track, legacy, ("champion.json",))
    assert (track / "champion.json").read_text(encoding="utf-8") == "old"
    (track / "champion.json").write_text("new", encoding="utf-8")
    GameArtifacts.import_legacy(track, legacy, ("champion.json",))
    assert (track / "champion.json").read_text(encoding="utf-8") == "new"
    assert legacy_file.read_text(encoding="utf-8") == "old"
    assert not room.exists()


def test_stability_distinguishes_waiting_from_a_new_game_state():
    signal = StableSignal()
    assert signal.observe(("room-1", 4), now=1.0) == 0.0
    assert signal.observe(("room-1", 4), now=2.5) == 1.5
    assert signal.observe(("room-1", 3), now=3.0) == 0.0
    assert signal.observe(("room-2", 3), now=3.75) == 0.0


def test_shared_excursion_monitor_hysteresis_and_immediate_triggers():
    mon = ExcursionMonitor(enter_threshold=1.0, exit_threshold=0.2, enter_s=0.25, exit_s=0.20)
    # Brief spike < 0.25s does not count
    assert mon.observe(1.5, now=1.00) is False
    assert mon.observe(1.5, now=1.15) is False
    assert mon.observe(0.0, now=1.20) is False
    assert mon.events == 0

    # Sustained excursion counts once until cleared for >= 0.20s
    assert mon.observe(1.5, now=2.00) is False
    assert mon.observe(1.5, now=2.30) is True
    assert mon.observe(1.5, now=2.60) is False
    assert mon.events == 1
    assert mon.observe(0.1, now=3.00) is False
    assert mon.observe(0.1, now=3.25) is False
    assert mon.active is False

    # Immediate trigger (e.g. teleport / knockback) fires once on rising edge
    assert mon.observe(None, now=4.00, immediate=True) is True
    assert mon.observe(None, now=4.05, immediate=True) is False
    assert mon.events == 2 and mon.immediate_events == 1


def test_shared_clamp_params_scene_json_and_navigation_helpers(tmp_path: Path):
    bounds = {"gain": (0.5, 1.2), "deadzone": (0.05, 0.10)}
    defaults = {"gain": 0.8, "deadzone": 0.07}
    clamped = clamp_params({"gain": 2.5, "deadzone": 0.01, "ignored": 99}, bounds, defaults)
    assert clamped == {"gain": 1.2, "deadzone": 0.05}

    assert GameArtifacts.load_scene_json(tmp_path, "profile.json") is None
    (tmp_path / "profile.json").write_text('{"cruise": 8.5}', encoding="utf-8")
    assert GameArtifacts.load_scene_json(tmp_path, "profile.json") == {"cruise": 8.5}

    # Corridor gap finder prefers the interior gap closest to center (-0.35 vs +0.40)
    assert inner_passage([(-0.9, -0.5), (-0.2, 0.2), (0.6, 1.0)], limit=0.7) == -0.35
    assert plateau_weight(0.0, lead_in=10.0, hold_back=4.0, hold_fwd=20.0, lead_out=10.0) == 1.0
    assert plateau_weight(18.0, lead_in=10.0, hold_back=4.0, hold_fwd=20.0, lead_out=10.0) == 1.0
    assert plateau_weight(31.0, lead_in=10.0, hold_back=4.0, hold_fwd=20.0, lead_out=10.0) == 0.0


def test_projected_loop_locate_slides_across_sparse_long_segments_and_escapes_teleport():
    from visor.games.navigation import ProjectedLoop

    # Sparse square loop with 20px edges (much longer than window=2.2px)
    pts = np.array([(20.0, 20.0), (40.0, 20.0), (40.0, 40.0), (20.0, 40.0)], dtype=np.float32)
    loop = ProjectedLoop(pts, np.full(4, 3.0, np.float32), np.zeros(4, np.float32), (80, 80), 1.0)
    prev = 0.0
    # Agent moves 4px ahead along a 20px segment: locate() must advance smoothly by +2.2px (not freeze at 0!)
    s1, off1, _ = loop.locate((24.0, 20.0), prev, window=2.2, back=0.8)
    assert abs(s1 - 2.2) < 1e-4 and abs(off1) < 1e-4 and loop.last_gated is False
    s2, _, _ = loop.locate((28.0, 20.0), s1, window=2.2, back=0.8)
    assert abs(s2 - 4.4) < 1e-4 and loop.last_gated is False

    # True teleport across the loop (to opposite edge y=40): gate must release and report last_gated=True
    s_jump, off_jump, _ = loop.locate((30.0, 40.0), s2, window=2.2, back=0.8)
    assert loop.last_gated is True and abs(off_jump) < 1e-3 and 45.0 <= s_jump <= 55.0


def test_turn_model_requires_consistent_samples_near_current_speed():
    model = ActuatorDynamicsModel()
    for rate in [60, 80, 110, 145, 165]:
        model.observe_turn_sample(4.0, rate, 0.04)
    assert not model.ready_turn(4.0)
    assert model.pulse_for_angle(4.0, 20.0, max_hold_s=0.10) is None
    for _ in range(8):
        model.observe_turn_sample(4.0, 80.0, 0.04)
    assert model.ready_turn(4.0)
    assert model.turn_rate_dps(12.0) == 56.0
    assert not model.ready_turn(12.0)


def test_actuator_dynamics_learns_turn_rate_release_lag_decel_and_persists(tmp_path: Path):
    store = tmp_path / "actuator_dynamics.json"
    dyn = ActuatorDynamicsModel(store, min_turn_samples=4, min_decel_samples=3)
    assert dyn.ready_turn(6.0) is False
    assert dyn.pulse_for_angle(6.0, 18.0, max_hold_s=0.10) is None

    # Simulate 6 clean steering taps with true turn rate = 90 deg/s and post-release overshoot = 3.6 deg (~0.04s lag)
    t = 0.0
    hdg = 10.0
    for idx in range(6):
        direction = 1 if idx % 2 == 0 else -1
        # Baseline tick before tap
        dyn.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False, steer_held_s=0.0)
        t += 0.04
        # Sub-tick 32ms tap -> rotates 2.88 deg during hold, then 3.6 deg overshoot while settling
        hdg += direction * (90.0 * 0.032)
        dyn.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=direction, throttle_on=True, brake_on=False, steer_held_s=0.032)
        # Settle over 0.24s with overshoot arriving in first 0.08s
        for step in range(6):
            t += 0.04
            if step < 2:
                hdg += direction * 1.8
            dyn.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False, steer_held_s=0.0)
        t += 0.04

    assert dyn.ready_turn(6.0) is True
    # Total turn per 0.032s pulse = 2.88 + 3.6 = 6.48 deg -> effective rate ~202.5 clipped to 140, or let's check bounds:
    # Wait: let's also test ZOH mode with a realistic 80 deg/s + 0.05s lag pulse!
    dyn_zoh = ActuatorDynamicsModel(store, min_turn_samples=4, min_decel_samples=3)
    t = 0.0
    hdg = 0.0
    for idx in range(6):
        d = 1 if idx % 2 == 0 else -1
        dyn_zoh.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=d, throttle_on=True, brake_on=False)
        t += 0.04
        hdg += d * (80.0 * 0.04)
        dyn_zoh.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=d, throttle_on=True, brake_on=False)
        t += 0.04
        hdg += d * (80.0 * 0.04)
        # Release at t=0.08 (held 0.08s -> 6.4 deg); overshoot 2.4 deg over next 0.08s
        dyn_zoh.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False)
        for step in range(6):
            t += 0.04
            if step < 2:
                hdg += d * 1.2
            dyn_zoh.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False)
        t += 0.04

    assert dyn_zoh.ready_turn(6.0) is True
    est_rate = dyn_zoh.turn_rate_dps(6.0)
    assert 95.0 <= est_rate <= 125.0  # (6.4 + 2.4) / 0.08 = 110 deg/s effective settled rate
    assert 0.015 <= dyn_zoh.release_lag_s() <= 0.04

    # Simulate coasting (2.4 px/s^2) and braking (4.5 px/s^2)
    for _ in range(4):
        v = 8.0
        for _ in range(7):
            dyn_zoh.observe_step(now=t, speed=v, heading_deg=hdg, steer_dir=0, throttle_on=False, brake_on=False)
            t += 0.04
            v -= 2.4 * 0.04
        dyn_zoh.observe_step(now=t, speed=v, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False)
        t += 0.04
    for _ in range(4):
        v = 8.0
        for _ in range(6):
            dyn_zoh.observe_step(now=t, speed=v, heading_deg=hdg, steer_dir=0, throttle_on=False, brake_on=True)
            t += 0.04
            v -= 4.5 * 0.04
        dyn_zoh.observe_step(now=t, speed=v, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False)
        t += 0.04

    assert abs(dyn_zoh.coast_decel() - 2.4) < 0.25
    assert abs(dyn_zoh.brake_decel() - 4.5) < 0.35

    # Interrupt mid-pulse must discard partial measurement
    n_before = sum(len(v) for v in dyn_zoh.turn_bins.values())
    dyn_zoh.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=1, throttle_on=True, brake_on=False)
    dyn_zoh.interrupt()
    for _ in range(6):
        t += 0.04
        dyn_zoh.observe_step(now=t, speed=6.0, heading_deg=hdg + 20.0, steer_dir=0, throttle_on=True, brake_on=False)
    assert sum(len(v) for v in dyn_zoh.turn_bins.values()) == n_before

    # Persistence across tracks/sessions
    assert not store.exists()
    dyn_zoh.save_verified()
    assert store.exists()
    reloaded = ActuatorDynamicsModel(store, min_turn_samples=4, min_decel_samples=3)
    assert abs(reloaded.turn_rate_dps(6.0) - est_rate) < 0.5
    assert abs(reloaded.coast_decel() - dyn_zoh.coast_decel()) < 0.05
    assert reloaded.pulse_for_angle(6.0, 20.0, max_hold_s=0.10) is not None


def test_shared_transfer_scoreboard_aggregates_core_autonomy_kpis():
    board = build_transfer_scoreboard({
        "map_a": [
            {"verified": True, "seconds": 70.0, "focus_pauses": 0, "repeat_error_rate": 0.0,
             "counter_steers": 8, "heading_rms_deg": 12.5, "outside_route_pct": 1.2, "dynamics_ticks": 120},
        ],
        "map_b": [
            {"verified": False, "seconds": 150.0, "focus_pauses": 1, "repeat_error_rate": 0.5,
             "counter_steers": 18, "heading_rms_deg": 18.0, "outside_route_pct": 6.4, "dynamics_ticks": 80},
            {"verified": True, "seconds": 82.0, "focus_pauses": 0, "repeat_error_rate": 0.0,
             "counter_steers": 10, "heading_rms_deg": 14.0, "outside_route_pct": 2.0, "dynamics_ticks": 150},
        ],
        "map_c": [
            {"verified": True, "seconds": 88.0, "focus_pauses": 0, "repeat_error_rate": 0.25,
             "counter_steers": 12, "heading_rms_deg": 15.5, "outside_route_pct": 2.4, "dynamics_ticks": 140},
        ],
    })
    assert board["target_count"] == 3
    assert board["first_pass_rate"] == round(2 / 3, 3)
    assert board["unattended_pass_rate"] == 1.0
    assert board["mean_clean_finish_s"] == 80.0
    assert board["interventions_per_hour"] > 0.0
    assert board["repeat_error_rate"] == round(0.75 / 4, 3)
    assert board["dynamics_active_ticks"] == 490
    assert board["mean_counter_steers"] == 12.0


def test_action_outcome_tracker_verifies_expected_changes_across_domains():
    tracker = ActionOutcomeTracker()
    # 1. Racing wrapped heading expectation (+10 deg across +175 -> -175 wrap)
    tracker.expect(now=1.0, kind="steer_heading", start_value=175.0, expected_delta=10.0, wait_s=0.20, tolerance=3.5, wrap_deg=True)
    assert tracker.observe(1.10, {"steer_heading": 179.0}) == []
    settled = tracker.observe(1.22, {"steer_heading": -176.0})  # actual delta = +9.0 deg
    assert len(settled) == 1 and settled[0]["matched"] is True
    assert tracker.mismatch_streak == 0

    # 2. ARPG/MMO movement expectation that fails twice in a row (blocked by obstacle/snare)
    tracker.expect(now=2.0, kind="target_dist", start_value=20.0, expected_delta=-4.0, wait_s=0.30, tolerance=1.2)
    s1 = tracker.observe(2.35, {"target_dist": 19.8})
    assert s1[0]["matched"] is False and tracker.mismatch_streak == 1

    tracker.expect(now=3.0, kind="target_dist", start_value=19.8, expected_delta=-4.0, wait_s=0.30, tolerance=1.2)
    s2 = tracker.observe(3.35, {"target_dist": 19.7})
    assert s2[0]["matched"] is False and tracker.mismatch_streak == 2
    assert len(tracker.recent_mismatches) == 2

    # 3. Interrupt discards pending expectation cleanly
    tracker.expect(now=4.0, kind="skill_cd", start_value=0.0, expected_delta=5.0, wait_s=0.25, tolerance=1.0)
    tracker.interrupt()
    assert tracker.observe(4.5, {"skill_cd": 0.0}) == []

    summary = tracker.summary()
    assert summary["checked"] == 3 and summary["matched"] == 1 and summary["max_mismatch_streak"] == 2
    assert "steer_heading" in summary["by_kind"] and "target_dist" in summary["by_kind"]


def test_dynamics_calibration_compares_same_window_predicted_vs_actual_turn():
    dyn = ActuatorDynamicsModel(min_turn_samples=4, min_decel_samples=3)
    t = 0.0
    hdg = 0.0
    # Feed 10 consistent 60 deg/s pulses (first 4 warm up the model, next 6 populate calibration_summary)
    for idx in range(10):
        d = 1 if idx % 2 == 0 else -1
        hold = 0.04 if idx % 2 == 0 else 0.08
        dyn.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=d, throttle_on=True, brake_on=False)
        steps = int(round(hold / 0.04))
        for _ in range(steps):
            t += 0.04
            hdg += d * (60.0 * 0.04)
            dyn.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=d if _ < steps - 1 else 0, throttle_on=True, brake_on=False)
        for _ in range(5):
            t += 0.04
            dyn.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False)
        t += 0.04

    cal = dyn.calibration_summary()
    assert cal["eval_samples"] >= 5
    assert cal["mae_deg"] is not None and cal["mae_deg"] < 1.5
    assert "short(<45ms)" in cal["by_hold_bucket"] and "med(45-90ms)" in cal["by_hold_bucket"]


def test_object_effect_learner_discovers_positive_negative_neutral_and_retracts_counterexamples(tmp_path: Path):
    store = tmp_path / "object_effects.json"
    learner = ObjectEffectLearner(store)

    # Pure pixel visual signatures for an ARPG-like scene (no hardcoded entity names!)
    red_fire = np.full((24, 24, 3), (30, 30, 220), dtype=np.uint8)
    green_orb = np.full((24, 24, 3), (40, 210, 40), dtype=np.uint8)
    gray_decal = np.full((24, 24, 3), (125, 125, 125), dtype=np.uint8)
    blue_patch = np.full((24, 24, 3), (220, 120, 40), dtype=np.uint8)

    sig_fire = visual_signature(red_fire)
    sig_orb = visual_signature(green_orb)
    sig_decal = visual_signature(gray_decal)
    sig_blue = visual_signature(blue_patch)
    assert len({sig_fire, sig_orb, sig_decal, sig_blue}) == 4

    t = 1.0
    for _ in range(2):
        # Touch red fire -> HP drops (-0.25)
        learner.observe_contact(now=t, key=sig_fire, state_before={"hp": 0.90, "speed": 5.0}, wait_s=0.30, cooldown_s=0.1)
        learner.update(t + 0.35, {"hp": 0.65, "speed": 5.0})
        t += 1.0
        # Touch green orb -> HP increases (+0.22)
        learner.observe_contact(now=t, key=sig_orb, state_before={"hp": 0.65, "speed": 5.0}, wait_s=0.30, cooldown_s=0.1)
        learner.update(t + 0.35, {"hp": 0.87, "speed": 5.0})
        t += 1.0
        # Walk over gray floor decal -> zero state change
        learner.observe_contact(now=t, key=sig_decal, state_before={"hp": 0.87, "speed": 5.0}, wait_s=0.30, cooldown_s=0.1)
        learner.update(t + 0.35, {"hp": 0.87, "speed": 5.0})
        t += 1.0

    assert learner.should_avoid(sig_fire) is True
    assert learner.should_seek(sig_orb) is True
    assert learner.classify(sig_decal) == "neutral"

    # Context-scoped & counter-example retraction: blue patch hurts in river_zone, harmless in snow_zone
    for _ in range(2):
        learner.observe_contact(now=t, key=sig_blue, state_before={"hp": 0.90}, wait_s=0.30, context="zone:river", cooldown_s=0.1)
        learner.update(t + 0.35, {"hp": 0.60})
        t += 1.0
    assert learner.should_avoid(sig_blue, context="zone:river") is True

    for _ in range(2):
        learner.observe_contact(now=t, key=sig_blue, state_before={"hp": 0.90}, wait_s=0.30, context="zone:snow", cooldown_s=0.1)
        learner.update(t + 0.35, {"hp": 0.90})
        t += 1.0
    assert learner.classify(sig_blue, context="zone:snow") == "neutral"
    assert learner.should_avoid(sig_blue, context="zone:river") is True

    # Persist and reload cleanly across sessions/maps
    learner.save_verified()
    reloaded = ObjectEffectLearner(store)
    assert reloaded.should_avoid(sig_fire) is True
    assert reloaded.should_seek(sig_orb) is True
    assert reloaded.classify(sig_decal) == "neutral"


def test_dynamics_subtick_release_and_sustained_corner_capture():
    dyn = ActuatorDynamicsModel(settle_s=0.095, min_pulse_hold_s=0.024, min_turn_samples=4)
    t = 0.0
    hdg = 0.0
    # 1. Realistic 26Hz loop (dt=38ms) with 28ms sub-tick cruise taps at speed=8.0
    for idx in range(9):
        d = 1 if idx % 2 == 0 else -1
        dyn.observe_step(now=t, speed=8.0, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False, steer_held_s=0.0)
        t += 0.038
        rel_at = (t - 0.038) + 0.028
        hdg += d * (90.0 * 0.028)
        dyn.observe_step(
            now=t, speed=8.0, heading_deg=hdg, steer_dir=d, throttle_on=True, brake_on=False,
            steer_held_s=0.028, steer_released_at=rel_at,
        )
        # Only 3 idle ticks (114ms total after release) before the next tap arrives
        for _ in range(3):
            t += 0.038
            dyn.observe_step(now=t, speed=8.0, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False, steer_held_s=0.0)
    assert dyn.ready_turn(8.0) is True
    assert 80.0 <= dyn.turn_rate_dps(8.0) <= 100.0
    cal = dyn.calibration_summary()
    assert cal["eval_samples"] >= 4
    assert cal["mae_deg"] is not None and cal["mae_deg"] < 2.0

    # 2. Sustained 152ms corner hold interrupted 50ms after release still records turn rate without dropping
    n_before = sum(len(v) for v in dyn.turn_bins.values())
    dyn.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False, steer_held_s=0.0)
    for _ in range(4):
        t += 0.038
        hdg += 85.0 * 0.038
        dyn.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=1, throttle_on=True, brake_on=False, steer_held_s=0.038)
    t += 0.050
    dyn.observe_step(now=t, speed=6.0, heading_deg=hdg, steer_dir=0, throttle_on=True, brake_on=False, steer_held_s=0.0)
    t += 0.038
    hdg -= 85.0 * 0.030
    dyn.observe_step(
        now=t, speed=6.0, heading_deg=hdg, steer_dir=-1, throttle_on=True, brake_on=False,
        steer_held_s=0.030, steer_released_at=t - 0.008,
    )
    assert sum(len(v) for v in dyn.turn_bins.values()) == n_before + 1


def test_evidence_conflict_monitor_hysteresis_caution_and_recovery():
    from visor.games.control import EvidenceConflict, EvidenceConflictMonitor

    mon = EvidenceConflictMonitor(enter_s=0.20, recover_s=0.35, caution_speed_scale=0.82, severe_speed_scale=0.72)
    conflict = [EvidenceConflict(("position", "passability"), "position_vs_passability", 0.82, "map_centered vs wall")]

    # Single-frame spike must NOT trigger cautious mode
    h0 = mon.observe(now=1.00, channels_ok={"position": True, "passability": False}, conflicts=conflict)
    assert h0.cautious is False and h0.caution_scale == 1.0
    h1 = mon.observe(now=1.08, channels_ok={"position": True, "passability": True}, conflicts=())
    assert h1.cautious is False and mon.summary()["total_episodes"] == 0

    # Sustained conflict (>= 0.20s) enters cautious mode & trims speed + suppresses boost
    mon.observe(now=2.00, channels_ok={"position": True, "passability": False}, conflicts=conflict)
    h_in = mon.observe(now=2.24, channels_ok={"position": True, "passability": False}, conflicts=conflict)
    assert h_in.cautious is True and h_in.caution_scale == 0.72 and h_in.suppress_boost is True
    assert "position_vs_passability" in h_in.primary_conflict

    # Clearing for >= recover_s restores full speed automatically
    mon.observe(now=2.40, channels_ok={"position": True, "passability": True}, conflicts=())
    h_rec = mon.observe(now=2.80, channels_ok={"position": True, "passability": True}, conflicts=())
    assert h_rec.cautious is False and h_rec.caution_scale == 1.0 and h_rec.suppress_boost is False
    summ = mon.summary()
    assert summ["total_episodes"] == 1 and summ["recoveries"] == 1
    assert mon.first_conflict_in_window(1.5, 3.0)["code"] == "position_vs_passability"


def test_projected_loop_project_near_is_exact_and_side_effect_free():
    from visor.games.navigation import ProjectedLoop

    angles = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    r = 40.0
    pts = np.column_stack((60.0 + r * np.cos(angles), 60.0 + r * np.sin(angles))).astype(np.float32)
    loop = ProjectedLoop(pts, np.full(len(pts), 4.0, np.float32), np.zeros(len(pts), np.float32), (120, 120), 1.0)
    loop.last_gated = False
    loop.last_jump_px = 0.0
    # Point 2.0 px outside the circle at angle = pi/2 -> exact lateral distance should be ~2.0 px
    s_ref = loop.length * 0.25
    s_out, signed_px, hw = loop.project_near((60.0, 60.0 + r + 2.0), s_ref - 3.0, window=10.0)
    assert abs(abs(signed_px) - 2.0) < 0.15
    assert hw == 4.0
    assert loop.last_gated is False and loop.last_jump_px == 0.0
