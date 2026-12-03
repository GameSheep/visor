from dataclasses import replace

import cv2
import numpy as np

from visor.games.control import ActionOutcomeTracker
from visor.games.dynamics import ActuatorDynamicsModel
from visor.games.effects import ObjectEffectLearner
from visor.games.navigation import ProjectedLoop
from visor.games.supertuxkart.corners import CornerSpeeds
from visor.games.supertuxkart.driver import (
    STKCerebellumController,
    STKMinimapNavigator,
    STKPerception,
    _solo_result_visible,
)
from visor.games.supertuxkart.feasibility import (
    CornerFeasibilityShadow,
    CornerWarningAuditor,
    DepartureTimelineRecorder,
    EarlyCoastGate,
    FeasibilitySnapshot,
)


def test_verified_corner_speed_transfers_across_scale_and_direction(tmp_path):
    p = STKPerception(map_valid=True, map_route_valid=True, map_route_halfwidth_px=2,
                      map_scale_ratio=1, map_bend_now=2, map_bend_ahead=2, map_bend_hot=True,
                      map_step_progress=1, map_speed_px=4.8, map_corner_px=0, map_yaw_err_deg=5)
    path = tmp_path / "corners.json"
    learn = CornerSpeeds(path)
    for i in range(12):
        learn.observe(p, i * .25)
    learn.observe(p, 3, incident=True)
    assert all(t < 1.8 for t, _, _ in learn.samples)
    assert not path.exists()
    learn.save_verified()
    ctrl = STKCerebellumController()
    ctrl.corner_speeds = CornerSpeeds(path)
    q = replace(p, map_scale_ratio=2, map_route_halfwidth_px=4, map_bend_ahead=1, map_corner_deg=-30)
    assert ctrl._preview_plan(q, 10)[2] < ctrl.track_profile.cruise_speed * ctrl.track_profile.corner_speed_fraction
    assert ctrl.corner_speeds.matches == 1
    assert ctrl.corner_speeds.limit(replace(q, map_bend_ahead=12), 6.5) == 6.5
    assert ctrl.corner_speeds.limit(replace(q, map_route_halfwidth_px=12), 6.5) == 6.5


def test_result_recognition_requires_both_controls(tmp_path):
    rng = np.random.default_rng(7)
    frame = np.zeros((360, 480, 3), np.uint8)
    for name, x in [('back', 125), ('restart', 340)]:
        icon = rng.integers(35, 255, (36, 36, 4), np.uint8)
        icon[:, :, 3] = 255
        cv2.imwrite(str(tmp_path / (name+'.png')), icon)
        if name == 'restart':
            assert _solo_result_visible(frame, tmp_path) is False
        frame[284:320, x:x+36] = icon[:, :, :3]
    assert _solo_result_visible(frame, tmp_path) is True


def test_actuator_dynamics_adapts_stk_steering_pulse_and_braking_envelope():
    fast_dyn = ActuatorDynamicsModel(min_turn_samples=4, min_decel_samples=3)
    slow_dyn = ActuatorDynamicsModel(min_turn_samples=4, min_decel_samples=3)
    for _ in range(8):
        fast_dyn.observe_turn_sample(6.5, 110.0, 0.06)
        fast_dyn.observe_decel_sample(2.1, braking=False)
        slow_dyn.observe_turn_sample(6.5, 38.0, 0.01)
        slow_dyn.observe_decel_sample(0.95, braking=False)

    fast_ctrl = STKCerebellumController()
    fast_ctrl.dynamics = fast_dyn
    slow_ctrl = STKCerebellumController()
    slow_ctrl.dynamics = slow_dyn

    perc = STKPerception(
        map_valid=True,
        map_route_valid=True,
        map_route_halfwidth_px=2.2,
        map_scale_ratio=1.0,
        map_speed_px=6.5,
        map_steer_deg=18.0,
        map_bend_deg=18.0,
        map_bend_hot=True,
        map_corner_px=12.0,
        map_corner_deg=35.0,
        road_conf=0.5,
    )
    # 1. Faster-turning kart must command a shorter steering pulse than a sluggish kart for the same 18 deg bend
    fast_keys = fast_ctrl.decide_keys(perc, tick_idx=1, now_mono=10.0)
    slow_keys = slow_ctrl.decide_keys(perc, tick_idx=1, now_mono=10.0)
    assert "RIGHT" in fast_keys and "RIGHT" in slow_keys
    fast_hold = fast_ctrl.key_deadlines["RIGHT"] - 10.0
    slow_hold = slow_ctrl.key_deadlines["RIGHT"] - 10.0
    assert fast_hold < slow_hold
    assert fast_dyn.applied_ticks >= 1 and slow_dyn.applied_ticks >= 1

    # 2. Stronger coasting deceleration allows a higher safe entry speed envelope at equal corner distance
    assert fast_ctrl._preview_plan(perc, 10.0)[2] > slow_ctrl._preview_plan(perc, 10.0)[2]

    # 3. STKMinimapNavigator.predict_yaw uses learned omega_deg_s and exposes heading_deg()
    nav = STKMinimapNavigator()
    nav._heading = (1.0, 0.0)
    assert abs((nav.heading_deg() or 0.0) - 0.0) < 1e-3
    nav.predict_yaw(1, 0.10, omega_deg_s=100.0)
    assert abs((nav.heading_deg() or 0.0) - 10.0) < 1e-2


def test_shadow_feasibility_warns_heavy_kart_before_hairpin_and_diagnoses_departure(tmp_path):
    # Construct a crisp 90-degree bend loop: straight East (0..40), then sharp turn South (40..80), closing back
    pts = []
    for x in range(10, 52, 2):
        pts.append((float(x), 20.0))
    for y in range(22, 62, 2):
        pts.append((50.0, float(y)))
    for x in range(48, 8, -2):
        pts.append((float(x), 60.0))
    for y in range(58, 20, -2):
        pts.append((10.0, float(y)))
    arr = np.asarray(pts, dtype=np.float32)
    loop = ProjectedLoop(arr, np.full(len(arr), 2.4, np.float32), np.zeros(len(arr), np.float32), (90, 90), 1.0, scale=1.0)

    heavy_dyn = ActuatorDynamicsModel(min_turn_samples=4, min_decel_samples=3)
    for _ in range(6):
        heavy_dyn.observe_turn_sample(7.5, 36.0, 0.03)
        heavy_dyn.observe_decel_sample(1.4, braking=False)
        heavy_dyn.observe_decel_sample(3.6, braking=True)

    shadow = CornerFeasibilityShadow(horizon_s=1.6, cruise_speed=8.4)
    # Kart approaching the 90-deg corner at high speed (7.8 px/s), 10px before apex
    snap = shadow.evaluate(
        loop=loop,
        pos_xy=(40.0, 20.0),
        heading_xy=(1.0, 0.0),
        progress=30.0,
        speed_norm=7.8,
        scale_ratio=1.0,
        dynamics=heavy_dyn,
        corner_px=10.0,
        has_nitro=True,
        road_view_invalid=False,
    )
    assert snap is not None
    assert snap.recommended_action in ("coast_early", "brake_entry")
    assert snap.keep_max_edge > 1.0
    assert snap.brake_max_edge < snap.keep_max_edge
    assert snap.first_exceed_s is not None

    # Departure timeline recorder pinpoints earliest shadow divergence when controller kept UP
    rec = DepartureTimelineRecorder()
    for step in range(15):
        t_rel = 10.0 + step * 0.10
        rec.observe(
            t_rel=t_rel,
            lap_pct=25.0 + step * 0.4,
            speed=7.8,
            off_px=0.0 if step < 12 else 1.8,
            edge_ratio=0.3 + step * 0.07,
            road_conf=0.6,
            road_view_invalid=False,
            road_state="on-road",
            map_steer_deg=28.0,
            map_bend_deg=45.0,
            planned_keys=["UP", "RIGHT"],
            actual_keys=["UP", "RIGHT"],
            pred_hdg_deg=5.0,
            obs_hdg_deg=4.5,
            mismatch_streak=0,
            shadow=snap if step >= 4 else None,
        )
    dep = rec.record_departure(t_rel=11.4, kind="off_track", reason="exited outer shoulder")
    assert dep["shadow_lead_s"] >= 0.8
    assert dep["root_cause"] in ("late_decel_feasible", "entry_speed_exceeds_turn_authority")
    assert "shadow recommended" in dep["earliest_better_decision"]

    out_json = tmp_path / "departures_r1.json"
    rec.save(out_json)
    assert out_json.exists()


def test_corner_warning_auditor_classifies_tp_fp_unverifiable_fn_and_reports_outcomes(tmp_path):
    outcomes = ActionOutcomeTracker()
    aud = CornerWarningAuditor(outcome_tracker=outcomes)
    warn = FeasibilitySnapshot(
        recommended_action="coast_early",
        keep_max_edge=1.35,
        coast_max_edge=0.82,
        brake_max_edge=0.75,
        first_exceed_s=0.60,
        margin_gain_coast=0.53,
    )
    safe = FeasibilitySnapshot(recommended_action="keep_speed", keep_max_edge=0.65, coast_max_edge=0.55, brake_max_edge=0.50)

    # 1. True Positive: warning at t=1.0 (pred exceed 1.6), UP kept, edge exceeds 1.0w at t=1.55
    for i in range(12):
        t = 1.0 + i * 0.10
        aud.observe(t_rel=t, lap_pct=10.0 + i * 0.2, edge_ratio=0.4 if t < 1.55 else 1.15,
                    map_bend_deg=35.0, map_bend_hot=True, actual_keys={"UP", "LEFT"},
                    shadow=warn if i < 5 else safe)

    # 2. False Positive: warning at t=5.0 (pred exceed 5.6), UP kept, edge stays <= 0.72w
    for i in range(12):
        t = 5.0 + i * 0.10
        aud.observe(t_rel=t, lap_pct=30.0 + i * 0.2, edge_ratio=0.70,
                    map_bend_deg=30.0, map_bend_hot=True, actual_keys={"UP", "RIGHT"},
                    shadow=warn if i < 4 else safe)

    # 3. Action-Changed Unverifiable: warning at t=9.0 (pred exceed 9.6), controller coasts at t=9.1-9.5
    for i in range(12):
        t = 9.0 + i * 0.10
        keys = {"UP", "LEFT"} if i == 0 else {"LEFT"}
        aud.observe(t_rel=t, lap_pct=50.0 + i * 0.2, edge_ratio=0.75,
                    map_bend_deg=40.0, map_bend_hot=True, actual_keys=keys,
                    shadow=warn if i < 4 else safe)

    # 4. False Negative: no warning at t=14.0, sustained edge > 1.0w
    for i in range(5):
        t = 14.0 + i * 0.10
        aud.observe(t_rel=t, lap_pct=70.0 + i * 0.2, edge_ratio=1.20 if i >= 1 else 0.5,
                    map_bend_deg=25.0, map_bend_hot=False, actual_keys={"UP"}, shadow=safe)

    aud.finish(15.0)
    s = aud.summary()
    assert s["true_positive"] == 1
    assert s["false_positive"] == 1
    assert s["action_changed_unverifiable"] == 1
    assert s["false_negative"] == 1
    assert s["verifiable_precision"] == 0.5
    assert s["normal_corners_count"] == 2
    assert s["departed_corners_count"] == 2
    # Verifiable predictions (TP + FP) were fed into universal ActionOutcomeTracker
    os = outcomes.summary()
    assert os["by_kind"]["corner_edge_pred"]["checked"] == 2
    assert os["by_kind"]["corner_edge_pred"]["match_rate"] == 0.5

    p = tmp_path / "corner_warnings_r1.json"
    aud.save(p)
    assert p.exists()


def test_early_coast_gate_only_strips_up_with_debounce_and_resumes_safely():
    gate = EarlyCoastGate(keep_edge_thresh=1.08, release_edge_thresh=0.92, min_margin_gain=0.14, max_coast_s=0.60)
    risky = FeasibilitySnapshot(recommended_action="coast_early", keep_max_edge=1.30, coast_max_edge=0.80,
                                brake_max_edge=0.75, first_exceed_s=0.8, margin_gain_coast=0.50)
    safe = FeasibilitySnapshot(recommended_action="keep_speed", keep_max_edge=0.85, coast_max_edge=0.70,
                               brake_max_edge=0.65, first_exceed_s=None, margin_gain_coast=0.15)

    # Tick 1: single frame does not fire yet (2-frame debounce)
    k1, act1 = gate.apply(now=1.00, lap_pct=15.0, speed_norm=6.8, edge_ratio=0.4,
                          desired={"UP", "LEFT", "N"}, shadow=risky, localization_trusted=True, dynamics_ready=True)
    assert act1 is False and "UP" in k1 and "LEFT" in k1

    # Tick 2: confirmed -> strips UP and N, preserves LEFT, never adds DOWN
    k2, act2 = gate.apply(now=1.04, lap_pct=15.2, speed_norm=6.7, edge_ratio=0.45,
                          desired={"UP", "LEFT", "N"}, shadow=risky, localization_trusted=True, dynamics_ready=True)
    assert act2 is True and "UP" not in k2 and "N" not in k2 and "LEFT" in k2 and "DOWN" not in k2

    # Tick 3: safe -> resumes UP immediately and closes intervention record
    k3, act3 = gate.apply(now=1.24, lap_pct=16.0, speed_norm=5.9, edge_ratio=0.50,
                          desired={"UP", "LEFT"}, shadow=safe, localization_trusted=True, dynamics_ready=True)
    assert act3 is False and "UP" in k3 and "LEFT" in k3
    summary = gate.summary()
    assert summary["interventions"] == 1 and summary["suppressed_ticks"] == 1
    assert gate.interventions[0]["resume_reason"] == "keep_safe"


def test_zero_prior_object_effect_discovery_routes_unknown_items_across_tracks(tmp_path):
    from visor.games.supertuxkart.route import STKTrackRoute

    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    radius = 180.0
    centers = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))
    halfwidth = 5.7

    # Anonymized scene with brand-new item tags (ZERO hardcoded rules via default_valences={}):
    #   - idx 45: center mystery_trap, left mystery_small_orb (-0.68), right mystery_big_orb (+0.68)
    #   - idx 120: center mystery_decal (harmless floor decoration)
    scene_parts = []
    for tag, idx, lat in (
        ("mystery_trap", 45, 0.00),
        ("mystery_small_orb", 45, -0.68),
        ("mystery_big_orb", 45, 0.68),
        ("mystery_decal", 120, 0.00),
    ):
        x, y = centers[idx] * (1.0 - lat * halfwidth / radius)
        scene_parts.append(f'<{tag} x="{x}" z="{-y}" />')
    (tmp_path / "scene.xml").write_text("<scene>" + "".join(scene_parts) + "</scene>", encoding="utf-8")

    # 1. Cold start with ZERO priors: tactical line does not assume anything about unknown tags
    store = tmp_path / "object_effects.json"
    learner = ObjectEffectLearner(store)
    route_cold = STKTrackRoute(centers, np.full(len(centers), halfwidth))
    cold_offsets = route_cold._build_tactical_line(tmp_path, effect_learner=learner, default_valences={})
    assert abs(float(cold_offsets[45])) < 0.25

    # 2. Agent touches each unknown object during play and observes real causal state deltas
    t = 1.0
    for _ in range(2):
        # mystery_trap slows & spins the vehicle while accelerating
        learner.observe_contact(now=t, key="entity:mystery_trap", state_before={"speed": 7.5, "nitro": 0.10, "yaw_abs": 3.0},
                                wait_s=0.5, intent={"accelerating": True}, cooldown_s=0.1)
        learner.update(t + 0.55, {"speed": 4.2, "nitro": 0.10, "yaw_abs": 35.0})
        t += 1.5
        # mystery_small_orb grants +0.06 nitro
        learner.observe_contact(now=t, key="entity:mystery_small_orb", state_before={"speed": 7.5, "nitro": 0.10, "yaw_abs": 3.0},
                                wait_s=0.5, intent={"accelerating": True}, cooldown_s=0.1)
        learner.update(t + 0.55, {"speed": 7.6, "nitro": 0.16, "yaw_abs": 3.0})
        t += 1.5
        # mystery_big_orb grants +0.24 nitro (stronger positive valence!)
        learner.observe_contact(now=t, key="entity:mystery_big_orb", state_before={"speed": 7.5, "nitro": 0.16, "yaw_abs": 3.0},
                                wait_s=0.5, intent={"accelerating": True}, cooldown_s=0.1)
        learner.update(t + 0.55, {"speed": 7.6, "nitro": 0.40, "yaw_abs": 3.0})
        t += 1.5
        # mystery_decal causes zero change (neutral!)
        learner.observe_contact(now=t, key="entity:mystery_decal", state_before={"speed": 7.5, "nitro": 0.40, "yaw_abs": 3.0},
                                wait_s=0.5, intent={"accelerating": True}, cooldown_s=0.1)
        learner.update(t + 0.55, {"speed": 7.5, "nitro": 0.40, "yaw_abs": 3.0})
        t += 1.5

    learner.save_verified()
    reloaded = ObjectEffectLearner(store)
    assert reloaded.should_avoid("entity:mystery_trap")
    assert reloaded.should_seek("entity:mystery_small_orb")
    assert reloaded.should_seek("entity:mystery_big_orb")
    assert reloaded.valence("entity:mystery_big_orb") > reloaded.valence("entity:mystery_small_orb")
    assert reloaded.classify("entity:mystery_decal") == "neutral"

    # 3. Transfer to a new route with ZERO priors: automatically avoids trap, prefers big orb, ignores decal!
    route_new = STKTrackRoute(centers, np.full(len(centers), halfwidth))
    learned_offsets = route_new._build_tactical_line(tmp_path, effect_learner=reloaded, default_valences={})
    assert abs(float(learned_offsets[45]) - 0.0) * halfwidth >= 2.4   # avoids mystery_trap
    assert abs(float(learned_offsets[45]) - 0.68) * halfwidth <= 1.0  # seeks stronger mystery_big_orb!
    assert abs(float(learned_offsets[120])) < 0.25                    # ignores neutral mystery_decal
