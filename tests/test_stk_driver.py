"""Tests for `visor/stk_driver.py` — pure-CPU STK vision speed, steering, drift, nitro, and stuck reflex."""
from __future__ import annotations

import cv2
import numpy as np

from visor.stk_driver import (
    DEFAULT_STK_PARAMS,
    STKCerebellumController,
    STKKeyboard,
    STKVisionAnalyzer,
)


def _synth_track_frame(*, curve_offset_px: int = 0, nitro_full: bool = False, seed: int = 0) -> np.ndarray:
    """Render a 640x480 synthetic 3D-perspective track frame (bright gray road on green grass)."""
    img = np.full((480, 640, 3), (40, 145, 45), dtype=np.uint8)  # grass walls
    # Subtle moving ground stripes so optical motion_delta > stall threshold
    stripe = (seed * 17) % 40
    for y in range(200, 480, 2):
        t = (y - 200) / 280.0  # 0 at far horizon, 1 at kart bottom
        cx = int(320 + curve_offset_px * (1.0 - t))
        half_w = int(42 + t * 175)
        shade = 165 if ((y + stripe) // 18) % 2 == 0 else 150
        x1, x2 = max(0, cx - half_w), min(640, cx + half_w)
        img[y : y + 2, x1:x2] = (shade, shade, shade)
    if nitro_full:
        cv2.rectangle(img, (545, 390), (620, 455), (240, 200, 30), -1)  # cyan-blue nitro bar
    return img


def test_stk_vision_detects_left_right_curves_nitro_and_runs_under_15ms():
    an = STKVisionAnalyzer()
    # Warm up OpenCV kernel allocation, then verify steady-state latency and straight detection
    an.analyze(_synth_track_frame(curve_offset_px=0, nitro_full=True, seed=0), now_mono=0.96)
    p0 = an.analyze(_synth_track_frame(curve_offset_px=0, nitro_full=True, seed=1), now_mono=1.0)
    assert p0.proc_ms < 15.0
    assert abs(p0.road_center_near) < 0.15
    assert p0.nitro_ratio > 0.2

    # Sharp right curve ahead
    p_right = an.analyze(_synth_track_frame(curve_offset_px=150, seed=2), now_mono=1.05)
    assert p_right.road_center_far > 0.20
    assert p_right.curvature > 0.10

    # Sharp left curve ahead
    p_left = an.analyze(_synth_track_frame(curve_offset_px=-150, seed=3), now_mono=1.10)
    assert p_left.road_center_far < -0.20
    assert p_left.curvature < -0.10


def test_stk_vision_detects_wall_stall_and_cerebellum_steers_and_releases_safely():
    an = STKVisionAnalyzer(stall_delta=3.0)
    static_wall = np.full((480, 640, 3), (70, 70, 95), dtype=np.uint8)
    an.analyze(static_wall, now_mono=10.0)
    p1 = an.analyze(static_wall, now_mono=10.5)
    p2 = an.analyze(static_wall, now_mono=12.0)
    assert p1.stale_s == 0.0  # first stalled frame starts timer at 10.5
    assert p2.stale_s >= 1.4  # continuous wall freeze triggers spinal rescue threshold!

    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    an2 = STKVisionAnalyzer()
    # Straight with nitro -> UP + N
    p_str = an2.analyze(_synth_track_frame(curve_offset_px=0, nitro_full=True, seed=1), now_mono=1.0)
    keys_str = ctrl.decide_keys(p_str, tick_idx=1)
    assert "UP" in keys_str and "N" in keys_str

    # Sharp right bend -> steers RIGHT decisively without premature drift spam
    p_turn = an2.analyze(_synth_track_frame(curve_offset_px=180, seed=2), now_mono=1.04)
    seen_right = False
    for i in range(1, 6):
        ks = ctrl.decide_keys(p_turn, tick_idx=i)
        if "RIGHT" in ks:
            seen_right = True
    assert seen_right

    # A fast 50-degree approach needs a short brake tap while steering.
    from visor.stk_driver import STKPerception

    ctrl.reset_state()
    ks_brake = ctrl.decide_keys(
        STKPerception(map_detected=True, map_valid=True, map_steer_deg=50.0, map_curve_deg=52.0, map_speed_px=9.0, map_off_track_px=1.0),
        tick_idx=10,
        now_mono=5.0,
    )
    assert ks_brake == {"RIGHT", "DOWN"}
    assert 0.09 <= ctrl.key_deadlines["DOWN"] - 5.0 <= 0.11

    # Dry-run keyboard cleanly diffs transitions and releases all
    kb = STKKeyboard(dry_run=True)
    kb.set_keys({"UP", "RIGHT"})
    kb.set_keys({"UP", "RIGHT"})  # idempotent: no redundant events
    assert len(kb.history) == 2
    # Discard an expired steering request in the actuator feedback as well.
    assert kb.set_keys({"UP", "LEFT"}, deadlines={"LEFT": 0.0}) == {"UP"}
    kb.release_all()
    assert len(kb._held) == 0


def test_x64_sendinput_struct_size_and_full_evolution_roundtrip(tmp_path, monkeypatch):
    import ctypes
    import sys
    from visor import stk_driver as sd

    if sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(sd._INPUT) == 40, "64-bit Win32 SendInput requires sizeof(INPUT) == 40!"

    # End-to-end 2-round evolution smoke test with synthetic frames (proves RunTelemetry + StrategyEvolver wiring!)
    step_counter = {"n": 0}
    monkeypatch.setattr(sd, "find_stk_window", lambda pid=None: (12345, "SuperTuxKart", (0, 0, 640, 480)))
    monkeypatch.setattr(sd, "_focus_window", lambda hwnd, kb=None: True)
    monkeypatch.setattr(sd, "_is_foreground", lambda hwnd: True)
    monkeypatch.setattr(sd, "_window_client_rect", lambda hwnd: (0, 0, 640, 480))
    orig_kb = sd.STKKeyboard
    monkeypatch.setattr(sd, "STKKeyboard", lambda dry_run=False, input_mode="scancode": orig_kb(dry_run=True, input_mode=input_mode))

    def _fake_grab(_rect):
        step_counter["n"] += 1
        return _synth_track_frame(curve_offset_px=30 if step_counter["n"] % 4 == 0 else 0, nitro_full=True, seed=step_counter["n"])

    monkeypatch.setattr(sd, "_grab_stk_frame", _fake_grab)
    logs: list[str] = []
    res = sd.run_stk_evolution(
        track="sandtrack",
        laps=1,
        rounds=2,
        round_max_s=0.35,
        launch_fresh=False,
        knowledge_root=tmp_path,
        hz=25.0,
        probe_input=False,
        on_log=logs.append,
    )
    assert res["ok"] is True
    assert res["rounds_completed"] == 2
    assert (tmp_path / "games" / "supertuxkart" / "tracks" / "sandtrack" / "champion.json").exists()
    assert any("总结" in ln for ln in logs)


def test_keyboard_input_modes_focus_guard_and_ascii_launcher(tmp_path, monkeypatch):
    from pathlib import Path
    from visor import stk_driver as sd

    # 1. Verify strict Win32 KEYBDINPUT spec for BOTH scancode (wVk=0 + 0x0008) and vk_scan (wVk=vk, no 0x0008)
    kb = sd.STKKeyboard(dry_run=True, input_mode="scancode")
    inp_sc = kb.build_key_input("UP", True, mode="scancode")
    assert inp_sc is not None
    assert inp_sc.union.ki.wVk == 0
    assert inp_sc.union.ki.wScan == 0x48
    assert inp_sc.union.ki.dwFlags == (0x0008 | 0x0001)

    inp_vk = kb.build_key_input("UP", False, mode="vk_scan")
    assert inp_vk is not None
    assert inp_vk.union.ki.wVk == 0x26
    assert inp_vk.union.ki.wScan == 0x48
    assert (inp_vk.union.ki.dwFlags & 0x0008) == 0
    assert (inp_vk.union.ki.dwFlags & 0x0002) != 0

    # Switching mode releases previously held keys cleanly
    kb.set_keys({"UP", "LEFT"})
    assert len(kb._held) == 2
    kb.set_mode("vk_scan")
    assert len(kb._held) == 0
    assert kb.input_mode == "vk_scan"

    # 2. Foreground guard: if STK is NOT foreground, no keys injected and no fake crashes
    monkeypatch.setattr(sd, "find_stk_window", lambda pid=None: (999, "SuperTuxKart", (0, 0, 640, 480)))
    monkeypatch.setattr(sd, "_focus_window", lambda hwnd, kb=None: False)
    monkeypatch.setattr(sd, "_is_foreground", lambda hwnd: False)
    monkeypatch.setattr(sd, "_foreground_info", lambda: (111, "cmd.exe"))
    monkeypatch.setattr(sd, "_window_client_rect", lambda hwnd: (0, 0, 640, 480))
    orig_kb = sd.STKKeyboard
    monkeypatch.setattr(sd, "STKKeyboard", lambda dry_run=False, input_mode="scancode": orig_kb(dry_run=True, input_mode=input_mode))
    monkeypatch.setattr(sd, "_grab_stk_frame", lambda _rect: _synth_track_frame(seed=1))
    logs: list[str] = []
    res = sd.run_stk_evolution(
        track="sandtrack",
        rounds=1,
        round_max_s=0.25,
        launch_fresh=False,
        knowledge_root=tmp_path,
        probe_input=False,
        on_log=logs.append,
    )
    assert res["results"][0]["metrics"]["crashes"] == 0
    assert any("暂停接管" in ln for ln in logs)

    # 3. Verify start_stk_bot.cmd is strictly pure ASCII + CRLF so Windows cmd.exe never garbles it
    cmd_bytes = Path("start_stk_bot.cmd").read_bytes()
    cmd_bytes.decode("ascii")  # fails immediately if any non-ASCII UTF-8 sneaks in
    assert b"\r\n" in cmd_bytes
    assert b"\n" not in cmd_bytes.replace(b"\r\n", b"")


def _synth_minimap_frame(*, turn_dir: str, dot_xy: tuple[int, int], bg_bgr: tuple[int, int, int] = (155, 160, 165)) -> np.ndarray:
    """Render a 1024x768 frame with an olivermath-like gray background + bottom-left white L-bend minimap & red player circle."""
    img = np.full((768, 1024, 3), bg_bgr, dtype=np.uint8)
    # Draw subtle moving grid texture on road area so motion_delta > stall_delta
    cv2.line(img, (180, 260), (840, 260), (120, 125, 130), 2)
    # Bottom-left minimap lives inside x=[0..307], y=[368..760]
    # Vertical straight going UP from (140, 680) to (140, 500), then 90-degree bend RIGHT or LEFT!
    pts = [(140, 680), (140, 500), (260, 500) if turn_dir == "right" else (25, 500)]
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], (242, 244, 245), 11)
    # Draw player's red circular halo on the minimap
    cv2.circle(img, dot_xy, 13, (65, 45, 235), -1)  # BGR red halo
    cv2.circle(img, dot_xy, 6, (160, 120, 200), -1)  # inner kart face
    return img


def test_minimap_pure_pursuit_steers_decisively_on_90_deg_corners_and_detects_teleport():
    from visor.stk_driver import DEFAULT_STK_PARAMS, STKCerebellumController, STKVisionAnalyzer, render_debug_overlay

    # 1. Approaching a 90-degree RIGHT bend on gray olivermath-like floor
    an_r = STKVisionAnalyzer()
    ctrl_r = STKCerebellumController(DEFAULT_STK_PARAMS)
    p_r = None
    for idx, y_pos in enumerate((610, 592, 574, 556, 538), start=1):
        fr = _synth_minimap_frame(turn_dir="right", dot_xy=(140, y_pos))
        p_r = an_r.analyze(fr, now_mono=float(idx) * 0.08, lookahead_px=26.0)
    assert p_r is not None
    assert p_r.map_detected is True
    assert p_r.map_valid is True
    assert p_r.map_steer_deg > 18.0, f"Expected sharp positive RIGHT angle, got {p_r.map_steer_deg}"
    keys_r = ctrl_r.decide_keys(p_r, tick_idx=10)
    assert "RIGHT" in keys_r and "LEFT" not in keys_r
    assert p_r.proc_ms < 40.0

    # Verify debug overlay renders cleanly
    ov = render_debug_overlay(_synth_minimap_frame(turn_dir="right", dot_xy=(140, 538)), an_r, p_r, keys_r, label="TEST")
    assert ov.shape == (360, 480, 3)

    # 2. Approaching a 90-degree LEFT bend
    an_l = STKVisionAnalyzer()
    ctrl_l = STKCerebellumController(DEFAULT_STK_PARAMS)
    p_l = None
    for idx, y_pos in enumerate((610, 592, 574, 556, 538), start=1):
        fr = _synth_minimap_frame(turn_dir="left", dot_xy=(140, y_pos))
        p_l = an_l.analyze(fr, now_mono=float(idx) * 0.08, lookahead_px=26.0)
    assert p_l is not None
    assert p_l.map_valid is True
    assert p_l.map_steer_deg < -18.0, f"Expected sharp negative LEFT angle, got {p_l.map_steer_deg}"
    keys_l = ctrl_l.decide_keys(p_l, tick_idx=10)
    assert "LEFT" in keys_l and "RIGHT" not in keys_l

    # 3. Rescue-bird teleport detection (sudden jump > 18px in 140px minimap coords)
    p_tp = an_l.analyze(_synth_minimap_frame(turn_dir="left", dot_xy=(140, 665)), now_mono=1.0, lookahead_px=26.0)
    assert p_tp.map_teleported is True

    # 4. Zero-reverse & zero-spin-deadlock guarantee on extreme -120 deg misalignment while stopped/slow
    from visor.stk_driver import STKPerception

    ctrl_safe = STKCerebellumController(DEFAULT_STK_PARAMS)
    p_bad = STKPerception(
        map_detected=True,
        map_valid=True,
        map_steer_deg=-120.0,
        map_curve_deg=-110.0,
        map_speed_px=0.2,
        motion_delta=12.0,  # camera spinning!
    )
    for t_i in range(1, 15):
        ks = ctrl_safe.decide_keys(p_bad, tick_idx=t_i)
        assert "DOWN" not in ks, "NEVER press DOWN (reverse gear) during driving!"
        assert "UP" in ks, "Must keep UP engaged when misaligned/slow so kart never deadlocks!"
        assert "V" not in ks, "Must NOT spam V drift when slow or recovering from >64 deg!"

    # 5. Minimap spinning-in-place detection (< 4.5px net displacement over >= 4.2s)
    an_spin = STKVisionAnalyzer()
    p_sp = None
    for i in range(22):
        # Jitter +/-2px in place for 4.6s (like doing donuts on the spot)
        jx = 140 + (2 if i % 2 == 0 else -2)
        p_sp = an_spin.analyze(_synth_minimap_frame(turn_dir="right", dot_xy=(jx, 580)), now_mono=i * 0.22, lookahead_px=26.0)
    assert p_sp is not None and p_sp.map_stuck_spin is True

    # 6. Post-rescue reset_motion() preserves locked forward loop & immediately seeds heading on Frame 1!
    an_r.reset_motion()
    p_after_rescue = an_r.analyze(_synth_minimap_frame(turn_dir="right", dot_xy=(140, 560)), now_mono=5.0, lookahead_px=26.0)
    assert p_after_rescue.map_valid is True, "Post-rescue heading should seed immediately from locked forward loop!"

    # 7. Complementary yaw predictor turns heading clockwise (+) on RIGHT and counter-clockwise (-) on LEFT
    from visor.stk_driver import STKMinimapNavigator

    nav = STKMinimapNavigator()
    nav._heading = (0.0, -1.0)  # facing straight UP on minimap
    nav.predict_yaw(+1, 0.25)   # steering RIGHT
    assert nav._heading[0] > 0.15 and nav._heading[1] < 0.0
    nav._heading = (0.0, -1.0)
    nav.predict_yaw(-1, 0.25)   # steering LEFT
    assert nav._heading[0] < -0.15 and nav._heading[1] < 0.0


def test_human_feather_steering_3d_wall_override_live_vlm_and_pain_memory_self_learning(tmp_path):
    import json
    import time
    from visor.stk_brain import LiveVLMSituationJudge, TrackPainMemoryLearner
    from visor.stk_driver import DEFAULT_STK_PARAMS, STKCerebellumController, STKPerception

    # 1. 3D Front-Wall Override beats blind minimap (+4 deg straight) -> dodges LEFT!
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    p_wall = STKPerception(
        map_detected=True,
        map_valid=True,
        map_steer_deg=4.0,
        map_curve_deg=4.0,
        map_speed_px=8.0,
        front_wall_risk=0.85,
        wall_escape_dir=-0.65,
    )
    err, _ = ctrl.compute_steer_signal(p_wall)
    assert err < -0.30, f"3D front wall dodge must override +4 deg minimap and steer LEFT, got {err}"
    ks_wall = ctrl.decide_keys(p_wall, tick_idx=1, now_mono=1.00)
    assert "LEFT" in ks_wall and "RIGHT" not in ks_wall

    # 2. Human micro-feathering cap: NEVER holds LEFT endlessly — enforces release breath after max_hold_ms!
    ctrl_f = STKCerebellumController({**DEFAULT_STK_PARAMS, "max_hold_ms": 100.0})
    held_seq: list[bool] = []
    for step in range(10):
        t = 10.0 + step * 0.04  # 40ms ticks across 400ms
        ks = ctrl_f.decide_keys(p_wall, tick_idx=step + 1, now_mono=t)
        held_seq.append("LEFT" in ks)
    assert any(held_seq), "Must actively steer LEFT when dodging wall"
    assert not all(held_seq), "Human micro-feathering must take mandatory release breaths (never bury key 100%)"

    # 3. Async LiveVLMSituationJudge updates non-blockingly and decays cleanly after TTL
    def _fake_live_chat(_cfg, _sys, _usr, **_kw):
        return json.dumps({
            "situation": "前方右侧石墙挡路，左前方开阔",
            "steer_bias": -0.45,
            "throttle_ratio": 0.85,
            "hazard_level": 0.8,
            "advice": "轻点左转绕开石墙",
        })

    judge = LiveVLMSituationJudge(None, min_interval_s=0.8, advice_ttl_s=2.0, max_calls_per_round=5, chat_fn=_fake_live_chat)
    judge.start()
    try:
        frame = np.full((360, 480, 3), 120, dtype=np.uint8)
        assert judge.submit_if_due(frame, now_mono=1.0, urgent=True, context={"lap_pct": 34.0}) is True
        deadline = time.monotonic() + 2.0
        bias = 0.0
        while time.monotonic() < deadline:
            bias, throt, haz, sit = judge.current_advice()
            if abs(bias) > 0.1:
                break
            time.sleep(0.02)
        assert bias < -0.35 and haz >= 0.7 and "石墙" in sit
        # After TTL expires, stale VLM advice decays cleanly back to 0.0
        bias_old, _, _, _ = judge.current_advice(now_mono=time.monotonic() + 5.0)
        assert bias_old == 0.0
    finally:
        judge.stop()

    # 4. Cross-round TrackPainMemoryLearner: Round 1 crashes at lap=34% -> VLM inspects crash JPEG -> Round 2 avoids & reinforces!
    def _fake_postmortem_chat(_cfg, _sys, _usr, **kw):
        assert kw.get("image_b64"), "Visual postmortem must pass the actual pre-crash JPEG screenshot!"
        return json.dumps({
            "steer_bias": -0.42,
            "throttle_ratio": 0.85,
            "max_hold_scale": 0.72,
            "lead_sectors": 1,
            "hazard_desc": "右侧象形文字石墙",
            "lesson": "到达 30% 前提前靠左避开右侧石墙",
        })

    store_file = tmp_path / "learned_sectors.json"
    learner = TrackPainMemoryLearner(store_file, planner_cfg=None, chat_fn=_fake_postmortem_chat)
    learner.begin_round()
    fr = np.full((360, 480, 3), 130, dtype=np.uint8)
    learner.observe_tick(now_mono=10.0, lap_pct=33.0, map_valid=True, frame_bgr=fr, steer_cmd=0.1, wall_escape=-0.6, road_surface=-0.3, speed_px_s=5.0)
    learner.observe_tick(now_mono=11.2, lap_pct=34.0, map_valid=True, frame_bgr=fr, steer_cmd=0.1, wall_escape=-0.6, road_surface=-0.3, speed_px_s=1.0)
    ev = learner.record_pain(round_idx=1, now_mono=11.2, lap_pct=34.0, kind="crash", debug_dir=tmp_path, elapsed_s=45.0)
    assert ev is not None and ev.frame_path and (tmp_path / f"pain_r1_s{ev.sector:02d}_crash.jpg").exists()

    updates1 = learner.learn_from_round(round_idx=1, use_vlm=True)
    assert any(u["action"] == "learned_from_pain" and u["source"] == "vlm_visual_postmortem" for u in updates1)
    assert store_file.exists()

    # Reload from disk (simulates next run or J1900 deployment!) and verify anticipatory recall in lead sector (27% -> Sector 5)
    learner2 = TrackPainMemoryLearner(store_file)
    lead_lesson = learner2.recall_for_lap(27.0)
    target_lesson = learner2.recall_for_lap(33.0)
    assert lead_lesson is not None and lead_lesson.steer_bias < -0.20
    assert target_lesson is not None and target_lesson.steer_bias == -0.42

    # Round 2 passes Sector 6 cleanly -> reinforces clean_passes & confidence!
    learner2.begin_round()
    learner2.observe_tick(now_mono=20.0, lap_pct=33.0, map_valid=True, frame_bgr=fr, steer_cmd=-0.3, wall_escape=0.0, road_surface=0.0, speed_px_s=9.0)
    updates2 = learner2.learn_from_round(round_idx=2, use_vlm=False)
    assert any(u["action"] == "reinforced_clean_pass" and u["sector"] == 6 for u in updates2)
    assert learner2.lessons[6].clean_passes == 1


def test_v6_opencv_road_corridor_local_0_8b_pilot_local_rl_and_sign_safe_learning(tmp_path):
    import json
    import time
    from visor.stk_brain import (
        LocalModelDecisionPilot,
        LocalRoadPolicy,
        TrackPainMemoryLearner,
        format_opencv_road_scenario,
    )
    from visor.stk_driver import (
        DEFAULT_STK_PARAMS,
        STKCerebellumController,
        STKPerception,
        STKVisionAnalyzer,
        render_debug_overlay,
    )

    # 1. OpenCV Viterbi Road Corridor Detector tracks straight / left / right bends cleanly in <15ms!
    an = STKVisionAnalyzer()
    an.analyze(_synth_track_frame(curve_offset_px=0, seed=0), now_mono=0.96)
    p_s = an.analyze(_synth_track_frame(curve_offset_px=0, seed=1), now_mono=1.00)
    p_r = an.analyze(_synth_track_frame(curve_offset_px=150, seed=2), now_mono=1.04)
    p_l = an.analyze(_synth_track_frame(curve_offset_px=-150, seed=3), now_mono=1.08)
    assert p_s.proc_ms < 15.0
    assert len(p_s.road_corridor_pts) == 6
    assert abs(p_s.road_offset_mid) < 0.12 and abs(p_s.road_dir_deg) < 10.0
    assert p_r.road_offset_mid > 0.35 and p_r.road_dir_deg > 25.0
    assert p_l.road_offset_mid < -0.35 and p_l.road_dir_deg < -25.0

    # Render debug overlay draws OpenCV corridor + 0.8B HUD cleanly
    ov = render_debug_overlay(
        _synth_track_frame(curve_offset_px=150, seed=2),
        an,
        p_r,
        {"UP", "RIGHT"},
        label="R1 t=5s",
        local_action="sharp_right",
        local_ms=135.0,
        steer_cmd=0.65,
    )
    assert ov.shape == (360, 480, 3)

    # 2. Local 0.8B Model Pilot streams OpenCV observations asynchronously without blocking and decays cleanly!
    calls: list[str] = []

    def _fake_local_select(_cfg, scen, criteria, question=""):
        calls.append(scen)
        if "河水" in scen and "左侧" in scen:
            return {"action": "sharp_left", "confidence": 0.85, "margin": 0.80, "reason": criteria["sharp_left"]}
        if "右侧" in scen:
            return {"action": "sharp_right", "confidence": 0.78, "margin": 0.70, "reason": criteria["sharp_right"]}
        return {"action": "straight", "confidence": 0.90, "margin": 0.88, "reason": criteria["straight"]}

    pilot = LocalModelDecisionPilot(None, min_interval_s=0.04, advice_ttl_s=0.70, select_fn=_fake_local_select)
    ok_warm, _ = pilot.warmup()
    assert ok_warm is True
    pilot.start()
    try:
        obs_river = {
            "road_offset_mid": -0.60,
            "road_dir_deg": -54.0,
            "road_water_ratio": 0.92,
            "front_wall_risk": 0.0,
            "wall_escape_dir": 0.0,
            "map_valid": True,
            "map_steer_deg": 5.0,
            "sector_lesson": "远离右侧河水靠左",
        }
        scen = format_opencv_road_scenario(obs_river)
        assert "河水" in scen and "左侧" in scen and "历史教训" in scen
        observed_at = time.monotonic()
        assert pilot.submit_observation(obs_river, now_mono=observed_at) is True
        deadline = time.monotonic() + 2.0
        dec = pilot.current_decision()
        while time.monotonic() < deadline and dec.confidence == 0.0:
            time.sleep(0.015)
            dec = pilot.current_decision()
        assert dec.action == "sharp_left" and dec.steer_target < -0.50 and dec.confidence > 0.5
        assert dec.timestamp == observed_at
        assert pilot.calls_made >= 1
        # Expired after TTL
        stale = pilot.current_decision(now_mono=time.monotonic() + 2.0)
        assert stale.confidence == 0.0 and stale.steer_target == 0.0
    finally:
        pilot.stop()

    # 3. OpenCV Road Corridor + Local 0.8B overrides blind minimap on river hazard!
    ctrl = STKCerebellumController(DEFAULT_STK_PARAMS)
    p_river = STKPerception(
        map_detected=True,
        map_valid=True,
        map_steer_deg=12.0,       # minimap slightly right, but kart is in river!
        road_offset_mid=-0.62,
        road_dir_deg=-55.0,
        road_conf=0.95,
        road_water_ratio=0.90,
    )
    err, _ = ctrl.compute_steer_signal(p_river, local_steer=-0.74, local_hazard=0.72, local_conf=0.82)
    assert err < -0.55, f"OpenCV river escape + local 0.8B must override +12 deg minimap and steer LEFT, got {err}"

    # 4. Pure-Local OpenCV-Verified Pain Memory + Sign-Inversion Guard!
    store_p = tmp_path / "verified_sectors.json"
    # Pre-seed a DeepSeek-style sign-hallucinated file ('大幅靠右' with negative -0.273) and prove load() auto-fixes it!
    store_p.write_text(
        json.dumps({
            "version": 1,
            "sectors": {
                "5": {
                    "sector": 5,
                    "steer_bias": -0.273,
                    "lesson_text": "提前1个路段大幅温和靠右，远离左侧石墙",
                    "confidence": 0.85,
                }
            },
        }),
        encoding="utf-8",
    )
    pm = TrackPainMemoryLearner(store_p)
    assert pm.lessons[5].steer_bias > 0.25, "Sign-inversion guard must fix '靠右' paired with negative bias!"

    # Now learn purely locally from OpenCV-verified right-open corridor before a crash at Sector 6
    pm.begin_round()
    fr = np.full((360, 480, 3), 120, dtype=np.uint8)
    pm.observe_tick(
        now_mono=10.0,
        lap_pct=31.0,
        map_valid=True,
        frame_bgr=fr,
        steer_cmd=-0.1,
        wall_escape=0.65,
        road_surface=0.4,
        speed_px_s=4.0,
        road_offset_mid=0.72,
        road_dir_deg=52.0,
        road_water_ratio=0.0,
        road_conf=0.75,
    )
    pm.observe_tick(
        now_mono=11.1,
        lap_pct=32.0,
        map_valid=True,
        frame_bgr=fr,
        steer_cmd=-0.1,
        wall_escape=0.65,
        road_surface=0.4,
        speed_px_s=0.5,
        road_offset_mid=0.72,
        road_dir_deg=52.0,
        road_water_ratio=0.0,
        road_conf=0.75,
    )
    pm.record_pain(round_idx=1, now_mono=11.1, lap_pct=32.0, kind="crash", debug_dir=tmp_path, elapsed_s=30.0)
    upds = pm.learn_from_round(round_idx=1, use_vlm=False)
    assert any(u["source"] == "opencv_verified" and u["steer_bias"] > 0.20 for u in upds)

    # 5. Pure-NumPy Online LocalRoadPolicy trains between rounds & persists to .npz!
    pol_path = tmp_path / "local_road_policy.npz"
    pol = LocalRoadPolicy(pol_path)
    pol.begin_round()
    for _ in range(12):
        pol.record_step(
            {"road_offset_mid": 0.65, "road_dir_deg": 45.0, "road_conf": 0.8, "lap_pct": 30.0},
            steer_cmd=0.60,
            step_progress=1.5,
        )
        pol.record_step(
            {"road_offset_mid": -0.65, "road_dir_deg": -45.0, "road_conf": 0.8, "lap_pct": 70.0},
            steer_cmd=-0.60,
            step_progress=1.5,
        )
    t_info = pol.train_from_round()
    assert t_info["trained"] is True and t_info["accuracy"] >= 0.90 and pol_path.exists()
    pol_reloaded = LocalRoadPolicy(pol_path)
    b_r, act_r = pol_reloaded.predict_bias({"road_offset_mid": 0.65, "road_dir_deg": 45.0, "road_conf": 0.8, "lap_pct": 30.0})
    b_l, act_l = pol_reloaded.predict_bias({"road_offset_mid": -0.65, "road_dir_deg": -45.0, "road_conf": 0.8, "lap_pct": 70.0})
    assert b_r > 0.05 and "right" in act_r
    assert b_l < -0.05 and "left" in act_l

    # 6. Regression guards: zero '前方畅通' on curves, live eyes beat conflicting stale memory, IME letter-key shield!
    scen_turn = format_opencv_road_scenario({
        "road_offset_mid": -0.42,
        "road_dir_deg": -42.0,
        "road_water_ratio": 0.0,
        "front_wall_risk": 0.0,
        "wall_escape_dir": 0.0,
        "sector_lesson": "提前温和靠右",  # directly conflicts with live -42 deg left road!
    })
    assert "前方畅通" not in scen_turn
    assert "大幅" in scen_turn and "左" in scen_turn
    assert "靠右" not in scen_turn, "Conflicting stale sector lesson must be suppressed when live OpenCV sees strong opposite road!"

    # Live OpenCV wall/road left must suppress conflicting stale right sector_bias
    p_wall_left = STKPerception(
        map_valid=True,
        map_steer_deg=0.0,
        road_offset_mid=-0.57,
        road_dir_deg=-53.0,
        road_conf=0.80,
        front_wall_risk=0.72,
        wall_escape_dir=-0.70,
    )
    err_no_mem, _ = ctrl.compute_steer_signal(p_wall_left, sector_bias=0.0)
    err_conflict_mem, _ = ctrl.compute_steer_signal(p_wall_left, sector_bias=+0.35)
    assert err_conflict_mem == err_no_mem and err_conflict_mem < -0.50

    # IME shield: allow_letter_keys=False MUST NEVER emit N / V / SPACE!
    ctrl.reset_state()
    p_nitro_straight = STKPerception(road_offset_mid=0.0, road_dir_deg=0.0, road_conf=0.5, nitro_ratio=0.9)
    ks_safe = ctrl.decide_keys(p_nitro_straight, tick_idx=45, now_mono=1.0, allow_letter_keys=False)
    assert "UP" in ks_safe
    assert "N" not in ks_safe and "V" not in ks_safe and "SPACE" not in ks_safe


def test_road_following_pulses_recover_and_brake_before_a_bend():
    import time
    from dataclasses import replace
    from threading import Event

    from visor.stk_driver import STKPerception

    ctrl = STKCerebellumController()
    straight = STKPerception(road_conf=0.85, map_valid=True, map_speed_px=9.0)
    slight_left = replace(straight, road_offset_near=-0.06, road_offset_mid=-0.16, road_dir_deg=-8.0)
    now = time.monotonic()
    keys = ctrl.decide_keys(slight_left, tick_idx=1, now_mono=now, local_steer=0.85, local_conf=0.9,
                            sector_bias=0.28, policy_bias=0.24, allow_letter_keys=False)
    assert keys == {"UP", "LEFT"}
    assert abs(ctrl.key_deadlines["LEFT"] - now - 0.038) < 1e-6

    kb = STKKeyboard(dry_run=True)
    left_released = Event()
    send = kb._send

    def record_release(key, down):
        sent = send(key, down)
        if key == "LEFT" and not down:
            left_released.set()
        return sent

    kb._send = record_release
    try:
        kb.set_keys(keys, deadlines={"LEFT": time.monotonic() + 0.038})
        assert left_released.wait(0.5)
        assert kb.history.count(("LEFT", False)) == 1
        assert ("UP", False) not in kb.history
    finally:
        kb.release_all()

    ctrl.reset_state()
    approaching = replace(straight, road_curve_deg=-48.0)
    assert ctrl.decide_keys(approaching, tick_idx=2, now_mono=2.0) == {"DOWN"}
    assert ctrl.decide_keys(approaching, tick_idx=3, now_mono=2.10) == set()

    ctrl.reset_state()
    off_road = replace(straight, map_steer_deg=35.0, map_rejoin_deg=-52.0, map_off_track_px=4.0,
                       map_speed_px=1.2, road_dir_deg=10.0)
    assert ctrl.decide_keys(off_road, tick_idx=4, now_mono=3.0) == {"LEFT", "UP"}
    assert ctrl.road_state == "rejoin"
    assert ctrl.decide_keys(replace(off_road, map_off_track_px=1.7), tick_idx=5, now_mono=3.2) == {"LEFT", "UP"}
    assert ctrl.road_state == "rejoin"
    assert ctrl.decide_keys(straight, tick_idx=6, now_mono=3.4) == {"UP"}
    assert ctrl.road_state == "on-road"


def test_invalid_road_camera_abstains_on_tilt_and_submersion():
    analyzer = STKVisionAnalyzer()
    tilted = _synth_track_frame(curve_offset_px=0, seed=1)
    tilted[205:375, 400:560] = (235, 185, 150)
    murky = np.full_like(tilted, (123, 135, 114))
    for frame in (tilted, murky):
        perception = analyzer.analyze(frame)
        assert perception.road_view_invalid
        assert perception.road_conf == 0.0
        assert not perception.road_corridor_pts
        ctrl = STKCerebellumController()
        assert ctrl.decide_keys(perception, tick_idx=1, local_steer=0.85, local_conf=0.9) == set()


def test_sharp_curve_holds_steering_until_centered_and_brakes_before_water():
    from dataclasses import replace

    from visor.stk_driver import STKPerception

    ctrl = STKCerebellumController()
    centered = STKPerception(road_conf=0.78, map_valid=True, map_speed_px=5.6)
    bend = replace(centered, road_offset_mid=-0.38, road_dir_deg=-33.0, map_bend_deg=-49.0)
    for tick in range(16):
        now = 1.0 + tick / 16
        keys = ctrl.decide_keys(bend, tick_idx=tick, now_mono=now, allow_letter_keys=False)
        assert "LEFT" in keys and ctrl.key_deadlines["LEFT"] > now
        assert "UP" not in keys
    assert ctrl.decide_keys(centered, tick_idx=16, now_mono=2.0) == {"UP"}

    ctrl.reset_state()
    before_river = replace(centered, road_water_ahead=0.35)
    assert ctrl.decide_keys(before_river, tick_idx=20, now_mono=3.0) == {"DOWN"}
    assert ctrl.decide_keys(before_river, tick_idx=23, now_mono=3.15) == set()


def test_a_sandstone_wall_triggers_bounded_reverse_and_turns_away():
    from dataclasses import replace

    analyzer = STKVisionAnalyzer()
    frame = _synth_track_frame(seed=3)
    frame[:225, 205:] = (135, 212, 249)
    observed = analyzer.analyze(frame)
    assert observed.front_wall_risk >= 0.74
    assert observed.road_conf <= 0.24
    assert observed.wall_escape_dir < -0.18

    trapped = replace(observed, map_detected=True, map_valid=True, map_off_track_px=5.0,
                      map_rejoin_deg=60.0, map_speed_px=0.2)
    ctrl = STKCerebellumController()
    assert "DOWN" not in ctrl.decide_keys(trapped, tick_idx=1, now_mono=4.0)
    assert ctrl.decide_keys(trapped, tick_idx=8, now_mono=4.43) == {"DOWN"}
    assert ctrl.road_state == "back-out"
    assert ctrl.decide_keys(trapped, tick_idx=12, now_mono=4.70) == {"DOWN", "RIGHT"}
    assert abs(ctrl.key_deadlines["DOWN"] - 5.11) < 1e-6

    freed = replace(trapped, road_conf=0.7, front_wall_risk=0.1, map_rejoin_deg=-52.0)
    assert ctrl.decide_keys(freed, tick_idx=20, now_mono=5.14) == {"UP", "LEFT"}
    assert ctrl.road_state == "rejoin"


def test_bridge_barrier_recovers_even_with_minimap_on_the_ribbon():
    from visor.stk_driver import STKPerception

    rail = STKPerception(map_detected=True, map_valid=True, road_conf=0.8, map_steer_deg=30.0,
                         front_wall_risk=0.04, map_speed_px=0.0)
    ctrl = STKCerebellumController()
    for tick in range(16):
        assert "UP" in ctrl.decide_keys(rail, tick_idx=tick, now_mono=1.0 + tick * 0.06)
    assert ctrl.road_state == "blocked"
    assert ctrl.decide_keys(rail, tick_idx=16, now_mono=2.0) == {"DOWN"}
    assert ctrl.decide_keys(rail, tick_idx=20, now_mono=2.25) == {"DOWN", "LEFT"}

    ctrl.reset_state()
    wet_edge = STKPerception(map_valid=True, road_conf=0.8, map_speed_px=1.8, map_rejoin_deg=35.0,
                             map_off_track_px=3.0, road_water_ratio=0.50, road_water_escape=-0.80)
    assert ctrl.decide_keys(wet_edge, tick_idx=1, now_mono=4.0) == {"UP", "LEFT"}


def test_minimap_rejoin_prefers_the_branch_the_kart_left(monkeypatch):
    from visor.stk_driver import STKMinimapNavigator

    nav = STKMinimapNavigator()
    mask = np.zeros((179, 140), dtype=np.uint8)
    mask[20:160, (30, 51)] = 255
    nav._locked_track_mask = mask
    nav._loop_dist = np.full(mask.shape, -1, dtype=np.int32)
    nav._loop_dist[20:160, 30] = 170 - np.arange(20, 160)
    nav._loop_dist[20:160, 51] = 160 + np.arange(20, 160)
    nav._loop_len = 330
    nav._loop_refreshed = True
    nav._last_on_track_d = 90
    nav._heading = (0.0, -1.0)
    monkeypatch.setattr(nav, "_detect_player_red_dot", lambda _hsv, _mask: (46.0, 80.0))

    observed = nav.analyze(np.zeros((480, 640, 3), dtype=np.uint8), now_mono=1.0)
    assert observed["map_valid"]
    assert observed["map_off_track_px"] == 2.5
    assert observed["map_rejoin_deg"] == -90.0


def test_projected_driveline_aligns_to_hud_and_overrides_false_sand_corridor():
    from visor.stk_driver import STKPerception
    from visor.stk_route import STKTrackRoute

    points = np.array([(0, 0), (36, -3), (63, -22), (81, -12), (109, 8), (116, 45),
                       (79, 71), (41, 64), (15, 77), (-8, 52), (-18, 31)], dtype=np.float32)
    route = STKTrackRoute(points, np.full(len(points), 3.5, dtype=np.float32))
    minimap = np.full((179, 140, 3), (28, 66, 92), dtype=np.uint8)
    projected = (points - points.min(axis=0)) * 0.83 + (13, 42)
    cv2.polylines(minimap, [np.rint(projected).astype(np.int32)], True, (245, 245, 245), 3)
    hud_route = route.align(minimap)
    assert hud_route is not None
    assert np.max(np.abs(hud_route.points - projected)) < 1.5
    full_lap = hud_route.length
    assert np.linalg.norm(hud_route.at(full_lap + 1.0) - hud_route.at(1.0)) < 0.01

    p = STKPerception(map_valid=True, map_route_valid=True, road_conf=0.95, map_steer_deg=-32,
                      map_bend_deg=-40, map_speed_px=9, road_offset_near=0.60, road_dir_deg=55)
    ctrl = STKCerebellumController()
    keys = ctrl.decide_keys(p, tick_idx=1, now_mono=1.0, local_steer=0.9, local_conf=0.95)
    assert keys == {"DOWN", "LEFT"}


def test_aligned_kart_maintains_throttle_on_a_known_climb():
    from visor.stk_driver import STKPerception

    p = STKPerception(map_valid=True, map_route_valid=True, map_route_grade=0.17, front_wall_risk=1.0,
                      map_steer_deg=2, map_speed_px=5.1, road_conf=0.8)
    assert STKCerebellumController().decide_keys(p, tick_idx=1, now_mono=1.0) == {"UP"}


def test_native_route_checks_preview_water_against_nearby_evidence():
    from dataclasses import replace

    from visor.stk_driver import STKPerception

    aligned = STKPerception(map_valid=True, map_route_valid=True, map_route_halfwidth_px=1.5,
                            map_speed_px=1.2, road_water_ahead=0.98, road_water_ratio=0.0)
    assert STKCerebellumController().decide_keys(aligned, tick_idx=1, now_mono=1.0) == {"UP"}
    flooded = replace(aligned, road_water_ratio=0.7, road_view_invalid=True)
    assert STKCerebellumController().decide_keys(flooded, tick_idx=1, now_mono=1.0) == set()


def test_game_geometry_learning_transfers_without_lap_coordinates(tmp_path):
    from visor.games.artifacts import GameArtifacts
    from visor.stk_brain import LocalRoadPolicy

    game = GameArtifacts(tmp_path, "supertuxkart")
    shared_path = game.directory / "geometry_policy.npz"
    training = LocalRoadPolicy(shared_path, transferable=True)
    for _ in range(25):
        for sign in (-1, 1):
            training.record_step({"road_offset_mid": 0.73 * sign, "road_dir_deg": 44 * sign,
                                  "road_conf": 0.8, "lap_pct": 10.0}, steer_cmd=0.8 * sign, step_progress=2.0)
    assert training.train_from_round()["trained"]

    fresh_track = game.scene("tracks", "new_track")
    shared = LocalRoadPolicy(shared_path, transferable=True)
    local = LocalRoadPolicy(fresh_track / "local_road_policy.npz")
    approach = {"road_offset_mid": 0.73, "road_dir_deg": 44, "road_conf": 0.8}
    assert shared.rounds_trained == 1 and local.rounds_trained == 0
    assert shared.predict_bias({**approach, "lap_pct": 10.0}) == shared.predict_bias({**approach, "lap_pct": 82.0})
    assert shared.predict_bias(approach)[0] > 0.0
    other_game = GameArtifacts(tmp_path, "other_game")
    assert not (other_game.directory / shared_path.name).exists()








def test_worsening_off_track_eventually_flips_the_steering_mapping():
    """只有"越打方向离路越远"这种硬证据积累够了，才允许翻转左右映射（默认关闭，这里开 1 次）。"""
    from dataclasses import replace

    from visor.stk_driver import DEFAULT_STK_PARAMS, STKPerception

    ctrl = STKCerebellumController({**DEFAULT_STK_PARAMS, "sign_flip_max": 1.0})
    base = STKPerception(
        road_conf=0.80, road_offset_near=-0.45, road_offset_mid=-0.50, road_dir_deg=-30.0,
        map_detected=True, map_valid=True, map_steer_deg=30.0, map_speed_px=6.0,
    )
    seen_left = seen_right = False
    for tick in range(60):
        # 车一直在往赛道外滑：这是"上一步无效"的唯一硬证据。
        p = replace(base, map_off_track_px=3.0 + 0.02 * tick * 25)
        keys = ctrl.decide_keys(p, tick_idx=tick, now_mono=1.0 + tick * 0.04, allow_letter_keys=False)
        seen_left = seen_left or "LEFT" in keys
        seen_right = seen_right or "RIGHT" in keys

    assert seen_left, "矫正前应先按视觉往左"
    assert ctrl.action_stats["worsened"] > 0
    assert ctrl.action_stats["flips"] == 1 and ctrl._sign_flip == -1
    assert seen_right, "翻转后应改按小地图方向"


def test_off_track_rejoin_keeps_steering_instead_of_freezing():
    """视觉与小地图打架是常态；冲突只能降幅，不能把方向键停掉（上一版 90% 帧不转向的根因）。"""
    from visor.stk_driver import STKPerception

    ctrl = STKCerebellumController()
    p = STKPerception(
        road_conf=0.70, road_offset_near=-0.50, road_offset_mid=-0.55, road_dir_deg=-28.0,
        map_detected=True, map_valid=True, map_steer_deg=62.0, map_off_track_px=0.8, map_speed_px=3.0,
    )
    max_gap = gap = 0
    for tick in range(40):
        keys = ctrl.decide_keys(p, tick_idx=tick, now_mono=1.0 + tick * 0.04, allow_letter_keys=False)
        if "LEFT" in keys or "RIGHT" in keys:
            gap = 0
        else:
            gap += 1
            max_gap = max(max_gap, gap)
    assert ctrl.action_stats["conflict"] > 0, "应当识别出方向冲突"
    assert max_gap <= 6, f"冲突期间最多允许 6 帧（240ms）不打方向，实际最长 {max_gap} 帧"
    assert ctrl.action_stats["flips"] == 0, "默认不允许自动翻转左右映射"


def test_sharp_route_bend_is_soft_kneed_and_never_slams_full_lock():
    from visor.stk_driver import STKPerception

    ctrl = STKCerebellumController()
    bend = STKPerception(map_detected=True, map_valid=True, map_route_valid=True,
                         map_steer_deg=50.0, map_bend_deg=50.0)
    # 转角先做一阶平滑：一帧蹦出来的目标只兑现 45%（压掉单帧幽灵），
    # 持续存在的真实弯道在 200ms 内收敛到全量 —— 两者都要测。
    first, _corner = ctrl.compute_steer_signal(bend)
    assert 0.15 < first < 0.40, f"第一帧不该直接按 50° 兑现，err={first:+.2f}"
    err = first
    for _ in range(6):
        err, _corner = ctrl.compute_steer_signal(bend)
    assert 0.45 < err < 0.62, f"50° 的弯稳态应当只给 ~0.50（原来 50/66=0.76 直接进持续打满），err={err:+.2f}"
    for tick in range(10):
        now = 1.0 + tick * 0.04
        ctrl.decide_keys(bend, tick_idx=tick, now_mono=now, allow_letter_keys=False)
        assert ctrl.key_deadlines.get("RIGHT", 0.0) - now <= 0.16


def _make_test_loop():
    """造一个椭圆"跑道"，段长约 2.7px，和小地图的采样密度同量级。"""
    import numpy as np

    from visor.games.navigation import ProjectedLoop

    t = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    pts = np.stack([70.0 + 58.0 * np.cos(t), 70.0 + 40.0 * np.sin(t)], axis=1).astype(np.float32)
    return ProjectedLoop(pts, np.full(len(pts), 2.0, np.float32), np.zeros(len(pts), np.float32),
                         (150, 150), 1.0)


def _drive_route(loop, frame_fn, *, frames=40, speed=3.2, heading=None):
    """按给定姿态序列驱动导航器，返回 (每帧 info, 已沿弧前进的 s)。"""
    import numpy as np

    from visor.stk_driver import STKMinimapNavigator

    nav = STKMinimapNavigator()
    nav.reset()
    nav._projected_route = loop
    if heading is not None:
        nav._heading = heading
    blank = np.zeros((150, 150, 3), np.uint8)
    infos = []
    for k in range(frames):
        now = 1.0 + 0.043 * k
        px, py = frame_fn(k)
        nav._last_t_mono = now
        nav._speed_ema = speed
        nav._trail.append((now, float(px), float(py)))
        infos.append(nav._follow_projected_route(blank, loop, (float(px), float(py)),
                                                 teleported=False, backing=False))
    return infos


def test_kart_on_the_right_of_the_line_is_told_to_steer_left():
    """端到端符号锁死：车在中心线右侧、车头沿赛道 => 期望转角必须为负（LEFT）。

    这条链路有三段（locate 的 offset 符号、几何角、err 到按键），任一段反了都表现为
    "贴着边跑甚至主动出弯"，所以要端到端锁，而不是只测中间某个换算函数。
    """
    import numpy as np

    loop = _make_test_loop()
    s0 = 60.0
    p0 = loop.at(s0)
    step = loop.at(s0 + 1.0) - p0
    tan = step / np.linalg.norm(step)
    right = np.array([-tan[1], tan[0]])        # 屏幕坐标 +y 向下，行进方向的右手边

    def pos_right(k):
        c = loop.at(s0 + 0.14 * k) + right * 4.0
        return (float(c[0]), float(c[1]))

    def pos_left(k):
        c = loop.at(s0 + 0.14 * k) - right * 4.0
        return (float(c[0]), float(c[1]))

    r = _drive_route(loop, pos_right, frames=26, heading=(float(tan[0]), float(tan[1])))
    l = _drive_route(loop, pos_left, frames=26, heading=(float(tan[0]), float(tan[1])))
    assert r[-1]["map_route_offset_px"] > 1.0, f"在右侧时 offset 应为正，实得 {r[-1]['map_route_offset_px']:+.2f}"
    assert l[-1]["map_route_offset_px"] < -1.0, f"在左侧时 offset 应为负，实得 {l[-1]['map_route_offset_px']:+.2f}"
    assert r[-1]["map_steer_deg"] < -8.0, f"车在右侧却没给左打方向（实得 {r[-1]['map_steer_deg']:+.1f}°）"
    assert l[-1]["map_steer_deg"] > 8.0, f"车在左侧却没给右打方向（实得 {l[-1]['map_steer_deg']:+.1f}°）"


def test_kart_pointing_off_the_track_steers_back_instead_of_into_the_wall():
    """核心回归：车头已经朝赛道外（贴墙/打滑），指令必须把车拧回路上。

    旧实现以"路线切线"为角度基准，量到的是"路面弯不弯"。车头偏 50° 时它仍然只报
    ±20° 的弯度，甚至指向墙里——这就是"左拐出跑道然后拐不回来"的机制。
    """
    import math

    loop = _make_test_loop()
    s0 = 60.0
    p0 = loop.at(s0)
    step = loop.at(s0 + 1.0) - p0
    tan = step / np.linalg.norm(step)
    right = (-float(tan[1]), float(tan[0]))
    # 车头向右偏 50°：已经指向赛道外
    a = math.radians(50.0)
    hx = float(tan[0]) * math.cos(a) - float(tan[1]) * math.sin(a)
    hy = float(tan[0]) * math.sin(a) + float(tan[1]) * math.cos(a)

    def pos(k):
        c = loop.at(s0 + 0.06 * k) + 3.0 * __import__("numpy").array(right)
        return (float(c[0]), float(c[1]))

    infos = _drive_route(loop, pos, frames=30, heading=(hx, hy))
    final = infos[-1]
    assert final["map_yaw_err_deg"] > 30.0, f"偏航角应被识别出来，实得 {final['map_yaw_err_deg']:+.1f}°"
    assert final["map_heading_src"] == "body", "应以车身实际朝向为基准，而不是路线切线"
    assert final["map_steer_deg"] < -20.0, f"车头朝赛道右侧外却仍在右打（实得 {final['map_steer_deg']:+.1f}°）"


def test_route_steer_never_jumps_more_than_18deg_in_one_frame():
    """小地图心点抖 2px 时，期望转角不允许单帧跳几十度——那是"突然左拐"的直接来源。"""
    from dataclasses import replace

    from visor.stk_driver import STKPerception

    ctrl = STKCerebellumController()
    peaks = []
    for tick in range(40):
        # 交替 ±2.5px 的横向偏差：旧实现在这里会打出 ±50° 的方向反转
        off = 2.5 if tick % 2 == 0 else -2.5
        p = STKPerception(map_detected=True, map_valid=True, map_route_valid=True,
                          map_steer_deg=off * 17.0, map_route_offset_px=off,
                          map_route_halfwidth_px=5.0, map_speed_px=3.0)
        err, _ = ctrl.compute_steer_signal(p)
        keys = ctrl.decide_keys(p, tick_idx=tick, now_mono=1.0 + tick * 0.043, allow_letter_keys=False)
        peaks.append((err, keys))
    errs = [e for e, _ in peaks]
    assert max(errs) - min(errs) < 1.2, f"合成误差摆幅过大: {max(errs)-min(errs):.2f}"


def test_route_cone_is_immune_to_minimap_dot_jitter():
    """小地图心点抖 ±2px 时，期望转角必须仍然稳。

    这是"突然左拐"的回归测试：旧实现在 `pos -> 前方4.2px` 上量角度，心点抖 2px 就
    能把指令甩到 ±50°；控制器照着打方向，车就直接冲出跑道。
    """
    import numpy as np

    from visor.games.navigation import ProjectedLoop
    from visor.stk_driver import STKMinimapNavigator

    t = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    pts = np.stack([70.0 + 52.0 * np.cos(t), 70.0 + 34.0 * np.sin(t)], axis=1).astype(np.float32)
    loop = ProjectedLoop(pts, np.full(len(pts), 5.0, np.float32), np.zeros(len(pts), np.float32),
                         (140, 140), 1.0)

    nav = STKMinimapNavigator()
    nav.reset()
    nav._projected_route = loop
    blank = np.zeros((140, 140, 3), np.uint8)
    rng = np.random.default_rng(3)
    seen: list[float] = []
    for k in range(120):
        s = 6.0 + 0.06 * k
        pos = loop.at(s) + rng.normal(0.0, 2.0, 2)
        nav._last_t_mono = 1.0 + 0.043 * k
        nav._speed_ema = 2.0
        nav._trail.append((nav._last_t_mono, float(pos[0]), float(pos[1])))
        info = nav._follow_projected_route(blank, loop, (float(pos[0]), float(pos[1])),
                                          teleported=False, backing=False)
        seen.append(float(info["map_steer_deg"]))

    jumps = [abs(b - a) for a, b in zip(seen, seen[1:], strict=False)]
    assert max(jumps) <= 18.5, f"单帧期望转角跳了 {max(jumps):.1f}°，超过斜率限制"
    settled = seen[15:]        # 前 15 帧是投影初始化过渡（首帧无历史，硬门无从约束）
    assert max(settled) - min(settled) < 40.0, f"稳态摆幅 {max(settled)-min(settled):.1f}° 仍然过大"


def test_route_projection_cannot_teleport_between_adjacent_segments():
    """投影点一帧内最多沿弧走 2.5px，否则切线会跟着乱转（=突然打死方向）。"""
    import numpy as np

    from visor.games.navigation import ProjectedLoop

    t = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    pts = np.stack([70.0 + 52.0 * np.cos(t), 70.0 + 34.0 * np.sin(t)], axis=1).astype(np.float32)
    loop = ProjectedLoop(pts, np.full(len(pts), 5.0, np.float32), np.zeros(len(pts), np.float32),
                         (140, 140), 1.0)
    prev = None
    worst = 0.0
    rng = np.random.default_rng(4)
    for k in range(200):
        s = 5.0 + 0.35 * k
        c = loop.at(s) + rng.normal(0.0, 2.5, 2)
        prog, _off, _hw = loop.locate((float(c[0]), float(c[1])), prev)
        if prev is not None:
            d = (prog - prev + loop.length * 0.5) % loop.length - loop.length * 0.5
            worst = max(worst, abs(d))
        prev = prog
    assert worst <= 2.6, f"投影单帧跳了 {worst:.2f}px，硬门失效"



def test_rejoin_committed_steering_waits_for_full_holdoff():
    from visor.stk_driver import STKPerception

    p = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True, map_steer_deg=85,
        map_rejoin_deg=85, map_speed_px=4, map_off_track_px=4,
        map_route_offset_px=6, map_route_halfwidth_px=2,
    )
    ctrl = STKCerebellumController()
    for tick in range(5):
        keys = ctrl.decide_keys(p, tick_idx=tick, now_mono=1 + tick * 0.04)
    assert "RIGHT" in keys
    ctrl._suspect_streak = 3
    ctrl._suspect_until = 1.6
    for tick, now in enumerate((1.20, 1.24, 1.28), start=5):
        assert not {"LEFT", "RIGHT"} & ctrl.decide_keys(p, tick_idx=tick, now_mono=now)
    assert "RIGHT" in ctrl.decide_keys(p, tick_idx=8, now_mono=1.32)


def test_closed_loop_only_counts_completed_laps():
    from tools.sim_closed_loop import simulate

    straight = simulate("oval", turn_rate_dps=0)
    assert straight["distance_px"] > 320
    assert straight["laps"] == 0
    following = simulate("oval", jitter=0, seconds=120)
    assert following["laps"] == 1


def test_road_obstacle_changes_keys_with_locked_minimap_and_excludes_trackside_objects():
    from dataclasses import replace
    from visor.stk_driver import STKPerception, STKRoadCorridorDetector

    p = STKPerception(map_valid=True, map_route_valid=True, map_steer_deg=-12, map_speed_px=6)
    detector = STKRoadCorridorDetector()
    for x, expected in ((90, "RIGHT"), (107, "LEFT"), (150, None)):
        frame = np.full((150, 200, 3), 145, np.uint8)
        cv2.rectangle(frame, (x, 61), (x + 6, 67), (0, 210, 255), -1)
        escape = detector.detect(frame)["obstacle_escape"]
        if expected is None:
            assert escape == 0
        else:
            keys = STKCerebellumController().decide_keys(replace(p, obstacle_escape=escape),
                                                         tick_idx=0, now_mono=1)
            assert expected in keys and "V" not in keys and "N" not in keys


def test_locked_route_drift_and_occluded_road_follow_map():
    from dataclasses import replace
    from visor.stk_driver import STKPerception

    p = STKPerception(map_valid=True, map_route_valid=True, map_route_halfwidth_px=2,
                      map_steer_deg=34, map_bend_deg=40, map_bend_hot=True, map_speed_px=6)
    ctrl = STKCerebellumController()
    assert {"V", "RIGHT"} <= ctrl.decide_keys(p, tick_idx=0, now_mono=1)
    blind = replace(p, road_view_invalid=True, road_conf=1, road_offset_mid=-1,
                    road_dir_deg=-60, obstacle_escape=-0.6)
    keys = STKCerebellumController().decide_keys(blind, tick_idx=0, now_mono=1)
    assert "RIGHT" in keys and "LEFT" not in keys and "V" not in keys
    for unsafe in (replace(p, map_predicted_edge_ratio=1.2), replace(p, map_teleported=True),
                   replace(p, map_route_offset_px=1.6)):
        assert "V" not in STKCerebellumController().decide_keys(unsafe, tick_idx=0, now_mono=1)


def test_road_observation_and_minimap_heading_reach_controller(monkeypatch):
    analyzer = STKVisionAnalyzer()
    monkeypatch.setattr(analyzer.minimap, "analyze", lambda *args, **kwargs: {
        "map_detected": True, "map_valid": True, "map_route_valid": True,
        "map_heading_src": "body", "map_yaw_err_deg": -17.5,
    })
    frame = np.full((150, 200, 3), 145, np.uint8)
    cv2.rectangle(frame, (90, 61), (96, 67), (0, 210, 255), -1)
    p = analyzer.analyze(frame, now_mono=1)
    assert p.map_heading_src == "body" and p.map_yaw_err_deg == -17.5
    assert p.obstacle_escape > 0


def test_minimap_realigns_after_hud_changes_and_keeps_track_through_occlusion():
    from visor.games.supertuxkart.route import STKTrackRoute

    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    points = np.column_stack((47 * np.cos(t), 34 * np.sin(t))).astype(np.float32)
    route = STKTrackRoute(points, np.full(len(points), 2.0, np.float32))
    def hud(cx, cy):
        im = np.zeros((179, 140, 3), np.uint8)
        cv2.polylines(im, [np.rint(points + [cx, cy]).astype(np.int32)], True, (245, 245, 245), 3)
        return im
    first = route.align(hud(61, 65))
    assert first is not None
    assert route.align(np.zeros((179, 140, 3), np.uint8), current=first) is first
    corrected = route.align(hud(79, 105), current=first)
    assert corrected is not first
    np.testing.assert_allclose(corrected.points.mean(axis=0), [79, 105], atol=2)


def test_corroborated_wall_overrides_slight_minimap_drift_into_wall():
    from dataclasses import replace
    from visor.stk_driver import STKPerception

    p = STKPerception(
        map_valid=True, map_route_valid=True, map_route_halfwidth_px=2.0,
        map_steer_deg=15.0, map_speed_px=4.0, map_route_grade=0.0,
        front_wall_risk=0.92, wall_escape_dir=-0.70, ray_front_clear=0.10,
        road_conf=0.95, road_dir_deg=-55.0,
    )
    keys = STKCerebellumController().decide_keys(p, tick_idx=0, now_mono=1.0)
    assert "LEFT" in keys and "RIGHT" not in keys
    for grade in (0.17, -0.17):
        ramp = replace(p, map_route_grade=grade, obstacle_escape=-0.6)
        ramp_keys = STKCerebellumController().decide_keys(ramp, tick_idx=0, now_mono=1.0)
        assert "LEFT" not in ramp_keys


def test_dark_shadow_or_tunnel_mouth_does_not_trigger_obstacle_dodge():
    from visor.stk_driver import STKRoadCorridorDetector

    detector = STKRoadCorridorDetector()
    frame = np.full((150, 200, 3), 165, np.uint8)
    cv2.rectangle(frame, (91, 60), (99, 76), (25, 30, 35), -1)
    assert detector.detect(frame)["obstacle_escape"] == 0.0


def test_corner_trap_progressive_backout_and_drift_latch():
    from dataclasses import replace
    from visor.stk_driver import STKPerception

    # 1. Corner trap triggers back-out even with moderate wall_risk when rays are fully blocked
    trap = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=15.0, map_speed_px=0.3, front_wall_risk=0.25,
        wall_escape_dir=-0.40, ray_front_clear=0.0, road_conf=0.9, road_dir_deg=-25.0,
    )
    ctrl = STKCerebellumController()
    ctrl.decide_keys(trap, tick_idx=0, now_mono=1.0)
    keys1 = ctrl.decide_keys(trap, tick_idx=1, now_mono=1.45)
    assert "DOWN" in keys1 and ctrl.road_state == "back-out"
    first_end = ctrl.key_deadlines["DOWN"]
    assert 0.60 <= first_end - 1.45 <= 0.75

    # Second consecutive trap within 10s uses longer back-out duration to clear deep corner pockets
    keys2 = ctrl.decide_keys(trap, tick_idx=2, now_mono=4.0)
    assert "DOWN" in keys2 and ctrl.key_deadlines["DOWN"] - 4.0 >= 1.0

    # 2. Drift latch holds V through a safe bend even if map_bend_hot flickers off, releases when bend ends
    drift_ctrl = STKCerebellumController()
    enter = STKPerception(
        map_valid=True, map_route_valid=True, map_route_halfwidth_px=2.0,
        map_steer_deg=34.0, map_bend_deg=35.0, map_bend_hot=True, map_speed_px=5.8,
    )
    assert {"V", "RIGHT"} <= drift_ctrl.decide_keys(enter, tick_idx=0, now_mono=1.0)
    mid_bend = replace(enter, map_bend_hot=False, map_bend_deg=22.0, map_speed_px=4.8)
    assert {"V", "RIGHT"} <= drift_ctrl.decide_keys(mid_bend, tick_idx=1, now_mono=1.04)
    exit_bend = replace(enter, map_bend_hot=False, map_bend_deg=8.0, map_steer_deg=8.0)
    assert "V" not in drift_ctrl.decide_keys(exit_bend, tick_idx=2, now_mono=1.08)


def test_track_profile_loads_per_track_overrides_and_defaults_universally(tmp_path):
    import json
    from visor.games.supertuxkart.profile import STKTrackProfile
    from visor.stk_driver import STKPerception

    default_prof = STKTrackProfile.load(tmp_path)
    assert default_prof.surface_steering_enabled is None
    assert default_prof.ramp_grade_threshold == 0.08
    assert default_prof.cruise_speed == 9.0

    (tmp_path / "track_profile.json").write_text(
        json.dumps({
            "surface_steering_enabled": True,
            "cruise_speed": 7.8,
            "wall_avoid_enabled": False,
        }),
        encoding="utf-8",
    )
    custom_prof = STKTrackProfile.load(tmp_path)
    ctrl = STKCerebellumController(track_profile=custom_prof)
    assert ctrl._surface_enabled() is True
    p = STKPerception(
        map_valid=True, map_route_valid=True, map_steer_deg=2.0, map_speed_px=5.0,
        front_wall_risk=0.95, wall_escape_dir=-0.8, ray_front_clear=0.05,
        road_conf=0.9, road_dir_deg=-55.0,
    )
    keys = ctrl.decide_keys(p, tick_idx=0, now_mono=1.0)
    assert "LEFT" not in keys
    assert ctrl.last_target_speed <= 7.85


def test_locked_route_applies_same_sign_sector_memory_and_early_turn_in():
    from visor.stk_driver import STKPerception

    p = STKPerception(
        map_valid=True, map_route_valid=True, map_steer_deg=18.0, map_bend_deg=10.0,
        map_speed_px=6.0, map_corner_deg=35.0, map_corner_px=5.0, map_bend_hot=True,
    )
    c_base = STKCerebellumController()
    c_base.decide_keys(p, tick_idx=0, now_mono=1.0, sector_bias=0.0, sector_throttle=1.0)
    c_mem = STKCerebellumController()
    c_mem.decide_keys(p, tick_idx=0, now_mono=1.0, sector_bias=0.30, sector_throttle=0.85)
    assert c_mem.last_steer_cmd > c_base.last_steer_cmd
    assert c_mem.last_target_speed < c_base.last_target_speed

    # Opposite-sign sector bias must never override or reverse the route direction
    c_opp = STKCerebellumController()
    c_opp.decide_keys(p, tick_idx=0, now_mono=1.0, sector_bias=-0.40, sector_throttle=1.0)
    assert c_opp.last_steer_cmd == c_base.last_steer_cmd


def test_wall_backout_prefers_locked_route_over_noisy_closeup_wall_camera():
    from visor.stk_driver import STKPerception

    # Road is LEFT (-32°), but wall-hugging camera flipped wall_escape_dir to RIGHT (+0.8).
    # While reversing (DOWN), RIGHT swings the kart nose LEFT toward the open road.
    wedged = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=-32.0, map_speed_px=0.4, front_wall_risk=1.0,
        wall_escape_dir=0.80, ray_front_clear=0.0, road_conf=1.0, road_dir_deg=60.0,
    )
    ctrl = STKCerebellumController()
    ctrl.decide_keys(wedged, tick_idx=0, now_mono=1.0)
    ctrl.decide_keys(wedged, tick_idx=1, now_mono=1.45)
    keys = ctrl.decide_keys(wedged, tick_idx=2, now_mono=1.72)
    assert keys == {"DOWN", "RIGHT"}


def test_obstacle_dodge_does_not_swerve_past_projected_outer_edge():
    from visor.stk_driver import STKPerception

    p = STKPerception(
        map_valid=True, map_route_valid=True, map_route_halfwidth_px=2.0,
        map_steer_deg=16.0, map_speed_px=7.0, map_predicted_edge_ratio=-0.95,
        obstacle_escape=-0.60,
    )
    keys = STKCerebellumController().decide_keys(p, tick_idx=0, now_mono=1.0)
    assert "LEFT" not in keys and "DOWN" in keys


def test_drift_releases_before_excessive_yaw_slip_and_edge_drift_corrects_early():
    import math
    from dataclasses import replace
    from visor.games.navigation import ProjectedLoop
    from visor.stk_driver import STKMinimapNavigator, STKPerception

    # 1. Drift drops V when yaw error reaches 24° or predicted edge reaches 0.70
    p = STKPerception(
        map_valid=True, map_route_valid=True, map_route_halfwidth_px=2.0,
        map_steer_deg=34.0, map_bend_deg=36.0, map_bend_hot=True, map_speed_px=6.0,
    )
    assert "V" in STKCerebellumController().decide_keys(p, tick_idx=0, now_mono=1.0)
    for sliding in (replace(p, map_yaw_err_deg=26.0), replace(p, map_predicted_edge_ratio=0.75)):
        assert "V" not in STKCerebellumController().decide_keys(sliding, tick_idx=0, now_mono=1.0)

    # 2. Straight-road sideways drift toward the right edge adds inward left correction before crossing
    pts = np.asarray([(float(x), 0.0) for x in range(0, 120, 2)], dtype=np.float32)
    loop = ProjectedLoop(pts, np.full(len(pts), 2.0, dtype=np.float32), np.zeros(len(pts), dtype=np.float32), (140, 140), 1.0)
    nav = STKMinimapNavigator()
    nav._heading = (math.cos(math.radians(35.0)), math.sin(math.radians(35.0)))
    nav._speed_ema = 8.0
    info = nav._follow_projected_route(loop.mask, loop, (30.0, 0.8), teleported=False, backing=False)
    assert info["map_off_track_px"] == 0.0
    assert info["map_predicted_edge_ratio"] > 0.90
    assert info["map_steer_deg"] < info["map_rejoin_deg"]


def test_speed_uses_net_motion_across_jitter_at_different_frame_rates():
    from visor.stk_driver import STKMinimapNavigator

    for hz in (20, 30, 50):
        for vx, vy in ((0, 0), (4, -3)):
            nav = STKMinimapNavigator()
            readings = []
            for i in range(hz):
                t = i / hz
                jitter = 0.22 * (-1) ** i
                nav._trail.append((t, 50 + vx * t + jitter, 30 + vy * t - jitter))
                nav._update_speed(t)
                if t > 0.4:
                    readings.append(nav._speed_ema)
            assert abs(np.mean(readings) - np.hypot(vx, vy)) < 0.9
            nav.reset_motion()
            assert nav._speed_ema == 0


def test_world_scale_normalizes_short_track_speed_and_prevents_straight_nitro_braking():
    from visor.stk_driver import STKPerception

    # 1. Short track (scale_ratio=2.5, e.g. olivermath): 14 px/s is normal 5.6 ref-speed, must not brake
    short_track = STKPerception(
        map_valid=True, map_route_valid=True, map_scale_ratio=2.5,
        map_steer_deg=6.0, map_bend_deg=8.0, map_speed_px=14.0,
    )
    keys = STKCerebellumController().decide_keys(short_track, tick_idx=0, now_mono=1.0)
    assert "UP" in keys and "DOWN" not in keys

    # 2. Clean straightaway nitro boost (12 px/s > cruise 9.0) must never self-brake
    nitro_straight = STKPerception(
        map_valid=True, map_route_valid=True, map_scale_ratio=1.0,
        map_steer_deg=2.0, map_bend_deg=2.0, map_speed_px=12.0,
    )
    keys_n = STKCerebellumController().decide_keys(nitro_straight, tick_idx=0, now_mono=1.0)
    assert "UP" in keys_n and "DOWN" not in keys_n


def test_indoor_track_ceiling_and_blue_guardrail_do_not_false_trigger_wall_or_water():
    from visor.stk_driver import STKPerception, STKRoadCorridorDetector

    # 1. Painted royal-blue guardrail beside dry road is neither sky nor water
    frame = np.full((150, 200, 3), 175, np.uint8)
    frame[76:110, 30:76] = (145, 75, 10)  # H≈105, S≈238, V≈145 royal blue rail
    rd = STKRoadCorridorDetector().detect(frame)
    assert rd["road_view_invalid"] is False
    assert rd["road_water_ratio"] < 0.10

    # 2. Indoor open hallway (no sky -> high front_wall_risk, but rays open & aligned on route)
    indoor = STKPerception(
        map_valid=True, map_route_valid=True, map_steer_deg=4.0, map_speed_px=6.5,
        front_wall_risk=0.95, ray_front_clear=0.40, road_conf=0.80,
    )
    keys = STKCerebellumController().decide_keys(indoor, tick_idx=0, now_mono=1.0)
    assert "UP" in keys and "DOWN" not in keys


def test_bundled_ghost_targets_remain_inside_route_and_ignore_reverse(tmp_path):
    from visor.games.navigation import ProjectedLoop
    from visor.games.supertuxkart.route import STKTrackRoute

    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    centres = np.column_stack((30 * np.cos(angles), 30 * np.sin(angles))).astype(np.float32)
    widths = np.full(len(centres), 3.0, dtype=np.float32)
    heights = np.zeros_like(widths)
    track = STKTrackRoute(centres, widths, heights)
    path = tmp_path / "reference.replay"
    header = "version: 4\ntrack: example\nreverse: 0\ndifficulty: 0\nmode: time-trial\nsize: 64\n"
    poses = "".join(f"{i} {x * 1.08} 0 {-y * 1.08}\n" for i, (x, y) in enumerate(centres))
    path.write_text(header + poses)
    track.reference_offsets = track._reference_line(path, "example")
    assert track.reference_offsets is not None
    loop = ProjectedLoop(centres, widths, heights, (140, 140), 1)
    for distance in (-1, 0, 17, loop.length + 1):
        shift = np.linalg.norm(track.racing_target(loop, distance) - loop.at(distance))
        assert 1 < shift <= 1.51
    path.write_text(header.replace("reverse: 0", "reverse: 1") + poses)
    assert track._reference_line(path, "example") is None
    path.write_text(header + "x")
    assert track._reference_line(path, "example") is None


def test_off_track_monitor_counts_sustained_excursions_and_summary_stays_honest():
    from visor.stk_driver import OffTrackMonitor, STKPerception, format_stk_fastest_line

    mon = OffTrackMonitor()
    on_road = STKPerception(map_detected=True, map_valid=True, map_route_valid=True, map_off_track_px=0.0)
    off_road = STKPerception(map_detected=True, map_valid=True, map_route_valid=True, map_off_track_px=1.6)

    # Single brief spike (<0.25s) must not trigger a false excursion
    assert mon.observe(off_road, 1.00) == (False, "")
    assert mon.observe(off_road, 1.15) == (False, "")
    assert mon.observe(on_road, 1.20) == (False, "")
    assert mon.events == 0

    # Sustained >=0.25s excursion outside boundary (>=0.80px) must be counted once
    assert mon.observe(off_road, 2.00) == (False, "")
    triggered, reason = mon.observe(off_road, 2.30)
    assert triggered and "冲出赛道边界" in reason
    assert mon.events == 1
    # Staying off-road does not double-count
    assert mon.observe(off_road, 2.80) == (False, "")
    assert mon.events == 1
    # Rejoining cleanly for >=0.20s resets so a second separate excursion is counted
    assert mon.observe(on_road, 3.00) == (False, "")
    assert mon.observe(on_road, 3.25) == (False, "")
    assert mon.observe(off_road, 4.00) == (False, "")
    assert mon.observe(off_road, 4.30)[0] is True
    assert mon.events == 2

    # Summary must NEVER claim zero off-track when excursions or high outside_route_pct occurred
    dirty = format_stk_fastest_line({
        "fastest_clean_round": None,
        "fastest_clean_time_s": None,
        "fastest_zero_reset_round": 1,
        "fastest_zero_reset_time_s": 107.986,
        "fastest_zero_reset_off_track": 9,
        "fastest_zero_reset_outside_pct": 31.6,
    })
    assert dirty is not None
    assert "无脱轨" not in dirty and "零冲出赛道" not in dirty
    assert "冲出赛道 9 次" in dirty and "31.6%" in dirty

    clean = format_stk_fastest_line({
        "fastest_clean_round": 2,
        "fastest_clean_time_s": 74.5,
        "fastest_zero_reset_round": 2,
        "fastest_zero_reset_time_s": 74.5,
        "fastest_zero_reset_off_track": 0,
        "fastest_zero_reset_outside_pct": 0.4,
    })
    assert clean is not None and "零冲出赛道" in clean and "74.500 秒" in clean


def test_mild_bend_suppresses_drift_while_gentle_straight_allows_nitro_and_bounds_clamp():
    from visor.stk_driver import STK_PARAM_BOUNDS, STKPerception, clamp_stk_params

    # 1. Mild bend (-18 deg, moderate speed 4.8) must NOT trigger V (drift overturn guard)
    mild = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=-18.0, map_bend_deg=-30.0,
        map_bend_hot=True, map_corner_px=2.0, map_speed_px=4.8,
    )
    keys_mild = STKCerebellumController().decide_keys(mild, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "V" not in keys_mild

    # 2. Gentle straight with tiny centering tap still fires Nitro (N), but cuts N on sharp bend
    gentle = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=13.0, map_bend_deg=10.0,
        map_curve_deg=12.0, map_speed_px=4.8, nitro_ratio=0.45,
    )
    keys_n = STKCerebellumController().decide_keys(gentle, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "UP" in keys_n and "RIGHT" in keys_n and "N" in keys_n

    sharp = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=35.0, map_bend_deg=42.0,
        map_bend_hot=True, map_corner_px=4.0, map_speed_px=5.0, nitro_ratio=0.45,
    )
    keys_sharp = STKCerebellumController().decide_keys(sharp, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "N" not in keys_sharp

    # 3. Degraded champion parameters are strictly clamped to STK_PARAM_BOUNDS
    clamped = clamp_stk_params({"deadzone": 0.1368, "steer_gain": 1.65, "kd_damp": 0.40})
    for k, (lo, hi) in STK_PARAM_BOUNDS.items():
        assert lo <= clamped[k] <= hi
    assert clamped["deadzone"] == STK_PARAM_BOUNDS["deadzone"][1]
    assert clamped["steer_gain"] == STK_PARAM_BOUNDS["steer_gain"][1]
    assert clamped["kd_damp"] == STK_PARAM_BOUNDS["kd_damp"][0]


def test_tactical_line_cuts_apex_dodges_bananas_and_sweeps_nitro(tmp_path):
    from visor.games.navigation import ProjectedLoop
    from visor.games.supertuxkart.route import STKTrackRoute

    angles = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    radius = 60.0
    centres = np.column_stack((radius * np.cos(angles), radius * np.sin(angles))).astype(np.float32)
    widths = np.full(len(centres), 5.0, dtype=np.float32)
    heights = np.zeros_like(widths)
    track = STKTrackRoute(centres, widths, heights)

    # Place a dead-center banana at index 20 and an on-road small-nitro at index 50 (lat=+0.40*hw)
    bx, by = float(centres[20, 0]), float(centres[20, 1])
    nx, ny = float(centres[50, 0]), float(centres[50, 1])
    tang50 = centres[51] - centres[49]
    norm50 = np.array([-tang50[1], tang50[0]]) / max(1e-6, float(np.linalg.norm(tang50)))
    nx_off, ny_off = nx + 0.40 * 5.0 * float(norm50[0]), ny + 0.40 * 5.0 * float(norm50[1])
    scene = (
        "<scene>\n"
        f'  <banana x="{bx:.2f}" y="0.0" z="{-by:.2f}"/>\n'
        f'  <small-nitro x="{nx_off:.2f}" y="0.0" z="{-ny_off:.2f}"/>\n'
        "</scene>\n"
    )
    (tmp_path / "scene.xml").write_text(scene, encoding="utf-8")

    offsets = track._build_tactical_line(tmp_path)
    assert offsets is not None and len(offsets) == len(centres)
    assert float(np.max(np.abs(offsets))) <= 0.54
    # Banana at index 20 is dead center (0.0); tactical line must shift away >= 0.30*hw
    # and hold the avoidance plateau forward (+2..+3 quads) so pure-pursuit lookahead clears it
    assert abs(float(offsets[20])) >= 0.30
    assert abs(float(offsets[22])) >= 0.30 and offsets[20] * offsets[22] > 0
    # Nitro at index 50 is at +0.40*hw; tactical line must pull positively toward it
    assert float(offsets[50]) >= 0.25

    track.tactical_offsets = offsets
    loop = ProjectedLoop(centres, widths, heights, (140, 140), 1.0)
    target = track.tactical_target(loop, float(loop.arc[20]))
    assert float(np.linalg.norm(target - loop.at(float(loop.arc[20])))) >= 1.2


def test_time_trial_does_not_learn_from_absent_bonus_boxes(tmp_path):
    from visor.games.supertuxkart.route import STKTrackRoute

    angles = np.arange(120) * (2 * np.pi / 120)
    centers = np.column_stack((100 * np.cos(angles), 100 * np.sin(angles)))
    route = STKTrackRoute(centers, np.full(120, 5.0))
    (tmp_path / "scene.xml").write_text('<scene><item x="97" z="0"/></scene>')
    normal = route._build_tactical_line(tmp_path)
    assert normal[0] > 0.45
    route.bonus_boxes_available = False
    time_trial = route._build_tactical_line(tmp_path)
    assert route.scene_items == []
    assert abs(time_trial[0]) < 0.2


def test_nitro_fires_with_speed_headroom_and_straight_edge_keeps_throttle():
    from visor.stk_driver import STKPerception

    # 1. Even when preview v_cap is ~6.5, speed_norm=4.6 has >=0.8 headroom -> N fires on gentle curve
    ctrl = STKCerebellumController()
    p = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=8.0, map_bend_deg=14.0,
        map_curve_deg=16.0, map_bend_hot=True, map_corner_px=6.0,
        map_speed_px=4.6, nitro_ratio=0.30,
    )
    keys = ctrl.decide_keys(p, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "UP" in keys and "N" in keys

    # 2. High-speed straightaway with mild predicted edge ratio must NOT drop UP throttle
    p_str = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_heading_src="body", map_route_halfwidth_px=2.2,
        map_route_offset_px=1.2, map_predicted_edge_ratio=0.95,
        map_steer_deg=-15.0, map_bend_deg=4.0, map_speed_px=6.2,
    )
    keys_str = STKCerebellumController().decide_keys(p_str, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "UP" in keys_str

    # 3. High-speed entry into a corner mouth cuts Nitro so kart doesn't run wide onto road edge
    p_mouth = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=-15.0, map_bend_deg=-20.0,
        map_bend_hot=True, map_corner_px=5.0, map_speed_px=5.8, nitro_ratio=0.45,
    )
    keys_mouth = STKCerebellumController().decide_keys(p_mouth, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "N" not in keys_mouth

    # 4. Opposite visual obstacle_escape must not override an active locked-route turn (>=16 deg)
    p_conf = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=-22.0, map_speed_px=4.8,
        obstacle_escape=0.60,
    )
    keys_conf = STKCerebellumController().decide_keys(p_conf, tick_idx=0, now_mono=1.0, allow_letter_keys=False)
    assert "LEFT" in keys_conf and "RIGHT" not in keys_conf


def test_mastered_sector_relaxes_throttle_and_tunnel_ceiling_keeps_up_and_nitro(tmp_path):
    from visor.stk_brain import SectorLesson, TrackPainMemoryLearner
    from visor.stk_driver import STKPerception

    # 1. Mastered sector (clean_passes >= 6) relaxes stale throttle_ratio back to 1.0
    learner = TrackPainMemoryLearner(store_path=tmp_path / "learned_sectors.json")
    learner.lessons[0] = SectorLesson(
        sector=0, steer_bias=-0.20, throttle_ratio=0.84, confidence=0.95, clean_passes=6,
    )
    recalled = learner.recall_for_lap(1.0)
    assert recalled is not None and recalled.throttle_ratio == 1.0

    # 2. Tunnel turn ceiling (high front_wall_risk=1.0, open rays, on-route) must NOT brake
    p_tun_turn = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=-35.0, map_speed_px=4.8,
        front_wall_risk=1.0, ray_front_clear=0.45, road_conf=0.80,
    )
    keys_turn = STKCerebellumController().decide_keys(p_tun_turn, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "UP" in keys_turn and "DOWN" not in keys_turn

    # 3. Tunnel straight ceiling (front_wall_risk=0.85, open rays, aligned) still allows Nitro
    p_tun_str = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=4.0, map_bend_deg=5.0,
        map_curve_deg=6.0, map_speed_px=4.8, nitro_ratio=0.40,
        front_wall_risk=0.85, ray_front_clear=0.50, road_conf=0.80,
    )
    keys_tun_n = STKCerebellumController().decide_keys(p_tun_str, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "UP" in keys_tun_n and "N" in keys_tun_n

    # 4. High-speed zipper/nitro burst on straightaway (speed=9.5, steer=10 deg) keeps UP pinned
    p_zip = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=10.0, map_bend_deg=4.0,
        map_speed_px=9.5,
    )
    keys_zip = STKCerebellumController().decide_keys(p_zip, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "UP" in keys_zip and "DOWN" not in keys_zip





def test_obstacle_pair_uses_middle_only_when_kart_fits():
    from visor.stk_driver import STKPerception, STKRoadCorridorDetector

    for xs, expected in [((90, 107), "middle"), ((93, 101), "blocked")]:
        frame = np.full((150, 200, 3), 145, np.uint8)
        for x in xs:
            cv2.rectangle(frame, (x, 61), (x + 6, 67), (0, 210, 255), -1)
        detected = STKRoadCorridorDetector().detect(frame)
        assert detected["obstacle_passage"] == expected
        p = STKPerception(map_detected=True, map_valid=True, map_route_valid=True,
                          map_speed_px=8, map_route_halfwidth_px=2, nitro_ratio=0.5,
                          obstacle_passage=expected, obstacle_escape=detected["obstacle_escape"])
        ctrl = STKCerebellumController()
        keys = ctrl.decide_keys(p, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
        assert not {"V", "N", "SPACE"} & keys
        assert abs(ctrl.last_steer_cmd) < 0.24
        if expected == "blocked":
            assert "DOWN" in keys and "UP" not in keys


def test_boost_window_reserves_braking_room_and_respects_per_track_setting():
    from dataclasses import replace
    from visor.games.supertuxkart.profile import STKTrackProfile
    from visor.stk_driver import STKPerception

    p = STKPerception(map_detected=True, map_valid=True, map_route_valid=True,
                      map_speed_px=6, map_route_halfwidth_px=2, nitro_ratio=0.5)
    def boost(distance, seconds=1.4, speed=6):
        ctrl = STKCerebellumController(track_profile=STKTrackProfile.from_dict({"boost_lookahead_s": seconds}))
        keys = ctrl.decide_keys(replace(p, boost_clear_px=distance, map_speed_px=speed),
                                tick_idx=0, now_mono=1.0, allow_letter_keys=True)
        return "N" in keys

    assert boost(26)
    assert not boost(10)
    assert not boost(26, seconds=3.0)
    assert not boost(26, speed=9)


def test_tactical_line_passes_between_bananas_across_lap_boundary(tmp_path):
    from visor.games.supertuxkart.route import STKTrackRoute

    angles = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    centers = np.column_stack((50 * np.cos(angles), 50 * np.sin(angles)))
    route = STKTrackRoute(centers, np.full(120, 5.0))
    scene = []
    for idx, lateral in [(119, -0.35), (0, 0.65)]:
        x, y = centers[idx] * (1 - lateral * 5 / 50)
        scene.append(f'<banana x="{x}" z="{-y}" />')
    (tmp_path / "scene.xml").write_text("<scene>" + "".join(scene) + "</scene>")
    offsets = route._build_tactical_line(tmp_path)
    assert route.banana_indices == (0, 119)
    assert np.allclose(offsets[[119, 0, 1]], 0.15, atol=0.01)

def test_boost_map_sees_hazard_beyond_normal_corner_preview():
    from visor.games.navigation import ProjectedLoop
    from visor.games.supertuxkart.route import STKTrackRoute
    from visor.stk_driver import STKMinimapNavigator

    points = np.array([(x, 10) for x in range(10, 111, 2)] + [(110, 60), (10, 60)], np.float32)
    widths = np.full(len(points), 2.0, np.float32)
    track = STKTrackRoute(points, widths)
    loop = ProjectedLoop(points, widths, np.zeros_like(widths), (140, 140), 1.0)
    def clearance():
        nav = STKMinimapNavigator(track)
        return nav._follow_projected_route(loop.mask, loop, (50.0, 10.0),
                                           teleported=False, backing=False)["boost_clear_px"]

    assert 20 < clearance() < 65
    track.banana_indices = (35,)  # x=80, on the straight before the turn at x=110
    assert abs(clearance() - 30) < 0.1


def test_separated_sandtrack_banana_rows_keep_independent_clearances(tmp_path):
    from visor.games.supertuxkart.route import STKTrackRoute

    # Sandtrack has three-wide rows at 14.5% and 58%. The forward seam gap
    # exceeds half a lap, so the signed shortest displacement has the wrong sign.
    angles = np.arange(200) * (2 * np.pi / 200)
    centers = np.column_stack((100 * np.cos(angles), 100 * np.sin(angles)))
    halfwidth = 4.5
    track = STKTrackRoute(centers, np.full(len(centers), halfwidth))
    rows = [(29, [-0.82, 0.10, 0.81]), (116, [-0.76, 0.0, 0.93])]
    scene = []
    for index, row in rows:
        for lat in row:
            x, y = centers[index] * (1 - lat * halfwidth / 100)
            scene.append(f'<banana x="{x}" z="{-y}" />')
    (tmp_path / "scene.xml").write_text("<scene>" + "".join(scene) + "</scene>")
    line = track._build_tactical_line(tmp_path)
    for index, row in rows:
        assert min(abs(line[index] - lat) * halfwidth for lat in row) >= 1.9
    assert line[29] < 0 < line[116]


def test_camera_keeps_close_banana_pair_when_one_peel_outgrows_single_blob_filter():
    from visor.stk_driver import STKRoadCorridorDetector

    # Bounding boxes and colors sampled from the approach to sandtrack's first row.
    frame = np.full((150, 200, 3), (130, 197, 214), np.uint8)
    for x in (73, 130):
        points = np.array([(x, 77), (x+10, 69), (x+12, 60), (x+15, 70), (x+26, 77),
                           (x+14, 74), (x+9, 75)], np.int32)
        cv2.fillPoly(frame, [points], (30, 125, 145))
    detection = STKRoadCorridorDetector().detect(frame, mapped_banana=True)
    assert detection["obstacle_passage"] == "mapped-middle"
    assert 0.45 < detection["obstacle_escape"] <= 0.65


def test_mapped_gap_releases_steering_as_kart_lines_up():
    from dataclasses import replace
    from visor.stk_driver import STKPerception

    ctrl = STKCerebellumController()
    p = STKPerception(map_route_valid=True, map_valid=True, map_route_halfwidth_px=2,
                      map_speed_px=5.0, map_banana_near=True,
                      obstacle_passage="mapped-middle", obstacle_escape=0.55)
    ctrl.decide_keys(p, tick_idx=0, now_mono=1)
    for i, error in enumerate((0.42, 0.28, 0.12), start=1):
        ctrl.decide_keys(replace(p, obstacle_escape=error), tick_idx=i, now_mono=1+i*0.04)
    assert ctrl.last_pd_cmd < ctrl.last_steer_cmd
    assert ctrl.last_target_speed <= 4.8


def test_camera_stays_with_map_selected_opening_on_three_banana_row():
    from visor.stk_driver import STKRoadCorridorDetector

    frame = np.full((150, 200, 3), 145, np.uint8)
    for x in (74, 97, 120):
        cv2.rectangle(frame, (x, 61), (x + 6, 69), (0, 210, 255), -1)
    detector = STKRoadCorridorDetector()
    left = detector.detect(frame, mapped_banana=True, row_hint=(0, 3))
    right = detector.detect(frame, mapped_banana=True, row_hint=(1, 3))
    assert left["obstacle_escape"] < 0 < right["obstacle_escape"]
    assert left["obstacle_passage"] == right["obstacle_passage"] == "mapped-middle"


def test_open_bend_wall_score_does_not_lengthen_small_steering_taps():
    from dataclasses import replace
    from visor.stk_driver import STKPerception

    bend = STKPerception(map_valid=True, map_route_valid=True, map_route_halfwidth_px=2,
                         map_steer_deg=16, map_bend_deg=18, map_speed_px=6,
                         road_conf=0.8, ray_front_clear=0.6)
    for sign, key in ((1, "RIGHT"), (-1, "LEFT")):
        holds = []
        for risk, clearance in ((0.1, 0.6), (0.95, 0.6), (0.95, 0.10)):
            p = replace(bend, map_steer_deg=16 * sign, map_bend_deg=18 * sign,
                        front_wall_risk=risk, ray_front_clear=clearance)
            ctrl = STKCerebellumController()
            ctrl._angle_ema = p.map_steer_deg
            assert key in ctrl.decide_keys(p, tick_idx=1, now_mono=1.0)
            holds.append(ctrl.key_deadlines[key] - 1.0)
        assert holds[0] == holds[1] < holds[2]


def test_confirmed_corner_releases_throttle_before_large_steering_error():
    from dataclasses import replace
    from visor.stk_driver import STKPerception

    entry = STKPerception(map_valid=True, map_route_valid=True, map_route_halfwidth_px=2,
                          map_bend_hot=True, map_corner_px=4, map_corner_deg=38,
                          map_bend_deg=32, map_steer_deg=8.6, map_speed_px=6.8)
    for perception, expect_throttle in (
        (entry, False),
        (replace(entry, map_corner_px=16), True),
        (replace(entry, map_speed_px=6.0), True),
    ):
        controller = STKCerebellumController()
        keys = controller.decide_keys(perception, tick_idx=0, now_mono=1.0)
        assert ("UP" in keys) == expect_throttle
        assert "DOWN" not in keys


def test_centered_straight_releases_instead_of_countersteering(monkeypatch):
    from dataclasses import replace
    from visor.stk_driver import STKPerception

    p = STKPerception(map_valid=True, map_route_valid=True, map_route_halfwidth_px=2,
                      map_speed_px=6, map_steer_deg=4)
    ctrl = STKCerebellumController({"deadzone": 0.07})
    signal = 0.20
    monkeypatch.setattr(ctrl, "compute_steer_signal", lambda *args, **kwargs: (signal, 4.0))
    keys = ctrl.decide_keys(p, tick_idx=0, now_mono=1.0)
    assert "RIGHT" in keys and ctrl.key_deadlines["RIGHT"] <= 1.031
    signal = 0.115
    keys = ctrl.decide_keys(p, tick_idx=1, now_mono=1.035)
    assert "LEFT" not in keys and ctrl.last_pd_cmd >= 0
    for tick, signal in enumerate((0.08, -0.08, 0.08, -0.08), start=2):
        keys = ctrl.decide_keys(p, tick_idx=tick, now_mono=1.0 + tick * 0.04)
        assert not keys & {"RIGHT", "LEFT"}
    signal = -0.6
    keys = ctrl.decide_keys(replace(p, obstacle_escape=-0.6, obstacle_passage="side"),
                            tick_idx=6, now_mono=1.24)
    assert "LEFT" in keys


def test_straightaway_ignores_visual_corridor_spikes_and_damps_tunnel_noise():
    from visor.stk_driver import STKPerception

    # 1. Tiny 2 deg straightaway error with noisy OpenCV road_dir=+36 deg must NOT get +10 deg visual boost
    ctrl = STKCerebellumController({"deadzone": 0.075})
    p_str = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=2.0, map_bend_deg=2.0,
        map_curve_deg=2.0, map_speed_px=5.0,
        road_conf=0.85, road_dir_deg=36.0, road_offset_mid=0.45,
    )
    err, _ = ctrl.compute_steer_signal(p_str)
    assert abs(err) < 0.05
    keys = ctrl.decide_keys(p_str, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert not (keys & {"LEFT", "RIGHT"})

    # 2. Tunnel straight (high ceiling front_wall_risk=0.85, open rays) still activates trim_straight:
    #    1-frame error jump (-0.01 -> -0.14) must not be amplified 4x by D-term, and micro-tap <= 24ms.
    ctrl_t = STKCerebellumController({"deadzone": 0.07})
    p_tun0 = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=-1.0, map_bend_deg=1.0,
        map_curve_deg=1.0, map_speed_px=5.0,
        front_wall_risk=0.85, ray_front_clear=0.50, road_conf=0.75,
    )
    ctrl_t.decide_keys(p_tun0, tick_idx=0, now_mono=1.00, allow_letter_keys=True)
    p_tun1 = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=-9.0, map_bend_deg=1.0,
        map_curve_deg=1.0, map_speed_px=5.0,
        front_wall_risk=0.85, ray_front_clear=0.50, road_conf=0.75,
    )
    # Warm slightly so angle_ema crosses deadzone while staying in micro-trim range
    ctrl_t._angle_ema = -8.5
    keys_t = ctrl_t.decide_keys(p_tun1, tick_idx=1, now_mono=1.04, allow_letter_keys=True)
    assert abs(ctrl_t.last_pd_cmd) <= 0.20
    if "LEFT" in keys_t:
        assert ctrl_t.key_deadlines["LEFT"] - 1.04 <= 0.025


def test_mapped_banana_row_ignores_single_bananas_far_rows_and_preserves_edge_guard():
    from visor.games.navigation import ProjectedLoop
    from visor.games.supertuxkart.route import STKTrackRoute
    from visor.stk_driver import STKMinimapNavigator, STKPerception, STKRoadCorridorDetector

    # 1. map_banana_near is False for staggered single bananas (no row_hint) and rows > 6.5px away
    points = np.array([(x, 10) for x in range(10, 111, 2)] + [(110, 60), (10, 60)], np.float32)
    widths = np.full(len(points), 2.0, np.float32)
    track = STKTrackRoute(points, widths)
    loop = ProjectedLoop(points, widths, np.zeros_like(widths), (140, 140), 1.0)
    track.banana_indices = (25,)  # x=60 (10px ahead of x=50)
    nav = STKMinimapNavigator(track)
    info_single = nav._follow_projected_route(loop.mask, loop, (55.0, 10.0), teleported=False, backing=False)
    assert info_single["map_banana_near"] is False

    track.banana_gaps[25] = (0, 3)
    info_far = STKMinimapNavigator(track)._follow_projected_route(loop.mask, loop, (51.0, 10.0), teleported=False, backing=False)
    assert info_far["map_banana_near"] is False  # 9px > 6.5px
    info_near = STKMinimapNavigator(track)._follow_projected_route(loop.mask, loop, (55.0, 10.0), teleported=False, backing=False)
    assert info_near["map_banana_near"] is True  # 5px <= 6.5px

    # 2. Roadside yellow blobs far off-center (x ~ 30..65 -> center=48) must NOT trigger mapped-middle
    frame = np.full((150, 200, 3), 145, np.uint8)
    for x in (30, 56):
        cv2.rectangle(frame, (x, 62), (x + 6, 70), (0, 210, 255), -1)
    det = STKRoadCorridorDetector().detect(frame, mapped_banana=True)
    assert det["obstacle_passage"] != "mapped-middle"

    # 3. Mid-corner outer-edge approach must NOT let mapped-middle suppress committed LEFT steering
    ctrl = STKCerebellumController()
    p_corner = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=-28.0, map_bend_deg=-26.0,
        map_speed_px=5.0, map_predicted_edge_ratio=1.20,
        map_banana_near=True, obstacle_passage="mapped-middle", obstacle_escape=-0.65,
    )
    ctrl._angle_ema = -28.0
    keys = ctrl.decide_keys(p_corner, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "LEFT" in keys and ctrl.key_deadlines["LEFT"] - 1.0 >= 0.08


def test_indoor_hairpin_high_wall_risk_on_open_route_does_not_false_block_or_brake():
    from visor.stk_driver import STKPerception

    ctrl = STKCerebellumController()
    # Indoor classroom hairpin: no sky -> front_wall_risk=0.75, ray_front_clear=0.18,
    # high scale_ratio=2.83 (olivermath), but aligned on verified route with open road_conf=0.80.
    p = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_scale_ratio=2.83, map_route_halfwidth_px=6.0,
        map_off_track_px=0.5,  # normalized off_norm = 0.18 <= 0.35
        map_steer_deg=-55.0, map_bend_deg=-48.0,
        map_speed_px=12.0,  # speed_norm = 4.24
        front_wall_risk=0.75, ray_front_clear=0.18, road_conf=0.80,
    )
    keys = ctrl.decide_keys(p, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert ctrl.road_state == "on-road"
    assert "DOWN" not in keys and "UP" in keys
    # Even when momentarily slow at launch on indoor open floor, must not false-trigger blocked/back-out
    p_launch = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_scale_ratio=2.83, map_route_halfwidth_px=6.0,
        map_off_track_px=0.0, map_steer_deg=5.0, map_speed_px=2.0,
        front_wall_risk=0.72, ray_front_clear=0.18, road_conf=0.80,
    )
    ctrl2 = STKCerebellumController()
    for i in range(4):
        keys2 = ctrl2.decide_keys(p_launch, tick_idx=i, now_mono=1.0 + i * 0.25)
    assert ctrl2.road_state == "on-road" and "DOWN" not in keys2 and "UP" in keys2


def test_indoor_open_road_wall_escape_does_not_hijack_steering_and_red_dot_ignores_start_bar():
    from visor.games.navigation import ProjectedLoop
    from visor.stk_driver import STKMinimapNavigator, STKPerception

    # 1. Indoor open road (road_conf=1.0, ray_front_clear=0.20, map_steer=+1.7°) must NOT let
    # sky-absent wall_escape_dir=+0.96 hijack steering full-right or slam target_speed to 3.6.
    ctrl = STKCerebellumController()
    p = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_scale_ratio=2.83, map_route_halfwidth_px=6.0, map_off_track_px=0.0,
        map_steer_deg=1.7, map_speed_px=12.0,
        front_wall_risk=0.80, wall_escape_dir=0.96, ray_front_clear=0.20,
        road_conf=1.0, road_dir_deg=10.0,
    )
    keys = ctrl.decide_keys(p, tick_idx=0, now_mono=1.0)
    assert abs(ctrl.last_steer_cmd) < 0.20
    assert ctrl.last_target_speed >= 7.0 and "UP" in keys and "RIGHT" not in keys

    # 2. Minimap red-dot detector must ignore the thin red start/finish bar at route.points[0]
    # when the kart was last seen across the map.
    pts = np.array([(66.0, 118.0), (100.0, 118.0), (100.0, 70.0), (66.0, 70.0)], dtype=np.float32)
    loop = ProjectedLoop(pts, np.full(4, 5.0, np.float32), np.zeros(4, np.float32), (160, 140), 0.9)
    nav = STKMinimapNavigator()
    nav._projected_route = loop
    nav._last_pos = (100.0, 70.0)
    mm = np.full((160, 140, 3), 180, dtype=np.uint8)
    # Draw only a 10x4 thin red start/finish bar at (66, 118) — player dot momentarily occluded
    cv2.rectangle(mm, (61, 116), (71, 120), (0, 0, 235), -1)
    hsv = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)
    assert nav._detect_player_red_dot(hsv, loop.mask) is None

    # 3. Off-road distant pink/red lighting glare (>22px away and off the track ribbon) must also be ignored
    mm_glare = np.full((160, 140, 3), 180, dtype=np.uint8)
    cv2.circle(mm_glare, (20, 25), 9, (120, 40, 240), -1)  # pink glare far off the loop
    hsv_glare = cv2.cvtColor(mm_glare, cv2.COLOR_BGR2HSV)
    assert nav._detect_player_red_dot(hsv_glare, loop.mask) is None


def test_blue_snow_road_self_calibrates_on_verified_center_and_never_stalls_throttle():
    from visor.stk_driver import STKPerception, STKVisionAnalyzer

    # Synthesize a nighttime moonlit blue snow road (BGR ~ (145, 95, 55) -> H~109, S~158, V~145)
    frame = np.full((240, 320, 3), (145, 95, 55), dtype=np.uint8)
    # Brighter snow corridor in center + darker snowbanks on edges
    frame[95:240, 110:210] = (170, 130, 95)
    frame[95:240, :70] = (95, 60, 35)
    frame[95:240, 250:] = (95, 60, 35)

    vis = STKVisionAnalyzer()
    vis.minimap.analyze = lambda *a, **kw: {
        "map_detected": True, "map_valid": True, "map_route_valid": True,
        "map_off_track_px": 0.0, "map_scale_ratio": 1.8, "map_speed_px": 0.0,
        "map_steer_deg": 2.0, "map_teleported": False, "map_wrong_way": False,
    }
    p0 = vis.analyze(frame, now_mono=1.0)
    assert p0.road_view_invalid is True  # first frame detects raw blue water

    # Second verified-center frame self-calibrates cool/blue road surface -> clears false water/lost-view
    p1 = vis.analyze(frame, now_mono=1.04)
    assert vis._blue_road_surface is True
    assert p1.road_view_invalid is False
    assert p1.road_water_ratio == 0.0
    assert p1.road_conf >= 0.25
    assert "UP" in STKCerebellumController().decide_keys(p1, tick_idx=1, now_mono=1.04)


def test_wrong_way_preserves_body_heading_and_tunnel_or_shoulder_controls_hold():
    from visor.games.navigation import ProjectedLoop
    from visor.stk_driver import STKMinimapNavigator, STKPerception

    # 1. Driving steadily backwards along a straight must keep body heading (not reset to 0 deg tangent!)
    pts = np.array([(10.0, 50.0), (110.0, 50.0), (110.0, 90.0), (10.0, 90.0)], dtype=np.float32)
    loop = ProjectedLoop(pts, np.full(4, 3.0, np.float32), np.zeros(4, np.float32), (140, 140), 1.0, scale=0.31)
    nav = STKMinimapNavigator()
    nav._projected_route = loop
    mm = np.zeros((140, 140, 3), dtype=np.uint8)
    info = {}
    for k in range(25):
        t = 1.0 + k * 0.04
        pos = (80.0 - k * 0.35, 50.0)  # moving LEFT (-x) along a RIGHT (+x) track segment
        nav._last_pos = pos
        nav._last_t_mono = t
        nav._trail.append((t, pos[0], pos[1]))
        nav._update_speed(t)
        nav._update_heading(t, pos[0], pos[1], 0.35, teleported=False)
        info = nav._follow_projected_route(mm, loop, pos, teleported=False, backing=False)
    assert info["map_wrong_way"] is True
    assert info["map_heading_src"] == "body"
    assert abs(info["map_yaw_err_deg"]) >= 140.0
    assert abs(info["map_steer_deg"]) >= 90.0

    # 2. Dark tunnel straight (low road_conf=0.25, high ceiling wall=0.90, open rays=0.25, fast & centered)
    # must NOT let wall_escape_dir=-0.98 slam full-left into tunnel pillars.
    ctrl = STKCerebellumController()
    p_tun = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_scale_ratio=1.8, map_route_halfwidth_px=3.5, map_off_track_px=0.0,
        map_steer_deg=-2.5, map_speed_px=12.0,
        front_wall_risk=0.90, wall_escape_dir=-0.98, ray_front_clear=0.25,
        road_conf=0.25, road_dir_deg=-60.0,
    )
    keys_tun = ctrl.decide_keys(p_tun, tick_idx=0, now_mono=1.0)
    assert abs(ctrl.last_steer_cmd) < 0.20 and "UP" in keys_tun and "LEFT" not in keys_tun

    # 3. Sustained corner (map_steer_deg=+34°, err=+0.45) must hold committed RIGHT steering
    ctrl2 = STKCerebellumController()
    p_bend = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_scale_ratio=1.8, map_route_halfwidth_px=3.5, map_off_track_px=0.0,
        map_steer_deg=34.0, map_bend_deg=26.0, map_speed_px=9.0, road_conf=0.80,
    )
    ctrl2._angle_ema = 34.0
    keys_bend = ctrl2.decide_keys(p_bend, tick_idx=0, now_mono=1.0)
    assert "RIGHT" in keys_bend and ctrl2.key_deadlines["RIGHT"] - 1.0 >= 0.08


def test_corner_exit_and_mild_bend_suppress_oversteer_and_wall_hijack():
    from visor.stk_driver import STKPerception

    # 1. Derivative spike on a 7-deg mild steer flip must NOT blow up into an 80-100ms full-lock tap
    ctrl = STKCerebellumController()
    p_pos = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_scale_ratio=1.5, map_route_halfwidth_px=3.0, map_off_track_px=0.0,
        map_steer_deg=5.0, map_speed_px=9.0, front_wall_risk=0.70, road_conf=0.50,
    )
    ctrl.decide_keys(p_pos, tick_idx=0, now_mono=1.00)
    p_neg = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_scale_ratio=1.5, map_route_halfwidth_px=3.0, map_off_track_px=0.0,
        map_steer_deg=-7.5, map_speed_px=9.0, front_wall_risk=0.70, road_conf=0.50,
    )
    keys = ctrl.decide_keys(p_neg, tick_idx=1, now_mono=1.04)
    assert abs(ctrl.last_pd_cmd) < 0.20
    if "LEFT" in keys:
        assert ctrl.key_deadlines["LEFT"] - 1.04 <= 0.045

    # 2. Exiting a committed corner hold on-road must pause briefly instead of stacking an extra tap on the same frame
    ctrl_exit = STKCerebellumController()
    p_in = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_scale_ratio=1.5, map_route_halfwidth_px=3.0, map_off_track_px=0.0,
        map_steer_deg=-42.0, map_bend_deg=-35.0, map_speed_px=9.0, road_conf=0.60,
    )
    ctrl_exit._angle_ema = -42.0
    k_in = ctrl_exit.decide_keys(p_in, tick_idx=0, now_mono=2.00)
    assert "LEFT" in k_in and ctrl_exit._committed_steer is True
    # Heading straightens rapidly (-42 -> -18 deg): committed ends and must NOT fire a same-frame extra LEFT tap
    p_out = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_scale_ratio=1.5, map_route_halfwidth_px=3.0, map_off_track_px=0.0,
        map_steer_deg=-18.0, map_bend_deg=-10.0, map_speed_px=9.0, road_conf=0.60,
    )
    ctrl_exit._angle_ema = -18.0
    k_out = ctrl_exit.decide_keys(p_out, tick_idx=1, now_mono=2.04)
    assert ctrl_exit._committed_steer is False
    assert "LEFT" not in k_out and ctrl_exit._release_until_t > 2.04

    # 3. High-speed centered -16 deg left bend must NOT let dark snowbank wall_escape_dir=+0.94 slam RIGHT
    ctrl_wall = STKCerebellumController()
    p_snow = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_scale_ratio=1.5, map_route_halfwidth_px=3.0, map_off_track_px=0.0,
        map_steer_deg=-16.4, map_bend_deg=-14.0, map_speed_px=9.9,
        front_wall_risk=0.85, wall_escape_dir=0.94, ray_front_clear=0.09,
        road_conf=0.45, road_dir_deg=40.0,
    )
    ctrl_wall._angle_ema = -16.4
    k_snow = ctrl_wall.decide_keys(p_snow, tick_idx=0, now_mono=3.00)
    assert ctrl_wall.last_steer_cmd < 0.0 and "RIGHT" not in k_snow


def test_tactical_line_clears_center_banana_and_collects_side_big_nitro(tmp_path):
    from visor.games.supertuxkart.route import STKTrackRoute

    # Straight-ish circular track (width=5.7m like snowmountain): center banana with small-nitro left (-0.69) and big-nitro right (+0.70)
    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    radius = 180.0
    centers = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))
    halfwidth = 5.7
    route = STKTrackRoute(centers, np.full(len(centers), halfwidth))
    idx = 45
    scene_parts = []
    for tag, lat in (("banana", -0.02), ("small-nitro", -0.69), ("big-nitro", 0.70)):
        x, y = centers[idx] * (1.0 - lat * halfwidth / radius)
        scene_parts.append(f'<{tag} x="{x}" z="{-y}" />')
    (tmp_path / "scene.xml").write_text("<scene>" + "".join(scene_parts) + "</scene>", encoding="utf-8")
    offsets = route._build_tactical_line(tmp_path)
    assert offsets is not None
    # Must clear center banana by >= 2.4m AND align within pickup radius (<= 1.0m) of big-nitro at +0.70!
    assert abs(float(offsets[idx]) - (-0.02)) * halfwidth >= 2.4
    assert abs(float(offsets[idx]) - 0.70) * halfwidth <= 1.0
    # Pure-pursuit hold_fwd=22m must keep aiming on the pickup side ahead of the canister
    assert float(offsets[(idx + 2) % len(centers)]) > 0.50


def test_tightening_hairpin_never_triggers_false_suspect_or_kills_committed_steering():
    from visor.stk_driver import STKPerception

    ctrl = STKCerebellumController()
    # Simulate entering a tightening right-hand hairpin (26 -> 48 -> 66 -> 78 deg) on-road
    for step, (md, bend) in enumerate([(26.0, 24.0), (48.0, 38.0), (66.0, 48.0), (78.0, 52.0)]):
        t = 10.0 + step * 0.16
        p = STKPerception(
            map_detected=True, map_valid=True, map_route_valid=True,
            map_scale_ratio=1.8, map_route_halfwidth_px=3.5, map_off_track_px=0.0,
            map_steer_deg=md, map_bend_deg=bend, map_speed_px=10.0,
            map_predicted_edge_ratio=-0.75, road_conf=0.60,
        )
        ctrl._angle_ema = md
        keys = ctrl.decide_keys(p, tick_idx=step, now_mono=t)
        assert "RIGHT" in keys
        if md >= 48.0:
            assert ctrl._committed_steer is True
            assert ctrl.key_deadlines["RIGHT"] - t >= 0.08
    assert ctrl.action_stats["suspect"] == 0


def test_near_miss_neutral_cannot_erase_banana_avoidance_and_dynamics_self_gates(tmp_path):
    from visor.games.dynamics import ActuatorDynamicsModel
    from visor.games.effects import ObjectEffectLearner
    from visor.games.supertuxkart.route import STKTrackRoute

    # 1. Repeated neutral near-misses (0.0 effect) must NOT erase default banana avoidance
    fx = ObjectEffectLearner(tmp_path / "fx.json")
    for i in range(6):
        fx.observe_contact(now=float(i), key="entity:banana", state_before={"speed": 7.0}, wait_s=0.3, cooldown_s=0.1)
        fx.update(float(i) + 0.4, {"speed": 7.0})
    angles = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    centers = np.column_stack((120.0 * np.cos(angles), 120.0 * np.sin(angles)))
    route = STKTrackRoute(centers, np.full(120, 5.5))
    bx, by = float(centers[30, 0]), float(centers[30, 1])
    (tmp_path / "scene.xml").write_text(f'<scene><banana x="{bx}" z="{-by}" /></scene>', encoding="utf-8")
    offsets = route._build_tactical_line(tmp_path, effect_learner=fx)
    assert abs(float(offsets[30])) * 5.5 >= 2.2

    # 2. ActuatorDynamicsModel filters stale out-of-bounds values on load() & self-gates on high MAE (>3 deg)
    dyn_path = tmp_path / "dyn.json"
    dyn_path.write_text('{"turn_bins": {"3": [60.0, 62.0, 61.0, 59.0, 63.0, 205.0, 199.0]}, "release_lags": [0.02, 0.02, 0.02, 0.02, 0.02]}', encoding="utf-8")
    dyn = ActuatorDynamicsModel(dyn_path, turn_rate_bounds=(28.0, 130.0))
    assert all(28.0 <= v <= 130.0 for v in dyn.turn_bins["3"])
    assert dyn.pulse_for_angle(6.0, 18.0, max_hold_s=0.10) is not None
    # Inject poor same-window calibration residuals (MAE = 6.5 deg > 3.0 deg) -> must stand down!
    dyn._turn_evals = [("3", "med(45-90ms)", 4.0, 10.5), ("3", "med(45-90ms)", 4.2, 10.7)]
    assert dyn.pulse_for_angle(6.0, 18.0, max_hold_s=0.10) is None


def test_r3_straight_drift_correction_backout_jturn_cap_and_wrong_way_slew_bypass():
    from visor.games.navigation import ProjectedLoop
    from visor.stk_driver import STKMinimapNavigator, STKPerception

    # 1. Straight-road diagonal drift (-7 deg yaw toward left wall, md=+7.5 deg, Nitro available):
    #    must exit trim_straight so err=+0.09 steers RIGHT immediately and suppresses Nitro (N).
    ctrl = STKCerebellumController({"deadzone": 0.068})
    drift = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=7.5, map_yaw_err_deg=-7.0,
        map_bend_deg=1.0, map_curve_deg=2.0, map_speed_px=8.5,
        map_heading_src="body", nitro_ratio=0.60, road_conf=0.50,
    )
    ctrl._angle_ema = 7.5
    keys = ctrl.decide_keys(drift, tick_idx=0, now_mono=1.0, allow_letter_keys=True)
    assert "RIGHT" in keys and "N" not in keys

    # 2. Back-out caps reverse turning to 0.28s (0.22..0.50s), blocks post-backout tangent Nitro,
    #    and yields to BACKSPACE rescue after 2 failed attempts in the same spot.
    ctrl_bo = STKCerebellumController()
    trap = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_steer_deg=22.0, map_speed_px=0.2, front_wall_risk=0.90,
        wall_escape_dir=0.50, ray_front_clear=0.0, road_conf=0.60,
    )
    ctrl_bo.decide_keys(trap, tick_idx=0, now_mono=1.0)
    ctrl_bo.decide_keys(trap, tick_idx=1, now_mono=1.45)  # 1st back-out (0.68s)
    ctrl_bo.decide_keys(trap, tick_idx=2, now_mono=4.00)  # 2nd back-out (1.02s)
    keys_turn = ctrl_bo.decide_keys(trap, tick_idx=3, now_mono=4.30)
    keys_late = ctrl_bo.decide_keys(trap, tick_idx=4, now_mono=4.60)
    assert keys_turn == {"DOWN", "LEFT"}
    assert keys_late == {"DOWN"}  # turn key released after 0.50s -> never 140 deg J-turn!

    # Right after back-out ends, low-speed tangent heading must NOT fire Nitro (N)
    post_bo = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.2, map_steer_deg=0.0, map_yaw_err_deg=0.0,
        map_speed_px=1.6, map_heading_src="tangent", nitro_ratio=0.80,
    )
    keys_post = ctrl_bo.decide_keys(post_bo, tick_idx=5, now_mono=5.30, allow_letter_keys=True)
    assert "N" not in keys_post

    # 3rd consecutive trap within 14s must NOT loop back-out or hold road_state=="blocked"
    keys_3rd = ctrl_bo.decide_keys(trap, tick_idx=6, now_mono=6.80)
    assert ctrl_bo.road_state not in ("back-out", "blocked") and "DOWN" not in keys_3rd

    # 3. Wrong-way body heading must bypass +-18 deg _route_deg_prev slew clamp immediately
    pts = np.array([(10.0, 50.0), (110.0, 50.0), (110.0, 90.0), (10.0, 90.0)], dtype=np.float32)
    loop = ProjectedLoop(pts, np.full(4, 3.0, np.float32), np.zeros(4, np.float32), (140, 140), 1.0, scale=0.31)
    nav = STKMinimapNavigator()
    nav._projected_route = loop
    nav._route_deg_prev = 0.0  # Simulate previous frame showing straight 0 deg
    mm = np.zeros((140, 140, 3), dtype=np.uint8)
    for k in range(6):
        t = 1.0 + k * 0.04
        pos = (80.0 - k * 0.35, 50.0)
        nav._last_pos = pos
        nav._last_t_mono = t
        nav._trail.append((t, pos[0], pos[1]))
        nav._update_speed(t)
        nav._update_heading(t, pos[0], pos[1], 0.35, teleported=False)
    info = nav._follow_projected_route(mm, loop, (80.0 - 5 * 0.35, 50.0), teleported=False, backing=False)
    assert info["map_heading_src"] == "body"
    assert abs(info["map_yaw_err_deg"]) >= 140.0
    assert abs(info["map_steer_deg"]) >= 120.0  # Not clamped to +-18 deg!


def test_stk_evidence_conflict_trims_speed_blocks_nitro_recovers_and_attributes_departure():
    from visor.games.control import EvidenceConflictMonitor
    from visor.games.supertuxkart.driver import evaluate_stk_belief_health
    from visor.games.supertuxkart.feasibility import DepartureTimelineRecorder
    from visor.stk_driver import STKPerception

    mon = EvidenceConflictMonitor(enter_s=0.18, recover_s=0.30)
    dep = DepartureTimelineRecorder()
    ctrl = STKCerebellumController()

    # Minimap says centered on straight, yet front visual view shows wall blocked -> position_vs_passability
    conflicting = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.5, map_route_offset_px=0.2, map_off_track_px=0.0,
        map_steer_deg=2.0, map_yaw_err_deg=1.0, map_speed_px=8.0, map_heading_src="body",
        front_wall_risk=0.82, ray_front_clear=0.06, road_conf=0.45, nitro_ratio=0.70,
    )
    h1 = evaluate_stk_belief_health(conflicting, now=10.0, monitor=mon, throttle_on=True)
    h2 = evaluate_stk_belief_health(conflicting, now=10.22, monitor=mon, throttle_on=True)
    assert h2.cautious is True and h2.suppress_boost is True
    assert "position_vs_passability" in h2.primary_conflict

    keys_caut = ctrl.decide_keys(
        conflicting, tick_idx=0, now_mono=10.22, allow_letter_keys=True,
        evidence_caution_scale=h2.caution_scale, evidence_suppress_boost=h2.suppress_boost,
    )
    assert "N" not in keys_caut
    assert ctrl.last_target_speed <= 7.0

    # Also verify evidence_caution_scale works cleanly when cautious/hazard_brake branch is active (no UnboundLocalError)
    occluded = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=False,
        road_view_invalid=True, map_speed_px=6.0,
    )
    keys_occ = ctrl.decide_keys(
        occluded, tick_idx=1, now_mono=10.26, allow_letter_keys=True,
        evidence_caution_scale=0.72, evidence_suppress_boost=True,
    )
    assert "N" not in keys_occ and ctrl.last_target_speed <= 4.6

    # Record into departure timeline -> departure attribution pinpoints the exact evidence conflict!
    dep.observe(
        t_rel=10.22, lap_pct=32.0, speed=8.0, off_px=0.0, edge_ratio=0.1,
        road_conf=0.45, road_view_invalid=False, road_state="on-road",
        map_steer_deg=2.0, map_bend_deg=0.0, planned_keys=keys_caut, actual_keys=keys_caut,
        pred_hdg_deg=0.0, obs_hdg_deg=0.0, mismatch_streak=0, shadow=None,
        evidence_conflict=h2.primary_conflict,
    )
    ev = dep.record_departure(t_rel=10.80, kind="off_track", reason="boundary_exit")
    assert ev["root_cause"] == "evidence_conflict"
    assert ev["first_evidence_conflict"] is not None
    assert "position_vs_passability" in ev["first_evidence_conflict"]["conflict"]

    # Once wall clears and evidence agrees again, full cruise speed & Nitro restore automatically
    clear = STKPerception(
        map_detected=True, map_valid=True, map_route_valid=True,
        map_route_halfwidth_px=2.5, map_route_offset_px=0.2, map_off_track_px=0.0,
        map_steer_deg=2.0, map_yaw_err_deg=1.0, map_speed_px=8.0, map_heading_src="body",
        front_wall_risk=0.05, ray_front_clear=0.80, road_conf=0.85, nitro_ratio=0.70,
    )
    evaluate_stk_belief_health(clear, now=10.40, monitor=mon, throttle_on=True)
    h_ok = evaluate_stk_belief_health(clear, now=10.75, monitor=mon, throttle_on=True)
    assert h_ok.cautious is False and h_ok.caution_scale == 1.0 and h_ok.suppress_boost is False
    keys_ok = ctrl.decide_keys(
        clear, tick_idx=1, now_mono=10.75, allow_letter_keys=True,
        evidence_caution_scale=h_ok.caution_scale, evidence_suppress_boost=h_ok.suppress_boost,
    )
    assert "N" in keys_ok and ctrl.last_target_speed >= 8.5
