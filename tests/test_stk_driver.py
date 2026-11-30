"""Tests for `autogame/stk_driver.py` — pure-CPU STK vision speed, steering, drift, nitro, and stuck reflex."""
from __future__ import annotations

import cv2
import numpy as np

from autogame.stk_driver import (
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
    from autogame.stk_driver import STKPerception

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
    kb.release_all()
    assert len(kb._held) == 0


def test_x64_sendinput_struct_size_and_full_evolution_roundtrip(tmp_path, monkeypatch):
    import ctypes
    import sys
    from autogame import stk_driver as sd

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
    from autogame import stk_driver as sd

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
    from autogame.stk_driver import DEFAULT_STK_PARAMS, STKCerebellumController, STKVisionAnalyzer, render_debug_overlay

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
    from autogame.stk_driver import STKPerception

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
    from autogame.stk_driver import STKMinimapNavigator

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
    from autogame.stk_brain import LiveVLMSituationJudge, TrackPainMemoryLearner
    from autogame.stk_driver import DEFAULT_STK_PARAMS, STKCerebellumController, STKPerception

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
    from autogame.stk_brain import (
        LocalModelDecisionPilot,
        LocalRoadPolicy,
        TrackPainMemoryLearner,
        format_opencv_road_scenario,
    )
    from autogame.stk_driver import (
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

    from autogame.stk_driver import STKPerception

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

    from autogame.stk_driver import STKPerception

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
    from autogame.stk_driver import STKPerception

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
    from autogame.stk_driver import STKMinimapNavigator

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
    from autogame.stk_driver import STKPerception
    from autogame.stk_route import STKTrackRoute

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
    from autogame.stk_driver import STKPerception

    p = STKPerception(map_valid=True, map_route_valid=True, map_route_grade=0.17, front_wall_risk=1.0,
                      map_steer_deg=2, map_speed_px=5.1, road_conf=0.8)
    assert STKCerebellumController().decide_keys(p, tick_idx=1, now_mono=1.0) == {"UP"}


def test_native_route_checks_preview_water_against_nearby_evidence():
    from dataclasses import replace

    from autogame.stk_driver import STKPerception

    aligned = STKPerception(map_valid=True, map_route_valid=True, map_route_halfwidth_px=1.5,
                            map_speed_px=1.2, road_water_ahead=0.98, road_water_ratio=0.0)
    assert STKCerebellumController().decide_keys(aligned, tick_idx=1, now_mono=1.0) == {"UP"}
    flooded = replace(aligned, road_water_ratio=0.7, road_view_invalid=True)
    assert STKCerebellumController().decide_keys(flooded, tick_idx=1, now_mono=1.0) == set()


def test_game_geometry_learning_transfers_without_lap_coordinates(tmp_path):
    from autogame.games.artifacts import GameArtifacts
    from autogame.stk_brain import LocalRoadPolicy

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








