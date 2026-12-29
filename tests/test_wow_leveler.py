"""Unit and simulated USB-camera tests for VisorField v2 decoder and LevelerController."""

from __future__ import annotations

import math

import cv2
import numpy as np

from visor.games.wow_classic.lamp_state import (
    CommandCell,
    decode_lamp_frame,
    detect_enemy_nameplates,
)
from visor.games.wow_classic.leveler import LevelerController


def _encode_bits(value: int, width: int) -> list[bool]:
    return [bool((value >> b) & 1) for b in range(width)]


def _paint_row(frame: np.ndarray, y: int, bits: list[bool], *, cell: int = 10, x0: int = 5) -> None:
    colors = (
        [(255, 0, 255)]
        + [(255, 255, 255) if b else (0, 0, 0) for b in bits]
        + [(255, 255, 0)]
    )
    for i, bgr in enumerate(colors):
        frame[y : y + cell, x0 + i * cell : x0 + (i + 1) * cell] = bgr


def _make_v2_frame(
    *,
    ready: bool = True,
    combat: bool = False,
    hp_critical: bool = False,
    hover_friendly: bool = False,
    hover_corpse: bool = False,
    target_dead: bool = False,
    mode: int = 0,
    target_attackable: bool = False,
    zone: int = 32560,
    x: float = 32.11,
    y: float = 67.18,
    hp: int = 100,
    power: int = 20,
    quests: int = 1,
    level: int = 2,
    xp: int = 45,
    target_hp: int = 0,
    target_level: int = 0,
    dead: bool = False,
    ghost: bool = False,
    corpse_x: float = 0.0,
    corpse_y: float = 0.0,
    in_melee: bool = False,
    in_follow: bool = False,
    err_facing: bool = False,
    err_range: bool = False,
    err_los: bool = False,
    quest_complete: bool = False,
    target_is_quest: bool = False,
    target_suitable: bool = False,
    beat: bool = True,
    with_nameplate: tuple[int, int] | None = None,
) -> np.ndarray:
    frame = np.empty((960, 1280, 3), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (1279, 959), (45, 55, 45), -1)

    # Row 0 (29 bits)
    r0 = [False] * 29
    r0[0] = ready
    r0[1] = combat
    r0[2] = hp_critical
    r0[4] = hover_friendly
    r0[5] = hover_corpse
    r0[9] = target_dead
    r0[11] = True  # auto_interact
    r0[15] = beat
    if 1 <= mode <= 8:
        r0[15 + mode] = True
    elif mode == 9:
        r0[17] = r0[18] = True
    elif mode == 10:
        r0[16] = True
        r0[17] = True
    elif mode == 11:
        r0[16] = True
        r0[18] = True
    r0[25] = target_attackable

    # Row 1 (40 bits): zone(16), x(12), y(12)
    r1 = (
        _encode_bits(zone, 16)
        + _encode_bits(round(x / 100.0 * 4095), 12)
        + _encode_bits(round(y / 100.0 * 4095), 12)
    )

    # Row 2 (19 bits): hp(7), power(7), quests(5)
    r2 = _encode_bits(hp, 7) + _encode_bits(power, 7) + _encode_bits(quests, 5)

    # Row 3 (36 bits)
    mid_bits = (
        _encode_bits(round(corpse_x / 100.0 * 1023), 10)
        + _encode_bits(round(corpse_y / 100.0 * 1023), 10)
        if ghost
        else _encode_bits(xp, 7) + _encode_bits(target_hp, 7) + _encode_bits(target_level, 6)
    )
    r3 = (
        _encode_bits(level, 6)
        + mid_bits
        + [
            dead,
            ghost,
            in_melee,
            in_follow,
            err_facing,
            err_range,
            err_los,
            quest_complete,
            (corpse_x > 0 or corpse_y > 0) if ghost else target_is_quest,
            False if ghost else target_suitable,
        ]
    )

    _paint_row(frame, 5, r0, cell=10)
    _paint_row(frame, 20, r1, cell=10)
    _paint_row(frame, 35, r2, cell=10)
    _paint_row(frame, 50, r3, cell=10)

    if with_nameplate is not None:
        nx, ny = with_nameplate
        cv2.rectangle(frame, (nx - 45, ny - 5), (nx + 45, ny + 5), (15, 18, 220), -1)

    return frame


def test_decode_v2_exact_and_nameplate():
    frame = _make_v2_frame(
        combat=True,
        target_attackable=True,
        level=7,
        xp=83,
        hp=64,
        power=35,
        quests=3,
        x=54.25,
        y=57.80,
        target_hp=42,
        target_level=6,
        in_melee=True,
        in_follow=True,
        err_facing=True,
        quest_complete=True,
        target_is_quest=True,
        target_suitable=True,
        with_nameplate=(640, 420),
    )
    snap = decode_lamp_frame(frame, robust=True)
    assert snap is not None
    assert snap.v2_ready is True
    assert snap.level == 7
    assert snap.xp_pct == 83
    assert snap.hp_pct == 64
    assert snap.power_pct == 35
    assert snap.quest_count == 3
    assert abs(snap.x - 54.25) <= 0.05
    assert abs(snap.y - 57.80) <= 0.05
    assert snap.target_hp_pct == 42
    assert snap.target_level == 6
    assert snap.target_in_melee is True
    assert snap.target_in_follow is True
    assert snap.err_facing is True
    assert snap.err_range is False
    assert snap.any_quest_complete is True
    assert snap.target_is_quest is True
    assert snap.target_suitable is True
    plates = detect_enemy_nameplates(frame)
    assert len(plates) == 1
    assert abs(plates[0][0] - 640) <= 2 and abs(plates[0][1] - 420) <= 2


def test_decode_v2_under_usb_camera_degradation():
    """Simulate a USB camera pointed at a monitor: scale, dim exposure, blur, JPEG, 2° tilt."""
    clean = _make_v2_frame(
        combat=True,
        target_attackable=True,
        level=9,
        xp=77,
        hp=85,
        power=40,
        quests=2,
        x=60.50,
        y=48.20,
        target_hp=65,
        target_level=8,
        in_melee=False,
        in_follow=True,
        err_range=True,
        target_suitable=True,
    )
    # 1) Downscale to 960x720 (typical 4:3 USB capture/cam)
    cam = cv2.resize(clean, (960, 720), interpolation=cv2.INTER_AREA)
    # 2) Slight 2-degree camera tilt around top-left
    mat = cv2.getRotationMatrix2D((180, 40), 2.0, 1.0)
    cam = cv2.warpAffine(cam, mat, (960, 720), borderValue=(30, 30, 30))
    # 3) Exposure shift (darker whites, raised black floor) + lens blur
    cam = np.clip(cam.astype(np.float32) * 0.78 + 18.0, 0, 255).astype(np.uint8)
    cam = cv2.GaussianBlur(cam, (3, 3), 0.7)
    # 4) MJPEG compression artifacts
    ok, buf = cv2.imencode(".jpg", cam, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
    assert ok
    cam = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    snap = decode_lamp_frame(cam, robust=True)
    assert snap is not None
    assert snap.v2_ready is True
    assert snap.level == 9
    assert snap.xp_pct == 77
    assert snap.hp_pct == 85
    assert abs(snap.x - 60.50) <= 0.1
    assert abs(snap.y - 48.20) <= 0.1
    assert snap.target_hp_pct == 65
    assert snap.target_level == 8
    assert snap.err_range is True
    assert snap.target_in_follow is True
    assert snap.target_suitable is True


def test_leveler_combat_facing_loot_rest_and_goal():
    ctrl = LevelerController(target_level=10)

    # 1) Initial setup clicks CommandCell.SETUP_VIEW (14)
    f0 = _make_v2_frame(level=1, hp=100)
    s0 = decode_lamp_frame(f0)
    r0 = ctrl.step(s0, f0, now=1.0)
    assert r0.state == "SETUP"
    assert r0.commands[0].x == s0.cell(CommandCell.SETUP_VIEW)[0]

    # 2) Combat with facing error turns right + strikes
    f1 = _make_v2_frame(
        level=1, combat=True, target_attackable=True, target_hp=80, in_melee=True, err_facing=True
    )
    s1 = decode_lamp_frame(f1)
    r1 = ctrl.step(s1, f1, now=2.0)
    assert r1.state == "COMBAT"
    assert r1.commands[0].op == "key_tap" and r1.commands[0].key == "RIGHT"
    assert r1.commands[1].x == s1.cell(CommandCell.STRIKE)[0]

    # 3) A centered marker and an out-of-range signal trigger a bounded approach
    f2 = _make_v2_frame(
        level=1,
        combat=True,
        target_attackable=True,
        target_hp=60,
        in_melee=False,
        err_range=True,
        with_nameplate=(620, 400),
    )
    s2 = decode_lamp_frame(f2)
    r2 = ctrl.step(s2, f2, now=3.0)
    assert r2.state == "COMBAT"
    assert r2.commands[0].key == "W"
    assert 100 <= r2.commands[0].hold_ms <= 650

    # 4) Combat ends -> loot sweep -> hover_corpse triggers right-click -> mode=1 loots all
    f3 = _make_v2_frame(level=1, combat=False, hp=60)
    s3 = decode_lamp_frame(f3)
    r3 = ctrl.step(s3, f3, now=4.0)
    assert r3.state == "LOOT" and r3.commands[0].op == "mouse_move"

    f4 = _make_v2_frame(level=1, combat=False, hp=60, hover_corpse=True)
    s4 = decode_lamp_frame(f4)
    r4 = ctrl.step(s4, f4, now=4.3)
    assert r4.state == "LOOT" and r4.commands[0].button == "right"
    assert ctrl.kills == 1

    f5 = _make_v2_frame(level=1, combat=False, hp=60, mode=1)
    s5 = decode_lamp_frame(f5)
    r5 = ctrl.step(s5, f5, now=5.0)
    assert r5.state == "DIALOG" and r5.commands[0].x == s5.cell(1)[0]

    # 5) Low HP out of combat enters REST
    f6 = _make_v2_frame(level=1, combat=False, hp=60)
    s6 = decode_lamp_frame(f6)
    r6 = ctrl.step(s6, f6, now=7.0)
    assert r6.state == "REST"

    # 6) Reaching level 10 completes cleanly
    f_done = _make_v2_frame(level=10, combat=False, hp=100)
    s_done = decode_lamp_frame(f_done)
    r_done = ctrl.step(s_done, f_done, now=9.0)
    assert r_done.done is True
    assert r_done.commands[0].op == "stop_all"


def test_leveler_death_corpse_run_and_transit():
    ctrl = LevelerController(target_level=10)
    ctrl.setup_done = True

    # Alive at (33.0, 64.0)
    f_alive = _make_v2_frame(level=2, x=33.0, y=64.0)
    ctrl.step(decode_lamp_frame(f_alive), f_alive, now=1.0)

    # Dead -> RepopMe
    f_dead = _make_v2_frame(level=2, ready=False, dead=True, hp=0, x=33.0, y=64.0)
    s_dead = decode_lamp_frame(f_dead)
    r_dead = ctrl.step(s_dead, f_dead, now=3.0)
    assert r_dead.state == "DEAD"
    assert r_dead.commands[0].x == s_dead.cell(CommandCell.RELEASE_OR_REZ)[0]
    assert ctrl.deaths == 1

    # Ghost at graveyard (31.0, 69.0) -> runs toward corpse (33.0, 64.0)
    f_ghost_far = _make_v2_frame(level=2, ready=False, ghost=True, hp=0, x=31.0, y=69.0)
    r_gf = ctrl.step(decode_lamp_frame(f_ghost_far), f_ghost_far, now=6.0)
    assert r_gf.state == "CORPSE_RUN"
    assert r_gf.commands[0].op == "key_tap"

    # Ghost arrives near corpse (32.8, 64.2) -> RetrieveCorpse
    f_ghost_near = _make_v2_frame(level=2, ready=False, ghost=True, hp=0, x=32.8, y=64.2)
    s_gn = decode_lamp_frame(f_ghost_near)
    r_gn = ctrl.step(s_gn, f_ghost_near, now=9.0)
    assert r_gn.state == "CORPSE_RUN"
    assert r_gn.commands[0].x == s_gn.cell(CommandCell.RELEASE_OR_REZ)[0]

    # At Lv 6 while still inside Deathknell -> enters TRANSIT along East Gate road
    ctrl2 = LevelerController(target_level=10)
    ctrl2.setup_done = True
    f_lv6 = _make_v2_frame(level=6, x=33.0, y=66.2, hp=100)
    r_tr = ctrl2.step(decode_lamp_frame(f_lv6), f_lv6, now=1.0)
    assert r_tr.state == "TRANSIT"

def test_pursuit_tracks_turns_walks_and_stops_on_melee():
    from visor.games.wow_classic.pursuit import CameraModel

    ctrl = LevelerController(camera=CameraModel(turn_deg_s=150))
    ctrl.setup_done = True

    def step(when, x, *, selected=True, melee=False):
        frame = _make_v2_frame(with_nameplate=(x, 410), in_follow=True, target_suitable=True,
                               target_attackable=selected, target_hp=90 if selected else 0,
                               in_melee=melee)
        return ctrl.step(decode_lamp_frame(frame), frame, when)

    pick = step(10, 800, selected=False)
    assert pick.state == "SCAN" and abs(pick.commands[0].x - 800) <= 2
    locked = ctrl.pursuit_id
    turn = step(10.4, 800).commands[0]
    assert turn.key == "RIGHT" and 85 <= turn.hold_ms <= 100
    walk = step(10.9, 640).commands[0]
    assert ctrl.pursuit_id == locked
    assert walk.key == "W" and 100 <= walk.hold_ms <= 650
    assert step(11.0, 640).state == "WAIT"
    assert step(12, 640).commands[0].key == "W"
    for when in (13, 14):
        blocked = step(when, 640)
        assert blocked.state == "NAV_WAIT" and not blocked.commands
    attack = step(15, 640, melee=True)
    assert attack.commands[0].op == "mouse_click" and "近战" in attack.reason


def test_multiple_markers_keep_ids_and_expire():
    from visor.games.wow_classic.pursuit import CameraModel, MobScan

    scan = MobScan(CameraModel())
    frame = _make_v2_frame(with_nameplate=(500, 380))
    cv2.rectangle(frame, (760, 460), (845, 468), (0, 210, 210), -1)
    left, right = sorted(scan.update(frame, 0), key=lambda m: m.x)
    assert left.bearing < 0 < right.bearing
    assert left.eta > right.eta
    frame = _make_v2_frame(with_nameplate=(515, 380))
    assert [m.id for m in scan.update(frame, .2)] == [left.id]
    assert scan.update(_make_v2_frame(), .4) == []
    assert scan.update(frame, .6)[0].id != left.id


def test_camera_fit_and_out_of_view_depth():
    from visor.games.wow_classic.pursuit import CameraModel
    import pytest

    cam = CameraModel.from_measurements(near_y=.6, near_yards=5, far_y=.4, far_yards=10,
                                        run_yards_s=5)
    assert cam.estimate(640, 384, 1280, 960) == pytest.approx((0, 10, 1))
    assert cam.estimate(320, 192, 640, 480) == pytest.approx((0, 10, 1))
    assert cam.estimate(640, 100, 1280, 960)[1:] == (None, None)
    with pytest.raises(ValueError):
        CameraModel(turn_deg_s=0)

def test_real_frames_yellow_plate_and_range_warning():
    from pathlib import Path
    import pytest
    from visor.games.wow_classic.pursuit import CameraModel, MobScan

    root = Path(__file__).resolve().parents[1]
    scenes = [root / ".scratch/mobs_view.png", root / "logs/wow-zombie-loop-000.png"]
    if not all(p.is_file() for p in scenes):
        pytest.skip("local WoW replay frames unavailable")
    scan = MobScan(CameraModel())
    mobs = scan.update(cv2.imread(str(scenes[0])), 0)
    assert any(abs(m.x - 654) < 10 and abs(m.y - 245) < 10 for m in mobs)
    assert scan.update(cv2.imread(str(scenes[1])), 2) == []


def test_engage_does_not_spam_strike_at_duel_range_or_oscillate():
    """Regression from live log level-live-2313.jsonl:
    1) melee=True + err_range=True must step forward instead of spamming STRIKE.
    2) Repeated strike without entering combat must step forward to close 5-10yd gap.
    3) Small bearing (+6 deg) must walk W rather than oscillating RIGHT/LEFT.
    4) Stale pursuit_id must still lock onto a centered visible mob instead of spinning.
    """
    ctrl = LevelerController(target_level=10)
    ctrl.setup_done = True

    # 1) melee=True + err_range=True with centered nameplate -> right-clicks mob to auto-interact
    f_oor = _make_v2_frame(
        level=2,
        target_attackable=True,
        target_hp=100,
        target_suitable=True,
        in_follow=True,
        in_melee=True,
        err_range=True,
        with_nameplate=(640, 380),
    )
    r_oor = ctrl.step(decode_lamp_frame(f_oor), f_oor, now=5.0)
    assert r_oor.state == "ENGAGE"
    assert r_oor.commands[0].op == "mouse_click" and r_oor.commands[0].button == "right"

    # 2) Strike once at melee=True without entering combat -> next tick nudges forward W
    ctrl2 = LevelerController(target_level=10)
    ctrl2.setup_done = True
    f_m = _make_v2_frame(
        level=2,
        target_attackable=True,
        target_hp=100,
        target_suitable=True,
        in_follow=True,
        in_melee=True,
    )
    r_first = ctrl2.step(decode_lamp_frame(f_m), f_m, now=1.0)
    assert r_first.commands[0].op == "mouse_click"
    r_second = ctrl2.step(decode_lamp_frame(f_m), f_m, now=2.0)
    assert r_second.commands[0].op == "key_tap" and r_second.commands[0].key == "W"

    # 3) +6 deg bearing (~x=706 on 1280px) walks W instead of oscillating RIGHT/LEFT
    ctrl3 = LevelerController(target_level=10)
    ctrl3.setup_done = True
    ctrl3.pursuit_id = 999  # stale ID from earlier frame must NOT force blind spin
    f_slight = _make_v2_frame(
        level=2,
        target_attackable=True,
        target_hp=100,
        target_suitable=True,
        in_follow=True,
        in_melee=False,
        with_nameplate=(706, 360),
    )
    r_slight = ctrl3.step(decode_lamp_frame(f_slight), f_slight, now=5.0)
    assert r_slight.state == "ENGAGE"
    assert r_slight.commands[0].op == "key_tap" and r_slight.commands[0].key == "W"
    assert r_slight.commands[0].hold_ms >= 260


def test_ghost_startup_uses_exact_corpse_map_position():
    """Starting the script while already a ghost at graveyard must run to GetCorpseMapPosition(),
    NOT mistake the graveyard coordinates for the corpse."""
    ctrl = LevelerController(target_level=10)
    ctrl.setup_done = True

    # Ghost spawned at graveyard (31.09, 64.88), actual corpse at (33.40, 63.10)
    f_far = _make_v2_frame(
        level=2, ready=False, ghost=True, hp=1,
        x=31.09, y=64.88, corpse_x=33.40, corpse_y=63.10,
    )
    s_far = decode_lamp_frame(f_far)
    assert s_far.has_corpse_coords is True
    assert abs(s_far.corpse_x - 33.40) <= 0.15
    assert abs(s_far.corpse_y - 63.10) <= 0.15

    r_far = ctrl.step(s_far, f_far, now=1.0)
    assert r_far.state == "CORPSE_RUN"
    assert r_far.commands[0].op == "key_tap"  # walks toward corpse, does NOT click rez at graveyard

    # Ghost arrives within 0.75 of corpse -> clicks RELEASE_OR_REZ
    f_near = _make_v2_frame(
        level=2, ready=False, ghost=True, hp=1,
        x=33.20, y=63.30, corpse_x=33.40, corpse_y=63.10,
    )
    s_near = decode_lamp_frame(f_near)
    r_near = ctrl.step(s_near, f_near, now=4.0)
    assert r_near.state == "CORPSE_RUN"
    assert r_near.commands[0].x == s_near.cell(CommandCell.RELEASE_OR_REZ)[0]


def test_navigation_uses_the_visible_open_side_and_rechecks_displacement():
    from visor.games.wow_classic.visual_escape import ground_lanes
    for state in ("PATROL", "TURNIN"):
        for side in ("Q", "E"):
            ctrl = LevelerController()
            frame = _make_v2_frame(level=2, x=31.26, y=65.25)
            snap = decode_lamp_frame(frame)
            # A continuous strip of grass leads around a brown barrier on one side.
            frame[:] = (40, 45, 110)
            h, w = frame.shape[:2]
            poly = np.array([[.18,.38],[.33,.38],[.44,.78],[.32,.78]])
            if side == "E":
                poly[:,0] = 1 - poly[:,0]
            cv2.fillPoly(frame, [(poly * [w,h]).astype(np.int32)], (40,110,45))
            grass = frame[:,:,1] == 110
            stripes = (np.indices((h,w))[0] // 15 % 2) * 15
            frame[:,:,1][grass] += stripes[grass].astype(np.uint8)
            scores = ground_lanes(frame)
            assert scores[side] > .72
            goal = (state, 32.5, 63.)
            pos = (snap.x,snap.y)
            ctrl.escape.track(goal, pos)
            ctrl.escape.sent("W", pos)
            def step(t):
                return ctrl._steer_to(*goal[1:], snap, frame, t, state=state, label=state)
            # The first motionless tap only asks for a confirming one.
            assert [c.key for c in step(2).commands] == ["W"]
            assert [c.key for c in step(3).commands] == [side]
            assert step(4).state == "NAV_WAIT"  # two attempts at this spot failed
            from dataclasses import replace
            snap = replace(snap, x=snap.x + .2)
            # Late telemetry confirms the last lateral tap made progress.
            result = step(5)
            if state == "TURNIN":
                assert [c.key for c in result.commands] == [side]
            else:
                assert result.state == state


def test_short_coordinate_step_is_not_a_stall_until_the_next_tap_confirms_it():
    """Regression from live log 2026-12-06: of 192 east-west walk taps, 37 moved exactly one
    coordinate count (0.024 units) and 18 showed no change at all, because the reported
    position lags the key; 27 of those sent the bot sideways or stopped it although nothing
    blocked it. Walking in through the chapel door is due west, so this would have broken the
    turn-in approach on its second step."""
    from visor.games.wow_classic.visual_escape import VisualEscape

    goal = ("TURNIN", 31.0, 66.1)
    esc = VisualEscape()
    pos = (31.40, 66.10)
    esc.track(goal, pos)
    for _ in range(8):  # eight taps, each reading a single count
        esc.sent("W", pos)
        pos = (round(pos[0] - 0.0244, 4), pos[1])
        esc.track(goal, pos)
        assert not esc.blocked and esc.failures == {}
    assert pos[0] < 31.21  # the bot is at the door instead of having sidestepped away
    # The first tap after standing still can read as no movement at all.
    esc.sent("W", pos)
    esc.track(goal, pos)
    assert not esc.blocked
    # A wall is still found: two taps without any movement.
    esc.sent("W", pos)
    esc.track(goal, pos)
    assert esc.blocked


def test_combat_does_not_chase_distant_mob_and_full_bag_closes_loot():
    """Regression from 44-min live log (09:07:11):
    - In COMBAT with m=0, never chase a 40-yd mob away from the current fight.
    - When LootFrame repeats >3 times (bag full), close loot and pause looting.
    """
    ctrl = LevelerController(target_level=10)
    ctrl.setup_done = True

    # Distant nameplate near horizon (y=215 -> ~40+ yards away) during COMBAT
    f_cbt = _make_v2_frame(
        level=2,
        combat=True,
        target_attackable=True,
        target_hp=37,
        in_melee=False,
        in_follow=True,
        with_nameplate=(640, 215),
    )
    r_cbt = ctrl.step(decode_lamp_frame(f_cbt), f_cbt, now=1.0)
    assert r_cbt.state == "COMBAT"
    # Must turn in place + strike, NOT run W 650ms toward the distant 40-yd mob
    assert r_cbt.commands[0].op == "key_tap" and r_cbt.commands[0].key == "RIGHT"

    # Full-bag loot guard: 4 repeated mode=1 frames close LootFrame and set bag_full_until
    ctrl2 = LevelerController(target_level=10)
    ctrl2.setup_done = True
    f_loot = _make_v2_frame(level=2, mode=1, hp=100)
    s_loot = decode_lamp_frame(f_loot)
    for t in (1.0, 2.0, 3.0):
        res = ctrl2.step(s_loot, f_loot, now=t)
        assert res.commands[0].x == s_loot.cell(1)[0]
    res4 = ctrl2.step(s_loot, f_loot, now=4.0)
    assert res4.commands[0].x == s_loot.cell(CommandCell.CLEAR_UI)[0]
    assert ctrl2.bag_full_until > 50.0

def test_visual_advisor_uses_image_and_rejects_stale_or_failed_directions(monkeypatch):
    import base64
    import threading
    from visor.config import VLMConfig
    from visor.decision.vlm import VisionAdvisor
    from visor.games.wow_classic.visual_escape import VisualEscape

    frame = _make_v2_frame()
    advisor = VisionAdvisor(VLMConfig(enabled=True))
    goal = ("TURNIN", 31, 66)
    request_seen = threading.Event()
    ready = threading.Event()

    def reply(jpeg, context):
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(jpeg), np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape[:2] == (720, 960)
        assert context["failed_steps"] == {"W": 2}
        request_seen.set()
        return '{"action":"key","key":"d","confidence":0.93,"reason":"right opening"}'

    take = advisor._note_result

    def completed(ok):
        take(ok)
        ready.set()

    monkeypatch.setattr(advisor, "_post", reply)
    monkeypatch.setattr(advisor, "_note_result", completed)
    escape = VisualEscape(advisor)
    escape.track(goal, (31., 65.))
    escape.failures["W"] = 2
    assert escape.choose(frame, goal, 10)[0] is None
    assert request_seen.wait(2) and ready.wait(2)
    assert escape.choose(frame, goal, 11)[0] == "E"
    for key, changed in (("w", False), ("d", True)):
        advisor._pending = {"action": "key", "key": key, "valid": True, "reason": "test"}
        escape.request_goal = goal
        current = 255 - frame if changed else frame
        assert escape.choose(current, goal, 12)[0] is None


def test_turning_without_a_forward_step_does_not_trigger_recovery(monkeypatch):
    import visor.games.wow_classic.leveler as leveler
    monkeypatch.setattr(leveler, "read_minimap_facing", lambda _: 180)
    frame = _make_v2_frame()
    snap = decode_lamp_frame(frame)
    ctrl = LevelerController()
    for now in (1, 3, 5):
        r = ctrl._steer_to(snap.x, snap.y - 2, snap, frame, now, state="TURNIN", label="NPC")
        assert r.state == "TURNIN" and r.commands[0].key in ("LEFT", "RIGHT")
        assert ctrl.escape.origin is None

def test_leveler_sends_screenshot_to_deepseek_flash(monkeypatch):
    import base64
    from scripts.wow_leveler import _navigation_advisor
    from visor.decision import model_io
    from visor.games.wow_classic import ui_compiler

    for var in ("DEEPSEEK_API_KEY", "VISOR_VLM_API_KEY", "VISOR_ASSISTANT_KEY"):
        monkeypatch.delenv(var, raising=False)
    # Keep the developer's own config.yaml / config.runtime.yaml out of the test.
    monkeypatch.setattr(ui_compiler, "configured_vlm_api_key", lambda: "")
    assert not _navigation_advisor().cfg.enabled
    # An environment variable still wins over a key saved in config.
    monkeypatch.setattr(ui_compiler, "configured_vlm_api_key", lambda: "saved-in-config")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    advisor = _navigation_advisor()

    def capture(post, url, *, provider, model, payload, headers, timeout):
        assert url == "https://api.deepseek.com/chat/completions"
        assert payload["thinking"] == {"type": "disabled"}
        assert model == payload["model"] == "deepseek-flash"
        assert headers["Authorization"] == "Bearer test-only"
        image_url = payload["messages"][0]["content"][1]["image_url"]["url"]
        assert base64.b64decode(image_url.split(",")[1]).startswith(b"\xff\xd8")
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(model_io, "post_json", capture)
    _, jpeg = cv2.imencode(".jpg", _make_v2_frame())
    assert advisor._post(advisor._encode(jpeg.tobytes()), {}) == "ok"


def test_leveler_uses_deepseek_key_saved_in_config(monkeypatch):
    """Regression: the key was pasted into config.runtime.yaml only, so no *_API_KEY variable
    existed and every navigation step logged 'deepseek-flash 缺少 API 密钥，停止移动'."""
    from scripts.wow_leveler import _navigation_advisor
    from visor.decision import model_io
    from visor.games.wow_classic import ui_compiler

    for var in ("DEEPSEEK_API_KEY", "VISOR_VLM_API_KEY", "VISOR_ASSISTANT_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(ui_compiler, "configured_vlm_api_key", lambda: "saved-in-config")
    advisor = _navigation_advisor()
    assert advisor.cfg.enabled

    seen = {}

    def capture(post, url, *, provider, model, payload, headers, timeout):
        seen["auth"] = headers["Authorization"]
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(model_io, "post_json", capture)
    _, jpeg = cv2.imencode(".jpg", _make_v2_frame())
    assert advisor._post(advisor._encode(jpeg.tobytes()), {}) == "ok"
    assert seen["auth"] == "Bearer saved-in-config"

def test_turnin_looks_round_and_gives_up_when_nothing_ever_moves(monkeypatch):
    """A timeout at a blocked gate must never count as reaching it."""
    from visor.games.wow_classic.leveler import StepResult
    from visor.games.wow_classic.tirisfal_route import deathknell_chapel_gates

    ctrl = LevelerController()
    f = _make_v2_frame(x=30.94, y=64.1)
    snap = decode_lamp_frame(f)
    monkeypatch.setattr(ctrl, "_steer_to", lambda *a, **kw: StepResult("NAV_WAIT", "no path"))

    def tick(t):
        return ctrl._handle_turnin(snap, f, t, CHAPEL, 1280, 960, deathknell_chapel_gates)

    assert tick(1).state == "NAV_WAIT"
    assert tick(8).commands[0].key == "LEFT"
    assert tick(13).commands[0].key == "RIGHT"
    for t in (14, 20.5, 27):
        assert tick(t).state == "NAV_WAIT"
        assert ctrl.turnin_gate == 0
    res = tick(30)
    assert "路点未到达" in res.reason and "打怪" in res.reason
    assert not res.commands and ctrl.turnin_cooldown_until >= 330


def test_unconfirmed_friendly_click_advances_search():
    ctrl = LevelerController()
    f = _make_v2_frame(x=31., y=66.2, hover_friendly=True)
    snap = decode_lamp_frame(f)

    def tick(t):
        return ctrl._handle_turnin(snap, f, t, (31., 66.2), 1280, 960)

    tick(1)
    first = tick(2)
    assert first.commands[0].op == "mouse_move"
    click = tick(3)
    assert click.commands[0].button == "right"
    # Click-to-move owns the character now: a key press would cancel its run to the NPC.
    assert tick(4).commands == [] and tick(5.9).commands == []
    nxt = tick(6.5)
    assert nxt.commands[0].op == "mouse_move"
    assert (nxt.commands[0].x, nxt.commands[0].y) != (first.commands[0].x, first.commands[0].y)


def _paint_quest_marker(frame: np.ndarray, cx: int = 640, top: int = 300) -> None:
    """A golden "?" like the one floating above a turn-in NPC's head."""
    gold = (0, 213, 255)
    cv2.rectangle(frame, (cx - 8, top), (cx + 7, top + 39), gold, -1)
    cv2.rectangle(frame, (cx - 6, top + 44), (cx + 5, top + 55), gold, -1)


CHAPEL = (31.02, 66.12)  # inside the chapel, a few yards from the quest NPCs
STAIRS, DOORWAY = (31.5, 66.23), (31.28, 66.21)


def test_turnin_walks_round_by_the_road_before_the_stairs_instead_of_sweeping_from_afar():
    """Regression from live logs 17:55 and 19:48 on 2026-12-06: the bot either stopped 1.29
    map units (about 45 yd) from the quest NPCs and swept the screen there, or walked straight
    at the chapel from wherever it stood."""
    from visor.games.wow_classic.tirisfal_route import deathknell_chapel_gates

    def step(x, y, t, ctrl):
        frame = _make_v2_frame(level=3, x=x, y=y)
        return ctrl._handle_turnin(decode_lamp_frame(frame), frame, t, CHAPEL, 1280, 960,
                                   deathknell_chapel_gates)

    ctrl = LevelerController()
    north = step(30.57, 64.98, 1.0, ctrl)  # where the 19:48 run started
    assert "绕到教堂门前" in north.reason and north.commands[0].key == "W"
    assert ctrl.turnin_aim == (31.64, 65.4)  # round by the road, not through the chapel
    by_road = step(31.6, 65.45, 2.0, ctrl)  # where the road turns towards the chapel
    assert "绕到教堂门前" in by_road.reason and ctrl.turnin_aim == STAIRS
    assert "定位最近的友方NPC" in step(*STAIRS, 3.0, ctrl).reason  # at the foot of the stairs
    inward = step(*STAIRS, 4.0, ctrl)  # nothing to click from there: go in
    assert inward.commands[0].key == "W" and "进门走向任务NPC" in inward.reason
    assert ctrl.turnin_aim == DOORWAY
    assert "定位最近友方NPC" in step(31.08, 66.14, 5.0, ctrl).reason  # within talking distance
    assert step(31.08, 66.14, 6.0, ctrl).commands[0].op == "mouse_move"

    other = LevelerController()
    step(29.8, 67.8, 1.0, other)  # coming from the western hunting ground
    assert other.turnin_aim == (31.6, 66.62)  # round the other way, still by the road
    assert deathknell_chapel_gates(31.0, 66.2) == ()  # already inside: straight to the NPCs
    # Already on the east side by the stairs: no walk round by the road first.
    assert deathknell_chapel_gates(31.55, 66.0) == (STAIRS, DOORWAY)


def test_turnin_clicks_a_question_mark_seen_through_the_door_and_leaves_the_run_alone():
    via = lambda x, y: (STAIRS, DOORWAY)  # noqa: E731
    plain = _make_v2_frame(level=3, x=STAIRS[0], y=STAIRS[1])
    _paint_quest_marker(plain)
    over = _make_v2_frame(level=3, x=STAIRS[0], y=STAIRS[1], hover_friendly=True)
    _paint_quest_marker(over)
    ctrl = LevelerController()

    def tick(t, frame):
        return ctrl._handle_turnin(decode_lamp_frame(frame), frame, t, CHAPEL, 1280, 960, via)

    assert "定位最近的友方NPC" in tick(1, plain).reason
    hover = tick(2, plain)
    # The cursor goes under the "?", onto the NPC's head rather than the sign above it.
    assert hover.commands[0].op == "mouse_move"
    assert (hover.commands[0].x, hover.commands[0].y) == (640, 391)
    click = tick(3, over)
    assert click.commands[0].button == "right" and click.commands[0].y == 391
    # The client now runs to the NPC by itself; no key may cancel it before the panel opens.
    assert tick(4, over).commands == [] and tick(5.9, over).commands == []


def test_turnin_ignores_golden_things_down_by_the_characters_feet():
    """Live log 19:48:21-24: two golden objects beside the avatar were taken for "?" marks and
    hovered a dozen times, five times over one and the same pixel."""
    from visor.games.wow_classic.vision import candidates

    via = lambda x, y: (STAIRS, DOORWAY)  # noqa: E731
    frame = _make_v2_frame(level=3, x=STAIRS[0], y=STAIRS[1])
    _paint_quest_marker(frame, cx=529, top=700)
    assert any(kind == "quest" for kind, _, _ in candidates(frame))  # the detector still sees it
    ctrl = LevelerController()

    def tick(t):
        return ctrl._handle_turnin(decode_lamp_frame(frame), frame, t, CHAPEL, 1280, 960, via)

    reasons = [tick(1.0 + 0.5 * i).reason for i in range(4)]
    assert "定位最近的友方NPC" in reasons[0]
    assert not any("悬停任务标记" in r for r in reasons)
    assert "进门走向任务NPC" in reasons[1]


class _Chapel:
    """A sketch of the walk-in for tests: a wall along x=wall_x with one doorway in it, a
    character that turns 4.78 ms per degree and walks 7 yd per second, and reports its map
    position in the addon's 12-bit counts. `lag` is how many walking steps late the position
    arrives: a number, or one per step in turn (0, 1, 0, 1: a capture that straddles the
    addon's update shows the same position twice in a row)."""

    def __init__(self, pos, *, door, wall_x=31.29, lag=0, heading=270.0, goal=CHAPEL):
        self.pos, self.door, self.wall_x, self.lag, self.goal = pos, door, wall_x, lag, goal
        self.hovers, self.heading, self.seen = 0, heading, [pos]

    def step(self, ctrl, t, approach=None):
        taps = len(self.seen) - 1
        late = self.lag[taps % len(self.lag)] if isinstance(self.lag, tuple) else self.lag
        x, y = self.seen[max(0, len(self.seen) - 1 - late)]
        away = math.dist(self.pos, self.goal)
        frame = _make_v2_frame(
            level=3, x=x, y=y, target_level=5 if away <= 0.5 else 3,
            hover_friendly=self.hovers >= 2 and away <= 0.22,  # within reach as the map tells it
        )
        return ctrl._handle_turnin(decode_lamp_frame(frame), frame, t, self.goal, 1280, 960, approach)

    def apply(self, res, ctrl):
        if "扫寻任务NPC" in res.reason:
            self.hovers += 1
        for cmd in res.commands:
            if cmd.op != "key_tap":
                continue
            if cmd.key == "LEFT":
                self.heading -= cmd.hold_ms / 4.78
            elif cmd.key == "RIGHT":
                self.heading += cmd.hold_ms / 4.78
            elif cmd.key == "W":
                self._walk(cmd.hold_ms / 1000 * 7.0)
                self.seen.append(self.pos)

    def _walk(self, yards):
        """Along the heading, so up to the 16 degrees of the controller's dead band off the line
        it believes it walks. The wall is 1.8 yd deep and has the doorway in it: it stops the
        way into it, but not the way along its face."""
        left = yards
        while left > 1e-9:
            step, left = min(0.25, left), max(0.0, left - 0.25)
            rad = math.radians(self.heading)
            x, y = self.pos
            dx, dy = math.sin(rad) * step / 45.19, -math.cos(rad) * step / 30.125
            for nx, ny in ((x + dx, y + dy), (x + dx, y), (x, y + dy)):
                if self._open(nx, ny):
                    self.pos = (nx, ny)
                    break

    def _open(self, x: float, y: float) -> bool:
        in_wall = self.wall_x <= x < self.wall_x + 0.04
        return not in_wall or self.door[0] <= y <= self.door[1]


def _walk_in(monkeypatch, start, door, *, wall_x=31.29, approach=None, taps=200, lag=0, heading=270.0,
             goal=CHAPEL):
    """Run the walk-in against the chapel sketch until an NPC is clicked or it gives up."""
    import visor.games.wow_classic.leveler as leveler

    ctrl, world = LevelerController(), _Chapel(
        start, door=door, wall_x=wall_x, lag=lag, heading=heading, goal=goal
    )
    monkeypatch.setattr(leveler, "read_minimap_facing", lambda frame: world.heading % 360)
    log, t = [], 1.0
    for _ in range(taps):
        res = world.step(ctrl, t, approach)
        log.append((res.reason, world.pos, ctrl.turnin_aim, res.commands))
        clicked = res.commands and res.commands[0].op == "mouse_click"
        if (clicked and res.commands[0].button == "right") or "打怪" in res.reason:
            return ctrl, world, log, res
        world.apply(res, ctrl)
        t += 0.6
    raise AssertionError("the walk-in never ended")


STAIR_APPROACH = lambda x, y: (DOORWAY,)  # noqa: E731  at the stair foot: the doorway is next
TERRACE_WALL = 31.36  # west face of the terrace wall; the doorway is recorded at 31.28


def test_turnin_walk_in_looks_sideways_for_the_door_when_the_line_is_walled(monkeypatch):
    """Regression from live log 19:48:25-48: walled at (31.31, 66.06), a few yards north of
    the doorway, the lane estimators sent the character north round the outside of the chapel
    to a dead tree, and the attempt timed out there."""
    ctrl, world, log, res = _walk_in(
        monkeypatch, (31.5, 66.21), door=(66.27, 66.33), wall_x=TERRACE_WALL, taps=90
    )
    shifts = [r for r, _, _, _ in log if "被墙挡住" in r]
    assert shifts and all("(1/6)" in r for r in shifts)  # 2.4 yd to the left: south of the block
    assert any(x < TERRACE_WALL and 66.27 < y < 66.33 for _, (x, y), _, _ in log)  # in through it
    assert res.commands[0].button == "right"  # and on to clicking the NPC
    # Past the wall the quest point itself is the aim again, not a point beside it.
    forward = [aim for r, _, aim, _ in log if r.startswith("进门走向任务NPC 前进")]
    assert forward[0] == CHAPEL and forward[-1] == CHAPEL and len(forward) > 4


def test_turnin_walk_in_also_finds_a_doorway_on_the_other_side(monkeypatch):
    """The doorway is estimated to about +-0.1 map units, so it may lie on the other side of
    the line tried first: the offsets are taken from the blocked line itself, not from the
    last one tried, or they would drift off in one direction for good."""
    ctrl, world, log, res = _walk_in(
        monkeypatch, (31.5, 66.21), door=(65.8, 66.14), wall_x=TERRACE_WALL,
        goal=(31.02, 66.21), taps=200,  # straight ahead: no sliding towards the quest point
    )
    trials = [r[-5:] for r, _, _, _ in log if "被墙挡住" in r]
    assert set(trials) == {"(1/6)", "(2/6)"} and trials[0] == "(1/6)"  # left, then first right
    assert any(x < TERRACE_WALL and y < 66.14 for _, (x, y), _, _ in log)  # in through it, from the north
    assert res.commands[0].button == "right"


def test_turnin_walk_in_through_the_doorway_waypoint_then_on_to_the_npc(monkeypatch):
    for lag in (0, 1, (0, 1)):  # the map position may arrive late, or twice; not a wall
        ctrl, world, log, res = _walk_in(
            monkeypatch, STAIRS, door=(66.12, 66.34), approach=lambda x, y: (DOORWAY,), lag=lag
        )
        assert not any("横移找门" in r for r, _, _, _ in log)  # the way in is clear: no searching
        assert any("进门走向任务NPC 前进 -> (31.0,66.1)" in r for r, _, _, _ in log)  # doorway passed
        assert math.dist(world.pos, CHAPEL) <= 0.22 and res.commands[0].button == "right"


def test_turnin_walk_in_gives_up_when_the_whole_wall_is_bare(monkeypatch):
    ctrl, world, log, res = _walk_in(
        monkeypatch, (31.5, 66.21), door=(70.0, 70.0), wall_x=TERRACE_WALL, approach=STAIR_APPROACH, taps=200
    )
    assert "沿墙两侧都没找到进门的地方" in res.reason and not res.commands
    assert world.pos[0] >= TERRACE_WALL  # it never left the outside of the wall
    assert ctrl.turnin_cooldown_until > 30


def test_turnin_starts_over_after_a_fight_on_the_way_round():
    """A fight in the middle of an attempt is no fault of the attempt: it begins again from
    wherever the character ended up instead of timing out the one that was merely paused."""
    ctrl = LevelerController()
    ctrl.setup_done = True
    frame = _make_v2_frame(level=3, x=STAIRS[0], y=STAIRS[1], quest_complete=True)
    assert "定位最近的友方NPC" in ctrl.step(decode_lamp_frame(frame), frame, now=1.0).reason
    t, x, y = 1.6, STAIRS[0], STAIRS[1]
    for i in range(40):  # jumped on the stair, and dragged 24 s and 20 yd north
        x, y = STAIRS[0] + 0.002 * i, STAIRS[1] - 0.016 * i
        fight = _make_v2_frame(level=3, x=x, y=y, combat=True, target_attackable=True,
                               target_level=2, target_hp=60, quest_complete=True)
        assert ctrl.step(decode_lamp_frame(fight), fight, now=t).state != "TURNIN"
        t += 0.6
    calm = _make_v2_frame(level=3, x=x, y=y, quest_complete=True)
    snap = decode_lamp_frame(calm)
    res = None
    for _ in range(12):
        res = ctrl.step(snap, calm, now=t)
        if res.state == "TURNIN":
            break
        t += 0.6
    assert res is not None and res.state == "TURNIN" and "打怪" not in res.reason
    assert "绕到教堂门前 转向至 (31.5,66.2)" in res.reason  # anew: back to the stair foot


def test_turnin_gives_up_at_once_when_nearest_friend_is_the_player_herself():
    """Regression from live logs 12:19-17:56 (five attempts): after "nearest friend" the
    target always had the player's own level and health, i.e. no NPC was in range at all."""
    ctrl = LevelerController()
    ctrl.setup_done = True
    frame = _make_v2_frame(
        level=3, x=CHAPEL[0], y=CHAPEL[1], hp=88, quest_complete=True, target_level=3, target_hp=88
    )
    snap = decode_lamp_frame(frame)
    assert "定位最近友方NPC" in ctrl.step(snap, frame, now=1.0).reason
    res = ctrl.step(snap, frame, now=2.0)
    assert res.commands == [] and "没有友方NPC" in res.reason and "10 分钟" in res.reason
    assert ctrl.turnin_cooldown_until >= 602.0
    # and it goes back to hunting instead of coming back three minutes later
    assert ctrl.step(snap, frame, now=2.6).state != "TURNIN"


def test_turnin_backs_off_longer_each_time_and_resets_once_a_quest_panel_opens():
    ctrl = LevelerController()
    waits = []
    for i in range(5):
        ctrl._give_up_turnin(100.0 * i, "试")
        waits.append(ctrl.turnin_cooldown_until - 100.0 * i)
    assert waits == [300.0, 600.0, 1200.0, 1800.0, 1800.0]
    fresh = LevelerController()
    fresh._give_up_turnin(0.0, "试", quick=True)
    assert fresh.turnin_cooldown_until == 600.0

    # An open quest panel proves reaching the NPC works, so the next miss starts over.
    dialog = _make_v2_frame(mode=2)
    ctrl.setup_done = True
    assert ctrl.step(decode_lamp_frame(dialog), dialog, now=1000.0).state == "DIALOG"
    assert ctrl.turnin_fails == 0
    ctrl._give_up_turnin(1001.0, "试")
    assert ctrl.turnin_cooldown_until == 1301.0


def test_deathknell_bands_come_round_to_the_chapel_stairs_by_the_road():
    from visor.games.wow_classic.tirisfal_route import (
        DEATHKNELL_CHAPEL_DOORWAY,
        DEATHKNELL_CHAPEL_STAIRS,
        band_for_level,
        deathknell_chapel_gates,
    )

    for level in (1, 2, 3, 5):
        assert band_for_level(level).turnin_via is deathknell_chapel_gates
    for level in (6, 9):
        band = band_for_level(level)
        assert band.turnin_via is None and band.turnin_point is None
    north, south = deathknell_chapel_gates(30.6, 65.0), deathknell_chapel_gates(29.8, 67.8)
    assert north[1:] == south[1:] == (DEATHKNELL_CHAPEL_STAIRS, DEATHKNELL_CHAPEL_DOORWAY)
    assert north[0][1] < DEATHKNELL_CHAPEL_STAIRS[1] < south[0][1]  # one from each side



def test_turnin_lets_click_to_move_finish_a_long_run():
    """The NPC clicked through the doorway may be 30 yd off, a longer run than the 3 s waited
    for a panel: pressing a key would stop click-to-move halfway. The wait goes on while the
    map position still changes, and never for more than 8 s."""
    via = lambda x, y: (STAIRS, DOORWAY)  # noqa: E731
    ctrl = LevelerController()

    def tick(t, x):
        frame = _make_v2_frame(level=3, x=x, y=STAIRS[1], hover_friendly=True)
        _paint_quest_marker(frame)  # the "?" stays in view during the whole run
        return ctrl._handle_turnin(decode_lamp_frame(frame), frame, t, CHAPEL, 1280, 960, via)

    tick(1.0, STAIRS[0])
    assert tick(2.0, STAIRS[0]).commands[0].op == "mouse_move"
    assert tick(3.0, STAIRS[0]).commands[0].button == "right"
    t = 3.3
    for i in range(1, 26):  # a step nearer every tick, for 7.5 s
        assert tick(t, STAIRS[0] - 0.05 * i).commands == []
        t += 0.3
    assert tick(10.8, 30.2).commands == []  # still on the move at 7.8 s
    assert tick(11.0, 30.15).commands  # but 8 s after the click it carries on by itself


def test_turnin_shots_keep_the_steps_that_matter(tmp_path, monkeypatch):
    """scripts/wow_leveler.py saves the screen at the turn-in steps a failed attempt would
    otherwise leave nothing of: two per step, plus the latest of the two that move."""
    import scripts.wow_leveler as script
    from visor.games.wow_classic.leveler import StepResult

    frame = _make_v2_frame(level=3, x=31.31, y=66.06)
    snap = decode_lamp_frame(frame)
    where = f"{snap.x:.2f}-{snap.y:.2f}"
    for day in (1, 2, 3):  # earlier runs
        (tmp_path / f"2026010{day}-000000").mkdir()
    shots = script._Shots(tmp_path, keep_runs=3)

    def keep(res):
        shots.keep(frame, res, snap)

    walled = StepResult("TURNIN", "被墙挡住，横移找门 (3/6)")
    for _ in range(4):
        keep(walled)
    keep(StepResult("TURNIN", "扫寻任务NPC (640,441)"))
    for _ in range(3):
        keep(StepResult("TURNIN", "小幅转向寻找任务NPC"))  # not one of the steps kept
    keep(StepResult("DIALOG", "接取/交付任务"))
    keep(StepResult("TURNIN", "任务点附近没有友方NPC，先去打怪，10 分钟后再来交任务"))
    names = sorted(p.name for p in shots.folder.iterdir())
    assert names == [
        f"gaveup-01-{where}.jpg", "latest-wall.jpg", f"panel-01-{where}.jpg",
        f"sweep-01-{where}.jpg", f"wall-01-{where}.jpg", f"wall-02-{where}.jpg",
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "20260102-000000", "20260103-000000", shots.folder.name,
    ]  # the oldest run's pictures make room
    monkeypatch.setattr(script.cv2, "imwrite", lambda *a, **kw: (_ for _ in ()).throw(OSError("full")))
    keep(StepResult("TURNIN", "绕到教堂门前 前进 -> (31.6,66.2) 距 0.83"))  # never stops the run


def test_turnin_shift_is_counted_in_steps_walked_not_read_off_a_late_map(monkeypatch):
    """Soak seeds 227 and 2942: a narrow doorway, and the map a step late. The shift, measured
    off the stale reading again before every step, overshot the line by whole steps and crossed
    the doorway's span; it is counted in steps walked now."""
    for lag in (0, 1, 2):
        ctrl, world, log, res = _walk_in(
            monkeypatch, (31.5, 66.21), door=(66.25, 66.33), wall_x=TERRACE_WALL, lag=lag, taps=120,
            goal=(31.02, 66.21),  # straight ahead: nothing draws the character back to the line
        )
        walked = sum(c.hold_ms / 1000 * 7.0 for r, _, _, cmds in log if "被墙挡住" in r for c in cmds)
        assert 1.9 < walked < 3.0  # one full step and what is left of the 2.4 yd, whatever the map said
        assert res.commands[0].button == "right"  # in through it, and on to the NPC


def test_idle_nameplate_is_seen_before_anything_targets_the_mob():
    """Regression from saved frames (logs/wow-zombie-loop-*.png): this server draws an
    untargeted nameplate as a dim gold bar. Neither the red-bar nor the bright-yellow rule ever
    fired on it, so idle mobs were invisible until the game's own "nearest enemy" picked one.
    """
    from visor.games.wow_classic.vision import candidates

    frame = np.full((960, 1280, 3), 60, np.uint8)
    dim = cv2.cvtColor(np.uint8([[[30, 225, 120]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    cv2.rectangle(frame, (1015, 265), (1167, 278), dim, -1)  # whole plate near the right edge
    # A damaged mob's short fill is not a whole plate and must not pass the dim rule.
    cv2.rectangle(frame, (300, 500), (360, 513), dim, -1)
    assert [(x, y) for kind, x, y in candidates(frame) if kind == "enemy"] == [(1091, 309)]


def _wall_world():
    """The wall from live log 16:55:37-16:56:16: W only slides back toward A, one E step spans
    A -> B, and E keeps going past B."""
    along = [(31.26, 65.27), (31.28, 65.25), (31.31, 65.20)]
    along += [(31.34, 65.15), (31.37, 65.10), (31.40, 65.05), (31.43, 65.00), (31.46, 64.95)]

    def step(pos, key):
        i = along.index(pos)
        return along[max(0, i - 1)] if key == "W" else along[2 if i <= 1 else min(len(along) - 1, i + 1)]

    return along, step


def test_escape_follows_one_side_along_a_wall_instead_of_pivoting():
    """Regression from live log 16:55:37-16:56:16: forward slid along a wall and the next
    sidestep walked straight back, thirteen times in a row, because every sidestep counted as
    a successful escape and forward was restarted from scratch."""
    from visor.games.wow_classic.visual_escape import VisualEscape

    goal = ("PATROL", 29.5, 64.8)
    along, step = _wall_world()
    esc = VisualEscape()
    pos, keys = along[2], []
    esc.track(goal, pos)
    for _ in range(12):
        # The lane estimators picked E in the log; once a wall is followed the lane is fixed.
        key = esc.wall_side if esc.following else ("E" if esc.blocked else "W")
        keys.append(key)
        esc.sent(key, pos)
        pos = step(pos, key)
        esc.track(goal, pos)
    # Two stalls around one sidestep confirm the wall; then three sidesteps, one forward probe.
    # (The second W slides a single count, so one more tap confirms the stall first.)
    assert keys == ["W", "W", "W", "E", "W", "E", "E", "E", "W", "E", "E", "E"]


def test_escape_still_retries_forward_after_a_single_sidestep():
    """A small obstacle is still cleared the cheap way: sidestep once, walk on."""
    from visor.games.wow_classic.visual_escape import VisualEscape

    goal = ("PATROL", 29.5, 64.8)
    rock = (31.20, 65.00)
    esc = VisualEscape()
    esc.track(goal, rock)
    for _ in range(2):  # one motionless tap is inconclusive, two in a row are an obstacle
        esc.sent("W", rock)
        esc.track(goal, rock)
    assert esc.blocked
    esc.sent("E", rock)
    esc.track(goal, (31.25, 65.00))
    assert not esc.blocked and not esc.following
    esc.sent("W", (31.25, 65.00))
    esc.track(goal, (31.20, 65.00))
    assert not esc.blocked and esc.failures == {} and not esc.following


def test_patrol_keeps_sidestepping_while_following_a_wall(monkeypatch):
    import visor.games.wow_classic.visual_escape as ve
    from dataclasses import replace
    monkeypatch.setattr(ve, "ground_lanes", lambda _: {"Q": .2, "W": .5, "E": 1.0})
    ctrl = LevelerController()
    frame = _make_v2_frame(level=3, x=31.31, y=65.20)
    snap = decode_lamp_frame(frame)
    along, step = _wall_world()
    pos, keys, reasons = along[2], [], []
    for i in range(12):
        res = ctrl._steer_to(29.5, 64.8, replace(snap, x=pos[0], y=pos[1]), frame, 10.0 + i,
                             state="PATROL", label="patrol")
        assert res.commands, res.reason
        keys.append(res.commands[0].key)
        reasons.append(res.reason)
        pos = step(pos, res.commands[0].key)
    assert keys == ["W", "W", "W", "E", "W", "E", "E", "E", "W", "E", "E", "E"]
    assert all("连续侧移" in reason for reason in (reasons[5], reasons[6], reasons[7]))


def test_unusable_nearest_enemy_is_not_reselected_every_other_second():
    """Regression from live log 16:56:26-16:56:53: the game's "nearest enemy" was a mob the
    camera could not see. It was re-selected every 2-3s, each time costing a clear step or a
    six-turn spin."""
    ctrl = LevelerController(target_level=10)
    ctrl.setup_done = True
    unseen = _make_v2_frame(level=3, target_attackable=True, target_hp=100, target_level=2,
                            target_suitable=True, in_follow=False, x=31.3, y=65.2)
    snap = decode_lamp_frame(unseen)
    waits, now = [], 1.0
    for _ in range(5):
        res = ctrl.step(snap, unseen, now)
        assert res.state == "ENGAGE" and "放弃切换" in res.reason
        waits.append(round(ctrl.acquire_cooldown_until - now, 1))
        now += 30.0
    assert waits == [2.5, 5.0, 10.0, 20.0, 20.0]


def test_nameplate_on_screen_is_still_clicked_during_the_acquire_backoff():
    ctrl = LevelerController(target_level=10)
    ctrl.setup_done = True
    ctrl.acquire_cooldown_until = 100.0
    seen = _make_v2_frame(level=3, x=31.3, y=65.2, with_nameplate=(640, 420))
    res = ctrl.step(decode_lamp_frame(seen), seen, now=2.0)  # past the 1.1s click interval
    assert res.state == "SCAN" and "视野内发现 1 个候选" in res.reason
    assert res.commands[0].op == "mouse_click" and res.commands[0].button == "left"


def test_clicked_nameplate_that_yields_no_hostile_target_is_left_alone_for_a_while():
    """A visible plate that is not a killable mob (a neutral NPC) must not be clicked every
    other second for as long as it stays on screen."""
    ctrl = LevelerController(target_level=10)
    ctrl.setup_done = True
    seen = _make_v2_frame(level=3, x=31.3, y=65.2, with_nameplate=(640, 420))
    snap = decode_lamp_frame(seen)
    assert "视野内发现" in ctrl.step(snap, seen, now=2.0).reason        # first click
    assert "未确认" in ctrl.step(snap, seen, now=3.2).reason             # no hostile target appeared
    res = ctrl.step(snap, seen, now=4.4)
    assert "视野内发现" not in res.reason and "未确认" not in res.reason
    assert res.commands[0].op == "key_tap"                               # patrol walks on instead


def test_combat_runs_after_a_target_that_broke_away_and_waits_once_it_is_gone():
    """Regression from live log 16:57:30-16:58:00: the mob fled at 25% HP. The bot pivoted
    right 32 times for 28s, long after the target had left follow range."""
    ctrl = LevelerController(target_level=10)
    ctrl.setup_done = True

    def frame(**over):
        base = dict(level=3, combat=True, target_attackable=True, target_level=1, in_melee=False, err_range=True)
        return _make_v2_frame(**{**base, **over})

    seen = frame(target_hp=100, in_follow=True, with_nameplate=(800, 420))
    assert ctrl.step(decode_lamp_frame(seen), seen, now=1.0).commands[0].key == "RIGHT"
    gone = frame(target_hp=25, in_follow=True)
    res = ctrl.step(decode_lamp_frame(gone), gone, now=1.6)
    assert res.state == "COMBAT" and "追击" in res.reason
    assert [c.key for c in res.commands if c.op == "key_tap"] == ["RIGHT", "W"]  # toward its last bearing
    assert res.commands[-1].x == decode_lamp_frame(gone).cell(CommandCell.STRIKE)[0]
    # Out of sight for good and beyond follow range: stop turning, nothing can be hit.
    far = frame(target_hp=25, in_follow=False)
    res = ctrl.step(decode_lamp_frame(far), far, now=8.0)
    assert res.state == "COMBAT" and res.commands == [] and "逃远" in res.reason
    # ...unless something is actually hitting us: then take the nearest enemy instead.
    hurt = frame(target_hp=25, in_follow=False, hp=80)
    res = ctrl.step(decode_lamp_frame(hurt), hurt, now=8.7)
    assert "切换攻击者" in res.reason
    assert res.commands[0].x == decode_lamp_frame(hurt).cell(CommandCell.ACQUIRE_ENEMY)[0]


def test_turnin_looks_at_the_quest_point_before_sweeping_for_the_npc(monkeypatch):
    """Regression from live log 16:54:58: the bot stood 158 degrees away from the quest
    point and went straight to sweeping the screen centre, where the NPC could not be."""
    import visor.games.wow_classic.leveler as leveler
    from visor.games.wow_classic.tirisfal_route import bearing_deg

    ctrl = LevelerController()
    point = (31.0, 66.1)
    frame = _make_v2_frame(level=3, x=31.1, y=66.18)  # inside, a few yards off the point
    snap = decode_lamp_frame(frame)
    to_point = bearing_deg(snap.x, snap.y, *point)
    monkeypatch.setattr(leveler, "read_minimap_facing", lambda _: (to_point - 158) % 360)  # +158 off
    res = ctrl._handle_turnin(snap, frame, 1.0, point, 1280, 960)
    assert res.commands[0].key == "RIGHT" and "面向任务NPC" in res.reason
    monkeypatch.setattr(leveler, "read_minimap_facing", lambda _: to_point)
    assert "定位最近友方NPC" in ctrl._handle_turnin(snap, frame, 2.0, point, 1280, 960).reason


def test_turnin_faces_the_npc_once_and_the_sweep_keeps_turning(monkeypatch):
    """Regression from live log 17:55:41-17:56:09: "face the quest point" answered every
    small sweep turn by turning back, so the camera rocked in place for the whole attempt."""
    import visor.games.wow_classic.leveler as leveler
    from visor.games.wow_classic.tirisfal_route import bearing_deg

    ctrl = LevelerController()
    point = (31.0, 66.1)
    frame = _make_v2_frame(level=3, x=31.1, y=66.18)
    snap = decode_lamp_frame(frame)
    to_point = bearing_deg(snap.x, snap.y, *point)
    headings = [(to_point - 60) % 360, to_point, (to_point - 60) % 360]  # off, aligned, off again
    monkeypatch.setattr(
        leveler, "read_minimap_facing", lambda _: headings.pop(0) if len(headings) > 1 else headings[0]
    )
    reasons = [
        ctrl._handle_turnin(snap, frame, 1.0 + 0.25 * i, point, 1280, 960).reason
        for i in range(40)
    ]
    assert "面向任务NPC" in reasons[0]
    assert "定位最近友方NPC" in reasons[1]
    scans = [i for i, r in enumerate(reasons) if r.startswith("扫寻任务NPC")]
    turns = [i for i, r in enumerate(reasons) if r == "小幅转向寻找任务NPC"]
    assert len(scans) >= 20 and len(turns) >= 2
    assert turns[0] > scans[0]
    # The heading is 60 degrees off again from the third call on, and it stays that way:
    # only the very first call may answer it by turning.
    assert sum("面向任务NPC" in r for r in reasons) == 1


def test_combat_that_ends_without_a_corpse_is_not_a_kill():
    """Regression from live log 16:57:30-16:58:00: the mob fled and leashed, yet the loot
    sweep that followed reported a kill."""
    ctrl = LevelerController(target_level=10)
    ctrl.setup_done = True
    fight = _make_v2_frame(level=3, combat=True, target_attackable=True, target_hp=25,
                           target_level=1, in_melee=True)
    assert ctrl.step(decode_lamp_frame(fight), fight, now=1.0).state == "COMBAT"
    calm = _make_v2_frame(level=3)
    snap, now = decode_lamp_frame(calm), 2.0
    for _ in range(12):
        res = ctrl.step(snap, calm, now)
        now += 0.2
        if res.reason.startswith("未见尸体"):
            break
    assert res.reason.startswith("未见尸体") and ctrl.kills == 0

def test_missing_lamp_rows_pause_then_recover(tmp_path):
    import json
    from scripts.wow_leveler import _TelemetryGate, _JsonlLogger

    path = tmp_path / "run.jsonl"
    log = _JsonlLogger(path)
    try:
        gate = _TelemetryGate(log, path)
        good = _make_v2_frame()
        for row, y in enumerate((5, 20, 35, 50), 1):
            t = row * 10
            good = _make_v2_frame(beat=bool(row % 2))
            snap = decode_lamp_frame(good)
            assert gate.accepts(snap, good, t)
            bad = good.copy()
            bad[y:y + 10, :450] = 45
            partial = decode_lamp_frame(bad)
            for delay in (.1, 1, 5, 6):
                assert not gate.accepts(partial, bad, t + delay)
            assert gate.accepts(snap, good, t + 6)  # heartbeat is still within its deadline
            events = [json.loads(line) for line in path.read_text("utf8").splitlines()]
            first, reminder, resumed = events[-3:]
            assert f"第{row}行" in reminder["reason"]
            assert first["event"] == reminder["event"] == "telemetry_pause"
            assert np.array_equal(cv2.imread(first["image"]), bad[:240, :960])
            assert resumed["event"] == "telemetry_resume" and resumed["x"] == snap.x

        assert not gate.accepts(snap, good, t + 7)
        assert not gate.accepts(snap, good, t + 8)
        fresh = _make_v2_frame(beat=not snap.beat)
        assert gate.accepts(decode_lamp_frame(fresh), fresh, t + 9)
        assert "心跳" in path.read_text("utf8")
    finally:
        log.close()

def test_chapel_pickup_exit_and_quest_route_after_turnin_or_restart():
    from dataclasses import replace
    from visor.games.wow_classic.leveler import _CHAPEL_EXIT, _QUEST_GIVERS

    for restart in (False, True):
        ctrl = LevelerController()
        ctrl.setup_done = True
        frame = _make_v2_frame(level=3, x=30.89, y=66.20, quests=0)
        _paint_row(frame, 65, _encode_bits(173, 8) + _encode_bits(2, 4))
        snap = decode_lamp_frame(frame)
        assert snap.mission_code == 2
        if restart:
            # Last real position with a finished incidental quest AND an unfinished hunt.
            snap = replace(snap, x=30.72, y=66.42, quest_count=2, any_quest_complete=True)
            assert ctrl.step(snap, frame, 1).state == "QUEST_PICKUP"
        else:
            assert ctrl.step(replace(snap, mode=2, quest_count=1, any_quest_complete=True),
                             frame, 1).state == "DIALOG"

        t = 3
        for site, (name, pos) in enumerate(_QUEST_GIVERS):
            snap = replace(snap, x=pos[0], y=pos[1])
            hovered = ctrl.step(snap, frame, t)
            assert hovered.state == "QUEST_PICKUP" and hovered.commands[0].op == "mouse_move"
            assert ctrl.step(replace(snap, hover_friendly=True), frame, t+1).commands[0].button == "right"
            assert ctrl.step(replace(snap, mode=2), frame, t+3).state == "DIALOG"
            snap = replace(snap, quest_count=snap.quest_count+1, any_quest_complete=True)
            assert ctrl.step(snap, frame, t+4).state == "QUEST_ACCEPT"
            t += 6
            for _ in range(120):
                result = ctrl.step(snap, frame, t)
                t += 1
                assert result.state == "QUEST_PICKUP"
                if "已检查" in result.reason:
                    break
            else:
                raise AssertionError(f"search never finished near {name}")
            if site == 1:
                for goal, label in zip(_CHAPEL_EXIT, ("门洞", "台阶", "教堂外")):
                    res = ctrl.step(snap, frame, t)
                    assert res.state == "CHAPEL_EXIT" and label in res.reason
                    snap = replace(snap, x=goal[0], y=goal[1])
                    t += 2
                assert "已到室外" in ctrl.step(snap, frame, t).reason
                t += 2
        assert ctrl.step(snap, frame, t).state == "QUEST_TRAVEL"
        for idx, (x, y) in enumerate(((32.2, 66.5), (34.2, 66.2)), 1):
            t += 2
            assert ctrl.step(replace(snap, x=x, y=y), frame, t).state == "QUEST_TRAVEL"
            assert ctrl.hunt_road_step == idx
        assert ctrl._select_band(snap).name == "断骨骷髅"
        at_mobs = replace(snap, x=34.6, y=64.4, target_attackable=True, target_hp_pct=100,
                          target_suitable=True, target_in_follow=True, target_in_melee=True)
        assert ctrl.step(at_mobs, frame, t+2).state != "ENGAGE"
        assert ctrl.step(replace(at_mobs, target_is_quest=True), frame, t+4).state == "ENGAGE"

def test_group_roles_pull_heal_threat_and_return_to_rotation():
    from dataclasses import replace
    ctrl = LevelerController(combat_role="damage")
    ctrl.setup_done = True
    frame = _make_v2_frame(mode=9, target_attackable=True, target_hp=80,
                           target_suitable=True, in_follow=True)
    _paint_row(frame, 65, _encode_bits(173, 8) + _encode_bits(0, 4))
    _paint_row(frame, 80, _encode_bits(197, 8) + _encode_bits(94, 8))
    snap = decode_lamp_frame(frame)
    assert snap.mode == 9 and snap.threat_pct == 94
    assert ctrl.step(snap, frame, 1).state == "PULL"
    combat = replace(snap, mode=4, combat=True, target_in_melee=True)
    for t, threat in ((3, 94), (4, 85)):
        held = ctrl.step(replace(combat, threat_pct=threat), frame, t)
        assert held.state == "THREAT_HOLD" and held.commands[0].x == snap.cell(19)[0]
    resumed = ctrl.step(replace(combat, threat_pct=79), frame, 5)
    assert resumed.state == "COMBAT" and resumed.commands[0].x == snap.cell(12)[0]
    heal = ctrl.step(replace(combat, hp_pct=45, mode=10), frame, 6)
    assert heal.commands[0].x == snap.cell(10)[0]

    ctrl = LevelerController(combat_role="healer")
    ctrl.setup_done = True
    _paint_row(frame, 80, _encode_bits(198, 8) + _encode_bits(255, 8))
    snap = decode_lamp_frame(frame)
    assert snap.party_heal_ready and snap.threat_pct is None
    assert ctrl.step(snap, frame, 1).commands[0].x == snap.cell(20)[0]
    assert ctrl.step(replace(snap, party_heal_ready=False), frame, 2).state == "PULL"


def test_extra_aggro_prefers_isolated_pull_and_passable_side(monkeypatch):
    from visor.games.wow_classic import leveler
    from visor.games.wow_classic.pursuit import Mob
    from visor.games.encounters import approach_risks

    left = Mob(1, 120, 330, -38, 16, 1)
    target = Mob(2, 620, 340, 0, 22, 2)
    extra = Mob(3, 700, 410, 22, 15, 1)
    contacts = [left, target, extra]
    assert not approach_risks(left, contacts, 12)
    assert extra.id in dict(approach_risks(target, contacts, 12))
    ctrl = LevelerController()
    ctrl.setup_done = True
    def observe(frame, now):
        ctrl.scan.visible = contacts
        return contacts
    monkeypatch.setattr(ctrl.scan, "update", observe)
    frame = _make_v2_frame()
    snap = decode_lamp_frame(frame)
    assert ctrl.step(snap, frame, 10).commands[0].x == left.x
    monkeypatch.setattr(leveler, "ground_lanes", lambda f: {"Q": .91, "E": .95})
    extra = Mob(3, 700, 440, 7, 11, 1)
    dodge = ctrl._avoid_contacts(snap, frame, 2, [extra])
    assert dodge.state == "AVOID" and dodge.commands[0].key == "Q"
    stalled = ctrl._avoid_contacts(snap, frame, 3, [extra])
    assert not stalled.commands

def test_tab_selected_target_with_unidentified_neighbours_keeps_attacking(monkeypatch):
    from dataclasses import replace
    from visor.games.wow_classic.pursuit import Mob

    ctrl = LevelerController()
    ctrl.setup_done = True
    frame = _make_v2_frame(target_attackable=True, target_hp=100,
                           target_suitable=True, in_follow=True)
    snap = decode_lamp_frame(frame)
    contacts = [Mob(1, 180, 340, -30, 18, 2), Mob(2, 940, 350, 28, 16, 2)]
    monkeypatch.setattr(ctrl.scan, "update", lambda frame, now: contacts)
    for t in (3, 4, 5):
        res = ctrl.step(snap, frame, t)
        assert res.state == "ENGAGE"
        assert res.commands[0].key == "W"
        assert (res.commands[1].x, res.commands[1].y) == snap.cell(CommandCell.STRIKE)
    melee = ctrl.step(replace(snap, target_in_melee=True), frame, 6)
    assert [(c.x, c.y) for c in melee.commands] == [snap.cell(CommandCell.STRIKE)]
