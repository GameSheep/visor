"""Corpse-run obstacle reactions: fast physical pin + look-ahead corridor vision.

Regression for run 20261219-100440-537928: the ghost ground against a wall for 8-10 s
(and then 16 s / 24 s) before the old GhostProgress cadence allowed a sidestep, and it
never looked at the camera, so it only reacted AFTER touching the obstacle.
"""
import math
from dataclasses import replace

from tests.test_wow_quest_plan import _draw_minimap_arrow
from tests.test_wow_ghost_recovery import ghost
from visor.games.wow_classic.visual_obstacle import VisualCorridorScan
from visor.games.wow_classic.tirisfal_route import TIRISFAL_YARDS_PER_UNIT as SCALE

INVALID_SCAN = VisualCorridorScan(
    valid=False, sector_risks=(0.0,) * 9, center_risk=0.0, left_risk=0.0, right_risk=0.0,
    center_blocked=False, dead_end=False, best_sector=4, best_steer_deg=0.0,
    best_sector_risk=0.0, elapsed_ms=0.0,
)


def blocked_scan(steer=40.0, dead_end=False, center=0.82):
    return VisualCorridorScan(
        valid=True, sector_risks=(0.2, 0.2, 0.3, 0.9, 0.9, 0.5, 0.3, 0.2, 0.2),
        center_risk=center, left_risk=0.25, right_risk=0.80, center_blocked=True,
        dead_end=dead_end, best_sector=8 if steer > 0 else 0, best_steer_deg=steer,
        best_sector_risk=0.2, elapsed_ms=1.0,
    )


def drive(bot, snap, frame, heading=180.0, x=28.40, y=62.12, steps=40, t0=1.0,
          blocked=False):
    """Tiny closed-loop body: heading follows taps, W walks 9 yd/s, wall pins the body."""
    held, now, dt = False, t0, 0.2
    events, log = [], []
    for _ in range(steps):
        _draw_minimap_arrow(frame, heading)
        cur = replace(snap, x=round(x, 2), y=round(y, 2))
        step = bot.step(cur, frame, now)
        events.extend(bot.vision_events)
        log.append((now, step.reason, step.state))
        extra = 0.0
        for c in step.commands:
            if c.key == "W":
                held = c.op == "key_down"
            elif c.key in ("RIGHT", "LEFT") and c.hold_ms:
                held = False
                sign = 1 if c.key == "RIGHT" else -1
                heading = (heading + sign * 180 * c.hold_ms / 1000) % 360
                extra += c.hold_ms / 1000
        if held and not blocked:
            x += math.sin(math.radians(heading)) * 9 * dt / SCALE[0]
            y -= math.cos(math.radians(heading)) * 9 * dt / SCALE[1]
        now += dt + extra
    return events, log, heading


def test_pin_detects_wall_in_under_a_second_not_eight():
    bot, snap, frame = ghost()
    bot._scan_corridor = lambda *a, **k: INVALID_SCAN
    events, log, _ = drive(bot, snap, frame, blocked=True, steps=8)
    pins = [e for e in events if e["event"] == "corpse_pin"]
    assert pins, [l[:2] for l in log]
    first_t = next(t for t, reason, _ in log if "绕行" in reason or "转向" in reason and t > 1.0)
    assert pins[0]["window"] <= 0.85
    assert first_t - 1.0 <= 1.3, log[:6]
    assert pins[0]["moved"] < 0.05


def test_vision_preempts_wall_before_contact():
    bot, snap, frame = ghost()
    bot._scan_corridor = lambda *a, **k: blocked_scan(steer=40.0, dead_end=True, center=0.9)
    # Body moves freely: this cannot be a physical pin, only look-ahead can trigger.
    events, log, heading = drive(bot, snap, frame, blocked=False, steps=6)
    vis = [e for e in events if e["event"] == "corpse_vis_bypass"]
    assert vis and vis[0]["side"] == 1 and vis[0]["dead_end"] is True
    assert not any(e["event"] == "corpse_pin" for e in events)
    # Full-width dead end reacts on the first valid blocked frame with a RIGHT turn.
    assert any("绕行" in reason for _, reason, _ in log[:3]), log[:3]
    assert any("向右" in reason for _, reason, _ in log)


def test_vision_needs_two_frames_for_partial_obstacle():
    bot, snap, frame = ghost()
    bot._scan_corridor = lambda *a, **k: blocked_scan(steer=-30.0, dead_end=False)
    events, log, heading = drive(bot, snap, frame, steps=4)
    vis = [e for e in events if e["event"] == "corpse_vis_bypass"]
    assert len(vis) == 1 and vis[0]["side"] == -1
    trigger_t = next(t for t, reason, _ in log if "绕行" in reason)
    assert trigger_t - 1.0 <= 0.25  # first frame arms, second frame (0.2 s later) reacts
    assert any("向左" in reason for _, reason, _ in log)


def test_repeated_pin_same_spot_pauses_instead_of_circling():
    bot, snap, frame = ghost()
    bot._scan_corridor = lambda *a, **k: INVALID_SCAN
    events, log, _ = drive(bot, snap, frame, blocked=True, steps=40)
    names = [e["event"] for e in events]
    assert names.count("corpse_pin") == 3
    stalled = [e for e in events if e["event"] == "corpse_stalled"]
    assert len(stalled) == 1 and stalled[0].get("cause") == "pin"
    stop_t = next(t for t, reason, _ in log if "停止原地绕圈" in reason)
    assert stop_t - 1.0 < 12.0, stop_t  # old cadence needed 36 s for this
    assert "暂停输入" in log[-1][1]


def test_ghost_keeps_multimodal_perception_alive_and_avoids_uturn_pingpong():
    """Regression for 20261219-103910-233596:
      - `snap.ready=False, player_ghost=True` must NOT disable Optical Flow / Depth / Minimap.
      - `_ghost_visual_avoid` must anchor `via` to the base `goal` (not an expiring `via`),
        size `hold_s` longer than the turn so the ghost walks ALONG the fence before re-aiming,
        keep its side commitment across repeated dead-ends, and tap S on `need_backstep=True`.
    """
    bot, snap, frame = ghost()
    assert snap.player_ghost is True and snap.ready is False
    mm_calls = {"n": 0}
    orig_scan = bot.minimap_nav.scan

    def spy_scan(*a, **k):
        mm_calls["n"] += 1
        return orig_scan(*a, **k)

    bot.minimap_nav.scan = spy_scan
    bot._scan_corridor = lambda *a, **k: replace(
        blocked_scan(steer=-36.0, dead_end=True, center=0.92), need_backstep=True
    )
    _draw_minimap_arrow(frame, 315.0)
    step = bot.step(snap, frame, 1.0)
    assert mm_calls["n"] >= 1, "CORPSE_RUN must keep OutdoorMinimapNavigator alive!"
    assert bot.passmap.observations >= 1, "CORPSE_RUN must feed corridor scans into passmap!"
    assert step.state == "CORPSE_RUN"
    assert any(c.op == "key_tap" and c.key.lower() == "s" for c in step.commands), "need_backstep must tap S!"
    assert bot.ghost_progress.via_until - 1.0 >= 2.6, "Detour hold_s must exceed turn duration + real walk!"
    assert bot.ghost_vis_side == -1 and bot.ghost_vis_until >= 7.0


def test_quest_leg_proactive_preempt_and_fast_pin_without_waiting_10s():
    """Verify proactive pre-collision bypass in `_drive_quest_leg` and ~0.7s physical pin in `_stuck_guard`."""
    from tests.test_wow_quest_plan import scenario
    from visor.games.wow_classic.clean_bot import NavNode

    bot, snap, frame = scenario()
    bot.setup_done = True
    snap = replace(snap, x=32.0, y=64.0, has_coords=True, zone_hash=32560, ready=True, combat=False)
    bot.quest_route = [NavNode(id=-1, x=32.0, y=62.5, kind="road", tag="objective_probe")]
    bot.w_held = True
    _draw_minimap_arrow(frame, 0.0)
    bot.est_heading = 0.0
    bot.last_minimap_raw = 0.0
    wall_scan = blocked_scan(steer=42.0, dead_end=True, center=0.86)
    bot._scan_corridor = lambda *a, **k: wall_scan
    st = bot._drive_quest_leg(snap, frame, 10.0, "任务测试", 0.0)
    assert st.state == "QUEST_REROUTE"
    assert any(e["event"] == "quest_vis_preempt" for e in bot.vision_events)
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in st.commands)

    # QuestTravel.blocked: 0.55s with visual agreement, 0.75s pure GPS pin
    from visor.games.wow_classic.quest_navigation import QuestTravel
    tr = QuestTravel()
    assert not tr.blocked((32.0, 64.0), (32.0, 62.0), 1.0, True, True)
    assert not tr.blocked((32.0, 64.0), (32.0, 62.0), 1.3, True, True)
    assert tr.blocked((32.0, 64.0), (32.0, 62.0), 1.6, True, True)  # 0.6s with visual hits >= 2

    tr2 = QuestTravel()
    assert not tr2.blocked((32.0, 64.0), (32.0, 62.0), 1.0, True, False)
    assert not tr2.blocked((32.0, 64.0), (32.0, 62.0), 1.5, True, False)
    assert tr2.blocked((32.0, 64.0), (32.0, 62.0), 1.8, True, False)  # 0.8s pure GPS pin

    # _stuck_guard: W held with < 0.45 yd moved over 0.75 s (~3 ticks) must escape immediately (not 3-6 s!)
    bot2, snap2, frame2 = scenario()
    bot2.setup_done = True
    bot2.w_held = True
    bot2.stuck_last_seen_at = 20.0
    bot2.stuck_anchor_pos = (32.0, 64.0)
    assert bot2._stuck_guard(snap2, 0.0, INVALID_SCAN, 20.2, [], None, motion=10.0, frame=frame2) is None
    assert bot2._stuck_guard(snap2, 0.0, INVALID_SCAN, 20.6, [], None, motion=10.0, frame=frame2) is None
    esc = bot2._stuck_guard(snap2, 0.0, INVALID_SCAN, 20.95, [], None, motion=10.0, frame=frame2)
    assert esc is not None and esc.state == "STUCK_ESCAPE"
    assert not bot2.w_held
