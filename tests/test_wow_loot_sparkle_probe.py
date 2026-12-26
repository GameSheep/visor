"""Corpse looting must find the body wherever it fell, not just a 15-dot box.

Regression for the 22:42 run (20261218-224220-366459): kills at 22:48 / 22:49 / 22:51 left
corpses at (0.58w, 0.62h), (0.45w, 0.67h) and nearby -- outside the fixed sweep box (x 0.42-0.58,
y 0.44-0.62) -- and the 3.2 s loot window cut the 15-point sweep at point 8/15, so most kills
were never looted. The corpse's loot sparkle (gold/white twinkling glints) is now detected and
probed first, the fallback grid covers the ground around the player (x 0.34-0.66, y 0.42-0.72),
the probe cadence is one loop tick, and the loot budget scales with the probe list.
"""
import cv2
import numpy as np

from tests.test_wow_leveler import _make_v2_frame
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.lamp_state import decode_lamp_frame
from visor.games.wow_classic.visual_obstacle import (
    detect_loot_popup_slots,
    detect_loot_sparkle_clusters,
)


def _sparkle_frame(cx=742, cy=595):
    frame = np.full((960, 1280, 3), (40, 52, 40), dtype=np.uint8)
    # Bright twinkling glints (mixed cool/warm white, like the client's loot sparkle).
    for dx, dy, col in (
        (0, 0, (150, 190, 230)), (14, 10, (170, 180, 150)), (-12, 8, (160, 200, 220)),
        (6, -14, (140, 170, 210)), (-20, -12, (180, 175, 120)),
    ):
        cv2.circle(frame, (cx + dx, cy + dy), 2, col, -1)
    # Distractor: bright gold quest-tracker glyphs in the HUD band (must be ignored).
    for k in range(6):
        cv2.circle(frame, (960 + 12 * k, 420 + 7 * k), 2, (60, 170, 240), -1)
    return frame


def test_sparkle_cluster_is_found_and_hud_gold_is_ignored():
    frame = _sparkle_frame()
    cands = detect_loot_sparkle_clusters(frame)
    assert cands, "应为星芒亮点给出候选"
    x, y, _ = cands[0]
    assert abs(x - 742) <= 20 and abs(y - 595) <= 20, f"星芒簇中心应落在尸体附近，实际 {(x, y)}"
    # Synthetic lamp-strip frames carry no sparkle at all -> no false candidates.
    assert detect_loot_sparkle_clusters(_make_v2_frame(x=32.2, y=66.2, combat=False)) == []


def test_probe_order_prefers_sparkle_then_covers_side_and_below_corpses():
    frame = _sparkle_frame()
    bot = CleanBot(mode="grind")
    pts = bot._loot_probe_points(frame, 1280, 960)
    assert abs(pts[0][0] - 742) <= 24 and abs(pts[0][1] - 595) <= 24, f"首个探点应贴星芒: {pts[0]}"
    # The old box stopped at x 0.58 / y 0.62; the new grid must reach 0.66 and 0.72 rows.
    assert any(x >= int(0.66 * 1280) - 15 for x, _ in pts), "必须覆盖到 x=0.66w 一侧"
    assert any(y >= int(0.72 * 960) - 15 for _, y in pts), "必须覆盖到 y=0.72h 脚下一带"
    assert any(abs(x - 0.42 * 1280) <= 18 and abs(y - 0.72 * 960) <= 18 for x, y in pts)
    assert len(pts) <= 36, f"探点数量应可控，实际 {len(pts)}"


def test_loot_budget_scales_with_probe_list_and_sweep_can_finish():
    bot = CleanBot(mode="grind")
    bot.setup_done = True
    bot.was_in_combat = True
    frame = _make_v2_frame(x=32.2, y=64.2, combat=False)
    snap = decode_lamp_frame(frame)
    r = bot.step(snap, frame, 5.0)
    assert r.state == "LOOT" and "扫尸探测" in r.reason
    assert bot.loot_probe_pts and len(bot.loot_probe_pts) >= 20
    pts = list(bot.loot_probe_pts)
    total = len(pts)
    # Budget is 4.0 s (was 3.2 s), which must reach the centre rings and the side/below rows.
    assert bot.loot_until - 5.0 >= 3.99
    d_side = min(range(total), key=lambda i: (pts[i][0] - 0.58 * 1280) ** 2 + (pts[i][1] - 0.60 * 960) ** 2)
    d_below = min(range(total), key=lambda i: (pts[i][0] - 0.42 * 1280) ** 2 + (pts[i][1] - 0.66 * 960) ** 2)
    assert d_side < 12, f"(0.58w,0.60h) 侧方尸体应排在前 12 个探点内，实际第 {d_side + 1}"
    assert d_below < 24, f"(0.42w,0.66h) 脚下尸体应排在前 24 个探点内，实际第 {d_below + 1}"

    # Simulate the live cadence (~0.2 s per probe, no hover): budget covers far more than the old 8.
    t = 5.0
    seen = 1  # the 5.0 s step already issued probe #1
    for _ in range(total + 2):
        t += 0.20
        if t >= bot.loot_until:
            break
        r = bot.step(snap, frame, t)
        if r.state != "LOOT":
            break
        if "扫尸探测" in r.reason:
            seen += 1
    assert seen >= 18, f"4 秒预算内只扫了 {seen} 个点（旧窗口只有 8 个）"


def test_hover_click_waits_for_a_fresh_flag_after_mouse_move():
    bot = CleanBot(mode="grind")
    bot.setup_done = True
    bot.loot_until = 10.0
    bot.loot_clicked = False
    bot.loot_cursor = (691, 499)
    bot.loot_move_at = 5.0
    frame = _make_v2_frame(x=32.2, y=64.2, combat=False, hover_corpse=True)
    snap = decode_lamp_frame(frame)
    assert detect_loot_popup_slots(frame) == []

    # 0.05 s after the move the hover bit can still describe the previous point: do not click.
    stale = bot._handle_loot(snap, 5.05, 1280, 960, frame=frame)
    assert stale.state == "LOOT" and not stale.commands
    assert not bot.loot_clicked

    # One addon paint later (> 0.16 s) the same flag is trustworthy -> Shift+right-click.
    fresh = bot._handle_loot(snap, 5.25, 1280, 960, frame=frame)
    assert any(c.op == "mouse_click" and c.button == "right" for c in fresh.commands)
    assert bot.loot_clicked
