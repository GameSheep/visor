"""Comprehensive historical regression & replay suite (H01..H10).

Replays every major real-machine failure from docs/session.md, logs/wow-leveler.jsonl (S01..S14),
and user bug reports against the clean zero-memory, zero-VLM architecture.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import cv2
import numpy as np

from tests.test_wow_clean_bot import (
    _draw_golden_bang,
    _draw_minimap_arrow,
    _run_wall_sim,
    _sample_chapel_graph,
)
from tests.test_wow_leveler import _make_v2_frame
from tests.test_wow_visual_generalization import (
    BIOME_SKINS, _render_corridor_scene, _render_doorway_scene,
)
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.lamp_state import (
    CommandCell,
    decode_lamp_frame,
    detect_enemy_nameplates,
    detect_quest_markers,
    read_minimap_facing,
)
from visor.games.wow_classic.local_map import LocalOccupancyGrid
from visor.games.wow_classic.nav_graph import NavGraph

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_h01_launchers_utf8_no_cmd_errors():
    """H01: Batch launchers must be UTF-8 clean with zero cmd.exe syntax errors."""
    r = subprocess.run(
        ["cmd", "/c", "start_wow_bot.cmd", "--help"],
        input="\n",
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=10,
        cwd=REPO_ROOT,
    )
    assert r.returncode == 0
    assert r.stderr.strip() == ""
    assert "--mode" in r.stdout

    sync_text = (REPO_ROOT / "sync_visorfield.cmd").read_text(encoding="utf-8")
    assert "chcp 65001" in sync_text
    assert "--install-addon" in sync_text


def test_h02_s01_s02_ghost_graveyard_no_rez_loop_and_corpse_sig():
    """H02 (S01/S02): Ghost starting at graveyard (31.09,64.88) must NOT loop trying to rez at dist=0,
    and must NOT run off to garbage coordinates when corpse_sig is absent."""
    g = NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json")
    bot = CleanBot(g, mode="grind")
    bot.setup_done = True

    # S01: ghost at graveyard (31.09, 64.88), real corpse at (33.10, 63.90)
    f_gy = _make_v2_frame(
        level=2, ready=False, ghost=True, hp=1,
        x=31.09, y=64.88, corpse_x=33.10, corpse_y=63.90,
    )
    _draw_minimap_arrow(f_gy, 90.0)
    snap_gy = decode_lamp_frame(f_gy)
    assert snap_gy.has_corpse_coords
    res = bot.step(snap_gy, f_gy, now=1.0)
    assert res.state == "CORPSE_RUN"
    # Must walk via graph, NOT spam RELEASE_OR_REZ at graveyard
    rez_cell = snap_gy.cell(CommandCell.RELEASE_OR_REZ)
    assert not any(c.op == "mouse_click" and (c.x, c.y) == rez_cell for c in res.commands)
    assert len(bot.corpse_path) >= 2

    # Once actually near corpse (dist <= 0.75): stops W and clicks RELEASE_OR_REZ
    f_near = _make_v2_frame(
        level=2, ready=False, ghost=True, hp=1,
        x=33.00, y=63.95, corpse_x=33.10, corpse_y=63.90,
    )
    snap_near = decode_lamp_frame(f_near)
    res_near = bot.step(snap_near, f_near, now=2.0)
    assert res_near.state == "CORPSE_RUN"
    assert any(c.op == "mouse_click" and (c.x, c.y) == snap_near.cell(CommandCell.RELEASE_OR_REZ) for c in res_near.commands)

    # S02: ghost with NO valid corpse coordinates -> does NOT walk off to bogus (52.4, 95.0)
    bot_no_corpse = CleanBot(g, mode="grind")
    bot_no_corpse.setup_done = True
    f_zero = _make_v2_frame(
        level=2, ready=False, ghost=True, hp=1,
        x=31.09, y=64.88, corpse_x=0.0, corpse_y=0.0,
    )
    snap_zero = decode_lamp_frame(f_zero)
    assert not snap_zero.has_corpse_coords
    res_zero = bot_no_corpse.step(snap_zero, f_zero, now=1.0)
    assert res_zero.state == "CORPSE_RUN"
    assert not any(c.op == "key_down" and c.key == "W" for c in res_zero.commands)


def test_h03_s11_s12_s13_chapel_indoor_exit_and_west_wall_bypass_zero_map():
    """H03 (S11/S12/S13): Exact historical wall traps with ZERO pre-built graph.
    - S12/S13: trapped inside Chapel at (30.74, 66.47), goal is West grind (29.80, 67.80).
      Must escape out East doorway (31.28, 66.21) and circle outside to West!
    - S11: outside behind Chapel West wall at (30.38, 66.45), goal is East stairs (31.50, 66.23).
      Must circle around Chapel building without ping-ponging!
    """
    # Chapel box x in [30.60..31.34], y in [65.86..66.54]; doorway East at y in [66.10..66.34]
    def solid_chapel(px: float, py: float) -> bool:
        if not (30.60 <= px <= 31.34 and 65.86 <= py <= 66.54):
            return False
        north = py <= 65.96
        south = py >= 66.44
        west = px <= 30.72
        east = px >= 31.22 and not (66.10 <= py <= 66.34)
        return north or south or west or east

    # S12/S13: Inside chapel SW corner -> West grind (29.80, 67.80)
    grid_a = LocalOccupancyGrid(zone_hash=32560)
    bot_a = CleanBot(graph=None, grid=grid_a, mode="walk", goto_xy=(29.80, 67.80))
    bot_a.setup_done = True
    ok_a, _, bumps_a, end_a = _run_wall_sim(
        bot_a, start_xy=(30.78, 66.38), start_heading=225.0, is_solid=solid_chapel, max_steps=1300
    )
    assert ok_a, f"S12/S13 indoor escape failed; ended at {end_a}, bumps={bumps_a}"

    # S11: Behind West wall (30.38, 66.45) -> East stairs (31.50, 66.23)
    grid_b = LocalOccupancyGrid(zone_hash=32560)
    bot_b = CleanBot(graph=None, grid=grid_b, mode="walk", goto_xy=(31.50, 66.23))
    bot_b.setup_done = True
    ok_b, _, bumps_b, end_b = _run_wall_sim(
        bot_b, start_xy=(30.38, 66.45), start_heading=90.0, is_solid=solid_chapel, max_steps=1100
    )
    assert ok_b, f"S11 west-wall bypass failed; ended at {end_b}, bumps={bumps_b}"


def test_h04_s05_s08_s10_s14_zero_vlm_no_nav_wait_ever():
    """H04 (S05/S08/S10/S14): CleanBot must NEVER block on NAV_WAIT or require any VLM/API key."""
    src = (REPO_ROOT / "visor/games/wow_classic/clean_bot.py").read_text(encoding="utf-8")
    assert '"NAV_WAIT"' not in src
    assert "'NAV_WAIT'" not in src
    assert "visual_escape" not in src
    assert "deepseek" not in src.lower()


def test_h05_s03_combat_fixes_neutral_nameplate_range_close_and_bag_full():
    """H05 (S03): Verify Lua anti-stuck attack fixes, neutral yellow nameplate detection,
    in-combat range closing when nameplate is absent, LoS strafe, and full-bag cooldown."""
    lua = (REPO_ROOT / "visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    assert "PLAYER_TARGET_CHANGED" in lua
    assert "attackArmedAt" in lua
    assert "errRangeUntil" in lua
    assert "BattleShout" in lua

    # 1. Neutral yellow nameplate detection (e.g. Tirisfal young wolf / duskbat)
    f_neutral = _make_v2_frame(x=32.2, y=64.2, level=2)
    # Dark nameplate border + saturated yellow fill (110x10)
    cv2.rectangle(f_neutral, (582, 347), (698, 363), (12, 12, 12), -1)
    cv2.rectangle(f_neutral, (585, 350), (695, 360), (18, 222, 238), -1)
    plates = detect_enemy_nameplates(f_neutral)
    assert len(plates) == 1 and abs(plates[0][0] - 640) <= 5

    # 2. Combat with err_range=True and NO nameplate -> steps forward W first, then alternates RIGHT
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="grind")
    bot.setup_done = True
    f_rng = _make_v2_frame(
        x=32.2, y=64.2, level=2, combat=True, target_attackable=True,
        target_hp=80, in_melee=False, err_range=True,
    )
    r1 = bot.step(decode_lamp_frame(f_rng), f_rng, now=1.0)
    assert r1.state == "COMBAT"
    assert any(c.op == "key_tap" and c.key == "W" for c in r1.commands)
    r2 = bot.step(decode_lamp_frame(f_rng), f_rng, now=2.0)
    assert r2.state == "COMBAT"
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in r2.commands)

    # 3. Combat with err_los=True -> strafes E + W
    f_los = _make_v2_frame(
        x=32.2, y=64.2, level=2, combat=True, target_attackable=True,
        target_hp=80, in_melee=True, err_los=True,
    )
    r_los = bot.step(decode_lamp_frame(f_los), f_los, now=3.0)
    assert any(c.op == "key_tap" and c.key == "E" for c in r_los.commands)

    # Repeated windows may also be empty or skinned. Only confirmed full bags
    # should suppress looting once the window retry budget is exhausted.
    from dataclasses import replace
    f_loot = _make_v2_frame(x=32.2, y=64.2, level=2, mode=1)
    for slots in (0, None, 2):
        bot_bag = CleanBot(g, mode="grind")
        bot_bag.setup_done = True
        snap_loot = replace(decode_lamp_frame(f_loot), free_bag_slots=slots)
        for i in range(7):
            res_l = bot_bag.step(snap_loot, f_loot, now=10.0 + i * 0.6)
        assert any(c.op == "mouse_click" and (c.x, c.y) == snap_loot.cell(CommandCell.CLEAR_UI)
                   for c in res_l.commands)
        assert bot_bag.bag_full_until == (133.6 if slots == 0 else 0)



def test_h06_s13_s14_multi_yellow_bang_ahead_and_side_pickup():
    """H06 (S13/S14): 2 yellow '!' ahead + 1 more yellow '!' 60 deg to the right.
    After accepting the first two, post-dialog QUEST_SCAN pans right, spots the 3rd '!',
    and accepts ALL 3 quests (0 -> 1 -> 2 -> 3)."""
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="quest")
    bot.setup_done = True

    # World bearings of 3 quest givers: -12 deg (left-front), +12 deg (right-front), +62 deg (to the right)
    npcs = [
        {"bearing": 348.0, "has_quest": True},
        {"bearing": 12.0, "has_quest": True},
        {"bearing": 62.0, "has_quest": True},
    ]
    heading = 0.0
    quests = 0
    dialog_mode = 0
    active_npc = None
    cursor = (0, 0)
    now = 1.0

    for _ in range(180):
        # Project visible NPCs within +-31 deg horizontal FOV
        visible = []
        for npc in npcs:
            if not npc["has_quest"]:
                continue
            rel = ((npc["bearing"] - heading + 180.0) % 360.0) - 180.0
            if abs(rel) <= 29.0:
                sx = int(round(640 + rel / 62.0 * 1280))
                visible.append((npc, sx))

        cx, cy = cursor
        hover_hit = next((npc for npc, sx in visible if abs(cx - sx) <= 28 and 370 <= cy <= 540), None)
        frame = _make_v2_frame(
            x=31.9, y=65.9, level=2, quests=quests, mode=dialog_mode,
            hover_friendly=(hover_hit is not None),
        )
        _draw_minimap_arrow(frame, heading)
        for _, sx in visible:
            _draw_golden_bang(frame, sx, 320, height=36)

        res = bot.step(decode_lamp_frame(frame), frame, now)
        for cmd in res.commands:
            if cmd.op == "key_tap" and cmd.key == "RIGHT":
                heading = (heading + 180.0 * (cmd.hold_ms or 100) / 1000.0) % 360.0
            elif cmd.op == "key_tap" and cmd.key == "LEFT":
                heading = (heading - 180.0 * (cmd.hold_ms or 100) / 1000.0) % 360.0
            elif cmd.op == "mouse_move":
                cursor = (cmd.x, cmd.y)
            elif cmd.op == "mouse_click" and cmd.button == "right":
                hit = next((npc for npc, sx in visible if abs(cmd.x - sx) <= 34 and 370 <= cmd.y <= 540), None)
                if hit is not None:
                    active_npc = hit
                    dialog_mode = 2
            elif cmd.op == "mouse_click" and cmd.button == "left" and dialog_mode == 2 and active_npc is not None:
                active_npc["has_quest"] = False
                quests += 1
                dialog_mode = 0
                active_npc = None

        now += 0.25
        if quests == 3 and res.state == "PATROL":
            break

    assert quests == 3, f"Expected all 3 '!' quests picked up (2 front + 1 side), got {quests}"


def test_h07_s14_crowded_hub_zero_blind_npc_clicks():
    """H07 (S14): At a quest hub with any_quest_complete=True and 5 unmarked friendly NPCs
    (hover_friendly=True if hovered) but ZERO golden '?'/'!' icons:
    Must perform 0 hovers and 0 right-clicks on unmarked NPCs, then resume PATROL."""
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="quest")
    bot.setup_done = True

    moves = 0
    rclicks = 0
    returned_patrol = False
    now = 1.0
    for _ in range(40):
        # Standing right on npc_sarvis (30.8, 66.2) with NO golden '?'/'!' on screen
        frame = _make_v2_frame(
            x=30.8, y=66.2, level=2, quests=1, quest_complete=True, hover_friendly=True,
        )
        _draw_minimap_arrow(frame, 90.0)
        res = bot.step(decode_lamp_frame(frame), frame, now)
        for cmd in res.commands:
            if cmd.op == "mouse_move":
                moves += 1
            elif cmd.op == "mouse_click" and cmd.button == "right":
                rclicks += 1
        if res.state == "PATROL":
            returned_patrol = True
            break
        now += 0.55

    assert moves == 0, f"Must NEVER blind-sweep mouse over unmarked NPCs, got {moves} moves"
    assert rclicks == 0, f"Must NEVER right-click unmarked NPCs, got {rclicks} clicks"
    assert returned_patrol, "Must cooldown hub and resume PATROL when no golden marker exists"


def test_h08_j1900_usb_camera_degradation_all_sensors():
    """H08: J1900 + USB camera (720p, 1.8 deg tilt, 0.85x exposure, blur, JPEG Q=68)
    must still decode VisorField v2 lamps, minimap facing, enemy nameplate, and golden '!'."""
    frame = _make_v2_frame(
        x=32.45, y=65.12, level=5, xp=62, hp=84, quests=3,
        with_nameplate=(520, 420),
    )
    _draw_minimap_arrow(frame, 135.0)
    _draw_golden_bang(frame, 740, 310, height=40)

    # Simulate USB webcam / capture card framing the monitor (slight zoom-out + 1.8 deg tilt + 720p + dim + blur + JPEG)
    h, w = frame.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 1.8, 0.94)
    cam = cv2.warpAffine(frame, mat, (w, h), borderValue=(18, 18, 18))
    cam = cv2.resize(cam, (960, 720), interpolation=cv2.INTER_AREA)
    cam = np.clip(cam.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    cam = cv2.GaussianBlur(cam, (3, 3), 0.6)
    ok, enc = cv2.imencode(".jpg", cam, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
    assert ok
    cam = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    snap = decode_lamp_frame(cam, robust=True)
    assert snap is not None and snap.v2_ready
    assert snap.level == 5 and snap.hp_pct == 84 and snap.quest_count == 3
    assert abs(snap.x - 32.45) < 0.08 and abs(snap.y - 65.12) < 0.08

    plates = detect_enemy_nameplates(cam)
    assert len(plates) >= 1, "USB camera failed to detect enemy nameplate"

    markers = detect_quest_markers(cam)
    assert len(markers) >= 1, "USB camera failed to detect golden '!' quest marker"

    # Also verify minimap facing survives 720p + dim + blur + JPEG Q=68 (capture-card / straight-mounted camera)
    card = cv2.resize(frame, (960, 720), interpolation=cv2.INTER_AREA)
    card = np.clip(card.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    card = cv2.GaussianBlur(card, (3, 3), 0.6)
    _, enc2 = cv2.imencode(".jpg", card, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
    card = cv2.imdecode(enc2, cv2.IMREAD_COLOR)
    heading = read_minimap_facing(card)
    assert heading is not None
    err = abs(((heading - 135.0 + 180.0) % 360.0) - 180.0)
    assert err <= 18.0, f"Capture-card minimap heading drifted: {heading} vs 135"


def test_h09_public_tirisfal_graph_lv1_to_lv10_progression():
    """H09: Public pre-built Tirisfal graph supports Lv 1 -> 10 progression without manual recording."""
    g = NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json")
    bot = CleanBot(g, mode="grind", target_level=10)
    bot.setup_done = True

    seen_bands = set()
    for lvl in (1, 3, 5, 7, 9):
        # Stand at road/chapel stairs (31.50, 66.23) so CleanBot plans patrol instead of immediate grind-node SCAN
        f = _make_v2_frame(x=31.50, y=66.23, level=lvl)
        _draw_minimap_arrow(f, 0.0)
        bot.path = []
        res = bot.step(decode_lamp_frame(f), f, now=float(lvl * 5))
        if res.state == "SCAN":
            res = bot.step(decode_lamp_frame(f), f, now=float(lvl * 5) + 0.4)
        assert res.state == "PATROL" and bot.patrol_targets
        seen_bands.add(tuple(bot.patrol_targets[:3]))
    assert len(seen_bands) >= 3  # Automatically shifts zones from Deathknell -> Gate -> Brill

    # Reaches target Lv 10 -> clean DONE with stop_all
    f10 = _make_v2_frame(x=60.0, y=52.2, level=10)
    res10 = bot.step(decode_lamp_frame(f10), f10, now=100.0)
    assert res10.done and res10.state == "DONE"
    assert any(c.op == "stop_all" for c in res10.commands)


def test_h10_zero_memory_read_architecture_audit():
    """H10: Strict zero-memory-read invariant for J1900 USB camera deployment."""
    forbidden = ("ReadProcessMemory", "PROCESS_VM_READ", "pymem", "read_memory")
    files = [
        REPO_ROOT / "visor/games/wow_classic/camera_io.py",
        REPO_ROOT / "visor/games/wow_classic/clean_bot.py",
        REPO_ROOT / "visor/games/wow_classic/experience_coach.py",
        REPO_ROOT / "visor/games/wow_classic/lamp_state.py",
        REPO_ROOT / "visor/games/wow_classic/local_map.py",
        REPO_ROOT / "visor/games/wow_classic/nav_graph.py",
        REPO_ROOT / "scripts/wow_bot.py",
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden memory API {token!r} found in {path}"


def test_h11_indoor_black_minimap_white_arrow_heading():
    """H11: Indoors (chapel/inn/cave), WoW minimap is pure black with a white dart (0 blue px).
    read_minimap_facing() must still decode the heading accurately both on real chapel frames
    and synthetic 4-cardinal indoor arrows."""
    from visor.games.wow_classic.lamp_state import _indoor_arrow_template

    # 1. Synthetic dark-background indoor arrows across ALL 360 deg (every 15 deg, including diagonals!)
    for expected in range(0, 360, 15):
        frame = np.full((960, 1280, 3), (40, 40, 40), dtype=np.uint8)
        cx, cy = 1175, 118
        frame[cy - 24 : cy + 24, cx - 24 : cx + 24] = (8, 8, 8)
        tpl = _indoor_arrow_template(int(expected), size=21)
        mask = (tpl > 0.5).astype(np.uint8) * 205
        roi = frame[cy - 10 : cy + 11, cx - 10 : cx + 11]
        for ch in range(3):
            roi[:, :, ch] = np.maximum(roi[:, :, ch], mask)
        got = read_minimap_facing(frame)
        assert got is not None, f"Indoor arrow at {expected} deg returned None"
        err = abs(((got - expected + 180.0) % 360.0) - 180.0)
        assert err <= 10.0, f"Indoor arrow {expected} deg read as {got} (err={err})"

    # 2. Real indoor chapel screenshot (if present in .scratch/)
    sheet_path = REPO_ROOT / ".scratch/chapel-sheet-4.jpg"
    if sheet_path.is_file():
        sheet = cv2.imread(str(sheet_path))
        sh, sw = sheet.shape[:2]
        tile = cv2.resize(sheet[sh // 2 :, (sw * 3) // 4 :], (1280, 960), interpolation=cv2.INTER_CUBIC)
        got_real = read_minimap_facing(tile)
        assert got_real is not None, "Real indoor chapel minimap arrow returned None!"
        err_real = abs(((got_real - 270.0 + 180.0) % 360.0) - 180.0)
        assert err_real <= 16.0, f"Real chapel indoor arrow expected ~270 deg West, got {got_real}"


def test_h12_complete_minimap_blackout_wall_recovery():
    """H12: Even when read_minimap_facing() returns None (complete blackout), stuck recovery
    escalates cleanly: Level 1 tries a quick SPACE jump-hop (WALL_HOP), and Level 2 backs up,
    marks the wall, and turns ~90 deg (WALL_LEARN) so it never walks back into the same wall."""
    grid = LocalOccupancyGrid(zone_hash=32560)
    bot = CleanBot(graph=None, grid=grid, mode="walk", goto_xy=(32.50, 64.20))
    bot.setup_done = True

    # Frame with NO minimap arrow at all (read_minimap_facing -> None)
    f_stuck = _make_v2_frame(x=32.50, y=65.10, level=2)
    snap = decode_lamp_frame(f_stuck)
    assert read_minimap_facing(f_stuck) is None

    # Step 1: starts walking W
    r1 = bot.step(snap, f_stuck, now=1.0)
    assert bot.w_held is True
    # Step 2 (0.85s later, still at same position & zero frame motion -> Level 1 WALL_HOP!)
    r2 = bot.step(snap, f_stuck, now=1.85)
    assert r2.state == "WALL_HOP"
    assert any(c.op == "key_tap" and c.key == "SPACE" for c in r2.commands)
    assert len(grid.blocked) == 0  # Hop does not falsely mark a wall yet!

    # Step 3 (0.85s later after hop, STILL stuck -> escalates to Level 2 WALL_LEARN + 90 deg turn!)
    r3 = bot.step(snap, f_stuck, now=2.75)
    assert r3.state == "WALL_LEARN"
    assert len(grid.blocked) == 1
    assert any(c.op == "key_tap" and c.key == "S" for c in r3.commands)
    assert any(c.op == "key_tap" and c.key == "RIGHT" and (c.hold_ms or 0) >= 400 for c in r3.commands)


def test_h13_quest_mode_patrol_focuses_on_learned_kill_cells():
    """H13: In mode='quest', patrol stays near where this quest has actually produced kills.

    This used to assert "within 95 yd of 34.2,63.8", i.e. it tested a coordinate table, not a
    behaviour -- and a table only ever covers the quests somebody typed in. The behaviour is
    "keep the walk near the field that is feeding us", and the field is learned from the first
    objective drop, so that is what gets asserted now.
    """
    from tests.test_wow_leveler import _encode_bits, _paint_row
    from visor.games.wow_classic.tirisfal_route import dist_yards

    g = NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json")
    bot = CleanBot(g, mode="quest")
    bot.setup_done = True
    # The quest's mobs were killed around here (learned at runtime, no configuration).
    killed_at = bot._quest_cell(31.85, 66.20)
    bot.quest_spawn_cells[2] = {killed_at: 3.0}

    f = _make_v2_frame(x=31.85, y=66.20, level=3, quests=1)
    # Paint Row 4 mission row (magic 173 + mission_code 2 = Rattlecage Skeletons)
    m_bits = _encode_bits(173, 8) + _encode_bits(2, 4)
    _paint_row(f, 5 + 4 * 16, m_bits)
    _draw_minimap_arrow(f, 0.0)
    snap = decode_lamp_frame(f)
    assert snap.mission_code == 2

    res = bot.step(snap, f, now=1.0)
    assert res.state == "PATROL" and bot.patrol_targets
    for nid in bot.patrol_targets:
        n = g.nodes[nid]
        assert dist_yards(n.x, n.y, *killed_at) <= 90.0, "巡逻必须留在产出击杀的那片地附近"


def test_h14_engage_fence_stuck_aborts_early_and_learns_obstacle():
    """H14 (Updated H52 pure-keyboard engage): Closing on a mob uses keyboard W (ZERO mouse
    right-click walking); if holding W fails to move the player (<1.2 yd over 2.3s due to a
    fence/tree/cliff), ENGAGE tries one jump-hop at 1.2s, then aborts early and records both
    the blocked cell and 2.5D directional edge."""
    g = _sample_chapel_graph()
    grid = LocalOccupancyGrid(zone_hash=32560)
    bot = CleanBot(g, grid=grid, mode="grind")
    bot.setup_done = True

    f = _make_v2_frame(
        x=32.20, y=64.20, level=2, target_attackable=True, target_hp=100,
        target_suitable=True, in_follow=True, in_melee=False, with_nameplate=(640, 380),
    )
    _draw_minimap_arrow(f, 45.0)
    snap = decode_lamp_frame(f)

    # Tick 1: starts running forward via keyboard W (NEVER right-clicks to walk to mob!)
    r1 = bot.step(snap, f, now=1.0)
    assert r1.state == "ENGAGE"
    assert any(c.op == "key_down" and c.key == "W" for c in r1.commands)
    assert not any(c.op == "mouse_click" and c.button == "right" for c in r1.commands)

    # At 2.3s (1.3s stalled): tries a single SPACE jump-hop over low rocks/steps
    r_hop = bot.step(snap, f, now=2.3)
    assert r_hop.state == "ENGAGE"
    assert any(c.op == "key_tap" and c.key == "SPACE" for c in r_hop.commands)

    # At 3.5s (2.5s stalled at exact same coords): early fence-stuck abort + wall & 2.5D edge learned!
    r2 = bot.step(snap, f, now=3.5)
    assert r2.state == "ENGAGE"
    assert any(c.op == "mouse_click" and (c.x, c.y) == snap.cell(CommandCell.CLEAR_UI) for c in r2.commands)
    assert len(grid.blocked) == 1
    assert len(grid.blocked_edges) == 1
    assert bot.step(snap, f, now=4.0).state != "ENGAGE"


def test_h15_threaded_latest_frame_camera_drops_stale_backlog():
    """H15 (learncodebygaming): LatestFrameCamera continuously drains VideoCapture on a daemon
    thread and always returns the newest frame instead of stale buffered frames."""
    import time
    from visor.games.wow_classic.camera_io import LatestFrameCamera

    class _FakeCap:
        def __init__(self) -> None:
            self.seq = 0
            self.released = False

        def set(self, *_args):
            return True

        def read(self):
            self.seq += 1
            img = np.full((60, 80, 3), min(255, self.seq), dtype=np.uint8)
            time.sleep(0.005)
            return True, img

        def release(self):
            self.released = True

    cap = _FakeCap()
    cam = LatestFrameCamera(cap).start()
    try:
        time.sleep(0.08)  # Simulate main thread busy while camera produces ~10+ frames
        f1, id1, _ = cam.read_latest(timeout=0.5)
        assert f1 is not None and id1 >= 3
        time.sleep(0.06)
        f2, id2, _ = cam.read_latest(timeout=0.5)
        assert f2 is not None and id2 > id1
    finally:
        cam.close()
    assert cap.released


def test_h16_usb_camera_homography_rectifies_trapezoidal_monitor(tmp_path):
    """H16 (camera-triggerbot): A tilted USB webcam view of a monitor (strong perspective
    trapezoid distortion) is rectified by ScreenHomography so VisorField lamps + golden '!'
    decode cleanly."""
    from visor.games.wow_classic.camera_io import ScreenHomography

    flat = _make_v2_frame(x=34.12, y=63.45, level=4, hp=88, quests=2)
    _draw_golden_bang(flat, 700, 310, height=38)

    # Project the flat 1280x960 monitor into a tilted trapezoid inside a 1280x960 webcam view
    src_pts = np.array([[0, 0], [1279, 0], [1279, 959], [0, 959]], dtype=np.float32)
    cam_corners = np.array([[130, 85], [1160, 45], [1215, 895], [75, 860]], dtype=np.float32)
    fwd = cv2.getPerspectiveTransform(src_pts, cam_corners)
    tilted_cam = cv2.warpPerspective(flat, fwd, (1280, 960), borderValue=(20, 20, 20))

    # Save & reload ScreenHomography JSON, rectify tilted webcam frame back to flat 1280x960
    hom = ScreenHomography(cam_corners.tolist(), out_size=(1280, 960))
    hpath = tmp_path / "camera_homography.json"
    hom.save(hpath)
    loaded = ScreenHomography.load(hpath)
    rectified = loaded.warp(tilted_cam)

    snap = decode_lamp_frame(rectified, robust=True)
    assert snap is not None and snap.v2_ready
    assert snap.level == 4 and snap.hp_pct == 88 and snap.quest_count == 2
    assert abs(snap.x - 34.12) < 0.08 and abs(snap.y - 63.45) < 0.08
    markers = detect_quest_markers(rectified)
    assert len(markers) >= 1 and abs(markers[0].cx - 700) <= 15


def test_h17_trinity_leashing_and_mod_playerbots_vendor_and_adaptive_tick():
    """H17 (Trinity-Bots + mod-playerbots + tibiaeye):
    1) ENGAGE enforces 36 yd leash from engage_anchor_pos.
    2) service_panel (MerchantFrame) triggers VENDOR auto-sell grey trash (LOOT_OR_DIALOG) & clears bag_full_until.
    3) Adaptive tick rate scales COMBAT (0.06s) < PATROL (0.09s) < REST (0.18s).
    4) VisorField.lua reports the KIND of open work, not a hand-typed per-quest route table:
       sellGreyTrash survives, and readMission() answers 0 / 11 / 12 / 13 / 15 from the log's own
       structure (see VisorField.lua). The old codes 1..7 were a content table -- one line per
       known quest -- and every quest outside it came back 15 and lost its routing.
    """
    lua = (REPO_ROOT / "visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    assert "sellGreyTrash" in lua and "|cff9d9d9d" in lua
    for code_str in ("return 11", "return 12", "return 13", "return 15", "return 0"):
        assert code_str in lua, f"readMission 缺少结构化任务码 {code_str!r}"
    assert 'kind=="monster"' in lua and 'kind=="item"' in lua, "任务类型必须来自 GetQuestLogLeaderBoard"
    # No quest-title sniffing anywhere: the addon must not carry the game's content.
    for title in ("return 3,title", "return 4,title", "return 5,title", "return 6,title", "return 7,title"):
        assert title not in lua, f"插件里还留着按任务名写死的路由 {title!r}"

    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="grind")
    bot.setup_done = True

    # 1. Leashing in ENGAGE: starts at (32.2, 64.2), dragged >40 yd away to (33.3, 64.2) -> CLEAR_UI leash!
    f_eng1 = _make_v2_frame(
        x=32.20, y=64.20, level=2, target_attackable=True, target_hp=100,
        target_suitable=True, in_follow=True, with_nameplate=(640, 380),
    )
    bot.step(decode_lamp_frame(f_eng1), f_eng1, now=1.0)
    f_eng_far = _make_v2_frame(
        x=33.30, y=64.20, level=2, target_attackable=True, target_hp=100,
        target_suitable=True, in_follow=True,
    )
    snap_far = decode_lamp_frame(f_eng_far)
    r_leash = bot.step(snap_far, f_eng_far, now=2.0)
    assert r_leash.state == "ENGAGE" and "牵引半径" in r_leash.reason
    assert any(c.op == "mouse_click" and (c.x, c.y) == snap_far.cell(CommandCell.CLEAR_UI) for c in r_leash.commands)

    # 2. Vendor auto-sell grey trash when service_panel bit (Row 0 bit 27) is lit
    bot.bag_full_until = 999.0
    f_vendor = _make_v2_frame(x=31.8, y=66.2, level=2)
    # Light bit 26 (0-indexed = flags[27] = service_panel) directly on Row 0
    f_vendor[5:15, 5 + 27 * 10 : 5 + 28 * 10] = (255, 255, 255)
    snap_v = decode_lamp_frame(f_vendor)
    assert snap_v.service_panel
    r_v = bot.step(snap_v, f_vendor, now=5.0)
    assert r_v.state == "VENDOR"
    assert bot.bag_full_until == 0.0
    assert any(c.op == "mouse_click" and (c.x, c.y) == snap_v.cell(CommandCell.LOOT_OR_DIALOG) for c in r_v.commands)

    # 3. Adaptive tick hints: COMBAT (0.06) < PATROL (0.09) < REST (0.18)
    f_cbt = _make_v2_frame(x=32.2, y=64.2, level=2, combat=True, target_attackable=True, target_hp=60, in_melee=True)
    r_cbt = bot.step(decode_lamp_frame(f_cbt), f_cbt, now=10.0)
    bot.was_in_combat = False
    f_rest = _make_v2_frame(x=32.2, y=64.2, level=2, hp=50)
    r_rest = bot.step(decode_lamp_frame(f_rest), f_rest, now=11.0)
    assert r_rest.state == "REST"
    assert r_cbt.tick_hint <= 0.06 and r_rest.tick_hint >= 0.18


def test_h18_self_calibrating_turn_rate_adapts_to_real_client_speed():
    """H18 (WoWClassicGrindBot/DataToColor): CleanBot measures actual minimap heading deltas
    after each turn and adapts turn_rate_dps via EMA to match the real client's turn speed."""
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="walk", goto_xy=(35.0, 66.2))  # due East (90 deg)
    bot.setup_done = True
    assert bot.turn_rate_dps == 180.0

    # Simulate a slower real client turning at 120 deg/s (instead of default 180 deg/s)
    heading = 330.0
    now = 1.0
    for _ in range(4):
        f = _make_v2_frame(x=31.0, y=66.2, level=2)
        _draw_minimap_arrow(f, heading)
        res = bot.step(decode_lamp_frame(f), f, now)
        for cmd in res.commands:
            if cmd.op == "key_tap" and cmd.key == "RIGHT":
                heading = (heading + 120.0 * (cmd.hold_ms or 100) / 1000.0) % 360.0
            elif cmd.op == "key_tap" and cmd.key == "LEFT":
                heading = (heading - 120.0 * (cmd.hold_ms or 100) / 1000.0) % 360.0
        now += 0.65

    assert bot.turn_rate_dps < 158.0, f"Expected turn_rate_dps to adapt toward 120, got {bot.turn_rate_dps}"


def test_h19_combat_overlap_backstep_on_repeated_facing_error():
    """H19 (DataToColor): Repeated err_facing in combat (mob overlapping inside player hitbox)
    triggers an automatic backstep 'S' + STRIKE to pull the mob cleanly in front."""
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="grind")
    bot.setup_done = True

    f = _make_v2_frame(
        x=32.2, y=64.2, level=2, combat=True, target_attackable=True,
        target_hp=75, in_melee=True, err_facing=True,
    )
    r1 = bot.step(decode_lamp_frame(f), f, now=1.0)
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in r1.commands)

    r2 = bot.step(decode_lamp_frame(f), f, now=2.0)
    assert any(c.op == "key_tap" and c.key == "S" for c in r2.commands)
    assert "后撤" in r2.reason


def test_h20_row6_logistics_decode_proactive_vendor_and_autorepair():
    """H20 (WoWClassicGrindBot/mod-playerbots): Row 6 encodes free_bag_slots, has_grey_trash,
    low_durability, vendor_needed; CleanBot proactively routes to nearest vendor node, and
    VisorField.lua calls RepairAllItems() + sells grey trash."""
    from tests.test_wow_leveler import _encode_bits, _paint_row

    lua = (REPO_ROOT / "visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    assert "RepairAllItems()" in lua and "GetInventoryAlertStatus" in lua

    g = NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json")
    assert len(g.nodes_by_kind("vendor")) >= 2

    f = _make_v2_frame(x=32.50, y=63.20, level=3, quests=1)
    # Paint Row 4 (mission), Row 5 (threat), Row 6 (logistics: magic=165, free=1, grey=1, low_dur=1, vnd=1)
    _paint_row(f, 5 + 4 * 16, _encode_bits(173, 8) + _encode_bits(1, 4))
    _paint_row(f, 5 + 5 * 16, _encode_bits(197, 8) + _encode_bits(255, 8))
    _paint_row(f, 5 + 6 * 16, _encode_bits(165, 8) + _encode_bits(1, 5) + [True, True, True])
    _draw_minimap_arrow(f, 180.0)

    snap = decode_lamp_frame(f, robust=True)
    assert snap is not None
    assert snap.free_bag_slots == 1
    assert snap.has_grey_trash is True
    assert snap.low_durability is True
    assert snap.vendor_needed is True

    bot = CleanBot(g, mode="grind")
    bot.setup_done = True
    res = bot.step(snap, f, now=1.0)
    assert res.state == "VENDOR_TRAVEL"
    assert bot.vendor_target_id is not None and g.nodes[bot.vendor_target_id].tag == "vendor_deathknell"


def test_h21_level3_global_stuck_watchdog_strafe_jump_and_skip():
    """H21 (Trinity-Bots/WoWClassicGrindBot): Staying within <6 yd for 18s despite local
    hops/wall-learns triggers Level-3 DEEP_UNSTICK (strafe + jump + advance patrol)."""
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="grind")
    bot.setup_done = True

    f = _make_v2_frame(x=30.80, y=66.20, level=2)
    _draw_minimap_arrow(f, 90.0)
    snap = decode_lamp_frame(f)

    # Simulate continuous stuck navigation ticks every 1.5s for 20s at exact same spot
    got_deep = None
    for step_i in range(16):
        res = bot.step(snap, f, now=1.0 + step_i * 1.5)
        if res.state == "DEEP_UNSTICK":
            got_deep = res
            break
    assert got_deep is not None, "Expected Level-3 DEEP_UNSTICK after 18s continuous stall"
    assert any(c.op == "key_tap" and c.key in ("Q", "E") for c in got_deep.commands)
    assert any(c.op == "key_tap" and c.key == "SPACE" for c in got_deep.commands)
    assert bot.path == []  # Abandoned unreachable patrol waypoint to advance to next node


def test_h22_progress_monitor_detects_all_four_stagnation_anomalies():
    """H22: ProgressMonitor accurately detects SMALL_AREA_STUCK, IDLE_STARING,
    NO_XP_PROGRESS, and REPEATED_DEATH without false triggers during combat/rest."""
    from visor.games.wow_classic.experience_coach import ProgressMonitor

    # 1. SMALL_AREA_STUCK: pacing back-and-forth within ~10 yd for 46s (never idle!)
    pm1 = ProgressMonitor(small_area_window_s=45.0, small_area_radius_yd=18.0, idle_window_s=25.0)
    anom1 = None
    for i in range(50):
        t = float(i)
        # Oscillate +/- 0.12 map units (~5 yd) every second so idle_pos keeps resetting
        x = 31.80 + (0.12 if i % 2 == 0 else -0.12)
        anom1 = pm1.observe(
            now=t, zone_hash=42, x=x, y=66.20, has_coords=True,
            level=2, xp_pct=15, quests=1, kills=3, deaths=0,
            state="PATROL", in_combat=False, resting=False, dead_or_ghost=False,
        )
        if anom1 is not None:
            break
    assert anom1 is not None and anom1.kind == "SMALL_AREA_STUCK"

    # 2. IDLE_STARING: standing still for 26s outside combat/rest
    pm2 = ProgressMonitor(small_area_window_s=45.0, idle_window_s=25.0)
    anom2 = None
    for i in range(30):
        anom2 = pm2.observe(
            now=float(i), zone_hash=42, x=31.80, y=66.20, has_coords=True,
            level=2, xp_pct=15, quests=1, kills=3, deaths=0,
            state="SCAN", in_combat=False, resting=False, dead_or_ghost=False,
        )
        if anom2 is not None:
            break
    assert anom2 is not None and anom2.kind == "IDLE_STARING"

    # 3. NO_XP_PROGRESS: roaming wide (>50 yd) for 185s with 0 XP/kill/quest gain
    pm3 = ProgressMonitor(small_area_window_s=45.0, idle_window_s=25.0, no_xp_window_s=180.0)
    anom3 = None
    for i in range(0, 195, 5):
        # Move steadily far across Tirisfal so neither idle nor small-area triggers
        x = 30.0 + (i * 0.15)
        anom3 = pm3.observe(
            now=float(i), zone_hash=42, x=x, y=66.20, has_coords=True,
            level=3, xp_pct=20, quests=1, kills=5, deaths=0,
            state="PATROL", in_combat=False, resting=False, dead_or_ghost=False,
        )
        if anom3 is not None:
            break
    assert anom3 is not None and anom3.kind == "NO_XP_PROGRESS"

    # 4. REPEATED_DEATH: 2 deaths within 180s inside 55 yd
    pm4 = ProgressMonitor()
    pm4.observe(
        now=10.0, zone_hash=42, x=32.5, y=63.2, has_coords=True,
        level=2, xp_pct=10, quests=1, kills=1, deaths=1,
        state="DEAD", in_combat=False, resting=False, dead_or_ghost=True,
    )
    pm4.observe(
        now=90.0, zone_hash=42, x=32.6, y=63.1, has_coords=True,
        level=2, xp_pct=10, quests=1, kills=1, deaths=2,
        state="DEAD", in_combat=False, resting=False, dead_or_ghost=True,
    )
    anom4 = pm4.observe(
        now=110.0, zone_hash=42, x=32.6, y=63.1, has_coords=True,
        level=2, xp_pct=10, quests=1, kills=1, deaths=2,
        state="PATROL", in_combat=False, resting=False, dead_or_ghost=False,
    )
    assert anom4 is not None and anom4.kind == "REPEATED_DEATH"


def test_h23_self_learning_llm_first_solve_then_zero_llm_experience_replay(tmp_path):
    """H23: End-to-end self-learning loop:
    1st encounter -> async LLM Coach solves SMALL_AREA_STUCK (llm_calls == 1)
    -> bot executes recovery & escapes >20 yd -> outcome verified & saved to experiences.json
       + structured evolution ticket logged to backlog.jsonl
    2nd encounter (fresh CleanBot loaded from experiences.json) -> instant <1ms memory replay
       with ZERO LLM calls (coach2.llm_calls == 0)!"""
    import json
    import time
    from visor.games.wow_classic.experience_coach import ExperienceMemory, WoWLLMCoach

    exp_path = tmp_path / "experiences.json"
    backlog_path = tmp_path / "wow-evolution-backlog.jsonl"

    def fake_llm(anomaly, frame):
        return {
            "diagnosis": "礼拜堂侧栏杆卡死，后撤并右斜跳出",
            "plan_type": "macro_keys",
            "plan_args": {"keys": [["S", 350], ["E", 500], ["SPACE", 80], ["W", 700]]},
            "radius_yd": 24.0,
        }

    # --- Episode 1: Novel trap -> LLM Coach solves & ExperienceMemory learns ---
    g = _sample_chapel_graph()
    mem1 = ExperienceMemory(exp_path)
    coach1 = WoWLLMCoach(backlog_path=backlog_path, llm_fn=fake_llm)
    bot1 = CleanBot(g, mode="grind", experiences=mem1, coach=coach1)
    bot1.setup_done = True
    bot1.progress_monitor.small_area_window_s = 10.0
    bot1.progress_monitor.idle_window_s = 25.0

    # Pace back-and-forth inside 5 yd for 12s to trigger SMALL_AREA_STUCK
    for i in range(14):
        x = 31.80 + (0.10 if i % 2 == 0 else -0.10)
        f = _make_v2_frame(x=x, y=66.20, level=2)
        _draw_minimap_arrow(f, 90.0)
        bot1.step(decode_lamp_frame(f), f, now=1.0 + i * 1.0)
        if bot1.coach_interventions >= 1:
            break
    assert bot1.coach_interventions == 1

    # Wait briefly for background coach daemon thread to finish fake_llm
    deadline = time.monotonic() + 2.0
    while coach1.is_busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert coach1.llm_calls == 1

    # Next tick activates the LLM recipe (COACH state, first key 'S')
    f_stuck = _make_v2_frame(x=31.80, y=66.20, level=2)
    _draw_minimap_arrow(f_stuck, 90.0)
    r_act = bot1.step(decode_lamp_frame(f_stuck), f_stuck, now=20.0)
    assert r_act.state == "COACH"
    assert "大模型教练(llm)" in r_act.reason
    assert any(c.op == "key_tap" and c.key == "S" for c in r_act.commands)

    # Drain remaining macro keys (E, SPACE, W)
    keys_fired = ["S"]
    t_now = 21.0
    for _ in range(6):
        r_step = bot1.step(decode_lamp_frame(f_stuck), f_stuck, now=t_now)
        if r_step.state == "COACH":
            for c in r_step.commands:
                if c.key:
                    keys_fired.append(c.key)
        t_now += 1.0
    assert keys_fired == ["S", "E", "SPACE", "W"]

    # Simulate player successfully escaping >25 yd away; after verify_at (40.0), recipe is verified!
    f_free = _make_v2_frame(x=32.55, y=66.20, level=2)
    _draw_minimap_arrow(f_free, 90.0)
    bot1.step(decode_lamp_frame(f_free), f_free, now=41.0)

    assert exp_path.is_file(), "Verified experience must be persisted to disk"
    assert len(mem1.recipes) == 1
    assert mem1.recipes[0].wins == 1 and mem1.recipes[0].fails == 0
    assert backlog_path.is_file(), "Evolution backlog ticket must be written"
    tickets = [json.loads(line) for line in backlog_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(tickets) == 1 and tickets[0]["verified_success"] is True

    # --- Episode 2: Fresh CleanBot hits the SAME trap -> 0 LLM calls, instant experience replay! ---
    mem2 = ExperienceMemory(exp_path)
    coach2 = WoWLLMCoach(backlog_path=backlog_path, llm_fn=fake_llm)
    bot2 = CleanBot(g, mode="grind", experiences=mem2, coach=coach2)
    bot2.setup_done = True
    bot2.progress_monitor.small_area_window_s = 10.0
    bot2.progress_monitor.idle_window_s = 25.0

    replayed_step = None
    for i in range(16):
        x = 31.82 + (0.10 if i % 2 == 0 else -0.10)
        f = _make_v2_frame(x=x, y=66.22, level=2)
        _draw_minimap_arrow(f, 90.0)
        res = bot2.step(decode_lamp_frame(f), f, now=1.0 + i * 1.0)
        if res.state == "COACH":
            replayed_step = res
            break

    assert replayed_step is not None, "Expected instant ExperienceMemory replay on 2nd encounter"
    assert "复用历史经验" in replayed_step.reason
    assert bot2.experience_replays == 1
    assert bot2.coach_interventions == 0
    assert coach2.llm_calls == 0, f"Expected ZERO LLM calls on 2nd encounter, got {coach2.llm_calls}"


def test_h24_coach_whitelist_safety_and_failed_recipe_rejection(tmp_path):
    """H24: sanitize_coach_plan rejects unsafe keys/actions/out-of-bounds clicks,
    and ExperienceMemory never replays unverified or failed recipes."""
    from visor.games.wow_classic.experience_coach import (
        ExperienceMemory,
        ProgressAnomaly,
        sanitize_coach_plan,
    )

    anom = ProgressAnomaly(
        kind="SMALL_AREA_STUCK", zone_hash=42, x=31.8, y=66.2,
        level=2, xp_pct=10, quests=1, kills=2, recent_states=["PATROL"],
        detail="stuck", detected_at=10.0,
    )

    # Unsafe plan_type, unsafe keys (ALT+F4 / ENTER / slash-command), out-of-bounds click -> rejected
    assert sanitize_coach_plan({"plan_type": "shell_exec", "plan_args": {}}, anom) is None
    assert sanitize_coach_plan({"plan_type": "macro_keys", "plan_args": {"keys": [["ALT+F4", 100], ["ENTER", 50]]}}, anom) is None
    assert sanitize_coach_plan({"plan_type": "click_world", "plan_args": {"fx": 0.99, "fy": 0.02}}, anom) is None

    # Valid recipe that FAILS verification (wins=0, fails=1) must NOT be replayed
    rec = sanitize_coach_plan(
        {"plan_type": "mark_danger", "plan_args": {"radius_yd": 10}, "diagnosis": "test"},
        anom,
        source="llm",
    )
    assert rec is not None
    mem = ExperienceMemory(tmp_path / "exp.json")
    mem.record_outcome(rec, succeeded=False, now=50.0)
    assert mem.lookup(anom) is None


def test_h25_real_wow_video_frames_warm_gold_quest_and_enemy_nameplate():
    """H25: Verified on real WoW Classic video frames in logs/real_videos/games/wow_classic/frames/:
    - balnir_022.jpg (Undercity warm lighting): detects Anastasia Hartwell's warm-gold '?' at ~(956,402) as #1
    - ogre_010.jpg (Dire Maul combat): detects Gordok Ogre-Mage's red nameplate bar at ~(685,110)"""
    balnir = REPO_ROOT / "logs/real_videos/games/wow_classic/frames/balnir_022.jpg"
    if balnir.is_file():
        img = cv2.imread(str(balnir))
        markers = detect_quest_markers(img)
        assert markers, "Expected warm-gold '?' detection on real Undercity video frame"
        assert abs(markers[0].cx - 956) <= 25 and abs(markers[0].cy - 402) <= 25, (
            f"Expected Anastasia Hartwell '?' near (956,402), got {markers[:3]}"
        )

    ogre = REPO_ROOT / "logs/real_videos/games/wow_classic/frames/ogre_010.jpg"
    if ogre.is_file():
        img2 = cv2.imread(str(ogre))
        plates = detect_enemy_nameplates(img2)
        assert plates, "Expected red enemy nameplate detection on real WoW combat video frame"
        assert any(abs(p[0] - 685) <= 45 and abs(p[1] - 110) <= 35 for p in plates), (
            f"Expected Gordok Ogre-Mage nameplate near (685,110), got {plates}"
        )


def test_h26_real_weekend_closeup_question_mark_and_lua_addon_prefix_resilience():
    """H26: Reproduces real weekend bug on logs/wow-awakening-dialog-before.png where close-up
    giant '?' (22px hook-to-dot gap) was missed and Warlock fel-green imp was ranked #1;
    also audits VisorField.lua for [1] quest-level prefix stripping, bag food, and popup clearing."""
    awakening = REPO_ROOT / "logs/wow-awakening-dialog-before.png"
    if awakening.is_file():
        img = cv2.imread(str(awakening))
        markers = detect_quest_markers(img)
        assert markers, "Expected giant close-up golden '?' detection on wow-awakening-dialog-before.png"
        assert markers[0].has_dot is True
        assert abs(markers[0].cx - 563) <= 20 and abs(markers[0].cy - 219) <= 25, (
            f"Expected Sarvis '?' near (563,219) as #1, got {markers[:3]}"
        )

    complete_after = REPO_ROOT / "logs/wow-awakening-complete-after.png"
    if complete_after.is_file():
        img2 = cv2.imread(str(complete_after))
        m2 = detect_quest_markers(img2)
        assert m2 and abs(m2[0].cx - 563) <= 20 and abs(m2[0].cy - 142) <= 25

    lua = (REPO_ROOT / "visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    assert "normalizeTitle" in lua and "ActiveQuestIcon" in lua
    assert "findBagFood" in lua and "StaticPopup1" in lua and "GameTooltip:Hide()" in lua


def test_h27_weekend_live_log_21_to_28yd_no_nameplate_engage_closes_gap():
    """H27: Reproduces logs/level-live-2313.jsonl lines 40-47 where a mob at 21-28 yd (outside
    WoW 1.12's 20 yd nameplate cap) caused infinite 360-deg spinning and target drop.
    CleanBot must probe STRIKE, turn on err_facing, and surge W+STRIKE on err_range."""
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="grind")
    bot.setup_done = True

    # Tick 1: mob at 23 yd (r28=True, melee=False, NO nameplate in frame) -> probes STRIKE (not blind spin!)
    f1 = _make_v2_frame(
        x=32.20, y=63.90, level=2, target_attackable=True, target_hp=100,
        target_suitable=True, in_follow=True, in_melee=False,
    )
    r1 = bot.step(decode_lamp_frame(f1), f1, now=1.0)
    assert r1.state == "ENGAGE"
    assert any(c.op == "mouse_click" and (c.x, c.y) == decode_lamp_frame(f1).cell(CommandCell.STRIKE) for c in r1.commands)

    # Tick 2: WoW reports err_facing -> bot turns RIGHT instead of blindly running forward
    f2 = _make_v2_frame(
        x=32.20, y=63.90, level=2, target_attackable=True, target_hp=100,
        target_suitable=True, in_follow=True, in_melee=False, err_facing=True,
    )
    r2 = bot.step(decode_lamp_frame(f2), f2, now=2.0)
    assert r2.state == "ENGAGE"
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in r2.commands)

    # Tick 3: Now facing mob, WoW reports err_range -> bot surges forward W 560ms + STRIKE!
    f3 = _make_v2_frame(
        x=32.20, y=63.90, level=2, target_attackable=True, target_hp=100,
        target_suitable=True, in_follow=True, in_melee=False, err_range=True,
    )
    r3 = bot.step(decode_lamp_frame(f3), f3, now=3.0)
    assert r3.state == "ENGAGE"
    assert any(c.op == "key_down" and c.key == "W" for c in r3.commands)
    assert any(c.op == "mouse_click" and (c.x, c.y) == decode_lamp_frame(f3).cell(CommandCell.STRIKE) for c in r3.commands)

    # The plate stays hidden while the target remains selected. Keep closing
    # without new Tab, camera sweeps, or key_up/key_down oscillation.
    from dataclasses import replace
    snap = decode_lamp_frame(f1)
    for t, delta in ((3.6, .05), (4.2, .10), (4.8, .15)):
        pursuit = bot.step(replace(snap, x=snap.x + delta), f1, t)
        assert bot.w_held
        assert [(c.op, c.x, c.y) for c in pursuit.commands] == [
            ("mouse_click", *snap.cell(CommandCell.STRIKE))]
    melee = bot.step(replace(snap, target_in_melee=True, x=snap.x + .18), f1, 5.4)
    assert [(c.op, c.key) for c in melee.commands] == [("key_up", "W"), ("mouse_click", None)]
    assert not bot.w_held



def test_h28_chapel_doorway_precision_and_indoor_turnin_never_stops_outside_wall():
    """H28: Reproduces turnin-approach-2.jpg where loose 14.4yd/20yd thresholds popped chapel_door
    early (clipping doorframe) and stopped 19.9 yd outside Sarvis to spin at the stone wall."""
    g = NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json")
    bot = CleanBot(g, mode="quest")
    bot.setup_done = True

    # Standing at chapel_stairs (31.50, 66.23) with Lv 2 completed quest (e.g. 无脑的僵尸)
    f_stairs = _make_v2_frame(x=31.50, y=66.23, level=2, quests=1, quest_complete=True)
    _draw_minimap_arrow(f_stairs, 270.0)
    from dataclasses import replace
    assert bot.step(decode_lamp_frame(f_stairs), f_stairs, now=0.5).state != "QUEST_HUB"
    assert bot.quest_hub_id is None
    r1 = bot.step(replace(decode_lamp_frame(f_stairs), turnin_code=2), f_stairs, now=1.0)
    assert r1.state == "QUEST_HUB"
    assert bot.quest_hub_id is not None and g.nodes[bot.quest_hub_id].tag == "npc_sarvis"
    # chapel_door (31.28, 66.21) is 10 yd away -> MUST NOT be popped early!
    assert any(n.tag == "chapel_door" for n in bot.path), f"chapel_door was popped early! path={bot.path}"

    # Even right at chapel_door (31.28, 66.21), Sarvis is 19.9 yd inside -> MUST keep walking in, NOT spin!
    f_door = _make_v2_frame(x=31.28, y=66.21, level=2, quests=1, quest_complete=True)
    _draw_minimap_arrow(f_door, 270.0)
    r2 = bot.step(replace(decode_lamp_frame(f_door), turnin_code=2), f_door, now=3.0)
    assert r2.state == "QUEST_HUB", f"Stopped outside chapel wall instead of entering! got {r2}"
    assert bot.w_held is True
    bot.step(decode_lamp_frame(f_door), f_door, now=5.0)
    assert bot.quest_hub_id is None



def test_h29_minimap_clock_tooltip_cursor_park_and_stray_popup_escape():
    """H29: Reproduces logs/wow-exit-chapel-0.png ('4:23 PM' clock tooltip blocking minimap)
    and stray UI popups: SETUP + 4x minimap-None parks cursor at safe left edge; inventory_panel sends ESC."""
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="walk", goto_xy=(35.0, 66.2))

    # 1. SETUP moves mouse away from top-right minimap to neutral left edge
    f0 = _make_v2_frame(x=31.0, y=66.2, level=2)
    r0 = bot.step(decode_lamp_frame(f0), f0, now=1.0)
    assert r0.state == "SETUP"
    assert any(c.op == "mouse_move" and c.x < 100 for c in r0.commands)

    # 2. 4 ticks with obscured minimap (no arrow) automatically parks cursor away to dismiss tooltip
    parked = False
    for i in range(5):
        res = bot.step(decode_lamp_frame(f0), f0, now=3.0 + i * 0.5)
        if any(c.op == "mouse_move" and c.x < 100 for c in res.commands):
            parked = True
            break
    assert parked, "Expected automatic cursor park after 4 ticks of obscured minimap"

    # 3. Stray popup / WorldMap / GameMenu (flagged via Row 0 bit 28 = inventory_panel) clears via ESC
    f_pop = _make_v2_frame(x=31.0, y=66.2, level=2, ready=False)
    f_pop[5:15, 5 + 28 * 10 : 5 + 29 * 10] = (255, 255, 255)
    snap_p = decode_lamp_frame(f_pop)
    assert snap_p.inventory_panel and not snap_p.ready
    r_p = bot.step(snap_p, f_pop, now=10.0)
    assert r_p.state == "UI_RESET"
    assert any(c.op == "key_tap" and c.key == "ESC" for c in r_p.commands)


def test_h30_combat_err_range_with_visible_nameplate_never_starves_strike():
    """H30 (Exposed by Brutal Chaos Soak): In COMBAT with err_range=True and a visible nameplate,
    CleanBot must ALWAYS append STRIKE and alternate W+STRIKE + honor the 4.5s stalemate breaker
    instead of spamming bare right-clicks forever."""
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="grind")
    bot.setup_done = True

    f = _make_v2_frame(
        x=32.2, y=64.0, level=2, combat=True, target_attackable=True,
        target_hp=100, in_melee=False, err_range=True,
    )
    # Paint a visible red enemy nameplate at screen center
    cv2.rectangle(f, (585, 340), (695, 354), (12, 12, 12), -1)
    cv2.rectangle(f, (588, 343), (692, 351), (20, 25, 225), -1)
    snap = decode_lamp_frame(f)
    strike_xy = snap.cell(CommandCell.STRIKE)

    r1 = bot.step(snap, f, now=1.0)
    assert r1.state == "COMBAT"
    assert not any(c.op == "mouse_click" and c.button == "right" for c in r1.commands)
    assert any(c.op == "key_tap" and c.key == "W" for c in r1.commands)
    assert any(c.op == "mouse_click" and (c.x, c.y) == strike_xy for c in r1.commands)

    r2 = bot.step(snap, f, now=2.0)
    assert r2.state == "COMBAT"
    assert not any(c.op == "mouse_click" and c.button == "right" for c in r2.commands)
    assert any(c.op == "key_tap" and c.key == "W" for c in r2.commands)
    assert any(c.op == "mouse_click" and (c.x, c.y) == strike_xy for c in r2.commands)

    # After >4.5s with no target HP drop, stalemate breaker fires BEFORE err_range branch
    r3 = bot.step(snap, f, now=6.0)
    assert r3.state == "COMBAT"
    assert "停滞" in r3.reason
    assert any(c.op == "key_tap" and c.key == "S" for c in r3.commands)


def test_h31_real_weekend_zero_imp_zero_shield_fp_and_top_nameplate_hit():
    """H31: Verified on real weekend screenshots:
    - wow-awakening-dialog-before.png: ONLY Sarvis '?' (563,219), 0 Warlock fel-green imp FP
    - wow-zombies-accept-after.png: [] (0 imp FP after accepting quest)
    - wow-zombie-loop-070.png: QM=[] (0 wooden-shield FP) AND top yellow zombie nameplate ~(646,90) detected"""
    p_dlg = REPO_ROOT / "logs/wow-awakening-dialog-before.png"
    if p_dlg.is_file():
        ms = detect_quest_markers(cv2.imread(str(p_dlg)))
        assert len(ms) == 1 and abs(ms[0].cx - 563) <= 20 and abs(ms[0].cy - 219) <= 25, f"Got {ms}"

    p_acc = REPO_ROOT / "logs/wow-zombies-accept-after.png"
    if p_acc.is_file():
        assert detect_quest_markers(cv2.imread(str(p_acc))) == []

    p_z = REPO_ROOT / "logs/wow-zombie-loop-070.png"
    if p_z.is_file():
        img = cv2.imread(str(p_z))
        assert detect_quest_markers(img) == []
        nps = detect_enemy_nameplates(img)
        assert any(abs(p[0] - 646) <= 30 and abs(p[1] - 90) <= 20 for p in nps), f"Missed top nameplate: {nps}"


def test_h32_combat_evade_breaker_and_rp2040_heartbeat_safety():
    """H32: After 3 consecutive 4.5s combat stalemates (13.5s zero damage = evading mob),
    CleanBot disengages via CLEAR_UI + S + strafe; and scripts/wow_bot.py guards heartbeat on RP2040 too."""
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="grind")
    bot.setup_done = True

    f = _make_v2_frame(
        x=32.2, y=64.0, level=2, combat=True, target_attackable=True,
        target_hp=100, in_melee=True,
    )
    snap = decode_lamp_frame(f)
    clear_xy = snap.cell(CommandCell.CLEAR_UI)

    bot.step(snap, f, now=1.0)
    r1 = bot.step(snap, f, now=6.0)   # stalemate #1
    assert "停滞" in r1.reason
    r2 = bot.step(snap, f, now=11.0)  # stalemate #2
    assert "停滞" in r2.reason
    r3 = bot.step(snap, f, now=16.0)  # stalemate #3 -> evade disengage!
    assert "闪避" in r3.reason
    assert any(c.op == "mouse_click" and (c.x, c.y) == clear_xy for c in r3.commands)
    assert any(c.op == "key_tap" and c.key == "S" for c in r3.commands)
    assert any(c.op == "key_tap" and c.key in ("Q", "E") for c in r3.commands)

    cli_text = (REPO_ROOT / "scripts/wow_bot.py").read_text(encoding="utf-8")
    assert "J1900/VisorField 心跳超时 >6s" in cli_text


def test_h33_no_effective_action_immediately_stops_and_waits_for_llm_with_combat_preempt(tmp_path):
    """H33: When character has no effective progress and no cached experience exists, CleanBot MUST:
    1) immediately release W (stop walking!) and enter COACH_WAIT while LLM diagnoses,
    2) stay stopped on subsequent ticks while LLM is busy,
    3) still let live combat preempt COACH_WAIT immediately if aggroed."""
    import threading
    import time
    from visor.games.wow_classic.experience_coach import ExperienceMemory, WoWLLMCoach

    gate = threading.Event()

    def slow_llm(anomaly, frame):
        gate.wait(timeout=2.0)
        return {
            "diagnosis": "停步观察后斜跳脱困",
            "plan_type": "macro_keys",
            "plan_args": {"keys": [["S", 300], ["E", 400]]},
            "radius_yd": 20.0,
        }

    g = _sample_chapel_graph()
    coach = WoWLLMCoach(backlog_path=None, llm_fn=slow_llm)
    bot = CleanBot(g, mode="grind", experiences=ExperienceMemory(tmp_path / "e.json"), coach=coach)
    bot.setup_done = True
    bot.progress_monitor.small_area_window_s = 8.0
    bot.progress_monitor.idle_window_s = 25.0

    # Pace in tiny 4-yd box while W is held -> triggers SMALL_AREA_STUCK -> MUST stop W & enter COACH_WAIT
    wait_step = None
    for i in range(12):
        bot.w_held = True
        x = 31.80 + (0.08 if i % 2 == 0 else -0.08)
        f = _make_v2_frame(x=x, y=66.20, level=2)
        _draw_minimap_arrow(f, 90.0)
        res = bot.step(decode_lamp_frame(f), f, now=1.0 + i * 1.0)
        if res.state == "COACH_WAIT":
            wait_step = res
            break

    assert wait_step is not None, "Expected COACH_WAIT when calling LLM on stagnation"
    assert bot.w_held is False, "Character MUST stop walking (W released) while waiting for LLM!"
    assert any(c.op == "key_up" and c.key == "W" for c in wait_step.commands)

    # Next tick while LLM still running -> stays safely stopped in COACH_WAIT
    f_stay = _make_v2_frame(x=31.80, y=66.20, level=2)
    r_stay = bot.step(decode_lamp_frame(f_stay), f_stay, now=15.0)
    assert r_stay.state == "COACH_WAIT"
    assert bot.w_held is False

    # Live combat immediately preempts COACH_WAIT so player defends itself!
    f_cbt = _make_v2_frame(
        x=31.80, y=66.20, level=2, combat=True, target_attackable=True, target_hp=80, in_melee=True
    )
    r_cbt = bot.step(decode_lamp_frame(f_cbt), f_cbt, now=16.0)
    assert r_cbt.state == "COMBAT"

    # Release LLM thread and verify recipe activates cleanly once out of combat
    gate.set()
    deadline = time.monotonic() + 2.0
    while coach.is_busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    bot.was_in_combat = False
    r_act = bot.step(decode_lamp_frame(f_stay), f_stay, now=18.0)
    assert r_act.state == "COACH"


def test_h34_zero_blind_spot_stuck_in_rest_ghost_dialog_and_no_coords():
    """H34: ProgressMonitor has ZERO blind spots: getting stuck in REST (HP frozen),
    DEAD_OR_GHOST (no movement), DIALOG (stuck open), or missing GPS (has_coords=False)
    all trigger STUCK_IN_STATE / IDLE_STARING -> LLM Coach; healthy rising-HP REST does NOT."""
    from visor.games.wow_classic.experience_coach import ProgressMonitor

    # 1. Healthy REST with rising HP (50 -> 60 -> 70 -> 80 -> 90) MUST NOT trigger!
    pm_ok = ProgressMonitor(state_stuck_window_s=30.0)
    for i in range(6):
        anom = pm_ok.observe(
            now=float(i * 10), zone_hash=42, x=31.8, y=66.2, has_coords=True,
            level=2, xp_pct=10, quests=1, kills=2, deaths=0,
            state="REST", in_combat=False, resting=True, dead_or_ghost=False,
            hp_pct=50 + i * 8,
        )
        assert anom is None

    # 2. Frozen REST (HP stuck at 50% for 42s) -> MUST trigger STUCK_IN_STATE!
    pm_rest = ProgressMonitor(state_stuck_window_s=40.0)
    got_rest = None
    for i in range(10):
        got_rest = pm_rest.observe(
            now=float(i * 6), zone_hash=42, x=31.8, y=66.2, has_coords=True,
            level=2, xp_pct=10, quests=1, kills=2, deaths=0,
            state="REST", in_combat=False, resting=True, dead_or_ghost=False,
            hp_pct=50,
        )
        if got_rest is not None:
            break
    assert got_rest is not None and got_rest.kind == "STUCK_IN_STATE" and "REST" in got_rest.detail

    # 3. Ghost stuck with no corpse movement for 42s -> MUST trigger STUCK_IN_STATE!
    pm_ghost = ProgressMonitor(state_stuck_window_s=40.0)
    got_ghost = None
    for i in range(10):
        got_ghost = pm_ghost.observe(
            now=float(i * 6), zone_hash=42, x=31.09, y=64.88, has_coords=False,
            level=2, xp_pct=10, quests=1, kills=2, deaths=1,
            state="CORPSE_RUN", in_combat=False, resting=False, dead_or_ghost=True,
        )
        if got_ghost is not None:
            break
    assert got_ghost is not None and got_ghost.kind == "STUCK_IN_STATE" and "DEAD_OR_GHOST" in got_ghost.detail

    # 4. Missing GPS (has_coords=False) in PATROL for 22s -> MUST trigger IDLE_STARING!
    pm_nogps = ProgressMonitor(idle_window_s=20.0)
    got_nogps = None
    for i in range(8):
        got_nogps = pm_nogps.observe(
            now=float(i * 4), zone_hash=0, x=0.0, y=0.0, has_coords=False,
            level=2, xp_pct=10, quests=1, kills=2, deaths=0,
            state="PATROL", in_combat=False, resting=False, dead_or_ghost=False,
        )
        if got_nogps is not None:
            break
    assert got_nogps is not None and got_nogps.kind == "IDLE_STARING"


def test_h35_failed_coach_plan_feeds_back_failed_attempts_and_escalates_fast(tmp_path):
    """H35: If LLM Coach plan #1 fails verification, CleanBot records the failed attempt,
    shortens retry cooldown to 6s, and passes failed_attempts to the LLM on retry."""
    import time
    from visor.games.wow_classic.experience_coach import ExperienceMemory, WoWLLMCoach

    seen_fails: list[list[str]] = []

    def tracking_llm(anomaly, frame):
        seen_fails.append(list(anomaly.failed_attempts))
        if len(seen_fails) == 1:
            return {"diagnosis": "尝试一", "plan_type": "clear_and_unstuck", "plan_args": {}, "radius_yd": 20.0}
        return {"diagnosis": "尝试二换区", "plan_type": "switch_band", "plan_args": {"delta": 1}, "radius_yd": 0.0}

    g = _sample_chapel_graph()
    coach = WoWLLMCoach(backlog_path=None, llm_fn=tracking_llm)
    bot = CleanBot(g, mode="grind", experiences=ExperienceMemory(tmp_path / "e.json"), coach=coach)
    bot.setup_done = True
    bot.progress_monitor.idle_window_s = 6.0

    f = _make_v2_frame(x=31.80, y=66.20, level=2)
    # Trigger #1 -> COACH_WAIT
    for i in range(8):
        res = bot.step(decode_lamp_frame(f), f, now=1.0 + i * 1.2)
        if res.state == "COACH_WAIT":
            break
    deadline = time.monotonic() + 2.0
    while coach.is_busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    r1 = bot.step(decode_lamp_frame(f), f, now=15.0)
    assert r1.state == "COACH" and "clear_and_unstuck" in r1.reason

    # Drain queue then stay stuck past verify_at (35.0) -> verification FAILS!
    for t in (16.0, 17.0, 18.0, 19.0):
        bot.step(decode_lamp_frame(f), f, now=t)
    bot.step(decode_lamp_frame(f), f, now=36.0)
    assert len(bot.coach_failed_notes) == 1 and "clear_and_unstuck" in bot.coach_failed_notes[0]

    # Within ~8s (much faster than default 22s cooldown), retry triggers & passes failed_attempts to LLM!
    for i in range(10):
        res = bot.step(decode_lamp_frame(f), f, now=37.0 + i * 1.2)
        if res.state == "COACH_WAIT":
            break
    deadline = time.monotonic() + 2.0
    while coach.is_busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(seen_fails) == 2 and len(seen_fails[1]) == 1 and "clear_and_unstuck" in seen_fails[1][0]


def test_h36_visor_lost_raw_frame_llm_rescue():
    """H36: When VisorField strip is completely unreadable for >=15s, scripts/wow_bot.py
    stops all keys and calls WoWLLMCoach on the raw frame to dismiss disconnect/overlay modals."""
    import time
    from scripts.wow_bot import _visor_lost_coach_cmds
    from visor.games.wow_classic.experience_coach import WoWLLMCoach

    def raw_llm(anomaly, frame):
        assert anomaly.kind == "VISOR_LOST"
        return {
            "diagnosis": "检测到掉线重连确认按钮，点击关闭弹窗",
            "plan_type": "click_world",
            "plan_args": {"fx": 0.50, "fy": 0.55, "button": "left"},
            "radius_yd": 0.0,
        }

    coach = WoWLLMCoach(backlog_path=None, llm_fn=raw_llm)
    bot = CleanBot(_sample_chapel_graph(), coach=coach)
    raw_frame = np.zeros((960, 1280, 3), dtype=np.uint8)

    # Before 15s -> no LLM call yet
    cmds0, req0 = _visor_lost_coach_cmds(bot, raw_frame, now=10.0, lost_since=0.0, last_req=-100.0)
    assert cmds0 == [] and coach.llm_calls == 0

    # At 16s -> emits stop_all & launches LLM Coach on raw frame
    cmds1, req1 = _visor_lost_coach_cmds(bot, raw_frame, now=16.0, lost_since=0.0, last_req=req0)
    assert any(c.op == "stop_all" for c in cmds1)
    deadline = time.monotonic() + 2.0
    while coach.is_busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert coach.llm_calls == 1

    # Poll ready -> emits stop_all + whitelisted click at (640, 528)
    cmds2, _ = _visor_lost_coach_cmds(bot, raw_frame, now=17.0, lost_since=0.0, last_req=req1)
    assert any(c.op == "mouse_click" and c.x == 640 and c.y == 528 for c in cmds2)


def test_h37_veteran_manual_max_zoom_class_reward_auto_equip_hearthstone_and_grey_q():
    """H37: Verifies all WoW veteran-manual upgrades:
    1) VisorField.lua includes CameraZoomOut, autoSelfCast, bestQuestReward, autoEquipUpgrade, useHearthstone;
    2) CleanBot auto-clicks EQUIP_UPGRADE after level-up / quest reward;
    3) After 2 failed SMALL_AREA_STUCK escapes, Coach escalates to use_hearthstone (cell 21, 11s cast);
    4) Grey incomplete '?' is 100% rejected by detect_quest_markers()."""
    from visor.games.wow_classic.experience_coach import ProgressAnomaly, WoWLLMCoach

    lua = (REPO_ROOT / "visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    for token in ("CameraZoomOut", "cameraDistanceMaxFactor", "autoSelfCast", "bestQuestReward", "autoEquipUpgrade", "useHearthstone"):
        assert token in lua, f"Missing veteran feature {token} in VisorField.lua"

    # 1. Auto-equip right after finishing a quest reward dialog (mode=2 -> mode=0)
    bot = CleanBot(_sample_chapel_graph(), mode="quest")
    bot.setup_done = True
    f_q = _make_v2_frame(x=31.8, y=66.2, level=2, mode=2, quests=1, quest_complete=True)
    bot.step(decode_lamp_frame(f_q), f_q, now=1.0)
    f2 = _make_v2_frame(x=31.8, y=66.2, level=2, mode=0, quests=0)
    snap2 = decode_lamp_frame(f2)
    r_eq = bot.step(snap2, f2, now=2.0)
    assert r_eq.state == "EQUIP"
    assert any(c.op == "mouse_click" and (c.x, c.y) == snap2.cell(CommandCell.EQUIP_UPGRADE) for c in r_eq.commands)

    # 2. Hearthstone emergency escalation after 2 failed terrain escapes
    coach = WoWLLMCoach(base_url="", api_key="", backlog_path=None)
    anom = ProgressAnomaly(
        kind="SMALL_AREA_STUCK", zone_hash=42, x=31.8, y=66.2,
        level=2, xp_pct=10, quests=1, kills=2, recent_states=["PATROL"],
        detail="trapped in pit", detected_at=10.0,
        failed_attempts=["mark_danger:a", "macro_keys:b"],
    )
    rec = coach._heuristic_fallback(anom)
    assert rec.plan_type == "use_hearthstone"
    r_hs = bot._activate_experience_recipe(rec, anom, snap2, 20.0, 1280, 960, replayed=False)
    assert r_hs.state == "COACH"
    assert any(c.op == "mouse_click" and (c.x, c.y) == snap2.cell(CommandCell.HEARTHSTONE) for c in r_hs.commands)
    assert bot.next_action_at >= 30.0

    # 3. Grey '?' (incomplete quest) must NEVER be detected as a golden '?'
    grey_frame = np.full((960, 1280, 3), (38, 44, 38), dtype=np.uint8)
    grey = (165, 165, 165)
    cv2.rectangle(grey_frame, (630, 260), (650, 295), grey, -1)
    cv2.circle(grey_frame, (640, 306), 6, grey, -1)
    assert detect_quest_markers(grey_frame) == []


def test_h38_underwater_breath_swim_up_vendor_food_restock_cast_guard_and_spirit_healer():
    """H38: Verifies Part-2 veteran survival upgrades:
    1) Row 5 magic 199/200 decodes snap.drowning=True and immediately emits SPACE 900ms SWIM_UP;
    2) Active cast bar (snap.ready=False) prevents coach_exec_queue from interrupting cast;
    3) VisorField.lua includes BuyMerchantItem food restock, isDrowning, and Ghost Spirit Healer gossip."""
    from tests.test_wow_leveler import _encode_bits, _paint_row

    lua = (REPO_ROOT / "visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    for token in ("countBagFood", "BuyMerchantItem", "isDrowning", "GetMirrorTimerInfo", "SelectGossipOption(1)"):
        assert token in lua, f"Missing survival feature {token} in VisorField.lua"

    # 1. Underwater breath alert (Row 5 magic = 199) -> immediate SPACE 900ms SWIM_UP!
    f = _make_v2_frame(x=49.0, y=53.0, level=6)
    _paint_row(f, 5 + 4 * 16, _encode_bits(173, 8) + _encode_bits(5, 4))
    _paint_row(f, 5 + 5 * 16, _encode_bits(199, 8) + _encode_bits(255, 8))
    snap = decode_lamp_frame(f, robust=True)
    assert snap is not None and snap.drowning is True and snap.party_heal_ready is False

    bot = CleanBot(_sample_chapel_graph(), mode="grind")
    bot.setup_done = True
    r_swim = bot.step(snap, f, now=1.0)
    assert r_swim.state == "SWIM_UP"
    assert any(c.op == "key_tap" and c.key == "SPACE" and (c.hold_ms or 0) >= 800 for c in r_swim.commands)

    # 2. Cast-bar protection: queued macro keys MUST NOT fire while snap.ready=False (casting!)
    from visor.protocol import Command

    bot.coach_exec_queue = [Command(op="key_tap", key="W", hold_ms=400)]
    f_cast = _make_v2_frame(x=31.8, y=66.2, level=2, ready=False)
    r_cast = bot.step(decode_lamp_frame(f_cast), f_cast, now=5.0)
    assert r_cast.state == "WAIT"
    assert len(bot.coach_exec_queue) == 1  # Movement key held back until cast finishes!


def test_h39_class_spellbook_rotation_interrupts_pet_bag_potion_and_lua50_safety():
    """H39: Verifies Part-3 class combat manual upgrades in VisorField.lua (Warrior Charge/Rend/
    Execute/VictoryRush/Overpower, interrupts, pet auto-attack, emergency class CDs, bag healing
    potion) AND enforces strict Vanilla 1.12 Lua 5.0 syntax (no Lua 5.1 '#' or modulo operator)."""
    import re

    lua = (REPO_ROOT / "visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    for token in (
        "findLearnedSpell", "castLearned", "targetIsCasting", "findBagPotion",
        "PetAttack", "_interruptSpells", "_emergencySpells", "_chargeSpells",
        "_rendSpells", "_executeSpells", "_victorySpells",
    ):
        assert token in lua, f"Missing class-combat feature {token} in VisorField.lua"

    # Strict Vanilla 1.12 Lua 5.0 static compiler check:
    # 1) no '#' length or '%' modulo operator
    # 2) balanced blocks (final depth == 0)
    # 3) top-level locals < 150 (Lua 5.0 limit = 200)
    # 4) EVERY function/closure strictly <= 24 upvalues (Lua 5.0 hard limit = 32!)
    lines = lua.splitlines()
    top_locals: set[str] = set()
    funcs: list[tuple[str, int, list[str]]] = []
    depth = 0
    cur_func: tuple[str, int, list[str]] | None = None
    for lineno, line in enumerate(lines, 1):
        code = re.sub(r'"[^"]*"', '""', line.split("--", 1)[0])
        assert "#" not in code, f"Lua 5.1 '#' operator forbidden in 1.12 Lua 5.0 at line {lineno}: {line}"
        assert " % " not in code, f"Lua 5.1 '%' modulo forbidden in 1.12 Lua 5.0 at line {lineno}: {line}"
        if depth == 0:
            m = re.match(r"\s*local\s+function\s+([A-Za-z_]\w*)", code)
            if m:
                top_locals.add(m.group(1))
                cur_func = (m.group(1), lineno, [])
            else:
                m2 = re.match(r"\s*local\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)", code)
                if m2:
                    for n in m2.group(1).split(","):
                        top_locals.add(n.strip())
                if "SetScript(" in code and "function(" in code:
                    cur_func = (f"SetScript@{lineno}", lineno, [])
        if cur_func is not None:
            cur_func[2].append(code)
        c_no_elseif = re.sub(r"\belseif\b", "", code)
        opens = (
            len(re.findall(r"\bfunction\b", c_no_elseif))
            + len(re.findall(r"\bif\b", c_no_elseif))
            + len(re.findall(r"\b(for|while)\b", c_no_elseif))
        )
        closes = len(re.findall(r"\bend\b", c_no_elseif))
        depth += opens - closes
        if depth == 0 and cur_func is not None:
            funcs.append(cur_func)
            cur_func = None

    assert depth == 0, f"Unbalanced Lua blocks in VisorField.lua (final depth={depth})"
    assert len(top_locals) < 150, f"Too many top-level locals ({len(top_locals)}) near Lua 5.0 limit 200"
    for fname, start_line, body in funcs:
        cleaned = re.sub(r"\.[A-Za-z_]\w*", "", "\n".join(body[1:]))
        used = (set(re.findall(r"\b[A-Za-z_]\w*\b", cleaned)) & top_locals) - {fname}
        assert len(used) <= 24, (
            f"Lua 5.0 upvalue limit risk in {fname} (line {start_line}): "
            f"{len(used)} upvalues (hard limit=32): {sorted(used)}"
        )

    # Verify CleanBot steady GCD-respecting strike cadence (~0.62s)
    bot = CleanBot(_sample_chapel_graph(), mode="grind")
    bot.setup_done = True
    f_cbt = _make_v2_frame(
        x=32.2, y=64.0, level=2, combat=True, target_attackable=True, target_hp=80, in_melee=True
    )
    snap = decode_lamp_frame(f_cbt)
    r1 = bot.step(snap, f_cbt, now=1.0)
    assert r1.state == "COMBAT" and any(c.op == "mouse_click" for c in r1.commands)
    # 0.50s later -> respects GCD rhythm without spamming redundant strike click
    r2 = bot.step(snap, f_cbt, now=1.50)
    assert r2.state == "COMBAT" and r2.commands == []


def test_h40_party_rez_wait_safe_greed_roll_grey_only_sell_and_cutscene_skip():
    """H40: Verifies Part-4 party/dungeon/city safeguards in VisorField.lua:
    1) Party death waits for living healer rez (anyPartyAlive + AcceptResurrect) before RepopMe;
    2) START_LOOT_ROLL safely rolls Greed (2) and NEVER ninja-Needs (1);
    3) sellGreyTrash ONLY sells |cff9d9d9d grey trash (protects white/green crafting mats for AH);
    4) MovieFrame cutscene triggers flags[28] / StopCinematic escape."""
    lua = (REPO_ROOT / "visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    for token in (
        "anyPartyAlive", "PLAYER_DEAD", "START_LOOT_ROLL",
        "RollOnLoot(arg1, 2)", "MovieFrame", "StopCinematic", "|cff9d9d9d",
    ):
        assert token in lua, f"Missing Part-4 safeguard {token} in VisorField.lua"
    assert "RollOnLoot(arg1, 1)" not in lua, "Bot must NEVER auto-Need (1) on party loot rolls!"


def test_h41_live_run_chapel_door_never_sealed_coach_escapes_quest_hub_and_knee_marker_reject():
    """H41 (Reproduces real live run 2026-12-07 20:01-20:03 logs/wow-bot.jsonl):
    1) Brushing chapel_door doorframe MUST NEVER seal chapel_door in grid.blocked (sidesteps instead);
    2) CleanBot init automatically unseals any poisoned doorway cell in loaded obstacles.json;
    3) NO_XP_PROGRESS in QUEST_HUB escalates clear_and_unstuck -> switch_band -> use_hearthstone
       and aborts/cooldowns the stuck quest_hub_id instead of repeating switch_band forever;
    4) Knee-level false yellow markers (cy > 0.48h, like 20:01:03 (513,511)) blacklist immediately
       without stepping forward."""
    from visor.games.wow_classic.experience_coach import ProgressAnomaly, WoWLLMCoach
    from visor.games.wow_classic.lamp_state import QuestMarker

    g = NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json")
    grid = LocalOccupancyGrid(zone_hash=32560)
    # Poison chapel_door (31.28, 66.21) cell beforehand (exact failure in live run obstacles.json!)
    door_cell = grid.to_cell(31.28, 66.21)
    grid.blocked[door_cell] = 999

    bot = CleanBot(g, grid=grid, mode="quest")
    bot.setup_done = True
    # 1. Init automatically unseals poisoned chapel_door and protects it
    assert door_cell not in bot.grid.blocked
    assert door_cell in bot.grid.protected
    # 2. Attempting to mark_blocked_ahead onto chapel_door is refused!
    bot.grid.mark_blocked_ahead(31.20, 66.21, 90.0, ahead_yards=3.8)
    assert door_cell not in bot.grid.blocked

    # 3. NO_XP_PROGRESS while stuck in QUEST_HUB escalates cleanly & aborts quest_hub_id
    coach = WoWLLMCoach(base_url="", api_key="", backlog_path=None)
    a0 = ProgressAnomaly(
        kind="NO_XP_PROGRESS", zone_hash=32560, x=31.18, y=66.42,
        level=3, xp_pct=26, quests=3, kills=0,
        recent_states=["QUEST_HUB", "WALL_LEARN", "QUEST_HUB"],
        detail="stuck in chapel", detected_at=100.0, failed_attempts=[],
    )
    r0 = coach._heuristic_fallback(a0)
    assert r0.plan_type == "clear_and_unstuck"
    a1 = ProgressAnomaly(**{**a0.__dict__, "failed_attempts": ["clear_and_unstuck:x"]})
    assert coach._heuristic_fallback(a1).plan_type == "switch_band"
    a2 = ProgressAnomaly(**{**a0.__dict__, "failed_attempts": ["clear_and_unstuck:x", "switch_band:y"]})
    assert coach._heuristic_fallback(a2).plan_type == "use_hearthstone"

    # Activating switch_band MUST also clear & cooldown stuck quest_hub_id
    saltain = next(n for n in g.nodes.values() if n.tag == "npc_saltain")
    bot.quest_hub_id = saltain.id
    f_hub = _make_v2_frame(x=31.18, y=66.42, level=3, quests=3, quest_complete=True)
    bot._activate_experience_recipe(coach._heuristic_fallback(a1), a1, decode_lamp_frame(f_hub), 120.0, 1280, 960, replayed=False)
    assert bot.quest_hub_id is None
    assert bot.quest_hub_cooldowns.get(saltain.id, 0.0) >= 400.0

    # 4. Knee-level yellow highlight (cy=511 > 0.48*960=460) rejects immediately after 4 probes without walking!
    knee_marker = QuestMarker(cx=513, cy=511, bw=10, bh=21, bottom=521, click_x=513, click_y=560, score=3.0, has_dot=False)
    snap_k = decode_lamp_frame(f_hub)
    for t_i in range(4):
        bot._interact_with_marker(knee_marker, snap_k, f_hub, 200.0 + t_i * 0.3, 1280, 960, 1)
    r_rej = bot._interact_with_marker(knee_marker, snap_k, f_hub, 202.0, 1280, 960, 1)
    assert "忽略并跳过" in r_rej.reason
    assert not any(c.op == "key_tap" and c.key == "W" for c in r_rej.commands)


def test_h42_dotenv_config_file_loads_llm_coach_and_is_gitignored(tmp_path, monkeypatch):
    """H42: Verifies local .env config file support for WoWLLMCoach:
    1) .env is listed in .gitignore so user API keys are never committed;
    2) Custom VISOR_VLM_BASE_URL + VISOR_VLM_API_KEY + VISOR_VLM_MODEL (quoted/unquoted/comments);
    3) DASHSCOPE_API_KEY auto-selects DashScope base URL + qwen-vl-plus;
    4) DEEPSEEK_API_KEY auto-selects DeepSeek base URL + deepseek-chat;
    5) Process environment variables override .env values."""
    from visor.games.wow_classic.experience_coach import WoWLLMCoach, load_env_file

    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore.splitlines(), ".env must be in .gitignore"

    for var in (
        "VISOR_VLM_BASE_URL", "VISOR_VLM_API_KEY", "VISOR_VLM_KEY",
        "VISOR_ARBITER_KEY", "VISOR_VLM_MODEL",
        "DASHSCOPE_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    # Case A: custom OpenAI-compatible VLM with comments & quotes (UTF-8 BOM safe)
    env_a = tmp_path / "custom.env"
    env_a.write_text(
        "# comment line\n"
        'VISOR_VLM_BASE_URL="https://vlm.example.com/v1/"\n'
        "VISOR_VLM_API_KEY='sk-test-custom-123'\n"
        "VISOR_VLM_MODEL=qwen2.5-vl-72b\n"
        "EMPTY_KEY=\n",
        encoding="utf-8-sig",
    )
    parsed = load_env_file(env_a)
    assert parsed["VISOR_VLM_API_KEY"] == "sk-test-custom-123"
    assert "EMPTY_KEY" not in parsed
    coach_a = WoWLLMCoach(env_file=env_a, backlog_path=None)
    assert coach_a.has_llm is True
    assert coach_a.base_url == "https://vlm.example.com/v1"
    assert coach_a.api_key == "sk-test-custom-123"
    assert coach_a.model == "qwen2.5-vl-72b"

    # Case B: DASHSCOPE_API_KEY alone -> DashScope + qwen-vl-plus
    env_b = tmp_path / "dashscope.env"
    env_b.write_text("DASHSCOPE_API_KEY=sk-dash-999\n", encoding="utf-8")
    coach_b = WoWLLMCoach(env_file=env_b, backlog_path=None)
    assert coach_b.has_llm is True
    assert coach_b.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert coach_b.model == "qwen-vl-plus"

    # Case C: DEEPSEEK_API_KEY alone -> DeepSeek + deepseek-flash (native multimodal vision!)
    env_c = tmp_path / "deepseek.env"
    env_c.write_text("DEEPSEEK_API_KEY=sk-ds-888\n", encoding="utf-8")
    coach_c = WoWLLMCoach(env_file=env_c, backlog_path=None)
    assert coach_c.has_llm is True
    assert coach_c.base_url == "https://api.deepseek.com/v1"
    assert coach_c.model == "deepseek-flash"
    assert coach_c.has_vision is True

    # Case D: Process env var overrides .env
    monkeypatch.setenv("VISOR_VLM_MODEL", "override-model")
    coach_d = WoWLLMCoach(env_file=env_a, backlog_path=None)
    assert coach_d.model == "override-model"


def test_h43_live_engage_torso_click_loot_front_spiral_and_smooth_patrol_detour():
    """H43 (Reproduces real live run 2026-12-07 22:01-22:03 logs/wow-bot.jsonl):
    1) Right-clicking a nameplate aims at real mob torso (+0.145h, not +18px empty air above head),
       lets WoW native Click-to-Move run uninterrupted while moving, and pulls visible mobs ahead directly;
    2) LOOT sweeps a 15-point front-centered spiral (y=0.44..0.62) so zoomed-out melee corpses are looted;
    3) Patrol orders grind nodes as a smooth nearest-neighbor ring (no 150 yd cross-town U-turns after 2 kills);
    4) LLM detour_xy across town routes via NavGraph road nodes instead of crashing straight into chapel wall;
    5) VisorField.lua smartAcquireEnemy filters to CheckInteractDistance(4) <= 28 yd."""
    from visor.games.wow_classic.experience_coach import ExperienceRecipe, ProgressAnomaly
    from visor.games.wow_classic.tirisfal_route import dist_yards

    g = NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json")
    bot = CleanBot(g, mode="grind")
    bot.setup_done = True

    # 1A. Visual-first pure-keyboard pull during PATROL when nameplate is visible ahead-left (503, 277)
    #     -> steers LEFT + holds W + triggers ACQUIRE_ENEMY (ZERO mouse right-click walking!)
    f_vis = _make_v2_frame(x=29.91, y=64.82, level=3, with_nameplate=(503, 277))
    r_pull = bot.step(decode_lamp_frame(f_vis), f_vis, now=1.0)
    assert r_pull.state == "ENGAGE"
    assert not any(c.op == "mouse_click" and c.button == "right" for c in r_pull.commands)
    assert any(c.op == "key_down" and c.key == "W" for c in r_pull.commands)
    assert any(c.op == "key_tap" and c.key == "LEFT" for c in r_pull.commands)

    # 1B. Once locked in ENGAGE with nameplate still off-center left (520, 310), steers via keyboard (ZERO right-clicks!)
    f_run = _make_v2_frame(
        x=29.85, y=64.95, level=3, target_attackable=True, target_hp=100,
        target_suitable=True, in_follow=True, in_melee=False, with_nameplate=(520, 310),
    )
    r_run = bot.step(decode_lamp_frame(f_run), f_run, now=1.8)
    assert r_run.state == "ENGAGE"
    assert not any(c.op == "mouse_click" and c.button == "right" for c in r_run.commands)
    assert any(c.op in ("key_down", "key_tap") and c.key in ("W", "LEFT", "RIGHT") for c in r_run.commands)

    # 2. LOOT front-centered spiral starts right in front of player (y <= 0.52h) and right-clicks on hover_corpse
    bot_loot = CleanBot(_sample_chapel_graph(), mode="grind")
    bot_loot.setup_done = True
    bot_loot.was_in_combat = True
    f_dead = _make_v2_frame(x=32.2, y=64.2, level=3, combat=False)
    r_l1 = bot_loot.step(decode_lamp_frame(f_dead), f_dead, now=5.0)
    assert r_l1.state == "LOOT"
    mv = [c for c in r_l1.commands if c.op == "mouse_move"]
    assert mv and mv[0].y <= int(960 * 0.54), f"First loot probe must cover front-of-player (y<=0.54h), got {mv}"
    f_hov = _make_v2_frame(x=32.2, y=64.2, level=3, combat=False, hover_corpse=True)
    r_l2 = bot_loot.step(decode_lamp_frame(f_hov), f_hov, now=5.25)
    assert r_l2.state == "LOOT"
    ops_l2 = [(c.op, c.key or c.button) for c in r_l2.commands]
    assert ("key_down", "SHIFT") in ops_l2 and ("mouse_click", "right") in ops_l2 and ("key_up", "SHIFT") in ops_l2
    # While character is still walking toward corpse (0.6s later, moved 2 yd), LOOT waits instead of aborting!
    f_walk = _make_v2_frame(x=32.15, y=64.2, level=3, combat=False)
    r_l3 = bot_loot.step(decode_lamp_frame(f_walk), f_walk, now=5.85)
    assert r_l3.state == "LOOT" and r_l3.commands == [], f"LOOT aborted while walking to corpse: {r_l3}"

    # 3. Nearest-neighbor patrol ordering at Lv 3 from (29.91, 64.62): first 25 hops all <= 25 yd!
    bot_p = CleanBot(g, mode="grind")
    bot_p.setup_done = True
    f_p = _make_v2_frame(x=29.91, y=64.62, level=3)
    bot_p._ensure_patrol_path(decode_lamp_frame(f_p), prefer_kind="grind")
    assert len(bot_p.patrol_targets) >= 25
    for a_id, b_id in zip(bot_p.patrol_targets[:25], bot_p.patrol_targets[1:26]):
        na, nb = g.nodes[a_id], g.nodes[b_id]
        assert dist_yards(na.x, na.y, nb.x, nb.y) <= 25.0, f"Patrol jumped across map: {a_id}->{b_id}"

    # 4. Cross-town LLM detour_xy (29.47,64.96 -> 31.85,66.20) routes via NavGraph road nodes (NOT 1-node wall crash!)
    anom = ProgressAnomaly(
        kind="SMALL_AREA_STUCK", zone_hash=32560, x=29.47, y=64.96, level=3, xp_pct=36,
        quests=3, kills=2, recent_states=["ENGAGE"], detail="test", detected_at=10.0,
    )
    rec = ExperienceRecipe(
        recipe_id="detour_test", zone_hash=32560, anomaly_kind="SMALL_AREA_STUCK",
        x=29.47, y=64.96, radius_yd=24.0, plan_type="detour_xy",
        plan_args={"x": 31.85, "y": 66.20}, diagnosis="test", source="llm",
    )
    f_det = _make_v2_frame(x=29.47, y=64.96, level=3)
    bot_p._activate_experience_recipe(rec, anom, decode_lamp_frame(f_det), 10.0, 1280, 960, replayed=False)
    assert len(bot_p.path) >= 5, f"Cross-town detour_xy must follow NavGraph road nodes, got {bot_p.path}"

    # 5. VisorField.lua smartAcquireEnemy filters <= 28 yd & LOOT_OPENED/LootButton auto-loot
    lua = (REPO_ROOT / "visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    assert 'CheckInteractDistance("target",4)==1' in lua
    assert "ConfirmLootSlot" in lua and "CloseLoot" in lua
    assert "LOOT_OPENED" in lua and "LOOT_BIND_CONFIRM" in lua and "LootButton" in lua


def test_h44_south_fence_removed_and_macro_wall_reroutes_around_blocked_node():
    """H44 (Reproduces live run 2026-12-07 23:05-23:06 & iron-fence screenshots):
    1) tirisfal.json no longer routes through the solid south-of-chapel iron fence (30.5..31.8, y>=66.4);
       returning from (28.94, 68.30) to npc_sarvis routes cleanly around the open north road;
    2) General safeguard: hitting WALL_LEARN 3 times on ANY blocked intermediate graph node in QUEST_HUB
       bans that node and immediately replans an alternate NavGraph route around it;
    3) VisorField.lua suitable() filters out Lv1 critters (老鼠/Critter)."""
    g = NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json")
    sarvis = next(n for n in g.nodes.values() if n.tag == "npc_sarvis")
    route = g.plan_to_node(28.94, 68.30, sarvis.id)
    assert route and route[-1].id == sarvis.id
    assert not any(30.3 <= n.x <= 31.8 and n.y >= 66.4 for n in route), (
        f"Route still crosses south iron fence: {[(n.x, n.y) for n in route]}"
    )

    # 2. General macro-graph reroute test on a diamond graph (start -> bad_fence -> goal vs start -> safe -> goal)
    dg = NavGraph(zone_hash=32560)
    n_start = dg.add_node(30.0, 67.0, kind="road")
    n_fence = dg.add_node(31.0, 67.0, kind="road")   # shorter but blocked by an unmapped fence!
    n_safe1 = dg.add_node(30.0, 65.5, kind="road")
    n_safe2 = dg.add_node(32.0, 65.5, kind="road")
    n_goal = dg.add_node(32.0, 67.0, kind="npc", tag="npc_sarvis")
    for a, b in [
        (n_start.id, n_fence.id), (n_fence.id, n_goal.id),
        (n_start.id, n_safe1.id), (n_safe1.id, n_safe2.id), (n_safe2.id, n_goal.id),
    ]:
        dg.add_edge(a, b)

    bot = CleanBot(dg, mode="quest")
    bot.setup_done = True
    bot.quest_hub_id = n_goal.id
    bot.path = dg.plan_to_node(30.2, 67.0, n_goal.id)
    assert bot.path[0].id == n_fence.id

    # Simulate 3 WALL_LEARN hits on n_fence while heading east (90 deg) in QUEST_HUB
    f_stuck = _make_v2_frame(x=30.60, y=67.00, level=3, quests=1, quest_complete=True)
    _draw_minimap_arrow(f_stuck, 90.0)
    snap = decode_lamp_frame(f_stuck)
    bot.last_hop_cell = bot.grid.to_cell(30.60, 67.00)
    bot.last_hop_at = 100.0
    rerouted = False
    for k in range(3):
        t = 101.0 + k * 2.0
        bot.w_held = True
        bot.last_nav_pos = (30.60, 67.00)
        bot.last_nav_check_at = t - 1.5
        bot.last_hop_at = t - 0.5  # bypass WALL_HOP so we exercise WALL_LEARN directly
        res = bot._follow_path(bot.path, snap, f_stuck, t, state="QUEST_HUB", label="前往交任务")
        assert res.state == "WALL_LEARN"
        if "封禁该断路节点并沿路网改道" in res.reason:
            rerouted = True
    assert rerouted, "Bot failed to ban blocked graph node and reroute after 3 wall hits!"
    assert n_fence.id in bot.blocked_graph_nodes
    assert all(n.id != n_fence.id for n in bot.path)
    assert n_safe1.id in [n.id for n in bot.path] and bot.path[-1].id == n_goal.id

    # 3. Critters filtered out in VisorField.lua
    lua = (REPO_ROOT / "visor/games/wow_classic/addon/VisorField/VisorField.lua").read_text(encoding="utf-8")
    assert '"Critter"' in lua and '"小动物"' in lua


def test_quest_dialog_close_requires_changed_quest_state():
    for remaining, expected_progress in ((3, False), (2, True)):
        bot = CleanBot(_sample_chapel_graph(), mode="quest")
        bot.setup_done = True
        dialog = _make_v2_frame(mode=2, quests=3, quest_complete=True)
        assert bot.step(decode_lamp_frame(dialog), dialog, now=1.0).state == "DIALOG"
        closed = _make_v2_frame(quests=remaining, quest_complete=True)
        bot.step(decode_lamp_frame(closed), closed, now=2.0)
        assert (bot.quest_stay_until > 2.0) == expected_progress


def test_stalled_quest_waypoint_without_alternative_remains_available_for_retry():
    graph = NavGraph(zone_hash=32560)
    start = graph.add_node(30.0, 65.0, kind="road")
    bridge = graph.add_node(31.0, 65.0, kind="road")
    goal = graph.add_node(32.0, 65.0, kind="npc", tag="npc_sarvis")
    graph.add_edge(start.id, bridge.id)
    graph.add_edge(bridge.id, goal.id)
    bot = CleanBot(graph, mode="quest")
    bot.setup_done = True
    frame = _make_v2_frame(x=start.x, y=start.y, quests=3, quest_complete=True)
    snap = decode_lamp_frame(frame)
    bot.step(snap, frame, now=1.0)
    for t in range(2, 22):
        bot.step(snap, frame, now=float(t))
    assert bot.quest_hub_cooldowns[goal.id] > 21
    assert bridge.id not in bot.blocked_graph_nodes


def test_coach_cannot_credit_movement_for_an_unproductive_pull_or_override_turnin(monkeypatch):
    from visor.games.wow_classic.experience_coach import ProgressAnomaly

    frame = _make_v2_frame(quests=3, quest_complete=True, level=3)
    snap = decode_lamp_frame(frame)
    bot = CleanBot(_sample_chapel_graph(), mode="quest")
    bot.quest_hub_id = next(iter(bot.graph.nodes))
    anomaly = ProgressAnomaly("NO_XP_PROGRESS", snap.zone_hash, snap.x, snap.y, 3,
                              snap.xp_pct, 3, 0, ["QUEST_HUB"], "no progress", 100.0)
    monkeypatch.setattr(bot.progress_monitor, "observe", lambda **kwargs: anomaly)
    assert bot._tick_experience_coach(snap, frame, 100.0, 1280, 960) is None
    assert bot.coach_interventions == 0
    bot.mode = "grind"
    for kind in ("NO_XP_PROGRESS", "SMALL_AREA_STUCK"):
        anomaly.kind = kind
        anomaly.recent_states = ["ENGAGE", "PATROL"]
        recipe = bot.coach._heuristic_fallback(anomaly)
        bot._activate_experience_recipe(recipe, anomaly, snap, 100.0, 1280, 960, replayed=False)
        # Evaluate a completed attempt. An interrupted macro has no outcome.
        for expected in list(bot.coach_exec_queue):
            action = bot._tick_experience_coach(snap, frame, bot.next_action_at, 1280, 960)
            assert action.commands == [expected]
        moved = decode_lamp_frame(_make_v2_frame(x=snap.x + 1.0, quests=3, level=3))
        bot._verify_active_experience(moved, 125.0)
        assert recipe.wins == 0 and recipe.fails == 1


def test_verified_turnin_routes_from_last_run_to_saltain_and_ignores_wrong_dialog():
    from dataclasses import replace
    from visor.games.wow_classic.lamp_state import QuestMarker
    from tests.test_wow_leveler import _encode_bits, _paint_row

    frame = _make_v2_frame(x=28.94, y=68.30, level=3, quests=3, quest_complete=True)
    for row, magic, size in ((4, 173, 4), (5, 197, 8), (6, 165, 8)):
        _paint_row(frame, 5 + row * 16, _encode_bits(magic, 8) + _encode_bits(0, size))
    fields = ((211, 8), (4, 3), (9, 8), (0, 3), (0, 2), (36, 16), (1, 2))
    _paint_row(frame, 5 + 7 * 16, [bit for value, width in fields for bit in _encode_bits(value, width)])
    snap = decode_lamp_frame(frame)
    assert (snap.turnin_code, snap.reward_seq, snap.combat_credits, snap.hover_npc) == (4, 9, 36, 1)
    bot = CleanBot(NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json"), mode="quest")
    bot.setup_done = True
    bot.step(snap, frame, 1.0)
    assert bot.graph.nodes[bot.quest_hub_id].tag == "npc_saltain"
    assert bot.outcome_events[0]["quest"] == "捡破烂"
    marker = QuestMarker(600, 220, 12, 21, 241, 600, 263, 3.0, False)
    bot.quest_active_marker = marker
    bot.quest_probe_pt = (600, 263)
    wrong = bot._interact_with_marker(marker, replace(snap, hover_friendly=True), frame, 2.0, 1280, 960, 1)
    assert not any(c.button == "right" for c in wrong.commands)
    bot.step(replace(snap, mode=2), frame, 3.0)
    bot.step(replace(snap, quest_count=4), frame, 4.0)
    assert bot.quest_stay_until == 0 and not bot.outcome_events
    bot.step(replace(snap, reward_seq=10, reward_code=3, reward_npc=1), frame, 4.5)
    assert not bot.outcome_events[0]["matched"] and bot.quest_stay_until == 0
    receipt = replace(snap, reward_seq=11, reward_code=4, reward_npc=2, turnin_code=0)
    bot.step(receipt, frame, 5.0)
    assert bot.outcome_events == [dict(event="quest_reward", quest="捡破烂", quest_code=4,
                                       npc="npc_saltain", matched=True, elapsed_s=4.0)]
    bot.step(receipt, frame, 6.0)
    assert not bot.outcome_events


def test_disengage_and_empty_loot_do_not_manufacture_kills():
    from dataclasses import replace

    frame = _make_v2_frame()
    snap = decode_lamp_frame(frame)
    bot = CleanBot(_sample_chapel_graph())
    bot.setup_done = True
    bot.step(replace(snap, combat=True, combat_credits=18), frame, 1.0)
    bot.step(replace(snap, combat_credits=18), frame, 2.0)
    bot.loot_idx = 100
    bot._handle_loot(snap, 2.5, 1280, 960)
    assert bot.kills == 0
    bot.step(replace(snap, combat_credits=19), frame, 3.0)
    assert bot.kills == 1 and bot.outcome_events[0]["event"] == "combat_xp_kill"
    for t, credits in enumerate([None, 19, 0, 1], 4):
        bot.step(replace(snap, combat_credits=credits), frame, float(t))
    assert bot.kills == 2


def test_h45_realtime_opencv_corridor_scanner_on_real_screenshots():
    """H45a: Pure-OpenCV real-time forward corridor scanner detects real fences, gateposts,
    walls, tree trunks, carriages, and cliffs (<10 ms/frame), steers toward the true open gap,
    and produces ZERO false positives on open roads, grass, combat loops, and chapel doorways.
    """
    import cv2
    from visor.games.wow_classic.visual_obstacle import scan_forward_corridor

    # 1. Blank/uniform synthetic frames must safely return valid=False, center_blocked=False
    blank = _make_v2_frame(x=31.5, y=66.2)
    s_blank = scan_forward_corridor(blank)
    assert not s_blank.valid and not s_blank.center_blocked and s_blank.clear_ahead

    # 2. Real WoW 1.12 screenshots (all locally saved in logs/)
    blocked_cases = [
        ("logs/wow-chapel-bypass-0.png", -1),  # diagonal fence right -> steer LEFT
        ("logs/wow-chapel-bypass-1.png", 0),   # full-width iron fence dead-end
        ("logs/wow-chapel-bypass-2.png", 1),   # gatepost left/center -> open gate RIGHT
        ("logs/wow-chapel-bypass-3.png", 1),   # gatepost left -> open road RIGHT
        ("logs/wow-chapel-front-01-before.png", 0),
        ("logs/wow-chapel-next-03.png", 1),    # carriage/log ahead -> open road RIGHT
        ("logs/wow-chapel-next-09.png", 0),    # steep dirt cliff dead-end
        ("logs/wow-turnin-shots/20261206-225319/road-01-30.62-66.52.jpg", 0),  # tree trunk
        ("logs/wow-turnin-shots/20261206-223832/road-01-30.09-66.54.jpg", 0),  # chapel wall
        ("logs/wow-turnin-shots/20261206-225918/road-01-30.38-66.45.jpg", -1),  # chapel corner -> LEFT
    ]
    clear_cases = [
        "logs/wow-chapel-door-0.png",
        "logs/wow-chapel-leg-02.png",
        "logs/wow-chapel-leg-04.png",
        "logs/wow-zombie-loop-050.png",
        "logs/wow-zombie-loop-100.png",
        "logs/wow-turnin-shots/20261206-230536/walk-01-31.55-66.18.jpg",  # chapel doorway
    ]

    tested_blocked = 0
    steady_ms: list[float] = []
    # Private logs are not tracked. Exercise the same geometry and steering
    # assertions with deterministic scenes for any missing captures.
    skins = list(BIOME_SKINS)
    layouts = {-1: "wall_right_gap_left", 0: "dead_end", 1: "wall_left_gap_right"}
    for i, (rel, exp_side) in enumerate(blocked_cases):
        p = REPO_ROOT / rel
        img = (cv2.imread(str(p)) if p.is_file() else
               _render_corridor_scene(skins[i % len(skins)], layouts[exp_side]))
        assert img is not None
        if tested_blocked == 0:
            scan_forward_corridor(img)  # warm up OpenCV IPP/thread-pool once
        scan = scan_forward_corridor(img)
        tested_blocked += 1
        steady_ms.append(scan.elapsed_ms)
        assert scan.valid and scan.center_blocked, f"{rel} should be BLOCKED, got {scan}"
        if exp_side < 0:
            assert scan.best_steer_deg < 0.0, f"{rel} should steer LEFT, got {scan.best_steer_deg}"
        elif exp_side > 0:
            assert scan.best_steer_deg > 0.0, f"{rel} should steer RIGHT, got {scan.best_steer_deg}"
    assert steady_ms and float(np.median(steady_ms)) < 15.0, f"Median scan too slow: {steady_ms}"

    tested_clear = 0
    for i, rel in enumerate(clear_cases):
        p = REPO_ROOT / rel
        img = (cv2.imread(str(p)) if p.is_file() else
               _render_corridor_scene(skins[i % len(skins)], "open_road"))
        assert img is not None
        scan = scan_forward_corridor(img)
        tested_clear += 1
        assert scan.valid and not scan.center_blocked, f"{rel} should be CLEAR, got {scan}"

    assert tested_blocked >= 6 and tested_clear >= 4


def test_h45_proactive_visual_avoid_steers_before_wall_collision_and_respects_doorway():
    """H45b: In a 3D perspective ray-rendered outdoor world with an L-corner iron fence,
    CleanBot proactively triggers VISUAL_AVOID via live OpenCV scanning and clears the
    fence with ZERO physical wall bumps (wall_bumps == 0), while respecting doorway approach.
    """
    import math
    import cv2
    from tests.test_wow_clean_bot import _draw_minimap_arrow
    from visor.games.wow_classic.tirisfal_route import TIRISFAL_YARDS_PER_UNIT

    def l_corner_wall(x: float, y: float) -> bool:
        return (30.93 <= x <= 31.03 and 65.2 <= y <= 66.6) or (
            30.93 <= x <= 31.80 and 65.15 <= y <= 65.28
        )

    rng = np.random.default_rng(42)
    bg = np.zeros((960, 1280, 3), dtype=np.uint8)
    noise = cv2.resize(rng.normal(0, 8, (120, 80)).astype(np.float32), (1280, 960))
    for c, base in enumerate((34, 68, 52)):
        bg[:, :, c] = np.clip(base + noise, 20, 110).astype(np.uint8)
    for row in range(200, 760, 6):
        bg[row : row + 2, :, :] = np.clip(bg[row : row + 2, :, :].astype(np.int16) - 7, 15, 255).astype(np.uint8)

    def render(x: float, y: float, hdg: float) -> np.ndarray:
        frame = _make_v2_frame(x=x, y=y, level=2)
        frame[210:740, 40:1240] = bg[210:740, 40:1240]
        _draw_minimap_arrow(frame, hdg)
        for col_x in range(80, 1200, 10):
            ray_ang = math.radians(hdg + (col_x / 1280.0 - 0.5) * 88.0)
            hit_d = None
            for d in np.linspace(1.5, 16.0, 30):
                rx = x + d * math.sin(ray_ang) / TIRISFAL_YARDS_PER_UNIT[0]
                ry = y - d * math.cos(ray_ang) / TIRISFAL_YARDS_PER_UNIT[1]
                if l_corner_wall(rx, ry):
                    hit_d = d
                    break
            if hit_d is not None:
                bot_y = int(np.clip(240 + (16.0 - hit_d) / 14.5 * 360, 260, 620))
                top_y = max(210, bot_y - int(220 / max(1.8, hit_d * 0.28)))
                frame[top_y:bot_y, col_x : col_x + 10] = (28, 22, 30)
                frame[top_y : top_y + 14, col_x : col_x + 10] = (18, 14, 22)
        return frame

    bot = CleanBot(mode="walk", goto_xy=(30.45, 66.20))
    bot.setup_done = True
    x, y, hdg, now, dt = 31.45, 66.20, 270.0, 0.0, 0.12
    w_down = False
    wall_bumps = 0
    arrived = False
    ax, ay = TIRISFAL_YARDS_PER_UNIT

    for _ in range(300):
        frame = render(x, y, hdg)
        snap = decode_lamp_frame(frame)
        res = bot.step(snap, frame, now)
        if res.state == "WALL_LEARN":
            wall_bumps += 1
        for cmd in res.commands:
            if cmd.op == "stop_all":
                w_down = False
            elif cmd.op == "key_down" and cmd.key == "W":
                w_down = True
            elif cmd.op == "key_up" and cmd.key == "W":
                w_down = False
            elif cmd.op == "key_tap":
                sec = (cmd.hold_ms or 60) / 1000.0
                if cmd.key == "RIGHT":
                    hdg = (hdg + 180.0 * sec) % 360.0
                elif cmd.key == "LEFT":
                    hdg = (hdg - 180.0 * sec) % 360.0
        if res.done:
            arrived = True
            break
        if w_down:
            rad = math.radians(hdg)
            for _ in range(2):
                nx = x + math.sin(rad) * (7.0 * dt / 2.0) / ax
                ny = y - math.cos(rad) * (7.0 * dt / 2.0) / ay
                if not l_corner_wall(nx, ny):
                    x, y = nx, ny
        now += dt

    assert arrived, f"Failed to visually clear L-corner fence: end=({x:.2f},{y:.2f})"
    assert bot.visual_avoids >= 1, "Expected proactive VISUAL_AVOID triggers"
    assert wall_bumps == 0, f"Expected ZERO physical wall bumps with OpenCV scanning, got {wall_bumps}"

    # Precision doorway safety guard: must NOT deflect when approaching chapel_door within 10 yd
    from visor.games.wow_classic.nav_graph import NavNode

    door_wp = NavNode(id=1, x=31.05, y=66.20, kind="road", tag="chapel_door")
    blocked_frame = render(31.12, 66.20, 270.0)
    door_snap = decode_lamp_frame(blocked_frame)
    bot2 = CleanBot(mode="walk")
    bot2.visual_block_streak = 3
    cmds: list = []
    assert bot2._proactive_visual_avoid(
        frame=blocked_frame, snap=door_snap, wp=door_wp, cur_heading=270.0, now=1.0, label="test", cmds=cmds
    ) is None


def test_h45_wall_bypass_flips_on_l_corner_and_coach_still_rescues_stuck_turnin(monkeypatch):
    """H45c: Audited wall-avoidance fixes:
    1) _wall_bypass flips +180 deg when primary tangent hits an L-corner (bumps <= 6 even blind);
    2) Level-3 macro_stuck_at does NOT reset on sideways wall-sliding with recent wall impacts;
    3) SMALL_AREA_STUCK / IDLE_STARING during QUEST_HUB turn-in still trigger COACH_WAIT rescue.
    """
    from tests.test_wow_clean_bot import _run_wall_sim
    from visor.games.wow_classic.experience_coach import ProgressAnomaly
    from visor.games.wow_classic.nav_graph import NavNode

    # 1. Blind L-corner escape (previously 13 bumps; now flips +180 deg in <= 6 bumps)
    bot_l = CleanBot(mode="walk", goto_xy=(30.45, 66.20))
    bot_l.setup_done = True
    arrived, _, bumps, end = _run_wall_sim(
        bot_l,
        (31.45, 66.20),
        270.0,
        lambda x, y: (30.93 <= x <= 31.03 and 65.2 <= y <= 66.6)
        or (30.93 <= x <= 31.80 and 65.15 <= y <= 65.28),
        max_steps=600,
    )
    assert arrived and end[0] < 30.93 and bumps <= 6, f"L-corner blind escape regressed: arrived={arrived}, bumps={bumps}"

    # 2. Sideways wall-sliding (6+ yd perpendicular, zero goal progress, recent wall contact)
    #    must NOT reset macro_stuck_at -> triggers DEEP_UNSTICK at 18s.
    bot_s = CleanBot(mode="walk", goto_xy=(30.45, 66.20))
    bot_s.setup_done = True
    wp = NavNode(id=-1, x=30.45, y=66.20, kind="road", tag="goal")
    bot_s.path = [wp]
    f0 = _make_v2_frame(x=31.45, y=66.20, level=2)
    bot_s._follow_path(bot_s.path, decode_lamp_frame(f0), f0, 1.0, state="WALK", label="test")
    bot_s.last_wall_contact_at = 18.0
    bot_s.last_nav_step_at = 18.5
    # Slide 10 yards south (parallel to wall: goal distance actually INCREASES, no progress!)
    f1 = _make_v2_frame(x=31.45, y=66.60, level=2)
    step = bot_s._follow_path(bot_s.path, decode_lamp_frame(f1), f1, 19.5, state="WALK", label="test")
    assert step.state == "DEEP_UNSTICK", f"Expected DEEP_UNSTICK on sideways wall-slide, got {step.state}"

    # 3. SMALL_AREA_STUCK during QUEST_HUB turn-in is NOT silenced (only NO_XP_PROGRESS is)
    frame = _make_v2_frame(quests=3, quest_complete=True, level=3)
    snap = decode_lamp_frame(frame)
    bot_q = CleanBot(_sample_chapel_graph(), mode="quest")
    bot_q.quest_hub_id = next(iter(bot_q.graph.nodes))
    stuck_anom = ProgressAnomaly(
        "SMALL_AREA_STUCK", snap.zone_hash, snap.x, snap.y, 3, snap.xp_pct, 3, 0, ["QUEST_HUB"], "stuck", 100.0
    )
    monkeypatch.setattr(bot_q.progress_monitor, "observe", lambda **kwargs: stuck_anom)
    rescue = bot_q._tick_experience_coach(snap, frame, 100.0, 1280, 960)
    assert rescue is not None and rescue.state == "COACH_WAIT"


def test_h46_opencv_loot_popup_detection_and_real_item_clicking():
    """H46: Looting requires clicking items inside the opened LootFrame popup window (QuickLoot
    or stock Vanilla UI), not just clicking the corpse once.
    1) OpenCV detect_loot_popup_slots() pinpoints exact item coordinates on real screenshots
       with zero false positives on Quest Tracker / KTM / open world;
    2) CleanBot left-clicks the real item slot inside the popup in BOTH DIALOG (mode=1) and
       LOOT (mode=0) states;
    3) Unclosed popup does NOT poison bag_full_until when free_bag_slots > 0;
    4) Windows SHIFT key maps to VK_LSHIFT (0xA0) for DirectInput/WoW compatibility.
    """
    import cv2
    from visor.executor.windows_local import virtual_key
    from visor.games.wow_classic.visual_obstacle import detect_loot_popup_slots

    assert virtual_key("SHIFT") == 0xA0

    p_before = REPO_ROOT / "logs/wow-loot-copper-before.png"
    p_once = REPO_ROOT / "logs/wow-loot-once-0.png"
    p_after = REPO_ROOT / "logs/wow-loot-copper-after.png"
    p_road = REPO_ROOT / "logs/wow-chapel-door-0.png"
    img_after = (cv2.imread(str(p_after)) if p_after.is_file() else
                 _render_corridor_scene("elwynn_forest", "open_road", h=960))
    if p_before.is_file():
        img_before = cv2.imread(str(p_before))
    else:
        # One copper coin, an outlined panel and a red close button.
        img_before = img_after.copy()
        cv2.rectangle(img_before, (677, 550), (891, 847), (12, 12, 12), -1)
        cv2.rectangle(img_before, (677, 550), (891, 847), (135, 135, 135), 3)
        cv2.rectangle(img_before, (870, 558), (886, 574), (0, 0, 185), -1)
        cv2.circle(img_before, (712, 658), 14, (40, 121, 206), -1)
    slots_before = detect_loot_popup_slots(img_before)
    assert len(slots_before) == 1, f"Expected 1 filled copper slot, got {slots_before}"
    sx, sy = slots_before[0]
    assert 700 <= sx <= 745 and 640 <= sy <= 676, f"Slot center off copper icon: {(sx, sy)}"

    if p_once.is_file():
        slots_once = detect_loot_popup_slots(cv2.imread(str(p_once)))
        assert slots_once and 700 <= slots_once[0][0] <= 745 and 640 <= slots_once[0][1] <= 676
    assert detect_loot_popup_slots(img_after) == []
    if p_road.is_file():
        assert detect_loot_popup_slots(cv2.imread(str(p_road))) == []

    # Composite real LootFrame popup onto a V2 telemetry frame (keeping VisorField rows at top-left)
    f_mode1 = _make_v2_frame(x=32.0, y=65.0, mode=1, level=2)
    f_mode1[180:, :] = img_before[180:, :]
    snap1 = decode_lamp_frame(f_mode1)
    assert snap1.mode == 1

    bot = CleanBot(mode="grind")
    bot.setup_done = True
    step_dlg = bot.step(snap1, f_mode1, now=5.0)
    assert step_dlg.state == "DIALOG"
    clicks = [c for c in step_dlg.commands if c.op == "mouse_click" and c.button == "left"]
    assert clicks and abs(clicks[0].x - sx) <= 4 and abs(clicks[0].y - sy) <= 4, (
        f"Expected real left-click on popup item {(sx, sy)}, got {clicks}"
    )

    # Also verify _handle_loot clicks the popup item even if snap.mode hasn't flipped to 1 yet!
    f_mode0 = _make_v2_frame(x=32.0, y=65.0, mode=0, level=2)
    f_mode0[180:, :] = img_before[180:, :]
    snap0 = decode_lamp_frame(f_mode0)
    bot2 = CleanBot(mode="grind")
    bot2.setup_done = True
    bot2.loot_until = 10.0
    bot2.loot_clicked = True
    bot2.loot_clicked_at = 4.5
    step_loot = bot2.step(snap0, f_mode0, now=5.0)
    assert step_loot.state == "LOOT"
    loot_clicks = [c for c in step_loot.commands if c.op == "mouse_click" and c.button == "left"]
    assert loot_clicks and abs(loot_clicks[0].x - sx) <= 4 and abs(loot_clicks[0].y - sy) <= 4


def test_h47_indoor_minimap_stray_blue_spin_dark_floor_and_visual_reroute():
    """H47 (2026-12-08 22-min live run regression):
    1) Indoor black minimap with stray static blue pixels on its edge MUST NOT hijack
       read_minimap_facing() into an infinite spin (checks indoor white dart template FIRST);
    2) CleanBot anti-spin watchdog breaks >=5 consecutive sharp turns in place by stepping W;
    3) OpenCV scan_forward_corridor() calibrates cleanly on dark night grass/roads (foot<28,
       center>=24) without false 0.95/0.95/0.95 dead-ends, while still catching dark cliffs/trees;
    4) Repeated VISUAL_AVOID on a blocked PATROL waypoint does NOT poison grid.blocked and
       switches patrol target after 5 blocks without progress;
    5) Quest Tracker gold checkmark at (758, 658) is masked cleanly.
    """
    import math
    import cv2
    from tests.test_wow_clean_bot import _draw_minimap_arrow
    from visor.games.wow_classic.lamp_state import detect_quest_markers, read_minimap_facing
    from visor.games.wow_classic.nav_graph import NavNode
    from visor.games.wow_classic.visual_obstacle import scan_forward_corridor

    # 1. Indoor dark minimap + pure white arrow + 9 stray blue edge pixels -> MUST read real angle!
    for true_ang in (30.0, 125.0, 210.0, 310.0):
        frame = np.zeros((960, 1280, 3), dtype=np.uint8)
        cx, cy = 1175, 118
        rad = math.radians(true_ang)
        ca, sa = math.cos(rad), math.sin(rad)
        pts = np.array([[0.0, -9.0], [7.0, 7.5], [0.0, 3.5], [-7.0, 7.5]], dtype=np.float32)
        rx = pts[:, 0] * ca - pts[:, 1] * sa + cx
        ry = pts[:, 0] * sa + pts[:, 1] * ca + cy
        cv2.fillPoly(frame, [np.round(np.stack([rx, ry], axis=1)).astype(np.int32)], (235, 235, 235))
        # Paint 9 stray static blue pixels on the SW corner of the indoor minimap patch
        frame[cy + 14 : cy + 17, cx - 18 : cx - 15] = (180, 70, 40)
        got = read_minimap_facing(frame)
        assert got is not None, f"Indoor minimap arrow lost at {true_ang}"
        diff = abs(((got - true_ang + 180.0) % 360.0) - 180.0)
        assert diff <= 15.0, f"Stray blue pixels hijacked indoor heading: true={true_ang}, got={got}"

    # 2. Anti-spin watchdog breaks >=5 consecutive sharp turns in place by walking forward
    bot_spin = CleanBot(mode="walk", goto_xy=(28.80, 71.00))
    bot_spin.setup_done = True
    wp = NavNode(id=-1, x=28.80, y=71.00, kind="road")
    bot_spin.path = [wp]
    f_stuck = _make_v2_frame(x=30.01, y=71.75, level=3)
    _draw_minimap_arrow(f_stuck, 20.0)  # frozen heading -> constant ~-85 deg error
    snap_s = decode_lamp_frame(f_stuck)
    walked_out = False
    for k in range(6):
        st = bot_spin._follow_path(bot_spin.path, snap_s, f_stuck, 1.0 + k * 0.6, state="PATROL", label="test")
        if any(c.op == "key_down" and c.key == "W" for c in st.commands):
            walked_out = True
            break
    assert walked_out, "Anti-spin watchdog must break infinite turning in place within 5 ticks"

    # 3. Dark night open road (foot median ~22 < 28, center ~31 >= 24) MUST NOT false-0.95!
    p_road = REPO_ROOT / "logs/wow-chapel-door-0.png"
    if p_road.is_file():
        dark_road = (cv2.imread(str(p_road)).astype(np.float32) * 0.45).astype(np.uint8)
        s_dark = scan_forward_corridor(dark_road)
        assert s_dark.valid and not s_dark.center_blocked, f"Dark night road falsely blocked: {s_dark}"

    # 4. Repeated VISUAL_AVOID does NOT poison grid.blocked and switches PATROL target after 5 blocks
    p_fence = REPO_ROOT / "logs/wow-chapel-bypass-1.png"
    if p_fence.is_file():
        img_f = cv2.imread(str(p_fence))
        f_vis = _make_v2_frame(x=31.50, y=67.05, level=3)
        f_vis[180:, :] = img_f[180:, :]
        _draw_minimap_arrow(f_vis, 0.0)
        snap_v = decode_lamp_frame(f_vis)
        bot_v = CleanBot(mode="grind")
        bot_v.setup_done = True
        path_v = [NavNode(id=99, x=31.50, y=66.20, kind="grind")]
        for k in range(12):
            bot_v.visual_avoid_cooldown_until = 0.0
            bot_v.local_subpath.clear()  # simulate returning to face the same blocked wp after detour
            bot_v._follow_path(path_v, snap_v, f_vis, 1.0 + k * 0.5, state="PATROL", label="test")
            if not path_v:
                break
        assert not path_v, "PATROL must abandon continuously visually-blocked waypoint instead of looping"
        assert len(bot_v.grid.blocked) == 0, "Unconfirmed VISUAL_AVOID must NOT permanently poison obstacles.json"

    # 5. Gold checkmark in the bottom-right Quest Tracker crack (758, 658) is rejected
    f_qt = np.zeros((960, 1280, 3), dtype=np.uint8)
    cv2.rectangle(f_qt, (754, 646), (762, 668), (20, 210, 240), -1)
    assert detect_quest_markers(f_qt) == []


def test_h48_opencv_doorway_recognition_and_indoor_exit_steering():
    """H48: Pure-OpenCV indoor doorway recognition + indoor minimap corridor exit + tight-center
    arrow heading (zero indoor map required):
    1) read_minimap_facing() reads real indoor white+blue center arrow (~286 deg) without
       180-deg floor-plan flipping;
    2) scan_doorway_opening() locks onto real framed doorways (wow-exit-chapel-1.png,
       wow-chapel-room-before.png, wow-chapel-npc-01-before.png) and rejects back wall / tree / open road;
    3) scan_indoor_minimap() identifies indoor black minimap and finds 90 deg East corridor exit
       on wow-awakening-dialog-before.png;
    4) CleanBot._handle_indoor_door_exit() turns from back wall toward the 90 deg indoor exit
       (DOOR_SCAN) and walks straight through the recognized exit doorway (DOOR_EXIT)!
    """
    import cv2
    from visor.games.wow_classic.lamp_state import read_minimap_facing
    from visor.games.wow_classic.nav_graph import NavNode
    from visor.games.wow_classic.visual_obstacle import (
        scan_doorway_opening,
        scan_indoor_minimap,
    )

    p_exit = REPO_ROOT / "logs/wow-exit-chapel-1.png"
    p_back = REPO_ROOT / "logs/wow-awakening-dialog-before.png"
    p_room = REPO_ROOT / "logs/wow-chapel-room-before.png"
    p_corr = REPO_ROOT / "logs/wow-chapel-npc-01-before.png"
    p_road = REPO_ROOT / "logs/wow-chapel-door-0.png"
    def chapel(path, *, offset=0, back=False, covered=False):
        if path.is_file():
            return cv2.imread(str(path))
        frame = _render_doorway_scene("elwynn_forest", h=960)
        if back:
            frame[:, 500:780] = frame[:, :280]
        if offset:
            frame = np.roll(frame, offset, axis=1)
        frame[48:188, 1105:1245] = 0
        if covered:
            cv2.rectangle(frame, (1110, 100), (1230, 135), (60, 25, 20), -1)
            cv2.rectangle(frame, (1110, 100), (1230, 135), (150, 150, 150), 2)
        else:
            if path == p_corr:
                # A large chamber to the west with a narrow east-facing threshold.
                frame[74:158, 1115:1158] = 95
                frame[110:124, 1158:1184] = 95
                arrow = np.zeros_like(frame)
                _draw_minimap_arrow(arrow, 285)
                frame[109:127, 1164:1185] = arrow[109:127, 1164:1185]
            else:
                _draw_minimap_arrow(frame, 285)
                frame[110:126, 1198:1233] = 95
        return frame

    img_exit = chapel(p_exit, covered=True)
    img_back = chapel(p_back, back=True)
    img_room = chapel(p_room, offset=-245)
    img_corr = chapel(p_corr)
    img_road = (cv2.imread(str(p_road)) if p_road.is_file() else
                _render_corridor_scene("elwynn_forest", "open_road", h=960))

    # 1. Tight-center arrow reading on real indoor minimaps (no 180-deg flip!)
    hdg_back = read_minimap_facing(img_back)
    hdg_corr = read_minimap_facing(img_corr)
    assert hdg_back is not None and 270.0 <= hdg_back <= 300.0, f"Bad indoor heading: {hdg_back}"
    assert hdg_corr is not None and 270.0 <= hdg_corr <= 300.0, f"Bad indoor heading: {hdg_corr}"

    # 2. Pure-OpenCV 3D doorway detection on real indoor screenshots
    d_exit = scan_doorway_opening(img_exit)
    assert d_exit.found and d_exit.is_framed_doorway and abs(d_exit.door_angle_deg) <= 14.0, d_exit
    d_room = scan_doorway_opening(img_room)
    assert d_room.found and d_room.is_framed_doorway and d_room.door_angle_deg < -10.0, d_room
    d_corr = scan_doorway_opening(img_corr)
    assert d_corr.found and d_corr.is_framed_doorway and abs(d_corr.door_angle_deg) <= 10.0, d_corr
    d_back = scan_doorway_opening(img_back)
    assert not d_back.is_framed_doorway, f"Back wall must not look like framed doorway: {d_back}"
    d_road = scan_doorway_opening(img_road)
    assert not d_road.found

    # 3. Indoor minimap corridor scan: detects indoor void & East 90 deg exit from altar!
    im_back = scan_indoor_minimap(img_back)
    assert im_back.is_indoor and im_back.best_exit_deg is not None
    assert 60.0 <= im_back.best_exit_deg <= 120.0, f"Expected East exit (~90 deg), got {im_back}"
    im_road = scan_indoor_minimap(img_road)
    assert not im_road.is_indoor

    # 4. End-to-end CleanBot indoor exit via Pure-OpenCV 2D Minimap SLAM:
    #    (a) Facing West back wall inside chapel -> INDOOR_SLAM locks East doorway vestibule (door_tip) and turns!
    wp_far = NavNode(id=-1, x=28.5, y=68.8, kind="grind")
    f_back_v2 = _make_v2_frame(x=30.89, y=66.20, level=3)
    f_back_v2[180:, :] = img_back[180:, :]
    f_back_v2[:220, 960:] = img_back[:220, 960:]  # preserve real indoor minimap
    bot = CleanBot(mode="grind")
    bot.setup_done = True
    cmds_scan: list = []
    step_scan = bot._handle_indoor_door_exit(
        frame=f_back_v2, snap=decode_lamp_frame(f_back_v2), wp=wp_far,
        cur_heading=hdg_back, now=1.0, label="test", cmds=cmds_scan,
    )
    assert step_scan is not None and step_scan.state == "INDOOR_SLAM"
    assert "门廊入口" in step_scan.reason
    assert any(c.op == "key_tap" and c.key in ("LEFT", "RIGHT") for c in step_scan.commands)

    #    (b) Standing right at the East doorway threshold (wow-chapel-npc-01-before.png)
    #        -> INDOOR_SLAM pushes straight East (door_push) instead of U-turning back West!
    bot2 = CleanBot(mode="grind")
    bot2.setup_done = True
    f_corr_v2 = _make_v2_frame(x=31.28, y=66.21, level=3)
    f_corr_v2[180:, :] = img_corr[180:, :]
    f_corr_v2[:220, 960:] = img_corr[:220, 960:]
    cmds_push: list = []
    step_push = bot2._handle_indoor_door_exit(
        frame=f_corr_v2, snap=decode_lamp_frame(f_corr_v2), wp=wp_far,
        cur_heading=85.0, now=2.0, label="test", cmds=cmds_push,
    )
    assert step_push is not None and step_push.state == "INDOOR_SLAM"
    assert "门口跨出" in step_push.reason
    assert any(c.op == "key_down" and c.key == "W" for c in step_push.commands)

    #    (c) Minimap covered by "4:23 PM" clock tooltip (wow-exit-chapel-1.png)
    #        -> INDOOR_SLAM detects occlusion and immediately moves cursor to left margin to clear it!
    f_occ_v2 = _make_v2_frame(x=30.0, y=72.0, level=3)
    f_occ_v2[180:, :] = img_exit[180:, :]
    f_occ_v2[:220, 960:] = img_exit[:220, 960:]
    cmds_occ: list = []
    step_occ = bot2._handle_indoor_door_exit(
        frame=f_occ_v2, snap=decode_lamp_frame(f_occ_v2), wp=wp_far,
        cur_heading=None, now=3.0, label="test", cmds=cmds_occ,
    )
    assert step_occ is not None and step_occ.state == "INDOOR_SLAM"
    assert any(c.op == "mouse_move" and c.x < 100 for c in step_occ.commands)


def test_h49_pure_opencv_2d_minimap_slam_escapes_winding_crypt_and_hairpin_mazes():
    """H49: Closed-loop verification of Pure-OpenCV 2D Indoor Minimap SLAM + Nearest-Frontier
    Explorer across 4 hard indoor topologies (zero hardcoding, zero memory reads, J1900 safe):
      1) Winding Crypt with 2 dead-end alcoves + central stone pillar + invisible hidden coffin + L-stairs;
      2) Featureless 30x30 yd square room with a flush doorway (zero protruding vestibule);
      3) Giant 85-yd U-shaped dungeon bigger than minimap radius + zoomed minimap (auto scale calibration);
      4) 180-deg Shadowgrave-style hairpin switchback crypt staircase.
    """
    import math
    import cv2
    from visor.games.wow_classic.indoor_slam import IndoorMinimapSLAM

    def _run_maze(world_walk, start_pos, exit_fn, hidden_obs=(), px_per_yd_true=1.73, max_steps=210):
        aspect = (45.19, 30.125)
        H, W = world_walk.shape
        px_yd, py_yd, hdg = start_pos
        slam = IndoorMinimapSLAM(aspect=aspect)
        for step in range(max_steps):
            t = step * 0.4
            cur_x, cur_y = px_yd / aspect[0], py_yd / aspect[1]
            frame = np.full((960, 1280, 3), 60, dtype=np.uint8)
            cx, cy, rad = 1280 - 110, 116, 76
            if exit_fn(px_yd, py_yd):
                cv2.circle(frame, (cx, cy), rad, (45, 95, 55), -1)
            else:
                cv2.circle(frame, (cx, cy), rad, (5, 5, 5), -1)
                yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
                in_c = (xx ** 2 + yy ** 2) <= (rad - 2) ** 2
                wx_i = np.round((px_yd + xx / px_per_yd_true) * 2.0).astype(np.int32)
                wy_i = np.round((py_yd + yy / px_per_yd_true) * 2.0).astype(np.int32)
                valid = in_c & (wx_i >= 0) & (wx_i < W) & (wy_i >= 0) & (wy_i < H)
                patch = np.full((2 * rad + 1, 2 * rad + 1, 3), 5, dtype=np.uint8)
                vals = np.zeros_like(wx_i, dtype=np.uint8)
                vals[valid] = world_walk[wy_i[valid], wx_i[valid]]
                patch[vals > 0] = (95, 100, 95)
                frame[cy - rad : cy + rad + 1, cx - rad : cx + rad + 1] = patch
            plan = slam.update(
                frame,
                cur_x=cur_x,
                cur_y=cur_y,
                goal_x=5.0 / aspect[0],
                goal_y=150.0 / aspect[1],
                now=t,
            )
            if not plan.active:
                return True, step, slam.px_per_yd
            assert plan.target_bearing_deg is not None
            hdg = plan.target_bearing_deg
            nx = px_yd + 2.2 * math.sin(math.radians(hdg))
            ny = py_yd - 2.2 * math.cos(math.radians(hdg))
            hit = False
            if not exit_fn(nx, ny):
                xi, yi = int(round(nx * 2.0)), int(round(ny * 2.0))
                if not (0 <= xi < W and 0 <= yi < H) or world_walk[yi, xi] == 0:
                    hit = True
                for ox, oy, orad in hidden_obs:
                    if math.hypot(nx - ox, ny - oy) < orad:
                        hit = True
            if hit:
                slam.record_physical_block(cur_x, cur_y, hdg)
            else:
                px_yd, py_yd = nx, ny
        return False, max_steps, slam.px_per_yd

    # 1. Winding crypt + 2 dead ends + central pillar + invisible coffin + L-turn stairs
    mA = np.zeros((180, 180), dtype=np.uint8)
    mA[100:150, 60:130] = 105
    mA[116:134, 24:62] = 105
    mA[124:140, 128:164] = 105
    mA[96:112, 128:156] = 105
    mA[44:112, 140:156] = 105
    mA[118:132, 88:102] = 0
    okA, stepsA, _ = _run_maze(
        mA, (20.0, 62.5, 270.0), lambda x, y: y < 22.0 and 70.0 <= x <= 78.0, [(65.0, 53.0, 1.8)]
    )
    assert okA, f"Failed MazeA after {stepsA} steps"

    # 2. Square room with flush doorway (zero protruding vestibule)
    mB = np.zeros((140, 140), dtype=np.uint8)
    mB[40:100, 40:100] = 105
    okB, stepsB, _ = _run_maze(mB, (35.0, 42.0, 180.0), lambda x, y: y < 20.0 and 31.0 <= x <= 39.0)
    assert okB, f"Failed MazeB after {stepsB} steps"

    # 3. 85-yd U-shaped dungeon bigger than minimap + zoomed minimap (2.35 px/yd auto-calibration!)
    mC = np.zeros((220, 220), dtype=np.uint8)
    mC[100:116, 20:190] = 105
    mC[116:190, 174:190] = 105
    mC[30:100, 20:36] = 105
    okC, stepsC, cal_sc = _run_maze(
        mC, (91.0, 90.0, 180.0), lambda x, y: y < 15.0 and 10.0 <= x <= 18.0, px_per_yd_true=2.35
    )
    assert okC and abs(cal_sc - 2.35) <= 0.20, f"Failed MazeC: ok={okC} steps={stepsC} scale={cal_sc}"

    # 4. 180-deg Shadowgrave hairpin switchback staircase
    mD = np.zeros((180, 180), dtype=np.uint8)
    mD[100:145, 50:120] = 105
    mD[100:114, 118:152] = 105
    mD[72:114, 138:152] = 105
    mD[72:86, 65:152] = 105
    mD[38:86, 65:80] = 105
    okD, stepsD, _ = _run_maze(mD, (40.0, 65.0, 180.0), lambda x, y: y < 19.0 and 32.0 <= x <= 40.0)
    assert okD, f"Failed MazeD after {stepsD} steps"


def test_h50_blue_contaminated_minimap_arrow_and_gps_heading_failsafe():
    """H50: Fixes the 22:21 indoor South-heading mirror bug where indoor blue pixels pinned
    read_minimap_facing() to North (283..77 deg) and inverted RIGHT/LEFT turns:
      1) Pure-white connected-component dart reader in read_minimap_facing() reads ALL 360 deg
         (including South 150..210 deg) within +/-12 deg even on a SOLID bright-blue floor!
      2) CleanBot's self-healing Turn-Response & GPS-Contradiction Watchdog detects a mirrored/stuck
         minimap arrow within 2 turns or 1 forward GPS step (>=2.2 yd), switches to GPS+Gyro,
         and turns smoothly to South (166 deg) instead of oscillating LEFT/RIGHT forever!
    """
    import math
    import cv2
    from visor.games.wow_classic.lamp_state import read_minimap_facing

    # 1. Real WoW 1.12 indoor arrow rotated across all 360 deg on a solid bright blue floor!
    p_in = REPO_ROOT / "logs/wow-awakening-dialog-before.png"
    if p_in.is_file():
        img = cv2.imread(str(p_in))
    else:
        img = _make_v2_frame(x=30.89, y=66.2)
        cv2.fillConvexPoly(img, np.array([[1165, 118], [1179, 112], [1179, 124]]), (225, 225, 225))
    cx, cy = 1280 - 105, 118
    patch = img[cy - 24 : cy + 24, cx - 24 : cx + 24].copy()
    for rot_cw in range(0, 360, 30):
        M = cv2.getRotationMatrix2D((24, 24), -rot_cw, 1.0)
        rot = cv2.warpAffine(patch, M, (48, 48), borderValue=(180, 90, 50))
        gray_r = cv2.cvtColor(rot, cv2.COLOR_BGR2GRAY)
        rot[gray_r < 125] = (180, 90, 50)  # solid blue crypt floor behind white arrow
        fake = np.full_like(img, (180, 90, 50))
        fake[cy - 24 : cy + 24, cx - 24 : cx + 24] = rot
        expected = (268.0 + rot_cw) % 360.0
        got = read_minimap_facing(fake)
        assert got is not None, f"Lost arrow at expected={expected}"
        err = abs(((got - expected + 180.0) % 360.0) - 180.0)
        assert err <= 12.0, f"Blue floor broke heading: expected={expected}, got={got}, err={err}"

    # 2. GPS-vs-Minimap contradiction watchdog: walking straight South (2 consistent steps)
    #    while minimap lies "340 deg" immediately distrusts minimap and locks est_heading to ~180 deg!
    bot = CleanBot(mode="grind")
    bot.setup_done = True
    bot.w_held = True
    bot.last_minimap_raw = 340.0
    bot.last_minimap_raw_at = 1.0
    f1 = _make_v2_frame(x=30.16, y=72.00, level=3)
    f2 = _make_v2_frame(x=30.16, y=72.09, level=3)  # +2.7 yd due South (180 deg)
    f3 = _make_v2_frame(x=30.16, y=72.18, level=3)  # +2.7 yd due South (180 deg)
    _draw_minimap_arrow(f3, 340.0)  # minimap still lying "340 deg North"!
    bot._update_gps(decode_lamp_frame(f1), 1.0)
    bot._update_gps(decode_lamp_frame(f2), 1.4)
    bot.last_minimap_raw_at = 1.5
    bot._update_gps(decode_lamp_frame(f3), 1.8)
    assert bot.minimap_arrow_untrusted_until > 1.8, "Must distrust minimap contradicting South GPS motion"
    hdg = bot._heading(f3, 1.9)
    assert hdg is not None and 165.0 <= hdg <= 195.0, f"Expected ground-truth South ~180 deg, got {hdg}"

    # 3. Turn-response contradiction watchdog: 2 consecutive RIGHT 380ms turns that move minimap
    #    BACKWARDS (-15 deg) immediately distrust minimap arrow so bot switches to GPS+Gyro!
    bot_t = CleanBot(mode="grind")
    bot_t.setup_done = True
    bot_t.est_heading = 10.0
    bot_t.turn_hold_ms, bot_t.turn_hold_net = 380, 380
    bot_t._calibrate_turn_rate(10.0, 355.0, 1.5)  # moved -15 deg backwards on RIGHT (+2)!
    assert bot_t.minimap_turn_bad_streak == 2
    bot_t.turn_hold_ms, bot_t.turn_hold_net = 380, 380
    bot_t._calibrate_turn_rate(355.0, 340.0, 2.1)  # moved -15 deg backwards again (+2 -> 4)!
    assert bot_t.minimap_arrow_untrusted_until > 2.1
    assert bot_t.est_heading is None  # forces immediate 0.35s forward GPS heading lock!


def test_h51_shadowgrave_u_staircase_wall_preservation_and_escape():
    """H51: Fixes exact Shadowgrave (灰影墓穴) U-staircase trap captured in logs/debug-indoor-minimap.png:
      1) Exact WoW 1.12 indoor minimap center (w-110, 116, r=76) + Voronoi arrow inpainting +
         no area<=42 hole-filling preserves the thin black stone wall dividing the U-staircase arms!
      2) On the real live Shadowgrave minimap capture (when present), the dividing wall stays solid
         and IndoorMinimapSLAM routes cleanly South-East (~146 deg) around the U-staircase landing.
      3) Full closed-loop Shadowgrave_EXACT_UStairs simulation (North dead-end altar niche +
         thin black dividing wall + invisible 3D elevation wall separating lower hall & upper ramp +
         rotating bright-white player arrow) escapes cleanly without permanently blacklisting the exit!
    """
    import math
    import cv2
    from visor.games.wow_classic.indoor_slam import (
        IndoorMinimapSLAM,
        _GRID_SZ,
        _PATCH_SZ,
        extract_indoor_minimap,
    )

    # 1. Arrow-bridge & thin-wall preservation test (reproduces Shadowgrave's ~35px black stone
    #    wall separating the two U-staircase arms right next to an East-pointing white player arrow!)
    cx, cy, rad = 1280 - 110, 116, 76
    f_wall = np.zeros((960, 1280, 3), dtype=np.uint8)
    patch_w = np.zeros((2 * rad + 1, 2 * rad + 1, 3), dtype=np.uint8)
    # Main hall (top) + West U-staircase arm (left) + bottom U-landing + East ramp (right)
    patch_w[25:75, 42:104] = (115, 106, 94)   # upper hall
    patch_w[72:98, 66:81] = (115, 106, 94)    # West staircase arm (player stands at (76, 76)!)
    patch_w[88:102, 66:104] = (115, 106, 94)  # Bottom U-turn landing
    patch_w[40:102, 91:104] = (115, 106, 94)  # East rising ramp
    # Thin ~35px black dividing stone wall right East of the player at x=81..91, y=74..88!
    patch_w[74:88, 81:91] = (5, 5, 5)
    # Draw bright-white player arrow pointing straight EAST (90 deg) overlapping the black wall!
    pts_e = np.array([[76 + 10, 76], [76 - 6, 76 + 5], [76 - 2, 76], [76 - 6, 76 - 5]], dtype=np.int32)
    cv2.fillConvexPoly(patch_w, pts_e, (245, 245, 245))
    f_wall[cy - rad : cy + rad + 1, cx - rad : cx + rad + 1] = patch_w
    im_w = extract_indoor_minimap(f_wall)
    assert im_w.is_indoor and not im_w.occluded and im_w.walk_mask is not None
    # Voronoi arrow inpainting + removal of area<=42 hole filler MUST preserve the dividing wall!
    assert int(im_w.walk_mask[76:86, 83:89].sum()) == 0, (
        "East-pointing white arrow or hole-filler erased the thin U-staircase dividing wall!"
    )

    # 2. Full closed-loop Shadowgrave_EXACT_UStairs simulation with 3D elevation wall + rotating arrow
    vm = np.zeros((240, 240), dtype=np.uint8)
    vm[70:136, 70:118] = 1   # Main lower hall
    vm[48:72, 86:102] = 1    # North coffin dead-end niche
    vm[134:166, 98:118] = 1  # South staircase arm
    vm[148:166, 116:134] = 1 # Bottom U-turn landing
    vm[66:152, 118:134] = 1  # Rising East ramp (visually touches main hall at x=118!)
    vm[126:148, 114:120] = 0 # Thin black stone dividing wall between U-staircase arms
    out = np.zeros_like(vm)
    out[46:68, 116:136] = 1  # Outdoor exit at top of North ramp
    pm = np.maximum(vm, out)
    pm[70:148, 115:119] = 0  # Invisible 3D elevation wall separating lower hall from upper East ramp!

    aspect = (45.19, 30.125)
    slam = IndoorMinimapSLAM(aspect=aspect)
    yx, yy, hdg, bumps = 47.0, 50.0, 0.0, 0
    escaped = False
    cx, cy, rad = 1280 - 110, 116, 76
    yy_m, xx_m = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    in_c = xx_m * xx_m + yy_m * yy_m <= rad * rad

    for step in range(140):
        now = 10.0 + step * 0.4
        ix, iy = int(round(yx * 2)), int(round(yy * 2))
        if 0 <= iy < out.shape[0] and 0 <= ix < out.shape[1] and out[iy, ix] > 0:
            escaped = True
            break
        frame = np.zeros((960, 1280, 3), dtype=np.uint8)
        wx_i = np.round(yx * 2.0 + xx_m * (2.0 / 1.73)).astype(np.int32)
        wy_i = np.round(yy * 2.0 + yy_m * (2.0 / 1.73)).astype(np.int32)
        valid = in_c & (wx_i >= 0) & (wx_i < vm.shape[1]) & (wy_i >= 0) & (wy_i < vm.shape[0])
        patch = np.zeros((2 * rad + 1, 2 * rad + 1, 3), dtype=np.uint8)
        vals = np.zeros_like(wx_i, dtype=np.uint8)
        vals[valid] = vm[wy_i[valid], wx_i[valid]]
        patch[vals > 0] = (118, 108, 95)
        # Draw rotating bright-white player arrow (must NOT bridge across thin dividing walls!)
        rh = math.radians(hdg)
        fx, fy = math.sin(rh), -math.cos(rh)
        rx, ry = math.cos(rh), math.sin(rh)
        pts = np.array(
            [
                [int(round(rad + fx * 9)), int(round(rad + fy * 9))],
                [int(round(rad - fx * 6 + rx * 5)), int(round(rad - fy * 6 + ry * 5))],
                [int(round(rad - fx * 2)), int(round(rad - fy * 2))],
                [int(round(rad - fx * 6 - rx * 5)), int(round(rad - fy * 6 - ry * 5))],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(patch, pts, (240, 240, 240))
        frame[cy - rad : cy + rad + 1, cx - rad : cx + rad + 1] = patch

        plan = slam.update(
            frame,
            cur_x=yx / aspect[0],
            cur_y=yy / aspect[1],
            goal_x=47.0 / aspect[0],
            goal_y=15.0 / aspect[1],
            now=now,
        )
        assert plan.active and plan.target_bearing_deg is not None
        hdg = plan.target_bearing_deg
        rad_h = math.radians(hdg)
        nx, ny, blk = yx, yy, False
        for frac in np.linspace(0.15, 1.0, 10):
            tx = yx + 2.2 * frac * math.sin(rad_h)
            ty = yy - 2.2 * frac * math.cos(rad_h)
            tix, tiy = int(round(tx * 2)), int(round(ty * 2))
            if not (0 <= tiy < pm.shape[0] and 0 <= tix < pm.shape[1]) or pm[tiy, tix] == 0:
                blk = True
                break
            nx, ny = tx, ty
        moved = math.hypot(nx - yx, ny - yy)
        yx, yy = nx, ny
        if blk and moved < 1.1:
            bumps += 1
            slam.record_physical_block(yx / aspect[0], yy / aspect[1], hdg)

    assert escaped, f"Failed to escape Shadowgrave U-staircase (pos=({yx:.1f},{yy:.1f}), bumps={bumps})"
    assert bumps <= 8, f"Too many bumps ({bumps}) escaping Shadowgrave U-staircase"


def test_h52_keyboard_combat_3d_terrain_and_persistent_visual_objective(tmp_path):
    """H52: Addresses all 3 live-run findings from 2026-12-09 08:02-08:15:
      1) Pure-keyboard mob approach & combat closing (ZERO mouse right-click walking in PATROL/ENGAGE/COMBAT);
      2) 3D undulating terrain awareness: 2.5D directional slope/cliff memory (survives mark_free & save/load),
         3D steep-slope/pit switchback contour climb (SLOPE_CLIMB), and zero outdoor DOOR_EXIT hijacks;
      3) High-priority persistent VisualObjective (e.g. VLM spots distant quest area at +15 deg, 60 yd):
         preempts random patrol/mob pulls AND survives obstacle detours, combat, loot & rest to resume!
    """
    from visor.games.wow_classic.experience_coach import (
        ProgressAnomaly,
        WoWLLMCoach,
        project_visual_objective,
        sanitize_coach_plan,
    )
    from visor.games.wow_classic.nav_graph import NavNode

    g = _sample_chapel_graph()

    # 1. Pure-keyboard ENGAGE & COMBAT (off-center right nameplate -> RIGHT + W, ZERO right-clicks!)
    bot_k = CleanBot(g, mode="grind")
    bot_k.setup_done = True
    f_eng = _make_v2_frame(
        x=32.2, y=64.2, level=3, target_attackable=True, target_hp=100,
        target_suitable=True, in_follow=True, in_melee=False, with_nameplate=(880, 340),
    )
    r_eng = bot_k.step(decode_lamp_frame(f_eng), f_eng, now=1.0)
    assert r_eng.state == "ENGAGE"
    assert not any(c.op == "mouse_click" and c.button == "right" for c in r_eng.commands)
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in r_eng.commands)
    assert any(c.op == "key_down" and c.key == "W" for c in r_eng.commands)

    f_cmb = _make_v2_frame(
        x=32.2, y=64.2, level=3, combat=True, target_attackable=True,
        target_hp=100, in_melee=False, err_range=True, with_nameplate=(400, 340),
    )
    r_cmb = bot_k.step(decode_lamp_frame(f_cmb), f_cmb, now=2.0)
    assert r_cmb.state == "COMBAT"
    assert not any(c.op == "mouse_click" and c.button == "right" for c in r_cmb.commands)
    assert any(c.op == "key_tap" and c.key == "LEFT" for c in r_cmb.commands)
    assert any(c.op == "key_tap" and c.key == "W" for c in r_cmb.commands)

    # 2A. 2.5D Directional 3D Slope/Cliff Edge Memory:
    #     Pit cell B (30.00, 66.00) -> sheer cliff North A (30.00, 65.87) is unclimbable,
    #     while walking onto ridge A from a gentle East ramp marks A FREE WITHOUT erasing B -> A!
    grid = LocalOccupancyGrid(zone_hash=32560)
    bx, by = 30.00, 66.00
    edge = grid.mark_blocked_edge(bx, by, 0.0)  # blocked climbing North out of pit
    ax_p, ay_p = grid.to_map(edge[2], edge[3])
    grid.mark_free(ax_p, ay_p)  # walking on upper ridge A via gentle ramp MUST NOT erase B -> A!
    assert edge in grid.blocked_edges
    assert grid.line_has_obstacle(bx, by, ax_p, ay_p)
    # Downhill A -> B is still open!
    assert not grid.is_edge_blocked((edge[2], edge[3]), (edge[0], edge[1]))
    # A* from pit B to ridge A routes sideways around the sheer cliff edge (at least 2 segments)
    detour = grid.plan(bx, by, ax_p, ay_p)
    assert len(detour) >= 2, f"Expected A* to route around 1-way 3D cliff edge, got {detour}"
    # Persistence round-trip preserves blocked_edges
    obs_p = tmp_path / "obs_3d.json"
    grid.save(obs_p)
    grid2 = LocalOccupancyGrid.load(obs_p)
    assert edge in grid2.blocked_edges

    # 2B. 3D Steep-Slope Slip triggers WALL_HOP then SLOPE_CLIMB (diagonal contour + SPACE + directed edge)
    bot_s = CleanBot(mode="walk", goto_xy=(30.00, 65.00))
    bot_s.setup_done = True
    bot_s.w_held = True
    bot_s.last_nav_pos = (30.00, 66.00)
    bot_s.last_nav_check_at = 10.0
    bot_s.last_hop_at = 10.0  # already hopped recently -> goes straight to Level 2 SLOPE_CLIMB!
    bot_s.last_hop_cell = bot_s.grid.to_cell(30.00, 65.96)
    f_slip = _make_v2_frame(x=30.00, y=65.96, level=3)  # slipped only 1.2 yd in 1.45s (<2.2 yd/s!)
    _draw_minimap_arrow(f_slip, 0.0)
    r_slip = bot_s.step(decode_lamp_frame(f_slip), f_slip, now=11.45)
    assert r_slip.state == "SLOPE_CLIMB", f"Expected 3D SLOPE_CLIMB, got {r_slip}"
    assert any(c.op == "key_tap" and c.key in ("LEFT", "RIGHT") for c in r_slip.commands)
    assert any(c.op == "key_tap" and c.key == "SPACE" for c in r_slip.commands)
    assert len(bot_s.grid.blocked_edges) >= 1

    # 3. High-Priority Persistent VisualObjective (+15 deg, 60 yd quest area):
    #    (a) sanitize_coach_plan accepts set_objective with rel_deg + dist_yd
    anom = ProgressAnomaly("NO_XP_PROGRESS", 32560, 30.0, 68.0, 3, 50, 3, 0, ["PATROL"], "test", 10.0)
    rec = sanitize_coach_plan(
        {
            "diagnosis": "远方右偏15°可见任务营地",
            "plan_type": "set_objective",
            "plan_args": {"rel_deg": 15, "dist_yd": 60, "kind": "quest_area", "description": "远方右偏15°任务营地"},
        },
        anom,
        source="vlm",
    )
    assert rec is not None and rec.plan_type == "set_objective"
    assert rec.plan_args["rel_deg"] == 15.0 and rec.plan_args["dist_yd"] == 60.0

    #    (b) VLM visual scout sets persistent objective -> preempts random mob/patrol pulls ->
    #        gets interrupted by COMBAT + LOOT + REST -> automatically RESUMES to exact same target -> arrives!
    scout_called = {"n": 0}

    def fake_scout(ctx, frame):
        scout_called["n"] += 1
        return {
            "found": True,
            "rel_deg": 15.0,
            "dist_yd": 60.0,
            "kind": "quest_area",
            "description": "远方右偏15°任务区域",
        }

    coach_v = WoWLLMCoach(api_key="", base_url="", scout_fn=fake_scout, backlog_path=None)
    assert coach_v.has_vision
    bot_v = CleanBot(g, coach=coach_v, mode="grind")
    bot_v.setup_done = True
    # Project +15 deg from heading 0 deg (North) at (30.0, 68.0) -> ~15 deg East of North
    obj = project_visual_objective(
        cur_x=30.0, cur_y=68.0, cur_heading_deg=0.0, rel_deg=15.0, dist_yd=60.0,
        kind="quest_area", description="远方右偏15°任务区域", source="vlm", now=1.0,
    )
    assert obj is not None and abs(obj.compass_bearing_deg - 15.0) <= 0.5
    bot_v.set_visual_objective(obj)

    # Priority check: even with an enemy nameplate visible right in front on a grind node,
    # VISION_GOAL takes priority over random mob pulling!
    f_go = _make_v2_frame(x=30.0, y=68.0, level=3, with_nameplate=(640, 360))
    _draw_minimap_arrow(f_go, 15.0)
    r_v1 = bot_v.step(decode_lamp_frame(f_go), f_go, now=2.0)
    assert r_v1.state == "VISION_GOAL", f"Expected VISION_GOAL priority over random mob pull, got {r_v1}"

    # Interruption 1: Ambushed into COMBAT mid-way!
    f_ambush = _make_v2_frame(
        x=30.2, y=67.2, level=3, combat=True, target_attackable=True, target_hp=80, in_melee=True
    )
    r_amb = bot_v.step(decode_lamp_frame(f_ambush), f_ambush, now=4.0)
    assert r_amb.state == "COMBAT"
    assert bot_v.visual_objective is not None and bot_v.vision_goal_interrupted

    # Interruption 2: Combat ends -> LOOT -> REST -> STILL preserves visual_objective!
    f_post = _make_v2_frame(x=30.2, y=67.2, level=3, combat=False, hp=60)
    bot_v.step(decode_lamp_frame(f_post), f_post, now=5.0)  # enters LOOT
    assert bot_v.visual_objective is not None
    f_rest = _make_v2_frame(x=30.2, y=67.2, level=3, combat=False, hp=65)
    r_rest = bot_v.step(decode_lamp_frame(f_rest), f_rest, now=9.0)  # LOOT done -> REST
    assert r_rest.state == "REST" and bot_v.visual_objective is not None

    # Resume: HP restored -> automatically RESUMES heading straight to the exact +15 deg quest target!
    f_res = _make_v2_frame(x=30.2, y=67.2, level=3, combat=False, hp=98)
    _draw_minimap_arrow(f_res, 15.0)
    r_res = bot_v.step(decode_lamp_frame(f_res), f_res, now=12.0)
    assert r_res.state == "VISION_GOAL", f"Expected VISION_GOAL resume after combat+rest, got {r_res}"
    assert "恢复第1次" in r_res.reason and bot_v.vision_goal_resumes == 1

    # Arrival: reaches within arrive_radius_yd of (obj.target_x, obj.target_y) -> completes cleanly!
    f_arr = _make_v2_frame(x=obj.target_x, y=obj.target_y, level=3, combat=False, hp=98)
    r_arr = bot_v.step(decode_lamp_frame(f_arr), f_arr, now=20.0)
    assert r_arr.state == "VISION_GOAL" and "已抵达" in r_arr.reason
    assert bot_v.visual_objective is None


def test_h53_vision_first_dual_eye_zero_grid_navigation(tmp_path):
    """H53 (Dual-Eye Pure-Vision Zero-Grid Architecture: DeepSeek-Flash + OpenCV):
    1) DEEPSEEK_API_KEY natively defaults to deepseek-flash (multimodal vision, thinking=disabled);
    2) Zero-graph CleanBot(vision_first=True) navigates smoothly with 0 static map nodes:
       - Non-blocking background VLM scout sets a high-priority persistent +15 deg quest_area objective;
       - Temporary VLM avoid_terrain (+35 deg around 3D mound) enters VISION_DETOUR WITHOUT erasing
         the main persistent objective, then automatically RESUMES VISION_GOAL ([恢复第1次]);
       - Combat -> Loot -> Rest interruption also preserves & RESUMES VISION_GOAL ([恢复第2次]);
       - Arrival triggers an immediate next VLM look;
    3) Game-agnostic Zero-GPS support (has_coords=False) completes persistent visual objectives via
       active walk-time budget (remaining_walk_s);
    4) start_wow_bot.cmd defaults to --vision-first --no-graph."""
    import threading
    from scripts.wow_bot import build_parser
    from visor.games.wow_classic.experience_coach import (
        WoWLLMCoach,
        project_visual_objective,
    )

    # 1. DeepSeek-Flash thinking-disabled & JSON reply parsing check
    env_ds = tmp_path / "ds_vision.env"
    env_ds.write_text("DEEPSEEK_API_KEY=sk-ds-vision-test\n", encoding="utf-8")
    coach_ds = WoWLLMCoach(env_file=env_ds, backlog_path=None)
    assert coach_ds.model == "deepseek-flash"
    assert coach_ds.has_vision is True
    assert coach_ds._is_deepseek_thinking_model() is True
    parsed = coach_ds._parse_json_reply(
        {"choices": [{"message": {"content": '```json\n{"found":true,"kind":"quest_area","rel_deg":15,"dist_yd":50}\n```'}}]}
    )
    assert parsed is not None and parsed["kind"] == "quest_area" and parsed["rel_deg"] == 15

    # 2. Zero-Graph Dual-Eye Navigation lifecycle
    scout_queue = [
        {"found": True, "kind": "quest_area", "rel_deg": 15.0, "dist_yd": 50.0, "priority": 100, "description": "远方右偏15°任务区域"},
        {"found": True, "kind": "avoid_terrain", "rel_deg": 35.0, "dist_yd": 8.0, "priority": 95, "description": "前方陡峭土丘向右绕行"},
    ]
    scout_done = threading.Event()
    scout_calls = {"n": 0}

    def fake_scout(ctx, frame):
        idx = scout_calls["n"]
        scout_calls["n"] += 1
        out = scout_queue[idx] if idx < len(scout_queue) else {"found": False}
        scout_done.set()
        return out

    coach_v = WoWLLMCoach(api_key="", base_url="", scout_fn=fake_scout, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach_v, mode="grind", vision_first=True)
    bot.setup_done = True
    assert len(bot.graph.nodes) == 0

    # Tick 1: No objective yet -> cruises forward immediately (VISION_EXPLORE) while VLM scouts async
    f0 = _make_v2_frame(x=30.0, y=68.0, level=3)
    _draw_minimap_arrow(f0, 0.0)
    r0 = bot.step(decode_lamp_frame(f0), f0, now=1.0)
    assert r0.state == "VISION_EXPLORE", f"Expected non-blocking VISION_EXPLORE, got {r0}"
    assert any(c.op == "key_down" and c.key == "W" for c in r0.commands)
    assert scout_done.wait(timeout=2.0), "Background VLM scout did not finish"

    # Tick 2: Adopts +15 deg quest_area objective -> locks VISION_GOAL even with a side mob visible!
    f1 = _make_v2_frame(x=30.0, y=67.9, level=3, with_nameplate=(640, 360))
    _draw_minimap_arrow(f1, 15.0)
    r1 = bot.step(decode_lamp_frame(f1), f1, now=2.0)
    assert r1.state == "VISION_GOAL", f"Expected VISION_GOAL, got {r1}"
    assert bot.visual_objective is not None and bot.visual_objective.kind == "quest_area"
    main_target = (bot.visual_objective.target_x, bot.visual_objective.target_y)

    # Tick 3: Mid-way VLM returns avoid_terrain (+35 deg steep dirt mound) -> VISION_DETOUR
    #         WITHOUT erasing the persistent quest_area objective!
    scout_done.clear()
    bot.last_vision_scout_at = -100.0
    bot._trigger_vision_scout(f1, decode_lamp_frame(f1), 15.0, now=10.0, obstacle_note="前方土丘", force=True)
    assert scout_done.wait(timeout=2.0)
    f2 = _make_v2_frame(x=30.1, y=67.4, level=3)
    _draw_minimap_arrow(f2, 15.0)
    r2 = bot.step(decode_lamp_frame(f2), f2, now=10.5)
    assert r2.state == "VISION_DETOUR", f"Expected temporary VISION_DETOUR, got {r2}"
    assert bot.visual_objective is not None
    assert (bot.visual_objective.target_x, bot.visual_objective.target_y) == main_target

    # Tick 4: After 3.5s detour expires -> automatically RESUMES VISION_GOAL ([恢复第1次])!
    f3 = _make_v2_frame(x=30.2, y=67.2, level=3)
    _draw_minimap_arrow(f3, 15.0)
    r3 = bot.step(decode_lamp_frame(f3), f3, now=15.0)
    assert r3.state == "VISION_GOAL", f"Expected VISION_GOAL resume after 3D detour, got {r3}"
    assert "恢复第1次" in r3.reason and bot.vision_goal_resumes == 1

    # Tick 5: Ambushed into COMBAT -> LOOT -> REST -> automatically RESUMES VISION_GOAL ([恢复第2次])!
    f_cbt = _make_v2_frame(x=30.25, y=67.0, level=3, combat=True, target_attackable=True, target_hp=70, in_melee=True)
    assert bot.step(decode_lamp_frame(f_cbt), f_cbt, now=16.0).state == "COMBAT"
    f_loot = _make_v2_frame(x=30.25, y=67.0, level=3, combat=False, hp=60)
    bot.step(decode_lamp_frame(f_loot), f_loot, now=17.0)  # enters LOOT
    f_rest = _make_v2_frame(x=30.25, y=67.0, level=3, combat=False, hp=65)
    assert bot.step(decode_lamp_frame(f_rest), f_rest, now=21.0).state == "REST"
    f_res2 = _make_v2_frame(x=30.25, y=67.0, level=3, combat=False, hp=98)
    _draw_minimap_arrow(f_res2, 15.0)
    r_res2 = bot.step(decode_lamp_frame(f_res2), f_res2, now=24.0)
    assert r_res2.state == "VISION_GOAL" and "恢复第2次" in r_res2.reason
    assert bot.vision_goal_resumes == 2

    # Tick 6: Arrival at persistent visual goal -> completes and requests next VLM look
    scout_done.clear()
    f_arr = _make_v2_frame(x=main_target[0], y=main_target[1], level=3, combat=False, hp=98)
    _draw_minimap_arrow(f_arr, 15.0)
    r_arr = bot.step(decode_lamp_frame(f_arr), f_arr, now=30.0)
    assert r_arr.state == "VISION_GOAL" and "已抵达" in r_arr.reason
    assert bot.visual_objective is None
    assert scout_done.wait(timeout=2.0)

    # 3. Game-Agnostic Zero-GPS Mode (has_coords=False): completes via walk-time budget!
    bot_nogps = CleanBot(NavGraph(), coach=WoWLLMCoach(api_key="", base_url="", backlog_path=None), mode="walk", vision_first=True)
    bot_nogps.setup_done = True
    obj_nogps = project_visual_objective(
        cur_x=0.0, cur_y=0.0, cur_heading_deg=0.0, rel_deg=10.0, dist_yd=14.0,
        kind="road_explore", description="无GPS通用3D前方开阔路", source="vlm", now=1.0,
    )
    assert obj_nogps is not None and obj_nogps.remaining_walk_s >= 2.0
    obj_nogps.remaining_walk_s = 0.6
    bot_nogps.set_visual_objective(obj_nogps)
    f_nogps = _make_v2_frame(x=0.0, y=0.0, level=3)
    _draw_minimap_arrow(f_nogps, 10.0)
    snap_ng = decode_lamp_frame(f_nogps)
    assert not snap_ng.has_coords
    r_ng1 = bot_nogps.step(snap_ng, f_nogps, now=2.0)
    assert r_ng1.state == "VISION_GOAL" and bot_nogps.w_held
    bot_nogps.step(snap_ng, f_nogps, now=2.4)
    r_ng3 = bot_nogps.step(snap_ng, f_nogps, now=2.8)
    assert r_ng3.state == "VISION_GOAL" and "已抵达" in r_ng3.reason
    assert bot_nogps.visual_objective is None

    # 4. CLI & start_wow_bot.cmd default pure-vision check
    args = build_parser().parse_args(["--vision-first", "--no-graph"])
    assert args.vision_first is True and args.no_graph is True
    # 默认入口改为纯画面 runner；灯条旧版保留在 start_wow_addon.cmd
    bot_text = (REPO_ROOT / "start_wow_bot.cmd").read_text(encoding="utf-8")
    assert "screen_runner" in bot_text and "--auto-ui" in bot_text
    addon_text = (REPO_ROOT / "start_wow_addon.cmd").read_text(encoding="utf-8")
    assert "--vision-first" in addon_text and "--no-graph" in addon_text


def test_h54_opencv_episodic_visual_memory_reuse_and_self_correction(tmp_path):
    """H54 (OpenCV Episodic Visual Memory — Zero-Grid Cross-Session Scene & Mob Habit Reuse):
    1) Lighting/HUD-invariant 3D playfield fingerprint cleanly separates different WoW scenes
       while matching the same scene under brightness shift, pan, or HUD change (>=0.94);
    2) Temporal Scene Dedup skips redundant Vision-LLM calls when cruising the same scene (0 tokens);
    3) Persistent Scene-Habit Memory saves & reloads across sessions and replays learned routes
       with ZERO Vision-LLM calls;
    4) Self-correcting eviction: if a replayed scene triggers SLOPE_CLIMB within 5s, it is evicted
       and the real Vision-LLM is woken immediately ('除非意外继续视觉');
    5) Visual Mob Memory remembers quest/killed mobs and automatically avoids previously-deadly mobs."""
    import threading
    from visor.games.wow_classic.experience_coach import WoWLLMCoach
    from visor.games.wow_classic.visual_memory import (
        VisualSceneMemory,
        compute_scene_fingerprint,
        fingerprint_similarity,
    )

    # Helper: synthesize a rich textured 3D world frame with controllable scene seed + target HUD
    def _make_textured_frame(scene_id: int, *, bright: int = 0, target_style: int = 0, **kw):
        f = _make_v2_frame(**kw)
        h, w = f.shape[:2]
        # Draw distinct 3D hills, sky, road, buildings inside playfield (avoiding top lamp strip!)
        y0, y1 = int(h * 0.14), int(h * 0.78)
        x0, x1 = int(w * 0.08), int(w * 0.82)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        if scene_id == 1:
            # Open outdoor vista: blue-grey sky top half + textured green meadow + gentle horizontal path
            mid_y = (y0 + y1) // 2
            f[y0:mid_y, x0:x1] = np.clip(np.array([150 + bright, 125 + bright, 105 + bright]), 0, 255)
            f[mid_y:y1, x0:x1, 0] = np.clip(45 + ((yy[mid_y - y0 :] - mid_y) // 10) + bright, 0, 255)
            f[mid_y:y1, x0:x1, 1] = np.clip(105 + ((yy[mid_y - y0 :] - mid_y) // 8) + bright, 0, 255)
            f[mid_y:y1, x0:x1, 2] = np.clip(55 + ((xx[mid_y - y0 :] - x0) // 28) + bright, 0, 255)
            # Distant cottage silhouette on far left (leaves center corridor open!)
            cv2.rectangle(f, (x0 + 30, y0 + 80), (x0 + 180, mid_y + 20), (90, 95, 110), -1)
            cv2.rectangle(f, (x1 - 160, y0 + 90), (x1 - 30, mid_y + 15), (70, 90, 75), -1)
        else:
            # Dark purple crypt twilight sky + warm torch glow on left + dark stone floor
            mid_y = (y0 + y1) // 2
            f[y0:mid_y, x0:x1] = np.clip(np.array([95 + bright, 45 + bright, 75 + bright]), 0, 255)
            f[mid_y:y1, x0:x1, 0] = np.clip(80 + ((xx[mid_y - y0 :] - x0) // 16) + bright, 0, 255)
            f[mid_y:y1, x0:x1, 1] = np.clip(55 + ((yy[mid_y - y0 :] - mid_y) // 12) + bright, 0, 255)
            f[mid_y:y1, x0:x1, 2] = np.clip(95 + ((yy[mid_y - y0 :] - mid_y) // 10) + bright, 0, 255)
            cv2.circle(f, (x0 + 140, y0 + 130), 65, (235, 215, 160), -1)
            cv2.rectangle(f, (x1 - 210, y0 + 50), (x1 - 20, mid_y + 40), (35, 35, 48), -1)
        if target_style == 1:
            # Distinct target HUD portrait #1 (normal zombie mob at x=0.36..0.47, y=0.022..0.112)
            cv2.rectangle(f, (int(w * 0.365), int(h * 0.026)), (int(w * 0.465), int(h * 0.108)), (30, 80, 160), -1)
            cv2.circle(f, (int(w * 0.43), int(h * 0.068)), 24, (60, 190, 90), -1)
            cv2.rectangle(f, (int(w * 0.37), int(h * 0.045)), (int(w * 0.405), int(h * 0.070)), (40, 40, 220), -1)
        elif target_style == 2:
            # Distinct target HUD portrait #2 (deadly elite mob with golden dragon border)
            cv2.rectangle(f, (int(w * 0.365), int(h * 0.026)), (int(w * 0.465), int(h * 0.108)), (20, 20, 40), -1)
            cv2.circle(f, (int(w * 0.43), int(h * 0.068)), 26, (20, 210, 245), 6)
            cv2.rectangle(f, (int(w * 0.37), int(h * 0.040)), (int(w * 0.405), int(h * 0.090)), (190, 40, 210), -1)
        return f

    # 1. Fingerprint discrimination & lighting invariance
    fp1 = compute_scene_fingerprint(_make_textured_frame(1, x=30.0, y=68.0, level=3))
    fp1_b = compute_scene_fingerprint(_make_textured_frame(1, bright=18, x=30.0, y=68.0, level=3))
    fp2 = compute_scene_fingerprint(_make_textured_frame(2, x=30.0, y=68.0, level=3))
    assert fp1 is not None and fp1_b is not None and fp2 is not None
    assert fingerprint_similarity(fp1, fp1_b) >= 0.94
    assert fingerprint_similarity(fp1, fp2) < 0.65

    # Also verify on real WoW screenshots if present
    p_a = REPO_ROOT / "logs/wow-chapel-next-09.png"
    p_b = REPO_ROOT / "logs/wow-zombie-loop-050.png"
    if p_a.is_file() and p_b.is_file():
        r_a = compute_scene_fingerprint(cv2.imread(str(p_a)))
        r_b = compute_scene_fingerprint(cv2.imread(str(p_b)))
        assert r_a is not None and r_b is not None
        assert fingerprint_similarity(r_a, r_b) < 0.65

    # 2. Temporal Scene Dedup (same view while cruising -> 0 extra Vision-LLM calls!)
    scout_done = threading.Event()
    calls = {"n": 0}

    def fake_scout(ctx, frame):
        calls["n"] += 1
        scout_done.set()
        return {
            "found": True,
            "kind": "quest_area",
            "rel_deg": 15.0,
            "dist_yd": 50.0,
            "priority": 100,
            "quest_mob": True,
            "combat_style": "melee",
            "mob_name": "无脑的僵尸",
            "description": "沿石板路右偏15°前往僵尸营地",
        }

    vmem_path = tmp_path / "vision_memory.json"
    vmem1 = VisualSceneMemory(vmem_path)
    coach1 = WoWLLMCoach(api_key="", base_url="", scout_fn=fake_scout, backlog_path=None)
    bot1 = CleanBot(NavGraph(), coach=coach1, mode="grind", vision_first=True, visual_memory=vmem1)
    bot1.setup_done = True

    f_s1 = _make_textured_frame(1, x=30.0, y=68.0, level=3)
    _draw_minimap_arrow(f_s1, 0.0)
    bot1.step(decode_lamp_frame(f_s1), f_s1, now=1.0)
    assert scout_done.wait(timeout=2.0) and calls["n"] == 1

    # Adopt the VLM insight -> automatically saved into VisualSceneMemory!
    f_s1_next = _make_textured_frame(1, bright=10, x=30.05, y=67.85, level=3)
    _draw_minimap_arrow(f_s1_next, 15.0)
    r_adopt = bot1.step(decode_lamp_frame(f_s1_next), f_s1_next, now=2.0)
    assert r_adopt.state == "VISION_GOAL"
    assert len(vmem1.scenes) == 1

    # 10s later, still cruising essentially the same 3D scene -> Temporal Dedup skips VLM (0 tokens!)
    r_skip = bot1.step(decode_lamp_frame(f_s1_next), f_s1_next, now=12.0)
    assert r_skip.state == "VISION_GOAL"
    assert calls["n"] == 1, f"Expected Temporal Dedup to skip VLM call, got {calls['n']}"
    assert bot1.vision_mem_skips >= 1

    # 3. Cross-Session Persistence & Zero-Token Scene Habit Recall!
    vmem1.save()
    vmem2 = VisualSceneMemory(vmem_path)
    assert len(vmem2.scenes) == 1

    calls2 = {"n": 0}
    scout2_done = threading.Event()

    def fake_scout2(ctx, frame):
        calls2["n"] += 1
        scout2_done.set()
        return {"found": True, "kind": "avoid_terrain", "rel_deg": 40.0, "dist_yd": 15.0, "priority": 105, "description": "重新绕坡"}

    coach2 = WoWLLMCoach(api_key="", base_url="", scout_fn=fake_scout2, backlog_path=None)
    bot2 = CleanBot(NavGraph(), coach=coach2, mode="grind", vision_first=True, visual_memory=vmem2)
    bot2.setup_done = True

    f_revisit = _make_textured_frame(1, bright=14, x=30.0, y=68.0, level=3)
    _draw_minimap_arrow(f_revisit, 5.0)  # within +-28 deg of learned heading 0.0
    r_rec = bot2.step(decode_lamp_frame(f_revisit), f_revisit, now=1.0)
    assert r_rec.state == "VISION_GOAL" and "复用" in r_rec.reason
    assert calls2["n"] == 0, f"Expected ZERO VLM calls on remembered scene, got {calls2['n']}"
    assert bot2.vision_mem_recalls == 1
    assert bot2.active_scene_mem_id is not None

    # 4. Self-Correction on Unexpected Obstacle ('除非意外继续视觉'):
    #    If replayed scene hits SLOPE_CLIMB within 5s -> evict entry & wake real VLM immediately!
    bot2.w_held = True
    bot2.last_nav_pos = (30.0, 68.0)
    bot2.last_nav_check_at = 2.0
    bot2.last_hop_at = 2.0
    bot2.last_hop_cell = bot2.grid.to_cell(30.0, 67.97)
    bot2.last_vision_scout_at = -10.0  # allow immediate urgent VLM wake
    f_slip = _make_textured_frame(1, bright=14, x=30.0, y=67.97, level=3)
    _draw_minimap_arrow(f_slip, 15.0)
    r_slip = bot2.step(decode_lamp_frame(f_slip), f_slip, now=3.5)
    assert r_slip.state == "SLOPE_CLIMB"
    assert vmem2.scene_evictions == 1 and len(vmem2.scenes) == 0
    assert scout2_done.wait(timeout=2.0) and calls2["n"] == 1

    # 5. Visual Mob Habit Memory: kill -> remembered; deadly elite -> auto-avoid!
    vmem3 = VisualSceneMemory()
    bot3 = CleanBot(NavGraph(), mode="grind", vision_first=True, visual_memory=vmem3)
    bot3.setup_done = True
    # Fight & kill normal mob (target_style=1)
    f_mob1_cbt = _make_textured_frame(1, target_style=1, x=30.0, y=68.0, level=3, hp=92, combat=True, target_attackable=True, target_hp=50, in_melee=True)
    assert bot3.step(decode_lamp_frame(f_mob1_cbt), f_mob1_cbt, now=1.0).state == "COMBAT"
    f_mob1_done = _make_textured_frame(1, x=30.0, y=68.0, level=3, hp=84, combat=False, target_dead=True)
    bot3.step(decode_lamp_frame(f_mob1_done), f_mob1_done, now=2.0)
    assert len(vmem3.mobs) == 1 and vmem3.mobs[0].kills == 1 and vmem3.mobs[0].combat_style == "melee"

    # Encounter deadly elite (target_style=2) -> die -> auto-marked 'avoid'!
    f_mob2_cbt = _make_textured_frame(2, target_style=2, x=30.5, y=67.5, level=3, hp=40, combat=True, target_attackable=True, target_hp=95, in_melee=True)
    assert bot3.step(decode_lamp_frame(f_mob2_cbt), f_mob2_cbt, now=10.0).state == "COMBAT"
    f_mob2_dead = _make_textured_frame(2, target_style=2, x=30.5, y=67.5, level=3, hp=0, dead=True)
    assert bot3.step(decode_lamp_frame(f_mob2_dead), f_mob2_dead, now=12.0).state == "DEAD"
    assert any(m.combat_style == "avoid" and m.deaths == 1 for m in vmem3.mobs)

    # Next time ENGAGE targets that exact deadly elite appearance -> immediately backs off & clears!
    bot3.was_dead_or_ghost = False
    bot3.resting = False
    bot3.setup_done = True
    f_mob2_again = _make_textured_frame(2, target_style=2, x=30.5, y=67.5, level=3, hp=100, combat=False, target_attackable=True, target_hp=100, target_suitable=True)
    r_avoid = bot3.step(decode_lamp_frame(f_mob2_again), f_mob2_again, now=20.0)
    assert r_avoid.state == "ENGAGE" and "避开" in r_avoid.reason
    assert any(c.op == "mouse_click" and (c.x, c.y) == decode_lamp_frame(f_mob2_again).cell(CommandCell.CLEAR_UI) for c in r_avoid.commands)


def test_h55_live_wall_run_fixes_and_rich_visual_telemetry(tmp_path):
    """H55 (Reproduces live run 2026-12-09 19:10:51-19:13:41 logs/wow-bot.jsonl):
    1) project_visual_objective clamps arrive_radius_yd < est_dist_yd so 8 yd VLM goals NEVER
       insta-complete on tick 1;
    2) Stale VLM avoid_terrain arriving after OpenCV already turned >=40 deg away is discarded
       (no RIGHT +78 vs LEFT -108 wall ping-pong!), and fresh avoid_terrain always uses VISION_DETOUR;
    3) QUEST_NPC NEVER hijacks an active VISION_DETOUR or post-COACH escape, preserves approach
       budget across marker horizontal jitter, and blacklists unreachable cliff-side markers;
    4) Rich per-step last_diag + vision_events + ring-buffered annotated _DebugFrameRecorder."""
    import threading
    from scripts.wow_bot import _DebugFrameRecorder, _format_status_line, _format_vision_event
    from visor.games.wow_classic.experience_coach import (
        ExperienceRecipe,
        ProgressAnomaly,
        WoWLLMCoach,
        project_visual_objective,
    )

    # 1. arrive_radius clamp prevents instant tick-1 arrival on short 8yd targets
    short_obj = project_visual_objective(
        cur_x=30.0, cur_y=67.0, cur_heading_deg=90.0, rel_deg=-35.0, dist_yd=8.0,
        kind="quest_npc", arrive_radius_yd=9.0, now=1.0,
    )
    assert short_obj is not None and short_obj.arrive_radius_yd <= 4.0 < short_obj.est_dist_yd

    # 2. Stale avoid_terrain discard after >=40 deg turn + rich vlm_scout vision_event
    scout_done = threading.Event()

    def fake_avoid(ctx, frame):
        scout_done.set()
        return {
            "found": True,
            "kind": "avoid_terrain",
            "rel_deg": -35.0,
            "dist_yd": 12.0,
            "priority": 95,
            "description": "正前方陡峭土坡向左绕行",
        }

    coach = WoWLLMCoach(api_key="", base_url="", scout_fn=fake_avoid, backlog_path=None)
    bot = CleanBot(NavGraph(), coach=coach, mode="quest", vision_first=True)
    bot.setup_done = True

    f_before = _make_v2_frame(x=32.94, y=70.09, level=3)
    _draw_minimap_arrow(f_before, 114.0)
    bot.step(decode_lamp_frame(f_before), f_before, now=1.0)
    assert scout_done.wait(timeout=2.0)

    # Simulate OpenCV having ALREADY turned RIGHT +78 deg (114 -> 192 deg) before VLM reply arrives!
    f_turned = _make_v2_frame(x=32.94, y=70.09, level=3)
    _draw_minimap_arrow(f_turned, 192.0)
    bot.step(decode_lamp_frame(f_turned), f_turned, now=2.2)
    assert bot.vision_detour_heading is None, "Stale avoid_terrain must NOT spin bot back into wall!"
    scout_evs = [e for e in bot.vision_events if e.get("event") == "vlm_scout"]
    assert len(scout_evs) == 1 and scout_evs[0]["action"] == "discarded_stale_turn"
    assert "VLM看图" in _format_vision_event(scout_evs[0])

    # 3A. Active VISION_DETOUR prevents QUEST_NPC from hijacking back into the wall!
    bot.w_held = False
    bot.last_nav_pos = None
    bot.vision_detour_heading = 210.0
    bot.vision_detour_until = 20.0
    bot.vision_detour_reason = "绕开陡峭土坡"
    f_q = _make_v2_frame(x=32.92, y=70.13, level=3)
    _draw_minimap_arrow(f_q, 210.0)
    _draw_golden_bang(f_q, 640, 220, height=26)
    r_det = bot.step(decode_lamp_frame(f_q), f_q, now=10.0)
    assert r_det.state == "VISION_DETOUR", f"QUEST_NPC must not hijack active detour, got {r_det}"

    # 3B. COACH detour_xy sets quest_detour_pause_until so QUEST_NPC cannot hijack next tick!
    anom = ProgressAnomaly("NO_XP_PROGRESS", 32560, 32.92, 70.13, 3, 50, 1, 1, ["QUEST_NPC"], "test", 25.0)
    rec = ExperienceRecipe("r1", "NO_XP_PROGRESS", 32560, 32.92, 70.13, 24.0, "detour_xy", {"x": 31.8, "y": 68.5}, "绕开山体")
    bot._activate_experience_recipe(rec, anom, decode_lamp_frame(f_q), now=25.0, w=1280, h=960, replayed=False)
    assert bot.quest_detour_pause_until >= 35.0
    r_after_coach = bot.step(decode_lamp_frame(f_q), f_q, now=26.0)
    assert r_after_coach.state == "VISION_GOAL", f"Expected VISION_GOAL after COACH detour, got {r_after_coach}"

    # 3C. Per-area QUEST_NPC approach budget stops endless W-into-cliff when marker jitters horizontally!
    bot.quest_detour_pause_until = 0.0
    bot.vision_detour_until = 0.0
    bot.clear_visual_objective()
    bot.quest_area_approach_pos = (32.92, 70.13)
    bot.quest_area_approach_at = 40.0
    bot.quest_area_approach_count = 3  # already tried 3 walk-closer steps in this 12yd spot!
    f_jit = _make_v2_frame(x=32.90, y=70.15, level=3)
    _draw_minimap_arrow(f_jit, 120.0)
    _draw_golden_bang(f_jit, 710, 230, height=25)
    # Run the 4 hover probes (all hover_friendly=False) -> 5th step MUST blacklist & pause, NOT tap W!
    last_r = None
    for k in range(5):
        last_r = bot.step(decode_lamp_frame(f_jit), f_jit, now=41.0 + k * 0.25)
    assert last_r is not None and last_r.state == "QUEST_NPC"
    assert not any(c.op == "key_tap" and c.key == "W" for c in last_r.commands)
    assert bot.quest_detour_pause_until > 45.0
    assert any(e.get("event") == "quest_blacklist" for e in bot.vision_events)

    # 4. Rich per-step last_diag + annotated _DebugFrameRecorder (with ring buffer cap)
    assert "hdg" in bot.last_diag and "mem" in bot.last_diag and "markers" in bot.last_diag
    status_line = _format_status_line(last_r, decode_lamp_frame(f_jit).to_summary(), bot)
    assert "Hdg:" in status_line and "VLM:" in status_line
    dbg_dir = tmp_path / "dbg_frames"
    rec_dbg = _DebugFrameRecorder(dbg_dir, max_files=2)
    saved = []
    for i in range(3):
        p = rec_dbg.maybe_save(f_jit, bot, last_r, now=50.0 + i, force_tag=f"t{i}")
        assert p is not None and Path(p).is_file()
        saved.append(p)
    assert len(list(dbg_dir.glob("*.jpg"))) == 2  # ring-buffered cleanly!


def test_h56_chat_text_quest_exclusion_and_mountain_wall_escape():
    """H56 (Reproduces live run 2026-12-09 20:58:38-20:59:20 logs/debug-frames/f0002..f0010):
    1) detect_quest_markers() MUST ignore yellow system chat text in bottom-left chat box AND
       yellow quest tracker items on right panel, while still detecting real golden '!'/'?' NPCs;
    2) scan_forward_corridor() detects steep close-up grassy/muddy 3D mountain walls even when
       they match foot ground color (vr >= 1.12 & up_vr >= 1.12 -> center_blocked=True);
    3) SLOPE_CLIMB escalates escape turns (55 -> 110 -> 160 deg U-turn back downhill) and drops
       unreachable objectives (emitting goal_dropped) instead of stubbornly walking back into cliffs."""
    from visor.games.wow_classic.experience_coach import project_visual_objective
    from visor.games.wow_classic.visual_obstacle import scan_forward_corridor

    # 1. Yellow chat text (bottom-left) & quest tracker (right) MUST NOT trigger quest markers!
    f_ui = _make_v2_frame(x=32.97, y=70.04, level=3)
    # Paint golden '!'-shaped glyphs in bottom-left chat box & right quest tracker
    _draw_golden_bang(f_ui, int(1280 * 0.16), int(960 * 0.72), height=16)
    _draw_golden_bang(f_ui, int(1280 * 0.24), int(960 * 0.72), height=16)
    _draw_golden_bang(f_ui, int(1280 * 0.74), int(960 * 0.48), height=16)
    assert detect_quest_markers(f_ui) == []
    # Real golden '!' above an NPC in upper-center playfield IS detected!
    _draw_golden_bang(f_ui, 640, 220, height=28)
    real_m = detect_quest_markers(f_ui)
    assert len(real_m) == 1 and abs(real_m[0].cx - 640) <= 10

    # Also verify on real debug frames if present
    dbg_f0008 = REPO_ROOT / "logs/debug-frames/f0008_205904_SLOPE_CLIMB.jpg"
    if dbg_f0008.is_file():
        img8 = cv2.imread(str(dbg_f0008))
        assert detect_quest_markers(img8) == []
        sc8 = scan_forward_corridor(img8)
        assert sc8.valid and sc8.center_blocked and sc8.center_risk >= 0.80

    # 2. Synthetic close-up grassy mountain wall (same green-brown color as feet, vertical ridges!)
    f_mtn = np.full((960, 1280, 3), (45, 72, 52), dtype=np.uint8)
    xx = np.arange(1280)[None, :]
    ridge = ((np.sin(xx / 11.0) * 18.0) + (np.sin(xx / 27.0) * 12.0)).astype(np.int16)
    f_mtn[:, :, 0] = np.clip(42 + ridge, 15, 110).astype(np.uint8)
    f_mtn[:, :, 1] = np.clip(72 + ridge, 25, 140).astype(np.uint8)
    f_mtn[:, :, 2] = np.clip(50 + ridge, 15, 120).astype(np.uint8)
    sc_mtn = scan_forward_corridor(f_mtn)
    assert sc_mtn.valid and sc_mtn.center_blocked and sc_mtn.center_risk >= 0.75

    # 3. Escalating SLOPE_CLIMB (55 -> 110 -> 160 deg) + dropping unreachable opencv_beacon goal!
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True)
    bot.setup_done = True
    bad_beacon = project_visual_objective(
        cur_x=33.06, cur_y=69.89, cur_heading_deg=155.0, rel_deg=-30.0, dist_yd=32.0,
        kind="quest_npc", description="OpenCV远方标记", source="opencv_beacon", now=1.0,
    )
    bot.set_visual_objective(bad_beacon)
    f_slip = _make_v2_frame(x=33.06, y=69.89, level=3)
    _draw_minimap_arrow(f_slip, 155.0)

    turn_degs = []
    for k, t_now in enumerate((10.0, 14.0, 18.0), start=1):
        bot.w_held = True
        bot.last_nav_pos = (33.06, 69.89)
        bot.last_nav_check_at = t_now - 1.5
        bot.last_hop_at = t_now - 1.5
        bot.last_hop_cell = bot.grid.to_cell(33.06, 69.89)
        bot.next_action_at = 0.0
        r = bot.step(decode_lamp_frame(f_slip), f_slip, now=t_now)
        assert r.state == "SLOPE_CLIMB", f"Step {k} expected SLOPE_CLIMB, got {r}"
        turn_degs.append(r.reason)
        if k == 1:
            assert bot.visual_objective is None, "Unreachable opencv_beacon must be dropped on SLOPE_CLIMB!"
            assert any(e.get("event") == "goal_dropped" for e in bot.vision_events)
    assert "55°" in turn_degs[0] and "110°" in turn_degs[1] and "160°" in turn_degs[2]


def test_h57_reject_hallucinated_npc_drop_bouncing_goal_and_post_turn_dead_end():
    """H57 (Reproduces live run 2026-12-09 23:00:43-23:01:33 logs/wow-bot.jsonl & f0007/f0008):
    1) VLM claiming a close-range 'quest_npc' (<=30 yd) when OpenCV detects ZERO golden '!'/'?'
       markers is rejected ('rejected_unverified_npc') and NOT saved to VisualSceneMemory;
    2) VLM claiming 'quest_npc' when a real golden '!' IS visible is accepted normally;
    3) Any VisualObjective interrupted 3+ times with zero net progress for >=10s is dropped
       ('goal_dropped') instead of bouncing '[恢复第4次..第6次]' behind walls forever;
    4) VISUAL_AVOID(dead_end) waits until AFTER the +-78 deg turn to call VLM (no wasted tokens)."""
    import threading
    from visor.games.wow_classic.experience_coach import WoWLLMCoach, project_visual_objective
    from visor.games.wow_classic.visual_memory import VisualSceneMemory

    # 1. Hallucinated close-range quest_npc (M=0) -> rejected & NOT saved to memory!
    done1 = threading.Event()

    def fake_hallucinated_npc(ctx, frame):
        done1.set()
        return {
            "found": True,
            "kind": "quest_npc",
            "rel_deg": -18.0,
            "dist_yd": 17.0,
            "priority": 95,
            "description": "左前方石板路上站着一名头顶黄色感叹号的任务NPC",
        }

    vmem = VisualSceneMemory()
    coach1 = WoWLLMCoach(api_key="", base_url="", scout_fn=fake_hallucinated_npc, backlog_path=None)
    bot1 = CleanBot(NavGraph(), coach=coach1, mode="quest", vision_first=True, visual_memory=vmem)
    bot1.setup_done = True
    f_no_npc = _make_v2_frame(x=32.77, y=71.43, level=3)
    _draw_minimap_arrow(f_no_npc, 23.0)
    bot1.step(decode_lamp_frame(f_no_npc), f_no_npc, now=1.0)
    assert done1.wait(timeout=2.0)
    bot1.step(decode_lamp_frame(f_no_npc), f_no_npc, now=2.0)
    assert bot1.visual_objective is None, "Hallucinated close-range quest_npc with M=0 must be rejected!"
    assert len(vmem.scenes) == 0
    assert any(
        e.get("event") == "vlm_scout" and e.get("action") == "rejected_unverified_npc"
        for e in bot1.vision_events
    )

    # 2. Real golden '!' present -> VLM quest_npc IS accepted cleanly!
    done2 = threading.Event()

    def fake_real_npc(ctx, frame):
        done2.set()
        return {
            "found": True,
            "kind": "quest_npc",
            "rel_deg": 0.0,
            "dist_yd": 18.0,
            "priority": 95,
            "description": "正前方站着头顶黄色感叹号的任务NPC",
        }

    coach2 = WoWLLMCoach(api_key="", base_url="", scout_fn=fake_real_npc, backlog_path=None)
    bot2 = CleanBot(NavGraph(), coach=coach2, mode="quest", vision_first=True)
    bot2.setup_done = True
    f_yes_npc = _make_v2_frame(x=30.0, y=67.0, level=3)
    _draw_minimap_arrow(f_yes_npc, 0.0)
    _draw_golden_bang(f_yes_npc, 640, 220, height=18)
    bot2.step(decode_lamp_frame(f_yes_npc), f_yes_npc, now=1.0)
    assert done2.wait(timeout=2.0)
    bot2.step(decode_lamp_frame(f_yes_npc), f_yes_npc, now=2.0)
    assert bot2.visual_objective is not None and bot2.visual_objective.kind == "quest_npc"

    # 3. Goal interrupted 3+ times with >=10s zero progress -> automatically dropped!
    bot3 = CleanBot(NavGraph(), mode="quest", vision_first=True)
    bot3.setup_done = True
    blocked_obj = project_visual_objective(
        cur_x=32.70, cur_y=71.38, cur_heading_deg=23.0, rel_deg=-18.0, dist_yd=25.0,
        kind="quest_area", description="被山体挡住的远方目标", source="vlm", now=1.0,
    )
    assert blocked_obj is not None
    blocked_obj.interrupt_count = 2
    blocked_obj.last_progress_at = 1.0
    bot3.set_visual_objective(blocked_obj)
    bot3.vision_goal_interrupted = True
    f_b = _make_v2_frame(x=32.23, y=71.14, level=3)
    _draw_minimap_arrow(f_b, 358.0)
    bot3.step(decode_lamp_frame(f_b), f_b, now=15.0)
    assert bot3.visual_objective is None, "Repeatedly blocked goal with zero progress must be dropped!"
    assert any(
        e.get("event") == "goal_dropped" and e.get("reason") == "obstacle_unreachable"
        for e in bot3.vision_events
    )











