"""Tests for NavGraph, NavGraphRecorder, and CleanBot (zero-VLM graph architecture)."""

from __future__ import annotations

import subprocess

import cv2
import numpy as np

from tests.test_wow_leveler import _make_v2_frame
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.lamp_state import CommandCell, decode_lamp_frame
from visor.games.wow_classic.nav_graph import NavGraph, NavGraphRecorder


def _draw_minimap_arrow(frame: np.ndarray, heading_deg: float) -> None:
    """Paint a synthetic north-up minimap arrow pointing at heading_deg (0=N, 90=E)."""
    import math

    cx, cy = 1175, 118
    frame[cy - 24 : cy + 24, cx - 24 : cx + 24] = (40, 50, 40)
    rad = math.radians(heading_deg)
    dx, dy = math.sin(rad), -math.cos(rad)
    # Blue tail, white tip
    tx, ty = int(round(cx - dx * 6)), int(round(cy - dy * 6))
    hx, hy = int(round(cx + dx * 6)), int(round(cy + dy * 6))
    cv2.circle(frame, (tx, ty), 3, (220, 90, 40), -1)
    cv2.circle(frame, (hx, hy), 4, (240, 240, 240), -1)


def _sample_chapel_graph() -> NavGraph:
    """Chapel NPC -> doorway -> courtyard -> north zombie grind loop (L-shaped around wall)."""
    g = NavGraph(zone_hash=32560)
    n0 = g.add_node(30.8, 66.2, kind="npc", tag="npc_sarvis")
    n1 = g.add_node(31.3, 66.2, kind="road")  # doorway
    n2 = g.add_node(31.8, 66.2, kind="road")  # outside steps
    n3 = g.add_node(32.0, 65.2, kind="road")  # path north
    n4 = g.add_node(32.2, 64.2, kind="grind", min_lvl=1, max_lvl=3)
    n5 = g.add_node(33.2, 63.8, kind="grind", min_lvl=1, max_lvl=3)
    n6 = g.add_node(33.0, 64.8, kind="grind", min_lvl=1, max_lvl=3)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 4)]:
        g.add_edge(a, b)
    return g


def test_nav_graph_astar_and_recorder_stitching(tmp_path):
    rec = NavGraphRecorder(step_dist=0.40, merge_dist=0.30)
    rec.mark_npc(30.8, 66.2, zone_hash=32560, tag="npc_sarvis")
    rec.set_mode("road")
    for x, y in [(31.25, 66.2), (31.70, 66.2), (32.15, 66.2)]:
        rec.feed(x, y, 32560)
    rec.set_mode("grind", min_lvl=1, max_lvl=3)
    for x, y in [(32.20, 65.7), (32.20, 65.2), (32.70, 65.2), (32.70, 65.7), (32.25, 65.72)]:
        rec.feed(x, y, 32560)

    # Loop stitched back onto existing grind node instead of duplicating
    g = rec.graph
    save_path = tmp_path / "map.json"
    g.save(save_path)
    loaded = NavGraph.load(save_path)
    assert loaded.zone_hash == 32560
    assert len(loaded.nodes) == len(g.nodes)

    # A* from NPC (id=0) to grind loop MUST go through doorway nodes (1 -> 2 -> 3 -> 4)
    path = loaded.shortest_path(0, 5)
    assert [n.id for n in path[:4]] == [0, 1, 2, 3]


def test_clean_bot_smooth_continuous_w_and_doorway_following():
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="walk")
    bot.setup_done = True

    # Standing inside chapel (30.8, 66.2) facing North (0°), doorway is East (90°) -> sharp turn (>50°): stops W, turns RIGHT
    f0 = _make_v2_frame(x=30.8, y=66.2, level=2)
    _draw_minimap_arrow(f0, 0.0)
    r0 = bot.step(decode_lamp_frame(f0), f0, now=1.0)
    assert r0.state == "WALK"
    assert r0.commands[0].op == "key_tap" and r0.commands[0].key == "RIGHT"
    assert bot.w_held is False

    # Now facing 70° (20° off East -> gentle curve): holds W continuously + nudges RIGHT!
    f1 = _make_v2_frame(x=30.85, y=66.2, level=2)
    _draw_minimap_arrow(f1, 70.0)
    r1 = bot.step(decode_lamp_frame(f1), f1, now=2.0)
    assert r1.state == "WALK"
    assert r1.commands[0].op == "key_down" and r1.commands[0].key == "W"
    assert r1.commands[1].op == "key_tap" and r1.commands[1].key == "RIGHT"
    assert bot.w_held is True

    # Aligned at 88°: keeps W held without re-pressing every tick
    f2 = _make_v2_frame(x=31.0, y=66.2, level=2)
    _draw_minimap_arrow(f2, 88.0)
    r2 = bot.step(decode_lamp_frame(f2), f2, now=2.5)
    assert r2.state == "WALK"
    assert r2.commands == [] and bot.w_held is True

    # After >2.2s, refreshes key_down("W") for RP2040 watchdog safety
    r3 = bot.step(decode_lamp_frame(f2), f2, now=4.5)
    assert any(c.op == "key_down" and c.key == "W" for c in r3.commands)


def test_clean_bot_grind_engage_combat_loot_and_graph_corpse_run():
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="grind", target_level=10)
    bot.setup_done = True

    # On road inside chapel (far from grind nodes): does NOT scan for mobs, walks out instead
    f_road = _make_v2_frame(x=30.8, y=66.2, level=2)
    _draw_minimap_arrow(f_road, 90.0)
    r_road = bot.step(decode_lamp_frame(f_road), f_road, now=2.0)
    assert r_road.state == "PATROL"

    # At grind node (32.2, 64.2): keeps walking and scans via ACQUIRE_ENEMY
    f_grind = _make_v2_frame(x=32.2, y=64.2, level=2)
    s_grind = decode_lamp_frame(f_grind)
    r_scan = bot.step(s_grind, f_grind, now=4.0)
    assert r_scan.state == "SCAN"
    assert bot.w_held and not any(c.op == "key_up" for c in r_scan.commands)
    assert any(c.op == "mouse_click" and c.x == s_grind.cell(CommandCell.ACQUIRE_ENEMY)[0] for c in r_scan.commands)

    # Targeted suitable mob with centered red nameplate -> approaches via keyboard W + STRIKE (ZERO right-click!)
    f_eng = _make_v2_frame(
        x=32.2, y=64.2, level=2, target_attackable=True, target_hp=100,
        target_suitable=True, in_follow=True, in_melee=False, with_nameplate=(640, 400),
    )
    r_eng = bot.step(decode_lamp_frame(f_eng), f_eng, now=5.0)
    assert r_eng.state == "ENGAGE"
    assert not any(c.op == "mouse_click" and c.button == "right" for c in r_eng.commands)
    assert any(c.op == "key_down" and c.key == "W" for c in r_eng.commands)
    assert any(c.op == "mouse_click" and c.button == "left" for c in r_eng.commands)

    # Combat with facing error -> turns right + strikes
    f_cbt = _make_v2_frame(
        x=32.2, y=64.2, level=2, combat=True, target_attackable=True, target_hp=70,
        in_melee=True, err_facing=True,
    )
    r_cbt = bot.step(decode_lamp_frame(f_cbt), f_cbt, now=6.0)
    assert r_cbt.state == "COMBAT"
    assert any(c.op == "key_tap" and c.key == "RIGHT" for c in r_cbt.commands)

    # Ghost at graveyard with exact GetCorpseMapPosition() -> plans A* graph path back to corpse
    bot2 = CleanBot(g, mode="grind")
    bot2.setup_done = True
    f_ghost = _make_v2_frame(
        level=2, ready=False, ghost=True, hp=1,
        x=31.0, y=66.2, corpse_x=33.1, corpse_y=63.9,
    )
    _draw_minimap_arrow(f_ghost, 90.0)
    r_ghost = bot2.step(decode_lamp_frame(f_ghost), f_ghost, now=1.0)
    assert r_ghost.state == "CORPSE_RUN"
    assert len(bot2.corpse_path) >= 3  # follows graph nodes, not straight wall line!


def test_cmd_launchers_help_cleanly():
    r = subprocess.run(
        ["cmd", "/c", "start_wow_bot.cmd", "--help"],
        input="\n",
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=10,
    )
    assert r.returncode == 0
    # 默认入口已切到纯画面 runner（旧灯条版为 start_wow_addon.cmd）
    assert "--auto-ui" in r.stdout and "--profile" in r.stdout
    assert r.stderr.strip() == ""


def test_public_tirisfal_graph_connectivity_and_aspect_bearing():
    from scripts.build_tirisfal_graph import build_tirisfal_graph
    from visor.games.wow_classic.tirisfal_route import bearing_yards_deg

    # Tirisfal 3:2 aspect ratio: equal (+1, -1) map delta is ~56.3 deg (not 45 deg!)
    b_diag = bearing_yards_deg(30.0, 65.0, 31.0, 64.0)
    assert 55.5 <= b_diag <= 57.0

    g = build_tirisfal_graph()
    assert len(g.nodes) >= 150
    # 100% connected from npc_sarvis to Brill Lv9 grind
    sarvis = next(n for n in g.nodes.values() if n.tag == "npc_sarvis")
    door = next(n for n in g.nodes.values() if n.tag == "chapel_door")
    brill = g.nodes_by_kind("grind", level=9)[0]
    path = g.shortest_path(sarvis.id, brill.id)
    assert path and door.id in [n.id for n in path]


def _run_wall_sim(
    bot: CleanBot,
    start_xy: tuple[float, float],
    start_heading: float,
    is_solid,
    *,
    max_steps: int = 900,
) -> tuple[bool, int, int, tuple[float, float]]:
    """Closed-loop 2D yard-physics simulator driving CleanBot against solid walls."""
    import math
    from visor.games.wow_classic.tirisfal_route import TIRISFAL_YARDS_PER_UNIT

    ax, ay = TIRISFAL_YARDS_PER_UNIT
    x, y = start_xy
    heading = start_heading
    w_down = False
    now = 0.0
    dt = 0.12
    wall_bumps = 0

    def try_move(dist_yd: float, dir_deg: float) -> None:
        nonlocal x, y
        rad = math.radians(dir_deg)
        # Sub-step 0.5 yd so character cannot tunnel through walls
        sub = max(1, int(math.ceil(abs(dist_yd) / 0.5)))
        step_d = dist_yd / sub
        for _ in range(sub):
            nx = x + math.sin(rad) * step_d / ax
            ny = y - math.cos(rad) * step_d / ay
            if not is_solid(nx, ny):
                x, y = nx, ny

    for step_i in range(max_steps):
        frame = _make_v2_frame(x=x, y=y, level=2)
        _draw_minimap_arrow(frame, heading)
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
                    heading = (heading + 180.0 * sec) % 360.0
                elif cmd.key == "LEFT":
                    heading = (heading - 180.0 * sec) % 360.0
                elif cmd.key == "S":
                    try_move(4.5 * sec, (heading + 180.0) % 360.0)
                elif cmd.key == "W":
                    try_move(7.0 * sec, heading)
        if res.done:
            return True, step_i, wall_bumps, (x, y)
        if w_down:
            try_move(7.0 * dt, heading)
        now += dt
    return False, max_steps, wall_bumps, (x, y)


def test_zero_map_escapes_3sided_bookshelf_room_and_remembers_walls(tmp_path):
    """Zero pre-built map: trapped inside a 3-sided room (doorway South, goal North).
    Run 1 discovers the walls, exits South, circles outside, and reaches goal.
    Run 2 reloads the learned obstacle grid and succeeds with ZERO wall bumps!
    """
    from visor.games.wow_classic.local_map import LocalOccupancyGrid

    # Room spanning x in [32.30..32.70] (~18 yd wide), y in [64.90..65.40] (~15 yd deep)
    # Solid North (y~64.90), West (x~32.30), East (x~32.70); OPEN South (y=65.40)!
    def solid_room(px: float, py: float) -> bool:
        in_x = 32.26 <= px <= 32.74
        in_y = 64.85 <= py <= 65.42
        if not (in_x and in_y):
            return False
        north_wall = py <= 64.96
        west_wall = px <= 32.34
        east_wall = px >= 32.66
        return north_wall or west_wall or east_wall

    grid = LocalOccupancyGrid(zone_hash=32560)
    bot1 = CleanBot(graph=None, grid=grid, mode="walk", goto_xy=(32.50, 64.20))
    bot1.setup_done = True

    ok1, steps1, bumps1, end1 = _run_wall_sim(
        bot1, start_xy=(32.50, 65.15), start_heading=0.0, is_solid=solid_room
    )
    assert ok1, f"Failed to escape U-room on Run 1; ended at {end1}, bumps={bumps1}"
    assert bumps1 >= 1 and len(grid.blocked) >= 1

    # Save & reload learned obstacle memory -> Run 2 avoids the room walls cleanly!
    obs_file = tmp_path / "obstacles.json"
    grid.save(obs_file)
    reloaded = LocalOccupancyGrid.load(obs_file)
    bot2 = CleanBot(graph=None, grid=reloaded, mode="walk", goto_xy=(32.50, 64.20))
    bot2.setup_done = True

    ok2, steps2, bumps2, end2 = _run_wall_sim(
        bot2, start_xy=(32.50, 65.15), start_heading=0.0, is_solid=solid_room
    )
    assert ok2, f"Failed Run 2 with remembered obstacles; ended at {end2}"
    assert bumps2 < bumps1  # Dramatically fewer (typically 0) bumps on second run!


def test_zero_map_circles_chapel_building_to_find_east_doorway():
    """Zero pre-built map: starts outside North wall of Chapel, goal is Sarvis INSIDE.
    Must circle around the outside wall, find the East doorway, and walk inside!
    """
    from visor.games.wow_classic.local_map import LocalOccupancyGrid

    # Chapel box x in [30.65..31.30], y in [65.90..66.50]
    # Solid North, West, South walls; East wall has a doorway opening at y in [66.12..66.32]!
    def solid_chapel(px: float, py: float) -> bool:
        if not (30.60 <= px <= 31.34 and 65.86 <= py <= 66.54):
            return False
        north = py <= 65.96
        south = py >= 66.44
        west = px <= 30.72
        east = px >= 31.22 and not (66.10 <= py <= 66.34)
        return north or south or west or east

    grid = LocalOccupancyGrid(zone_hash=32560)
    bot = CleanBot(graph=None, grid=grid, mode="walk", goto_xy=(30.90, 66.20))
    bot.setup_done = True

    ok, steps, bumps, end = _run_wall_sim(
        bot, start_xy=(30.95, 65.65), start_heading=180.0, is_solid=solid_chapel, max_steps=1100
    )
    assert ok, f"Failed to find East chapel doorway; ended at {end}, bumps={bumps}"


def _draw_golden_bang(frame: np.ndarray, cx: int, cy: int, height: int = 34) -> None:
    """Paint a realistic WoW golden '!' overhead quest icon (stem + dark gap + dot)."""
    w = max(5, height // 4)
    top = cy - height // 2
    stem_h = int(height * 0.65)
    dot_r = max(2, w // 2)
    gold_bgr = (20, 215, 248)  # pure bright WoW quest gold
    # Upper tapered stem
    cv2.rectangle(frame, (cx - w // 2, top), (cx + w // 2, top + stem_h), gold_bgr, -1)
    # Dark gap (~20% of height), then circular bottom dot
    dot_y = top + height - dot_r
    cv2.circle(frame, (cx, dot_y), dot_r, gold_bgr, -1)


def test_visual_quest_picks_up_both_yellow_bangs_and_never_clicks_unmarked_npcs():
    """Two NPCs ahead have golden '!' overhead; three ordinary NPCs nearby have NO '!';
    plus an orange street lantern and bottom tutorial [!][!] buttons.
    CleanBot must:
      1. Detect ONLY the two golden '!' markers (rejecting lantern & tutorial buttons).
      2. Accept BOTH quests (0 -> 1 -> 2), never stopping after only the first NPC.
      3. NEVER hover or click any of the 3 unmarked ordinary NPCs!
    """
    from visor.games.wow_classic.lamp_state import detect_quest_markers

    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="quest")
    bot.setup_done = True

    # Two quest NPCs with golden '!' at x=460 and x=760; body hitbox directly below '!' (y in 380..540)
    quest_npcs = [
        {"id": "npc_a", "x": 460, "bang_y": 320, "has_quest": True},
        {"id": "npc_b", "x": 760, "bang_y": 325, "has_quest": True},
    ]
    # Three ordinary NPCs (vendor/trainer/guard) with NO '!'
    plain_npcs = [260, 610, 920]

    quests = 0
    dialog_mode = 0
    active_npc = None
    cursor = (0, 0)
    hovered_plain = 0
    clicked_plain = 0
    now = 1.0

    for _ in range(120):
        frame = _make_v2_frame(
            x=31.9, y=65.9, level=2, quests=quests, mode=dialog_mode,
            hover_friendly=False,
        )
        _draw_minimap_arrow(frame, 0.0)
        # Distractors: orange street lantern + bottom tutorial [!] buttons
        cv2.circle(frame, (610, 410), 14, (11, 145, 215), -1)  # orange lantern
        cv2.rectangle(frame, (600, 810), (630, 845), (20, 215, 248), -1)  # tutorial button

        for npc in quest_npcs:
            if npc["has_quest"]:
                _draw_golden_bang(frame, npc["x"], npc["bang_y"], height=36)

        # Verify detector on the very first frame
        if now == 1.0:
            ms = detect_quest_markers(frame)
            assert len(ms) == 2
            assert sorted(m.cx for m in ms) == [460, 760]

        # Determine if cursor is currently hovering any NPC hitbox
        cx, cy = cursor
        hover_q = next(
            (n for n in quest_npcs if abs(cx - n["x"]) <= 28 and 370 <= cy <= 540),
            None,
        )
        hover_p = any(abs(cx - px) <= 28 and 370 <= cy <= 540 for px in plain_npcs)
        if hover_p:
            hovered_plain += 1

        if hover_q is not None or hover_p:
            frame = _make_v2_frame(
                x=31.9, y=65.9, level=2, quests=quests, mode=dialog_mode,
                hover_friendly=True,
            )
            _draw_minimap_arrow(frame, 0.0)
            cv2.circle(frame, (610, 410), 14, (11, 145, 215), -1)
            for npc in quest_npcs:
                if npc["has_quest"]:
                    _draw_golden_bang(frame, npc["x"], npc["bang_y"], height=36)

        snap = decode_lamp_frame(frame)
        res = bot.step(snap, frame, now)

        for cmd in res.commands:
            if cmd.op == "mouse_move":
                cursor = (cmd.x, cmd.y)
            elif cmd.op == "mouse_click" and cmd.button == "right":
                cursor = (cmd.x, cmd.y)
                if any(abs(cmd.x - px) <= 35 for px in plain_npcs):
                    clicked_plain += 1
                hit = next(
                    (n for n in quest_npcs if abs(cmd.x - n["x"]) <= 35 and 370 <= cmd.y <= 540),
                    None,
                )
                if hit is not None and hit["has_quest"]:
                    active_npc = hit
                    dialog_mode = 2
            elif cmd.op == "mouse_click" and cmd.button == "left":
                # Clicking VisorField mode=2 cell accepts the quest
                if dialog_mode == 2 and active_npc is not None:
                    active_npc["has_quest"] = False
                    quests += 1
                    dialog_mode = 0
                    active_npc = None

        now += 0.25
        if quests == 2 and res.state == "PATROL":
            break

    assert quests == 2, f"Expected both '!' quests accepted, got {quests}"
    assert hovered_plain == 0, f"Bot must NEVER hover unmarked NPCs, got {hovered_plain}"
    assert clicked_plain == 0, f"Bot must NEVER click unmarked NPCs, got {clicked_plain}"


def test_visual_quest_rejects_false_marker_and_useless_dialog_without_looping():
    """1) A golden '!' with NO friendly NPC below it is probed vertically, NEVER right-clicked, and blacklisted.
    2) An NPC whose dialog opens with mode=3 (no quest available) is closed and blacklisted so we never retry it.
    """
    g = _sample_chapel_graph()
    bot = CleanBot(g, mode="quest")
    bot.setup_done = True

    # Part 1: fake '!' (hover_friendly is ALWAYS False) -> 0 right-clicks, blacklisted, exits to PATROL
    right_clicks = 0
    exited_to_patrol = False
    now = 1.0
    for _ in range(40):
        frame = _make_v2_frame(x=31.9, y=65.9, level=2, quests=1, hover_friendly=False)
        _draw_minimap_arrow(frame, 0.0)
        _draw_golden_bang(frame, 520, 320, height=36)
        res = bot.step(decode_lamp_frame(frame), frame, now)
        for cmd in res.commands:
            if cmd.op == "mouse_click" and cmd.button == "right":
                right_clicks += 1
        if res.state == "PATROL":
            exited_to_patrol = True
            break
        now += 0.25

    assert right_clicks == 0, "Must NEVER right-click a marker without hover_friendly!"
    assert exited_to_patrol, "Must blacklist non-NPC yellow marker and resume PATROL"

    # Part 2: NPC with golden icon that opens mode=3 (no quest) -> clicked ONCE, closed, blacklisted!
    bot2 = CleanBot(g, mode="quest")
    bot2.setup_done = True
    dialog_mode = 0
    cursor = (0, 0)
    npc_clicks = 0
    exited_patrol_2 = False
    now = 1.0
    for _ in range(50):
        hf = abs(cursor[0] - 540) <= 25 and 370 <= cursor[1] <= 540
        frame = _make_v2_frame(
            x=31.9, y=65.9, level=2, quests=1, mode=dialog_mode, hover_friendly=hf
        )
        _draw_minimap_arrow(frame, 0.0)
        _draw_golden_bang(frame, 540, 320, height=36)
        res = bot2.step(decode_lamp_frame(frame), frame, now)
        for cmd in res.commands:
            if cmd.op == "mouse_move":
                cursor = (cmd.x, cmd.y)
            elif cmd.op == "mouse_click" and cmd.button == "right":
                npc_clicks += 1
                dialog_mode = 3  # useless gossip / grey '?'
            elif cmd.op == "mouse_click" and cmd.button == "left" and dialog_mode == 3:
                dialog_mode = 0
        if res.state == "PATROL":
            exited_patrol_2 = True
            break
        now += 0.25

    assert npc_clicks == 1, f"Expected useless-dialog NPC clicked once then blacklisted, got {npc_clicks}"
    assert exited_patrol_2, "Must blacklist useless-dialog marker and return to PATROL"


def test_westbound_approach_to_long_wall_keeps_a_side_until_it_gets_around():
    bot = CleanBot(mode="walk", goto_xy=(30.45, 66.20))
    bot.setup_done = True

    def wall(x, y):
        return 30.93 <= x <= 31.03 and 65.2 <= y <= 67.2

    arrived, _, bumps, end = _run_wall_sim(bot, (31.45, 66.20), 270, wall, max_steps=750)
    assert arrived and end[0] < 30.93
    # The former point-by-point planner hit this face ten times before getting past the end.
    assert bumps <= 6


def test_wall_recovery_needs_the_original_waypoint_or_task_progress():
    from dataclasses import replace
    from visor.games.wow_classic.experience_coach import ProgressAnomaly

    frame = _make_v2_frame(x=31.45, y=66.2)
    snap = decode_lamp_frame(frame)
    bot = CleanBot(mode="walk", goto_xy=(30.45, 66.20))
    anomaly = ProgressAnomaly("SMALL_AREA_STUCK", snap.zone_hash, snap.x, snap.y, snap.level,
                              snap.xp_pct, snap.quest_count, 0, ["WALL_LEARN", "WALK"], "wall", 1.0)
    bot.local_goal_id = (30.45, 66.20)
    recipe = bot.coach._heuristic_fallback(anomaly)
    bot._activate_experience_recipe(recipe, anomaly, snap, 1.0, 1280, 960, replayed=False)
    bot.last_step_state = "WALK"
    bot._verify_active_experience(replace(snap, y=67.2), 25.0)
    assert recipe.fails == 1 and recipe.wins == 0


def _trace_of(bot: CleanBot) -> dict[str, dict]:
    """Index the last tick's decision trace by gate name (last write wins)."""
    return {rec["g"]: rec for rec in (bot.last_diag or {}).get("trace") or ()}


def test_decision_trace_explains_walk_turn_and_skipped_fight():
    """The log must answer "why did it walk / turn / not fight" with numbers, not prose.

    Regression guard for the 2026-12-10 review: `reason` alone was too thin to debug a run.
    """
    from visor.games.wow_classic.experience_coach import project_visual_objective

    # 1. FAR goal + a visible mob -> the trace must show the goal NOT muting combat, then acquire.
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    bot.set_visual_objective(
        project_visual_objective(
            cur_x=31.0, cur_y=66.3, cur_heading_deg=0.0, rel_deg=0.0, dist_yd=25.0,
            kind="quest_npc", description="远处NPC", source="vlm", now=0.0, arrive_radius_yd=4.0,
        )
    )
    f = _make_v2_frame(x=31.0, y=66.3, level=3, with_nameplate=(640, 400))
    _draw_minimap_arrow(f, 0.0)
    res = bot.step(decode_lamp_frame(f), f, now=0.5)
    gates = _trace_of(bot)
    # A nameplate is no longer "go hit it": the tick opens a TAB candidate sweep instead.
    assert res.state == "SCAN" and any(c.op == "key_tap" and c.key == "TAB" for c in res.commands)
    assert not any(c.op == "mouse_click" for c in res.commands)
    assert gates["goal_mutes"]["ok"] is False
    assert gates["goal_mutes"]["dist"] > 15.0 and gates["goal_mutes"]["lim"] == 15.0
    assert gates["acquire"]["ok"] is True and gates["acquire"]["plates"] == 1
    assert "acquire✓" in bot.last_diag["why"]
    # The client now confirms a nearby level-2 mob -> the sweep commits and the body walks in.
    f_t = _make_v2_frame(x=31.0, y=66.3, level=3, with_nameplate=(640, 400), target_attackable=True,
                         target_hp=100, target_level=2, in_follow=True, target_suitable=True,
                         target_is_quest=True)
    _draw_minimap_arrow(f_t, 0.0)
    r_t = bot.step(decode_lamp_frame(f_t), f_t, now=0.8)
    assert r_t.state == "ENGAGE" and "选定" in r_t.reason
    assert bot.last_pick["lvl"] == 2 and bot.last_pick["follow"] is True

    # 2. NEAR goal -> trace says WHY it refuses to fight (hand-in takes priority).
    near = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    near.setup_done = True
    near.set_visual_objective(
        project_visual_objective(
            cur_x=31.0, cur_y=66.3, cur_heading_deg=0.0, rel_deg=0.0, dist_yd=9.0,
            kind="quest_npc", description="近处NPC", source="vlm", now=0.0, arrive_radius_yd=4.0,
        )
    )
    r2 = near.step(decode_lamp_frame(f), f, now=0.5)
    g2 = _trace_of(near)
    assert r2.state != "ENGAGE"
    assert g2["goal_mutes"]["ok"] is True
    assert "交付" in g2["acquire"]["veto"]

    # 3. A refused turn must record the veto reason and the remaining wait time.
    bot.turn_busy_until = 9.0
    bot.trace.clear()
    issued = bot._turn([], "LEFT", 180, now=8.5)
    assert issued is False
    veto = bot.trace[-1]
    assert veto["g"] == "turn" and veto["ok"] is False and veto["veto"] == "上一条还在转"
    assert veto["rem"] == 0.5

    # 4. Every logged step carries the reviewer context blocks.
    diag = bot.last_diag
    assert set(("why", "trace", "vitals", "target", "gates")) <= set(diag)
    assert "next_in" in diag["gates"] and "hp" in diag["vitals"] and "thp" in diag["target"]


def test_wall_push_guard_stops_w_into_closed_geometry():
    """2026-12-10 18:36: the bot stood at Pos(32.84,71.43) with Spd 0.7 pressing W into a door.

    Root cause: the stall detector compared against `last_nav_pos`, which `_stop_walk` and every
    large heading correction reset. VISUAL_AVOID resets it every ~60 ms, so `nav_elapsed >= 0.75`
    never arrived and a body that had not moved a single yard kept reading as "walking".
    The guard must notice from GPS alone, release W, and turn away.
    """
    from visor.games.wow_classic.experience_coach import project_visual_objective

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    bot.set_visual_objective(
        project_visual_objective(
            cur_x=30.0, cur_y=68.0, cur_heading_deg=0.0, rel_deg=0.0, dist_yd=40.0,
            kind="quest_npc", description="远处NPC", source="vlm", now=0.0, arrive_radius_yd=4.0,
        )
    )

    # The pose never changes: the body is physically wedged against geometry.
    f = _make_v2_frame(x=30.0, y=68.0, level=3)
    _draw_minimap_arrow(f, 0.0)
    seen: list[str] = []
    released = False
    for i in range(24):
        now = 0.12 * (i + 1)
        res = bot.step(decode_lamp_frame(f), f, now)
        seen.append(res.state)
        if res.state in ("SLOPE_CLIMB", "WALL_HOP") and not bot.w_held:
            released = True

    assert bot.wall_push_escapes >= 1, f"顶墙未被识别: {seen}"
    assert "SLOPE_CLIMB" in seen or "WALL_HOP" in seen, seen
    assert released, "脱困时 W 仍按住，等于继续顶着墙推"
    assert max(len([s for s in seen if s == "WAIT"]), 0) < len(seen) - 4


def _rock_wall_frame(x: float, y: float, heading_deg: float) -> np.ndarray:
    """Reproduce the 2026-12-10 18:49 camera-in-cliff view: every sector reads 0.95 + dead_end."""
    f = _make_v2_frame(x=x, y=y, level=3)
    _draw_minimap_arrow(f, heading_deg)
    h, w = f.shape[:2]
    y0, y1 = int(h * 0.217), int(h * 0.733)  # exact playfield band scan_forward_corridor() crops
    xx = np.arange(w)[None, :]
    ridge = ((np.sin(xx / 9.0) * 22.0) + (np.sin(xx / 23.0) * 14.0)).astype(np.int16)
    val = np.clip(18 + ridge, 4, 80).astype(np.uint8)
    f[y0:y1, :, 0] = val
    f[y0:y1, :, 1] = np.clip(val // 2 + 6, 2, 60).astype(np.uint8)
    f[y0:y1, :, 2] = np.clip(val // 3 + 4, 2, 50).astype(np.uint8)
    return f


def test_rock_pocket_escalates_past_45_deg_instead_of_grinding_forever():
    """2026-12-10 18:49:08-18:50:49 (logs/wow-bot.jsonl): 100 s, 178 VISION_DETOUR ticks, 0 kills.

    The body sat inside a ~1 coordinate-unit rock pocket while every frame reported
    center=left=right=0.95 dead=True, i.e. the camera was jammed into the cliff. The only reaction
    was a capped +-45 deg skirt (the scanner asked for 78, the cap cut it to 45), re-issued every
    320 ms with the detour re-anchored to the goal, so the bot never left and never turned far
    enough to see a mob. It must now escalate: 6 s -> 100 deg, 14 s -> 150 deg + drop the goal,
    26 s -> back up (S) and 180 deg, and repeat the U-turn instead of giving up.
    """
    from visor.games.wow_classic.experience_coach import project_visual_objective

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    bot.set_visual_objective(
        project_visual_objective(
            cur_x=32.87, cur_y=71.33, cur_heading_deg=149.0, rel_deg=0.0, dist_yd=18.8,
            kind="exit_door", description="远处那扇门", source="vlm", now=0.0, arrive_radius_yd=3.0,
        )
    )
    f = _rock_wall_frame(32.87, 71.33, 149.0)
    snap = decode_lamp_frame(f)

    escapes: list[tuple[float, str, list]] = []
    goal_dropped = False
    t = 1.0
    for _ in range(115):  # 46 s at 0.4 s/tick
        res = bot.step(snap, f, now=t)
        if res.state == "STUCK_ESCAPE":
            escapes.append((t, res.reason, list(res.commands)))
            if bot.visual_objective is None:
                goal_dropped = True
            # A body wedged in a cliff must never keep W down while it turns out.
            assert not any(c.op == "key_down" and c.key == "W" for c in res.commands), res.commands
        t += 0.4

    assert len(escapes) >= 3, f"只发生 {len(escapes)} 次脱困，仍在死胡同里打转"
    t1, r1, _ = escapes[0]
    assert 5.0 <= t1 <= 9.0, f"第一次脱困太晚: {t1:.1f}s"
    assert "100°" in r1, r1
    t2, r2, _ = escapes[1]
    assert 11.0 <= t2 <= 18.0 and "150°" in r2, (t2, r2)
    assert goal_dropped, "二级脱困必须放弃把身体拽回岩壁的目标"
    t3, r3, cmds3 = escapes[2]
    assert "180°" in r3 and any(c.op == "key_tap" and c.key == "S" for c in cmds3), (t3, r3, cmds3)
    assert len(escapes) >= 4, "三级之后必须继续（换个方向）U 转，而不是彻底放弃"


def test_nameplate_engages_even_while_a_detour_is_active():
    """`acquire` used to be vetoed wholesale whenever a detour was live ("绕障中").

    Since a rock pocket keeps the detour alive forever, that veto held for the whole run — a mob
    on screen was never even considered. A visible nameplate must win over the skirt.
    """
    from visor.games.wow_classic.lamp_state import detect_enemy_nameplates

    f = _make_v2_frame(x=32.2, y=70.0, level=3, with_nameplate=(660, 300))
    _draw_minimap_arrow(f, 20.0)
    assert detect_enemy_nameplates(f), "测试帧本身必须能检出名条"

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    bot.vision_detour_heading = 200.0
    bot.vision_detour_until = 999.0
    bot.vision_detour_reason = "测试绕障"
    bot.visual_steer_until = 999.0
    bot.visual_steer_side = 1

    res = bot.step(decode_lamp_frame(f), f, now=5.0)
    assert res.state == "SCAN", f"绕障中看到怪却没去选目标: {res.state} {res.reason}"
    assert "detour=True" in bot.last_diag["why"]
    # Verified by the client on the next frame -> commit and fight even mid-detour.
    f_t = _make_v2_frame(x=32.2, y=70.0, level=3, with_nameplate=(660, 300), target_attackable=True,
                         target_hp=90, target_level=2, in_follow=True, target_suitable=True,
                         target_is_quest=True)
    _draw_minimap_arrow(f_t, 20.0)
    r_t = bot.step(decode_lamp_frame(f_t), f_t, now=5.3)
    assert r_t.state == "ENGAGE", f"绕障中确认了目标却未开打: {r_t.state} {r_t.reason}"


def _plate(frame: np.ndarray, cx: int, cy: int, half_w: int) -> None:
    cv2.rectangle(frame, (cx - half_w, cy - 5), (cx + half_w, cy + 5), (15, 18, 220), -1)


def _paint_mission_code(frame: np.ndarray, code: int) -> None:
    from tests.test_wow_leveler import _encode_bits, _paint_row

    _paint_row(frame, 5 + 4 * 16, _encode_bits(173, 8) + _encode_bits(code, 4))


def test_tab_target_far_on_screen_is_dropped_before_any_step():
    """2026-12-10 20:36: 163 ENGAGE episodes / 27 kills in 1003 s.

    "Tab found it" was treated as "walk to it": the moment a nameplate existed the body started
    crossing open ground, and any target the client already had selected skipped the pick policy
    entirely (`_handle_engage` was entered straight from the dispatch step). A tiny bar is a far
    mob -- it must be cleared and re-picked, not chased.
    """
    f = _make_v2_frame(
        x=32.0, y=66.0, level=3, target_attackable=True, target_hp=100, target_level=2,
        in_follow=True, target_suitable=True,
    )
    _plate(f, 640, 380, 30)  # ~60 px wide -> `near` <= 0.30
    _draw_minimap_arrow(f, 0.0)

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    res = bot.step(decode_lamp_frame(f), f, now=1.0)

    assert res.state == "SCAN", f"远处的怪被直接追了: {res.state} {res.reason}"
    assert "没通过挑选" in res.reason
    assert any(c.op == "mouse_click" for c in res.commands), "必须清掉当前目标"
    assert bot.retarget_pending, "下一步应当重新 TAB 挑选"
    assert not any(c.op == "key_down" and c.key == "W" for c in res.commands), "不许边走边想"


def test_close_on_screen_target_is_engaged_without_a_sweep():
    f = _make_v2_frame(
        x=32.0, y=66.0, level=3, with_nameplate=(640, 380), target_attackable=True,
        target_hp=100, target_level=2, in_follow=True, target_suitable=True,
    )
    _draw_minimap_arrow(f, 0.0)
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    res = bot.step(decode_lamp_frame(f), f, now=1.0)
    assert res.state == "ENGAGE", f"近在眼前的怪反而没打: {res.state} {res.reason}"


def test_trash_is_not_farmed_while_a_kill_quest_is_pending():
    """Item 1: "任务让打哪个怪，你没有去打，现在打所有的怪"."""
    def run(target_is_quest: bool) -> str:
        f = _make_v2_frame(
            x=32.0, y=66.0, level=3, with_nameplate=(640, 380), target_attackable=True,
            target_hp=100, target_level=2, in_follow=True, target_suitable=True,
            target_is_quest=target_is_quest,
        )
        _draw_minimap_arrow(f, 0.0)
        bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
        bot.setup_done = True
        bot.saw_quest_mob_at = 1.0  # a "kill N of X" objective is in the log
        state, t = "", 1.0
        for _ in range(12):
            res = bot.step(decode_lamp_frame(f), f, now=t)
            state = res.state
            if state == "ENGAGE":
                break
            t += 0.3
        return state

    assert run(True) == "ENGAGE", "任务怪必须打"
    assert run(False) != "ENGAGE", "任务在身时不该去刷普通怪"


def test_an_open_objective_supplies_a_heading_with_no_route_table_at_all():
    """"只能预定游戏能力，不能预定游戏内容" -- the old design needed a hand-typed coordinate per
    quest, so any quest outside those seven got nothing. The heading now comes from a coverage
    sweep that rotates and widens on its own, which works for every quest that will ever exist."""
    from visor.games.wow_classic.tirisfal_route import dist_yards

    f = _make_v2_frame(x=31.9, y=66.2, level=3, quests=1)
    _paint_mission_code(f, 2)
    _draw_minimap_arrow(f, 0.0)

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    bot.saw_quest_mob_at = 1.0  # the log has a "kill N of X" objective pending
    res = bot.step(decode_lamp_frame(f), f, now=1.0)

    obj = bot.visual_objective
    assert obj is not None, "视觉没目标时，任务目标必须给方向"
    assert obj.kind == "mob_camp", "任务刷怪区不能用 quest_area（会把沿途的怪全部静音）"
    assert obj.priority >= 80, "任务刷怪区必须压过 VLM 的 road_explore(60)"
    d = dist_yards(31.9, 66.2, obj.target_x, obj.target_y)
    assert 20.0 <= d <= 45.0, f"第一圈应当扫在 30 码附近，实际 {d:.0f} 码"
    assert bot.quest_search, "搜索状态必须被记住，否则每个 tick 都从原点重扫同一个方向"
    assert res.state in ("VISION_GOAL", "SCAN"), res.state

    # It does not re-decide every tick -- one goal at a time is the whole point -- but the sweep
    # behind it must rotate and widen. Otherwise "searching" is a single guess, and every empty
    # corner sends the bot back down the same line.
    snap = decode_lamp_frame(f)
    bot._quest_search_forget(2, (snap.x, snap.y))  # back to ring 0, bearing 0
    ring0 = bot.quest_search[2]["r"]
    spots = [bot._quest_search_step(2, snap, 2.0 + k) for k in range(8)]
    unique = {(round(s[0], 2), round(s[1], 2)) for s in spots if s}
    assert len(unique) == 8, f"八个方位应当各走一次，实测只有 {len(unique)} 个不同落点"
    assert bot.quest_search[2]["r"] > ring0, "一圈扫空之后必须把半径放大"


def test_standing_on_a_learned_kill_cell_hands_control_back_to_target_picking():
    """Once the field is known, arriving there must NOT re-anchor: stop steering and let the
    target picker do the work, otherwise the bot walks past its own quest mobs."""
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    bot.saw_quest_mob_at = 1.0
    bot.quest_spawn_cells[2] = {bot._quest_cell(31.9, 66.2): 4.0}

    f = _make_v2_frame(x=31.9, y=66.2, level=3, quests=1)
    _paint_mission_code(f, 2)
    _draw_minimap_arrow(f, 0.0)
    snap = decode_lamp_frame(f)

    assert bot._mission_anchor_fallback(snap, 1.0) is None
    assert bot.mission_anchor_retry_at > 1.0


def _paint_quest_chain(
    frame: np.ndarray, *, code: int = 2, rem: int = 7, key: int = 42, kill: bool = True
) -> None:
    """Paint mission..objective exactly like the addon, so the quest counter can be decoded."""
    from tests.test_wow_leveler import _encode_bits, _paint_row

    _paint_row(frame, 5 + 4 * 16, _encode_bits(173, 8) + _encode_bits(code, 4))
    _paint_row(frame, 5 + 5 * 16, _encode_bits(197, 8) + _encode_bits(0, 8))
    _paint_row(
        frame, 5 + 6 * 16, _encode_bits(165, 8) + _encode_bits(12, 5) + [False, False, False]
    )
    _paint_row(frame, 5 + 7 * 16, _encode_bits(211, 8) + _encode_bits(0, 34))
    _paint_row(
        frame,
        5 + 8 * 16,
        _encode_bits(176, 8) + _encode_bits(2, 6) + _encode_bits(1, 4) + [kill, False] + [False] * 4,
    )
    _paint_row(
        frame,
        5 + 9 * 16,
        _encode_bits(179, 8)
        + _encode_bits(rem, 6)
        + _encode_bits(key, 7)
        + [kill, True, False],
    )


def test_quest_counter_reaches_the_controller():
    """The addon always had the number ("断骨骷髅：3/10") and used to throw it away.

    Without it the bot could not tell a field that still feeds it kills from one it emptied, so it
    kept killing whatever had a red bar — 754 of 1141 combat frames in the 20:36 run were trash.
    """
    f = _make_v2_frame(x=31.9, y=66.2, level=3, quests=2)
    _paint_quest_chain(f, code=2, rem=7, key=42, kill=True)
    snap = decode_lamp_frame(f)
    assert snap.quest_remaining == 7
    assert snap.quest_key == 42
    assert snap.quest_kill_pending is True
    assert snap.mission_code == 2


def _with_quest(snap, rem: int):
    """LampSnapshot is frozen; tests set the quest counter through a copy."""
    import dataclasses

    return dataclasses.replace(snap, quest_remaining=rem)


def test_a_real_kill_teaches_where_the_quest_mobs_are():
    from visor.games.wow_classic.tirisfal_route import dist_yards

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    f = _make_v2_frame(x=33.5, y=62.5, level=4, quests=1)
    _paint_mission_code(f, 2)
    _draw_minimap_arrow(f, 0.0)
    snap = decode_lamp_frame(f)
    bot._track_quest_progress(_with_quest(snap, 6), 1.0)  # rebase on the first reading

    f2 = _make_v2_frame(x=33.0, y=61.5, level=4, quests=1)
    _paint_mission_code(f2, 2)
    _draw_minimap_arrow(f2, 0.0)
    snap2 = decode_lamp_frame(f2)
    bot._track_quest_progress(_with_quest(snap2, 5), 3.0)  # one mob died here

    assert bot.quest_spawn_cells[2], "掉数的那一刻就是任务怪的刷新点"
    spot = bot._quest_field_spot(2, None, snap, 4.0)
    assert spot is not None
    assert dist_yards(spot[0], spot[1], 33.0, 61.5) < 1.0, "学到的点必须压过写死的锚点"


def test_a_quest_outside_the_route_table_still_learns_where_to_go():
    """No quest is "in the table" any more -- there is no table. The learned map is keyed by the
    quest's own identity, so one objective drop is enough to give even a code-15 quest a heading."""
    from visor.games.wow_classic.tirisfal_route import dist_yards

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    f = _make_v2_frame(x=48.0, y=44.0, level=8, quests=1)
    _paint_mission_code(f, 15)  # "not in the table"
    _draw_minimap_arrow(f, 0.0)
    import dataclasses

    snap = dataclasses.replace(_with_quest(decode_lamp_frame(f), 4), quest_key=77)
    bot._track_quest_progress(snap, 1.0)
    f2 = _make_v2_frame(x=47.5, y=43.5, level=8, quests=1)
    _paint_mission_code(f2, 15)
    snap2 = dataclasses.replace(_with_quest(decode_lamp_frame(f2), 3), quest_key=77)
    bot._track_quest_progress(snap2, 5.0)

    spot = bot._quest_field_spot(15, 77, snap, 6.0)
    assert spot is not None, "写死表里没有的任务，也要靠学到的刷新点出发"
    assert dist_yards(spot[0], spot[1], 47.5, 43.5) < 1.0


def test_an_old_addon_still_supplies_a_quest_destination():
    """The 2026-12-11 18:32 run: the installed addon predated the quest strip, so `q_kill`,
    `q_rem` and `q_key` were null for all 208 ticks and `tgt_q` was 0/169. Every quest signal was
    therefore empty, no heading fired, and the bot killed level-1 trash next to the field without
    ever walking into it. `mission_code` is built from the lowest-level UNFINISHED quest, so an
    open code is still a heading -- the quest work must not be dead on an old addon.
    """
    from visor.games.wow_classic.tirisfal_route import dist_yards

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    f = _make_v2_frame(x=31.9, y=66.2, level=4, quests=3)
    _paint_mission_code(f, 2)
    _draw_minimap_arrow(f, 0.0)
    snap = decode_lamp_frame(f)
    assert snap.quest_kill_pending is None and snap.quest_remaining is None, "这是旧插件的样子"

    res = bot.step(snap, f, now=1.0)

    obj = bot.visual_objective
    assert obj is not None, "旧插件下也必须能出发去找任务怪"
    assert obj.kind == "mob_camp"
    d = dist_yards(31.9, 66.2, obj.target_x, obj.target_y)
    assert 20.0 <= d <= 45.0, f"旧插件下也该扫身边一圈，实际 {d:.0f} 码"
    assert res.state in ("VISION_GOAL", "SCAN"), res.state


def test_an_old_addon_is_named_out_loud_once():
    """A silent fallback is the expensive kind: the work looks unshipped in the log when all that
    is missing is a `/script ReloadUI()`."""
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    f = _make_v2_frame(x=31.9, y=66.2, level=4, quests=3)
    _paint_mission_code(f, 2)
    _draw_minimap_arrow(f, 0.0)
    snap = decode_lamp_frame(f)

    seen = []
    for t in (1.0, 2.0, 3.2, 4.6, 7.0):
        bot.step(snap, f, now=t)
        seen += [e for e in bot.vision_events if e.get("event") == "addon_stale"]

    assert len(seen) == 1, "只该喊一次，不能每帧刷屏"
    assert seen[0]["quests"] == 3 and seen[0]["mission"] == 2


def test_a_current_addon_is_never_called_stale():
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    f = _make_v2_frame(x=31.9, y=66.2, level=4, quests=2)
    _paint_quest_chain(f, code=2, rem=7, key=42, kill=True)
    _draw_minimap_arrow(f, 0.0)
    snap = decode_lamp_frame(f)
    assert snap.quest_kill_pending is not None, "新插件应当报出击杀目标"

    for t in (1.0, 2.0, 3.2, 5.0):
        bot.step(snap, f, now=t)
        assert not [e for e in bot.vision_events if e.get("event") == "addon_stale"]


def test_route_code_inference_stops_at_the_vendor():
    """Walking to a mob field is right when the log wants kills; it is wrong when the only reason
    we are out here is a full bag."""
    import dataclasses

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    f = _make_v2_frame(x=31.9, y=66.2, level=4, quests=3)
    _paint_mission_code(f, 2)
    _draw_minimap_arrow(f, 0.0)
    snap = dataclasses.replace(decode_lamp_frame(f), vendor_needed=True)

    assert bot._quest_pending_kills(snap, 1.0) is False
    bot.step(snap, f, now=1.0)
    assert bot.visual_objective is None


def test_a_quest_with_no_route_entry_still_gets_a_first_heading():
    """mission_code 15 = the addon matched no route keyword; the 19:59 strip said exactly that
    (code 15, key 112, 4 objectives left). With nothing learned yet, the honest move is a local
    sweep around where the player already stands -- not "walk down whatever looks open"."""
    from visor.games.wow_classic.tirisfal_route import dist_yards

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    f = _make_v2_frame(x=32.75, y=63.66, level=4, quests=3)
    _paint_quest_chain(f, code=15, rem=4, key=112, kill=True)
    _draw_minimap_arrow(f, 0.0)
    snap = decode_lamp_frame(f)
    assert snap.mission_code == 15 and snap.quest_key == 112

    bot.step(snap, f, now=1.0)

    obj = bot.visual_objective
    assert obj is not None, "表外任务也必须先给一个方向"
    assert obj.kind == "mob_camp"
    d = dist_yards(32.75, 63.66, obj.target_x, obj.target_y)
    assert 20.0 < d < 45.0, f"应当就在身边扫一圈，实际 {d:.0f} 码"


def test_a_quest_that_stops_moving_sends_the_bot_to_another_corner():
    from visor.games.wow_classic.clean_bot import QUEST_STALL_S

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    f = _make_v2_frame(x=31.0, y=66.5, level=4, quests=1)
    _paint_mission_code(f, 2)
    _draw_minimap_arrow(f, 0.0)
    snap = _with_quest(decode_lamp_frame(f), 6)
    bot.saw_quest_mob_at = 1.0
    bot._track_quest_progress(snap, 1.0)
    bot.step(snap, f, now=1.0)
    assert bot.visual_objective is not None

    # 45 s of standing in the same polygon with the counter frozen: this spot is empty.
    bot._track_quest_progress(snap, 1.0 + QUEST_STALL_S + 1.0)
    assert bot.visual_objective is None, "进度不动就该换地方，不能原地继续磨"
    assert bot.mission_anchor_retry_at <= 1.0 + QUEST_STALL_S + 1.0
    assert bot.quest_spawn_cooling, "空掉的那片地要被拉黑一阵，别再走回去"


def test_quest_kill_objective_outranks_walking_down_an_open_road():
    """The 20:36 run had mission=2 for 1003 s and ZERO mission anchors: every tick the VLM answered
    "this road looks walkable" (priority 60), so a goal always existed and the quest never
    supplied a heading."""
    from visor.games.wow_classic.experience_coach import project_visual_objective

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    road = project_visual_objective(
        cur_x=31.9,
        cur_y=66.2,
        cur_heading_deg=0.0,
        rel_deg=0.0,
        dist_yd=30.0,
        kind="road_explore",
        description="正前方为缓坡草地",
        source="vlm",
        now=0.0,
        arrive_radius_yd=10.0,
        ttl_s=180.0,
        priority=60,
    )
    assert road is not None
    bot.set_visual_objective(road, snap=None)

    f = _make_v2_frame(x=31.9, y=66.2, level=3, quests=1)
    _paint_mission_code(f, 2)
    _draw_minimap_arrow(f, 0.0)
    bot.saw_quest_mob_at = 1.0
    bot.step(decode_lamp_frame(f), f, now=1.0)

    assert bot.visual_objective is not None
    assert bot.visual_objective.kind == "mob_camp"
    assert bot.visual_objective.priority > 60


def test_post_kill_sweep_reidentifies_what_is_actually_there():
    """Item 3: after a kill, look around and pick the cheapest next target."""
    f = _make_v2_frame(x=32.0, y=66.0, level=3, combat=False, hp=90)
    _plate(f, 640, 380, 45)
    _draw_minimap_arrow(f, 0.0)

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    bot.was_in_combat = True  # the fight just ended this tick
    bot.combat_start_hp = 90

    states, t = [], 1.0
    for _ in range(30):
        res = bot.step(decode_lamp_frame(f), f, now=t)
        states.append(res.state)
        t += 0.3
        if res.state == "SCAN":
            break
    assert "SCAN" in states, f"击杀后没有重新扫一圈: {states}"
    assert bot.post_kill_sweep_until > 0.0 or bot.tab_scan_reason == "战后补刀"


def test_add_pile_at_low_hp_breaks_off_instead_of_pushing_in():
    """Item 4: the test mobs never fight back; real ones body-pull a whole camp if we keep walking."""
    f = _make_v2_frame(
        x=32.0, y=66.0, level=3, combat=True, hp=40, target_attackable=True,
        target_hp=95, target_level=3, in_follow=True, target_suitable=True,
    )
    for cx in (470, 640, 810):
        _plate(f, cx, 380, 70)
    _draw_minimap_arrow(f, 0.0)

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    res = bot.step(decode_lamp_frame(f), f, now=1.0)

    assert bot.add_retreats == 1, f"三只怪贴脸且残血却没有脱战: adds={bot._add_count(bot._plate_list(f, 1.0))}"
    assert any(c.op == "key_tap" and c.key == "S" for c in res.commands)
    assert not any(c.op == "key_down" and c.key == "W" for c in res.commands), "怪堆里不能再前压"


def test_player_marked_guide_spot_becomes_the_destination():
    """Item 5 asks for a way to say "怪在这". `/vf wp` parks the spot in lamp row 5.

    The guide is an explicit order: it wins over the quest anchor table and does not require a
    kill objective to be pending.
    """
    from dataclasses import replace

    f = _make_v2_frame(x=30.0, y=66.0, level=3, quests=1)
    _draw_minimap_arrow(f, 0.0)
    snap = replace(decode_lamp_frame(f), guide_x=58.2, guide_y=70.4)

    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    res = bot.step(snap, f, now=1.0)

    obj = bot.visual_objective
    assert obj is not None, "玩家标记了目标点却没有出发"
    assert obj.kind == "mob_camp"
    assert obj.source == "guide"
    assert abs(obj.target_x - 58.2) < 0.01 and abs(obj.target_y - 70.4) < 0.01
    assert "标记" in obj.description
    assert res.state in ("VISION_GOAL", "SCAN"), res.state


def test_legacy_frame_without_guide_row_decodes_as_no_guide():
    f = _make_v2_frame(x=32.0, y=66.0, level=3, quests=1)
    _draw_minimap_arrow(f, 0.0)
    snap = decode_lamp_frame(f)
    assert snap.guide_x is None and snap.guide_y is None


def test_unexplored_fog_is_not_a_room_and_slam_gives_up_within_seconds():
    """丧钟镇室外未探索雾 = 满屏黑，像素上和室内 void 一样，曾让它找了 165 秒不存在的门.

    2026-12-10 20:47:45–20:50:30 原地 165 秒全花在 INDOOR_SLAM 上（logs/debug-indoor-minimap.png）：
    小地图 90% 未探索全黑，SLAM 把中心 3 码灰斑当成房间，反复"门廊入口→门口跨出→未探前沿"。
    像素判据无法可靠区分（真墓穴窄走廊也只有 17% 可见地面），所以必须靠运行时位移熔断：
    6.5 秒内挪不出 9 码就不承认这里是室内。
    """
    g = NavGraph(zone_hash=32560)
    node = g.add_node(33.2, 63.8, kind="grind", min_lvl=1, max_lvl=3)

    f0 = _make_v2_frame(x=32.11, y=62.20, level=4)
    # 小地图圆 (w-110, 116) r=76：整圈全黑（未探索），只在正中偏下留一小块已探索地面
    cv2.circle(f0, (1280 - 110, 116), 76, (2, 2, 2), -1)
    cv2.circle(f0, (1280 - 110 + 12, 116 + 18), 14, (140, 138, 130), -1)
    snap = decode_lamp_frame(f0)
    assert snap.has_coords

    bot = CleanBot(g, mode="walk")
    bot.setup_done = True
    wp = node

    states = []
    now = 100.0
    for _ in range(80):  # 16 s budget, must give up long before that
        step = bot._handle_indoor_door_exit(
            frame=f0, snap=snap, wp=wp, cur_heading=45.0, now=now, label="", cmds=[]
        )
        states.append(step)
        if step is None:
            break
        now += 0.2

    assert any(s is not None and s.state == "INDOOR_SLAM" for s in states), "应该先进过一次 SLAM 才能验证熔断"
    assert states[-1] is None, "原地磨了 16 秒还没放弃这个假室内"
    assert now - 100.0 <= 7.5, f"熔断太慢：浪费了 {now - 100.0:.1f}s（目标 <=6.5s）"
    assert bot.indoor_slam.active is False
    assert bot.indoor_blocked_spots, "误判的室内点必须进黑名单，否则下一帧又原路进坑"
    assert bot.stuck_escapes >= 1

    # 站在同一点，后续帧必须直接交还室外导航，不再进 SLAM
    again = bot._handle_indoor_door_exit(
        frame=f0, snap=snap, wp=wp, cur_heading=45.0, now=now + 1.0, label="", cmds=[]
    )
    assert again is None
    assert bot.indoor_slam.active is False

    # 雾区是整片连续的，换个 30 码远的新黑点也必须被全局冷却挡住，不能每 20 码浪费一次 6.5s
    from dataclasses import replace as _replace

    far = _replace(snap, x=32.6, y=61.4)
    nxt = bot._handle_indoor_door_exit(
        frame=f0, snap=far, wp=wp, cur_heading=45.0, now=now + 2.0, label="", cmds=[]
    )
    assert nxt is None, "熔断后换个位置又进 SLAM —— 整片雾区会被反复浪费"
    assert bot.indoor_disabled_until > now + 30.0


def test_indoor_slam_keeps_running_while_it_makes_real_progress():
    """真室内必须能正常走：只要累计挪动 >=9 码就重新计时，绝不误伤墓穴/旅店."""
    g = NavGraph(zone_hash=32560)
    node = g.add_node(33.2, 63.8, kind="grind", min_lvl=1, max_lvl=3)

    f0 = _make_v2_frame(x=30.00, y=62.00, level=4)
    cv2.circle(f0, (1280 - 110, 116), 76, (2, 2, 2), -1)
    cv2.circle(f0, (1280 - 110, 116), 60, (120, 115, 105), -1)
    cv2.circle(f0, (1280 - 110, 116 + 40), 26, (2, 2, 2), -1)  # 南侧走廊口

    bot = CleanBot(g, mode="walk")
    bot.setup_done = True
    wp = node

    now = 100.0
    for i in range(40):  # 8 s of slow but real corridor walking (~1 yd / 0.2s)
        f = _make_v2_frame(x=30.00, y=62.00 - i * 0.04, level=4)
        cv2.circle(f, (1280 - 110, 116), 76, (2, 2, 2), -1)
        cv2.circle(f, (1280 - 110, 116), 60, (120, 115, 105), -1)
        cv2.circle(f, (1280 - 110, 116 + 40), 26, (2, 2, 2), -1)
        snap = decode_lamp_frame(f)
        step = bot._handle_indoor_door_exit(
            frame=f, snap=snap, wp=wp, cur_heading=0.0, now=now, label="", cmds=[]
        )
        assert not bot.indoor_blocked_spots, "真室内不该被拉黑"
        now += 0.2


def _stuck_probe(bot, x, y, now, motion):
    f = _make_v2_frame(x=x, y=y, level=4)
    snap = decode_lamp_frame(f)
    cmds = []
    step = bot._stuck_guard(snap, 0.0, None, now, cmds, None, motion=motion)
    return step, cmds


def test_frozen_view_with_drifting_gps_still_escapes():
    """贴山坡往上蹭：GPS 一直在漂（每 7 码就满足"已脱离"），但画面是冻结的.

    旧逻辑只要净位移 >=7 码就 reset，于是同一个山坡可以被蹭到天荒地老 —— 这正是操作员说的
    「撞墙撞山一直往上走，为什么不触发检测」。画面帧差才是"被挡住"的硬证据。
    """
    bot = CleanBot(NavGraph(), mode="grind")
    bot.setup_done = True
    now = 100.0
    bot.stuck_last_seen_at = now
    bot.stuck_anchor_pos = (32.0, 62.0)
    bot.w_held = True  # 顶着山壁按 W

    y = 62.0
    escaped = None
    for i in range(30):  # 0.22s/tick, ~2.5 yd/s of uphill grinding (crosses the old 7 yd reset)
        y += 0.018
        step, cmds = _stuck_probe(bot, 32.0, y, now, motion=0.6)
        if step is not None:
            escaped = (i, step, cmds)
            break
        now += 0.22
    assert escaped is not None, "画面冻结 + 坐标缓慢漂移 6.6 秒仍未脱困"
    idx, step, cmds = escaped
    assert step.state == "STUCK_ESCAPE"
    assert bot.w_held is False, "脱困前必须先松 W（鼻子顶着墙按 W 毫无意义）"
    assert any(c.op == "key_tap" and c.key in ("LEFT", "RIGHT") for c in cmds), "脱困必须真的转向"
    assert bot.stuck_best_net_yd >= 7.0, "用例没覆盖到「漂过 7 码」的旧漏洞"
    assert idx * 0.22 <= 4.0, f"冻结画面应约 3.5 秒脱困，实际 {idx * 0.22:.1f}s"


def test_flowing_view_with_real_travel_never_trips_the_guard():
    """正常赶路：画面在流动、坐标在推进，不能被误判为卡死."""
    bot = CleanBot(NavGraph(), mode="grind")
    bot.setup_done = True
    now = 100.0
    bot.stuck_last_seen_at = now
    bot.stuck_anchor_pos = (32.0, 62.0)

    y = 62.0
    for _ in range(60):  # 13 s of genuine travel
        y -= 0.03  # ~4 yd/tick
        step, _cmds = _stuck_probe(bot, 32.0, y, now, motion=12.0)
        assert step is None, "正常行走被误判卡死"
        now += 0.22


def test_quest_mob_three_levels_up_is_still_worth_engaging():
    """任务怪比自己高 3 级时也必须算“该打”.

    `target_suitable` 在插件里带 `level <= player+2` 的上限，所以新手任务链里「去杀 6 级
    夜行蜘蛛」这种目标，长期被 `ok` 判定为不可打 —— 目标永远推不动，只能顺手打路过的垃圾怪。
    """
    bot = CleanBot(NavGraph(), mode="quest")
    f = _make_v2_frame(
        level=4, target_hp=100, target_level=7, target_attackable=True,
        target_is_quest=True, target_suitable=False, in_follow=True,
    )
    snap = decode_lamp_frame(f)
    cand = bot._cand_from_snap(snap, 100.0, None)

    assert cand is not None and cand["quest"] and cand["dlvl"] == 3
    assert cand["ok"] is True, "任务怪高 3 级被判为不可打"

    # 同位置、同血量的普通怪：必须明显更差，否则“顺手打垃圾怪”仍会赢
    plain = dict(cand, quest=False, dlvl=0, lvl=4, suit=True)
    assert CleanBot._cand_score(cand) < CleanBot._cand_score(plain)


def test_quest_relaxation_still_refuses_elites_and_tapped_mobs():
    """放宽等级不能顺手把精英/被别人抢的怪放进来.

    等级在 +2 以内却 `suitable=false`，只可能是精英或别人已经 tap —— 这两种都不该打。
    """
    bot = CleanBot(NavGraph(), mode="quest")
    f = _make_v2_frame(
        level=4, target_hp=100, target_level=6, target_attackable=True,
        target_is_quest=True, target_suitable=False, in_follow=True,
    )
    cand = bot._cand_from_snap(decode_lamp_frame(f), 100.0, None)
    assert cand["dlvl"] == 2
    assert cand["ok"] is False, "等级在 +2 内却 unsuitable（精英/被 tap）被误放行"

    # 高等级任务怪（+3）没有 suitable 佐证，允许打；+4 就打不动了
    ok3 = bot._cand_from_snap(
        decode_lamp_frame(_make_v2_frame(level=4, target_hp=100, target_level=7, target_attackable=True,
                                        target_is_quest=True, target_suitable=False,
                                        in_follow=True)),
        100.0, None,
    )
    ok4 = bot._cand_from_snap(
        decode_lamp_frame(_make_v2_frame(level=4, target_hp=100, target_level=8, target_attackable=True,
                                        target_is_quest=True, target_suitable=False,
                                        in_follow=True)),
        100.0, None,
    )
    assert ok3["ok"] is True and ok4["ok"] is False


def test_quest_first_filter_survives_a_long_walk_between_camps():
    """一次遇到任务怪之后，“只打任务怪”不能 2 分钟就自己失效.

    旧窗口 120s：从营地走到下一个刷怪点稍慢一点，筛选就悄悄关掉，回去见谁打谁。
    """
    bot = CleanBot(NavGraph(), mode="quest")
    f = _make_v2_frame(level=4, target_hp=100, target_level=5, target_attackable=True,
                       target_is_quest=True, target_suitable=True, in_follow=True)
    snap = decode_lamp_frame(f)
    assert bot._quest_pending_kills(snap, 100.0) is False

    bot.saw_quest_mob_at = 100.0
    assert bot._quest_pending_kills(snap, 400.0) is True, "走了 5 分钟就忘了在打任务怪"
    assert bot._quest_pending_kills(snap, 900.0) is False, "任务窗口永不过期"


def test_engage_does_not_throw_away_a_quest_mob_three_levels_up():
    """`target_suitable` 的 +2 等级上限不能在 ENGAGE 里把任务目标直接扔掉.

    这条闸门在 `_handle_engage` 里无条件执行（`not target_suitable -> 换下一个候选`），所以
    即便选怪评分放行了，走两步仍会被清掉 —— 2026-12-10 那场 dlvl>=3 的目标数是 0/2113，
    不是没遇到，是每遇到一次就被这里丢掉一次。
    """
    f = _make_v2_frame(
        x=32.0, y=66.0, level=3, with_nameplate=(640, 380), target_attackable=True,
        target_hp=100, target_level=6, in_follow=True, target_suitable=False,
        target_is_quest=True,
    )
    _draw_minimap_arrow(f, 0.0)
    bot = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot.setup_done = True
    res = bot.step(decode_lamp_frame(f), f, now=1.0)
    assert res.state == "ENGAGE", f"高 3 级任务怪被丢弃: {res.state} {res.reason}"
    assert "不合适" not in res.reason

    # 同样的等级但“不适配”的普通怪（精英/被 tap）必须照旧放弃
    f2 = _make_v2_frame(
        x=32.0, y=66.0, level=3, with_nameplate=(640, 380), target_attackable=True,
        target_hp=100, target_level=6, in_follow=True, target_suitable=False,
        target_is_quest=False,
    )
    _draw_minimap_arrow(f2, 0.0)
    bot2 = CleanBot(NavGraph(), mode="quest", vision_first=True, target_level=99)
    bot2.setup_done = True
    res2 = bot2.step(decode_lamp_frame(f2), f2, now=1.0)
    assert res2.state != "COMBAT"


def test_no_turn_stacking_while_the_minimap_arrow_still_shows_the_old_facing():
    """箭头延迟期间重复发转向 = 左晃右晃（2026-12-11 实测：转了 15191°，净朝向只变 1634°）.

    采集链从"发出转向"到"箭头显示新朝向"中位 0.60s / p90 1.63s，而决策每 0.22s 一次。
    旧逻辑在这 0.6s 里看到的是旧读数，判定"没转"，于是同向再发一次 —— 叠加 2~4 次后才
    在读数上看到结果，此时早已转过头，只能反向修，这就是来回摆。
    """
    from tests.test_wow_history_replay import _sample_chapel_graph, _draw_minimap_arrow

    bot = CleanBot(_sample_chapel_graph(), mode="walk", goto_xy=(35.0, 66.2))
    bot.setup_done = True

    # 20 deg off due-east: a SMALL error, so hold is short and `turn_busy_until` (hold+0.10 s)
    # does NOT serialise the taps. Big turns are protected by that busy window; small ones are
    # exactly where the stacking happened in the field.
    heading = 70.0
    now = 1.0
    lag: list[tuple[int, float]] = []
    taps: list[tuple[int, str, int]] = []
    for i in range(12):
        f = _make_v2_frame(x=31.0, y=66.2, level=2)
        _draw_minimap_arrow(f, heading)
        res = bot.step(decode_lamp_frame(f), f, now)
        for cmd in res.commands:
            if cmd.op == "key_tap" and cmd.key in ("RIGHT", "LEFT"):
                taps.append((i, cmd.key, int(cmd.hold_ms or 0)))
                sgn = 1.0 if cmd.key == "RIGHT" else -1.0
                # The arrow only shows this tap three ticks later (~0.66 s), as on the real client.
                lag.append((i + 3, sgn * 180.0 * (cmd.hold_ms or 0) / 1000.0))
        heading = (heading + sum(d for at, d in lag if at == i)) % 360.0
        now += 0.22

    early = [t for t in taps if t[0] < 3]
    assert len(early) <= 1, f"箭头还没更新就连发了 {len(early)} 次转向（会叠加过冲）: {early}"
    # And the bot must not have given up on the goal either.
    assert taps, "完全没有转向，用例没覆盖到场景"


def test_pressing_w_without_moving_is_written_into_the_passability_map():
    """客户端说速度 5.7 码/秒，实际位移 0.05 码 —— 位移才是"前面是墙"的硬证据。

    2026-12-12 13:5x：一整面土坡填满画面，彩色风险扫描却报 centre 0.01（f0017）。CV 说通、
    位移说堵，两个传感器同时骗人，于是 `pm.here` 全程 0.00，每次脱困又选中同一个被堵的朝向。
    按着 W 1.2 秒却没走 0.6 码，必须把当前世界朝向记成墙。
    """
    bot = CleanBot(NavGraph(), mode="grind")
    bot.setup_done = True
    bot.w_held = True
    now = 100.0
    bot.stuck_last_seen_at = now
    bot.stuck_anchor_pos = (32.0, 62.0)

    for _ in range(5):  # 每 tick 0.35s，身体一动不动
        _stuck_probe(bot, 32.0, 62.0, now, motion=6.0)  # 画面在流动：不是"冻结"，所以旧逻辑看不见
        now += 0.35

    assert bot.passmap.blockedness(0.0, now) >= 0.5, (
        f"按着W没位移却没记墙，blockedness={bot.passmap.blockedness(0.0, now):.2f}"
    )
    assert bot.passmap.blockedness(0.0, now) > bot.passmap.blockedness(180.0, now)


def test_real_travel_while_pressing_w_never_marks_a_wall():
    """真的在走路就不能被记成墙，否则地图会把自己走过的路封死。"""
    bot = CleanBot(NavGraph(), mode="grind")
    bot.setup_done = True
    bot.w_held = True
    now = 100.0
    bot.stuck_last_seen_at = now
    bot.stuck_anchor_pos = (32.0, 62.0)

    y = 62.0
    for _ in range(12):
        y -= 0.12  # 0.35s 走 0.7 码
        _stuck_probe(bot, 32.0, y, now, motion=6.0)
        now += 0.35

    assert bot.passmap.blockedness(0.0, now) < 0.2, "正常赶路被误记成墙"


def test_second_failed_escape_in_a_minute_backs_out_instead_of_turning_again():
    """一级脱困（只转向）失败后不该再来一次同样的转向，要直接升到"后退+放弃目标"。

    13:5x：13:54:53 / 13:55:03 / 13:55:26 三次都停在第 1 级（30°/60°/100° 转向），每次失败
    都把计时器重置，所以 89 秒里从未走到第 3 级 —— 而只有第 3 级会按 S 后退并丢掉把人拉回去
    的那个不可达目标。
    """
    from visor.games.wow_classic.experience_coach import project_visual_objective

    bot = CleanBot(NavGraph(), mode="grind")
    bot.setup_done = True
    bot.w_held = True
    now = 200.0
    bot.stuck_last_seen_at = now
    bot.stuck_anchor_pos = (32.0, 62.0)
    bot.escape_hist = [now - 12.0, now - 30.0]  # 这一分钟内已经失败过两次
    obj = project_visual_objective(
        cur_x=32.0, cur_y=62.0, cur_heading_deg=0.0, rel_deg=0.0, dist_yd=60.0,
        kind="quest_area", description="够不到的刷怪区", source="vlm", now=now,
        arrive_radius_yd=4.0,
    )
    bot.set_visual_objective(obj)

    step = None
    for _ in range(30):
        cmds = []
        step = bot._stuck_guard(
            decode_lamp_frame(_make_v2_frame(x=32.0, y=62.0, level=4)),
            0.0, None, now, cmds, bot.visual_objective, motion=0.5,
        )
        if step is not None:
            break
        now += 0.25

    assert step is not None, "两次失败后仍未脱困"
    assert step.state == "STUCK_ESCAPE"
    assert "第3级" in step.reason, step.reason
    assert any(c.op == "key_tap" and c.key == "S" for c in cmds), "第3级必须先按 S 退出来"
    assert bot.visual_objective is None, "第3级必须放弃那个把人拉回去的目标"
    assert any(e.get("event") == "goal_dropped" for e in bot.vision_events)


def test_three_strikes_with_no_damage_declares_the_target_unreachable():
    """砍 3 刀、掉 0 血、`combat` 从未为真 = 这个方向到不了那只怪，别再把 TAB 选回来。

    13:5x：38 步 ENGAGE，客户端回了 14 次"超出距离"+6 次"朝向错误"，目标血全程 100，整局
    `combat` 一次都没为真；6.5 秒超时清目标后 TAB 又把同一只递回来，三次循环 40 秒 0 伤害。
    """
    from dataclasses import replace

    bot = CleanBot(NavGraph(), mode="grind")
    bot.setup_done = True
    now = 300.0
    bot.committed_until = now + 60.0
    bot.engage_started_at = now - 1.0
    bot.engage_strikes = 3
    bot.engage_hp_seen = 100

    frame = _make_v2_frame(x=30.0, y=65.0, level=4)
    _draw_minimap_arrow(frame, 0.0)  # 朝向 = 北，也就是记墙的那个世界朝向
    snap = replace(
        decode_lamp_frame(frame),
        target_attackable=True,
        target_dead=False,
        target_suitable=True,
        target_in_follow=True,
        target_in_melee=True,
        target_hp_pct=100,
        target_level=1,
        err_range=True,
        combat=False,
    )
    step = bot._handle_engage(snap, frame, now, *frame.shape[1::-1])

    assert step.state == "SCAN", step.reason
    assert any(e.get("event") == "engage_unreachable" for e in bot.vision_events)
    assert bot.acquire_cooldown_until >= now + 3.9, "必须冷却一会儿，否则 TAB 立刻又选回同一只"
    assert bot.passmap.blockedness(0.0, now) >= 0.5, "没把这面墙记进通行记忆"


def test_a_goal_keeps_the_body_for_a_commit_window_before_an_equal_verdict_replaces_it():
    """同优先级（都是 80）的侦察结论不该立刻顶掉正在走的目标。

    每次 `road_explore` 都是 80，`>=` 让它在 89 秒里换了 3 次目标，距目标 12 → 44 → 27 → 8 码，
    身体等于原地转圈。换目标要么明显更有价值，要么等承诺窗口过去。
    """
    from visor.games.wow_classic.experience_coach import project_visual_objective

    bot = CleanBot(NavGraph(), mode="grind")
    cur = project_visual_objective(
        cur_x=31.0, cur_y=66.0, cur_heading_deg=0.0, rel_deg=0.0, dist_yd=30.0,
        kind="road_explore", description="当前目标", source="vlm", now=0.0, arrive_radius_yd=4.0,
    )
    equal = project_visual_objective(
        cur_x=31.0, cur_y=66.0, cur_heading_deg=0.0, rel_deg=0.0, dist_yd=30.0,
        kind="road_explore", description="另一个目标", source="vlm", now=0.0, arrive_radius_yd=4.0,
    )
    better = project_visual_objective(
        cur_x=31.0, cur_y=66.0, cur_heading_deg=0.0, rel_deg=0.0, dist_yd=30.0,
        kind="road_explore", description="明显更好的目标", source="vlm", now=0.0, arrive_radius_yd=4.0,
    )
    better.priority = cur.priority + 10

    bot.visual_objective = cur
    bot.last_goal_installed_at = 0.0
    bot.now = 2.0
    assert not bot._goal_may_be_replaced(equal, 2.0), "刚装上的目标被同分结论顶掉了"

    bot.now = 9.0
    assert bot._goal_may_be_replaced(equal, 9.0), "过了承诺窗口就该允许换目标"

    bot.now = 2.0
    assert bot._goal_may_be_replaced(better, 2.0), "明显更有价值的结论必须能立刻打断"
