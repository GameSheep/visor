"""End-to-end Historical Digital Twin soak test (Lv 1 inside Chapel -> Lv 10 in Brill).

Exercises the ENTIRE pure-visual, zero-memory pipeline continuously inside
HistoricalTirisfalWorld (reconstructed from logs/wow-leveler.jsonl S01..S14):
- Indoor pure-black minimap white-dart navigation out of & back into Deathknell Chapel
- Multi-NPC golden '!'/'?' quest pickup & turn-in with 0 clicks on unmarked NPCs
- Orange street lantern & bottom tutorial [!] rejection under JPEG USB capture degradation
- Level-1 jump-hop over chapel stair curb + Level-2 online wall learning (bookshelf/tree)
- Red hostile & yellow neutral nameplates, melee hitbox overlap backstep, Lv12 mob filtering
- Death -> Deathknell Graveyard (31.09, 64.88) -> GetCorpseMapPosition() corpse run + rest
- Bag full + red durability -> proactive vendor trip -> auto-repair + sell grey trash
- Online self-calibration of real client turn speed (145 deg/s vs default 180 deg/s)
"""

from __future__ import annotations

from pathlib import Path

from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.local_map import LocalOccupancyGrid
from visor.games.wow_classic.nav_graph import NavGraph
from visor.games.wow_classic.virtual_world import HistoricalTirisfalWorld

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_virtual_digital_twin_full_lv1_to_lv10_soak_under_usb_degradation():
    g = NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json")
    grid = LocalOccupancyGrid(zone_hash=32560)
    bot = CleanBot(g, grid=grid, mode="quest", target_level=10)

    world = HistoricalTirisfalWorld(
        start_xy=(30.98, 66.15),
        start_heading=270.0,
        start_level=1,
        client_turn_dps=145.0,
        force_death_at_kills=3,
        force_vendor_at_kills=5,
        xp_per_kill=85,
        camera_degrade=True,
        chaos_mode=True,
    )
    rep = world.run(bot, max_steps=3600, dt=0.14)

    assert rep.reached_goal, f"Did not reach Lv 10 in soak: {rep}"
    assert rep.end_level == 10
    assert rep.quests_accepted >= 4, f"Expected all 4 '!' quests accepted: {rep}"
    assert rep.quests_turned_in >= 2, f"Expected quests turned in back inside chapel: {rep}"
    assert rep.kills >= 6
    assert rep.corpse_runs_completed == 1, f"Expected graveyard corpse run completed: {rep}"
    assert rep.vendor_trips_completed >= 1, f"Expected proactive vendor repair/sell completed: {rep}"
    assert rep.stray_popups_cleared >= 1, f"Expected stray StaticPopup1/WorldMap cleared via ESC: {rep}"
    assert rep.minimap_tooltips_cleared >= 1, f"Expected 4:23 PM minimap tooltip cleared by cursor park: {rep}"
    assert rep.unmarked_npc_hovers == 0 and rep.unmarked_npc_clicks == 0, f"Touched unmarked NPC: {rep}"
    assert rep.wall_hops >= 1, f"Expected Level-1 jump-hop over low curb: {rep}"
    assert rep.final_turn_rate_dps < 168.0, f"Turn rate failed to self-calibrate toward 145: {rep}"


def test_return_from_dec7_fence_run_to_saltain_with_other_quest_givers_visible():
    from visor.games.wow_classic.lamp_state import decode_lamp_frame

    world = HistoricalTirisfalWorld(start_xy=(28.94, 68.30), start_level=3,
                                    force_death_at_kills=None, force_vendor_at_kills=None)
    world.quests = 3
    world.any_quest_complete = True
    world.ready_quest_code = 4
    next(npc for npc in world.npcs if npc.name == "Saltain").turnin_ready = True
    bot = CleanBot(NavGraph.load(REPO_ROOT / "profiles/wow-map/tirisfal.json"), mode="quest")
    dt = 0.18
    for step in range(500):
        now = 1.0 + step * dt
        frame = world.render_frame(now)
        snap = decode_lamp_frame(frame)
        result = bot.step(snap, frame, now)
        for event in bot.outcome_events:
            if event["event"] == "quest_reward":
                assert event["matched"] and event["quest_code"] == 4
                assert event["npc"] == "npc_saltain" and event["elapsed_s"] > 0
                assert world.report.quests_turned_in == 1
                return
        world.apply_commands(result.commands, snap, now)
        world.tick_physics(dt, now)
    raise AssertionError(f"Delivery timed out at {(world.x, world.y)}: {result.reason}")
