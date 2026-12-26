"""Tests for dual WoW 1.12.1 + Classic Era 1.14.2 (Interface 11402) compatibility."""

from __future__ import annotations

from pathlib import Path
import re
from unittest.mock import Mock

from scripts.wow_leveler import install_addon
from visor.games.foreground import ForegroundGame
from visor.games.wow_classic.live import install as live_install


def test_install_addon_supports_112_and_114_classic_era_layouts(tmp_path: Path):
    # 1) 1.12 layout: WoW.exe at root -> keeps Interface: 11200
    d112 = tmp_path / "wow112"
    d112.mkdir()
    (d112 / "WoW.exe").write_bytes(b"mz")
    dst112 = install_addon(str(d112))
    assert dst112 == d112 / "Interface" / "AddOns" / "VisorField"
    assert "## Interface: 11200" in (dst112 / "VisorField.toc").read_text(encoding="utf-8")
    assert (dst112 / "VisorField.lua").is_file()

    # 2) 1.14 launcher root: _classic_era_/WowClassic.exe -> rewrites Interface: 11402
    d114 = tmp_path / "wow114"
    (d114 / "_classic_era_").mkdir(parents=True)
    (d114 / "_classic_era_" / "WowClassic.exe").write_bytes(b"mz")
    dst114 = install_addon(str(d114))
    assert dst114 == d114 / "_classic_era_" / "Interface" / "AddOns" / "VisorField"
    assert "## Interface: 11402" in (dst114 / "VisorField.toc").read_text(encoding="utf-8")
    assert "## Interface: 11402" in (dst114 / "VisorField_Vanilla.toc").read_text(encoding="utf-8")

    # 3) live.install also accepts 1.14 launcher root
    d114_live = tmp_path / "wow114_live"
    (d114_live / "_classic_era_").mkdir(parents=True)
    (d114_live / "_classic_era_" / "WowClassic.exe").write_bytes(b"mz")
    dst_live = live_install(d114_live)
    assert dst_live == d114_live / "_classic_era_" / "Interface" / "AddOns" / "VisorField"


def test_foreground_game_matches_both_wow_and_wowclassic_executables(monkeypatch):
    class _FakeUser:
        def GetForegroundWindow(self):
            return 42

        def GetAsyncKeyState(self, _vk):
            return 0

    class _FakeDesktop:
        user = _FakeUser()
        exe = "WowClassic.exe"

        def region(self, _hwnd):
            return (0, 0, 1280, 960)

        def foreground_exe(self):
            return self.exe

    monkeypatch.setattr("visor.games.foreground.MsseCapture", lambda _r: Mock(close=Mock()))
    monkeypatch.setattr("visor.games.foreground.WindowExecutor", lambda *a, **k: Mock(execute=Mock(), panic=Mock()))

    desktop = _FakeDesktop()
    g = ForegroundGame(desktop, ("WoW.exe", "WowClassic.exe"))
    try:
        assert g.active()
        desktop.exe = "WoW.exe"
        assert g.active()
        desktop.exe = "notepad.exe"
        assert not g.active()
    finally:
        g.close()


def test_visorfield_addon_dual_112_and_114_api_contracts():
    addon_dir = Path("visor/games/wow_classic/addon/VisorField")
    toc_112 = (addon_dir / "VisorField.toc").read_text(encoding="utf-8")
    toc_114 = (addon_dir / "VisorField_Vanilla.toc").read_text(encoding="utf-8")
    lua = (addon_dir / "VisorField.lua").read_text(encoding="utf-8")

    assert "## Interface: 11200" in toc_112
    assert "## Interface: 11402" in toc_114

    for token in (
        "C_Map.GetBestMapForUnit",
        "C_Map.GetPlayerMapPosition",
        "C_DeathInfo.GetCorpseMapPosition",
        "C_GossipInfo",
        "C_Container",
        "SetColorTexture",
        "SecureActionButtonTemplate",
        "InCombatLockdown",
        "GetNumSubgroupMembers",
        "UnitIsTapDenied",
        "GetSpellBookItemName",
        "nameplateShowEnemies",
        "CinderPanel",
        "CinderPanelBar",
        "CleanScreenDB",
        "SetIgnoreParentAlpha",
        "GetGossipActiveQuests",
        "GetGossipAvailableQuests",
        "UNIT_SPELLCAST_START",
        "VF.truthy",
        "VF.keepVisible",
        "VF.inRange28",
        "VF.learnedDrops",
        "IsSpellInRange",
        "VF.scanMissingBuff",
        "VF.initSecureButtons",
        "VF.refreshSecureMacros",
    ):
        assert token in lua, f"Missing 1.14 compatibility support: {token}"

    # Ensure zero solid-color :SetTexture(0/1/v) calls remain (breaks 1.14 ribbon rendering!)
    for lineno, line in enumerate(lua.splitlines(), 1):
        code = line.split("--", 1)[0]
        assert not re.search(r":SetTexture\s*\(\s*[0-9v]", code), (
            f"Raw solid-color SetTexture found at line {lineno} (must use VF.setColor for 1.14): {line}"
        )


def test_cinderflight_square_minimap_and_cinderplates_114_calibration():
    """Verify 1.14.2 CinderFlightReloaded square minimap (shifted by CinderPanel) & CinderPlates Slate bars."""
    import cv2
    import numpy as np
    from visor.games.wow_classic.indoor_slam import extract_indoor_minimap
    from visor.games.wow_classic.lamp_state import (
        detect_enemy_nameplates,
        detect_minimap_pivot,
        locate_minimap_circle,
        read_minimap_facing,
    )
    from visor.games.wow_classic.visual_obstacle import scan_indoor_minimap

    # 1) 1920x1080 outdoor sunny yellow grass (like Mulgore/Eversong) + CinderFlightReloaded 1.25x
    #    rounded-square minimap shifted down by CinderPanel to (1781, 200), half-side=106px.
    frame = np.full((1080, 1920, 3), (28, 175, 205), dtype=np.uint8)
    mm_cx, mm_cy, mm_r = 1781, 200, 106
    cv2.rectangle(frame, (mm_cx - mm_r, mm_cy - mm_r), (mm_cx + mm_r, mm_cy + mm_r), (48, 86, 118), 4)
    cv2.rectangle(frame, (mm_cx - mm_r + 3, mm_cy - mm_r + 3), (mm_cx + mm_r - 3, mm_cy + mm_r - 3), (45, 82, 56), -1)
    # Draw WoW 1.14 metallic arrow pointing ~110 deg (ESE): dark-navy pivot + neutral-white tip
    cv2.circle(frame, (mm_cx - 4, mm_cy - 1), 4, (75, 38, 30), -1)
    pts_ese = np.array([[mm_cx + 11, mm_cy + 4], [mm_cx - 1, mm_cy - 7], [mm_cx - 3, mm_cy + 6]], np.int32)
    cv2.fillConvexPoly(frame, pts_ese, (215, 215, 215))

    loc = locate_minimap_circle(frame)
    assert loc is not None
    assert abs(loc[0] - mm_cx) <= 10.0 and abs(loc[1] - mm_cy) <= 10.0
    assert abs(loc[2] - mm_r) <= 10.0, f"expected square half-side ~{mm_r}, got {loc}"
    hdg = read_minimap_facing(frame)
    assert hdg is not None and abs(((hdg - 110.0 + 180.0) % 360.0) - 180.0) <= 18.0, f"got {hdg}"
    piv = detect_minimap_pivot(frame)
    assert piv is not None and abs(piv[0] - mm_cx) <= 12.0 and abs(piv[1] - mm_cy) <= 12.0

    # Pure sunny yellow grass must yield ZERO false-positive nameplates
    assert detect_enemy_nameplates(frame) == []

    # 2) CinderPlates Slate bars (XPerl_StatusBar4 luminance ~0.63x):
    #    hostile RGB=(112,32,16), attacking RGB=(101,29,14), neutral RGB=(160,128,0) over sunny yellow grass!
    with_plates = frame.copy()
    specs = [
        (600, 420, 155, 15, (16, 32, 112)),   # hostile (XPerl_StatusBar4)
        (960, 460, 155, 15, (14, 29, 101)),   # hostile attacking (XPerl_StatusBar)
        (1250, 500, 155, 15, (0, 128, 160)),  # neutral over bright yellow grass!
    ]
    for cx, cy, bw, bh, bgr in specs:
        x0, y0 = cx - bw // 2, cy - bh // 2
        cv2.rectangle(with_plates, (x0 - 3, y0 - 3), (x0 + bw + 3, y0 + bh + 3), (12, 12, 12), -1)
        cv2.rectangle(with_plates, (x0, y0), (x0 + bw, y0 + bh), bgr, -1)

    plates = detect_enemy_nameplates(with_plates)
    assert len(plates) == 3, f"expected 3 CinderPlates bars, got {plates}"
    for cx, cy, _bw, _bh, _bgr in specs:
        assert any(abs(px - cx) <= 8 and abs(py - cy) <= 8 for px, py, _, _ in plates), (
            f"missing plate near ({cx},{cy}) in {plates}"
        )

    # 3) Indoor dark square minimap shifted to (1781, 200) -> detected by SLAM, obstacle scan & heading
    sq_in = np.full((1080, 1920, 3), (95, 110, 90), dtype=np.uint8)
    cv2.rectangle(sq_in, (mm_cx - 104, mm_cy - 104), (mm_cx + 104, mm_cy + 104), (4, 4, 4), -1)
    cv2.rectangle(sq_in, (mm_cx - 16, mm_cy - 60), (mm_cx + 16, mm_cy + 25), (108, 108, 108), -1)
    pts_n = np.array([[mm_cx, mm_cy - 9], [mm_cx - 6, mm_cy + 6], [mm_cx, mm_cy + 2], [mm_cx + 6, mm_cy + 6]], np.int32)
    cv2.fillPoly(sq_in, [pts_n], (240, 240, 240))
    loc_in = locate_minimap_circle(sq_in)
    assert loc_in is not None and abs(loc_in[0] - mm_cx) <= 10.0 and abs(loc_in[1] - mm_cy) <= 10.0
    hdg_in = read_minimap_facing(sq_in)
    assert hdg_in is not None and abs(((hdg_in - 0.0 + 180.0) % 360.0) - 180.0) <= 15.0
    assert extract_indoor_minimap(sq_in).is_indoor is True
    assert scan_indoor_minimap(sq_in).is_indoor is True


def test_114_live_run_fixes_tab_settle_dim_cinderplates_and_yellow_cliff():
    """Regressions for the 2026-12-20 16:48 Eversong 1.14.2 live run:
    1) _tab_scan_tick waits for settle (>=0.22s) in grind mode so TAB never discards valid mobs with n=0.
    2) Unselected (alpha=0.60) CinderPlates Slate neutral/hostile bars detected by dim_neutral_bars/dim_hostile_bars.
    3) Sunlit yellow sandstone cliff walls do NOT trigger fake golden quest '!'/'?' markers.
    """
    import cv2
    import numpy as np
    from visor.games.status_lamps import LampRow
    from visor.games.wow_classic.clean_bot import CleanBot
    from visor.games.wow_classic.lamp_state import (
        LampSnapshot,
        detect_quest_markers,
        dim_hostile_bars,
        dim_neutral_bars,
    )

    # 1) TAB scan timing: next_action_at >= 0.22s settle window, and pre-settle waits instead of skipping!
    bot = CleanBot(mode="grind", vision_first=True)
    row0 = LampRow(tuple([False] * 29), (100, 10), 10.0, (400, 10))
    no_tgt = LampSnapshot(
        row0=row0,
        ready=True, combat=False, hp_critical=False, need_food=False,
        hover_friendly=False, hover_corpse=False, hover_quest_enemy=False,
        hover_is_target=False, hover_suitable=False, target_dead=False,
        context_action=False, auto_interact=False, target_on_me=False,
        hover_on_me=False, need_water=False, beat=False, mode=0,
        dialog_open=False, target_attackable=False, service_panel=False,
        inventory_panel=False, object_needed=False,
        v2_ready=True, level=2, hp_pct=100, power_pct=100,
    )
    valid_tgt = LampSnapshot(
        row0=row0,
        ready=True, combat=False, hp_critical=False, need_food=False,
        hover_friendly=False, hover_corpse=False, hover_quest_enemy=False,
        hover_is_target=False, hover_suitable=False, target_dead=False,
        context_action=False, auto_interact=False, target_on_me=False,
        hover_on_me=False, need_water=False, beat=False, mode=0,
        dialog_open=False, target_attackable=True, service_panel=False,
        inventory_panel=False, object_needed=False,
        v2_ready=True, level=2, hp_pct=100, power_pct=100,
        target_hp_pct=100, target_level=2, target_suitable=True,
        target_in_melee=False, target_in_follow=True,
    )
    bot._start_tab_scan(100.0, "贴脸怪")
    s1 = bot._tab_scan_tick(no_tgt, 100.0, 1920, 1080)
    assert s1.state == "SCAN" and bot.tab_scan_tries == 1
    assert bot.next_action_at - 100.0 >= 0.22, "next_action_at must meet >=0.22s settle window"
    # Even if ticked early (dt=0.19s < 0.22s), must wait instead of firing TAB #2 and dropping candidate!
    s_early = bot._tab_scan_tick(valid_tgt, 100.19, 1920, 1080)
    assert s_early.state == "SCAN" and bot.tab_scan_tries == 1 and "等待" in s_early.reason
    # Once settled at >=0.24s, candidate MUST be recorded into tab_scan_seen!
    _ = bot._tab_scan_tick(valid_tgt, 100.24, 1920, 1080)
    assert len(bot.tab_scan_seen) == 1 and bot.tab_scan_seen[0]["ok"] is True

    # 2) Unselected CinderPlates Slate neutral (R=126, G=88, B=22) & hostile (R=82, G=24, B=14) bars
    f_cp = np.full((1080, 1920, 3), (38, 66, 52), dtype=np.uint8)
    # Neutral unselected bar (150x14) with 3px dark border
    cv2.rectangle(f_cp, (522, 407), (678, 427), (12, 12, 12), -1)
    cv2.rectangle(f_cp, (525, 410), (675, 424), (22, 88, 126), -1)
    # Hostile unselected bar (150x14) with 3px dark border
    cv2.rectangle(f_cp, (922, 447), (1078, 467), (12, 12, 12), -1)
    cv2.rectangle(f_cp, (925, 450), (1075, 464), (14, 24, 82), -1)
    assert len(dim_neutral_bars(f_cp, [])) == 1
    assert len(dim_hostile_bars(f_cp, [])) == 1

    # 3) Sunlit Eversong yellow-ochre sandstone cliff texture must produce 0 fake quest markers
    cliff = np.full((720, 1280, 3), (45, 118, 152), dtype=np.uint8)
    # Add realistic bright ochre rock flecks (H~20, V~195) separated by dark rock cracks
    for x in (320, 480, 640, 780):
        cv2.rectangle(cliff, (x, 200), (x + 10, 230), (35, 158, 205), -1)
        cv2.rectangle(cliff, (x, 236), (x + 10, 244), (35, 158, 205), -1)
    assert detect_quest_markers(cliff) == []

    # 4) Unmapped custom-server drop quest (objective phase, field_type=None, Lv2 starter zone
    #    with 2 passive neutral mobs visible) allows opportunistic kills after 8s instead of skipping 30 mobs.
    bot_q = CleanBot(mode="quest", vision_first=True)
    bot_q.quest_phase = "objective"
    bot_q.field_type = None
    bot_q.unmapped_key = (34528, 125, 5)
    bot_q.unmapped_since = 100.0
    bot_q.tick_plates = [
        {"cx": 666, "cy": 417, "bw": 150, "bh": 14, "near": 0.55, "err": -12.0, "dim": True},
        {"cx": 787, "cy": 424, "bw": 150, "bh": 14, "near": 0.55, "err": -6.0, "dim": True},
    ]
    cand_lv2 = {
        "quest": False, "melee": False, "follow": True, "pull": True,
        "dlvl": 0, "lvl": 2, "thp": 100, "on_me": False, "suit": True, "ok": True,
    }
    ok_allow, why_allow = bot_q._allow_candidate(cand_lv2, valid_tgt, 110.0)
    assert ok_allow is True and "顺路" in why_allow

    # 5) Depth 3D wide-open meadow consensus relieves high-texture 2D Eversong false WALL/CLIFF
    #    (even when 2D need_backstep=True), while real Depth 3D walls remain strictly blocked.
    from visor.games.wow_classic.visual_depth import Depth3DScan
    from visor.games.wow_classic.visual_fusion import fuse_visual_corridor
    from visor.games.wow_classic.visual_obstacle import VisualCorridorScan

    ev_cv = VisualCorridorScan(
        valid=True,
        sector_risks=(0.90, 0.90, 0.93, 0.92, 1.00, 0.95, 0.82, 0.13, 0.15),
        center_risk=1.00,
        left_risk=0.92,
        right_risk=0.63,
        center_blocked=True,
        dead_end=False,
        best_sector=7,
        best_steer_deg=33.0,
        best_sector_risk=0.13,
        elapsed_ms=3.0,
        sector_cues=("CLIFF", "CLIFF", "WALL", "CLIFF", "WALL", "WALL", "WALL", "OPEN", "OPEN"),
        blocked_cue="WALL",
        need_backstep=True,
    )
    open_depth = Depth3DScan(
        valid=True,
        sector_risks=(0.0, 0.0, 0.0, 0.0, 0.0, 0.38, 0.35, 0.15, 0.18),
        sector_closeness=(0.04, 0.04, 0.11, 0.17, 0.21, 0.39, 0.48, 0.0, 0.0),
        center_risk=0.0,
        left_risk=0.0,
        right_risk=0.29,
        center_blocked=False,
        dead_end=False,
        dropoff_ahead=False,
        open_valley_deg=0.0,
        slope_steepness=0.0,
        best_steer_deg=0.0,
        elapsed_ms=20.0,
    )
    fused_open = fuse_visual_corridor(ev_cv, depth=open_depth)
    assert fused_open.center_blocked is False and fused_open.center_risk <= 0.40

    wall_depth = Depth3DScan(
        valid=True,
        sector_risks=(0.92, 0.94, 0.94, 0.94, 0.94, 0.94, 0.90, 0.85, 0.85),
        sector_closeness=(0.55, 0.55, 0.56, 0.58, 0.62, 0.58, 0.52, 0.0, 0.0),
        center_risk=0.94,
        left_risk=0.94,
        right_risk=0.90,
        center_blocked=True,
        dead_end=True,
        dropoff_ahead=False,
        open_valley_deg=0.0,
        slope_steepness=0.0,
        best_steer_deg=0.0,
        elapsed_ms=20.0,
    )
    fused_wall = fuse_visual_corridor(ev_cv, depth=wall_depth)
    assert fused_wall.center_blocked is True and fused_wall.center_risk >= 0.90


def test_114_loot_cinderquest_range_tier_and_permanent_buffs():
    """Verify all 4 fixes from the 2026-12-20 18:39 live 1.14.2 session:
    1) Fast 1080p loot sparkle detector + auto_loot plain right-click + post-kill TAB grace
    2) CinderQuest pin scanning (npcId + auto guide_x/guide_y) + dynamic guide refresh
    3) target_range_tier (0..3) telemetry decoding, candidate scoring, and 6-10 yd engage walk-in
    4) Permanent self-buff monitoring (mode 12/13 -> CommandCell.BUFF / COMBAT_BUFF)
    """
    import time
    import cv2
    import numpy as np
    from visor.games.status_lamps import LampRow
    from visor.games.wow_classic.clean_bot import CleanBot
    from visor.games.wow_classic.lamp_state import (
        CommandCell,
        LampSnapshot,
        _snapshot_from_rows,
    )
    from visor.games.wow_classic.visual_obstacle import detect_loot_sparkle_clusters

    # 0) VisorField.lua contains CinderQuest, range tier, and permanent buff hooks
    lua = (
        Path(__file__).resolve().parents[1]
        / "visor" / "games" / "wow_classic" / "addon" / "VisorField" / "VisorField.lua"
    ).read_text(encoding="utf-8")
    for token in (
        "VF.scanCinderQuest",
        "VF.cqNpcIds",
        "VF.npcIdFromGUID",
        "VF.targetRangeTier",
        "VF.classBuffGroups",
        "VF.buffRemaining",
        "VF.scanMissingBuff",
        "protectedCells = {6, 9, 10",
        "engClass ~= \"PALADIN\"",
    ):
        assert token in lua, f"Missing {token} in VisorField.lua"

    # 1) Loot: 1080p high-glint frame finishes in <350ms (was 6,700-9,500ms!)
    rng = np.random.default_rng(7)
    glint_frame = np.full((1080, 1920, 3), 65, dtype=np.uint8)
    ys = rng.integers(380, 770, 3000)
    xs = rng.integers(360, 1320, 3000)
    glint_frame[ys, xs] = [185, 240, 255]
    t0 = time.perf_counter()
    _ = detect_loot_sparkle_clusters(glint_frame)
    assert (time.perf_counter() - t0) < 0.35

    # 2) Telemetry decoding: maintenance magic 184..191 -> target_range_tier & auto_loot,
    #    and Row 0 composite modes 12 (need_buff) & 13 (need_combat_buff).
    def _num_bits(val: int, n: int) -> tuple[bool, ...]:
        return tuple(bool((val >> i) & 1) for i in range(n))

    def _r0_with_mode(mode_flags: tuple[int, ...]) -> LampRow:
        bits = [False] * 29
        bits[0] = True  # ready
        for idx in mode_flags:
            bits[idx - 1] = True
        return LampRow(tuple(bits), (640, 12), 10.0, (940, 12))

    # tier=2 (<=10 yd), auto_loot=True => magic = 184 + 2*2 + 1 = 189
    maint_189 = LampRow(_num_bits(189, 8) + (False,) * 8, (640, 100), 10.0, None)
    snap_buff = _snapshot_from_rows(
        _r0_with_mode((20, 21)), None, None, None, None, None, None, None, None, None, None,
        maint_189, None, None,
    )
    assert snap_buff.mode == 12 and snap_buff.need_buff is True and snap_buff.need_combat_buff is False
    assert snap_buff.target_range_tier == 2 and snap_buff.auto_loot is True

    # tier=3 (<=5 yd melee), auto_loot=False => magic = 184 + 3*2 + 0 = 190
    maint_190 = LampRow(_num_bits(190, 8) + (False,) * 8, (640, 100), 10.0, None)
    snap_cbuff = _snapshot_from_rows(
        _r0_with_mode((20, 22)), None, None, None, None, None, None, None, None, None, None,
        maint_190, None, None,
    )
    assert snap_cbuff.mode == 13 and snap_cbuff.need_combat_buff is True and snap_cbuff.need_buff is False
    assert snap_cbuff.target_range_tier == 3 and snap_cbuff.auto_loot is False

    # 3) auto_loot=True uses plain Right-Click (no SHIFT inversion); auto_loot=False uses Shift+Right-Click
    r0 = LampRow(tuple([True] + [False] * 28), (640, 12), 10.0, (940, 12))
    bot_loot = CleanBot(mode="quest", vision_first=True)
    bot_loot.loot_cursor = (800, 600)
    bot_loot.loot_move_at = 99.0
    bot_loot.loot_until = 104.0
    s_auto = LampSnapshot(
        row0=r0, ready=True, combat=False, hp_critical=False, need_food=False,
        hover_friendly=False, hover_corpse=True, hover_quest_enemy=False,
        hover_is_target=False, hover_suitable=False, target_dead=False,
        context_action=False, auto_interact=True, target_on_me=False,
        hover_on_me=False, need_water=False, beat=True, mode=0,
        dialog_open=False, target_attackable=False, service_panel=False,
        inventory_panel=False, object_needed=False, auto_loot=True,
    )
    step_auto = bot_loot._handle_loot(s_auto, 100.0, 1920, 1080, frame=None)
    assert [c.op for c in step_auto.commands] == ["mouse_click"]
    assert step_auto.commands[0].button == "right"

    bot_loot2 = CleanBot(mode="quest", vision_first=True)
    bot_loot2.loot_cursor = (800, 600)
    bot_loot2.loot_move_at = 99.0
    bot_loot2.loot_until = 104.0
    s_manual = LampSnapshot(
        row0=r0, ready=True, combat=False, hp_critical=False, need_food=False,
        hover_friendly=False, hover_corpse=True, hover_quest_enemy=False,
        hover_is_target=False, hover_suitable=False, target_dead=False,
        context_action=False, auto_interact=True, target_on_me=False,
        hover_on_me=False, need_water=False, beat=True, mode=0,
        dialog_open=False, target_attackable=False, service_panel=False,
        inventory_panel=False, object_needed=False, auto_loot=False,
    )
    step_manual = bot_loot2._handle_loot(s_manual, 100.0, 1920, 1080, frame=None)
    assert [c.op for c in step_manual.commands] == ["key_down", "mouse_click", "key_up"]

    # 4) Range-tier ranking: tier 2 (<=10 yd) clearly beats tier 1 (11..28 yd), and tier 0 (>28 yd) is rejected
    bot_r = CleanBot(mode="grind", vision_first=True)
    base_kw = dict(
        row0=r0, ready=True, combat=False, hp_critical=False, need_food=False,
        hover_friendly=False, hover_corpse=False, hover_quest_enemy=False,
        hover_is_target=False, hover_suitable=False, target_dead=False,
        context_action=False, auto_interact=True, target_on_me=False,
        hover_on_me=False, need_water=False, beat=True, mode=0,
        dialog_open=False, target_attackable=True, service_panel=False,
        inventory_panel=False, object_needed=False,
        v2_ready=True, level=2, hp_pct=100, power_pct=100,
        target_hp_pct=100, target_level=2, target_suitable=True,
    )
    dim_only = [{"cx": 960, "cy": 420, "bw": 150, "bh": 14, "near": 0.70, "err": 0.0, "dim": True}]
    c_t2 = bot_r._cand_from_snap(
        LampSnapshot(**base_kw, target_in_melee=True, target_in_follow=True, target_range_tier=2),
        100.0, dim_only,
    )
    c_t1 = bot_r._cand_from_snap(
        LampSnapshot(**base_kw, target_in_melee=False, target_in_follow=True, target_range_tier=1),
        100.0, dim_only,
    )
    c_t0 = bot_r._cand_from_snap(
        LampSnapshot(**base_kw, target_in_melee=False, target_in_follow=False, target_range_tier=0),
        100.0, dim_only,
    )
    assert c_t2 is not None and c_t1 is not None and c_t0 is not None
    assert c_t2["ok"] is True and c_t1["ok"] is True and c_t0["ok"] is False
    assert c_t2["score"] < c_t1["score"] - 20.0

    # 5) Out-of-combat buff (mode=12) clicks CommandCell.BUFF (6), in-combat buff (mode=13) clicks COMBAT_BUFF (9)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    bot_b = CleanBot(mode="quest", vision_first=True)
    bot_b.setup_done = True
    snap_need_b = LampSnapshot(**{**base_kw, "target_attackable": False, "mode": 12, "need_buff": True})
    st_b = bot_b.step(snap_need_b, blank, now=100.0)
    assert st_b.state == "BUFF"
    assert any(c.op == "mouse_click" and c.x == r0.cell(CommandCell.BUFF)[0] for c in st_b.commands)

    snap_need_cb = LampSnapshot(
        **{**base_kw, "combat": True, "mode": 13, "need_combat_buff": True, "target_in_melee": True}
    )
    st_cb = bot_b.step(snap_need_cb, blank, now=105.0)
    assert st_cb.state == "COMBAT" and "Buff" in st_cb.reason
    assert any(c.op == "mouse_click" and c.x == r0.cell(CommandCell.COMBAT_BUFF)[0] for c in st_cb.commands)

    # 6) Direct-to-killed-mob looting: sunlit yellow-brown grass produces 0 fake sparkles,
    #    and tracking a killed mob's bright combat nameplate puts its exact body as Probe #1!
    eversong_grass = np.full((1080, 1920, 3), (22, 72, 85), dtype=np.uint8)
    for gx, gy in ((420, 600), (432, 608), (540, 595), (552, 602)):
        cv2.circle(eversong_grass, (gx, gy), 3, (35, 165, 195), -1)  # low-B yellow grass tips
    assert detect_loot_sparkle_clusters(eversong_grass) == []

    bot_direct = CleanBot(mode="quest", vision_first=True)
    bot_direct.combat_kill_screen_xy = (835, 610)
    bot_direct.combat_kill_screen_hdg = 90.0
    bot_direct.combat_kill_screen_pos = (50.7, 82.64)
    bot_direct.combat_kill_screen_at = 99.0
    bot_direct.est_heading = 90.0
    pts = bot_direct._loot_probe_points(eversong_grass, 1920, 1080, snap=s_auto, now=100.0)
    assert pts[0] == (835, 610), f"Probe #1 must jump directly to killed mob body, got {pts[0]}"
    # Probes #1..#5 stay tightly clustered within +-60px of the killed mob (no wide sweeping!)
    for px, py in pts[:5]:
        assert abs(px - 835) <= 60 and abs(py - 610) <= 50, f"Tight micro-cross broken: {(px, py)}"

    # 7) Round 6 regressions (20261220-202851-516665 live run):
    #    - Drained combat-green bar right-shifts true_cx onto the boar torso and uses cy + 0.098*h
    #    - Distant hillside yellow lynx (y=245) NEVER overwrites a locked combat_green target
    #    - Left-side corpse loot sparkles (x=20%) ARE detected while grass stays silent
    #    - Full bags (free_bag_slots=0) warn clearly while still attempting stackable quest loot
    bot_lock = CleanBot(mode="quest", vision_first=True)
    bot_lock.setup_done = True
    bot_lock.tick_in_combat = True
    # Frame 1: active boar with depleted combat-green bar at (635, 502), w=36, h=10 (thp=20%)
    f_cbt = np.full((1080, 1920, 3), (30, 55, 45), dtype=np.uint8)
    cv2.rectangle(f_cbt, (615, 495), (655, 509), (10, 10, 10), -1)  # dark border
    cv2.rectangle(f_cbt, (617, 497), (653, 507), (25, 220, 35), -1)  # bright combat-green sliver
    # Distant neutral yellow lynx high on the hillside at (1084, 245)
    cv2.rectangle(f_cbt, (1010, 238), (1158, 252), (10, 10, 10), -1)
    cv2.rectangle(f_cbt, (1012, 240), (1156, 250), (12, 185, 225), -1)
    snap_cbt = LampSnapshot(
        **{
            **base_kw,
            "combat": True,
            "target_in_melee": True,
            "target_on_me": True,
            "target_hp_pct": 20,
            "mode": 6,
            "x": 50.7,
            "y": 88.03,
            "has_coords": True,
        }
    )
    bot_lock._handle_combat(snap_cbt, f_cbt, now=100.0, w=1920, h=1080)
    assert bot_lock.combat_kill_screen_kind == "combat_green"
    assert bot_lock.combat_kill_screen_xy is not None
    kx, ky = bot_lock.combat_kill_screen_xy
    # Drained bar left-edge ~617 + 0.5*full_w (~84) -> ~701; cy=502 -> body_y ~ 591 (+0.082h)
    assert 675 <= kx <= 730, f"Drained green bar should right-shift to boar center, got {kx}"
    assert 580 <= ky <= 605, f"Boar body_y should sit near cy+0.082h (~591), got {ky}"

    # Frame 2 (0.4s before death): green sliver vanishes, leaving ONLY the distant yellow lynx at y=245
    f_cbt2 = np.full((1080, 1920, 3), (30, 55, 45), dtype=np.uint8)
    cv2.rectangle(f_cbt2, (1010, 238), (1158, 252), (10, 10, 10), -1)
    cv2.rectangle(f_cbt2, (1012, 240), (1156, 250), (12, 185, 225), -1)
    bot_lock._handle_combat(snap_cbt, f_cbt2, now=100.5, w=1920, h=1080)
    assert bot_lock.combat_kill_screen_xy == (kx, ky), "Distant yellow bystander must NOT overwrite combat_green kill spot"

    # Left-side corpse sparkle at x=20% (384, 680) must be detected on 1920x1080
    left_sparkle = eversong_grass.copy()
    for dx, dy in ((0, 0), (12, 8), (-10, 6), (5, -10)):
        cv2.circle(left_sparkle, (384 + dx, 680 + dy), 3, (170, 220, 245), -1)
    left_cands = detect_loot_sparkle_clusters(left_sparkle)
    assert left_cands and abs(left_cands[0][0] - 384) <= 25 and abs(left_cands[0][1] - 680) <= 25

    # Full-bag warning on loot click (free_bag_slots == 0)
    bot_full = CleanBot(mode="quest", vision_first=True)
    bot_full.loot_cursor = (700, 608)
    bot_full.loot_move_at = 99.0
    bot_full.loot_until = 104.0
    s_full = LampSnapshot(
        row0=r0, ready=True, combat=False, hp_critical=False, need_food=False,
        hover_friendly=False, hover_corpse=True, hover_quest_enemy=False,
        hover_is_target=False, hover_suitable=False, target_dead=False,
        context_action=False, auto_interact=True, target_on_me=False,
        hover_on_me=False, need_water=False, beat=True, mode=0,
        dialog_open=False, target_attackable=False, service_panel=False,
        inventory_panel=False, object_needed=False, auto_loot=True, free_bag_slots=0,
    )
    step_full = bot_full._handle_loot(s_full, 100.0, 1920, 1080, frame=None)
    assert [c.op for c in step_full.commands] == ["mouse_click"]
    assert "背包已满0空位" in step_full.reason
    assert any(ev.get("event") == "bag_full_loot_warning" for ev in bot_full.vision_events)

    # VisorField.lua filters already-looted empty corpses via CanLootUnit + 1.12 skinnable guard
    lua_src = (Path(__file__).resolve().parents[1] / "visor" / "games" / "wow_classic" / "addon" / "VisorField" / "VisorField.lua").read_text(encoding="utf-8")
    assert "VF.corpseHasLoot" in lua_src and "CanLootUnit" in lua_src and "可剥皮" in lua_src

    # 8) Round 7 pure-screenshot regressions (ZERO Windows cursor APIs!):
    #    - Pure-OpenCV floating pale yellow-green-gold loot glow orb (BGR ~(72,147,143)) is detected
    #      at Rank #1 and shifted onto the corpse underneath, while player center hair/sword is masked
    #    - Temporal twinkle boost (prev_frame vs frame) lifts a live twinkling sparkle above static glow
    #    - Stale-hover race guard holds cursor on Probe #1 until >=140ms AFTER mouse_move executed
    orb_frame = np.full((1080, 1920, 3), (25, 65, 55), dtype=np.uint8)
    # Distractor: bright shiny silver sword/hair on the player avatar right at screen center (960, 540)
    cv2.circle(orb_frame, (960, 520), 10, (190, 210, 215), -1)
    # Real floating pale yellow-green-gold loot sparkle orb (soft outer halo + bright core, matching live 1.14.2)
    cv2.circle(orb_frame, (1100, 590), 6, (72, 147, 143), -1)
    cv2.circle(orb_frame, (1100, 590), 3, (92, 178, 172), -1)
    orb_cands = detect_loot_sparkle_clusters(orb_frame)
    assert orb_cands, "Pure-OpenCV detector must find pale yellow-green-gold loot glow orb"
    ox, oy, _osc = orb_cands[0]
    assert abs(ox - 1100) <= 18 and 595 <= oy <= 620, f"Loot orb must rank #1 and bias onto corpse below, got {(ox, oy)}"

    # Temporal twinkle boost: identical static orb on the left vs freshly appeared twinkling orb on the right
    prev_f = np.full((1080, 1920, 3), (25, 65, 55), dtype=np.uint8)
    cv2.circle(prev_f, (700, 600), 6, (72, 147, 143), -1)
    cv2.circle(prev_f, (700, 600), 3, (92, 178, 172), -1)  # static in both frames
    curr_f = prev_f.copy()
    cv2.circle(curr_f, (1120, 600), 6, (72, 147, 143), -1)
    cv2.circle(curr_f, (1120, 600), 3, (92, 178, 172), -1)  # freshly twinkled in curr_f
    tw_cands = detect_loot_sparkle_clusters(curr_f, prev_frame=prev_f)
    assert tw_cands and abs(tw_cands[0][0] - 1120) <= 18, f"Twinkling orb must outrank static orb, got {tw_cands}"

    # Pure-screenshot stale-hover race test: Probe #1 stays parked at 90ms post-emit, clicks P1 at 160ms
    bot_race = CleanBot(mode="quest", vision_first=True)
    bot_race.combat_kill_screen_xy = (894, 591)
    bot_race.combat_kill_screen_at = 99.5
    bot_race.loot_until = 104.0
    s_no_hover = LampSnapshot(**{**base_kw, "target_attackable": False, "hover_corpse": False, "auto_loot": True})
    s_yes_hover = LampSnapshot(**{**base_kw, "target_attackable": False, "hover_corpse": True, "auto_loot": True})
    st1 = bot_race._handle_loot(s_no_hover, 100.0, 1920, 1080, frame=None)
    assert len(st1.commands) == 1 and st1.commands[0].op == "mouse_move"
    assert (st1.commands[0].x, st1.commands[0].y) == (894, 591)
    # Simulate 200ms grab+decode+decision latency: mouse_move physically finished at 100.20s
    bot_race.on_loot_mouse_moved(100.20)
    # 90ms after emit (100.29): screenshot not fresh yet -> MUST WAIT ON P1, NOT MOVE TO P2!
    st2 = bot_race._handle_loot(s_no_hover, 100.29, 1920, 1080, frame=None)
    assert st2.commands == [] and "等待悬停" in st2.reason and bot_race.loot_cursor == (894, 591)
    # 160ms after emit (100.36): fresh hover_corpse=True arrives -> right-clicks P1 (894, 591)!
    st3 = bot_race._handle_loot(s_yes_hover, 100.36, 1920, 1080, frame=None)
    assert any(c.op == "mouse_click" and c.button == "right" and (c.x, c.y) == (894, 591) for c in st3.commands)

    # Confirm zero Windows OS cursor inspection APIs exist anywhere in wow_classic/ or wow_bot.py
    assert not (Path(__file__).resolve().parents[1] / "visor" / "games" / "wow_classic" / "loot_cursor.py").exists()
    wb_src = (Path(__file__).resolve().parents[1] / "scripts" / "wow_bot.py").read_text(encoding="utf-8")
    assert "GetCursorInfo" not in wb_src and "WindowsCursorProbe" not in wb_src
