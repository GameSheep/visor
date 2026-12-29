"""Historical Digital Twin simulator for WoW 1.12 Tirisfal Glades (Deathknell -> Brill).

Reconstructs the exact real-machine failure conditions observed in logs/wow-leveler.jsonl
(S01..S14) and .scratch/ screenshots so CleanBot can be stress-tested end-to-end without
a live WoW client:
- Solid Chapel walls (East doorway only) + indoor pure-black minimap (white dart, 0 blue px)
- Low chapel-stair threshold requiring Level-1 jump-hop (SPACE)
- Bookshelf 3-sided house (32.48, 65.08), courtyard fence, trees/pillars
- Multiple golden '!' / '?' quest NPCs standing side-by-side + unmarked town NPCs + lanterns
- Red hostile & yellow neutral nameplates, mob behind fence, melee hitbox overlap (err_facing),
  far/high-level unsuitable mobs, looting, bag-full + red durability vendor trip
- Forced death -> graveyard ghost spawn (31.09, 64.88) -> GetCorpseMapPosition() corpse run
- Realistic non-default client turn speed (e.g. 145 deg/s) + 12-bit map quantization
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Callable

import cv2
import numpy as np

from tests.test_wow_leveler import _encode_bits, _paint_row
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.lamp_state import (
    CommandCell,
    _indoor_arrow_template,
    decode_lamp_frame,
)
from visor.games.wow_classic.tirisfal_route import (
    TIRISFAL_YARDS_PER_UNIT,
    angle_diff_deg,
    bearing_yards_deg,
    dist_yards,
)


@dataclass
class VirtualNPC:
    name: str
    x: float
    y: float
    kind: str  # "quest" | "plain" | "vendor"
    available_quests: int = 0
    turnin_ready: bool = False
    useless_gossip: bool = False  # simulates grey '?' or non-quest dialog (mode=3)


@dataclass
class VirtualMob:
    mob_id: int
    x: float
    y: float
    level: int
    neutral: bool = False
    overlap_bug: bool = False  # triggers repeated err_facing until player backsteps 'S'
    behind_fence: bool = False  # blocks Click-to-Move approach
    hp: int = 100
    alive: bool = True
    respawn_at: float = 0.0
    in_combat: bool = False
    facing_errs_left: int = 0
    quest_key: int = 0


@dataclass
class SoakReport:
    steps: int = 0
    sim_seconds: float = 0.0
    start_level: int = 1
    end_level: int = 1
    quests_accepted: int = 0
    quests_turned_in: int = 0
    kills: int = 0
    deaths: int = 0
    corpse_runs_completed: int = 0
    vendor_trips_completed: int = 0
    unmarked_npc_hovers: int = 0
    unmarked_npc_clicks: int = 0
    wall_hops: int = 0
    wall_learns: int = 0
    deep_unsticks: int = 0
    stray_popups_cleared: int = 0
    minimap_tooltips_cleared: int = 0
    final_turn_rate_dps: float = 180.0
    reached_goal: bool = False
    state_counts: dict[str, int] = field(default_factory=dict)


class HistoricalTirisfalWorld:
    """Closed-loop 2D+visual digital twin rendering real VisorField rows, minimap, nameplates & '!/?'."""

    def __init__(
        self,
        *,
        start_xy: tuple[float, float] = (30.84, 66.20),
        start_heading: float = 270.0,
        start_level: int = 1,
        client_turn_dps: float = 145.0,
        force_death_at_kills: int | None = 3,
        force_vendor_at_kills: int | None = 5,
        xp_per_kill: int = 55,
        camera_degrade: bool = False,
        chaos_mode: bool = False,
    ) -> None:
        self.x, self.y = start_xy
        self.heading = start_heading % 360.0
        self.level = start_level
        self.xp_pct = 0
        self.hp_pct = 100
        self.client_turn_dps = client_turn_dps
        self.force_death_at_kills = force_death_at_kills
        self.force_vendor_at_kills = force_vendor_at_kills
        self.xp_per_kill = xp_per_kill
        self.camera_degrade = camera_degrade
        self.chaos_mode = chaos_mode
        self.stray_popup = False
        self.minimap_tooltip_cover = False

        self.dead = False
        self.ghost = False
        self.corpse_x = 0.0
        self.corpse_y = 0.0
        self.forced_death_done = False

        self.free_bag_slots = 12
        self.has_grey_trash = False
        self.low_durability = False
        self.forced_vendor_done = False
        self.service_panel = False

        self.quests = 0
        self.mission_code = 0
        self.strike_seq = 0
        self.ready_quest_code = 0
        self.reward_code = 0
        self.reward_npc = 0
        self.quest_kills = 0
        self.any_quest_complete = False
        self.dialog_mode = 0  # 0=none, 1=loot, 2=quest, 3=useless gossip
        self.active_npc: VirtualNPC | None = None
        self.loot_corpse_xy: tuple[float, float] | None = None

        self.target: VirtualMob | None = None
        self.err_facing = False
        self.err_range = False
        self.err_los = False
        self.w_down = False
        self.jump_air_until = 0.0
        self.ctm_target: tuple[float, float, str, object] | None = None  # (tx, ty, kind, obj)
        self.cursor = (640, 140)
        self.beat = False

        # Historical Deathknell -> Brill NPCs (mix of quest givers, plain NPCs, and vendors)
        self.npcs: list[VirtualNPC] = [
            VirtualNPC("Sarvis", 30.84, 66.20, "quest", available_quests=1),
            VirtualNPC("Elreth", 30.86, 66.05, "quest", available_quests=1),
            VirtualNPC("TrainerA", 30.92, 66.35, "plain"),
            VirtualNPC("TrainerB", 31.05, 66.02, "plain"),
            VirtualNPC("Saltain", 31.70, 65.65, "quest", available_quests=1),
            VirtualNPC("Arren", 32.15, 66.05, "quest", available_quests=1),
            VirtualNPC("GuardPlain", 31.95, 66.22, "plain"),
            VirtualNPC("VendorDK", 32.30, 65.60, "vendor"),
            VirtualNPC("VendorBrill", 60.60, 52.30, "vendor"),
        ]

        # Populate mobs along Tirisfal grind bands (Lv1-10)
        self.mobs: list[VirtualMob] = self._spawn_mobs()
        self.report = SoakReport(start_level=start_level, end_level=start_level)

    def _spawn_mobs(self) -> list[VirtualMob]:
        specs = [
            # North Deathknell zombies & skeletons (Lv1-3)
            (32.15, 63.70, 1, False, True, False),   # overlap_bug=True!
            (32.35, 63.10, 2, True, False, False),   # neutral duskbat
            (32.75, 62.45, 2, False, False, False),
            (33.25, 62.70, 2, False, True, False),
            (33.65, 63.30, 3, False, False, False),
            (33.50, 64.05, 3, True, False, False),
            (32.85, 64.25, 2, False, False, False),
            (32.45, 64.15, 12, False, False, False),  # Lv12 unsuitable bystander!
            # West / NE Deathknell (Lv3-5)
            (29.40, 67.20, 3, True, False, False),
            (28.60, 66.40, 4, False, True, False),
            (28.40, 64.90, 4, False, False, False),
            (35.20, 64.60, 4, False, False, False),
            (36.00, 63.40, 5, False, True, False),
            (35.60, 61.90, 5, True, False, False),
            # Road to Brill / Stillwater (Lv6-7)
            (48.30, 54.50, 6, False, False, False),
            (49.60, 52.40, 6, True, True, False),
            (51.10, 53.60, 7, False, False, False),
            (50.20, 55.60, 7, False, False, False),
            # Brill North (Lv8-10)
            (59.20, 49.40, 8, False, False, False),
            (60.40, 47.40, 8, True, True, False),
            (62.20, 48.20, 9, False, False, False),
            (62.40, 50.20, 9, False, False, False),
        ]
        return [
            VirtualMob(mob_id=i + 1, x=x, y=y, level=lvl, neutral=neu, overlap_bug=ov, behind_fence=bf)
            for i, (x, y, lvl, neu, ov, bf) in enumerate(specs)
        ]

    # ------------------------------------------------------------------
    # Real Deathknell Obstacle Geometry (from S01..S14 + .scratch/)
    # ------------------------------------------------------------------
    def is_indoors(self, px: float, py: float) -> bool:
        return 30.62 <= px <= 31.26 and 65.88 <= py <= 66.52

    def is_solid(self, px: float, py: float, *, jumping: bool = False) -> bool:
        # 1. Deathknell Chapel walls (East doorway open at y in [66.10..66.34])
        if 30.60 <= px <= 31.32 and 65.86 <= py <= 66.54:
            north = py <= 65.94
            south = py >= 66.46
            west = px <= 30.70
            east = px >= 31.24 and not (66.10 <= py <= 66.34)
            if north or south or west or east:
                return True
        # 2. Low chapel stair curb at (31.42, 66.22): passable when jumping (tests WALL_HOP!)
        if not jumping and 31.40 <= px <= 31.45 and 66.17 <= py <= 66.27:
            return True
        # 3. Infamous Bookshelf House (S14 trap at 32.48, 65.08; open South)
        if 32.30 <= px <= 32.72 and 64.88 <= py <= 65.36:
            if py <= 64.96 or px <= 32.36 or px >= 32.66:
                return True
        # 4. Courtyard tree trunk at (31.88, 65.02)
        if dist_yards(px, py, 31.88, 65.02) <= 2.2:
            return True
        return False

    def _try_move(self, dist_yd: float, dir_deg: float, now: float) -> bool:
        ax, ay = TIRISFAL_YARDS_PER_UNIT
        rad = math.radians(dir_deg)
        sub = max(1, int(math.ceil(abs(dist_yd) / 0.5)))
        step_d = dist_yd / sub
        jumping = now < self.jump_air_until
        moved = False
        for _ in range(sub):
            nx = self.x + math.sin(rad) * step_d / ax
            ny = self.y - math.cos(rad) * step_d / ay
            if not self.is_solid(nx, ny, jumping=jumping):
                self.x, self.y = nx, ny
                moved = True
        return moved

    # ------------------------------------------------------------------
    # Screen Projection (3D perspective approx for NPCs, Mobs, Minimap)
    # ------------------------------------------------------------------
    def _project_world(self, tx: float, ty: float, *, max_yd: float = 34.0) -> tuple[int, int, float] | None:
        d = dist_yards(self.x, self.y, tx, ty)
        if d > max_yd or d < 0.8:
            return None
        b = bearing_yards_deg(self.x, self.y, tx, ty)
        rel = angle_diff_deg(self.heading, b)
        if abs(rel) > 30.0:
            return None
        sx = int(round(640 + rel / 62.0 * 1280))
        # Closer objects sit lower on screen, farther objects sit higher toward horizon (y~240)
        sy = int(round(230 + (1.0 - min(1.0, d / max_yd)) * 250))
        return sx, sy, d

    def _screen_entities(self) -> tuple[list[tuple[VirtualNPC, int, int, int]], list[tuple[VirtualMob, int, int, float]]]:
        vis_npcs: list[tuple[VirtualNPC, int, int, int]] = []
        for npc in self.npcs:
            proj = self._project_world(npc.x, npc.y, max_yd=28.0)
            if proj is None:
                continue
            sx, sy, d = proj
            # Marker height scales inversely with distance (16..42 px)
            bh = max(16, min(42, int(round(46 - d * 1.0))))
            vis_npcs.append((npc, sx, sy, bh))

        vis_mobs: list[tuple[VirtualMob, int, int, float]] = []
        for mob in self.mobs:
            if not mob.alive:
                continue
            proj = self._project_world(mob.x, mob.y, max_yd=32.0)
            if proj is None:
                continue
            sx, sy, d = proj
            vis_mobs.append((mob, sx, sy, d))
        return vis_npcs, vis_mobs

    def _hover_status(
        self, vis_npcs: list[tuple[VirtualNPC, int, int, int]]
    ) -> tuple[bool, bool, VirtualNPC | None]:
        cx, cy = self.cursor
        # Check NPC body hitbox directly below projected marker
        for npc, sx, sy, bh in vis_npcs:
            if abs(cx - sx) <= 32 and (sy - 10) <= cy <= (sy + int(bh * 4.8)):
                return True, False, npc
        # Check lootable corpse near front/center-bottom (matches zoomed-out & melee corpse zone)
        if self.loot_corpse_xy is not None and dist_yards(self.x, self.y, *self.loot_corpse_xy) <= 8.0:
            if 520 <= cx <= 760 and 450 <= cy <= 640:
                return False, True, None
        return False, False, None

    def _quest_target(self, mob: VirtualMob) -> bool:
        return self.mission_code in (1, 2, 11)

    def _paint_tracking(self, frame: np.ndarray, target: VirtualMob | None) -> None:
        """Legacy leveling scenarios have no extended quest rows."""

    def render_frame(self, now: float) -> np.ndarray:
        self.beat = not self.beat
        vis_npcs, vis_mobs = self._screen_entities()
        hover_friendly, hover_corpse, hover_npc = self._hover_status(vis_npcs)
        if hover_npc is not None and hover_npc.kind == "plain":
            self.report.unmarked_npc_hovers += 1

        in_combat = any(m.alive and m.in_combat for m in self.mobs)
        tgt = self.target if (self.target is not None and self.target.alive) else None
        tgt_d = dist_yards(self.x, self.y, tgt.x, tgt.y) if tgt is not None else 999.0
        tgt_suitable = (tgt is not None) and (tgt.level <= self.level + 2)
        in_melee = (tgt is not None) and (tgt_d <= 5.5) and (not self.err_range)
        in_follow = (tgt is not None) and (tgt_d <= 28.0)

        # Render base VisorField v2 frame
        from tests.test_wow_leveler import _make_v2_frame

        frame = _make_v2_frame(
            ready=(not self.dead and not self.ghost and not self.service_panel and not self.stray_popup),
            combat=in_combat,
            hp_critical=(self.hp_pct < 30),
            hover_friendly=hover_friendly,
            hover_corpse=hover_corpse,
            target_dead=(self.target is not None and not self.target.alive),
            mode=self.dialog_mode if not self.service_panel else 0,
            target_attackable=(tgt is not None),
            x=self.x,
            y=self.y,
            hp=self.hp_pct,
            quests=self.quests,
            level=self.level,
            xp=self.xp_pct,
            target_hp=(tgt.hp if tgt is not None else 0),
            target_level=(tgt.level if tgt is not None else 0),
            dead=self.dead,
            ghost=self.ghost,
            corpse_x=self.corpse_x,
            corpse_y=self.corpse_y,
            in_melee=in_melee,
            in_follow=in_follow,
            err_facing=self.err_facing,
            err_range=self.err_range,
            err_los=self.err_los,
            quest_complete=self.any_quest_complete,
            target_is_quest=(tgt is not None and tgt_suitable and self._quest_target(tgt)),
            target_suitable=tgt_suitable,
            beat=self.beat,
        )
        # Light service_panel bit (Row 0 bit 27) when MerchantFrame is open,
        # and inventory_panel bit (Row 0 bit 28) when stray StaticPopup1/WorldMap/GameMenu is open
        if self.service_panel:
            frame[5:15, 5 + 27 * 10 : 5 + 28 * 10] = (255, 255, 255)
        if self.stray_popup:
            frame[5:15, 5 + 28 * 10 : 5 + 29 * 10] = (255, 255, 255)

        # Row 4 (mission), Row 5 (threat), Row 6 (logistics: bags & durability)
        vendor_needed = (self.free_bag_slots <= 1 and self.has_grey_trash) or self.low_durability
        _paint_row(frame, 5 + 4 * 16, _encode_bits(173, 8) + _encode_bits(self.mission_code, 4))
        _paint_row(frame, 5 + 5 * 16, _encode_bits(197, 8) + _encode_bits(255, 8))
        _paint_row(
            frame,
            5 + 6 * 16,
            _encode_bits(165, 8)
            + _encode_bits(min(31, max(0, self.free_bag_slots)), 5)
            + [self.has_grey_trash, self.low_durability, vendor_needed],
        )

        npc_codes = {"Sarvis": 1, "Saltain": 2, "Arren": 3, "Rand": 5}
        hover_code = npc_codes.get(hover_npc.name, 0) if hover_npc else 0
        wide = hover_code > 3
        _paint_row(frame, 5 + 7 * 16,
                   _encode_bits(212 if wide else 211, 8) + _encode_bits(self.ready_quest_code, 3 + wide)
                   + _encode_bits(self.report.quests_turned_in % 256, 8)
                   + _encode_bits(self.reward_code, 3 + wide) + _encode_bits(self.reward_npc, 2 + wide)
                   + _encode_bits(self.report.kills % 65536, 16) + _encode_bits(hover_code, 2 + wide))

        # Subtle world texture that shifts with player position (so frame-diff sees real motion!)
        shift_x = int(round(self.x * 120)) % 80
        shift_y = int(round(self.y * 120)) % 60
        for gx in range(180 + shift_x, 980, 80):
            cv2.line(frame, (gx, 160), (gx, 460), (54, 66, 52), 2)
        for gy in range(170 + shift_y, 460, 60):
            cv2.line(frame, (170, gy), (980, gy), (50, 60, 48), 2)

        # Distractors present in user's real screenshots: orange lantern + bottom tutorial [!][!]
        cv2.circle(frame, (590, 410), 12, (11, 145, 215), -1)
        cv2.rectangle(frame, (595, 810), (625, 845), (20, 215, 248), -1)
        cv2.rectangle(frame, (635, 810), (665, 845), (20, 215, 248), -1)
        if self.chaos_mode:
            # Glowing fel-green Warlock imp from logs/wow-awakening-dialog-before.png (B=38,G=223,R=205)
            cv2.ellipse(frame, (108, 533), (15, 27), 0, 0, 360, (38, 223, 205), -1)

        # Render Minimap arrow: PURE BLACK indoor arrow inside Chapel, terrain blue+white outdoors!
        # In chaos_mode, a "4:23 PM" clock tooltip box obscures the minimap center until cursor moves away!
        cx, cy = 1175, 118
        if self.minimap_tooltip_cover:
            frame[cy - 26 : cy + 26, cx - 34 : cx + 34] = (24, 24, 24)
            cv2.rectangle(frame, (cx - 34, cy - 26), (cx + 34, cy + 26), (110, 110, 110), 1)
        elif self.is_indoors(self.x, self.y):
            frame[cy - 24 : cy + 24, cx - 24 : cx + 24] = (8, 8, 8)
            tpl = _indoor_arrow_template(int(round(self.heading)) % 360, size=21)
            mask = (tpl > 0.5).astype(np.uint8) * 205
            roi = frame[cy - 10 : cy + 11, cx - 10 : cx + 11]
            for ch in range(3):
                roi[:, :, ch] = np.maximum(roi[:, :, ch], mask)
        else:
            frame[cy - 24 : cy + 24, cx - 24 : cx + 24] = (40, 50, 40)
            rad = math.radians(self.heading)
            dx, dy = math.sin(rad), -math.cos(rad)
            tx_p, ty_p = int(round(cx - dx * 6)), int(round(cy - dy * 6))
            hx_p, hy_p = int(round(cx + dx * 6)), int(round(cy + dy * 6))
            cv2.circle(frame, (tx_p, ty_p), 3, (220, 90, 40), -1)
            cv2.circle(frame, (hx_p, hy_p), 4, (240, 240, 240), -1)

        # Render enemy nameplates (red hostile & yellow neutral with dark border)
        # In chaos_mode, enforce WoW 1.12's real 20-yard nameplate render cap!
        for mob, sx, sy, md in vis_mobs:
            if self.chaos_mode and md > 20.0:
                continue
            if not (130 <= sx <= 1040 and 150 <= sy <= 720):
                continue
            cv2.rectangle(frame, (sx - 56, sy - 7), (sx + 56, sy + 7), (12, 12, 12), -1)
            bgr = (18, 222, 238) if mob.neutral else (20, 25, 225)
            if self.target is not None and self.target.alive and mob is not self.target:
                bgr = tuple(c // 2 for c in bgr)
            cv2.rectangle(frame, (sx - 53, sy - 4), (sx + 53, sy + 4), bgr, -1)

        # Render golden '!' / '?' ONLY above NPCs with available/turn-in quests
        for npc, sx, sy, bh in vis_npcs:
            if not (120 <= sx <= 1040 and 50 <= sy <= 620):
                continue
            if npc.available_quests > 0 or (npc.turnin_ready and self.any_quest_complete):
                gold = (20, 215, 248)
                if self.chaos_mode and npc.turnin_ready and self.any_quest_complete and bh >= 32:
                    # Giant close-up split '?' with real 22px hook-to-dot gap (wow-awakening-dialog-before.png)
                    top = max(20, sy - 86)
                    cv2.rectangle(frame, (sx - 18, top), (sx + 18, top + 12), gold, -1)
                    cv2.rectangle(frame, (sx + 6, top + 12), (sx + 18, top + 30), gold, -1)
                    cv2.rectangle(frame, (sx - 6, top + 28), (sx + 8, top + 44), gold, -1)
                    cv2.circle(frame, (sx, top + 72), 7, gold, -1)
                else:
                    w_m = max(5, bh // 4)
                    top = max(20, sy - bh - 12)
                    stem_h = int(bh * 0.65)
                    dot_r = max(2, w_m // 2)
                    cv2.rectangle(frame, (sx - w_m // 2, top), (sx + w_m // 2, top + stem_h), gold, -1)
                    cv2.circle(frame, (sx, top + bh - dot_r), dot_r, gold, -1)

        self._paint_tracking(frame, tgt)
        if self.camera_degrade:
            # Realistic capture card / webcam compression
            frame = cv2.LUT(frame, (np.arange(256, dtype=np.float32) * .90).astype(np.uint8))
            _, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            frame = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        return frame

    # ------------------------------------------------------------------
    # Command Execution & World Physics Tick
    # ------------------------------------------------------------------
    def _exec_visor_cell(self, cell_idx: int, now: float) -> None:
        if cell_idx in (CommandCell.SETUP_VIEW, CommandCell.EQUIP_UPGRADE):
            return
        if cell_idx == CommandCell.HEARTHSTONE:
            if not self.dead and not self.ghost:
                self.x, self.y = 31.85, 66.20
                self.heading = 0.0
            return
        if cell_idx == CommandCell.CLEAR_UI:
            self.dialog_mode = 0
            self.active_npc = None
            self.service_panel = False
            if not any(m.alive and m.in_combat for m in self.mobs):
                self.target = None
                self.err_facing = self.err_range = self.err_los = False
            return
        if cell_idx == CommandCell.RELEASE_OR_REZ:
            if self.dead:
                self.dead = False
                self.ghost = True
                self.corpse_x, self.corpse_y = self.x, self.y
                # Teleport ghost to Deathknell Graveyard (exact historical S01 coords!)
                self.x, self.y = 31.09, 64.88
                self.heading = 90.0
                self.target = None
                for m in self.mobs:
                    m.in_combat = False
            elif self.ghost and dist_yards(self.x, self.y, self.corpse_x, self.corpse_y) <= 32.0:
                self.ghost = False
                self.hp_pct = 50
                self.corpse_x = self.corpse_y = 0.0
                self.report.corpse_runs_completed += 1
            return
        if cell_idx == CommandCell.ACQUIRE_ENEMY:
            in_cbt = [m for m in self.mobs if m.alive and m.in_combat]
            if in_cbt:
                self.target = min(in_cbt, key=lambda m: dist_yards(self.x, self.y, m.x, m.y))
                return
            cands = [
                m
                for m in self.mobs
                if m.alive and dist_yards(self.x, self.y, m.x, m.y) <= 30.0
            ]
            if cands:
                pick = min(cands, key=lambda m: dist_yards(self.x, self.y, m.x, m.y))
                # Mimic VisorField smartAcquireEnemy filtering unsuitable mobs out of combat
                if pick.level <= self.level + 2:
                    self.target = pick
                else:
                    self.target = None
            return
        if cell_idx == CommandCell.STRIKE:
            tgt = self.target
            if tgt is None or not tgt.alive:
                return
            d = dist_yards(self.x, self.y, tgt.x, tgt.y)
            if self.chaos_mode and d > 1.5:
                rel_b = abs(angle_diff_deg(self.heading, bearing_yards_deg(self.x, self.y, tgt.x, tgt.y)))
                if rel_b > 65.0:
                    self.err_facing = True
                    return
            if d > 5.5:
                self.err_range = True
                self.err_facing = False
                return
            self.err_range = False
            tgt.in_combat = True
            if tgt.facing_errs_left > 0:
                self.err_facing = True
                return
            self.err_facing = False
            tgt.hp = max(0, tgt.hp - 36)
            self.hp_pct = max(1, self.hp_pct - 7)
            if tgt.hp <= 0:
                self._on_mob_killed(tgt, now)
            return
        if cell_idx in (1, CommandCell.LOOT_OR_DIALOG) and self.dialog_mode == 1:
            self.dialog_mode = 0
            if not self.loot_corpse_xy or not self._can_loot():
                return
            self._credit_loot()
            self.loot_corpse_xy = None
            return
        if cell_idx == 2 and self.dialog_mode == 2 and self.active_npc is not None:
            if self.active_npc.turnin_ready and self.any_quest_complete:
                self.reward_code = self.ready_quest_code
                self.reward_npc = {"Sarvis": 1, "Saltain": 2, "Arren": 3}[self.active_npc.name]
                self.ready_quest_code = 0
                self.active_npc.turnin_ready = False
                self.any_quest_complete = False
                self.quest_kills = 0
                self.quests = max(0, self.quests - 1)
                self.report.quests_turned_in += 1
                self._after_delivery(self.active_npc)
                self._award_xp(65)
            elif self.active_npc.available_quests > 0:
                self.active_npc.available_quests -= 1
                self.quests += 1
                self.report.quests_accepted += 1
                self._after_accept()
            self.dialog_mode = 0
            self.active_npc = None
            return
        if cell_idx == 3 and self.dialog_mode == 3:
            self.dialog_mode = 0
            self.active_npc = None
            return
        if cell_idx == CommandCell.LOOT_OR_DIALOG and self.service_panel:
            # Auto-repair + sell all grey trash (VisorField sellGreyTrash!)
            self.free_bag_slots = 14
            self.has_grey_trash = False
            self.low_durability = False
            self.service_panel = False
            self.report.vendor_trips_completed += 1
            return

    def _after_accept(self) -> None:
        if not self.mission_code:
            self.mission_code = 11

    def _after_delivery(self, npc: VirtualNPC) -> None:
        """Legacy quest givers have no dependent offers."""

    def _can_loot(self) -> bool:
        return self.free_bag_slots > 0

    def _credit_loot(self) -> None:
        """Legacy kill quests need no drops."""
        self.free_bag_slots -= 1
        self.has_grey_trash = True

    def _award_xp(self, amount: int) -> None:
        self.xp_pct += amount
        while self.xp_pct >= 100 and self.level < 10:
            self.xp_pct -= 100
            self.level += 1
            self.hp_pct = 100
            self.report.end_level = self.level

    def _on_mob_killed(self, mob: VirtualMob, now: float) -> None:
        mob.alive = False
        mob.in_combat = False
        mob.respawn_at = now + 22.0
        self.target = None
        self.err_facing = self.err_range = self.err_los = False
        self.loot_corpse_xy = (mob.x, mob.y)
        self.report.kills += 1
        self._award_xp(self.xp_per_kill)

        self._credit_kill(mob)

        # Inject historical death (S01/S02) & bag-full/red-durability vendor event (H20)
        if (
            self.force_death_at_kills is not None
            and not self.forced_death_done
            and self.report.kills == self.force_death_at_kills
        ):
            self.forced_death_done = True
            self.dead = True
            self.hp_pct = 0
            self.report.deaths += 1
            self.loot_corpse_xy = None
        elif (
            self.force_vendor_at_kills is not None
            and not self.forced_vendor_done
            and self.report.kills == self.force_vendor_at_kills
        ):
            self.forced_vendor_done = True
            self.free_bag_slots = 1
            self.has_grey_trash = True
            self.low_durability = True

    def _credit_kill(self, mob: VirtualMob) -> None:
        if self.quests > 0 and not self.any_quest_complete:
            self.quest_kills += 1
            if self.quest_kills >= 2:
                self.any_quest_complete = True
                receiver, self.ready_quest_code = (
                    ("Sarvis", 2) if self.report.quests_turned_in % 2 == 0 else ("Saltain", 4)
                )
                next(npc for npc in self.npcs if npc.name == receiver).turnin_ready = True

    def apply_commands(self, cmds: list, snap, now: float) -> None:
        vis_npcs, vis_mobs = self._screen_entities()
        for cmd in cmds:
            if cmd.op == "stop_all":
                self.w_down = False
                self.ctm_target = None
            elif cmd.op == "key_down" and cmd.key == "W":
                self.w_down = True
                self.ctm_target = None
            elif cmd.op == "key_up" and cmd.key == "W":
                self.w_down = False
            elif cmd.op == "key_tap":
                sec = (cmd.hold_ms or 60) / 1000.0
                if cmd.key == "RIGHT":
                    self.heading = (self.heading + self.client_turn_dps * sec) % 360.0
                    if self.target is not None and self.target.facing_errs_left == 1:
                        self.target.facing_errs_left = 0
                        self.err_facing = False
                elif cmd.key == "LEFT":
                    self.heading = (self.heading - self.client_turn_dps * sec) % 360.0
                elif cmd.key == "S":
                    self._try_move(4.5 * sec, (self.heading + 180.0) % 360.0, now)
                    # Backstep clears overlapping melee mob hitbox!
                    if self.target is not None and self.target.facing_errs_left > 0:
                        self.target.facing_errs_left = 0
                        self.err_facing = False
                elif cmd.key == "W":
                    self._try_move(7.0 * sec, self.heading, now)
                elif cmd.key == "E":
                    self._try_move(7.0 * sec, (self.heading + 90.0) % 360.0, now)
                elif cmd.key == "Q":
                    self._try_move(7.0 * sec, (self.heading - 90.0) % 360.0, now)
                elif cmd.key == "TAB":
                    candidates = sorted(
                        (m for m in self.mobs if m.alive and dist_yards(self.x,self.y,m.x,m.y) <= 30),
                        key=lambda m: dist_yards(self.x,self.y,m.x,m.y))
                    if candidates:
                        idx = next((i for i,m in enumerate(candidates) if m is self.target), -1)
                        self.target = candidates[(idx+1) % len(candidates)]
                elif cmd.key == "SPACE":
                    self.jump_air_until = now + 0.65
                elif cmd.key == "ESC":
                    self.service_panel = False
                    self.dialog_mode = 0
                    if self.stray_popup:
                        self.stray_popup = False
                        self.report.stray_popups_cleared += 1
            elif cmd.op == "mouse_move":
                self.cursor = (cmd.x, cmd.y)
                if self.minimap_tooltip_cover and cmd.x < 150:
                    self.minimap_tooltip_cover = False
                    self.report.minimap_tooltips_cleared += 1
            elif cmd.op == "mouse_click":
                self.cursor = (cmd.x, cmd.y)
                if cmd.button == "left" and cmd.y <= 22:
                    # Clicked a VisorField Row 0 lamp cell
                    cell_idx = int(round((cmd.x - snap.row0.center[0]) / max(1.0, snap.row0.pitch)))
                    if cell_idx == CommandCell.MELEE_ONLY:
                        # Mirror VisorField's guarded opener; a refused click has no receipt.
                        tgt = self.target
                        if (not tgt or not tgt.alive or not snap.target_is_quest
                                or not snap.target_suitable or not snap.target_in_melee
                                or dist_yards(self.x,self.y,tgt.x,tgt.y)>5.5):
                            continue
                        self.strike_seq = (self.strike_seq+1)%8
                        cell_idx = CommandCell.STRIKE
                    self._exec_visor_cell(cell_idx, now)
                elif cmd.button == "right":
                    # 1. Check NPC right-click
                    hit_npc = None
                    for npc, sx, sy, bh in vis_npcs:
                        if abs(cmd.x - sx) <= 36 and (sy - 15) <= cmd.y <= (sy + int(bh * 4.8)):
                            hit_npc = npc
                            break
                    if hit_npc is not None:
                        if hit_npc.kind == "plain":
                            self.report.unmarked_npc_clicks += 1
                        self.ctm_target = (hit_npc.x, hit_npc.y, "npc", hit_npc)
                        continue
                    # 2. Check enemy nameplate torso right-click (autoInteract=1)
                    # Real 1.12 frames (wow-zombie-loop-015/020/030/050/075) place mob body +40..+230px below bar
                    hit_mob = None
                    for mob, sx, sy, _ in vis_mobs:
                        if abs(cmd.x - sx) <= 65 and (sy + 35) <= cmd.y <= (sy + 230):
                            hit_mob = mob
                            break
                    if hit_mob is not None:
                        self.target = hit_mob
                        self.ctm_target = (hit_mob.x, hit_mob.y, "mob", hit_mob)
                        continue
                    # 3. Check corpse loot right-click
                    if self._hover_status(vis_npcs)[1]:
                        self.dialog_mode = 1

    def tick_physics(self, dt: float, now: float) -> None:
        # Respawn dead mobs
        for mob in self.mobs:
            if not mob.alive and now >= mob.respawn_at:
                mob.alive = True
                mob.hp = 100
                mob.in_combat = False
                mob.facing_errs_left = 2 if mob.overlap_bug else 0

        # Passive out-of-combat HP regeneration
        in_combat = any(m.alive and m.in_combat for m in self.mobs)
        if not in_combat and not self.dead and not self.ghost and self.hp_pct < 100:
            self.hp_pct = min(100, self.hp_pct + int(round(12 * dt)))

        # Continuous W forward walk
        if self.w_down and not self.dead:
            self._try_move(7.0 * dt, self.heading, now)

        # Native WoW Click-to-Move (autoInteract=1)
        if self.ctm_target is not None and not self.dead:
            tx, ty, kind, obj = self.ctm_target
            d = dist_yards(self.x, self.y, tx, ty)
            b = bearing_yards_deg(self.x, self.y, tx, ty)
            self.heading = b
            stop_d = 4.2 if kind == "mob" else 4.5
            if d > stop_d:
                moved = self._try_move(min(7.0 * dt, d - stop_d + 0.5), b, now)
                if not moved:
                    self.ctm_target = None  # blocked by wall/fence
            else:
                self.ctm_target = None
                if kind == "mob" and isinstance(obj, VirtualMob) and obj.alive:
                    obj.in_combat = True
                    obj.facing_errs_left = 2 if obj.overlap_bug else 0
                elif kind == "npc" and isinstance(obj, VirtualNPC):
                    if obj.kind == "vendor":
                        self.service_panel = True
                    elif obj.available_quests > 0 or (obj.turnin_ready and self.any_quest_complete):
                        self.dialog_mode = 2
                        self.active_npc = obj
                    else:
                        self.dialog_mode = 3
                        self.active_npc = obj

        # Combat mobs chase player to melee range (~3.5 yd)
        for mob in self.mobs:
            if mob.alive and mob.in_combat and not self.dead and not self.ghost:
                d = dist_yards(mob.x, mob.y, self.x, self.y)
                if d > 3.8:
                    b = bearing_yards_deg(mob.x, mob.y, self.x, self.y)
                    rad = math.radians(b)
                    ax, ay = TIRISFAL_YARDS_PER_UNIT
                    mob.x += math.sin(rad) * (6.2 * dt) / ax
                    mob.y -= math.cos(rad) * (6.2 * dt) / ay

    def run(self, bot: CleanBot, *, max_steps: int = 2600, dt: float = 0.14) -> SoakReport:
        now = 1.0
        for step_i in range(max_steps):
            if self.chaos_mode:
                if step_i == 180 and not self.dead and not self.ghost:
                    self.minimap_tooltip_cover = True
                if step_i == 320 and not self.dead and not self.ghost:
                    self.stray_popup = True
            frame = self.render_frame(now)
            snap = decode_lamp_frame(frame, robust=True)
            assert snap is not None, f"VisorField failed to decode at step {step_i}"
            res = bot.step(snap, frame, now)
            self.report.steps = step_i + 1
            self.report.sim_seconds = round(now - 1.0, 1)
            self.report.state_counts[res.state] = self.report.state_counts.get(res.state, 0) + 1
            if res.state == "WALL_HOP":
                self.report.wall_hops += 1
            elif res.state == "WALL_LEARN":
                self.report.wall_learns += 1
            elif res.state == "DEEP_UNSTICK":
                self.report.deep_unsticks += 1

            self.apply_commands(res.commands, snap, now)
            self.tick_physics(dt, now)
            now += dt

            if res.done:
                self.report.reached_goal = True
                break

        self.report.end_level = self.level
        self.report.final_turn_rate_dps = round(bot.turn_rate_dps, 1)
        return self.report


class ArrenQuestWorld(HistoricalTirisfalWorld):
    """Two item quests. Only the simulator knows which corpse contains a drop."""

    def __init__(self, *, armbands=12, misses=0, seed=0, drop_rate=.8,
                 contest_after=None, full_after=None, **options):
        if not 1 <= armbands <= 63 or misses < 0 or not 0 <= drop_rate <= 1:
            raise ValueError("invalid drop scenario")
        config = dict(start_xy=(32.06, 66.05), start_heading=90, start_level=5,
                      force_death_at_kills=None, force_vendor_at_kills=None, xp_per_kill=8)
        super().__init__(**(config | options))
        self.npcs = [n for n in self.npcs if n.name in ("Arren", "GuardPlain")]
        self.npcs.append(VirtualNPC("Rand", 32.40, 66.40, "vendor"))
        self.giver = next(n for n in self.npcs if n.name == "Arren")
        self.mobs = [
            VirtualMob(1, 35.85, 68.25, 4, quest_key=9),
            VirtualMob(2, 35.78, 68.80, 4, quest_key=9),
            VirtualMob(3, 35.72, 67.76, 4, quest_key=9),
            VirtualMob(4, 36.47, 68.50, 5, quest_key=57),
        ]
        self.offers = [(9, armbands, 6), (57, 1, 7)]
        self.spawn_xy = {m.mob_id: (m.x, m.y) for m in self.mobs}
        self.rng = random.Random(seed)
        self.drop_rate = drop_rate
        self.rolls = []
        self.quest_stack = self.grey_slots = self.loots = 0
        self.full_after = full_after
        self.contest_after = contest_after
        self.contested = None
        self.tapped_hits = 0
        self.incidents = []
        self.key = self.remaining = self.delivery = self.drop = 0
        self.misses = misses
        self.history = []
        self.sample = self.target_seq = self.attack_pulse = 0
        self.previous_target = None
        self.page = "list"

    def _exec_visor_cell(self, cell_idx, now):
        if cell_idx == CommandCell.STRIKE:
            if self.contested is not None and self.target is self.contested:
                self.tapped_hits += 1
                return
            self.attack_pulse = (self.attack_pulse + 1) % 8
        if cell_idx == CommandCell.LOOT_OR_DIALOG and self.service_panel:
            self.free_bag_slots += self.grey_slots
            self.grey_slots = 0
            self.has_grey_trash = self.service_panel = False
            self.report.vendor_trips_completed += 1
            self.incidents.append(("sold", self.key, self.remaining))
            return
        if cell_idx == 2 and self.dialog_mode == 2 and self.active_npc is self.giver:
            if self.page == "list":
                self.page = "progress" if self.giver.turnin_ready else "accept"
                return
            if self.page == "progress":
                self.page = "reward"
                return
        super()._exec_visor_cell(cell_idx, now)
        if self.dialog_mode != 2:
            self.page = "list"

    def _after_accept(self):
        self.key, self.remaining, self.delivery = self.offers.pop(0)
        self.mission_code = 12
        self.history.append(("accept", self.key, self.remaining))

    def _quest_target(self, mob):
        # Drops.lua lists Meven as a source of both items. The recruits
        # only carry armbands, so they stop qualifying for the second quest.
        return self.remaining > 0 and (mob.quest_key == self.key or
                                       self.key == 9 and mob.quest_key == 57)

    def _credit_kill(self, mob):
        self.history.append(("kill", mob.quest_key, self.remaining))
        self.drop = 0
        if self._quest_target(mob):
            if self.misses:
                self.misses -= 1
            elif self.key == 57:
                self.drop = self.key
            else:
                roll = self.rng.random()
                self.rolls.append(roll)
                if roll < self.drop_rate:
                    self.drop = self.key

    def tick_physics(self, dt, now):
        for mob in self.mobs:
            if not mob.alive and now >= mob.respawn_at:
                mob.x, mob.y = self.spawn_xy[mob.mob_id]
        super().tick_physics(dt, now)
        # A competitor tags the selected target on approach and kills it.
        # No XP, corpse, or item is ever awarded to the player for that mob.
        if self.contested is not None:
            if now >= self.contest_ends:
                mob = self.contested
                mob.alive = mob.in_combat = False
                mob.respawn_at = now + 22
                if self.target is mob:
                    self.target = None
                self.contested = None
        elif (self.contest_after is not None and self.loots >= self.contest_after
              and self.target and self._quest_target(self.target) and not self.target.in_combat
              and dist_yards(self.x, self.y, self.target.x, self.target.y) <= 8):
            self.contested, self.contest_after = self.target, None
            self.contest_ends = now + 2
            self.incidents.append(("tagged", self.key, self.remaining))

    def _can_loot(self):
        return super()._can_loot() or (self.drop == self.key == 9 and self.quest_stack % 20 != 0)

    def _credit_loot(self):
        self.loots += 1
        if self.drop and self.drop == self.key:
            if self.quest_stack % 20 == 0:
                self.free_bag_slots -= 1
            self.quest_stack += 1
            self.remaining -= 1
            if self.remaining == 0:
                self.mission_code = 13
                self.ready_quest_code = self.delivery
                self.any_quest_complete = self.giver.turnin_ready = True
        else:
            self.grey_slots += 1
            self.free_bag_slots -= 1
        if self.full_after == self.loots:
            self.grey_slots += self.free_bag_slots
            self.free_bag_slots = 0
            self.incidents.append(("full", self.key, self.remaining))
        self.has_grey_trash = self.grey_slots > 0
        self.history.append(("loot", self.drop, self.remaining))
        self.drop = 0

    def _after_delivery(self, npc):
        self.history.append(("deliver", self.key, self.reward_code))
        self.free_bag_slots += (self.quest_stack + 19) // 20
        self.quest_stack = 0
        self.key = self.delivery = self.mission_code = 0
        npc.available_quests = int(bool(self.offers))

    def _paint_tracking(self, frame, target):
        self.sample = (self.sample + 1) % 256
        if target is not self.previous_target:
            self.target_seq = (self.target_seq + 1) % 256
            self.previous_target = target
        if target and target.in_combat:
            frame[5:15, 135:145] = 255  # Row 0, target_on_me
        if self.dialog_mode == 2:
            offset = ("list", "accept", "progress", "reward").index(self.page)
            frame[5:15, 215 + 10 * offset:225 + 10 * offset] = 255
            frame[5:15, 255:265] = 255  # dialog_open
        # VisorField.readObjective stops reporting the title on the final drop.
        active = self.remaining > 0
        bits = _encode_bits
        rows = [
            bits(176, 8) + bits(5 if active else 0, 6) + bits(int(active), 4)
            + [False, True] + bits(self.attack_pulse, 3) + [False],
            bits(178, 32),
            bits(179, 8) + bits(self.remaining, 6) + bits(self.key if active else 0, 7)
            + [False, active, False],
            bits(181, 16),
            bits(182, 8) + bits(self.sample, 8) + bits(self.target_seq, 8) + bits(0, 8),
            bits(183, 15) + [target is not None and target is self.contested] + bits(0, 16),
        ]
        for i, row in enumerate(rows, 8):
            _paint_row(frame, 5 + 16 * i, row)
