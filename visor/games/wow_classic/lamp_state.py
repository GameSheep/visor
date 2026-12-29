"""Pure-visual telemetry decoder for VisorField v1/v2 lamp strips (zero memory reads).

Works identically on local Windows captures and J1900 USB camera / capture-card frames.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from enum import IntEnum
import math

import cv2
import numpy as np

from visor.games.status_lamps import (
    LampRow,
    read_compact_v3_strip,
    read_lamp_row,
    read_lamp_row_robust,
    strip_lattice,
)


def reward_advanced(previous: int | None, current: int | None) -> bool:
    """VisorField sends an 8-bit serial. ReloadUI also resets it to zero."""
    return (previous is not None and current is not None
            and (current != 0 or previous == 255)
            and 0 < (current - previous) % 256 < 128)


class CommandCell(IntEnum):
    """Hardware-click command slots on VisorField Row 0 (cells 6, 9, 12..29)."""

    BUFF = 6
    COMBAT_BUFF = 9
    STRIKE = 12
    ACQUIRE_ENEMY = 13
    SETUP_VIEW = 14
    TARGET_FRIEND = 15
    RELEASE_OR_REZ = 16
    CLEAR_UI = 17
    LOOT_OR_DIALOG = 18
    HOLD_ATTACK = 19
    HEAL_PARTY = 20
    HEARTHSTONE = 21
    EQUIP_UPGRADE = 22
    REPAIR = 23
    MELEE_ONLY = 24
    SIT = 25
    STAND = 26
    EAT = 27
    DRINK = 28
    SWITCH_OBJECTIVE = 29


@dataclass(frozen=True)
class LampSnapshot:
    # Row 0 (29 bits)
    row0: LampRow
    ready: bool
    combat: bool
    hp_critical: bool
    need_food: bool
    hover_friendly: bool
    hover_corpse: bool
    hover_quest_enemy: bool
    hover_is_target: bool
    hover_suitable: bool
    target_dead: bool
    context_action: bool
    auto_interact: bool
    target_on_me: bool
    hover_on_me: bool
    need_water: bool
    beat: bool
    mode: int
    dialog_open: bool
    target_attackable: bool
    service_panel: bool
    inventory_panel: bool
    object_needed: bool

    # Row 1 (40 bits): navigation
    zone_hash: int = 0
    x: float = 0.0
    y: float = 0.0
    has_coords: bool = False

    # Row 2 (19 bits): vitals
    hp_pct: int = 100
    power_pct: int = 0
    quest_count: int = 0

    # Row 3 (36 bits): v2 extended telemetry
    v2_ready: bool = False
    level: int = 1
    xp_pct: int = 0
    target_hp_pct: int = 0
    target_level: int = 0
    player_dead: bool = False
    player_ghost: bool = False
    target_in_melee: bool = False
    target_in_follow: bool = False
    err_facing: bool = False
    err_range: bool = False
    err_los: bool = False
    any_quest_complete: bool = False
    target_is_quest: bool = False
    target_suitable: bool = False
    corpse_x: float = 0.0
    corpse_y: float = 0.0
    has_corpse_coords: bool = False

    party_heal_ready: bool = False
    drowning: bool = False
    threat_pct: int | None = None
    mission_code: int | None = None
    free_bag_slots: int | None = None
    has_grey_trash: bool = False
    low_durability: bool = False
    vendor_needed: bool = False
    repair_state: int | None = None
    recovery_state: int | None = None
    uses_mana: bool | None = None
    consuming: bool = False
    first_missing_row: int | None = None
    # Plain-language reason when the strip could only be read partially, e.g. "看到第7+8+9+10行"
    # means rows 0..6 never reached the frame. Empty = the whole strip decoded normally.
    strip_note: str = ""

    turnin_code: int | None = None
    reward_seq: int | None = None
    reward_code: int = 0
    reward_npc: int = 0
    hover_npc: int = 0
    combat_credits: int | None = None

    # Row 4 (24 bits, optional): quest plan — which quest deserves the next hour.
    #   magic(8)=176 + min_incomplete_level(6) + incomplete_count(4) + kill_pending(1) + feedback(1) + strike_seq(3) + auto_attack(1)
    quest_min_level: int | None = None
    quest_incomplete: int | None = None
    quest_kill_pending: bool | None = None
    strike_seq: int | None = None
    auto_attack: bool | None = None

    # Row 5 (32 bits, optional): a spot the player marked in-game with `/vf wp`.
    #   magic(8)=178 + map_x(12) + map_y(12); (None, None) = no guide set.
    guide_x: float | None = None
    guide_y: float | None = None

    # Row 6 (24 bits, optional): real remaining work of the tracked quest.
    #   magic(8)=179 + remaining(6) + quest_key(7) + kill_objective(1) + tracked(1)
    # `quest_kill_pending` only says "some quest wants kills"; this says how many are left, which is
    # what tells a live mob field apart from one we already cleared. `quest_key` is a hash of the
    # quest TITLE, so learned spawn maps stay separate even for quests outside the route table.
    quest_remaining: int | None = None
    quest_key: int | None = None
    objective_kill: bool | None = None
    objective_stage2: bool | None = None
    # True when the quest rows (magic 176 / 179) were FOUND in this frame, even if no value could be
    # read off them. An addon that predates those rows simply never paints them, and that is a very
    # different thing from "this frame lost its tail" -- only the former means "reinstall the addon".
    quest_strip_present: bool = False
    sample_seq: int | None = None
    target_seq: int | None = None
    error_seq: int | None = None
    error_kind: int | None = None
    alternate_key: int | None = None
    tapped_elsewhere: bool = False
    food_count: int | None = None
    water_count: int | None = None
    silver: int | None = None
    trainer_open: bool = False
    auto_loot: bool = False
    target_range_tier: int | None = None
    need_buff: bool = False
    need_combat_buff: bool = False
    # Mode 2 used to conflate opening a title, accepting, completing and claiming.
    dialog_stage: str | None = None

    def cell(self, index: int) -> tuple[int, int]:
        return self.row0.cell(index)

    @property
    def has_live_hostile_target(self) -> bool:
        if self.target_dead:
            return False
        if self.v2_ready:
            return self.target_attackable and self.target_hp_pct > 0
        return self.target_attackable

    def to_summary(self) -> dict:
        return {
            "v2": self.v2_ready,
            "lvl": self.level,
            "xp": self.xp_pct,
            "hp": self.hp_pct,
            "pwr": self.power_pct,
            "uses_mana": self.uses_mana,
            "consuming": self.consuming,
            "zone": self.zone_hash,
            "x": self.x,
            "y": self.y,
            "combat": self.combat,
            "dead": self.player_dead,
            "ghost": self.player_ghost,
            "cx": self.corpse_x,
            "cy": self.corpse_y,
            "mode": self.mode,
            "quests": self.quest_count,
            "mission": self.mission_code,
            "bags": self.free_bag_slots,
            "vnd": self.vendor_needed,
            "low_durability": self.low_durability,
            "repair_state": self.repair_state,
            "recovery_state": self.recovery_state,
            "threat_pct": self.threat_pct,
            "party_heal_ready": self.party_heal_ready,
            "turnin_code": self.turnin_code,
            "combat_credits": self.combat_credits,
            "q_lvl": self.quest_min_level,
            "q_n": self.quest_incomplete,
            "q_kill": self.quest_kill_pending,
            "strike_seq": self.strike_seq,
            "sample_seq": self.sample_seq,
            "alternate_key": self.alternate_key,
            "tapped_elsewhere": self.tapped_elsewhere,
            "stock": [self.food_count,self.water_count,self.silver],
            "trainer_open": self.trainer_open,
            "auto_loot": self.auto_loot,
            "rng_tier": self.target_range_tier,
            "need_buff": self.need_buff,
            "need_cbuff": self.need_combat_buff,
            "target_seq": self.target_seq,
            "error_seq": self.error_seq,
            "error_kind": self.error_kind,
            "auto_attack": self.auto_attack,
            "q_rem": self.quest_remaining,
            "q_key": self.quest_key,
            "dialog_stage": self.dialog_stage,
            "q_objective_kill": self.objective_kill,
            "q_stage2": self.objective_stage2,
            "object_needed": self.object_needed,
            "q_rows": self.quest_strip_present,
            "guide": [self.guide_x, self.guide_y],
            "qdone": self.any_quest_complete,
            "tgt_atk": self.target_attackable,
            "tgt_hp": self.target_hp_pct,
            "tgt_lvl": self.target_level,
            "tgt_ok": self.target_suitable,
            "tgt_q": self.target_is_quest,
            "melee": self.target_in_melee,
            "r28": self.target_in_follow,
            "err": (
                ("F" if self.err_facing else "")
                + ("R" if self.err_range else "")
                + ("L" if self.err_los else "")
            ),
        }


def decode_lamp_frame(
    frame: np.ndarray, *, robust: bool = True, lattice: dict | None = None
) -> LampSnapshot | None:
    """Decode VisorField rows 0..3 from a BGR frame (PC screenshot or USB camera).

    A frame whose top rows are clipped or covered gives a reader no choice but to pair the
    topmost caps it CAN see, which may be row 4 or row 7 rather than row 0. That failure is
    silent and total: every flag reads as 0, so the heartbeat looks dead while the addon is
    painting perfectly. So when the chain below row 0 does not close, the magics are used to
    reconstruct where row 0 must be and the strip is read again at that exact height.
    """
    if frame is None or frame.size == 0:
        return None

    # Fast path: VisorField v3 ultra-slim top-center 2-row RGB ribbon (94% smaller, zero HP/MP overlap)
    v3_rows = read_compact_v3_strip(frame, robust=robust)
    if v3_rows is None and robust:
        # 稳健模式用更宽松的粉/青帽阈值，遇到鲜艳场景杂色会凑出错误帽对而漏配；
        # 干净 PC 截图回退 exact 阈值通常还能解出来（实测 4/32 帧如此）。
        v3_rows = read_compact_v3_strip(frame, robust=False)
    if v3_rows is not None:
        return _snapshot_from_rows(*v3_rows, quest_strip_present=True)

    reader = read_lamp_row_robust if robust else read_lamp_row
    # Only anchor coordinates are shared, and only within this capture.
    # Each row still validates its own pitch, magic and live cell values.
    anchors = {}
    r0 = reader(frame, 29, _cache=anchors)
    snap = _decode_rows(frame, r0, robust, anchors) if r0 is not None else None
    if snap is not None and snap.v2_ready:
        return snap

    lat = lattice if lattice is not None else strip_lattice(frame)
    note = ""
    if lat is not None:
        note = lat["note"]
        if lat["row0_y"] is not None:
            y = lat["row0_y"]
            tol = max(2.5, 0.35 * float(lat["step"]))
            cand = reader(frame, 29, min_y=y - tol, max_y=y + tol, _cache=anchors)
            if cand is not None and (r0 is None or abs(cand.center[1] - r0.center[1]) > 2):
                fixed = _decode_rows(frame, cand, robust, anchors)
                if fixed.v2_ready:
                    return replace(fixed, strip_note="")
                snap = fixed
    if snap is None:
        return None
    return replace(snap, strip_note=note)


def _decode_rows(frame: np.ndarray, r0, robust: bool, anchors=None) -> LampSnapshot | None:
    """Decode the whole strip given the row that is believed to be row 0."""
    reader = read_lamp_row_robust if robust else read_lamp_row
    if r0 is None:
        return None

    flags = (False,) + r0.bits
    mode = next((m for m in range(1, 9) if flags[16 + m]), 0)
    if flags[17] and flags[18]:
        mode = 10
    elif flags[17] and flags[19]:
        mode = 11
    elif flags[18] and flags[19]:
        mode = 9
    elif flags[20] and flags[21]:
        mode = 12
    elif flags[20] and flags[22]:
        mode = 13

    def next_row(count, previous, magic=None):
        if previous is None:
            return None
        # The addon places rows 1.75 cells apart. Older strips use a narrower gap.
        y = previous.center[1]
        bounds = dict(min_y=y + .85 * r0.pitch, max_y=y + 2.45 * r0.pitch, expected_pitch=r0.pitch)
        if robust and r0.end:
            bounds["expected_slope"] = (r0.end[1] - r0.center[1]) / (30 * r0.pitch)
        # Rows 5/6 (16 cells) and 8/10 (24 cells) share a width, so "the 24-cell row below here"
        # is ambiguous: the reader can lock onto the wrong one and the caller's magic check then
        # throws the whole tail away. Handing the expected magic to the reader makes the row
        # identify itself instead of being guessed from geometry.
        if magic is not None:
            bounds["expect_magic"] = magic
        return reader(frame, count, _cache=anchors, **bounds)

    r1 = next_row(40, r0)
    zone_hash, x_pct, y_pct, has_coords = 0, 0.0, 0.0, False
    if r1 is not None:
        zone_hash = r1.number(0, 16)
        raw_x = r1.number(16, 28)
        raw_y = r1.number(28, 40)
        x_pct = round(raw_x / 4095.0 * 100.0, 2)
        y_pct = round(raw_y / 4095.0 * 100.0, 2)
        has_coords = (raw_x > 0 or raw_y > 0)

    r2 = next_row(19, r1)
    hp_pct, power_pct, quest_count = 100, 0, 0
    if r2 is not None:
        hp_pct = min(100, r2.number(0, 7))
        power_pct = min(100, r2.number(7, 14))
        quest_count = r2.number(14, 19)

    r3 = next_row(36, r2)
    mission = next_row(12, r3, 173)
    threat = next_row(16, mission, (197, 198, 199, 200)) if mission else None
    threat_magic = threat.number(0, 8) if threat else 0
    threat_pct = threat.number(8, 16) if threat and threat_magic in (197, 198, 199, 200) else 255
    logistics = next_row(16, threat, 165) if threat else None
    if logistics is not None and logistics.number(0, 8) == 165:
        free_bag_slots: int | None = logistics.number(8, 13)
        has_grey_trash = bool(logistics.bits[13])
        low_durability = bool(logistics.bits[14])
        vendor_needed = bool(logistics.bits[15])
        outcomes = next_row(46, logistics, 212)
        if outcomes is None or outcomes.number(0, 8) != 212:
            outcomes = next_row(42, logistics, 211)
    else:
        outcomes = None
        free_bag_slots = None
        has_grey_trash = False
        low_durability = False
        vendor_needed = False
    wide = outcomes is not None and len(outcomes.bits) == 46 and outcomes.number(0, 8) == 212
    if outcomes and not wide and outcomes.number(0, 8) != 211:
        outcomes = None
    # Row 4 is OPTIONAL: an old addon simply has no 5th row, and the magic byte guards the rest.
    quest_row = next_row(24, outcomes, 176) if outcomes is not None else None
    quest_min_level: int | None = None
    quest_incomplete: int | None = None
    quest_kill_pending: bool | None = None
    if quest_row is not None and quest_row.number(0, 8) == 176:
        quest_min_level = quest_row.number(8, 14)
        quest_incomplete = quest_row.number(14, 18)
        quest_kill_pending = bool(quest_row.bits[18])
    guide_x: float | None = None
    guide_y: float | None = None
    guide_row = next_row(32, quest_row, 178) if quest_row is not None else None
    if guide_row is not None and guide_row.number(0, 8) == 178:
        gx = guide_row.number(8, 20)
        gy = guide_row.number(20, 32)
        if gx > 0 or gy > 0:
            guide_x = round(gx / 4095.0 * 100.0, 2)
            guide_y = round(gy / 4095.0 * 100.0, 2)
    # Row 6 is optional too: magic 179 guards a strip from an addon that predates it. It is looked
    # for under whichever of the two preceding rows actually decoded, so one camera-mangled row in
    # the middle of the strip cannot hide the quest counter.
    quest_remaining: int | None = None
    quest_key: int | None = None
    objective_row = None
    quest_strip_present = False
    for previous in (guide_row, quest_row, outcomes):
        if previous is None:
            continue
        objective_row = next_row(24, previous, 179)
        if objective_row is not None and objective_row.number(0, 8) == 179:
            quest_remaining = objective_row.number(8, 14)
            quest_key = objective_row.number(14, 21)
            break
    quest_strip_present = quest_row is not None or objective_row is not None
    # The tail rows are the LAST thing the client paints, so a frame grabbed while it is still
    # compositing (fast camera turns, which is exactly when the bot is turning) can lose rows 8..10
    # with rows 0..7 perfectly intact. A chain that walks top-down cannot recover from that, but the
    # magics can: each row identifies itself, so read them straight off the lattice instead of
    # giving up on the whole quest tail for this frame.
    if quest_row is None and guide_row is None and objective_row is None:
        lat = strip_lattice(frame)
        if lat is not None and lat.get("row0_y") is not None and lat.get("step"):
            tol = max(2.5, 0.35 * float(lat["step"]))
            seen = set(lat.get("rows") or ())
            quest_strip_present = bool(seen & {8, 10})

            def at_row(idx, count, magic):
                if idx not in seen:
                    return None
                y = float(lat["row0_y"]) + idx * float(lat["step"])
                return reader(
                    frame, count, min_y=y - tol, max_y=y + tol,
                    expected_pitch=lat["pitch"], expect_magic=magic,
                )

            quest_row = at_row(8, 24, 176)
            if quest_row is not None and quest_row.number(0, 8) == 176:
                quest_min_level = quest_row.number(8, 14)
                quest_incomplete = quest_row.number(14, 18)
                quest_kill_pending = bool(quest_row.bits[18])
            guide_row = at_row(9, 32, 178)
            if guide_row is not None and guide_row.number(0, 8) == 178:
                gx = guide_row.number(8, 20)
                gy = guide_row.number(20, 32)
                if gx > 0 or gy > 0:
                    guide_x = round(gx / 4095.0 * 100.0, 2)
                    guide_y = round(gy / 4095.0 * 100.0, 2)
            objective_row = at_row(10, 24, 179)
            if objective_row is not None and objective_row.number(0, 8) == 179:
                quest_remaining = objective_row.number(8, 14)
                quest_key = objective_row.number(14, 21)
    maint_magics = (181, 184, 185, 186, 187, 188, 189, 190, 191)
    maintenance = next_row(16, objective_row, maint_magics)
    if maintenance is not None and maintenance.number(0, 8) not in maint_magics:
        maintenance = None
    feedback_row = next_row(32, maintenance, 182)
    if feedback_row is not None and feedback_row.number(0,8) != 182:
        feedback_row = None
    strategy = next_row(32, feedback_row, 183)
    if strategy is not None and strategy.number(0,8) != 183:
        strategy = None
    return _snapshot_from_rows(
        r0,
        r1,
        r2,
        r3,
        mission,
        threat,
        logistics,
        outcomes,
        quest_row,
        guide_row,
        objective_row,
        maintenance,
        feedback_row,
        strategy,
        quest_strip_present=quest_strip_present,
    )


def _snapshot_from_rows(
    r0: LampRow,
    r1: LampRow | None,
    r2: LampRow | None,
    r3: LampRow | None,
    mission: LampRow | None,
    threat: LampRow | None,
    logistics: LampRow | None,
    outcomes: LampRow | None,
    quest_row: LampRow | None,
    guide_row: LampRow | None,
    objective_row: LampRow | None,
    maintenance: LampRow | None,
    feedback_row: LampRow | None,
    strategy: LampRow | None,
    *,
    quest_strip_present: bool = False,
) -> LampSnapshot:
    flags = (False,) + r0.bits
    mode = next((m for m in range(1, 9) if flags[16 + m]), 0)
    if flags[17] and flags[18]:
        mode = 10
    elif flags[17] and flags[19]:
        mode = 11
    elif flags[18] and flags[19]:
        mode = 9
    elif flags[20] and flags[21]:
        mode = 12
    elif flags[20] and flags[22]:
        mode = 13

    zone_hash, x_pct, y_pct, has_coords = 0, 0.0, 0.0, False
    if r1 is not None:
        zone_hash = r1.number(0, 16)
        raw_x = r1.number(16, 28)
        raw_y = r1.number(28, 40)
        x_pct = round(raw_x / 4095.0 * 100.0, 2)
        y_pct = round(raw_y / 4095.0 * 100.0, 2)
        has_coords = (raw_x > 0 or raw_y > 0)

    hp_pct, power_pct, quest_count = 100, 0, 0
    if r2 is not None:
        hp_pct = min(100, r2.number(0, 7))
        power_pct = min(100, r2.number(7, 14))
        quest_count = r2.number(14, 19)

    threat_magic = threat.number(0, 8) if threat else 0
    threat_pct = threat.number(8, 16) if threat and threat_magic in (197, 198, 199, 200) else 255

    if logistics is not None and logistics.number(0, 8) == 165:
        free_bag_slots: int | None = logistics.number(8, 13)
        has_grey_trash = bool(logistics.bits[13])
        low_durability = bool(logistics.bits[14])
        vendor_needed = bool(logistics.bits[15])
    else:
        free_bag_slots = None
        has_grey_trash = False
        low_durability = False
        vendor_needed = False

    wide = outcomes is not None and len(outcomes.bits) == 46 and outcomes.number(0, 8) == 212
    if outcomes is not None and not wide and outcomes.number(0, 8) != 211:
        outcomes = None

    quest_min_level: int | None = None
    quest_incomplete: int | None = None
    quest_kill_pending: bool | None = None
    if quest_row is not None and quest_row.number(0, 8) == 176:
        quest_min_level = quest_row.number(8, 14)
        quest_incomplete = quest_row.number(14, 18)
        quest_kill_pending = bool(quest_row.bits[18])

    guide_x: float | None = None
    guide_y: float | None = None
    if guide_row is not None and guide_row.number(0, 8) == 178:
        gx = guide_row.number(8, 20)
        gy = guide_row.number(20, 32)
        if gx > 0 or gy > 0:
            guide_x = round(gx / 4095.0 * 100.0, 2)
            guide_y = round(gy / 4095.0 * 100.0, 2)

    quest_remaining: int | None = None
    quest_key: int | None = None
    if objective_row is not None and objective_row.number(0, 8) == 179:
        quest_remaining = objective_row.number(8, 14)
        quest_key = objective_row.number(14, 21)

    maint_magic = maintenance.number(0, 8) if maintenance is not None else 0
    if maintenance is not None and maint_magic not in (181, 184, 185, 186, 187, 188, 189, 190, 191):
        maintenance = None
        maint_magic = 0
    auto_loot = bool((maint_magic - 184) & 1) if 184 <= maint_magic <= 191 else False
    target_range_tier = ((maint_magic - 184) >> 1) if 184 <= maint_magic <= 191 else None
    if feedback_row is not None and feedback_row.number(0, 8) != 182:
        feedback_row = None
    if strategy is not None and strategy.number(0, 8) != 183:
        strategy = None

    v2 = r3 is not None
    if r3 is not None:
        b3 = r3.bits
        level = r3.number(0, 6)
        player_dead = b3[26]
        player_ghost = b3[27]
        if player_ghost:
            # New addon marks real GetCorpseMapPosition() with bit34=True, bit35=False.
            corpse_sig = b3[34] and (not b3[35])
            if corpse_sig:
                raw_cx = r3.number(6, 16)
                raw_cy = r3.number(16, 26)
                corpse_x = round(raw_cx / 1023.0 * 100.0, 2)
                corpse_y = round(raw_cy / 1023.0 * 100.0, 2)
                has_corpse_coords = raw_cx > 0 or raw_cy > 0
            else:
                corpse_x, corpse_y, has_corpse_coords = 0.0, 0.0, False
            xp_pct = 0
            target_hp_pct = 0
            target_level = 0
        else:
            corpse_x, corpse_y, has_corpse_coords = 0.0, 0.0, False
            xp_pct = min(100, r3.number(6, 13))
            target_hp_pct = min(100, r3.number(13, 20))
            target_level = r3.number(20, 26)
        target_in_melee = b3[28]
        target_in_follow = b3[29]
        err_facing = b3[30]
        err_range = b3[31]
        err_los = b3[32]
        any_quest_complete = b3[33]
        target_is_quest = not player_ghost and b3[34]
        target_suitable = b3[35]
    else:
        level = 1
        xp_pct = 0
        target_hp_pct = 100 if (flags[26] and not flags[10]) else 0
        target_level = 0
        player_dead = False
        player_ghost = False
        corpse_x, corpse_y, has_corpse_coords = 0.0, 0.0, False
        target_in_melee = False
        target_in_follow = flags[26]
        err_facing = False
        err_range = False
        err_los = False
        any_quest_complete = False
        target_is_quest = False
        target_suitable = flags[26] and not flags[10]

    feedback = quest_kill_pending is not None and quest_row.bits[19]
    pages = flags[21:25]
    dialog_stage = None
    if mode == 2 and sum(pages) == 1:
        dialog_stage = ("list", "accept", "progress", "reward")[pages.index(True)]
    return LampSnapshot(
        row0=r0,
        strike_seq=quest_row.number(20, 23) if feedback else None,
        auto_attack=bool(quest_row.bits[23]) if feedback else None,
        turnin_code=outcomes.number(8, 12) if wide else outcomes.number(8, 11) if outcomes else None,
        reward_seq=outcomes.number(12, 20) if wide else outcomes.number(11, 19) if outcomes else None,
        reward_code=outcomes.number(20, 24) if wide else outcomes.number(19, 22) if outcomes else 0,
        hover_npc=outcomes.number(43, 46) if wide else outcomes.number(40, 42) if outcomes else 0,
        reward_npc=outcomes.number(24, 27) if wide else outcomes.number(22, 24) if outcomes else 0,
        combat_credits=outcomes.number(27, 43) if wide else outcomes.number(24, 40) if outcomes else None,
        quest_min_level=quest_min_level,
        quest_incomplete=quest_incomplete,
        quest_kill_pending=quest_kill_pending,
        guide_x=guide_x,
        guide_y=guide_y,
        quest_remaining=quest_remaining,
        quest_key=quest_key,
        objective_stage2=(bool(objective_row.bits[23]) if objective_row is not None
                          and quest_key and objective_row.bits[22] else None),
        objective_kill=(bool(objective_row.bits[21]) if objective_row is not None
                        and quest_key and objective_row.bits[22] else None),
        quest_strip_present=quest_strip_present,
        party_heal_ready=threat_magic in (198, 200),
        drowning=threat_magic in (199, 200),
        threat_pct=None if threat_pct == 255 else threat_pct,
        mission_code=mission.number(8, 12) if mission and mission.number(0, 8) == 173 else None,
        free_bag_slots=free_bag_slots,
        has_grey_trash=has_grey_trash,
        low_durability=low_durability,
        vendor_needed=vendor_needed,
        repair_state=maintenance.number(8,11) if maintenance else None,
        sample_seq=feedback_row.number(8,16) if feedback_row else None,
        target_seq=feedback_row.number(16,24) if feedback_row else None,
        error_seq=feedback_row.number(24,30) if feedback_row else None,
        error_kind=feedback_row.number(30,32) if feedback_row else None,
        alternate_key=strategy.number(8,15) if strategy else None,
        tapped_elsewhere=bool(strategy and strategy.bits[15]),
        food_count=strategy.number(16,20) if strategy else None,
        water_count=strategy.number(20,24) if strategy else None,
        silver=strategy.number(24,31) if strategy else None,
        trainer_open=bool(strategy and strategy.bits[31]),
        auto_loot=auto_loot,
        target_range_tier=target_range_tier,
        need_buff=(mode == 12),
        need_combat_buff=(mode == 13),
        recovery_state=maintenance.number(11,13) if maintenance else None,
        uses_mana=bool(maintenance.bits[14]) if maintenance and maintenance.bits[13] else None,
        consuming=bool(maintenance and maintenance.bits[13] and maintenance.bits[15]),
        first_missing_row=next((i for i, row in enumerate((r1, r2, r3), 2) if row is None), None),
        ready=flags[1],
        combat=flags[2],
        hp_critical=flags[3],
        need_food=flags[4],
        hover_friendly=flags[5],
        hover_corpse=flags[6],
        hover_quest_enemy=flags[7],
        hover_is_target=flags[8],
        hover_suitable=flags[9],
        target_dead=flags[10],
        context_action=flags[11],
        auto_interact=flags[12],
        target_on_me=flags[13],
        hover_on_me=flags[14],
        need_water=flags[15],
        beat=flags[16],
        mode=mode,
        dialog_stage=dialog_stage,
        dialog_open=flags[25],
        target_attackable=flags[26],
        service_panel=flags[27],
        inventory_panel=flags[28],
        object_needed=flags[29],
        zone_hash=zone_hash,
        x=x_pct,
        y=y_pct,
        has_coords=has_coords,
        hp_pct=hp_pct,
        power_pct=power_pct,
        quest_count=quest_count,
        v2_ready=v2,
        level=level,
        xp_pct=xp_pct,
        target_hp_pct=target_hp_pct,
        target_level=target_level,
        player_dead=player_dead,
        player_ghost=player_ghost,
        target_in_melee=target_in_melee,
        target_in_follow=target_in_follow,
        err_facing=err_facing,
        err_range=err_range,
        err_los=err_los,
        any_quest_complete=any_quest_complete,
        target_is_quest=target_is_quest,
        target_suitable=target_suitable,
        corpse_x=corpse_x,
        corpse_y=corpse_y,
        has_corpse_coords=has_corpse_coords,
    )


_INDOOR_ARROW_TEMPLATES: dict[int, np.ndarray] = {}


def _normalize_arrow_mask(mask: np.ndarray, out_size: int = 21) -> np.ndarray | None:
    """Rotation-invariant centroid + RMS-radius normalization onto a fixed canvas."""
    ys, xs = np.nonzero(mask > 0.35)
    if xs.size < 12:
        return None
    mx, my = float(xs.mean()), float(ys.mean())
    rms = math.sqrt(float(((xs - mx) ** 2 + (ys - my) ** 2).mean()))
    if rms < 1.2:
        return None
    scale = 4.2 / rms
    c = (out_size - 1) * 0.5
    M = np.array(
        [[scale, 0.0, c - mx * scale], [0.0, scale, c - my * scale]],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        mask.astype(np.float32),
        M,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return (warped > 0.42).astype(np.float32)


def _indoor_arrow_template(angle_deg: int, size: int = 21) -> np.ndarray:
    ang = int(angle_deg) % 360
    cached = _INDOOR_ARROW_TEMPLATES.get(ang)
    if cached is not None:
        return cached
    hi = 64
    img = np.zeros((hi, hi), dtype=np.float32)
    c = hi / 2.0
    pts_local = np.array(
        [[0.0, -21.0], [16.0, 17.5], [0.0, 8.2], [-16.0, 17.5]], dtype=np.float32
    )
    rad = math.radians(float(ang))
    ca, sa = math.cos(rad), math.sin(rad)
    rx = pts_local[:, 0] * ca - pts_local[:, 1] * sa + c
    ry = pts_local[:, 0] * sa + pts_local[:, 1] * ca + c
    poly = np.round(np.stack([rx, ry], axis=1)).astype(np.int32)
    cv2.fillPoly(img, [poly], 1.0)
    norm = _normalize_arrow_mask(img, out_size=size)
    assert norm is not None
    _INDOOR_ARROW_TEMPLATES[ang] = norm
    return norm


def _read_indoor_minimap_arrow(patch: np.ndarray) -> float | None:
    """Read player compass heading from an indoor dark minimap (pure white notched dart)."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if float(np.median(gray)) > 38.0:
        return None
    # High brightness threshold (>165) isolates the pure-white player dart cleanly from
    # grey indoor room floor plans (gray ~90..145) so floor geometry never flips heading 180 deg!
    bright = (gray > 165).astype(np.uint8)
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bright)
    ph, pw = gray.shape
    best_lbl, best_d = -1, 1e9
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if not (14 <= area <= 320):
            continue
        cx, cy = centroids[lbl]
        d = math.hypot(cx - pw * 0.5, cy - ph * 0.5)
        if d < best_d and d < ph * 0.36:
            best_d = d
            best_lbl = lbl
    if best_lbl < 0:
        return None
    comp = (labels == best_lbl).astype(np.float32)
    canvas = _normalize_arrow_mask(comp, out_size=21)
    if canvas is None:
        return None

    best_ang, best_iou = 0, -1.0
    for ang in range(0, 360, 10):
        tpl = _indoor_arrow_template(ang)
        inter = float((canvas * tpl).sum())
        union = float(np.maximum(canvas, tpl).sum())
        iou = inter / max(1.0, union)
        if iou > best_iou:
            best_iou = iou
            best_ang = ang
    for delta in range(-8, 10, 2):
        ang = (best_ang + delta) % 360
        tpl = _indoor_arrow_template(ang)
        inter = float((canvas * tpl).sum())
        union = float(np.maximum(canvas, tpl).sum())
        iou = inter / max(1.0, union)
        if iou > best_iou:
            best_iou = iou
            best_ang = ang
    return float(best_ang) if best_iou >= 0.48 else None


def _find_minimap_arrow_quad(frame: np.ndarray) -> tuple[float, float] | None:
    """Locate the WoW Classic player minimap arrow anywhere in the top-right quadrant (<1.5 ms).

    Works identically on round, rounded-square (CinderFlightReloaded / ElvUI / SexyMap),
    CinderPanel-shifted, custom-scale, or even faded-UI minimaps by pairing the unique
    compact dark-navy pivot disc with its adjacent neutral-white metallic dart tip.
    """
    h, w = frame.shape[:2]
    scale = h / 960.0
    x0 = max(0, int(w * 0.72))
    y1 = min(h, int(h * 0.36))
    quad = frame[0:y1, x0:w]
    if quad.size == 0:
        return None
    in_rng = cv2.inRange(quad, (30, 0, 0), (130, 80, 74))
    min_a = max(4, int(round(8 * scale * scale)))
    if cv2.countNonZero(in_rng) < min_a:
        return None
    b, g, r = cv2.split(quad)
    navy = (in_rng > 0) & (cv2.subtract(b, r) >= 14) & (cv2.subtract(b, g) >= 9)
    if int(navy.sum()) < min_a:
        return None
    n_lbl, _lbl, stats, cents = cv2.connectedComponentsWithStats(navy.astype(np.uint8), connectivity=8)
    max_a = max(48, int(round(75 * scale * scale)))
    max_span = max(10, int(round(13.5 * scale)))
    exp_cx = w - 118.0 * scale
    exp_cy = 155.0 * scale

    cands: list[tuple[float, float, float]] = []
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if not (min_a <= area <= max_a):
            continue
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) > max_span:
            continue
        if max(bw, bh) / max(1.0, float(min(bw, bh))) > 2.0:
            continue
        fx = float(x0) + float(cents[lbl][0])
        fy = float(cents[lbl][1])
        if fx < w * 0.76 or fy < max(16.0, 20.0 * scale) or fy > h * 0.34:
            continue
        score = float(area) * 2.0 - math.hypot(fx - exp_cx, fy - exp_cy) * 0.15
        cands.append((score, fx, fy))

    if not cands:
        return None
    cands.sort(key=lambda item: -item[0])
    for _score, fx, fy in cands[:6]:
        # Require a genuine neutral-white arrow dart directly paired with this dark-navy pivot!
        if _read_minimap_facing_at(frame, fx, fy, scale, allow_fallback=False, small_scale_tolerant=(scale < 0.9)) is not None:
            return (fx, fy)
        # Also allow 1.25x scaled minimap arrow (e.g. CinderFlightReloaded)
        if _read_minimap_facing_at(frame, fx, fy, scale * 1.2, allow_fallback=False) is not None:
            return (fx, fy)
    return None


def _measure_square_minimap_box(frame: np.ndarray, ax: float, ay: float) -> tuple[float, float, float] | None:
    """Measure exact `(cx, cy, half_side)` of a square / rounded-square minimap around arrow `(ax, ay)`.

    Locates each of the 4 straight borders independently so a 3-6px offset between the arrow's
    tail pivot disc and the true geometric minimap center never misses the opposing edge.
    """
    h, w = frame.shape[:2]
    scale = h / 960.0
    min_r = max(28, int(round(h * 0.052)))
    max_r = max(min_r + 12, int(round(h * 0.142)))
    iax, iay = int(round(ax)), int(round(ay))
    x0 = max(0, iax - max_r - 8)
    x1 = min(w, iax + max_r + 9)
    y0 = max(0, iay - max_r - 8)
    y1 = min(h, iay + max_r + 9)
    patch = frame[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    ph, pw = gray.shape
    pax, pay = iax - x0, iay - y0

    span = max(16, int(round(h * 0.048)))
    sx0, sx1 = max(0, pax - span), min(pw, pax + span + 1)
    sy0, sy1 = max(0, pay - span), min(ph, pay + span + 1)
    if sx1 - sx0 < 12 or sy1 - sy0 < 12:
        return None

    # 1D perpendicular gradient profile along each side (top, bottom, left, right)
    top_y0, top_y1 = max(1, pay - max_r), max(1, pay - min_r)
    bot_y0, bot_y1 = min(ph - 1, pay + min_r), min(ph - 1, pay + max_r)
    lft_x0, lft_x1 = max(1, pax - max_r), max(1, pax - min_r)
    rgt_x0, rgt_x1 = min(pw - 1, pax + min_r), min(pw - 1, pax + max_r)
    if top_y1 <= top_y0 or bot_y1 <= bot_y0 or lft_x1 <= lft_x0 or rgt_x1 <= rgt_x0:
        return None

    top_prof = gy[top_y0:top_y1, sx0:sx1].mean(axis=1)
    bot_prof = gy[bot_y0:bot_y1, sx0:sx1].mean(axis=1)
    lft_prof = gx[sy0:sy1, lft_x0:lft_x1].mean(axis=0)
    rgt_prof = gx[sy0:sy1, rgt_x0:rgt_x1].mean(axis=0)

    ti, bi = int(np.argmax(top_prof)), int(np.argmax(bot_prof))
    li, ri = int(np.argmax(lft_prof)), int(np.argmax(rgt_prof))
    top_e, bot_e, lft_e, rgt_e = float(top_prof[ti]), float(bot_prof[bi]), float(lft_prof[li]), float(rgt_prof[ri])
    if min(top_e, bot_e, lft_e, rgt_e) < 30.0:
        return None

    yt = top_y0 + ti
    yb = bot_y0 + bi
    xl = lft_x0 + li
    xr = rgt_x0 + ri
    sw, sh = float(xr - xl), float(yb - yt)
    if not (2 * min_r <= sw <= 2 * max_r + 12 and 2 * min_r <= sh <= 2 * max_r + 12):
        return None
    if abs(sw - sh) > max(12.0, 0.14 * max(sw, sh)):
        return None
    scx = float(x0) + 0.5 * float(xl + xr)
    scy = float(y0) + 0.5 * float(yt + yb)
    if math.hypot(scx - ax, scy - ay) > max(12.0, 15.0 * scale):
        return None
    # Verify straight borders clearly stand out above interior terrain texture
    in_x0, in_x1 = min(pw - 1, xl + max(6, int(sw * 0.15))), max(1, xr - max(6, int(sw * 0.15)))
    in_y0, in_y1 = min(ph - 1, yt + max(6, int(sh * 0.15))), max(1, yb - max(6, int(sh * 0.15)))
    if in_x1 > in_x0 + 8 and in_y1 > in_y0 + 8:
        in_grad = 0.5 * (float(gx[in_y0:in_y1, in_x0:in_x1].mean()) + float(gy[in_y0:in_y1, in_x0:in_x1].mean()))
        if 0.25 * (top_e + bot_e + lft_e + rgt_e) < in_grad * 1.45:
            return None
    return (scx, scy, 0.25 * (sw + sh))


def _locate_dark_square_minimap(frame: np.ndarray) -> tuple[float, float, float] | None:
    """Locate an indoor black-void square minimap in the top-right quadrant when no navy pivot exists."""
    h, w = frame.shape[:2]
    qx0 = max(0, int(w * 0.70))
    qh = min(h, int(h * 0.42))
    quad = frame[0:qh, qx0:w]
    if quad.size == 0:
        return None
    gray = cv2.cvtColor(quad, cv2.COLOR_BGR2GRAY)
    dark = (gray < 20).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_side = max(56, int(round(h * 0.105)))
    max_side = max(min_side + 24, int(round(h * 0.275)))
    best: tuple[float, float, float] | None = None
    best_score = -1e9
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if not (min_side <= bw <= max_side and min_side <= bh <= max_side):
            continue
        if max(bw, bh) / max(1.0, float(min(bw, bh))) > 1.20:
            continue
        fill = float(cv2.countNonZero(dark[y : y + bh, x : x + bw])) / max(1.0, float(bw * bh))
        if fill < 0.48:
            continue
        cx = float(qx0 + x) + bw * 0.5
        cy = float(y) + bh * 0.5
        if cx < w * 0.78 or cy > h * 0.34:
            continue
        rad = 0.25 * float(bw + bh)
        score = float(bw * bh) * fill
        if score > best_score:
            best_score = score
            best = (cx, cy, rad)
    return best


_measurements = ContextVar("wow_frame_measurements", default=None)


@contextmanager
def frame_measurements(frame):
    """Only share raw, parameter-free measurements during a single decision."""
    token = _measurements.set((frame, {}))
    try:
        yield
    finally:
        _measurements.reset(token)


def _once_per_frame(read):
    @wraps(read)
    def measured(frame):
        scope = _measurements.get()
        if scope is None or frame is not scope[0]:
            return read(frame)
        cache = scope[1]
        if read not in cache:
            cache[read] = read(frame)
        return cache[read]
    return measured


@_once_per_frame
def locate_minimap_circle(frame: np.ndarray | None) -> tuple[float, float, float] | None:
    """Auto-locate the WoW minimap `(cx, cy, radius)` in the top-right quadrant.

    Adapts automatically to ANY aspect ratio (4:3, 16:9, 21:9), ANY WoW UI scale (0.64..1.25),
    and BOTH circular stock bezels AND rounded-square Classic Era 1.14 minimaps (e.g.
    CinderFlightReloaded / ElvUI / SexyMap, including CinderPanel top-bar vertical shift)
    in ~1.5 ms so `read_minimap_facing()`, `OutdoorMinimapNavigator`, and `IndoorMinimapSLAM`
    stay dead-center across clients.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return None
    scale = h / 960.0
    qw = min(w, max(160, int(round(min(w * 0.34, h * 0.44)))))
    qh = min(h, max(160, int(round(h * 0.44))))
    qx0 = w - qw
    quad = frame[0:qh, qx0:w]
    if quad.size == 0:
        return None

    def _find_hough_cands() -> list[tuple[float, float, float, int]]:
        # Downsample large 1080p/4K quadrants to <=240px so HoughCircles stays <3 ms even on noisy grass!
        ds = min(1.0, 240.0 / max(1.0, float(max(qw, qh))))
        if ds < 0.98:
            q_sm = cv2.resize(
                quad,
                (max(32, int(round(qw * ds))), max(32, int(round(qh * ds)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            q_sm = quad
            ds = 1.0
        gray = cv2.GaussianBlur(cv2.cvtColor(q_sm, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
        min_r = max(14, int(round(h * 0.045 * ds)))
        max_r = max(min_r + 8, int(round(h * 0.130 * ds)))
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(20, min_r),
            param1=95,
            param2=max(22, int(round(32 * ds))),
            minRadius=min_r,
            maxRadius=max_r,
        )
        out: list[tuple[float, float, float, int]] = []
        if circles is not None and len(circles[0]) > 0:
            inv_ds = 1.0 / ds
            for idx, (cx_l, cy_l, rad) in enumerate(circles[0][:8]):
                cx = qx0 + float(cx_l) * inv_ds
                cy = float(cy_l) * inv_ds
                r = float(rad) * inv_ds
                if cx - r < qx0 - 4 or cx + r > w + 4 or cy - r < -4 or cy + r > qh + 4:
                    continue
                if cx < w * 0.78 or cy > h * 0.34:
                    continue
                out.append((cx, cy, r, idx))
        return out

    # 1) Direct player-arrow anchor first (<1.5 ms): immune to square minimaps, CinderPanel offsets & grass Hough noise!
    arrow_xy = _find_minimap_arrow_quad(frame)
    if arrow_xy is not None:
        ax, ay = arrow_xy
        # Fast-path square minimap border (CinderFlightReloaded / ElvUI) without running HoughCircles at all
        sq_box = _measure_square_minimap_box(frame, ax, ay)
        if sq_box is not None:
            return sq_box
        # Check whether a circular bezel agrees with `(ax, ay)` to recover its exact radius
        near_hough: tuple[float, float, float] | None = None
        best_hd = 1e9
        for cx, cy, r, _idx in _find_hough_cands():
            d = math.hypot(cx - ax, cy - ay)
            if d <= max(14.0, 16.0 * scale) and d < best_hd:
                best_hd = d
                near_hough = (cx, cy, r)
        if near_hough is not None:
            return near_hough
        # Borderless or faded-UI minimap: anchor dead-center on the confirmed player arrow
        return (ax, ay, 76.0 * scale)

    # 2) Pick the strongest top-right circular candidate (covers snow / indoor / synthetic circular tests)
    best: tuple[float, float, float] | None = None
    best_score = -1e9
    exp_cx = w - 106.5 * scale
    exp_cy = 115.0 * scale
    exp_r = 74.0 * scale
    for cx, cy, r, idx in _find_hough_cands():
        dist_exp = math.hypot(cx - exp_cx, cy - exp_cy)
        score = -dist_exp - abs(r - exp_r) * 0.65 - idx * 3.0
        if score > best_score:
            best_score = score
            best = (cx, cy, r)
    if best is not None:
        return best

    # 3) Indoor black-void square minimap fallback (no navy disc indoors, no circular bezel)
    return _locate_dark_square_minimap(frame)


def _read_minimap_facing_at(
    frame: np.ndarray,
    cx_f: float,
    cy_f: float,
    scale: float,
    *,
    allow_fallback: bool = True,
    small_scale_tolerant: bool = False,
) -> float | None:
    h, w = frame.shape[:2]
    cx = int(round(cx_f))
    cy = int(round(cy_f))

    t_rad = max(14, int(round(22 * scale)))
    ty0, ty1 = max(0, cy - t_rad), min(h, cy + t_rad)
    tx0, tx1 = max(0, cx - t_rad), min(w, cx + t_rad)
    tight = frame[ty0:ty1, tx0:tx1]
    if tight.size > 0:
        ph, pw = tight.shape[:2]
        pcx, pcy = cx - tx0, cy - ty0
        b, g, r = cv2.split(tight)
        bi, gi, ri = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)
        chroma = np.maximum(np.maximum(bi, gi), ri) - np.minimum(np.minimum(bi, gi), ri)
        gray = cv2.cvtColor(tight, cv2.COLOR_BGR2GRAY)
        # When standing directly beneath/on top of a minimap yellow '?'/'!' pin (e.g. NPC is upstairs
        # or downstairs), the pin covers the center white arrow and clips it into a frozen bogus angle
        # (296/62 deg). Reject occluded readings cleanly so dead-reckoning gyro stays smooth!
        yy_c, xx_c = np.ogrid[:ph, :pw]
        core_mask = ((xx_c - pcx) ** 2 + (yy_c - pcy) ** 2) <= (6.5 * scale) ** 2
        yellow_pin_core = (
            core_mask
            & (ri >= 155)
            & (gi >= 130)
            & (bi <= 110)
            & ((np.minimum(ri, gi) - bi) >= 70)
            & (ri >= gi - 8)
        )
        if int(yellow_pin_core.sum()) >= max(14, int(round(18 * scale * scale))):
            return None
        w_thr = 128 if small_scale_tolerant else 136
        white_neutral = ((b > w_thr) & (g > w_thr) & (r > w_thr) & (chroma < 52)).astype(np.uint8)

        # 1) Find the SINGLE neutral-white arrow component closest to minimap center
        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(white_neutral, connectivity=8)
        best_lbl, best_d = -1, 1e9
        min_area = (
            max(4, int(round(12 * scale * scale)))
            if small_scale_tolerant
            else max(8, int(round(14 * scale * scale)))
        )
        max_area = max(90, int(round(220 * scale * scale)))
        overflow_near_center = False
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            lx, ly = centroids[lbl]
            d = math.hypot(lx - pcx, ly - pcy)
            if area > max_area and d <= 16.0 * scale:
                overflow_near_center = True
                continue
            if not (min_area <= area <= max_area):
                continue
            if d < best_d and d <= 15.0 * scale:
                best_d = d
                best_lbl = lbl

        if best_lbl >= 0:
            comp = labels == best_lbl
            wy, wx = np.nonzero(comp)
            wcx, wcy = float(wx.mean()), float(wy.mean())

            # 2) Detect compact dark-navy pivot disc (real WoW 1.12 arrow tail) or synthetic blue dot
            #    strictly near the white arrow component.
            yy, xx = np.ogrid[:ph, :pw]
            near_navy = ((xx - wcx) ** 2 + (yy - wcy) ** 2) <= (8.5 * scale) ** 2
            near_bright = ((xx - wcx) ** 2 + (yy - wcy) ** 2) <= (14.5 * scale) ** 2
            if small_scale_tolerant:
                navy_disc = (
                    (b >= 30)
                    & (b <= 132)
                    & (r <= 78)
                    & (g <= 84)
                    & ((bi - ri) >= 10)
                    & ((bi - gi) >= 6)
                    & near_navy
                )
            else:
                navy_disc = (
                    (b >= 36)
                    & (b <= 115)
                    & (r <= 62)
                    & (g <= 68)
                    & ((bi - ri) >= 14)
                    & ((bi - gi) >= 9)
                    & near_navy
                )
            blue_bright = (b > 64) & ((bi - ri) > 18) & ((bi - gi) > 14) & near_bright
            max_b_area = max(45, int(round(65 * scale * scale)))
            max_b_span = max(9, int(round(10.5 * scale)))

            def _pick_compact_blue(
                mask: np.ndarray, *, min_b_area: int = 3, max_dist: float = 8.5
            ) -> tuple[float, float, int, np.ndarray] | None:
                if int(mask.sum()) < min_b_area:
                    return None
                bn, blbl, bstats, bcents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
                best_b, best_score = -1, (-1, -1e9, -1e9)
                touch_r = 6.8 * scale
                for bl in range(1, bn):
                    ba = int(bstats[bl, cv2.CC_STAT_AREA])
                    if ba < min_b_area or ba > max_b_area:
                        continue
                    bw_b = int(bstats[bl, cv2.CC_STAT_WIDTH])
                    bh_b = int(bstats[bl, cv2.CC_STAT_HEIGHT])
                    if max(bw_b, bh_b) > max_b_span:
                        continue
                    bx_c, by_c = bcents[bl]
                    bd = math.hypot(bx_c - wcx, by_c - wcy)
                    if 1.8 * scale <= bd <= max_dist * scale:
                        # Prefer a real pivot-sized disc touching the white arrow (bd <= 6.8*scale
                        # and ba >= 10*scale^2) over distant addon pins (CinderQuest/Questie dots),
                        # while never letting a tiny 3-5px chromatic fringe beat a real pivot disc!
                        is_touch = 1 if (bd <= touch_r and ba >= max(8, int(round(10 * scale * scale)))) else 0
                        score = (is_touch, ba if is_touch else (ba - int(bd * 1.5)), -bd)
                        if score > best_score:
                            best_score, best_b = score, bl
                if best_b < 0:
                    return None
                return (
                    float(bcents[best_b][0]),
                    float(bcents[best_b][1]),
                    int(bstats[best_b, cv2.CC_STAT_AREA]),
                    blbl == best_b,
                )

            min_navy_area = (
                max(4, int(round(10 * scale * scale)))
                if small_scale_tolerant
                else max(8, int(round(12 * scale * scale)))
            )
            pivot_hit = _pick_compact_blue(navy_disc, min_b_area=min_navy_area, max_dist=8.5)
            is_real_navy = pivot_hit is not None
            if pivot_hit is None:
                pivot_hit = _pick_compact_blue(blue_bright, min_b_area=3, max_dist=14.5)
            if (
                pivot_hit is None
                and small_scale_tolerant
                and best_d <= 9.5 * scale
                and float(np.median(gray)) >= 80.0
            ):
                # 720p H.264 4:2:0 chroma bleed over warm red/orange desert terrain (Barrens/Durotar)
                # washes the blue channel out of the tiny 3x3 dark-navy pivot disc, leaving a crisp
                # low-chroma dark pivot core directly touching the white tip near minimap center.
                dark_pivot = (
                    (gray <= 78)
                    & (chroma <= 34)
                    & (~comp)
                    & (((xx - wcx) ** 2 + (yy - wcy) ** 2) <= (6.0 * scale) ** 2)
                )
                dp_hit = _pick_compact_blue(dark_pivot, min_b_area=3, max_dist=6.0)
                if dp_hit is not None:
                    dpx, dpy, dpa, dpm = dp_hit
                    if dpa <= max(18, int(round(24 * scale * scale))):
                        comb_y, comb_x = np.nonzero(comp | dpm)
                        span_x = int(comb_x.max() - comb_x.min() + 1)
                        span_y = int(comb_y.max() - comb_y.min() + 1)
                        if max(span_x, span_y) <= max(12, int(round(15.5 * scale))):
                            pivot_hit = dp_hit

            blue_ang: float | None = None
            tip_ang: float | None = None
            if pivot_hit is not None:
                bcx, bcy, ba, bmask = pivot_hit
                dx = wcx - bcx
                dy = wcy - bcy
                if 0.8 <= math.hypot(dx, dy) <= 14.5 * scale:
                    blue_ang = round(math.degrees(math.atan2(dx, -dy)) % 360.0, 1)
                if is_real_navy:
                    # Include shaded left bevel of the real arrow without bleeding into bright indoor stone floor.
                    bg_med = float(np.median(gray[~comp & (~bmask)])) if int((~comp & (~bmask)).sum()) >= 16 else 40.0
                    soft_thr = 128 if bg_med >= 68.0 else 104
                    soft_w = ((gray >= soft_thr) & (chroma < 46) & (~bmask)).astype(np.uint8)
                    _, slbl, _, _ = cv2.connectedComponentsWithStats(soft_w, connectivity=8)
                    ov = slbl[comp]
                    ov = ov[ov > 0]
                    scomp = comp
                    if ov.size:
                        vals, cnts = np.unique(ov, return_counts=True)
                        cand = slbl == int(vals[np.argmax(cnts)])
                        if int(cand.sum()) <= max_area:
                            scomp = cand
                    sy, sx = np.nonzero(scomp)
                    dists = np.hypot(sx - bcx, sy - bcy)
                    min_tip_d = (2.2 if small_scale_tolerant else 3.0) * scale
                    keep = (dists >= min_tip_d) & (dists <= 12.5 * scale)
                    if int(keep.sum()) >= (4 if small_scale_tolerant else 6):
                        kx, ky, kd = sx[keep], sy[keep], dists[keep]
                        k_top = max(4 if small_scale_tolerant else 5, min(9, len(kd) // 6))
                        top = np.argsort(kd)[-k_top:]
                        # Pure geometric distance weighting (no brightness kg) eliminates 3D bevel pull
                        weights = kd[top] ** 2
                        tx = float(np.average(kx[top], weights=weights))
                        ty = float(np.average(ky[top], weights=weights))
                        tip_ang = round(math.degrees(math.atan2(tx - bcx, -(ty - bcy))) % 360.0, 1)

            # 3) Pure-white notched-dart shape correlation.
            #    When the compact dark-navy pivot disc is present, match on the full symmetric dart
            #    (`scomp` including shaded bevel) within +/-60 deg of `tip_ang` so lit-half bias can
            #    neither flip +120 deg nor systematically pull the heading CCW by 3-5 deg.
            tpl_ang: float | None = None
            tpl_iou = 0.0
            tpl_asym = 0.0
            tpl_src = scomp if (is_real_navy and tip_ang is not None) else comp
            canvas = _normalize_arrow_mask(tpl_src.astype(np.float32), out_size=21)
            if canvas is not None:
                best_a, best_iou = 0, -1.0
                anchor = tip_ang if tip_ang is not None else blue_ang
                if is_real_navy and anchor is not None:
                    for delta in range(-60, 62, 2):
                        ang = int(round(anchor + delta)) % 360
                        tpl = _indoor_arrow_template(ang)
                        iou = float((canvas * tpl).sum()) / max(1.0, float(np.maximum(canvas, tpl).sum()))
                        if iou > best_iou:
                            best_iou, best_a = iou, ang
                else:
                    for ang in range(0, 360, 10):
                        tpl = _indoor_arrow_template(ang)
                        iou = float((canvas * tpl).sum()) / max(1.0, float(np.maximum(canvas, tpl).sum()))
                        if iou > best_iou:
                            best_iou, best_a = iou, ang
                    for delta in range(-8, 10, 2):
                        ang = (best_a + delta) % 360
                        tpl = _indoor_arrow_template(ang)
                        iou = float((canvas * tpl).sum()) / max(1.0, float(np.maximum(canvas, tpl).sum()))
                        if iou > best_iou:
                            best_iou, best_a = iou, ang
                opp_tpl = _indoor_arrow_template((best_a + 180) % 360)
                opp_iou = float((canvas * opp_tpl).sum()) / max(1.0, float(np.maximum(canvas, opp_tpl).sum()))
                tpl_ang, tpl_iou, tpl_asym = float(best_a), best_iou, best_iou - opp_iou

            if tip_ang is not None:
                if tpl_ang is not None and tpl_iou >= 0.78:
                    diff = (tpl_ang - tip_ang + 180.0) % 360.0 - 180.0
                    if abs(diff) <= 10.0:
                        return round((tip_ang + 0.12 * diff) % 360.0, 1)
                return tip_ang
            if tpl_ang is not None and tpl_iou >= 0.52 and tpl_asym >= 0.12:
                if blue_ang is not None:
                    diff = (blue_ang - tpl_ang + 180.0) % 360.0 - 180.0
                    if abs(diff) <= 38.0:
                        return round((tpl_ang + 0.5 * diff) % 360.0, 1)
                # Blue ring missing OR contaminated by indoor blue floor/icon -> trust pure white dart!
                return round(tpl_ang, 1)
            if blue_ang is not None:
                return blue_ang
            if tpl_ang is not None and tpl_iou >= 0.48 and tpl_asym >= 0.10:
                return round(tpl_ang, 1)

        elif overflow_near_center and float(np.median(gray)) >= 125.0:
            # Bright snow / pale sand / white marble minimap terrain: white arrow merges with the
            # bright terrain, so isolate the arrow via its dark 1px outline ring around center!
            bg_med = float(np.median(gray))
            dark_thr = min(110.0, bg_med - 42.0)
            dark_mask = (gray <= dark_thr).astype(np.uint8)
            dn, dlbl, dstats, dcents = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
            best_dl, best_dd = -1, 1e9
            min_da = max(10, int(round(20 * scale * scale)))
            max_da = max(95, int(round(180 * scale * scale)))
            for dl in range(1, dn):
                da = int(dstats[dl, cv2.CC_STAT_AREA])
                dw_d = int(dstats[dl, cv2.CC_STAT_WIDTH])
                dh_d = int(dstats[dl, cv2.CC_STAT_HEIGHT])
                if not (min_da <= da <= max_da):
                    continue
                if max(dw_d, dh_d) > max(15, int(round(20 * scale))):
                    continue
                lx, ly = dcents[dl]
                dd = math.hypot(lx - pcx, ly - pcy)
                if dd < best_dd and dd <= 9.0 * scale:
                    best_dd = dd
                    best_dl = dl
            if best_dl >= 0:
                ring_u8 = (dlbl == best_dl).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(ring_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    filled = np.zeros_like(ring_u8)
                    cv2.drawContours(filled, cnts, -1, 255, thickness=-1)
                    inside = filled > 0
                    bright_core = inside & (gray >= max(145.0, bg_med - 12.0)) & (chroma < 48)
                    dark_tail = inside & (gray <= min(72.0, dark_thr - 18.0))
                    if int(bright_core.sum()) >= 4 and int(dark_tail.sum()) >= 3:
                        by_w, bx_w = np.nonzero(bright_core)
                        by_d, bx_d = np.nonzero(dark_tail)
                        dx = float(bx_w.mean() - bx_d.mean())
                        dy = float(by_w.mean() - by_d.mean())
                        sep = math.hypot(dx, dy)
                        if 1.4 * scale <= sep <= 10.5 * scale:
                            return round(math.degrees(math.atan2(dx, -dy)) % 360.0, 1)

        if allow_fallback:
            # Fallback for simple tight synthetic white+blue dot arrows (e.g. unit test fixtures)
            white = (b > 132) & (g > 132) & (r > 132)
            blue = (b > 64) & ((bi - ri) > 18) & ((bi - gi) > 10)
            if int(white.sum()) >= 8 and int(blue.sum()) >= 3:
                wy, wx = np.nonzero(white)
                by, bx = np.nonzero(blue)
                dx = float(wx.mean() - bx.mean())
                dy = float(wy.mean() - by.mean())
                sep = math.hypot(dx, dy)
                if 0.8 <= sep <= 14.5 * scale:
                    return round(math.degrees(math.atan2(dx, -dy)) % 360.0, 1)

    if not allow_fallback:
        return None
    rad = max(12, int(round(24 * scale)))
    y0, y1 = max(0, cy - rad), min(h, cy + rad)
    x0, x1 = max(0, cx - rad), min(w, cx + rad)
    patch = frame[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    return _read_indoor_minimap_arrow(patch)


@_once_per_frame
def read_minimap_facing(frame: np.ndarray) -> float | None:
    """Read player compass heading (0=North, clockwise) from the Vanilla/Classic minimap arrow.

    Fast-paths stock Vanilla UI coordinates `(w - 106.5*s, 115*s)` first; if no arrow is locked
    there (e.g., 16:9 resolution or non-1.0 WoW UI scale), automatically locates the circular
    minimap bezel via `locate_minimap_circle()` and rescales to match.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return None
    scale = h / 960.0
    stock_cx = w - 106.5 * scale
    stock_cy = 115.0 * scale

    # 1) Try strict connected-component arrow at stock location first
    strict_hit = _read_minimap_facing_at(frame, stock_cx, stock_cy, scale, allow_fallback=False)
    if strict_hit is not None:
        return strict_hit

    # 2) Auto-locate round or square minimap for 16:9 / CinderFlightReloaded / custom UI scale
    circ = locate_minimap_circle(frame)
    if circ is not None:
        mm_cx, mm_cy, mm_r = circ
        mm_scale = max(0.45, min(1.8, mm_r / 74.0))
        # Cap arrow search scale to viewport scale * 1.15 so a 1.25x square minimap does not bloat
        # the pivot search radius into neighboring CinderQuest/Questie objective pins (100 deg alias!).
        arrow_scale = min(mm_scale, scale * 1.15)
        if math.hypot(mm_cx - stock_cx, mm_cy - stock_cy) >= 4.0 or mm_scale < 0.85:
            auto_hit = _read_minimap_facing_at(
                frame,
                mm_cx,
                mm_cy,
                arrow_scale,
                allow_fallback=True,
                small_scale_tolerant=(arrow_scale < 0.85),
            )
            if auto_hit is None and abs(arrow_scale - scale) > 0.12:
                auto_hit = _read_minimap_facing_at(
                    frame,
                    mm_cx,
                    mm_cy,
                    scale,
                    allow_fallback=True,
                    small_scale_tolerant=(scale < 0.85),
                )
            if auto_hit is not None:
                return auto_hit

    # 3) Legacy synthetic & indoor fallback at stock coordinates
    return _read_minimap_facing_at(frame, stock_cx, stock_cy, scale, allow_fallback=True)


def read_minimap_objective_bearing(frame: np.ndarray | None) -> float | None:
    """Detect the WoW 1.12 minimap inner-rim objective/corpse/POI tracking arrow bearing (0=N, CW).

    WoW 1.12 draws a second silver+dark-navy tracking arrow orbiting right inside the minimap
    bezel (`r ≈ 72 * scale` from `(w - 107*s, 113*s)`) whenever a tracked quest, corpse, or town
    POI lies off the minimap edge. Reading it with pure OpenCV (<0.5 ms) lets the bot distinguish
    the player's own facing arrow from the objective direction and bias dead-end cliff escapes back
    toward the objective hemisphere instead of spiraling deeper into mountains.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return None
    scale = h / 960.0
    cx = w - 107.0 * scale
    cy = 113.0 * scale
    rad = int(round(82 * scale))
    x0, x1 = max(0, int(round(cx)) - rad), min(w, int(round(cx)) + rad)
    y0, y1 = max(0, int(round(cy)) - rad), min(h, int(round(cy)) + rad)
    patch = frame[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    ph, pw = patch.shape[:2]
    pcx, pcy = cx - x0, cy - y0
    yy, xx = np.ogrid[:ph, :pw]
    rr = np.hypot(xx - pcx, yy - pcy)
    ring = (rr >= 60.0 * scale) & (rr <= 79.0 * scale)

    b, g, r = cv2.split(patch)
    bi, gi, ri = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)
    chroma = np.maximum(np.maximum(bi, gi), ri) - np.minimum(np.minimum(bi, gi), ri)
    silver = ring & (b > 122) & (g > 122) & (r > 122) & (chroma < 46)
    navy_all = (
        (b >= 42)
        & (b <= 155)
        & (r <= 115)
        & (g <= 120)
        & ((bi - ri) >= 14)
        & ((bi - gi) >= 9)
    )

    n_lbl, _labels, stats, cents = cv2.connectedComponentsWithStats(silver.astype(np.uint8), connectivity=8)
    best_score = -1.0
    best_xy: tuple[float, float] | None = None
    min_sa = max(12, int(round(20 * scale * scale)))
    max_sa = max(80, int(round(130 * scale * scale)))
    max_span = max(16, int(round(20 * scale)))
    min_navy = max(12, int(round(20 * scale * scale)))
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if not (min_sa <= area <= max_sa):
            continue
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) > max_span:
            continue
        bx, by = float(cents[lbl][0]), float(cents[lbl][1])
        dist = math.hypot(bx - pcx, by - pcy)
        if not (63.0 * scale <= dist <= 77.5 * scale):
            continue
        x_a, y_a = max(0, int(stats[lbl, 0]) - 2), max(0, int(stats[lbl, 1]) - 2)
        x_b, y_b = min(pw, int(stats[lbl, 0]) + bw + 2), min(ph, int(stats[lbl, 1]) + bh + 2)
        n_cnt = int(navy_all[y_a:y_b, x_a:x_b].sum())
        if n_cnt < min_navy:
            continue
        score = float(area) + float(n_cnt) * 0.8 - abs(dist - 72.4 * scale) * 4.0
        if score > best_score:
            best_score = score
            best_xy = (bx, by)
    if best_xy is None:
        return None
    dx = best_xy[0] - pcx
    dy = best_xy[1] - pcy
    return round(math.degrees(math.atan2(dx, -dy)) % 360.0, 1)


def detect_minimap_pivot(frame: np.ndarray | None) -> tuple[float, float] | None:
    """Return full-frame `(x, y)` of the player minimap arrow's dark-navy pivot disc if visible."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return None
    scale = h / 960.0
    cx = int(round(w - 107.0 * scale))
    cy = int(round(113.0 * scale))
    def _find_pivot_at(cx_i: int, cy_i: int, sc: float) -> tuple[float, float] | None:
        rad = max(12, int(round(16 * sc)))
        x0, x1 = max(0, cx_i - rad), min(w, cx_i + rad)
        y0, y1 = max(0, cy_i - rad), min(h, cy_i + rad)
        patch = frame[y0:y1, x0:x1]
        if patch.size == 0:
            return None
        b, g, r = cv2.split(patch)
        bi, gi, ri = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)
        navy = (
            (b >= 36)
            & (b <= 125)
            & (r <= 72)
            & (g <= 78)
            & ((bi - ri) >= 14)
            & ((bi - gi) >= 9)
        )
        n_lbl, _lbl, stats, cents = cv2.connectedComponentsWithStats(navy.astype(np.uint8), connectivity=8)
        best_a, best_xy = 0, None
        min_a = max(6, int(round(10 * sc * sc)))
        max_a = max(48, int(round(72 * sc * sc)))
        for lbl in range(1, n_lbl):
            a = int(stats[lbl, cv2.CC_STAT_AREA])
            if min_a <= a <= max_a and a > best_a:
                best_a = a
                best_xy = (x0 + float(cents[lbl][0]), y0 + float(cents[lbl][1]))
        return best_xy

    hit = _find_pivot_at(cx, cy, scale)
    if hit is not None:
        return hit
    circ = locate_minimap_circle(frame)
    if circ is not None and math.hypot(circ[0] - cx, circ[1] - cy) >= 6.0:
        return _find_pivot_at(int(round(circ[0])), int(round(circ[1])), scale)
    return None


def dim_hostile_bars(frame: np.ndarray, bright: list) -> list[tuple[int,int,int,int]]:
    """Unselected red bars fade when the client highlights a target (including CinderPlates Slate).
    Restrict this second pass to flat, wide bars to exclude text and terrain.
    """
    h,w = frame.shape[:2]
    top = int(.15*h)
    roi = frame[top:int(.79*h)]
    if not roi.size:
        return []
    gray = None
    rh = roi.shape[0]
    bars = []
    for is_cp in (False, True):
        # Only run morphology for colours actually present in the frame.
        if is_cp:
            mask = cv2.inRange(roi, (0, 0, 66), (44, 50, 150))
            if not cv2.countNonZero(mask):
                continue
            kernel = np.ones((2, 7), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        else:
            mask = cv2.inRange(roi, (0, 0, 85), (62, 62, 150))
            if not cv2.countNonZero(mask):
                continue
            kernel = np.ones((2, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        if cv2.countNonZero(mask) < 60:
            continue
        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x,y,bw,bh = cv2.boundingRect(c)
            min_w = .052*w if is_cp else .070*w
            min_asp = 6.0 if is_cp else 9.0
            max_h = .024*h if is_cp else .014*h
            if not (min_w <= bw <= .132*w and max(3,.003*h) <= bh <= max_h and bw >= min_asp*bh):
                continue
            cx,cy = x+bw//2, top+y+bh//2
            if cx>.76*w and (cy<.34*h or cy>.54*h):
                continue
            if any(abs(cx-u)<.55*bw and abs(cy-v)<max(12,2*bh) for u,v,_,_ in bright+bars):
                continue
            if cv2.countNonZero(mask[y:y+bh,x:x+bw]) < .56*bw*bh:
                continue
            b,g,r,_ = cv2.mean(roi[y:y+bh,x:x+bw],mask=mask[y:y+bh,x:x+bw])
            if r-max(b,g) <= (46 if is_cp else 58):
                continue
            if is_cp:
                if gray is None:
                    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                above = gray[max(0, y - 3) : max(1, y), x : x + bw]
                below = gray[min(rh - 1, y + bh) : min(rh, y + bh + 3), x : x + bw]
                border_min = min(
                    float(above.mean()) if above.size else 255.0,
                    float(below.mean()) if below.size else 255.0,
                )
                if border_min > 74.0:
                    continue
            bars.append((cx,cy,bw,bh))
    return bars


def dim_neutral_bars(frame: np.ndarray, bright: list) -> list[tuple[int, int, int, int]]:
    """Unselected yellow neutral nameplate bars fade to olive-gold (~60% alpha) when another unit is targeted.

    Supports both WoW 1.12 dimmed yellow bars (`RGB~(110,105,16)`) and Classic Era 1.14 CinderPlates
    Slate unselected neutral bars (`RGB~(126,88,22)`, `R-G~38`), using strict horizontal bar geometry,
    high interior fill, and dark 1-3px border directly above/below so grass/rocks/UI never false-trigger.
    """
    h, w = frame.shape[:2]
    top = int(0.075 * h)
    bot = int(0.76 * h)
    x_left = int(0.08 * w)
    x_right = int(0.88 * w)
    roi = frame[top:bot, x_left:x_right]
    if not roi.size:
        return []
    # Fast C++ SIMD uint8 masking (~1.5ms at 1280x960)
    in_rng = cv2.inRange(roi, (0, 74, 82), (48, 162, 175))
    if cv2.countNonZero(in_rng) < 70:
        return []
    b, g, r = cv2.split(roi)
    rg_ok = (cv2.subtract(r, g) <= 48) & (cv2.subtract(g, r) <= 18)
    chroma_ok = cv2.subtract(cv2.min(r, g), b) >= 52
    mask = ((in_rng > 0) & rg_ok & chroma_ok).astype(np.uint8) * 255
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    rh = gray.shape[0]
    # Open horizontally by 9px to keep ONLY genuine flat horizontal health bars while breaking off
    # grass speckles & floating overhead yellow text; check RETR_CCOMP before close so sunny yellow
    # grass never bridges across the 2-3px dark border of a CinderPlates bar!
    bar_open = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 9), np.uint8))
    bar_closed = cv2.morphologyEx(bar_open, cv2.MORPH_CLOSE, np.ones((2, 7), np.uint8))
    bars: list[tuple[int, int, int, int]] = []
    for bar_only, retr in ((bar_open, cv2.RETR_CCOMP), (bar_closed, cv2.RETR_EXTERNAL)):
        if cv2.countNonZero(bar_only) < 60:
            continue
        contours, _ = cv2.findContours(bar_only, retr, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if not (0.052 * w <= bw <= 0.138 * w and max(3, int(0.004 * h)) <= bh <= int(0.025 * h)):
                continue
            if bw < 6.0 * max(1, bh):
                continue
            fill = float(cv2.countNonZero(bar_only[y : y + bh, x : x + bw])) / max(1.0, float(bw * bh))
            if fill < 0.62:
                continue
            above = gray[max(0, y - 3) : max(1, y), x : x + bw]
            below = gray[min(rh - 1, y + bh) : min(rh, y + bh + 3), x : x + bw]
            border_min = min(
                float(above.mean()) if above.size else 255.0,
                float(below.mean()) if below.size else 255.0,
            )
            if border_min > 78.0:
                continue
            cx = x_left + x + bw // 2
            cy = top + y + bh // 2
            # Exclude top-left player+target frames, top-right minimap, and bottom-right Quest Tracker / KTM
            if cx < int(w * 0.48) and cy < int(h * 0.14):
                continue
            if cx > int(w * 0.76) and cy < int(h * 0.34):
                continue
            if cx > int(w * 0.62) and cy > int(h * 0.54):
                continue
            if any(abs(cx - u) < 0.55 * bw and abs(cy - v) < max(14, 2 * bh) for u, v, _, _ in bright + bars):
                continue
            bars.append((cx, cy, bw, bh))
    ref_x, ref_y = w * 0.5, h * 0.48
    bars.sort(key=lambda item: (item[0] - ref_x) ** 2 + (item[1] - ref_y) ** 2)
    return bars


def detect_enemy_nameplates(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect red (hostile) and yellow (neutral) horizontal enemy nameplate bars in 3D playfield.

    Returns [(cx, cy, w, h), ...] sorted by proximity to screen center.
    """
    h, w = frame.shape[:2]
    y_top = int(h * 0.075)  # catches close-up/tall mobs whose nameplate rises near top of viewport
    y_bot = int(h * 0.80)
    x_left = int(w * 0.08)
    x_right = int(w * 0.88)
    roi = frame[y_top:y_bot, x_left:x_right]
    if roi.size == 0:
        return []
    # Fast C++ SIMD uint8 masking (~6ms at 1080p vs ~65ms int16 Python math):
    # Classic hostile (bright red) + Classic Era / CinderPlates Slate textured hostile red
    # (`colorHostile={0.7,0.2,0.1}` * `XPerl_StatusBar4` -> R~108..150, G~30..45, B~15..25)
    # and neutral yellow-gold (`colorNeutral={1.0,0.8,0.0}` * texture -> R~145..255, G~115..220, B<65).
    red = cv2.inRange(roi, (0, 0, 146), (79, 79, 255))
    shaded = cv2.inRange(roi, (0, 0, 92), (52, 62, 255))
    yellow = cv2.inRange(roi, (0, 108, 136), (64, 255, 255))
    has_red = cv2.countNonZero(red)
    has_shaded = cv2.countNonZero(shaded)
    has_yellow = cv2.countNonZero(yellow)
    if not (has_red or has_shaded or has_yellow):
        return []
    b, g, r = cv2.split(roi)
    gray = None
    r_sub_g = cv2.subtract(r, g)
    passes = []
    if has_red or has_shaded:
        r_sub_b = cv2.subtract(r, b)
        for mode, mask, enabled, min_g, min_b, kernel in (
            ("bright_red", red, has_red, 81, 81, 5),
            ("shaded_red", shaded, has_shaded, 56, 68, 9),
        ):
            if enabled:
                mask &= cv2.compare(r_sub_g, min_g, cv2.CMP_GE)
                mask &= cv2.compare(r_sub_b, min_b, cv2.CMP_GE)
                closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, kernel), np.uint8))
                passes.append((mode, closed, cv2.RETR_EXTERNAL))

    scale = w / 1280.0
    min_w, max_w = max(18, int(35 * scale)), int(180 * scale)
    min_h, max_h = max(3, int(4 * scale)), max(12, int(20 * scale))
    results: list[tuple[int, int, int, int]] = []
    rh = roi.shape[0]
    if has_yellow:
        yellow &= cv2.compare(cv2.subtract(g, r), 14, cv2.CMP_LE)
        yellow &= cv2.compare(r_sub_g, 70, cv2.CMP_LE)
        yellow &= cv2.compare(cv2.subtract(cv2.min(r, g), b), 94, cv2.CMP_GE)
        # Inspect unbridged bars first, then close small USB capture gaps.
        open_w = max(5, int(round(9 * min(1.0, scale))))
        opened = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, np.ones((2, open_w), np.uint8))
        passes.append(("yellow", opened, cv2.RETR_CCOMP))
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((2, 5), np.uint8))
        passes.append(("yellow", closed, cv2.RETR_EXTERNAL))
    for mode, mask, retr in passes:
        if cv2.countNonZero(mask) < min_w * min_h // 2:
            continue
        contours, _ = cv2.findContours(mask, retr, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
                continue
            min_aspect = 4.5 if mode == "shaded_red" else (4.2 if mode == "yellow" else 3.0)
            aspect = bw / max(1, bh)
            if aspect < min_aspect:
                continue
            # Ultra-thin dimmed 1.12 hostile bars (aspect > 15, e.g. 124x6) belong to dim_hostile_bars
            # so they retain dim=True; thicker CinderPlates Slate bars (aspect ~8-12) stay bright!
            if mode == "shaded_red" and aspect > 15.0:
                continue
            fill = float(cv2.countNonZero(mask[by : by + bh, bx : bx + bw])) / max(1.0, float(bw * bh))
            if fill < (0.62 if mode == "yellow" else (0.58 if mode == "shaded_red" else 0.55)):
                continue
            if mode in ("yellow", "shaded_red"):
                if gray is None:
                    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                # Must have either a dark 1-3px nameplate border directly above/below the bar
                # OR CinderPlates' Slate Ember orange highlight border on the selected target
                # (paired with a smooth flat bar interior so sunlit grass never false-triggers).
                above = gray[max(0, by - 3) : max(1, by), bx : bx + bw]
                below = gray[min(rh - 1, by + bh) : min(rh, by + bh + 3), bx : bx + bw]
                border_min = min(
                    float(above.mean()) if above.size else 255.0,
                    float(below.mean()) if below.size else 255.0,
                )
                if border_min > (78.0 if mode == "shaded_red" else 84.0):
                    if mode != "yellow":
                        continue
                    inner_gray = gray[by : by + bh, bx : bx + bw]
                    inner_std = float(inner_gray.std()) if inner_gray.size else 99.0
                    inner_b = float(b[by : by + bh, bx : bx + bw].mean()) if inner_gray.size else 99.0
                    a_roi = roi[max(0, by - 2) : max(1, by), bx : bx + bw]
                    b_roi = roi[min(rh - 1, by + bh) : min(rh, by + bh + 2), bx : bx + bw]
                    ember = False
                    for edge in (a_roi, b_roi):
                        if edge.size >= 9:
                            eb, eg, er = edge[:, :, 0].mean(), edge[:, :, 1].mean(), edge[:, :, 2].mean()
                            if er >= 145.0 and (er - eg) >= 34.0 and (er - eb) >= 85.0:
                                ember = True
                                break
                    if not (ember and inner_std <= 18.0 and inner_b <= 22.0):
                        continue
            cx = x_left + bx + bw // 2
            cy = y_top + by + bh // 2
            # Exclude top-left player+target unit frames, top-right minimap, and bottom-right tracker/KTM
            if cx < int(w * 0.48) and cy < int(h * 0.14):
                continue
            if cx > int(w * 0.76) and cy < int(h * 0.34):
                continue
            if cx > int(w * 0.62) and cy > int(h * 0.54):
                continue
            if any(abs(cx - ex) < max(18, int(0.5 * bw)) and abs(cy - ey) < max(14, 2 * bh) for ex, ey, _, _ in results):
                continue
            results.append((cx, cy, bw, bh))
    ref_x, ref_y = w * 0.5, h * 0.48
    results.sort(key=lambda item: (item[0] - ref_x) ** 2 + (item[1] - ref_y) ** 2)
    return results


def detect_combat_green_nameplates(
    frame: np.ndarray, existing: list[tuple[int, int, int, int]]
) -> list[tuple[int, int, int, int]]:
    """Detect CinderPlates threat-held bright-green active combat bars (used ONLY while in combat).

    CinderPlates colors an engaged enemy's nameplate green when the player holds threat, even while
    partially depleted. Strict dark border + horizontal fill checks exclude grass and foliage.
    """
    h, w = frame.shape[:2]
    y_top = int(h * 0.09)
    y_bot = int(h * 0.78)
    x_left = int(w * 0.08)
    x_right = int(w * 0.88)
    roi = frame[y_top:y_bot, x_left:x_right]
    if roi.size == 0:
        return []
    b, g, r = cv2.split(roi)
    g_sub_r = cv2.subtract(g, r)
    g_sub_b = cv2.subtract(g, b)
    grn_rng = cv2.inRange(roi, (0, 115, 0), (95, 255, 105))
    grn_mask = ((grn_rng > 0) & (g_sub_r >= 46) & (g_sub_b >= 50)).astype(np.uint8) * 255
    if cv2.countNonZero(grn_mask) < 40:
        return []
    scale = w / 1280.0
    open_w = max(4, int(round(7 * min(1.0, scale))))
    bars_mask = cv2.morphologyEx(grn_mask, cv2.MORPH_OPEN, np.ones((2, open_w), np.uint8))
    bars_mask = cv2.morphologyEx(bars_mask, cv2.MORPH_CLOSE, np.ones((2, 5), np.uint8))
    if cv2.countNonZero(bars_mask) < 40:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    rh = gray.shape[0]
    min_w, max_w = max(10, int(16 * scale)), int(180 * scale)
    min_h, max_h = max(3, int(4 * scale)), max(12, int(20 * scale))
    out: list[tuple[int, int, int, int]] = []
    contours, _ = cv2.findContours(bars_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        if bw / max(1, bh) < 1.5:
            continue
        fill = float(cv2.countNonZero(bars_mask[by : by + bh, bx : bx + bw])) / max(1.0, float(bw * bh))
        if fill < 0.60:
            continue
        above = gray[max(0, by - 3) : max(1, by), bx : bx + bw]
        below = gray[min(rh - 1, by + bh) : min(rh, by + bh + 3), bx : bx + bw]
        border_min = min(
            float(above.mean()) if above.size else 255.0,
            float(below.mean()) if below.size else 255.0,
        )
        if border_min > 105.0:
            continue
        cx = x_left + bx + bw // 2
        cy = y_top + by + bh // 2
        if cx < int(w * 0.48) and cy < int(h * 0.14):
            continue
        if cx > int(w * 0.76) and cy < int(h * 0.34):
            continue
        if cx > int(w * 0.62) and cy > int(h * 0.54):
            continue
        if any(abs(cx - ex) < max(18, int(0.5 * bw)) and abs(cy - ey) < max(14, 2 * bh) for ex, ey, _, _ in existing + out):
            continue
        out.append((cx, cy, bw, bh))
    ref_x, ref_y = w * 0.5, h * 0.48
    out.sort(key=lambda item: (item[0] - ref_x) ** 2 + (item[1] - ref_y) ** 2)
    return out


QUEST_MARKER_LABELS_ZH: dict[str, str] = {
    "gold_bang": "黄色叹号(可接任务)",
    "gold_qmark": "黄色问号(可交任务)",
    "silver_qmark": "灰色问号(任务进行中)",
    "silver_bang": "灰色叹号(已接/暂不可接)",
}


@dataclass(frozen=True)
class QuestMarker:
    """Detected overhead golden/silver '!' (available) or '?' (turn-in/in-progress) quest icon."""

    cx: int
    cy: int
    bw: int
    bh: int
    bottom: int
    click_x: int
    click_y: int
    score: float
    has_dot: bool = False
    kind: str = "gold_bang"  # gold_bang | gold_qmark | silver_qmark | silver_bang

    @property
    def actionable(self) -> bool:
        return self.kind in ("gold_bang", "gold_qmark")


def _classify_marker_glyph(tight: np.ndarray, *, is_gold: bool) -> str:
    """Distinguish narrow straight '!' stem from wider hooked '?' using upper-body geometry."""
    bh, bw = tight.shape[:2]
    aspect = bh / max(1.0, float(bw))
    up_h = max(3, int(round(bh * 0.62)))
    upper = tight[:up_h, :]
    up_fill = float(upper.mean()) if upper.size else 0.0
    # Measure horizontal concavity under the left side of a '?' hook (rows 22%..52%, cols 0%..42%)
    mid_y0, mid_y1 = max(1, int(round(bh * 0.22))), max(2, int(round(bh * 0.52)))
    mid_x1 = max(1, int(round(bw * 0.42)))
    left_cavity_fill = float(tight[mid_y0:mid_y1, :mid_x1].mean()) if tight[mid_y0:mid_y1, :mid_x1].size else 1.0
    top_span_rows = tight[: max(2, int(round(bh * 0.24))), :]
    top_cols = np.nonzero(top_span_rows.any(axis=0))[0]
    top_width_frac = (int(top_cols.max() - top_cols.min() + 1) / max(1.0, float(bw))) if top_cols.size else 0.0
    # '!' is tall & narrow (aspect >= 2.28) with solid upper stem (up_fill >= 0.50);
    # '?' is wider (aspect < 2.28) or has a curved hook leaving an empty left cavity below the arch.
    is_bang = (aspect >= 2.28 and up_fill >= 0.48) or (aspect >= 2.55 and left_cavity_fill >= 0.28)
    if top_width_frac >= 0.72 and left_cavity_fill <= 0.18 and aspect < 2.45:
        is_bang = False
    if is_gold:
        return "gold_bang" if is_bang else "gold_qmark"
    return "silver_bang" if is_bang else "silver_qmark"


def detect_silver_quest_markers(frame: np.ndarray) -> list[QuestMarker]:
    """Detect overhead silver/grey '?' (in-progress quest) and '!' (unavailable) icons above NPCs."""
    if frame is None or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return []

    y_top = int(h * 0.03)
    y_bot = int(h * 0.62)
    x_left = int(w * 0.08)
    x_right = int(w * 0.96)
    roi = frame[y_top:y_bot, x_left:x_right]
    if roi.size == 0:
        return []

    b, g, r = cv2.split(roi)
    ri, gi, bi = r.astype(np.int16), g.astype(np.int16), b.astype(np.int16)
    mx = np.maximum(np.maximum(ri, gi), bi)
    mn = np.minimum(np.minimum(ri, gi), bi)
    chroma = mx - mn
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Pure luminous silver/white icon (includes shaded silver curves while rejecting colored glows)
    silver_mask = ((mn >= 150) & (mx >= 168) & (chroma <= 24)).astype(np.uint8) * 255
    v_gap = max(3, int(round(h * 0.012)))
    h_gap = max(3, int(round(w * 0.005)))
    merged = cv2.dilate(silver_mask, np.ones((v_gap * 2 + 1, h_gap), np.uint8), iterations=1)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_h = max(14, int(h * 0.022))
    max_h = max(40, int(h * 0.165))
    min_w = max(5, int(w * 0.006))
    max_w = max(24, int(w * 0.070))
    min_px = max(26, int(round((w * h) / (1280.0 * 960.0) * 42)))
    rh, rw = silver_mask.shape

    raw_sboxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        sub = silver_mask[by : by + bh, bx : bx + bw] > 0
        ys, xs = np.nonzero(sub)
        if xs.size < 10:
            continue
        tx0, tx1 = int(xs.min()), int(xs.max())
        ty0, ty1 = int(ys.min()), int(ys.max())
        raw_sboxes.append((bx + tx0, by + ty0, tx1 - tx0 + 1, ty1 - ty0 + 1))

    # Pair close-up giant silver '?'/'!' upper hook/stem with its lower dot (gap up to 35px)
    used_sdots: set[int] = set()
    cand_sboxes: list[tuple[int, int, int, int, bool]] = []
    for i, (bx1, by1, bw1, bh1) in enumerate(raw_sboxes):
        if i in used_sdots:
            continue
        cx1 = bx1 + bw1 * 0.5
        bot1 = by1 + bh1
        best_j, best_gap = -1, 1e9
        for j, (bx2, by2, bw2, bh2) in enumerate(raw_sboxes):
            if j == i or j in used_sdots:
                continue
            gap = by2 - bot1
            if gap <= 0 or gap > max(18, int(bh1 * 0.85)):
                continue
            cx2 = bx2 + bw2 * 0.5
            if abs(cx1 - cx2) > max(14, bw1 * 0.65):
                continue
            if bw2 > max(bw1 * 1.15, 26) or bh2 > max(bh1 * 0.65, 26):
                continue
            if gap < best_gap:
                best_gap, best_j = gap, j
        if best_j >= 0:
            used_sdots.add(best_j)
            bx2, by2, bw2, bh2 = raw_sboxes[best_j]
            nx0, ny0 = min(bx1, bx2), min(by1, by2)
            nx1, ny1 = max(bx1 + bw1, bx2 + bw2), max(by1 + bh1, by2 + bh2)
            cand_sboxes.append((nx0, ny0, nx1 - nx0, ny1 - ny0, True))
        else:
            cand_sboxes.append((bx1, by1, bw1, bh1, False))

    markers: list[QuestMarker] = []
    for bx, by, bw, bh, paired_dot in cand_sboxes:
        tight = silver_mask[by : by + bh, bx : bx + bw] > 0
        if int(tight.sum()) < min_px:
            continue
        if not (min_h <= bh <= max_h and min_w <= bw <= max_w):
            continue
        aspect = bh / max(1.0, float(bw))
        if not (1.25 <= aspect <= 4.8):
            continue
        cx = x_left + bx + bw // 2
        cy = y_top + by + bh // 2
        bottom = y_top + by + bh
        # Exclude HUD regions (player+target unit frames end around x=0.42w, y=0.13h)
        if cx < int(w * 0.422) and cy < int(h * 0.13):
            continue
        if cx > int(w * 0.76) and cy < int(h * 0.30):
            continue
        if cx >= int(w * 0.62) and cy >= int(h * 0.43):
            continue
        if int(w * 0.41) <= cx <= int(w * 0.59) and int(h * 0.48) <= cy <= int(h * 0.74):
            continue

        inner_fill = float(tight.mean())
        if inner_fill < 0.15 or inner_fill > 0.76:
            continue

        # Must stand out cleanly against a dark surrounding halo (rejects bright snow/sky/windows!)
        pad = max(5, int(bh * 0.40))
        x0, y0 = max(0, bx - pad), max(0, by - pad)
        x1, y1 = min(rw, bx + bw + pad), min(rh, by + bh + pad)
        outer_area = max(1, (x1 - x0) * (y1 - y0) - bw * bh)
        outer_silver = int((silver_mask[y0:y1, x0:x1] > 0).sum()) - int(tight.sum())
        if outer_silver / outer_area > 0.04:
            continue
        halo_gray = gray[y0:y1, x0:x1]
        if float(halo_gray.mean()) > 105.0:
            continue

        # Top-heavy + clean dot-gap required for silver icons to guarantee near-zero false positives
        split_y = max(1, int(round(bh * 0.65)))
        top_mass = int(tight[:split_y, :].sum())
        bot_mass = int(tight[split_y:, :].sum())
        if top_mass < max(12, int(bot_mass * 1.20)):
            continue
        row_has = tight.any(axis=1)
        gap_band = row_has[int(bh * 0.48) : max(int(bh * 0.48) + 1, int(bh * 0.88))]
        has_dot = bool(paired_dot or (gap_band.size > 0 and (not bool(gap_band.all())) and bool(row_has[-2:].any())))
        if not has_dot:
            continue

        kind = _classify_marker_glyph(tight, is_gold=False)
        click_x = cx
        click_y = min(int(h * 0.84), bottom + max(18, int(round(bh * 2.2))))
        score = (bh / max(1.0, float(h)) * 100.0)
        if any(abs(cx - m.cx) < max(12, bw) and abs(cy - m.cy) < max(16, bh) for m in markers):
            continue
        markers.append(
            QuestMarker(
                cx=cx,
                cy=cy,
                bw=bw,
                bh=bh,
                bottom=bottom,
                click_x=click_x,
                click_y=click_y,
                score=round(score, 3),
                has_dot=True,
                kind=kind,
            )
        )
    markers.sort(key=lambda m: -m.score)
    return markers


def detect_quest_markers(frame: np.ndarray, *, include_silver: bool = False) -> list[QuestMarker]:
    """Detect overhead golden '!' and '?' quest icons above NPCs in the 3D playfield.

    Designed for both local screenshots and USB camera / capture-card frames:
    - Strict pure-gold channel balance rejects orange lanterns, torches, and warm walls.
    - Top-heavy mass + isolated-halo + vertical aspect filters reject flames & UI bars.
    - Vertical-only dilation merges the upper stem/hook with the bottom dot without
      merging two nearby NPCs standing side by side.
    """
    if frame is None or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return []

    y_top = int(h * 0.015)  # catches elevated indoor NPCs (e.g. Sarvis on chapel altar)
    y_bot = int(h * 0.74)   # excludes bottom tutorial [!][!] buttons (~0.83h) & action bars
    x_left = int(w * 0.06)
    x_right = int(w * 0.985)  # includes right-edge quest NPCs below the minimap (e.g. chapel side NPC)
    roi = frame[y_top:y_bot, x_left:x_right]
    if roi.size == 0:
        return []

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.split(roi)
    ri = r.astype(np.int16)
    gi = g.astype(np.int16)
    bi = b.astype(np.int16)

    # WoW quest gold spans lemon-gold (Tirisfal) to warm-gold (Undercity, H~21, G/R~0.72).
    # Real WoW quest gold always has R >= G - 6 (rejects Warlock fel-green imp glow where G > R)
    # and strong chroma purity min(R,G)-B >= 75 (rejects muddy brown-yellow ground highlights).
    gold_mask = (
        (hsv[:, :, 0] >= 20)
        & (hsv[:, :, 0] <= 32)
        & (hsv[:, :, 1] >= 135)
        & (hsv[:, :, 2] >= 160)
        & (ri >= 160)
        & (gi >= 130)
        & (bi <= 110)
        & (ri >= gi - 6)
        & ((np.minimum(ri, gi) - bi) >= 75)
        & (np.abs(ri - gi) <= 68)
        & (gi * 100 >= ri * 68)
    ).astype(np.uint8) * 255
    warm_orange_mask = (
        (ri >= 135) & ((ri - bi) >= 85) & ((ri - gi) >= 58)
    ).astype(np.uint8) * 255
    green_glow_mask = (
        (gi >= 135) & ((gi - ri) >= 10) & ((gi - bi) >= 70)
    ).astype(np.uint8) * 255
    # Sunlit yellow-ochre sandstone cliff / autumn foliage mask (prevents Eversong/Mulgore cliffs
    # from generating dozens of fake golden '!'/'?' markers and triggering INTERACT_NPC on rock walls).
    warm_rock_mask = (
        (hsv[:, :, 0] >= 12)
        & (hsv[:, :, 0] <= 34)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 85)
        & (ri >= gi)
        & ((ri - bi) >= 40)
    )

    # Pass 1: Vertical-only dilation joins medium/distant '!'/'?' stem with its dot below,
    # keeping adjacent NPCs horizontally separated.
    v_gap = max(3, int(round(h * 0.010)))
    merged = cv2.dilate(gold_mask, np.ones((v_gap * 2 + 1, 1), np.uint8), iterations=1)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        sub = gold_mask[by : by + bh, bx : bx + bw] > 0
        ys, xs = np.nonzero(sub)
        if xs.size < 6:
            continue
        tx0, tx1 = int(xs.min()), int(xs.max())
        ty0, ty1 = int(ys.min()), int(ys.max())
        raw_boxes.append((bx + tx0, by + ty0, tx1 - tx0 + 1, ty1 - ty0 + 1))

    # Pass 2: Geometric stem/hook + lower-dot pairing for close-up giant '?' and '!' markers
    # (when standing right in front of an NPC, the '?' hook-to-dot gap can reach 20-32px!).
    used_dots: set[int] = set()
    candidate_boxes: list[tuple[int, int, int, int, bool]] = []
    for i, (bx1, by1, bw1, bh1) in enumerate(raw_boxes):
        if i in used_dots:
            continue
        cx1 = bx1 + bw1 * 0.5
        bot1 = by1 + bh1
        best_j = -1
        best_gap = 1e9
        for j, (bx2, by2, bw2, bh2) in enumerate(raw_boxes):
            if j == i or j in used_dots:
                continue
            gap = by2 - bot1
            if gap <= 0 or gap > max(16, int(bh1 * 0.85)):
                continue
            cx2 = bx2 + bw2 * 0.5
            if abs(cx1 - cx2) > max(12, bw1 * 0.65):
                continue
            if bw2 > max(bw1 * 1.15, 24) or bh2 > max(bh1 * 0.65, 22):
                continue
            if gap < best_gap:
                best_gap = gap
                best_j = j
        if best_j >= 0:
            used_dots.add(best_j)
            bx2, by2, bw2, bh2 = raw_boxes[best_j]
            nx0 = min(bx1, bx2)
            ny0 = min(by1, by2)
            nx1 = max(bx1 + bw1, bx2 + bw2)
            ny1 = max(by1 + bh1, by2 + bh2)
            candidate_boxes.append((nx0, ny0, nx1 - nx0, ny1 - ny0, True))
        else:
            candidate_boxes.append((bx1, by1, bw1, bh1, False))

    min_h = max(8, int(h * 0.013))
    max_h = max(24, int(h * 0.135))
    min_w = max(3, int(w * 0.004))
    max_w = max(14, int(w * 0.060))
    min_px = max(10, int(round((w * h) / (1280.0 * 960.0) * 18)))
    rh, rw = gold_mask.shape

    markers: list[QuestMarker] = []
    for bx, by, bw, bh, paired_dot in candidate_boxes:
        tight = gold_mask[by : by + bh, bx : bx + bw] > 0
        if int(tight.sum()) < min_px:
            continue

        if not (min_h <= bh <= max_h and min_w <= bw <= max_w):
            continue
        aspect = bh / max(1, bw)
        if not (1.15 <= aspect <= 6.2):
            continue

        cx = x_left + bx + bw // 2
        cy = y_top + by + bh // 2
        bottom = y_top + by + bh

        # Exclude stock & addon UI overlays (player+target unit frames, minimap, bag bar,
        # bottom-left chat box yellow system text, and right quest tracker/KTM)
        if cx < int(w * 0.472) and cy < int(h * 0.14):
            continue
        if cx > int(w * 0.76) and cy < int(h * 0.30):
            continue
        if int(w * 0.58) < cx < int(w * 0.78) and cy < int(h * 0.10):
            continue
        if cx <= int(w * 0.46) and cy >= int(h * 0.60):
            continue
        # Exclude right-side Quest Tracker (y in [0.43, 0.56], x in [0.64, 0.91]) & bottom-right KTM (y >= 0.54)
        # while keeping the open right-edge playfield corridor (x > 0.91, y in [0.30, 0.54]) visible!
        if int(w * 0.64) <= cx <= int(w * 0.91) and cy >= int(h * 0.43):
            continue
        if cx >= int(w * 0.58) and cy >= int(h * 0.54):
            continue
        # Exclude the player's own character avatar, shield & armor at screen center-bottom
        if int(w * 0.41) <= cx <= int(w * 0.59) and int(h * 0.48) <= cy <= int(h * 0.74):
            continue

        inner_fill = float(tight.mean())
        if inner_fill < 0.14 or inner_fill > 0.92:
            continue

        # Isolated halo check: surround ring must NOT be gold, warm orange (lantern), or fel-green (imp/poison)
        pad = max(4, int(bh * 0.35))
        x0, y0 = max(0, bx - pad), max(0, by - pad)
        x1, y1 = min(rw, bx + bw + pad), min(rh, by + bh + pad)
        outer_area = max(1, (x1 - x0) * (y1 - y0) - bw * bh)
        outer_gold = int((gold_mask[y0:y1, x0:x1] > 0).sum()) - int(tight.sum())
        if outer_gold / outer_area > 0.055:
            continue
        outer_orange = int((warm_orange_mask[y0:y1, x0:x1] > 0).sum()) - int(
            (warm_orange_mask[by : by + bh, bx : bx + bw] > 0).sum()
        )
        if outer_orange / outer_area > 0.10:
            continue
        inner_green = float((green_glow_mask[by : by + bh, bx : bx + bw] > 0).mean())
        if inner_green > 0.05:
            continue
        outer_green = int((green_glow_mask[y0:y1, x0:x1] > 0).sum()) - int(
            (green_glow_mask[by : by + bh, bx : bx + bw] > 0).sum()
        )
        if outer_green / outer_area > 0.06:
            continue

        # Reject sunlit yellow-ochre sandstone cliff / autumn canopy highlights:
        # Real emissive WoW quest gold pops brightly above its surroundings (dV >= 136, H >= 23,
        # warm_halo <= 0.54), whereas sunlit cliff cracks sit inside warm rock (warm_halo >= 0.62,
        # dV <= 106, H ~ 20-21).
        halo_warm = int(warm_rock_mask[y0:y1, x0:x1].sum()) - int(warm_rock_mask[by : by + bh, bx : bx + bw].sum())
        warm_halo_frac = halo_warm / outer_area
        sub_hsv = hsv[by : by + bh, bx : bx + bw]
        gold_h = sub_hsv[:, :, 0][tight]
        gold_s = sub_hsv[:, :, 1][tight]
        gold_v = sub_hsv[:, :, 2][tight]
        h_med = float(np.median(gold_h))
        s_med = float(np.median(gold_s))
        v_p75 = float(np.percentile(gold_v, 75))
        halo_v_patch = hsv[y0:y1, x0:x1, 2]
        halo_ring = np.ones(halo_v_patch.shape, dtype=bool)
        halo_ring[by - y0 : by - y0 + bh, bx - x0 : bx - x0 + bw] = False
        halo_v_med = float(np.median(halo_v_patch[halo_ring])) if halo_ring.any() else 0.0
        dv = v_p75 - halo_v_med
        if warm_halo_frac >= 0.58 and dv < 120.0:
            continue
        if h_med <= 21.5 and dv < 120.0:
            continue
        if warm_halo_frac >= 0.78 and not (h_med >= 25.0 and s_med >= 210.0 and dv >= 110.0):
            continue
        # Reject large / low-altitude matte bronze-gold architecture & benches (e.g. Blood Elf gilded
        # benches at cy >= 0.48h or bh >= 0.085h with dull bronze H~22, S~175, V_p75~215 vs vivid gold).
        if (cy >= int(h * 0.48) or bh >= int(h * 0.085)) and not (
            h_med >= 24.5 and s_med >= 195.0 and v_p75 >= 225.0
        ):
            continue

        # Top-heavy geometry check: both '!' and '?' have more gold mass in top 65% than bottom 35%
        split_y = max(1, int(round(bh * 0.65)))
        top_mass = int(tight[:split_y, :].sum())
        bot_mass = int(tight[split_y:, :].sum())
        if top_mass < max(4, int(bot_mass * 1.15)):
            continue

        # Check for a clean horizontal dark gap between upper stem/hook and lower dot
        row_has = tight.any(axis=1)
        has_dot = bool(paired_dot)
        if not has_dot and bh >= 7:
            gap_band = row_has[int(bh * 0.45) : max(int(bh * 0.45) + 1, int(bh * 0.88))]
            if gap_band.size > 0 and (not bool(gap_band.all())) and bool(row_has[-2:].any()):
                has_dot = True

        # Small/wider blobs without a clear dot gap are likely background highlights
        if not has_dot and aspect < 1.55:
            continue

        click_x = cx
        click_y = min(int(h * 0.84), bottom + max(18, int(round(bh * 2.2))))
        center_pen = math.hypot((cx - w * 0.5) / max(1, w), (cy - h * 0.42) / max(1, h))
        score = (2.0 if has_dot else 1.0) * (bh / max(1.0, float(h)) * 100.0) - center_pen * 3.0

        # Deduplicate very close fragments of the same icon
        if any(abs(cx - m.cx) < max(12, bw) and abs(cy - m.cy) < max(16, bh) for m in markers):
            continue
        kind = _classify_marker_glyph(tight, is_gold=True)
        markers.append(
            QuestMarker(
                cx=cx,
                cy=cy,
                bw=bw,
                bh=bh,
                bottom=bottom,
                click_x=click_x,
                click_y=click_y,
                score=round(score, 3),
                has_dot=has_dot,
                kind=kind,
            )
        )

    markers.sort(key=lambda m: (-int(m.has_dot), -m.score))
    if include_silver:
        silvers = detect_silver_quest_markers(frame)
        for sm in silvers:
            if not any(abs(sm.cx - m.cx) < max(14, sm.bw) and abs(sm.cy - m.cy) < max(18, sm.bh) for m in markers):
                markers.append(sm)
    return markers
