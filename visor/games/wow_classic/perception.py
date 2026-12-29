"""Sections 1 & 4: J1900-friendly pure OpenCV screen perception, native Classic 1.12
HUD/window/action-bar/error-banner readers, multi-frame patrol/add-risk tracking, and OCR.

Validated directly against real WoW Classic 1.12 / Vanilla gameplay frames:
- Text-overlay resilient bar fill readers + auto-detection of Mana / Rage / Energy
- Strict frame/border validation so empty background NEVER fabricates `tgt_hp=0.0` or `cast=100%`
- Full-screen World Map, Quest Dialog parchment (with Accept/Continue/Decline button coords),
  Loot Window, Combat red portrait glow, and Ghost desaturated shader detection
- Fast (<0.3ms) red error banner pre-filter so J1900 only runs OCR when errors appear
- Pure-pixel Action Bar slot inspection (ready / cooldown / out-of-range red digit / OOM blue tint)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .adaptive import (
    DynamicSessionLayout,
    SceneBaseline,
    SceneProfile,
    detect_loot_panel_any_position,
    detect_quest_parchment_any_scale,
    detect_world_map_any_layout,
)
from .state import (
    CastState,
    NearbyUnit,
    SelfState,
    SurroundingsState,
    TargetState,
    UIState,
    WorldSnapshot,
)
from .vision import candidates as basic_candidates
from .vision import detect_floating_names, detect_selection_ring, locate_classic_hud

# Bilingual (zh-CN + en-US) error & combat feedback patterns for WoW Classic 1.12
_ERROR_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("out_of_range", ("超出范围", "距离太远", "太远", "out of range", "too far away")),
    ("too_close", ("距离太近", "太近", "too close")),
    ("not_facing", ("必须面对", "面向目标", "面朝错误的方向", "must be facing", "target needs to be in front", "in front of you")),
    ("no_los", ("视线", "视野", "目标不在视野", "line of sight")),
    ("on_cooldown", ("尚未准备好", "冷却", "not ready yet", "can't do that yet", "ability is not ready")),
    ("no_combo_points", ("连击点", "requires combo points")),
    ("no_resource", ("法力值不足", "怒气不足", "怒气值不足", "能量不足", "not enough mana", "not enough rage", "not enough energy")),
    ("no_ammo", ("弹药", "箭矢", "子弹", "out of ammo", "requires ammo")),
    ("bag_full", ("背包已满", "行囊已满", "inventory is full", "bag is full")),
    ("unique_limit", ("只能携带", "cannot carry any more")),
    ("not_your_loot", ("无法拾取", "不是你的", "already being looted", "not allowed to loot")),
    ("evade", ("闪避", "evade")),
    ("immune", ("免疫", "immune")),
    ("resist", ("抵抗", "resist")),
    ("stunned", ("昏迷", "无法在昏迷", "can't do that while stunned")),
    ("silenced", ("沉默", "silenced")),
    ("disarmed", ("缴械", "需要装备武器", "disarmed", "must have a")),
    ("rooted", ("定身", "无法移动", "rooted", "can't move")),
    ("moving_cast", ("不能在移动中", "can't do that while moving")),
    ("need_standing", ("必须站立", "must be standing")),
    ("invalid_target", ("无效的目标", "没有可以攻击的目标", "invalid target", "no target")),
]


def classify_error_text(text: str) -> str:
    """Map raw red error banner / combat feedback OCR text to a canonical error code."""
    clean = (text or "").strip().casefold()
    if not clean:
        return ""
    for code, keywords in _ERROR_PATTERNS:
        if any(k in clean for k in keywords):
            return code
    return "unknown_error"


def has_red_error_banner(frame_bgr: np.ndarray, region: tuple[int, int, int, int] | None = None) -> tuple[bool, float]:
    """Ultra-fast (<0.3ms) J1900 pre-check for red error text at upper-center screen.

    Prevents wasting J1900 CPU running Tesseract on empty sky every tick!
    """
    h, w = frame_bgr.shape[:2]
    if region is None:
        x, y, rw, rh = int(w * 0.24), int(h * 0.09), int(w * 0.52), int(h * 0.12)
    else:
        x, y, rw, rh = (int(v) for v in region)
    x, y = max(0, x), max(0, y)
    roi = frame_bgr[y : min(h, y + rh), x : min(w, x + rw)]
    if roi.size == 0:
        return False, 0.0
    b, g, r = cv2.split(roi)
    r_f = r.astype(np.float32)
    g_f = np.maximum(1.0, g.astype(np.float32))
    b_f = np.maximum(1.0, b.astype(np.float32))
    # Pure UI crimson (`G <= B + 14`) rejects Barrens/Durotar terracotta cliffs & sunset clouds (`G >> B`)
    red_px = (
        (r >= 115)
        & ((g.astype(np.int16) - b.astype(np.int16)) <= 14)
        & ((r_f - np.maximum(g_f, b_f)) >= 58.0)
        & ((r_f / g_f) >= 2.1)
        & ((r_f / b_f) >= 2.0)
    )
    ratio = float(red_px.mean())
    # Real error text fills ~0.12%..12% of the upper-center banner (solid red UI windows exceed 15%)
    return (0.0012 <= ratio <= 0.12), round(ratio, 5)


def measure_bar_fill(
    frame_bgr: np.ndarray,
    region: tuple[int, int, int, int],
    *,
    bar_kind: str = "hp",
    allow_zero: bool = True,
    bar_style: dict[str, Any] | None = None,
) -> float | None:
    """Estimate horizontal fill ratio (0.0..100.0) of a calibrated HUD bar purely from pixels.

    Real-frame hardened:
    - When `bar_style` (sampled by VLM UI compiler) is given, supports ANY addon bar color
      (class-colored pfUI/ElvUI, dark-mode monochrome, BigFoot orange/red/green).
    - Uses column-wise chroma presence (`any(axis=0)`) so white/black overlaid numbers
      (`Health 232/232`, `Mana 730/730`, `Opening`) never punch fake holes in 5px bars.
    - For `cast` bars, requires bright golden-amber fill sandwiched between crisp dark top/bottom
      border rows so brown Undercity floors or map parchment NEVER trigger false `100%` cast bars.
    - When `allow_zero=False` (e.g. target HP without a confirmed target header), dark background
      returns `None` instead of hallucinating `0.0` (dead corpse).
    """
    x, y, w, h = (int(v) for v in region)
    fh, fw = frame_bgr.shape[:2]
    if w < 8 or h < 2 or x < 0 or y < 0 or x + w > fw or y + h > fh:
        return None
    crop = frame_bgr[y : y + h, x : x + w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    if bar_style and bar_style.get("mode") in ("hsv", "luma"):
        if bar_style["mode"] == "hsv":
            center = float(bar_style["hue_center"])
            tol = float(bar_style.get("hue_tol", 18.0))
            dist = np.abs(((hue.astype(np.float32) - center + 90.0) % 180.0) - 90.0)
            filled = (
                (dist <= tol)
                & (sat >= int(bar_style.get("s_min", 35)))
                & (val >= int(bar_style.get("v_min", 40)))
            )
        else:
            filled = (val >= int(bar_style.get("v_min", 90))) & (
                sat <= int(bar_style.get("s_max", 70))
            )
        support = filled.mean(axis=0) >= 0.35
        cols = np.flatnonzero(support)
        if len(cols) and cols[0] < max(3, w * 0.14):
            end = int(cols[-1]) + 1
            if support[:end].mean() >= 0.60:
                return round(100.0 * end / w, 1)
        if allow_zero and (val < int(bar_style.get("v_min", 64))).mean() > 0.72:
            return 0.0
        return None

    if bar_kind == "hp":
        # A Classic green fill often shares a row with yellow letters or a red track.
        # Taking their union moves the apparent endpoint to the edge of the frame.
        green = (hue >= 36) & (hue <= 85) & (sat >= 70) & (val >= 48)
        support = green.mean(axis=0) >= 0.35
        cols = np.flatnonzero(support)
        if len(cols) and cols[0] < max(3, w * 0.12):
            end = cols[-1] + 1
            if support[:end].mean() < 0.65:
                return None
            return round(100 * int(end) / w, 1)
        # A non-green fill needs a visible boundary against the empty track.
        warm = ((hue <= 32) | (hue >= 170)) & (sat >= 115) & (val >= 90)
        cols = np.flatnonzero(warm.mean(axis=0) >= 0.55)
        if len(cols) and cols[0] <= 2 and cols[-1] < w * 0.94:
            end = int(cols[-1]) + 1
            if len(cols) / end >= 0.8 and (val[:, end:] < 65).mean() > 0.72:
                return round(100 * end / w, 1)
        if allow_zero and (val < 64).mean() > 0.72:
            margin = max(2, w // 6)
            if (val[:, :margin] < 64).mean() > 0.85 and (
                val[:, -margin:] < 64
            ).mean() > 0.85:
                return 0.0
        return None
    elif bar_kind == "mana":
        filled = (sat >= 72) & (val >= 60) & (hue >= 90) & (hue <= 140)
    elif bar_kind == "rage":
        filled = (sat >= 105) & (val >= 70) & ((hue <= 10) | (hue >= 170))
    elif bar_kind == "energy":
        filled = (sat >= 105) & (val >= 100) & (hue >= 18) & (hue <= 38)
    elif bar_kind == "breath":
        filled = (sat >= 95) & (val >= 70) & (hue >= 90) & (hue <= 132)
        # Real Classic breath bar sits inside a dark metallic frame with crisp contrast on at least one border;
        # bright snow, blue sky, and uniform dark-blue night skies fail this check.
        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        row_blue = filled.mean(axis=1)
        active_rows = np.where(row_blue >= 0.25)[0]
        if len(active_rows) == 0:
            return None
        r_top = y + int(active_rows[0])
        r_bot = y + int(active_rows[-1])
        above = gray_full[max(0, r_top - 4) : max(1, r_top), x : x + w]
        below = gray_full[min(fh - 1, r_bot + 1) : min(fh, r_bot + 5), x : x + w]
        bar_mean = float(gray_full[r_top : r_bot + 1, x : x + w].mean())
        ab_min = float(above.mean(axis=1).min()) if above.size else 0.0
        bl_min = float(below.mean(axis=1).min()) if below.size else 0.0
        if ab_min > 55.0 or bl_min > 58.0:
            return None
        if min(ab_min, bl_min) > 12.0 and max(bar_mean - ab_min, bar_mean - bl_min) < 12.0:
            return None
    elif bar_kind == "cast":
        # Real Classic cast bars are bright amber/gold sandwiched between dark top & bottom frame rows
        filled = (sat >= 105) & (val >= 105) & (hue >= 14) & (hue <= 36)
        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        row_amber = filled.mean(axis=1)
        active_rows = np.where(row_amber >= 0.20)[0]
        if len(active_rows) == 0:
            return None
        r_top = y + int(active_rows[0])
        r_bot = y + int(active_rows[-1])
        above = gray_full[max(0, r_top - 3) : max(1, r_top), x : x + w]
        below = gray_full[min(fh - 1, r_bot + 1) : min(fh, r_bot + 4), x : x + w]
        if above.size and float(above.mean(axis=1).min()) > 62.0:
            return None
        if below.size and float(below.mean(axis=1).min()) > 62.0:
            return None
        col_hit = filled[active_rows, :].any(axis=0)
        filled_cols = np.where(col_hit)[0]
        if len(filled_cols) < max(4, int(w * 0.08)):
            return None
        if int(filled_cols[0]) > int(w * 0.22):
            return None
        rightmost = int(filled_cols[-1]) + 1
        if float(col_hit[:rightmost].mean()) < 0.45:
            return None
        return round(float(np.clip(100.0 * (rightmost / float(w)), 0.0, 100.0)), 1)
    else:
        filled = (sat >= 80) & (val >= 70)

    # Column-wise chroma presence tolerates overlaid white/black digits on narrow 5px bars
    col_hit = filled.any(axis=0)
    filled_cols = np.where(col_hit)[0]
    if len(filled_cols) == 0:
        if not allow_zero:
            return None
        dark_track = float((val < 55).mean())
        if dark_track >= 0.60:
            return 0.0
        return None
    if int(filled_cols[0]) > max(4, int(w * 0.22)):
        return None
    rightmost = int(filled_cols[-1]) + 1
    if float(col_hit[:rightmost].mean()) < 0.42:
        return None
    return round(float(np.clip(100.0 * (rightmost / float(w)), 0.0, 100.0)), 1)


def detect_resource_bar(
    frame_bgr: np.ndarray,
    region: tuple[int, int, int, int],
    *,
    bar_style: dict[str, Any] | None = None,
) -> tuple[str, float | None]:
    """Auto-detect Classic resource bar type (`mana` blue, `rage` red, `energy` yellow) & fill %."""
    best_kind = "unknown"
    best_pct: float | None = None
    for kind in ("mana", "energy", "rage"):
        pct = measure_bar_fill(frame_bgr, region, bar_kind=kind, allow_zero=False)
        if pct is not None and (best_pct is None or pct > best_pct):
            best_kind = kind
            best_pct = pct
    if best_pct is None and bar_style:
        pct = measure_bar_fill(
            frame_bgr, region, bar_kind="resource", allow_zero=False, bar_style=bar_style
        )
        if pct is not None:
            best_pct = pct
    return best_kind, best_pct


def detect_target_reaction(
    frame_bgr: np.ndarray,
    region: tuple[int, int, int, int],
) -> tuple[str, bool | None, float]:
    """Infer target frame reaction (`hostile|neutral|friendly|unknown`) and `tapped_by_other`.

    Section 4.2: Returns `("unknown", None, conf)` whenever target frame is absent or ambiguous.
    """
    x, y, w, h = (int(v) for v in region)
    fh, fw = frame_bgr.shape[:2]
    if w < 8 or h < 4 or x < 0 or y < 0 or x + w > fw or y + h > fh:
        return "unknown", None, 0.0
    crop = frame_bgr[y : y + h, x : x + w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    red = (((hue <= 10) | (hue >= 168)) & (sat >= 105) & (val >= 70)).mean()
    yellow = ((hue >= 18) & (hue <= 38) & (sat >= 105) & (val >= 90)).mean()
    green = ((hue >= 42) & (hue <= 85) & (sat >= 95) & (val >= 70)).mean()
    gray_tap = ((sat <= 32) & (val >= 75) & (val <= 175)).mean()

    scores = {"hostile": float(red), "neutral": float(yellow), "friendly": float(green)}
    best_kind = max(scores, key=scores.get)
    best_val = scores[best_kind]
    if best_val >= 0.18:
        return best_kind, False, round(min(1.0, best_val * 2.5), 2)
    if gray_tap >= 0.42 and float(val.std()) < 45.0:
        # Verify horizontal uniformity so gray stone background isn't confused with tapped gray header
        return "hostile", True, round(min(1.0, gray_tap * 1.6), 2)
    return "unknown", None, round(best_val, 2)


def detect_native_ui_windows(
    frame_bgr: np.ndarray,
    *,
    hud_anchor: tuple[int, int] | None = None,
    cursor_xy: tuple[int, int] | None = None,
    scene_profile: SceneProfile | None = None,
    stock_heuristics: bool = True,
) -> dict[str, Any]:
    """Detect major UI states via version- and aspect-ratio-agnostic structural geometry.

    NEVER hardcodes 16:9 UI percentages:
    - `world_map`: full-screen (16:9 OR 4:3 without sidebars) AND windowed overlay map (`ogre_005`)
    - `quest_dialog`: parchment panel at ANY UI scale/aspect ratio (16:9 `balnir` & 4:3 `mulgore_elwynn`)
    - `loot_window`: dark framed loot box at top-left OR near `cursor_xy` ("Loot at Mouse")
    - `combat_glow`: anchored relative to `hud_anchor` when provided
    - `ghost_shader`: prefers online relative saturation drop from `SceneBaseline`
    """
    h, w = frame_bgr.shape[:2]
    out: dict[str, Any] = {
        "world_map": False,
        "world_map_mode": "none",
        "world_map_bbox": None,
        "quest_dialog": False,
        "npc_dialog": False,
        "framed_panel": False,
        "quest_bbox": None,
        "quest_primary_btn": None,
        "quest_cancel_btn": None,
        "loot_window": False,
        "loot_bbox": None,
        "loot_slot_xy": None,
        "combat_glow": False,
        "ghost_shader": False,
        "has_red_error": False,
    }

    # 1. Full-screen OR windowed overlay World Map (any aspect ratio)
    if stock_heuristics:
        wmap = detect_world_map_any_layout(frame_bgr)
        out["world_map_mode"] = wmap["mode"]
        out["world_map_bbox"] = wmap["bbox"]
        if wmap["mode"] == "full_world_map":
            out["world_map"] = True
            return out

    # 2. Quest / Gossip parchment dialog at ANY UI scale & aspect ratio (stock skin only)
    q_panel = detect_quest_parchment_any_scale(frame_bgr) if stock_heuristics else None
    if q_panel is not None:
        out["quest_dialog"] = True
        out["quest_bbox"] = q_panel["bbox"]
        out["quest_primary_btn"] = q_panel["primary_btn"]
        out["quest_cancel_btn"] = q_panel["cancel_btn"]
        out["npc_dialog"] = q_panel["is_gossip_only"]
    elif stock_heuristics and hud_anchor:
        # An opaque left character sheet has two long metallic edges, a dark
        # interior and a red close box above its right edge.
        left = frame_bgr[int(h * 0.08) : int(h * 0.82), : w // 2]
        edges = cv2.Canny(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), 45, 115)
        rails = cv2.morphologyEx(
            edges, cv2.MORPH_OPEN, np.ones((max(12, int(h * 0.23)), 1), np.uint8)
        )
        contours, _ = cv2.findContours(
            rails, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        bars = [cv2.boundingRect(c) for c in contours]
        for x, y, _, height in bars:
            if not w * 0.16 < x < w * 0.48:
                continue
            for lx, ly, _, lh in bars:
                start = max(y, ly)
                end = min(y + height, ly + lh)
                if lx > w * 0.08 or end - start < h * 0.20 or x - lx < w * 0.14:
                    continue
                inside = left[start:end, lx + 2 : x - 2]
                close = left[max(0, y - int(h * 0.06)) : y + 2, max(0, x - 18) : x + 6]
                if not close.size or (inside.max(axis=2) < 80).mean() < 0.65:
                    continue
                ch = cv2.cvtColor(close, cv2.COLOR_BGR2HSV)
                if (
                    (ch[:, :, 0] < 10) & (ch[:, :, 1] > 130) & (ch[:, :, 2] > 85)
                ).sum() >= 8:
                    out["framed_panel"] = True
                    break
            if out["framed_panel"]:
                break

    # 3. Loot window at cursor OR left side (stock skin only; custom addons use compiled cues/OCR)
    excl = out["quest_bbox"] or out["world_map_bbox"]
    l_panel = (
        detect_loot_panel_any_position(
            frame_bgr, cursor_xy=cursor_xy, exclude_bbox=excl
        )
        if stock_heuristics
        else None
    )
    if l_panel is not None:
        out["loot_window"] = True
        out["loot_bbox"] = l_panel["bbox"]
        out["loot_slot_xy"] = l_panel["slot_xy"]

    # 4. Player portrait pure-crimson combat glow anchored around `hud_anchor` (or default top-left)
    if hud_anchor is not None:
        hx, hy = int(hud_anchor[0]), int(hud_anchor[1])
        px0 = max(0, hx - int(w * 0.03))
        py0 = max(0, hy - int(h * 0.04))
        px1 = min(w, hx + int(w * 0.11))
        py1 = min(h, hy + int(h * 0.05))
    else:
        px0, py0, px1, py1 = (
            int(w * 0.005),
            int(h * 0.005),
            int(w * 0.115),
            int(h * 0.085),
        )
    pf_bgr = frame_bgr[py0:py1, px0:px1]
    if pf_bgr.size:
        pb, pg, pr = cv2.split(pf_bgr)
        combat_red = float((
            (pr >= 120)
            & ((pg.astype(np.int16) - pb.astype(np.int16)) <= 22)
            & ((pr.astype(np.int16) - np.maximum(pg, pb).astype(np.int16)) >= 55)
        ).mean())
        if combat_red >= 0.016:
            out["combat_glow"] = True

    # 5. Ghost shader: relative saturation collapse when SceneBaseline is available
    if scene_profile is not None:
        out["ghost_shader"] = bool(scene_profile.ghost_relative)
    else:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        world_s = hsv[int(h * 0.15) : int(h * 0.80), int(w * 0.10) : int(w * 0.90), 1]
        if float(world_s.mean()) < 26.0 and float(np.percentile(world_s, 90)) < 58.0:
            out["ghost_shader"] = True

    # 6. Center-top red error text pre-filter
    has_err, _ = has_red_error_banner(frame_bgr)
    out["has_red_error"] = has_err
    return out


@dataclass(frozen=True)
class ActionSlotState:
    slot_idx: int  # 1..12
    ready: bool
    on_cooldown: bool
    out_of_range: bool
    out_of_resource: bool
    brightness: float


def inspect_action_bar_slots(
    frame_bgr: np.ndarray,
    bar_region: tuple[int, int, int, int],
    *,
    num_slots: int = 12,
) -> list[ActionSlotState]:
    """Read native Classic action bar slot states purely from pixels (<1ms on J1900).

    - Red keybind digit in top-right quadrant of slot -> `out_of_range=True` (verified spell range!)
    - Cool blue tint (`B > R + 24` & `B > G + 12`) -> `out_of_resource=True` (OOM!)
    - Darkened slot (`brightness < 48`) -> `on_cooldown=True` or empty slot
    """
    x, y, w, h = (int(v) for v in bar_region)
    fh, fw = frame_bgr.shape[:2]
    if w < num_slots * 8 or h < 8 or x < 0 or y < 0 or x + w > fw or y + h > fh:
        return []
    slot_w = w / float(num_slots)
    states: list[ActionSlotState] = []
    for i in range(num_slots):
        sx0 = int(x + i * slot_w) + 2
        sx1 = int(x + (i + 1) * slot_w) - 2
        sy0 = y + 2
        sy1 = y + h - 2
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        crop = frame_bgr[sy0:sy1, sx0:sx1]
        b_mean, g_mean, r_mean = (float(crop[:, :, c].mean()) for c in (0, 1, 2))
        brightness = (b_mean + g_mean + r_mean) / 3.0

        # Top-right quadrant: red keybind digit means target is out of spell range!
        tr = crop[: max(4, crop.shape[0] // 2), crop.shape[1] // 2 :]
        tb, tg, tr_c = cv2.split(tr)
        red_mask = (
            (tr_c >= 125)
            & ((tr_c.astype(np.int16) - np.maximum(tg, tb).astype(np.int16)) >= 55)
            & ((tg.astype(np.int16) - tb.astype(np.int16)) <= 20)
        )
        out_of_range = int(red_mask.sum()) >= 2 and float(red_mask.mean()) >= 0.015

        out_of_resource = (b_mean - r_mean >= 24.0) and (b_mean - g_mean >= 10.0) and brightness >= 35.0
        on_cooldown = brightness < 48.0
        ready = not (on_cooldown or out_of_range or out_of_resource)
        states.append(ActionSlotState(i + 1, ready, on_cooldown, out_of_range, out_of_resource, round(brightness, 1)))
    return states


def parse_target_level_text(text: str) -> tuple[int | str | None, str]:
    """Parse OCR level badge text into `(level_or_skull, classification_hint)`."""
    clean = (text or "").strip()
    if not clean:
        return None, "unknown"
    if "??" in clean or "骷髅" in clean or "boss" in clean.casefold():
        return "boss_skull", "boss"
    is_elite = "+" in clean or "精英" in clean or "elite" in clean.casefold()
    is_rare = "稀有" in clean or "rare" in clean.casefold()
    m = re.search(r"\d{1,2}", clean)
    lvl: int | str | None = int(m.group()) if m else None
    if is_rare and is_elite:
        cls = "rare_elite"
    elif is_elite:
        cls = "elite"
    elif is_rare:
        cls = "rare"
    elif lvl is not None:
        cls = "normal"
    else:
        cls = "unknown"
    return lvl, cls


def estimate_camera_shift(prev_gray: np.ndarray | None, cur_gray: np.ndarray) -> tuple[float, float, float]:
    """Fast J1900-safe global frame translation `(dx, dy)` and mean motion magnitude."""
    if prev_gray is None or prev_gray.shape != cur_gray.shape:
        return 0.0, 0.0, 0.0
    h, w = cur_gray.shape
    scene = np.s_[h // 5:4 * h // 5, w // 6:5 * w // 6]
    small_prev = cv2.resize(prev_gray[scene], (160, 90), interpolation=cv2.INTER_AREA)
    small_cur = cv2.resize(cur_gray[scene], (160, 90), interpolation=cv2.INTER_AREA)
    # Use the median tile to ignore local animation, combat text and the player model.
    change = small_cur.astype(np.int16) - small_prev
    change -= int(np.median(change))
    diff = np.abs(change).reshape(3, 30, 4, 40)
    motion = float(np.median(diff.mean(axis=(1, 3))))
    if motion < 0.8:
        return 0.0, 0.0, round(motion, 2)
    (dx_s, dy_s), response = cv2.phaseCorrelate(small_prev.astype(np.float32), small_cur.astype(np.float32))
    if response < 0.2:
        return 0.0, 0.0, round(motion, 2)
    scale_x = cur_gray[scene].shape[1] / 160.0
    scale_y = cur_gray[scene].shape[0] / 90.0
    return float(dx_s * scale_x), float(dy_s * scale_y), round(motion, 2)


def detect_world_candidates(
    frame_bgr: np.ndarray,
    *,
    prev_gray: np.ndarray | None = None,
    camera_shift_xy: tuple[float, float] = (0.0, 0.0),
    ui_windows: dict[str, Any] | None = None,
    scene_profile: SceneProfile | None = None,
) -> list[tuple[str, int, int]]:
    """Discover world-space candidates via nameplates, `!`/`?` quest markers, floating overhead
    names (nameplates OFF), sparkles/objects, and camera-compensated motion blobs.

    Automatically masks out ANY dynamically discovered UI panel (`quest_bbox`, `loot_bbox`,
    `world_map_bbox`) and suppresses noisy `floating_enemy` blobs in high-red-clutter biomes.
    """
    win = ui_windows if ui_windows is not None else detect_native_ui_windows(frame_bgr, scene_profile=scene_profile)
    if win.get("world_map"):
        return []

    found: list[tuple[str, int, int]] = list(basic_candidates(frame_bgr))
    h, w = frame_bgr.shape[:2]

    # 1. Floating red overhead mob names when nameplates are OFF (suppressed when biome itself is lava/red dirt!)
    if scene_profile is None or scene_profile.red_visual_trust >= 0.50:
        for kind, cx, cy in detect_floating_names(frame_bgr):
            if not any(math.hypot(cx - ex, cy - ey) < 28 for _, ex, ey in found):
                found.append((kind, cx, cy))

    # 2. Interactive ground objects / quest sparkles (tight gold glint with dark local contrast)
    top, bottom = int(h * 0.16), int(h * 0.78)
    left, right = int(w * 0.14), int(w * 0.86)
    roi = frame_bgr[top:bottom, left:right]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sparkle = cv2.inRange(hsv, (19, 130, 232), (38, 255, 255))
    contours, _ = cv2.findContours(sparkle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if 16 <= area <= int(w * h * 0.005) and 0.45 <= bw / max(bh, 1) <= 2.2:
            cx, cy = left + x + bw // 2, top + y + bh // 2
            if not any(math.hypot(cx - ex, cy - ey) < 24 for _, ex, ey in found):
                found.append(("object", cx, cy))

    # 3. Motion candidates only when camera & character are genuinely steady (rejects forward-walk parallax)
    if prev_gray is not None and math.hypot(*camera_shift_xy) < 3.0:
        cur_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if prev_gray.shape == cur_gray.shape:
            diff = cv2.absdiff(cur_gray[top:bottom, left:right], prev_gray[top:bottom, left:right])
            if float(diff.mean()) <= 6.5:
                _, th = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
                th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                m_cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in m_cnts:
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    if bw * bh >= max(120, int(w * h * 0.0005)) and bh < int(h * 0.45):
                        cx, cy = left + x + bw // 2, top + y + bh // 2
                        if not any(math.hypot(cx - ex, cy - ey) < 28 for _, ex, ey in found):
                            found.append(("motion_unit", cx, cy))

    # Filter out false golden `!`/`?` or sparkle markers embedded directly inside blazing lava/fire
    if any(k in ("quest", "object") for k, _, _ in found):
        full_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        cleaned: list[tuple[str, int, int]] = []
        for k, cx, cy in found:
            if k in ("quest", "object"):
                x0, y0 = max(0, cx - 12), max(0, cy - 12)
                x1, y1 = min(w, cx + 12), min(h, cy + 12)
                sub = full_hsv[y0:y1, x0:x1]
                if sub.size:
                    fire_ratio = float(
                        (((sub[:, :, 0] <= 22) | (sub[:, :, 0] >= 168)) & (sub[:, :, 1] >= 110) & (sub[:, :, 2] >= 90)).mean()
                    )
                    thresh = 0.30 if (scene_profile is not None and (scene_profile.red_clutter_high or scene_profile.gold_clutter_high)) else 0.48
                    if fire_ratio >= thresh:
                        continue
            cleaned.append((k, cx, cy))
        found = cleaned

    # Mask out standard fixed HUD zones (bottom-left chat frame & top-right minimap/quest tracker)
    # so chat scroll arrows and tracker icons never masquerade as world NPCs or ground objects.
    def _in_static_hud(kind: str, px: int, py: int) -> bool:
        if kind == "enemy":
            return False
        if px < int(w * 0.28) and py > int(h * 0.62):
            return True
        return px > int(w * 0.78) and py < int(h * 0.48)

    found = [(k, cx, cy) for k, cx, cy in found if not _in_static_hud(k, cx, cy)]

    # Mask out any candidates sitting inside dynamically discovered UI panels (any scale/position!)
    excl_boxes = [
        b for b in (win.get("quest_bbox"), win.get("loot_bbox"), win.get("world_map_bbox"))
        if isinstance(b, tuple) and len(b) == 4
    ]
    if excl_boxes:
        def _inside_any(px: int, py: int) -> bool:
            for bx, by, bw_b, bh_b in excl_boxes:
                if (bx - 6) <= px <= (bx + bw_b + 6) and (by - 16) <= py <= (by + bh_b + 24):
                    return True
            return False
        found = [(k, cx, cy) for k, cx, cy in found if not _inside_any(cx, cy)]

    return sorted(found, key=lambda c: (c[1] - w * 0.5) ** 2 + (c[2] - h * 0.52) ** 2)


@dataclass
class _TrackedBlob:
    unit_id: str
    kind: str
    xy: tuple[int, int]
    vel_xy: tuple[float, float]
    first_seen_t: float
    last_seen_t: float
    samples: int = 1


class PatrolRiskTracker:
    """Multi-frame unit tracker & pull/add risk assessor (Section 4.4)."""

    def __init__(self, *, max_match_px: float = 48.0, expire_s: float = 2.0) -> None:
        self.max_match_px = float(max_match_px)
        self.expire_s = float(expire_s)
        self._blobs: dict[str, _TrackedBlob] = {}
        self._next_id = 1
        self._recent_kills: list[tuple[float, tuple[float, float] | None]] = []

    def reset(self) -> None:
        self._blobs.clear()
        self._recent_kills.clear()

    def record_kill(self, now: float, map_pct: tuple[float, float] | None = None) -> None:
        self._recent_kills.append((float(now), map_pct))
        self._recent_kills = [(t, p) for t, p in self._recent_kills if float(now) - t <= 420.0]

    def update(
        self,
        now: float,
        raw_candidates: list[tuple[str, int, int]],
        *,
        screen_w: int = 800,
        screen_h: int = 450,
        camera_shift_xy: tuple[float, float] = (0.0, 0.0),
    ) -> list[NearbyUnit]:
        t = float(now)
        self._blobs = {k: b for k, b in self._blobs.items() if t - b.last_seen_t <= self.expire_s}
        used_ids: set[str] = set()
        center_x, center_y = screen_w * 0.5, screen_h * 0.52
        cam_dx, cam_dy = float(camera_shift_xy[0]), float(camera_shift_xy[1])
        camera_turning = math.hypot(cam_dx, cam_dy) >= 8.0

        units: list[NearbyUnit] = []
        for kind, cx, cy in raw_candidates:
            best_id = None
            best_d = self.max_match_px
            for uid, blob in self._blobs.items():
                if uid in used_ids:
                    continue
                pred_x = blob.xy[0] + cam_dx
                pred_y = blob.xy[1] + cam_dy
                d = math.hypot(cx - pred_x, cy - pred_y)
                if d < best_d:
                    best_d = d
                    best_id = uid
            if best_id is not None:
                blob = self._blobs[best_id]
                used_ids.add(best_id)
                dt = max(0.05, t - blob.last_seen_t)
                vx = ((cx - blob.xy[0]) - cam_dx) / dt
                vy = ((cy - blob.xy[1]) - cam_dy) / dt
                blob.vel_xy = (0.6 * blob.vel_xy[0] + 0.4 * vx, 0.6 * blob.vel_xy[1] + 0.4 * vy)
                blob.xy = (cx, cy)
                blob.kind = kind
                blob.last_seen_t = t
                blob.samples += 1
            else:
                best_id = f"u{self._next_id}"
                self._next_id += 1
                blob = _TrackedBlob(best_id, kind, (cx, cy), (0.0, 0.0), t, t, 1)
                self._blobs[best_id] = blob
                used_ids.add(best_id)

            approaching: bool | None = None
            if blob.samples >= 2 and not camera_turning:
                to_center_x, to_center_y = center_x - cx, center_y - cy
                dist_c = max(1.0, math.hypot(to_center_x, to_center_y))
                radial_v = (blob.vel_xy[0] * to_center_x + blob.vel_xy[1] * to_center_y) / dist_c
                if radial_v > 6.0:
                    approaching = True
                elif radial_v < -6.0:
                    approaching = False

            units.append(
                NearbyUnit(
                    unit_id=blob.unit_id,
                    kind=kind,
                    screen_xy=(cx, cy),
                    vel_xy=(round(blob.vel_xy[0], 1), round(blob.vel_xy[1], 1)),
                    approaching=approaching,
                    last_seen_t=t,
                )
            )
        return units

    def assess_pull_risk(
        self,
        target_xy: tuple[int, int] | None,
        units: list[NearbyUnit],
        *,
        verified_spell_range_ok: bool | None = None,
        narrow_space: bool = False,
        retreat_clear: bool | None = None,
        pet_path_safe: bool | None = None,
        now: float = 0.0,
        map_pct: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        approaching_neighbors = 0
        receding_neighbors = 0
        crowded_neighbors = 0
        for u in units:
            if u.kind not in ("enemy", "floating_enemy", "patrol"):
                continue
            if u.approaching is True:
                approaching_neighbors += 1
            elif u.approaching is False:
                receding_neighbors += 1
            if target_xy is not None and math.hypot(u.screen_xy[0] - target_xy[0], u.screen_xy[1] - target_xy[1]) <= 110:
                crowded_neighbors += 1

        respawn_risk = False
        if map_pct is not None:
            for kt, kp in self._recent_kills:
                if (
                    kp is not None
                    and 150.0 <= (now - kt) <= 390.0
                    and math.hypot(map_pct[0] - kp[0], map_pct[1] - kp[1]) <= 1.5
                ):
                    respawn_risk = True
                    break

        reasons: list[str] = []
        risk = "low"
        if approaching_neighbors > 0:
            risk = "high"
            reasons.append(f"approaching_neighbors={approaching_neighbors}")
        if crowded_neighbors > 0 and receding_neighbors == 0:
            risk = "high"
            reasons.append(f"clustered_neighbors={crowded_neighbors}")
        if retreat_clear is False:
            risk = "high"
            reasons.append("retreat_path_blocked")
        if pet_path_safe is False:
            risk = "high"
            reasons.append("pet_path_risks_adds")
        if narrow_space and (crowded_neighbors > 0 or respawn_risk):
            risk = "high"
            reasons.append("narrow_space_or_respawn")
        if risk == "low" and (crowded_neighbors > 0 and receding_neighbors > 0):
            risk = "wait_patrol"
            reasons.append("neighbor_receding_wait_for_separation")
        if risk == "low" and verified_spell_range_ok is False:
            risk = "reposition"
            reasons.append("spell_range_not_verified")

        return {
            "risk": risk,
            "approaching_neighbors": approaching_neighbors,
            "receding_neighbors": receding_neighbors,
            "crowded_neighbors": crowded_neighbors,
            "respawn_risk": respawn_risk,
            "reasons": reasons,
        }


class ScreenPerceptionExtractor:
    """Convert raw BGR frames + calibrated `ScreenProfile` + optional local OCR into a
    rich `WorldSnapshot` while keeping J1900 CPU cost low (single-threaded OpenCV, gated ROI OCR).
    """

    def __init__(
        self, profile: Any, ocr: Any = None, *, ocr_interval_s: float = 0.8
    ) -> None:
        self.profile = profile
        self.ocr = ocr
        self.ocr_interval_s = max(0.2, float(ocr_interval_s))
        self.patrol_tracker = PatrolRiskTracker()
        self.scene_baseline = SceneBaseline()
        self.layout = DynamicSessionLayout()
        self._prev_gray: np.ndarray | None = None
        self._resume_world_frames = 0
        self._next_position_read = 0.0
        self._player_level: int | None = None
        self._next_quest_ocr = 0.0
        self._next_error_ocr = 0.0
        self._hp_reads = {}
        self._last_error_text = ""

    def _read_hp(self, frame, scaled, regions, key, now, *, selected):
        bar_styles = getattr(self.profile, "bar_styles", {}) or {}
        value = measure_bar_fill(
            scaled,
            regions[key],
            bar_kind="hp",
            allow_zero=selected,
            bar_style=bar_styles.get(key),
        )
        text_box = regions.get(key + "_text")
        if (
            self.ocr is None
            or (key == "target_hp" and not selected)
            or (text_box is None and value is not None)
        ):
            return value
        x, y, w, h = text_box or regions[key]
        sx, sy = frame.shape[1] / scaled.shape[1], frame.shape[0] / scaled.shape[0]
        x0, y0 = round(x * sx), round(y * sy)
        x1, y1 = round((x + w) * sx), round((y + h) * sy)
        crop = frame[y0:y1, x0:x1]
        if not crop.size:
            return value
        previous = self._hp_reads.get(key)
        if previous:
            sample, reading, when = previous
            if np.array_equal(crop, sample):
                return reading if reading is not None else value
            if now - when < self.ocr_interval_s:
                return value
        raw = self.ocr.read_text(frame, x0, y0, x1 - x0, y1 - y0).strip()
        fraction = re.search(r"(?<!\d)(\d+)\s*/\s*(\d+)(?!\d)", raw)
        percent = re.search(r"(?<!\d)(\d{1,3})\s*[%％]", raw)
        reading = None
        if (
            fraction
            and 0 <= int(fraction[1]) <= int(fraction[2])
            and int(fraction[2]) > 0
        ):
            reading = round(100 * int(fraction[1]) / int(fraction[2]), 1)
        elif percent and int(percent[1]) <= 100:
            reading = float(percent[1])
        elif (
            selected
            and key == "target_hp"
            and raw.casefold() in ("dead", "corpse", "死亡", "尸体", "屍體")
        ):
            reading = 0.0
        self._hp_reads[key] = (crop.copy(), reading, now)
        return reading if reading is not None else value

    @staticmethod
    def _merged_hits(hits, ui_win):
        # Augment template hits with detected native dialog/loot buttons when templates weren't calibrated
        merged_hits = dict(hits)
        if ui_win["world_map"]:
            merged_hits["native_world_map"] = (0, 0)
        if ui_win["npc_dialog"]:
            merged_hits["native_npc_dialog"] = ui_win["quest_cancel_btn"] or (0, 0)
        if ui_win["framed_panel"]:
            merged_hits["native_framed_panel"] = (0, 0)
        if (
            ui_win["quest_dialog"]
            and ui_win["quest_primary_btn"]
            and not any(k in merged_hits for k in ("accept", "continue", "finish"))
        ):
            merged_hits["accept"] = ui_win["quest_primary_btn"]
        if (
            ui_win["loot_window"]
            and ui_win["loot_slot_xy"]
            and "loot" not in merged_hits
        ):
            merged_hits["loot"] = ui_win["loot_slot_xy"]

        return merged_hits

    def verify_frame(self, frame):
        """Repeat UI detection without advancing tracking histories or running OCR."""
        scaled, hits = self.profile.observe(frame)
        stock_ui = getattr(self.profile, "ui_style", "stock") == "stock"
        windows = detect_native_ui_windows(
            scaled,
            hud_anchor=hits.get("hud"),
            scene_profile=self.scene_baseline.profile if self.scene_baseline.profile.samples >= 3 else None,
            stock_heuristics=stock_ui,
        )
        return scaled, self._merged_hits(hits, windows)

    def extract(
        self,
        frame_bgr: np.ndarray,
        *,
        now: float,
        cursor_xy: tuple[int, int] | None = None,
    ) -> tuple[WorldSnapshot, np.ndarray, dict[str, tuple[int, int]]]:
        self.layout.ensure_resolution(frame_bgr.shape)
        scaled, hits = self.profile.observe(frame_bgr)
        gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
        cam_dx, cam_dy, motion = estimate_camera_shift(self._prev_gray, gray)

        h, w = scaled.shape[:2]
        regions = getattr(self.profile, "regions", {}) or {}
        # Read zone first if due so SceneBaseline resets cleanly on zone transitions!
        zone_name = None
        if "hud" in hits and self.ocr is not None and "zone_text" in regions and now >= self._next_quest_ocr:
            zt = self.ocr.read_text(scaled, *regions["zone_text"]).strip()
            if zt:
                zone_name = zt

        # First-pass UI layout check (world map / dialogs / loot) before updating world scene baseline
        stock_ui = getattr(self.profile, "ui_style", "stock") == "stock"
        bar_styles = getattr(self.profile, "bar_styles", {}) or {}
        ui_win = detect_native_ui_windows(
            scaled,
            hud_anchor=hits.get("hud"),
            cursor_xy=cursor_xy,
            scene_profile=self.scene_baseline.profile if self.scene_baseline.profile.samples >= 3 else None,
            stock_heuristics=stock_ui,
        )
        is_world = ("hud" in hits and not ({"world_map", "loading", "disconnected"} & hits.keys())
                    and not ui_win["world_map"] and not ui_win["quest_dialog"])
        scene_prof = self.scene_baseline.update(
            scaled,
            zone_name=zone_name,
            is_world_view=is_world,
            alive_known=("release_spirit" not in hits and "resurrect_now" not in hits),
        )
        ui_win["ghost_shader"] = bool(scene_prof.ghost_relative)

        raw_cands = detect_world_candidates(
            scaled,
            prev_gray=self._prev_gray,
            camera_shift_xy=(cam_dx, cam_dy),
            ui_windows=ui_win,
            scene_profile=scene_prof,
        )
        self._prev_gray = gray

        hud_ok = ("hud" in hits and not ui_win["world_map"]
                  and not ({"world_map", "loading", "disconnected"} & hits.keys()))

        merged_hits = self._merged_hits(hits, ui_win)

        # Determine screen mode
        screen_mode = "unknown"
        open_windows: set[str] = set()
        if "loading" in merged_hits:
            screen_mode = "loading"
        elif "disconnected" in merged_hits:
            screen_mode = "disconnected"
        elif ui_win["world_map"] or "world_map" in hits:
            screen_mode = "world_map"
            open_windows.add("world_map")
        elif "release_spirit" in merged_hits:
            screen_mode = "release_spirit"
        elif "resurrect_now" in merged_hits:
            screen_mode = "resurrect_popup"
        elif "spirit_healer" in merged_hits:
            screen_mode = "spirit_healer"
        elif "chat_input" in merged_hits:
            screen_mode = "chat_focus"
            open_windows.add("chat")
        elif any(cue in hits for cue in ("panel:bank", "panel:inbox", "panel:compose",
                                         "panel:mailbox", "panel:auctions", "panel:browse", "panel:auction_house")):
            screen_mode = "service_panel"
        elif "loot" in merged_hits or ui_win["loot_window"]:
            screen_mode = "loot"
            open_windows.add("loot")
        elif (ui_win["quest_dialog"] and (not ui_win["npc_dialog"] or any(k.startswith(("dialog:","retry:")) for k in hits))) or any(k in merged_hits for k in ("accept", "continue", "finish", "reward_choice")):
            screen_mode = "quest_dialog"
            open_windows.add("quest_dialog")
        elif "vendor_sell" in merged_hits or "repair_all" in merged_hits:
            screen_mode = "vendor"
            open_windows.add("vendor")
        elif "flight_map" in merged_hits:
            screen_mode = "flight_map"
            open_windows.add("flight_map")
        elif "trainer" in merged_hits:
            screen_mode = "trainer"
            open_windows.add("trainer")
        elif ui_win["npc_dialog"] and not any(k.startswith(("dialog:","retry:")) for k in hits):
            screen_mode="npc_dialog"
        elif ui_win["framed_panel"] and not ({"quests_open","bags_open"} & hits.keys()):
            screen_mode="character_panel"
        elif hud_ok:
            screen_mode = "world"
        elif stock_ui and locate_classic_hud(scaled) is not None:
            screen_mode = "uncalibrated_hud"

        if screen_mode in ("loading", "disconnected"):
            self._resume_world_frames = 2
        elif self._resume_world_frames:
            if screen_mode == "world":
                self._resume_world_frames -= 1
                if self._resume_world_frames:
                    screen_mode = "stabilizing_world"
            else:
                self._resume_world_frames = 2

        map_pct = None
        if screen_mode != "world":
            self._player_level = None
            self._next_position_read = 0.0
        if screen_mode == "world" and self.ocr is not None and now >= self._next_position_read:
            self._next_position_read = now + self.ocr_interval_s
            if "minimap_coords" in regions:
                raw = self.ocr.read_text(scaled, *regions["minimap_coords"]).strip()
                matched = re.fullmatch(r"(\d{1,3}(?:\.\d+)?)\s*[,，/]\s*(\d{1,3}(?:\.\d+)?)", raw)
                if matched:
                    coords = tuple(map(float, matched.groups()))
                    if max(coords) <= 100:
                        map_pct = coords
            if "player_level" in regions:
                raw = self.ocr.read_text(scaled, *regions["player_level"]).strip()
                if re.fullmatch(r"[1-9]\d?", raw) and int(raw) <= 60:
                    self._player_level = int(raw)
        if screen_mode == "world_map" and "map_canvas" in regions and "map_player" in hits:
            mx, my, mw, mh = regions["map_canvas"]
            px, py = hits["map_player"]
            if mw > 1 and mh > 1 and mx <= px < mx + mw and my <= py < my + mh:
                map_pct = (100 * (px - mx) / (mw - 1), 100 * (py - my) / (mh - 1))
        if screen_mode != "world":
            self._prev_gray = None
            cam_dx = cam_dy = motion = 0.0

        in_combat_val: bool | None = None
        if hud_ok:
            in_combat_val = bool(("combat" in merged_hits) or (screen_mode=="world" and ui_win["combat_glow"]))

        posture = "unknown"
        if "release_spirit" in merged_hits:
            posture = "dead"
        elif "resurrect_now" in merged_hits or (screen_mode == "world" and ui_win["ghost_shader"]):
            posture = "ghost"
        elif hud_ok:
            posture = "standing"

        self_st = SelfState(in_combat=in_combat_val, posture=posture)
        self_st.level = self._player_level
        if hud_ok:
            if "player_hp" in regions:
                self_st.hp_pct = self._read_hp(frame_bgr,scaled,regions,"player_hp",now,selected=True)
            if "player_resource" in regions:
                rtype, rpct = detect_resource_bar(
                    scaled,
                    regions["player_resource"],
                    bar_style=bar_styles.get("player_resource"),
                )
                self_st.resource_type = rtype
                self_st.resource_pct = rpct
            if "breath_bar" in regions:
                b_pct = measure_bar_fill(scaled, regions["breath_bar"], bar_kind="breath", allow_zero=False)
                if b_pct is not None and b_pct < 99.5:
                    self_st.breath_pct = b_pct
                    self_st.posture = "swimming"
            if "cast_bar" in regions:
                c_pct = measure_bar_fill(
                    scaled,
                    regions["cast_bar"],
                    bar_kind="cast",
                    allow_zero=False,
                    bar_style=bar_styles.get("cast_bar"),
                )
                if c_pct is not None and c_pct > 2.0:
                    self_st.cast_bar = CastState(remaining_s=round(max(0.1, (100.0 - c_pct) * 0.02), 2))

        # Target frame: ONLY read target HP as 0.0 when target reaction/header confirms a target is actually selected!
        tgt = TargetState()
        if hud_ok and "target_name" in regions:
            reaction, tapped, conf = detect_target_reaction(scaled, regions["target_name"])
            tgt.reaction = reaction
            tgt.tapped_by_other = tapped
            tgt.confidence = conf
        sel_ring = detect_selection_ring(scaled,reaction=tgt.reaction) if hud_ok and screen_mode=="world" else None
        target_selected = tgt.reaction != "unknown" or (sel_ring is not None)
        if hud_ok and "target_hp" in regions:
            tgt.hp_pct = self._read_hp(frame_bgr,scaled,regions,"target_hp",now,selected=target_selected)
            if tgt.hp_pct is not None:
                tgt.alive = tgt.hp_pct > 0.0
        if hud_ok and "target_cast_bar" in regions and target_selected:
            tc_pct = measure_bar_fill(scaled, regions["target_cast_bar"], bar_kind="cast", allow_zero=False)
            if tc_pct is not None and tc_pct > 2.0:
                tgt.casting = CastState(remaining_s=round(max(0.1, (100.0 - tc_pct) * 0.02), 2), interruptible=True)
        if hud_ok and self.ocr is not None and "target_name" in regions and (target_selected or self_st.in_combat):
            name_txt = self.ocr.read_text(scaled, *regions["target_name"]).strip()
            if name_txt:
                tgt.name = name_txt
        if hud_ok and self.ocr is not None and "target_level" in regions and tgt.name:
            lvl_txt = self.ocr.read_text(scaled, *regions["target_level"]).strip()
            tgt.level, tgt.classification = parse_target_level_text(lvl_txt)
        # Facing cue from target selection ring horizontal position on screen
        if sel_ring is not None:
            ring_react, rx, ry = sel_ring
            if tgt.reaction in ("unknown", ring_react):
                tgt.screen_xy = (rx, ry)
            if tgt.reaction == "unknown":
                tgt.reaction = ring_react
            tgt.facing_ok = abs(rx - w * 0.5) <= w * 0.24

        # Gated red error banner OCR (only fires OCR when red error pixels are actually visible!)
        err_msg = ""
        err_code = ""
        if hud_ok and ui_win["has_red_error"]:
            if self.ocr is not None and "error_text" in regions and now >= self._next_error_ocr:
                self._last_error_text = self.ocr.read_text(scaled, *regions["error_text"]).strip()
                self._next_error_ocr = now + self.ocr_interval_s
            if self._last_error_text:
                err_msg = self._last_error_text
                err_code = classify_error_text(err_msg)
                if err_code == "evade":
                    tgt.evading = True
        else:
            self._last_error_text = ""

        units = self.patrol_tracker.update(
            now, raw_cands, screen_w=w, screen_h=h, camera_shift_xy=(cam_dx, cam_dy)
        )
        # Optional pure-pixel action bar slot states: read from NATIVE `frame_bgr` crop (<0.05ms)
        # so crisp 1px red out-of-range keybind digits are never blurred away by 800px downscaling.
        action_bar_meta: dict[str, Any] = {"scene_profile": scene_prof.to_dict(), "camera_shift_x": cam_dx}
        action_bar_meta["player_hp_unreadable"] = "player_hp" in regions and self_st.hp_pct is None
        if hud_ok and "action_bar" in regions:
            fh0, fw0 = frame_bgr.shape[:2]
            ax, ay, aw, ah = (int(v) for v in regions["action_bar"])
            sx, sy = fw0 / float(max(1, w)), fh0 / float(max(1, h))
            nat_bar = (round(ax * sx), round(ay * sy), round(aw * sx), round(ah * sy))
            slots = inspect_action_bar_slots(frame_bgr, nat_bar, num_slots=12)
            action_bar_meta["slots"] = [
                {
                    "slot": s.slot_idx,
                    "ready": s.ready,
                    "cd": s.on_cooldown,
                    "oor": s.out_of_range,
                    "oom": s.out_of_resource,
                }
                for s in slots
            ]
            if slots and any(s.out_of_range for s in slots[:4]):
                tgt.distance_band = "far"

        snap = WorldSnapshot(
            now=float(now),
            self_state=self_st,
            target=tgt,
            surroundings=SurroundingsState(nearby_units=units),
            ui=UIState(
                hud_visible=hud_ok,
                screen_mode=screen_mode,
                open_windows=open_windows,
                error_message=err_msg,
                error_code=err_code,
                zone_name=zone_name,
                map_pct=map_pct,
                frame_motion=motion,
                screen_w=w,
                screen_h=h,
            ),
            client_meta=action_bar_meta,
        )
        if screen_mode == "world":
            try:
                from .lamp_state import read_minimap_facing

                _facing = read_minimap_facing(frame_bgr)
                if _facing is not None:
                    snap.client_meta["facing_deg"] = round(float(_facing), 1)
            except Exception:  # noqa: BLE001
                pass
        for name in merged_hits:
            if name.startswith("buff:"):
                self_st.buffs.add(name[5:])
            elif name.startswith("target_debuff:"):
                tgt.debuffs.add(name[14:])
            elif name.startswith("cc:"):
                self_st.cc_effects.add(name[3:])
        if "has_shield" in merged_hits:
            snap.capabilities.has_shield=True
        if "has_wand" in merged_hits:
            snap.capabilities.has_wand=True
        if "retreat_clear" in merged_hits or "retreat_blocked" in merged_hits:
            snap.surroundings.retreat_path_clear="retreat_blocked" not in merged_hits
        if "melee_range" in merged_hits:
            tgt.distance_band="melee"
        if "target_fleeing" in merged_hits:
            tgt.fleeing=True
        if "cover_corner" in merged_hits:
            snap.surroundings.cover_corners.append(merged_hits["cover_corner"])
        if "narrow_space" in merged_hits:
            snap.surroundings.narrow_space=True
        if "pet_path_blocked" in merged_hits:
            snap.surroundings.pet.path_safe=False
        if "dot_active" in merged_hits:
            self_st.dot_active=True
        if "recently_bandaged" in merged_hits:
            self_st.bandage_debuff_until=now+1
        return snap, scaled, merged_hits
