"""Scene-adaptive visual baseline & version/aspect-ratio-agnostic UI panel discovery.

Never freezes 16:9 pixel rectangles, single-version UI layouts, or single-biome color
assumptions:
  1. `SceneBaseline`: Learns the current map's live lighting, saturation, and natural
     red/orange/gold clutter online (resetting automatically on zone change). Demotes
     visual color cues in high-clutter biomes (Barrens dirt, Molten Core lava, Booty Bay
     red wood, blinding snow) and detects ghost shader by *relative* saturation drop.
  2. `detect_quest_parchment_any_scale`, `detect_world_map_any_layout`,
     `detect_loot_panel_any_position`: Find Classic/TBC/Wrath/Retail UI panels at ANY
     aspect ratio (4:3, 16:9, 16:10, 21:9) and ANY UI scale by structural geometry,
     locating buttons strictly relative to the discovered panel bounds.
  3. `discover_panel_from_diff`: Action-verified UI discovery — compares before/after
     frames around pressing `M`/`L`/`B` or clicking an NPC/corpse to discover the exact
     panel & button rectangles for the current client version automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SceneProfile:
    """Live per-zone empirical visual statistics (never hardcoded per zone name)."""

    samples: int = 0
    val_p50: float = 100.0
    sat_p50: float = 110.0
    living_sat_baseline: float | None = None
    red_bg_ratio: float = 0.0
    orange_bg_ratio: float = 0.0
    gold_bg_ratio: float = 0.0
    lighting: str = "normal"  # dark_night_or_cave | normal | bright_snow_or_sun
    red_clutter_high: bool = False
    gold_clutter_high: bool = False
    ghost_relative: bool = False
    red_visual_trust: float = 1.0  # 0.25..1.0: tells agent whether red cues need TAB/OCR confirmation

    def to_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "val_p50": round(self.val_p50, 1),
            "sat_p50": round(self.sat_p50, 1),
            "red_bg_ratio": round(self.red_bg_ratio, 4),
            "orange_bg_ratio": round(self.orange_bg_ratio, 4),
            "gold_bg_ratio": round(self.gold_bg_ratio, 4),
            "lighting": self.lighting,
            "red_clutter_high": self.red_clutter_high,
            "gold_clutter_high": self.gold_clutter_high,
            "ghost_relative": self.ghost_relative,
            "red_visual_trust": round(self.red_visual_trust, 2),
        }


class SceneBaseline:
    """Online per-zone scene statistics tracker with automatic reset on zone change."""

    def __init__(self, *, ema_alpha: float = 0.22) -> None:
        self.ema_alpha = float(ema_alpha)
        self.profile = SceneProfile()
        self._zone_tag: str | None = None

    def reset_for_zone(self, zone_name: str | None = None) -> None:
        """Reset biome clutter stats on map transition while preserving living saturation baseline."""
        prev_living_sat = self.profile.living_sat_baseline
        self.profile = SceneProfile(living_sat_baseline=prev_living_sat)
        self._zone_tag = zone_name

    def update(
        self,
        frame_bgr: np.ndarray,
        *,
        zone_name: str | None = None,
        is_world_view: bool = True,
        alive_known: bool | None = None,
    ) -> SceneProfile:
        if zone_name and self._zone_tag and zone_name != self._zone_tag:
            self.reset_for_zone(zone_name)
        elif zone_name:
            self._zone_tag = zone_name
        if not is_world_view or frame_bgr is None or frame_bgr.size == 0:
            return self.profile

        h, w = frame_bgr.shape[:2]
        vp = frame_bgr[int(h * 0.16) : int(h * 0.78), int(w * 0.10) : int(w * 0.90)]
        small = cv2.resize(vp, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        cur_val = float(np.median(val))
        cur_sat = float(np.median(sat))
        cur_red = float((((hue <= 6) | (hue >= 172)) & (sat >= 110) & (val >= 75)).mean())
        cur_orange = float(((hue >= 5) & (hue <= 20) & (sat >= 100) & (val >= 70)).mean())
        cur_gold = float(((hue >= 18) & (hue <= 36) & (sat >= 130) & (val >= 140)).mean())

        p = self.profile
        if p.samples == 0:
            p.val_p50 = cur_val
            p.sat_p50 = cur_sat
            p.red_bg_ratio = cur_red
            p.orange_bg_ratio = cur_orange
            p.gold_bg_ratio = cur_gold
        else:
            a = self.ema_alpha
            p.val_p50 = (1.0 - a) * p.val_p50 + a * cur_val
            p.sat_p50 = (1.0 - a) * p.sat_p50 + a * cur_sat
            p.red_bg_ratio = (1.0 - a) * p.red_bg_ratio + a * cur_red
            p.orange_bg_ratio = (1.0 - a) * p.orange_bg_ratio + a * cur_orange
            p.gold_bg_ratio = (1.0 - a) * p.gold_bg_ratio + a * cur_gold
        p.samples += 1

        # Track normal living saturation baseline for relative ghost-shader detection across any gamma
        if alive_known is not False and cur_sat >= 45.0:
            if p.living_sat_baseline is None:
                p.living_sat_baseline = cur_sat
            else:
                p.living_sat_baseline = 0.92 * p.living_sat_baseline + 0.08 * cur_sat

        if p.val_p50 >= 145.0:
            p.lighting = "bright_snow_or_sun"
        elif p.val_p50 <= 62.0:
            p.lighting = "dark_night_or_cave"
        else:
            p.lighting = "normal"

        # High red/lava/terracotta clutter (Barrens, Molten Core lava, Burning Steppes, Booty Bay wood)
        p.red_clutter_high = (p.red_bg_ratio >= 0.045) or (p.orange_bg_ratio >= 0.16)
        p.gold_clutter_high = p.gold_bg_ratio >= 0.10
        if p.red_bg_ratio >= 0.08 or p.orange_bg_ratio >= 0.28:
            p.red_visual_trust = 0.25
        elif p.red_clutter_high:
            p.red_visual_trust = 0.55
        else:
            p.red_visual_trust = 1.0

        # Relative ghost shader check (works across any monitor gamma / capture card!)
        rel_drop = (
            p.living_sat_baseline is not None
            and p.living_sat_baseline >= 65.0
            and (cur_sat / p.living_sat_baseline) <= 0.42
            and cur_sat <= 40.0
        )
        abs_ghost = cur_sat < 24.0 and float(np.percentile(sat, 90)) < 56.0
        p.ghost_relative = bool(rel_drop or abs_ghost)
        return p


def detect_quest_parchment_any_scale(frame_bgr: np.ndarray) -> dict[str, Any] | None:
    """Find a Classic/TBC/Wrath quest or gossip parchment dialog at ANY aspect ratio (4:3, 16:9, 21:9)
    and ANY UI scale — locating dark-red buttons strictly relative to the discovered parchment box!
    """
    h, w = frame_bgr.shape[:2]
    # Search left 52% of viewport (quest dialogs live on the left side at any scale)
    roi = frame_bgr[int(h * 0.08) : int(h * 0.85), 0 : int(w * 0.52)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    parch_mask = cv2.inRange(hsv, (12, 35, 105), (29, 155, 250))
    parch_mask = cv2.morphologyEx(parch_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    parch_mask = cv2.morphologyEx(parch_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(parch_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    y_off = int(h * 0.08)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area_frac = (bw * bh) / float(w * h)
        aspect = bw / max(bh, 1)
        # Quest parchment box: upright rectangle, 2.5%..28% of viewport area, solid rectangular fill
        if not (0.025 <= area_frac <= 0.28 and 0.42 <= aspect <= 1.25):
            continue
        fill = float(cv2.contourArea(cnt)) / max(1.0, float(bw * bh))
        if fill < 0.62:
            continue
        # Verify dark dialog frame border immediately below the parchment (where Accept/Continue/Goodbye buttons sit)
        abs_x, abs_y = x, y + y_off
        band_y0 = min(h - 2, abs_y + bh - max(2, int(bh * 0.04)))
        band_y1 = min(h, abs_y + bh + max(12, int(bh * 0.20)))
        band_x0 = max(0, abs_x - 4)
        band_x1 = min(w, abs_x + bw + 8)
        if band_y1 <= band_y0 or band_x1 <= band_x0:
            continue
        btn_hsv = cv2.cvtColor(frame_bgr[band_y0:band_y1, band_x0:band_x1], cv2.COLOR_BGR2HSV)
        btn_dark = float((btn_hsv[:, :, 2] <= 75).mean())
        btn_red = (
            ((btn_hsv[:, :, 0] <= 9) | (btn_hsv[:, :, 0] >= 169))
            & (btn_hsv[:, :, 1] >= 95)
            & (btn_hsv[:, :, 2] >= 45)
        )
        if btn_dark < 0.28 or float(btn_red.mean()) < 0.035:
            continue

        # Locate left & right dark-red buttons relative to THIS parchment box
        buttons = cv2.morphologyEx(
            btn_red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 3), np.uint8)
        )
        shapes, _ = cv2.findContours(
            buttons, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        row = []
        for shape in shapes:
            bx, by, bw0, bh0 = cv2.boundingRect(shape)
            cy = band_y0 + by + bh0 // 2
            if (
                2.4 <= bw0 / bh0 <= 10
                and bw * 0.12 <= bw0 <= bw * 0.55
                and abs_y + bh - 2 <= cy <= abs_y + bh + max(6, bh * 0.09)
            ):
                row.append((band_x0 + bx + bw0 // 2, cy))
        row.sort()
        primary_btn = (
            row[0]
            if len(row) == 2 and abs(row[0][1] - row[1][1]) <= max(3, bh * 0.025)
            else None
        )
        cancel_btn = row[-1] if row else None
        # Gossip/single-button dialogs (like 2005 Marshal Dughan `Goodbye`) only have the right button
        cand = {
            "bbox": (abs_x, abs_y, bw, bh),
            "area_frac": round(area_frac, 4),
            "primary_btn": primary_btn,
            "cancel_btn": cancel_btn,
            "is_gossip_only": primary_btn is None,
        }
        if best is None or area_frac > best["area_frac"]:
            best = cand
    return best


def detect_world_map_any_layout(frame_bgr: np.ndarray) -> dict[str, Any]:
    """Detect BOTH full-screen world maps (16:9 OR 4:3 without black bars) AND windowed overlay maps (`ogre_005`)."""
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # 1. Full-screen World Map: dark top title bar + huge parchment/ocean interior + NO player green HP bar in top-left
    top_bar = hsv[: max(6, int(h * 0.085)), int(w * 0.14) : int(w * 0.86)]
    top_dark = float((top_bar[:, :, 2] <= 70).mean())
    tl = hsv[: max(8, int(h * 0.14)), : max(12, int(w * 0.22))]
    tl_green = float(
        ((tl[:, :, 0] >= 40) & (tl[:, :, 0] <= 85) & (tl[:, :, 1] >= 120) & (tl[:, :, 2] >= 90)).mean()
    )
    c_hsv = hsv[int(h * 0.14) : int(h * 0.88), int(w * 0.16) : int(w * 0.84)]
    map_tan = float(((c_hsv[:, :, 0] >= 10) & (c_hsv[:, :, 0] <= 34) & (c_hsv[:, :, 1] >= 45) & (c_hsv[:, :, 2] >= 75)).mean())
    map_sea = float(((c_hsv[:, :, 0] >= 80) & (c_hsv[:, :, 0] <= 122) & (c_hsv[:, :, 1] >= 20) & (c_hsv[:, :, 1] <= 150) & (c_hsv[:, :, 2] >= 55) & (c_hsv[:, :, 2] <= 205)).mean())
    if top_dark >= 0.65 and tl_green < 0.001 and (map_tan >= 0.45 or (map_tan >= 0.22 and map_tan + map_sea >= 0.70)):
        return {"mode": "full_world_map", "bbox": (int(w * 0.12), int(h * 0.08), int(w * 0.76), int(h * 0.88))}

    # 2. Windowed / Partial World Map overlay (e.g. `ogre_005.jpg` framed parchment map window)
    map_mask = cv2.inRange(hsv, (10, 45, 70), (34, 210, 240))
    map_mask = cv2.morphologyEx(map_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(map_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area_frac = (bw * bh) / float(w * h)
        aspect = bw / max(bh, 1)
        if not (0.08 <= area_frac <= 0.45 and 1.15 <= aspect <= 2.0):
            continue
        fill = float(cv2.contourArea(cnt)) / max(1.0, float(bw * bh))
        if fill < 0.64:
            continue
        # Must have a crisp framed dark/brown titlebar + straight horizontal top border edge right above it
        if y < 6 or y + 2 >= h or bw < 40:
            continue
        tb = hsv[max(0, y - 20) : y, x : x + bw]
        tb_dark = float((tb[:, :, 2] <= 115).mean()) if tb.size else 0.0
        edge_x0, edge_x1 = x + 6, x + bw - 6
        top_edge = float(np.abs(gray[y + 2, edge_x0:edge_x1].astype(np.int16) - gray[max(0, y - 2), edge_x0:edge_x1].astype(np.int16)).mean())
        if tb_dark >= 0.72 and top_edge >= 18.0:
            return {"mode": "overlay_world_map", "bbox": (x, y, bw, bh)}

    return {"mode": "none", "bbox": None}


def detect_loot_panel_any_position(
    frame_bgr: np.ndarray,
    *,
    cursor_xy: tuple[int, int] | None = None,
    exclude_bbox: tuple[int, int, int, int] | None = None,
) -> dict[str, Any] | None:
    """Detect a compact dark-framed loot window either near `cursor_xy` ("Loot at Mouse")
    or anywhere in the left/upper-left UI region (adapts to any UI scale & aspect ratio).
    """
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Candidate search regions: cursor neighborhood first (if known), then left-side region
    rois: list[tuple[int, int, int, int]] = []
    if cursor_xy is not None:
        cx, cy = int(cursor_xy[0]), int(cursor_xy[1])
        x0 = max(0, cx - int(w * 0.12))
        y0 = max(0, cy - int(h * 0.14))
        x1 = min(w, cx + int(w * 0.16))
        y1 = min(h, cy + int(h * 0.28))
        rois.append((x0, y0, x1 - x0, y1 - y0))
    rois.append((0, int(h * 0.08), int(w * 0.24), int(h * 0.42)))

    for rx, ry, rw, rh in rois:
        if rw < 30 or rh < 40:
            continue
        sub_hsv = hsv[ry : ry + rh, rx : rx + rw]
        # Find compact red close 'X' buttons inside search ROI
        red_x = (
            ((sub_hsv[:, :, 0] <= 8) | (sub_hsv[:, :, 0] >= 170))
            & (sub_hsv[:, :, 1] >= 95)
            & (sub_hsv[:, :, 2] >= 55)
        ).astype(np.uint8) * 255
        contours, _ = cv2.findContours(red_x, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if not (4 <= bw <= 18 and 4 <= bh <= 18 and 0.55 <= bw / max(bh, 1) <= 1.8):
                continue
            # A Classic loot window extends LEFT and DOWN from its top-right red X close button
            ax, ay = rx + bx, ry + by
            pw = max(56, min(int(w * 0.14), ax + bw))
            ph = max(72, min(int(h * 0.26), h - ay))
            px = max(0, ax + bw - pw)
            py = ay
            if exclude_bbox is not None:
                ex, ey, ew, eh = exclude_bbox
                if px < ex + ew and px + pw > ex and py < ey + eh and py + ph > ey:
                    continue
            panel_v = hsv[py : py + ph, px : px + pw, 2]
            if panel_v.size == 0:
                continue
            dark_ratio = float((panel_v <= 60).mean())
            # First loot item icon sits inside upper-left of the panel
            sx0 = px + max(2, int(pw * 0.08))
            sx1 = px + min(pw, int(pw * 0.42))
            sy0 = py + max(6, int(ph * 0.20))
            sy1 = py + min(ph, int(ph * 0.50))
            slot_crop = frame_bgr[sy0:sy1, sx0:sx1]
            slot_std = float(slot_crop.std()) if slot_crop.size else 0.0
            if dark_ratio >= 0.65 and slot_std >= 35.0:
                return {
                    "bbox": (px, py, pw, ph),
                    "slot_xy": ((sx0 + sx1) // 2, (sy0 + sy1) // 2),
                    "close_xy": (ax + bw // 2, ay + bh // 2),
                }
    return None


def discover_panel_from_diff(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    *,
    min_area_frac: float = 0.008,
    max_area_frac: float = 1.0,
) -> dict[str, Any] | None:
    """Action-verified UI discovery: find the exact bounding box & buttons of a newly opened
    UI panel (Map, Quest Log, Bags, Dialog, Vendor, Loot) from before/after frame diff!

    Works across ANY WoW version, resolution, aspect ratio, or UI scale with ZERO hardcoded coords.
    """
    if before_bgr is None or after_bgr is None or before_bgr.shape != after_bgr.shape:
        return None
    h, w = before_bgr.shape[:2]
    diff = cv2.absdiff(before_bgr, after_bgr)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_diff, 22, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area_frac = (bw * bh) / float(w * h)
        if not (min_area_frac <= area_frac <= max_area_frac):
            continue
        fill = float(cv2.contourArea(cnt)) / max(1.0, float(bw * bh))
        if fill < 0.45:
            continue
        # Scan bottom 18% of the newly opened panel for clickable red/gold UI buttons
        btn_y0 = y + int(bh * 0.80)
        btn_crop = after_bgr[btn_y0 : y + bh, x : x + bw]
        buttons: list[tuple[int, int]] = []
        if btn_crop.size:
            bhsv = cv2.cvtColor(btn_crop, cv2.COLOR_BGR2HSV)
            bred = (((bhsv[:, :, 0] <= 10) | (bhsv[:, :, 0] >= 168)) & (bhsv[:, :, 1] >= 95) & (bhsv[:, :, 2] >= 50)).astype(np.uint8) * 255
            bred = cv2.morphologyEx(bred, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
            bcnts, _ = cv2.findContours(bred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for bc in bcnts:
                bx, by, bbw, bbh = cv2.boundingRect(bc)
                if bbw >= 18 and bbh >= 6 and bbw / max(bbh, 1) >= 1.5:
                    buttons.append((x + bx + bbw // 2, btn_y0 + by + bbh // 2))
            buttons.sort(key=lambda pt: pt[0])
        cand = {
            "bbox": (x, y, bw, bh),
            "area_frac": round(area_frac, 4),
            "fill": round(fill, 2),
            "buttons": buttons,
        }
        if best is None or area_frac > best["area_frac"]:
            best = cand
    return best


class DynamicSessionLayout:
    """Caches action-discovered UI panel boxes for the current client/version/scale,
    invalidating automatically whenever screen resolution changes.
    """

    def __init__(self) -> None:
        self.resolution: tuple[int, int] | None = None
        self.learned_panels: dict[str, dict[str, Any]] = {}

    def ensure_resolution(self, shape: tuple[int, ...]) -> bool:
        res = (int(shape[1]), int(shape[0]))
        if self.resolution is not None and self.resolution != res:
            self.learned_panels.clear()
            self.resolution = res
            return True
        self.resolution = res
        return False

    def learn_panel(self, panel_name: str, before_bgr: np.ndarray, after_bgr: np.ndarray) -> dict[str, Any] | None:
        self.ensure_resolution(after_bgr.shape)
        found = discover_panel_from_diff(before_bgr, after_bgr)
        if found is not None:
            self.learned_panels[panel_name] = found
        return found
