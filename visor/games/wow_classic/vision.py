"""World-space candidate pixels with real-scene border/contrast validation.

Handles:
- Enemy / neutral nameplates (requiring dark top/bottom frame contrast so glowing orange walls
  and lanterns do not masquerade as nameplates), including unhighlighted dim gold plates
- Both `!` (available) and `?` (turn-in) golden quest icons with local contrast checks
- Nameplates-OFF floating crimson/yellow overhead mob names (Section 4.1)
- Ground target selection rings (green/red/orange circle under selected unit feet)
"""

from __future__ import annotations

import cv2
import numpy as np


def _has_dark_bar_border(gray: np.ndarray, x: int, y: int, bw: int, bh: int) -> bool:
    """Real WoW nameplates sit inside a dark 1-2px border above and below the colored fill."""
    h = gray.shape[0]
    fill_mean = float(gray[y : y + bh, x : x + bw].mean())
    if fill_mean < 25.0:
        return False
    # Check thin strips 1-3px above and below the bar
    above = gray[max(0, y - 3) : max(1, y), x : x + bw]
    below = gray[min(h - 1, y + bh) : min(h, y + bh + 3), x : x + bw]
    border_vals = []
    if above.size:
        border_vals.append(float(above.mean()))
    if below.size:
        border_vals.append(float(below.mean()))
    if not border_vals:
        return True
    # Either dark border strip OR strong drop relative to bright bar fill
    return min(border_vals) <= 75.0 or (fill_mean - min(border_vals)) >= 22.0


def _is_whole_dim_nameplate(bw: int, bh: int, w: int) -> bool:
    """An idle mob is at full HP, so its dim bar is always the whole plate (~153x14 at 1280)."""
    scale = w / 1280.0
    return w * 0.085 <= bw <= w * 0.14 and 7 * scale <= bh <= 18 * scale


def _nameplate_points(
    mask: np.ndarray, gray: np.ndarray, *, left: int, top: int, bottom: int, w: int, h: int,
    whole_bar: bool = False,
) -> list[tuple[int, int]]:
    """Points just under the nameplate bars that `mask` picks up inside one region."""
    points: list[tuple[int, int]] = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if whole_bar and not _is_whole_dim_nameplate(bw, bh, w):
            continue
        aspect = bw / max(bh, 1)
        if not (3.2 < aspect < 36.0 and w * 0.018 < bw < w * 0.16 and 2 <= bh <= max(14, int(h * 0.025))):
            continue
        area = cv2.contourArea(contour)
        fill_ratio = area / max(1.0, float(bw * bh))
        # Solid nameplate fills most of its bounding box (even with tiny level badge cut).
        # A dim bar is already size-checked, so a weapon crossing it may cost more fill.
        min_fill = 0.4 if whole_bar else 0.55
        if fill_ratio < min_fill and bh >= 4:
            continue
        if not _has_dark_bar_border(gray, x, y, bw, bh):
            continue
        points.append((left + x + bw // 2, min(bottom - 1, top + y + bh + int(h * 0.032))))
    return points


def candidates(frame: np.ndarray) -> list[tuple[str, int, int]]:
    """Detect world-space enemy nameplates and golden `!`/`?` quest markers cleanly."""
    h, w = frame.shape[:2]
    top, bottom = int(h * 0.13), int(h * 0.80)
    left, right = int(w * 0.12), int(w * 0.83)
    roi_bgr = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    # Vivid golden quest markers ('!' and '?') require high saturation & brightness
    quest_mask = cv2.inRange(hsv, (18, 175, 185), (37, 255, 255))
    # Red enemy nameplates (tighter red hue excludes warm orange walls/lanterns)
    red_mask = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 145, 95), (6, 255, 255)),
        cv2.inRange(hsv, (173, 145, 95), (179, 255, 255)),
    )
    # Neutral yellow nameplates (solid horizontal bar)
    yellow_bar_mask = cv2.inRange(hsv, (20, 160, 155), (34, 255, 255))

    result: list[tuple[str, int, int]] = []

    def _add_enemy(px: int, py: int) -> None:
        if not any(k == "enemy" and abs(px - ex) < 18 and abs(py - ey) < 18 for k, ex, ey in result):
            result.append(("enemy", px, py))

    # 1. Enemy & neutral nameplates (solid filled horizontal bars with crisp dark border)
    for plate_mask in (red_mask, yellow_bar_mask):
        for px, py in _nameplate_points(plate_mask, gray, left=left, top=top, bottom=bottom, w=w, h=h):
            _add_enemy(px, py)
    # An unhighlighted nameplate keeps the gold hue at about half brightness, which the rule
    # above never reaches: every idle mob was invisible until something targeted it. This
    # pass spans the whole width (a plate near the right edge is still whole); its strict
    # whole-bar size check is what keeps the minimap and quest tracker out.
    strip = frame[top:bottom, :]
    dim_gold_mask = cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV), (22, 185, 70), (36, 255, 155))
    for px, py in _nameplate_points(
        dim_gold_mask, cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY),
        left=0, top=top, bottom=bottom, w=w, h=h, whole_bar=True,
    ):
        _add_enemy(px, py)

    # 2. Quest markers ('!' tall narrow AND '?' slightly wider, with local background contrast)
    # Dilate slightly vertically so the dot below '!' and '?' merges cleanly with the stem
    q_merged = cv2.dilate(quest_mask, np.ones((5, 3), np.uint8), iterations=1)
    q_contours, _ = cv2.findContours(q_merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in q_contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        aspect_v = bh / max(bw, 1)
        if not (0.95 <= aspect_v <= 7.5 and h * 0.015 <= bh <= h * 0.085 and bw <= w * 0.045):
            continue
        # Ensure original un-dilated gold pixels actually exist inside and surround isn't a huge gold wall/map
        inner_gold = float((quest_mask[y : y + bh, x : x + bw] > 0).mean())
        pad = 6
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(quest_mask.shape[1], x + bw + pad), min(quest_mask.shape[0], y + bh + pad)
        outer_gold = float((quest_mask[y0:y1, x0:x1] > 0).mean())
        if inner_gold < 0.14 or outer_gold > 0.65:
            continue
        # A tiny hooked edge in foliage can survive dilation as a yellow glyph.
        # Preserve straight stems and markers with a separate dot.
        glyph = quest_mask[y:y+bh,x:x+bw]>0
        rows = np.flatnonzero(glyph.any(axis=1))
        if len(rows)>=4 and rows[-1]-rows[0]+1==len(rows):
            stroke = glyph[rows]
            widths = stroke.sum(axis=1)
            if np.median(widths)<=2:
                centers = (stroke*np.arange(bw)).sum(axis=1)/widths
                if np.ptp(centers)>=2.5:
                    continue
        px = left + x + bw // 2
        py = min(bottom - 1, top + y + bh + int(h * 0.035))
        if not any(k == "quest" and abs(px - qx) < 20 and abs(py - qy) < 20 for k, qx, qy in result):
            result.append(("quest", px, py))

    return sorted(result, key=lambda c: (c[1] - w * 0.5) ** 2 + (c[2] - h * 0.52) ** 2)


def detect_floating_names(frame: np.ndarray) -> list[tuple[str, int, int]]:
    """Detect overhead floating red hostile mob names when nameplates are OFF (Section 4.1).

    Applies two real-biome invariants validated on 159 multi-zone frames (Barrens red dirt,
    Booty Bay red docks, Undercity wood, Tirisfal dark forest):
      1. Pure crimson channel balance (`G <= B + 14` & `R >= 2.2*G` & `R >= 2.1*B`):
         separates true WoW crimson `#FF1818` text from warm terracotta/orange dirt & wood (`G >> B`).
      2. Isolated halo check: pixels immediately above/below the text line must NOT be red,
         rejecting continuous red terrain, banners, or fire.
    """
    h, w = frame.shape[:2]
    top, bottom = int(h * 0.16), int(h * 0.72)
    left, right = int(w * 0.04), int(w * 0.90)
    roi = frame[top:bottom, left:right]
    b, g, r = cv2.split(roi)
    r_f = r.astype(np.float32)
    g_f = np.maximum(1.0, g.astype(np.float32))
    b_f = np.maximum(1.0, b.astype(np.float32))
    red_txt = (
        (r >= 100)
        & (g <= 50)
        & (b <= 62)
        & ((g.astype(np.int16) - b.astype(np.int16)) <= 12)
        & ((r_f - np.maximum(g_f, b_f)) >= 52.0)
        & ((r_f / g_f) >= 2.3)
        & ((r_f / b_f) >= 2.1)
    ).astype(np.uint8) * 255
    # Group letters along a single horizontal text line
    grouped = cv2.dilate(red_txt, np.ones((2, 9), np.uint8), iterations=1)
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rh = red_txt.shape[0]
    out: list[tuple[str, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if not (18 <= bw <= int(w * 0.24) and 3 <= bh <= 14 and bw / max(bh, 1) >= 2.0):
            continue
        stroke_density = float((red_txt[y : y + bh, x : x + bw] > 0).mean())
        if not (0.05 <= stroke_density <= 0.55):
            continue
        # Halo check: strips 2-6px above and below must be far less red than the text strokes
        above = red_txt[max(0, y - 6) : max(0, y - 1), x : x + bw]
        below = red_txt[min(rh, y + bh + 1) : min(rh, y + bh + 6), x : x + bw]
        halo_red = max(
            float((above > 0).mean()) if above.size else 0.0,
            float((below > 0).mean()) if below.size else 0.0,
        )
        if halo_red > 0.03:
            continue
        px = left + x + bw // 2
        py = min(bottom - 1, top + y + bh + int(h * 0.04))
        out.append(("floating_enemy", px, py))
    return sorted(out, key=lambda c: (c[1] - w * 0.5) ** 2 + (c[2] - h * 0.52) ** 2)


def detect_selection_ring(frame: np.ndarray, *, reaction: str="unknown") -> tuple[str, int, int] | None:
    """Detect the bright green/red/orange hollow ground selection circle under the selected unit's feet."""
    h, w = frame.shape[:2]
    top, bottom = int(h * 0.35), int(h * 0.79)
    left, right = int(w * 0.15), int(w * 0.85)
    roi = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    masks = {
        "friendly": cv2.inRange(hsv, (48, 165, 130), (76, 255, 255)),
        "neutral": cv2.inRange(hsv, (9, 200, 235), (26, 255, 255)),
        "hostile": cv2.bitwise_or(
            cv2.inRange(hsv, (0, 195, 170), (14, 255, 255)),
            cv2.inRange(hsv, (170, 195, 170), (179, 255, 255)),
        ),
    }
    best: tuple[float, str, int, int] | None = None
    for react, mask in masks.items():
        if reaction in masks and reaction!=react:
            continue
        merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 7), np.uint8))
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(bh, 1)
            if not (1.35 <= aspect <= 5.0 and w * 0.035 <= bw <= w * 0.22 and h * 0.020 <= bh <= h * 0.14):
                continue
            box = mask[y : y + bh, x : x + bw] > 0
            ring_px = float(box.mean())
            if not (0.06 <= ring_px <= 0.55):
                continue
            # Hollow-ellipse check: interior center must be emptier than the bright ring perimeter
            cy0, cy1 = int(bh * 0.28), max(int(bh * 0.28) + 1, int(bh * 0.72))
            cx0, cx1 = int(bw * 0.28), max(int(bw * 0.28) + 1, int(bw * 0.72))
            center_px = float(box[cy0:cy1, cx0:cx1].mean())
            if center_px > 0.50 * ring_px:
                continue
            if (
                react == "neutral"
                and min(box[:, : bw // 4].mean(), box[:, 3 * bw // 4 :].mean(), box[2 * bh // 3 :].mean()) < 0.12
            ):
                # Both sides and the lower arc must be visible against the ground.
                continue
            cx, cy = left + x + bw // 2, top + y + bh // 2
            score = bw * ring_px
            if best is None or score > best[0]:
                best = (score, react, cx, cy)
    if best is None:
        return None
    return best[1], best[2], best[3]


def locate_classic_hud(frame: np.ndarray) -> tuple[int, int] | None:
    """Locate a possible player bar using the round minimap as independent evidence."""
    h, w = frame.shape[:2]
    corner = frame[:h // 6, :w // 4]
    hsv = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (40, 120, 75), (85, 255, 255))
    contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bars = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if (
            w * 0.03 <= bw <= w * 0.17
            and 2 <= bh <= h * 0.025
            and bw >= 6 * bh
            and cv2.contourArea(contour) >= 0.55 * bw * bh
        ):
            bars.append((y, x))
    if not bars:
        return None
    gray = cv2.cvtColor(frame[:h // 4, 3 * w // 4:], cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1.5, 20, param1=90,
                               param2=38, minRadius=max(5, w // 35), maxRadius=max(8, w // 11))
    if circles is None:
        return None
    y, x = min(bars)
    return x, y
