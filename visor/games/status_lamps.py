"""Visual helpers for games exposing rows of binary status lamps.

Supports both pixel-exact PC/HDMI capture (`read_lamp_row`) and camera-tolerant
USB webcam / capture-card decoding (`read_lamp_row_robust`) with zero memory access.
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class LampRow:
    bits: tuple[bool, ...]
    center: tuple[int, int]
    pitch: float
    end: tuple[int, int] | None = None

    def number(self, start, end):
        return sum(int(b) << i for i, b in enumerate(self.bits[start:end]))

    def cell(self, index):
        if self.end is not None and len(self.bits) > 0:
            frac = index / (len(self.bits) + 1)
            x = self.center[0] + (self.end[0] - self.center[0]) * frac
            y = self.center[1] + (self.end[1] - self.center[1]) * frac
            return round(x), round(y)
        return round(self.center[0] + index * self.pitch), self.center[1]


def _cap_masks(region):
    """Apply the same two strict colour differences without int16 frame temporaries."""
    b, g, r = cv2.split(region)

    def mask(pair, other):
        # min(a, b) - c > 55 iff both differences exceed 55. Saturating
        # negative differences to zero cannot change this comparison.
        return cv2.bitwise_and(cv2.compare(pair, 95, cv2.CMP_GT),
                               cv2.compare(cv2.subtract(pair, other), 55, cv2.CMP_GT))

    return mask(cv2.min(b, r), g), mask(cv2.min(b, g), r)


def _magic_wanted(expect_magic):
    """Normalise the `expect_magic` argument to a tuple of acceptable magic bytes."""
    if expect_magic is None:
        return None
    if isinstance(expect_magic, (tuple, list, set, frozenset)):
        return tuple(expect_magic)
    return (int(expect_magic),)


def read_lamp_row(frame, count, *, min_y=None, max_y=None, expected_pitch=None, expect_magic=None, _cache=None):
    """Locate magenta/cyan end caps and sample the black/white cell centres.

    `expect_magic` is the first byte a row must carry (rows 4..10 of the VisorField strip do).
    Several rows share a width (16 cells: threat and logistics; 24 cells: quest plan and objective
    counter), so geometry alone cannot tell them apart -- and "take the topmost candidate" then
    hands the caller the WRONG row, which fails its magic check and drops the whole tail of the
    chain. When a magic is expected, only candidates carrying it are considered.
    """
    h, w = frame.shape[:2]
    # The strip is 11 rows of 14 px pitch, so a strip that starts 130 px down ends around
    # y=290. A window of h//4 (240 on a 960-tall capture) silently cut off every row from the
    # mission row down -- the addon looked dead while it was painting fine. Keep a floor that
    # covers the whole strip on every capture size.
    region = frame[: min(h, max(240, int(h * 0.45))), : max(64, int(w * 0.65))]
    if _cache is not None and "exact" in _cache:
        starts, ends = _cache["exact"]
    else:
        pink = cv2.inRange(region, (175, 0, 175), (255, 85, 255))
        cyan = cv2.inRange(region, (175, 175, 0), (255, 255, 85))

        def centers(mask):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for shape in contours:
                x, y, bw, bh = cv2.boundingRect(shape)
                if 3 <= bw <= 50 and 0.65 <= bh / bw <= 1.5:
                    yield x + bw // 2, y + bh // 2, bw

        starts, ends = list(centers(pink)), list(centers(cyan))
        if _cache is not None:
            _cache["exact"] = starts, ends
    valid = []
    for x, y, width in starts:
        if (min_y is not None and y < min_y) or (max_y is not None and y > max_y):
            continue
        for right, other_y, other_width in ends:
            pitch = (right - x) / (count + 1)
            # Pitch must equal the cap width: cells and caps are drawn at one size, so this is
            # what proves the pairing used the RIGHT row. Loosening it lets a 40-cell row pose
            # as a 29-cell row (sampling a different count still lands on cell boundaries), and
            # every downstream row then chains off the wrong anchor.
            if (
                abs(other_y - y) > 2
                or abs(width - other_width) > 2
                or abs(pitch - width) > 1.5
                or (expected_pitch is not None and abs(pitch - expected_pitch) > max(.8, .06 * expected_pitch))
                or pitch < 3
            ):
                continue
            xs = [round(x + i * pitch) for i in range(1, count + 1)]
            if xs[0] < 0 or xs[-1] >= region.shape[1]:
                continue
            pixels = region[y, xs]
            light = np.min(pixels, axis=1) > 170
            dark = np.max(pixels, axis=1) < 85
            if np.all(light | dark):
                valid.append((y, abs(pitch - width), LampRow(tuple(map(bool, light)), (x, y), pitch, (right, other_y))))
    if not valid:
        return None
    wanted = _magic_wanted(expect_magic)
    if wanted is not None:
        valid = [v for v in valid if v[2].number(0, 8) in wanted]
        if not valid:
            return None
    # Row 0 is the TOP row of the strip, and a strip whose top row is mis-paired poisons every
    # row below it (they all chain off this anchor, so one bad pairing reads as "addon dead").
    # Picking the topmost valid candidate instead of the first one a contour happened to yield
    # makes the anchor deterministic.
    return min(valid, key=lambda t: (t[0], t[1]))[2]


def probe_strip(frame, counts=(29, 40, 19, 36, 12, 16, 42, 46, 24, 32)):
    """Say out loud what the strip reader can and cannot see, for when decoding silently fails.

    "VisorField 心跳超时" without this tells you nothing: the strip may be missing, painted a few
    pixels lower than the decoder looks, scaled differently, or found but parsed into all-zero
    bits. The probe reports the end-cap candidates it sees and, per row width, whether a row
    decodes at all, so one failing run is enough to identify which of those it is.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return {"ok": False, "reason": "empty frame"}
    h, w = frame.shape[:2]
    region = frame[: min(h, max(240, int(h * 0.45))), : max(64, int(w * 0.65))]
    pink, cyan = _cap_masks(region)

    def caps(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for shape in contours:
            x, y, bw, bh = cv2.boundingRect(shape)
            if bw >= 2 and bh >= 2:
                found.append([x, y, bw, bh])
        found.sort(key=lambda t: (t[1], t[0]))
        return found[:20]

    out = {"ok": True, "shape": [h, w], "pink": caps(pink), "cyan": caps(cyan), "rows": {}}
    anchors = {}
    for count in counts:
        row = read_lamp_row_robust(frame, count, _cache=anchors)
        out["rows"][count] = (
            None
            if row is None
            else {"c": [int(row.center[0]), int(row.center[1])], "p": round(row.pitch, 2),
                  "m": row.number(0, 8), "n": sum(row.bits)}
        )
    return out


# Every row that carries a magic byte, mapped to (strip index, that row's bit count). Rows 0..3
# have no magic, so they can only be found by their position relative to a row that does -- which
# is exactly what `strip_lattice` reconstructs.
STRIP_MAGIC_ROWS = {
    173: (4, 12),   # mission code
    197: (5, 16),   # threat / party-heal / drowning
    198: (5, 16),
    199: (5, 16),
    200: (5, 16),
    165: (6, 16),   # logistics
    212: (7, 46),
    211: (7, 42),   # outcomes
    176: (8, 24),   # quest plan
    178: (9, 32),   # guide spot
    179: (10, 24),  # objective counter
    181: (11, 16),  # repair and corpse recovery (legacy)
    184: (11, 16),  # repair, recovery, target_range_tier(2b) + auto_loot(1b)
    185: (11, 16),
    186: (11, 16),
    187: (11, 16),
    188: (11, 16),
    189: (11, 16),
    190: (11, 16),
    191: (11, 16),
    182: (12, 32),  # observation, target and error sequence numbers
    183: (13, 32),  # optional quest alternative, stock and trainer
}
# Strip index -> the magic that row normally carries (row 5's four variants collapse to one).
STRIP_ROW_MAGIC = {4: 173, 5: 197, 6: 165, 7: 211, 8: 176, 9: 178, 10: 179, 11: 181, 12: 182, 13: 183}


def strip_lattice(frame, *, max_y: int | None = None) -> dict | None:
    """Work out where row 0 actually is from the rows that identify themselves.

    Rows 4..10 start with a magic byte, rows 0..3 do not. So when the reader locks onto the wrong
    row (the classic failure: the strip's first rows are clipped or covered, and a lower row is
    the topmost cap pair it can see), the magics still say which row is which and therefore how
    far above it row 0 must sit. `step`/`row0_y` are only reported when at least two rows were
    identified, because one anchor cannot pin a spacing.

    One contour pass is enough: each cap pair fixes both its own height and its own cell count
    (span / cell size), so a row is identified from its own pixels instead of being "the topmost
    16-cell row", which would hide the second width-16 row (logistics behind threat).
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    h, w = frame.shape[:2]
    rh = min(h, max_y if max_y is not None else max(240, int(h * 0.45)))
    rw = max(64, int(w * 0.65))
    region = frame[:rh, :rw]
    pink, cyan = _cap_masks(region)

    def caps(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for shape in contours:
            x, y, bw, bh = cv2.boundingRect(shape)
            if 2 <= bw <= 60 and 0.35 <= bh / max(1, bw) <= 2.2:
                out.append((x + bw / 2.0, y + bh / 2.0, float(bw)))
        return out

    starts, ends = caps(pink), caps(cyan)
    anchors: dict[int, tuple[int, float]] = {}
    widths = sorted({w for _, w in STRIP_MAGIC_ROWS.values()})
    for x0, y0, s0 in starts:
        for x1, y1, s1 in ends:
            dx, dy = x1 - x0, y1 - y0
            if dx < 4 * max(s0, s1):
                continue
            # Caps of two different rows can be 8 px apart vertically on a blurred capture; a
            # cross-row pair would invent a row that does not exist.
            if abs(dy) > max(3.0, 0.025 * dx):
                continue
            size = 0.5 * (s0 + s1)
            if abs(s0 - s1) > max(3.0, 0.35 * size):
                continue
            # A blurred cap is 1..2 px wider than the true cell pitch, so the bit count cannot be
            # derived from the cap size alone (42 cells would read as 35). Try every known width
            # and let the magic byte pick the right one: only the true width decodes to a magic
            # that belongs to that width.
            for count in widths:
                pitch = dx / (count + 1)
                if pitch < 2.0 or abs(pitch - size) > max(2.0, 0.34 * pitch):
                    continue
                hit = STRIP_MAGIC_ROWS.get(_row_magic(region, x0, y0, pitch, rh, rw) or -1)
                if hit is None or hit[1] != count or hit[0] in anchors:
                    continue
                anchors[hit[0]] = (int(round(y0)), pitch)
    if not anchors:
        return None
    idxs = sorted(anchors)
    steps = [
        (anchors[c][0] - anchors[a][0]) / float(c - a)
        for a, c in zip(idxs, idxs[1:])
    ]
    pitches = sorted(v[1] for v in anchors.values())
    pitch = pitches[len(pitches) // 2]
    step = sorted(steps)[len(steps) // 2] if steps else None
    top = idxs[0]
    return {
        "rows": idxs,
        "step": step,
        "pitch": pitch,
        "row0_y": None if step is None else anchors[top][0] - top * step,
        "note": "看到第%s行" % "+".join(str(i) for i in idxs),
    }


def _row_magic(region, x0, y0, pitch, rh, rw) -> int | None:
    """Read the first eight cells of a row; None when they are too muddled to trust."""
    if pitch < 2.0:
        return None
    rad = max(1, int(pitch * 0.22))
    lumas = []
    for i in range(1, 9):
        cx = int(round(x0 + i * pitch))
        cy = int(round(y0))
        patch = region[max(0, cy - rad) : min(rh, cy + rad + 1), max(0, cx - rad) : min(rw, cx + rad + 1)]
        if patch.size == 0:
            return None
        mean_bgr = patch.reshape(-1, 3).mean(axis=0)
        lumas.append(float(0.114 * mean_bgr[0] + 0.587 * mean_bgr[1] + 0.299 * mean_bgr[2]))
    lo, hi = min(lumas), max(lumas)
    if hi - lo < 60.0:
        return None
    mid = 0.5 * (lo + hi)
    if min(abs(v - mid) for v in lumas) < 0.22 * (hi - lo):
        return None
    return sum(1 << i for i, v in enumerate(lumas) if v > mid)



def read_lamp_row_robust(
    frame,
    count,
    *,
    roi_frac=(0.25, 0.75),
    min_y: float | None = None,
    max_y: float | None = None,
    expected_pitch: float | None = None,
    expected_slope: float | None = None,
    expect_magic=None,
    _cache=None,
):
    """Camera/capture-card tolerant lamp row decoder (handles blur, exposure, slight tilt).

    Tries the fast pixel-exact decoder first, then falls back to color-difference
    anchor matching with patch averaging and adaptive luminance thresholding.

    Candidates are ranked by margin, not by "first contour wins": two rows can share a width, and
    the wrong one often scores HIGHER (its cells are cleaner). `expect_magic` therefore picks the
    best-scoring candidate that actually carries the row's magic byte; without it the caller gets
    the other row, fails its own magic check, and the rest of the strip is lost for that frame.
    """
    wanted = _magic_wanted(expect_magic)
    exact = read_lamp_row(
        frame, count, min_y=min_y, max_y=max_y, expected_pitch=expected_pitch, expect_magic=expect_magic, _cache=_cache
    )
    if exact is not None:
        return exact

    h, w = frame.shape[:2]
    # Same floor as the exact reader: rows 4..10 of the strip live below a quarter of a
    # 960-tall capture, and a too-short ROI made them read as "absent" instead of "unread".
    rh = min(h, max(240, int(h * max(0.45, roi_frac[0]))))
    rw = min(w, max(120, int(w * roi_frac[1])))
    region = frame[:rh, :rw]
    if _cache is not None and "robust" in _cache:
        starts, ends = _cache["robust"]
    else:
        pink, cyan = _cap_masks(region)
        # Prevent vertically stacked start-caps from merging under USB MJPEG 4:2:0 chroma blur
        v_kernel = np.ones((3, 1), np.uint8)
        pink_sep = cv2.erode(pink, v_kernel, iterations=1)
        if cv2.countNonZero(pink_sep):
            pink = pink_sep

        def anchors(mask, high, low):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            out = []
            for shape in contours:
                x, y, bw, bh = cv2.boundingRect(shape)
                if not (2 <= bw <= 60):
                    continue
                ratio = bh / max(1, bw)
                if 0.35 <= ratio <= 1.8:
                    out.append((x + bw / 2.0, y + bh / 2.0, float(bw)))
                elif 1.8 < ratio <= 8.0:
                    # Vertically merged start-caps under MJPEG/camera blur: split by local peaks
                    patch = region[y:y+bh, x:x+bw].astype(np.int16)
                    score = np.minimum(patch[:, :, 0], patch[:, :, high]) - patch[:, :, low]
                    prof = score.mean(axis=1)
                    step = max(3, int(round(bw * 0.85)))
                    peaks = []
                    for idx in range(len(prof)):
                        lo = max(0, idx - 2)
                        hi = min(len(prof), idx + 3)
                        if prof[idx] >= prof[lo:hi].max() and prof[idx] > 40:
                            if not peaks or idx - peaks[-1] >= step:
                                peaks.append(idx)
                            elif prof[idx] > prof[peaks[-1]]:
                                peaks[-1] = idx
                    for p in peaks:
                        out.append((x + bw / 2.0, float(y + p), float(bw)))
            return out

        starts = anchors(pink, 2, 1)
        ends = anchors(cyan, 1, 2)
        if _cache is not None:
            _cache["robust"] = starts, ends
    if not starts or not ends:
        return None

    best = None
    for x0, y0, s0 in starts:
        if min_y is not None and y0 < min_y:
            continue
        if max_y is not None and y0 > max_y:
            continue
        for x1, y1, s1 in ends:
            dx, dy = x1 - x0, y1 - y0
            if dx <= 0:
                continue
            if abs(dy) > max(6.0, 0.10 * dx):
                continue
            span = math.hypot(dx, dy)
            pitch = span / (count + 1)
            avg_s = 0.5 * (s0 + s1)
            if pitch < 3.0 or abs(s0 - s1) > max(3.5, 0.40 * avg_s):
                continue
            if expected_pitch is not None:
                if abs(pitch - expected_pitch) > max(0.8, 0.06 * expected_pitch):
                    continue
            elif abs(pitch - avg_s) > max(2.0, 0.28 * pitch):
                continue

            if expected_slope is not None and abs(dy - dx * expected_slope) > max(3, pitch * .6):
                continue
            rad = max(1, int(pitch * 0.22))
            lumas = []
            chromas = []
            valid = True
            for i in range(1, count + 1):
                frac = i / (count + 1)
                cx = int(round(x0 + dx * frac))
                cy = int(round(y0 + dy * frac))
                y_a, y_b = max(0, cy - rad), min(rh, cy + rad + 1)
                x_a, x_b = max(0, cx - rad), min(rw, cx + rad + 1)
                patch = region[y_a:y_b, x_a:x_b]
                if patch.size == 0:
                    valid = False
                    break
                mean_bgr = patch.reshape(-1, 3).mean(axis=0)
                chroma = float(mean_bgr.max() - mean_bgr.min())
                if chroma > 68.0:
                    valid = False
                    break
                luma = float(0.114 * mean_bgr[0] + 0.587 * mean_bgr[1] + 0.299 * mean_bgr[2])
                lumas.append(luma)
                chromas.append(chroma)
            if not valid:
                continue

            # Calibrate threshold using anchor peak brightness (invariant to camera exposure)
            p0 = region[max(0, int(y0) - 1) : min(rh, int(y0) + 2), max(0, int(x0) - 1) : min(rw, int(x0) + 2)]
            p1 = region[max(0, int(y1) - 1) : min(rh, int(y1) + 2), max(0, int(x1) - 1) : min(rw, int(x1) + 2)]
            peak = float(max(p0.max(), p1.max())) if p0.size and p1.size else 240.0
            mid = max(65.0, min(160.0, peak * 0.50))
            min_margin = min(abs(lv - mid) for lv in lumas)
            if min_margin < 12.0:
                continue
            score = min_margin - float(np.mean(chromas)) * 0.2
            # Weak bias toward higher rows: only breaks ties, but a top-row anchor that is off by
            # a row silently fails the whole chain, so "topmost wins" is the safer tie-break.
            score -= 0.02 * float(y0)
            bits = tuple(lv > mid for lv in lumas)
            row = LampRow(bits, (round(x0), round(y0)), pitch, (round(x1), round(y1)))
            if wanted is not None and row.number(0, 8) not in wanted:
                continue
            cand = (score, row)
            if best is None or cand[0] > best[0]:
                best = cand
    return best[1] if best is not None else None


# ---------------------------------------------------------------------------
# VisorField v3: Ultra-Slim Top-Center 2-Row RGB Telemetry Ribbon (94% smaller)
# ---------------------------------------------------------------------------
# Packs all 14 legacy rows (374 bits) + 8-bit magic (0xA5) + 8-bit XOR checksum
# = 390 bits into 2 rows of 65 RGB cells (3 bits/cell: R=bit0, G=bit1, B=bit2).
# Layout per row (69 cells total):
#   cell  0     : Magenta (1, 0, 1) left anchor (isolated by Yellow/Green guard)
#   cell  1     : Row A = Yellow (1, 1, 0), Row B = Pure Green (0, 1, 0)
#   cells 2..66 : 65 RGB data cells (195 bits/row)
#   cell 67     : Black (0, 0, 0) right guard (prevents data cell 66 merging into Cyan cap!)
#   cell 68     : Cyan (0, 1, 1) right anchor

V3_MAGIC = 0xA5
V3_DATA_CELLS = 65
V3_TOTAL_COLS = V3_DATA_CELLS + 4  # 69 cells: [Mag, Guard, 65 data, Black, Cyan]
V3_SPAN_STEPS = V3_TOTAL_COLS - 1  # 68 steps from cell 0 (magenta) to cell 68 (cyan)
_V3_FRACTIONS = np.arange(2, 2 + V3_DATA_CELLS, dtype=np.float64) / V3_SPAN_STEPS
V3_ROW_WIDTHS: tuple[int, ...] = (29, 40, 19, 36, 12, 16, 16, 46, 24, 32, 24, 16, 32, 32)
V3_PAYLOAD_BITS = sum(V3_ROW_WIDTHS)  # 374 bits


def encode_compact_v3_rows(
    row_bits: list[list[bool] | tuple[bool, ...]],
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Pack 14 logical row bit sequences into 2 VisorField v3 RGB rows (each 68 BGR uint8 tuples)."""
    if len(row_bits) != len(V3_ROW_WIDTHS):
        raise ValueError(f"Expected {len(V3_ROW_WIDTHS)} rows, got {len(row_bits)}")
    bits: list[int] = [(V3_MAGIC >> b) & 1 for b in range(8)]
    for expected_w, rbits in zip(V3_ROW_WIDTHS, row_bits):
        for i in range(expected_w):
            bits.append(1 if (i < len(rbits) and rbits[i]) else 0)
    # Pad to 382 bits (already 8 + 374 = 382), then append 8-bit XOR checksum across all 48 bytes
    xor_chk = 0
    for byte_i in range(48):
        val = 0
        for b in range(8):
            idx = byte_i * 8 + b
            if idx < len(bits) and bits[idx]:
                val |= 1 << b
        xor_chk ^= val
    for b in range(8):
        bits.append((xor_chk >> b) & 1)
    assert len(bits) == V3_DATA_CELLS * 2 * 3  # 390 bits

    def _pack_row(start_bit: int, guard_bgr: tuple[int, int, int]) -> list[tuple[int, int, int]]:
        cells: list[tuple[int, int, int]] = [(255, 0, 255), guard_bgr]
        for ci in range(V3_DATA_CELLS):
            o = start_bit + ci * 3
            r_v = 255 if bits[o] else 0
            g_v = 255 if bits[o + 1] else 0
            b_v = 255 if bits[o + 2] else 0
            cells.append((b_v, g_v, r_v))
        cells.append((0, 0, 0))        # col 67: black guard spacer isolates right Cyan cap
        cells.append((255, 255, 0))    # col 68: pure Cyan right anchor
        return cells

    return _pack_row(0, (0, 255, 255)), _pack_row(V3_DATA_CELLS * 3, (0, 255, 0))


def _sample_bgr_patch(region: np.ndarray, cx: float, cy: float, rad: int) -> np.ndarray | None:
    rh, rw = region.shape[:2]
    ix, iy = int(round(cx)), int(round(cy))
    if ix < 0 or ix >= rw or iy < 0 or iy >= rh:
        return None
    y0, y1 = max(0, iy - rad), min(rh, iy + rad + 1)
    x0, x1 = max(0, ix - rad), min(rw, ix + rad + 1)
    patch = region[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    return patch.reshape(-1, 3).mean(axis=0)


def read_compact_v3_strip(frame: np.ndarray | None, *, robust: bool = True) -> tuple[LampRow, ...] | None:
    """Detect and decode the ultra-slim 2-row RGB VisorField v3 ribbon at the top edge (<0.4 ms reject).

    Returns a 14-tuple of `LampRow` objects `(r0..r13)` whose `r0` carries the exact physical
    `(center, end)` span of Row A so `LampSnapshot.cell(index)` clicks all 29 command slots
    seamlessly without changing any downstream controller code.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    if w < 240 or h < 120:
        return None

    # v3 ribbon always sits tucked along the top edge (y in top 18% of screen, full width)
    rh = min(h, max(96, int(h * 0.18)))
    region = frame[:rh, :]

    if robust:
        pink, cyan = _cap_masks(region)
    else:
        pink = cv2.inRange(region, (170, 0, 170), (255, 85, 255))
        cyan = cv2.inRange(region, (170, 170, 0), (255, 255, 85))

    if cv2.countNonZero(pink) < 8 or cv2.countNonZero(cyan) < 8:
        return None

    def _find_caps(mask: np.ndarray) -> list[tuple[float, float, float]]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[tuple[float, float, float]] = []
        for shape in contours:
            x, y, bw, bh = cv2.boundingRect(shape)
            if not (2 <= bw <= 32 and 2 <= bh <= 96):
                continue
            ratio = bh / max(1.0, float(bw))
            if 0.45 <= ratio <= 2.1:
                out.append((x + bw * 0.5 - 0.5, y + bh * 0.5 - 0.5, float(bw)))
            elif 2.1 < ratio <= 4.2:
                # Row A and Row B caps can merge vertically under MP4/MJPEG 4:2:0 chroma bleed:
                # emit both top (Row A) and bottom (Row B) cap centers cleanly!
                cx = x + bw * 0.5 - 0.5
                out.append((cx, y + bw * 0.5 - 0.5, float(bw)))
                out.append((cx, y + bh - bw * 0.5 - 0.5, float(bw)))
        return out

    starts = _find_caps(pink)
    ends = _find_caps(cyan)
    if len(starts) < 2:
        return None
    # When a bright cyan/blue 3D lantern/crystal sits behind the right cyan end-cap, it merges with
    # the cap contour into a wide blob (>32px) that `_find_caps` rejects. Recover the exact cyan cap
    # left edge right after the pure-black col-67 guard spacer on each magenta start row!
    if starts:
        cyan_u8 = cyan > 0
        for sx0, sy0, ss0 in starts:
            yi = int(round(sy0))
            if not (0 <= yi < rh):
                continue
            y_lo, y_hi = max(0, yi - 1), min(rh, yi + 2)
            x_start = int(round(sx0 + 120.0))
            if x_start >= w - 4:
                continue
            band = cyan_u8[y_lo:y_hi, x_start:].any(axis=0)
            if not band.any():
                continue
            # Scan transitions False -> True in the narrow row band
            min_run = max(3, int(round(ss0 * 0.55)))
            dark_pad = max(2, int(round(ss0 * 0.55)))
            idx = 0
            n_b = int(band.size)
            while idx < n_b:
                if not band[idx]:
                    idx += 1
                    continue
                j = idx
                while j < n_b and band[j]:
                    j += 1
                if (j - idx) >= min_run:
                    rx0 = x_start + idx
                    if rx0 >= dark_pad + 1:
                        spacer = region[y_lo:y_hi, rx0 - dark_pad : rx0]
                        if spacer.size > 0 and float(spacer.mean()) <= 95.0:
                            cx1 = float(rx0) + ss0 * 0.5 - 0.5
                            if not any(abs(cx1 - ex) <= 2.5 and abs(sy0 - ey) <= 2.5 for ex, ey, _ in ends):
                                ends.append((cx1, sy0, ss0))
                idx = j
    if len(ends) < 2:
        return None

    row_a_cands: list[tuple[float, float, float, float, float, np.ndarray, np.ndarray, np.ndarray]] = []
    row_b_cands: list[tuple[float, float, float, float, float, np.ndarray, np.ndarray, np.ndarray]] = []

    for x0, y0, s0 in starts:
        for x1, y1, s1 in ends:
            dx, dy = x1 - x0, y1 - y0
            if dx < 120.0:
                continue
            # Tight tilt bound prevents pairing Row A's left cap diagonally with a Cyan data cell on Row B!
            if abs(dy) > max(3.0, 0.018 * dx):
                continue
            pitch = math.hypot(dx, dy) / float(V3_SPAN_STEPS)
            avg_s = 0.5 * (s0 + s1)
            if pitch < 2.2 or abs(s0 - s1) > max(3.0, 0.45 * avg_s):
                continue
            if abs(pitch - avg_s) > max(2.2, 0.45 * pitch):
                continue
            rad = max(0, int(pitch * 0.18))
            mag_bgr = _sample_bgr_patch(region, x0, y0, rad)
            cyn_bgr = _sample_bgr_patch(region, x1, y1, rad)
            gx = x0 + dx * (1.0 / float(V3_SPAN_STEPS))
            gy = y0 + dy * (1.0 / float(V3_SPAN_STEPS))
            grd_bgr = _sample_bgr_patch(region, gx, gy, rad)
            # Verify right black guard spacer (col 67) is genuinely dark across all 3 channels
            bx = x0 + dx * (float(V3_SPAN_STEPS - 1) / float(V3_SPAN_STEPS))
            by = y0 + dy * (float(V3_SPAN_STEPS - 1) / float(V3_SPAN_STEPS))
            blk_bgr = _sample_bgr_patch(region, bx, by, rad)
            if mag_bgr is None or cyn_bgr is None or grd_bgr is None or blk_bgr is None:
                continue
            if float(blk_bgr.max()) > 115.0:
                continue
            gb, gg, gr = float(grd_bgr[0]), float(grd_bgr[1]), float(grd_bgr[2])
            # Row A guard cap = Yellow (R high, G high, B low)
            if gr > 110.0 and gg > 110.0 and (min(gr, gg) - gb) > 55.0:
                row_a_cands.append((x0, y0, x1, y1, pitch, mag_bgr, grd_bgr, cyn_bgr))
            # Row B guard cap = Pure Green (G high, R low, B low)
            elif gg > 110.0 and (gg - gr) > 55.0 and (gg - gb) > 55.0:
                row_b_cands.append((x0, y0, x1, y1, pitch, mag_bgr, grd_bgr, cyn_bgr))

    if not row_a_cands or not row_b_cands:
        return None

    # Prefer the most horizontal, widest-pitch-consistent candidate pair first
    row_a_cands.sort(key=lambda c: (abs(c[3] - c[1]), -c[4]))
    row_b_cands.sort(key=lambda c: (abs(c[3] - c[1]), -c[4]))

    for xa0, ya0, xa1, ya1, pa, mag_a, yel_a, cyn_a in row_a_cands:
        for xb0, yb0, xb1, yb1, pb, mag_b, grn_b, cyn_b in row_b_cands:
            if abs(xb0 - xa0) > max(3.0, 0.75 * pa) or abs(xb1 - xa1) > max(3.0, 0.75 * pa):
                continue
            if abs((ya1 - ya0) - (yb1 - yb0)) > max(2.5, 0.45 * pa):
                continue
            if abs(pa - pb) > max(0.8, 0.08 * pa):
                continue
            v_step = yb0 - ya0
            if not (0.85 * pa <= v_step <= 2.8 * pa):
                continue

            # Dynamic per-channel midpoints calibrated directly from the 6 anchor caps (exposure-invariant!)
            hi_r = float(np.mean([mag_a[2], yel_a[2], mag_b[2]]))
            lo_r = float(np.mean([cyn_a[2], grn_b[2], cyn_b[2]]))
            hi_g = float(np.mean([yel_a[1], cyn_a[1], grn_b[1], cyn_b[1]]))
            lo_g = float(np.mean([mag_a[1], mag_b[1]]))
            hi_b = float(np.mean([mag_a[0], cyn_a[0], mag_b[0], cyn_b[0]]))
            lo_b = float(np.mean([yel_a[0], grn_b[0]]))
            if min(hi_r - lo_r, hi_g - lo_g, hi_b - lo_b) < 45.0:
                continue
            mid_r = 0.5 * (hi_r + lo_r)
            mid_g = 0.5 * (hi_g + lo_g)
            mid_b = 0.5 * (hi_b + lo_b)

            rad = max(0, int(pa * 0.16))
            bits: list[bool] = []
            for x0, y0, x1, y1 in ((xa0, ya0, xa1, ya1), (xb0, yb0, xb1, yb1)):
                xs = np.rint(x0 + (x1 - x0) * _V3_FRACTIONS).astype(np.intp)
                ys = np.rint(y0 + (y1 - y0) * _V3_FRACTIONS).astype(np.intp)
                if xs.min() < rad or xs.max()+rad >= w or ys.min() < rad or ys.max()+rad >= rh:
                    # Preserve clipped patch sizes at the top edge of a capture.
                    samples = [_sample_bgr_patch(region, x, y, rad) for x, y in zip(xs, ys)]
                    if any(p is None for p in samples):
                        break
                    pixels = np.asarray(samples)
                elif rad:
                    offsets = np.arange(-rad, rad+1)
                    patches = region[ys[:, None, None]+offsets[:, None], xs[:, None, None]+offsets]
                    pixels = patches.mean(axis=(1, 2))
                else:
                    pixels = region[ys, xs]
                bits.extend((pixels[:, ::-1] > (mid_r, mid_g, mid_b)).ravel().tolist())
            if len(bits) != V3_DATA_CELLS * 2 * 3:
                continue

            # Verify magic byte (0xA5) + 8-bit XOR checksum across all 48 bytes
            magic = sum((1 << b) for b in range(8) if bits[b])
            if magic != V3_MAGIC:
                continue
            xor_calc = 0
            for byte_i in range(48):
                val = 0
                for b in range(8):
                    idx = byte_i * 8 + b
                    if idx < 382 and bits[idx]:
                        val |= 1 << b
                xor_calc ^= val
            xor_got = sum((1 << b) for b in range(8) if bits[382 + b])
            if xor_calc != xor_got:
                continue

            # Slice the 374 payload bits into the exact 14 LampRow objects
            rows_out: list[LampRow] = []
            pos = 8
            for r_idx, width in enumerate(V3_ROW_WIDTHS):
                r_bits = tuple(bits[pos : pos + width])
                pos += width
                if r_idx == 0:
                    rows_out.append(
                        LampRow(
                            r_bits,
                            (int(round(xa0)), int(round(ya0))),
                            pa,
                            (int(round(xa1)), int(round(ya1))),
                        )
                    )
                else:
                    rows_out.append(LampRow(r_bits, (int(round(xa0)), int(round(ya0))), pa, None))
            return tuple(rows_out)
    return None
