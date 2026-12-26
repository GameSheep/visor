"""Strip geometry: the reader must never mistake a lower row for row 0.

The real failure this guards against: the addon paints eleven rows at the top-left, rows 0..6
get covered (a top-docked UI element, a clipped capture, the game's own overlay), and the reader
happily pairs the first cap pair it CAN see -- row 7. Every flag then decodes as 0, so the
heartbeat looks dead while the addon is painting perfectly, and the log says nothing useful.
The magics on rows 4..10 make the strip self-describing, so the true height of row 0 can be
reconstructed even when row 0 itself is unreadable.
"""

from __future__ import annotations

import cv2
import numpy as np

from tests.test_wow_leveler import _encode_bits, _paint_row
from visor.games.status_lamps import read_lamp_row_robust, strip_lattice
from visor.games.wow_classic.lamp_state import decode_lamp_frame

CELL = 10          # cell edge in captured pixels
STEP = 17.5        # row pitch: the addon's 8px cells + 6px gap, capture-scaled


def _strip_frame(
    *,
    top: int = 20,
    rows: int = 11,
    cover_below: int | None = None,
    x: float = 32.11,
    y: float = 67.18,
    beat: bool = True,
    level: int = 2,
    wide: bool = False,
    xp: int = 45,
) -> np.ndarray:
    """Paint the real eleven-row strip (rows 0..3 plus every magic-tagged row 4..10)."""
    frame = np.full((960, 1280, 3), (45, 55, 45), dtype=np.uint8)

    r0 = [False] * 29
    r0[0] = True            # ready
    r0[11] = True           # auto_interact
    r0[15] = beat           # heartbeat
    r1 = (
        _encode_bits(32560, 16)
        + _encode_bits(round(x / 100.0 * 4095), 12)
        + _encode_bits(round(y / 100.0 * 4095), 12)
    )
    r2 = _encode_bits(100, 7) + _encode_bits(20, 7) + _encode_bits(1, 5)
    r3 = (
        _encode_bits(level, 6)
        + _encode_bits(xp, 7)
        + _encode_bits(0, 7)
        + _encode_bits(0, 6)
        + [False] * 10
    )
    r4 = _encode_bits(173, 8) + _encode_bits(15, 4)
    r5 = _encode_bits(197, 8) + _encode_bits(0, 8)
    r6 = _encode_bits(165, 8) + _encode_bits(4, 5) + [False] * 3
    r7 = _encode_bits(211, 8) + [False] * 34
    if wide:
        r7 = [bit for value, width in [(212,8), (8,4), (137,8), (8,4), (4,3), (2049,16), (4,3)]
              for bit in _encode_bits(value, width)]
    r8 = _encode_bits(176, 8) + _encode_bits(12, 6) + _encode_bits(1, 4) + [False] * 6
    if wide:
        r8[19:] = [True] + _encode_bits(5, 3) + [True]
    r9 = _encode_bits(178, 8) + _encode_bits(0, 12) + _encode_bits(0, 12)
    r10 = _encode_bits(179, 8) + _encode_bits(3, 6) + _encode_bits(42, 7) + [True, True, False]

    for idx, bits in enumerate((r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10)[:rows]):
        _paint_row(frame, int(round(top + idx * STEP)), bits, cell=CELL)

    if cover_below is not None:
        # Opaque overlay over everything above `cover_below`: exactly what a top-docked frame or
        # a mis-anchored capture does to rows 0..6.
        frame[:cover_below, :] = (12, 14, 18)
    return frame


def test_extended_turnin_codes_and_following_rows():
    for robust in (False, True):
        s = decode_lamp_frame(_strip_frame(wide=True), robust=robust)
        assert (s.turnin_code, s.reward_seq, s.reward_code, s.reward_npc, s.hover_npc) == (8,137,8,4,4)
        assert s.strike_seq == 5 and s.auto_attack is True
        old = decode_lamp_frame(_strip_frame(), robust=robust)
        assert old.strike_seq is None and old.auto_attack is None
        assert s.combat_credits == 2049 and s.quest_key == 42 and s.objective_kill is True


def test_full_strip_decodes_at_real_geometry():
    frame = _strip_frame()
    snap = decode_lamp_frame(frame, robust=True)
    assert snap is not None
    assert snap.v2_ready is True
    assert snap.beat is True
    assert snap.level == 2 and snap.xp_pct == 45
    assert snap.has_coords and abs(snap.x - 32.11) < 0.05 and abs(snap.y - 67.18) < 0.05
    assert snap.strip_note == ""


def test_lattice_reports_where_row_zero_must_be():
    frame = _strip_frame()
    lat = strip_lattice(frame)
    assert lat is not None
    assert lat["rows"] == [4, 5, 6, 7, 8, 9, 10]
    assert abs(lat["step"] - STEP) < 1.0
    # row0_y is the row's vertical centre, and row 0's centre is half a cell below `top`.
    assert abs(lat["row0_y"] - (20 + CELL / 2)) < 3.0


def test_covered_top_rows_do_not_become_row_zero():
    """Rows 0..6 hidden: the old reader returned row 7 as row 0 and every flag read as 0."""
    frame = _strip_frame(cover_below=int(20 + 7 * STEP) + 1)
    snap = decode_lamp_frame(frame, robust=True)
    if snap is not None:
        # Whatever it reports, it must not pretend the heartbeat and coordinates were read.
        assert snap.v2_ready is False
        assert snap.beat is False
        assert snap.has_coords is False
        assert "看到第" in snap.strip_note


def test_covered_top_rows_are_named_in_the_note():
    frame = _strip_frame(cover_below=int(20 + 7 * STEP) + 1)
    lat = strip_lattice(frame)
    assert lat is not None
    assert lat["rows"] == [7, 8, 9, 10]
    assert "看到第7+8+9+10行" == lat["note"]


def test_camera_blur_and_jpeg_still_decode():
    frame = _strip_frame()
    frame = cv2.resize(frame, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
    frame = cv2.imdecode(cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])[1], 1)
    snap = decode_lamp_frame(frame, robust=True)
    assert snap is not None and snap.v2_ready is True
    assert snap.beat is True


def test_lattice_survives_soft_scaling():
    """Downscale + JPEG inflates the caps 1..2 px past the true cell pitch; the bit count must
    still come out right (a 42-cell row would otherwise be read as ~35 cells)."""
    frame = _strip_frame()
    frame = cv2.resize(frame, None, fx=0.9, fy=0.9, interpolation=cv2.INTER_LINEAR)
    frame = cv2.imdecode(cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])[1], 1)
    lat = strip_lattice(frame)
    assert lat is not None
    assert lat["rows"] == [4, 5, 6, 7, 8, 9, 10]
    snap = decode_lamp_frame(frame, robust=True, lattice=lat)
    assert snap is not None and snap.v2_ready is True


def test_lattice_rescues_a_decoy_row_above_row_zero():
    """A stray 29-cell cap pair above the strip must not become row 0.

    Anything with a magenta/cyan pair at the right pitch validates as a 29-cell row -- a HUD
    ornament, a stray tooltip border. The chain below it then cannot close, which is the signal
    to stop trusting it and read the height the magics point at.
    """
    frame = _strip_frame(top=40)
    _paint_row(frame, 5, [True] * 29, cell=CELL)  # decoy: right pitch, wrong row, no chain below

    lat = strip_lattice(frame)
    assert lat is not None and lat["rows"] == [4, 5, 6, 7, 8, 9, 10]

    snap = decode_lamp_frame(frame, robust=True)
    assert snap is not None
    assert snap.v2_ready is True
    assert snap.level == 2 and snap.xp_pct == 45
    assert snap.beat is True
    assert snap.has_coords and abs(snap.x - 32.11) < 0.05


def test_same_width_rows_are_told_apart_by_their_magic():
    """Rows 8 and 10 are both 24 cells wide and start at the same x.

    Geometry cannot separate them, and the wrong one often scores higher (cleaner cells), so the
    reader must pick by magic. Without that, the caller gets row 10 where it asked for row 8, fails
    its own magic check, and the whole quest tail is lost for that frame.
    """
    frame = _strip_frame()
    y8 = int(round(20 + 8 * STEP))
    y10 = int(round(20 + 10 * STEP))
    # One window that holds BOTH 24-cell rows (and row 9 between them, which is 32 cells wide and
    # therefore never a candidate for a 24-cell read).
    lo, hi = y8 - 2, y10 + CELL + 2

    # Geometry alone cannot choose: both rows sit in the window, so the reader takes the topmost.
    plain = read_lamp_row_robust(frame, 24, min_y=lo, max_y=hi, expected_pitch=CELL)
    assert plain is not None and plain.number(0, 8) == 176

    row8 = read_lamp_row_robust(
        frame, 24, min_y=lo, max_y=hi, expected_pitch=CELL, expect_magic=176
    )
    row10 = read_lamp_row_robust(
        frame, 24, min_y=lo, max_y=hi, expected_pitch=CELL, expect_magic=179
    )
    assert row8 is not None and row10 is not None
    assert row8.number(0, 8) == 176
    assert row10.number(0, 8) == 179
    # The two rows really are different rows, not the same one twice.
    assert row8.center[1] != row10.center[1]
    # A magic nobody carries must yield nothing rather than a best-effort wrong row.
    assert read_lamp_row_robust(
        frame, 24, min_y=lo, max_y=hi, expected_pitch=CELL, expect_magic=123
    ) is None


def test_broken_chain_still_yields_the_quest_rows():
    """A lost row in the middle of the strip must not cost us the quest rows below it.

    The decoder walks the strip top-down, so one unreadable row normally takes every row under it
    with it -- and rows 8..10 are exactly the ones that carry quest progress. Every row carries its
    own magic, so when the chain breaks they are read straight off the lattice instead.
    """
    frame = _strip_frame()
    y7 = int(round(20 + 7 * STEP))
    frame[y7 - 3 : y7 + CELL + 3, :] = (30, 34, 30)  # row 7 (outcomes) never made it

    snap = decode_lamp_frame(frame, robust=True)
    assert snap is not None and snap.v2_ready is True
    assert snap.quest_remaining == 3 and snap.quest_key == 42
    assert snap.quest_min_level == 12 and snap.quest_kill_pending is False
    assert snap.quest_strip_present is True


def test_quest_rows_present_without_values_is_not_an_outdated_addon():
    """`quest_strip_present` is the difference between "addon is old" and "this frame was bad"."""
    frame = _strip_frame()
    snap = decode_lamp_frame(frame, robust=True)
    assert snap is not None and snap.quest_strip_present is True
    assert snap.quest_remaining is not None and snap.quest_min_level is not None

    # A strip from an addon that predates rows 8..10: no 176 / 179 anywhere in the frame.
    old = _strip_frame(rows=8)
    snap_old = decode_lamp_frame(old, robust=True)
    assert snap_old is not None
    assert snap_old.quest_remaining is None
    assert snap_old.quest_strip_present is False


def test_visorfield_v3_compact_rgb_ribbon_pc_mp4_usb_clicks_and_checksum(tmp_path):
    """VisorField v3 top-center 2-row RGB ribbon:
      1. Decodes all 14 logical rows (374 bits) bit-exact on clean PC frames, lossy MP4 4:2:0,
         and blurred/dimmed USB capture-card frames.
      2. Preserves exact clickable CommandCell mapping (`row0.cell(1..29)`) matching VisorField.lua.
      3. Rejects corrupted frames via 8-bit XOR checksum instead of returning garbage coordinates.
      4. Never overlaps top-left Player HP/MP bars (`x < 590`) or top-right Minimap (`x > 1030`).
    """
    from visor.games.status_lamps import encode_compact_v3_rows
    from visor.games.wow_classic.lamp_state import CommandCell

    r0 = [False] * 29
    r0[0] = True
    r0[11] = True
    r0[15] = True
    r0[25] = True
    r1 = (
        _encode_bits(32560, 16)
        + _encode_bits(round(30.62 / 100.0 * 4095), 12)
        + _encode_bits(round(66.52 / 100.0 * 4095), 12)
    )
    r2 = _encode_bits(84, 7) + _encode_bits(65, 7) + _encode_bits(3, 5)
    r3 = _encode_bits(6, 6) + _encode_bits(42, 7) + _encode_bits(55, 7) + _encode_bits(5, 6) + [False] * 8 + [True, True]
    r4 = _encode_bits(173, 8) + _encode_bits(2, 4)
    r5 = _encode_bits(198, 8) + _encode_bits(12, 8)
    r6 = _encode_bits(165, 8) + _encode_bits(14, 5) + [True, False, False]
    r7 = _encode_bits(212, 8) + _encode_bits(7, 4) + _encode_bits(9, 8) + _encode_bits(3, 4) + _encode_bits(2, 3) + _encode_bits(1024, 16) + _encode_bits(4, 3)
    r8 = _encode_bits(176, 8) + _encode_bits(5, 6) + _encode_bits(2, 4) + [True, True] + _encode_bits(6, 3) + [True]
    r9 = _encode_bits(178, 8) + _encode_bits(round(31.5 / 100.0 * 4095), 12) + _encode_bits(round(65.2 / 100.0 * 4095), 12)
    r10 = _encode_bits(179, 8) + _encode_bits(5, 6) + _encode_bits(42, 7) + [True, True, False]
    r11 = _encode_bits(181, 8) + _encode_bits(1, 3) + _encode_bits(2, 2) + [True, True, False]
    r12 = _encode_bits(182, 8) + _encode_bits(77, 8) + _encode_bits(11, 8) + _encode_bits(5, 6) + _encode_bits(2, 2)
    r13 = _encode_bits(183, 8) + _encode_bits(19, 7) + [True] + _encode_bits(5, 4) + _encode_bits(3, 4) + _encode_bits(8, 7) + [True]

    row_a, row_b = encode_compact_v3_rows([r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13])
    frame = np.full((960, 1280, 3), (42, 54, 46), dtype=np.uint8)
    cell_px, gap_px, cols = 6, 3, len(row_a)
    x0, y0 = 598, 3
    for i in range(cols):
        cx = x0 + i * cell_px
        frame[y0 : y0 + cell_px, cx : cx + cell_px] = row_a[i]
        frame[y0 + cell_px + gap_px : y0 + 2 * cell_px + gap_px, cx : cx + cell_px] = row_b[i]

    def _check_snap(s):
        assert s is not None and s.v2_ready is True
        assert s.ready is True and s.beat is True and s.target_attackable is True
        assert s.zone_hash == 32560 and abs(s.x - 30.62) < 0.05 and abs(s.y - 66.52) < 0.05
        assert s.hp_pct == 84 and s.power_pct == 65 and s.quest_count == 3
        assert s.level == 6 and s.xp_pct == 42 and s.target_hp_pct == 55 and s.target_level == 5
        assert s.mission_code == 2 and s.party_heal_ready is True and s.threat_pct == 12
        assert s.free_bag_slots == 14 and s.has_grey_trash is True
        assert s.turnin_code == 7 and s.combat_credits == 1024 and s.hover_npc == 4
        assert s.strike_seq == 6 and s.auto_attack is True
        assert abs(s.guide_x - 31.5) < 0.08 and abs(s.guide_y - 65.2) < 0.08
        assert s.quest_remaining == 5 and s.quest_key == 42 and s.objective_kill is True
        assert s.repair_state == 1 and s.recovery_state == 2 and s.uses_mana is True
        assert s.sample_seq == 77 and s.target_seq == 11 and s.error_seq == 5 and s.error_kind == 2
        assert s.alternate_key == 19 and s.tapped_elsewhere is True and s.food_count == 5 and s.water_count == 3 and s.silver == 8 and s.trainer_open is True

    # 1) Clean PC decode (exact & robust)
    s_exact = decode_lamp_frame(frame, robust=False)
    s_robust = decode_lamp_frame(frame, robust=True)
    _check_snap(s_exact)
    _check_snap(s_robust)

    # 2) Verify VisorField.lua OnClick cell inverse maps EVERY CommandCell 1..29 back identically!
    left_center = cell_px * 0.5
    span = (cols - 1) * cell_px
    for idx in (1, 11, int(CommandCell.STRIKE), int(CommandCell.CLEAR_UI), int(CommandCell.EAT), int(CommandCell.SWITCH_OBJECTIVE)):
        cx, cy = s_robust.cell(idx)
        assert x0 <= cx <= x0 + cols * cell_px and y0 <= cy <= y0 + 2 * cell_px + gap_px
        rel_x = cx - x0
        lua_cell = int(round(((rel_x - left_center) / span) * 30.0))
        assert lua_cell == idx, f"Click inverse mismatch for cell {idx}: got {lua_cell}"

    # 3) Lossy MP4 4:2:0 video compression round-trip
    mp4_path = tmp_path / "v3_test.mp4"
    wr = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (1280, 960))
    wr.write(frame)
    wr.write(frame)
    wr.release()
    cap = cv2.VideoCapture(str(mp4_path))
    ok, f_mp4 = cap.read()
    cap.release()
    assert ok
    _check_snap(decode_lamp_frame(f_mp4, robust=True))

    # 4) Simulated USB capture card blur + exposure attenuation
    cam = np.clip(cv2.GaussianBlur(frame, (3, 3), 0.7).astype(np.float32) * 0.80 + 20.0, 0, 255).astype(np.uint8)
    _check_snap(decode_lamp_frame(cam, robust=True))

    # 5) Corrupted bit MUST be rejected by XOR checksum (never emits corrupted coords!)
    bad = frame.copy()
    bad[y0 : y0 + cell_px, x0 + 10 * cell_px : x0 + 11 * cell_px] = (
        255 - bad[y0, x0 + 10 * cell_px]
    )
    assert decode_lamp_frame(bad, robust=True) is None

    # 6) 32 randomized payloads (including all-cyan / all-magenta data cells!) must decode 32/32
    rng = np.random.default_rng(20261217)
    from visor.games.status_lamps import V3_ROW_WIDTHS
    for trial in range(32):
        rand_rows = [
            [True if trial == 0 else (False if trial == 1 else bool(rng.integers(0, 2))) for _ in range(w)]
            for w in V3_ROW_WIDTHS
        ]
        # Force edge data cells near anchors to be Cyan (0,1,1) & Magenta (1,0,1)
        if trial == 2:
            rand_rows[13][-3:] = [False, True, True]
            rand_rows[7][16:19] = [False, True, True]
        ra, rb = encode_compact_v3_rows(rand_rows)
        rf = np.full((960, 1280, 3), (38, 48, 40), dtype=np.uint8)
        for i in range(len(ra)):
            cx = x0 + i * cell_px
            rf[y0 : y0 + cell_px, cx : cx + cell_px] = ra[i]
            rf[y0 + cell_px + gap_px : y0 + 2 * cell_px + gap_px, cx : cx + cell_px] = rb[i]
        got = decode_lamp_frame(rf, robust=True)
        assert got is not None, f"Randomized v3 payload failed at trial={trial}"
        assert got.row0.bits == tuple(rand_rows[0])
