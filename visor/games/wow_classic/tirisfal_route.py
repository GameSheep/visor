"""Deterministic 1-10 Undead leveling routes in Tirisfal Glades (Deathknell -> Brill).

All coordinates are Vanilla 1.12 Tirisfal Glades map percentages (0..100), keeping
the character in wide, open outdoor areas and along the main road out of Deathknell.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path


def _quest_locations():
    data = json.loads(Path(__file__).with_name("deathknell_quests.json").read_text("utf-8-sig"))
    if (data["game"], data["client_version"]) != ("wow", "1.12"):
        raise ValueError("任务数据与 WoW 1.12 适配器不匹配")
    missions = {m["code"]: (m["name"], tuple(map(tuple, m["locations"]))) for m in data["missions"]}
    visits = tuple((v["name"], tuple(v["position"])) for v in data["visits"])
    first_outdoor = next(i for i, v in enumerate(data["visits"]) if not v["inside"])
    return missions, visits, first_outdoor


MISSION_ROUTES, QUEST_GIVERS, FIRST_OUTDOOR_VISIT = _quest_locations()


# Yards per map unit in Tirisfal Glades (WorldMapArea.dbc of the 1.12 client): a unit is half
# again as long east-west as north-south, which matters for every distance and speed test.
TIRISFAL_YARDS_PER_UNIT = (45.19, 30.125)

# Known & runtime-calibrated zone map scales (yd_per_x_unit, yd_per_y_unit).
# Unknown zones default safely to Tirisfal's scale until online straight-walk calibration locks them in.
ZONE_YARDS_PER_UNIT: dict[int, tuple[float, float]] = {
    32560: TIRISFAL_YARDS_PER_UNIT,  # Tirisfal Glades (提瑞斯法林地)
}


def zone_yards_per_unit(zone_hash: int | None = None) -> tuple[float, float]:
    """Return `(yd_x, yd_y)` per 1.0 map percentage unit for `zone_hash` (defaults to Tirisfal)."""
    if zone_hash is not None and int(zone_hash) in ZONE_YARDS_PER_UNIT:
        return ZONE_YARDS_PER_UNIT[int(zone_hash)]
    return TIRISFAL_YARDS_PER_UNIT


def register_zone_scale(zone_hash: int, yd_x: float, yd_y: float) -> tuple[float, float]:
    """Persistently register a calibrated zone scale (clamped to sane WoW 1.12 map bounds)."""
    zh = int(zone_hash)
    if zh <= 0:
        return TIRISFAL_YARDS_PER_UNIT
    cx = round(max(6.0, min(140.0, float(yd_x))), 3)
    cy = round(max(4.0, min(95.0, float(yd_y))), 3)
    ZONE_YARDS_PER_UNIT[zh] = (cx, cy)
    return (cx, cy)


class ZoneScaleCalibrator:
    """Self-calibrates unknown zone `(yd_x, yd_y)` from clean straight-walk segments (WoW run = 7.0 yd/s).

    WoW Classic WorldMapArea maps consistently use a 3:2 East-West to North-South aspect ratio
    (`yd_x = 1.5 * yd_y`). Observing a steady straight walk of `dt` seconds at 7.0 yd/s gives
    `d_scaled = hypot(dx * 1.5, dy) * yd_y ≈ 7.0 * dt`, letting the bot infer any unknown zone's
    yard scale automatically without hardcoded zone tables.
    """

    def __init__(self, run_speed_yps: float = 7.0) -> None:
        self.run_speed_yps = float(run_speed_yps)
        self._samples: dict[int, list[float]] = {}
        self._anchor: tuple[int, float, float, float, float] | None = None

    def observe(
        self,
        zone_hash: int,
        x: float,
        y: float,
        heading_deg: float | None,
        now: float,
        *,
        walking: bool,
    ) -> tuple[float, float] | None:
        """Stateful tick observer: tracks clean straight-walk segments and calibrates unknown zones."""
        zh = int(zone_hash or 0)
        if not walking or zh <= 0 or zh == 32560 or heading_deg is None:
            self._anchor = None
            return None
        hdg = float(heading_deg) % 360.0
        if self._anchor is None or self._anchor[0] != zh:
            self._anchor = (zh, float(x), float(y), hdg, float(now))
            return None
        _, x0, y0, hdg0, t0 = self._anchor
        if abs(angle_diff_deg(hdg0, hdg)) > 12.0 or now < t0:
            self._anchor = (zh, float(x), float(y), hdg, float(now))
            return None
        dt = float(now) - t0
        if dt < 1.5:
            return None
        res = self.observe_straight_walk(zh, x0, y0, float(x), float(y), dt)
        self._anchor = (zh, float(x), float(y), hdg, float(now))
        return res

    def observe_straight_walk(
        self,
        zone_hash: int,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        dt: float,
    ) -> tuple[float, float] | None:
        zh = int(zone_hash)
        if zh <= 0 or zh == 32560 or dt < 1.2 or dt > 6.0:
            return None
        dx, dy = abs(float(x1) - float(x0)), abs(float(y1) - float(y0))
        norm_u = math.hypot(dx * 1.5, dy)
        if norm_u < 0.08 or norm_u > 6.0:
            return None
        est_yd_y = (self.run_speed_yps * float(dt)) / norm_u
        if not (4.5 <= est_yd_y <= 92.0):
            return None
        buf = self._samples.setdefault(zh, [])
        buf.append(est_yd_y)
        if len(buf) > 15:
            del buf[:-15]
        if len(buf) < 3:
            return None
        med_y = sorted(buf)[len(buf) // 2]
        return register_zone_scale(zh, med_y * 1.5, med_y)


@dataclass(frozen=True)
class RouteBand:
    name: str
    min_level: int
    max_level: int
    waypoints: tuple[tuple[float, float], ...]
    turnin_point: tuple[float, float] | None = None
    # (x, y) -> waypoints before `turnin_point`, seen from where the character stands: the
    # open-air ones to walk to, then the doorway to walk in through. None goes straight there.
    turnin_via: object = None
    in_deathknell: bool = True


# Deathknell (丧钟镇) chapel. ClassicDB spawns Shadow Priest Sarvis at (30.84, 66.20) and
# Novice Elreth at (30.86, 66.05); the hall runs about 286 degrees from its door to them, and
# the live run of 2026-12-06 19:48 confirmed the mapping to within a yard (the "within 10 yd"
# flag of the priest trainer at (31.11, 66.03) flipped exactly where predicted).
DEATHKNELL_CHAPEL = (31.02, 66.12)
# The chapel stands on a terrace. Its only way in is a stair on the east side, up to a doorway
# beside a carved newel post (screenshots of 2026-12-05); north of the stair is bare wall, as
# the 19:48 run found by walking the outside of the north wall to a dead tree.
DEATHKNELL_CHAPEL_DOORWAY = (31.28, 66.21)
DEATHKNELL_CHAPEL_STAIRS = (31.5, 66.23)


def deathknell_chapel_gates(x: float, y: float) -> tuple[tuple[float, float], ...]:
    """Waypoints before the chapel's quest NPCs, seen from where the character stands.

    From inside it goes straight to them; from the east side, by the stairs, up to the door;
    from anywhere else round by the road east of the chapel, never straight through it.
    """
    if 30.5 <= x <= 31.26 and 65.97 <= y <= 66.29:  # the nave, between its north wall and Sarvis
        return ()
    if x >= 31.38:  # already east of the terrace wall (31.27-31.31), on open ground
        return DEATHKNELL_CHAPEL_STAIRS, DEATHKNELL_CHAPEL_DOORWAY
    if y < 66.1:
        return (31.64, 65.4), DEATHKNELL_CHAPEL_STAIRS, DEATHKNELL_CHAPEL_DOORWAY
    return (31.6, 66.62), DEATHKNELL_CHAPEL_STAIRS, DEATHKNELL_CHAPEL_DOORWAY

# Verified road waypoints leading out of Deathknell East Gate toward Brill
ROAD_OUT_OF_DEATHKNELL: tuple[tuple[float, float], ...] = (
    (32.2, 66.5),
    (34.2, 66.2),
    (36.2, 66.0),
    (38.2, 64.2),
    (40.5, 61.8),
    (43.5, 59.0),
    (47.2, 57.0),
    (51.0, 56.0),
    (53.5, 56.5),
)

TIRISFAL_BANDS: tuple[RouteBand, ...] = (
    # Lv 1-2: North/Northeast of Deathknell chapel (Mindless & Wretched Zombies)
    RouteBand(
        name="deathknell_zombies_lv1_2",
        min_level=1,
        max_level=2,
        waypoints=(
            (32.0, 64.5),
            (32.5, 63.0),
            (33.8, 63.2),
            (34.2, 64.8),
            (32.8, 65.4),
        ),
        turnin_point=DEATHKNELL_CHAPEL,
        turnin_via=deathknell_chapel_gates,
        in_deathknell=True,
    ),
    # Lv 3-4: West/Southwest Deathknell (Rattlecage Skeletons, Duskbats, Scavengers)
    RouteBand(
        name="deathknell_west_lv3_4",
        min_level=3,
        max_level=4,
        waypoints=(
            (29.8, 67.8),
            (28.6, 69.2),
            (27.8, 67.5),
            (28.2, 65.2),
            (29.5, 64.8),
        ),
        turnin_point=DEATHKNELL_CHAPEL,
        turnin_via=deathknell_chapel_gates,
        in_deathknell=True,
    ),
    # Lv 5: Deathknell Northwest & East outskirts (Night Web Spiders, Scarlet outskirts)
    RouteBand(
        name="deathknell_outer_lv5",
        min_level=5,
        max_level=5,
        waypoints=(
            (28.2, 62.6),
            (29.4, 61.2),
            (31.2, 61.5),
            (34.5, 67.5),
            (35.8, 68.5),
            (34.2, 69.0),
        ),
        turnin_point=DEATHKNELL_CHAPEL,
        turnin_via=deathknell_chapel_gates,
        in_deathknell=True,
    ),
    # Lv 6-7: Cold Hearth Manor / West Brill open plains (Darkhounds, Scavengers, Rotting Dead)
    RouteBand(
        name="tirisfal_mid_lv6_7",
        min_level=6,
        max_level=7,
        waypoints=(
            (52.5, 57.2),
            (54.8, 58.2),
            (56.2, 56.2),
            (54.2, 54.8),
            (51.8, 55.5),
        ),
        turnin_point=None,
        in_deathknell=False,
    ),
    # Lv 8-10: North/East Brill plains (Spiders, Greater Duskbats, Darkhounds, Farmers)
    RouteBand(
        name="brill_plains_lv8_10",
        min_level=8,
        max_level=10,
        waypoints=(
            (58.2, 48.5),
            (60.8, 47.2),
            (63.2, 48.8),
            (62.0, 50.8),
            (59.4, 50.2),
        ),
        turnin_point=None,
        in_deathknell=False,
    ),
)


def band_for_level(level: int) -> RouteBand:
    lvl = max(1, int(level))
    for band in TIRISFAL_BANDS:
        if band.min_level <= lvl <= band.max_level:
            return band
    return TIRISFAL_BANDS[-1]


def is_in_deathknell_box(x: float, y: float) -> bool:
    """Rough bounding box of Deathknell valley inside Tirisfal Glades."""
    return 24.0 <= x <= 37.5 and 57.0 <= y <= 73.0


def nearest_index(points: tuple[tuple[float, float], ...], x: float, y: float) -> int:
    best_i, best_d = 0, float("inf")
    for i, (px, py) in enumerate(points):
        d = math.hypot(px - x, py - y)
        if d < best_d:
            best_i, best_d = i, d
    return best_i


def bearing_deg(x: float, y: float, tx: float, ty: float) -> float:
    """Compass bearing in degrees (0=North, 90=East, 180=South, 270=West)."""
    return math.degrees(math.atan2(tx - x, -(ty - y))) % 360.0


def bearing_yards_deg(
    x: float,
    y: float,
    tx: float,
    ty: float,
    aspect: tuple[float, float] | None = None,
    *,
    zone_hash: int | None = None,
) -> float:
    """True compass bearing using WorldMapArea.dbc yard scaling (defaults to Tirisfal 45.19 x 30.125)."""
    sc = aspect if aspect is not None else zone_yards_per_unit(zone_hash)
    dx = (tx - x) * sc[0]
    dy = (ty - y) * sc[1]
    return math.degrees(math.atan2(dx, -dy)) % 360.0


def dist_yards(
    x: float,
    y: float,
    tx: float,
    ty: float,
    aspect: tuple[float, float] | None = None,
    *,
    zone_hash: int | None = None,
) -> float:
    sc = aspect if aspect is not None else zone_yards_per_unit(zone_hash)
    return math.hypot((tx - x) * sc[0], (ty - y) * sc[1])


def angle_diff_deg(current: float, target: float) -> float:
    """Shortest signed turn from current to target in (-180, 180]."""
    return (target - current + 180.0) % 360.0 - 180.0
