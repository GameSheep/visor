"""Quest legs in yard coordinates. Sensors propose routes, only the driver issues input."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2

from .nav_graph import NavNode
from .tirisfal_route import TIRISFAL_YARDS_PER_UNIT, angle_diff_deg, bearing_yards_deg, dist_yards


def box_candidates(frame):
    """Rank medium rectangular contours below the horizon, excluding HUD and avatar."""
    h, w = frame.shape[:2]
    edges = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 35, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    points = []
    for c in contours:
        x, y, a, b = cv2.boundingRect(c)
        u, v = x+a//2, y+b//2
        if not (.08*w < u < .70*w and .27*h < v < .79*h and .016*h < b < .24*h
                and .65 < a/b < 2.8 and not (.45*w < u < .55*w and v > .49*h)):
            continue
        fill = cv2.contourArea(c)/(a*b)
        if fill > .38:
            points.append((fill * math.sqrt(a*b), u, v))
    # A partially hidden crate can lack a rectangular contour. Probe the
    # centre above the avatar as well; only a subsequent tooltip allows use.
    selected = []
    for _, x, y in sorted(points, reverse=True):
        if all(math.hypot(x-u, y-v) > .035*h for u,v in selected):
            selected.append((x,y))
        if len(selected) == 6:
            break
    if all(math.hypot(w//2-x, round(h*.375)-y) > .022*h for x,y in selected):
        selected.append((w//2, round(h*.375)))
    return selected


@dataclass(frozen=True)
class Entrance:
    """A narrow traversal between two map points, measured in physical yards."""
    foot: tuple[float, float]
    top: tuple[float, float]

    def project(self, pos):
        sx, sy = TIRISFAL_YARDS_PER_UNIT
        dx, dy = (self.top[0]-self.foot[0])*sx, (self.top[1]-self.foot[1])*sy
        length = math.hypot(dx, dy)
        x, y = (pos[0]-self.foot[0])*sx, (pos[1]-self.foot[1])*sy
        return (x*dx+y*dy)/length, (x*dy-y*dx)/length, length

    def approach(self, setback=5.0):
        length = dist_yards(*self.foot, *self.top)
        return tuple(a + (a-b)*setback/length for a, b in zip(self.foot, self.top))

    def aligned(self, pos):
        along, side, _ = self.project(pos)
        return -1.6 <= along <= 2.0 and abs(side) <= 1.35

    def crossed(self, pos):
        along, side, length = self.project(pos)
        return along >= length-1.0 and abs(side) <= 1.6


# The first two passages are GPS traces. The east arch is a candidate from the
# 15:40 frames, not a confirmed crossing. Try neighbouring lanes on contact.
SOUTH_LANES = (
    ((31.16, 67.13), (31.36, 66.81)),
    ((31.28, 67.16), (31.53, 66.79)),
    ((31.91, 67.38), (31.91, 66.80)),
    ((32.04, 67.38), (32.04, 66.80)),
    ((31.79, 67.38), (31.79, 66.80)),
)


@dataclass
class CampSweep:
    """Short-lived search around a confirmed kill, not a permanent spawn map."""
    contact: tuple | None = None
    goals: list = field(default_factory=list)
    recent: list = field(default_factory=list)
    expires: float = 0.
    until: float = 0.
    failed_steps: int = 0
    turns: int = 0
    last_step: float | None = None

    def begin(self, kill, now):
        center, origin = self.contact
        self.contact = None
        self.goals.clear()
        if dist_yards(*kill, *center) > 20:
            return
        self.recent = [(p,t) for p,t in self.recent if now-t < 60][-10:]
        self.recent.append((kill, now))
        # The corpse lies at the pull-back point. Revisit the first contact
        # and fan out around it instead of searching behind the corpse.
        start = origin if origin and dist_yards(*origin,*center) >= 3 else kill
        bearing = bearing_yards_deg(*start,*center) if dist_yards(*start,*center) >= 3 else 90
        self.expires = now + 50
        self.until = now
        self.reset_progress()
        if dist_yards(*kill,*center) > 2.5:
            self.goals.append(("return", center))
        sx, sy = TIRISFAL_YARDS_PER_UNIT
        for offset in (0, -70, 70):
            rad = math.radians(bearing+offset)
            point = (center[0]+10*math.sin(rad)/sx, center[1]-10*math.cos(rad)/sy)
            if (35.50 <= point[0] <= 36.85 and 67.35 <= point[1] <= 69.55
                    and all(dist_yards(*point,*p)>5 for p,_ in self.recent)):
                self.goals.append(("probe",point))

    def reset_progress(self):
        self.failed_steps = self.turns = 0
        self.last_step = None

    def finish_leg(self, pos, now):
        self.goals.pop(0)
        self.recent.append((pos, now))
        self.until = now + 1.2
        self.reset_progress()

    def active(self, pos, now):
        if now >= self.expires or (self.goals and dist_yards(*pos,*self.goals[0][1]) > 23):
            self.goals.clear()
        return bool(self.goals)


@dataclass
class FieldAttempts:
    """Track failed approaches by location. Level and HP do not identify a unit."""
    blocked: list = field(default_factory=list)
    first_strike: float | None = None
    baseline_seq: int | None = None
    baseline_hp: int | None = None
    clicks: int = 0
    received: bool | None = None
    indoor_since: float | None = None

    adjusted: bool = False

    def reset_attack(self):
        self.adjusted = False
        self.first_strike = self.baseline_seq = self.baseline_hp = self.received = None
        self.clicks = 0

    def strike(self, snap, now):
        if self.first_strike is None:
            self.first_strike = now
            self.baseline_seq = snap.strike_seq
            self.baseline_hp = snap.target_hp_pct
        self.clicks += 1

    def observe(self, snap):
        if self.first_strike is None:
            return False
        if self.baseline_seq is not None and snap.strike_seq is not None:
            self.received = self.received or snap.strike_seq != self.baseline_seq
        return snap.combat or snap.target_hp_pct < self.baseline_hp

    def cool(self, spot, pos, now):
        self.blocked = [(p, q, t) for p,q,t in self.blocked if t > now and p != spot]
        self.blocked.append((spot, pos, now + 90))

    def cool_empty(self, spot, now):
        self.blocked = [(p, q, t) for p,q,t in self.blocked if t > now and p != spot]
        self.blocked.append((spot, None, now + 30))

    def avoid(self, pos, now):
        return any(t > now and q is not None and dist_yards(*pos, *q) < 24 for _, q, t in self.blocked)

    def choose(self, spots, index, now):
        cooling = {p for p, _, t in self.blocked if t > now}
        for offset in range(len(spots)):
            candidate = (index + offset) % len(spots)
            if spots[candidate] not in cooling:
                return candidate
        return None


@dataclass
class IndoorTrail:
    """Keep the actual approach and indoor path across quest/recipient changes."""
    zone: int | None = None
    outside: list[tuple[float, float]] = field(default_factory=list)
    inside: list[tuple[float, float]] = field(default_factory=list)
    outdoor_ticks: int = 0
    last_inside: tuple | None = None

    def observe(self, zone, pos, indoor):
        path = self.inside or self.outside
        if zone != self.zone or (path and dist_yards(*path[-1], *pos) > 15):
            self.inside.clear()
            self.outside.clear()
            self.zone = zone
            self.last_inside = None
            self.outdoor_ticks = 0
        if indoor:
            self.last_inside = pos
            self.outdoor_ticks = 0
            path = self.inside
        else:
            self.outdoor_ticks += 1
            if self.inside and self.outdoor_ticks < 3:
                return
            self.inside.clear()
            path = self.outside
        if not path or dist_yards(*path[-1], *pos) >= 3.2:
            path.append(pos)
            if not indoor:
                del path[:-4]
            elif len(path) > 80:
                # A partial trace must never masquerade as a route to the exit.
                self.outside.clear()
                del path[:-80]

    @staticmethod
    def _compact_points(points):
        compact = []
        for point in points:
            for i, prior in enumerate(compact):
                if dist_yards(*point, *prior) < 1.5:
                    del compact[i:]
                    break
            compact.append(point)
        return compact

    def recall(self, grid, pos):
        # A nearby interior sample is required. Never bridge a missing segment,
        # and prune any legacy closed-loop excursions saved before compaction.
        best, route = 4.0, []
        for record in grid.exit_routes.values():
            if record["zone"] != self.zone:
                continue
            points = self._compact_points(record["points"])
            # Never start a lap of the room from the remembered exit itself.
            if (len(points) < 2 or dist_yards(*points[0], *points[-1]) < 3.5
                    or dist_yards(*pos, *points[-1]) < 3.5):
                continue
            for i, point in enumerate(points[:-1]):
                d = dist_yards(*pos, *point)
                if d < best:
                    best, route = d, points[i:]
        return route

    def remember(self, grid, points):
        if len(points) < 2 or any(dist_yards(*a, *b) > 15 for a, b in zip(points, points[1:])):
            return
        # Discard excursions which came back to the same floor position.
        # Keep the actual last sample instead of averaging across a wall.
        points = self._compact_points(points)
        if len(points)<2 or dist_yards(*points[0], *points[-1]) < 3.5:
            return
        x, y = points[-1]
        name = f"{self.zone}:{x:.1f}:{y:.1f}"
        grid.exit_routes[name] = dict(zone=self.zone, points=list(points))
        if len(grid.exit_routes) > 64:
            del grid.exit_routes[next(iter(grid.exit_routes))]
        grid.dirty = True

    def reverse_route(self):
        if not self.inside or len(self.outside) < 2:
            return []
        return list(reversed(self.outside + self.inside))


@dataclass
class Passage:
    lane: int = 0
    failed: set[int] = field(default_factory=set)
    active: bool = False
    entered: bool = False
    learned: tuple[float, float] | None = None
    crossing_x: float | None = None
    previous: tuple[float, float] | None = None

    def observe_fallback(self, grid, pos):
        """Learn the fence intersection only after reaching the courtyard."""
        x, y = pos
        old, self.previous = self.previous, pos
        if not old or dist_yards(*old, x, y) > 5:
            self.crossing_x = None
            return
        if y >= 67.04:
            self.crossing_x = None
        elif old[1] >= 67.04:
            self.crossing_x = old[0] + (x-old[0])*(old[1]-67.04)/(old[1]-y)
        if self.crossing_x is not None and y <= 66.87:
            grid.passages["deathknell_south"] = (round(self.crossing_x, 3), 66.80)
            grid.dirty = True
            self.crossing_x = None
            return grid.passages["deathknell_south"]


    def begin(self, grid, x, y):
        self.failed.clear()
        self.active = True
        self.entered = False
        # A recorded passage is preferred to an untested opening.
        known = grid.passages.get("deathknell_south")
        self.lane = next((i for i, (_, end) in enumerate(SOUTH_LANES) if end == known),
                         2 if x >= 31.72 else 0)
        if known and 28 <= known[0] <= 32.55 and known[1] == 66.80 and known not in [p[1] for p in SOUTH_LANES]:
            self.learned = known
            self.lane = len(SOUTH_LANES)
        return self.legs(x, y)

    def legs(self, x, y):
        if self.lane == len(SOUTH_LANES):
            outside, inside = (self.learned[0], 67.34), self.learned
        else:
            outside, inside = SOUTH_LANES[self.lane]
        via = []
        if self.lane >= 2 and y < 67.24 and abs(x - outside[0]) > 0.13:
            # Back away before following the fence. Do not cut its corner.
            via.append((x, 67.34))
        return [NavNode(id=-30-i, x=gx, y=gy, tag="south_approach")
                for i, (gx, gy) in enumerate([*via, outside])] + [
                    NavNode(id=-39, x=inside[0], y=inside[1], tag="south_cross")]

    def alternate(self, grid, x, y):
        end = self.learned if self.lane == len(SOUTH_LANES) else SOUTH_LANES[self.lane][1]
        if grid.passages.get("deathknell_south") == end:
            del grid.passages["deathknell_south"]
            grid.dirty = True
        self.failed.add(self.lane)
        self.entered = False
        for i in (2, 1, 3, 4, 0):
            if i not in self.failed:
                self.lane = i
                return self.legs(x, y)
        return []


@dataclass(frozen=True)
class WallView:
    zone: int
    origin: tuple[float, float]
    bearing: float
    side: int
    context: str
    at: float

    def matches(self, zone, pos, bearing, now):
        return (zone == self.zone and 0 <= now - self.at <= 9
                and dist_yards(*pos, *self.origin) < 2
                and abs(angle_diff_deg(bearing, self.bearing)) < 10)


@dataclass
class QuestTravel:
    waypoint: tuple[float, float] | None = None
    best_yd: float = math.inf
    progress_at: float = 0.0
    checkpoint_yd: float = math.inf
    return_deadline: float = 0.0
    departure_yd: float = math.inf

    attempts: int = 0
    replan_at: float = -math.inf
    scout_at: float | None = None
    bypass: list[NavNode] = field(default_factory=list)
    bypass_until: float = 0.0
    turn_until: float = 0.0
    # Failed proposals are relative to the same piece of ground, not the camera.
    rejected: list[tuple[float, float, float]] = field(default_factory=list)
    proposal: tuple[float, float, float] | None = None
    proposal_zone: int | None = None
    lesson: tuple[str, int] | None = None
    extended_lesson: tuple[str, int, tuple[float, float]] | None = None
    extensions: int = 0
    wall_view: WallView | None = None
    anchor: tuple[float, float] | None = None
    anchor_at: float = 0.0
    aim: tuple[float, float] | None = None
    last_tick: float = -math.inf
    contacts: int = 0
    visual_hits: int = 0
    contacts_at: list = field(default_factory=list)
    recent_bends: list = field(default_factory=list)
    # Only recheck a previously observed obstruction, at most once per second.
    blocked_heading: float | None = None
    inspect_after: float = 0.0

    def collision_near(self, pos, bearing, now):
        return any(now-t < 18 and dist_yards(*pos, *p) < 3.5
                   and abs(angle_diff_deg(heading, bearing)) < 36
                   for p, heading, t in self.contacts_at)

    def repeated_bend(self, pos, bend, now):
        # A cell-boundary flip can put the previous bend behind us again,
        # even though we never travelled further than a couple of yards.
        return any(now-t < 6 and dist_yards(*p, *pos) < 4 and dist_yards(*bend, *old) < 1
                   for p, old, t in self.recent_bends)


    def observe_progress(self, distance, now):
        self.best_yd = min(self.best_yd, distance)
        if distance <= self.checkpoint_yd - min(3.0, max(1.0, self.checkpoint_yd * .20)):
            self.checkpoint_yd = distance
            self.progress_at = now
            self.attempts = 0
            self.scout_at = None
        # A lateral move may initially increase distance. Evaluate it after
        # rejoining the original leg, never at the lateral endpoint alone.
        if self.return_deadline:
            success = distance <= self.departure_yd - 1.5
            if success or now >= self.return_deadline:
                self.end_bypass(not success)
                return success
        return None

    def refused(self, pos, bearing):
        return any(dist_yards(*pos, x, y) < 16 and abs(angle_diff_deg(b, bearing)) < 40
                   for x, y, b in self.rejected)

    def end_bypass(self, failed):
        if failed and self.proposal:
            self.rejected = (self.rejected + [self.proposal])[-12:]
        self.return_deadline = 0.0
        self.proposal = None
        self.bypass.clear()
        self.anchor = None

    def blocked(self, pos, aim, now, walking, visual):
        # A turn without W, a long capture gap, or a new leg is not a wall hit.
        reset = not walking or self.aim != aim or now - self.last_tick > 1.5
        self.visual_hits = self.visual_hits + 1 if visual and not reset else 0
        self.last_tick = now
        self.aim = aim
        if reset or self.anchor is None:
            self.anchor, self.anchor_at = pos, now
            return False
        if dist_yards(*self.anchor, *aim) - dist_yards(*pos, *aim) >= 1.2:
            self.anchor, self.anchor_at = pos, now
            return False
        # React within 2-3 ticks (~0.55 s with visual agreement, ~0.75 s on a dead-stop GPS pin);
        # allow 1.0 s only when moving laterally with no visual wall so TerrainMotion (0.85 s) can
        # classify a sideways hillside slip into TERRAIN_SKIRT cleanly.
        total_moved = dist_yards(*self.anchor, *pos)
        if self.visual_hits >= 2:
            wait_s = 0.55
        elif total_moved < 0.8:
            wait_s = 0.75
        else:
            wait_s = 1.0
        if now - self.anchor_at < wait_s:
            return False
        self.contacts += 1
        self.contacts_at = (self.contacts_at + [(pos, bearing_yards_deg(*pos, *aim), now)])[-10:]
        self.anchor = None
        self.rejected = (self.rejected + [(*pos, bearing_yards_deg(*pos, *aim))])[-12:]
        return True

# Outdoor approach measured on the 10:33 Deathknell run. The cliff south
# of the cave is not traversable along the direct graveyard-to-corpse line.
SPIDER_APPROACH = ((30.65,64.93), (30.18,64.37), (29.50,63.52),
                   (29.01,62.86), (28.94,62.35), (29.01,61.93),
                   (28.96,61.49), (28.84,60.98), (28.50,60.42),
                   (28.57,59.88), (28.42,59.37), (27.77,59.61))


# Connected tunnel observed on the Dec 13 11:59 run, ordered from inside
# out. A change in the black area of the minimap is not a doorway.
SPIDER_TUNNEL = ((24.96,59.19), (25.05,59.37), (25.10,59.63), (25.10,59.78),
                 (25.32,59.83), (25.49,59.80), (25.47,59.56), (25.67,59.51),
                 (25.84,59.58), (26.03,59.68), (26.23,59.71), (26.40,59.71),
                 (26.69,59.58), (26.91,59.63), (27.20,59.61), (27.45,59.71))


@dataclass
class SpiderTrail:
    """Track physical movement across minimap changes, including combat."""
    path: list = field(default_factory=list)

    def observe(self, pos):
        x, y = pos
        if not (23 <= x <= 27.6 and 57 <= y <= 62):
            self.path.clear()
            return
        if self.path and dist_yards(*self.path[-1], *pos) > 15:
            self.path.clear()
        if not self.path:
            if dist_yards(*pos, *SPIDER_TUNNEL[-1]) <= 6:
                self.path.append(pos)
            return
        # Drop a loop when the player returns to a previously visited bend.
        for i, point in enumerate(self.path[:-1]):
            if dist_yards(*point, *pos) < 3.25:
                del self.path[i+1:]
                return
        if dist_yards(*self.path[-1], *pos) >= 4:
            self.path.append(pos)

    def route(self, pos):
        source = "trace"
        if len(self.path) >= 2 and dist_yards(*pos, *self.path[-1]) < 12:
            points = list(reversed(self.path))
        else:
            source = "recorded"
            nearest = min(range(len(SPIDER_TUNNEL)), key=lambda i: dist_yards(*pos, *SPIDER_TUNNEL[i]))
            points = list(SPIDER_TUNNEL[nearest:])
        gates = [NavNode(id=-400-i, x=x, y=y, tag="cave_path") for i,(x,y) in enumerate(points[:-1])]
        gates.append(NavNode(id=-600,x=27.45,y=59.71,tag="cave_mouth"))
        # Reuse the proven route around the cliff before aiming at Arren.
        gates.extend(NavNode(id=-601-i,x=x,y=y,tag="spider_return")
                     for i,(x,y) in enumerate(reversed(SPIDER_APPROACH[2:])))
        return source, gates


def east_passage(pos, gate=None):
    """Both successful 12:44-run crossings went south to the end of the wall
    before turning east. A short lateral probe alone cannot clear this corner.
    """
    x,y = pos
    if not (30.7 <= x < 33.25 and 64.5 <= y <= 66.65):
        return []
    points = []
    if y < 65.98 and x < 33.12:
        if x < 32.65 and y < 65.25:
            # The old diagonal went through the north wall of the bookcase
            # house. Clear the whole roof before turning south to the gate.
            if x < 32.30 or y >= 64.82:
                points.append((32.14, 64.63))
            points.append((32.95, 64.63))
        elif x < 32.65:
            points.append((32.16,66.20))
        # Do not cut the corner when a four-yard waypoint tolerance fires.
        points.append((32.95,66.08))
    if gate is None or not 65.99 <= gate[1] <= 66.32:
        gate = (33.28,66.13)
    return points + [gate]


def ghost_route(zone, pos, corpse, *, east_gate=None):
    x, y = pos
    tx, ty = corpse
    points = []
    if zone == 32560 and 35.5 <= tx <= 38.5 and 67 <= ty <= 70:
        points = east_passage(pos, east_gate)
        if points:
            points += [(34.31,66.45), (35.29,66.79)]
        return [NavNode(id=-350-i, x=u, y=v, tag="ghost_east") for i,(u,v) in enumerate(points)] + [
            NavNode(id=-320, x=tx, y=ty, tag="corpse")]
    if (zone == 32560 and 23 <= tx <= 28.5 and 57 <= ty <= 60.5
            and 26 <= x <= 32 and 60.8 <= y <= 66):
        # Rejoin from the south if already trapped against the west face.
        if x < 28.85 and y >= 62.05:
            points = [(x, max(y, 62.85)), (28.90, 62.75)]
            start = 4
        else:
            start = min(range(len(SPIDER_APPROACH)), key=lambda i:
                        dist_yards(*pos, *SPIDER_APPROACH[i]))
        for point in SPIDER_APPROACH[start:]:
            points.append(point)
            if dist_yards(*point, *corpse) <= 24:
                break
    return [NavNode(id=-300-i, x=u, y=v, tag="ghost_pass")
            for i,(u,v) in enumerate(points)] + [NavNode(id=-320, x=tx, y=ty, tag="corpse")]


@dataclass
class GhostProgress:
    """Only reaching the next pass or reducing distance counts as progress."""
    started: float
    improved: float
    best: float = math.inf
    failures: int = 0
    via: tuple | None = None
    via_until: float = 0
    paused: tuple | None = None
    paused_at: float = 0.
    reverse: bool = False
    fast_fails: int = 0

    def nudge(self, pos, goal, now, offset_deg=None, reach_yd=7.0, hold_s=1.6):
        """Commit a short lateral sidestep around a barrier directly in front of the body.

        Called by the corpse-run driver for *immediate* reactions: a live corridor scan that
        already sees the wall, or a short W-held window with no net displacement. The old 8 s
        (then x2) cadence in `aim` stays below only as a slow fallback.
        """
        if offset_deg is None:
            offset_deg = (70.0 if self.fast_fails % 2 == 0 else -70.0) * (-1 if self.reverse else 1)
        angle = math.radians(bearing_yards_deg(*pos, *goal) + offset_deg)
        sx, sy = TIRISFAL_YARDS_PER_UNIT
        self.via = (pos[0] + reach_yd * math.sin(angle) / sx,
                    pos[1] - reach_yd * math.cos(angle) / sy)
        self.via_until = now + hold_s
        self.fast_fails += 1
        self.failures += 1
        return self.via

    def aim(self, pos, goal, now):
        distance = dist_yards(*pos, *goal)
        if distance < self.best - 2:
            self.best, self.improved = distance, now
            self.fast_fails = 0
        if self.via and (now >= self.via_until or dist_yards(*pos, *self.via) <= 2):
            self.via = None
        if now-self.started >= 180 or now-self.improved >= 36:
            self.paused = pos
            self.paused_at = now
            return None
        if not self.via and now-self.improved >= 8 * (self.failures+1):
            # Try both sides of the actual obstruction, then back out.
            offset = (80, -80, 130, -130)[min(self.failures, 3)] * (-1 if self.reverse else 1)
            self.failures += 1
            angle = math.radians(bearing_yards_deg(*pos, *goal) + offset)
            sx, sy = TIRISFAL_YARDS_PER_UNIT
            self.via = (pos[0]+9*math.sin(angle)/sx, pos[1]-9*math.cos(angle)/sy)
            self.via_until = now + 3.5
        return self.via or goal
