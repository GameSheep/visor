"""Terrain feedback from map displacement along a stable camera heading.

The strip has no elevation. A sideways slip is evidence about one approach,
not a measurement of the gradient or a reason to block the whole cell.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from .tirisfal_route import angle_diff_deg, bearing_yards_deg, dist_yards


@dataclass
class TerrainMotion:
    aspect: tuple[float, float]
    origin: tuple[float, float] | None = None
    start: float = 0.0
    heading: float = 0.0
    last: float = -math.inf
    zone: int | None = None
    forward: float = 0.0
    lateral: float = 0.0
    seconds: float = 0.0
    kind: str = "idle"
    points: list[tuple[float, float]] = field(default_factory=list)
    owner: tuple | None = None
    leg_best: float = math.inf
    leg_at: float = 0.0
    failures: list[tuple[float, float, float, int, float]] = field(default_factory=list)
    side: int = 0
    angle: int = 0
    resume_after: float = 0.0

    def reset_sample(self):
        self.origin = None
        self.kind = "idle"
        self.forward = self.lateral = self.seconds = 0.0

    def cancel(self):
        self.points.clear()
        self.owner = None
        self.angle = 0
        self.reset_sample()

    def observe(self, pos, heading, walking, now, zone):
        if self.zone != zone:
            self.cancel()
            self.failures.clear()
            self.resume_after = 0.0
            self.zone = zone
        if not walking or heading is None or now - self.last > 1.5:
            self.reset_sample()
        self.last = now
        if heading is None:
            return
        if self.origin is None or abs(angle_diff_deg(self.heading, heading)) > 18:
            self.reset_sample()
            self.origin, self.start, self.heading = pos, now, heading
            return
        dt = now - self.start
        if dt < 0.85:
            return
        dx = (pos[0] - self.origin[0]) * self.aspect[0]
        dy = (pos[1] - self.origin[1]) * self.aspect[1]
        a = math.radians(self.heading)
        self.forward = dx * math.sin(a) - dy * math.cos(a)
        self.lateral = dx * math.cos(a) + dy * math.sin(a)
        self.seconds = dt
        if math.hypot(dx, dy) > 12 * dt + 1.5:
            self.cancel()  # discontinuous GPS / teleport
            return
        if self.forward <= -1.8 or (abs(self.lateral) >= 2.4 and self.forward < abs(self.lateral) * .55):
            self.kind = "slip"
        elif self.forward >= 1.35 * dt and self.forward > abs(self.lateral):
            self.kind = "advancing"
        else:
            self.kind = "uncertain"
        self.origin, self.start, self.heading = pos, now, heading

    def project(self, pos, heading, distance):
        rad = math.radians(heading)
        return (pos[0] + distance * math.sin(rad) / self.aspect[0],
                pos[1] - distance * math.cos(rad) / self.aspect[1])

    def plan(self, pos, heading, scan, grid, now, *, angles=(78, 100, 58)):
        """Skirt the face then advance past it, even when the first leg costs distance."""
        self.failures = [f for f in self.failures if now - f[4] < 75][-12:]
        nearby = [f for f in self.failures if dist_yards(*pos, *f[:2], self.aspect) < 22
                  and abs(angle_diff_deg(f[2], heading)) < 45]
        if len(nearby) >= 4:
            return False
        reach = 13 + 5 * len(nearby)
        def score(side):
            risk = scan.right_risk if side > 0 else scan.left_risk
            tried = sum(f[3] == side for f in nearby)
            return tried * 2 + (risk if scan.valid else 0) - (0.18 if side * self.lateral > 0 else 0)

        for side in sorted((1, -1), key=score):
            for angle in angles:
                bend = self.project(pos, heading + side*angle, reach)
                crest = self.project(bend, heading, 12)
                if not all(0 < v < 100 for v in (*bend, *crest)):
                    continue
                if any(grid.is_blocked(grid.to_cell(*p)) for p in (bend, crest)):
                    continue
                if grid.line_has_obstacle(*pos, *bend) or grid.line_has_obstacle(*bend, *crest):
                    continue
                self.points = [bend, crest]
                self.side = side
                self.angle = int(angle)
                self.failures.append((*pos, heading, side, now))
                self.leg_best = math.inf
                self.leg_at = now
                return True
        return False

    def steer(self, pos, now):
        while self.points:
            d = dist_yards(*pos, *self.points[0], self.aspect)
            if d <= 3.2:
                self.points.pop(0)
                self.leg_best = math.inf
                self.leg_at = now
                continue
            if d < self.leg_best - 1.5:
                self.leg_best, self.leg_at = d, now
            if now - self.leg_at > 3.5:
                self.cancel()
                self.resume_after = now + 2.0
                return None
            return bearing_yards_deg(*pos, *self.points[0], self.aspect)
        return None

    def summary(self):
        return dict(motion=self.kind, forward_yd=round(self.forward, 2), lateral_yd=round(self.lateral, 2),
                    sample_s=round(self.seconds, 2), via=self.points[:], side=self.side if self.points else None)
