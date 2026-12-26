"""Waypoint following using successive fixes when no compass heading is available."""

import math
from dataclasses import dataclass


@dataclass
class TrailFollower:
    points: list
    index: int = 0
    previous: tuple | None = None
    stalled: int = 0
    crossing_steps: int = 0

    def advance(self, fix):
        if fix is None:
            return "wait"
        zone, x, y = fix
        while self.index < len(self.points):
            expected, gx, gy = self.points[self.index]
            if expected != zone:
                if (
                    self.index
                    and self.points[self.index - 1][0] == zone
                    and self.crossing_steps < 4
                ):
                    # Only continue from the recorded exit, in the arrival direction.
                    _, ex, ey = self.points[self.index - 1]
                    if math.hypot(1.5 * (x - ex), y - ey) <= 12:
                        self.crossing_steps += 1
                        self.previous = None
                        return "UP"
                return "wrong_map"
            self.crossing_steps = 0
            if math.hypot(1.5 * (gx - x), gy - y) > 3:
                break
            self.index += 1
        else:
            return "done"
        if self.previous is None:
            self.previous = (x, y)
            return "UP"
        ox, oy = self.previous
        dx, dy = 1.5 * (x - ox), y - oy
        self.previous = (x, y)
        if math.hypot(dx, dy) < 1:
            self.stalled += 1
            return "stuck" if self.stalled >= 4 else "UP"
        self.stalled = 0
        current = math.atan2(dy, dx)
        desired = math.atan2(gy - y, 1.5 * (gx - x))
        angle = math.atan2(math.sin(desired - current), math.cos(desired - current))
        if abs(angle) < 0.42:
            return "UP"
        self.previous = None  # next movement supplies a fresh bearing after the turn
        return "RIGHT" if angle > 0 else "LEFT"
