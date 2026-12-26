"""Short-lived screen tracks and flat-ground approach estimates for the leveling camera."""
from dataclasses import dataclass
from math import atan, degrees, hypot, isfinite, radians, tan

from .lamp_state import detect_enemy_nameplates
from .vision import candidates, detect_floating_names


@dataclass(frozen=True)
class CameraModel:
    # Normalized screen Y of the horizon and of a mob marker at melee range.
    # Defaults are estimates for the setup view. Fit these to the same marker and camera.
    horizon: float = 0.20
    melee_y: float = 0.60
    melee_yards: float = 5.0
    run_yards_s: float = 7.0
    horizontal_fov: float = 90.0
    turn_deg_s: float = 180.0

    def __post_init__(self):
        if not all(isfinite(v) for v in vars(self).values()) or not (
            0 <= self.horizon < self.melee_y <= 1 and 0 < self.horizontal_fov < 180
            and min(self.melee_yards, self.run_yards_s, self.turn_deg_s) > 0
        ):
            raise ValueError("Invalid pursuit camera calibration")

    @classmethod
    def from_measurements(cls, *, near_y, near_yards, far_y, far_yards, **params):
        """Two centered markers, same camera and mob size; y is a fraction of height."""
        if not (0 < far_y < near_y <= 1 and 0 < near_yards < far_yards):
            raise ValueError("Expected centered near/far marker heights and increasing distances")
        horizon = (far_yards * far_y - near_yards * near_y) / (far_yards - near_yards)
        scale = near_yards * (near_y - horizon)
        return cls(horizon=horizon, melee_y=horizon + scale / params.get("melee_yards", 5),
                   **params)

    def estimate(self, x, y, width, height):
        lateral = (2 * x / width - 1) * tan(radians(self.horizontal_fov / 2))
        bearing = degrees(atan(lateral))
        depth = y / height - self.horizon
        if depth <= 0.01:
            return bearing, None, None
        yards = self.melee_yards * (self.melee_y - self.horizon) / depth * hypot(1, lateral)
        return bearing, yards, max(0, yards - self.melee_yards) / self.run_yards_s


@dataclass(frozen=True)
class Mob:
    id: int
    x: int
    y: int
    bearing: float
    yards: float | None
    eta: float | None


class MobScan:
    def __init__(self, camera):
        self.camera = camera
        self.visible = []
        self.last_time = float("-inf")
        self.next_id = 1
        self.shape = None
        self.expected_turn = 0.0

    def update(self, frame, now):
        if self.last_time == now:
            return self.visible
        h, w = frame.shape[:2]
        points = [(x, y + round(h * .036)) for x, y, _, _ in detect_enemy_nameplates(frame)]
        markers = [item for item in candidates(frame) if item[0] == "enemy"]
        # Centered red UIErrorsFrame text (e.g. out-of-range warnings) has the
        # same stroke color as hostile names. Keep solid plates in this region.
        markers.extend((kind, x, y) for kind, x, y in detect_floating_names(frame)
                       if not (.38*w <= x <= .62*w and .17*h <= y <= .27*h))
        for _, x, y in markers:
            # Match the nameplate detector's exclusion for the quest/threat panels.
            if x > .62*w and y > .54*h:
                continue
            if not any(abs(x - px) < .024*w and abs(y - py) < .05*h for px, py in points):
                points.append((x, y))
        matches = {}
        used = set()
        if now - self.last_time <= 1.5 and self.shape == (h, w):
            # Under a camera turn a stationary mob shifts horizontally. Predict that
            # shift before associating all detections one-to-one.
            focal = w / (2 * tan(radians(self.camera.horizontal_fov / 2)))
            predicted = [(m, w / 2 + focal * tan(radians(m.bearing - self.expected_turn)))
                         for m in self.visible if abs(m.bearing - self.expected_turn) < 89]
            pairs = sorted((hypot((x - px) / w, (y - m.y) / h), i, m.id)
                           for i, (x, y) in enumerate(points) for m, px in predicted)
            for distance, i, ident in pairs:
                if distance > .15:
                    break
                if i not in matches and ident not in used:
                    matches[i] = ident
                    used.add(ident)
        self.expected_turn = 0.0
        self.visible = []
        for i, (x, y) in enumerate(points):
            ident = matches.get(i)
            if ident is None:
                ident = self.next_id
                self.next_id += 1
            self.visible.append(Mob(ident, x, y, *self.camera.estimate(x, y, w, h)))
        self.shape = (h, w)
        self.last_time = now
        return self.visible
