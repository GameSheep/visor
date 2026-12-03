"""Observed corner speeds keyed by normalized bend severity and usable road width."""
import math
from pathlib import Path

import numpy as np

from ...atomic import atomic_write_json, file_lock, load_json_tolerant


class CornerSpeeds:
    def __init__(self, path: Path):
        self.path = path
        self.cells = load_json_tolerant(path, {}) or {}
        self.samples = []
        self.last_sample = -math.inf
        self.blocked_until = -math.inf
        self.matches = 0

    @staticmethod
    def geometry(p, curvature):
        scale = max(0.5, p.map_scale_ratio)
        return curvature * scale, p.map_route_halfwidth_px / scale

    def observe(self, p, now, *, incident=False):
        if (incident or p.map_teleported or p.map_wrong_way or p.map_off_track_px > 0.2
                or p.map_banana_near or p.obstacle_passage or abs(p.map_predicted_edge_ratio) > 0.85):
            if self.samples and self.samples[-1][0] >= now - 1.2:
                self.samples = [item for item in self.samples if item[0] < now - 1.2]
            self.blocked_until = now + 1.0
            return
        if (not p.map_route_valid or not p.map_valid or p.map_route_gated or p.road_view_invalid
                or now < self.blocked_until or now - self.last_sample < 0.22 or p.map_step_progress <= 0):
            return
        bend, width = self.geometry(p, p.map_bend_now)
        speed = p.map_speed_px / max(0.5, p.map_scale_ratio)
        if 0.25 <= bend <= 18 and width > 0 and 2.5 < speed < 16 and abs(p.map_route_grade) < 0.15:
            self.samples.append((now, f"{round(bend * 2)},{round(width * 2)}", speed))
            self.last_sample = now

    def save_verified(self):
        if not self.samples:
            return
        with file_lock(self.path.with_suffix(".lock")):
            cells = load_json_tolerant(self.path, {}) or {}
            for _, key, speed in self.samples:
                speeds = cells.setdefault(key, [])
                speeds.append(round(speed, 2))
                del speeds[:-64]
            atomic_write_json(self.path, cells)
            self.cells = cells

    def limit(self, p, default):
        if not self.cells or abs(p.map_route_grade) >= 0.15 or p.map_banana_near:
            return default
        bend, width = self.geometry(p, p.map_bend_ahead)
        if bend < 0.25 or width <= 0:
            return default
        nearby = []
        for b in range(max(0, round(bend * 2) - 1), round(bend * 2) + 2):
            for w in range(max(1, round(width * 2) - 1), round(width * 2) + 2):
                if abs(w / 2 - width) <= max(0.35, width * 0.25):
                    nearby.extend(self.cells.get(f"{b},{w}", ()))
        if len(nearby) < 4:
            return default
        # The existing braking envelope converts this apex speed to an entry speed using distance.
        cap = min(default, max(default * 0.78, float(np.percentile(nearby, 65))))
        self.matches += int(cap < default - 0.01)
        return cap
