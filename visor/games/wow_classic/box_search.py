"""Equipment search. Only quest counter changes can teach a positive example."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .tirisfal_route import angle_diff_deg, dist_yards


def sample_box(frame, x, y):
    # Before hover, so the tooltip itself cannot become a positive template.
    h, w = frame.shape[:2]
    scale = 360 / h
    small = cv2.resize(frame, (round(w*scale), 360))
    u, v = round(scale*x), round(scale*y)
    patch = small[v-8:v+8, u-8:u+8]
    if patch.shape[:2] != (16, 16):
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return gray.tobytes().hex() if gray.std() >= 7 else None


def visual_matches(frame, sightings):
    """Suggest hover points for partly occluded boxes without a closed contour."""
    templates = list(dict.fromkeys(r["patch"] for r in reversed(sightings) if r.get("patch")))[:4]
    if not templates:
        return []
    h, w = frame.shape[:2]
    scale = 360 / h
    gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (round(w*scale), 360))
    roi = gray[96:278, round(.08*gray.shape[1]):round(.70*gray.shape[1])]
    hits = []
    for data in templates:
        template = np.frombuffer(bytes.fromhex(data), np.uint8).reshape(16, 16)
        for size in (12, 16, 22):
            scores = cv2.matchTemplate(roi, cv2.resize(template, (size, size)), cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            u = round((x + size/2 + round(.08*gray.shape[1])) / scale)
            v = round((y + size/2 + 96) / scale)
            if score >= .72 and not (.44*w < u < .56*w and v > .49*h):
                hits.append((score, u, v))
    return [(x, y) for _, x, y in sorted(hits, reverse=True)]


@dataclass
class Pickup:
    origin: tuple
    facing: float | None
    patch: str | None
    pixel: tuple
    remaining: int | None
    started: float
    anchor: tuple
    last_motion: float
    busy: bool = False

    def observe(self, snap, now):
        if snap.combat or snap.player_dead or snap.player_ghost or snap.drowning:
            return "interrupted"
        if snap.quest_key == 24 and self.remaining is not None and snap.quest_remaining is not None:
            if snap.quest_remaining < self.remaining:
                return "success"
        if snap.has_coords and dist_yards(*self.anchor, snap.x, snap.y) >= 1.6:
            self.anchor = (snap.x, snap.y)
            self.last_motion = now
        if not snap.ready:
            self.busy = True
            self.last_motion = now
        if now-self.started >= 20 or now-self.last_motion >= (2.5 if self.busy else 4):
            return "timeout"
        return "pending"


@dataclass
class BoxSearch:
    pickup: Pickup | None = None
    cooldown: dict = field(default_factory=dict)
    misses: int = 0
    aligned: bool = False
    parked_at: float | None = None
    visits: dict = field(default_factory=dict)

    scanned: list = field(default_factory=list)

    def next_pan(self, pos, facing, now):
        """Use measured bearings. A requested turn is not proof of a new view."""
        if facing is None:
            return None
        self.scanned = [(p, h, t) for p,h,t in self.scanned if now-t < 180][-63:]
        self.scanned.append((pos, facing, now))
        nearby = [h for p,h,_ in self.scanned if dist_yards(*pos, *p) < 6]
        def coverage(turn):
            return min(abs(angle_diff_deg(h, facing + turn)) for h in nearby)
        # Prefer a short turn into an unseen sector over a full reversal.
        choices = [d for d in (75, -75, 110, -110, 150, -150) if coverage(d) >= 55]
        return min(choices, key=lambda d: abs(d) - .45*coverage(d), default=None)

    def choose(self, spots, pos, now):
        available = [i for i, p in enumerate(spots) if self.cooldown.get(p, 0) <= now]
        # Once the first sweep fails, open the perimeter around the confirmed
        # finds. Prefer unvisited viewpoints, then the least recently inspected.
        return min(available, key=lambda i: (self.visits.get(spots[i], -1),
                   dist_yards(*pos, *spots[i])), default=None)

    def finish(self, spot, now, result):
        self.misses = 0 if result == "success" else self.misses + 1
        self.visits[spot] = now
        self.cooldown[spot] = now + (45 if result == "empty" else 90)
        self.aligned = False
        self.parked_at = None
        self.pickup = None

    def remember(self, grid, zone, pos):
        p = self.pickup
        records = grid.box_sightings
        records[:] = [r for r in records if r["zone"] != zone or dist_yards(*r["origin"], *p.origin) > 3]
        records.append(dict(zone=zone, origin=list(p.origin), facing=p.facing,
                            patch=p.patch, pixel=list(p.pixel), collected=list(pos)))
        del records[:-12]
        grid.dirty = True
