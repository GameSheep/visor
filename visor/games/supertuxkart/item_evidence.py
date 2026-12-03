"""Screen evidence for mapped item encounters, sampled outside the driving policy."""
from __future__ import annotations

import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ...atomic import atomic_write_json


def energy_fill(hsv):
    # Locate the white rank digit at the centre of the standard speedometer.
    roi = hsv[193:223, 272:305]
    white = cv2.inRange(roi, (0, 0, 208), (179, 48, 255))
    _, _, boxes, centres = cv2.connectedComponentsWithStats(white)
    digits = [(cx+272, cy+193) for (_, _, w, h, area), (cx, cy) in zip(boxes[1:], centres[1:])
              if 2 <= w <= 13 and 5 <= h <= 16 and area >= 10]
    if not digits:
        return None
    x, y = min(digits, key=lambda xy: math.hypot(xy[0]-287, xy[1]-207))
    # The blue energy segments start at bottom-left and fill towards top-right.
    angles = np.radians(np.linspace(113, -12, 40))
    radius = np.array([0.65, 0.70, 0.75])[:, None]
    xs = np.rint(x + radius*(320-x)*np.cos(angles)).astype(int)
    ys = np.rint(y + radius*(240-y)*np.sin(angles)).astype(int)
    colors = hsv[ys, xs]
    lit = ((colors[:,:,0] >= 95) & (colors[:,:,0] <= 110) &
           (colors[:,:,1] >= 150) & (colors[:,:,2] >= 98)).sum(axis=0) >= 2
    # Segment borders are dark. An isolated blue patch further along is scenery.
    gaps = np.flatnonzero(~lit[:-2] & ~lit[1:-1] & ~lit[2:])
    end = int(gaps[0]) if gaps.size else len(lit)
    return float(np.sum(lit[:end])) / len(lit)


def visible_objects(hsv, banana):
    # Compact colored silhouettes in the driving lane, above the kart body.
    roi = hsv[86:125, 115:206]
    low, high = ((14, 105, 65), (38, 255, 255)) if banana else ((82, 110, 85), (126, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(cv2.inRange(roi, low, high))
    return [(float(cx+115), float(cy+86)) for (x,y,w,h,a), (cx,cy) in zip(stats[1:], centers[1:])
            if 4 <= a <= 190 and 2 <= w <= 22 and 2 <= h <= 20 and x > 0 and y > 0
            and x+w < roi.shape[1] and y+h < roi.shape[0]]


@dataclass
class Encounter:
    tag: str
    station: float
    start: float
    samples: list = field(default_factory=list)
    crossed: float | None = None
    min_lateral: float = math.inf
    ambiguous: bool = False

    def outcome(self):
        pre = [s for s in self.samples if s[1] >= 0]
        post = [s for s in self.samples if s[1] < 0]
        if not pre or len(post) < 2 or not math.isfinite(self.min_lateral):
            return "incomplete"
        if self.min_lateral > 1.5:
            return "passed_wide"
        if self.ambiguous or self.min_lateral > 0.95:
            return "uncertain"
        seen = [s for s in pre if s[2] is not None]
        approached = any(0 < b[0]-a[0] <= .32 and pre[-1][0]-b[0] <= .35 and abs(a[2][0]-b[2][0]) <= 12
                         and 0 <= b[2][1]-a[2][1] <= 16 and b[1] <= 8
                         for a,b in zip(seen, seen[1:]))
        if not approached or any(s[2] is not None for s in post[-2:]):
            return "uncertain"
        if self.tag == "banana":
            # Movement alone cannot distinguish a peel from a wall collision.
            clean = all(s[6] for s in self.samples)
            if clean and min(s[4] for s in post) < pre[-1][4]-1.5 and max(s[5] for s in post) > pre[-1][5]+22:
                return "probable_banana_hit"
        else:
            before = [s[3] for s in pre if s[3] is not None]
            after = [s[3] for s in post[-2:]]
            if len(before) >= 2 and None not in after and min(after) >= np.median(before[:2])+.05:
                return "pickup_evidence"
        return "uncertain"


class ItemEncounterAudit:
    def __init__(self, directory: Path, round_index: int):
        self.directory = directory
        self.round_index = round_index
        self.active = {}
        self.done = set()
        self.events = []
        self.last_sample = -math.inf
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.writes = []

    def interrupt(self):
        for event in self.active.values():
            self._finish(event, "incomplete")
        self.active.clear()
        self.done.clear()

    def _finish(self, event, status):
        samples = event.samples
        filename = f"items_r{self.round_index}_{len(self.events)+1:03d}.jpg"
        frames = [s[-1] for s in samples]
        indices = np.linspace(0, len(frames)-1, min(6, len(frames)), dtype=int)
        selected = [frames[i] for i in indices]
        def write_strip():
            return cv2.imwrite(str(self.directory/filename), np.hstack(selected))

        self.writes.append(self.writer.submit(write_strip))
        self.events.append(dict(tag=event.tag, station_m=round(event.station, 1), status=status,
                                min_lateral_m=round(event.min_lateral, 2) if math.isfinite(event.min_lateral) else None,
                                samples=[s[:-1] for s in samples], image=filename))
        if status == "pickup_evidence":
            pre = [s[3] for s in samples if s[1] >= 0 and s[3] is not None]
            post = [s[3] for s in samples if s[1] < 0 and s[3] is not None]
            self.events[-1]["energy_gain"] = round(float(min(post[-2:]) - np.median(pre[:2])), 3)

    def observe(self, now, frame, route, progress, lateral, speed, yaw, clean):
        if now-self.last_sample < .10:
            return []
        self.last_sample = now
        nearby = {}
        for idx, station, lat, tag in route.scene_items:
            if tag not in ("banana", "small-nitro", "big-nitro"):
                continue
            key = (idx, station, lat, tag)
            ds = (station-progress+route.total_length_m/2) % route.total_length_m-route.total_length_m/2
            if -18 <= ds <= 16 or (key in self.active and self.active[key].crossed is not None):
                nearby[key] = (float(ds), float(abs(lateral-lat)*route.widths[idx]))
        self.done.intersection_update(nearby)
        if not nearby and not self.active:
            return []
        thumb = cv2.resize(frame, (320,240), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        fill = energy_fill(hsv)
        boxes = {b:visible_objects(hsv,b) for b in {k[3]=="banana" for k in nearby}}
        first = len(self.events)
        for key,(ds,lat_m) in nearby.items():
            idx, station, lat, tag = key
            if key not in self.active:
                if key in self.done or ds <= 0:
                    continue
                self.active[key] = Encounter(tag, station, now)
            event = self.active[key]
            if abs(ds) <= 3:
                event.min_lateral = min(event.min_lateral, lat_m)
                event.ambiguous |= any(k != key and abs(d) <= 3 and l <= 1.5 for k,(d,l) in nearby.items())
            if ds <= 0 and event.crossed is None:
                event.crossed = now
            obj = min(boxes[tag=="banana"], key=lambda xy: abs(xy[0]-160), default=None)
            if obj and abs(obj[0]-160) > 16:
                obj = None
            event.samples.append((round(now,3),round(ds,2),obj,fill,round(speed,2),round(yaw,1),bool(clean),thumb))
            if event.crossed is not None and now-event.crossed >= .55:
                self._finish(event,event.outcome())
                self.done.add(key)
                del self.active[key]
            elif now-event.start >= 3.5:
                self._finish(event,"incomplete")
                self.done.add(key)
                del self.active[key]
        for key in list(self.active):
            if key not in nearby:
                self._finish(self.active.pop(key),"incomplete")
        return self.events[first:]

    def save(self):
        self.interrupt()
        self.writer.shutdown(wait=True)
        for event, job in zip(self.events, self.writes):
            try:
                if not job.result():
                    event["image"] = None
            except (cv2.error, OSError):
                event["image"] = None
        counts = dict(Counter(e["status"] for e in self.events))
        by_type = {}
        for event in self.events:
            by_type.setdefault(event["tag"], Counter())[event["status"]] += 1
        atomic_write_json(self.directory/f"items_r{self.round_index}.json",
                          {"counts":counts, "by_type":by_type, "sample_fields":["time_s","distance_m","object_xy","energy_fill","speed","abs_yaw_deg","clean_motion"], "events":self.events})
        return counts
