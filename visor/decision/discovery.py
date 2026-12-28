"""Sparse, observation-only exploration and delayed validation of local goals."""

import time
from collections import deque
from dataclasses import dataclass


class TrailMap:
    """Only recorded crossings connect known cells. Frontiers are proposals, not facts."""

    LIMIT = 1024
    DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def __init__(self):
        self.edges = {}
        self.last = None

    def observe(self, area, cell, now, moving, *, position=None, distance=None):
        previous = self.last
        self.last = (area, cell, now, position) if cell is not None else None
        if not moving or cell is None or not previous:
            return
        zone, origin, at, before = previous
        if zone != area or not 0 < now - at <= 1 or origin == cell:
            return
        if max(abs(a - b) for a, b in zip(origin, cell)) != 1:
            return
        if (
            distance
            and before
            and position
            and distance(*before, *position) > 10 * (now - at) + 1.6
        ):
            return
        edge = area, origin, cell
        self.edges.pop(edge, None)
        self.edges[edge] = None
        if len(self.edges) > self.LIMIT:
            self.edges.pop(next(iter(self.edges)))

    def frontier(self, area, start, visited, clear, eligible):
        """Bounded search over known directed edges, then a short unvisited ray."""
        graph = {}
        for zone, a, b in self.edges:
            if zone == area:
                graph.setdefault(a, []).append(b)
        if start not in graph and not any(start in destinations for destinations in graph.values()):
            return None
        queue = deque([(start, 0)])
        seen = {start}
        candidates = {}
        while queue and len(seen) <= 64:
            origin, depth = queue.popleft()
            for dest in graph.get(origin, ()):
                if dest not in seen and clear(origin, dest):
                    seen.add(dest)
                    queue.append((dest, depth + 1))
            for dx, dy in self.DIRECTIONS:
                prev = origin
                novelty = 0
                for i in range(1, 6):
                    point = origin[0] + i * dx, origin[1] + i * dy
                    if not clear(prev, point):
                        break
                    novelty += int(point not in visited)
                    prev = point
                    if i >= 3 and novelty >= 3 and point not in visited:
                        candidates[point] = max(candidates.get(point, -100), novelty * 4 - depth)
        # Expensive map checks are only needed for the best distinct candidates.
        ranked = sorted(candidates, key=lambda p: (candidates[p], p), reverse=True)
        return next((p for p in ranked[:32] if eligible(p)), None)


@dataclass
class Trial:
    task: str
    kind: str
    position: tuple
    remaining: int
    started: float
    sample: int | None
    point: tuple | None = None
    drop: int | None = None


class Discovery:
    """Learn a place and an interaction class, never a permission to execute."""

    LIMIT = 96

    def __init__(self):
        self.trail = TrailMap()
        self.skills = {}
        self.minimum = {}
        self.failures = {}
        self.interrupt()

    def interrupt(self):
        self.trail.last = None
        self.pending = None
        self.previous = None

    def propose(self, task, kind, pos, remaining, now, sample, point=None):
        if self.pending is None and remaining > 0:
            self.pending = Trial(task, kind, pos, remaining, now, sample, point)
            return True
        return False

    def observe(self, task, pos, remaining, now, sample, distance):
        trial = self.pending
        prev = self.previous
        self.previous = task, now
        best = self.minimum.get(
            task, trial.remaining if trial and trial.task == task else remaining
        )
        if not trial or sample is None or sample != trial.sample:
            self.minimum[task] = min(best, remaining)
            if len(self.minimum) > self.LIMIT:
                self.minimum.pop(next(iter(self.minimum)))
        if not trial:
            return None
        if (
            trial.task != task
            or prev
            and (prev[0] != task or not 0 < now - prev[1] <= 3)
            or distance(*trial.position, *pos) > 12
            or remaining > trial.remaining
        ):
            self.pending = None
            return "interrupted"
        if now - trial.started > 6:
            self.pending = None
            skill = self.recall(task)
            if (
                skill
                and skill[0] == trial.kind
                and distance(*skill[1], *pos) < 6
                and (sample is None or sample != trial.sample)
            ):
                self.failures[task] = self.failures.get(task, 0) + 1
                if self.failures[task] >= 2:
                    self.skills.pop(task)
                    self.failures.pop(task)
                    return "retired"
            return "unconfirmed"
        if sample is not None and sample == trial.sample:
            return None
        if trial.drop is None:
            if remaining < min(best, trial.remaining):
                trial.drop, trial.sample = remaining, sample
            return None
        self.pending = None
        if remaining > trial.drop:
            return "reverted"
        self.skills.pop(task, None)
        self.failures.pop(task, None)
        self.skills[task] = (trial.kind, trial.position, trial.point, time.time())
        if len(self.skills) > self.LIMIT:
            oldest = next(iter(self.skills))
            self.skills.pop(oldest)
            self.failures.pop(oldest, None)
        return "verified"

    def recall(self, task):
        skill = self.skills.get(task)
        if skill and 0 <= time.time() - skill[3] < 7 * 86400:
            return skill

    def dump(self):
        return {"edges": list(self.trail.edges), "skills": list(self.skills.items())}

    def restore(self, data):
        if not isinstance(data, dict):
            return
        for row in data["edges"][-TrailMap.LIMIT :] if isinstance(data.get("edges"), list) else ():
            try:
                area, a, b = row
                if (
                    isinstance(area, str)
                    and len(a) == len(b) == 2
                    and all(type(v) is int and 0 <= v < 100000 for v in (*a, *b))
                    and max(abs(x - y) for x, y in zip(a, b)) == 1
                ):
                    self.trail.edges[area, tuple(a), tuple(b)] = None
            except (TypeError, ValueError):
                continue
        for row in data["skills"][-self.LIMIT :] if isinstance(data.get("skills"), list) else ():
            try:
                task, (kind, pos, point, stamp) = row
                if (
                    isinstance(task, str)
                    and kind in ("enemy", "object", "loot")
                    and len(pos) == 2
                    and all(0 < v < 100 for v in pos)
                    and (point is None or len(point) == 2 and all(0.2 <= v <= 0.8 for v in point))
                    and 0 <= time.time() - stamp < 7 * 86400
                ):
                    self.skills[task] = kind, tuple(pos), tuple(point) if point else None, stamp
            except (TypeError, ValueError):
                continue
