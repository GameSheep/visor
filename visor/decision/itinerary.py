"""Bounded mission planning from observed transitions and explicit progress signals."""

import time
from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from itertools import count


def valid_point(p):
    return (
        isinstance(p, (list, tuple))
        and len(p) == 2
        and all(type(x) in (float, int) and 0 < x < 100 for x in p)
    )


@dataclass
class Gate:
    source: int
    target: int
    exit: tuple
    aim: tuple
    entry: tuple
    wins: int = 1
    misses: int = 0

    @property
    def reliability(self):
        return (self.wins + 1) / (self.wins + self.misses + 2)

    @property
    def key(self):
        return self.source, self.target, self.exit


@dataclass
class Leg:
    gate: Gate
    owner: tuple
    best: float
    since: float
    last: float


class Itinerary:
    """One-way crossings. The approach and landing belong to different coordinate spaces."""

    LIMIT = 96

    def __init__(self):
        self.gates = []
        self.receivers = {}
        self.cool = {}
        self.interrupt()

    def interrupt(self):
        self.previous = self.candidate = self.leg = self.expected = None
        self.destination = None

    def remember(self, gate, distance):
        for old in self.gates:
            if (
                old.source == gate.source
                and old.target == gate.target
                and distance(old.source, old.exit, gate.exit) < 8
                and distance(old.target, old.entry, gate.entry) < 12
            ):
                old.wins = min(20, old.wins + 1)
                old.misses = max(0, old.misses - 1)
                self.cool.pop(old.key, None)
                return old
        self.gates.append(gate)
        if len(self.gates) > self.LIMIT:
            old = self.gates.pop(0)
            self.cool.pop(old.key, None)
        return gate

    def observe(self, zone, pos, now, walking, distance):
        # A plausible stride before the boundary and a stable landing after it.
        prev = self.previous
        self.previous = (zone, pos, now, None)
        pending, self.candidate = self.candidate, None
        expected, self.expected = self.expected, None
        if not prev or not 0 < now - prev[2] <= 1:
            if self.leg and self.leg.gate.source != zone:
                self.leg = None
            return
        origin, before, at, aim = prev
        if origin != zone:
            if walking and aim:
                self.candidate = Gate(origin, zone, before, aim, pos)
                if (
                    self.leg
                    and self.leg.gate.source == origin
                    and distance(origin, before, self.leg.gate.exit) < 8
                ):
                    self.expected = self.leg.gate
            self.leg = None
            return
        stride = distance(zone, before, pos)
        if stride > 10 * (now - at) + 1.6:
            return
        if walking and stride >= 0.6:
            # Aim slightly past the last observed position so arrival does not
            # stop the character just short of the border.
            beyond = tuple(
                max(0.001, min(99.999, b + 6 * (b - a) / stride)) for a, b in zip(before, pos)
            )
            self.previous = (zone, pos, now, beyond)
        if pending and pending.target == zone:
            if expected and expected.target != zone and expected.source != expected.target:
                self.penalize(expected, now)
            return self.remember(pending, distance)

    def choose(self, zone, pos, goals, now, distance, risk, pressure=0):
        """Dijkstra over arrival gates, retaining different entrances to the same zone."""
        graph = {}
        for i, g in enumerate(self.gates):
            if now >= self.cool.get(g.key, 0):
                hazard = max(risk(g.source, g.exit), risk(g.target, g.entry))
                if hazard < 0.8:
                    graph.setdefault(g.source, []).append((i, g, hazard))
        serial = count()
        queue = [(0, next(serial), zone, pos, None, -1)]
        best = {}
        answer = None
        ceiling = float("inf")
        while queue:
            cost, _, area, here, first, index = heappop(queue)
            if cost >= ceiling or cost > best.get(index, 0):
                continue
            if area in goals:
                total = cost + distance(area, here, goals[area])
                if total < ceiling:
                    ceiling = total
                    answer = (first, area, total)
                continue
            for i, g, hazard in graph.get(area, ()):
                if g.target == zone:
                    continue
                expense = distance(area, here, g.exit) + 12
                score = (
                    cost + expense / g.reliability + (1 + pressure) * (80 * hazard + 35 * g.misses)
                )
                if score < best.get(i, float("inf")):
                    best[i] = score
                    heappush(queue, (score, next(serial), g.target, g.entry, first or g, i))
        return answer

    def stalled(self, now, distance):
        leg = self.leg
        if now - leg.last > 2 or distance <= leg.best - 2:
            leg.since = now
            leg.best = distance
        leg.last = now
        if now - leg.since < 16:
            return False
        self.penalize(leg.gate, now)
        self.leg = None
        return True

    def penalize(self, gate, now):
        gate.misses = min(12, gate.misses + 1)
        if gate.source != gate.target:
            self.cool[gate.key] = now + min(300, 45 * gate.misses)
        else:
            self.destination = None

    def dump(self):
        return {"gates": [asdict(g) for g in self.gates], "receivers": list(self.receivers.items())}

    def restore(self, data):
        if not isinstance(data, dict):
            return
        rows = data.get("gates")
        for row in rows[-self.LIMIT :] if isinstance(rows, list) else ():
            try:
                g = Gate(**row)
                if (
                    all(type(v) is int and 0 < v <= 65535 for v in (g.source, g.target))
                    and g.source != g.target
                    and all(valid_point(v) for v in (g.exit, g.aim, g.entry))
                    and type(g.wins) is int
                    and 1 <= g.wins <= 20
                    and type(g.misses) is int
                    and 0 <= g.misses <= 12
                ):
                    g.exit, g.entry, g.aim = tuple(g.exit), tuple(g.entry), tuple(g.aim)
                    self.gates.append(g)
            except (TypeError, ValueError):
                continue
        self.gates = self.gates[-self.LIMIT :]
        rows = data.get("receivers")
        for row in rows[-32:] if isinstance(rows, list) else ():
            try:
                code, (zone, pos, stamp) = row
                if (
                    type(code) is int
                    and 0 < code <= 255
                    and type(zone) is int
                    and 0 < zone <= 65535
                    and valid_point(pos)
                    and 0 <= time.time() - stamp < 604800
                ):
                    self.receivers[code] = (zone, tuple(pos), stamp)
            except (TypeError, ValueError):
                continue


@dataclass(frozen=True)
class WorkOrder:
    owner: tuple
    steps: tuple

    @classmethod
    def build(
        cls,
        key,
        stage,
        kind,
        remaining,
        delivery,
        verifying,
        contact,
        submitted=False,
        dialog=False,
    ):
        # Only schedule the visible stage. A zero count cannot predict which
        # objective follows it or prove that a reward was granted.
        if delivery:
            steps = ("locate_receiver", "handoff", "reward")
            return cls(
                ("delivery", delivery), steps[2:] if submitted else steps[1:] if dialog else steps
            )
        if not key or remaining is None or kind is None:
            return None
        owner = ("task", key, bool(stage), bool(kind))
        if not remaining:
            return cls(owner, ("refresh",))
        if verifying:
            return cls(owner, ("verify", "refresh"))
        action = "fight" if kind else "interact"
        return cls(owner, (() if contact else ("locate",)) + (action, "verify", "refresh"))
