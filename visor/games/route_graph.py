"""Route planning over an adapter's directed edges. Costs and node IDs belong to the adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import heapq
import itertools
import math
from collections.abc import Callable, Hashable, Iterable
from typing import TypeVar

Node = TypeVar("Node", bound=Hashable)


def shortest_route(start: Node, goal: Node, neighbors: Callable[[Node], Iterable[tuple[Node, float]]],
                   estimate: Callable[[Node], float] | None = None) -> list[Node]:
    """Dijkstra, or A* when given an admissible estimate, with stable equal-cost ties."""
    sequence = itertools.count()
    queue = [(0.0, next(sequence), 0.0, start)]
    costs = {start: 0.0}
    previous = {}
    while queue:
        _, _, cost, node = heapq.heappop(queue)
        if cost != costs[node]:
            continue
        if node == goal:
            path = [node]
            while node != start:
                node = previous[node]
                path.append(node)
            return path[::-1]
        for target, weight in neighbors(node):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Route edge costs must be finite and non-negative")
            candidate = cost + weight
            if candidate < costs.get(target, math.inf):
                costs[target] = candidate
                previous[target] = node
                priority = candidate + (estimate(target) if estimate else 0)
                heapq.heappush(queue, (priority, next(sequence), candidate, target))
    return []


class RouteProgress:
    """Follow a planned route, requiring arrival evidence for each node.

    An adapter measures distance in its own coordinate system. When an edge stalls,
    return to its observed origin before taking an alternative. Blocks last for this trip.
    """

    def __init__(self, path, plan, *, radius, progress_delta, stall_seconds):
        self.pending = list(path)
        self.destination = path[-1] if path else None
        self.plan = plan
        self.radius = radius
        self.progress_delta = progress_delta
        self.stall_seconds = stall_seconds
        self.blocked = set()
        self.reached = None
        self.best = math.inf
        self.progress_at = None
        self.last_observation = None
        self.unreachable = not self.pending

    def observe(self, distance, now):
        """Return the next node, or None on completion or exhaustion of routes."""
        if self.last_observation is None or now - self.last_observation > self.stall_seconds:
            self.progress_at = now
        self.last_observation = now
        while self.pending:
            target = self.pending[0]
            remaining = distance(target)
            if not math.isfinite(remaining):
                raise ValueError("A route observation requires a finite distance")
            if remaining <= self.radius:
                self.reached = self.pending.pop(0)
                self.best = math.inf
                self.progress_at = now
                continue
            if remaining < self.best - self.progress_delta:
                self.best = remaining
                self.progress_at = now
            if now - self.progress_at < self.stall_seconds:
                return target
            if self.reached is not None and self.reached != target:
                self.blocked.add((self.reached, target))
                self.pending = list(self.plan(self.reached, self.destination, self.blocked))
                self.best = math.inf
                self.progress_at = now
                if self.pending:
                    continue
            self.unreachable = True
            self.pending.clear()
        return None


@dataclass
class NavNode:
    id: int
    x: float
    y: float
    kind: str = "road"  # "road" | "grind" | "npc"
    tag: str = ""
    min_lvl: int = 1
    max_lvl: int = 10

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "kind": self.kind,
            "tag": self.tag,
            "min_lvl": self.min_lvl,
            "max_lvl": self.max_lvl,
        }

    @classmethod
    def from_dict(cls, d: dict) -> NavNode:
        return cls(
            id=int(d["id"]),
            x=float(d["x"]),
            y=float(d["y"]),
            kind=str(d.get("kind", "road")),
            tag=str(d.get("tag", "")),
            min_lvl=int(d.get("min_lvl", 1)),
            max_lvl=int(d.get("max_lvl", 10)),
        )


class NavGraph:
    """Undirected walkable waypoint graph with A* shortest path."""

    def __init__(self, zone_hash: int = 0, *, game: str, client_version: str) -> None:
        self.game = game
        self.client_version = client_version
        self.zone_hash = int(zone_hash)
        self.nodes: dict[int, NavNode] = {}
        self.adj: dict[int, set[int]] = {}
        self._next_id = 0

    @staticmethod
    def coordinate(value):
        coord = float(value)
        if not math.isfinite(coord):
            raise ValueError("A map coordinate must be finite")
        return coord

    def add_node(
        self,
        x: float,
        y: float,
        *,
        kind: str = "road",
        tag: str = "",
        min_lvl: int = 1,
        max_lvl: int = 10,
        node_id: int | None = None,
    ) -> NavNode:
        nid = self._next_id if node_id is None else int(node_id)
        self._next_id = max(self._next_id, nid + 1)
        node = NavNode(
            id=nid,
            x=self.coordinate(x),
            y=self.coordinate(y),
            kind=kind,
            tag=tag,
            min_lvl=min_lvl,
            max_lvl=max_lvl,
        )
        self.nodes[nid] = node
        self.adj.setdefault(nid, set())
        return node

    def add_edge(self, a: int, b: int) -> None:
        if a == b or a not in self.nodes or b not in self.nodes:
            return
        self.adj.setdefault(a, set()).add(b)
        self.adj.setdefault(b, set()).add(a)

    def dist(self, a: int, b: int) -> float:
        na, nb = self.nodes[a], self.nodes[b]
        return math.hypot(na.x - nb.x, na.y - nb.y)

    def nearest_node(
        self,
        x: float,
        y: float,
        *,
        kind: str | None = None,
        avoid_nodes: frozenset[int] | set[int] = frozenset(),
    ) -> NavNode | None:
        best: NavNode | None = None
        best_d = float("inf")
        for node in self.nodes.values():
            if kind is not None and node.kind != kind:
                continue
            if node.id in avoid_nodes:
                continue
            d = math.hypot(node.x - x, node.y - y)
            if d < best_d:
                best_d = d
                best = node
        return best

    def nodes_by_kind(self, kind: str, *, level: int | None = None) -> list[NavNode]:
        out = [n for n in self.nodes.values() if n.kind == kind]
        if level is not None:
            matched = [n for n in out if n.min_lvl <= level <= n.max_lvl]
            if matched:
                out = matched
        out.sort(key=lambda n: n.id)
        return out

    def route_ids(
        self,
        start_id,
        goal_id,
        blocked=frozenset(),
        avoid_nodes: frozenset[int] | set[int] = frozenset(),
    ):
        if start_id not in self.nodes or goal_id not in self.nodes:
            return []
        def neighbors(node):
            return (
                (n, self.dist(node, n))
                for n in sorted(self.adj.get(node, ()))
                if (node, n) not in blocked and (n == goal_id or n not in avoid_nodes)
            )
        return shortest_route(start_id, goal_id, neighbors, lambda n: self.dist(n, goal_id))

    def shortest_path(
        self,
        start_id: int,
        goal_id: int,
        *,
        avoid_nodes: frozenset[int] | set[int] = frozenset(),
    ) -> list[NavNode]:
        return [self.nodes[n] for n in self.route_ids(start_id, goal_id, avoid_nodes=avoid_nodes)]

    def plan_to_node(
        self,
        x: float,
        y: float,
        goal_id: int,
        *,
        avoid_nodes: frozenset[int] | set[int] = frozenset(),
    ) -> list[NavNode]:
        start = self.nearest_node(x, y, avoid_nodes=avoid_nodes) or self.nearest_node(x, y)
        if start is None:
            return []
        path = self.shortest_path(start.id, goal_id, avoid_nodes=avoid_nodes)
        # Skip the entry node if we are already right on top of it and there's a next node
        if len(path) >= 2 and math.hypot(path[0].x - x, path[0].y - y) <= 0.35:
            return path[1:]
        return path

    def plan_to_pos(
        self,
        x: float,
        y: float,
        tx: float,
        ty: float,
        *,
        avoid_nodes: frozenset[int] | set[int] = frozenset(),
    ) -> list[NavNode]:
        goal = self.nearest_node(tx, ty, avoid_nodes=avoid_nodes) or self.nearest_node(tx, ty)
        if goal is None:
            return []
        return self.plan_to_node(x, y, goal.id, avoid_nodes=avoid_nodes)

    def to_dict(self) -> dict:
        edges = sorted(
            [min(a, b), max(a, b)]
            for a, nbs in self.adj.items()
            for b in nbs
            if a < b
        )
        return {
            "version": 1,
            "game": self.game,
            "client_version": self.client_version,
            "zone_hash": self.zone_hash,
            "nodes": [n.to_dict() for _, n in sorted(self.nodes.items())],
            "edges": edges,
        }

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | str, *, game: str, client_version: str) -> NavGraph:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        # Only the historical WoW recorder wrote unscoped version-1 graphs.
        scope = data.get("game"), data.get("client_version")
        if "game" not in data and "client_version" not in data:
            scope = ("wow", "1.12")
        if scope != (game, client_version):
            raise ValueError(f"路网与适配器 {game} {client_version} 不匹配")
        if data.get("version", 1) != 1:
            raise ValueError("不支持的路网文件格式")
        g = cls(zone_hash=int(data.get("zone_hash", 0)), game=game, client_version=client_version)
        for nd in data.get("nodes", []):
            g.add_node(
                nd["x"],
                nd["y"],
                kind=nd.get("kind", "road"),
                tag=nd.get("tag", ""),
                min_lvl=nd.get("min_lvl", 1),
                max_lvl=nd.get("max_lvl", 10),
                node_id=nd["id"],
            )
        for a, b in data.get("edges", []):
            g.add_edge(int(a), int(b))
        return g
