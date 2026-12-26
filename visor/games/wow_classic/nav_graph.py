"""WoW 1.12 route recording and compatibility with the original map files."""

from __future__ import annotations

import math
from pathlib import Path

from ..route_graph import NavGraph as GameNavGraph, NavNode


class NavGraph(GameNavGraph):
    def __init__(self, zone_hash=0, *, game="wow", client_version="1.12"):
        super().__init__(zone_hash, game=game, client_version=client_version)

    @staticmethod
    def coordinate(value):
        return round(GameNavGraph.coordinate(value), 2)

    @classmethod
    def load(cls, path: Path | str) -> NavGraph:
        return super().load(path, game="wow", client_version="1.12")


class NavGraphRecorder:
    """Records a dense walkable NavGraph while the player walks normally in-game.

    - Samples a new node every `step_dist` map units (~10-12 yards at 0.35).
    - Auto-stitches intersections/loops when passing within `merge_dist` of an existing node.
    - Never creates edges across teleports/jumps > `max_edge_dist`.
    """

    def __init__(
        self,
        graph: NavGraph | None = None,
        *,
        step_dist: float = 0.35,
        merge_dist: float = 0.28,
        max_edge_dist: float = 1.6,
    ) -> None:
        self.graph = graph if graph is not None else NavGraph()
        self.step_dist = step_dist
        self.merge_dist = merge_dist
        self.max_edge_dist = max_edge_dist
        self.current_kind = "road"
        self.min_lvl = 1
        self.max_lvl = 10
        self.last_node_id: int | None = None
        self.npc_counter = sum(1 for n in self.graph.nodes.values() if n.kind == "npc")

    def set_mode(self, kind: str, *, min_lvl: int | None = None, max_lvl: int | None = None) -> None:
        self.current_kind = kind
        if min_lvl is not None:
            self.min_lvl = min_lvl
        if max_lvl is not None:
            self.max_lvl = max_lvl

    def mark_npc(self, x: float, y: float, zone_hash: int = 0, tag: str = "") -> NavNode:
        if zone_hash and self.graph.zone_hash == 0:
            self.graph.zone_hash = zone_hash
        self.npc_counter += 1
        label = tag or f"npc_{self.npc_counter}"
        node = self.graph.add_node(
            x, y, kind="npc", tag=label, min_lvl=self.min_lvl, max_lvl=self.max_lvl
        )
        if self.last_node_id is not None:
            prev = self.graph.nodes[self.last_node_id]
            if math.hypot(prev.x - x, prev.y - y) <= self.max_edge_dist:
                self.graph.add_edge(self.last_node_id, node.id)
        self.last_node_id = node.id
        return node

    def feed(self, x: float, y: float, zone_hash: int = 0) -> NavNode | None:
        """Consume a live (x, y) sample. Returns newly added/stitched node if graph updated."""
        if x <= 0 and y <= 0:
            return None
        if zone_hash:
            if self.graph.zone_hash == 0:
                self.graph.zone_hash = zone_hash
            elif self.graph.zone_hash != zone_hash:
                # Different zone: break edge continuity
                self.last_node_id = None
                return None

        if self.last_node_id is None:
            near = self.graph.nearest_node(x, y)
            if near is not None and math.hypot(near.x - x, near.y - y) <= self.merge_dist:
                self.last_node_id = near.id
                return None
            node = self.graph.add_node(
                x, y, kind=self.current_kind, min_lvl=self.min_lvl, max_lvl=self.max_lvl
            )
            self.last_node_id = node.id
            return node

        prev = self.graph.nodes[self.last_node_id]
        moved = math.hypot(x - prev.x, y - prev.y)
        if moved < self.step_dist:
            return None

        # Detect teleport / hearth / graveyard respawn -> break edge
        if moved > self.max_edge_dist:
            near = self.graph.nearest_node(x, y)
            if near is not None and math.hypot(near.x - x, near.y - y) <= self.merge_dist:
                self.last_node_id = near.id
                return None
            node = self.graph.add_node(
                x, y, kind=self.current_kind, min_lvl=self.min_lvl, max_lvl=self.max_lvl
            )
            self.last_node_id = node.id
            return node

        # Stitch onto an existing nearby intersection/loop node if close
        near = self.graph.nearest_node(x, y)
        if (
            near is not None
            and near.id != self.last_node_id
            and math.hypot(near.x - x, near.y - y) <= self.merge_dist
        ):
            self.graph.add_edge(self.last_node_id, near.id)
            if self.current_kind == "grind" and near.kind == "road":
                near.kind = "grind"
                near.min_lvl = self.min_lvl
                near.max_lvl = self.max_lvl
            self.last_node_id = near.id
            return near

        node = self.graph.add_node(
            x, y, kind=self.current_kind, min_lvl=self.min_lvl, max_lvl=self.max_lvl
        )
        self.graph.add_edge(self.last_node_id, node.id)
        self.last_node_id = node.id
        return node
