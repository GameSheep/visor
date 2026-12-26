"""Online 2D occupancy grid with Repeated Optimistic A* (Freespace Assumption).

Zero memory reads, zero VLM latency (<1ms per replan on J1900 CPU).

How it solves "can't find the doorway -> walk around the building and remember it":
1. Divides the world into square 4-yard cells using exact WorldMapArea.dbc scaling.
2. Every cell the character successfully walks through is marked FREE.
3. Every time pressing W along `heading` stalls (<1.8 yd movement), the cell 3.5 yd
   ahead is marked BLOCKED (a wall/bookshelf/fence/tree).
4. Optimistic A* immediately plans a path around all known BLOCKED cells (preferring
   known FREE cells and adding soft clearance cost next to walls).
5. Against a long wall or inside a 3-sided room, each newly bumped wall cell closes
   off that side so A* naturally traces the building perimeter until it finds the
   open doorway — never ping-ponging back into the same wall, and remembering the
   building permanently for future trips.
"""

from __future__ import annotations

import heapq
import json
import math
import os
from copy import copy
from pathlib import Path
from typing import Any

from .tirisfal_route import (
    TIRISFAL_YARDS_PER_UNIT,
    ZONE_YARDS_PER_UNIT,
    register_zone_scale,
    zone_yards_per_unit,
)

MAX_FREE_PER_ZONE = 8000

_DIRS_8: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, 1.4142),
    (1, -1, 1.4142),
    (-1, 1, 1.4142),
    (-1, -1, 1.4142),
)


class LocalOccupancyGrid:
    """Persistent yard-accurate online obstacle memory + local A* planner."""

    def __init__(
        self,
        *,
        zone_hash: int = 0,
        cell_yards: float = 4.0,
        aspect: tuple[float, float] = TIRISFAL_YARDS_PER_UNIT,
    ) -> None:
        self.zone_hash = int(zone_hash)
        self.cell_yards = float(cell_yards)
        self.aspect = (float(aspect[0]), float(aspect[1]))
        # Per-zone occupancy buckets so crossing into a new zone NEVER poisons prior zones
        # or writes new-zone walls into the old zone's coordinate space!
        self._zones: dict[int, dict[str, Any]] = {}
        self._ensure_zone_bucket(self.zone_hash, aspect=self.aspect)
        self._bind_zone(self.zone_hash)
        self._walk_samples = []
        self._occupied = None
        self.exit_routes = {}
        self.box_sightings = []
        self.passages: dict[str, tuple[float, float]] = {}
        self.extra_meta: dict[str, Any] = {}
        self._seq = 0
        self.dirty = False

    def _ensure_zone_bucket(
        self,
        zone_hash: int,
        *,
        aspect: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        zh = int(zone_hash)
        bucket = self._zones.get(zh)
        if bucket is None:
            asp = aspect if aspect is not None else zone_yards_per_unit(zh)
            bucket = {
                "blocked": {},
                "blocked_edges": {},
                "free": {},
                "protected": set(),
                "aspect": (float(asp[0]), float(asp[1])),
            }
            self._zones[zh] = bucket
        return bucket

    def _bind_zone(self, zone_hash: int) -> None:
        zh = int(zone_hash)
        bucket = self._ensure_zone_bucket(zh)
        self.zone_hash = zh
        self.blocked = bucket["blocked"]
        self.blocked_edges = bucket["blocked_edges"]
        self.free = bucket["free"]
        self.protected = bucket["protected"]
        self.aspect = bucket["aspect"]

    def _sync_active_bucket(self) -> None:
        """Keep the active zone bucket synchronized even if callers reassign dict attributes directly."""
        bucket = self._ensure_zone_bucket(self.zone_hash, aspect=self.aspect)
        bucket["blocked"] = self.blocked
        bucket["blocked_edges"] = self.blocked_edges
        bucket["free"] = self.free
        bucket["protected"] = self.protected
        bucket["aspect"] = (float(self.aspect[0]), float(self.aspect[1]))

    def switch_zone(self, zone_hash: int) -> bool:
        """Switch active occupancy grid to `zone_hash` (O(1) reference swap, zero cross-zone leak)."""
        zh = int(zone_hash or 0)
        if zh <= 0 or zh == self.zone_hash:
            return False
        self._sync_active_bucket()
        # If starting from uninitialized zone 0, migrate any pre-protected cells/blocks to the first real zone.
        if self.zone_hash == 0 and 0 in self._zones and zh not in self._zones:
            old = self._zones.pop(0)
            old["aspect"] = zone_yards_per_unit(zh)
            self._zones[zh] = old
            self._bind_zone(zh)
            self.interrupt_observation()
            self.dirty = True
            return True
        self._ensure_zone_bucket(zh, aspect=zone_yards_per_unit(zh))
        self._bind_zone(zh)
        self.interrupt_observation()
        return True

    def update_zone_aspect(self, zone_hash: int, yd_x: float, yd_y: float) -> None:
        """Apply a newly calibrated zone scale to the zone bucket (and active aspect if matching)."""
        zh = int(zone_hash or 0)
        if zh <= 0:
            return
        asp = (float(yd_x), float(yd_y))
        bucket = self._ensure_zone_bucket(zh, aspect=asp)
        bucket["aspect"] = asp
        if zh == self.zone_hash:
            self.aspect = asp
        scales = self.extra_meta.setdefault("zone_scales", {})
        scales[str(zh)] = [round(asp[0], 3), round(asp[1], 3)]
        self.dirty = True

    @staticmethod
    def _prune_free_dict(free_map: dict[tuple[int, int], int], limit: int = MAX_FREE_PER_ZONE) -> int:
        if len(free_map) <= limit:
            return 0
        # Keep the newest `limit` visited cells by observation sequence counter.
        ordered = sorted(free_map.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        removed = len(free_map) - len(ordered)
        free_map.clear()
        free_map.update(ordered)
        return removed

    def protect_point(self, x: float, y: float) -> tuple[int, int]:
        """Protect a known doorway/portal cell so brushing a doorframe can NEVER seal the exit."""
        c = self.to_cell(x, y)
        self.protected.add(c)
        if c in self.blocked:
            del self.blocked[c]
            self.dirty = True
        return c

    def unblock_near(self, x: float, y: float, *, radius_yd: float = 10.0) -> int:
        """Clear dynamically learned blocked cells & directional edges within radius_yd."""
        removed = 0
        for c in list(self.blocked.keys()):
            mx, my = self.to_map(c[0], c[1])
            if self.dist_yards(x, y, mx, my) <= radius_yd:
                del self.blocked[c]
                removed += 1
        for e in list(self.blocked_edges.keys()):
            mx, my = self.to_map(e[0], e[1])
            if self.dist_yards(x, y, mx, my) <= radius_yd:
                del self.blocked_edges[e]
                removed += 1
        if removed:
            self.dirty = True
        return removed

    # ------------------------------------------------------------------
    # Coordinate conversion (exact square cells in real yards)
    # ------------------------------------------------------------------
    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        gx = int(round(x * self.aspect[0] / self.cell_yards))
        gy = int(round(y * self.aspect[1] / self.cell_yards))
        return gx, gy

    def to_map(self, gx: int, gy: int) -> tuple[float, float]:
        x = round(gx * self.cell_yards / self.aspect[0], 2)
        y = round(gy * self.cell_yards / self.aspect[1], 2)
        return x, y

    def dist_yards(self, x1: float, y1: float, x2: float, y2: float) -> float:
        return math.hypot((x2 - x1) * self.aspect[0], (y2 - y1) * self.aspect[1])

    # ------------------------------------------------------------------
    # Online learning from live motion
    # ------------------------------------------------------------------
    def mark_free(self, x: float, y: float) -> tuple[int, int]:
        c = self.to_cell(x, y)
        self._seq += 1
        self.free[c] = self._seq
        if len(self.free) > MAX_FREE_PER_ZONE + 512:
            self._prune_free_dict(self.free, MAX_FREE_PER_ZONE)
            self.dirty = True
        # If we physically stood inside a previously marked cell, it is actually walkable!
        if c in self.blocked:
            del self.blocked[c]
            self.dirty = True
        return c

    def interrupt_observation(self):
        self._occupied = None
        self._walk_samples.clear()

    def observe_position(self, x, y, now, *, valid):
        """One stray GPS sample cannot remove a wall. Return a corrected cell."""
        if not valid:
            self._occupied = None
            return None
        cell = self.to_cell(x,y)
        previous = self._occupied
        self._occupied = (cell,now)
        blocked = cell in self.blocked
        if blocked and (previous is None or previous[0]!=cell or not 0 < now-previous[1] <= 1):
            return None
        self.mark_free(x,y)
        return cell if blocked else None

    def observe_crossing(self, x, y, now, *, walking):
        """Remove only the directed barrier actually crossed under continuous input."""
        samples = self._walk_samples
        if not walking:
            samples.clear()
            return None
        cell = self.to_cell(x,y)
        if samples:
            t,px,py,_ = samples[-1]
            dt = now-t
            if not 0 < dt <= .9 or self.dist_yards(px,py,x,y) > dt*10+1.6:
                samples.clear()
        samples[:] = [s for s in samples if now-s[0] <= 1.3]
        samples.append((now,x,y,cell))
        if len(samples)<3 or samples[-2][3]!=cell:
            return None
        for i,(_,px,py,src) in enumerate(samples[:-2]):
            edge = (*src,*cell)
            if edge not in self.blocked_edges:
                continue
            # A side trip through a third cell is a detour, not proof of a
            # diagonal passage. Ignore jitter near either side of the border.
            if any(s[3] not in (src,cell) for s in samples[i:]):
                continue
            if any(abs(a-b)>1 for a,b in zip(src,cell)):
                continue
            if any(abs(v*scale/self.cell_yards-c) > .32
                   for coords,point in (((px,py),src),((x,y),cell))
                   for v,scale,c in zip(coords,self.aspect,point)):
                continue
            del self.blocked_edges[edge]
            self.dirty = True
            return edge
        return None

    def mark_blocked_ahead(
        self, x: float, y: float, heading_deg: float, *, ahead_yards: float = 3.8
    ) -> tuple[int, int]:
        """Mark the cell directly ahead of (x, y) along compass heading as blocked."""
        rad = math.radians(heading_deg)
        wx = x * self.aspect[0] + math.sin(rad) * ahead_yards
        wy = y * self.aspect[1] - math.cos(rad) * ahead_yards
        bx = wx / self.aspect[0]
        by = wy / self.aspect[1]
        cur_c = self.to_cell(x, y)
        blk_c = self.to_cell(bx, by)
        if blk_c == cur_c:
            # Ensure we block the neighbor cell in the facing direction, not our own cell
            dx = 1 if math.sin(rad) > 0.35 else (-1 if math.sin(rad) < -0.35 else 0)
            dy = -1 if math.cos(rad) > 0.35 else (1 if math.cos(rad) < -0.35 else 0)
            if dx == 0 and dy == 0:
                dx = 1
            blk_c = (cur_c[0] + dx, cur_c[1] + dy)
        if blk_c in self.protected:
            return blk_c
        self._seq += 1
        self.blocked[blk_c] = self._seq
        self.dirty = True
        return blk_c

    def mark_blocked_edge(
        self, x: float, y: float, heading_deg: float
    ) -> tuple[int, int, int, int]:
        """Record a 3D one-way impassable slope/cliff edge from current cell along heading_deg.

        Unlike `mark_blocked_ahead` (which blocks the target cell from all directions and gets
        erased if the player later reaches that ridge via a gentle ramp), a directed edge
        permanently remembers that climbing directly from low pit `cur_c` -> steep wall `nb_c`
        fails, while still allowing downhill drops `nb_c -> cur_c` and gentle-ramp paths!
        """
        rad = math.radians(heading_deg)
        cur_c = self.to_cell(x, y)
        dx = 1 if math.sin(rad) > 0.35 else (-1 if math.sin(rad) < -0.35 else 0)
        dy = -1 if math.cos(rad) > 0.35 else (1 if math.cos(rad) < -0.35 else 0)
        if dx == 0 and dy == 0:
            dx = 1
        nb_c = (cur_c[0] + dx, cur_c[1] + dy)
        edge = (cur_c[0], cur_c[1], nb_c[0], nb_c[1])
        if nb_c in self.protected:
            return edge
        self._seq += 1
        self.blocked_edges[edge] = self._seq
        self.dirty = True
        return edge

    def is_edge_blocked(self, a: tuple[int, int], b: tuple[int, int]) -> bool:
        return (a[0], a[1], b[0], b[1]) in self.blocked_edges

    def is_blocked(self, cell: tuple[int, int]) -> bool:
        return cell in self.blocked

    def has_blocked_neighbor(self, cell: tuple[int, int]) -> bool:
        cx, cy = cell
        for dx, dy, _ in _DIRS_8:
            if (cx + dx, cy + dy) in self.blocked:
                return True
        return False

    def line_has_obstacle(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Fast check whether the straight segment (x1,y1)->(x2,y2) hits any known blocked cell or 3D edge."""
        if not self.blocked and not self.blocked_edges:
            return False
        dist = self.dist_yards(x1, y1, x2, y2)
        steps = max(1, int(math.ceil(dist / (self.cell_yards * 0.5))))
        start_c = self.to_cell(x1, y1)
        goal_c = self.to_cell(x2, y2)
        prev_c = start_c
        for i in range(1, steps + 1):
            t = i / steps
            c = self.to_cell(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)
            if c != prev_c and self.blocked_edges:
                if (prev_c[0], prev_c[1], c[0], c[1]) in self.blocked_edges:
                    return True
            if c != start_c and c != goal_c and c in self.blocked:
                return True
            prev_c = c
        return False

    # ------------------------------------------------------------------
    # Repeated Optimistic A* (Freespace Assumption + Wall Clearance)
    # ------------------------------------------------------------------
    def plan(
        self,
        x: float,
        y: float,
        tx: float,
        ty: float,
        *,
        pad_cells: int = 32,
        max_expansions: int = 3500,
        allow_relaxation: bool = True,
    ) -> list[tuple[float, float]]:
        """Plan an obstacle-free local path from (x, y) to (tx, ty) in map coords.

        - Blocked cells are impassable (except start/goal cell if player is right at edge).
        - Cells adjacent to a blocked wall carry a soft clearance penalty (+0.9) so the
          bot naturally curves 4 yd wide of walls instead of scraping them.
        - Known FREE cells get a slight preference (0.92x) so previously walked doorways
          and roads are reused automatically.
        - If completely enclosed by stale/noisy blocks, relaxes the oldest 25% blocks once.
        """
        start = self.to_cell(x, y)
        goal = self.to_cell(tx, ty)
        if start == goal:
            return [(tx, ty)]

        cells = self._astar(start, goal, pad_cells=pad_cells, max_expansions=max_expansions)
        if not cells and not allow_relaxation:
            return []
        if not cells and (self.blocked or self.blocked_edges):
            # A hypothetical route is not evidence that old walls disappeared.
            trial = copy(self)
            for name in ("blocked","blocked_edges"):
                items = sorted(getattr(self,name).items(),key=lambda kv:kv[1])
                setattr(trial,name,dict(items[max(1,len(items)//4):]))
            return trial.plan(x,y,tx,ty,pad_cells=pad_cells,max_expansions=max_expansions,
                              allow_relaxation=False) or [(tx,ty)]

        if not cells:
            return [(tx, ty)]

        # Prune redundant collinear/LOS cells while staying strictly clear of blocked cells
        smoothed = self._smooth(cells)
        pts = [self.to_map(cx, cy) for cx, cy in smoothed[1:-1]]
        pts.append((tx, ty))
        return pts

    def _astar(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
        *,
        pad_cells: int,
        max_expansions: int,
    ) -> list[tuple[int, int]]:
        min_x = min(start[0], goal[0]) - pad_cells
        max_x = max(start[0], goal[0]) + pad_cells
        min_y = min(start[1], goal[1]) - pad_cells
        max_y = max(start[1], goal[1]) + pad_cells

        open_heap: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start: 0.0}
        closed: set[tuple[int, int]] = set()
        expansions = 0

        while open_heap and expansions < max_expansions:
            _, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == goal:
                out = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    out.append(cur)
                out.reverse()
                return out
            closed.add(cur)
            expansions += 1
            cx, cy = cur
            cur_g = g_score[cur]

            for dx, dy, step_cost in _DIRS_8:
                nx, ny = cx + dx, cy + dy
                if nx < min_x or nx > max_x or ny < min_y or ny > max_y:
                    continue
                nb = (nx, ny)
                if nb in closed:
                    continue
                if nb != goal and nb in self.blocked:
                    continue
                if (cx, cy, nx, ny) in self.blocked_edges:
                    continue
                # Prevent diagonal corner-cutting through a wall corner
                if dx != 0 and dy != 0:
                    if (cx + dx, cy) in self.blocked or (cx, cy + dy) in self.blocked:
                        continue
                    if (cx, cy, cx + dx, cy) in self.blocked_edges and (cx, cy, cx, cy + dy) in self.blocked_edges:
                        continue

                mult = 0.92 if nb in self.free else 1.0
                wall_pen = 0.85 if (nb != goal and self.has_blocked_neighbor(nb)) else 0.0
                tentative = cur_g + step_cost * mult + wall_pen
                if tentative < g_score.get(nb, float("inf")):
                    came_from[nb] = cur
                    g_score[nb] = tentative
                    h = math.hypot(goal[0] - nx, goal[1] - ny) * 0.92
                    heapq.heappush(open_heap, (tentative + h, nb))
        return []

    def _smooth(self, cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if len(cells) <= 2:
            return cells
        out = [cells[0]]
        anchor = 0
        while anchor < len(cells) - 1:
            # Greedily advance as far as straight line stays clear of blocked cells & tight walls
            best = anchor + 1
            for probe in range(min(len(cells) - 1, anchor + 8), anchor + 1, -1):
                if self._segment_clear(cells[anchor], cells[probe]):
                    best = probe
                    break
            out.append(cells[best])
            anchor = best
        return out

    def _segment_clear(self, a: tuple[int, int], b: tuple[int, int]) -> bool:
        x0, y0 = a
        x1, y1 = b
        steps = max(abs(x1 - x0), abs(y1 - y0)) * 2
        if steps <= 1:
            return True
        prev_c = a
        for i in range(1, steps + 1):
            t = i / steps
            cx = int(round(x0 + (x1 - x0) * t))
            cy = int(round(y0 + (y1 - y0) * t))
            c = (cx, cy)
            if c != prev_c and (prev_c[0], prev_c[1], c[0], c[1]) in self.blocked_edges:
                return False
            if c != b and c in self.blocked:
                return False
            # Don't cut diagonally across wall corners
            if c != a and c != b and self.has_blocked_neighbor(c):
                return False
            prev_c = c
        return True

    # ------------------------------------------------------------------
    # Persistence across restarts
    # ------------------------------------------------------------------
    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._sync_active_bucket()
        zones_payload: dict[str, dict[str, Any]] = {}
        for zh, bucket in self._zones.items():
            self._prune_free_dict(bucket["free"], MAX_FREE_PER_ZONE)
            if zh != self.zone_hash and not (bucket["blocked"] or bucket["blocked_edges"] or bucket["free"]):
                continue
            zones_payload[str(zh)] = {
                "aspect": [float(bucket["aspect"][0]), float(bucket["aspect"][1])],
                "blocked": [[k[0], k[1], v] for k, v in bucket["blocked"].items()],
                "blocked_edges": [[k[0], k[1], k[2], k[3], v] for k, v in bucket["blocked_edges"].items()],
                "free": [[k[0], k[1], v] for k, v in bucket["free"].items()],
            }
        payload = {
            "version": 2,
            "passages": self.passages,
            "exit_routes": self.exit_routes,
            "box_sightings": self.box_sightings,
            "zone_hash": self.zone_hash,
            "cell_yards": self.cell_yards,
            "aspect": list(self.aspect),
            "blocked": [[k[0], k[1], v] for k, v in self.blocked.items()],
            "blocked_edges": [[k[0], k[1], k[2], k[3], v] for k, v in self.blocked_edges.items()],
            "free": [[k[0], k[1], v] for k, v in self.free.items()],
            "zones": zones_payload,
            "extra_meta": self.extra_meta,
        }
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, p)
        self.dirty = False

    @classmethod
    def load(cls, path: Path | str) -> LocalOccupancyGrid:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        aspect = data.get("aspect", list(TIRISFAL_YARDS_PER_UNIT))
        primary_zone = int(data.get("zone_hash", 0))
        grid = cls(
            zone_hash=primary_zone,
            cell_yards=float(data.get("cell_yards", 4.0)),
            aspect=(float(aspect[0]), float(aspect[1])),
        )
        grid.box_sightings = data.get("box_sightings", [])[-12:]
        grid.exit_routes = data.get("exit_routes", {})
        grid.passages = {k: tuple(v) for k, v in data.get("passages", {}).items()}
        grid.extra_meta = dict(data.get("extra_meta") or {})
        # Restore any previously calibrated zone scales into the global registry
        for zh_str, pair in (grid.extra_meta.get("zone_scales") or {}).items():
            try:
                zh_i = int(zh_str)
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    register_zone_scale(zh_i, float(pair[0]), float(pair[1]))
            except (TypeError, ValueError):
                continue
        max_seq = 0
        raw_zones = data.get("zones")
        if isinstance(raw_zones, dict) and raw_zones:
            for zh_str, zdata in raw_zones.items():
                try:
                    zh_i = int(zh_str)
                except (TypeError, ValueError):
                    continue
                zasp = zdata.get("aspect", list(zone_yards_per_unit(zh_i)))
                bucket = grid._ensure_zone_bucket(zh_i, aspect=(float(zasp[0]), float(zasp[1])))
                for row in zdata.get("blocked", []):
                    bucket["blocked"][(int(row[0]), int(row[1]))] = int(row[2])
                    max_seq = max(max_seq, int(row[2]))
                for row in zdata.get("blocked_edges", []):
                    bucket["blocked_edges"][(int(row[0]), int(row[1]), int(row[2]), int(row[3]))] = int(row[4])
                    max_seq = max(max_seq, int(row[4]))
                for row in zdata.get("free", []):
                    bucket["free"][(int(row[0]), int(row[1]))] = int(row[2])
                    max_seq = max(max_seq, int(row[2]))
                grid._prune_free_dict(bucket["free"], MAX_FREE_PER_ZONE)
            grid._bind_zone(primary_zone)
        else:
            for row in data.get("blocked", []):
                grid.blocked[(int(row[0]), int(row[1]))] = int(row[2])
                max_seq = max(max_seq, int(row[2]))
            for row in data.get("blocked_edges", []):
                grid.blocked_edges[(int(row[0]), int(row[1]), int(row[2]), int(row[3]))] = int(row[4])
                max_seq = max(max_seq, int(row[4]))
            for row in data.get("free", []):
                grid.free[(int(row[0]), int(row[1]))] = int(row[2])
                max_seq = max(max_seq, int(row[2]))
            grid._prune_free_dict(grid.free, MAX_FREE_PER_ZONE)
        grid._seq = max_seq
        return grid
