"""Section 2: Precision movement, camera vs body yaw control, landmark routing
with dual coordinate storage, elevation/obstacle/water recovery, camp/cave discipline,
long-distance transit (flight/boat/zeppelin/hearthstone/mount), and road encounter handling.
"""

from __future__ import annotations

from ..route_graph import shortest_route
import math
from dataclasses import dataclass, field
from typing import Any

from visor.protocol import Command

from ..dynamics import ActuatorDynamicsModel


def _wrap_deg(a: float) -> float:
    return float((a + 180.0) % 360.0 - 180.0)


@dataclass(frozen=True)
class LandmarkNode:
    """One verifiable world landmark storing BOTH world coordinates and map % separately."""

    node_id: str
    name: str
    continent: str
    zone: str
    kind: str  # road|fork|bridge|pass|camp_entrance|cave_mouth|stairs|shore|town|inn|flight_master|dock|zeppelin_tower|graveyard|corpse|npc|objective
    map_pct: tuple[float, float] | None = None
    world_coords: tuple[int, float, float, float] | None = None  # (map_id, x, y, z)
    entry_heading_deg: float | None = None
    elevation_layer: int = 0  # 0=ground, +1=upstairs/hill, -1=cave/mine/basement
    safe: bool = True
    alternate_entries: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LandmarkEdge:
    src: str
    dst: str
    cost: float
    kind: str = "walk"  # walk|bridge|stairs|cave|swim|flight|boat|zeppelin
    requires_alignment: bool = False
    fee_copper: int = 0
    risk: float = 0.0
    direction_label: str = ""


class LandmarkNavigator:
    """Landmark-graph navigator splitting long trips into verifiable nodes (Section 2)."""

    def __init__(self) -> None:
        self.nodes: dict[str, LandmarkNode] = {}
        self.edges: dict[str, list[LandmarkEdge]] = {}
        self.visited_history: list[str] = []
        self.entry_stack: list[str] = []  # Camp/cave exit anchors for safe retreat
        self.blocked_edges: set[tuple[str, str]] = set()
        self.discovered_flight_nodes: set[str] = set()

    def add_node(self, node: LandmarkNode) -> None:
        self.nodes[node.node_id] = node
        self.edges.setdefault(node.node_id, [])

    def add_edge(self, edge: LandmarkEdge, *, bidirectional: bool = True) -> None:
        self.edges.setdefault(edge.src, []).append(edge)
        if bidirectional:
            rev = LandmarkEdge(
                src=edge.dst,
                dst=edge.src,
                cost=edge.cost,
                kind=edge.kind,
                requires_alignment=edge.requires_alignment,
                fee_copper=edge.fee_copper,
                risk=edge.risk,
                direction_label=edge.direction_label,
            )
            self.edges.setdefault(edge.dst, []).append(rev)

    def mark_visited(self, node_id: str) -> None:
        if node_id in self.nodes:
            self.visited_history.append(node_id)
            if len(self.visited_history) > 64:
                del self.visited_history[:-64]

    def last_reliable_landmark(self) -> LandmarkNode | None:
        for nid in reversed(self.visited_history):
            node = self.nodes.get(nid)
            if node is not None:
                return node
        return None

    def enter_enclosed_area(self, exit_landmark_id: str) -> None:
        """Remember the safe exit/fork before entering a camp or cave (Section 2)."""
        if exit_landmark_id in self.nodes:
            self.entry_stack.append(exit_landmark_id)

    def leave_enclosed_area(self) -> LandmarkNode | None:
        """Pop the remembered exit anchor; caller must re-scan cleared path for respawns."""
        if not self.entry_stack:
            return None
        return self.nodes.get(self.entry_stack.pop())

    def current_exit_anchor(self) -> LandmarkNode | None:
        if not self.entry_stack:
            return None
        return self.nodes.get(self.entry_stack[-1])

    def plan_route(
        self,
        start_id: str,
        goal_id: str,
        *,
        allow_flight: bool = True,
        gold_copper: int | None = None,
        avoid_high_risk: bool = True,
        avoid_first_hops: frozenset[str] = frozenset(),
    ) -> list[str]:
        """Dijkstra path over landmarks respecting flight discovery, fees, risk, and blocked edges."""
        if start_id not in self.nodes or goal_id not in self.nodes:
            return []
        def neighbors(u):
            for e in self.edges.get(u, ()):
                if u == start_id and e.dst in avoid_first_hops:
                    continue
                if (e.src, e.dst) in self.blocked_edges:
                    continue
                if e.kind == "flight":
                    if not allow_flight:
                        continue
                    if e.src not in self.discovered_flight_nodes or e.dst not in self.discovered_flight_nodes:
                        continue
                    if gold_copper is None or gold_copper < e.fee_copper:
                        continue
                penalty = (e.risk * 40.0) if avoid_high_risk else 0.0
                yield e.dst, max(0.1, e.cost) + penalty

        return shortest_route(start_id, goal_id, neighbors)

    def find_vertical_access(self, current_zone: str, target_layer: int) -> list[LandmarkNode]:
        """When close on 2D map but target is not visible, find stairs, cave mouths, or mountain passes."""
        want_kinds = ("stairs", "cave_mouth", "pass") if target_layer != 0 else ("stairs", "pass")
        return [
            n for n in self.nodes.values()
            if n.zone == current_zone and n.kind in want_kinds
        ]

    def find_alternate_entrance(self, blocked_node_id: str) -> LandmarkNode | None:
        node = self.nodes.get(blocked_node_id)
        if node is None:
            return None
        for alt_id in node.alternate_entries:
            alt = self.nodes.get(alt_id)
            if alt is not None:
                return alt
        return None


class MovementController:
    """Low-level character movement, camera-vs-body orientation, obstacle/wall recovery,
    bridge alignment, swimming breath safety, and road-encounter interruption.
    """

    def __init__(
        self,
        *,
        dynamics: ActuatorDynamicsModel | None = None,
        max_wall_retries: int = 3,
    ) -> None:
        self.dynamics = dynamics
        self.max_wall_retries = max(1, int(max_wall_retries))
        self.wall_retries: int = 0
        self.moving_forward: bool = False
        self.camera_yaw_deg: float = 0.0
        self.body_yaw_deg: float = 0.0
        self._stuck_phase: int = 0  # 0=none, 1=release, 2=scan_cam, 3=back_up, 4=strafe, 5=switch_entrance
        self._last_anchor: str | None = None

    def reset_stuck(self) -> None:
        self.wall_retries = 0
        self._stuck_phase = 0

    def step_toward_heading(
        self,
        *,
        body_yaw_deg: float,
        desired_yaw_deg: float,
        distance: float,
        stop_distance: float = 3.0,
        bridge_align: bool = False,
    ) -> tuple[str, Command | None]:
        """Walk toward a waypoint/NPC and release cleanly at `stop_distance` (Section 2.1)."""
        self.body_yaw_deg = float(body_yaw_deg)
        if distance <= stop_distance:
            self.moving_forward = False
            return "到达交互或停步距离，松键停步", Command(op="stop_all")

        err = _wrap_deg(desired_yaw_deg - body_yaw_deg)
        align_tol = 8.0 if bridge_align else 16.0
        if abs(err) > align_tol:
            turn_rate = self.dynamics.turn_rate_dps(3.0, default=140.0) if self.dynamics else 140.0
            hold_ms = int(max(40, min(420, (abs(err) / max(45.0, turn_rate)) * 1000.0)))
            key = "A" if err > 0 else "D"
            self.moving_forward = False
            return f"对准方向({err:+.0f}°)", Command(op="key_tap", key=key, hold_ms=hold_ms)

        hold_ms = int(max(120, min(550, (distance - stop_distance) * 90.0)))
        self.moving_forward = True
        return "前进靠近目标", Command(op="key_tap", key="W", hold_ms=hold_ms)

    def camera_look_around(self, delta_deg: float, *, screen_w: int = 800, screen_h: int = 450) -> tuple[str, Command]:
        """Use the default body-turn binding; the next frame supplies visual feedback."""
        key = "RIGHT" if delta_deg > 0 else "LEFT"
        duration = max(40, min(420, round(abs(delta_deg) / 140.0 * 1000)))
        return "短按转向键观察周围", Command(op="key_tap", key=key, hold_ms=duration)

    def bypass_obstacle_and_retarget(
        self,
        *,
        obstacle_side: str = "left",
        step_idx: int = 0,
    ) -> tuple[str, Command]:
        """Multi-step maneuver: strafe around an NPC/fence, advance past it, then turn back."""
        strafe_key = "E" if obstacle_side == "left" else "Q"
        turn_back_key = "A" if obstacle_side == "left" else "D"
        phase = step_idx % 3
        if phase == 0:
            return "侧移绕开前方障碍", Command(op="key_tap", key=strafe_key, hold_ms=360)
        if phase == 1:
            return "绕过后前进一步", Command(op="key_tap", key="W", hold_ms=340)
        return "回身对准目标", Command(op="key_tap", key=turn_back_key, hold_ms=260)

    def handle_wall_stuck(
        self,
        *,
        screen_w: int = 800,
        screen_h: int = 450,
    ) -> tuple[str, Command | None, bool]:
        """Section 2.3 wall recovery: release -> scan camera -> back up -> strafe -> switch entrance.

        Returns `(label, command, should_switch_entrance)`.
        """
        self.moving_forward = False
        if self._stuck_phase == 0:
            self._stuck_phase = 1
            return "遇墙先松开移动键", Command(op="stop_all"), False
        if self._stuck_phase == 1:
            self._stuck_phase = 2
            lbl, cmd = self.camera_look_around(45.0 if self.wall_retries % 2 == 0 else -45.0, screen_w=screen_w, screen_h=screen_h)
            return f"遇墙后{lbl}", cmd, False
        if self._stuck_phase == 2:
            self._stuck_phase = 3
            return "短退离墙并准备换路线", Command(op="key_tap", key="S", hold_ms=420), False
        if self._stuck_phase == 3:
            self._stuck_phase = 0
            self.wall_retries += 1
            if self.wall_retries >= self.max_wall_retries:
                return "重试达上限，切换备用入口或退回最近地标", None, True
            key = "E" if self.wall_retries % 2 == 1 else "Q"
            return f"遇墙侧移试探(#{self.wall_retries})", Command(op="key_tap", key=key, hold_ms=420), False
        self._stuck_phase = 0
        return "重置脱困状态", Command(op="stop_all"), False

    def handle_swimming_safety(self, breath_pct: float | None) -> tuple[str, Command] | None:
        """Section 2.3: monitor breath bar while swimming; surface immediately when low."""
        if breath_pct is not None and breath_pct <= 40.0:
            return "水下呼吸偏低，立即上浮并寻找上岸点", Command(op="key_tap", key="SPACE", hold_ms=550)
        return None

    def handle_road_encounter(
        self,
        *,
        in_combat: bool,
        enemies_ahead: int,
        hp_pct: float | None,
        retreat_clear: bool | None,
    ) -> str:
        """Section 2.6: Attacked during travel -> interrupt autorun and choose pass/retreat/fight."""
        if not in_combat:
            return "continue_travel"
        self.moving_forward = False
        if (hp_pct is not None and hp_pct < 45.0) or enemies_ahead >= 2:
            return "retreat_to_landmark" if retreat_clear is not False else "defensive_fight"
        if enemies_ahead == 0 and (hp_pct is None or hp_pct >= 75.0):
            return "pass_through_or_kite"
        return "fight_here"


@dataclass
class TransitState:
    mode: str = "none"  # none|flight|boat|zeppelin|hearthstone|mount
    destination: str = ""
    direction_verified: bool = False
    docked: bool = False
    boarded: bool = False
    origin_zone: str = ""
    arrived_zone: str = ""


class TransitPlanner:
    """Section 2.5: Flight master, boat/zeppelin, hearthstone, and mount selection."""

    def can_fly(
        self,
        *,
        origin_node: str,
        dest_node: str,
        discovered_nodes: set[str],
        fee_copper: int,
        gold_copper: int | None,
        reserve_copper: int = 0,
    ) -> tuple[bool, str]:
        if origin_node not in discovered_nodes or dest_node not in discovered_nodes:
            return False, "flight_route_not_discovered"
        if gold_copper is None:
            return False, "gold_unknown_check_bag_first"
        if gold_copper - fee_copper < reserve_copper:
            return False, "insufficient_gold_after_reserve"
        return True, "flight_ok"

    def step_vessel_transit(
        self,
        state: TransitState,
        *,
        current_zone: str | None,
        vessel_direction_matches: bool,
        vessel_docked: bool,
    ) -> tuple[str, str]:
        """Boat / zeppelin state machine: check direction -> wait dock -> board -> verify zone -> disembark."""
        if not state.boarded:
            if not vessel_direction_matches:
                return "verify_direction", "核对船只/飞艇方向，未确认不登乘"
            state.direction_verified = True
            if not vessel_docked:
                return "wait_dock", "等待船只/飞艇完全靠站"
            state.docked = True
            state.boarded = True
            state.origin_zone = current_zone or state.origin_zone
            return "board_vessel", "靠站确认，登乘船只/飞艇"
        if current_zone and state.origin_zone and current_zone != state.origin_zone:
            state.arrived_zone = current_zone
            if vessel_docked:
                state.boarded = False
                return "disembark", f"已确认区域切换至 {current_zone} 且靠站，下船/下飞艇"
            return "wait_arrival_dock", f"已切区至 {current_zone}，等待靠站再下船"
        return "ride_vessel", "航行中，等待区域变化确认到站"

    def should_use_hearthstone(
        self,
        *,
        hearthstone_ready: bool | None,
        bind_location: str | None,
        desired_town: str,
        walk_time_s: float,
    ) -> bool:
        return bool(
            hearthstone_ready is True
            and bind_location
            and bind_location.casefold() == desired_town.casefold()
            and walk_time_s >= 180.0
        )

    def should_mount(
        self,
        *,
        has_riding_skill: bool | None,
        has_mount: bool | None,
        in_combat: bool | None,
        travel_distance: float,
        indoor_or_cave: bool = False,
    ) -> bool:
        return bool(
            has_riding_skill is True
            and has_mount is True
            and in_combat is False
            and not indoor_or_cave
            and travel_distance >= 45.0
        )
