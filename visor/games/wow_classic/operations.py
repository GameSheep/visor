"""Turn recognized quest, service, and landmark cues into bounded, deadlock-free actions."""

from __future__ import annotations

import math
from typing import Any

from visor.protocol import Command

from .navigation import LandmarkEdge, LandmarkNavigator, LandmarkNode, TransitPlanner
from .state import QuestEntry, QuestObjective, WorldSnapshot
from .upkeep import TownTripPlan

ActionResult = tuple[str, Command | None]

DEFAULT_REPEAT_COOLDOWN_S = 1.8
DEFAULT_MAX_REPEAT_ATTEMPTS = 4
DEFAULT_TRANSIT_TIMEOUT_S = 180.0
DEFAULT_DEPARTURE_STALL_S = 18.0
DEFAULT_SERVICE_ACK_TIMEOUT_S = 4.0
DEFAULT_MAX_SERVICE_FAILURES = 3
DEFAULT_SERVICE_SKIP_COOLDOWN_S = 60.0
DEFAULT_TOWN_COOLDOWN_S = 45.0
DEFAULT_TOWN_STALL_S = 6.0


def click(point: tuple[int, int], button: str = "left") -> Command:
    return Command(op="mouse_click", button=button, x=point[0], y=point[1])


class FieldOperations:
    """State-bounded field operations for travel, special quests, and town services."""

    def __init__(
        self,
        navigator: LandmarkNavigator,
        config: dict[str, Any] | None = None,
        *,
        repeat_cooldown_s: float = DEFAULT_REPEAT_COOLDOWN_S,
        max_repeat_attempts: int = DEFAULT_MAX_REPEAT_ATTEMPTS,
        transit_timeout_s: float = DEFAULT_TRANSIT_TIMEOUT_S,
        departure_stall_s: float = DEFAULT_DEPARTURE_STALL_S,
        service_ack_timeout_s: float = DEFAULT_SERVICE_ACK_TIMEOUT_S,
        max_service_failures: int = DEFAULT_MAX_SERVICE_FAILURES,
        service_skip_cooldown_s: float = DEFAULT_SERVICE_SKIP_COOLDOWN_S,
        town_cooldown_s: float = DEFAULT_TOWN_COOLDOWN_S,
    ) -> None:
        self.nav = navigator
        self.transit = TransitPlanner()
        self.cfg: dict[str, Any] = config or {}
        for node in self.cfg.get("nodes", []):
            navigator.add_node(LandmarkNode(**node))
        for edge in self.cfg.get("edges", []):
            navigator.add_edge(LandmarkEdge(**edge), bidirectional=False)

        self.repeat_cooldown_s = float(repeat_cooldown_s)
        self.max_repeat_attempts = max(1, int(max_repeat_attempts))
        self.transit_timeout_s = float(transit_timeout_s)
        self.departure_stall_s = float(departure_stall_s)
        self.service_ack_timeout_s = float(service_ack_timeout_s)
        self.max_service_failures = max(1, int(max_service_failures))
        self.service_skip_cooldown_s = float(service_skip_cooldown_s)
        self.town_cooldown_s = float(town_cooldown_s)

        self.current: str | None = None
        self.origin: str | None = None
        self.town: bool = False
        self.town_cooldown_until: float = 0.0
        self._town_unfulfilled_since: float | None = None

        self.departed: str | None = None
        self.departed_at: float = 0.0
        self.departed_from: str | None = None
        self.travel_goal: str | None = None
        self.next_hop: str | None = None

        self.last_sent: str | None = None
        self.sent_at: float = 0.0
        self.attempts: int = 0
        self.exhausted_reason: str | None = None

        self.pending_service: str | None = None
        self.pending_service_at: float = 0.0
        self.stock_before: int | None = None
        self.balance_before: int | None = None
        self.free_slots_before: int | None = None
        self.finished_services: set[str] = set()
        self.service_failures: dict[str, int] = {}
        self.skipped_services: dict[str, float] = {}

    def reset_transient_locks(self) -> None:
        """Clear transient waiting locks during self-recovery without erasing map knowledge."""
        self.last_sent = None
        self.attempts = 0
        self.exhausted_reason = None
        if not (self.pending_service or "").startswith("buy:"):
            self.pending_service = None
            self.pending_service_at = 0.0
        self._town_unfulfilled_since = None

    def abort_town_trip(self, now: float, *, cooldown_s: float | None = None) -> None:
        """Exit a stalled or unaffordable town trip cleanly with a cooldown."""
        self.town = False
        if not (self.pending_service or "").startswith("buy:"):
            self.pending_service = None
        self._town_unfulfilled_since = None
        self.town_cooldown_until = float(now) + (
            self.town_cooldown_s if cooldown_s is None else float(cooldown_s)
        )

    def clear_transit_lock(self) -> None:
        self.departed = None
        self.departed_at = 0.0
        self.departed_from = None

    def observe(self, hits: dict[str, tuple[int, int]]) -> None:
        for cue in hits:
            if cue.startswith(("learned_flight:", "unlocked:")):
                self.nav.discovered_flight_nodes.add(cue.split(":", 1)[1])
        places = [
            k[3:] for k in hits if k.startswith("at:") and k[3:] in self.nav.nodes
        ]
        if len(places) == 1 and places[0] != self.current:
            self.current = places[0]
            self.nav.mark_visited(self.current)
            node = self.nav.nodes[self.current]
            if node.kind in ("camp_entrance", "cave_mouth"):
                anchor = self.nav.current_exit_anchor()
                if anchor is not None and anchor.node_id == self.current:
                    self.nav.leave_enclosed_area()
                else:
                    self.nav.enter_enclosed_area(self.current)
            if self.departed == self.current:
                self.clear_transit_lock()

    def sent(self, reason: str, now: float) -> None:
        t = float(now)
        self.attempts = self.attempts + 1 if reason == self.last_sent else 1
        self.last_sent = reason
        self.sent_at = t
        self.exhausted_reason = None
        if reason.startswith("ride:"):
            self.departed = reason.split(":", 1)[1]
            self.departed_at = t
            self.departed_from = self.current
        if reason.startswith("service:"):
            self.pending_service = reason[len("service:") :]
            self.pending_service_at = t

    def limit(self, reason: str, command: Command | None, now: float) -> ActionResult:
        """Bound repeated identical actions; self-recover cleanly instead of hard-stopping."""
        if command is not None and reason == self.last_sent:
            if self.attempts >= self.max_repeat_attempts:
                self.exhausted_reason = reason
                self.attempts = 0
                self.last_sent = None
                return "动作重复无可见进展，释放按键并尝试自救", Command(op="stop_all")
            if float(now) - self.sent_at < self.repeat_cooldown_s:
                return "等待动作反馈", None
        return reason, command

    def reroute_after_block(
        self, snap: WorldSnapshot, hits: dict[str, tuple[int, int]]
    ) -> ActionResult | None:
        """Block stalled edge and reroute via alternate entrance or last safe landmark."""
        blocked_dst = self.next_hop or self.travel_goal
        if self.current and blocked_dst and self.current != blocked_dst:
            self.nav.blocked_edges.add((self.current, blocked_dst))
        if blocked_dst:
            alt = self.nav.find_alternate_entrance(blocked_dst)
            if alt is not None:
                return self.travel(alt.node_id, snap, hits)
        if (
            self.travel_goal
            and self.current in self.nav.nodes
            and self.travel_goal in self.nav.nodes
        ):
            path = self.nav.plan_route(
                self.current, self.travel_goal, gold_copper=snap.quest_bag.gold_copper
            )
            if len(path) > 1:
                return self.travel(self.travel_goal, snap, hits)
        fallback = self.nav.current_exit_anchor() or self.nav.last_reliable_landmark()
        if fallback is not None and fallback.node_id != self.current:
            return self.travel(fallback.node_id, snap, hits)
        return None

    def travel(
        self,
        goal: str | None,
        snap: WorldSnapshot,
        hits: dict[str, tuple[int, int]],
    ) -> ActionResult:
        if not goal:
            return "等待目的地线索", None
        now = float(snap.now)
        self.travel_goal = goal
        if snap.ui.screen_mode == "world" and "mounted" in hits and "must_dismount" in hits and "mount_toggle" in hits:
            return "下马通过入口", click(hits["mount_toggle"])
        if ("new_flight_master" in hits and "flight_master" in hits and snap.ui.screen_mode == "world"
                and snap.self_state.in_combat is False):
            return "学习当前飞行点", click(hits["flight_master"], "right")
        if "at:" + goal in hits:
            self.travel_goal = None
            self.next_hop = None
            self.clear_transit_lock()
            return "已到达 " + goal, None

        if self.departed:
            transit_res = self._step_active_transit(snap, hits, now)
            if transit_res is not None:
                return transit_res

        dest, edge = self._resolve_next_hop(goal, snap, hits)
        if dest is None:
            if "flight_master" in hits and self.current and any(
                e.kind == "flight" for e in self.nav.edges.get(self.current, ())
            ):
                return "查看可用航线", click(hits["flight_master"], "right")
            return "没有已确认可用的路线", None

        self.next_hop = dest
        if snap.self_state.cast_bar is not None:
            return "等待移动施法完成", None

        if (
            self.town
            and snap.self_state.in_combat is False
            and self.transit.should_use_hearthstone(
                hearthstone_ready="hearth_ready" in hits,
                bind_location=goal if "bound:" + goal in hits else None,
                desired_town=goal,
                walk_time_s=self.cfg.get("walk_seconds", {}).get(goal, 0),
            )
        ):
            return "炉石回到 " + goal, click(hits["hearth_ready"])

        if (
            edge is not None
            and edge.kind == "walk"
            and "mounted" not in hits
            and self.transit.should_mount(
                has_riding_skill="riding_skill" in hits,
                has_mount="mount_ready" in hits,
                in_combat=snap.self_state.in_combat,
                indoor_or_cave="outdoors" not in hits,
                travel_distance=self.cfg.get("distance_yards", {}).get(dest, 0),
            )
        ):
            return "上坐骑", click(hits["mount_ready"])

        if edge is not None and edge.kind == "flight":
            if "flight:" + dest in hits and snap.ui.screen_mode == "flight_map":
                return "ride:" + dest, click(hits["flight:" + dest])
            if "flight_master" in hits:
                return "打开飞行路线", click(hits["flight_master"], "right")
            return "等待飞行管理员或航点", None

        if edge is not None and edge.kind in ("boat", "zeppelin"):
            if "docked:" + dest in hits and "board:" + dest in hits:
                return "ride:" + dest, click(hits["board:" + dest], "right")
            return "等待正确方向的船艇靠站", None

        marker = hits.get("toward:" + dest)
        if marker and snap.ui.screen_mode == "world":
            if self.cfg.get("travel_input") == "keyboard":
                offset = marker[0] / max(1, snap.ui.screen_w) - 0.5
                if abs(offset) > 0.10:
                    return "align:" + dest, Command(
                        op="key_tap", key="LEFT" if offset < 0 else "RIGHT",
                        hold_ms=round(min(260, 70 + 360 * abs(offset))),
                    )
                if ("jump:" + dest in hits
                        and not (self.last_sent == "jump:" + dest and now - self.sent_at <= 0.7)):
                    return "jump:" + dest, Command(op="key_tap", key="SPACE", hold_ms=160)
                return "walk:" + dest, Command(op="key_tap", key="W", hold_ms=300)
            return "walk:" + dest, click(marker, "right")
        if (snap.ui.screen_mode == "world" and self.cfg.get("travel_input") == "keyboard"
                and edge is not None and edge.kind == "walk"):
            node = self.nav.nodes[dest]
            position = snap.ui.map_pct
            aspect = self.cfg.get("map_aspects", {}).get(node.zone)
            bearings = [i * 45 for i, label in enumerate(("N", "NE", "E", "SE", "S", "SW", "W", "NW"))
                        if "heading:" + label in hits]
            if (node.zone == snap.ui.zone_name and position is not None and node.map_pct is not None
                    and isinstance(aspect, (float, int)) and 0 < aspect < 5 and len(bearings) == 1):
                dx = (node.map_pct[0] - position[0]) * aspect
                dy = node.map_pct[1] - position[1]
                if math.hypot(dx, dy) < 0.5:
                    return "接近路径点，等待地标确认", None
                if snap.target.reaction == "hostile" and snap.target.alive is not False:
                    return "坐标路线附近有敌对目标，等待目视确认", None
                error = (math.degrees(math.atan2(dx, -dy)) - bearings[0] + 180) % 360 - 180
                if abs(error) > 22.5:
                    return "align:" + dest, Command(op="key_tap", key="RIGHT" if error > 0 else "LEFT", hold_ms=140)
                return "walk:" + dest, Command(op="key_tap", key="W", hold_ms=300)
        return "寻找地标 " + dest, Command(op="key_tap", key="RIGHT", hold_ms=180)

    def _step_active_transit(
        self,
        snap: WorldSnapshot,
        hits: dict[str, tuple[int, int]],
        now: float,
    ) -> ActionResult | None:
        stop = self.departed
        if stop is None:
            return None
        if "dock_exit:" + stop in hits and "arrival:" + stop in hits:
            return "disembark:" + stop, click(hits["dock_exit:" + stop], "right")
        elapsed = now - self.departed_at
        still_at_origin = (
            self.departed_from is not None
            and self.departed_from != stop
            and "at:" + self.departed_from in hits
            and snap.ui.screen_mode == "world"
        )
        if elapsed >= self.transit_timeout_s or (
            still_at_origin and elapsed >= self.departure_stall_s
        ):
            self.clear_transit_lock()
            return None
        return "等待目的地到站证据", None

    @staticmethod
    def dangerous_hops(snap: WorldSnapshot, hits: dict[str, tuple[int, int]]) -> set[str]:
        avoid = {k[7:] for k in hits if k.startswith("danger:")}
        target = snap.target
        level = snap.self_state.level
        dangerous = target.level == "boss_skull" or target.classification in ("elite", "rare_elite", "boss")
        if isinstance(target.level, int) and level is not None:
            dangerous |= target.level >= level + 3
        if dangerous and target.reaction == "hostile" and target.alive is not False and target.screen_xy:
            # Screen overlap is a conservative warning, not a distance in yards.
            tx, ty = target.screen_xy
            for key, (x, y) in hits.items():
                if key.startswith("toward:") and abs(tx-x) <= snap.ui.screen_w * .10 and abs(ty-y) <= snap.ui.screen_h * .15:
                    avoid.add(key[7:])
        w, h = snap.ui.screen_w, snap.ui.screen_h
        start = (.5 * w, .69 * h)
        threats = [u for u in snap.surroundings.nearby_units
                   if u.kind in ("enemy", "patrol") and (u.approaching or u.classification in ("elite", "boss", "rare_elite"))]
        for key, (x, y) in hits.items():
            if not key.startswith("toward:"):
                continue
            dx, dy = x - start[0], y - start[1]
            length_sq = dx * dx + dy * dy
            if not length_sq:
                continue
            for unit in threats:
                for ahead in (0, 0.5, 1.0):
                    px = unit.screen_xy[0] + unit.vel_xy[0] * ahead - start[0]
                    py = unit.screen_xy[1] + unit.vel_xy[1] * ahead - start[1]
                    along = (px * dx + py * dy) / length_sq
                    if 0 <= along <= 1 and math.hypot(px - along * dx, py - along * dy) < .055 * w:
                        avoid.add(key[7:])
                        break
        return avoid

    def _resolve_next_hop(
        self,
        goal: str,
        snap: WorldSnapshot,
        hits: dict[str, tuple[int, int]],
    ) -> tuple[str | None, LandmarkEdge | None]:
        avoid = self.dangerous_hops(snap, hits)
        if self.current in self.nav.nodes and goal in self.nav.nodes:
            for key in hits:
                if key.startswith("unlocked:"):
                    self.nav.discovered_flight_nodes.add(key[9:])
            path = self.nav.plan_route(
                self.current, goal, gold_copper=snap.quest_bag.gold_copper,
                avoid_first_hops=frozenset(avoid),
            )
            if len(path) > 1:
                dest = path[1]
                edge = next(e for e in self.nav.edges[self.current] if e.dst == dest)
                return dest, edge
            if self.current != goal:
                return None, None
        return (None if goal in avoid else goal), None

    def destination(self, quest: QuestEntry | None) -> str | None:
        if quest is None:
            return None
        return next(
            iter(
                self.cfg.get("destinations", {}).get(quest.title, [])
                or quest.direction_hints
            ),
            None,
        )

    def special(
        self,
        quest: QuestEntry,
        obj: QuestObjective,
        snap: WorldSnapshot,
        hits: dict[str, tuple[int, int]],
        sources: set[str] | None,
    ) -> ActionResult | None:
        title = quest.title
        goal = self.destination(quest)
        if quest.status == "failed" or (
            quest.timer_remaining_s is not None and quest.timer_remaining_s <= 0
        ):
            if "retry:" + title in hits:
                return "reaccept:" + title, click(hits["retry:" + title])
            return self.travel(quest.giver or goal, snap, hits)

        if obj.kind == "use_item":
            return self._step_use_item(quest, obj, goal, snap, hits, sources)

        if obj.kind == "escort_defend":
            if snap.self_state.in_combat:
                return None
            attacker = hits.get("escort_attacker:" + title)
            if attacker and "escort_under_attack" in hits:
                if (snap.target.reaction == "hostile" and snap.target.screen_xy
                        and math.dist(attacker, snap.target.screen_xy) < .06 * snap.ui.screen_w
                        and "attack_ready" in hits):
                    return "保护护送对象", click(hits["attack_ready"])
                return "核对护送对象的攻击者", click(attacker)
            point = hits.get("escort:" + title)
            if point:
                x, _ = point
                center = snap.ui.screen_w / 2
                if abs(x - center) > center * 0.22:
                    return "面向护送对象", Command(
                        op="key_tap", key="RIGHT" if x > center else "LEFT", hold_ms=150
                    )
                if "escort_far" in hits:
                    return "跟上护送对象", Command(op="key_tap", key="W", hold_ms=280)
                return "在护送对象旁防守", None
            return self.travel(goal, snap, hits)

        if obj.kind == "explore_event_timed":
            return self.travel(goal, snap, hits)
        return None

    def _step_use_item(
        self,
        quest: QuestEntry,
        obj: QuestObjective,
        goal: str | None,
        snap: WorldSnapshot,
        hits: dict[str, tuple[int, int]],
        sources: set[str] | None,
    ) -> ActionResult | None:
        title = quest.title
        targets = set(obj.target_names) | set(sources or ())
        if obj.target_state_required == "location" and (
            not goal or "at:" + goal not in hits
        ):
            return self.travel(goal, snap, hits)
        if obj.target_state_required != "location" and (
            not snap.target.name
            or snap.target.name.casefold() not in {t.casefold() for t in targets}
        ):
            if goal and "at:" + goal not in hits:
                return self.travel(goal, snap, hits)
            return "扫描任务用物对象", (
                Command(op="key_tap", key="TAB") if targets else None
            )
        weak = obj.target_state_required == "weakened"
        if weak and (snap.target.hp_pct is None or snap.target.hp_pct > 35):
            return (
                None if snap.target.hp_pct is not None else ("等待目标生命读数", None)
            )
        if (
            obj.target_state_required in ("alive", "weakened")
            and snap.target.alive is not True
        ):
            return "等待活体目标", None
        if obj.target_state_required == "dead" and snap.target.alive is True:
            return None
        if obj.target_state_required == "dead" and snap.target.alive is not False:
            return "等待尸体目标", None
        if weak and "auto_attack_on" in hits:
            return "itemstop:" + title, click(hits["auto_attack_on"])
        if weak and "pet_attacking" in hits:
            follow = hits.get("pet_follow")
            return "recall:" + title, click(follow) if follow else None
        point = hits.get("use:" + title)
        if point and snap.self_state.cast_bar is None:
            return "use:" + title, click(point)
        return "等待任务物品图标或读条结束", None

    def service(
        self,
        snap: WorldSnapshot,
        hits: dict[str, tuple[int, int]],
        plan: TownTripPlan,
    ) -> ActionResult | None:
        now = float(snap.now)
        wants_town = (
            plan.should_return or "needs_repair" in hits or "training_due" in hits
            or snap.client_meta.get("durability_pct", 100) <= 10
        )
        if wants_town and not self.town and now >= self.town_cooldown_until:
            self.town = True
            self.origin = self.current
            self.finished_services.clear()
            self.service_failures.clear()
            self._town_unfulfilled_since = None
        if not self.town:
            return None

        tasks = self.cfg.get("services", [])
        for task in sorted(tasks, key=lambda t: t["action"] != self.pending_service):
            action = self._step_service_task(task, snap, hits, plan, now)
            if action is not None:
                return action

        if plan.should_return:
            if self._town_unfulfilled_since is None:
                self._town_unfulfilled_since = now
            if now - self._town_unfulfilled_since >= DEFAULT_TOWN_STALL_S:
                if snap.ui.screen_mode in ("vendor", "trainer"):
                    return "退出无法完成的补给窗口", Command(op="key_tap", key="ESC")
                self.abort_town_trip(now)
                return None
            return "仍有补给缺口，等待库存与背包读数", None

        self._town_unfulfilled_since = None
        if snap.ui.screen_mode in ("vendor", "trainer"):
            return "关闭服务窗口", Command(op="key_tap", key="ESC")
        if self.origin and "at:" + self.origin not in hits:
            return self.travel(self.origin, snap, hits)
        self.town = False
        return None

    def _step_service_task(
        self,
        task: dict[str, Any],
        snap: WorldSnapshot,
        hits: dict[str, tuple[int, int]],
        plan: TownTripPlan,
        now: float,
    ) -> ActionResult | None:
        name = str(task["action"])
        if name in self.finished_services or self.skipped_services.get(name, 0.0) > now:
            return None
        pending_buy = name.startswith("buy:") and self.pending_service == name
        if task.get("done") and task["done"] in hits and not pending_buy:
            self._mark_service_done(name)
            return None

        count: int | None = None
        if name.startswith("buy:"):
            item = name[4:]
            failed = "failed:" + name in hits
            if failed:
                if self.pending_service == name:
                    self.pending_service = None
                return "购买失败，等待错误提示清除并重新核价", None
            count = snap.quest_bag.items.get(item)
            if count is None:
                return "核对库存 " + item, None
            if (
                self.pending_service == name
                and self.stock_before is not None
                and count > self.stock_before
                and (
                    self.balance_before is None
                    or (
                        snap.quest_bag.gold_copper is not None
                        and snap.quest_bag.gold_copper < self.balance_before
                    )
                )
            ):
                self.pending_service = None
                self.service_failures.pop(name, None)
            if count >= task.get("stock", 1) and self.pending_service != name:
                self._mark_service_done(name)
                return None

        if (
            name.startswith("sell:")
            and self.pending_service == name
            and self.free_slots_before is not None
            and snap.quest_bag.bag_free_slots is not None
            and snap.quest_bag.bag_free_slots > self.free_slots_before
        ):
            self.pending_service = None
            self.service_failures.pop(name, None)

        if (
            name.startswith("repair")
            and self.pending_service == name
            and "needs_repair" not in hits
        ):
            self._mark_service_done(name)
            return None

        if (
            name.startswith("train:")
            and self.pending_service == name
            and "training_due" not in hits
        ):
            self._mark_service_done(name)
            return None

        if self.pending_service == name:
            if now - self.pending_service_at < self.service_ack_timeout_s:
                return "等待交易结果 " + name, None
            if name.startswith("buy:"):
                return "重新核对库存与余额 " + name, None
            # Timed out without observed change -> retry or skip cleanly instead of deadlocking
            self.pending_service = None
            fails = self.service_failures.get(name, 0) + 1
            self.service_failures[name] = fails
            if fails >= self.max_service_failures:
                self.skipped_services[name] = now + self.service_skip_cooldown_s
                return None

        button = hits.get(name)
        if button and snap.ui.screen_mode in ("vendor", "trainer"):
            fee = snap.client_meta.get("price:" + name)
            if name.startswith(("buy:", "train:", "repair")) and (
                fee is None
                or plan.spendable_copper is None
                or fee > plan.spendable_copper
            ):
                return "核对费用及预留金币", None
            if name.startswith("sell:") and (
                name[5:] in snap.quest_bag.quest_items or name[5:] in self.cfg.get("protected_items", ())
                or "protected:" + name[5:] in hits or "junk:" + name[5:] not in hits
            ):
                return "等待可出售杂物证据", None
            if name.startswith("buy:"):
                self.stock_before = count
                self.balance_before = snap.quest_bag.gold_copper
            if name.startswith("sell:"):
                self.free_slots_before = snap.quest_bag.bag_free_slots
            return "service:" + name, click(
                button, "right" if name.startswith(("buy:", "sell:")) else "left"
            )

        if snap.ui.screen_mode in ("vendor", "trainer"):
            return "关闭服务窗口", Command(op="key_tap", key="ESC")
        npc = hits.get("npc:" + task["npc"])
        if npc:
            return "访问 " + task["npc"], click(npc, "right")
        return self.travel(task["place"], snap, hits)

    def _mark_service_done(self, name: str) -> None:
        self.finished_services.add(name)
        self.service_failures.pop(name, None)
        if self.pending_service == name:
            self.pending_service = None
