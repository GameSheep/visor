"""Read-only, per-attachment diagnostics for the WoW PC loop."""

from __future__ import annotations

from collections import Counter
from dataclasses import fields

from .lamp_state import LampSnapshot, read_minimap_facing
from .tirisfal_route import angle_diff_deg, bearing_yards_deg, dist_yards


def _distance(pos, point):
    if pos is None or point is None:
        return None
    return round(dist_yards(*pos, *point), 2)


def _gain(before, after):
    return None if before is None or after is None else round(before - after, 2)


class QuestTrace:
    """Compare observations against the previous decision's fixed targets.

    A successful input call only acknowledges the backend. A subsequent frame
    may still show the old pose, so keep observations separate from receipts.
    """

    def __init__(self):
        self.prev = None
        self.window = None
        self.bypass = None
        self.last_advice = None
        self.repeats = 0

    def gap(self):
        self.prev = self.window = self.bypass = self.last_advice = None
        self.repeats = 0

    def observe(self, bot, snap, frame, now, step_id, logger, *, heading=...):
        pos = (snap.x, snap.y) if snap.has_coords else None
        if self.prev and self.prev["zone"] != snap.zone_hash:
            self.gap()
        if heading is ...:
            heading = read_minimap_facing(frame)
        route = bot.quest_route
        travel = bot.quest_travel
        points = [(n.tag, n.x, n.y) for n in route]
        wp = points[0][1:] if points else None
        npc = points[-1][1:] if points and not bot._exiting() else None
        via = travel.bypass[0] if travel.bypass else None
        aim = (via.x, via.y) if via else wp
        if aim and bot.local_subpath and bot.local_goal_id == aim:
            aim = tuple(bot.local_subpath[0])
        if bot.ghost_progress and bot.ghost_progress.via:
            aim = bot.ghost_progress.via
        if bot.terrain.points:
            aim = bot.terrain.points[0]
        bearing = round(bearing_yards_deg(*pos, *aim), 1) if aim and pos else None
        nav = dict(route=points, waypoint_yd=_distance(pos, wp), npc_yd=_distance(pos, npc),
                   via=(via.x, via.y) if via else None, aim=aim, aim_yd=_distance(pos, aim),
                   bearing_deg=bearing, measured_deg=heading, estimated_deg=bot.est_heading,
                   expected_turn_deg=round(angle_diff_deg(heading, bearing), 1)
                   if heading is not None and bearing is not None else None,
                   gps_deg=bot.last_gps_heading, gps_age_s=round(now - bot.last_gps_at, 2)
                   if bot.last_gps_heading is not None else None,
                   minimap_trusted=now >= bot.minimap_arrow_untrusted_until,
                   turn_rate_dps=round(bot.turn_rate_dps, 1),
                   bypass_left_s=round(max(0, travel.bypass_until - now), 2) if via else None,
                   scout_pending=travel.scout_at is not None)
        current = dict(step=step_id, time=now, pos=pos, zone=snap.zone_hash, heading=heading,
                       wp=wp, npc=npc, aim=aim, held=bot.w_held)
        feedback = None
        p = self.prev
        if p:
            feedback = dict(after_step=p["step"], dt_ms=round((now-p["time"])*1000),
                            moved_yd=_distance(p["pos"], pos), w_was_held=p["held"],
                            turn_deg=round(angle_diff_deg(p["heading"], heading), 1)
                            if heading is not None and p["heading"] is not None else None)
            feedback["planned_turn_deg"] = p.get("planned_turn_deg")
            feedback["prior_inputs"] = p.get("inputs", [])
            for key in ("wp", "npc", "aim"):
                feedback[key + "_gain_yd"] = _gain(_distance(p["pos"], p[key]), _distance(pos, p[key]))
        self.prev = current
        self._track_bypass(bot, current, logger)
        return nav, feedback

    def receipt(self, receipt, rate):
        if not self.prev:
            return
        commands = receipt["completed"]
        self.prev["inputs"] = [c.get("key") or c.get("button") or c["op"] for c in commands]
        turns = [c for c in commands if c["op"] == "key_tap" and c.get("key") in ("LEFT", "RIGHT")]
        if turns:
            self.prev["planned_turn_deg"] = round(sum(
                (1 if c["key"] == "RIGHT" else -1) * c["hold_ms"] * rate / 1000 for c in turns
            ), 1)

    def _track_bypass(self, bot, current, logger):
        event = next((e for e in bot.vision_events if e["event"] == "quest_bypass"), None)
        if self.bypass:
            prior = self.bypass
            dist = _distance(current["pos"], prior["wp"])
            if dist is not None:
                prior["best"] = min(prior["best"], dist)
            pending = bot.quest_travel.bypass or bot.quest_travel.return_deadline
            if event or not pending or current["wp"] != prior["wp"]:
                gain = _gain(prior["start"], dist)
                logger.write(event="bypass_result", from_step=prior["step"], source=prior["source"],
                             waypoint=prior["wp"], elapsed_s=round(current["time"] - prior["time"], 2),
                             start_yd=prior["start"], end_yd=dist, best_yd=prior["best"], gain_yd=gain)
                if gain is not None:
                    print(f"[绕行反馈] 原路点 {prior['start']:.1f} → {dist:.1f} 码，净靠近 {gain:+.1f} 码", flush=True)
                self.bypass = None
        if event:
            start = _distance(current["pos"], current["wp"])
            if start is not None:
                self.bypass = dict(current, start=start, best=start, source=event["source"])
        for e in bot.vision_events:
            if e["event"] == "vlm_scout" and e.get("action") == "quest_bypass":
                advice = (current["wp"], e.get("rel_deg"))
                self.repeats = self.repeats + 1 if advice == self.last_advice else 1
                self.last_advice = advice
                e["same_relative_angle_count"] = self.repeats

    def progress(self, logger, snap, res, now, *, finish=False):
        if not self.prev:
            return
        if self.window is None:
            self.window = dict(self.prev, turns=0, path=0.0, last=self.prev["pos"], states=Counter(),
                               level=snap.level, xp=None if snap.player_ghost else snap.xp_pct, quests=snap.quest_count, remaining=snap.quest_remaining)
        w = self.window
        if res is not None:
            w["turns"] += sum(c.op == "key_tap" and c.key in ("LEFT", "RIGHT") for c in res.commands)
            w["states"][res.state] += 1
            w["path"] += _distance(w["last"], self.prev["pos"]) or 0
            w["last"] = self.prev["pos"]
        elapsed = now - w["time"]
        if elapsed < 10 and not finish:
            return
        if not w["states"]:
            return
        net = _distance(w["pos"], w["last"])
        gain = _gain(_distance(w["pos"], w["wp"]), _distance(w["last"], w["wp"]))
        logger.write(event="progress_window", from_step=w["step"], duration_s=round(elapsed, 2),
                     path_yd=round(w["path"], 1), net_yd=net, turns=w["turns"], states=dict(w["states"]),
                     original_waypoint=w["wp"], waypoint_gain_yd=gain, level=[w["level"], snap.level],
                     xp=[w["xp"], None if snap.player_ghost else snap.xp_pct], quests=[w["quests"], snap.quest_count],
                     remaining=[w["remaining"], snap.quest_remaining])
        distance = "坐标不足" if net is None else f"步行约{w['path']:.1f}码，净位移{net:.1f}码"
        closure = "" if gain is None else f"，原路点净靠近{gain:+.1f}码"
        if w["wp"] != self.prev["wp"]:
            closure += "（路点已切换）"
        xp_text = ("灵魂状态，经验不可读" if snap.player_ghost or w["xp"] is None
                   else f"经验{w['xp']}%→{snap.xp_pct}%")
        print(f"[进度 {elapsed:.0f}秒] {distance}{closure}，计划转向{w['turns']}次，"
              f"等级{w['level']}→{snap.level}，{xp_text}，"
              f"任务数{w['quests']}→{snap.quest_count}，剩余{w['remaining']}→{snap.quest_remaining}", flush=True)
        self.window = None

    @staticmethod
    def sensors(snap: LampSnapshot, raw, beat_age):
        # The command row includes geometry, arrays and color samples. Keep only scalar readings.
        extra = ("ready", "auto_interact", "dialog_open", "hover_friendly", "hover_npc", "hover_quest_enemy",
                 "hover_is_target", "target_dead", "target_on_me", "has_coords", "beat", "first_missing_row",
                 "strip_note", "reward_seq", "reward_code", "reward_npc", "object_needed", "service_panel")
        return dict(**{k: getattr(snap, k) for k in extra}, heartbeat_age_s=round(beat_age, 3),
                    held_fields=[f.name for f in fields(snap) if f.name != "row0"
                                 and getattr(raw, f.name) is None and getattr(snap, f.name) is not None])
