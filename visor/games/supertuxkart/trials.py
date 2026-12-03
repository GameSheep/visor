"""Post-race visual coaching and outcome-tested, per-track driving adjustments."""
from __future__ import annotations

import base64
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from ...atomic import atomic_write_json, file_lock, load_json_tolerant
from ...decision.llm_client import chat, extract_json, supports_vision_model
from .brain import lap_pct_to_sector


@dataclass
class Pass:
    sector: int
    start: float
    entry_speed: float
    full_entry: bool
    end: float | None = None
    applied: int = 0
    first_applied: float | None = None
    incident: str = ""
    samples: int = 0
    conflicting_samples: int = 0
    conflict: bool = False
    conflict_since: float | None = None
    evidence: list = field(default_factory=list)
    observation: dict = field(default_factory=dict)
    event_time: float = 0
    after: bool = False


class SectorTrials:
    """One bounded adjustment per sector. Only count completed, actually treated passes."""

    def __init__(self, directory: Path, *, endpoint=None, reviewer=chat, log=print):
        self.path = directory / "sector_trials.json"
        self.endpoint = endpoint
        self.reviewer = reviewer
        self.log = log
        self.begin_round()

    def begin_round(self):
        self.rules = load_json_tolerant(self.path, {}) or {}
        self.visits = []
        self.current = None
        self.history = deque(maxlen=7)
        self.last_frame = -math.inf
        self.last_valid = False
        self.last_position_time = -math.inf

    def interrupt(self):
        self.current = None
        self.last_valid = False
        self.history.clear()
        self.last_position_time = -math.inf

    def _event(self, visit, now, kind):
        if visit.incident or (visit.evidence and kind == "visual_conflict"):
            return
        visit.event_time = now
        if kind != "visual_conflict":
            visit.incident = kind
        if self.history:
            visit.evidence = [self.history[0], self.history[-1]]
            visit.after = False

    def observe(self, p, now, frame, *, previous_keys=()):
        valid = p.map_valid and p.map_route_valid and not (p.map_wrong_way or p.map_route_gated or p.map_teleported)
        if now - self.last_frame >= 0.32:
            self.last_frame = now
            self.history.append(cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA))
            for visit in self.visits[-2:]:
                if visit.evidence and not visit.after and now >= visit.event_time + 0.60:
                    visit.evidence.append(self.history[-1])
                    visit.after = True
        if not valid:
            self.current = None
            self.last_valid = False
            return
        sector = lap_pct_to_sector(p.map_lap_pct)
        if not self.current or sector != self.current.sector:
            forward = self.current is not None and sector == (self.current.sector + 1) % 20
            if forward:
                self.current.end = now
            self.current = Pass(sector, now, p.map_speed_px / max(0.5, p.map_scale_ratio),
                                forward or (not self.visits and p.map_lap_pct % 5 < 0.5))
            self.visits.append(self.current)
        self.last_position_time = now
        self.last_valid = True
        visit = self.current
        if not visit.evidence:
            visit.observation = dict(lap_pct=round(p.map_lap_pct, 1), speed=round(p.map_speed_px / max(0.5, p.map_scale_ratio), 1),
                                     map_steer=round(p.map_steer_deg, 1), road_steer=round(p.road_dir_deg, 1),
                                     road_conf=round(p.road_conf, 2), keys=sorted(previous_keys))
        conflict = (p.road_conf >= 0.45 and not p.road_view_invalid and abs(p.road_dir_deg) >= 18
                    and abs(p.map_steer_deg) >= 10 and p.road_dir_deg * p.map_steer_deg < 0)
        visit.samples += 1
        visit.conflicting_samples += int(conflict)
        if conflict:
            if visit.conflict_since is None:
                visit.conflict_since = now
            elif now - visit.conflict_since >= 0.45:
                visit.conflict = True
                self._event(visit, now, "visual_conflict")
        else:
            visit.conflict_since = None

    def incident(self, now, kind):
        if self.current:
            self._event(self.current, now, kind)
        elif self.visits and now - self.last_position_time < 1.0:
            # A rescue/teleport can invalidate localization on the very frame reporting the accident.
            self._event(self.visits[-1], now, kind)
        # Do not credit an adjustment when the kart crashed just after leaving its sector.
        for visit in self.visits[-2:]:
            if visit.applied and visit.end is not None and now - visit.end <= 1.0:
                self._event(visit, now, kind)

    def adjust(self, p, keys, now):
        visit = self.current
        if not visit or visit.incident or not self.last_valid:
            return keys
        rule = self.rules.get(str(visit.sector), {})
        if rule.get("status") not in ("trial", "retained"):
            return keys
        if abs(visit.entry_speed - rule["entry_speed"]) > max(2.0, 0.45 * rule["entry_speed"]):
            return keys
        if (p.road_view_invalid or p.map_off_track_px > 0.5 or p.map_banana_near
                or p.obstacle_passage or p.road_water_ratio > 0.18 or "DOWN" in keys or "V" in keys):
            return keys
        if rule["action"] == "follow_map":
            if (p.road_dir_deg * p.map_steer_deg < 0 and abs(p.map_steer_deg) >= 10
                    and abs(p.map_predicted_edge_ratio) < 0.75):
                return keys - ({"LEFT"} if p.map_steer_deg > 0 else {"RIGHT"})
        elif (p.map_speed_px / max(0.5, p.map_scale_ratio) >= max(3.5, rule["entry_speed"] * 0.85)
              and (now - visit.start) % 0.24 < 0.08):
            return keys - {"UP", "N"}
        return keys

    def mark_applied(self, now):
        if self.current:
            self.current.applied += 1
            if self.current.first_applied is None:
                self.current.first_applied = round(now - self.current.start, 3)

    def _shared_actions(self):
        # Consult other tracks only after a local incident. An imported action still needs a local trial.
        votes = {}
        for path in self.path.parent.parent.glob("*/sector_trials.json"):
            if path == self.path:
                continue
            for rule in (load_json_tolerant(path, {}) or {}).values():
                if rule.get("status") == "retained":
                    votes.setdefault((rule["trigger"], rule["action"]), set()).add(path.parent.name)
        return {pair: len(tracks) for pair, tracks in votes.items() if len(tracks) >= 2}

    def _proposal(self, visit, kind, use_cloud, shared):
        local = "follow_map" if visit.conflict else "coast"
        prior = max((pair for pair in shared if pair[0] == kind), key=shared.get, default=None)
        fallback = (prior[1], "cross_track", kind) if prior else (local, "local", kind)
        if not use_cloud or not visit.evidence:
            return fallback
        strip = cv2.hconcat(visit.evidence)
        ok, data = cv2.imencode(".jpg", strip)
        if not ok:
            return fallback
        try:
            reply = self.reviewer(self.endpoint,
                "你是赛后视觉教练。按时间顺序看赛道画面。只返回 JSON，action 选择 coast（短暂收油）、"
                "follow_map（视觉和可靠地图相反时松开反向舵）或 abstain（证据不足），reason 给出画面依据。",
                f"路段 {visit.sector}，事件 {kind}，入口速度 {visit.entry_speed:.1f}，"
                f"视觉地图持续分歧 {visit.conflict}，事件附近观测及上帧按键 {visit.observation}。图像依次为此前、事件附近及可用的后续画面。",
                image_b64=base64.b64encode(data).decode("ascii"), image_mime="image/jpeg",
                temperature=0.1, json_mode=True)
            obj = extract_json(reply)
            action = obj.get("action")
            if action in ("coast", "follow_map", "abstain"):
                return action, "visual_review", str(obj.get("reason", ""))[:200]
        except Exception as exc:
            self.log(f"[赛后识图] {type(exc).__name__}，本次使用本地证据")
        return fallback

    def finish(self, now):
        changes = {}
        audit = []
        reviewed = 0
        cloud = self.endpoint and (getattr(self.endpoint, "provider", "") == "ollama"
                                   or supports_vision_model(getattr(self.endpoint, "model", "")))
        # Judge outcomes before generating proposals. Never test a newly created rule on its own evidence.
        for visit in sorted(self.visits, key=lambda v: not bool(v.incident)):
            key = str(visit.sector)
            original = self.rules.get(key, {})
            if original.get("status") not in ("trial", "retained") or key in changes:
                continue
            if not visit.applied:
                if (visit.incident and original["status"] == "trial"
                        and abs(visit.entry_speed - original["entry_speed"]) <= max(2, 0.45 * original["entry_speed"])):
                    rule = dict(original)
                    rule["missed_incidents"] = rule.get("missed_incidents", 0) + 1
                    if rule["missed_incidents"] >= 2:
                        rule["status"] = "rejected"
                    changes[key] = rule
                    audit.append(dict(sector=visit.sector, outcome=rule["status"], applied_ticks=0,
                                      incident=visit.incident, reason="同类入口发生事故，建议没有触发"))
                continue
            if not visit.incident and (not visit.full_entry or visit.end is None or now - visit.end < 1):
                continue
            rule = dict(original)
            duration = round(visit.end - visit.start, 2) if visit.end is not None else None
            reference = rule.get("clean_time")
            conflict_rate = visit.conflicting_samples / max(1, visit.samples)
            unresolved = (rule["trigger"] == "visual_conflict" and visit.conflict
                          and conflict_rate >= 0.9 * rule.get("baseline_conflict", 1.0))
            if visit.incident or unresolved or (reference is not None and duration > reference * 1.35 + 0.5):
                rule["status"] = "rejected"
            else:
                rule["missed_incidents"] = 0
                rule["passes"] += 1
                rule["clean_time"] = duration if reference is None else min(reference, duration)
                if rule["passes"] >= 2:
                    rule["status"] = "retained"
            changes[key] = rule
            audit.append(dict(sector=visit.sector, outcome=rule["status"], applied_ticks=visit.applied,
                              incident=visit.incident, duration=duration, conflict_rate=round(conflict_rate, 2),
                              first_applied_s=visit.first_applied, action=rule["action"]))
        shared = self._shared_actions()
        seen = set()
        for visit in sorted(self.visits, key=lambda v: not bool(v.incident)):
            key = str(visit.sector)
            if key in seen or key in changes or not (visit.incident or visit.conflict):
                continue
            seen.add(key)
            previous = self.rules.get(key, {})
            if previous.get("status") in ("trial", "retained"):
                continue
            kind = visit.incident or "visual_conflict"
            use_cloud = bool(cloud and reviewed < 3 and visit.evidence)
            reviewed += int(use_cloud)
            action, source, reason = self._proposal(visit, kind, use_cloud, shared)
            if action == "abstain":
                audit.append(dict(sector=visit.sector, outcome="insufficient_evidence", reason=reason))
                continue
            if action in previous.get("attempted", []):
                if action == "follow_map" and "coast" not in previous["attempted"]:
                    action, source, reason = "coast", "local", "上一策略失效，试验提前收油"
                elif action == "coast" and visit.conflict and "follow_map" not in previous["attempted"]:
                    action, source, reason = "follow_map", "local", "收油失效且视觉与地图分歧，试验抑制反向舵"
                else:
                    continue
            clean_time = (visit.end - visit.start if visit.full_entry and visit.end is not None
                          and not visit.incident else None)
            changes[key] = dict(status="trial", action=action, source=source, reason=reason, trigger=kind,
                                entry_speed=round(visit.entry_speed, 2), passes=0, clean_time=clean_time,
                                baseline_conflict=visit.conflicting_samples / max(1, visit.samples),
                                attempted=[*previous.get("attempted", []), action])
            audit.append(dict(sector=visit.sector, outcome="proposed", action=action, reason=reason))
        if changes:
            with file_lock(self.path.with_suffix(".lock")):
                latest = load_json_tolerant(self.path, {}) or {}
                for key, change in changes.items():
                    if latest.get(key) == self.rules.get(key):
                        latest[key] = change
                    else:
                        audit = [row for row in audit if str(row["sector"]) != key]
                atomic_write_json(self.path, latest)
                self.rules = latest
        tried = {row["sector"] for row in audit}
        for key, rule in self.rules.items():
            visits = [visit for visit in self.visits if str(visit.sector) == key]
            if visits and int(key) not in tried and rule["status"] == "trial":
                audit.append(dict(sector=int(key), outcome="pending", applied_ticks=sum(v.applied for v in visits),
                                  reason="等待适用条件或完整通过记录"))
        for row in audit:
            self.log(f"[路段验证] {row}")
        return {"reviews": reviewed, "events": audit}
