"""Self-evolving Experience Memory + On-Demand Async LLM/VLM Coach for WoW 1.12.

Closes the learning loop missing from static bots:
  1. ProgressMonitor detects REAL long-horizon stagnation (small-area oscillation,
     zero XP/kill/quest progress, idle staring, repeated deaths in same zone).
  2. ExperienceMemory (`profiles/wow-map/experiences.json`) is checked FIRST (<0.5ms,
     0 LLM calls): if a previously verified solution exists for this situation, it is
     replayed immediately!
  3. Only on NOVEL unresolved anomalies does WoWLLMCoach run in a background thread
     (never blocking gameplay), diagnose the screenshot + state trace, and propose a
     whitelisted recovery plan.
  4. Outcome Verification: after executing the plan, ProgressMonitor checks whether
     real progress resumed (escaped trap / XP grew / idle cleared). Verified wins are
     saved permanently to ExperienceMemory AND logged to `logs/wow-evolution-backlog.jsonl`
     for permanent algorithm upgrades.
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
import urllib.request

import cv2
import numpy as np

from visor.decision.opencode_go import (
    OPENCODE_GO_API_KEY_ENV,
    OPENCODE_GO_BASE_URL,
    OPENCODE_GO_MODEL,
    is_deepseek_url,
    is_opencode_url,
    request_headers,
)
from .tirisfal_route import TIRISFAL_YARDS_PER_UNIT, dist_yards
from .failure_memory import FailureMemory, action_key
from .ui_recovery import UIModalMemory
from .transfer_memory import (
    DetourMemory,
    HabitMemory,
    PORTABLE_POLICIES,
    PolicyMemory,
    classify_situation,
    policy_key,
)

_SAFE_KEYS = frozenset({"W", "A", "S", "D", "Q", "E", "SPACE", "ESC", "LEFT", "RIGHT", "TAB"})
QUEST_SPATIAL_KINDS = frozenset(
    {
        "enter_doorway",
        "circle_building",
        "scan_interior",
        "climb_stairs",
        "descend_stairs",
        "approach_npc",
        "exit_building",
    }
)
_SAFE_OBJECTIVE_KINDS = frozenset(
    {
        "quest_area",
        "quest_npc",
        "landmark",
        "grind_area",
        "mob_camp",
        "road_explore",
        "exit_door",
        "avoid_terrain",
        "escape_dir",
        *QUEST_SPATIAL_KINDS,
    }
)


def load_env_file(path: str | Path | None = None) -> dict[str, str]:
    """Read simple KEY=VALUE lines from a local .env file (zero external deps, UTF-8/BOM safe)."""
    candidates = [Path(path)] if path is not None else [Path(".env"), Path(__file__).resolve().parents[3] / ".env"]
    loaded: dict[str, str] = {}
    for p in candidates:
        if not p.is_file():
            continue
        for raw in p.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1].strip()
            if k and v:
                loaded[k] = v
        break
    return loaded
_SAFE_PLAN_TYPES = frozenset(
    {
        "macro_keys",
        "detour_xy",
        "set_objective",
        "mark_danger",
        "switch_band",
        "click_world",
        "clear_and_unstuck",
        "use_hearthstone",
    }
)


@dataclass
class VisualObjective:
    """High-priority persistent visual goal issued by VLM/LLM or OpenCV beacon.

    Anchored in world map coordinates (projected from relative visual angle + distance,
    e.g. "+15 deg, ~60 yd = quest area") so that temporary interruptions — obstacles,
    3D cliffs/pits, combat, looting, or resting — NEVER discard the objective. Once the
    interruption clears, CleanBot automatically replans and resumes toward this target!
    """

    objective_id: str
    kind: str  # quest_area | quest_npc | landmark | grind_area | escape_dir
    description: str
    source: str  # "vlm" | "llm" | "opencv_beacon"
    target_x: float
    target_y: float
    compass_bearing_deg: float
    est_dist_yd: float
    priority: int = 100
    arrive_radius_yd: float = 10.0
    remaining_walk_s: float = 8.0  # works even in zero-GPS games: counts active forward W seconds!
    created_at: float = 0.0
    expires_at: float = 0.0
    last_progress_at: float = 0.0
    best_dist_yd: float = float("inf")
    interrupt_count: int = 0
    reroutes: int = 0
    rel_deg: float = 0.0
    is_quest_mob: bool = False
    combat_style: str = "melee"  # melee | cautious | avoid
    mob_label: str = ""
    memory_entry_id: str = ""  # non-empty when recalled from VisualSceneMemory
    structural_habit_id: str = ""  # non-empty when recalled from StructuralMemory
    source_frame_fp: Any = None  # VisualFingerprint of the frame that produced this objective
    source_heading_deg: float | None = None
    source_x: float = 0.0
    source_y: float = 0.0
    hypothesis: str = ""
    floor_hint: str = "unknown"  # outside | 1F | 2F_up | basement_down | unknown
    is_indoor: bool | None = None
    scan_dir: int = 1
    scan_steps: int = 0
    authority: str = "normal"  # normal | high | directive
    request_tag: str = "scout"  # scout | quest_nav | stall_rescue


def project_visual_objective(
    *,
    cur_x: float,
    cur_y: float,
    cur_heading_deg: float | None,
    rel_deg: float | None = None,
    dist_yd: float = 55.0,
    target_x: float | None = None,
    target_y: float | None = None,
    kind: str = "quest_area",
    description: str = "",
    source: str = "vlm",
    now: float = 0.0,
    arrive_radius_yd: float = 10.0,
    ttl_s: float = 180.0,
    priority: int = 100,
    aspect: tuple[float, float] = TIRISFAL_YARDS_PER_UNIT,
    is_quest_mob: bool = False,
    combat_style: str = "melee",
    mob_label: str = "",
    memory_entry_id: str = "",
    structural_habit_id: str = "",
    source_frame_fp: Any = None,
    hypothesis: str = "",
    floor_hint: str = "unknown",
    is_indoor: bool | None = None,
    scan_dir: int = 1,
    scan_steps: int = 0,
    authority: str = "normal",
    request_tag: str = "scout",
) -> VisualObjective | None:
    """Build a world-anchored persistent VisualObjective from either (rel_deg, dist_yd) or (target_x, target_y)."""
    clean_kind = kind if kind in _SAFE_OBJECTIVE_KINDS else "quest_area"
    clean_arr = float(max(2.5, min(18.0, arrive_radius_yd)))
    clean_ttl = float(max(15.0, min(360.0, ttl_s)))
    saved_rel = 0.0
    if target_x is not None and target_y is not None:
        tx, ty = float(target_x), float(target_y)
        if not (0.5 <= tx <= 99.5 and 0.5 <= ty <= 99.5):
            return None
        dx_yd = (tx - cur_x) * aspect[0]
        dy_yd = (ty - cur_y) * aspect[1]
        bearing = (math.degrees(math.atan2(dx_yd, -dy_yd)) + 360.0) % 360.0
        est_d = max(1.0, math.hypot(dx_yd, dy_yd))
        if cur_heading_deg is not None:
            saved_rel = (bearing - float(cur_heading_deg) + 180.0) % 360.0 - 180.0
    else:
        if rel_deg is None:
            if clean_kind == "scan_interior":
                rel_deg = 0.0
            else:
                return None
        rdeg = float(max(-180.0, min(180.0, rel_deg)))
        saved_rel = rdeg
        min_d = 4.0 if clean_kind in QUEST_SPATIAL_KINDS else 8.0
        est_d = float(max(min_d, min(180.0, dist_yd)))
        base_hdg = float(cur_heading_deg) if cur_heading_deg is not None else 0.0
        bearing = (base_hdg + rdeg) % 360.0
        rad = math.radians(bearing)
        if 0.5 <= cur_x <= 99.5 and 0.5 <= cur_y <= 99.5:
            tx = max(0.5, min(99.5, cur_x + est_d * math.sin(rad) / aspect[0]))
            ty = max(0.5, min(99.5, cur_y - est_d * math.cos(rad) / aspect[1]))
        else:
            tx, ty = 0.0, 0.0
    # Never let arrive_radius >= est_d (prevents instant tick-1 "already arrived" spam on 8 yd targets!)
    min_arr = 2.5 if clean_kind in QUEST_SPATIAL_KINDS else 3.5
    clean_arr = round(min(clean_arr, max(min_arr, est_d * 0.45)), 1)
    oid = f"vis_{clean_kind}_{int(tx * 10)}_{int(ty * 10)}_{int(now * 10) % 10000}"
    desc = (description or f"视觉持续目标({clean_kind})").strip()[:120]
    walk_s = round(max(2.0, min(35.0, est_d / 6.2)), 1)
    cstyle = combat_style if combat_style in ("melee", "cautious", "avoid") else "melee"
    clean_floor = (
        floor_hint
        if floor_hint in ("outside", "1F", "2F_up", "basement_down", "unknown")
        else "unknown"
    )
    clean_auth = authority if authority in ("normal", "high", "directive") else "normal"
    clean_scan_dir = -1 if int(scan_dir or 1) < 0 else 1
    clean_scan_steps = int(max(0, min(6, int(scan_steps or (4 if clean_kind == "scan_interior" else 0)))))
    return VisualObjective(
        objective_id=oid,
        kind=clean_kind,
        description=desc,
        source=source,
        target_x=round(tx, 2),
        target_y=round(ty, 2),
        compass_bearing_deg=round(bearing, 1),
        est_dist_yd=round(est_d, 1),
        priority=int(priority),
        arrive_radius_yd=clean_arr,
        remaining_walk_s=walk_s,
        created_at=now,
        expires_at=now + clean_ttl,
        last_progress_at=now,
        best_dist_yd=round(est_d, 1),
        rel_deg=round(saved_rel, 1),
        is_quest_mob=bool(is_quest_mob),
        combat_style=cstyle,
        mob_label=str(mob_label or "")[:60],
        memory_entry_id=str(memory_entry_id or ""),
        structural_habit_id=str(structural_habit_id or ""),
        source_frame_fp=source_frame_fp,
        source_heading_deg=round(float(cur_heading_deg), 1) if cur_heading_deg is not None else None,
        source_x=round(float(cur_x), 2),
        source_y=round(float(cur_y), 2),
        hypothesis=str(hypothesis or "")[:140],
        floor_hint=clean_floor,
        is_indoor=is_indoor if isinstance(is_indoor, bool) else None,
        scan_dir=clean_scan_dir,
        scan_steps=clean_scan_steps,
        authority=clean_auth,
        request_tag=str(request_tag or "scout")[:24],
    )


@dataclass
class QuestSpatialJournal:
    """Stateful spatial hypothesis ledger for multi-step quest NPC search (outside -> door -> 1F -> 2F/basement)."""

    zone_hash: int = 0
    target_xy: tuple[float, float] | None = None
    label: str = ""
    phase: str = "outdoor_approach"
    floor_hint: str = "outside"
    is_indoor: bool = False
    checked_floors: list[str] = field(default_factory=list)
    checked_history: list[str] = field(default_factory=list)
    action_trace: list[dict[str, Any]] = field(default_factory=list)
    entry_pos: tuple[float, float] | None = None
    entry_bearing_deg: float | None = None
    last_hypothesis: str = ""
    vlm_turns: int = 0
    indoor_empty_turns: int = 0
    exited_empty_1f: bool = False
    updated_at: float = 0.0

    def sync_target(self, zone_hash: int, target_xy: tuple[float, float] | None, label: str, now: float) -> None:
        if target_xy is None:
            return
        if (
            self.target_xy is None
            or self.zone_hash != zone_hash
            or dist_yards(self.target_xy[0], self.target_xy[1], target_xy[0], target_xy[1], zone_hash=zone_hash) > 14.0
        ):
            self.zone_hash = zone_hash
            self.target_xy = (round(target_xy[0], 2), round(target_xy[1], 2))
            self.label = label
            self.phase = "outdoor_approach"
            self.floor_hint = "outside"
            self.is_indoor = False
            self.checked_floors.clear()
            self.checked_history.clear()
            self.action_trace.clear()
            self.entry_pos = None
            self.entry_bearing_deg = None
            self.last_hypothesis = ""
            self.vlm_turns = 0
            self.indoor_empty_turns = 0
            self.exited_empty_1f = False
            self.updated_at = now
        else:
            self.label = label or self.label

    def _append_note(self, text: str) -> None:
        clean = str(text or "").strip()[:120]
        if not clean:
            return
        if self.checked_history and self.checked_history[-1] == clean:
            return
        self.checked_history.append(clean)
        if len(self.checked_history) > 8:
            del self.checked_history[:-8]

    def mark_floor_checked(self, floor: str, note: str = "") -> None:
        fl = floor or self.floor_hint or "unknown"
        if fl not in self.checked_floors:
            self.checked_floors.append(fl)
        if note:
            self._append_note(note)

    def record_vlm_directive(
        self,
        *,
        kind: str,
        rel_deg: float,
        dist_yd: float,
        compass_bearing_deg: float,
        hypothesis: str,
        floor_hint: str,
        is_indoor: bool | None,
        pos: tuple[float, float] | None,
        now: float,
        indoor_minimap: bool | None = None,
    ) -> None:
        self.vlm_turns += 1
        self.updated_at = now
        # Minimap ground truth ALWAYS overrides a VLM's projected destination floor ("outside")
        # so the journal never tells the next VLM turn we are outside while still inside on a ramp!
        if indoor_minimap is True:
            self.is_indoor = True
            if floor_hint in ("1F", "2F_up", "basement_down"):
                self.floor_hint = floor_hint
            elif self.floor_hint == "outside":
                self.floor_hint = "1F"
        else:
            if isinstance(is_indoor, bool):
                self.is_indoor = is_indoor
            if floor_hint and floor_hint != "unknown":
                if not (self.is_indoor and floor_hint == "outside" and kind == "exit_building"):
                    self.floor_hint = floor_hint
        if hypothesis:
            self.last_hypothesis = hypothesis[:140]
        phase_map = {
            "enter_doorway": "entering_doorway",
            "circle_building": "finding_entrance",
            "scan_interior": "searching_1f" if self.floor_hint in ("1F", "outside", "unknown") else "searching_upper_lower",
            "climb_stairs": "climbing_stairs",
            "descend_stairs": "descending_stairs",
            "approach_npc": "approaching_npc",
            "exit_building": "exiting",
        }
        if kind in phase_map:
            self.phase = phase_map[kind]
        if kind == "enter_doorway" and pos is not None and self.entry_pos is None:
            self.entry_pos = (round(pos[0], 2), round(pos[1], 2))
            self.entry_bearing_deg = round(compass_bearing_deg, 1)
        if self.is_indoor and kind in ("scan_interior", "approach_npc"):
            self.indoor_empty_turns += 1
        elif kind in ("exit_building", "climb_stairs", "descend_stairs"):
            self.indoor_empty_turns = 0
        self.action_trace.append(
            {
                "kind": kind,
                "bearing": round(compass_bearing_deg, 1),
                "dist_yd": round(dist_yd, 1),
                "pos": [round(pos[0], 2), round(pos[1], 2)] if pos else None,
                "floor": self.floor_hint,
            }
        )
        if len(self.action_trace) > 10:
            del self.action_trace[:-10]
        p_str = f"({pos[0]:.2f},{pos[1]:.2f})" if pos else ""
        self._append_note(f"VLM[{kind}]@{p_str} 偏{rel_deg:+.0f}°/{dist_yd:.0f}码: {hypothesis or kind}")

    def record_outcome(
        self,
        *,
        kind: str,
        succeeded: bool,
        detail: str,
        pos: tuple[float, float] | None,
        now: float,
        indoor_now: bool | None = None,
    ) -> None:
        self.updated_at = now
        if isinstance(indoor_now, bool):
            self.is_indoor = indoor_now
            if indoor_now and self.floor_hint == "outside":
                self.floor_hint = "1F"
        tag = "完成" if succeeded else "受阻"
        p_str = f"至({pos[0]:.2f},{pos[1]:.2f})" if pos else ""
        self._append_note(f"执行[{kind}]{tag}{p_str}: {detail}")
        if kind == "enter_doorway" and succeeded:
            self.is_indoor = True
            if self.floor_hint == "outside":
                self.floor_hint = "1F"
            self.phase = "searching_1f"
        elif kind == "climb_stairs" and succeeded:
            self.is_indoor = True
            self.floor_hint = "2F_up"
            self.phase = "searching_upper_lower"
        elif kind == "descend_stairs" and succeeded:
            self.is_indoor = True
            self.floor_hint = "basement_down"
            self.phase = "searching_upper_lower"
        elif kind == "exit_building" and succeeded:
            if indoor_now is True:
                # Still inside building (e.g. walked into an interior side corridor or spiral ramp!)
                self.is_indoor = True
                if self.floor_hint == "outside":
                    self.floor_hint = "1F"
                self.phase = "seeking_stairs"
                self._append_note("走出1F主厅后仍在建筑内部(小地图黑底)，注意观察是否已进入侧廊/旋转坡道上二楼")
            else:
                self.is_indoor = False
                self.exited_empty_1f = True
                self.floor_hint = "outside"
                self.phase = "finding_entrance"
                self._append_note("已走出空1F大厅回到屋外，NPC在二楼/地下，需绕建筑寻找通往二楼的外部楼梯/斜坡或地下入口")

    def must_exit_empty_1f(self, *, indoor_minimap: bool, visible_markers: int) -> bool:
        return bool(
            visible_markers == 0
            and (self.is_indoor or indoor_minimap)
            and self.floor_hint in ("1F", "unknown", "outside")
            and ("1F" in self.checked_floors or self.indoor_empty_turns >= 2)
        )

    def to_context_dict(
        self,
        *,
        pos: tuple[float, float] | None,
        target_dist_yd: float | None,
        target_bearing_deg: float | None,
        cur_heading_deg: float | None,
        indoor_minimap: bool,
        visible_markers: int,
        access_hint: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rel_to_target = None
        if target_bearing_deg is not None and cur_heading_deg is not None:
            rel_to_target = round(((target_bearing_deg - cur_heading_deg + 180.0) % 360.0) - 180.0, 1)
        effective_indoor = bool(indoor_minimap or self.is_indoor)
        effective_floor = (
            "1F" if (indoor_minimap and self.floor_hint == "outside") else self.floor_hint
        )
        must_exit = self.must_exit_empty_1f(indoor_minimap=indoor_minimap, visible_markers=visible_markers)
        ctx: dict[str, Any] = {
            "quest_label": self.label,
            "target_xy": list(self.target_xy) if self.target_xy else None,
            "target_dist_yd": round(target_dist_yd, 1) if target_dist_yd is not None else None,
            "target_rel_deg": rel_to_target,
            "search_phase": self.phase,
            "floor_hint": effective_floor,
            "indoor_state": effective_indoor,
            "minimap_indoor_confirmed": bool(indoor_minimap),
            "visible_3d_quest_markers": int(visible_markers),
            "checked_floors": list(self.checked_floors),
            "checked_history": list(self.checked_history[-6:]),
            "vlm_turns": self.vlm_turns,
            "must_exit_empty_room": must_exit,
            "exited_empty_1f_seek_stairs": self.exited_empty_1f,
        }
        if must_exit:
            ctx["urgent_rule"] = (
                "1F大厅已证实没有头顶黄问号的任务NPC！严禁再靠近无黄标普通难民/路人或原地环视；"
                "若看到室内上升坡道/带雕花栏杆的旋转斜坡/楼梯，立刻输出climb_stairs顺坡道中线上二楼；"
                "若四周封闭无楼梯立刻输出exit_building朝明亮拱门出门找上楼路！"
            )
        elif self.exited_empty_1f and not effective_indoor:
            ctx["urgent_rule"] = (
                "已查空一楼大厅且已回到屋外，不要再走回同一个1F空门洞！请绕建筑外墙(circle_building)寻找通往二楼的外部楼梯/斜坡或地下室入口！"
            )
        if self.last_hypothesis:
            ctx["last_hypothesis"] = self.last_hypothesis
        if access_hint:
            ctx["learned_building_access"] = access_hint
        if pos is not None:
            ctx["cur_pos"] = [round(pos[0], 2), round(pos[1], 2)]
        return ctx


class QuestAccessMemory:
    """Persistent memory of how to enter buildings/floors for specific quest NPCs."""

    def __init__(self, path: str | Path | None = "profiles/wow-map/quest_access.json") -> None:
        self.path = Path(path) if path is not None else None
        self.entries: dict[str, dict[str, Any]] = {}
        self._load()

    @staticmethod
    def _key(zone_hash: int, target_xy: tuple[float, float]) -> str:
        return f"{int(zone_hash)}:{round(float(target_xy[0]) * 2.0) / 2.0:.1f},{round(float(target_xy[1]) * 2.0) / 2.0:.1f}"

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), dict):
                self.entries = data["entries"]
        except Exception:
            self.entries = {}

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"version": 1, "entries": self.entries}, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except Exception:
            pass

    def remember(
        self,
        *,
        zone_hash: int,
        target_xy: tuple[float, float],
        entry_pos: tuple[float, float] | None,
        entry_bearing_deg: float | None,
        floor_hint: str,
        steps: list[str],
        note: str,
        now: float,
    ) -> dict[str, Any]:
        k = self._key(zone_hash, target_xy)
        prev = self.entries.get(k) or {}
        wins = int(prev.get("wins", 0)) + 1
        rec = {
            "zone_hash": int(zone_hash),
            "target_xy": [round(target_xy[0], 2), round(target_xy[1], 2)],
            "entry_pos": [round(entry_pos[0], 2), round(entry_pos[1], 2)] if entry_pos else prev.get("entry_pos"),
            "entry_bearing_deg": round(float(entry_bearing_deg), 1) if entry_bearing_deg is not None else prev.get("entry_bearing_deg"),
            "floor_hint": floor_hint if floor_hint and floor_hint != "unknown" else prev.get("floor_hint", "unknown"),
            "steps": list(steps[-6:]) if steps else prev.get("steps", []),
            "note": str(note or prev.get("note", ""))[:140],
            "wins": wins,
            "updated_at": round(float(now), 1),
        }
        self.entries[k] = rec
        self.save()
        return rec

    def recall(self, zone_hash: int, target_xy: tuple[float, float] | None) -> dict[str, Any] | None:
        if target_xy is None:
            return None
        rec = self.entries.get(self._key(zone_hash, target_xy))
        if rec is not None:
            return dict(rec)
        # Fallback: nearest remembered target within 10 yd in same zone
        best: dict[str, Any] | None = None
        best_d = 10.0
        for item in self.entries.values():
            if int(item.get("zone_hash", -1)) != int(zone_hash):
                continue
            txy = item.get("target_xy")
            if not isinstance(txy, list) or len(txy) != 2:
                continue
            d = dist_yards(target_xy[0], target_xy[1], float(txy[0]), float(txy[1]), zone_hash=zone_hash)
            if d < best_d:
                best_d = d
                best = item
        return dict(best) if best is not None else None


def compose_vlm_image(frame: np.ndarray, *, include_minimap_zoom: bool = False) -> np.ndarray:
    """Build a crisp native-aspect frame for VLM (plus 2.5x minimap + quest-tracker sidebar in quest_nav)."""
    fh, fw = frame.shape[:2]
    target_w = 960
    target_h = max(360, min(640, int(round(target_w * fh / max(1, fw)))))
    main = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
    if not include_minimap_zoom or fw < 480 or fh < 360:
        return main

    side_w = 260
    canvas = np.zeros((target_h, target_w + 4 + side_w, 3), dtype=np.uint8)
    canvas[:, :target_w] = main
    canvas[:, target_w : target_w + 4] = (32, 32, 36)

    # Top panel: 2.5x zoomed minimap (top-right corner)
    mm_y0, mm_y1 = int(fh * 0.03), int(fh * 0.34)
    mm_x0, mm_x1 = int(fw * 0.835), int(fw * 0.996)
    mm_roi = frame[mm_y0:mm_y1, mm_x0:mm_x1]
    top_h = min(side_w, target_h // 2 - 4)
    if mm_roi.size > 0 and top_h > 20:
        mm_zoom = cv2.resize(mm_roi, (side_w, top_h), interpolation=cv2.INTER_CUBIC)
        canvas[:top_h, target_w + 4 :] = mm_zoom

    # Bottom panel: zoomed quest tracker (top-left CinderQuest / classic tracker)
    qt_y0, qt_y1 = int(fh * 0.12), int(fh * 0.38)
    qt_x0, qt_x1 = int(fw * 0.002), int(fw * 0.175)
    qt_roi = frame[qt_y0:qt_y1, qt_x0:qt_x1]
    bot_y0 = top_h + 6
    bot_h = target_h - bot_y0
    if qt_roi.size > 0 and bot_h > 20:
        qt_zoom = cv2.resize(qt_roi, (side_w, bot_h), interpolation=cv2.INTER_CUBIC)
        canvas[bot_y0:target_h, target_w + 4 :] = qt_zoom
    return canvas


@dataclass
class ProgressAnomaly:
    kind: str  # SMALL_AREA_STUCK | NO_XP_PROGRESS | IDLE_STARING | REPEATED_DEATH | STUCK_IN_STATE | VISOR_LOST
    zone_hash: int
    x: float
    y: float
    level: int
    xp_pct: int
    quests: int
    kills: int
    recent_states: list[str]
    detail: str
    detected_at: float
    failed_attempts: list[str] = field(default_factory=list)
    # Historical evidence never increments the current escalation counter.
    failed_sites: dict[str, int] = field(default_factory=dict)
    policy_summary: dict[str, Any] = field(default_factory=dict)
    policy_advice: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperienceRecipe:
    recipe_id: str
    zone_hash: int
    anomaly_kind: str
    x: float
    y: float
    radius_yd: float
    plan_type: str
    plan_args: dict[str, Any]
    diagnosis: str
    source: str = "heuristic"  # "llm" | "heuristic"
    wins: int = 0
    fails: int = 0
    last_used_at: float = 0.0
    consecutive_failures: int = 0
    verified_since_upgrade: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperienceRecipe":
        return cls(
            recipe_id=str(data["recipe_id"]),
            zone_hash=int(data.get("zone_hash", 0)),
            anomaly_kind=str(data["anomaly_kind"]),
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
            radius_yd=float(data.get("radius_yd", 24.0)),
            plan_type=str(data["plan_type"]),
            plan_args=dict(data.get("plan_args", {})),
            diagnosis=str(data.get("diagnosis", "")),
            source=str(data.get("source", "heuristic")),
            wins=int(data.get("wins", 0)),
            fails=int(data.get("fails", 0)),
            consecutive_failures=int(data.get("consecutive_failures",0)),
            verified_since_upgrade=bool(data.get("verified_since_upgrade",False)),
            last_used_at=float(data.get("last_used_at", 0.0)),
        )


class ExperienceMemory:
    """Persistent experience store: replays verified fixes in <0.5ms without calling LLM."""

    MAX_RECIPES = 160
    ZERO_WIN_TTL_S = 7 * 86400.0

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        save_min_interval_s: float = 0.0,
    ) -> None:
        self.failures = FailureMemory()
        self.detours = DetourMemory()
        self.habits = HabitMemory()
        self.policies = PolicyMemory()
        self.ui_modals = UIModalMemory()
        self.path = Path(path) if path is not None else None
        self.recipes: list[ExperienceRecipe] = []
        self.dirty = False
        self.save_min_interval_s = max(0.0, float(save_min_interval_s))
        self._last_saved_wall = 0.0
        if self.path is not None and self.path.is_file():
            self.load(self.path)

    @staticmethod
    def _normalize_ts(val: float, load_wall: float) -> float:
        """Convert legacy monotonic uptime timestamps (< 1e9) to historical wall-clock epoch."""
        ts = float(val or 0.0)
        if 0.0 < ts < 1_000_000_000.0:
            return load_wall - 86400.0 + min(86000.0, ts / 1000.0)
        return ts

    def _maybe_save(self, *, force: bool = False) -> None:
        if self.path is None or not self.dirty:
            return
        now_wall = time.time()
        if force or self.save_min_interval_s <= 0.0 or (now_wall - self._last_saved_wall) >= self.save_min_interval_s:
            self.save(self.path)

    def prune_recipes(
        self,
        *,
        max_recipes: int | None = None,
        max_zero_win_age_s: float | None = None,
        now_wall: float | None = None,
    ) -> int:
        """Drop expired 0-win zombie recipes and cap total recipe count while keeping winners."""
        cap = int(max_recipes if max_recipes is not None else self.MAX_RECIPES)
        ttl = float(max_zero_win_age_s if max_zero_win_age_s is not None else self.ZERO_WIN_TTL_S)
        wall = float(now_wall if now_wall is not None else time.time())
        before = len(self.recipes)
        kept: list[ExperienceRecipe] = []
        for r in self.recipes:
            if (
                r.wins == 0
                and r.last_used_at >= 1_000_000_000.0
                and (wall - r.last_used_at) > ttl
            ):
                continue
            kept.append(r)
        if cap > 0 and len(kept) > cap:
            kept.sort(
                key=lambda r: (
                    1 if (r.wins > r.fails and r.consecutive_failures < 2) else 0,
                    1 if r.verified_since_upgrade else 0,
                    r.wins - r.fails,
                    r.last_used_at,
                ),
                reverse=True,
            )
            kept = kept[:cap]
        removed = before - len(kept)
        if removed > 0:
            self.recipes = kept
            self.dirty = True
        return removed

    def load(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_file():
            return
        load_wall = time.time()
        data = json.loads(p.read_text(encoding="utf-8"))
        self.recipes = []
        for raw in data.get("recipes", []):
            rec = ExperienceRecipe.from_dict(raw)
            rec.last_used_at = self._normalize_ts(rec.last_used_at, load_wall)
            self.recipes.append(rec)
        self.failures = FailureMemory(data.get("local_failures",()))
        self.detours = DetourMemory(data.get("detours", []))
        self.habits = HabitMemory(data.get("habits", []))
        self.policies = PolicyMemory(data.get("policies", []))
        self.ui_modals = UIModalMemory.from_dict(data.get("ui_modals"))
        self.dirty = False
        if "local_failures" not in data:
            # Legacy timestamps are process-relative. Only corroborating
            # failed attempts near one another warrant a short initial veto.
            legacy = FailureMemory()
            for r in self.recipes:
                if r.wins or not r.fails or not r.x or not r.y:
                    continue
                for _ in range(min(r.fails,2)):
                    legacy.settle(r.zone_hash,action_key(r),(r.x,r.y),False)
            for f in legacy.items:
                if f.count>=2 and not any(r.wins>r.fails and
                        f.matches(r.zone_hash,action_key(r),(r.x,r.y),None) for r in self.recipes):
                    f.count=2
                    self.failures.items.append(f)
            self.dirty = True

    def save(self, path: str | Path | None = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None:
            return
        self.prune_recipes()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 5,
            "detours": self.detours.dump(),
            "habits": self.habits.dump(),
            "policies": self.policies.dump(),
            "local_failures": self.failures.dump(),
            "ui_modals": self.ui_modals.dump(),
            "count": len(self.recipes),
            "recipes": [r.to_dict() for r in self.recipes],
        }
        temp = target.with_name(target.name+".tmp")
        temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, target)
        self._last_saved_wall = time.time()
        self.dirty = False

    def settle_local(self,zone,action,pos,success,bearing=None):
        f=self.failures.settle(zone,action,pos,success,bearing)
        if f:
            self.dirty=True
            self._maybe_save()
        return f

    def failed_sites(self, anomaly: ProgressAnomaly) -> dict[str, int]:
        """Count spatially independent other sites (>=25 yd) with zero wins per policy family."""
        if not anomaly.zone_hash or not anomaly.x or not anomaly.y:
            return {}
        situation = classify_situation(anomaly.recent_states)
        local, same_sites, cross_sites, fresh_zone_wins = self.policies.stats(
            anomaly.zone_hash, anomaly.kind, situation, (anomaly.x, anomaly.y)
        )
        # Collect all candidate policy families present in legacy recipes or fresh trials.
        families: set[str] = set(same_sites.keys()) | set(cross_sites.keys())
        legacy_by_pol: dict[str, list[ExperienceRecipe]] = {}
        for r in self.recipes:
            if (r.zone_hash == anomaly.zone_hash and r.anomaly_kind == anomaly.kind
                    and 0 < r.x < 100 and 0 < r.y < 100):
                pol = policy_key(r.plan_type, r.plan_args)
                families.add(pol)
                legacy_by_pol.setdefault(pol, []).append(r)

        result: dict[str, int] = {}
        for pol in sorted(families):
            if local.get(pol) is True or pol in fresh_zone_wins:
                continue
            legacy_recs = legacy_by_pol.get(pol, [])
            fresh_fail_sites: list[tuple[float, float]] = [(anomaly.x, anomaly.y)]
            for pos, ok in same_sites.get(pol, {}).items():
                if not ok and all(dist_yards(*pos, *p, zone_hash=anomaly.zone_hash) >= 25 for p in fresh_fail_sites):
                    fresh_fail_sites.append(pos)
            # Fresh situation-matched PolicyMemory failures (>=4 independent sites, 0 fresh wins)
            # override ancient unverified legacy wins; otherwise preserve strict legacy zero-win rule.
            fresh_overwhelming = len(fresh_fail_sites) >= 5
            if not fresh_overwhelming and any(r.wins for r in legacy_recs):
                continue
            if fresh_overwhelming and any(r.verified_since_upgrade and r.wins > r.fails for r in legacy_recs):
                continue
            sites = list(fresh_fail_sites)
            for r in reversed(legacy_recs):
                if r.fails and all(dist_yards(r.x, r.y, *p, zone_hash=anomaly.zone_hash) >= 25 for p in sites):
                    sites.append((r.x, r.y))
            if len(sites) >= 5:
                result[pol] = len(sites) - 1
        return result

    def summarize_lessons(self, anomaly: ProgressAnomaly) -> dict[str, Any]:
        """Build a compact, site-deduplicated summary of cross-site wins and failures."""
        situation = classify_situation(anomaly.recent_states)
        if not anomaly.zone_hash or not anomaly.x or not anomaly.y:
            return {"situation": situation, "avoid": {}, "proven": {}, "stats": {}}
        pos = (anomaly.x, anomaly.y)
        local, same_sites, cross_sites, fresh_zone_wins = self.policies.stats(
            anomaly.zone_hash, anomaly.kind, situation, pos
        )
        avoid = self.failed_sites(anomaly)
        avoid_scope = {pol: "other_sites" for pol in avoid}
        # Cross-zone zero-win avoidance requires >=5 independent failed sites and 0 wins anywhere.
        for pol, xmap in cross_sites.items():
            if pol in avoid or pol in fresh_zone_wins or local.get(pol) is True:
                continue
            if any(r.wins for r in self.recipes if r.zone_hash == anomaly.zone_hash
                   and r.anomaly_kind == anomaly.kind
                   and policy_key(r.plan_type, r.plan_args) == pol):
                continue
            x_wins = sum(v is True for v in xmap.values())
            x_fails = sum(v is False for v in xmap.values())
            if x_wins == 0 and x_fails >= 5:
                avoid[pol] = x_fails
                avoid_scope[pol] = "cross_zone"

        stats: dict[str, dict[str, int]] = {}
        families = set(same_sites.keys()) | set(avoid.keys())
        for r in self.recipes:
            if (r.zone_hash == anomaly.zone_hash and r.anomaly_kind == anomaly.kind
                    and 0 < r.x < 100 and 0 < r.y < 100):
                families.add(policy_key(r.plan_type, r.plan_args))
        for pol in sorted(families):
            win_sites: list[tuple[float, float]] = []
            fail_sites: list[tuple[float, float]] = []
            for p, ok in same_sites.get(pol, {}).items():
                bucket = win_sites if ok else fail_sites
                if all(dist_yards(*p, *q) >= 25 for q in bucket):
                    bucket.append(p)
            for r in reversed(self.recipes):
                if not (r.zone_hash == anomaly.zone_hash and r.anomaly_kind == anomaly.kind
                        and 0 < r.x < 100 and 0 < r.y < 100):
                    continue
                if policy_key(r.plan_type, r.plan_args) != pol:
                    continue
                if dist_yards(r.x, r.y, *pos) < 25:
                    continue
                if r.wins and all(dist_yards(r.x, r.y, *q) >= 25 for q in win_sites):
                    win_sites.append((r.x, r.y))
                elif r.fails and not r.wins and all(dist_yards(r.x, r.y, *q) >= 25 for q in fail_sites):
                    fail_sites.append((r.x, r.y))
            if win_sites or fail_sites:
                stats[pol] = {"win_sites": len(win_sites), "fail_sites": len(fail_sites)}

        proven: dict[str, dict[str, Any]] = {}
        exclude = set() if len(anomaly.failed_attempts) >= 2 else {"use_hearthstone"}
        ranked = self.policies.rank_portable(
            anomaly.zone_hash, anomaly.kind, situation, pos, exclude=exclude
        )
        if ranked is not None:
            pol, basis, wins_n, fails_n = ranked
            proven[pol] = {"win_sites": wins_n, "fail_sites": fails_n, "basis": basis}
        return {
            "situation": situation,
            "avoid": avoid,
            "avoid_scope": avoid_scope,
            "proven": proven,
            "stats": stats,
        }

    def advise_policy(self, anomaly: ProgressAnomaly, *, exclude: set[str] | None = None) -> dict[str, Any]:
        """Recommend a portable recovery policy from cross-site evidence when justified."""
        situation = classify_situation(anomaly.recent_states)
        if not anomaly.zone_hash or not anomaly.x or not anomaly.y:
            return {}
        skip = set(exclude or ())
        if len(anomaly.failed_attempts) < 2:
            skip.add("use_hearthstone")
        ranked = self.policies.rank_portable(
            anomaly.zone_hash, anomaly.kind, situation, (anomaly.x, anomaly.y), exclude=skip
        )
        if ranked is None:
            return {}
        pol, basis, wins_n, fails_n = ranked
        return {
            "policy": pol,
            "basis": basis,
            "win_sites": wins_n,
            "fail_sites": fails_n,
            "situation": situation,
        }

    def cross_site_avoid(self, recipe: ExperienceRecipe, anomaly: ProgressAnomaly) -> tuple[int, str] | None:
        """Return (failed_sites, scope) if this policy has 0 wins and strong cross-site failure."""
        if not anomaly.zone_hash or not anomaly.x or not anomaly.y:
            return None
        pol = policy_key(recipe.plan_type, recipe.plan_args)
        situation = classify_situation(anomaly.recent_states)
        # Never override a locally verified win at the current spot.
        if any(r.zone_hash == anomaly.zone_hash and r.anomaly_kind == anomaly.kind
               and policy_key(r.plan_type, r.plan_args) == pol
               and r.wins > r.fails and r.consecutive_failures < 2
               and (
                   (r.radius_yd == 0.0 and r.verified_since_upgrade)
                   or (r.radius_yd > 0.0 and dist_yards(anomaly.x, anomaly.y, r.x, r.y, zone_hash=anomaly.zone_hash) <= max(24.0, r.radius_yd))
               )
               for r in self.recipes):
            return None
        # Legacy recipes lack situation tags: never block clear_and_unstuck during WALL_LEARN
        # unless fresh situation-specific PolicyTrials themselves proved it fails there.
        if pol == "clear_and_unstuck" and situation == "wall_learn":
            local, same_sites, cross_sites, fresh_wins = self.policies.stats(
                anomaly.zone_hash, anomaly.kind, situation, (anomaly.x, anomaly.y)
            )
            if local.get(pol) is True or pol in fresh_wins:
                return None
            s_fails = sum(v is False for v in same_sites.get(pol, {}).values())
            if s_fails >= 4 and not any(v is True for v in same_sites.get(pol, {}).values()):
                return s_fails, "other_sites"
            x_map = cross_sites.get(pol, {})
            if len(x_map) >= 5 and all(v is False for v in x_map.values()):
                return len(x_map), "cross_zone"
            return None
        summary = self.summarize_lessons(anomaly)
        sites = summary["avoid"].get(pol)
        if not sites:
            return None
        return int(sites), str(summary["avoid_scope"].get(pol, "other_sites"))

    def veto(self, recipe, anomaly, *, heading_deg: float | None = None):
        return self.failures.blocked(
            anomaly.zone_hash,
            action_key(recipe, heading_deg=heading_deg),
            (anomaly.x, anomaly.y),
            minimum=2,
        )

    def lookup(
        self,
        anomaly: ProgressAnomaly,
        *,
        exclude_ids: set[str] | None = None,
        heading_deg: float | None = None,
    ) -> ExperienceRecipe | None:
        """Find the highest-confidence verified experience matching this anomaly."""
        skip = exclude_ids or set()
        candidates: list[tuple[float, ExperienceRecipe]] = []
        for r in self.recipes:
            if r.recipe_id in skip:
                continue
            if r.anomaly_kind != anomaly.kind:
                continue
            if r.zone_hash not in (0, anomaly.zone_hash):
                continue
            if self.veto(r, anomaly, heading_deg=heading_deg):
                continue
            # Old lifetime counts must not hide a broken route after a change.
            if r.wins <= r.fails or r.consecutive_failures >= 2:
                continue
            if r.radius_yd > 0.0:
                d = dist_yards(anomaly.x, anomaly.y, r.x, r.y, zone_hash=anomaly.zone_hash)
                if d > r.radius_yd:
                    continue
            else:
                d = 0.0
            evidence = min(3, r.wins-r.fails) if r.verified_since_upgrade else 1
            score = evidence * 10.0 - d * 0.15 - 15*r.consecutive_failures
            candidates.append((score, r))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    def record_outcome(
        self,
        recipe: ExperienceRecipe,
        *,
        succeeded: bool,
        now: float,
        anomaly: ProgressAnomaly | None = None,
        heading_deg: float | None = None,
    ) -> ExperienceRecipe:
        origin = anomaly or recipe
        self.failures.settle(
            origin.zone_hash,
            action_key(recipe, heading_deg=heading_deg),
            (origin.x, origin.y),
            succeeded,
        )
        if anomaly is not None and anomaly.zone_hash and anomaly.x and anomaly.y:
            self.policies.record(
                anomaly.zone_hash,
                anomaly.kind,
                classify_situation(anomaly.recent_states),
                policy_key(recipe.plan_type, recipe.plan_args),
                (anomaly.x, anomaly.y),
                succeeded,
            )
        existing = next((r for r in self.recipes if r.recipe_id == recipe.recipe_id), None)
        if existing is None:
            existing = recipe
            self.recipes.append(existing)
        if succeeded:
            existing.wins += 1
            existing.consecutive_failures = 0
            existing.verified_since_upgrade = True
        else:
            existing.fails += 1
            existing.consecutive_failures += 1
        # Persist wall-clock timestamp so TTL/pruning works cleanly across process reboots.
        existing.last_used_at = float(now) if float(now) >= 1_000_000_000.0 else time.time()
        self.dirty = True
        self._maybe_save()
        return existing


class ProgressMonitor:
    """Zero-blind-spot stagnation watchdog: detects ANY state with zero effective progress
    (small-area trap, idle/no-coords staring, zero XP/kill/quest gain, repeated deaths,
    or getting stuck inside REST/CORPSE_RUN/DIALOG/VENDOR/COMBAT)."""

    def __init__(
        self,
        *,
        small_area_window_s: float = 35.0,
        small_area_radius_yd: float = 32.0,
        no_xp_window_s: float = 90.0,
        idle_window_s: float = 20.0,
        state_stuck_window_s: float = 40.0,
        trigger_cooldown_s: float = 22.0,
    ) -> None:
        self.small_area_window_s = small_area_window_s
        self.small_area_radius_yd = small_area_radius_yd
        self.no_xp_window_s = no_xp_window_s
        self.idle_window_s = idle_window_s
        self.state_stuck_window_s = state_stuck_window_s
        self.trigger_cooldown_s = trigger_cooldown_s

        self.pos_history: deque[tuple[float, float, float]] = deque(maxlen=600)
        self.state_history: deque[str] = deque(maxlen=30)
        self.death_history: deque[tuple[float, float, float]] = deque(maxlen=12)

        self.last_progress_sig: tuple[int, int, int, int] | None = None
        self.last_progress_at = -1.0
        self.last_deaths = 0
        self.idle_since: float | None = None
        self.idle_pos: tuple[float, float] | None = None
        self.last_trigger_at = -1000.0

        # Watchdog for special states (REST / CORPSE_RUN / DEAD / DIALOG / VENDOR / COMBAT)
        self.special_state_kind: str = ""
        self.special_state_since: float | None = None
        self.special_state_pos: tuple[float, float] | None = None
        self.special_last_hp: int = -1
        self.special_last_thp: int = -1

    def reset_after_recovery(self, now: float, x: float, y: float) -> None:
        self.pos_history.clear()
        self.pos_history.append((now, x, y))
        self.idle_since = now
        self.idle_pos = (x, y)
        self.last_progress_at = now
        self.last_trigger_at = now
        self.special_state_kind = ""
        self.special_state_since = None

    def observe(
        self,
        *,
        now: float,
        zone_hash: int,
        x: float,
        y: float,
        has_coords: bool,
        level: int,
        xp_pct: int,
        quests: int,
        kills: int,
        deaths: int,
        state: str,
        in_combat: bool,
        resting: bool,
        dead_or_ghost: bool,
        hp_pct: int = 100,
        target_hp_pct: int = 0,
        failed_attempts: list[str] | None = None,
    ) -> ProgressAnomaly | None:
        self.state_history.append(state)
        recent = list(self.state_history)[-12:]
        fails = list(failed_attempts or [])

        # Track deaths (repeated death near same area = dangerous zone/elite!)
        if deaths > self.last_deaths:
            self.last_deaths = deaths
            if has_coords:
                self.death_history.append((now, x, y))
            # A brand-new death starts a fresh ghost timer (not continuous stall from a prior death)
            self.special_state_since = now
            self.special_state_pos = (x, y) if has_coords else None

        # Track real gameplay progress (level / XP / kills / quests)
        prog_sig = (level, xp_pct, kills, quests)
        if self.last_progress_sig is None or prog_sig != self.last_progress_sig:
            self.last_progress_sig = prog_sig
            self.last_progress_at = now
            self.idle_since = now
            if has_coords:
                self.idle_pos = (x, y)

        # Track position window when alive and actively moving/playing
        if has_coords and not dead_or_ghost:
            self.pos_history.append((now, x, y))
            cutoff = now - max(self.small_area_window_s + 5.0, 60.0)
            while self.pos_history and self.pos_history[0][0] < cutoff:
                self.pos_history.popleft()

        # Check whether we are inside a special/protected state (REST/DEAD/GHOST/COMBAT/DIALOG/VENDOR).
        # Even these states MUST NOT hang forever without effective progress!
        special = ""
        if dead_or_ghost:
            special = "DEAD_OR_GHOST"
        elif in_combat:
            special = "COMBAT"
        elif resting:
            special = "REST"
        elif state in ("DIALOG", "VENDOR"):
            special = state

        if special:
            self.idle_since = None
            self.idle_pos = (x, y) if has_coords else None
            if special != self.special_state_kind or self.special_state_since is None:
                self.special_state_kind = special
                self.special_state_since = now
                self.special_state_pos = (x, y) if has_coords else None
                self.special_last_hp = hp_pct
                self.special_last_thp = target_hp_pct
            else:
                # Effective behavior inside each special state resets its watchdog cleanly:
                # - REST: HP is actually rising
                # - COMBAT: target HP is actually dropping
                # - DEAD_OR_GHOST: ghost is actually moving >= 6 yd toward corpse
                effective = False
                if special == "REST" and hp_pct > self.special_last_hp:
                    self.special_last_hp = hp_pct
                    effective = True
                elif special == "COMBAT" and target_hp_pct < self.special_last_thp:
                    self.special_last_thp = target_hp_pct
                    effective = True
                elif (
                    special == "DEAD_OR_GHOST"
                    and has_coords
                    and self.special_state_pos is not None
                    and dist_yards(self.special_state_pos[0], self.special_state_pos[1], x, y, zone_hash=zone_hash) >= 6.0
                ):
                    self.special_state_pos = (x, y)
                    effective = True
                if effective:
                    self.special_state_since = now

            if (
                self.special_state_since is not None
                and now - self.special_state_since >= self.state_stuck_window_s
                and now - self.last_trigger_at >= self.trigger_cooldown_s
            ):
                self.last_trigger_at = now
                stuck_s = now - self.special_state_since
                self.special_state_since = now
                return ProgressAnomaly(
                    kind="STUCK_IN_STATE",
                    zone_hash=zone_hash,
                    x=x,
                    y=y,
                    level=level,
                    xp_pct=xp_pct,
                    quests=quests,
                    kills=kills,
                    recent_states=recent,
                    detail=f"滞留在 {special} 状态达{stuck_s:.0f}秒且无有效进展(HP={hp_pct}%/目标HP={target_hp_pct}%/坐标={has_coords})",
                    detected_at=now,
                    failed_attempts=fails,
                )
            return None

        # Clear special-state watchdog when back in normal play
        self.special_state_kind = ""
        self.special_state_since = None

        if state in ("SETUP", "DONE", "COACH", "COACH_WAIT"):
            self.idle_since = None
            return None

        # Track idle staring (ALSO covers has_coords=False so unmapped/broken-GPS never hangs forever!)
        if has_coords:
            if self.idle_pos is None or dist_yards(self.idle_pos[0], self.idle_pos[1], x, y, zone_hash=zone_hash) >= 2.0:
                self.idle_pos = (x, y)
                self.idle_since = now
        elif self.idle_since is None:
            self.idle_since = now

        if now - self.last_trigger_at < self.trigger_cooldown_s:
            return None

        # 1. REPEATED_DEATH: 2+ deaths within 180s inside 55 yd
        recent_deaths = [(t, dx, dy) for t, dx, dy in self.death_history if now - t <= 180.0]
        if len(recent_deaths) >= 2:
            _, d1x, d1y = recent_deaths[-1]
            _, d2x, d2y = recent_deaths[-2]
            if dist_yards(d1x, d1y, d2x, d2y, zone_hash=zone_hash) <= 55.0:
                self.last_trigger_at = now
                self.death_history.clear()
                return ProgressAnomaly(
                    kind="REPEATED_DEATH",
                    zone_hash=zone_hash,
                    x=x,
                    y=y,
                    level=level,
                    xp_pct=xp_pct,
                    quests=quests,
                    kills=kills,
                    recent_states=recent,
                    detail=f"180秒内在同一区域({d1x:.1f},{d1y:.1f})连续阵亡2次，需避险换区",
                    detected_at=now,
                    failed_attempts=fails,
                )

        # 2. SMALL_AREA_STUCK: alive for >= small_area_window_s with ZERO XP/kill/quest progress
        # AND never left small_area_radius_yd (farming a dense mob camp with steady kills will NOT false-fire!)
        if has_coords and len(self.pos_history) >= 6:
            oldest_t = self.pos_history[0][0]
            if (
                now - oldest_t >= self.small_area_window_s
                and self.last_progress_at >= 0.0
                and now - self.last_progress_at >= self.small_area_window_s
            ):
                ax, ay = self.pos_history[0][1], self.pos_history[0][2]
                max_span = max(dist_yards(ax, ay, px, py, zone_hash=zone_hash) for _, px, py in self.pos_history)
                if max_span <= self.small_area_radius_yd:
                    self.last_trigger_at = now
                    return ProgressAnomaly(
                        kind="SMALL_AREA_STUCK",
                        zone_hash=zone_hash,
                        x=x,
                        y=y,
                        level=level,
                        xp_pct=xp_pct,
                        quests=quests,
                        kills=kills,
                        recent_states=recent,
                        detail=f"连续{now - oldest_t:.0f}秒无经验增长且活动范围仅{max_span:.1f}码(<= {self.small_area_radius_yd:.0f}码)，判定小区域打转卡死",
                        detected_at=now,
                        failed_attempts=fails,
                    )

        # 3. IDLE_STARING: standing virtually still (or missing GPS coords) for >= idle_window_s with zero progress
        if (
            self.idle_since is not None
            and now - self.idle_since >= self.idle_window_s
            and self.last_progress_at >= 0.0
            and now - self.last_progress_at >= self.idle_window_s
        ):
            self.last_trigger_at = now
            return ProgressAnomaly(
                kind="IDLE_STARING",
                zone_hash=zone_hash,
                x=x,
                y=y,
                level=level,
                xp_pct=xp_pct,
                quests=quests,
                kills=kills,
                recent_states=recent,
                detail=f"角色原地发呆/无有效位移已达{now - self.idle_since:.0f}秒(has_coords={has_coords})",
                detected_at=now,
                failed_attempts=fails,
            )

        # 4. NO_XP_PROGRESS: zero XP/kill/quest progress for >= no_xp_window_s
        if self.last_progress_at >= 0.0 and now - self.last_progress_at >= self.no_xp_window_s:
            self.last_trigger_at = now
            return ProgressAnomaly(
                kind="NO_XP_PROGRESS",
                zone_hash=zone_hash,
                x=x,
                y=y,
                level=level,
                xp_pct=xp_pct,
                quests=quests,
                kills=kills,
                recent_states=recent,
                detail=f"连续{now - self.last_progress_at:.0f}秒无任何经验/击杀/任务增长",
                detected_at=now,
                failed_attempts=fails,
            )

        return None


_COACH_SYSTEM_PROMPT = (
    "你是魔兽世界 1.12 纯视觉挂机机器人的视觉领航与异常诊断教练。\n"
    "魔兽老玩家实操常识：黄色感叹号(!)接任务、黄色问号(?)交任务、灰色问号不可交；"
    "移动和靠近怪物一律使用键盘方向键/W/Q/E/SPACE（禁止用鼠标右键点击地面或怪物移动）；"
    "地形是3D高低起伏有坡有坑的，遇陡坡/坑洼优先斜向绕行+跳；"
    "战斗有1.5秒公共冷却(GCD)，红圈/黑水立即 Q/E 平移躲开；"
    "读条期间绝不能发移动/跳跃键(会打断施法)；水下呼吸告警时发 SPACE 上浮换气；"
    "灵魂跑尸彻底卡死时可右键点击墓地灵魂医者虚弱复活；"
    "过场动画/卡剧情按 ESC 跳过；只卖灰色垃圾不卖值钱材料；脱困优先用 Q/E 平移+SPACE 跳；"
    "若你能从画面里明确识别到远方任务区/NPC/营地方向（例如右偏15度约60码），优先下发 set_objective 持续目标，"
    "机器人会记住这个高优先级目标，即使中途绕障或遇怪打架也会自动恢复并继续前往。\n"
    "若已连续失败2次仍深陷地形坑洞且脱战，可用 use_hearthstone 炉石回城脱困。\n"
    "请结合截图与状态轨迹，只输出一行严格 JSON（不要 markdown）：\n"
    '{"diagnosis":"一句话说明根因或视觉目标",'
    '"plan_type":"set_objective|macro_keys|detour_xy|mark_danger|switch_band|click_world|clear_and_unstuck|use_hearthstone",'
    '"plan_args":{...},'
    '"radius_yd":24}\n'
    "允许的 plan_type 与 plan_args：\n"
    '- set_objective: {"rel_deg":15,"dist_yd":60,"kind":"quest_area","description":"远方右偏15度任务营地"} '
    '(或给地图坐标 {"x":31.8,"y":66.2,"kind":"quest_area","description":"..."}) —— 高优先级持续视觉目标，中途遇障/打怪后自动恢复继续！\n'
    '- macro_keys: {"keys":[["Q",500],["SPACE",80],["W",800]]} (仅限 W/A/S/D/Q/E/SPACE/ESC/LEFT/RIGHT/TAB)\n'
    '- detour_xy: {"x":31.85,"y":66.20} (安全绕行目标地图坐标，也会保持为持续目标直到到达)\n'
    '- mark_danger: {"radius_yd":12} (将当前位置标为危险/障碍并跳过当前巡逻点)\n'
    '- switch_band: {"delta":1} (-1 降级去更安全怪区，+1 换下一刷怪区)\n'
    '- click_world: {"fx":0.50,"fy":0.52,"button":"right"} (仅用于点击近身可见任务弹窗/灵魂医者/物体，禁止用于走路打怪)\n'
    '- clear_and_unstuck: {} (强制关闭卡住的界面/重置当前任务与商人状态/后退转向脱困)\n'
    '- use_hearthstone: {} (终极脱困：脱战读条10秒炉石传送回绑定旅店)\n'
)

_VISUAL_SCOUT_PROMPT = (
    "你是魔兽世界 3D 机器人的高权重实时视觉领航大脑。像人类老玩家一样看当前第一人称3D画面，给出清晰、果断的前进与空间决策（程序会优先执行你的指令）。\n"
    "水平视野约 ±44°：画面正中=0°，左偏为负（如 -25），右偏为正（如 +20）；若目标是画面边缘的门洞/路口，可给到 ±35°~±55°；若需绕建筑背面，可给 ±60°~±135°。\n"
    "核心原则：\n"
    "1) 以实际画面为准！若正前方是大片墙体/山壁/陡坡/栅栏/树木挡路，绝不要输出 keep_current=true，立刻找左右哪边有石阶/门洞/石板路/缓坡/开阔地：\n"
    "   - 看见明确建筑大门/拱门/石阶入口且任务在屋内 -> 输出 kind=enter_doorway；\n"
    "   - 看见室内向上/向下楼梯 -> 输出 kind=climb_stairs 或 descend_stairs；\n"
    "   - 普通地形绕障 -> 输出 kind=avoid_terrain（给出明确 rel_deg 与 dist_yd=14~28）；\n"
    "2) 若正前方确实通畅且正朝目标顺利前进，才输出 {\"keep_current\":true}；\n"
    "3) 【严禁脑补任务NPC】只有在 3D 场景人物头顶**亲眼看到清晰亮黄色感叹号(!)或问号(?)**（且通常 visible_quest_markers>0）时，才输出 kind=quest_npc 或 approach_npc；普通NPC/任务追踪栏/聊天字绝不是3D黄标！没看到黄标时优先输出 enter_doorway（若在找室内NPC）、mob_camp（野怪群）、road_explore（延伸道路）或 avoid_terrain；\n"
    "4) 仅输出严格一行 JSON（不要 markdown、不要多余文字）：\n"
    '{"found":true,"keep_current":false,"kind":"enter_doorway|circle_building|scan_interior|climb_stairs|descend_stairs|approach_npc|exit_building|quest_npc|quest_area|mob_camp|road_explore|exit_door|avoid_terrain",'
    '"rel_deg":15,"dist_yd":35,"priority":115,"is_indoor":false,"floor_hint":"outside|1F|2F_up|basement_down|unknown",'
    '"quest_mob":false,"combat_style":"melee","mob_name":"",'
    '"hypothesis":"一句话说明你的空间判断","description":"一句话中文行动指令"}\n'
)

_QUEST_SPATIAL_PROMPT = (
    "你是魔兽世界老玩家级的【交/接任务 3D 空间推理与建筑寻人总控大脑】，拥有最高导航权重！\n"
    "你的任务：帮角色找到并走到目标交/接任务 NPC 面前。画面是双栏拼图：\n"
    "- 左侧主图：第一人称 3D 画面（水平视野约 ±44°，正中=0°，左负右正，画面左边缘约 -42°，右边缘约 +42°）；\n"
    "- 右侧放大栏：上方是【放大2.5倍的小地图】（能清楚看到建筑轮廓、黄色问号? / 感叹号! 与玩家箭头方向），下方是【任务追踪栏】（写着目标NPC名与距离）。\n"
    "你必须严格结合上下文中的【spatial_journal（已排查账本与楼层假设）】像真人一样递进推理，绝不重复已失败路线：\n"
    "0) 【严禁两类致命误认】\n"
    "   - 画面里带血条、左边是黑底【红色问号 ?】的图标，是穿墙显示的敌对任务野怪姓名板（如山猫/野猪），绝不是交任务NPC！\n"
    "   - 建筑里站着或坐着、但头顶**没有任何悬浮亮金黄色 `?` 或 `!`** 的普通NPC（如难民、卫兵、路人），绝不是交任务NPC！严禁对无黄标路人输出 approach_npc！\n"
    "1) 【仅当 3D 场景人物头顶正上方亲眼看见清晰悬浮的亮金黄色问号(?)或感叹号(!)且无敌对血条】→ 才允许输出 kind=\"approach_npc\"，精确给出 rel_deg 和 dist_yd(5~20)。\n"
    "2) 【屋外靠近任务点但 3D 看不到黄标】→ 极可能 NPC 在面前或旁边的【屋子/塔楼/大殿/洞穴】里，或在建筑二楼/地下！\n"
    "   - 若 exited_empty_1f_seek_stairs=true（说明一楼空大厅已经进去查过了！），绝不要再进同一个一楼空门洞，优先找通往二楼的外部楼梯/斜坡(climb_stairs)或地下入口(descend_stairs)，看不到就绕楼(circle_building)找另一侧楼梯！\n"
    "   - 否则若画面里能看见大门、拱门、石阶入口、门廊、洞口（哪怕在画面左右边缘，例如左侧石阶大门 -38°）：**立刻输出 kind=\"enter_doorway\"**，给出对准门洞/石阶中线的 rel_deg 和短中步距 dist_yd(8~18)！\n"
    "   - 若眼前是封闭外墙、侧墙、背面、帐篷或围栏看不到大门：结合小地图黄标相对建筑的位置，输出 kind=\"circle_building\" + 绕楼角度 rel_deg(±45°~±120°) 与 dist_yd(12~20) 去建筑另一面找正门或外楼梯！\n"
    "3) 【已经进屋/室内（indoor_state=true）】却还没看见头顶亮黄色 `?`/`!` 的NPC：\n"
    "   - 如果 checked_floors 里还没有当前层（如还没环视过 1F）且 must_exit_empty_room=false，输出 kind=\"scan_interior\"（scan_dir: 1 或 -1, scan_steps: 4）环视一楼找黄标或楼梯；\n"
    "   - 如果 checked_floors 已经查过 1F 或 must_exit_empty_room=true（就算小地图黄 `?` 和任务栏显示 `here`/0~5码 重合在脚下，魔兽2D小地图无法区分楼层，NPC就在头顶二楼或脚下地下室！）：\n"
    "     * 【室内螺旋斜坡/带雕花栏杆的走廊】魔兽很多塔楼/精灵建筑通往二楼的是沿墙弯曲上升的白色/石质斜坡（旁边带雕花/金属栏杆，俯瞰一楼大厅）！只要在室内看到这种上升坡道、栏杆斜廊、拱门后的侧通道 → **立刻输出 kind=\"climb_stairs\"**，顺着坡道延伸的中线方向（避开内侧栏杆！通常 rel_deg 为小幅偏角指向坡道前方通路，dist_yd=8~14），floor_hint=\"2F_up\"；\n"
    "     * 【严禁在室内输出 circle_building】：只要 minimap_indoor_confirmed=true（右侧放大图小地图背景是全黑室内状态），人还在建筑里面，绝对不要误以为已经在屋外而输出 circle_building！\n"
    "     * 画面看到向下楼梯、地窖口、地下通道 → 立刻输出 kind=\"descend_stairs\"，给准 rel_deg 与 dist_yd(8~16)，floor_hint=\"basement_down\"；\n"
    "     * **如果一楼大厅四周都是封闭墙体、既看不到坡道也看不到室内楼梯 → 立刻输出 kind=\"exit_building\"，指向画面中明亮的拱门/大门走出这个一楼大厅，到屋外找通往二楼的外部楼梯/斜坡！绝不许继续留在1楼对着无黄标路人输出 approach_npc！**\n"
    "4) 如果上下文提供了 learned_building_access（历史学会的进门/上楼经验），优先参考它快速进门。\n"
    "仅输出严格一行 JSON（不要 markdown、不要多余文字；只要你给出了任何行动指令如进门/绕楼/环视/上下楼，found 必须为 true）：\n"
    '{"found":true,"keep_current":false,"kind":"enter_doorway|circle_building|scan_interior|climb_stairs|descend_stairs|approach_npc|exit_building|avoid_terrain|road_explore",'
    '"rel_deg":-38,"dist_yd":12,"priority":130,"is_indoor":false,"floor_hint":"outside|1F|2F_up|basement_down",'
    '"scan_dir":1,"scan_steps":4,"hypothesis":"一句话说明推理(如:屋外未见NPC,左侧有拱门石阶,先进屋查1楼)",'
    '"description":"一句话中文执行指令(如:左偏38度走上石阶进入拱门)"}\n'
)


def sanitize_coach_plan(
    raw: dict[str, Any], anomaly: ProgressAnomaly, *, source: str = "llm"
) -> ExperienceRecipe | None:
    """Strict whitelist validator so LLM suggestions can NEVER inject unsafe actions."""
    ptype = str(raw.get("plan_type", "")).strip()
    if ptype not in _SAFE_PLAN_TYPES:
        return None
    args = raw.get("plan_args") if isinstance(raw.get("plan_args"), dict) else {}
    clean_args: dict[str, Any] = {}

    if ptype == "macro_keys":
        seq = args.get("keys", [])
        if not isinstance(seq, list) or not seq:
            return None
        cleaned = []
        for item in seq[:6]:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            k = str(item[0]).upper()
            ms = int(max(50, min(1200, int(item[1]))))
            if k in _SAFE_KEYS:
                cleaned.append([k, ms])
        if not cleaned:
            return None
        clean_args["keys"] = cleaned
    elif ptype == "detour_xy":
        try:
            tx, ty = float(args["x"]), float(args["y"])
        except Exception:
            return None
        if not (0.5 <= tx <= 99.5 and 0.5 <= ty <= 99.5):
            return None
        clean_args = {"x": round(tx, 2), "y": round(ty, 2)}
    elif ptype == "set_objective":
        kind = str(args.get("kind", "quest_area")).strip()
        if kind not in _SAFE_OBJECTIVE_KINDS:
            kind = "quest_area"
        desc = str(args.get("description") or raw.get("diagnosis") or f"视觉目标({kind})")[:120]
        arr = float(max(5.0, min(18.0, float(args.get("arrive_radius_yd", 10.0)))))
        ttl = float(max(45.0, min(300.0, float(args.get("ttl_s", 180.0)))))
        if "x" in args and "y" in args:
            try:
                tx, ty = float(args["x"]), float(args["y"])
            except Exception:
                return None
            if not (0.5 <= tx <= 99.5 and 0.5 <= ty <= 99.5):
                return None
            clean_args = {
                "x": round(tx, 2),
                "y": round(ty, 2),
                "kind": kind,
                "description": desc,
                "arrive_radius_yd": round(arr, 1),
                "ttl_s": round(ttl, 1),
            }
        elif "rel_deg" in args:
            try:
                rdeg = float(args["rel_deg"])
                dist = float(args.get("dist_yd", 55.0))
            except Exception:
                return None
            rdeg = max(-180.0, min(180.0, rdeg))
            dist = max(12.0, min(180.0, dist))
            clean_args = {
                "rel_deg": round(rdeg, 1),
                "dist_yd": round(dist, 1),
                "kind": kind,
                "description": desc,
                "arrive_radius_yd": round(arr, 1),
                "ttl_s": round(ttl, 1),
            }
        else:
            return None
    elif ptype == "mark_danger":
        rad = float(max(4.0, min(30.0, float(args.get("radius_yd", 10.0)))))
        clean_args = {"radius_yd": rad}
    elif ptype == "switch_band":
        delta = -1 if int(args.get("delta", 1)) < 0 else 1
        clean_args = {"delta": delta}
    elif ptype == "click_world":
        try:
            fx, fy = float(args["fx"]), float(args["fy"])
        except Exception:
            return None
        if not (0.08 <= fx <= 0.92 and 0.14 <= fy <= 0.84):
            return None
        btn = "left" if str(args.get("button", "right")).lower() == "left" else "right"
        clean_args = {"fx": round(fx, 3), "fy": round(fy, 3), "button": btn}
    elif ptype in ("clear_and_unstuck", "use_hearthstone"):
        clean_args = {}

    radius = float(max(0.0, min(60.0, float(raw.get("radius_yd", 24.0)))))
    if anomaly.kind in ("NO_XP_PROGRESS", "IDLE_STARING") and ptype == "switch_band":
        radius = 0.0  # global lesson applicable anywhere in this zone
    diag = str(raw.get("diagnosis", f"{anomaly.kind} recovery"))[:160]
    rid = f"{anomaly.kind.lower()}_{anomaly.zone_hash}_{int(anomaly.x*10)}_{int(anomaly.y*10)}_{ptype}_{int(time.time()*1000)%100000}"
    return ExperienceRecipe(
        recipe_id=rid,
        zone_hash=anomaly.zone_hash,
        anomaly_kind=anomaly.kind,
        x=round(anomaly.x, 2),
        y=round(anomaly.y, 2),
        radius_yd=radius,
        plan_type=ptype,
        plan_args=clean_args,
        diagnosis=diag,
        source=source,
    )


def build_portable_recipe(
    policy: str,
    anomaly: ProgressAnomaly,
    *,
    source: str = "transfer",
    diagnosis: str = "",
) -> ExperienceRecipe | None:
    """Build a location-independent recovery recipe from a portable policy key."""
    if policy not in PORTABLE_POLICIES:
        return None
    if policy == "switch_band(+1)":
        raw = {
            "diagnosis": diagnosis or "跨地点经验优先切换至下一刷怪区",
            "plan_type": "switch_band",
            "plan_args": {"delta": 1},
            "radius_yd": 0.0,
        }
    elif policy == "switch_band(-1)":
        raw = {
            "diagnosis": diagnosis or "跨地点经验优先降级切换至更安全怪区",
            "plan_type": "switch_band",
            "plan_args": {"delta": -1},
            "radius_yd": 40.0,
        }
    elif policy == "clear_and_unstuck":
        raw = {
            "diagnosis": diagnosis or "跨地点经验优先重置卡死状态并转向脱困",
            "plan_type": "clear_and_unstuck",
            "plan_args": {},
            "radius_yd": 24.0,
        }
    elif policy == "mark_danger":
        raw = {
            "diagnosis": diagnosis or "跨地点经验优先标记局部危险并绕离",
            "plan_type": "mark_danger",
            "plan_args": {"radius_yd": 8.0},
            "radius_yd": 24.0,
        }
    elif policy == "use_hearthstone":
        raw = {
            "diagnosis": diagnosis or "跨地点经验优先炉石回城脱困",
            "plan_type": "use_hearthstone",
            "plan_args": {},
            "radius_yd": 24.0,
        }
    else:
        return None
    return sanitize_coach_plan(raw, anomaly, source=source)


class WoWLLMCoach:
    """Async on-demand LLM/VLM Coach with offline heuristic fallback & evolution backlog."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        env_file: str | Path | None = None,
        backlog_path: str | Path | None = "logs/wow-evolution-backlog.jsonl",
        llm_fn: Callable[[ProgressAnomaly, np.ndarray], dict[str, Any] | None] | None = None,
        scout_fn: Callable[[dict[str, Any], np.ndarray], dict[str, Any] | None] | None = None,
    ) -> None:
        file_env = load_env_file(env_file) if (base_url is None or api_key is None or model is None) else {}

        def _get_cfg(name: str) -> str:
            return (os.environ.get(name) or file_env.get(name) or "").strip()

        opencode_key = _get_cfg(OPENCODE_GO_API_KEY_ENV)
        explicit_url = _get_cfg("VISOR_VLM_BASE_URL")
        env_key = (
            _get_cfg("VISOR_VLM_API_KEY")
            or _get_cfg("VISOR_VLM_KEY")
            or (opencode_key if not explicit_url or is_opencode_url(explicit_url) else "")
            or _get_cfg("VISOR_ARBITER_KEY")
            or _get_cfg("DEEPSEEK_API_KEY")
            or _get_cfg("OPENAI_API_KEY")
            or _get_cfg("DASHSCOPE_API_KEY")
            or ""
        )
        default_url = (
            explicit_url
            or (OPENCODE_GO_BASE_URL if opencode_key else "")
            or ("https://api.deepseek.com/v1" if (_get_cfg("DEEPSEEK_API_KEY") or _get_cfg("VISOR_ARBITER_KEY")) else "")
            or ("https://dashscope.aliyuncs.com/compatible-mode/v1" if _get_cfg("DASHSCOPE_API_KEY") else "")
            or ("https://api.openai.com/v1" if _get_cfg("OPENAI_API_KEY") else "")
        )
        resolved_url = (base_url if base_url is not None else default_url).rstrip("/")
        default_model = (
            _get_cfg("VISOR_VLM_MODEL")
            or (OPENCODE_GO_MODEL if is_opencode_url(resolved_url) else "")
            or ("qwen-vl-plus" if _get_cfg("DASHSCOPE_API_KEY") and not _get_cfg("DEEPSEEK_API_KEY") else "")
            or ("gpt-4o-mini" if _get_cfg("OPENAI_API_KEY") and not _get_cfg("DEEPSEEK_API_KEY") else "")
            or "deepseek-flash"
        )
        self.base_url = resolved_url
        self.api_key = api_key if api_key is not None else env_key
        self.model = model or default_model
        self.backlog_path = Path(backlog_path) if backlog_path is not None else None
        self._custom_llm_fn = llm_fn
        self._custom_scout_fn = scout_fn

        self._lock = threading.Lock()
        self._observation_epoch = 0
        self._recipe_epoch = 0
        self._busy = False
        self._pending_recipe: ExperienceRecipe | None = None
        self._scout_busy = False
        self._pending_objective: VisualObjective | None = None
        self._pending_scout_report: dict[str, Any] | None = None
        self._last_usage: dict[str, int] = {}
        self._heuristic_attempt = 0
        self.llm_calls = 0
        self.scout_calls = 0
        self.scout_total_tokens = 0
        self.scout_cached_tokens = 0

    @property
    def has_llm(self) -> bool:
        return self._custom_llm_fn is not None or bool(self.base_url and self.api_key)

    @property
    def has_vision(self) -> bool:
        if self._custom_scout_fn is not None:
            return True
        if not (self.base_url and self.api_key):
            return False
        m = self.model.lower()
        return any(
            k in m
            for k in ("flash", "deepseek-v4", "vl", "vision", "gpt-4", "gemini", "claude", "llava", "omni")
        )

    def _is_deepseek_thinking_model(self) -> bool:
        # `thinking` 是 DeepSeek 官方接口的专有字段；OpenCode Go 网关不保证接受，
        # 只在真正的 api.deepseek.com 端点才下发。
        if not is_deepseek_url(self.base_url):
            return False
        m = self.model.lower()
        return "deepseek-flash" in m or "deepseek-v4" in m or "deepseek-reasoner" in m

    def _request_headers(self, session: str) -> dict[str, str]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        headers.update(request_headers(url, session=session))
        return headers

    def _parse_json_reply(self, data: dict[str, Any]) -> dict[str, Any] | None:
        msg = data["choices"][0]["message"]
        for raw_text in (msg.get("content"), msg.get("reasoning_content")):
            content = str(raw_text or "").strip()
            if not content:
                continue
            start, end = content.find("{"), content.rfind("}")
            if start >= 0 and end > start:
                try:
                    return json.loads(content[start : end + 1])
                except Exception:
                    continue
        return None

    def invalidate_observations(self):
        """Discard queued and in-flight advice derived from a lost view."""
        with self._lock:
            self._observation_epoch += 1
            self._recipe_epoch += 1
            self._pending_recipe = None
            self._pending_objective = self._pending_scout_report = None

    def cancel_recipe(self):
        """Discard the diagnosis without invalidating independent navigation advice."""
        with self._lock:
            self._recipe_epoch += 1
            self._pending_recipe = None

    def poll_scout_result(self) -> tuple[VisualObjective | None, dict[str, Any] | None]:
        """Consume the decision and its report in the same critical section."""
        with self._lock:
            result = self._pending_objective, self._pending_scout_report
            self._pending_objective = self._pending_scout_report = None
            return result

    def poll_visual_objective(self) -> VisualObjective | None:
        with self._lock:
            obj = self._pending_objective
            self._pending_objective = None
            return obj

    def poll_scout_report(self) -> dict[str, Any] | None:
        with self._lock:
            rep = self._pending_scout_report
            self._pending_scout_report = None
            return rep

    def is_scout_busy(self) -> bool:
        with self._lock:
            return self._scout_busy

    def request_visual_scout_async(
        self,
        frame: np.ndarray,
        *,
        cur_x: float,
        cur_y: float,
        cur_heading_deg: float | None,
        level: int,
        quests: int,
        mode: str,
        now: float,
        current_objective: VisualObjective | None = None,
        obstacle_note: str = "",
        source_frame_fp: Any = None,
        visible_quest_markers: int = 0,
        request_tag: str = "scout",
        spatial_context: dict[str, Any] | None = None,
        aspect: tuple[float, float] = TIRISFAL_YARDS_PER_UNIT,
    ) -> bool:
        """Non-blocking background visual-model brain: identifies high-priority objectives or
        multi-step quest building/interior/stairs directives without pausing movement."""
        if not self.has_vision:
            return False
        with self._lock:
            if self._scout_busy:
                return False
            self._scout_busy = True
            epoch = self._observation_epoch
        frame_copy = frame.copy()
        is_quest_nav = request_tag == "quest_nav"
        ctx: dict[str, Any] = {
            "request_tag": request_tag,
            "pos": [round(cur_x, 2), round(cur_y, 2)],
            "heading_deg": round(cur_heading_deg, 1) if cur_heading_deg is not None else None,
            "level": level,
            "quests": quests,
            "mode": mode,
            "visible_quest_markers": int(visible_quest_markers),
        }
        if current_objective is not None:
            rem_d = (
                round(dist_yards(cur_x, cur_y, current_objective.target_x, current_objective.target_y), 1)
                if cur_x > 0.0 or cur_y > 0.0
                else round(current_objective.est_dist_yd, 1)
            )
            ctx["current_objective"] = {
                "kind": current_objective.kind,
                "description": current_objective.description,
                "remaining_yd": rem_d,
                "priority": current_objective.priority,
            }
        if obstacle_note:
            ctx["obstacle_note"] = obstacle_note
        if spatial_context:
            ctx["spatial_journal"] = spatial_context

        def _worker() -> None:
            obj: VisualObjective | None = None
            raw: dict[str, Any] | None = None
            err_msg = ""
            usage: dict[str, int] = {}
            t0 = time.perf_counter()
            try:
                self.scout_calls += 1
                self._last_usage = {}
                raw = (
                    self._custom_scout_fn(ctx, frame_copy)
                    if self._custom_scout_fn is not None
                    else self._call_visual_scout(ctx, frame_copy)
                )
                usage = dict(self._last_usage)
                raw_kind = str(raw.get("kind", "")).strip() if isinstance(raw, dict) else ""
                has_actionable = bool(
                    isinstance(raw, dict)
                    and not raw.get("keep_current")
                    and (
                        raw.get("found")
                        or raw_kind in QUEST_SPATIAL_KINDS
                        or (
                            is_quest_nav
                            and raw_kind in _SAFE_OBJECTIVE_KINDS
                            and (raw.get("rel_deg") is not None or raw_kind == "scan_interior")
                        )
                    )
                )
                if has_actionable:
                    kind = raw_kind or "quest_area"
                    default_prio = {
                        "approach_npc": 135,
                        "enter_doorway": 130,
                        "climb_stairs": 130,
                        "descend_stairs": 130,
                        "scan_interior": 125,
                        "circle_building": 125,
                        "exit_building": 122,
                        "quest_npc": 120,
                        "exit_door": 116,
                        "avoid_terrain": 115,
                        "quest_area": 112,
                        "mob_camp": 102,
                        "road_explore": 96,
                    }.get(kind, 105)
                    raw_prio = raw.get("priority")
                    prio = max(default_prio, int(raw_prio)) if raw_prio is not None else default_prio
                    raw_indoor = raw.get("is_indoor")
                    is_in = bool(raw_indoor) if isinstance(raw_indoor, bool) else None
                    auth = "directive" if (is_quest_nav or kind in QUEST_SPATIAL_KINDS) else "high"
                    default_dist = 12.0 if (is_quest_nav or kind in QUEST_SPATIAL_KINDS) else 40.0
                    raw_dist = raw.get("dist_yd", default_dist)
                    try:
                        dist_f = float(raw_dist) if raw_dist is not None else default_dist
                    except Exception:
                        dist_f = default_dist
                    obj = project_visual_objective(
                        cur_x=cur_x,
                        cur_y=cur_y,
                        cur_heading_deg=cur_heading_deg,
                        rel_deg=raw.get("rel_deg"),
                        dist_yd=dist_f,
                        target_x=raw.get("x"),
                        target_y=raw.get("y"),
                        kind=kind,
                        description=str(raw.get("description", "")),
                        source="vlm",
                        now=now,
                        arrive_radius_yd=float(raw.get("arrive_radius_yd", 3.5 if kind in QUEST_SPATIAL_KINDS else 9.0)),
                        ttl_s=float(raw.get("ttl_s", 45.0 if kind in QUEST_SPATIAL_KINDS else 150.0)),
                        priority=prio,
                        aspect=aspect,
                        is_quest_mob=bool(raw.get("quest_mob", False)),
                        combat_style=str(raw.get("combat_style", "melee")),
                        mob_label=str(raw.get("mob_name", "")),
                        source_frame_fp=source_frame_fp,
                        hypothesis=str(raw.get("hypothesis", "")),
                        floor_hint=str(raw.get("floor_hint", "unknown")),
                        is_indoor=is_in,
                        scan_dir=int(raw.get("scan_dir", 1) or 1),
                        scan_steps=int(raw.get("scan_steps", 4 if kind == "scan_interior" else 0) or 0),
                        authority=auth,
                        request_tag=request_tag,
                    )
            except Exception as exc:
                obj = None
                err_msg = f"{type(exc).__name__}: {exc}"[:160]
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            report: dict[str, Any] = {
                "event": "vlm_scout",
                "request_tag": request_tag,
                "model": self.model,
                "latency_ms": latency_ms,
                "tokens": usage,
                "pos": ctx.get("pos"),
                "hdg": ctx.get("heading_deg"),
                "obstacle_note": obstacle_note,
                "keep_current": bool(isinstance(raw, dict) and raw.get("keep_current")),
                "found": bool(isinstance(raw, dict) and raw.get("found")),
                "kind": obj.kind if obj is not None else (raw.get("kind") if isinstance(raw, dict) else None),
                "rel_deg": obj.rel_deg if obj is not None else (raw.get("rel_deg") if isinstance(raw, dict) else None),
                "dist_yd": obj.est_dist_yd if obj is not None else (raw.get("dist_yd") if isinstance(raw, dict) else None),
                "priority": obj.priority if obj is not None else None,
                "authority": obj.authority if obj is not None else None,
                "floor_hint": obj.floor_hint if obj is not None else (str(raw.get("floor_hint", "")) if isinstance(raw, dict) else ""),
                "is_indoor": obj.is_indoor if obj is not None else (raw.get("is_indoor") if isinstance(raw, dict) else None),
                "hypothesis": obj.hypothesis if obj is not None else (str(raw.get("hypothesis", ""))[:140] if isinstance(raw, dict) else ""),
                "description": obj.description if obj is not None else (str(raw.get("description", ""))[:120] if isinstance(raw, dict) else ""),
                "quest_mob": bool(raw.get("quest_mob", False)) if isinstance(raw, dict) else False,
                "combat_style": str(raw.get("combat_style", "")) if isinstance(raw, dict) else "",
                "error": err_msg,
            }
            with self._lock:
                if epoch == self._observation_epoch:
                    self._pending_objective = obj
                    self._pending_scout_report = report
                self._scout_busy = False

        threading.Thread(target=_worker, name="wow-visual-scout", daemon=True).start()
        return True

    def _call_visual_scout(self, ctx: dict[str, Any], frame: np.ndarray) -> dict[str, Any] | None:
        is_quest_nav = ctx.get("request_tag") == "quest_nav"
        composed = compose_vlm_image(frame, include_minimap_zoom=is_quest_nav)
        ok, enc = cv2.imencode(".jpg", composed, [int(cv2.IMWRITE_JPEG_QUALITY), 78 if is_quest_nav else 74])
        if not ok:
            return None
        b64 = base64.b64encode(enc.tobytes()).decode("ascii")
        user_content: Any = [
            {"type": "text", "text": json.dumps(ctx, ensure_ascii=False)},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]
        system_prompt = _QUEST_SPATIAL_PROMPT if is_quest_nav else _VISUAL_SCOUT_PROMPT
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 300 if is_quest_nav else 240,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if self._is_deepseek_thinking_model():
            payload["thinking"] = {"type": "disabled"}
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=self._request_headers("wow-coach"),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        u = data.get("usage") if isinstance(data, dict) else None
        if isinstance(u, dict):
            pt = int(u.get("prompt_tokens", 0) or 0)
            ct = int(u.get("completion_tokens", 0) or 0)
            tt = int(u.get("total_tokens", pt + ct) or 0)
            hit = int(u.get("prompt_cache_hit_tokens", 0) or 0)
            self._last_usage = {"prompt": pt, "cached": hit, "completion": ct, "total": tt}
            self.scout_total_tokens += tt
            self.scout_cached_tokens += hit
        return self._parse_json_reply(data)

    def poll_ready(self) -> ExperienceRecipe | None:
        with self._lock:
            rec = self._pending_recipe
            self._pending_recipe = None
            return rec

    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    def request_async(self, anomaly: ProgressAnomaly, frame: np.ndarray) -> bool:
        """Kick off non-blocking diagnosis on a background thread (instant if busy -> False)."""
        with self._lock:
            if self._busy:
                return False
            self._busy = True
            self._pending_recipe = None
            epoch = self._recipe_epoch
        frame_copy = frame.copy()

        def _worker() -> None:
            recipe: ExperienceRecipe | None = None
            try:
                if self.has_llm:
                    self.llm_calls += 1
                    raw = (
                        self._custom_llm_fn(anomaly, frame_copy)
                        if self._custom_llm_fn is not None
                        else self._call_openai_compat(anomaly, frame_copy)
                    )
                    if isinstance(raw, dict):
                        recipe = sanitize_coach_plan(raw, anomaly, source="llm")
            except Exception:
                recipe = None
            if recipe is None:
                recipe = self._heuristic_fallback(anomaly)
            with self._lock:
                if epoch == self._recipe_epoch:
                    self._pending_recipe = recipe
                self._busy = False

        threading.Thread(target=_worker, name="wow-llm-coach", daemon=True).start()
        return True

    def _call_openai_compat(self, anomaly: ProgressAnomaly, frame: np.ndarray) -> dict[str, Any] | None:
        small = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            return None
        b64 = base64.b64encode(enc.tobytes()).decode("ascii")
        user_payload: dict[str, Any] = {
            "anomaly": anomaly.kind,
            "detail": anomaly.detail,
            "pos": [anomaly.x, anomaly.y],
            "level": anomaly.level,
            "xp_pct": anomaly.xp_pct,
            "quests": anomaly.quests,
            "kills": anomaly.kills,
            "recent_states": anomaly.recent_states,
            "failed_attempts": anomaly.failed_attempts,
            "同类问题历史零成功的动作及独立地点数_优先尝试其他方案": anomaly.failed_sites,
        }
        if anomaly.policy_summary:
            user_payload["跨地点按场景归纳的策略胜负_按25码去重"] = {
                "situation": anomaly.policy_summary.get("situation"),
                "avoid": anomaly.policy_summary.get("avoid", {}),
                "proven": anomaly.policy_summary.get("proven", {}),
                "stats": anomaly.policy_summary.get("stats", {}),
            }
        user_text = json.dumps(user_payload, ensure_ascii=False)
        # Support both multimodal vision endpoints (including deepseek-flash!) and text-only endpoints
        use_vision = self.has_vision
        if use_vision:
            user_content: Any = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]
        else:
            user_content = user_text
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": 260,
            "messages": [
                {"role": "system", "content": _COACH_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        if self._is_deepseek_thinking_model():
            payload["thinking"] = {"type": "disabled"}
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=self._request_headers("wow-coach"),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        u = data.get("usage") if isinstance(data, dict) else None
        if isinstance(u, dict):
            pt = int(u.get("prompt_tokens", 0) or 0)
            ct = int(u.get("completion_tokens", 0) or 0)
            tt = int(u.get("total_tokens", pt + ct) or 0)
            hit = int(u.get("prompt_cache_hit_tokens", 0) or 0)
            self._last_usage = {"prompt": pt, "cached": hit, "completion": ct, "total": tt}
            self.scout_total_tokens += tt
            self.scout_cached_tokens += hit
        return self._parse_json_reply(data)

    def _heuristic_fallback(self, anomaly: ProgressAnomaly) -> ExperienceRecipe:
        self._heuristic_attempt += 1
        idx = self._heuristic_attempt % 3
        advice = anomaly.policy_advice or {}
        advised_pol = advice.get("policy")
        if (advised_pol in PORTABLE_POLICIES
                and (advised_pol != "use_hearthstone" or len(anomaly.failed_attempts) >= 2)
                and (anomaly.kind != "REPEATED_DEATH" or advised_pol == "switch_band(-1)")):
            transferred = build_portable_recipe(
                advised_pol,
                anomaly,
                source="transfer",
                diagnosis=(
                    f"沿用{advice.get('basis', 'other_sites')}验证策略({advised_pol}, "
                    f"胜{advice.get('win_sites', 0)}/败{advice.get('fail_sites', 0)}地点)"
                ),
            )
            if transferred is not None:
                return transferred
        if anomaly.kind == "REPEATED_DEATH":
            raw = {
                "diagnosis": "同区域连续阵亡，标记危险区并降级切至更安全刷怪带",
                "plan_type": "switch_band",
                "plan_args": {"delta": -1},
                "radius_yd": 40.0,
            }
        elif anomaly.kind == "NO_XP_PROGRESS":
            fails_n = len(anomaly.failed_attempts)
            if fails_n >= 2:
                raw = {
                    "diagnosis": "连续多种脱困无效且长时间无经验增长，炉石回城重置路线",
                    "plan_type": "use_hearthstone",
                    "plan_args": {},
                    "radius_yd": 0.0,
                }
            elif (fails_n == 0 and any(s in ("QUEST_HUB", "QUEST_SCAN", "WALL_LEARN")
                                      for s in anomaly.recent_states)
                  and ("clear_and_unstuck" not in anomaly.failed_sites
                       or "switch_band(+1)" in anomaly.failed_sites
                       or "WALL_LEARN" in anomaly.recent_states)):
                raw = {
                    "diagnosis": "长时间卡在任务/寻路循环零进展，放弃卡死任务点、解封周边墙格并恢复刷怪",
                    "plan_type": "clear_and_unstuck",
                    "plan_args": {},
                    "radius_yd": 0.0,
                }
            else:
                raw = {
                    "diagnosis": "长时间无经验增长，放弃当前卡死目标并切换至下一刷怪区",
                    "plan_type": "switch_band",
                    "plan_args": {"delta": 1},
                    "radius_yd": 0.0,
                }
        elif anomaly.kind in ("STUCK_IN_STATE", "VISOR_LOST"):
            raw = {
                "diagnosis": "特殊状态/界面异常卡滞，强清界面并后撤转向重置状态",
                "plan_type": "clear_and_unstuck",
                "plan_args": {},
                "radius_yd": 0.0,
            }
        elif anomaly.kind == "IDLE_STARING":
            raw = {
                "diagnosis": "脱战原地发呆，清杂项界面并转向迈步打破僵局",
                "plan_type": "macro_keys",
                "plan_args": {"keys": [["ESC", 70], ["RIGHT", 420], ["W", 750]]},
                "radius_yd": 24.0,
            }
        else:  # SMALL_AREA_STUCK
            avoid = anomaly.failed_sites or {}
            if len(anomaly.failed_attempts) >= 2:
                raw = {
                    "diagnosis": "常规脱困连续失败2次，疑似深陷地形坑洞，使用炉石回城脱困",
                    "plan_type": "use_hearthstone",
                    "plan_args": {},
                    "radius_yd": 24.0,
                }
            elif (idx == 1 and "mark_danger" not in avoid) or (
                "macro_keys" in avoid and "mark_danger" not in avoid
            ):
                raw = {
                    "diagnosis": "小区域卡墙打转，标记当前障碍并跳过卡死路点",
                    "plan_type": "mark_danger",
                    "plan_args": {"radius_yd": 8.0},
                    "radius_yd": 24.0,
                }
            elif "macro_keys" not in avoid:
                side = "E" if idx == 0 else "Q"
                raw = {
                    "diagnosis": f"小区域地形卡住，优先执行 {side} 平移+跳跃绕出",
                    "plan_type": "macro_keys",
                    "plan_args": {"keys": [[side, 580], ["SPACE", 80], ["W", 850]]},
                    "radius_yd": 24.0,
                }
            elif "clear_and_unstuck" not in avoid:
                raw = {
                    "diagnosis": "小区域常规平移与标障均已多处无效，重置状态并大角度脱困",
                    "plan_type": "clear_and_unstuck",
                    "plan_args": {},
                    "radius_yd": 24.0,
                }
            else:
                side = "E" if idx == 0 else "Q"
                raw = {
                    "diagnosis": f"小区域地形卡住，优先执行 {side} 平移+跳跃绕出",
                    "plan_type": "macro_keys",
                    "plan_args": {"keys": [[side, 580], ["SPACE", 80], ["W", 850]]},
                    "radius_yd": 24.0,
                }
        rec = sanitize_coach_plan(raw, anomaly, source="heuristic")
        assert rec is not None
        return rec

    def log_evolution_ticket(
        self, anomaly: ProgressAnomaly, recipe: ExperienceRecipe, *, succeeded: bool
    ) -> None:
        """Write a structured incident ticket so future algorithm updates can eliminate this class of failure."""
        if self.backlog_path is None:
            return
        self.backlog_path.parent.mkdir(parents=True, exist_ok=True)
        ticket = {
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "anomaly": anomaly.kind,
            "detail": anomaly.detail,
            "zone_hash": anomaly.zone_hash,
            "pos": [anomaly.x, anomaly.y],
            "level": anomaly.level,
            "recent_states": anomaly.recent_states,
            "situation": classify_situation(anomaly.recent_states),
            "recipe_id": recipe.recipe_id,
            "source": recipe.source,
            "plan_type": recipe.plan_type,
            "plan_args": recipe.plan_args,
            "diagnosis": recipe.diagnosis,
            "verified_success": succeeded,
        }
        with self.backlog_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(ticket, ensure_ascii=False) + "\n")
