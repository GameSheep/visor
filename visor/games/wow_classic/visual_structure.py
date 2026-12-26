"""Skin-invariant, heading-invariant, mirror-symmetric 3D structural vision & memory.

Why this exists:
  Raw pixel/HSV fingerprints (`VisualSceneMemory`) memorize *what one specific texture at one
  compass angle looked like*. Walking into a new biome (dark purple Tirisfal -> bright yellow
  Barrens / white snow Dun Morogh / green Elwynn), turning 90 degrees, or encountering the
  left-right mirror of the exact same wall/corridor layout makes pixel similarity collapse.

This module extracts a pure **3D spatial affordance signature** from OpenCV's 9-sector
corridor scan (and optional doorway scan), stripping away texture, palette, lighting, and
compass heading:
  1. Left/right mirror canonicalization: always orients the scene so the more open flank lies
     on the positive (+right) side, recording `mirror_sign in {+1, -1}`. Any recalled steering
     angle automatically un-mirrors via `rel_deg = canon_rel_deg * mirror_sign`.
  2. Structural archetype classification (`framed_doorway`, `doorway_gap`, `dead_end_wall`,
     `pillar_center`, `wall_with_flank`, `steep_slope`, `narrow_corridor`, `edge_wall`,
     `open_field`) + a 15-dim pure-geometry vector.
  3. `StructuralMemory`: cross-skin, cross-heading, cross-zone navigation habit bank that
     requires multi-site physical verification (>=2 independent sites >=24 yd apart) before
     transferring to new places/skins, decays over time, and immediately yields to any local
     counterexample.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any

from .tirisfal_route import dist_yards
from .visual_obstacle import DoorwayScan, VisualCorridorScan

# Only location-independent navigation actions may generalize across skins/zones.
TRANSFERABLE_STRUCTURAL_KINDS = frozenset({"avoid_terrain", "exit_door", "road_explore"})

# Compatible archetype pairs that may soft-match (with a small similarity penalty).
_COMPATIBLE_ARCHETYPES: frozenset[frozenset[str]] = frozenset({
    frozenset({"framed_doorway", "doorway_gap"}),
    frozenset({"doorway_gap", "wall_with_flank"}),
    frozenset({"wall_with_flank", "steep_slope"}),
    frozenset({"dead_end_wall", "wall_with_flank"}),
})


def _to_occupancy(risk: float) -> float:
    """Map raw OpenCV sector risk into skin/lighting-invariant occupancy [0=open, 1=blocked].

    Dark biomes (e.g. Tirisfal) score open sky+ground at ~0.20 while sunlit biomes (Barrens/snow)
    score ~0.00; similarly solid walls range 0.80..1.00 across lighting. Squashing around the
    passability boundary removes illumination offset noise while preserving obstacle geometry.
    """
    return max(0.0, min(1.0, (float(risk) - 0.30) / 0.45))


def _goal_bucket(canon_goal_rel_deg: float | None) -> str:
    if canon_goal_rel_deg is None:
        return "none"
    g = float(canon_goal_rel_deg)
    if abs(g) <= 22.0:
        return "straight"
    if abs(g) >= 125.0:
        return "behind"
    return "open" if g > 0.0 else "blocked"


@dataclass(frozen=True)
class StructuralSignature:
    """Pure 3D geometric layout of a forward view, canonicalized for left/right mirror symmetry."""

    archetype: str
    mirror_sign: int  # +1 = right flank is open/canonical, -1 = left flank was flipped onto right
    canon_risks: tuple[float, ...]  # 9 canonical sector risks (-44..+44 deg, open flank on right)
    corridor_width: int
    sky_visible: bool
    slope_continuity: float
    dead_end: bool
    need_backstep: bool
    goal_bucket: str  # "none" | "straight" | "open" | "blocked" | "behind"
    door_angle_canon: float | None = None
    vec: tuple[float, ...] = ()

    def unmirror_deg(self, canon_rel_deg: float) -> float:
        return round(float(canon_rel_deg) * self.mirror_sign, 1)


def extract_structural_signature(
    scan: VisualCorridorScan | None,
    *,
    goal_rel_deg: float | None = None,
    door: DoorwayScan | None = None,
) -> StructuralSignature | None:
    """Distill an OpenCV corridor scan (+ optional doorway) into a skin/heading/mirror-invariant signature."""
    if scan is None or not scan.valid or len(scan.sector_risks) != 9:
        return None

    risks = tuple(max(0.0, min(1.0, float(r))) for r in scan.sector_risks)
    left_r = float(scan.left_risk)
    right_r = float(scan.right_risk)

    # Canonicalize so the more open (lower-risk) flank is ALWAYS on the +right side.
    # Tie-break by outer edge clearance, then by desired goal side so symmetric scenes stay consistent.
    if left_r < right_r - 0.03:
        mirror_sign = -1
    elif right_r < left_r - 0.03:
        mirror_sign = 1
    elif risks[0] < risks[8] - 0.05:
        mirror_sign = -1
    elif risks[8] < risks[0] - 0.05:
        mirror_sign = 1
    elif goal_rel_deg is not None and abs(float(goal_rel_deg)) >= 10.0:
        mirror_sign = -1 if float(goal_rel_deg) < 0.0 else 1
    else:
        mirror_sign = 1

    canon_risks = risks[::-1] if mirror_sign < 0 else risks
    c_left = sum(canon_risks[1:4]) / 3.0
    c_mid = canon_risks[4]
    c_right = sum(canon_risks[5:8]) / 3.0

    canon_goal = float(goal_rel_deg) * mirror_sign if goal_rel_deg is not None else None
    gbucket = _goal_bucket(canon_goal)

    door_canon: float | None = None
    framed_door = bool(door is not None and door.valid and door.found and door.is_framed_doorway)
    if door is not None and door.valid and door.found:
        door_canon = round(float(door.door_angle_deg) * mirror_sign, 1)

    # Pure spatial archetype classification (0 color/texture dependence).
    if framed_door:
        archetype = "framed_doorway"
    elif scan.need_backstep or (
        scan.center_blocked
        and 1 <= scan.corridor_width <= 2
        and min(canon_risks) <= 0.42
        and max(c_left, c_right) >= 0.65
    ):
        archetype = "doorway_gap"
    elif scan.dead_end:
        archetype = "dead_end_wall"
    elif scan.center_blocked and scan.slope_continuity >= 0.50:
        archetype = "steep_slope"
    elif scan.center_blocked and c_left <= 0.48 and c_right <= 0.48:
        archetype = "pillar_center"
    elif scan.center_blocked:
        archetype = "wall_with_flank"
    elif c_left >= 0.55 and c_right >= 0.55:
        archetype = "narrow_corridor"
    elif c_left >= 0.58 and c_right <= 0.42:
        archetype = "edge_wall"
    elif scan.slope_continuity >= 0.55 and (max(canon_risks[2:7]) >= 0.50 or max(c_left, c_right) >= 0.52):
        archetype = "steep_slope"
    else:
        archetype = "open_field"

    goal_align = 0.0 if canon_goal is None else max(-1.0, min(1.0, canon_goal / 90.0))
    vec = (
        *(round(_to_occupancy(r), 3) for r in canon_risks),
        round(min(1.0, max(0.0, scan.corridor_width / 9.0)), 3),
        1.0 if scan.sky_visible else 0.0,
        round(min(1.0, max(0.0, float(scan.slope_continuity))), 3),
        1.0 if scan.need_backstep else 0.0,
        1.0 if scan.dead_end else 0.0,
        round(goal_align, 3),
    )
    return StructuralSignature(
        archetype=archetype,
        mirror_sign=mirror_sign,
        canon_risks=tuple(round(r, 3) for r in canon_risks),
        corridor_width=int(scan.corridor_width),
        sky_visible=bool(scan.sky_visible),
        slope_continuity=round(float(scan.slope_continuity), 3),
        dead_end=bool(scan.dead_end),
        need_backstep=bool(scan.need_backstep),
        goal_bucket=gbucket,
        door_angle_canon=door_canon,
        vec=vec,
    )


def structural_similarity(
    a_arch: str,
    a_vec: tuple[float, ...] | list[float],
    a_goal_bucket: str,
    b_arch: str,
    b_vec: tuple[float, ...] | list[float],
    b_goal_bucket: str,
) -> float:
    """Compute similarity in [0, 1] between two canonical pure-geometry signatures."""
    if len(a_vec) != 15 or len(b_vec) != 15:
        return 0.0
    if a_arch != b_arch:
        if frozenset({a_arch, b_arch}) not in _COMPATIBLE_ARCHETYPES:
            return 0.0
        arch_pen = 0.08
    else:
        arch_pen = 0.0

    # 1) 9-sector canonical occupancy profile with +-1 sector (~11 deg) yaw/lighting-edge tolerance
    profile_sim = 0.0
    for shift in (-1, 0, 1):
        n_ov = 9 - abs(shift)
        diff_sum = 0.0
        for i in range(n_ov):
            ai = i + (shift if shift > 0 else 0)
            bi = i + (-shift if shift < 0 else 0)
            diff_sum += abs(float(a_vec[ai]) - float(b_vec[bi]))
        l1 = diff_sum / n_ov
        shift_pen = 0.03 if shift != 0 else 0.0
        cand = max(0.0, 1.0 - l1 * 1.45 - shift_pen)
        if cand > profile_sim:
            profile_sim = cand

    # 2) Affordance agreement (corridor width, sky, slope, backstep, dead_end: 22% weight)
    # Dead-end and backstep mismatches are strong structural divergences.
    if abs(float(a_vec[13]) - float(b_vec[13])) > 0.5:
        return max(0.0, profile_sim * 0.65 - arch_pen)
    aff_diff = (
        abs(float(a_vec[9]) - float(b_vec[9])) * 0.30
        + abs(float(a_vec[10]) - float(b_vec[10])) * 0.20
        + abs(float(a_vec[11]) - float(b_vec[11])) * 0.25
        + abs(float(a_vec[12]) - float(b_vec[12])) * 0.25
    )
    aff_sim = max(0.0, 1.0 - aff_diff)

    # 3) Relative goal alignment compatibility (10% weight)
    if a_goal_bucket == "none" or b_goal_bucket == "none" or a_goal_bucket == b_goal_bucket:
        goal_sim = 1.0
    elif {a_goal_bucket, b_goal_bucket} <= {"straight", "open"}:
        goal_sim = 0.75
    else:
        goal_sim = max(0.0, 1.0 - abs(float(a_vec[14]) - float(b_vec[14])) * 0.65)

    sim = 0.68 * profile_sim + 0.22 * aff_sim + 0.10 * goal_sim - arch_pen
    return round(max(0.0, min(1.0, sim)), 4)


@dataclass
class StructuralHabit:
    """Reusable skin-independent, mirror-normalized 3D navigation habit."""

    habit_id: str
    mode: str
    kind: str  # avoid_terrain | exit_door | road_explore
    archetype: str
    goal_bucket: str
    canon_rel_deg: float
    dist_yd: float
    priority: int
    backstep: bool = False
    description: str = ""
    vec: list[float] = field(default_factory=list)
    wins: int = 0
    fails: int = 0
    uses: int = 1
    last_used_at: float = 0.0
    win_sites: list[list[float]] = field(default_factory=list)   # [[zone, x, y], ...]
    fail_sites: list[list[float]] = field(default_factory=list)  # [[zone, x, y, at], ...]


def _is_featureless_road_habit(kind: str, vec: list[float] | tuple[float, ...]) -> bool:
    """Reject degenerate all-zero-occupancy road_explore habits (open hills posing as slopes)."""
    return kind == "road_explore" and len(vec) >= 9 and max(float(v) for v in vec[:9]) < 0.35


class StructuralMemory:
    """Cross-skin, cross-heading, cross-zone structural habit store with local refutation."""

    TTL = 14 * 86400.0
    FAIL_TTL = 3600.0
    SITE_YD = 24.0
    LIMIT = 128

    def __init__(self, rows: list[dict[str, Any]] | tuple[dict[str, Any], ...] = ()) -> None:
        self.habits: list[StructuralHabit] = []
        self.hits = 0
        self.evictions = 0
        self._seq = 0
        now = time.time()
        for row in list(rows)[-self.LIMIT:]:
            if not isinstance(row, dict):
                continue
            try:
                vec = [float(v) for v in (row.get("vec") or [])]
                if len(vec) != 15:
                    continue
                kind = str(row.get("kind") or "")
                if kind not in TRANSFERABLE_STRUCTURAL_KINDS:
                    continue
                if _is_featureless_road_habit(kind, vec):
                    continue
                ts = float(row.get("last_used_at", 0.0) or 0.0)
                if ts > 0.0 and not (0.0 <= now - ts < self.TTL):
                    continue
                hid = str(row.get("habit_id") or "")
                if not hid:
                    continue
                suffix = hid.rpartition("_")[2]
                if suffix.isdecimal():
                    self._seq = max(self._seq, int(suffix))
                win_sites = [
                    [float(s[0]), float(s[1]), float(s[2])]
                    for s in (row.get("win_sites") or [])
                    if isinstance(s, (list, tuple)) and len(s) >= 3
                ][-16:]
                fail_sites = [
                    [float(s[0]), float(s[1]), float(s[2]), float(s[3])]
                    for s in (row.get("fail_sites") or [])
                    if isinstance(s, (list, tuple)) and len(s) >= 4
                    and 0.0 <= now - float(s[3]) < self.FAIL_TTL
                ][-16:]
                self.habits.append(
                    StructuralHabit(
                        habit_id=hid,
                        mode=str(row.get("mode") or "quest"),
                        kind=kind,
                        archetype=str(row.get("archetype") or ""),
                        goal_bucket=str(row.get("goal_bucket") or "none"),
                        canon_rel_deg=round(float(row.get("canon_rel_deg", 0.0)), 1),
                        dist_yd=round(float(row.get("dist_yd", 25.0)), 1),
                        priority=int(row.get("priority", 95)),
                        backstep=bool(row.get("backstep", False)),
                        description=str(row.get("description") or "")[:90],
                        vec=vec,
                        wins=int(row.get("wins", 0)),
                        fails=int(row.get("fails", 0)),
                        uses=int(row.get("uses", 1)),
                        last_used_at=ts or now,
                        win_sites=win_sites,
                        fail_sites=fail_sites,
                    )
                )
            except (TypeError, ValueError):
                continue

    def dump(self) -> list[dict[str, Any]]:
        now = time.time()
        out: list[dict[str, Any]] = []
        for h in self.habits[-self.LIMIT:]:
            if h.last_used_at > 0.0 and not (0.0 <= now - h.last_used_at < self.TTL):
                continue
            h.fail_sites = [s for s in h.fail_sites if 0.0 <= now - s[3] < self.FAIL_TTL][-16:]
            out.append(asdict(h))
        return out

    def _next_id(self) -> str:
        self._seq += 1
        return f"st_{self._seq}"

    def _near_site(self, site: list[float], zone_hash: int, pos: tuple[float, float]) -> bool:
        return int(site[0]) == int(zone_hash) and dist_yards(site[1], site[2], *pos, zone_hash=zone_hash) < self.SITE_YD

    def _has_local_fail(self, habit: StructuralHabit, zone_hash: int, pos: tuple[float, float] | None, now: float) -> bool:
        if not zone_hash or pos is None or not (0 < pos[0] < 100 and 0 < pos[1] < 100):
            return False
        return any(
            0.0 <= now - s[3] < self.FAIL_TTL and self._near_site(s, zone_hash, pos)
            for s in habit.fail_sites
        )

    def _has_local_win(self, habit: StructuralHabit, zone_hash: int, pos: tuple[float, float] | None) -> bool:
        if not zone_hash or pos is None or not (0 < pos[0] < 100 and 0 < pos[1] < 100):
            return False
        return any(self._near_site(s, zone_hash, pos) for s in habit.win_sites)

    def remember(
        self,
        sig: StructuralSignature | None,
        *,
        mode: str,
        kind: str,
        rel_deg: float,
        dist_yd: float,
        priority: int,
        description: str = "",
        zone_hash: int = 0,
        pos: tuple[float, float] | None = None,
        verified: bool = False,
    ) -> StructuralHabit | None:
        """Store or merge a canonicalized structural navigation habit (never transfers open_field noise)."""
        if sig is None or kind not in TRANSFERABLE_STRUCTURAL_KINDS:
            return None
        # Pure open_field or zero-obstacle occupancy carries no transferable geometric rule.
        if sig.archetype == "open_field" and kind in ("avoid_terrain", "road_explore"):
            return None
        if _is_featureless_road_habit(kind, sig.vec):
            return None
        canon_rel = round(float(rel_deg) * sig.mirror_sign, 1)
        now = time.time()

        # Merge into an existing matching canonical habit with compatible action angle.
        best_match: StructuralHabit | None = None
        best_sim = 0.0
        for h in self.habits:
            if h.mode != mode or h.kind != kind or h.archetype != sig.archetype:
                continue
            if abs(h.canon_rel_deg - canon_rel) > 22.0:
                continue
            sim = structural_similarity(
                sig.archetype, sig.vec, sig.goal_bucket,
                h.archetype, h.vec, h.goal_bucket,
            )
            if sim >= 0.88 and sim > best_sim:
                best_sim = sim
                best_match = h

        if best_match is not None:
            # Smoothly blend canonical vector & steering angle toward verified geometry.
            alpha = 0.25 if verified else 0.15
            best_match.vec = [
                round((1.0 - alpha) * old + alpha * new, 3)
                for old, new in zip(best_match.vec, sig.vec)
            ]
            best_match.canon_rel_deg = round((1.0 - alpha) * best_match.canon_rel_deg + alpha * canon_rel, 1)
            best_match.dist_yd = round((1.0 - alpha) * best_match.dist_yd + alpha * float(dist_yd), 1)
            best_match.priority = max(best_match.priority, int(priority))
            best_match.backstep = best_match.backstep or sig.need_backstep
            if description:
                best_match.description = description.strip()[:90]
            best_match.uses += 1
            best_match.last_used_at = now
            if verified:
                self._credit_win(best_match, zone_hash, pos, now)
            return best_match

        hid = self._next_id()
        h = StructuralHabit(
            habit_id=hid,
            mode=mode,
            kind=kind,
            archetype=sig.archetype,
            goal_bucket=sig.goal_bucket,
            canon_rel_deg=canon_rel,
            dist_yd=round(float(dist_yd), 1),
            priority=int(priority),
            backstep=sig.need_backstep,
            description=(description or f"{sig.archetype}:{canon_rel:+.0f}°").strip()[:90],
            vec=list(sig.vec),
            wins=0,
            fails=0,
            uses=1,
            last_used_at=now,
        )
        if verified:
            self._credit_win(h, zone_hash, pos, now)
        self.habits.append(h)
        if len(self.habits) > self.LIMIT:
            worst = min(self.habits[:-1], key=lambda item: (len(item.win_sites), item.wins - item.fails * 2, item.last_used_at))
            self.habits.remove(worst)
        return h

    def _credit_win(
        self,
        habit: StructuralHabit,
        zone_hash: int,
        pos: tuple[float, float] | None,
        now: float,
    ) -> None:
        habit.wins += 1
        habit.last_used_at = now
        if zone_hash and pos is not None and 0 < pos[0] < 100 and 0 < pos[1] < 100:
            # Remove any local failure now that it succeeded here.
            habit.fail_sites = [s for s in habit.fail_sites if not self._near_site(s, zone_hash, pos)]
            if not any(self._near_site(s, zone_hash, pos) for s in habit.win_sites):
                habit.win_sites.append([float(zone_hash), round(pos[0], 2), round(pos[1], 2)])
                habit.win_sites = habit.win_sites[-16:]

    def record_outcome(
        self,
        habit_id: str,
        *,
        success: bool,
        zone_hash: int = 0,
        pos: tuple[float, float] | None = None,
    ) -> bool:
        """Update a structural habit from real physical outcome; returns True if evicted."""
        now = time.time()
        for idx, h in enumerate(self.habits):
            if h.habit_id != habit_id:
                continue
            if success:
                self._credit_win(h, zone_hash, pos, now)
                return False
            h.fails += 1
            h.last_used_at = now
            if zone_hash and pos is not None and 0 < pos[0] < 100 and 0 < pos[1] < 100:
                h.fail_sites = [
                    s for s in h.fail_sites
                    if 0.0 <= now - s[3] < self.FAIL_TTL and not self._near_site(s, zone_hash, pos)
                ]
                h.fail_sites.append([float(zone_hash), round(pos[0], 2), round(pos[1], 2), now])
                h.fail_sites = h.fail_sites[-16:]
                # Also strip a prior local win at this same spot since it just failed here.
                h.win_sites = [s for s in h.win_sites if not self._near_site(s, zone_hash, pos)]
            if (h.fails >= 2 and h.fails >= h.wins) or (h.fails >= 1 and h.wins <= 1):
                self.habits.pop(idx)
                self.evictions += 1
                return True
            return False
        return False

    def match(
        self,
        sig: StructuralSignature | None,
        *,
        mode: str,
        zone_hash: int = 0,
        pos: tuple[float, float] | None = None,
        min_sim: float = 0.85,
        exclude_ids: set[str] | None = None,
        min_sites: int = 2,
    ) -> tuple[StructuralHabit, float, float] | None:
        """Find best transferable structural habit and return `(habit, sim, unmirrored_rel_deg)`.

        Cross-site/cross-skin transfer requires `>= min_sites` (default 2) spatially independent
        verified winning sites (`>= 24 yd` apart) and `wins > fails`, with zero local failure.
        """
        if sig is None or not self.habits:
            return None
        if sig.archetype == "open_field":
            return None
        now = time.time()
        best: tuple[float, StructuralHabit, float] | None = None
        for h in self.habits:
            if h.mode != mode:
                continue
            if _is_featureless_road_habit(h.kind, h.vec):
                continue
            if exclude_ids and h.habit_id in exclude_ids:
                continue
            if h.last_used_at > 0.0 and not (0.0 <= now - h.last_used_at < self.TTL):
                continue
            if h.wins <= h.fails:
                continue
            if self._has_local_fail(h, zone_hash, pos, now):
                continue
            local_win = self._has_local_win(h, zone_hash, pos)
            if not local_win and len(h.win_sites) < min_sites:
                continue
            sim = structural_similarity(
                sig.archetype, sig.vec, sig.goal_bucket,
                h.archetype, h.vec, h.goal_bucket,
            )
            if sim < min_sim:
                continue
            # Prefer higher structural match, corroborated by more independent sites.
            score = sim + min(0.06, 0.015 * len(h.win_sites))
            if best is None or score > best[0]:
                best = (score, h, sim)
        if best is None:
            return None
        _, habit, sim = best
        habit.uses += 1
        habit.last_used_at = now
        self.hits += 1
        return habit, round(sim, 3), sig.unmirror_deg(habit.canon_rel_deg)
