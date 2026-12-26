"""Pure-OpenCV Episodic Visual Memory (Zero-Grid, Game-Agnostic).

Eliminates redundant Vision-LLM calls once an area has been explored:
1. Temporal Scene Dedup (<0.4ms):
   When the 3D playfield (excluding HUD/minimap/chat/avatar) still closely matches the
   last frame sent to the vision model, skips redundant API calls and keeps following
   the active persistent objective (0 tokens).
2. Persistent Scene-Habit Memory Bank (<0.8ms):
   Remembers "how we navigated / detoured / explored when we saw a scene like this before"
   as lighting-normalized OpenCV descriptors (structure + Sobel edges + HSV color layout).
   Matches across revisits and across sessions without any static coordinate grid!
   Includes automatic self-correction: if a recalled decision triggers a wall/slope stall
   or death within 5s, it is penalized/evicted and the vision model is woken immediately.
3. Visual Mob / Target Habit Memory (<0.2ms):
   Fingerprints the target unit frame / nameplate appearance to remember whether a mob
   type is a quest target, safe melee kill, cautious pull, or dangerous elite to avoid.

Zero game memory reads — operates 100% on captured BGR image frames.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .visual_structure import StructuralMemory


_SAFE_COMBAT_STYLES = frozenset({"melee", "cautious", "avoid"})


def _angle_diff(a: float, b: float) -> float:
    return (b - a + 180.0) % 360.0 - 180.0


def _l2_normalize(vec: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return (vec / norm).astype(np.float32)


def _quantize_unit(vec: np.ndarray) -> list[int]:
    """Pack a float32 unit vector into compact int8 [-127, 127] JSON list (~1 KB per scene)."""
    peak = float(np.max(np.abs(vec)))
    if peak < 1e-6:
        return [0] * int(vec.size)
    scaled = np.clip(np.round(vec / peak * 127.0), -127.0, 127.0).astype(np.int16)
    return [int(v) for v in scaled.tolist()]


def _dequantize_unit(vals: list[int] | list[float]) -> np.ndarray | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float32)
    return _l2_normalize(arr)


@dataclass
class VisualFingerprint:
    """Compact lighting-normalized OpenCV descriptor of a 3D scene or target frame."""

    gray: np.ndarray  # unit-norm zero-mean structure vector
    edge: np.ndarray  # unit-norm Sobel gradient-magnitude vector
    color: np.ndarray  # unit-norm coarse HSV histogram

    def to_compact(self) -> dict[str, list[int]]:
        return {
            "g": _quantize_unit(self.gray),
            "e": _quantize_unit(self.edge),
            "c": _quantize_unit(self.color),
        }

    @classmethod
    def from_compact(cls, raw: dict[str, Any]) -> VisualFingerprint | None:
        g = _dequantize_unit(raw.get("g", []))
        e = _dequantize_unit(raw.get("e", []))
        c = _dequantize_unit(raw.get("c", []))
        if g is None or e is None or c is None:
            return None
        return cls(gray=g, edge=e, color=c)


def compute_scene_fingerprint(frame: np.ndarray | None) -> VisualFingerprint | None:
    """Extract a <0.5ms lighting-invariant 3D playfield descriptor (excluding HUD & avatar).

    Returns None for uniform/blank frames (e.g. loading screens or untextured mocks) so
    they never cause spurious cache hits.
    """
    if frame is None or frame.ndim != 3 or frame.shape[0] < 96 or frame.shape[1] < 128:
        return None
    h, w = frame.shape[:2]
    # Crop 3D world interior: skip top lamp/unit-frames (0..14%), right minimap (82..100%),
    # left margins (0..8%), and bottom chat/action bars (78..100%).
    y0, y1 = int(h * 0.14), int(h * 0.78)
    x0, x1 = int(w * 0.08), int(w * 0.82)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    # Fast stride pre-decimation for J1900 CPU (<0.5ms), then smooth resize to 48x36
    stride = 4 if (roi.shape[0] >= 288 and roi.shape[1] >= 384) else 1
    small = cv2.resize(roi[::stride, ::stride], (48, 36), interpolation=cv2.INTER_AREA)
    gray_48 = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Mask out player character silhouette at bottom-center of the cropped ROI
    # (prevents armor/weapon swing or idle animation from perturbing scene similarity)
    mask = np.ones((36, 48), dtype=bool)
    mask[23:36, 19:29] = False
    valid_pixels = gray_48[mask]
    if float(np.std(valid_pixels)) < 3.5:
        return None

    # Fill masked avatar zone with neighborhood median so Sobel doesn't see fake box edges
    med_val = float(np.median(valid_pixels))
    gray_clean = gray_48.copy()
    gray_clean[~mask] = med_val

    # 1) Zero-mean unit-norm luminance structure (16x12 = 192 dim)
    g16 = cv2.resize(gray_clean, (16, 12), interpolation=cv2.INTER_AREA).reshape(-1)
    g16 = g16 - float(np.mean(g16))
    gray_vec = _l2_normalize(g16)
    if gray_vec is None:
        return None

    # 2) Sobel gradient magnitude structure (16x12 = 192 dim, day/night tint invariant)
    gx = cv2.Sobel(gray_clean, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_clean, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    e16 = cv2.resize(mag, (16, 12), interpolation=cv2.INTER_AREA).reshape(-1)
    edge_vec = _l2_normalize(e16)
    if edge_vec is None:
        return None

    # 3) Coarse HSV histogram (12 hue + 4 sat + 4 val = 20 dim)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hsv_valid = hsv[mask]
    h_hist = np.histogram(hsv_valid[:, 0], bins=12, range=(0, 180))[0].astype(np.float32)
    s_hist = np.histogram(hsv_valid[:, 1], bins=4, range=(0, 256))[0].astype(np.float32)
    v_hist = np.histogram(hsv_valid[:, 2], bins=4, range=(0, 256))[0].astype(np.float32)
    color_vec = _l2_normalize(np.concatenate([h_hist, s_hist, v_hist]))
    if color_vec is None:
        return None

    return VisualFingerprint(gray=gray_vec, edge=edge_vec, color=color_vec)


def compute_target_fingerprint(frame: np.ndarray | None) -> VisualFingerprint | None:
    """Extract a <0.2ms descriptor of the selected Target Unit Frame (mob name/portrait/level).

    Works purely on pixels in the standard target-frame zone (top-left next to player frame).
    Returns None when the region is blank/flat (e.g. untextured mocks or no target HUD).
    """
    if frame is None or frame.ndim != 3 or frame.shape[0] < 96 or frame.shape[1] < 128:
        return None
    h, w = frame.shape[:2]
    # Target portrait + level badge + elite frame + name tail (clear of top-left lamp strip!)
    y0, y1 = int(h * 0.022), int(h * 0.112)
    x0, x1 = int(w * 0.36), int(w * 0.47)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    small = cv2.resize(roi, (36, 16), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if float(np.std(gray)) < 5.0:
        return None

    g18 = cv2.resize(gray, (18, 8), interpolation=cv2.INTER_AREA).reshape(-1)
    g18 = g18 - float(np.mean(g18))
    gray_vec = _l2_normalize(g18)
    if gray_vec is None:
        return None

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    e18 = cv2.resize(cv2.magnitude(gx, gy), (18, 8), interpolation=cv2.INTER_AREA).reshape(-1)
    edge_vec = _l2_normalize(e18)
    if edge_vec is None:
        return None

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h_hist = np.histogram(hsv[:, 0], bins=10, range=(0, 180))[0].astype(np.float32)
    s_hist = np.histogram(hsv[:, 1], bins=4, range=(0, 256))[0].astype(np.float32)
    v_hist = np.histogram(hsv[:, 2], bins=4, range=(0, 256))[0].astype(np.float32)
    color_vec = _l2_normalize(np.concatenate([h_hist, s_hist, v_hist]))
    if color_vec is None:
        return None

    return VisualFingerprint(gray=gray_vec, edge=edge_vec, color=color_vec)


def fingerprint_similarity(a: VisualFingerprint | None, b: VisualFingerprint | None) -> float:
    """Blended visual similarity score in [-1.0, 1.0]; >=0.86 indicates nearly identical 3D view."""
    if a is None or b is None:
        return 0.0
    if a.gray.shape != b.gray.shape or a.edge.shape != b.edge.shape or a.color.shape != b.color.shape:
        return 0.0
    g_sim = float(np.dot(a.gray, b.gray))
    e_sim = float(np.dot(a.edge, b.edge))
    c_sim = float(np.dot(a.color, b.color))
    # Require structural agreement too: high color similarity alone must NEVER pass as a match!
    if g_sim < 0.45 and e_sim < 0.55:
        return min(0.55, 0.45 * g_sim + 0.35 * e_sim + 0.20 * c_sim)
    return 0.45 * g_sim + 0.35 * e_sim + 0.20 * c_sim


@dataclass
class VisualSceneEntry:
    """Learned visual navigation habit: 'when the 3D scene looks like this, go this way'."""

    entry_id: str
    mode: str
    kind: str  # quest_npc | quest_area | mob_camp | road_explore | exit_door | avoid_terrain
    rel_deg: float
    dist_yd: float
    priority: int
    description: str
    heading_deg: float | None = None
    is_quest_mob: bool = False
    combat_style: str = "melee"
    wins: int = 0
    legacy_wins: int = 0
    fails: int = 0
    uses: int = 1
    last_used_at: float = 0.0
    zone_hash: int = 0
    fp_data: dict[str, list[int]] = field(default_factory=dict)


@dataclass
class VisualMobEntry:
    """Learned visual mob habit: 'is this mob a quest mob, and how should we fight/avoid it?'."""

    mob_id: str
    label: str
    is_quest_mob: bool = False
    combat_style: str = "melee"  # melee | cautious | avoid
    kills: int = 0
    deaths: int = 0
    avg_hp_loss: float = 0.0
    easy_kills: int = 0
    loss_samples: int = 0
    last_seen_at: float = 0.0
    zone_hash: int = 0
    fp_data: dict[str, list[int]] = field(default_factory=dict)


class VisualSceneMemory:
    """Persistent OpenCV visual scene & mob habit bank with automatic self-correction."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_scenes: int = 180,
        max_mobs: int = 80,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.max_scenes = max_scenes
        self.max_mobs = max_mobs
        self.scenes: list[VisualSceneEntry] = []
        self._scene_fps: dict[str, VisualFingerprint] = {}
        self.mobs: list[VisualMobEntry] = []
        self._mob_fps: dict[str, VisualFingerprint] = {}
        self.structural = StructuralMemory()
        self.dirty = False
        self.scene_hits = 0
        self.scene_evictions = 0
        self.mob_hits = 0
        self._seq = 0
        self._last_wall_ts = 0.0
        if self.path is not None and self.path.is_file():
            self.load(self.path)

    def _wall_now(self) -> float:
        """Strictly increasing Unix wall-clock timestamp so rebooting never reverses LRU eviction."""
        ts = time.time()
        if ts <= self._last_wall_ts:
            ts = self._last_wall_ts + 1e-4
        self._last_wall_ts = ts
        return ts

    @staticmethod
    def _normalize_loaded_ts(ts: float, baseline_wall: float) -> tuple[float, bool]:
        """Repair pre-fix persisted monotonic uptime values (< 1e9) into historical wall-clock timestamps."""
        val = float(ts or 0.0)
        if 0.0 < val < 1_000_000_000.0:
            return baseline_wall - 86400.0 + min(86000.0, val / 1000.0), True
        return val, False

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq}"

    def load(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_file():
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return
        # Old saves reused len(bank) as the next id after eviction. Reserve
        # every existing suffix before splitting collisions, even sparse ids.
        reserved = [str(item.get(key,"")).rpartition("_")[2]
                    for bank,key in (("scenes","entry_id"),("mobs","mob_id"))
                    for item in raw.get(bank,[]) if isinstance(item,dict)]
        self._seq = max([int(raw.get("last_id",0))]+[int(v) for v in reserved if v.isdecimal()])
        legacy = raw.get("version",1) == 1
        self.dirty = legacy
        self.scenes = []
        self._scene_fps = {}
        load_wall = time.time()
        for item in raw.get("scenes", []):
            try:
                fp = VisualFingerprint.from_compact(item.get("fp_data", {}))
                if fp is None:
                    continue
                norm_ts, repaired = self._normalize_loaded_ts(float(item.get("last_used_at", 0.0)), load_wall)
                if repaired:
                    self.dirty = True
                ent = VisualSceneEntry(
                    entry_id=str(item["entry_id"]),
                    mode=str(item.get("mode", "grind")),
                    kind=str(item.get("kind", "road_explore")),
                    rel_deg=float(item.get("rel_deg", 0.0)),
                    dist_yd=float(item.get("dist_yd", 35.0)),
                    priority=int(item.get("priority", 90)),
                    description=str(item.get("description", ""))[:120],
                    heading_deg=float(item["heading_deg"]) if item.get("heading_deg") is not None else None,
                    is_quest_mob=bool(item.get("is_quest_mob", False)),
                    combat_style=str(item.get("combat_style", "melee")),
                    wins=0 if legacy else int(item.get("wins",0)),
                    legacy_wins=int(item.get("wins" if legacy else "legacy_wins",0)),
                    fails=int(item.get("fails", 0)),
                    uses=int(item.get("uses", 1)),
                    last_used_at=norm_ts,
                    zone_hash=int(item.get("zone_hash", 0)),
                    fp_data=item.get("fp_data", {}),
                )
                if ent.entry_id in self._scene_fps:
                    ent.entry_id = self._next_id("sc")
                    self.dirty = True
                self.scenes.append(ent)
                self._scene_fps[ent.entry_id] = fp
            except Exception:
                continue

        self.mobs = []
        self._mob_fps = {}
        for item in raw.get("mobs", []):
            try:
                fp = VisualFingerprint.from_compact(item.get("fp_data", {}))
                if fp is None:
                    continue
                norm_mts, repaired_m = self._normalize_loaded_ts(float(item.get("last_seen_at", 0.0)), load_wall)
                if repaired_m:
                    self.dirty = True
                mob = VisualMobEntry(
                    mob_id=str(item["mob_id"]),
                    label=str(item.get("label", "未知目标"))[:60],
                    is_quest_mob=bool(item.get("is_quest_mob", False)),
                    combat_style=str(item.get("combat_style", "melee")),
                    kills=int(item.get("kills", 0)),
                    deaths=int(item.get("deaths", 0)),
                    avg_hp_loss=float(item.get("avg_hp_loss", 0.0)),
                    easy_kills=int(item.get("easy_kills",0)),
                    loss_samples=int(item.get("loss_samples",item.get("kills",0))),
                    last_seen_at=norm_mts,
                    zone_hash=int(item.get("zone_hash", 0)),
                    fp_data=item.get("fp_data", {}),
                )
                if mob.mob_id in self._mob_fps:
                    mob.mob_id = self._next_id("mob")
                    self.dirty = True
                self.mobs.append(mob)
                self._mob_fps[mob.mob_id] = fp
            except Exception:
                continue
        self.structural = StructuralMemory(raw.get("structural", []))

    def save(self, path: str | Path | None = None) -> None:
        out = Path(path) if path is not None else self.path
        if out is None:
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 3,
            "last_id": self._seq,
            "scenes": [asdict(s) for s in self.scenes],
            "mobs": [asdict(m) for m in self.mobs],
            "structural": self.structural.dump(),
        }
        tmp = out.with_suffix(out.suffix+".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(out)
        self.dirty = False

    def remember_scene(
        self,
        fp: VisualFingerprint | None,
        *,
        mode: str,
        kind: str,
        rel_deg: float,
        dist_yd: float,
        priority: int,
        description: str,
        heading_deg: float | None = None,
        is_quest_mob: bool = False,
        combat_style: str = "melee",
        zone_hash: int = 0,
        now: float = 0.0,
    ) -> VisualSceneEntry | None:
        """Store or refresh a verified Vision-LLM scene habit."""
        if fp is None:
            return None
        wall_ts = self._wall_now()
        zh = int(zone_hash or 0)
        style = combat_style if combat_style in _SAFE_COMBAT_STYLES else "melee"
        for ent in self.scenes:
            if ent.mode != mode:
                continue
            if zh and ent.zone_hash and ent.zone_hash != zh:
                continue
            efp = self._scene_fps.get(ent.entry_id)
            if efp is None:
                continue
            if (
                heading_deg is not None
                and ent.heading_deg is not None
                and abs(_angle_diff(heading_deg, ent.heading_deg)) > 25.0
            ):
                continue
            sim = fingerprint_similarity(fp, efp)
            if sim >= 0.91:
                if ent.kind != kind or abs(_angle_diff(ent.rel_deg,rel_deg)) > 20:
                    ent.wins = ent.legacy_wins = ent.fails = 0
                ent.kind = kind
                ent.rel_deg = round(float(rel_deg), 1)
                ent.dist_yd = round(float(dist_yd), 1)
                ent.priority = int(priority)
                ent.description = description.strip()[:120]
                ent.heading_deg = round(float(heading_deg), 1) if heading_deg is not None else ent.heading_deg
                ent.is_quest_mob = bool(is_quest_mob)
                ent.combat_style = style
                if zh and not ent.zone_hash:
                    ent.zone_hash = zh
                ent.uses += 1
                ent.last_used_at = wall_ts
                ent.fp_data = fp.to_compact()
                self._scene_fps[ent.entry_id] = fp
                self.dirty = True
                return ent

        eid = self._next_id("sc")
        ent = VisualSceneEntry(
            entry_id=eid,
            mode=mode,
            kind=kind,
            rel_deg=round(float(rel_deg), 1),
            dist_yd=round(float(dist_yd), 1),
            priority=int(priority),
            description=description.strip()[:120],
            heading_deg=round(float(heading_deg), 1) if heading_deg is not None else None,
            is_quest_mob=bool(is_quest_mob),
            combat_style=style,
            wins=0,
            fails=0,
            uses=1,
            last_used_at=wall_ts,
            zone_hash=zh,
            fp_data=fp.to_compact(),
        )
        self.scenes.append(ent)
        self._scene_fps[eid] = fp
        if len(self.scenes) > self.max_scenes:
            worst = min(self.scenes[:-1], key=lambda s: (s.wins - s.fails * 2, s.last_used_at))
            self.scenes.remove(worst)
            self._scene_fps.pop(worst.entry_id, None)
        self.dirty = True
        return ent

    def match_scene(
        self,
        fp: VisualFingerprint | None,
        *,
        mode: str,
        heading_deg: float | None = None,
        min_sim: float = 0.87,
        exclude_ids: set[str] | None = None,
        zone_hash: int = 0,
        now: float = 0.0,
    ) -> tuple[VisualSceneEntry, float] | None:
        """Find the closest trusted historical scene habit (<0.8ms for 180 entries)."""
        if fp is None or not self.scenes:
            return None
        zh = int(zone_hash or 0)
        best_ent: VisualSceneEntry | None = None
        best_sim = -1.0
        for ent in self.scenes:
            if ent.mode != mode:
                continue
            if zh and ent.zone_hash and ent.zone_hash != zh:
                continue
            if exclude_ids and ent.entry_id in exclude_ids:
                continue
            if ent.fails >= 2 and ent.fails > ent.wins:
                continue
            if heading_deg is not None and ent.heading_deg is not None:
                if abs(_angle_diff(heading_deg, ent.heading_deg)) > 28.0:
                    continue
            efp = self._scene_fps.get(ent.entry_id)
            if efp is None:
                continue
            sim = fingerprint_similarity(fp, efp)
            req = min_sim if (heading_deg is not None and ent.heading_deg is not None) else max(min_sim, 0.89)
            if not ent.wins or ent.fails:
                req = max(req, 0.90 if (ent.legacy_wins > 0 and ent.fails == 0) else 0.92)
            if sim >= req and sim > best_sim:
                best_sim = sim
                best_ent = ent
        if best_ent is None:
            return None
        best_ent.uses += 1
        best_ent.last_used_at = self._wall_now()
        self.scene_hits += 1
        self.dirty = True
        return best_ent, round(best_sim, 3)

    def record_scene_outcome(self, entry_id: str, *, success: bool) -> None:
        """Reinforce working visual habits or immediately evict misleading ones."""
        for idx, ent in enumerate(self.scenes):
            if ent.entry_id != entry_id:
                continue
            if success:
                ent.wins += 1
                ent.last_used_at = self._wall_now()
            else:
                ent.fails += 1
                if ent.fails >= 2 or (ent.fails >= 1 and ent.wins <= 1):
                    self.scenes.pop(idx)
                    self._scene_fps.pop(entry_id, None)
                    self.scene_evictions += 1
            self.dirty = True
            return

    def _find_mob(
        self,
        fp: VisualFingerprint | None,
        *,
        min_sim: float = 0.88,
        zone_hash: int = 0,
    ) -> tuple[VisualMobEntry, float] | None:
        if fp is None or not self.mobs:
            return None
        zh = int(zone_hash or 0)
        best_mob: VisualMobEntry | None = None
        best_sim = -1.0
        for mob in self.mobs:
            if zh and mob.zone_hash and mob.zone_hash != zh:
                continue
            mfp = self._mob_fps.get(mob.mob_id)
            if mfp is None:
                continue
            sim = fingerprint_similarity(fp, mfp)
            if sim >= min_sim and sim > best_sim:
                best_sim = sim
                best_mob = mob
        if best_mob is None:
            return None
        return best_mob, round(best_sim, 3)

    def match_mob(
        self,
        fp: VisualFingerprint | None,
        *,
        min_sim: float = 0.88,
        zone_hash: int = 0,
        now: float = 0.0,
    ) -> tuple[VisualMobEntry, float] | None:
        """Identify a previously encountered mob appearance from its target-frame pixels."""
        found = self._find_mob(fp, min_sim=min_sim, zone_hash=zone_hash)
        if found is None:
            return None
        mob, sim = found
        mob.last_seen_at = self._wall_now()
        self.mob_hits += 1
        return mob, sim

    def remember_mob(
        self,
        fp: VisualFingerprint | None,
        *,
        label: str = "",
        is_quest_mob: bool | None = None,
        combat_style: str | None = None,
        killed: bool = False,
        died: bool = False,
        hp_loss: float | None = None,
        zone_hash: int = 0,
        now: float = 0.0,
    ) -> VisualMobEntry | None:
        """Record or update combat/quest experience for a visually-fingerprinted mob."""
        if fp is None:
            return None
        wall_ts = self._wall_now()
        zh = int(zone_hash or 0)
        matched = self._find_mob(fp, min_sim=0.88, zone_hash=zh)
        if matched is not None:
            mob = matched[0]
            if label:
                mob.label = label.strip()[:60]
            if is_quest_mob is not None:
                mob.is_quest_mob = bool(is_quest_mob)
            if zh and not mob.zone_hash:
                mob.zone_hash = zh
            if combat_style in _SAFE_COMBAT_STYLES and not (mob.kills or mob.deaths):
                mob.combat_style = str(combat_style)
        else:
            mid = self._next_id("mob")
            mob = VisualMobEntry(
                mob_id=mid,
                label=(label or "常规目标").strip()[:60],
                is_quest_mob=bool(is_quest_mob) if is_quest_mob is not None else False,
                combat_style=str(combat_style) if combat_style in _SAFE_COMBAT_STYLES else "melee",
                last_seen_at=wall_ts,
                zone_hash=zh,
                fp_data=fp.to_compact(),
            )
            self.mobs.append(mob)
            self._mob_fps[mid] = fp
            if len(self.mobs) > self.max_mobs:
                oldest = min(self.mobs[:-1], key=lambda m: (m.kills + m.deaths, m.last_seen_at))
                self.mobs.remove(oldest)
                self._mob_fps.pop(oldest.mob_id, None)

        if killed:
            mob.kills += 1
            if hp_loss is not None:
                mob.loss_samples += 1
                mob.avg_hp_loss = round((mob.avg_hp_loss * (mob.loss_samples-1) + max(0.0, hp_loss)) / mob.loss_samples, 1)
                mob.easy_kills = mob.easy_kills+1 if 0 <= hp_loss <= 20 else 0
                if mob.avg_hp_loss >= 48.0 and mob.combat_style == "melee":
                    mob.combat_style = "cautious"
                if mob.easy_kills >= 3 and mob.combat_style == "avoid":
                    mob.combat_style = "cautious"
                elif mob.easy_kills >= 5 and mob.avg_hp_loss < 35:
                    mob.combat_style = "melee"
            else:
                mob.easy_kills = 0
        if died:
            mob.easy_kills = 0
            mob.deaths += 1
            if mob.deaths >= 2 or (mob.deaths >= 1 and mob.kills == 0):
                mob.combat_style = "avoid"
        mob.last_seen_at = wall_ts
        self.dirty = True
        return mob
