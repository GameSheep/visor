"""Align a locally installed SuperTuxKart driveline to the visible race minimap."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np

from ..effects import ObjectEffectLearner
from ..navigation import ProjectedLoop as STKProjectedRoute
from ..navigation import fit_projected_loop, inner_passage, plateau_weight

_SCENE_STRUCTURAL_TAGS = frozenset({
    "scene", "track", "object", "static-object", "movable", "light", "sun", "sky-dome", "sky-box", "sky-color",
    "camera", "particle-emitter", "check-line", "check-lap", "check-sphere", "check-cannon",
    "check-structures", "check", "sound-emitter", "water", "library", "start", "default-start",
    "point", "bezier", "material", "quad", "curve", "cutscene", "animation", "script",
    "red-flag", "blue-flag", "flag", "start-position", "easter-egg",
})
DEFAULT_ITEM_VALENCES: dict[str, float] = {
    "banana": -1.0,
    "item": 0.55,
    "small-nitro": 0.55,
    "big-nitro": 0.90,
}


class STKTrackRoute:
    def __init__(self, centers: np.ndarray, widths: np.ndarray, heights: np.ndarray | None = None) -> None:
        self.reference_offsets: np.ndarray | None = None
        self.tactical_offsets: np.ndarray | None = None
        self.banana_gaps: dict[int, tuple[int, int]] = {}
        self.banana_indices: tuple[int, ...] = ()
        self.scene_items: list[tuple[int, float, float, str]] = []  # (idx, station_m, lat_frac, tag)
        self.total_length_m: float = 0.0
        self._source_dir: Path | None = None
        self.bonus_boxes_available = True
        self.centers = centers
        self.widths = widths
        self.heights = heights if heights is not None else np.zeros(len(centers), dtype=np.float32)

    @classmethod
    def load(
        cls,
        directory: Path,
        *,
        use_reference_line: bool = False,
        use_tactical_line: bool = True,
        bonus_boxes_available: bool = True,
        effect_learner: ObjectEffectLearner | None = None,
        default_valences: Mapping[str, float] | None = None,
    ) -> STKTrackRoute | None:
        try:
            graph = ElementTree.parse(directory / "graph.xml").getroot()
            loop = graph.find("edge-loop")
            if loop is None or len(graph.findall("edge-loop")) != 1:
                return None
            start, end = int(loop.attrib["from"]), int(loop.attrib["to"])
            mapping = []
            for nodes in graph.findall("node-list"):
                mapping.extend(range(int(nodes.attrib["from-quad"]), int(nodes.attrib["to-quad"]) + 1))
            quads = []
            for quad in ElementTree.parse(directory / "quads.xml").getroot().findall("quad"):
                points = []
                for name in ("p0", "p1", "p2", "p3"):
                    raw = quad.attrib[name]
                    if ":" in raw:
                        index, corner = map(int, raw.split(":"))
                        points.append(quads[index][corner])
                    else:
                        x, y, z = map(float, raw.split())
                        points.append((x, -z, y))
                quads.append(points)
            selected = np.asarray([quads[mapping[i]] for i in range(start, end + 1)], dtype=np.float32)
            if len(selected) < 15 or not np.isfinite(selected).all():
                return None
            widths = (np.linalg.norm(selected[:, 0, :2] - selected[:, 1, :2], axis=1)
                      + np.linalg.norm(selected[:, 2, :2] - selected[:, 3, :2], axis=1)) * 0.25
            centers = selected.mean(axis=1)
            route = cls(centers[:, :2], widths, centers[:, 2])
            route._source_dir = directory
            route.bonus_boxes_available = bonus_boxes_available
            if use_reference_line:
                replay = directory.parent.parent / "replay" / f"standard_novice_{directory.name}.replay"
                route.reference_offsets = route._reference_line(replay, directory.name)
            if use_tactical_line:
                route.tactical_offsets = route._build_tactical_line(
                    directory,
                    effect_learner=effect_learner,
                    default_valences=default_valences,
                )
            return route
        except (OSError, ElementTree.ParseError, ValueError, IndexError, KeyError):
            return None

    def refresh_tactical_line(
        self,
        *,
        effect_learner: ObjectEffectLearner | None = None,
        default_valences: Mapping[str, float] | None = None,
    ) -> np.ndarray | None:
        """Rebuild `tactical_offsets` using updated empirical positive/negative object valences."""
        self.tactical_offsets = self._build_tactical_line(
            self._source_dir,
            effect_learner=effect_learner,
            default_valences=default_valences,
        )
        return self.tactical_offsets

    def _build_tactical_line(
        self,
        directory: Path | None = None,
        *,
        effect_learner: ObjectEffectLearner | None = None,
        default_valences: Mapping[str, float] | None = None,
    ) -> np.ndarray | None:
        """Compute a universal safe tactical lateral offset (fraction of half-width) for any track:

        1. Gentle inside-apex cutting from centerline curvature (shortens lap while keeping >=68% inner margin).
        2. Positive-effect pickup seeking ranked by learned causal valence from `ObjectEffectLearner`.
        3. High-priority negative-effect hazard avoidance (picks the widest safe gap and aligns with safe pickups).
        """
        c = np.asarray(self.centers, dtype=np.float64)
        w = np.maximum(0.5, np.asarray(self.widths, dtype=np.float64))
        n = len(c)
        if n < 15:
            return None

        prev_p = np.roll(c, 1, axis=0)
        next_p = np.roll(c, -1, axis=0)
        v1 = c - prev_p
        v2 = next_p - c
        l1 = np.maximum(1e-4, np.linalg.norm(v1, axis=1))
        l2 = np.maximum(1e-4, np.linalg.norm(v2, axis=1))
        u1 = v1 / l1[:, None]
        u2 = v2 / l2[:, None]
        cross = u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]
        dot = np.clip(np.sum(u1 * u2, axis=1), -1.0, 1.0)
        kappa = np.arctan2(cross, dot) / np.maximum(0.5, 0.5 * (l1 + l2))
        k_sm = kappa.copy()
        for _ in range(4):
            k_sm = 0.25 * np.roll(k_sm, -1) + 0.50 * k_sm + 0.25 * np.roll(k_sm, 1)

        # Gentle apex cutting on moderate curves; fade back toward center on ultra-tight hairpins
        # so the kart keeps full inner-edge clearance on narrow technical tracks.
        hairpin_fade = np.clip(1.0 - np.maximum(0.0, np.abs(k_sm) - 0.038) / 0.030, 0.20, 1.0)
        apex = np.clip(k_sm * 6.5, -0.22, 0.22) * hairpin_fade
        if self.reference_offsets is not None:
            apex = self.reference_offsets.astype(np.float64, copy=True)

        arc = np.concatenate(([0.0], np.cumsum(l2[:-1])))
        tot = float(l2.sum())
        self.total_length_m = tot
        if tot < 10.0:
            return apex.astype(np.float32)

        height_step = np.roll(self.heights, -1) - self.heights
        val_defaults = DEFAULT_ITEM_VALENCES if default_valences is None else default_valences

        def item_valence(tag: str) -> float:
            fallback = float(val_defaults.get(tag, 0.0))
            if effect_learner is not None:
                ekey = f"entity:{tag}"
                entry = effect_learner.entries.get(ekey)
                if entry is not None:
                    decisive = int(entry.get("pos", 0)) + int(entry.get("neg", 0))
                    # Require >=2 decisive non-neutral observations to override an explicit fallback prior,
                    # preventing near-miss 0.0 observations from erasing known hazard/pickup roles.
                    if tag not in val_defaults or decisive >= 2:
                        context = f"track:{directory.name}" if directory else ""
                        if tag in val_defaults and effect_learner.classify(ekey, context=context) in ("unknown", "neutral"):
                            return fallback
                        return effect_learner.valence(ekey, context=context, default=fallback)
                else:
                    return fallback
            return fallback

        scene_items: list[tuple[int, float, float, str]] = []
        if directory is not None:
            scene_path = directory / "scene.xml"
            if scene_path.is_file():
                try:
                    root = ElementTree.parse(scene_path).getroot()
                    for el in root.iter():
                        tag = str(el.tag or "").strip()
                        if tag == "item" and not self.bonus_boxes_available:
                            continue
                        if not tag or tag in _SCENE_STRUCTURAL_TAGS:
                            continue
                        if "x" in el.attrib and "z" in el.attrib:
                            x, z = float(el.attrib["x"]), float(el.attrib["z"])
                            height = float(el.attrib["y"]) if "y" in el.attrib else None
                        elif "xyz" in el.attrib:
                            parts = el.attrib["xyz"].split()
                            if len(parts) < 3:
                                continue
                            x, z = float(parts[0]), float(parts[2])
                            height = float(parts[1])
                        else:
                            continue
                        pos = np.array([x, -z], dtype=np.float64)
                        along = np.clip(np.sum((pos - c) * u2, axis=1), 0.0, l2)
                        delta = pos - (c + along[:, None] * u2)
                        d2 = np.sum(delta ** 2, axis=1)
                        score = d2 if height is None else d2 + (self.heights + height_step * along / l2 - height) ** 2
                        seg = int(np.argmin(score))
                        fraction = along[seg] / l2[seg]
                        nxt = (seg + 1) % n
                        width = (1 - fraction) * w[seg] + fraction * w[nxt]
                        if math.sqrt(float(d2[seg])) > max(width * 1.15, 3.0):
                            continue
                        idx = seg if fraction < 0.5 else nxt
                        station = float((arc[seg] + along[seg]) % tot)
                        lat_frac = float(u2[seg, 0] * delta[seg, 1] - u2[seg, 1] * delta[seg, 0]) / width
                        if abs(lat_frac) > 0.95:
                            continue
                        scene_items.append((idx, station, lat_frac, tag))
                except (OSError, ElementTree.ParseError, ValueError):
                    pass
        self.scene_items = scene_items

        bananas: list[tuple[int, float, float]] = []
        nitros: list[tuple[int, float, float, float]] = []  # (idx, station, lat_frac, priority_valence)
        for idx, station, lat_frac, tag in scene_items:
            val = item_valence(tag)
            if val <= -0.28:
                bananas.append((idx, station, lat_frac))
            elif val >= 0.28:
                nitros.append((idx, station, lat_frac, float(val)))

        def circ_dist(a: float, b: float) -> float:
            return float((b - a + 0.5 * tot) % tot - 0.5 * tot)

        # Smooth pull toward reachable positive-effect pickups away from hairpins & negative hazards.
        # Hold the pickup offset through `hold_fwd=22m` so pure-pursuit (`aim ~ 20-23m`) stays
        # aligned through the pickup until contact, ranking by learned positive valence.
        nitro_shift = np.zeros(n, dtype=np.float64)
        safe_nitros: list[tuple[int, float, float, float]] = []
        for idx, s_ni, lat_ni, val_ni in nitros:
            curv_lim = 0.046 if abs(lat_ni) <= 0.55 else 0.036
            if abs(lat_ni) > 0.74 or abs(k_sm[idx]) > curv_lim:
                continue
            clear_frac = max(0.44, 2.25 / max(1.5, float(w[idx])))
            if any(abs(circ_dist(s_ni, s_ba)) < 12.0 and abs(lat_ni - lat_ba) < clear_frac for _, s_ba, lat_ba in bananas):
                continue
            safe_nitros.append((idx, s_ni, lat_ni, val_ni))

        safe_nitros.sort(key=lambda item: item[1])
        picked_nitros: list[tuple[int, float, float, float]] = []
        for item in safe_nitros:
            if (picked_nitros
                    and abs(circ_dist(picked_nitros[-1][1], item[1])) < 10.0
                    and abs(picked_nitros[-1][2] - item[2]) >= 0.35):
                prev_idx, _, prev_lat, prev_val = picked_nitros[-1]
                cur_cost = abs(item[2] - apex[item[0]]) - 0.65 * item[3]
                prev_cost = abs(prev_lat - apex[prev_idx]) - 0.65 * prev_val
                if cur_cost < prev_cost:
                    picked_nitros[-1] = item
            else:
                picked_nitros.append(item)

        for idx, s_ni, lat_ni, _ in picked_nitros:
            target_lat = float(np.clip(lat_ni, -0.68, 0.68))
            for i in range(n):
                d = circ_dist(s_ni, float(arc[i]))
                wt = plateau_weight(d, lead_in=14.0, hold_back=4.0, hold_fwd=22.0, lead_out=10.0)
                if wt > 0.0:
                    delta = target_lat - apex[i]
                    if abs(delta * wt) > abs(nitro_shift[i]):
                        nitro_shift[i] = delta * wt

        offsets = np.clip(apex + nitro_shift, -0.68, 0.68)

        # Cluster nearby negative hazards (~6m) and route cleanly through the widest safe gap.
        # First guarantee safe clearance (`>= max(0.44, 2.3/width)`), then prefer a lane
        # that collects a reachable positive pickup on the same row or immediately ahead.
        bananas.sort(key=lambda item: item[1])
        clusters: list[list[tuple[int, float, float]]] = []
        for item in bananas:
            if clusters and abs(circ_dist(clusters[-1][-1][1], item[1])) <= 6.0:
                clusters[-1].append(item)
            else:
                clusters.append([item])

        self.banana_gaps.clear()
        self.banana_indices = tuple(sorted({idx for idx, _, lat in bananas if abs(lat) < 0.85}))
        # The seam gap is the forward distance from the final row through lap zero.
        # A signed shortest distance can be negative even for rows half a lap apart.
        if len(clusters) > 1 and (clusters[0][0][1] - clusters[-1][-1][1]) % tot <= 6.0:
            clusters[0] = clusters.pop() + clusters[0]

        banana_weight = np.zeros(n)
        banana_distance = np.full(n, np.inf)
        pickup_line = offsets.copy()
        cands = np.linspace(-0.52, 0.52, 27)
        for cl in clusters:
            s_mid = cl[0][1] + float(np.mean([circ_dist(cl[0][1], item[1]) for item in cl]))
            idx_mid = cl[0][0]
            w_mid = max(1.5, float(w[idx_mid]))
            min_clear = min(0.58, max(0.44, 2.30 / w_mid))
            cur_lat = float(offsets[idx_mid])
            lats = [item[2] for item in cl]
            middle = inner_passage([(lat - min_clear, lat + min_clear) for lat in lats], 0.52)
            if middle is not None:
                # Which opening to follow when the camera sees several choices in the row.
                gap = sum(lat < middle for lat in lats) - 1
                for idx, _, _ in cl:
                    self.banana_gaps[idx] = (gap, len(cl))
            # Check reachable positive pickups on the same row first (accepting up to ±0.74, clamped to ±0.68)
            row_clear = min(0.60, max(0.46, 2.40 / w_mid))
            same_row = [
                (float(np.clip(lat, -0.68, 0.68)), val_ni)
                for _, s, lat, val_ni in safe_nitros
                if abs(circ_dist(s_mid, s)) <= 5.0 and abs(lat) <= 0.74
                and all(abs(float(np.clip(lat, -0.68, 0.68)) - lb) >= row_clear for lb in lats)
                and (middle is None or abs(float(np.clip(lat, -0.68, 0.68)) - middle) <= 0.14)
            ]
            if same_row:
                best_lat = min(same_row, key=lambda item: abs(item[0] - cur_lat) - 0.65 * item[1])[0]
            elif middle is not None:
                best_lat = middle
            elif all(abs(cur_lat - lb) >= min_clear for lb in lats):
                continue
            else:
                # Look briefly ahead (5..28m) for an upcoming safe nitro to break ties between safe escape sides
                upcoming = [
                    lat for _, s, lat, _ in picked_nitros
                    if 5.0 < circ_dist(s_mid, s) <= 28.0
                ]
                bias_lat = upcoming[0] if upcoming else cur_lat
                safe_cands = [float(clat) for clat in cands if all(abs(float(clat) - lb) >= min_clear for lb in lats)]
                pool = safe_cands if safe_cands else [float(clat) for clat in cands]
                best_lat = float(max(
                    pool,
                    key=lambda clat: min(abs(clat - lb) for lb in lats) - 0.14 * abs(clat - bias_lat),
                ))
            for i in range(n):
                d = circ_dist(s_mid, float(arc[i]))
                wt = plateau_weight(d, lead_in=16.0, hold_back=10.0, hold_fwd=22.0, lead_out=7.0)
                if wt > banana_weight[i] or (wt == banana_weight[i] and wt > 0 and abs(d) < banana_distance[i]):
                    offsets[i] = pickup_line[i] + (best_lat - pickup_line[i]) * wt
                    banana_weight[i], banana_distance[i] = wt, abs(d)

        offsets = np.clip(0.15 * np.roll(offsets, -1) + 0.70 * offsets + 0.15 * np.roll(offsets, 1), -0.68, 0.68)
        return offsets.astype(np.float32)

    def _reference_line(self, replay: Path, track: str) -> np.ndarray | None:
        """Learn a conservative lateral target from the bundled forward novice ghost."""
        try:
            with replay.open(encoding="utf-8") as stream:
                header = {}
                for line in stream:
                    key, sep, value = line.strip().partition(":")
                    if sep:
                        header[key] = value.strip()
                    if key == "size":
                        break
                if (header.get("version"), header.get("track"), header.get("reverse"),
                        header.get("difficulty"), header.get("mode")) != ("4", track, "0", "0", "time-trial"):
                    return None
                count = int(header.get("size", "0"))
                if not 2 <= count <= 100000:
                    return None
                samples = np.loadtxt(stream, usecols=(1, 2, 3), max_rows=count, ndmin=2)
                if len(samples) != count or not np.isfinite(samples).all():
                    return None
        except (OSError, UnicodeError, ValueError):
            return None
        # Coordinate order in the replay is x, elevation, z. Include elevation when
        # matching so an overpass does not inherit the line of the road below it.
        positions = np.column_stack((samples[:, 0], -samples[:, 2], samples[:, 1]))
        tangent = np.roll(self.centers, -1, axis=0) - np.roll(self.centers, 1, axis=0)
        norm = np.maximum(1e-6, np.linalg.norm(tangent, axis=1))
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / norm[:, None]
        buckets = [[] for _ in self.centers]
        centres = np.column_stack((self.centers, self.heights))
        for position in positions:
            delta = position - centres
            index = int(np.argmin(np.einsum("ij,ij->i", delta, delta)))
            width = max(0.01, self.widths[index])
            if abs(delta[index, 2]) < 3 and np.linalg.norm(delta[index, :2]) < 1.5 * width:
                buckets[index].append(float(delta[index, :2] @ normal[index]) / width)
        if sum(bool(bucket) for bucket in buckets) < 0.70 * len(buckets):
            return None
        offsets = np.array([np.median(bucket) if bucket else 0.0 for bucket in buckets])
        offsets = np.clip(offsets, -0.50, 0.50)
        return (np.roll(offsets, 1) + 2 * offsets + np.roll(offsets, -1)) * 0.25

    def _offset_target(self, loop: STKProjectedRoute, distance: float, offsets: np.ndarray | None) -> np.ndarray:
        centre = loop.at(distance)
        if offsets is None or len(offsets) != len(loop.points):
            return centre
        s = distance % loop.length
        i = int(np.searchsorted(loop.arc, s, side="right") - 1)
        j = (i + 1) % len(loop.points)
        fraction = (s - loop.arc[i]) / loop.lengths[i]
        offset = ((1 - fraction) * offsets[i] * loop.widths[i]
                  + fraction * offsets[j] * loop.widths[j])
        tangent = loop.at(s + 1.0) - loop.at(s - 1.0)
        normal = np.array([-tangent[1], tangent[0]]) / max(0.01, np.linalg.norm(tangent))
        return centre + offset * normal

    def racing_target(self, loop: STKProjectedRoute, distance: float) -> np.ndarray:
        return self._offset_target(loop, distance, self.reference_offsets)

    def tactical_target(self, loop: STKProjectedRoute, distance: float) -> np.ndarray:
        offsets = self.tactical_offsets if self.tactical_offsets is not None else self.reference_offsets
        return self._offset_target(loop, distance, offsets)

    def align(self, minimap_bgr: np.ndarray, *, current: STKProjectedRoute | None = None) -> STKProjectedRoute | None:
        """Keep the current fit through occlusion, replace it when the visible HUD supports a better one."""
        hsv = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        brightness, saturation = hsv[:, :, 2], hsv[:, :, 1]
        tone = (brightness - 0.45 * saturation) / 255.0
        contrast = brightness - cv2.GaussianBlur(brightness, (21, 21), 0)
        contrast += 0.65 * np.maximum(0, cv2.GaussianBlur(saturation, (21, 21), 0) - saturation)
        support = cv2.blur(np.clip((contrast - 7) / 33, 0, 1) * (brightness > 115) * (saturation < 128), (3, 3))
        old_score = self._line_score(current, support) if current is not None else 0.0
        if current is not None and old_score >= 0.52:
            return current
        if current is not None and current.confidence >= 0.60 and self._band_score(current, tone) >= 0.05:
            return current
        candidate = fit_projected_loop(
            self.centers,
            self.widths,
            self.heights,
            center_support=support,
            tone=tone,
            bend_span_world=32.0,
        )
        if current is None:
            return candidate
        if candidate is not None and (
            self._line_score(candidate, support) > max(0.62, old_score + 0.20)
            or candidate.confidence > current.confidence + 0.15
        ):
            return candidate
        return current

    @staticmethod
    def _band_score(route: STKProjectedRoute, tone: np.ndarray) -> float:
        """Fast (<0.2ms) inside-vs-outside tone contrast check for an already-locked wide minimap loop."""
        h, w = tone.shape[:2]
        if route.shape != (h, w):
            return 0.0
        inside = route.mask > 0
        outside = (cv2.dilate(route.mask, np.ones((11, 11), np.uint8)) > 0) & ~inside
        if not inside.any() or not outside.any():
            return 0.0
        return float(tone[inside].mean() - tone[outside].mean())

    @staticmethod
    def _line_score(route: STKProjectedRoute, support: np.ndarray) -> float:
        x, y = np.rint(route.points).astype(np.int32).T
        valid = (x >= 0) & (x < support.shape[1]) & (y >= 0) & (y < support.shape[0])
        return float(support[y[valid], x[valid]].sum() / len(x))
