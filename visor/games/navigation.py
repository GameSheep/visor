"""Track an ordered closed route on any coordinate plane."""

from __future__ import annotations

import math

import cv2
import numpy as np


def inner_passage(intervals: list[tuple[float, float]], limit: float) -> float | None:
    """Choose the best interior gap in `[-limit, +limit]` between padded 1D obstacle intervals.

    Game-agnostic corridor gap-finder: works for threading between road obstacles, dodging
    projectiles/pillars in ARPGs, or picking an open lane between hazards.
    """
    right = -math.inf
    best = None
    score = None
    for lo, hi in sorted(intervals):
        if right > -math.inf:
            a, b = max(-limit, right), min(limit, lo)
            if b > a:
                mid = (a + b) * 0.5
                rank = (abs(mid), a - b)
                if score is None or rank < score:
                    best, score = mid, rank
        right = max(right, hi)
    return best


def plateau_weight(
    distance: float,
    *,
    lead_in: float,
    hold_back: float,
    hold_fwd: float,
    lead_out: float,
) -> float:
    """Asymmetric flat-top cosine weight along a path to compensate for pure-pursuit lookahead.

    `distance` is signed displacement from the target feature (`< 0` approaching, `> 0` past).
    Holding `1.0` across `[-hold_back, +hold_fwd]` keeps a forward-looking pure-pursuit target
    aligned until the agent physically clears the hazard or pickup.
    """
    if -hold_back <= distance <= hold_fwd:
        return 1.0
    if -(hold_back + lead_in) < distance < -hold_back:
        return 0.5 * (1.0 + math.cos(math.pi * (-hold_back - distance) / lead_in))
    if hold_fwd < distance < hold_fwd + lead_out:
        return 0.5 * (1.0 + math.cos(math.pi * (distance - hold_fwd) / lead_out))
    return 0.0


def fit_projected_loop(
    points: np.ndarray,
    halfwidths: np.ndarray,
    heights: np.ndarray,
    *,
    center_support: np.ndarray,
    tone: np.ndarray,
    bend_span_world: float | None = None,
) -> ProjectedLoop | None:
    """Fit a closed route to a raster, using line evidence or the inside/outside band contrast."""
    h, w = center_support.shape
    pad = 12
    padded_tone = cv2.copyMakeBorder(tone, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    best_score, best_band_score = 0.0, 0.0
    best = None
    best_band = None
    # Try the thin representation first. Broad filled tracks can have very little center contrast.
    for use_band in (False, True):
        for sign in (1.0, -1.0):
            centered = points * sign
            centered -= centered.min(axis=0)
            extent = float(centered.max())
            if extent < 1.0:
                continue
            for size in range(int(w * 0.48), min(h, w) - 4):
                scale = size / extent
                projected = centered * scale
                if use_band:
                    poly = np.rint(projected + pad).astype(np.int32)
                    tw, th = np.ceil(projected.max(axis=0)).astype(int) + 2 * pad + 1
                    band = np.zeros((th, tw), dtype=np.uint8)
                    for i, point in enumerate(poly):
                        cv2.line(band, tuple(point), tuple(poly[(i + 1) % len(poly)]), 255,
                                 max(1, int(1.55 * halfwidths[i] * scale)))
                    inside = band > 0
                    outside = (cv2.dilate(band, np.ones((11, 11), np.uint8)) > 0) & ~inside
                    if not outside.any():
                        continue
                    template = (inside / inside.sum() - outside / outside.sum()).astype(np.float32)
                    match = cv2.matchTemplate(padded_tone, template, cv2.TM_CCORR)
                    _, value, _, (x, y) = cv2.minMaxLoc(match)
                    if value > best_band_score:
                        best_band_score = value
                        best_band = projected + (x, y), scale
                else:
                    poly = np.rint(projected).astype(np.int32) + 1
                    tw, th = poly.max(axis=0) + 2
                    mask = np.zeros((th, tw), dtype=np.uint8)
                    cv2.polylines(mask, [poly], True, 255, 1)
                    match = cv2.matchTemplate(center_support, np.ones(mask.shape, np.float32), cv2.TM_CCORR, mask=mask)
                    _, peak, _, (x, y) = cv2.minMaxLoc(match)
                    value = peak / max(1, np.count_nonzero(mask))
                    if value > best_score:
                        best_score = value
                        best = projected + (x + 1, y + 1), scale
        if best is not None and best_score >= 0.58:
            fitted, scale = best
            bspan = (bend_span_world * scale) if (bend_span_world is not None and bend_span_world > 0.0) else None
            return ProjectedLoop(
                fitted.astype(np.float32), halfwidths * scale, heights * scale, (h, w), best_score,
                scale=scale, bend_span=bspan,
            )
    if best_band is None or best_band_score < 0.10:
        return None
    fitted, scale = best_band
    bspan = (bend_span_world * scale) if (bend_span_world is not None and bend_span_world > 0.0) else None
    return ProjectedLoop(
        fitted.astype(np.float32), halfwidths * scale, heights * scale, (h, w), min(1.0, best_band_score * 5.0),
        scale=scale, bend_span=bspan,
    )


class ProjectedLoop:
    def __init__(
        self,
        points: np.ndarray,
        widths: np.ndarray,
        heights: np.ndarray,
        shape: tuple[int, int],
        confidence: float,
        *,
        scale: float | None = None,
        bend_span: float | None = None,
    ) -> None:
        self.points = points
        self.widths = widths
        self.shape = shape
        self.confidence = confidence
        self.scale = float(scale) if scale is not None and scale > 0.0 else None
        self.edges = np.roll(points, -1, axis=0) - points
        self.lengths = np.maximum(0.01, np.linalg.norm(self.edges, axis=1))
        self.arc = np.concatenate(([0.0], np.cumsum(self.lengths, dtype=np.float64)))
        self.length = float(self.arc[-1])
        self.heights = np.append(heights, heights[0])
        # 每个点的切线方向（度）。前瞻每帧要问好几次"前方拐了多少度"，
        # 预存下来就不用反复沿弧长查找、插值。
        self.headings = np.degrees(np.arctan2(self.edges[:, 1], self.edges[:, 0]))
        self._bend_span = (
            float(np.clip(bend_span, 4.0, max(10.0, self.length * 0.25)))
            if bend_span is not None and bend_span > 0.0
            else self.BEND_SPAN
        )
        self._build_bend_profile()
        self.mask = np.zeros(shape, dtype=np.uint8)
        cv2.polylines(self.mask, [np.rint(points).astype(np.int32)], True, 255, 5)
        self.last_gated: bool = False
        self.last_jump_px: float = 0.0

    def at(self, distance: float) -> np.ndarray:
        s = distance % self.length
        i = int(np.searchsorted(self.arc, s, side="right") - 1)
        return self.points[i] + self.edges[i] * ((s - self.arc[i]) / self.lengths[i])

    def project_near(
        self,
        position: tuple[float, float],
        around: float,
        *,
        window: float = 8.0,
        back: float = 3.0,
    ) -> tuple[float, float, float]:
        """Pure read-only local projection onto the centerline without mutating gate state.

        Returns `(progress, signed_lateral_px, halfwidth)` using the exact nearest segment
        inside `[around - back, around + window]`.
        """
        n = len(self.points)
        s0 = float(around) % self.length
        i0 = int(np.searchsorted(self.arc, s0, side="right") - 1) % n
        # Expand index window around i0 until arc span covers [-back, +window]
        idxs: list[int] = [i0]
        acc_f = float(self.lengths[i0])
        k = 1
        while acc_f < window and k < n:
            j = (i0 + k) % n
            idxs.append(j)
            acc_f += float(self.lengths[j])
            k += 1
        acc_b = 0.0
        k = 1
        while acc_b < back and k < n - len(idxs):
            j = (i0 - k) % n
            idxs.append(j)
            acc_b += float(self.lengths[j])
            k += 1
        px, py = float(position[0]), float(position[1])
        best_d2 = math.inf
        best_s = s0
        best_signed = 0.0
        best_hw = max(0.75, float(self.widths[i0]))
        for j in idxs:
            ex = float(self.edges[j, 0])
            ey = float(self.edges[j, 1])
            el = float(self.lengths[j])
            rx = px - float(self.points[j, 0])
            ry = py - float(self.points[j, 1])
            frac = max(0.0, min(1.0, (rx * ex + ry * ey) / (el * el)))
            dx = rx - ex * frac
            dy = ry - ey * frac
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_s = float((self.arc[j] + el * frac) % self.length)
                best_signed = (ex * dy - ey * dx) / el
                best_hw = max(0.75, float(self.widths[j]))
        return best_s, float(best_signed), best_hw

    def grade(self, distance: float) -> float:
        heights = np.interp((np.array([distance - 1.0, distance + 3.0]) % self.length), self.arc, self.heights)
        return float((heights[1] - heights[0]) * 0.25)

    def locate(
        self,
        position: tuple[float, float],
        previous: float | None,
        *,
        window: float = 2.5,
        back: float | None = None,
    ) -> tuple[float, float, float]:
        """Project a point onto the loop, clamping each segment cleanly to `[previous - back, previous + window]`.

        Clamping segment fractions to the allowed arc interval prevents long polyline edges
        (`edge_len > window`, common on sparse/zoomed maps) from freezing progress at the
        previous vertex while still blocking cross-lane jumps on parallel hairpins.
        If the gated projection falls far behind a clean unconstrained match (teleport/reset),
        the gate releases and sets `self.last_gated = True`.
        """
        relative = np.asarray(position, dtype=np.float32) - self.points
        fractions = np.clip(np.sum(relative * self.edges, axis=1) / self.lengths**2, 0.0, 1.0)
        errors = relative - self.edges * fractions[:, None]
        free_costs = np.sum(errors**2, axis=1)
        free_coords = self.arc[:-1] + self.lengths * fractions
        self.last_gated = False
        self.last_jump_px = 0.0
        if previous is not None:
            free_change = (free_coords - previous + self.length * 0.5) % self.length - self.length * 0.5
            if window is not None and window > 0.0:
                back_px = window if back is None else float(back)
                start_rel = (self.arc[:-1] - previous + self.length * 0.5) % self.length - self.length * 0.5
                lo_rel = np.maximum(start_rel, -back_px)
                hi_rel = np.minimum(start_rel + self.lengths, window)
                intersects = hi_rel >= lo_rel
                if intersects.any():
                    f_lo = np.clip((lo_rel - start_rel) / self.lengths, 0.0, 1.0)
                    f_hi = np.clip((hi_rel - start_rel) / self.lengths, 0.0, 1.0)
                    gated_frac = np.clip(fractions, f_lo, f_hi)
                    gated_errors = relative - self.edges * gated_frac[:, None]
                    gated_costs = np.where(intersects, np.sum(gated_errors**2, axis=1), np.inf)
                    i_gate = int(np.argmin(gated_costs))
                    i_free = int(np.argmin(free_costs))
                    d_gate = math.sqrt(float(gated_costs[i_gate]))
                    d_free = math.sqrt(float(free_costs[i_free]))
                    gate_hw = max(0.75, float(self.widths[i_gate]))
                    free_hw = max(0.75, float(self.widths[i_free]))
                    # Escape stale lock / missed teleport when gated point is detached from the
                    # actual road while an unconstrained segment lies directly under the agent.
                    if (
                        d_gate > max(3.2 * gate_hw, 2.5 * window)
                        and d_free < 0.35 * d_gate
                        and d_free <= max(1.5 * free_hw, 2.0)
                    ):
                        self.last_gated = True
                        self.last_jump_px = float(abs(free_change[i_free]))
                        i = i_free
                        coord = float(free_coords[i])
                        err_vec = errors[i]
                    else:
                        i = i_gate
                        coord = float((self.arc[i] + self.lengths[i] * gated_frac[i]) % self.length)
                        err_vec = gated_errors[i]
                else:
                    self.last_gated = True
                    self.last_jump_px = float(np.min(np.abs(free_change)))
                    i = int(np.argmin(free_costs))
                    coord = float(free_coords[i])
                    err_vec = errors[i]
                signed = (self.edges[i, 0] * err_vec[1] - self.edges[i, 1] * err_vec[0]) / self.lengths[i]
                return coord, float(signed), max(0.75, float(self.widths[i]))
            costs = free_costs + np.maximum(0.0, np.abs(free_change) - 2.0) ** 2 * 0.5
        else:
            costs = free_costs
        i = int(np.argmin(costs))
        signed = (self.edges[i, 0] * errors[i, 1] - self.edges[i, 1] * errors[i, 0]) / self.lengths[i]
        return float(free_coords[i]), float(signed), max(0.75, float(self.widths[i]))

    def turn_ahead(self, distance: float, horizon: float) -> float:
        step = max(1.0, self._bend_span / self.BEND_SPAN)
        origin = self.at(distance - 1.5 * step)
        middle = self.at(distance + min(2.5 * step, max(2.5, 0.35 * float(horizon))))
        first = middle - origin
        second = self.at(distance + horizon) - middle
        return math.degrees(math.atan2(first[0] * second[1] - first[1] * second[0], float(np.dot(first, second))))

    def heading_at(self, distance: float) -> float:
        """路线上某处的切线方向（度）。"""
        s = float(distance) % self.length
        i = int(np.searchsorted(self.arc, s, side="right") - 1)
        return float(self.headings[min(max(i, 0), len(self.headings) - 1)])

    @staticmethod
    def _wrap_deg(delta: float) -> float:
        return float((delta + 180.0) % 360.0 - 180.0)

    def turn_within(self, distance: float, span: float) -> float:
        """未来 `span` 这段路，路面方向总共拐了多少度（带符号，正 = 右）。

        用两端**各自的切线**求夹角，而不是"起点切线 vs 整段弦"：后者只有真实转角的一半，
        直角弯会报成 40°。
        """
        start = self.heading_at(distance)
        end = self.heading_at(distance + max(2.0, float(span)))
        return self._wrap_deg(end - start)

    BEND_SPAN: float = 10.0   # 量"这段路有多弯"用的弧长窗口（px）

    def _build_bend_profile(self) -> None:
        """整圈路面"弯曲度"剖面（度/px），每 2px 一个采样，进场算一次。"""
        step = 2.0
        span = float(self._bend_span)
        grid = np.arange(0.0, max(step, float(self.length)), step, dtype=np.float64)
        bends = np.array([abs(self.turn_within(float(s), span)) / span for s in grid],
                         dtype=np.float64)
        self.bend_grid = grid
        self.bends = bends
        self.bend_median = float(np.median(bends)) if bends.size else 0.0
        self.bend_typical = float(np.percentile(bends, 70.0)) if bends.size else 0.0
        self.bend_sharp = float(np.percentile(bends, 85.0)) if bends.size else 0.0

    def bend_at(self, distance: float) -> float:
        """某处路面的弯曲度（度/px，无符号）。"""
        return float(np.interp(float(distance) % self.length, self.bend_grid, self.bends, period=self.length))

    def peak_bend(self, distance: float, span: float, *, entry_threshold: float | None = None) -> tuple[float, float]:
        """再往前 `span` 之内最急的一处弯曲度，以及它离现在还有多远（px）。

        指定 entry_threshold 时距离取首次越过阈值处，曲率仍取窗口峰值。
        取**峰值**而不是平均值：冲出赛道的瞬间是由最急那一小段决定的，
        一段缓弯里夹着 3px 的急转，平均值看不出来，峰值跑不掉。
        """
        offsets = np.arange(0.0, max(2.0, float(span)) + 1e-6, 2.0)
        vals = np.interp((float(distance) + offsets) % self.length, self.bend_grid, self.bends, period=self.length)
        if not vals.size:
            return 0.0, 0.0
        i = int(np.argmax(vals))
        # 刹车距离量到第一次进入急弯的位置；连续弯的峰值可能落在第二个弯中。
        distance_index = i
        if entry_threshold is not None and vals[i] >= entry_threshold:
            distance_index = int(np.argmax(vals >= entry_threshold))
        return float(vals[i]), float(offsets[distance_index])
