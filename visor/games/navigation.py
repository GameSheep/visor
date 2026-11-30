"""Track an ordered closed route on any coordinate plane."""

from __future__ import annotations

import math

import cv2
import numpy as np


def fit_projected_loop(
    points: np.ndarray,
    halfwidths: np.ndarray,
    heights: np.ndarray,
    *,
    center_support: np.ndarray,
    tone: np.ndarray,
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
            return ProjectedLoop(fitted.astype(np.float32), halfwidths * scale, heights * scale, (h, w), best_score)
    if best_band is None or best_band_score < 0.10:
        return None
    fitted, scale = best_band
    return ProjectedLoop(fitted.astype(np.float32), halfwidths * scale, heights * scale, (h, w), min(1.0, best_band_score * 5.0))


class ProjectedLoop:
    def __init__(self, points: np.ndarray, widths: np.ndarray, heights: np.ndarray, shape: tuple[int, int], confidence: float) -> None:
        self.points = points
        self.widths = widths
        self.shape = shape
        self.confidence = confidence
        self.edges = np.roll(points, -1, axis=0) - points
        self.lengths = np.maximum(0.01, np.linalg.norm(self.edges, axis=1))
        self.arc = np.concatenate(([0.0], np.cumsum(self.lengths, dtype=np.float64)))
        self.length = float(self.arc[-1])
        self.heights = np.append(heights, heights[0])
        self.mask = np.zeros(shape, dtype=np.uint8)
        cv2.polylines(self.mask, [np.rint(points).astype(np.int32)], True, 255, 5)

    def at(self, distance: float) -> np.ndarray:
        s = distance % self.length
        i = int(np.searchsorted(self.arc, s, side="right") - 1)
        return self.points[i] + self.edges[i] * ((s - self.arc[i]) / self.lengths[i])

    def grade(self, distance: float) -> float:
        heights = np.interp((np.array([distance - 1.0, distance + 3.0]) % self.length), self.arc, self.heights)
        return float((heights[1] - heights[0]) * 0.25)

    def locate(self, position: tuple[float, float], previous: float | None) -> tuple[float, float, float]:
        relative = np.asarray(position, dtype=np.float32) - self.points
        fractions = np.clip(np.sum(relative * self.edges, axis=1) / self.lengths**2, 0.0, 1.0)
        errors = relative - self.edges * fractions[:, None]
        costs = np.sum(errors**2, axis=1)
        coords = self.arc[:-1] + self.lengths * fractions
        if previous is not None:
            change = (coords - previous + self.length * 0.5) % self.length - self.length * 0.5
            costs += np.maximum(0.0, np.abs(change) - 2.0)**2 * 0.5
        i = int(np.argmin(costs))
        signed = (self.edges[i, 0] * errors[i, 1] - self.edges[i, 1] * errors[i, 0]) / self.lengths[i]
        return float(coords[i]), float(signed), max(0.75, float(self.widths[i]))

    def turn_ahead(self, distance: float, horizon: float) -> float:
        origin = self.at(distance - 1.5)
        middle = self.at(distance + 2.5)
        first = middle - origin
        second = self.at(distance + horizon) - middle
        return math.degrees(math.atan2(first[0] * second[1] - first[1] * second[0], float(np.dot(first, second))))
