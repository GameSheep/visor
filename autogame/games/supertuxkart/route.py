"""Align a locally installed SuperTuxKart driveline to the visible race minimap."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np

from ..navigation import ProjectedLoop as STKProjectedRoute
from ..navigation import fit_projected_loop


class STKTrackRoute:
    def __init__(self, centers: np.ndarray, widths: np.ndarray, heights: np.ndarray | None = None) -> None:
        self.centers = centers
        self.widths = widths
        self.heights = heights if heights is not None else np.zeros(len(centers), dtype=np.float32)

    @classmethod
    def load(cls, directory: Path) -> STKTrackRoute | None:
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
            return cls(centers[:, :2], widths, centers[:, 2])
        except (OSError, ElementTree.ParseError, ValueError, IndexError, KeyError):
            return None

    def align(self, minimap_bgr: np.ndarray) -> STKProjectedRoute | None:
        hsv = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        brightness, saturation = hsv[:, :, 2], hsv[:, :, 1]
        contrast = brightness - cv2.GaussianBlur(brightness, (21, 21), 0)
        contrast += 0.65 * np.maximum(0, cv2.GaussianBlur(saturation, (21, 21), 0) - saturation)
        support = cv2.blur(np.clip((contrast - 7) / 33, 0, 1) * (brightness > 115) * (saturation < 128), (3, 3))
        return fit_projected_loop(self.centers, self.widths, self.heights, center_support=support,
                                  tone=(brightness - 0.45 * saturation) / 255.0)


