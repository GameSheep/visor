"""Per-track optional profile overrides stored inside each track's own directory.

Core driving logic in `driver.py` stays track-agnostic. When an individual track genuinely
requires a track-specific override (for example enabling or disabling near-field colour
surface steering, tuning ramp slope protection, or adjusting cruise speed), those overrides
live in `<track_dir>/track_profile.json` rather than hardcoded in shared code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..artifacts import GameArtifacts


@dataclass(frozen=True)
class STKTrackProfile:
    """Track-specific optional overrides; defaults are universal across all tracks."""

    surface_steering_enabled: bool | None = None
    ramp_grade_threshold: float = 0.08
    cruise_speed: float = 9.0
    corner_speed_fraction: float = 0.72
    wall_avoid_enabled: bool = True
    obstacle_avoid_enabled: bool = True
    reference_line_enabled: bool = False
    tactical_line_enabled: bool = True
    boost_lookahead_s: float = 1.4

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> STKTrackProfile:
        if not isinstance(raw, dict):
            return cls()
        surf_raw = raw.get("surface_steering_enabled")
        surf = bool(surf_raw) if isinstance(surf_raw, bool) else None
        ramp = float(raw.get("ramp_grade_threshold", cls.ramp_grade_threshold))
        cruise = float(raw.get("cruise_speed", cls.cruise_speed))
        frac = float(raw.get("corner_speed_fraction", cls.corner_speed_fraction))
        wall = bool(raw.get("wall_avoid_enabled", cls.wall_avoid_enabled))
        obs = bool(raw.get("obstacle_avoid_enabled", cls.obstacle_avoid_enabled))
        tact = bool(raw.get("tactical_line_enabled", cls.tactical_line_enabled))
        return cls(
            surface_steering_enabled=surf,
            ramp_grade_threshold=max(0.03, min(0.40, ramp)),
            cruise_speed=max(5.0, min(14.0, cruise)),
            corner_speed_fraction=max(0.55, min(0.95, frac)),
            wall_avoid_enabled=wall,
            obstacle_avoid_enabled=obs,
            reference_line_enabled=raw.get("reference_line_enabled") is True,
            tactical_line_enabled=tact,
            boost_lookahead_s=max(0.5, min(3.0, float(raw.get("boost_lookahead_s", cls.boost_lookahead_s)))),
        )

    @classmethod
    def load(cls, track_dir: Path | str) -> STKTrackProfile:
        """Load `<track_dir>/track_profile.json` if present, otherwise return universal defaults."""
        return cls.from_dict(GameArtifacts.load_scene_json(track_dir, "track_profile.json"))
