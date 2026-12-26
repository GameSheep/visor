"""World-anchored passability memory: what the CAMERA has already proved about the map.

Why this exists
---------------
The forward obstacle scanner is a *single frame* measurement over a narrow field of view
(+-44 deg). At half a yard from a fence that window is barely one yard wide, so it cannot see
the gate three yards to the left, and it cannot remember the wall it just walked into.

Every consequence of that showed up in the 2026-12-12 09:0x run: 710 steps, 15772 deg of
turning (43 full rotations) and 1.4 yd of net progress, in a 1.2 x 1.7 yd pocket inside the
Deathknell chapel yard. The body would:

  * face the wall            -> scanner says "centre blocked, left clearer"
  * pivot 45..160 deg one way -> now it faces ANOTHER wall of the same yard
  * ask the VLM again        -> "turn left 40 deg" ... in a frame that is now rotated 120 deg
  * repeat                   -> the advice cancels out, nothing accumulates

Every individual decision was local and correct; the *body* had no memory. So the fix is not a
new reflex but a map: accumulate what the camera, the VLM and the actual displacement proved
about each world bearing, decay it, and let decisions be made against that memory instead of
against one fresh frame.

The map is deliberately:
  * bearing-indexed, not position-indexed -- the local pocket is what matters, and a pose
    error of a yard or two would corrupt a position-keyed grid;
  * short-lived (default 45 s) -- a place that was walled off is still walled off a minute
    later, but a doorway we walked through must not stay "blocked" for the rest of the run;
  * evidence-weighted, not binary -- a single blurred frame must not veto a direction, while
    two seconds of grinding into it must.
"""

from __future__ import annotations

import math

SECTOR_DEG = 15.0
N_SECTORS = int(round(360.0 / SECTOR_DEG))


def _wrap_deg(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


def _angle_diff(a: float, b: float) -> float:
    return _wrap_deg(float(a) - float(b))


class PassabilityMap:
    """Per-bearing "can I walk that way" evidence, in world coordinates.

    `blockedness(bearing)` returns 0.0 (no evidence of an obstruction) .. 1.0 (walking into a
    wall has repeatedly and recently failed). Values fade linearly to zero over `decay_s`.
    """

    def __init__(self, *, decay_s: float = 45.0) -> None:
        self.decay_s = float(decay_s)
        self._blocked = [0.0] * N_SECTORS
        self._clear = [0.0] * N_SECTORS
        self._at = [-1.0e9] * N_SECTORS
        self.observations = 0
        self.conflicts = 0
        self._anchor_zone: int = 0
        self._anchor_pos: tuple[float, float] | None = None
        self.resets = 0

    # -- internals -----------------------------------------------------
    def _idx(self, bearing: float) -> int:
        return int(round((float(bearing) % 360.0) / SECTOR_DEG)) % N_SECTORS

    def _fade(self, i: int, now: float) -> float:
        age = now - self._at[i]
        if age >= self.decay_s:
            return 0.0
        return max(0.0, 1.0 - age / self.decay_s)

    def _value(self, i: int, now: float) -> tuple[float, float]:
        f = self._fade(i, now)
        if f <= 0.0:
            return 0.0, 0.0
        return self._blocked[i] * f, self._clear[i] * f

    # -- feeding -------------------------------------------------------
    def observe(
        self,
        heading_deg: float,
        angles_deg,
        risks,
        now: float,
        *,
        span_deg: float = 44.0,
        gain: float = 1.0,
    ) -> None:
        """Fold one forward-corridor scan into the map.

        `angles_deg` / `risks` are the scanner's per-sector body-relative angles and risks.
        Risk above ~0.45 counts as evidence of an obstruction, below ~0.30 as evidence of open
        ground. The bearing is converted to world (`heading + angle`), which is the whole point:
        the same wall must land on the same sector no matter which way the body currently faces.
        """
        if heading_deg is None or not angles_deg or not risks:
            return
        self.observations += 1
        for ang, risk in zip(angles_deg, risks):
            try:
                rel = float(ang)
                r = float(risk)
            except (TypeError, ValueError):
                continue
            if abs(rel) > span_deg + 1.0:
                continue
            world = float(heading_deg) + rel
            i = self._idx(world)
            if self._at[i] < 0.0:
                self._at[i] = now
            elif now - self._at[i] > self.decay_s:
                self._blocked[i] = self._clear[i] = 0.0
                self._at[i] = now
            if r >= 0.62:
                self._blocked[i] = min(1.0, self._blocked[i] + (r - 0.45) * 1.6 * gain)
            elif r >= 0.45:
                self._blocked[i] = min(1.0, self._blocked[i] + 0.25 * gain)
                self._clear[i] = max(0.0, self._clear[i] - 0.10 * gain)
            elif r <= 0.30:
                self._clear[i] = min(1.0, self._clear[i] + 0.35 * gain)
                self._blocked[i] = max(0.0, self._blocked[i] - 0.30 * gain)
            if self._blocked[i] > 0.25 and self._clear[i] > 0.25:
                # Both kinds of evidence on one bearing = camera disagreement (blur, a doorway
                # with a fence behind it). Keep the weaker one from winning outright.
                self.conflicts += 1
                self._blocked[i] *= 0.85
                self._clear[i] *= 0.85

    def mark(self, bearing: float, now: float, *, blocked: bool = True, weight: float = 1.0) -> None:
        """Record a verdict the camera could not give: "I walked that way and it failed"."""
        i = self._idx(bearing)
        if self._at[i] < 0.0 or now - self._at[i] > self.decay_s:
            self._blocked[i] = self._clear[i] = 0.0
        self._at[i] = now
        if blocked:
            self._blocked[i] = min(1.0, self._blocked[i] + 0.55 * weight)
            self._clear[i] = max(0.0, self._clear[i] - 0.30 * weight)
        else:
            self._clear[i] = min(1.0, self._clear[i] + 0.55 * weight)
            self._blocked[i] = max(0.0, self._blocked[i] - 0.45 * weight)

    def forget(self) -> None:
        self._blocked = [0.0] * N_SECTORS
        self._clear = [0.0] * N_SECTORS
        self._at = [-1.0e9] * N_SECTORS
        self._anchor_pos = None

    def observe_pose(
        self,
        x: float,
        y: float,
        zone_hash: int,
        *,
        reset_dist_yd: float = 22.0,
    ) -> bool:
        """Reset bearing memory on zone transitions or once the avatar moves far from old walls."""
        from .tirisfal_route import dist_yards

        zh = int(zone_hash or 0)
        if self._anchor_zone and zh and zh != self._anchor_zone:
            self.forget()
            self._anchor_zone = zh
            self._anchor_pos = (float(x), float(y))
            self.resets += 1
            return True
        if self._anchor_pos is None:
            self._anchor_zone = zh
            self._anchor_pos = (float(x), float(y))
            return False
        if dist_yards(self._anchor_pos[0], self._anchor_pos[1], float(x), float(y), zone_hash=zh or None) >= reset_dist_yd:
            self.forget()
            self._anchor_zone = zh
            self._anchor_pos = (float(x), float(y))
            self.resets += 1
            return True
        return False

    # -- reading -------------------------------------------------------
    def blockedness(self, bearing: float, now: float) -> float:
        """0..1, smoothed across the two neighbouring sectors so a 15 deg grid has no steps."""
        i = self._idx(bearing)
        centre, centre_clear = self._value(i, now)
        left, _ = self._value((i - 1) % N_SECTORS, now)
        right, _ = self._value((i + 1) % N_SECTORS, now)
        raw = centre + 0.30 * max(left, right) + 0.12 * min(left, right)
        open_here = centre_clear + 0.30 * max(
            self._value((i - 1) % N_SECTORS, now)[1], self._value((i + 1) % N_SECTORS, now)[1]
        )
        return max(0.0, min(1.0, raw - 0.45 * open_here))

    def openness(self, bearing: float, now: float) -> float:
        return max(0.0, min(1.0, 1.0 - self.blockedness(bearing, now)))

    def side_openness(self, heading_deg: float, now: float, *, span_deg: float = 75.0, step: float = 15.0) -> tuple[float, float]:
        """Mean openness of the left and right arcs beside the body, ignoring straight ahead."""
        def arc_avg(sign: int) -> float:
            vals = []
            a = step
            while a <= span_deg:
                vals.append(self.openness(float(heading_deg) + sign * a, now))
                a += step
            return sum(vals) / len(vals) if vals else 0.5

        return arc_avg(-1), arc_avg(+1)

    def best_heading(
        self,
        now: float,
        *,
        goal_bearing: float | None,
        heading: float,
        max_turn: float = 120.0,
        step: float = 10.0,
    ) -> float:
        """The bearing to actually walk: open in memory, close to the goal, not a big pivot.

        This is what turns "the scanner says turn left" into a decision that survives the next
        frame. The weights are the whole behaviour:

          * 1.6 x blockedness -- never choose a bearing the map says is a wall, and prefer the
            side of the blocked sector that stays closest to the goal (walk ALONG the wall);
          * 0.60 x goal distance -- still make progress;
          * 0.25 x turn cost -- do not pirouette; a 90 deg pivot has to buy real openness.
        """
        heading = float(heading) % 360.0
        goal = heading if goal_bearing is None else float(goal_bearing) % 360.0
        best, best_cost = heading, float("inf")
        n = max(1, int(round(max_turn / step)))
        for k in range(-n, n + 1):
            cand = (heading + k * step) % 360.0
            cost = (
                1.6 * self.blockedness(cand, now)
                + 0.60 * abs(_angle_diff(cand, goal)) / 180.0
                + 0.25 * abs(_angle_diff(cand, heading)) / 180.0
            )
            if cost < best_cost - 1e-9:
                best, best_cost = cand, cost
        return best

    def summary(self, now: float, *, heading: float | None = None) -> dict:
        open_last = [self._fade(i, now) > 0.0 for i in range(N_SECTORS)]
        blocked_bearings = [
            round(i * SECTOR_DEG, 0)
            for i in range(N_SECTORS)
            if self._value(i, now)[0] >= 0.35
        ]
        out = {
            "obs": self.observations,
            "known": sum(1 for x in open_last if x),
            "walls": len(blocked_bearings),
            "conflicts": self.conflicts,
        }
        if heading is not None:
            out["here"] = round(self.blockedness(heading, now), 2)
        return out
