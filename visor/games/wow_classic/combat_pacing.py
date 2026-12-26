"""Short-lived estimates for the next pull, based only on observed fights."""
from dataclasses import dataclass, field

from .tirisfal_route import angle_diff_deg, bearing_yards_deg, dist_yards


@dataclass
class CombatPacing:
    mana: bool = False
    costs: list = field(default_factory=list)
    before: tuple | None = None
    peak: tuple | None = None
    sitting: bool = False
    requested: set = field(default_factory=set)
    origin: tuple | None = None
    cleared: tuple | None = None
    anchor: tuple | None = None
    deadline: float = 0.
    previous_distance: float | None = None
    misses: int = 0
    pulled: bool = False
    kills_at_start: int = 0

    def observe(self, snap, kills, now):
        if snap.player_dead or snap.player_ghost:
            self.before = self.peak = self.origin = self.cleared = self.anchor = None
            self.sitting = self.pulled = False
            self.requested.clear()
            return
        if not snap.v2_ready:
            return
        if snap.uses_mana is not None:
            self.mana = snap.uses_mana
        elif snap.need_water:
            self.mana = True
        current = (snap.hp_pct, snap.power_pct if self.mana else 0)
        if snap.combat:
            if self.peak is None:
                self.kills_at_start = kills
                self.deadline = now + 5
                self.misses = 0
                self.pulled = False
                self.previous_distance = None
                self.peak = (0, 0)
                if self.before is None:
                    self.before = current
            self.peak = tuple(max(old, start-value) for old, start, value
                              in zip(self.peak, self.before, current))
        else:
            if self.peak is not None:
                self.costs = (self.costs + [self.peak])[-4:]
                self.peak = self.origin = self.anchor = None
                self.pulled = False
            self.before = current

    def limits(self, low, high, camp):
        # Keep a margin for a second attacker. One hard fight ages out.
        # Non-mana melee classes (Warrior/Rogue) passively regenerate between pulls while walking;
        # sitting down at 82% HP just to wait for 94% wastes significant uptime.
        hp = max((pair[0] for pair in self.costs), default=0)
        mp = max((pair[1] for pair in self.costs), default=0)
        if self.mana:
            base_min = 90 if camp else 82
            base_goal = 96 if camp else 94
            hp_min = max(low, base_min, min(95, hp + 35))
        else:
            # Inside dense hostile camps (e.g. Scarlet camp), keep full 90->96 safety margin;
            # only relax open-field rest thresholds for non-mana melee classes.
            base_min = 90 if camp else 68
            base_goal = 96 if camp else 88
            hp_min = max(low, base_min, min(95 if camp else 90, hp + (35 if camp else 28)))
        mp_min = min(90, max(50, mp + 20)) if self.mana else 0
        return hp_min, max(high, base_goal, hp_min), mp_min, max(85, mp_min) if self.mana else 0

    def mark_origin(self, snap, now, close):
        self.origin = None
        if snap.has_coords and close < 2:
            self.origin = (snap.zone_hash, (snap.x,snap.y), now, "approach")

    def mark_clear(self, snap, kills, now, close):
        if snap.has_coords and kills > self.kills_at_start and not close:
            self.cleared = (snap.zone_hash, (snap.x,snap.y), now, "kill")

    def retreat(self, snap, now, heading, grid):
        """Only back along a recently walked, unobstructed line while facing the mob."""
        if (now >= self.deadline or not snap.has_coords or heading is None
                or snap.err_facing or snap.err_los or not snap.target_on_me):
            return None
        pos = (snap.x,snap.y)
        for site in ([self.anchor] if self.anchor else [self.origin, self.cleared]):
            if not site:
                continue
            zone, goal, seen, kind = site
            distance = dist_yards(*pos,*goal)
            if (zone != snap.zone_hash or now-seen > (18 if kind=="approach" else 30)
                    or distance > (18 if kind=="approach" else 9)):
                continue
            if distance <= 2.5:
                self.deadline = 0
                return None
            error = angle_diff_deg((heading+180)%360, bearing_yards_deg(*pos,*goal))
            if abs(error)>23 or grid.line_has_obstacle(*pos,*goal):
                continue
            if self.previous_distance is not None:
                self.misses = self.misses + 1 if distance > self.previous_distance-.6 else 0
                if self.misses >= 2 or distance > self.previous_distance+1.3:
                    self.deadline = 0
                    return None
            self.anchor = site
            self.previous_distance = distance
            self.pulled = True
            return goal, kind, distance
        return None
