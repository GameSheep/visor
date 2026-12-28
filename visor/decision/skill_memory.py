"""Bounded discovery of transferable sequences from matched observations."""

import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    steps: tuple[str, ...]
    sites: int
    lift: float


class SkillMemory:
    """Rank the first step of a demonstrated sequence, never emit inputs.

    One observation per site and action sequence. An empty sequence denotes
    a passive window. Active alternatives can also serve as controls.
    """

    LIMIT = 192
    LENGTH = 5
    AGE = 7 * 86400
    PAIR = 300

    def __init__(self):
        self.rows = {}
        self.trace = None

    def start(self, scene, site, cohort, action):
        self.trace = (scene, site, cohort, (action,))

    def extend(self, action):
        if self.trace:
            scene, site, cohort, steps = self.trace
            self.trace = (
                (scene, site, cohort, steps + (action,)) if len(steps) < self.LENGTH else None
            )

    def finish(self, success):
        if self.trace:
            scene, site, cohort, steps = self.trace
            self.trace = None
            self.record(scene, site, cohort, steps, success)

    def record(self, scene, site, cohort, steps, success, *, stamp=None):
        if (
            type(success) is not bool
            or not isinstance(steps, (tuple, list))
            or len(steps) > self.LENGTH
        ):
            return
        if not all(isinstance(s, str) and 0 < len(s) <= 96 for s in (scene, site, cohort, *steps)):
            return
        key = (scene, site, tuple(steps))
        at = time.time() if stamp is None else stamp
        prior = self.rows.get(key)
        # A later quiet interval must not erase recent spontaneous progress.
        if (
            not steps
            and not success
            and prior
            and prior[0] == cohort
            and prior[1]
            and 0 <= at - prior[2] <= self.PAIR
        ):
            return
        self.rows.pop(key, None)
        self.rows[key] = (cohort, success, at)
        if len(self.rows) > self.LIMIT:
            self.rows.pop(next(iter(self.rows)))

    def discover(self, scene, site, control=(), project=None, *, alternatives=False):
        """Matched outcome difference. No extrapolation without independent pairs."""
        now = time.time()
        histories = {}
        veto = set()
        previous = {}
        for (domain, source, steps), (cohort, won, at) in self.rows.items():
            if scene != domain or not steps or steps == control or not 0 <= now - at < self.AGE:
                continue
            if project:
                steps = tuple(project(action) for action in steps)
            base = self.rows.get((domain, source, control))
            if alternatives:
                # When no quiet window exists, compare a retry to the preceding
                # attempt with a different candidate, not an arbitrary failure.
                prior = previous.get((source, cohort))
                if base is None and prior and prior[0] != steps[-2:]:
                    base = prior[1]
                previous[source, cohort] = (steps[-2:], (cohort, won, at))
            paired = (
                base
                and base[0] == cohort
                and 0 <= now - base[2] < self.AGE
                and 0 <= at - base[2] <= self.PAIR
            )
            # Mine common endings despite varying setup actions. Never infer
            # that an isolated terminal click is sufficient on its own.
            for offset in range(max(1, len(steps) - 1)):
                suffix = steps[offset:]
                if source == site:
                    if not won:
                        veto.add(suffix)
                    continue
                by_site = histories.setdefault(suffix, {})
                by_site[source] = (won, int(won) - int(base[1]) if paired else None, at)
        skills = []
        for steps, by_site in histories.items():
            history = sorted(by_site.values(), key=lambda row: row[2])
            pairs = [p for p in history if p[1] is not None]
            if steps in veto or len(pairs) < 3 or not any(p[0] for p in history[-2:]):
                continue
            weights = [1 / (1 + (now - at) / 86400) for _, _, at in pairs]
            lift = sum(w * p[1] for w, p in zip(weights, pairs)) / sum(weights)
            if lift >= 0.5 and sum(p[0] for p in pairs) >= 3:
                skills.append(Skill(steps, len(pairs), lift))
        # A longer recipe must demonstrate additional value over its suffix.
        scores = {s.steps: s.lift for s in skills}
        return sorted(
            (
                s
                for s in skills
                if all(scores.get(s.steps[i:], -1) < s.lift for i in range(1, len(s.steps) - 1))
            ),
            key=lambda s: (-s.lift, -s.sites, len(s.steps), s.steps),
        )

    def dump(self):
        now = time.time()
        return [
            [scene, site, cohort, list(steps), won, at]
            for (scene, site, steps), (cohort, won, at) in self.rows.items()
            if 0 <= now - at < self.AGE
        ]

    def restore(self, rows):
        if not isinstance(rows, list):
            return
        now = time.time()
        for row in rows[-self.LIMIT :]:
            if isinstance(row, list) and len(row) == 6:
                scene, site, cohort, steps, won, at = row
                if type(at) in (float, int) and now - self.AGE < at <= now:
                    self.record(scene, site, cohort, steps, won, stamp=at)


@dataclass
class ControlWindow:
    """Uninterrupted non-interaction interval for a decreasing counter."""

    owner: tuple
    origin: tuple
    started: float
    last: float
    remaining: int
    sample: int | None
    drop: int | None = None

    def update(self, now, remaining, sample):
        if now <= self.last or sample is not None and sample == self.sample:
            return None
        self.last, self.sample = now, sample
        if remaining < self.remaining:
            if self.drop is not None and remaining <= self.drop:
                return True
            self.drop = remaining
        else:
            self.drop = None
        if now - self.started >= 6 and self.drop is None:
            return False
