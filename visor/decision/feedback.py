"""Small scoped observation history and outcome-driven prerequisite planning."""

from dataclasses import dataclass


@dataclass
class Observation:
    value: object
    since: float
    at: float
    count: int


@dataclass
class Expectation:
    action: str
    fact: str
    wanted: object
    start: float
    deadline: float
    baseline: object
    readings: int = 0
    sent_at: float | None = None
    action_id: str | None = None


class Feedback:
    """Only live observations can authorize an action. History can veto or redirect."""

    LIMIT = 48

    def __init__(self):
        self.avoid = {}
        self.reset()

    def reset(self):
        self.owner = self.sample = self.at = None
        self.facts = {}
        self.last_seen = {}
        self.pending = {}
        self.fresh = False

    def observe(self, owner, now, sample, **facts):
        if not owner or self.owner != owner or self.at is not None and not 0 <= now - self.at <= 3:
            self.reset()
        self.fresh = False
        if not owner or now == self.at or sample is not None and self.sample == sample:
            return []
        self.owner, self.sample, self.at = owner, sample, now
        self.fresh = True
        for key, value in facts.items():
            if value:
                self.last_seen[key] = (value, now)
            previous = self.facts.get(key)
            if value is None:
                self.facts.pop(key, None)
            elif previous and previous.value == value and now - previous.at <= 3:
                previous.count = min(255, previous.count + 1)
                previous.at = now
            else:
                self.facts[key] = Observation(value, now, now, 1)
        results = []
        for action, trial in list(self.pending.items()):
            if trial.sent_at is not None and now <= trial.sent_at:
                continue
            value = facts.get(trial.fact)
            if value is not None:
                trial.readings += 1
            if now > trial.deadline + 3 or value is None or (
                trial.sent_at is not None and now > trial.deadline and value != trial.baseline
            ):
                result = "unknown"
            elif value == trial.wanted:
                result = "confirmed"
            elif value != trial.baseline:
                result = "unexpected"
            elif now >= trial.deadline:
                result = "unchanged" if trial.readings >= 2 else "unknown"
            else:
                continue
            del self.pending[action]
            results.append((action, result))
        return results

    def recent(self, key, now, ttl):
        record = self.last_seen.get(key)
        if record and 0 <= now - record[1] <= ttl:
            return record[0]

    def confirmed(self, key, value):
        seen = self.facts.get(key)
        return bool(
            self.fresh and seen and seen.at == self.at and seen.count >= 2 and seen.value == value
        )

    def expect(self, action, fact, wanted, now, timeout):
        seen = self.facts.get(fact)
        if self.fresh and seen and seen.at == now and action not in self.pending:
            self.pending[action] = Expectation(action, fact, wanted, now, now + timeout, seen.value)

    def acknowledge(self, action, action_id, planned_at, finished_at, success):
        """Bind only the expectation created by this decision to its actual input."""
        trial = self.pending.get(action)
        if not trial or trial.start != planned_at or trial.sent_at is not None:
            return
        if not success:
            del self.pending[action]
            return
        trial.sent_at = finished_at
        trial.action_id = action_id
        trial.deadline += finished_at - planned_at

    def exclude(self, key, now, seconds):
        self.avoid.pop(key, None)
        self.avoid[key] = now + seconds
        if len(self.avoid) > self.LIMIT:
            self.avoid.pop(next(iter(self.avoid)))

    def blocked(self, key, now):
        return now < self.avoid.get(key, 0)

    def rejected_point(self, scope, point, now, tolerance=0.025):
        return any(
            isinstance(key, tuple)
            and len(key) == 2
            and key[0] == scope
            and until > now
            and max(abs(a - b) for a, b in zip(point, key[1])) <= tolerance
            for key, until in self.avoid.items()
        )

    def resolve(self, requirements, providers, now):
        """Return the first executable prerequisite chain. Do not invent missing facts."""

        def solve(fact, trail):
            if self.confirmed(fact, True):
                return ()
            if fact in trail or len(trail) >= 5 or not self.confirmed(fact, False):
                return None
            for action, needs in providers.get(fact, ()):
                if self.blocked((self.owner, action), now):
                    continue
                chain = plan(needs, trail + (fact,))
                if chain is not None:
                    return chain + (action,)
            return None

        def plan(needs, trail):
            chain = ()
            for need in needs:
                steps = solve(need, trail)
                if steps is None:
                    return None
                chain += steps
            return tuple(dict.fromkeys(chain))

        return plan(requirements, ())
