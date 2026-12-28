"""Small, deterministic alternative search for actions without a receipt."""
from collections import deque
from dataclasses import dataclass
from typing import Hashable, Iterable


@dataclass(frozen=True, slots=True)
class Option:
    key: str
    benefit: float
    cost: float
    timeout: float


class RecoverySearch:
    """Keep one probe in flight. The caller supplies only executable options.

    A turn receipt can enable a new option but is not goal progress. Neither
    elapsed time nor a different ordering of candidates refills the search.
    """

    def __init__(self, limit=4, horizon=60.0):
        self.limit = limit
        self.horizon = horizon
        self.failed = deque(maxlen=32)
        self.reset()

    def reset(self):
        self.goal = None
        self.tried = set()
        self.pending = None
        self.deadline = 0.
        self.until = 0.
        self.samples = 0

    def enter(self, goal: Hashable, now: float):
        if self.goal != goal:
            self.reset()
            self.goal = goal
            self.until = now + self.horizon
        self.samples += 1

    def choose(self, options: Iterable[Option], now: float) -> Option | None:
        if self.pending or len(self.tried) >= self.limit or self.exhausted(now):
            return None
        allowed = (o for o in options if o.benefit > o.cost and o.key not in self.tried
                   and (self.goal, o.key) not in self.failed)
        return max(allowed, key=lambda o: (o.benefit - o.cost, o.key), default=None)

    def issued(self, option: Option, now: float):
        if self.pending or option.key in self.tried or len(self.tried) >= self.limit:
            raise ValueError("duplicate or overlapping recovery attempt")
        self.pending = option.key
        self.tried.add(option.key)
        self.deadline = now + option.timeout

    def observe(self, now: float, confirmed: bool) -> str | None:
        if self.pending is None or (not confirmed and now < self.deadline):
            return None
        if not confirmed:
            self.failed.append((self.goal, self.pending))
        self.pending = None
        return "confirmed" if confirmed else "unconfirmed"

    def exhausted(self, now: float) -> bool:
        # A long gap alone is not proof of failure.
        return self.samples >= 3 and now >= self.until and self.pending is None
