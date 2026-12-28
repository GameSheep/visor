"""Short-lived estimates for a partially observed wallet and service route."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Budget:
    balance: int
    income: float
    expense: float
    reserve: float
    available: float
    cap: float
    fraction: float

    @property
    def scarce(self):
        return self.available < 2 or self.income < self.expense

    def wait_for(self, amount):
        if amount <= self.available:
            return 0.0
        if amount > self.cap or self.fraction <= 0 or self.income <= self.expense:
            return float("inf")
        target = max(self.reserve + amount, amount / self.fraction)
        return (target - self.balance) * 300 / (self.income - self.expense)


class Economy:
    """Currency deltas are net flows, never evidence of a particular item price."""

    def __init__(self):
        self.flows = deque(maxlen=64)
        self.balance = self.last = self.since = self.at = None
        self.delay = self.measured = 0.0
        self.blocked_until = 0.0

    def interrupt(self):
        self.balance = self.last = self.since = self.at = None
        self.flows.clear()

    def observe(self, amount, now):
        if amount is None or amount < 0:
            self.interrupt()
            return
        if self.last == amount and amount != self.balance:
            if self.balance is None:
                self.since = now
            else:
                self.flows.append((now, amount - self.balance))
            self.balance = amount
        self.last = amount
        self.at = now
        while self.flows and now - self.flows[0][0] > 900:
            self.flows.popleft()

    def forecast(self, *, minimum, cap, fraction):
        """Project five minutes of cash flow. Never spend an expected reward."""
        if self.balance is None or self.balance != self.last:
            return None
        span = 900
        if self.flows:
            start = self.flows[0][0] if len(self.flows) == self.flows.maxlen else self.since
            span = min(900, max(300, self.at - start))
        income = sum(max(0, d) for _, d in self.flows) * 300 / span
        expense = sum(max(0, -d) for _, d in self.flows) * 300 / span
        reserve = minimum + min(minimum, max(0, expense - income))
        available = max(0, min(self.balance * fraction, cap, self.balance - reserve))
        return Budget(self.balance, income, expense, reserve, available, cap, fraction)

    def record_trip(self, now, estimate, elapsed, *, failed=False):
        if estimate <= 0 or elapsed < 0:
            return
        # Learn the excess, not the original distance from a different start.
        delay = min(90, max(0, elapsed - estimate))
        self.delay = 0.5 * (self.extra_time(now) + delay)
        self.measured = now
        self.blocked_until = now + max(120, 4 * elapsed) if failed else 0

    def extra_time(self, now):
        return self.delay * max(0, 1 - abs(now - self.measured) / 900)


def allocate(needs, budget, *, partial):
    """Rank by marginal work recovered per coin, including free capacity."""
    picked = []
    for key, gain, cost in sorted(needs, key=lambda entry: -entry[1] / max(0.1, entry[2])):
        if cost <= budget:
            picked.append((key, gain, cost))
            budget -= cost
        elif not partial and gain > 0:
            return [entry for entry in needs if not entry[2] and entry[1] > 0]
    return picked
