"""Bounded resource forecasts and utility ranking, independent of the game driver."""

from collections import deque
from dataclasses import dataclass, field

from .economy import Economy, allocate


@dataclass
class Stock:
    value: int | None = None
    last: int | None = None
    losses: deque = field(default_factory=lambda: deque(maxlen=32))
    since: float = 0.0

    def observe(self, value, now):
        if value is None:
            self.value = self.last = None
            self.losses.clear()
            return
        if self.last == value and self.value != value:
            if self.value is None:
                self.since = now
            elif 0 < self.value - value <= 3:
                self.losses.append((now, self.value - value))
            self.value = value
        self.last = value
        while self.losses and now - self.losses[0][0] > 600:
            self.losses.popleft()

    def seconds_left(self):
        if self.value is None or self.last != self.value:
            return None
        if self.value == 0:
            return 0.0
        if len(self.losses) < 2:
            return None
        start = max(self.since, self.losses[-1][0] - 600)
        span = max(10, self.losses[-1][0] - start)
        return self.value * span / sum(n for _, n in self.losses)


@dataclass(frozen=True)
class Goal:
    action: str
    score: float
    resources: tuple = ()


class Horizon:
    """Only rank feasible goals. Never issue inputs or infer unobserved purchases."""

    def __init__(self):
        self.stocks = {}
        self.owner = None
        self.zone = None
        self.sample = None
        self.at = None
        self.started = 0.0
        self.pending = None
        self.cool = {}
        self.failures = {}
        self.fresh = False
        self.economy = Economy()

    def interrupt(self):
        self.owner = self.sample = self.at = self.pending = None
        self.stocks.clear()
        self.economy.interrupt()
        self.fresh = False

    def observe(self, owner, sample, now, levels, *, money=None):
        self.fresh = False
        if self.at is not None and not 0 <= now - self.at <= 3:
            self.interrupt()
        if self.owner != owner:
            self.started = now
            self.pending = None
            if self.zone != owner[0]:
                self.stocks.clear()
                self.economy = Economy()
                self.cool.clear()
                self.failures.clear()
                self.zone = owner[0]
            self.owner = owner
        elif self.at == now or sample is not None and self.sample == sample:
            return
        self.at, self.sample, self.fresh = now, sample, True
        self.economy.observe(money, now)
        for key, value in levels.items():
            if key not in self.stocks:
                self.stocks[key] = Stock()
            stock = self.stocks[key]
            old = stock.value
            stock.observe(value, now)
            if old is not None and stock.value is not None and stock.value > old:
                # Another visit or a drop can disprove a previous shortage.
                self.failures.pop(key, None)
                self.cool[key] = min(self.cool.get(key, now), now + 120)
        if self.pending:
            before, at = self.pending
            gained = tuple(
                k
                for k, n in before.items()
                if levels.get(k) is not None and levels[k] > n and self.stocks[k].value == levels[k]
            )
            if len(gained) == len(before) or now - at >= 10:
                self.pending = None
                for key in before:
                    if key in gained:
                        self.failures.pop(key, None)
                    elif levels.get(key) is not None:
                        self.failed((key,), now)
                return gained

    def failed(self, keys, now):
        for key in keys:
            count = min(4, self.failures.get(key, 0) + 1)
            self.failures[key] = count
            self.cool[key] = now + 120 * 2**count

    def submitted(self, keys, now):
        before = {
            k: self.stocks[k].value
            for k in keys
            if k in self.stocks and self.stocks[k].value is not None
        }
        if before and not self.pending:
            self.pending = before, now
            for key in before:
                self.cool[key] = now + 120

    def generate(
        self,
        now,
        *,
        remaining,
        choices,
        service,
        travel,
        risk,
        stall,
        budget=None,
        prices=None,
        funds=None,
        switch_time=24,
    ):
        """Compare marginal rewards in units of one ordinary work interval.

        choices maps executable actions to (yield per time, expected HP cost,
        exposure). service maps available replenishments to their stock ceiling.
        """
        needs = []
        prices = prices or {}
        travel += self.economy.extra_time(now)
        if funds:
            budget = funds.available
        for key, ceiling in service.items():
            stock = self.stocks.get(key)
            if not stock or now < self.cool.get(key, 0):
                continue
            amount = stock.value
            if amount is None or amount != stock.last or amount >= ceiling:
                continue
            seconds = stock.seconds_left()
            price = prices.get(key, 0)
            # Value a refill by work time saved within the forecast window.
            # A missing rate only justifies a trip at the last unit.
            benefit = 0.0
            if amount <= 1 or seconds is not None and seconds <= travel + 90:
                unit = max(60, min(180, seconds / amount)) if amount and seconds else 100
                delay = seconds if seconds is not None else unit * amount
                restored = min(max(0, 600 - delay), ceiling * unit)
                benefit = restored * (0.35 if price else 0.55)
                if not price and amount <= 1:
                    benefit = max(benefit, 180)
                if funds and funds.scarce:
                    # A near-empty item with time left is cheaper to bundle
                    # later, particularly when only a partial refill fits.
                    benefit *= 1 - min(0.5, delay / (travel + 240))
                # Failed attempts are weak evidence. Allow a new probe after cooldown.
                benefit /= 1 + 0.18 * self.failures.get(key, 0)
            needs.append((key, benefit, price))
        goals = []
        base = max(0.001, choices["continue"][0])
        for action, (rate, damage, exposure) in choices.items():
            if action != "continue" and exposure >= 0.8:
                continue
            value = min(3, rate / base)
            value /= 1 + exposure + max(0, damage) / 100
            if action == "continue":
                value += 0.8 if remaining == 1 else 0.25
                value -= min(0.9, stall / 180)
            else:
                value *= max(0, 1 - switch_time / 120)
            goals.append(Goal(action, value))
        if needs and risk < 0.8 and not self.pending and now >= self.economy.blocked_until:
            picked = allocate(
                needs, float("inf") if budget is None else budget, partial=funds is not None
            )
            if funds and funds.scarce:
                picked = [entry for entry in picked if entry[1] or not entry[2]]
            peak = max((gain for _, gain, _ in picked), default=0)
            if peak and (
                remaining != 1 or any(self.stocks[k].value == 0 and not p for k, _, p in picked)
            ):
                # Concurrent shortages overlap. Charge one round trip per bundle.
                benefit = peak + 0.4 * (sum(gain for _, gain, _ in picked) - peak)
                cost = 2 * travel + (30 if funds and funds.scarce else 0) * sum(
                    p for _, _, p in picked
                )
                if funds:
                    # Saving briefly may avoid a second trip. Only discount
                    # the split if cash flow could fund the whole urgent set.
                    required = sum(p for _, gain, p in needs if gain)
                    if funds.available < required:
                        wait = funds.wait_for(required)
                        cost += max(0, 2 * travel - 0.35 * wait)
                utility = 1 + (benefit - cost) / 120 - risk
                goals.append(Goal("service", utility, tuple(k for k, _, _ in picked)))
        return sorted(goals, key=lambda g: -g.score)
