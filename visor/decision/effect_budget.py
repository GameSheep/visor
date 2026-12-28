"""Bound retries by observed effects, independent of the action executor."""
from dataclasses import dataclass
from typing import Hashable


@dataclass
class EffectBudget:
    """One outstanding intent. Time permits a retry but never restores a spent budget.

    The caller owns evidence quality (e.g. quantised best distance, not raw GPS).
    A newly available affordance can grant one extra attempt per goal, even if
    its signal subsequently flickers. Only completion or a new goal starts over.
    """

    limit: int
    delay: float
    goal: Hashable | None = None
    attempts: int = 0
    due: float = 0.0
    blocked: bool = False
    used_evidence: bool = False

    def observe(self, goal: Hashable | None, events: list, action: str) -> None:
        if goal == self.goal:
            return
        if self.attempts:
            events.append(dict(event="effect_closed", action=action, attempts=self.attempts,
                               reason="cleared" if goal is None else "goal_changed"))
        self.goal = goal
        self.attempts = 0
        self.due = 0.0
        self.blocked = self.used_evidence = False

    def request(self, now: float, events: list, action: str, *, evidence=False) -> bool:
        if self.goal is None:
            raise ValueError("observe a goal before requesting an action")
        if now < self.due:
            return False
        if self.blocked or self.attempts >= self.limit:
            if not evidence or self.used_evidence:
                self.stop(events, action)
                return False
        self.blocked = False
        self.used_evidence |= evidence
        self.attempts += 1
        self.due = now + self.delay * 2 ** (self.attempts - 1)
        events.append(dict(event="effect_attempt", action=action, attempt=self.attempts,
                           due=self.due, evidence=evidence))
        return True

    def stop(self, events: list, action: str) -> None:
        if not self.blocked:
            events.append(dict(event="effect_unconfirmed", action=action, attempts=self.attempts))
        self.blocked = True
