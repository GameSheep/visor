"""Durable cursor for a character's editable field assignment file."""

import hashlib
import json
from pathlib import Path

from visor.atomic import atomic_write_json

from .assignments import FieldAssignments


class OrderBook:
    def __init__(self, source: Path, directory: Path, protected, recording):
        self.source = source.resolve()
        tag = hashlib.sha256(str(self.source).casefold().encode()).hexdigest()[:24]
        self.path = directory / ("orders-" + tag + ".json")
        self.protected = protected
        self.recording = recording
        self.stamp = None
        self.next_check = 0.0
        self.reload_error = ""
        self.completed = set()
        self.intent = None
        if self.path.exists():
            state = json.loads(self.path.read_text(encoding="utf-8"))
            self.completed = set(state["completed"])
            self.intent = state["intent"]
        self.active = None
        self.reload(0)

    def refresh(self, now):
        if now >= self.next_check:
            try:
                self.reload(now)
                self.reload_error = ""
            except (ValueError, OSError) as exc:
                self.reload_error = str(exc)
        return self.reload_error

    def reload(self, now):
        if now < self.next_check:
            return
        self.next_check = now + 2
        # Fast edits can share a timestamp, including equal-length replacements.
        content = self.source.read_bytes()
        stamp = hashlib.sha256(content).digest()
        if stamp == self.stamp:
            return
        orders = json.loads(content.decode("utf-8-sig"))
        if not isinstance(orders, list) or not all(isinstance(o, dict) for o in orders):
            raise ValueError("作业文件应包含 JSON 对象数组")
        candidate = FieldAssignments(orders, self.protected)
        candidate.orders = [o for o in orders if o["id"] not in self.completed]
        if self.intent:
            if not candidate.orders or candidate.orders[0] != self.intent["order"]:
                raise ValueError("作业已有待核对回执，请保留原作业直至确认")
            candidate.pending = self.intent["receipt"]
        if self.active and self.active.index < len(self.active.orders):
            current = self.active.orders[self.active.index]
            if candidate.orders and current == candidate.orders[0]:
                self.active.orders[self.active.index :] = candidate.orders
                candidate = self.active
        self.active = candidate
        self.stamp = stamp

    def save(self):
        if not self.recording:
            atomic_write_json(
                self.path, {"completed": sorted(self.completed), "intent": self.intent}
            )

    def prepare(self, order, receipt):
        self.intent = {"order": order, "receipt": receipt}
        self.save()

    def complete(self, order):
        self.completed.add(order["id"])
        self.intent = None
        self.save()
