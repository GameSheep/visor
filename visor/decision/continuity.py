"""Bounded task checkpoints and outcome priors. No input or frame persistence."""
from dataclasses import asdict, dataclass, field
import json
import time


@dataclass
class Checkpoint:
    stage: str
    remaining: int
    slot: int | None = None
    after: str | None = None
    threshold: int | None = None
    seen: float = field(default_factory=time.time)


class Continuity:
    """Only observations advance tasks. A diversion must make progress before returning."""
    LIMIT = 16
    SITES = 128

    def __init__(self):
        self.tasks: dict[str, Checkpoint] = {}
        self.active = None
        self.paused = False
        self.trials = {}

    def suspend(self):
        self.paused = self.active is not None

    def finish(self, key):
        self.tasks.pop(key, None)
        if self.active == key:
            self.active = None
            self.paused = False
        for task in self.tasks.values():
            if task.after == key:
                task.threshold = 0

    def divert(self, target, remaining):
        """Only call after a confirmed switch. Returning must not create a reverse edge."""
        origin = self.tasks.get(self.active)
        if origin is None or target == self.active:
            return
        if remaining <= 0 or target in self.tasks and self.tasks[target].after is not None:
            return
        origin.after, origin.threshold = target, remaining

    def ready(self, key):
        task = self.tasks.get(key)
        if not task or not task.after or key == self.active or not 0 <= time.time()-task.seen <= 86400:
            return False
        current = self.tasks.get(self.active)
        return task.threshold == 0 or bool(current and task.after == self.active
                                           and current.remaining < task.threshold)

    def observe(self, key, stage, remaining):
        """Return a previous spot only for an interrupted, unchanged, still-live step."""
        if remaining <= 0:
            self.finish(key)
            return None
        old = self.tasks.get(key)
        resume = self.paused or key != self.active
        if old is not None and not resume and old.stage == stage and old.remaining == remaining:
            old.seen = time.time()
            return None
        self.tasks.pop(key, None)
        if old is not None and not 0 <= time.time()-old.seen <= 86400:
            old = None
        if old is None or old.stage != stage or remaining != old.remaining:
            old = Checkpoint(stage, remaining)
        if len(self.tasks) >= self.LIMIT:
            # Eviction is not completion evidence for any dependent task.
            self.tasks.pop(next(iter(self.tasks)))
        old.seen = time.time()
        self.tasks[key] = old
        self.active, self.paused = key, False
        old.after = old.threshold = None
        return old.slot if resume else None

    def record(self, scene, strategy, site, success):
        """One vote per site and strategy. Recent counterexamples replace old votes."""
        key = (scene, strategy, site)
        self.trials.pop(key, None)
        self.trials[key] = (success, time.time())
        if len(self.trials) > self.SITES:
            self.trials.pop(next(iter(self.trials)))

    def bias(self, scene, strategy, site):
        now = time.time()
        wins = total = 0
        for (context, action, source), (success, at) in self.trials.items():
            if context != scene or action != strategy or not 0 <= now-at < 7*86400:
                continue
            if source == site:
                if not success:
                    return -1.5
                continue
            total += 1
            wins += int(success)
        if total < 2:
            return 0.
        return 3 * (2*wins-total) / (total+2)

    def save(self, path, *, intent=None):
        data = dict(version=1, saved=time.time(), active=self.active,
                    tasks={k: asdict(t) for k, t in self.tasks.items()},
                    trials=[[*k, *v] for k, v in self.trials.items()])
        if intent is not None:
            data["intent"] = intent
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)

    def load(self, path, *, restore_intent=None):
        if not path.is_file():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("invalid task checkpoint")
        now = time.time()
        restored = Continuity()
        if 0 <= now-data["saved"] <= 86400:
            for key, row in list(data["tasks"].items())[-self.LIMIT:]:
                t = Checkpoint(**row)
                if (not isinstance(t.stage, str) or type(t.remaining) is not int or t.remaining <= 0
                        or t.slot is not None and (type(t.slot) is not int or t.slot < 0)
                        or t.after is not None and (not isinstance(t.after, str)
                            or type(t.threshold) is not int or t.threshold < 0)):
                    raise ValueError("invalid task")
                if 0 <= now-t.seen <= 86400:
                    restored.tasks[key] = t
            if data["active"] in restored.tasks:
                restored.active = data["active"]
                restored.suspend()
        for context, action, site, success, at in data["trials"][-self.SITES:]:
            if (all(isinstance(k, str) for k in (context, action, site))
                    and type(success) is bool and 0 <= now-at < 7*86400):
                restored.trials[context, action, site] = success, at
        if restore_intent is not None and 0 <= now-data["saved"] <= 86400:
            restore_intent(data.get("intent"))
        self.tasks, self.trials = restored.tasks, restored.trials
        self.active, self.paused = restored.active, restored.paused
