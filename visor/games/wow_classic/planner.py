"""Decide one action from observed quest state. Positions use server world units."""
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Quest:
    id: int
    title: str
    giver: int
    receiver: int
    previous: int
    level: int
    kind: str
    item: int
    count: int
    targets: list[int]
    rewards: list[int]


@dataclass
class Route:
    quests: list[Quest]
    points: dict[int, tuple]

    @classmethod
    def load(cls, name):
        data = json.loads(Path(__file__).with_name("routes.json").read_text("utf-8"))[name]
        return cls([Quest(**q) for q in data["quests"]],
                   {int(k): tuple(v["position"]) for k, v in data["points"].items()})


@dataclass
class Observation:
    position: tuple | None
    level: int = 1
    completed: set[int] = field(default_factory=set)
    active: set[int] = field(default_factory=set)
    kills: dict[int, int] = field(default_factory=dict)
    inventory: dict[int, int] = field(default_factory=dict)
    target: int | None = None
    corpse: bool = False
    reward: int | None = None
    stalled: bool = False


def read_objective(ocr, frame, region, expected):
    """Read a calibrated single-objective ROI through visor.vision.ocr.BaseOCR."""
    text = unicodedata.normalize("NFKC", ocr.read_text(frame, *region))
    counts = re.findall(r"(?<!\d)(\d+)\s*/\s*(\d+)(?!\d)", text)
    if len(counts) == 1:
        current, total = map(int, counts[0])
        if total == expected and current <= total:
            return current
    return None


@dataclass(frozen=True)
class Action:
    verb: str
    quest: int = 0
    subject: int = 0


def decide(route, state):
    pending = [q for q in route.quests if q.id not in state.completed]
    if not pending:
        return Action("done")
    quest = next((q for q in pending if q.id in state.active or
                  (q.level <= state.level and (not q.previous or q.previous in state.completed))), None)
    if quest is None:
        return Action("check_requirements")
    def act(verb, subject=0):
        return Action(verb, quest.id, subject)

    if (state.stalled or state.position is None or
            state.position[0] != route.points[quest.giver][0]):
        return act("stop_and_relocate")
    if quest.id not in state.active:
        destination, verb = quest.giver, "accept"
    else:
        if quest.kind == "kill":
            progress = state.kills.get(quest.id)
        elif quest.kind == "item":
            progress = state.inventory.get(quest.item)
        else:
            progress = 0
        if progress is None:
            return act("inspect_progress")
        if progress >= quest.count:
            destination, verb = quest.receiver, "turn_in"
        elif not quest.targets:
            return act("check_quest_item", quest.item)
        elif state.target in quest.targets:
            # Target observations represent a locally reachable unit.
            return act("loot" if state.corpse else "attack", state.target)
        else:
            destination = min(quest.targets, key=lambda n: math.dist(
                state.position[1:], route.points[n][1:]))
            verb = "select_target"

    point = route.points[destination]
    if state.position[0] != point[0]:
        return act("stop_and_relocate")
    if math.dist(state.position[1:], point[1:]) > 4:
        return act("move", destination)
    if verb == "turn_in" and quest.rewards and state.reward not in quest.rewards:
        return act("choose_reward", quest.rewards[0])
    return act(verb, destination)
