"""Run a deterministic offline exercise using ClassicDB spawn anchors."""
import argparse
import math
from collections import Counter

from .planner import Observation, Route, decide


def exercise(name, *, faults=True, trace=False):
    route = Route.load(name)
    quests = {q.id: q for q in route.quests}
    state = Observation(route.points[route.quests[0].giver])
    counts = Counter()
    stalled_once = wrong_once = empty_once = False
    for step in range(1000):
        action = decide(route, state)
        verb = action.verb
        counts[verb] += 1
        if trace:
            print(step, action)
        if verb == "done":
            return state, counts
        q = quests[action.quest]
        if verb == "move":
            goal = route.points[action.subject]
            old = state.position
            if faults and not stalled_once:
                stalled_once = True
            else:
                delta = math.dist(old[1:], goal[1:])
                ratio = min(1.0, 30 / delta)
                state.position = (goal[0], *(a + (b-a)*ratio for a,b in zip(old[1:], goal[1:])))
            state.stalled = math.dist(old[1:], state.position[1:]) < 0.1
            state.target = None
            state.corpse = False
        elif verb == "stop_and_relocate":
            # The fixture supplies a fresh position fix after releasing movement.
            state.stalled = False
        elif verb == "accept":
            state.active.add(q.id)
            state.kills[q.id] = 0
            if q.item:
                state.inventory.setdefault(q.item, 0)
            if q.id == 54:
                state.inventory[745] = 1  # Documents supplied on acceptance.
        elif verb == "select_target":
            if faults and not wrong_once:
                state.target = -1
                wrong_once = True
            else:
                state.target = action.subject
        elif verb == "attack":
            if state.target not in q.targets or state.corpse:
                raise RuntimeError("Invalid combat target")
            state.corpse = True
            if q.kind == "kill":
                state.kills[q.id] += 1
        elif verb == "loot":
            if q.item and (empty_once or not faults):
                state.inventory[q.item] += 1
            elif q.item:
                empty_once = True
            state.target = None
            state.corpse = False
        elif verb == "choose_reward":
            state.reward = action.subject
        elif verb == "turn_in":
            if q.item:
                state.inventory[q.item] -= q.count
            state.active.remove(q.id)
            state.completed.add(q.id)
            state.reward = state.target = None
            state.corpse = False
        else:
            raise RuntimeError(f"Replay blocked: {action}")
    raise RuntimeError("Replay exceeded 1000 steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zone", choices=["northshire", "valley"])
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    state, counts = exercise(args.zone, trace=args.trace)
    print(f"{args.zone}: completed {sorted(state.completed)}")
    print(dict(counts))
