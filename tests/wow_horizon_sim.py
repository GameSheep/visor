"""Long virtual-clock test of the production quest scheduler, without a game executor."""

from collections import Counter
from dataclasses import replace
from random import Random

from tests.test_wow_ghost_recovery import clicked
from tests.test_wow_repair_camp import camp
from visor.games.wow_classic.clean_bot import HUNT_SPOTS, BotStep
from visor.games.wow_classic.lamp_state import CommandCell

SEEDS = (1373, 2767, 3461, 4789, 5813, 6903, 7341, 8101, 9087, 9973)
HOLDOUT = (12361, 15243, 16311, 17549, 19321, 21737)
FIELDS = {9: "scarlet", 69: "skeleton"}
DURATION = 4 * 3600


def simulate(seed, duration=DURATION):
    """Two recurring task types. Synthetic walking, combat, delivery and shop inventory."""
    rng = Random(seed)
    b, s, f = camp()
    mana = seed % 3 != 0
    stock = {"food": 6, "water": 6, "space": 8}
    tight = seed % 5 == 1
    silver = 2 if tight else 20
    key = 9
    left = {9: 8, 69: 8}
    counts = Counter()
    # Navigation and image recognition have separate regression suites.
    b._navigate_quest = lambda *args: BotStep("TRAVEL", "")
    busy_until = 0
    visit = arrive = delivery = None
    restock = None
    idle = 0
    next_repair = 1800
    mode = "travel"
    for t in range(2, duration + 1, 2):
        # Draw on every tick irrespective of agent choice.
        hit, food, water, drop, shop, coin, miss = [rng.random() for _ in range(7)]
        if restock and t >= restock[0]:
            for item in restock[1]:
                stock[item] += 5
            restock = None
        if delivery and t >= busy_until:
            counts["completed"] += 1
            left[delivery] = 8
            b.yields.best_remaining.pop((delivery, False), None)
            delivery = None
            silver += int(not tight or coin < 0.25)
        if t >= next_repair and not visit and not delivery and t >= busy_until:
            # Periodic mandatory maintenance is identical in the two worlds.
            next_repair += 1800
            visit = "scheduled"
            arrive = t + 36
        if stock["food"] == 0 or mana and stock["water"] == 0:
            counts["empty_seconds"] += 2
        if stock["space"] == 0:
            counts["full_seconds"] += 2
        field = FIELDS[key]
        x, y = HUNT_SPOTS[field][0]
        if visit and t >= arrive:
            x, y = 32.4, 66.22
        # A dangerous encounter closes one of the two work areas periodically.
        if t % 1200 == 240:
            exposed = "scarlet" if (t // 1200 + seed) % 2 else "skeleton"
            for point in HUNT_SPOTS[exposed]:
                b.yields.danger(s.zone_hash, point, t, s.level, True)
        state = replace(
            s,
            x=x,
            y=y,
            any_quest_complete=False,
            quest_count=2,
            quest_key=key,
            mission_code=12 if key == 9 else 11,
            objective_kill=key == 69,
            quest_remaining=left[key],
            alternate_key=78 - key,
            power_pct=100,
            uses_mana=mana,
            silver=silver,
            food_count=stock["food"],
            water_count=stock["water"],
            free_bag_slots=stock["space"],
            has_grey_trash=stock["space"] < 8,
            vendor_needed=stock["space"] <= 1,
            sample_seq=(t * 2) % 256,
            ready=True,
        )
        b.vision_events.clear()
        b.outcome_events.clear()
        b._observe_conditions(state, t)
        b.yields.observe(state, field, 0, mode, t, b.outcome_events)
        b._settle_switch(state, t)
        b._update_quest_plan(state, t)
        b._schedule_work(state, t)
        b.field_index = 0
        if visit:
            mode = "travel"
            counts["travel_seconds"] += 2
            if t < arrive:
                continue
            if visit == "planner":
                # Require the production merchant hover and matching right-click.
                view = b._fulfil_requirements(state, f, t, 1280, 960)
                if view and any(c.op == "mouse_move" for c in view.commands):
                    npc = replace(
                        state,
                        hover_friendly=True,
                        hover_npc=5,
                        sample_seq=(state.sample_seq + 1) % 256,
                    )
                    b._observe_conditions(npc, t + 0.25)
                    view = b._fulfil_requirements(npc, f, t + 0.25, 1280, 960)
                if not view or not any(
                    c.op == "mouse_click" and c.button == "right" for c in view.commands
                ):
                    counts["missed_visits"] += 1
                    visit = None
                    continue
                # The driver waits two seconds for auto-interact to open the panel.
                visit = "panel"
                continue
            panel = replace(
                state, service_panel=True, ready=False, sample_seq=(state.sample_seq + 2) % 256
            )
            result = b.step(panel, f, t + 1)
            if clicked(result, panel, CommandCell.LOOT_OR_DIALOG):
                counts["shops"] += 1
                items = []
                budget = min(25, silver // 4)
                for name in ("food", "water") if mana else ("food",):
                    if stock[name] < 5 and budget and shop > 0.18:
                        items.append(name)
                        budget -= 1
                        silver -= 1
                        counts["spent"] += 1
                if stock["space"] == 8 and not items:
                    counts["unchanged"] += 1
                stock["space"] = 8
                restock = t + 6, items
            else:
                counts["missed_visits"] += 1
            busy_until = t + 36
            mode = "travel"
            visit = None
            continue
        if t < busy_until:
            counts[mode + "_seconds"] += 2
            continue
        step = b._fulfil_requirements(state, f, t, 1280, 960)
        if step and b.quest_route and b.quest_route[-1].tag == "supply":
            visit = "planner"
            arrive = t + 36
            counts["planned"] += 1
            continue
        if not step:
            step = b._review_objective(state, t)
        if step and clicked(step, state, CommandCell.SWITCH_OBJECTIVE):
            counts["switches"] += 1
            if miss > 0.08:
                key = 78 - key
                busy_until = t + 28
                mode = "travel"
            continue
        if step:
            counts["waiting_seconds"] += 2
            continue
        mode = "work"
        # Empty stock requires slower passive regeneration. Combat still works.
        pace = 0.5 if not stock["food"] or mana and not stock["water"] else 1
        productive = (t // 720 + seed) % 2 == (key == 9)
        success = hit < pace * (0.105 if productive else 0.052) and (key != 9 or stock["space"] > 0)
        if success:
            counts["progress"] += 1
            left[key] -= 1
            silver += int(coin < (0.03 if tight else 0.25))
            idle = 0
            if not left[key]:
                delivery = key
                busy_until = t + 30
                mode = "delivery"
        else:
            idle += 2
            if idle >= 120:
                counts["stalled_seconds"] += 2
        for item, roll, rate in (
            ("food", food, 0.014),
            ("water", water, 0.018 if mana else 0),
            ("space", drop, 0.011),
        ):
            if roll < rate and stock[item]:
                stock[item] -= 1
    return dict(
        seed=seed,
        seconds=duration,
        mana=int(mana),
        tight=int(tight),
        silver_end=silver,
        **{
            k: counts[k]
            for k in (
                "completed",
                "progress",
                "empty_seconds",
                "full_seconds",
                "stalled_seconds",
                "travel_seconds",
                "waiting_seconds",
                "switches",
                "planned",
                "shops",
                "spent",
                "missed_visits",
                "unchanged",
            )
        },
    )


if __name__ == "__main__":
    import csv
    import sys

    import cv2

    def offline(event, args):
        if event == "socket.connect":
            raise RuntimeError("The virtual-clock replay must remain offline")

    sys.addaudithook(offline)
    cv2.setNumThreads(2)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    for i, seed in enumerate(SEEDS + HOLDOUT):
        row = simulate(seed)
        if i == 0:
            writer.writerow(["sample", "version", *row])
        writer.writerow(["development" if seed in SEEDS else "holdout", "current", *row.values()])
