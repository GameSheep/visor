"""Paired stress runs. Only observations and elapsed time reach the planner."""

import csv
import sys
from collections import Counter
from dataclasses import replace
from random import Random

from tests.wow_economy_shop import ADDON, merchant
from tests.wow_horizon_sim import (
    FIELDS,
    HUNT_SPOTS,
    BotStep,
    CommandCell,
    camp,
    clicked,
)

DEV = (41041, 41052, 42062, 42073, 43082, 43095)
HOLDOUT = (
    656496,
    374104,
    517232,
    628749,
    688978,
    383483,
    993745,
    234506,
    246771,
    117497,
    794346,
    800323,
    758805,
    165982,
    163967,
    874368,
    387716,
    88072,
)
HOURS = 12


def simulate(seed, duration=3600 * HOURS, addon=ADDON):
    rng = Random(seed)
    trade = merchant(addon)
    b, s, f = camp()
    b._navigate_quest = lambda *a: BotStep("TRAVEL", "")
    poor, mana = seed % 3 != 0, seed % 4 != 0
    severe = seed % 3 == 2
    balance = initial = rng.randrange(115, 390) if poor else 1800
    sale = rng.randint(9, 16) if poor else rng.randint(13, 22)
    food, water, grey, bill = 2, 2, 0, 0
    key, left = 9, {9: 8, 69: 8}
    counts = Counter()
    mode, visit = "work", None
    route_kind = None
    until = arrive = idle = leg = 0
    next_wave = 3200
    wave = 0
    train_at = 3600
    delivery = None
    locked = 0
    for t in range(2, duration + 1, 2):
        # Travel, availability, competition, attacks and drops use the same
        # calendar in both arms. Never draw random numbers inside an action.
        hit, eat, drink, loot, coin, miss = [rng.random() for _ in range(6)]
        if t == 2 or t % 900 == 0:
            travel = rng.choice((26, 34, 40, 52, 68, 86, 108) if severe else (24, 32, 36, 48, 62))
            fp, wp = rng.choice((48, 70, 100, 130)), rng.choice((45, 60, 95, 120))
            outage = rng.random()
            if outage < (0.35 if severe else 0.18):
                fp = 0
            if 0.12 < outage < (0.5 if severe else 0.28):
                wp = 0
            busy = rng.choice((9, 69))
        if t >= next_wave:
            wave = 3 if severe else 2
            next_wave += 10800
        if delivery and t >= until:
            left[delivery] = 8
            b.yields.best_remaining.pop((delivery, False), None)
            delivery = None
            counts["completed"] += 1
            reward = (24 if severe else 36) if poor else 115
            balance += reward
            counts["earn"] += reward
        if not food or (mana and not water):
            counts["empty_s"] += 2
        if grey == 8:
            counts["full_s"] += 2
        if balance < 400:
            counts["poor_s"] += 2
        field = FIELDS[key]
        x, y = HUNT_SPOTS[field][0]
        if visit and t >= arrive:
            x, y = 32.4, 66.22
        dead = mode == "dead" and t < until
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
            silver=min(127, balance // 100),
            food_count=food,
            water_count=water,
            free_bag_slots=8 - grey,
            has_grey_trash=grey > 0,
            vendor_needed=grey >= 7 or bill >= 155,
            low_durability=bill >= 155,
            player_dead=dead,
            sample_seq=(t * 2) % 256,
            ready=not dead,
        )
        b.vision_events.clear()
        b.outcome_events.clear()
        # Match the non-panel branch in CleanBot.step between two shops.
        if not visit or t < arrive or visit == "planner":
            b.effects["close_panel"].observe(None, b.vision_events, "close_panel")
        b._observe_conditions(state, t)
        b.yields.observe(state, field, 0, mode, t, b.outcome_events)
        b._settle_switch(state, t)
        if dead:
            counts["dead_s"] += 2
            continue
        b._update_quest_plan(state, t)
        b._schedule_work(state, t)
        b.field_index = 0
        if visit:
            mode = "travel"
            if t < arrive:
                counts["travel_s"] += 2
                counts[route_kind] += 2
                continue
            if visit == "planner":
                view = b._fulfil_requirements(state, f, t, 1280, 960)
                if view and any(c.op == "mouse_move" for c in view.commands):
                    npc = replace(
                        state, hover_friendly=True, hover_npc=5, sample_seq=state.sample_seq + 1
                    )
                    b._observe_conditions(npc, t + 0.25)
                    view = b._fulfil_requirements(npc, f, t + 0.25, 1280, 960)
                if view and any(
                    c.op == "mouse_click" and c.button == "right" for c in view.commands
                ):
                    visit = "shop"
                    continue
                counts["missed"] += 1
                visit = None
                until = t + leg + 2
                continue
            quote = 4 if not bill else (2 if bill <= balance else 3)
            panel = replace(
                state,
                service_panel=True,
                ready=False,
                trainer_open=visit == "train",
                repair_state=0 if visit == "train" else quote,
                sample_seq=state.sample_seq + 2,
            )
            action = b.step(panel, f, t + 1)
            cell = CommandCell.REPAIR if visit == "repair" else CommandCell.LOOT_OR_DIALOG
            if clicked(action, panel, cell):
                before = (food, water, grey, bill)
                balance, bill, grey, food, water, bought, fixed, learned, sold = trade(
                    visit, balance, bill, grey, sale, food, water, mana, fp, wp, 150
                )
                counts["supplies"] += bought
                counts["repair"] += fixed
                counts["skills"] += learned
                counts["sales"] += sold
                if visit == "shop":
                    counts["shops"] += 1
                    counts["unchanged"] += before == (food, water, grey, bill)
                if visit == "repair":
                    counts["rescues"] += int(quote == 3 and bill <= balance)
                    continue
            elif visit == "repair" and b.repair_active:
                if quote == 3:
                    locked += 2
                    if locked >= 30:
                        # No off-screen income, debts or automatic bailouts.
                        counts["locked_s"] = duration - t + locked
                        break
                continue
            elif visit == "shop":
                counts["missed"] += 1
            until = t + leg + 2
            visit = None
            locked = 0
            continue
        if t < until:
            counts[mode + "_s"] += 2
            if mode == "travel":
                counts[route_kind] += 2
            continue
        if state.low_durability or t >= train_at:
            if state.low_durability:
                visit = "repair"
            else:
                visit = "train"
                train_at += 3600
            leg = travel if visit == "repair" else 0
            route_kind = "repair_s"
            counts[route_kind] += 2 if leg else 0
            counts["travel_s"] += 2 if leg else 0
            arrive = t + leg
            continue
        step = b._fulfil_requirements(state, f, t, 1280, 960)
        if step and b.quest_route and b.quest_route[-1].tag == "supply":
            visit = "planner"
            leg = travel
            route_kind = "shop_s"
            counts[route_kind] += 2
            counts["travel_s"] += 2
            arrive = t + leg
            counts["trips"] += 1
            continue
        if not step:
            step = b._review_objective(state, t)
        if step and clicked(step, state, CommandCell.SWITCH_OBJECTIVE):
            counts["switches"] += 1
            if miss > 0.08:
                key = 78 - key
                until = t + travel
                route_kind = "switch_s"
                counts[route_kind] += 2
                counts["travel_s"] += 2
                mode = "travel"
            continue
        if step:
            counts["wait_s"] += 2
            continue
        if wave:
            wave -= 1
            counts["deaths"] += 1
            counts["dead_s"] += 2
            bill += 48
            b.yields.danger(s.zone_hash, (x, y), t, s.level, True)
            until = t + 60
            mode = "dead"
            continue
        mode = "work"
        pace = (0.65 if not food else 1) * (0.65 if mana and not water else 1)
        # A depleted field can temporarily vanish. The planner sees only the lack of progress.
        rate = (0.0 if severe and t % 900 < 360 else 0.035) if key == busy else 0.102
        skill_factor = 1 + min(0.15, counts["skills"] // 150 * 0.015)
        if hit < pace * rate * skill_factor and (key != 9 or grey < 8):
            idle = 0
            counts["progress"] += 1
            left[key] -= 1
            bill += 1
            if coin < (0.08 if poor else 0.32):
                balance += 22
                counts["earn"] += 22
            if not left[key]:
                delivery = key
                until = t + 30
                mode = "delivery"
        else:
            idle += 2
            if idle >= 120:
                counts["stalled_s"] += 2
        food -= int(food > 0 and eat < 0.014)
        water -= int(water > 0 and mana and drink < 0.018)
        grey += int(grey < 8 and loot < 0.011)
    assert counts["travel_s"] == counts["shop_s"] + counts["switch_s"] + counts["repair_s"]
    assert initial + counts["sales"] + counts["earn"] == balance + sum(
        counts[k] for k in ("supplies", "repair", "skills")
    )
    return dict(
        seed=seed,
        seconds=duration,
        poor=int(poor),
        severe=int(severe),
        mana=int(mana),
        initial=initial,
        end=balance,
        due=bill,
        **{
            k: counts[k]
            for k in (
                "completed",
                "progress",
                "trips",
                "shops",
                "missed",
                "unchanged",
                "switches",
                "earn",
                "sales",
                "supplies",
                "repair",
                "skills",
                "deaths",
                "rescues",
                "travel_s",
                "shop_s",
                "switch_s",
                "repair_s",
                "empty_s",
                "full_s",
                "poor_s",
                "wait_s",
                "dead_s",
                "stalled_s",
                "locked_s",
            )
        },
    )


if __name__ == "__main__":
    import cv2

    def offline(event, args):
        if event == "socket.connect":
            raise RuntimeError("offline only")

    sys.addaudithook(offline)
    cv2.setNumThreads(2)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    for i, seed in enumerate(DEV + HOLDOUT):
        row = simulate(seed)
        if not i:
            writer.writerow(["sample", "version", *row])
        writer.writerow(["development" if seed in DEV else "holdout", "current", *row.values()])
