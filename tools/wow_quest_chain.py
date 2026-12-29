"""Offline Arren chain. Run with python -m tools.wow_quest_chain --scenario all --rounds 3."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from statistics import mean, median
import sys
import time
from types import SimpleNamespace

import cv2

from scripts.wow_bot import _emit_batch
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.experience_coach import WoWLLMCoach
from visor.games.wow_classic.lamp_state import decode_lamp_frame
from visor.games.wow_classic.quest_actions import QuestActions
from visor.games.wow_classic.virtual_world import ArrenQuestWorld


SCENARIOS = {
    "normal": (),
    "contest": ("contest",),
    "death": ("death",),
    "full": ("full",),
    "mixed": ("contest", "death", "full"),
}
DT = .3


class Timeline:
    def __init__(self):
        self.step_id = 0
        self.events = []
        self.delivered = set()
        self.recovery = {}
        self.sold = False

    def write(self, event, **data):
        if event == "action_outcome" and data["progress"] == "delivered":
            self.delivered.add(data["action_id"])
        if event == "action_outcome" and data["reason"] == "capacity" and data["effect"] == "confirmed":
            self.sold = True
        if event in ("quest_accepted", "objective_progress", "order_complete", "quest_chain_advanced"):
            self.events.append(dict(step=self.step_id, event=event, **data))

    def observe(self, snap):
        # Require actual observations of the hazard, its resolution and subsequent
        # progress on the original objective. A planned hazard alone proves nothing.
        for kind, seen in (("contest", snap.tapped_elsewhere), ("death", snap.player_dead),
                           ("full", snap.free_bag_slots == 0)):
            if seen and kind not in self.recovery:
                self.recovery[kind] = dict(start=self.step_id, key=snap.quest_key,
                                           remaining=snap.quest_remaining, target=snap.target_seq)
        for kind, item in self.recovery.items():
            if snap.player_ghost and kind == "death":
                item.setdefault("ghost", self.step_id)
            if snap.service_panel and kind == "full":
                item.setdefault("merchant", self.step_id)
            if (snap.player_dead or snap.player_ghost or item["key"] != snap.quest_key
                    or item["remaining"] != snap.quest_remaining):
                continue
            if ((kind == "contest" and not snap.tapped_elsewhere and snap.target_seq != item["target"])
                    or (kind == "death" and "ghost" in item and snap.hp_pct > 0)
                    or (kind == "full" and "merchant" in item and self.sold and snap.free_bag_slots)):
                item.setdefault("restored", self.step_id)

    def recovered(self, required):
        for item in self.recovery.values():
            if "restored" not in item:
                continue
            item["seconds"] = round((item["restored"] - item["start"]) * DT, 1)
            for event in self.events:
                if (event["event"] == "objective_progress" and event["action_id"]
                        and event["step"] > item["restored"] and event["objective"][1] == item["key"]
                        and event["from_remaining"] == item["remaining"]):
                    item["resumed"] = event["step"]
                    item["to_progress_s"] = round((event["step"] - item["start"]) * DT, 1)
                    break
        return set(required) <= self.recovery.keys() and all("resumed" in r for r in self.recovery.values())

    def verified(self, armbands):
        stages = []
        for row in self.events:
            event = row["event"]
            if event == "quest_accepted":
                stages.append(("accept", row["key"], row["remaining"]))
            elif event == "objective_progress" and row["action_id"]:
                stages.append(("progress", row["objective"][1], row["remaining"]))
            elif event == "order_complete" and row.get("action_id") in self.delivered:
                stages.append(("reward", row["code"]))
            elif event == "quest_chain_advanced" and row["handoff_action_id"] in self.delivered:
                stages.append(("next", row["delivery"], row["key"]))
        return stages == [
            ("accept", 9, armbands), *(("progress", 9, n) for n in reversed(range(armbands))),
            ("reward", 6),
            ("accept", 57, 1), ("next", 6, 57), ("progress", 57, 0), ("reward", 7),
        ]


def run_chain(*, seed=1, scenario="normal", armbands=12, drop_rate=.8, misses=0, max_steps=6000,
              degraded=False):
    """Pass only captured pixels to the policy. Audit against world truth afterwards."""
    started = time.perf_counter()
    required = SCENARIOS[scenario]
    world = ArrenQuestWorld(seed=seed, armbands=armbands, drop_rate=drop_rate, misses=misses,
                            contest_after=0 if "contest" in required else None,
                            force_death_at_kills=2 if "death" in required else None,
                            full_after=4 if "full" in required else None, camera_degrade=degraded)
    bot = CleanBot(None, mode="quest", vision_first=True, target_level=10,
                   coach=WoWLLMCoach(api_key="", base_url="", backlog_path=None))
    log = Timeline()
    actions = QuestActions(log, "simulation")
    clock = SimpleNamespace(monotonic=lambda: now + .01, sleep=lambda _: None)
    reason = "step_limit"
    step = None
    selections = set()
    for i in range(1, max_steps + 1):
        log.step_id = i
        now = 1 + i * DT
        frame = world.render_frame(now)
        snap = decode_lamp_frame(frame, robust=degraded)
        if not snap or not snap.v2_ready or snap.sample_seq is None:
            reason = "strip_missing"
            break
        step = bot.step(snap, frame, now)
        actions.observe(i, now, snap, bot.measured_heading)
        log.observe(snap)
        for outcome in bot.outcome_events:
            log.write(**outcome)
        if snap.target_is_quest and snap.target_suitable and snap.target_in_melee and not snap.tapped_elsewhere:
            selections.add(snap.quest_key)
        if snap.reward_seq == 2:
            reason = "second_reward"
            break
        _emit_batch(lambda cmd: world.apply_commands([cmd], snap, now),
                    log, step, frame, bot, actions, clock=clock)
        world.tick_physics(DT, now)

    milestones = [(kind, key, rem) for kind, key, rem in world.history
                  if kind != "kill" and not (kind == "loot" and not key)]
    expected = [("accept", 9, armbands), *(("loot", 9, n) for n in reversed(range(armbands))),
                ("deliver", 9, 6), ("accept", 57, 1), ("loot", 57, 0), ("deliver", 57, 7)]
    failures = []
    if reason != "second_reward":
        failures.append(reason)
    if not log.recovered(required):
        failures.append("recovery_unconfirmed")
    if not log.verified(armbands):
        failures.append("missing_receipt")
    if milestones != expected or selections != {9, 57}:
        failures.append("quest_sequence")
    if world.tapped_hits or world.report.unmarked_npc_clicks:
        failures.append("invalid_interaction")
    ticks = [0] + [e["step"] for e in log.events] + [log.step_id]
    return dict(passed=not failures, failures=failures, stop=reason, scenario=scenario, seed=seed,
                steps=log.step_id, seconds=round(log.step_id * DT, 1), wall_s=round(time.perf_counter()-started, 2),
                longest_gap_s=round(max(b - a for a, b in zip(ticks, ticks[1:])) * DT, 1),
                armbands=armbands, drop_rate=drop_rate, misses=misses, degraded=degraded,
                empty_rolls=sum(r >= drop_rate for r in world.rolls), rolls=world.rolls,
                kills=world.report.kills, unmarked_clicks=world.report.unmarked_npc_clicks,
                tapped_hits=world.tapped_hits, recovery=log.recovery, incidents=world.incidents,
                last_state=step.state if step else None, last_reason=step.reason if step else None,
                events=log.events, history=world.history)


def summarize(runs):
    done = [r for r in runs if r["passed"]]
    durations = sorted(r["seconds"] for r in done)
    rolls = sum(len(r["rolls"]) for r in runs)
    empty = sum(r["empty_rolls"] for r in runs)
    looted = sum(kind == "loot" and key == 9 for r in runs for kind, key, _ in r["history"])
    recovery = {}
    for kind in ("contest", "death", "full"):
        expected = [r for r in runs if kind in SCENARIOS[r["scenario"]]]
        if not expected:
            continue
        seen = [r["recovery"][kind] for r in expected if kind in r["recovery"]]
        resumed = [event for event in seen if "resumed" in event]
        recovery[kind] = dict(
            expected=len(expected), observed=len(seen), resumed=len(resumed),
            mean_restore_s=round(mean(e["seconds"] for e in resumed), 2) if resumed else None,
            mean_progress_s=round(mean(e["to_progress_s"] for e in resumed), 2) if resumed else None,
        )
    return dict(runs=len(runs), passed=len(done), success_pct=round(100*len(done)/len(runs), 1),
                mean_s=round(mean(durations), 1) if done else None,
                median_s=round(median(durations), 1) if done else None,
                p90_s=durations[math.ceil(.9*len(done))-1] if done else None,
                max_s=durations[-1] if done else None,
                recovery=recovery, kills=sum(r["kills"] for r in runs),
                rolls=rolls, empty_rolls=empty, armbands_looted=looted,
                armbands_unlooted=rolls-empty-looted,
                tapped_hits=sum(r["tapped_hits"] for r in runs),
                unmarked_clicks=sum(r["unmarked_clicks"] for r in runs),
                failures=dict(Counter(f for r in runs for f in r["failures"])))


def _run(options):
    cv2.setNumThreads(1)
    return run_chain(**options)


def benchmark(*, rounds, workers, scenario, seed, progress=False, **options):
    start = time.perf_counter()
    cases = list(SCENARIOS) if scenario == "all" else [scenario]
    jobs = [dict(options, scenario=case, seed=seed+i) for i in range(rounds) for case in cases]
    runs = []

    def collect(results):
        for row in results:
            runs.append(row)
            if progress:
                status = "ok" if row["passed"] else ",".join(row["failures"])
                print(f'{len(runs)}/{len(jobs)} {row["scenario"]} seed={row["seed"]} '
                      f'{status} {row["seconds"]}s {row["kills"]} kills', file=sys.stderr, flush=True)

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            collect(pool.map(_run, jobs))
    else:
        collect(map(_run, jobs))
    if len(runs) == 1:
        return runs[0]
    return dict(passed=all(r["passed"] for r in runs), wall_s=round(time.perf_counter()-start, 2),
                summary=summarize(runs), scenarios={case: summarize([r for r in runs if r["scenario"] == case])
                                                   for case in cases}, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--misses", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--drop-rate", type=float, default=.8)
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="normal")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--degraded", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.workers, args.max_steps) < 1 or not 0 <= args.drop_rate <= 1 or args.misses < 0:
        parser.error("invalid replay parameters")
    result = benchmark(**vars(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
