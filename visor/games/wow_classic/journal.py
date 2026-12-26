"""Append measured fight cycles; compare only records with matching visible conditions."""

import json
from dataclasses import asdict

from .combat import FightRecord, TacticComparator


def progress(snapshot):
    return {
        (q.title, i, o.total): (o.current, o.kind)
        for q in snapshot.quest_bag.quests
        for i, o in enumerate(q.objectives)
        if o.current is not None
    }


class FightJournal:
    def __init__(self, output, strategy):
        self.output = output
        self.strategy = strategy
        self.started = None

    def observe(self, snap, decision):
        st = snap.self_state
        if snap.ui.screen_mode in ("unknown", "loading", "disconnected"):
            self.started = None
            return
        nearby = sum(
            u.kind in ("enemy", "patrol", "floating_enemy")
            for u in snap.surroundings.nearby_units
        )
        if self.started is None:
            if not (
                decision.phase == "pull" and decision.command or st.in_combat is True
            ):
                return
            self.started = snap.now
            self.name = snap.target.name
            if (
                not self.name
                or st.class_name == "unknown"
                or st.level is None
                or snap.target.level is None
            ):
                self.started = None
                return
            self.bucket = "|".join(
                map(
                    str,
                    (
                        st.class_name,
                        st.level,
                        self.name,
                        snap.target.level,
                        snap.target.classification,
                        nearby,
                        st.stance_or_form,
                    ),
                )
            )
            self.initial = progress(snap)
            self.supplies = dict(snap.capabilities.consumables)
            self.adds = 0
            self.measured_adds = True
            self.kill = self.retreat = self.engaged = False
        self.engaged |= st.in_combat is True
        if not self.engaged and snap.now - self.started > 12:
            self.started = None
            return
        self.kill |= (
            self.engaged
            and bool(self.name)
            and self.name == snap.target.name
            and snap.target.alive is False
        )
        self.retreat |= decision.reason in ("retreat", "stop_evade")
        if st.in_combat:
            count = snap.client_meta.get("engaged_count")
            self.measured_adds &= count is not None
            if count is not None:
                self.adds = max(self.adds, count - 1)
        died = st.posture in ("dead", "ghost")
        if not died and (
            not self.engaged
            or st.in_combat is not False
            or decision.phase in ("loot", "rest", "combat")
            or not snap.ui.hud_visible
        ):
            return
        after = progress(snap)
        delta = {
            k: max(0, after[k][0] - v[0]) for k, v in self.initial.items() if k in after
        }
        used = sum(
            max(0, old - snap.capabilities.consumables[k])
            for k, old in self.supplies.items()
            if old is not None and snap.capabilities.consumables.get(k) is not None
        )
        row = FightRecord(
            self.strategy,
            self.bucket,
            snap.now - self.started,
            sum(delta.values()),
            int(self.kill),
            sum(d for k, d in delta.items() if after[k][1] == "collect_drop"),
            self.adds,
            self.retreat,
            died,
            used,
        )
        values = asdict(row)
        if not self.measured_adds:
            values["extra_adds"] = None
        if not any(
            v is not None and snap.capabilities.consumables.get(k) is not None
            for k, v in self.supplies.items()
        ):
            values["consumables_used"] = None
        self.output.write(json.dumps(values, ensure_ascii=False) + "\n")
        self.output.flush()
        self.started = None


def compare_file(path):
    comparator = TacticComparator()
    incomplete = {}
    with path.open(encoding="utf-8") as rows:
        for row in rows:
            if row.strip():
                fields = json.loads(row)
                if (
                    fields.get("extra_adds") is None
                    or fields.get("consumables_used") is None
                ):
                    bucket = fields["bucket_key"]
                    incomplete[bucket] = incomplete.get(bucket, 0) + 1
                else:
                    comparator.record(FightRecord(**fields))
    reports = {}
    for bucket in sorted({r.bucket_key for r in comparator.records} | set(incomplete)):
        report = comparator.compare(bucket)
        groups = report["strategies"].values()
        report["incomplete_fights"] = incomplete.get(bucket, 0)
        if len(groups) < 2 or any(g["fights"] < 2 or not g["kills"] for g in groups):
            report.update(
                winner="", verdict="等待至少两种打法各有多场记录及可核对的击杀"
            )
        reports[bucket] = report
    return reports
