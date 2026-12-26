"""Shared decisions for live quest control and evidence-only log replay."""
from dataclasses import dataclass
from .tirisfal_route import dist_yards


HUNT_KEYS = {9:"scarlet",57:"messenger",69:"skeleton",126:"fipps",19:"fipps",
             106:"young_spider",13:"young_spider"}


@dataclass(frozen=True)
class Ranking:
    scores: dict
    excluded: dict

    @property
    def best(self):
        return max(self.scores,key=self.scores.get,default=None)

    @property
    def value(self):
        return max(self.scores.values(),default=0.)


def rank(plan,snap,field,spots,now,blocked=(),dense=None):
    """Eligibility precedes scoring, even when comparing two different quests."""
    cooling = {spot for spot,_,until in blocked if until>now}
    scores,excluded = {},{}
    for i,point in enumerate(spots):
        if point in cooling:
            excluded[i] = "cooldown"
        elif dense and dense.get(i,0)>now:
            excluded[i] = "pack"
        else:
            scores[i] = plan.score(snap,field,i,point,now)
    return Ranking(scores,excluded)


@dataclass(frozen=True)
class Rotation:
    reason: str
    index: int | None = None


@dataclass(frozen=True)
class RotationEvidence:
    field: str
    index: int | None
    kills: int
    stalled: float
    cooldown: float
    target: bool
    observable: bool
    distances: list
    risks: list
    scores: list
    busy: str | None

    @classmethod
    def capture(cls,plan,snap,field,spots,index,now,ranking,busy):
        pos = (snap.x,snap.y)
        return cls(field,index,plan.dry_kills,plan.clock-plan.objective_at,
                   plan.next_rotation-now,bool(snap.combat or snap.target_on_me or snap.has_live_hostile_target),
                   bool(snap.quest_remaining and snap.has_coords),
                   [dist_yards(*pos,*p) for p in spots] if snap.has_coords else [],
                   [plan.risk(snap.zone_hash,p,now,snap.level) for p in spots],
                   [ranking.scores.get(i) for i in range(len(spots))],busy)

    def decide(self):
        if self.kills<3 or self.stalled<90 or self.cooldown>0:
            return Rotation("not_due")
        if self.target:
            return Rotation("target")
        if not self.observable:
            return Rotation("missing_objective_or_position")
        if not self.distances:
            return Rotation("unknown_field")
        if min(self.distances)>30 or (self.index is not None and self.distances[self.index]>30):
            return Rotation("outside_field")
        if self.busy:
            return Rotation(self.busy)
        if self.index is None:
            return Rotation("unknown_spot")
        eligible = [i for i,score in enumerate(self.scores)
                    if i!=self.index and score is not None and self.risks[i]<1.4]
        if not eligible:
            return Rotation("no_safe_alternative")
        return Rotation("rotate",max(eligible,key=self.scores.__getitem__))
