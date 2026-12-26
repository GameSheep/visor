"""Short, local vetoes on repeated actions, independent of recipe IDs."""
from dataclasses import dataclass, asdict
import json
import time

from .tirisfal_route import angle_diff_deg, dist_yards


def action_key(recipe, *, heading_deg: float | None = None):
    args = recipe.plan_args
    kind = recipe.plan_type
    if kind == "macro_keys":
        # Harmless duration jitter must not create another solution.
        args = [(key, round(ms/150)) for key,ms in args.get("keys",())]
    elif kind in ("set_objective","detour_xy"):
        if "x" in args and "y" in args:
            args = [round(args["x"],1),round(args["y"],1)]
            kind = "destination"
        else:
            rel_bucket = round(args.get("rel_deg",0)/15)
            dist_bucket = round(args.get("dist_yd",0)/5)
            if heading_deg is not None:
                world_bucket = round(((float(heading_deg) + float(args.get("rel_deg", 0))) % 360.0) / 30.0) % 12
                args = [world_bucket, dist_bucket]
            else:
                args = [rel_bucket, dist_bucket]
    elif kind == "click_world":
        args = [args.get("button"),round(args.get("fx",0),2),round(args.get("fy",0),2)]
    elif kind != "switch_band":
        args = None
    return json.dumps([recipe.anomaly_kind,kind,args],sort_keys=True)


@dataclass
class Failure:
    zone: int
    action: str
    x: float
    y: float
    count: int
    stamp: float
    bearing: float | None = None

    def matches(self,zone,action,pos,bearing):
        if self.zone != zone or self.action != action:
            return False
        if bearing is not None:
            if self.bearing is None or abs(angle_diff_deg(self.bearing,bearing))>30:
                return False
        radius = 1 if action.startswith("spot:") else (8 if bearing is not None else 14)
        return dist_yards(self.x, self.y, *pos, zone_hash=self.zone) <= radius

    def remaining(self,now):
        delay = (90,300,900,1800)[min(self.count,4)-1]
        return max(0,delay-(now-self.stamp))


class FailureMemory:
    def __init__(self,records=()):
        self.items = [Failure(**entry) for entry in records]
        self.prune()

    def prune(self):
        now=time.time()
        self.items=[f for f in self.items if 0<=now-f.stamp<3600 and f.count>0][-256:]

    def dump(self):
        self.prune()
        return [asdict(f) for f in self.items]

    def find(self,zone,action,pos,bearing=None):
        now=time.time()
        return next((f for f in reversed(self.items)
                     if 0<=now-f.stamp<3600 and f.matches(zone,action,pos,bearing)),None)

    def blocked(self,zone,action,pos,bearing=None,*,minimum=1):
        f=self.find(zone,action,pos,bearing)
        return f if f and f.count>=minimum and f.remaining(time.time())>0 else None

    def settle(self,zone,action,pos,success,bearing=None):
        self.prune()
        f=self.find(zone,action,pos,bearing)
        if f:
            self.items.remove(f)
        if not success:
            f=Failure(zone,action,*pos,(f.count if f else 0)+1,time.time(),bearing)
            self.items.append(f)
        return f
