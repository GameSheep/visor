"""Online estimates for hunting locations. No map occupancy changes here."""
from collections import Counter, deque
from dataclasses import asdict, dataclass
import json
import time
from math import isfinite

from .tirisfal_route import dist_yards


# The title key and the receipt code are different namespaces.
DELIVERY = {69:3,24:4,106:5,13:5,9:6,57:7,126:9,19:9}


@dataclass
class Sample:
    seconds: float = 0
    xp: float = 0
    progress: float = 0
    fights: float = 0
    loss: float = 0
    duration: float = 0
    deaths: float = 0

    @property
    def work_rate(self):
        # One observed objective step is a proxy, not a fabricated XP reward.
        return (2 + self.xp + 2*self.progress) / (60 + self.seconds + self.deaths*80)

    def decay(self):
        for name in vars(self):
            setattr(self, name, getattr(self, name) * .75)


class FieldYield:
    def __init__(self):
        self.samples = {}
        self.dangers = deque(maxlen=48)
        self.coverage = {}
        self.vacant = {}
        self.returns = {}
        self.last = self.fight = self.last_xp = self.objective = None
        self.clock = self.progress_at = self.longest = self.next_report = 0.
        self.totals = Counter()
        self.switch_after = 0.
        self.pending = None
        self.bundles = {}
        self.objective_at = 0.
        self.forward = None
        self.last_view = None
        self.next_rotation = 0.
        self.dry_kills = 0
        self.continuous = False
        self.last_delivery = None
        self.active_leg = None
        self.best_remaining = {}

    def load(self, path, *, now=None, wall=None):
        if not path.is_file():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        now = time.monotonic() if now is None else now
        wall = time.time() if wall is None else wall
        dangers = data.pop("_deaths", [])
        restored = {}
        for key, values in data.items():
            sample = Sample(**values)
            if all(isinstance(v,(int,float)) and isfinite(v) and 0 <= v < 1e6
                   for v in vars(sample).values()):
                sample.decay()
                restored[key] = sample
        for zone,x,y,stamp,level in dangers:
            age = wall-stamp
            if 0 <= age < 1800 and 0 <= x <= 100 and 0 <= y <= 100 and 0 < level <= 255:
                self.danger(zone,(x,y),now-age,level,True)
        self.samples.update(restored)

    def save(self, path, *, now=None, wall=None):
        now = time.monotonic() if now is None else now
        wall = time.time() if wall is None else wall
        if self.samples or self.dangers or path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            data = {k:asdict(s) for k,s in self.samples.items()}
            data["_deaths"] = [[z,*p,wall-(now-at),lv] for z,p,at,lv,fatal in self.dangers
                               if fatal and 0 <= now-at < 1800]
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(path)

    def interrupt(self):
        self.last = self.fight = self.last_xp = None
        self.continuous = False
        self.active_leg = None
        self.vacant.clear()
        self.forward = self.last_view = None

    def movement(self,snap,walking,turning,slipping,now,events):
        # A failed displacement is not evidence that the whole cell is blocked.
        reason = ("panel" if snap.dialog_open or snap.service_panel or snap.inventory_panel else
                  "not_ready" if not snap.ready else "turn" if turning else
                  "slip" if slipping else "combat" if snap.combat else
                  "unknown_position" if not snap.has_coords else None)
        if not walking or reason or snap.player_dead or snap.player_ghost:
            if self.forward and walking and reason:
                self.totals["interrupted_"+reason] += 1
            self.forward = None
            return
        pos = snap.x,snap.y
        if self.forward:
            at,zone,origin = self.forward
            if zone==snap.zone_hash and 0<=now-at<.85:
                return
            if zone==snap.zone_hash and .85<=now-at<=2:
                moved = dist_yards(*origin,*pos)
                self.totals["walk_windows"] += 1
                if moved<.7:
                    self.totals["no_motion"] += 1
                    events.append(dict(event="unconfirmed_walk",elapsed=round(now-at,2),
                                       pos=pos,moved=round(moved,2)))
        self.forward=now,snap.zone_hash,pos

    @staticmethod
    def key(snap, field, index):
        return f"{snap.zone_hash}/{snap.level}/{field}/{index}"

    def danger(self, zone, pos, now, level, fatal=False):
        self.dangers.append((zone, pos, now, level, fatal))

    def risk(self, zone, pos, now, level):
        score = 0.
        for z, p, at, lv, fatal in self.dangers:
            ttl = 1800 if fatal else 45
            if z != zone or now-at >= ttl or now < at:
                continue
            distance = dist_yards(*pos,*p)
            score += max(0,1-distance/(55 if fatal else 14)) * (1-(now-at)/ttl) * (
                (1 if level <= lv else .25) if fatal else .8)
        return score

    def bind_leg(self,snap,field,index):
        """Bind the time and outcome of the next interval to the chosen leg."""
        self.active_leg = None
        if (field and index is not None and snap.v2_ready and snap.has_coords
                and not (snap.player_dead or snap.player_ghost)):
            key = self.key(snap,field,index)
            self.samples.setdefault(key,Sample())
            self.active_leg = (snap.zone_hash,field,index,key)
        if self.last:
            self.last = self.last[0], self.active_leg[3] if self.active_leg else None

    def observe(self, snap, field, index, state, now, events, *, task_live=True):
        alive = snap.v2_ready and not (snap.player_dead or snap.player_ghost)
        key = self.key(snap,field,index) if field and index is not None and alive else None
        if self.active_leg:
            key = (self.active_leg[3] if alive and snap.has_coords and
                   self.active_leg[:3]==(snap.zone_hash,field,index) else None)
            self.active_leg = None
        sample = self.samples.setdefault(key,Sample()) if key else None
        if self.last is not None:
            at, previous = self.last
            dt = now-at
            if 0 < dt <= 3:
                self.clock += dt
                self.totals[state] += dt
                if previous:
                    prior = self.samples[previous]
                    prior.seconds += dt
                    if prior.seconds > 1200:
                        prior.decay()
            elif dt > 3:
                self.interrupt()
        self.last = now,key
        if not alive:
            self.fight = self.last_xp = None
            self.continuous = False
            self.active_leg = None
            return
        xp = snap.level * 100 + snap.xp_pct
        gain = xp-self.last_xp if self.last_xp is not None else 0
        self.last_xp = max(xp, self.last_xp or xp)
        reward = any(e["event"]=="quest_reward" for e in events)
        kills = sum(e["count"] for e in events if e["event"]=="combat_xp_kill")
        self.totals["kills"] += kills
        self.dry_kills += kills
        self.totals["rewards"] += int(reward)
        if 0 < gain <= 100:
            self.totals["bars"] += gain
            if sample and not reward:
                sample.xp += gain
        # Combat still contributes XP and cost. Only a verified task frame
        # can settle the objective of the interrupted leg.
        reduced = task_live and self._settle_objective(snap,key,events)
        self.longest = max(self.longest,self.clock-self.progress_at)
        if reduced or reward or 0 < gain <= 100:
            self.progress_at = self.clock
        if snap.combat and sample and not self.fight:
            self.fight = (key,now,snap.hp_pct)
        if self.fight and not snap.combat:
            start,at,hp = self.fight
            if start == key and now-at <= 120 and (kills or gain>0 or snap.target_dead):
                sample.fights += 1
                sample.loss += max(0,hp-snap.hp_pct)
                sample.duration += now-at
            self.fight = None
        if self.clock >= self.next_report and self.clock >= 30:
            self.next_report = self.clock+30
            factor = 3600/self.clock
            events.append(dict(event="level_efficiency", observed_s=round(self.clock),
                level_pct_per_hour=round(self.totals["bars"]*factor,1),
                kills_per_hour=round(self.totals["kills"]*factor,1),
                rewards_per_hour=round(self.totals["rewards"]*factor,1),
                scan_s=round(self.totals["SCAN"]), corpse_s=round(self.totals["CORPSE_RUN"]),
                walk_windows=self.totals["walk_windows"],no_motion=self.totals["no_motion"],
                repeated_views=self.totals["repeated"],views=self.totals["views"],
                interrupted={k:v for k,v in self.totals.items() if k.startswith("interrupted_")},
                longest_stall_s=round(self.longest), stalled_s=round(self.clock-self.progress_at)))

    def _settle_objective(self,snap,key,events):
        # A completed quest can disappear from the tracked row on the exact
        # frame its hand-in code arrives. Settle the prior leg before replanning.
        old = self.objective
        delivery = getattr(snap,"turnin_code",None)
        complete = bool(old and self.best_remaining.get(old[:2],old[2])>0
                        and delivery and delivery != self.last_delivery
                        and DELIVERY.get(old[0]) == delivery)
        current = None
        if snap.quest_key and snap.quest_remaining is not None:
            current = (snap.quest_key, bool(snap.objective_stage2), snap.quest_remaining)
        same = bool(current and old and old[:2] == current[:2])
        improved = same and current[2] < self.best_remaining.get(old[:2],old[2])
        if complete or improved:
            if self.continuous and key:
                self.samples[key].progress += 1
                events.append(dict(event="field_credit",spot=key,quest=old[0],
                                   remaining=0 if complete else current[2]))
            self.objective_at = self.clock
            self.dry_kills = 0
        if complete:
            self.best_remaining[old[:2]] = 0
            self.objective = None
        if current:
            if not same:
                self.objective_at = self.clock
                self.dry_kills = 0
            self.best_remaining[current[:2]] = min(current[2],self.best_remaining.get(current[:2],current[2]))
            self.objective = current
        if delivery is not None:
            self.last_delivery = delivery
        self.continuous = current is not None
        return complete or improved

    def view(self,key,heading,visible,now):
        if heading is None:
            return
        sector = round(heading/45)%8
        if self.last_view != (key,sector):
            self.totals["views"] += 1
            if now-self.coverage.get((key,sector),-1e9)<self.returns.get(key,30):
                self.totals["repeated"] += 1
            self.last_view = key,sector
        self.coverage[key,sector] = now
        # A reappearance bounds visibility, not the actual respawn timer.
        if visible:
            start = self.vacant.pop((key,sector),None)
            if start is not None and 5 <= now-start <= 180:
                self.returns[key] = .7*self.returns.get(key,now-start)+.3*(now-start)
        else:
            self.vacant.setdefault((key,sector),now)
            if now-self.vacant[key,sector] > 180:
                self.vacant[key,sector] = now

    def score(self,snap,field,index,pos,now):
        key = self.key(snap,field,index)
        stats = self.samples.get(key,Sample())
        risk = self.risk(snap.zone_hash,pos,now,snap.level)
        travel = dist_yards(snap.x,snap.y,*pos)/7
        recent = sum(now-self.coverage.get((key,i),-1e9)<self.returns.get(key,30) for i in range(8))
        return stats.work_rate/(1+travel/30+2*risk+recent*.25)

    def choose(self,snap,field,spots,candidates,now):
        return max(candidates,key=lambda i:self.score(snap,field,i,spots[i],now),default=None)
