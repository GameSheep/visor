"""Night Web: the minimap flickered 35 times in one tunnel on Dec 13."""
import math
from dataclasses import replace
from types import SimpleNamespace

from tests.test_wow_quest_plan import scenario, _draw_minimap_arrow
from visor.games.wow_classic import clean_bot
from visor.games.wow_classic.quest_navigation import SPIDER_TUNNEL, SpiderTrail
from visor.games.wow_classic.tirisfal_route import TIRISFAL_YARDS_PER_UNIT as SCALE


def finished():
    bot, snap, frame = scenario()
    return bot, replace(snap, x=25.3, y=59.98, turnin_code=5, quest_key=126,
                        mission_code=15, objective_kill=True, quest_remaining=1,
                        target_attackable=False, free_bag_slots=0), frame


def test_cave_restart_rejects_repeated_false_outdoor_signals(monkeypatch):
    bot,snap,frame = finished()
    indoor = SimpleNamespace(is_indoor=False, void_frac=.6)
    monkeypatch.setattr(clean_bot, "scan_indoor_minimap", lambda f: indoor)
    heading, held, now = 280, False, 1
    x,y = snap.x,snap.y
    events=[]
    for i in range(600):
        indoor.is_indoor = i%8 < 4
        _draw_minimap_arrow(frame, heading)
        step=bot.step(replace(snap,x=round(x,2),y=round(y,2)),frame,now)
        events.extend(bot.vision_events)
        assert bot.quest_route[-1].tag=="npc_arren"
        if bot.quest_route[0].tag=="spider_return":
            break
        assert bot.quest_route[0].tag in ("cave_path","cave_mouth")
        dt=.2
        for c in step.commands:
            if c.key=="W":
                held=c.op=="key_down"
            elif c.key in ("RIGHT","LEFT"):
                assert not held
                heading=(heading+(1 if c.key=="RIGHT" else -1)*180*c.hold_ms/1000)%360
                dt+=c.hold_ms/1000
        if held:
            x+=math.sin(math.radians(heading))*7*dt/SCALE[0]
            y-=math.cos(math.radians(heading))*7*dt/SCALE[1]
        now+=dt
    assert x>27.38 and abs(y-59.71)<.10
    assert sum(e["event"]=="cave_return_start" for e in events)==1
    assert sum(e["event"]=="cave_mouth_reached" for e in events)==1
    assert not any(e["event"].startswith("quest_exit") for e in events)


def test_return_uses_connected_trace_and_trims_side_trip():
    trail=SpiderTrail()
    for pos in reversed(SPIDER_TUNNEL):
        trail.observe(pos)
        if pos==(25.67,59.51):
            trail.observe((25.70,59.25))
            trail.observe(pos)
    source, gates=trail.route(SPIDER_TUNNEL[0])
    assert source=="trace" and all(g.y!=59.25 for g in gates)
    assert gates[0].x<25.1
    assert sum(g.tag=="cave_mouth" for g in gates)==1
    trail.observe((25.3,59.98))
    assert trail.route((25.3,59.98))[0]=="recorded"


def test_repeated_last_run_positions_do_not_restart_exit_or_recall_bad_route():
    bot,snap,frame=finished()
    bot.grid.exit_routes["wrong"]=dict(zone=32560,points=[[25.3,59.98],[25.1,59.66]])
    events=[]
    for i in range(20):
        bot.indoor_trail.inside=[(25.3,59.98)]
        bot.step(replace(snap,x=25.30 if i%2 else 25.37,y=59.94),frame,1+i*.25)
        events.extend(bot.vision_events)
        assert bot.quest_route[0].tag=="cave_path" and bot.quest_route[0].x>=25.30
    assert [e["event"] for e in events].count("cave_return_start")==1


def test_spider_turnin_outside_does_not_send_character_back_to_cave():
    bot,snap,frame=finished()
    bot.step(replace(snap,x=30.9,y=65.2),frame,1)
    assert [p.tag for p in bot.quest_route]==["npc_arren"]


def test_full_bags_resume_same_route_after_combat():
    bot,snap,frame=finished()
    bot.step(snap,frame,1)
    route = list(bot.quest_route)
    bot.was_in_combat=True
    step=bot.step(snap,frame,4)
    assert step.state!="LOOT" and not bot.loot_until
    assert bot.quest_route==route
    assert not any(e["event"]=="cave_return_start" for e in bot.vision_events)
