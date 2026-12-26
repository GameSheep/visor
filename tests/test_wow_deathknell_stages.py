"""Regression: 10:02:34, completed Scavenging, mixed objective and slay log."""
from dataclasses import replace

from tests.test_wow_quest_plan import scenario
from visor.games.wow_classic import clean_bot
from scripts.wow_bot import _hold_quest_fields


def mixed_log():
    bot, snap, frame = scenario()
    return bot, replace(snap, x=31.67, y=65.59, quest_count=3, quest_key=126, quest_remaining=1,
                        quest_incomplete=2, quest_kill_pending=True, objective_kill=False,
                        any_quest_complete=True, target_attackable=False), frame


def test_after_saltain_do_not_explore_southern_cemetery():
    bot, snap, frame = mixed_log()
    bot.step(replace(snap, turnin_code=4, mission_code=13), frame, 1)
    for t in (2, 3, 4):
        result = bot.step(snap, frame, t)
    assert bot.field_type == "fipps" and bot.quest_phase == "kill"
    assert result.state.startswith("QUEST")
    dest = bot.quest_route[-1]
    assert dest.tag == "field_fipps" and dest.x > 36 and dest.y < 62
    assert not bot.visual_objective


def test_return_from_actual_stop_location_via_northbound_passage():
    bot, snap, frame = mixed_log()
    bot.step(replace(snap, x=30.04, y=72.09), frame, 1)
    assert bot.quest_route[0].tag == "south_approach"
    assert all(w.y < 68 for w in bot.quest_route)
    assert bot.quest_route[-1].tag == "field_fipps"


def test_remains_switch_to_grave_then_elreth(monkeypatch):
    bot, snap, frame = mixed_log()
    bot.step(replace(snap, objective_kill=True), frame, 1)
    assert bot.field_type == "fipps"
    snap = replace(snap, objective_stage2=True)
    bot.step(snap, frame, 2)
    assert bot.field_type == "grave" and bot.quest_route[-1].tag == "field_grave"
    monkeypatch.setattr(clean_bot, "read_minimap_facing", lambda f: 270.)
    snap = replace(snap, x=31.32, y=65.10)
    probe = bot.step(snap, frame, 3)
    assert probe.commands[-1].op == "mouse_move"
    click = bot.step(replace(snap, object_needed=True), frame, 3.3)
    assert any(c.op == "mouse_click" for c in click.commands)
    assert not bot.step(snap, frame, 4).commands
    bot.step(replace(snap, turnin_code=9, mission_code=13), frame, 5)
    assert bot.quest_phase == "turnin" and bot.last_diag["plan"]["receiver"] == "npc_elreth"
    assert not bot.grid.box_sightings


def test_spider_cave_is_destination_and_stage_survives_partial_strip():
    bot, snap, frame = mixed_log()
    snap = replace(snap, quest_key=106, objective_kill=True, objective_stage2=False, quest_remaining=18)
    bot.step(snap, frame, 1)
    assert bot.field_type == "young_spider" and bot.quest_route[-1].y < 61
    snap = replace(snap, x=26.3, y=59.6, objective_stage2=True, quest_remaining=8)
    cache = {}
    _hold_quest_fields(snap, cache, 2)
    restored = _hold_quest_fields(replace(snap, quest_key=None, objective_stage2=None), cache, 3)
    bot.step(restored, frame, 3)
    assert bot.field_type == "night_spider" and bot.quest_route[-1].x < 27
    bot.indoor_trail.inside = [(snap.x, snap.y)]
    assert bot._stay_for_field_target(snap, 30)
    assert _hold_quest_fields(replace(snap, quest_key=126, objective_stage2=None), cache, 4).objective_stage2 is None


def test_stage_bit_is_separate_from_kill_and_tracked_flags():
    from tests.test_wow_strip_geometry import _strip_frame, _paint_row, _encode_bits, CELL, STEP
    from visor.games.wow_classic.lamp_state import decode_lamp_frame

    for key, kill in [(126, False), (106, True)]:
        frame = _strip_frame(wide=True)
        bits = _encode_bits(179,8) + _encode_bits(1,6) + _encode_bits(key,7) + [kill,True,True]
        _paint_row(frame, int(20+10*STEP), bits, cell=CELL)
        for robust in (False, True):
            snap = decode_lamp_frame(frame, robust=robust)
            assert snap.quest_key == key and snap.objective_kill == kill and snap.objective_stage2


def test_final_box_on_quest_switch_is_remembered():
    bot, snap, frame = mixed_log()
    box = replace(snap, x=32.9, y=63.9, quest_key=24, mission_code=12)
    bot.step(box, frame, 1)
    bot.step(replace(box, object_needed=True), frame, 1.3)
    bot.step(replace(snap, turnin_code=4, mission_code=13), frame, 3)
    assert bot.grid.box_sightings and not bot.box_search.pickup
    assert any(e.get("event")=="field_progress" and e["remaining"]==0 for e in bot.vision_events)


def test_arren_roof_does_not_trigger_indoor_search(monkeypatch):
    from types import SimpleNamespace
    bot,snap,frame=mixed_log()
    monkeypatch.setattr(clean_bot,"scan_indoor_minimap",lambda f: SimpleNamespace(is_indoor=True,void_frac=.6))
    for i,y in enumerate((65.91,65.62,65.52,65.32,65.18,65.03)):
        bot.step(replace(snap,x=32.21,y=y,objective_kill=True),frame,i+1)
        assert not bot.indoor_search and not bot._exiting()
        assert bot.quest_route[0].tag=="arren_north"
        assert bot.quest_route[-1].tag=="field_fipps"


def test_scarlet_armbands_use_western_edge_after_resurrection():
    bot,snap,frame=mixed_log()
    snap=replace(snap,mission_code=12,quest_key=9,quest_remaining=10,quest_kill_pending=False,
                 x=37.0,y=67.7,target_is_quest=True,target_attackable=True)
    step=bot.step(snap,frame,1)
    assert bot.field_type=="scarlet" and step.state!="ENGAGE"
    assert bot.quest_route[-1].x<36.4 and not bot.tab_scan_active
    assert bot.step(replace(snap,hp_pct=85),frame,3).state=="REST"
    assert bot.step(replace(snap,hp_pct=85,combat=True,target_on_me=True),frame,5).state=="COMBAT"


def test_scarlet_tab_can_commit_a_single_quest_mob():
    bot,snap,frame=mixed_log()
    snap=replace(snap,x=35.85,y=68.25,quest_key=9,mission_code=12,target_is_quest=False)
    assert bot.step(snap,frame,1).state=="SCAN"
    target=replace(snap,target_attackable=True,target_is_quest=True,target_in_melee=True,
                   target_suitable=True,target_in_follow=True,target_hp_pct=100)
    assert bot.step(target,frame,1.5).state=="SCAN"
    frame[320:326,578:702] = (10,10,220)
    assert bot.step(target,frame,2).state=="ENGAGE"
