from dataclasses import replace

from tests.test_wow_repair_camp import camp, plate


def test_messenger_resume_from_last_logged_position_then_deliver():
    bot, snap, frame = camp()
    snap = replace(snap, x=33.50, y=71.09, quest_key=57, quest_remaining=1,
                   any_quest_complete=True, turnin_code=0, objective_kill=False)
    step = bot.step(snap, frame, 1)
    assert bot.field_type == "messenger" and bot.quest_phase == "objective"
    assert bot.quest_route[-1].tag == "field_messenger"
    assert "血色十字军文件" in step.reason
    bot.step(replace(snap, quest_remaining=0, turnin_code=7), frame, 3)
    assert bot.quest_phase == "turnin" and bot.active_turnin == 7
    assert any(e.get("npc") == "npc_arren" for e in bot.outcome_events)


def test_messenger_skip_recruits_and_commit_highlighted_quest_target():
    bot, snap, frame = camp()
    snap = replace(snap, x=36.22, y=68.5, quest_key=57, quest_remaining=1,
                   target_attackable=True, target_is_quest=False, target_level=3)
    bot._plate_list = lambda *_: [plate(640)]
    for t in (1, 1.5, 2):
        assert [c.key for c in bot.step(snap, frame, t).commands] == ["TAB"]
    assert not bot.step(snap, frame, 2.5).commands
    assert bot.step(snap, frame, 3).commands[-1].key in ("Q", "E")
    named = replace(snap, target_is_quest=True, target_level=5)
    assert bot.step(named, frame, 4).commands[-1].key == "W"


def test_low_health_with_multiple_enemies_does_not_reverse_retreat():
    bot, snap, frame = camp()
    bot._plate_list = lambda *_: [plate(640,140), dict(plate(950,140), dim=True)]
    snap = replace(snap, combat=True, target_on_me=True, target_attackable=True,
                   hp_pct=34, target_hp_pct=100, target_in_melee=False)
    steps = [bot.step(snap, frame, t) for t in (10,11,12,13)]
    keys = [c.key for step in steps for c in step.commands]
    assert "S" in keys and "W" not in keys
