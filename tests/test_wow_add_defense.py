from dataclasses import replace

from tests.test_wow_repair_camp import camp, plate
from tests.test_wow_ghost_recovery import clicked
from visor.games.wow_classic.clean_bot import isolated_plates
from visor.games.wow_classic.lamp_state import CommandCell


def test_dim_neighbour_prevents_solo_approach():
    bot, snap, frame = camp()
    frame[509:515, 565:689] = (10, 10, 220)
    frame[495:501, 128:252] = (15, 20, 110)
    bars = bot._plate_list(frame, 1)
    assert len(bars) == 2 and sum(bool(p.get("dim")) for p in bars) == 1
    assert not isolated_plates(bars)
    step = bot.step(replace(snap, target_is_quest=True, target_attackable=True,
                            target_in_melee=True), frame, 1)
    assert not any(c.key == "W" for c in step.commands)
    assert not clicked(step, snap, CommandCell.MELEE_ONLY)


def test_one_short_correction_per_range_error():
    bot, snap, frame = camp()
    bot._plate_list = lambda *_: [plate(640)]
    target = replace(snap, target_attackable=True, target_is_quest=True, hover_is_target=True,
                     hover_quest_enemy=True, hover_suitable=True, target_in_melee=True)
    assert bot.step(snap, frame, 1).commands[-1].key == "TAB"
    assert clicked(bot.step(target, frame, 1.3), target, CommandCell.MELEE_ONLY)
    far = replace(target, err_range=True, target_in_melee=False)
    steps = [bot.step(far, frame, t) for t in (2, 2.3, 2.7, 3)]
    assert [c.hold_ms for step in steps for c in step.commands if c.key == "W"] == [100]
    assert bot.camp.steps == 1


def test_switch_to_ranged_attacker_after_kill():
    bot, snap, frame = camp()
    bars = [plate(330)]
    bot._plate_list = lambda *_: bars
    first = replace(snap, combat=True, target_is_quest=True, target_in_melee=True,
                    target_on_me=True, target_attackable=True, target_hp_pct=2,
                    target_level=3, combat_credits=2)
    bot.step(first, frame, 1)
    dead = replace(first, target_dead=True, target_attackable=False, target_on_me=False,
                   target_in_melee=False, target_hp_pct=0, combat_credits=3)
    assert bot.step(dead, frame, 6).commands[-1].key == "TAB"
    other = replace(dead, target_dead=False, target_attackable=True, target_is_quest=False,
                    target_level=4, target_hp_pct=100)
    assert bot.step(other, frame, 6.5).commands[-1].key == "TAB"
    caster = replace(other, target_on_me=True)
    turn = bot.step(caster, frame, 7)
    assert [c.key for c in turn.commands if c.key] == ["LEFT"]
    assert bot.combat_last_thp == 100
    bars[:] = [plate(640)]
    close = bot.step(caster, frame, 12)
    assert any(c.key == "W" and c.hold_ms <= 235 for c in close.commands)
    melee = replace(caster, target_in_melee=True)
    assert clicked(bot.step(melee, frame, 13), melee, CommandCell.STRIKE)


def test_ambiguous_attacker_reacquired_without_blind_approach():
    bot, snap, frame = camp()
    bot._plate_list = lambda *_: [plate(590), plate(680)]
    attacker = replace(snap, combat=True, target_on_me=True, target_attackable=True)
    steps = [bot.step(attacker, frame, t) for t in range(1, 6)]
    assert not any(c.key == "W" for step in steps for c in step.commands)
    assert steps[-1].commands[-1].key == "TAB"
