"""Verification of minimal questing hotbar, Vanilla 1.12.1 & Classic 1.13+ macros,
custom macro designer, 255-char validator, macro_compact combat, and CLI export.
"""

from __future__ import annotations

import pytest

from visor.games.wow_classic import screen_runner
from visor.games.wow_classic.agent import WoWFieldAgent
from visor.games.wow_classic.combat import CLASSIC_CLASSES, CombatTactician
from visor.games.wow_classic.macros import (
    MAX_MACRO_CHARS,
    build_class_macro_kit,
    design_custom_macro,
    format_macro_guide,
    validate_macro,
)
from visor.games.wow_classic.state import CastState, WorldSnapshot
from visor.games.wow_classic.tracker import tracker_entries


def _world(now: float = 10.0) -> WorldSnapshot:
    snap = WorldSnapshot(now=now)
    snap.ui.screen_mode = "world"
    snap.ui.hud_visible = True
    snap.self_state.in_combat = False
    snap.self_state.posture = "standing"
    snap.self_state.hp_pct = 100.0
    snap.self_state.resource_pct = 100.0
    return snap


@pytest.mark.parametrize("cls", CLASSIC_CLASSES)
@pytest.mark.parametrize("dialect", ["1.12", "classic"])
@pytest.mark.parametrize("lang", ["zh", "en"])
def test_all_nine_classes_macros_are_valid_and_within_255_chars(cls, dialect, lang):
    kit = build_class_macro_kit(cls, dialect=dialect, lang=lang)
    assert kit.class_name == cls
    assert set(kit.by_key()) == {"1", "2", "3", "4", "5", "6", "7", "8"}
    for slot in kit.slots:
        res = validate_macro(slot.body, dialect=dialect)
        assert res.valid is True, f"{cls}/{dialect}/{lang} [{slot.key}] invalid: {res.errors}"
        assert 0 < res.char_count <= MAX_MACRO_CHARS


def test_macro_validator_enforces_dialect_and_safety_rules():
    # 1.13+ conditionals rejected in 1.12.1 dialect
    bad_112 = validate_macro("#showtooltip 治疗术\n/cast [@player] 治疗术", dialect="1.12")
    assert bad_112.valid is False
    assert any("1.12.1" in e for e in bad_112.errors)

    # /use rejected in 1.12.1 dialect
    bad_use = validate_macro("/use 炭烤狼肉", dialect="1.12")
    assert bad_use.valid is False

    # Protected 1.12 CastSpellByName rejected in 1.13+ classic dialect
    bad_classic = validate_macro('/script CastSpellByName("英勇打击")', dialect="classic")
    assert bad_classic.valid is False

    # Over-255 char macro rejected
    too_long = validate_macro("/cast " + "A" * 260, dialect="1.12")
    assert too_long.valid is False and too_long.char_count > MAX_MACRO_CHARS

    # Unsafe toggle attack & camp fear produce explicit warnings
    warn_atk = validate_macro("/cast 攻击", dialect="1.12")
    assert warn_atk.valid is True and any("自动攻击" in w for w in warn_atk.warnings)
    warn_fear = validate_macro("/cast 恐惧术", dialect="1.12")
    assert warn_fear.valid is True and any("恐惧" in w for w in warn_fear.warnings)


def test_custom_macro_designer_builds_valid_112_and_classic_macros():
    slot_112, res_112 = design_custom_macro(
        name="战士自动斩杀",
        primary_spell="英勇打击",
        dialect="1.12",
        safe_auto_attack=True,
        finisher_spell="斩杀",
        finisher_hp_pct=20,
    )
    assert res_112.valid is True
    assert "IsAttackAction" in slot_112.body and "斩杀" in slot_112.body

    slot_heal, res_heal = design_custom_macro(
        name="自奶宏",
        primary_spell="治疗术",
        dialect="classic",
        self_cast=True,
        stop_casting=True,
    )
    assert res_heal.valid is True
    assert "/stopcasting" in slot_heal.body and "/cast [@player] 治疗术" in slot_heal.body


@pytest.mark.parametrize("cls", CLASSIC_CLASSES)
def test_macro_compact_strategy_drives_all_nine_classes_with_minimal_keys(cls):
    tac = CombatTactician()
    snap = _world(10.0)
    snap.self_state.class_name = cls
    snap.target.name = "幼狼"
    snap.target.alive = True
    snap.target.hp_pct = 100.0
    snap.target.distance_band = "melee"

    # 1. Pull uses key 1 (opener macro)
    pull = tac.decide_pull(snap, {"risk": "low", "crowded_neighbors": 0}, opener_strategy="macro_compact")
    assert pull.command is not None and pull.command.key == "1"

    # 2. Normal combat grind uses key 2 (core 1-button macro)
    snap.self_state.in_combat = True
    tac.pull_phase = "engaged"
    core = tac.decide_combat(snap, opener_strategy="macro_compact")
    assert core.command is not None and core.command.key == "2"

    # 3. Interrupt or fleeing target uses key 3 (control macro)
    snap.target.casting = CastState(spell_name="火球术", remaining_s=1.2, interruptible=True)
    intr = tac.decide_combat(snap, opener_strategy="macro_compact")
    assert intr.command is not None and intr.command.key == "3"
    snap.target.casting = None
    snap.target.fleeing = True
    slow = tac.decide_combat(snap, opener_strategy="macro_compact")
    assert slow.command is not None and slow.command.key == "3"

    # 4. Critical HP uses key 4 (survival/self-heal macro)
    snap.target.fleeing = False
    snap.self_state.hp_pct = 25.0
    surv = tac.decide_combat(snap, opener_strategy="macro_compact")
    assert surv.command is not None and surv.command.key == "4"

    # 5. Weakened quest-item target uses key 7 (stop_attack + pet follow macro) instead of ESC
    snap.self_state.hp_pct = 90.0
    snap.target.hp_pct = 25.0
    weak = tac.decide_combat(snap, opener_strategy="macro_compact", keep_target_alive_weakened=True)
    assert weak.command is not None and weak.command.key == "7" and weak.stop_auto_attack is True


def test_agent_macro_compact_pull_self_buff_and_cli_export(capsys):
    agent = WoWFieldAgent()
    snap = _world(10.0)
    snap.self_state.class_name = "warrior"
    snap.quest_bag.quests = tracker_entries({"title:1": "清狼", "objective:1:1": "消灭 幼狼 0/3"})
    snap.quest_bag.quest_log_opened = True

    # Self-buff cue triggers key 8 macro out of combat
    buff_dec = agent.step(snap, hits={"buff_needed": (10, 10)}, opener_strategy="macro_compact")
    assert buff_dec.command is not None and buff_dec.command.key == "8"

    # Pull through agent with macro_compact uses key 1
    snap.target.name = "幼狼"
    snap.target.reaction = "hostile"
    snap.target.alive = True
    snap.target.tapped_by_other = False
    snap.target.screen_xy = (400, 220)
    pull_dec = agent.step(snap, opener_strategy="macro_compact")
    assert pull_dec.phase == "pull" and pull_dec.command is not None and pull_dec.command.key == "1"

    # CLI --export-macros prints ready-to-paste 1.12.1 guide cleanly
    rc = screen_runner.main(
        ["--export-macros", "--class-name", "mage", "--client-dialect", "1.12", "--macro-lang", "zh"]
    )
    out = capsys.readouterr().out
    assert rc == 0 and "法师一键输出" in out and "寒冰箭" in out
    assert "CastSpellByName" in format_macro_guide("priest", dialect="1.12", lang="zh")
