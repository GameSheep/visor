"""Regression cases for the 13:24 armband run."""
from dataclasses import replace

from tests.test_wow_deathknell_stages import mixed_log
from tests.test_wow_ghost_recovery import clicked, ghost
from tests.test_wow_strip_geometry import CELL, STEP, _strip_frame, _paint_row, _encode_bits
from visor.games.wow_classic.lamp_state import CommandCell, decode_lamp_frame
from visor.games.wow_classic.clean_bot import isolated_plates
from scripts.wow_bot import _format_status_line


def camp():
    bot, snap, frame = mixed_log()
    return bot, replace(snap, x=35.85, y=68.25, quest_key=9, mission_code=12,
                        quest_remaining=10, target_in_melee=False, target_is_quest=False,
                        free_bag_slots=8, low_durability=False, repair_state=0), frame


def plate(x, width=100):
    return dict(cx=x, cy=260, bw=width, bh=10, near=width/160, err=(x-640)*44/640)


def test_maintenance_tail_is_optional():
    frame = _strip_frame(wide=True)
    assert decode_lamp_frame(frame).repair_state is None
    bits = _encode_bits(181,8)+_encode_bits(2,3)+_encode_bits(1,2)+[False]*3
    _paint_row(frame, int(round(20+11*STEP)), bits, cell=CELL)
    for robust in (False,True):
        snap = decode_lamp_frame(frame, robust=robust)
        assert (snap.repair_state, snap.recovery_state) == (2,1)


def test_repair_precedes_camp_and_requires_confirmation():
    bot, snap, frame = camp()
    damaged = replace(snap, low_durability=True, vendor_needed=True)
    first = bot.step(damaged,frame,1)
    assert bot.repair_active and bot.quest_route[-1].tag == "repair"
    assert "装备修理" in _format_status_line(first, damaged.to_summary(), bot)
    shop = replace(damaged, ready=False, service_panel=True, repair_state=2)
    assert clicked(bot.step(shop,frame,4), shop, CommandCell.REPAIR)
    assert not bot.step(shop,frame,4.3).commands
    paid = replace(shop, repair_state=4)
    assert not bot.step(paid,frame,6).commands and bot.repair_active
    ok = replace(paid,low_durability=False)
    bot.step(ok,frame,7)
    assert bot.repair_active
    assert clicked(bot.step(ok,frame,8),ok,CommandCell.CLEAR_UI)
    assert not bot.repair_active and bot.field_type == "scarlet"
    assert bot.step(snap,frame,9).state=="SCAN"


def test_repair_hover_and_insufficient_money():
    bot, snap, frame = camp()
    snap = replace(snap, x=32.4,y=66.22,low_durability=True)
    assert bot.step(snap,frame,1).commands[-1].op == "mouse_move"
    assert bot.step(replace(snap,hover_friendly=True,hover_npc=5),frame,1.4).commands[-1].button=="right"
    poor = replace(snap,ready=False,service_panel=True,repair_state=3)
    assert not bot.step(poor,frame,4).commands
    assert bot.repair_active and not bot.repair_tries
    assert bot.step(replace(snap,combat=True),frame,5).state=="COMBAT"


def test_isolated_quest_target_checked_again_before_every_step():
    bot, snap, frame = camp()
    bars = [plate(220,125),plate(310,130),plate(640)]
    assert isolated_plates(bars)==[bars[-1]]
    bot._plate_list=lambda *_: bars
    assert bot.step(snap,frame,1).commands[-1].key=="TAB"
    target=replace(snap,target_is_quest=True,target_attackable=True)
    # Several bright bars cannot identify which mob was selected.
    assert bot.step(target,frame,1.4).commands[-1].key=="TAB"
    for bar in bars[:2]:
        bar["dim"] = True
        bar["cy"] = 420
    step=bot.step(target,frame,1.9)
    assert any(c.op=="key_tap" and c.key=="W" and c.hold_ms<=220 for c in step.commands)
    bars.append(plate(670))
    assert not bot.step(replace(target,target_in_melee=True),frame,2.5).commands
    assert not bot.w_held
    assert not any(c.key=="W" for c in bot.step(replace(target,combat=True,target_on_me=True),
                                               frame,3).commands)


def test_skirt_pack_even_when_bars_temporarily_disappear():
    bot,snap,frame=camp()
    bars=[plate(530),plate(600)]
    bot._plate_list=lambda *_: bars
    bot.w_held=True
    assert bot.step(snap,frame,1).commands[0].op=="key_up"
    assert bot.step(snap,frame,2).commands[-1].key=="E"
    bars.clear()
    remote=replace(snap,target_attackable=True,target_is_quest=True)
    assert bot.step(remote,frame,3).commands[-1].key=="E"
    assert not bot.w_held
    bars.append(plate(635))
    assert bot.step(remote,frame,4).commands[-1].key=="W"
    assert bot.camp.flank is None


def test_blocked_flank_switches_side_then_backs_out():
    bot,snap,frame=camp()
    bot._plate_list=lambda *_: [plate(690), plate(780)]
    bot.step(snap,frame,1)
    keys = [bot.step(snap,frame,t).commands[-1].key for t in range(2,7)]
    assert keys == ["Q","Q","E","E","S"]


def test_flank_checks_both_views_after_moving():
    bot,snap,frame=camp()
    bars=[plate(530),plate(600)]
    bot._plate_list=lambda *_: bars
    bot._heading=lambda *_: 0
    bot.step(snap,frame,1)
    for t in range(2,6):
        step=bot.step(replace(snap,x=snap.x+.04*(t-2)),frame,t)
        assert step.commands[-1].key=="E"
    bars.clear()
    end=replace(snap,x=snap.x+.16)
    assert bot.step(end,frame,6).commands[-1].key=="RIGHT"
    assert bot.step(end,frame,7).commands[-1].key=="LEFT"
    assert bot.step(end,frame,8).commands[-1].key=="TAB"


def test_corpse_delay_and_ready_edge():
    bot,snap,frame=ghost()
    snap=replace(snap,x=snap.corpse_x,y=snap.corpse_y,recovery_state=1)
    for t in (1,5,20,45):
        assert not bot.step(snap,frame,t).commands
    assert bot.rez_attempts==0
    bot.ghost_progress.paused=(snap.x,snap.y)
    bot.rez_attempts=6
    assert clicked(bot.step(replace(snap,recovery_state=2),frame,46),snap,CommandCell.RELEASE_OR_REZ)


def test_ghost_moves_to_camp_edge_before_accepting():
    bot,snap,frame=ghost()
    snap=replace(snap,x=36.39,y=68.60,corpse_x=36.36,corpse_y=68.82,recovery_state=2)
    assert not clicked(bot.step(snap,frame,1),snap,CommandCell.RELEASE_OR_REZ)
    assert clicked(bot.step(replace(snap,x=36.0),frame,3),snap,CommandCell.RELEASE_OR_REZ)


def test_verified_armband_mob_beyond_old_x_cutoff_stays_locked_until_melee():
    bot, snap, frame = camp()
    bot._plate_list = lambda *_: [plate(633)]
    mob = replace(snap, x=35.97, y=68.45, target_level=3, target_attackable=True,
                  target_is_quest=True, hover_suitable=True, hover_quest_enemy=True,
                  hover_is_target=True)
    assert bot.step(snap, frame, 1).commands[-1].key == "TAB"
    for i in range(10):
        current = replace(mob, x=35.97+.03*i, hover_is_target=i==0, hover_quest_enemy=i==0)
        step = bot.step(current, frame, 1.5+i*.5)
        assert [c.key for c in step.commands] == ["W"]
    step = bot.step(replace(current, target_in_melee=True), frame, 6.5)
    assert clicked(step, mob, CommandCell.MELEE_ONLY)


def test_locked_target_no_progress_breaks_approach():
    bot, snap, frame = camp()
    bot._plate_list = lambda *_: [plate(633)]
    mob = replace(snap, x=35.97, target_attackable=True, target_is_quest=True,
                  hover_suitable=True, hover_quest_enemy=True, hover_is_target=True)
    bot.step(snap, frame, 1)
    for i in range(3):
        bot.step(mob, frame, 1.5+i*.5)
    assert clicked(bot.step(mob, frame, 3), mob, CommandCell.CLEAR_UI)
    assert bot.camp.steps == 0


def test_tab_rejects_wrong_target_and_dim_plate_without_mouse():
    bot, snap, frame = camp()
    bars = [plate(640)]
    bot._plate_list = lambda *_: bars
    wrong = replace(snap, target_attackable=True, target_is_quest=False,
                    hover_quest_enemy=True, hover_is_target=True, hover_suitable=True)
    target = replace(wrong, target_is_quest=True, hover_is_target=False)
    for t, state in [(1, snap), (1.5, wrong), (2, target)]:
        bars[0]["dim"] = t == 2
        step = bot.step(state, frame, t)
        assert [(c.op,c.key) for c in step.commands] == [("key_tap","TAB")]
    bars[0]["dim"] = False
    assert [c.key for c in bot.step(target, frame, 2.5).commands] == ["W"]
    assert [c.key for c in bot.step(target, frame, 3).commands] == ["W"]
