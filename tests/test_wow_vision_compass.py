"""Pure-vision agent: track visible quest direction with minimap heading instead of standing still."""

from __future__ import annotations

from visor.games.wow_classic.agent import WoWFieldAgent
from visor.games.wow_classic.state import NearbyUnit, WorldSnapshot
from visor.games.wow_classic.tracker import tracker_entries


def _world(now: float = 10.0) -> WorldSnapshot:
    snap = WorldSnapshot(now=now)
    snap.ui.screen_mode = "world"
    snap.ui.hud_visible = True
    snap.self_state.in_combat = False
    snap.self_state.posture = "standing"
    snap.self_state.hp_pct = 100.0
    snap.client_meta["facing_deg"] = 100.0
    return snap


def _add_tracker_quest(snap: WorldSnapshot) -> None:
    snap.quest_bag.quests = tracker_entries(
        {"title:1": "[2] 难民的安全", "objective:1:1": "布林希尔林 - 31 yd south-east"}
    )
    snap.quest_bag.quest_log_opened = True


def test_compass_turns_and_walks_toward_tracker_bearing():
    agent = WoWFieldAgent()
    snap = _world()
    _add_tracker_quest(snap)
    dec = agent.step(snap)
    assert dec.reason == "compass_turn", dec
    # facing 100° vs target 135° -> turn right
    assert dec.command is not None and dec.command.key == "RIGHT"

    # Once aligned, the next step walks forward instead of spinning in place.
    snap.client_meta["facing_deg"] = 135.0
    snap.now += 1.0
    agent.action_sent(dec, snap.now - 1.0)
    dec2 = agent.step(snap)
    assert dec2.reason == "compass_walk" and dec2.command.key == "W"


def test_compass_is_not_blocked_by_motion_noise_candidates():
    agent = WoWFieldAgent()
    snap = _world()
    _add_tracker_quest(snap)
    snap.surroundings.nearby_units = [NearbyUnit("bookshelf", "motion_unit", (600, 400))]
    dec = agent.step(snap)
    assert dec.reason in ("compass_turn", "compass_walk"), dec


def test_unconfirmed_candidate_click_is_blacklisted_after_a_second():
    agent = WoWFieldAgent()
    snap = _world()
    _add_tracker_quest(snap)
    snap.client_meta.pop("facing_deg", None)
    snap.surroundings.nearby_units = [NearbyUnit("noise", "motion_unit", (600, 400))]
    dec = agent.step(snap)
    assert dec.reason == "select_candidate"
    agent.action_sent(dec, snap.now)

    # A second later the target frame still has no name: stop clicking the same spot.
    snap.now += 1.0
    agent.step(snap)
    assert agent.candidate_blacklist.is_rejected((600, 400), snap.now)


def test_tracker_compass_parses_chinese_direction_text():
    quest = tracker_entries({"title:1": "难民的安全", "objective:1:1": "找到布林希尔林 东南 31码"})[0]
    assert WoWFieldAgent._tracker_compass(quest) == (135.0, 31)
    quest_en = tracker_entries({"title:1": "Refugee", "objective:1:1": "31 yd north-west"})[0]
    assert WoWFieldAgent._tracker_compass(quest_en) == (315.0, 31)


def test_false_floating_enemies_do_not_block_compass_navigation():
    agent = WoWFieldAgent()
    snap = _world()
    _add_tracker_quest(snap)
    snap.surroundings.nearby_units = [
        NearbyUnit("shelf", "floating_enemy", (1259, 739)),
        NearbyUnit("shelf", "floating_enemy", (1370, 520)),
        NearbyUnit("shelf", "floating_enemy", (1360, 755)),
    ]
    now = 10.0
    reasons = []
    for _ in range(40):
        snap.now = now
        dec = agent.step(snap)
        reasons.append(dec.reason)
        if dec.command is not None:
            agent.action_sent(dec, now)
        if dec.reason in ("compass_turn", "compass_walk"):
            break
        now += 0.4
    # 每个假目标最多点一次；连续 3 次点空后不再把它们当敌人，改按任务方位赶路
    assert reasons.count("select_candidate") <= 3, reasons
    assert reasons[-1] in ("compass_turn", "compass_walk"), reasons
