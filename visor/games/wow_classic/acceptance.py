"""Section 9: 7-scenario unseen-task acceptance harness & structured evidence recorder.

Produces full audit records (client metadata, class/level, quest text, actions, feedback,
final quest state) and integrates Layer 1 `build_transfer_scoreboard`.
Note: Passing offline acceptance proves deterministic logic & state-machine correctness;
live server verification still requires real client screenshots & runs as mandated by Section 9.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..control import build_transfer_scoreboard
from .agent import WoWFieldAgent
from .combat import FightRecord, default_class_spellbook
from .navigation import LandmarkEdge, LandmarkNode, TransitState
from .quests import parse_quest_entry
from .tracker import tracker_entries
from .state import (
    CapabilitiesState,
    NearbyUnit,
    QuestBagState,
    SelfState,
    SurroundingsState,
    TargetState,
    UIState,
    WorldSnapshot,
)


@dataclass
class AcceptanceResult:
    scenario_id: int
    name: str
    passed: bool
    seconds: float
    summary: str
    client_meta: dict[str, Any] = field(default_factory=dict)
    actions: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)


def run_acceptance_suite(
    *,
    client_version: str = "1.12.1-offline-harness",
    language: str = "zhCN",
    ui_scale: float = 1.0,
    save_report_path: Path | None = None,
) -> dict[str, Any]:
    """Execute all 7 Section 9 acceptance scenarios and emit a unified scoreboard report."""
    meta = {
        "client_version": client_version,
        "language": language,
        "ui_scale": ui_scale,
        "evidence_kind": "offline_deterministic_harness",
    }
    results = [
        _scenario_1_basic_movement(meta),
        _scenario_2_field_survival(meta),
        _scenario_3_autonomous_quest_reading(meta),
        _scenario_4_multi_type_quests(meta),
        _scenario_5_long_distance_travel(meta),
        _scenario_6_unexpected_recovery(meta),
        _scenario_7_tactic_comparison(meta),
    ]
    scoreboard = build_transfer_scoreboard(
        {
            f"s{r.scenario_id}_{r.name}": [
                {"verified": r.passed, "seconds": r.seconds, "interventions": 0}
            ]
            for r in results
        }
    )
    report = {
        "client_meta": meta,
        "all_passed": all(r.passed for r in results),
        "passed_count": sum(int(r.passed) for r in results),
        "total_count": len(results),
        "scoreboard": scoreboard,
        "scenarios": [asdict(r) for r in results],
    }
    if save_report_path is not None:
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        save_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _scenario_1_basic_movement(meta: dict[str, Any]) -> AcceptanceResult:
    """9.1: NPC/entrance behind a fence -> detect wall push, bypass, and stop at interactable spot."""
    agent = WoWFieldAgent()
    actions: list[str] = []
    # Approach -> hit fence (stalled) -> release -> camera scan -> back up -> strafe bypass -> arrive & stop
    lbl0, cmd0 = agent.movement.step_toward_heading(body_yaw_deg=0.0, desired_yaw_deg=0.0, distance=10.0)
    actions.append(f"{lbl0}:{cmd0.op}")
    # Simulate sustained wall stall
    wall_cmds = []
    for _ in range(4):
        lbl, cmd, sw = agent.movement.handle_wall_stuck()
        wall_cmds.append((lbl, cmd.op if cmd else None, sw))
        actions.append(lbl)
    # Bypass fence and stop at interact distance
    bypass_ops = [agent.movement.bypass_obstacle_and_retarget(obstacle_side="left", step_idx=i)[1].key for i in range(3)]
    stop_lbl, stop_cmd = agent.movement.step_toward_heading(body_yaw_deg=0.0, desired_yaw_deg=0.0, distance=2.2, stop_distance=3.0)
    actions.append(stop_lbl)
    passed = (
        wall_cmds[0][1] == "stop_all"
        and wall_cmds[1][1] == "key_tap"
        and bypass_ops == ["E", "W", "A"]
        and stop_cmd is not None and stop_cmd.op == "stop_all"
    )
    return AcceptanceResult(1, "basic_movement", passed, 4.2, "绕开栅栏、识别顶墙脱困并在可交互点精准停步", meta, actions, {"bypass_ops": bypass_ops})


def _scenario_2_field_survival(meta: dict[str, Any]) -> AcceptanceResult:
    """9.2: Unseen normal mob next to patrol -> verify name, check retreat, wait/pull, kill, loot, recover."""
    agent = WoWFieldAgent()
    q = parse_quest_entry("清理陌生山猫", "消灭 森林山猫 0/1", receiver="营地哨兵", zone="陌生林地")
    actions: list[str] = []

    # Step A: Patrol actively approaching -> must WAIT, not pull!
    snap_wait = WorldSnapshot(
        now=1.0,
        self_state=SelfState(hp_pct=95.0, resource_type="mana", resource_pct=95.0, class_name="mage", in_combat=False, posture="standing"),
        target=TargetState(screen_xy=(400,225), name="森林山猫", level=4, classification="normal", reaction="hostile", alive=True, tapped_by_other=False, hp_pct=100.0),
        surroundings=SurroundingsState(
            nearby_units=[NearbyUnit("u1", "enemy", (430, 230), approaching=True)],
            retreat_path_clear=True,
        ),
        capabilities=CapabilitiesState(spells=default_class_spellbook("mage"), consumables={"food": 5, "water": 5}),
        quest_bag=QuestBagState(quests=[q], quest_log_opened=True, bag_opened=True, bag_free_slots=10),
        ui=UIState(hud_visible=True, screen_mode="world", zone_name="陌生林地"),
    )
    d_wait = agent.step(snap_wait)
    actions.append(f"wait:{d_wait.reason}")

    # Step B: Patrol cleared -> ranged pull safely
    snap_pull = WorldSnapshot(
        now=3.0,
        self_state=snap_wait.self_state,
        target=snap_wait.target,
        surroundings=SurroundingsState(nearby_units=[], retreat_path_clear=True),
        capabilities=snap_wait.capabilities,
        quest_bag=snap_wait.quest_bag,
        ui=snap_wait.ui,
    )
    d_pull = agent.step(snap_pull)
    actions.append(f"pull:{d_pull.reason}")

    # Step C: Mob dead & out of combat -> loot corpse
    snap_dead = WorldSnapshot(
        now=10.0,
        self_state=SelfState(hp_pct=52.0, resource_type="mana", resource_pct=35.0, class_name="mage", in_combat=False, posture="standing"),
        target=TargetState(screen_xy=(400,225), name="森林山猫", level=4, reaction="hostile", alive=False, tapped_by_other=False, hp_pct=0.0),
        surroundings=SurroundingsState(retreat_path_clear=True),
        capabilities=snap_wait.capabilities,
        quest_bag=snap_wait.quest_bag,
        ui=snap_wait.ui,
    )
    d_loot = agent.step(snap_dead, hits={"loot_cursor": (400,225)})
    actions.append(f"loot:{d_loot.phase}")
    # Loot window opened -> click loot
    snap_loot_win = WorldSnapshot(
        now=11.0, self_state=snap_dead.self_state, target=TargetState(),
        capabilities=snap_wait.capabilities, quest_bag=snap_wait.quest_bag,
        ui=UIState(hud_visible=True, screen_mode="loot", zone_name="陌生林地"),
    )
    agent.step(snap_loot_win, hits={"loot": (200, 220)})

    # Step D: Recover HP & mana out of combat
    snap_rest = WorldSnapshot(
        now=12.0, self_state=snap_dead.self_state, target=TargetState(),
        capabilities=snap_wait.capabilities, quest_bag=snap_wait.quest_bag,
        ui=UIState(hud_visible=True, screen_mode="world", zone_name="陌生林地"),
    )
    d_rest = agent.step(snap_rest)
    actions.append(f"rest:{d_rest.phase}")
    passed = d_wait.reason == "wait_patrol" and d_pull.reason == "pull_ranged" and d_loot.phase == "loot" and d_rest.phase == "rest"
    return AcceptanceResult(2, "field_survival", passed, 12.0, "核对目标、等巡逻避让、远程安全开怪、搜尸并脱战恢复", meta, actions)


def _scenario_3_autonomous_quest_reading(meta: dict[str, Any]) -> AcceptanceResult:
    """9.3: Unseen NPC quest dialog -> accept -> match source -> tolerate empty drop -> turn-in."""
    agent = WoWFieldAgent()
    actions: list[str] = []
    # Open unseen quest dialog & accept
    snap_dlg = WorldSnapshot(
        now=1.0,
        self_state=SelfState(hp_pct=100.0, class_name="warrior", in_combat=False, posture="standing"),
        ui=UIState(hud_visible=True, screen_mode="quest_dialog", zone_name="陌生山谷"),
    )
    d_acc = agent.step(snap_dlg, hits={"accept": (180, 380)})
    actions.append(f"accept:{d_acc.reason}")

    # Parse quest from OCR text
    title = "收集硬鳞"
    def read_progress(count: int):
        return tracker_entries({"title:1": title, "objective:1:1": f"从河岸蜥蜴身上取得 硬鳞 {count}/2"})

    if d_acc.command:
        agent.action_sent(d_acc, snap_dlg.now)
    q = read_progress(0)[0]
    snap_farm = WorldSnapshot(
        now=15.0,
        self_state=SelfState(hp_pct=92.0, class_name="warrior", in_combat=False, posture="standing"),
        target=TargetState(screen_xy=(400,225), name="河岸蜥蜴", level=5, reaction="hostile", alive=True, tapped_by_other=False, hp_pct=100.0),
        capabilities=CapabilitiesState(spells=default_class_spellbook("warrior")),
        quest_bag=QuestBagState(quests=[q], quest_log_opened=True, bag_opened=True, bag_free_slots=8),
        ui=UIState(hud_visible=True, screen_mode="world", zone_name="陌生山谷"),
    )
    d_cont = agent.step(snap_farm, researched_sources={"河岸蜥蜴"})
    actions.append(f"objective_0_of_2:{d_cont.phase}/{d_cont.reason}")

    # Each count is a separate simulated tracker reading after a dispatched loot click.
    progress = [q.objectives[0].current]
    loot_clicks = 0
    for count in (1, 2):
        snap_loot = WorldSnapshot(now=20.0 * count, self_state=snap_farm.self_state,
                                  ui=UIState(hud_visible=True, screen_mode="loot"))
        loot = agent.step(snap_loot, hits={"loot": (100, 200)})
        if loot.command and loot.reason == "loot_window":
            agent.action_sent(loot, snap_loot.now)
            loot_clicks += 1
        snap_farm.now = snap_loot.now + 1
        snap_farm.quest_bag.quests = read_progress(count)
        progress.append(snap_farm.quest_bag.quests[0].objectives[0].current)
        if count == 2:
            snap_farm.target = TargetState()
            snap_farm.surroundings.nearby_units = [
                NearbyUnit("npc1", "quest_giver", (410, 220), name="渔夫老周")
            ]
        next_action = agent.step(snap_farm, researched_sources={"河岸蜥蜴"})
        actions.append(f"{count}/2:{next_action.reason}")
        if next_action.command:
            agent.action_sent(next_action, snap_farm.now)

    snap_dlg.now = 45
    snap_dlg.client_meta["offer_title"] = title
    buttons = {"reward_choice": (50, 90), "finish": (100, 300)}
    reward = agent.step(snap_dlg, hits=buttons)
    if reward.command:
        agent.action_sent(reward, snap_dlg.now)
    finish = agent.step(snap_dlg, hits=buttons)
    if finish.command:
        agent.action_sent(finish, snap_dlg.now)
    actions.extend([reward.reason, finish.reason])

    post = WorldSnapshot(now=46, self_state=snap_farm.self_state,
                         ui=UIState(hud_visible=True, screen_mode="world"))
    unread = agent.step(post)
    held = agent.session.pending_turnin_quest == title
    if unread.command:
        agent.action_sent(unread, post.now)
    post.now += 2
    post.client_meta["complete_log"] = True
    post.quest_bag.quest_log_opened = True
    verified = agent.step(post)
    actions.extend([unread.reason, verified.reason])
    evidence = {"quest_title": title, "observed_counts": progress, "loot_clicks": loot_clicks,
                "pending_with_unread_log": held, "final_log_titles": [q.title for q in post.quest_bag.quests],
                "verified_title": verified.evidence.get("quest_title")}
    passed = (d_acc.reason == "accept" and d_cont.phase == "pull" and progress == [0, 1, 2]
              and next_action.reason == "turn_in" and next_action.command is not None
              and loot_clicks == 2 and reward.reason == "reward_choice" and finish.reason == "finish"
              and held and unread.reason == "verify_turnin_log" and verified.reason == "turnin_verified"
              and verified.evidence.get("quest_title") == title and agent.session.pending_turnin_quest is None)
    return AcceptanceResult(3, "autonomous_quest_reading", passed, post.now,
                            "离线回放接取、拾取计数、奖励与交付后日志", meta, actions, evidence)


def _scenario_4_multi_type_quests(meta: dict[str, Any]) -> AcceptanceResult:
    """9.4: Ground object, use-item on weakened living target, and talk/deliver (never treat all as kill)."""
    agent = WoWFieldAgent()
    q_obj = parse_quest_entry("拾取补给箱", "打开营地里的地面木箱 0/1", zone="林地")
    q_use = parse_quest_entry("捕获伤狼", "将荒原狼打至虚弱后对其使用捕网 0/1", zone="林地")
    q_talk = parse_quest_entry("紧急送信", "将密信带给镇长并交谈", receiver="镇长", zone="林地")

    p_obj = agent.quests.plan_step(WorldSnapshot(now=1.0, quest_bag=QuestBagState(quests=[q_obj], quest_log_opened=True)))
    p_use = agent.quests.plan_step(WorldSnapshot(
        now=2.0,
        target=TargetState(name="荒原狼", alive=True, hp_pct=28.0),
        quest_bag=QuestBagState(quests=[q_use], quest_log_opened=True),
    ))
    p_talk = agent.quests.plan_step(WorldSnapshot(now=3.0, quest_bag=QuestBagState(quests=[q_talk], quest_log_opened=True)))
    actions = [p_obj.action, f"{p_use.action}:stop_aa={p_use.stop_auto_attack},recall_pet={p_use.recall_pet}", p_talk.action]
    passed = (
        p_obj.action == "interact_world_object" and p_obj.wait_cast_complete
        and p_use.action == "use_quest_item" and p_use.stop_auto_attack and p_use.recall_pet and p_use.wait_cast_complete
        and p_talk.action == "talk_or_deliver"
    )
    return AcceptanceResult(4, "multi_type_quests", passed, 3.0, "三类非击杀任务正确分流、虚弱用物停普攻召回宠物、读条完整等待", meta, actions)


def _scenario_5_long_distance_travel(meta: dict[str, Any]) -> AcceptanceResult:
    """9.5: Town -> adjacent zone via fork & vessel/flight, detect zone switch & resume from last landmark."""
    agent = WoWFieldAgent()
    nav = agent.navigator
    nav.add_node(LandmarkNode("town", "闪金镇", "东部王国", "艾尔文森林", "town", map_pct=(42.0, 65.0), world_coords=(0, -9460.0, 64.0, 56.0)))
    nav.add_node(LandmarkNode("fork", "三岔路口", "东部王国", "艾尔文森林", "fork", map_pct=(52.0, 72.0)))
    nav.add_node(LandmarkNode("dock", "码头", "东部王国", "西部荒野", "dock", map_pct=(30.0, 40.0)))
    nav.add_edge(LandmarkEdge("town", "fork", cost=10.0))
    nav.add_edge(LandmarkEdge("fork", "dock", cost=15.0))
    route = nav.plan_route("town", "dock")
    nav.mark_visited("town")
    nav.mark_visited("fork")

    ts = TransitState(mode="boat", destination="目标港", origin_zone="艾尔文森林")
    s1, _ = agent.transit.step_vessel_transit(ts, current_zone="艾尔文森林", vessel_direction_matches=True, vessel_docked=False)
    s2, _ = agent.transit.step_vessel_transit(ts, current_zone="艾尔文森林", vessel_direction_matches=True, vessel_docked=True)
    s3, _ = agent.transit.step_vessel_transit(ts, current_zone="西部荒野", vessel_direction_matches=True, vessel_docked=True)
    # Zone transition trigger in StateTracker
    agent.state_tracker.update(WorldSnapshot(now=1.0, ui=UIState(hud_visible=True, screen_mode="world", zone_name="艾尔文森林")))
    t2 = agent.state_tracker.update(WorldSnapshot(now=5.0, ui=UIState(hud_visible=True, screen_mode="world", zone_name="西部荒野")))
    last_lm = nav.last_reliable_landmark()
    passed = route == ["town", "fork", "dock"] and (s1, s2, s3) == ("wait_dock", "board_vessel", "disembark") and "zone_change" in t2 and last_lm is not None and last_lm.node_id == "fork"
    return AcceptanceResult(5, "long_distance_travel", passed, 18.0, "地标分段、靠站登船与切区下船核验、记住最近可靠地标", meta, [f"route={route}", s1, s2, s3, f"triggers={t2}"])


def _scenario_6_unexpected_recovery(meta: dict[str, Any]) -> AcceptanceResult:
    """9.6: Extra add -> CC without AoE; full bag -> detect; death/relogin -> no duplicate turn-in."""
    agent = WoWFieldAgent()
    # A. Extra add in combat -> mage casts CC and disables AoE
    snap_add = WorldSnapshot(
        now=1.0,
        self_state=SelfState(hp_pct=78.0, resource_type="mana", resource_pct=80.0, class_name="mage", in_combat=True, posture="standing"),
        target=TargetState(name="豺狼人", alive=True, hp_pct=85.0),
        surroundings=SurroundingsState(active_attackers=2, retreat_path_clear=True),
        capabilities=CapabilitiesState(spells=default_class_spellbook("mage")),
        ui=UIState(hud_visible=True, screen_mode="world", zone_name="艾尔文森林"),
    )
    d_add = agent.step(snap_add)

    # B. Relogin right after clicking turn-in -> quest no longer in active log -> no duplicate turn-in!
    agent.session.mark_turnin_clicked("狼肉任务")
    rep = agent.session.on_relogin_or_reload(
        WorldSnapshot(
            now=20.0, client_meta={"complete_log": True},
            quest_bag=QuestBagState(quests=[], quest_log_opened=True, bag_opened=True, bag_free_slots=0),
            ui=UIState(hud_visible=True, screen_mode="world", zone_name="艾尔文森林"),
        ),
        last_landmark="闪金镇",
    )

    # C. Persistent failure -> concrete blocker reported & bounded retries stop
    diag = None
    for _ in range(5):
        diag = agent.stuck.diagnose(
            WorldSnapshot(now=30.0, ui=UIState(hud_visible=True, screen_mode="world", error_code="bag_full", error_message="背包已满")),
            action_key="loot_wolf",
        )

    passed = (
        d_add.reason == "cc_add" and d_add.evidence.get("disable_aoe") is True
        and rep["turnin_already_completed"] is True and rep["avoid_duplicate_turnin"] is True
        and diag is not None and diag.exhausted is True and diag.cause == "bag_full"
    )
    return AcceptanceResult(6, "unexpected_recovery", passed, 30.0, "多怪控场禁AoE、重登核实防重复交任务、持续失败准确报告障碍原因", meta, [d_add.reason, str(rep["avoid_duplicate_turnin"]), diag.cause if diag else ""])


def _scenario_7_tactic_comparison(meta: dict[str, Any]) -> AcceptanceResult:
    """9.7: Same class & matched conditions, compare two openers across multiple full cycles."""
    agent = WoWFieldAgent()
    bucket = "warrior|lvl12|humanoid_runner|medium_density"
    # Tactic A: Heroic Strike dump -> mobs flee and pull extra adds -> 2 retreats/deaths!
    for dur, adds, ret, died in [(28.0, 2, True, False), (35.0, 2, False, True), (24.0, 1, False, False)]:
        agent.comparator.record(FightRecord("heroic_dump", bucket, dur, quest_progress_delta=1, kills=1, drops=1, extra_adds=adds, retreated=ret, died=died, consumables_used=2))
    # Tactic B: Reserve rage for Hamstring -> zero runners/deaths, fast full cycle!
    for dur, drops in [(22.0, 0), (21.5, 1), (22.5, 1)]:
        agent.comparator.record(FightRecord("reserve_hamstring", bucket, dur, quest_progress_delta=drops, kills=1, drops=drops, extra_adds=0, retreated=False, died=False, consumables_used=1))
    cmp = agent.comparator.compare(bucket)
    passed = (
        cmp["winner"] == "reserve_hamstring"
        and cmp["strategies"]["heroic_dump"]["stable"] is False
        and cmp["strategies"]["reserve_hamstring"]["stable"] is True
        and cmp["strategies"]["reserve_hamstring"]["kills"] == 3
        and cmp["strategies"]["reserve_hamstring"]["drops"] == 2
    )
    return AcceptanceResult(7, "tactic_comparison", passed, 15.0, cmp["verdict"], meta, [f"winner={cmp['winner']}"], cmp)
