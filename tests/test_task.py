"""一句话任务单 + 按结算计数。

这一组用例对应《自然语言玩法开发路线图》第一版的前四项：
  1. 一句话里的每项要求都要保留下来（地图/局数/拾取/停止）
  3. 按结算计数，到数停止一切后续操作
  4. 拾取条件一直约束到按键时刻（颜色过滤在 test_detector/test_fsm 里另测）

判据都写成"玩家看得见的结果"：局数对不对、有没有多点一次「再次挑战」、
"只捡值钱的"有没有在开跑前先问一句。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autogame import groups as gp
from autogame import task as T
from autogame.profile import Profile

LESSON = """# 手册

## 术语
- 搬砖 → 刷图

## 指令组 · 刷k7
- 喊作: 刷k7、打k7、k7、刷图
- 从: 异界星图

1. 在星图点「K7节点」，进图
2. 清怪，沿途捡掉落；3. 打完 Boss 出结算
4. 点「再次挑战」，回到第 2 步
"""


@pytest.fixture()
def prof(tmp_path):
    root = tmp_path / "profiles" / "t"
    (root / "lessons").mkdir(parents=True)
    (root / "templates").mkdir(parents=True)
    (root / "lessons" / "t.md").write_text(LESSON, encoding="utf-8")
    (root / "profile.yaml").write_text(
        "id: t\nname: 测试\nstatus: partial\nreference_resolution: [360, 200]\nconfig: {}\n",
        encoding="utf-8")
    p = Profile(id="t", root=root)
    gp.sync_from_lessons(p)
    return p


def _parse(prof, text, last=None):
    return T.parse_task(text, gp.load_groups(prof), gp.load_world(prof), last=last)


# ---------------------------------------------------------------- 1. 解析

@pytest.mark.parametrize("text", ["刷三把K7", "刷三局K7", "刷三次K7"])
def test_three_phrasings_mean_three_rounds(prof, text):
    """「三把、三局、三次」必须得到同一个任务 —— 玩家不会照着配置说话。"""
    spec, match = _parse(prof, text)
    assert match.group is not None
    assert spec.rounds == 3
    assert spec.map == "K7"


def test_only_and_priority_are_different_requests(prof):
    """「只捡」和「优先捡」不能都变成"排序靠前"。"""
    only, _ = _parse(prof, "刷三局K7，只捡金色")
    assert only.pickup.mode == "only"
    assert only.pickup.allows("gold") and not only.pickup.allows("pink")

    prio, _ = _parse(prof, "刷三局K7，金色优先，其他也捡")
    assert prio.pickup.mode == "priority"
    assert prio.pickup.allows("pink"), "优先不是排除"
    assert prio.pickup.rank("gold") < prio.pickup.rank("pink")


def test_vague_request_keeps_what_was_clear(prof):
    """「只捡值钱的」没有定义：只问这一项，地图和局数要留着。"""
    spec, match = _parse(prof, "去K7刷三把，只捡值钱的")
    assert match.group is not None
    assert spec.rounds == 3 and spec.map == "K7"
    assert [u["what"] for u in spec.unknowns] == ["值钱"]
    assert "金色" in spec.unknowns[0]["ask"]
    assert spec.pickup.mode == "all", "没说清之前不能假装成任何规则"


def test_last_task_is_reused_when_asked(prof):
    """「照上次那套，再刷两把」= 复用玩法与拾取，只改局数。"""
    last = T.TaskSpec(group_id="刷k7", group_name="刷k7", map="K7", rounds=3,
                      pickup=T.PickupRule("only", ("gold",)))
    spec, match = _parse(prof, "照上次那套，再刷两把", last=last)
    assert match.group is not None and match.group.id == "刷k7"
    assert spec.rounds == 2
    assert spec.pickup.mode == "only" and spec.pickup.colors == ("gold",)
    assert spec.reused


def test_question_is_not_a_start_command(prof):
    """「K7 怎么打」是在问问题，不是让我开跑。"""
    _, match = _parse(prof, "K7怎么打")
    assert match.group is not None            # 路由认得出来
    assert not T.looks_like_play("K7怎么打", match)
    assert T.looks_like_play("刷三局K7", match)


def test_last_task_survives_a_restart(prof):
    spec = T.TaskSpec(group_id="刷k7", group_name="刷k7", map="K7", rounds=3,
                      pickup=T.PickupRule("only", ("gold",)), text="刷三局K7只捡金色")
    T.save_last_task(prof, spec)
    again = T.load_last_task(prof)
    assert again is not None
    assert (again.rounds, again.pickup.mode, again.pickup.colors) == (3, "only", ("gold",))
    assert json.loads(T.last_task_path(prof).read_text(encoding="utf-8"))["plan"]


# ---------------------------------------------------------------- 3. 计数与停止

class _Exec:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    def execute(self, cmd) -> None:  # noqa: ANN001
        self.sent.append(cmd.model_dump())


def _world() -> gp.World:
    return gp.World(scenes={"战斗": {"tpl": "", "verdict": "positive"},
                            "结算": {"tpl": "", "verdict": "negative"}})


def _group() -> gp.Group:
    """打一局 + 点再次挑战回到第 1 步。和真实「刷一局」同构。"""
    return gp.Group(id="刷", name="刷", steps=[
        gp.Step(kind="delegate", target="farm", until="结算", timeout_s=300.0),
        gp.Step(kind="click", builtin="rechallenge", timeout_s=20.0, jump=1),
    ])


def _scene(**kw) -> SimpleNamespace:
    base = dict(ts_ms=0, in_game=True, gate_reason="skillbar", rechallenge=None,
                pillars=[], monsters=[], ground_labels=[], aframe=None)
    base.update(kw)
    return SimpleNamespace(**base)


HIT = SimpleNamespace(x=100, y=50)


def _rig(rounds: int | None = 3, pickup=None) -> tuple[T.TaskRunner, _Exec, gp.GroupRunner]:
    ex = _Exec()
    fsm = SimpleNamespace(state="SCANNING", on_scene=lambda s: None)
    runner = gp.GroupRunner(_group(), _world(), None, executor=ex, fsm=fsm)
    spec = T.TaskSpec(group_id="刷", group_name="刷", map="K7", rounds=rounds,
                      pickup=pickup or T.PickupRule())
    return T.TaskRunner(spec, runner, fsm=fsm), ex, runner


def _in_round(ts: int = 0):
    return _scene(ts_ms=ts, in_game=True)


def _settle(ts: int = 0):
    return _scene(ts_ms=ts, in_game=False, gate_reason="negative:result_panel",
                  rechallenge=HIT)


FRAME = np.zeros((10, 10, 3), np.uint8)


def test_settlement_on_screen_for_many_frames_counts_once():
    """结算页停几十帧只加一局 —— 否则一局会被数成十几局。"""
    task, ex, _ = _rig(rounds=3)
    task.tick_frame(_in_round(), FRAME)
    for i in range(40):
        task.tick_frame(_settle(ts=1000 + i * 100), FRAME)
    assert task.rounds_done == 1
    # 还没到 3 局，应该已经点了「再次挑战」继续
    assert any(c["op"] == "mouse_click" for c in ex.sent)


def test_stops_before_rechallenge_when_target_reached():
    """到数就停：第三次结算之后**不能**再点「再次挑战」。"""
    task, ex, runner = _rig(rounds=2)
    for r in range(2):
        task.tick_frame(_in_round(ts=r * 10_000), FRAME)
        task.tick_frame(_settle(ts=r * 10_000 + 1000), FRAME)
        if r == 0:
            # 第 1 局之后允许点一次，进入下一局
            task.tick_frame(_settle(ts=r * 10_000 + 1500), FRAME)
            assert any(c["op"] == "mouse_click" for c in ex.sent)
    assert task.rounds_done == 2
    assert task.done and "2/2" in task.stop_reason
    clicks = [c for c in ex.sent if c["op"] == "mouse_click"]
    assert len(clicks) == 1, f"到数后还点了 {len(clicks)} 次，应该只点第 1 局后那次"


def test_start_at_settlement_does_not_count():
    """启动时人已经站在上次结算页：那一屏不是这次打出来的。"""
    task, _, _ = _rig(rounds=2)
    task.tick_frame(_settle(ts=0), FRAME)
    assert task.rounds_done == 0
    assert task.status()["started_at_settlement"] is True
    task.tick_frame(_in_round(ts=1000), FRAME)
    task.tick_frame(_settle(ts=2000), FRAME)
    assert task.rounds_done == 1


def test_settlement_without_entering_a_round_is_not_counted():
    """断线重连回到旧结算页：没有见过进图，就不算这一局。"""
    task, _, _ = _rig(rounds=2)
    task.tick_frame(_scene(ts_ms=0, in_game=False, gate_reason="negative:x"), FRAME)
    task.tick_frame(_settle(ts=500), FRAME)
    assert task.rounds_done == 0
    assert any(e["event"] == "settlement_unverified" for e in task.log)


def test_finish_round_stops_after_this_one():
    """「打完这把就停」：当前这局正常打完，结算后不进下一局。"""
    task, ex, _ = _rig(rounds=None)
    task.tick_frame(_in_round(ts=0), FRAME)
    task.finish_round()
    assert not task.done, "还在战斗里，不能立刻停"
    task.tick_frame(_settle(ts=1000), FRAME)
    assert task.rounds_done == 1
    assert task.done and "这局打完了" in task.stop_reason
    assert not any(c["op"] == "mouse_click" for c in ex.sent)


def test_finish_round_at_settlement_stops_immediately():
    task, _, _ = _rig(rounds=None)
    task.tick_frame(_in_round(ts=0), FRAME)
    task.tick_frame(_settle(ts=1000), FRAME)      # 这局已经结算，组去点再次挑战
    task.finish_round()
    assert task.done


def test_now_stop_sends_nothing_more():
    task, ex, _ = _rig(rounds=None)
    task.tick_frame(_in_round(ts=0), FRAME)
    task.finish_now("用户喊停")
    sent = len(ex.sent)
    assert task.tick_frame(_in_round(ts=1000), FRAME) == []
    assert len(ex.sent) == sent


# ---------------------------------------------------------------- 启动入口

def test_start_task_applies_pickup_rule_and_reports_plan(prof):
    """启动时把拾取规则交给引擎，并把整句话复述给玩家。"""
    applied: list[tuple[str, tuple[str, ...]]] = []
    fsm = SimpleNamespace(state="SCANNING",
                          set_pickup_rule=lambda m, c=(): applied.append((m, tuple(c))))
    hub = SimpleNamespace(fsm=fsm, executor=_Exec(), ui_task=None)
    res = T.start_task(prof, hub, "刷三局K7，只捡金色，第三局打完就停", force=True)
    assert res["ok"], res
    assert res["rounds"] == 3
    assert applied == [("only", ("gold",))]
    assert "3 局" in res["message"] and "只捡金色" in res["message"]
    assert isinstance(hub.ui_task, T.TaskRunner)
    # 任务收尾后规则要退回"都捡"，否则会影响下一个任务
    hub.ui_task.finish_now("测试")
    assert applied[-1] == ("all", ())


def test_start_task_asks_only_the_unclear_part(prof):
    hub = SimpleNamespace(fsm=SimpleNamespace(state="SCANNING"), executor=_Exec(),
                          ui_task=None)
    res = T.start_task(prof, hub, "去K7刷三把，只捡值钱的", force=True)
    assert not res["ok"]
    assert res["need"] == "值钱" and "金色" in res["ask"]
    assert res["spec"]["rounds"] == 3 and res["spec"]["map"] == "K7"
    assert hub.ui_task is None, "没问清就不能开跑"


def test_start_task_reports_missing_template_not_success(prof):
    hub = SimpleNamespace(fsm=SimpleNamespace(state="SCANNING"), executor=_Exec(),
                          ui_task=None)
    res = T.start_task(prof, hub, "刷k7", force=False)
    assert not res["ok"] and res["gaps"]
    assert hub.ui_task is None


# ---------------------------------------------------------------- 模拟器里按要求停

def test_two_rounds_in_the_simulator_then_nothing_moves():
    """「刷两局就停」：真实 FSM + 真实执行器，两局之后不再有任何动作。

    这是路线图第一阶段的放行条件。用合成场景喂，不启服务端 —— 这条要验的是
    "到数真的停"，不是网络链路。
    """
    from autogame.config import DecisionConfig, ExecutorConfig
    from autogame.decision.fsm import DecisionEngine
    from autogame.executor import DryRunExecutor
    from autogame.protocol import ButtonHit, SceneState

    dcfg = DecisionConfig(tick_hz=2.0, approach_mode="keys")
    dcfg.autonomy.enabled = False
    dcfg.humanize.enabled = False
    ex = DryRunExecutor(ExecutorConfig(min_action_interval_ms=0,
                                       max_actions_per_sec=1000))
    eng = DecisionEngine(dcfg, ex)
    eng.start()

    runner = gp.GroupRunner(_group(), _world(), None, executor=ex, fsm=eng)
    task = T.TaskRunner(T.TaskSpec(group_id="刷", group_name="刷", map="K7", rounds=2),
                        runner, fsm=eng)

    hit = ButtonHit(x=100, y=50, w=40, h=20, score=0.9)

    def frame(ts: int, *, in_game: bool, button=None):
        return SceneState(ts_ms=ts, w=1280, h=720, character=(640, 360),
                          in_game=in_game, frame_delta=40.0, rechallenge=button)

    ts = 0
    for _ in range(2):
        for _ in range(3):                 # 局内：交给引擎自由打
            ts += 500
            task.tick_frame(frame(ts, in_game=True), FRAME)
        for _ in range(4):                 # 结算页连续多帧，只能算一局
            ts += 500
            task.tick_frame(frame(ts, in_game=False, button=hit), FRAME)
        if task.done:
            break
        ts += 500
        task.tick_frame(frame(ts, in_game=False, button=hit), FRAME)   # 点再次挑战

    assert task.rounds_done == 2, f"实际 {task.rounds_done} 局"
    assert task.done and "2/2" in task.stop_reason

    sent = len(ex.journal)
    for _ in range(10):                    # 继续观察：不许再有任何动作
        ts += 500
        task.tick_frame(frame(ts, in_game=False, button=hit), FRAME)
        task.tick_frame(frame(ts, in_game=True), FRAME)
    assert len(ex.journal) == sent, "到数之后还在动"
    assert eng.stats["rechallenges"] <= 1, "两局之间只该点一次再次挑战"


def test_resubmitting_the_same_request_keeps_progress(prof):
    """进行到第二局时重复提交原请求：进度留在第二局，不重建任务。"""
    hub = SimpleNamespace(fsm=SimpleNamespace(state="SCANNING"), executor=_Exec(),
                          ui_task=None)
    first = T.start_task(prof, hub, "刷三局K7", force=True)
    assert first["ok"], first
    task = hub.ui_task
    task.rounds_done = 2

    again = T.start_task(prof, hub, "刷三局K7", force=True)
    assert again["ok"] and again["already"]
    assert hub.ui_task is task
    assert again["rounds_done"] == 2
    assert "2" in again["message"]


def test_asking_for_more_rounds_adjusts_in_place(prof):
    """「再加两局」= 同一个玩法只改目标局数，已经打的不重来。"""
    hub = SimpleNamespace(fsm=SimpleNamespace(state="SCANNING"), executor=_Exec(),
                          ui_task=None)
    T.start_task(prof, hub, "刷三局K7", force=True)
    task = hub.ui_task
    task.rounds_done = 1

    out = T.start_task(prof, hub, "刷五局K7", force=True)
    assert out["ok"] and out["adjusted"]
    assert hub.ui_task is task
    assert task.spec.rounds == 5 and task.rounds_done == 1


def test_resubmitting_the_same_request_keeps_progress(prof):
    """进行到第二局时重复提交原请求：进度留在第二局，不重建任务。"""
    hub = SimpleNamespace(fsm=SimpleNamespace(state="SCANNING"), executor=_Exec(),
                          ui_task=None)
    first = T.start_task(prof, hub, "刷三局K7", force=True)
    assert first["ok"], first
    task = hub.ui_task
    task.rounds_done = 2

    again = T.start_task(prof, hub, "刷三局K7", force=True)
    assert again["ok"] and again["already"]
    assert hub.ui_task is task
    assert again["rounds_done"] == 2
    assert "2" in again["message"]


def test_asking_for_more_rounds_adjusts_in_place(prof):
    """「再加两局」= 同一个玩法只改目标局数，已经打的不重来。"""
    hub = SimpleNamespace(fsm=SimpleNamespace(state="SCANNING"), executor=_Exec(),
                          ui_task=None)
    T.start_task(prof, hub, "刷三局K7", force=True)
    task = hub.ui_task
    task.rounds_done = 1

    out = T.start_task(prof, hub, "刷五局K7", force=True)
    assert out["ok"] and out["adjusted"]
    assert hub.ui_task is task
    assert task.spec.rounds == 5 and task.rounds_done == 1
