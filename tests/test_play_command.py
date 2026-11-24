"""从"说一句话"到"任务真的开始跑" —— 不经过模型。

这一组用例守的是路线图第 2 项：打字、语音、页面按钮**共用同一套启动逻辑**，
而且断网时也能开跑（模型只负责理解没见过的说法，不是启动的前置条件）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autogame import groups as gp
from autogame import task as T
from autogame import assistant as asst_mod
from autogame.config import AppConfig
from autogame.executor import DryRunExecutor
from autogame.profile import Profile
from autogame.server.hub import Hub
from autogame.vision.pipeline import VisionPipeline

LESSON = """# 手册

## 指令组 · 刷k7
- 喊作: 刷k7、打k7、k7、搬砖

1. 清怪，沿途捡掉落；2. 打完 Boss 出结算
3. 点「再次挑战」，回到第 1 步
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


def _rig(prof):
    cfg = AppConfig()
    cfg.executor.min_action_interval_ms = 0
    cfg.executor.max_actions_per_sec = 1000
    cfg.assistant.enabled = False          # 断网/没配模型：这正是要验的场景
    ex = DryRunExecutor(cfg.executor)
    hub = Hub(cfg, ex, VisionPipeline(cfg.vision))
    return cfg, hub, ex, asst_mod.build(cfg, prof, hub)


def test_play_sentence_starts_without_a_model(prof):
    """说一句就开跑，不需要模型在场。"""
    cfg, hub, ex, a = _rig(prof)
    res = a.handle("刷三局K7，只捡金色，第三局打完就停")
    assert res["source"] == "local", res
    assert res["action"]["kind"] == "command"
    assert isinstance(hub.ui_task, T.TaskRunner)
    assert hub.ui_task.spec.rounds == 3
    assert hub.ui_task.spec.pickup.mode == "only"
    assert "只捡金色" in res["reply"]
    # 规则真的交给引擎了，而不只是写在回复里
    assert hub.fsm._pickup_mode == "only" and hub.fsm._pickup_colors == ("gold",)


def test_question_does_not_start_a_task(prof):
    """「K7 怎么打」是在问，不是让我动手。"""
    cfg, hub, ex, a = _rig(prof)
    res = a.handle("K7怎么打")
    assert hub.ui_task is None
    assert res["action"] is None or res["action"].get("kind") != "command"


def test_unclear_part_is_asked_then_filled_in(prof):
    """「只捡值钱的」先问一句；回答只补这一项，地图和局数不重说。"""
    cfg, hub, ex, a = _rig(prof)
    first = a.handle("去K7刷三把，只捡值钱的")
    assert hub.ui_task is None
    assert "值钱" in first["reply"] and "金色" in first["reply"]

    second = a.handle("是金色")
    assert isinstance(hub.ui_task, T.TaskRunner)
    assert hub.ui_task.spec.rounds == 3
    assert hub.ui_task.spec.pickup.mode == "only"
    assert hub.ui_task.spec.pickup.colors == ("gold",)


def test_finish_round_is_a_local_command(prof):
    """「打完这把就停」不必等模型，而且只影响当前这局。"""
    cfg, hub, ex, a = _rig(prof)
    a.handle("刷三局K7")
    task = hub.ui_task
    assert isinstance(task, T.TaskRunner)
    res = a.handle("打完这把停")
    assert res["source"] == "local"
    assert res["action"]["kind"] == "finish_round"
    assert task.pending_stop is True
    assert task.spec.rounds == 3, "这句话只改停止时机，不该把局数改掉"


def test_now_stop_still_wins_over_everything(prof):
    cfg, hub, ex, a = _rig(prof)
    a.handle("刷三局K7")
    assert hub.ui_task is not None
    a.handle("现在停")
    assert hub.ui_task is None


def test_http_command_returns_serialisable_task(prof):
    """接口必须回 JSON（任务对象不能混进响应），而且真的挂上了任务。"""
    from fastapi.testclient import TestClient

    from autogame.server.app import create_app

    cfg, hub, ex, a = _rig(prof)
    cfg.server.token = "t"
    app = create_app(cfg, hub, "", profile=prof)
    res = TestClient(app).post("/api/command",
                               json={"text": "刷两局K7，只捡金色"},
                               headers={"X-Token": "t"})
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] and body["rounds"] == 2
    assert body["pickup"] == "只捡金色"
    assert isinstance(hub.ui_task, T.TaskRunner)

    status = TestClient(app).get("/api/task/status", headers={"X-Token": "t"}).json()
    assert status["active"] is True
    assert status["status"]["rounds_target"] == 2
    assert status["status"]["rounds_done"] == 0


def test_teaching_asks_only_what_is_missing_then_confirms(prof):
    """「刚才那个是宝箱…」先问缺的那一项；指认后确认，才落成待验证规则。"""
    import cv2
    import numpy as np

    cfg, hub, ex, a = _rig(prof)
    hub.profile = prof                      # 页面与对话共用同一课

    first = a.handle("刚才那个是宝箱，有交互提示再按E")
    assert first["action"]["kind"] == "lesson"
    assert "怎样算" in first["reply"], first["reply"]
    assert not a._desk().rules(), "没教全不该落盘"

    second = a.handle("打开后的箱盖算成功")
    assert "指一下" in second["reply"]

    shot = prof.root / "shot.png"
    img = np.zeros((80, 80, 3), np.uint8)
    img[20:60, 20:60] = (0, 200, 255)
    cv2.imwrite(str(shot), img)
    assert a._desk().point([20, 20, 40, 40], frame_path=str(shot))["ok"]

    third = a.handle("确认")
    assert third["action"]["kind"] == "lesson_confirm"
    assert "记住了" in third["reply"]
    rules = a._desk().rules()
    assert len(rules) == 1 and rules[0]["status"] == "pending"
