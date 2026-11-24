"""现场教学：一句话 + 一次指认 → 待验证规则 → 下一次相遇时验证。

用例按《2026-11-24 现场教学设计》的验收表逐条写，每条都用"玩家能看见的结果"
当断言：有没有找回那张画面、有没有乱按、什么时候才算学会、换游戏会不会串。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autogame.lesson import (STATUS_PENDING, STATUS_VERIFIED, LessonRuntime,
                             LessonSession, Rule, RuleStore, looks_like_teaching,
                             make_rule_id, parse_instruction)
from autogame.profile import Profile

TEXT = "刚才那个是宝箱。下次走近，有交互提示再按 E"


def _profile(tmp_path, pid="game_a") -> Profile:
    root = tmp_path / pid
    (root / "lessons").mkdir(parents=True)
    (root / "templates").mkdir()
    (root / "profile.yaml").write_text(
        f"id: {pid}\nname: {pid}\nstatus: partial\nconfig: {{}}\n", encoding="utf-8")
    return Profile(id=pid, root=root)


def _frame(path: Path) -> str:
    img = np.zeros((120, 160, 3), np.uint8)
    img[40:80, 60:100] = (0, 200, 255)
    assert cv2.imwrite(str(path), img)
    return str(path)


def _scene(**kw) -> SimpleNamespace:
    base = dict(aframe=None, ground_labels=[], in_game=True)
    base.update(kw)
    return SimpleNamespace(**base)


class _Exec:
    def __init__(self, ok=True) -> None:
        self.sent: list[dict] = []
        self.ok = ok

    def execute(self, cmd) -> bool:  # noqa: ANN001
        self.sent.append(cmd.model_dump())
        return self.ok


# ---------------------------------------------------------------- 拆分

def test_instruction_is_split_into_four_things():
    d = parse_instruction(TEXT)
    assert d["target"] == "宝箱"
    assert d["action"] == {"op": "key_tap", "key": "e"}
    assert d["when"] == "交互提示"
    # 这句话没说"怎样算成功"，所以只缺这一项，而且只问这一项
    assert d["missing"] == ["success"]
    assert "宝箱" in d["ask"] and "按" in d["ask"]


def test_chatter_is_not_a_lesson():
    assert not looks_like_teaching("今天天气不错")
    assert not looks_like_teaching("以后粉色也捡")
    assert looks_like_teaching(TEXT)


# ---------------------------------------------------------------- 1. 找回"刚才"

def test_utterance_binds_to_the_frame_at_speech_time(tmp_path):
    """语音晚到几秒：按**开口时间**找画面，不能拿转写到达时的画面。"""
    p_old, p_new = _frame(tmp_path / "old.png"), _frame(tmp_path / "new.png")
    store = RuleStore(_profile(tmp_path))
    sess = LessonSession(store)
    spoken = 1_000.0
    out = sess.open(TEXT, spoken_at=spoken, frames=[
        {"path": p_new, "ts": spoken + 3},      # 转写到达之后才拍的
        {"path": p_old, "ts": spoken - 5},      # 玩家说"刚才"时看到的
    ])
    assert [c["path"] for c in out["candidates"]] == [p_old]
    assert out["need_point"] is False


def test_missing_frame_keeps_the_conditions_and_asks(tmp_path):
    """说话时目标已经离开画面：保留已听懂的条件，请他下次指认。"""
    store = RuleStore(_profile(tmp_path))
    sess = LessonSession(store)
    out = sess.open(TEXT, spoken_at=1_000.0,
                    frames=[{"path": "x.png", "ts": 1_000 - 600}])   # 10 分钟前
    assert out["need_point"] is True
    assert "宝箱" in out["ask"]
    assert out["draft"]["target"] == "宝箱"
    assert out["draft"]["action"]["key"] == "e"


def test_pointing_saves_a_sample_into_the_game_dir(tmp_path):
    shot = _frame(tmp_path / "shot.png")
    prof = _profile(tmp_path)
    sess = LessonSession(RuleStore(prof))
    sess.open(TEXT, spoken_at=1_000.0, frames=[{"path": shot, "ts": 998}])
    out = sess.point([60, 40, 40, 40])
    assert out["ok"], out
    saved = Path(out["samples"][0]["path"])
    assert saved.is_file() and saved.parent.parent == prof.root / "teaching"
    assert cv2.imread(str(saved)) is not None


# ---------------------------------------------------------------- 2/3. 确认

def _confirmed_rule(tmp_path, pid="game_a") -> tuple[RuleStore, Rule]:
    shot = _frame(tmp_path / f"{pid}_shot.png")
    store = RuleStore(_profile(tmp_path, pid))
    sess = LessonSession(store)
    sess.open(TEXT, spoken_at=1_000.0, frames=[{"path": shot, "ts": 999}])
    sess.point([60, 40, 40, 40])
    sess.draft.success = "箱盖打开"
    out = sess.confirm()
    assert out["ok"], out
    return store, store.get(out["rule"]["id"])


def test_confirm_requires_success_evidence_before_saving(tmp_path):
    shot = _frame(tmp_path / "shot.png")
    store = RuleStore(_profile(tmp_path))
    sess = LessonSession(store)
    sess.open(TEXT, spoken_at=1_000.0, frames=[{"path": shot, "ts": 999}])
    sess.point([60, 40, 40, 40])
    out = sess.confirm()
    assert not out["ok"] and out["missing"] == ["success"]
    assert store.load_all() == [], "没教全就不能落盘"


def test_confirming_the_same_lesson_twice_saves_once(tmp_path):
    store, rule = _confirmed_rule(tmp_path)
    sess = LessonSession(store)
    sess.open(TEXT, spoken_at=2_000.0, frames=[])
    sess.draft.samples = [dict(rule.samples[0])]
    sess.draft.success = "箱盖打开"
    again = sess.confirm()
    assert again["ok"]
    assert again["rule"]["id"] == rule.id
    assert again["rule"]["version"] == 1
    assert len(store.load_all()) == 1


def test_changing_a_verified_rule_needs_reverification(tmp_path):
    store, rule = _confirmed_rule(tmp_path)
    rule.status = STATUS_VERIFIED
    store.save(rule)
    rule.action = {"op": "key_tap", "key": "f"}
    changed = store.save(rule)
    assert changed.version == 2
    assert changed.status == STATUS_PENDING, "改过的规则没在新画面上验过"


# ---------------------------------------------------------------- 4/5. 试用与复核

def _runtime(rule, boxes, *, success=None, prompt=True, store=None, exec_ok=True,
             wait=3):
    ex = _Exec(exec_ok)
    rt = LessonRuntime(rule, store, find=lambda frame: list(boxes),
                       success=success, executor=ex, max_wait_frames=wait)
    return rt, ex


BOX = {"x": 100, "y": 100, "w": 40, "h": 40}


def test_two_similar_targets_are_not_guessed(tmp_path):
    """同屏两个长得一样的箱子：不猜，重新观察，一个键都不按。"""
    store, rule = _confirmed_rule(tmp_path)
    rt, ex = _runtime(rule, [BOX, {"x": 400, "y": 100, "w": 40, "h": 40}], store=store)
    events = rt.on_scene(_scene(aframe=object()))
    assert events and events[0]["event"] == "ambiguous"
    assert ex.sent == []


def test_prompt_is_required_before_pressing(tmp_path):
    """规则要求"有交互提示"：没提示时可以靠近，但按键次数必须是零。"""
    store, rule = _confirmed_rule(tmp_path)
    rt, ex = _runtime(rule, [BOX], store=store)
    for _ in range(5):
        rt.on_scene(_scene())
    assert ex.sent == [], "没有交互提示就按键 = 盲按"
    assert any(e["event"] == "waiting_prompt" for e in rt.events)

    rt.on_scene(_scene(aframe=object()))
    assert len(ex.sent) == 1 and ex.sent[0]["key"] == "e"


def test_success_evidence_marks_the_rule_verified(tmp_path):
    store, rule = _confirmed_rule(tmp_path)
    rt, ex = _runtime(rule, [BOX], success=lambda s: bool(s.in_game is False),
                      store=store)
    rt.on_scene(_scene(aframe=object()))
    assert len(ex.sent) == 1
    rt.on_scene(_scene(in_game=False))
    saved = store.get(rule.id)
    assert saved.status == STATUS_VERIFIED
    assert saved.evidence[-1]["result"] == "success"


def test_no_effect_is_recorded_without_pressing_again(tmp_path):
    """发键成功但箱盖始终没开：记一次"没验成"，不要连按。"""
    store, rule = _confirmed_rule(tmp_path)
    rt, ex = _runtime(rule, [BOX], success=lambda s: False, store=store, wait=3)
    rt.on_scene(_scene(aframe=object()))
    for _ in range(6):
        rt.on_scene(_scene(aframe=object()))
    assert len(ex.sent) == 1, "同一件物体只试一次"
    saved = store.get(rule.id)
    assert saved.status == STATUS_PENDING, "没看到成功标志就不能算学会"
    assert saved.evidence[-1]["result"] == "no_effect"


def test_executor_failure_is_not_counted_as_success(tmp_path):
    store, rule = _confirmed_rule(tmp_path)
    rt, ex = _runtime(rule, [BOX], store=store, exec_ok=False)
    rt.on_scene(_scene(aframe=object()))
    assert store.get(rule.id).evidence[-1]["result"] == "send_failed"


def test_stop_wins_and_keeps_the_draft(tmp_path):
    """教学时说"现在停"：立刻走既有停止路径，草稿保留。"""
    store, rule = _confirmed_rule(tmp_path)
    rt, ex = _runtime(rule, [BOX], store=store)
    rt.halt()
    for _ in range(3):
        rt.on_scene(_scene(aframe=object()))
    assert ex.sent == []
    assert store.get(rule.id) is not None


# ---------------------------------------------------------------- 6. 跨游戏隔离

def test_two_games_keep_separate_rules(tmp_path):
    store_a, rule_a = _confirmed_rule(tmp_path, "game_a")
    store_b, rule_b = _confirmed_rule(tmp_path, "game_b")
    assert (Path(store_a.dir) / f"{rule_a.id}.json").is_file()
    assert (Path(store_b.dir) / f"{rule_b.id}.json").is_file()
    assert Path(store_a.dir) != Path(store_b.dir)
    assert [r.id for r in store_b.load_all()] == [rule_b.id]

    # 撤销 A 的教学，B 不受影响
    assert store_a.undo(rule_a.id) is not None
    assert store_b.get(rule_b.id).action == rule_b.action


def test_undo_restores_previous_version_and_pends_it(tmp_path):
    store, rule = _confirmed_rule(tmp_path)
    rule.status = STATUS_VERIFIED
    store.save(rule)
    rule.action = {"op": "key_tap", "key": "f"}
    store.save(rule)                      # 版本 2
    back = store.undo(rule.id)
    assert back is not None
    assert back.action["key"] == "e", "撤销要退回上一版本"
    assert back.status == STATUS_PENDING


def test_rule_id_is_stable_across_entries(tmp_path):
    """同一句话从打字和语音各来一次：同一条规则，不该存两份。"""
    rid = make_rule_id("game_a", "宝箱", {"op": "key_tap", "key": "e"})
    assert rid == make_rule_id("game_a", "宝箱", {"key": "e", "op": "key_tap"})
    assert rid != make_rule_id("game_b", "宝箱", {"op": "key_tap", "key": "e"})


# ---------------------------------------------------------------- 7. 页面入口

def test_api_teaching_round_trip(tmp_path):
    """页面上：开课 → 指认 → 确认 → 列表 → 撤销。和对话共用同一课。"""
    from fastapi.testclient import TestClient

    from autogame.config import AppConfig
    from autogame.executor import DryRunExecutor
    from autogame.server.app import create_app
    from autogame.server.hub import Hub
    from autogame.vision.pipeline import VisionPipeline

    prof = _profile(tmp_path)
    shot = _frame(tmp_path / "shot.png")
    cfg = AppConfig()
    cfg.server.token = "t"
    ex = DryRunExecutor(cfg.executor)
    hub = Hub(cfg, ex, VisionPipeline(cfg.vision))
    app = create_app(cfg, hub, "", profile=prof)
    h = {"X-Token": "t"}

    start = TestClient(app).post("/api/lesson/start", headers=h, json={
        "text": "刚才那个是宝箱，有交互提示再按 E，打开后的箱盖算成功"}).json()
    assert start["draft"]["target"] == "宝箱"
    assert start["missing"] == []

    pointed = TestClient(app).post("/api/lesson/point", headers=h, json={
        "rect": [60, 40, 40, 40], "frame": shot}).json()
    assert pointed["ok"], pointed

    saved = TestClient(app).post("/api/lesson/confirm", headers=h).json()
    assert saved["ok"], saved
    rid = saved["rule"]["id"]
    assert saved["rule"]["status"] == STATUS_PENDING

    rules = TestClient(app).get("/api/lesson/rules", headers=h).json()["rules"]
    assert [r["id"] for r in rules] == [rid]

    undo = TestClient(app).post("/api/lesson/undo", headers=h, json={"id": rid}).json()
    assert undo["ok"]
    assert TestClient(app).get("/api/lesson/rules", headers=h).json()["rules"] == []


# ---------------------------------------------------------------- 7. 页面入口

def test_api_teaching_round_trip(tmp_path):
    """页面上：开课 → 指认 → 确认 → 列表 → 撤销。和对话共用同一课。"""
    from fastapi.testclient import TestClient

    from autogame.config import AppConfig
    from autogame.executor import DryRunExecutor
    from autogame.server.app import create_app
    from autogame.server.hub import Hub
    from autogame.vision.pipeline import VisionPipeline

    prof = _profile(tmp_path)
    shot = _frame(tmp_path / "shot.png")
    cfg = AppConfig()
    cfg.server.token = "t"
    ex = DryRunExecutor(cfg.executor)
    hub = Hub(cfg, ex, VisionPipeline(cfg.vision))
    app = create_app(cfg, hub, "", profile=prof)
    h = {"X-Token": "t"}

    start = TestClient(app).post("/api/lesson/start", headers=h, json={
        "text": "刚才那个是宝箱，有交互提示再按 E，打开后的箱盖算成功"}).json()
    assert start["draft"]["target"] == "宝箱"
    assert start["missing"] == []

    pointed = TestClient(app).post("/api/lesson/point", headers=h, json={
        "rect": [60, 40, 40, 40], "frame": shot}).json()
    assert pointed["ok"], pointed

    saved = TestClient(app).post("/api/lesson/confirm", headers=h).json()
    assert saved["ok"], saved
    rid = saved["rule"]["id"]
    assert saved["rule"]["status"] == STATUS_PENDING

    rules = TestClient(app).get("/api/lesson/rules", headers=h).json()["rules"]
    assert [r["id"] for r in rules] == [rid]

    undo = TestClient(app).post("/api/lesson/undo", headers=h, json={"id": rid}).json()
    assert undo["ok"]
    assert TestClient(app).get("/api/lesson/rules", headers=h).json()["rules"] == []
