"""UI 场景任务测试 —— 交易行/装备/天赋/技能 配方引擎 + 网格/高亮/行检测。

全部用合成面板帧（OpenCV 绘制）验证检测器与配方引擎，无需真实截图。
"""

import cv2
from pathlib import Path
import numpy as np
import pytest

from autogame.config import DecisionConfig, ExecutorConfig, VisionConfig
from autogame.decision.recipe import PRESET_RECIPES, RecipeRunner
from autogame.decision.fsm import DecisionEngine
from autogame.executor import DryRunExecutor
from autogame.protocol import Command, ListEntry, SceneState
from autogame.vision.ui_panels import GridConfig, detect_grid_slots, detect_text_rows

GOLD = (36, 190, 255)   # BGR 亮金


def _mk_trade_panel(highlight_idx=5):
    """合成交易行面板：4x3 物品格网格 + 价格行 + 排序/购买/确认按钮。"""
    f = np.full((720, 1280, 3), (30, 26, 24), dtype=np.uint8)
    gx, gy, cw, ch = 200, 100, 60, 60
    idx = 0
    for r in range(3):
        for c in range(4):
            x, y = gx + c * 80, gy + r * 80
            bright = GOLD if idx == highlight_idx else (90, 120, 160)
            cv2.rectangle(f, (x, y), (x + cw, y + ch), bright, -1)
            cv2.rectangle(f, (x, y), (x + cw, y + ch), (30, 30, 30), 1)
            idx += 1
    # 价格行（3 行亮色横条）
    for i, y in enumerate((430, 470, 510)):
        cv2.rectangle(f, (200, y), (620, y + 24), (120, 170, 255), -1)
    # 按钮：排序(右上) / 购买(中下) / 确认(中下) —— 带文字与边框（真实按钮有内容，
    # 纯色块模板对 TM_CCOEFF_NORMED 是零方差退化输入）
    for (x0, y0, x1, y1, label) in [
        (950, 110, 1070, 150, "SORT"),
        (520, 560, 660, 600, "BUY"),
        (520, 620, 660, 660, "OK"),
    ]:
        cv2.rectangle(f, (x0, y0), (x1, y1), (200, 160, 90), -1)
        cv2.rectangle(f, (x0, y0), (x1, y1), (40, 40, 40), 2)
        cv2.putText(f, label, (x0 + 12, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (20, 20, 20), 2)
    return f


def _crop_templates(panel, tmp_path, with_panel_anchor: bool = True):
    """从面板裁出按钮模板（模拟用户从自己截图裁剪）。

    panel_trade.png 是面板锚点：任务启动前用它确认"面板真的打开了"。
    缺它时配方启动会被预检拒绝（避免空转假成功）。
    """
    for name, (x0, y0, x1, y1) in {
        "sort.png": (950, 110, 1070, 150),
        "buy.png": (520, 560, 660, 600),
        "confirm.png": (520, 620, 660, 660),
    }.items():
        cv2.imwrite(str(tmp_path / name), panel[y0:y1, x0:x1])
    if with_panel_anchor:
        # 面板锚点取标题栏（稳定不变的区域）
        cv2.imwrite(str(tmp_path / "panel_trade.png"), panel[10:50, 150:640])
    return tmp_path


GRID = GridConfig(roi=[180, 90, 400, 250], cell_min=30, cell_max=90)


# ---------------- 网格槽位检测 ----------------

def test_grid_slots_detected_and_highlighted():
    panel = _mk_trade_panel(highlight_idx=5)
    slots = detect_grid_slots(panel, GRID)
    assert len(slots) >= 10, f"4x3 网格应检出 ≥10 槽位，实际 {len(slots)}"
    # 高亮槽（第 5 号，金色）应被标记
    hl = [s for s in slots if s.highlighted]
    assert len(hl) >= 1, "必须标记高亮槽位"
    hl = hl[0]
    expect_x = 200 + (5 % 4) * 80 + 30
    expect_y = 100 + (5 // 4) * 80 + 30
    assert abs(hl.x - expect_x) <= 10 and abs(hl.y - expect_y) <= 10


def test_grid_slots_empty_roi():
    panel = np.full((720, 1280, 3), (30, 26, 24), dtype=np.uint8)
    assert detect_grid_slots(panel, GRID) == []


# ---------------- 文本行检测 ----------------

def test_text_rows_detected():
    panel = _mk_trade_panel()
    rows = detect_text_rows(panel, [180, 410, 500, 130])
    assert len(rows) >= 3, f"应检出 3 条价格行，实际 {len(rows)}"
    ys = sorted(r["y"] for r in rows)
    assert ys[1] - ys[0] >= 30, "行间距应分开"


# ---------------- 配方引擎：trade_buy 全流程 ----------------

def test_recipe_trade_buy_completes(tmp_path):
    panel = _mk_trade_panel()
    tdir = _crop_templates(panel, tmp_path)
    ex = DryRunExecutor(ExecutorConfig(min_action_interval_ms=0, max_actions_per_sec=1000))
    runner = RecipeRunner("trade_buy", PRESET_RECIPES["trade_buy"], GRID,
                          templates_dir=tdir, step_timeout_ms=6000, executor=ex,
                          rows_roi=[180, 410, 500, 130])
    ts = 1000
    for _ in range(8):
        runner.tick(panel, ts)
        ts += 1000
        if runner.done:
            break
    assert runner.done and not runner.failed, f"配方应完成: {runner.failed} log={runner.log[-4:]}"
    clicks = [j for j in ex.journal if j["op"] == "mouse_click"]
    assert len(clicks) == 4, f"应有 4 次点击（排序/行/购买/确认），实际 {len(clicks)}"
    # 第 2 次点击 = 价格首行（最低价）
    assert abs(clicks[1]["x"] - 410) <= 30 and abs(clicks[1]["y"] - 442) <= 20
    # 第 3 次点击 = 购买按钮中心
    assert abs(clicks[2]["x"] - 590) <= 10 and abs(clicks[2]["y"] - 580) <= 10


def test_recipe_times_out_when_button_missing(tmp_path):
    """按钮模板存在但画面上没有该按钮 → 单步超时 → 任务失败并报告步骤。"""
    panel = _mk_trade_panel()
    tdir = _crop_templates(panel, tmp_path)
    # 画面换成空面板（无按钮）
    blank = np.full((720, 1280, 3), (30, 26, 24), dtype=np.uint8)
    ex = DryRunExecutor(ExecutorConfig(min_action_interval_ms=0, max_actions_per_sec=1000))
    runner = RecipeRunner("trade_buy", PRESET_RECIPES["trade_buy"], GRID,
                          templates_dir=tdir, step_timeout_ms=1500, executor=ex)
    ts = 1000
    for _ in range(5):
        runner.tick(blank, ts)
        ts += 1000
        if runner.done:
            break
    assert runner.done and runner.failed, "无按钮必须失败并报告"
    assert "超时" in runner.failed


def test_all_presets_exist():
    assert set(PRESET_RECIPES.keys()) == {"trade_buy", "equip_best",
                                          "talent_alloc", "skill_swap"}


def test_ground_label_detection_on_real_frame():
    """真实 tartarus 帧：地面掉落标签（黄条）检出。"""
    from autogame.vision.detector import Detector, ROOT_TEMPLATES
    fp = Path("tests/fixtures/frames/tar_0150.png")
    if not fp.exists():
        fp = Path("assets/frames/tar_0150.png")
    frame = cv2.imread(str(fp))
    assert frame is not None
    det = Detector(VisionConfig(), ROOT_TEMPLATES if ROOT_TEMPLATES.exists() else None)
    st = det.process(frame, 1000)
    assert len(st.ground_labels) >= 3, f"标签密集帧应检出 ≥3 个掉落标签，实际 {len(st.ground_labels)}"
    for e in st.ground_labels:
        assert 0 < e.x < 1280 and 0 < e.y < 720


def test_ground_label_walk_fsm():
    """FSM：无光柱 → 地面标签连续 400ms 可见 → 点击标签下方走位。"""
    eng_cfg = DecisionConfig(tick_hz=10.0)
    eng_cfg.autonomy.enabled = False  # 只验证防抖：自主探索会产生无关走位命令
    ex = DryRunExecutor(ExecutorConfig(min_action_interval_ms=0, max_actions_per_sec=1000))
    eng = DecisionEngine(eng_cfg, ex)
    eng.start()

    def scene(ts, labels=True):
        return SceneState(
            ts_ms=ts, w=1280, h=720, character=(640, 360),
            pillars=[],
            ground_labels=[ListEntry(x=700, y=400, w=120, h=20)] if labels else [],
            frame_delta=50.0,
        )

    eng.on_scene(scene(1000))
    eng.on_scene(scene(1500))   # ≥400ms → 点击
    clicks = [j for j in ex.journal if j["op"] == "mouse_click"]
    assert len(clicks) == 1
    assert clicks[0]["x"] == 700 and clicks[0]["y"] == 400
    assert eng.stats["label_walks"] == 1

    # 防抖：闪烁消失不点击
    ex2 = DryRunExecutor(ExecutorConfig(min_action_interval_ms=0, max_actions_per_sec=1000))
    eng2 = DecisionEngine(eng_cfg, ex2)
    eng2.start()
    eng2.on_scene(scene(1000))
    eng2.on_scene(scene(1200, labels=False))
    assert len(ex2.journal) == 0


# ---------------- 启动前模板预检 ----------------

def test_missing_templates_reported(tmp_path):
    """缺面板锚点 → 预检必须报出来（不再静默跳过）。"""
    panel = _mk_trade_panel()
    _crop_templates(panel, tmp_path, with_panel_anchor=False)
    runner = RecipeRunner("trade_buy", PRESET_RECIPES["trade_buy"], GRID,
                          templates_dir=tmp_path)
    assert runner.missing_templates() == ["panel_trade.png"]


def test_missing_templates_all_reported_when_empty_dir(tmp_path):
    """空模板目录 → 4 个模板全部缺失，且顺序稳定（面板锚点在前）。"""
    runner = RecipeRunner("trade_buy", PRESET_RECIPES["trade_buy"], GRID,
                          templates_dir=tmp_path)
    assert runner.missing_templates() == [
        "panel_trade.png", "sort.png", "buy.png", "confirm.png"]


def test_no_missing_when_all_present(tmp_path):
    """模板齐备 → 预检通过，且能解析出真实路径。"""
    panel = _mk_trade_panel()
    _crop_templates(panel, tmp_path)
    runner = RecipeRunner("trade_buy", PRESET_RECIPES["trade_buy"], GRID,
                          templates_dir=tmp_path)
    assert runner.missing_templates() == []
    assert runner.template_path("sort.png") is not None


def test_corrupt_template_blocks_recipe(tmp_path):
    (tmp_path / "confirm.png").write_bytes(b"broken")
    runner = RecipeRunner("确认", [{"click_button": "confirm.png"}], GRID, tmp_path)
    assert runner.missing_templates() == ["confirm.png"]
    assert runner.tick(_mk_trade_panel(), 0) == []
    assert runner.done and runner.failed and runner.step_i == 0


def test_recipe_rejected_action_stays_on_failed_step(tmp_path):
    ex = DryRunExecutor(ExecutorConfig())
    ex.action_gate = lambda: False
    runner = RecipeRunner("测试", [{"key": "d"}], GRID, tmp_path, executor=ex)
    assert runner.tick(None, 0) == []
    assert runner.done and runner.failed and runner.step_i == 0


def test_recipe_wait_can_start_at_timestamp_zero(tmp_path):
    runner = RecipeRunner("等待", [{"wait_ms": 500}], GRID, tmp_path)
    runner.tick(None, 0)
    runner.tick(None, 500)
    assert runner.done and not runner.failed


def test_recipe_next_slot_waits_for_a_different_highlight(tmp_path):
    panel = _mk_trade_panel()
    steps = [{"click_slot": {"highlighted": True}},
             {"click_slot": {"highlighted": True, "next": True}}]
    runner = RecipeRunner("选天赋", steps, GRID, tmp_path)
    assert runner.tick(panel, 0)
    assert runner.tick(panel, 100) == []
    assert runner.step_i == 1
    assert runner.tick(_mk_trade_panel(highlight_idx=7), 200)
    assert runner.done and not runner.failed


async def test_ui_task_uses_the_frame_that_produced_its_scene(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from autogame.config import AppConfig
    from autogame.server.hub import Hub
    from autogame.vision.pipeline import VisionPipeline

    cfg = AppConfig()
    cfg.server.event_log = str(tmp_path / "events.jsonl")
    hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
    panel = _mk_trade_panel()
    jpeg = cv2.imencode(".jpg", panel)[1].tobytes()
    newer = cv2.imencode(".jpg", np.zeros_like(panel))[1].tobytes()
    received = []
    successor = object()

    def tick(scene, frame):
        received.append((scene.ts_ms, frame))
        hub.ui_task = successor

    hub.ui_task = SimpleNamespace(wants_scene=True, tick_frame=tick, done=True,
                                  failed="", name="test", step_i=1, steps=[{}])
    # 模拟新帧恰好在视觉检测结束、UI 任务执行之前抵达。
    monkeypatch.setattr(hub, "_note_scene", lambda scene: setattr(hub, "_latest_jpeg", newer))
    completed = asyncio.Event()
    monkeypatch.setattr(hub, "health_tick", lambda elapsed: completed.set())
    import time
    captured_ts = int(time.time() * 1000) & 0xFFFFFFFF
    hub._pending = (jpeg, captured_ts)
    hub._decide_event.set()
    worker = asyncio.create_task(hub.decision_loop())
    try:
        await asyncio.wait_for(completed.wait(), timeout=5)
    finally:
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
    ts, frame = received[0]
    assert ts == captured_ts
    assert np.array_equal(frame, cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
    assert hub.ui_task is successor


@pytest.mark.parametrize("sends_input", [False, True])
async def test_slow_action_keeps_seeing_frames_and_skips_superseded_results(
        tmp_path, monkeypatch, sends_input):
    import asyncio
    import threading
    import time
    from types import SimpleNamespace

    from autogame.config import AppConfig
    from autogame.server.hub import Hub
    from autogame.vision.pipeline import VisionPipeline

    cfg = AppConfig()
    cfg.server.event_log = str(tmp_path / "events.jsonl")
    hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
    loop = asyncio.get_running_loop()
    started, finished, first_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release = threading.Event()
    observed = asyncio.Queue()
    acted = []
    timestamp = int(time.time() * 1000) & 0xFFFFFFFF

    def recognize(frame, ts):
        hub._last_bgr = frame
        return SimpleNamespace(ts_ms=ts)

    def tick(scene, frame):
        acted.append((scene.ts_ms, frame))
        if len(acted) == 1:
            loop.call_soon_threadsafe(started.set)
            release.wait(timeout=5)
            if sends_input:
                hub.executor.sent += 1
        else:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(hub, "process_pending", recognize)
    monkeypatch.setattr(hub, "_note_scene", lambda scene: observed.put_nowait(scene.ts_ms))
    hub.ui_task = SimpleNamespace(wants_scene=True, tick_frame=tick, done=False, failed="")
    monkeypatch.setattr(hub, "health_tick", lambda elapsed: first_done.set())
    worker = asyncio.create_task(hub.decision_loop())
    try:
        for index in range(3):
            hub._frame_seq += 1
            hub._pending = (bytes([index]), timestamp + index)
            hub._decide_event.set()
            assert await asyncio.wait_for(observed.get(), 2) == timestamp + index
            if index == 0:
                await asyncio.wait_for(started.wait(), 2)
        assert acted == [(timestamp, bytes([0]))]
        release.set()
        expected = 2
        if sends_input:
            await asyncio.wait_for(first_done.wait(), 2)
            expected = 3
            hub._frame_seq += 1
            hub._pending = (bytes([3]), timestamp + 3)
            hub._decide_event.set()
        await asyncio.wait_for(finished.wait(), 2)
        assert acted == [(timestamp, bytes([0])), (timestamp + expected, bytes([expected]))]
        stats = hub.snapshot()
        assert stats["scenes_replaced"] == 1
        assert stats["scenes_before_input"] == int(sends_input)
    finally:
        release.set()
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
