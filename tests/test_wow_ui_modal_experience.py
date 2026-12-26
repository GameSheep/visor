"""模态 UI 遮挡经验（ESC 菜单 / 界面设置）的恢复与二次生效测试。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from visor.games.wow_classic.experience_coach import ExperienceMemory
from visor.games.wow_classic.screen_state import detect_screen_context
from visor.games.wow_classic.ui_recovery import ModalRecovery, UIModalMemory

REPO = Path(__file__).resolve().parents[1]
MENU_IMG = REPO / "logs" / "wow-ctm-save-after.png"
OPTIONS_IMG = REPO / "logs" / "wow-interface-after.png"
PLAIN_IMG = REPO / "logs" / "debug-frames" / "raw" / "quest-20261218-213928-223500-0000001.jpg"


def _load(path: Path):
    if not path.is_file():
        pytest.skip(f"缺少回归素材 {path}")
    img = cv2.imread(str(path))
    assert img is not None
    return img


def test_game_menu_first_default_then_second_sighting_uses_experience():
    frame = _load(MENU_IMG)
    sctx = detect_screen_context(frame)
    assert sctx.ui_modal == "game_menu"
    assert sctx.click_xy is not None

    mem = UIModalMemory()
    rec = ModalRecovery(mem, verify_s=1.0, quiet_s=1.5)
    shape = frame.shape[:2]

    # 第一次：默认动作 = 点最下面的「返回游戏」按钮
    d1 = rec.observe(sctx, shape, now=100.0)
    assert d1.command is not None and d1.command["op"] == "mouse_click"
    assert d1.command["x"] == sctx.click_xy[0] and d1.command["y"] == sctx.click_xy[1]
    assert d1.source == "default"
    assert d1.modal == "game_menu"
    assert d1.action_key == "click:0.50,0.64"

    # 0.5s 内界面还在：只等待，不重复发动作
    d_hold = rec.observe(sctx, shape, now=100.5)
    assert d_hold.command is None and d_hold.hold is True

    # 1s 后菜单消失：记为成功并进入安静期（不马上叫教练）
    plain_ctx = detect_screen_context(_load(PLAIN_IMG))
    assert plain_ctx.ui_modal == "none"
    d_ok = rec.observe(plain_ctx, shape, now=101.2)
    assert d_ok.learned == (d1.action_key, True)
    assert d_ok.learn_counts == (1, 0)
    assert d_ok.command is None and d_ok.hold is True  # quiet window

    # 第二次同一界面：直接复用已验证动作（经验生效）
    rec2 = ModalRecovery(mem, verify_s=1.0, quiet_s=1.5)
    d2 = rec2.observe(sctx, shape, now=200.0)
    assert d2.command is not None
    assert d2.source == "experience"
    assert d2.action_key == d1.action_key
    assert (d2.wins, d2.fails) == (1, 0)


def test_options_esc_fails_then_click_close_button_wins():
    frame = _load(OPTIONS_IMG)
    sctx = detect_screen_context(frame)
    assert sctx.ui_modal == "system_options"
    assert sctx.click_xy is not None
    shape = frame.shape[:2]

    mem = UIModalMemory()
    rec = ModalRecovery(mem, verify_s=1.0, quiet_s=1.5)

    # 第一次默认按 ESC
    d1 = rec.observe(sctx, shape, now=10.0)
    assert d1.command["op"] == "key_tap" and d1.command["key"] == "ESC"
    assert d1.source == "default"

    # 1.2s 后设置页仍在：ESC 记失败，并在同一次里换成点击右上角关闭按钮
    d_fail = rec.observe(sctx, shape, now=11.2)
    assert d_fail.learned == ("key:ESC", False)
    assert d_fail.learn_counts == (0, 1)
    assert d_fail.command is not None and d_fail.command["op"] == "mouse_click"
    assert d_fail.command["x"] == sctx.click_xy[0] and d_fail.command["y"] == sctx.click_xy[1]
    assert d_fail.action_key.startswith("click:")
    assert d_fail.source == "default"  # 该点击动作此前还没有战绩

    # 点击后设置页消失：点击动作记成功
    plain_ctx = detect_screen_context(_load(PLAIN_IMG))
    d_ok = rec.observe(plain_ctx, shape, now=12.4)
    assert d_ok.learned == (d_fail.action_key, True)

    # 第二次再遇到设置页：老经验 ESC 0胜1负，点击 1胜0负 → 直接用点击
    rec2 = ModalRecovery(mem)
    d2 = rec2.observe(sctx, shape, now=50.0)
    assert d2.source == "experience"
    assert d2.action_key == d_fail.action_key
    assert d2.command["op"] == "mouse_click"


def test_plain_frame_never_issues_ui_action():
    frame = _load(PLAIN_IMG)
    sctx = detect_screen_context(frame)
    assert sctx.ui_modal == "none"
    rec = ModalRecovery(UIModalMemory())
    d = rec.observe(sctx, frame.shape[:2], now=5.0)
    assert d.command is None and d.hold is False and d.learned is None


def test_ui_modals_persist_through_experience_memory(tmp_path):
    p = tmp_path / "experiences.json"
    mem = ExperienceMemory(p)
    mem.ui_modals.record("game_menu", "click:0.50,0.63", True)
    mem.ui_modals.record("game_menu", "click:0.50,0.63", True)
    mem.ui_modals.record("game_menu", "key:ESC", False)
    mem.dirty = True
    mem.save(p)

    mem2 = ExperienceMemory(p)
    acts = mem2.ui_modals.modals["game_menu"]
    assert acts["click:0.50,0.63"] == {"wins": 2, "fails": 0}
    assert acts["key:ESC"] == {"wins": 0, "fails": 1}
    # 旧字段（recipes 等）依然兼容加载
    assert mem2.recipes == []


def test_decode_lamp_frame_falls_back_to_exact_v3_after_robust_miss(monkeypatch):
    import visor.games.wow_classic.lamp_state as ls

    calls = []

    def fake_v3(frame, *, robust=True):
        calls.append(robust)
        return None

    monkeypatch.setattr(ls, "read_compact_v3_strip", fake_v3)
    frame = np.zeros((960, 1280, 3), dtype=np.uint8)
    assert ls.decode_lamp_frame(frame, robust=True) is None
    assert calls[:2] == [True, False]


def test_wow_bot_lost_strip_ui_helper_emits_click_and_saves(tmp_path):
    import importlib.util
    import sys
    import types

    sys.modules.setdefault("scripts", types.ModuleType("scripts"))
    spec = importlib.util.spec_from_file_location("scripts.wow_bot", REPO / "scripts" / "wow_bot.py")
    wb = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("scripts.wow_bot", wb)
    spec.loader.exec_module(wb)

    menu = _load(MENU_IMG)
    plain = _load(PLAIN_IMG)
    emitted = []

    class _Logger:
        def __init__(self):
            self.events = []

        def write(self, **kw):
            self.events.append(kw)

    log = _Logger()
    exp = ExperienceMemory(tmp_path / "experiences.json")
    rec = ModalRecovery(exp.ui_modals, verify_s=1.0, quiet_s=1.5)

    def emit(cmd):
        emitted.append(cmd)

    # 第一次看到主菜单：默认动作点「返回游戏」，日志记录 ui_modal_action
    acted, hold = wb._ui_modal_recovery(rec, menu, 50.0, emit, log, exp)
    assert acted is True and hold is False
    assert len(emitted) == 1
    cmd = emitted[0]
    assert cmd.op == "mouse_click" and (cmd.x, cmd.y) == (640, 608)
    acts = [e for e in log.events if e.get("event") == "ui_modal_action"]
    assert len(acts) == 1 and acts[0]["modal"] == "game_menu" and acts[0]["source"] == "default"
    assert any(e.get("event") == "recovery_input" for e in log.events)

    # 等待窗口内重复看同一帧：不再发命令
    acted2, hold2 = wb._ui_modal_recovery(rec, menu, 50.4, emit, log, exp)
    assert acted2 is False and hold2 is True and len(emitted) == 1

    # 菜单消失：记成功并写盘，主意不立刻恢复输出
    acted3, hold3 = wb._ui_modal_recovery(rec, plain, 51.2, emit, log, exp)
    assert acted3 is False and hold3 is True
    learns = [e for e in log.events if e.get("event") == "ui_modal_learn"]
    assert len(learns) == 1 and learns[0]["success"] is True and learns[0]["wins"] == 1
    saved = ExperienceMemory(tmp_path / "experiences.json")
    assert saved.ui_modals.modals["game_menu"]["click:0.50,0.64"] == {"wins": 1, "fails": 0}

    # 安静期过后新的恢复机（模拟重启）第二次遇到同一菜单：复用经验动作
    rec2 = ModalRecovery(saved.ui_modals, verify_s=1.0, quiet_s=1.5)
    acted4, hold4 = wb._ui_modal_recovery(rec2, menu, 80.0, emit, log, exp)
    assert acted4 is True and hold4 is False
    last = [e for e in log.events if e.get("event") == "ui_modal_action"][-1]
    assert last["source"] == "experience" and last["action_key"] == "click:0.50,0.64"
    assert len(emitted) == 2
