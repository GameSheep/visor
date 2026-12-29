"""纯画面模式：弹窗误判自救与调试截图。"""

from __future__ import annotations

import numpy as np

from visor.games.wow_classic.agent import WoWFieldAgent
from visor.games.wow_classic.state import WorldSnapshot


def _dialog_snap(now: float) -> WorldSnapshot:
    snap = WorldSnapshot(now=now)
    snap.ui.screen_mode = "quest_dialog"
    snap.ui.hud_visible = True
    snap.self_state.hp_pct = 100.0
    snap.self_state.posture = "standing"
    return snap


def test_modal_click_is_throttled_and_escalates_to_escape():
    agent = WoWFieldAgent()
    hits = {"accept": (900, 700), "hud": (75, 100)}
    now = 10.0
    clicks = 0
    escaped = False
    for _ in range(150):
        snap = _dialog_snap(now)
        dec = agent.step(snap, hits=hits)
        if dec.command is not None:
            agent.action_sent(dec, now)
            if dec.command.op == "mouse_click":
                clicks += 1
        if dec.reason == "modal_exhausted":
            assert dec.command is not None and dec.command.op == "key_tap"
            assert dec.command.key == "ESC"
            escaped = True
            break
        now += 0.3
    assert escaped, "phantom dialog must not be clicked forever"
    # 每次耗尽前最多 4 次点击（2 轮），而不是每帧都点
    assert 4 <= clicks <= 10


def test_save_debug_frame_writes_png_and_prunes(tmp_path):
    from visor.games.wow_classic.screen_runner import _save_debug_frame

    frame = np.zeros((48, 80, 3), dtype=np.uint8)
    paths = []
    for i in range(4):
        p = _save_debug_frame(frame, f"world/测试 {i}", directory=tmp_path, keep=2)
        assert p is not None and p.is_file()
        paths.append(p)
    remaining = sorted(tmp_path.glob("*.png"))
    assert len(remaining) == 2
    assert all(p.name.replace(".png", "").isascii() for p in remaining)
