import asyncio
from contextlib import nullcontext
from queue import SimpleQueue
import threading
from types import SimpleNamespace

import numpy as np

from autogame import webgame_teach as teach


def test_teaching_survives_restart_and_isolates_other_games(tmp_path):
    frame = np.random.default_rng(1).integers(0, 255, (240, 400, 3), dtype=np.uint8)
    buttons = teach.LearnedButtons(tmp_path, "原始传奇")
    assert buttons.teach(frame, 160, 100)
    saved = teach.LearnedButtons(tmp_path, "原始传奇")
    assert saved.find(frame)[1] == (160, 100)
    assert not teach.LearnedButtons(tmp_path, "另一个游戏").buttons
    assert not buttons.teach(np.zeros_like(frame), 150, 100)
    # Two vertically separated copies fit inside the local search area.
    larger = np.zeros((1000, 400, 3), dtype=np.uint8)
    sample = frame[84:116, 124:196]
    larger[400:432, 124:196] = sample
    larger[470:502, 124:196] = sample
    assert saved.find(larger) == ("", None)


def test_hotkey_sample_clicks_once_while_button_stays(monkeypatch, tmp_path, caplog):
    frame = np.random.default_rng(2).integers(0, 255, (240, 400, 3), dtype=np.uint8)
    stopped = threading.Event()
    clicks = []
    region = (10, 20, 400, 240)
    desktop = SimpleNamespace(region=lambda _: region, window_title=lambda _: "原始传奇",
                              owns_point=lambda *_: True)
    output = SimpleNamespace(region=region, desktop=desktop, hwnd=1, burst_paused=nullcontext,
                             execute=lambda cmd: clicks.append((cmd.x, cmd.y)) or True)
    sess = SimpleNamespace(stopped=stopped, output=output, frames=0, guide_status="",
                           teach_points=SimpleQueue())
    sess.teach_points.put((170, 120))
    capture = SimpleNamespace(grab=lambda: frame, close=lambda: None)
    monkeypatch.setattr(teach, "MsseCapture", lambda _: capture)
    monkeypatch.setattr(teach, "data", lambda _: tmp_path)

    async def next_frame(_):
        if sess.frames == 5:
            stopped.set()

    monkeypatch.setattr(teach.asyncio, "sleep", next_frame)
    with caplog.at_level("INFO", logger="webgame"):
        asyncio.run(teach.play_taught(sess, "原始传奇"))
    assert clicks == [(160, 100)]
    assert "已保存的按钮图像匹配" in caplog.text
    assert "窗口与标题复核通过" in caplog.text
    assert caplog.text.count("动作依据 #") == 1
