"""Drive the production hotkey message loop without sending input to another app."""
from types import SimpleNamespace
from unittest.mock import Mock
import sys
import threading

import pytest


@pytest.fixture(autouse=True)
def isolated_task_data(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTOGAME_DATA', str(tmp_path))

import run_webgame


pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows message loop")


@pytest.mark.parametrize("cancel,starts", [(None, 2), ("F9", 1), ("switch", 1)])
def test_restart_while_previous_worker_drains(monkeypatch, cancel, starts):
    desktop = Mock()
    desktop.browser.return_value = 13
    rect = (20, 40, 800, 600)
    desktop.region.return_value = rect
    monkeypatch.setattr(run_webgame, "Desktop", lambda: desktop)
    monkeypatch.setattr(run_webgame, "Overlay", Mock(side_effect=AssertionError("overlay disabled")))
    sessions = []

    def new_session(cfg, profile, desktop, hwnd, region):
        stopped = threading.Event()
        session = SimpleNamespace(stopped=stopped, output=SimpleNamespace(hwnd=hwnd, region=region, held=set()),
                                  stop=stopped.set, thread=Mock(), region_label="800×600")
        session.thread.is_alive.return_value = True
        sessions.append(session)
        return session

    monkeypatch.setattr(run_webgame, "Session", new_session)
    messages = [0x77]
    def peek(msg, *unused):
        if not messages:
            return 0
        msg._obj.message = 0x0312
        msg._obj.wParam = messages.pop(0)
        return 1

    desktop.user.PeekMessageW.side_effect = peek
    tick = 0
    def advance(_):
        nonlocal tick
        tick += 1
        if tick == 1:
            messages.extend([0x77, 0x78, 0x77])
        elif tick == 2:
            assert len(sessions) == 1 and sessions[0].stopped.is_set()
            if cancel == "F9":
                messages.append(0x78)
            elif cancel == "switch":
                desktop.region.return_value = None
        elif tick == 3:
            sessions[0].thread.is_alive.return_value = False
            desktop.region.return_value = rect
        else:
            raise KeyboardInterrupt

    monkeypatch.setattr(run_webgame.time, "sleep", advance)
    with pytest.raises(KeyboardInterrupt):
        run_webgame.listen(None, None)
    assert len(sessions) == starts


def test_diagnosis_rolls_back_partial_registration(monkeypatch):
    desktop = Mock()
    desktop.user.RegisterHotKey.side_effect = [True, False]
    monkeypatch.setattr(run_webgame, "Desktop", lambda: desktop)
    assert run_webgame.diagnose() == 1
    desktop.user.UnregisterHotKey.assert_called_once_with(None, 0x78)
