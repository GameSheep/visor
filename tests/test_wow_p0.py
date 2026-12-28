import csv
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tools import wow_p0 as p0
from tools.wow_p0_report import build_report, _performance


@pytest.mark.skipif(sys.platform != "win32", reason="Windows foreground capture")
def test_session_and_rebuild(tmp_path, monkeypatch):
    from visor.agent import capture
    from visor.executor import windows_local

    demo = p0.demo
    clock = SimpleNamespace(t=0.)
    clock.perf_counter = lambda: clock.t
    clock.sleep = lambda dt: setattr(clock, "t", clock.t + dt)
    monkeypatch.setattr(demo, "time", clock)
    desktop = Mock()
    user = desktop.user
    user.GetForegroundWindow.return_value = 1
    user.GetWindowThreadProcessId.side_effect = lambda h, p: setattr(p._obj, "value", os.getpid())
    user.GetCursorPos.return_value = False
    desktop.region.return_value = (0, 0, 320, 240)
    desktop.foreground_exe.side_effect = lambda: "other.exe" if 2 <= clock.t < 4 else "wow.exe"

    def state(vk):
        if vk == demo.VK_F12:
            return 32768 if clock.t > 7 else 0
        if vk == demo.VK_F8:
            return 32768 if 5 < clock.t < 5.2 else 0
        if vk == demo.VK_F9:
            return 32768 if 5.5 < clock.t < 5.6 or 6 < clock.t < 6.1 else 0
        if vk == ord("A"):
            return 32768 if 5.7 < clock.t < 5.9 else 0
        if vk == ord("W"):
            return 32768 if clock.t < 1 else 0
        return 0
    user.GetAsyncKeyState.side_effect = state
    monkeypatch.setattr(windows_local, "Desktop", lambda: desktop)
    cap = Mock()
    cap.grab.return_value = np.full((240, 320, 3), 75, dtype=np.uint8)
    monkeypatch.setattr(capture, "MsseCapture", lambda region: cap)
    mouse = Mock()
    mouse.drain.return_value = (0, 0, 0)
    monkeypatch.setattr(demo, "RawMouseObserver", lambda: mouse)
    monkeypatch.setattr(demo, "_beep", Mock())
    monkeypatch.setattr(demo, "_lamp_to_dict", lambda frame: dict(
        v2=True, q_rows=True, q_key=42, q_rem=int(clock.t < 1), dead=clock.t > 6.5))
    assert p0.main(["--out-dir", str(tmp_path)]) == 0
    folder = next(tmp_path.glob("*/environment.json")).parent
    a = folder / "analysis"
    report = json.loads((a / "report.json").read_text(encoding="utf-8"))
    assert report["issues"] == []
    assert 52 <= report["frames"] == report["video_frames"] <= 57
    assert report["counts"]["session_pause"] == 2
    assert report["counts"]["session_resume"] == 3
    assert "A" not in report["keys"]
    assert report["estimated_misses"] == 0
    assert report["performance"]["game"]["observed_s"] > 0
    events = {e["kind"]: e for e in report["timeline"]}
    assert {"暂停", "任务剩余变化", "死亡标志出现"} <= events.keys()
    assert abs(events["手动标记"]["video_s"] - 3) < .15
    assert "performance.jsonl" in (folder / "checksums.sha256").read_text()
    assert p0.main(["--report-dir", str(folder)]) == 0
    with (tmp_path / "comparisons.csv").open(encoding="utf-8-sig") as src:
        row, = csv.DictReader(src)
        assert row["eligible"] == "0" and row["independent"] == "NA"
    assert (a / "report.html").is_file()
    assert (tmp_path / "sessions.csv").is_file()


def test_partial_archive(tmp_path):
    for name in ("one", "two"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "frames.jsonl").write_text('{"t_ms":0}\n{"t_ms":4000}\n{"t')
        page = build_report(folder)
        r = json.loads(page.with_suffix(".json").read_text(encoding="utf-8"))
        assert r["status"] == "无有效录像"
        assert r["frames"] == 2 and r["lamps"] == 0
        assert any("第 3 行无效" in i for i in r["issues"])
        assert {e["kind"] for e in r["timeline"]} == {"采集间隔过长"}
    with (tmp_path / "sessions.csv").open(encoding="utf-8-sig") as src:
        assert len(list(csv.DictReader(src))) == 2


def test_ignore_pauses_and_process_changes():
    samples = [dict(t_ms=i * 1000, active=i != 2, game=dict(pid=pid, cpu_s=i / 2, rss_mib=2))
               for i, pid in enumerate([1, 1, 1, 1, 2, 2])]
    assert _performance(samples, "game") == dict(samples=5, cpu_s=1, cores=.5, observed_s=2, rss_p95=2)


def test_disk_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(p0.shutil, "disk_usage", lambda path: SimpleNamespace(free=100))
    assert p0.Monitor(tmp_path, Mock()).poll(0, False) == "low_disk"


def test_sustained_signals_are_reported_once(tmp_path):
    folder = tmp_path / "demo"
    folder.mkdir()
    lamp = dict(v2=True, has_coords=True, x=42, y=12)
    with (folder / "frames.jsonl").open("w") as stream:
        for t in range(0, 10000, 100):
            stream.write(json.dumps(dict(t_ms=t, keys=["W"], near_black=t < 4000,
                                         lamp=lamp if t >= 4000 else None)) + "\n")
    r = json.loads(build_report(folder).with_suffix(".json").read_text(encoding="utf-8"))
    assert sorted(e["kind"] for e in r["timeline"]) == sorted(
        ["灯条缺失", "画面接近全黑", "持续前进但坐标未变"])
