"""The run report must turn a raw jsonl into "why did it do that" for a human reviewer."""

from __future__ import annotations

import json

from tools.wow_run_report import _fmt_trace, explain, session_stats, split_sessions, veto_summary


def _step(ts: str, state: str, trace: list[dict], x: float = 31.0, y: float = 66.0, cmds=None) -> dict:
    return {
        "event": "step",
        "ts": ts,
        "state": state,
        "reason": f"{state} 说明",
        "why": _fmt_trace(trace),
        "snap": {"x": x, "y": y, "lvl": 3, "xp": 10, "quests": 1},
        "diag": {"hdg": 0.0, "trace": trace, "vlm_goal": {"dist_yd": 12.0}, "cv_scan": {"c": 0.8, "l": 0.2, "r": 0.7}},
        "cmds": cmds or [],
    }


def _write(tmp_path, rows: list[dict]):
    p = tmp_path / "bot.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return p


def test_veto_summary_surfaces_the_root_cause(tmp_path, capsys):
    rows = [
        {"event": "attach", "mode": "quest"},
        _step("2026-12-10T10:00:00.100", "VISION_GOAL", [
            {"g": "goal_mutes", "ok": False, "kind": "quest", "dist": 24.0, "lim": 15.0},
            {"g": "acquire", "ok": False, "veto": "绕障中"},
        ]),
        _step("2026-12-10T10:00:00.300", "VISUAL_AVOID", [
            {"g": "avoid", "ok": True, "steer": 45.0, "side": "右"},
        ], x=31.1),
        _step("2026-12-10T10:00:00.500", "VISION_DETOUR", [
            {"g": "acquire", "ok": False, "veto": "绕障中"},
            {"g": "turn", "ok": False, "veto": "上一条还在转", "rem": 0.3},
        ], x=31.2, cmds=[{"op": "key_tap", "key": "RIGHT", "hold_ms": 180}, {"op": "key_down", "key": "W"}]),
    ]
    path = _write(tmp_path, rows)
    sess = split_sessions([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()])[-1]

    veto_summary(sess)
    out = capsys.readouterr().out
    assert "绕障中" in out and "上一条还在转" in out
    # The most frequent veto must be listed first, with its count.
    first = [ln for ln in out.splitlines() if "绕障中" in ln][0]
    assert "2" in first

    explain(sess, tail=5)
    out2 = capsys.readouterr().out
    assert "决策时间线" in out2
    assert "goal_mutes✗" in out2 and "acquire✗" in out2
    assert "key_tap:RIGHT@180ms" in out2


def test_session_stats_still_counts_path_and_rotation(tmp_path):
    rows = [{"event": "attach"}]
    for i in range(4):
        rows.append(_step(f"2026-12-10T10:00:0{i}.000", "VISION_GOAL", [{"g": "steer", "ok": True}], x=31.0 + i * 0.1))
    sess = split_sessions(rows)[-1]
    stats = session_stats(sess)
    assert stats["steps"] == 4
    assert stats["net"] > 0 and stats["path"] >= stats["net"]


def test_jsonl_log_rotates_instead_of_growing_forever(tmp_path):
    """A 15 Hz decision log reaches ~1.7 MB/min: it must roll over, not fill the disk."""
    from scripts.wow_bot import _JsonlLog

    log = _JsonlLog(tmp_path / "bot.jsonl", max_mb=0.001)  # ~1 KB cap
    for i in range(60):
        log.write(event="step", i=i, why="x" * 80)
    log.close()

    assert (tmp_path / "bot.jsonl").exists()
    assert (tmp_path / "bot.jsonl.1").exists()
    assert (tmp_path / "bot.jsonl").stat().st_size < 20_000
