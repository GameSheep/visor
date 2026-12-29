"""The run report must turn a raw jsonl into "why did it do that" for a human reviewer."""

from __future__ import annotations

import json

from tools.wow_run_report import _fmt_trace, explain, release_stats, session_stats, show, split_sessions, veto_summary


def test_task_report_separates_switch_requests_resumes_and_unresolved_goals(capsys):
    first = _step("2026-12-10T10:00:01.000", "QUEST_HUB", [])
    last = _step("2026-12-10T10:00:05.000", "QUEST_WAIT", [])
    last["diag"]["quest_state"] = dict(goal={"key": 9}, interruptions=["combat", "death", "ghost"],
                                      waiting="identity_conflict")
    rows = [first, dict(event="quest_reselect"), dict(event="quest_reconciled", result="stage_changed"),
            dict(event="quest_reselect"), last]
    stats = session_stats(rows)
    assert stats["quest_resumes"] == {"stage_changed": 1} and stats["reselects"] == 2
    show(stats, 1)
    out = capsys.readouterr().out
    assert "待恢复任务 9" in out and "combat → death → ghost" in out and "identity_conflict" in out


def test_task_report_shows_only_confirmed_quest_links(capsys):
    rows = [_step("2026-12-10T10:00:01.000", "DIALOG", []),
            dict(event="quest_accepted", key=9),
            dict(event="quest_chain_advanced", delivery=6, reward_seq=1, npc=3,
                 handoff_action_id="4.0", accept_action_id="9.0", key=57, remaining=1),
            _step("2026-12-10T10:00:05.000", "QUEST_HUB", [])]
    show(session_stats(rows), 1)
    out = capsys.readouterr().out
    assert out.count("任务接续") == 1
    assert "交付码 6 → 任务 57 剩余 1" in out and "4.0 → 9.0" in out


def test_release_latency_separates_failures_unknown_and_missing_measurements():
    rows = [dict(event="input_preempted", reason="combat", released=True, request_ms=i, release_ms=i*2)
            for i in range(1, 21)]
    rows.extend([dict(event="input_preempted", reason="F12", released=False, release_ms=888),
                 dict(event="input_preempted", reason="focus_loss", release_ms=999)])
    stats = release_stats(rows)
    assert (stats["confirmed"], stats["failed"], stats["unknown"]) == (20, 1, 1)
    assert stats["request_p95_ms"] == 19 and stats["release_p95_ms"] == 38
    assert release_stats(rows[-2:])["release_p95_ms"] is None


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
