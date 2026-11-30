"""Tests for universal post-task summarization & dual-brain StrategyEvolver (games + general tasks)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from autogame.game_rl import ReturnConditionedLinearPolicy
from autogame.game_runtime import ExperienceReplayBuffer, GameExperienceStore
from autogame.gui_agent import (
    KART_PARAM_BOUNDS,
    AgentAction,
    BoundedMemory,
    EpisodicMemory,
    GuiAgentExecutor,
    MiniKartTrackEnv,
    RunTelemetry,
    SelfEvolver,
    SkillLibrary,
    StrategyEvolver,
    make_universal_strategist_llm,
)


@dataclass
class _StubDriver:
    window: str = "DemoApp"
    tick: int = 0

    def active_window(self) -> str:
        return self.window

    def screenshot(self) -> np.ndarray:
        frame = np.zeros((24, 24, 3), dtype=np.uint8)
        frame[:, :, 0] = (self.tick * 71) % 255
        return frame

    def observe_elements(self) -> list[str]:
        return [f"前台窗口: demo.exe ({self.window})"]

    def state(self) -> dict[str, Any]:
        return {"tick": self.tick}

    def execute(self, action: AgentAction, *, secret_value: str | None = None) -> tuple[bool, str]:
        self.tick += 1
        return True, f"ok:{action.action}"

    def release_all(self) -> None:
        pass

    def cursor_pos(self) -> tuple[int, int]:
        return (10, 10)


def test_every_task_gets_summary_and_optimal_strategy_in_executor(tmp_path):
    """EVERY task — 1-step clean win, ask_human, or multi-step — MUST produce task_summary,
    optimal_strategy, post_task_summary.md, task_summaries.md, and Champion record."""
    skills = SkillLibrary(tmp_path / "skills", seed_defaults=False)
    ep = EpisodicMemory(tmp_path / "episodic.json")
    mem = BoundedMemory(tmp_path / "MEMORY.md", budget=2000)

    llm_calls: list[dict[str, Any]] = []

    def fake_reflector(payload: dict[str, Any]) -> dict[str, Any]:
        llm_calls.append(payload)
        return {
            "summary": f"已复盘任务「{payload['goal'][:16]}」，状态={payload['status']}",
            "optimal_strategy": "直达系统查询接口，2步内完成并输出精确结果",
            "inferred_rules": ["本地信息查询优先走 system_info 0ms 链路"],
            "success_rules": ["单步 system_info 即可拿到精确磁盘/网络数据"],
            "avoid_rules": [],
        }

    evolver = SelfEvolver(
        skills=skills,
        episodic=ep,
        memory=mem,
        reflector=fake_reflector,
        history_dir=tmp_path,
        always_reflect=True,
    )

    # 1. Clean 1-step win (previously SKIPPED reflection!)
    seq_win = iter([
        {"action": "system_info", "query": "disk", "confidence": 0.95},
        {"action": "done", "result": "C盘剩余 250 GB", "confidence": 1.0},
    ])
    ex1 = GuiAgentExecutor(
        driver=_StubDriver(),
        skills=skills,
        log_root=tmp_path / "logs",
        fast_decide=lambda _c: next(seq_win),
        episodic=ep,
        memory=mem,
        evolver=evolver,
        auto_program_direct=False,
        max_steps=5,
    )
    out1 = ex1.run("查一下C盘可用空间", task_id="t_disk")
    assert out1.status == "done"
    assert len(llm_calls) == 1
    assert out1.evolution["task_summary"]
    assert "直达系统查询接口" in out1.evolution["optimal_strategy"]
    assert out1.evolution["inferred_rules"] == ["本地信息查询优先走 system_info 0ms 链路"]
    assert Path(out1.evolution["summary_path"]).is_file()
    assert any("[任务总结]" in e for e in out1.learning_events)
    assert any("[最优方案]" in e for e in out1.learning_events)

    # 2. Immediate 1-step ask_human (missing precondition) MUST ALSO be summarized!
    ex2 = GuiAgentExecutor(
        driver=_StubDriver(),
        skills=skills,
        log_root=tmp_path / "logs",
        fast_decide=lambda _c: {"action": "ask_human", "question": "请提供后台网址和凭据", "confidence": 1.0},
        episodic=ep,
        memory=mem,
        evolver=evolver,
        auto_program_direct=False,
        max_steps=5,
    )
    out2 = ex2.run("登录公司后台系统", task_id="t_admin")
    assert out2.status == "ask_human"
    assert len(llm_calls) == 2
    assert out2.evolution["task_summary"]
    assert out2.evolution["optimal_strategy"]
    assert Path(out2.evolution["summary_path"]).is_file()

    # Rolling ledger task_summaries.md contains BOTH tasks!
    summaries_md = (tmp_path / "task_summaries.md").read_text(encoding="utf-8")
    assert "t_disk" in summaries_md and "t_admin" in summaries_md
    assert "最优方案" in summaries_md


def test_strategy_evolver_champion_challenger_promote_rollback_and_safety(tmp_path):
    """Champion promotes strictly higher scores, rolls back regressions + logs pitfalls, and enforces AST safety."""
    exp = GameExperienceStore(tmp_path / "game_mem")
    mem = BoundedMemory(tmp_path / "MEMORY.md", budget=2000)
    ev = StrategyEvolver(tmp_path / "evo", experience_store=exp, memory=mem)

    # Baseline round (score = 50)
    r1, c1 = ev.summarize_and_record(
        "test_game",
        RunTelemetry(task_id="r1", goal="通关", status="completed", domain="game", score=50.0, strategy_params={"k": 0.5}),
    )
    assert r1.decision == "baseline" and c1.best_score == 50.0 and c1.version == 1

    # Better challenger (score = 72) -> PROMOTED
    r2, c2 = ev.summarize_and_record(
        "test_game",
        RunTelemetry(task_id="r2", goal="通关", status="completed", domain="game", score=72.0, strategy_params={"k": 0.8}),
    )
    assert r2.decision == "promoted" and r2.score_delta == 22.0 and c2.best_score == 72.0 and c2.params["k"] == 0.8

    # Worse challenger (score = 40) -> ROLLED BACK (champion stays at k=0.8, 72.0!)
    r3, c3 = ev.summarize_and_record(
        "test_game",
        RunTelemetry(task_id="r3", goal="通关", status="completed", domain="game", score=40.0, strategy_params={"k": 0.1}),
    )
    assert r3.decision == "rolled_back" and r3.score_delta == -32.0
    assert c3.best_score == 72.0 and c3.params["k"] == 0.8 and c3.rollbacks == 1
    assert (tmp_path / "evo" / "test_game" / "EVOLUTION.md").is_file()
    assert len(exp.recall("test_game", "回滚", limit=5)) >= 1

    # AST safety check blocks dangerous code & passes clean policy code
    ok_bad, msg_bad = StrategyEvolver.audit_policy_code("import os; os.system('del /f /q C:\\\\*')")
    assert ok_bad is False and "安全审计" in msg_bad
    ok_good, _ = StrategyEvolver.audit_policy_code("def steer(curv): return -0.5 * curv")
    assert ok_good is True


def test_racing_candidate_skips_the_run_being_summarized(tmp_path):
    evolver = StrategyEvolver(tmp_path)
    bounds = {"steer_gain": (0.45, 1.75), "max_hold_ms": (60.0, 155.0)}
    baseline = {"steer_gain": 0.92, "max_hold_ms": 105.0}

    def run(params, score):
        return evolver.summarize_and_record(
            "sandtrack",
            RunTelemetry(task_id="race", goal="one lap", status="done", domain="game", score=score,
                         strategy_params=params, metrics={"crashes": 1}),
            param_bounds=bounds,
        )[0]

    first_challenger = run(baseline, 80.0).candidate_params
    assert first_challenger["steer_gain"] == 1.04
    failed = run(first_challenger, 60.0)
    assert failed.decision == "rolled_back"
    assert failed.candidate_params not in (baseline, first_challenger)


def test_kart_dual_brain_self_evolution_improves_lap_time_and_distills_cpu_policy(tmp_path):
    """Pure-CPU MiniKartTrackEnv evolves from naive crashing survival params to fast zero-crash optimal lap
    and distills champion transitions into a microsecond CPU ReturnConditionedLinearPolicy."""
    track = MiniKartTrackEnv()
    buf = ExperienceReplayBuffer(capacity=5000, seed=42)
    policy = ReturnConditionedLinearPolicy(["cruise", "drift", "nitro"], state_dim=32)
    exp = GameExperienceStore(tmp_path / "kart_mem")
    ev = StrategyEvolver(tmp_path / "kart_evo", experience_store=exp)

    naive_params = {
        "base_throttle": 0.85,
        "drift_curvature_thresh": 0.92,  # way too late -> crashes into hairpins!
        "corner_brake_gain": 0.02,
        "nitro_straight_thresh": 0.05,
        "steer_gain": 0.45,
    }
    res = ev.evolve_loop(
        "mini_kart_circuit",
        "跑完卡丁车4弯赛道，零撞墙并尽量压低单圈时间",
        lambda p, r: track.run_lap(p, r, replay_buffer=buf),
        initial_params=naive_params,
        param_bounds=KART_PARAM_BOUNDS,
        rounds=6,
        replay_buffer=buf,
        policy=policy,
    )

    assert res["rounds"] == 6
    assert res["best_score"] > res["initial_score"] + 10.0
    assert res["champion"]["promotions"] >= 1
    assert Path(res["evolution_md"]).is_file()
    assert res["distill_metrics"].get("samples", 0) >= 20
    # Verify microsecond distilled CPU policy produces valid action
    act_pred, _ = policy.select_action({"visual_vec": [0.8, 0.5, 0.3, 1.0] + [0.0] * 28}, target_rtg=2.0)
    assert act_pred in ("cruise", "drift", "nitro")
    # Sanity check make_universal_strategist_llm returns None on missing endpoint
    assert make_universal_strategist_llm(None) is None
