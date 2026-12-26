"""Regression & unit tests for all P2 platform-side self-learning fixes.

Covers:
  1. `visor/evolve.py:score_generation` actually validating & executing `gen.rules_path`.
  2. `visor/lesson.py` + `visor/server/hub.py`: auto-arming `pending` rules and promoting to `verified` in `Hub.tick_lessons`.
  3. `visor/human_teaching.py`: `delete_note()` purging ALL 4 downstream stores + `overview()` reading `runs_total` & `timestamp`.
  4. `visor/strategy_evolver.py`: `deterministic_task_summary()` natively tuning `STK_PARAM_BOUNDS` + atomic writes.
  5. `visor/gui_agent/memory.py`: atomic writes + `delete_lessons_by_sig()`.
"""

from __future__ import annotations

from types import SimpleNamespace
import json

import cv2
import numpy as np
import yaml

from visor.config import AppConfig
from visor.evolve import Generation, score_generation
from visor.executor import DryRunExecutor
from visor.games.supertuxkart.driver import DEFAULT_STK_PARAMS, STK_PARAM_BOUNDS
from visor.gui_agent.memory import BoundedMemory, EpisodicMemory
from visor.human_teaching import HumanKnowledgeHub
from visor.lesson import LessonDesk, LessonRuntime, STATUS_PENDING, STATUS_VERIFIED
from visor.profile import Profile
from visor.server.hub import Hub
from visor.strategy_evolver import RunTelemetry, StrategyEvolver, deterministic_task_summary


def _make_profile(tmp_path):
    root = tmp_path / "profiles" / "demo"
    (root / "templates").mkdir(parents=True)
    (root / "evolve" / "gen-001").mkdir(parents=True)
    img_path = root / "sample.png"
    img = np.full((240, 320, 3), 80, dtype=np.uint8)
    cv2.imwrite(str(img_path), img)
    labels = root / "labels.json"
    labels.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "file": str(img_path),
                        "scene": "demo",
                        "strict": True,
                        "expect": {"in_game": False},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return Profile(
        id="demo",
        root=root,
        name="Demo",
        game="demo",
        _templates_dir="templates",
        _labels="labels.json",
    )


def test_evolve_score_generation_validates_and_loads_rules_yaml(tmp_path):
    profile = _make_profile(tmp_path)
    gen = Generation("gen-001", profile.root / "evolve" / "gen-001")

    # 1) Invalid rules.yaml MUST fail score_generation (never silently pass with ratio=1.0!)
    gen.rules_path.write_text(
        yaml.safe_dump({"rules": [{"id": "bad", "when": {"fact": "nonexistent_fact", "op": "==", "value": True},
                                   "then": {"action": "totally_fake_action"}}]}),
        encoding="utf-8",
    )
    bad_res = score_generation(profile, gen)
    assert bad_res["ratio"] == 0.0
    assert bad_res["rules_loaded"] == 0
    assert bad_res["rules_errors"]

    # 2) Valid rules.yaml MUST be loaded and exercised inside score_generation
    gen.rules_path.write_text(
        yaml.safe_dump(
            {
                "rules": [
                    {
                        "id": "r_recover_out",
                        "when": {"fact": "in_game", "op": "==", "value": False},
                        "then": {"action": "wait", "params": {}},
                        "why": "test valid rule",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    ok_res = score_generation(profile, gen)
    assert ok_res["rules_errors"] == []
    assert ok_res["rules_loaded"] == 1
    assert ok_res["ratio"] == 1.0


def test_hub_tick_lessons_auto_arms_and_verifies_pending_rule(tmp_path):
    profile = _make_profile(tmp_path)
    cfg = AppConfig()
    ex = DryRunExecutor(cfg.executor)
    hub = Hub(cfg, ex, pipeline=SimpleNamespace())
    hub.profile = profile

    # Create a distinctive template crop and save a confirmed pending rule via LessonDesk
    frame_with_box = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame_with_box, (100, 80), (140, 120), (30, 210, 240), -1)
    cv2.circle(frame_with_box, (120, 100), 10, (10, 40, 200), -1)
    crop_path = profile.root / "teaching" / "box_crop.png"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(crop_path), frame_with_box[80:120, 100:140])

    desk = hub.lesson_desk()
    assert desk is not None
    desk.start("刚才那个是宝箱，有交互提示就按E，箱盖打开消失算成功")
    assert desk.session is not None
    desk.session.draft.samples.append({"path": str(crop_path), "rect": [100, 80, 40, 40]})
    out = desk.confirm()
    assert out["ok"] is True
    rid = out["rule"]["id"]
    assert desk.store.get(rid).status == STATUS_PENDING

    # Tick 1: object visible with interaction prompt -> Hub auto-arms rule and executes key_tap E!
    scene_prompt = SimpleNamespace(aframe=object(), ground_labels=[])
    evs1 = hub.tick_lessons(scene_prompt, frame_with_box)
    assert any(e["event"] == "action_sent" and e["rule"] == rid for e in evs1)
    assert len(ex.journal) >= 1

    # Tick 2: box disappeared -> rule verified & persisted as STATUS_VERIFIED!
    frame_gone = np.zeros((240, 320, 3), dtype=np.uint8)
    evs2 = hub.tick_lessons(scene_prompt, frame_gone)
    assert any(e["event"] == "success" and e["rule"] == rid for e in evs2)
    assert desk.store.get(rid).status == STATUS_VERIFIED


def test_human_teaching_delete_note_purges_all_stores_and_overview_schema(tmp_path):
    hub = HumanKnowledgeHub(tmp_path)
    added = hub.add_or_update_note(
        when="看到红色警示框",
        todo="不要点击取消按钮，直接按回车确认",
        scope="SuperTuxKart",
        promote_instinct=True,
        instinct_keys="enter",
    )
    assert added["ok"] is True
    nid = added["note"]["id"]

    # Confirm all downstream stores received the entry
    assert hub.memory.recall(f"[人工经验:{nid}]")
    assert any(it.get("action_sig") == f"human_note:{nid}" for it in hub.episodic._load_lessons())
    assert len(hub.experience_store.load_entries("SuperTuxKart")) == 1
    champ = hub.strategy_evolver.load_champion("SuperTuxKart")
    assert any("看到红色警示框" in r for r in champ.inferred_rules)

    # Delete the note -> ZERO ghost entries should survive in ANY downstream store!
    deleted = hub.delete_note(nid)
    assert deleted["ok"] is True
    assert deleted["episodic_removed"] >= 1
    assert deleted["experience_removed"] == 1
    assert deleted["champion_rule_removed"] is True
    assert not hub.memory.recall(f"[人工经验:{nid}]")
    assert not any(nid in str(it.get("action_sig", "")) for it in hub.episodic._load_lessons())
    assert hub.experience_store.load_entries("SuperTuxKart") == []
    champ_after = hub.strategy_evolver.load_champion("SuperTuxKart")
    assert not any("看到红色警示框" in r for r in champ_after.inferred_rules)

    # Verify overview() reads real StrategyEvolver `runs_total` AND `timestamp` keys!
    champ_after.runs_total = 7
    champ_after.best_score = 92.5
    hub.strategy_evolver._save_champion("SuperTuxKart", champ_after)
    (tmp_path / "evolution_history.jsonl").write_text(
        json.dumps({"timestamp": "2026-12-16 09:30:00", "task_id": "t1", "goal": "race", "status": "done"}) + "\n",
        encoding="utf-8",
    )
    ov = hub.overview()
    stk_row = next(c for c in ov["champions"] if c["name"] == "SuperTuxKart")
    assert stk_row["rounds_completed"] == 7 and stk_row["runs_total"] == 7
    assert ov["recent_summaries"][0]["ts"] == "2026-12-16 09:30:00"


def test_strategy_evolver_stk_param_bounds_and_atomic_memory_writes(tmp_path):
    # 1) Crash run with real STK_PARAM_BOUNDS -> must perturb real STK keys (kd_damp, lookahead_px, max_hold_ms)
    tel_crash = RunTelemetry(
        task_id="stk_r1",
        goal="finish lap fast",
        domain="game",
        status="completed",
        score=60.0,
        metrics={"crashes": 3, "lap_time_s": 55.0},
        strategy_params=dict(DEFAULT_STK_PARAMS),
    )
    res_crash = deterministic_task_summary(tel_crash, champion=None, recent_runs=[], param_bounds=STK_PARAM_BOUNDS)
    cp = res_crash["candidate_params"]
    assert cp["kd_damp"] > DEFAULT_STK_PARAMS["kd_damp"]
    assert cp["lookahead_px"] > DEFAULT_STK_PARAMS["lookahead_px"]
    assert cp["max_hold_ms"] < DEFAULT_STK_PARAMS["max_hold_ms"]

    # 2) Clean 0-crash run -> tightens lookahead & boosts max_hold_ms / local_model_weight
    tel_clean = RunTelemetry(
        task_id="stk_r2",
        goal="finish lap fast",
        domain="game",
        status="completed",
        score=88.0,
        metrics={"crashes": 0, "lap_time_s": 42.0},
        strategy_params=dict(DEFAULT_STK_PARAMS),
    )
    res_clean = deterministic_task_summary(tel_clean, champion=None, recent_runs=[], param_bounds=STK_PARAM_BOUNDS)
    cp2 = res_clean["candidate_params"]
    assert cp2["lookahead_px"] < DEFAULT_STK_PARAMS["lookahead_px"]
    assert cp2["max_hold_ms"] > DEFAULT_STK_PARAMS["max_hold_ms"]
    assert cp2["local_model_weight"] > DEFAULT_STK_PARAMS["local_model_weight"]

    # 3) Atomic saves leave zero stray .tmp files
    ev = StrategyEvolver(tmp_path / "evolver")
    ev.summarize_and_record("STK_Track", tel_clean, param_bounds=STK_PARAM_BOUNDS)
    assert not list((tmp_path / "evolver").rglob("*.tmp"))

    bm = BoundedMemory(tmp_path / "MEMORY.md")
    ok, _ = bm.add("atomic test entry")
    assert ok and bm.recall("atomic test")
    em = EpisodicMemory(tmp_path / "episodes.json")
    em.record_lesson(outcome="success", app="WoW", action_sig="sig_1", summary="ok")
    assert em.delete_lessons_by_sig({"sig_1"}) == 1
    assert em._load_lessons() == []
    assert not list(tmp_path.rglob("*.tmp"))
