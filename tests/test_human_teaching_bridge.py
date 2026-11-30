"""End-to-end tests for the unified Human-Teaching, Live-Update & Neural Config bridge."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autogame.config import AppConfig, load_config, runtime_overlay_path
from autogame.executor import DryRunExecutor
from autogame.gui_agent import (
    AgentAction,
    BoundedMemory,
    EpisodicMemory,
    GuiAgentExecutor,
    InstinctLayer,
    SkillLibrary,
)
from autogame.gui_agent.executor import DesktopDriver
from autogame.human_teaching import HumanKnowledgeHub
from autogame.instinct import InstinctSignal
from autogame.server.app import create_app
from autogame.server.hub import Hub
from autogame.vision.pipeline import VisionPipeline

TOKEN = "teach-test-token"


def _make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, AppConfig, Path]:
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    base_cfg = tmp_path / "config.yaml"
    base_cfg.write_text("decision:\n  tick_hz: 2.0\n", encoding="utf-8")
    cfg = load_config(base_cfg)
    cfg.server.token = TOKEN
    cfg.executor.min_action_interval_ms = 0
    cfg.executor.max_actions_per_sec = 1000
    hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
    app = create_app(cfg, hub, "<h1>dash</h1>", config_path=str(base_cfg))
    return TestClient(app), cfg, base_cfg


def test_evolve_note_works_without_profile_and_propagates_all_tiers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    c, cfg, _ = _make_client(tmp_path, monkeypatch)
    r = c.post(
        "/api/evolve/note",
        json={
            "scope": "跑跑卡丁车",
            "when": "进入发卡急弯车速过快",
            "todo": "提前0.3秒松油门入漂，不要死按前进键",
            "promote_instinct": True,
            "instinct_keys": "r",
        },
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["ok"] is True
    assert data["instinct_promoted"] is True
    assert "MEMORY.md" in data["propagated"]
    assert "episodic_lessons.json" in data["propagated"]
    assert any("game_memory" in p for p in data["propagated"])
    assert any("strategy_evolution" in p for p in data["propagated"])
    assert any("conditioned_reflexes.json" in p for p in data["propagated"])

    root = tmp_path / "logs" / "real_videos"
    assert (root / "human_notes.json").exists()
    assert (root / "HUMAN_TEACHING.md").exists()
    assert "提前0.3秒松油门入漂" in (root / "MEMORY.md").read_text(encoding="utf-8")
    assert "跑跑卡丁车" in (root / "HUMAN_TEACHING.md").read_text(encoding="utf-8")

    # Unsafe hotkey must NEVER be promoted into Tier-0 spinal reflex, while Brain note still succeeds
    r_bad = c.post(
        "/api/evolve/note",
        json={
            "scope": "通用",
            "when": "遇到弹窗",
            "todo": "尝试危险按键",
            "promote_instinct": True,
            "instinct_keys": "ctrl+alt+delete",
        },
    )
    assert r_bad.status_code == 200
    d_bad = r_bad.json()
    assert d_bad["ok"] is True
    assert d_bad["instinct_promoted"] is False
    assert "安全限制" in d_bad["instinct_message"]


def test_game_guides_and_live_supplement_append_without_erasing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    c, _, _ = _make_client(tmp_path, monkeypatch)

    # 1. Save initial game guide
    r1 = c.post("/api/game-guides", json={"game": "淘宝", "text": "搜索商品后必须按销量排序，不要点广告位。"})
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["ok"] is True
    assert "MEMORY.md" in d1["sync"]["propagated"]

    # 2. Live supplement appends without erasing original guide
    r2 = c.post(
        "/api/teaching/supplement",
        json={
            "target": "淘宝",
            "category": "pitfall",
            "text": "遇到登录滑块弹窗时立即交由人工处理，不要连续刷新",
            "update_guide": True,
            "run_evolution": True,
        },
    )
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert d2["ok"] is True
    assert d2["guide_updated"] is True
    assert "evolution" in d2

    guides = c.get("/api/game-guides").json()["guides"]
    assert "按销量排序" in guides["淘宝"]
    assert "登录滑块弹窗" in guides["淘宝"]

    # 3. Overview aggregates notes, guides, champions, and memory stats
    ov = c.get("/api/teaching/overview").json()
    assert ov["ok"] is True
    assert len(ov["notes"]) == 1
    assert any(ch["name"] == "淘宝" for ch in ov["champions"])
    assert ov["memory_stats"]["entries"] >= 2

    # 4. Universal /api/evolve/run works without legacy profile
    r_run = c.post("/api/evolve/run", json={"use_model": False})
    assert r_run.status_code == 200
    assert r_run.json()["ok"] is True
    assert r_run.json()["mode"] == "universal"


def test_delete_note_and_reflex_protects_innate_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    c, _, _ = _make_client(tmp_path, monkeypatch)
    created = c.post(
        "/api/evolve/note",
        json={
            "scope": "通用",
            "when": "弹出广告浮窗",
            "todo": "按 Esc 关闭",
            "promote_instinct": True,
            "instinct_keys": "escape",
        },
    ).json()
    note_id = created["note"]["id"]
    reflex_name = created["note"]["instinct_reflex_name"]
    assert reflex_name

    # Cannot delete innate survival reflex
    r_innate = c.delete("/api/teaching/reflex/innate_human_takeover")
    assert r_innate.status_code == 400

    # Deleting the note cleans up its linked conditioned reflex too
    r_del = c.delete(f"/api/teaching/note/{note_id}")
    assert r_del.status_code == 200
    assert r_del.json()["reflex_removed"] is True

    ov = c.get("/api/teaching/overview").json()
    assert all(n["id"] != note_id for n in ov["notes"])
    assert all(rf["name"] != reflex_name for rf in ov["conditioned_reflexes"])


def test_neural_config_live_patch_and_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    c, cfg, base_cfg = _make_client(tmp_path, monkeypatch)

    # Patch neural.* & neural.instinct.* live with zero restart required
    r = c.post(
        "/api/config",
        json={
            "patch": {
                "neural": {
                    "always_summarize": False,
                    "max_eval_retries": 4,
                    "human_teaching_recall": True,
                    "instinct": {
                        "anti_lock_enabled": False,
                        "game_hp_threshold": 0.35,
                        "game_stuck_seconds": 2.5,
                    },
                },
                "learner": {"interval_s": 30.0},
            }
        },
    )
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["ok"] is True
    assert res["restart_required"] == []
    assert cfg.neural.always_summarize is False
    assert cfg.neural.max_eval_retries == 4
    assert cfg.neural.instinct.anti_lock_enabled is False
    assert cfg.neural.instinct.game_hp_threshold == 0.35
    assert cfg.learner.interval_s == 30.0

    # Out-of-bounds value rejected atomically
    r_bad = c.post("/api/config", json={"patch": {"neural": {"instinct": {"game_hp_threshold": 5.0}}}})
    assert r_bad.status_code == 400
    assert cfg.neural.instinct.game_hp_threshold == 0.35

    # Survives full config reload via config.runtime.yaml overlay
    assert runtime_overlay_path(base_cfg).exists()
    reloaded = load_config(base_cfg)
    assert reloaded.neural.always_summarize is False
    assert reloaded.neural.max_eval_retries == 4
    assert reloaded.neural.instinct.game_hp_threshold == 0.35
    assert reloaded.neural.instinct.game_stuck_seconds == 2.5
    assert reloaded.learner.interval_s == 30.0

    # InstinctLayer honors config toggles
    layer_off = InstinctLayer.default_desktop(enabled=False)
    assert layer_off.list_rules() == []
    layer_no_antilock = InstinctLayer.default_desktop(anti_lock_enabled=False, auto_dismiss_help=False)
    resp = layer_no_antilock.evaluate(InstinctSignal(domain="desktop", observations_text="移动云电脑锁屏提示：18s后自动锁屏"))
    assert resp == []


class _StubDriver(DesktopDriver):
    def __init__(self, win_title: str = "Chrome - 淘宝网"):
        self._win = win_title
        self._frame = np.zeros((100, 160, 3), dtype=np.uint8)

    def screenshot(self) -> np.ndarray:
        return self._frame.copy()

    def active_window(self) -> str:
        return self._win

    def state(self) -> dict[str, Any]:
        return {"active_window": self._win, "url": "https://s.taobao.com"}

    def observe_elements(self) -> list[str]:
        return [f"前台窗口: {self._win}", "按钮: 按销量排序"]

    def execute(self, action: AgentAction) -> tuple[bool, str]:
        self._frame[:] = 120
        return True, f"ok:{action.action}"

    def cursor_pos(self) -> tuple[int, int]:
        return (100, 100)

    def release_all(self) -> None:
        return None


def test_gui_executor_recalls_human_notes_and_guides_immediately(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    root = tmp_path / "logs" / "real_videos"
    ep = EpisodicMemory(root / "episodic.json")
    mem = BoundedMemory(root / "MEMORY.md")
    hub = HumanKnowledgeHub(root, episodic=ep, memory=mem)

    # Human teaches both a note and a guide
    from autogame.game_guides import save_guide

    save_guide("淘宝", "搜机械键盘后优先点销量排序并排除广告")
    hub.sync_game_guide("淘宝", "搜机械键盘后优先点销量排序并排除广告")
    hub.add_or_update_note("搜索结果出现直播推广卡片", "跳过推广卡片，只提取真实商品价格", scope="淘宝")

    seen_ctx: dict[str, Any] = {}

    def _decider(ctx: dict[str, Any]) -> dict[str, Any]:
        seen_ctx.update(ctx)
        return {"action": "done", "result": "已按人工经验完成整理", "confidence": 0.99}

    ex = GuiAgentExecutor(
        driver=_StubDriver("Chrome - 淘宝网"),
        skills=SkillLibrary(root / "skills", seed_defaults=False),
        log_root=root / "logs",
        deepseek_decide=_decider,
        episodic=ep,
        memory=mem,
        human_hub=hub,
    )
    out = ex.run("去淘宝搜机械键盘并整理前5个价格", task_id="test_human_recall")
    assert out.status == "done"
    prompt_text = seen_ctx.get("text", "")
    lessons_summary = (seen_ctx.get("fields") or {}).get("lessons_summary", "")
    assert "跳过推广卡片" in prompt_text
    assert "排除广告" in prompt_text
    assert "跳过推广卡片" in lessons_summary
    assert "排除广告" in lessons_summary


def test_settings_html_exposes_neural_config_and_supplement_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    c, _, _ = _make_client(tmp_path, monkeypatch)
    html = c.get("/settings").text
    assert 'key:"neural"' in html
    assert "neural.always_summarize" in html
    assert "neural.instinct.game_hp_threshold" in html
    assert "/api/teaching/supplement" in html
    assert "/api/teaching/overview" in html
    assert "evNoteInstinct" in html


def test_omni_compiler_routes_all_intents_with_undo_and_workbench_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    c, cfg, _ = _make_client(tmp_path, monkeypatch)

    # 1. Live config intent via natural Chinese + 1-click undo patch
    r_cfg = c.post("/api/omni", json={"text": "关掉防锁屏"})
    assert r_cfg.status_code == 200, r_cfg.text
    d_cfg = r_cfg.json()
    assert d_cfg["ok"] is True and d_cfg["intent"] == "config"
    assert cfg.neural.instinct.anti_lock_enabled is False
    assert d_cfg["undo"]["kind"] == "config_patch"

    # Undo config change
    r_undo = c.post("/api/config", json={"patch": d_cfg["undo"]["patch"]})
    assert r_undo.status_code == 200
    assert cfg.neural.instinct.anti_lock_enabled is True

    # Numeric threshold via natural language
    r_hp = c.post("/api/omni", json={"text": "把游戏急救血量改到 35%"})
    assert r_hp.status_code == 200
    assert abs(cfg.neural.instinct.game_hp_threshold - 0.35) < 1e-6

    # 2. Conditioned spinal reflex intent via natural language
    r_ref = c.post("/api/omni", json={"text": "遇到弹窗广告就秒按 Esc 关掉"})
    assert r_ref.status_code == 200, r_ref.text
    d_ref = r_ref.json()
    assert d_ref["ok"] is True and d_ref["intent"] == "reflex"
    assert d_ref["instinct_promoted"] is True
    assert d_ref["undo"]["kind"] == "delete_note"

    # 3. Teaching + inline post-task correction intent
    r_teach = c.post(
        "/api/omni",
        json={
            "text": "以后淘宝搜完商品跳过推广卡片，直接按销量排序",
            "context_goal": "去淘宝搜机械键盘",
        },
    )
    assert r_teach.status_code == 200, r_teach.text
    d_teach = r_teach.json()
    assert d_teach["ok"] is True and d_teach["intent"] == "teach"
    assert d_teach["scope"] == "淘宝"

    # 4. Multi-line guide paste -> auto-ingest
    guide_blob = "跑跑卡丁车攻略：\n1. 发卡急弯提前减速入漂\n2. 长直道集满氮气立刻释放\n3. 不要贴内墙太死防止减速"
    r_ing = c.post("/api/omni", json={"text": guide_blob})
    assert r_ing.status_code == 200, r_ing.text
    d_ing = r_ing.json()
    assert d_ing["ok"] is True and d_ing["intent"] == "ingest"
    assert d_ing["scope"] == "跑跑卡丁车"
    assert d_ing["clauses"] >= 3

    # 5. Review intent
    r_rev = c.post("/api/omni", json={"text": "立即复盘"})
    assert r_rev.status_code == 200
    assert r_rev.json()["intent"] == "review"

    # 6. Unified /api/workbench/state aggregates everything in 1 call
    ws = c.get("/api/workbench/state").json()
    assert ws["ok"] is True
    assert ws["neural"]["instinct"]["game_hp_threshold"] == pytest.approx(0.35)
    assert len(ws["teaching"]["notes"]) >= 3
    assert len(ws["teaching"]["conditioned_reflexes"]) >= 1
    assert "跑跑卡丁车" in ws["teaching"]["guides"]
    assert isinstance(ws["skills"], list)

