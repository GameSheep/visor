"""End-to-end tests for real Office (docx/xlsx/pptx/csv/calc/files) and Multi-Genre Gaming capabilities."""
from __future__ import annotations

import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from autogame import game_tools, office_tools
from autogame.assistant.desktop import DesktopAssistant, intent
from autogame.config import AppConfig
from autogame.decision.recipe import ALL_RECIPES, EXTENDED_RECIPES, PRESET_RECIPES
from autogame.desktop_posts import PostQueue
from autogame.executor import DryRunExecutor
from autogame.gui_agent import (
    AgentAction,
    BUILTIN_SKILLS,
    GuiAgentExecutor,
    RiskLevel,
    SkillLibrary,
    classify_risk,
)
from autogame.gui_agent.benchmark import SimDesktop
from autogame.input.scheme import PRESETS, preset
from autogame.server.app import create_app
from autogame.server.hub import Hub
from autogame.vision.pipeline import VisionPipeline
from autogame.vision.webgame_page import candidate, page_choices, prompt_key


# ═══════════════════════ 1. Native Office Engine (Word/Excel/PPT/CSV/Files/Calc) ═══════════════════════

def test_docx_xlsx_csv_pptx_roundtrip_and_table_analysis(tmp_path):
    # Word (.docx) create & read back paragraphs + table
    docx_p = office_tools.create_docx(
        tmp_path / "weekly.docx",
        "项目周报",
        ["本周完成了自动化办公模块。", "下周计划推进多游戏测试。"],
        table=[["模块", "进度"], ["办公引擎", "100%"], ["游戏预设", "9套"]],
    )
    assert docx_p.exists()
    doc_text = office_tools.read_document(str(docx_p))
    assert "【Word 文档】" in doc_text and "项目周报" in doc_text and "办公引擎 | 100%" in doc_text

    # Excel (.xlsx) create, read back, and deterministic numeric table analysis
    xlsx_p = office_tools.create_xlsx(
        tmp_path / "sales.xlsx",
        [
            ["部门", "销售额", "订单数"],
            ["华东", 12000.5, 40],
            ["华南", 8000.5, 25],
            ["华北", 10000, 35],
        ],
        sheet_name="Q4销售",
    )
    assert xlsx_p.exists()
    sheet_preview = office_tools.read_document(str(xlsx_p))
    assert "Q4销售" in sheet_preview and "华东" in sheet_preview

    analysis = office_tools.analyze_table(str(xlsx_p))
    assert "合计=30,001.00" in analysis
    assert "均值=10,000.33" in analysis
    assert "合计=100.00" in analysis

    filtered = office_tools.analyze_table(str(xlsx_p), keyword="华东")
    assert "数据行数：1" in filtered and "合计=12,000.50" in filtered

    # CSV UTF-8-SIG create & analyze
    csv_p = office_tools.create_csv(tmp_path / "items.csv", [["品名", "价格"], ["键盘", 299], ["鼠标", 199]])
    csv_analysis = office_tools.analyze_table(str(csv_p))
    assert "合计=498.00" in csv_analysis

    # Minimal valid PPTX reading
    pptx_p = tmp_path / "deck.pptx"
    slide1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>第一页：年度规划</a:t></a:r></a:p>"
        "<a:p><a:r><a:t>核心目标：提效 300%</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
    )
    with zipfile.ZipFile(pptx_p, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", slide1)
    ppt_out = office_tools.read_document(str(pptx_p))
    assert "【PPT 演示文稿】" in ppt_out and "第一页：年度规划" in ppt_out and "提效 300%" in ppt_out


def test_office_report_file_search_organize_and_safe_math(tmp_path):
    rep = office_tools.create_office_report("meeting", "敲定下周上线窗口；张工负责回归测试；周五评审", output_dir=tmp_path / "reports")
    assert Path(rep["docx_path"]).exists() and Path(rep["md_path"]).exists()
    assert "张工负责回归测试" in office_tools.read_document(rep["docx_path"])

    # File search & non-destructive folder organize preview
    (tmp_path / "报价单.xlsx").write_bytes(b"x")
    (tmp_path / "截图.png").write_bytes(b"y")
    (tmp_path / "合同.docx").write_bytes(b"z")
    found = office_tools.find_files("报价", directory=str(tmp_path))
    assert len(found) == 1 and found[0]["name"] == "报价单.xlsx"

    preview = office_tools.organize_folder_preview(str(tmp_path))
    assert "仅预览，未移动任何文件" in preview and "表格" in preview and "图片" in preview and "文档" in preview

    # Safe AST arithmetic calculator (supports Chinese operators, percentages, rejects code injection)
    assert office_tools.safe_eval_math("(120 + 80) × 85%").endswith("= 170")
    assert office_tools.safe_eval_math("avg(10, 20, 30)").endswith("= 20")
    with pytest.raises(ValueError):
        office_tools.safe_eval_math("__import__('os').system('echo hi')")


# ═══════════════════════ 2. Multi-Genre Game Presets, Recipes, Vision & HUD ═══════════════════════

def test_all_9_game_presets_are_conflict_free_and_extended_recipes_valid():
    assert len(PRESETS) >= 9
    expected = {
        "tli_pc", "wow", "arpg_diablo", "action_3d", "moba_rts",
        "turn_based", "webgame_idle", "sandbox_survival", "fps_tps",
    }
    assert expected.issubset(set(PRESETS.keys()))

    for name in expected:
        sch = preset(name)
        assert sch.errors() == [], f"Preset {name} has fatal key conflicts: {sch.errors()}"

    report = game_tools.format_game_presets_report()
    assert "9 套跨品类游戏操作方案" in report and "action_3d" in report and "turn_based" in report

    assert set(PRESET_RECIPES.keys()) == {"trade_buy", "equip_best", "talent_alloc", "skill_swap"}
    assert {"daily_checkin", "bag_salvage", "quest_claim", "dungeon_rechallenge", "revive_town"}.issubset(set(EXTENDED_RECIPES.keys()))
    assert len(ALL_RECIPES) == len(PRESET_RECIPES) + len(EXTENDED_RECIPES)


def test_game_hud_analyzer_and_running_game_detector():
    # Black loading screen
    black = np.zeros((360, 640, 3), dtype=np.uint8)
    assert game_tools.analyze_game_hud(black)["state"] == "loading_or_black"

    # Letterboxed cutscene
    cut = np.full((360, 640, 3), 100, dtype=np.uint8)
    cut[:35, :] = 0
    cut[-35:, :] = 0
    assert game_tools.analyze_game_hud(cut)["state"] == "cutscene_letterbox"

    # Active game screen with red HP bar (top-left) and blue MP bar (bottom)
    active = np.full((360, 640, 3), (60, 70, 65), dtype=np.uint8)
    active[20:42, 20:180] = (15, 20, 235)     # vivid red HP bar in BGR
    active[310:330, 150:320] = (235, 100, 10)  # vivid blue MP bar in BGR
    info = game_tools.analyze_game_hud(active)
    assert info["state"] == "active_screen"
    assert info["hp_ratio_est"] is not None and info["hp_ratio_est"] > 0.2
    assert info["mp_ratio_est"] is not None and info["mp_ratio_est"] > 0.2

    # Running game detector
    games = game_tools.detect_running_games([
        (1, "explorer.exe", "桌面"),
        (2, "b1-Win64-Shipping.exe", "黑神话：悟空"),
        (3, "StarRail.exe", "崩坏：星穹铁道"),
    ])
    assert [g["recommended_preset"] for g in games] == ["action_3d", "turn_based"]


def test_enhanced_webgame_page_prompts_and_safety_filters():
    assert prompt_key("按F交互") == "F"
    assert prompt_key("按E对话") == "E"
    assert prompt_key("按ESC关闭") == "ESCAPE"
    assert prompt_key("按空格继续") == "SPACE"

    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    box = (200, 200, 320, 230)
    assert candidate(frame, [("一键领取", box)]) == ("一键领取", box)
    assert candidate(frame, [("免费复活", box)]) == ("免费复活", box)
    # Must ALWAYS reject paid revive, top-up, and high-tier salvage
    for dangerous in ("原地复活", "首充礼包", "分解红装", "VIP特权"):
        assert page_choices(frame, [(dangerous, box)]) == []


# ═══════════════════════ 3. Built-in 60+ Skills Catalog & GUI Agent Office/Game Actions ═══════════════════════

def test_builtin_skills_reaches_60_plus_and_matches_office_and_game_goals(tmp_path):
    assert len(BUILTIN_SKILLS) >= 60
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=True)
    assert len(lib.load_all()) == len(BUILTIN_SKILLS)

    cases = [
        ("帮我读一下桌面的Word合同文档总结要点", "office_read_docx_summary"),
        ("分析一下这个Excel销售报表算出总和均值", "office_read_excel_analyze"),
        ("帮我写一份本周工作周报", "office_write_weekly_report"),
        ("整理一下今天的会议纪要待办清单", "office_write_meeting_minutes"),
        ("帮我整理桌面散落的文件分类归档", "office_batch_organize_folder"),
        ("在钉钉工作群回复一下同事消息", "office_dingtalk_feishu_reply"),
        ("帮我做一下游戏每日签到和清日常领奖励", "game_daily_quests_checkin"),
        ("游戏打Boss副本先查攻略再打", "game_dungeon_boss_strategy"),
        ("帮我用技能连招打怪清怪", "game_combat_skill_rotation"),
        ("星穹铁道回合制战斗帮忙出牌决策", "game_turn_based_battle"),
        ("整理一下游戏背包换上更强装备", "game_inventory_and_gear"),
        ("角色死了卡墙了怎么免费复活脱困", "game_death_recovery_and_stuck"),
        ("看看游戏交易行拍卖行查一下物价", "game_trade_auction_check"),
    ]
    for goal, expected_name in cases:
        hits = [c.name for c, _ in lib.match_guidance(goal, limit=4)]
        assert expected_name in hits, f"Expected {expected_name} in {hits} for '{goal}'"


def test_gui_agent_executes_office_tool_game_hud_key_hold_and_key_sequence(tmp_path, monkeypatch):
    from autogame.gui_agent import windows_driver as wd

    # Executor end-to-end with SimDesktop
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=True)
    driver = SimDesktop()
    steps = iter([
        {"action": "office_tool", "scope": "calc", "query": "100*1.15", "confidence": 0.96},
        {"action": "game_hud", "scope": "hud", "confidence": 0.95},
        {"action": "key_hold", "keys": "w", "timeout": 0.6, "confidence": 0.92},
        {"action": "key_sequence", "keys": "q,w,e,r", "confidence": 0.92},
        {"action": "done", "result": "办公核算与游戏连招均执行完成", "confidence": 1.0},
    ])
    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs", fast_decide=lambda _c: next(steps))
    out = ex.run("测试办公与游戏新动作", task_id="og1")
    assert out.status == "done"
    ops = [op for op, _ in driver.history]
    assert ops == ["office_tool", "game_hud", "key_hold", "key_sequence"]

    # WindowsDesktopDriver real execution of key_hold (always releases key), key_sequence, office_tool, game_hud
    key_events = []
    monkeypatch.setattr(wd, "Desktop", lambda: SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: "game.exe",
        window_title=lambda _h: "黑神话：悟空",
        cursor=lambda: (100, 100),
        region=lambda _h: (0, 0, 1280, 720),
        press=lambda kind, code, down: key_events.append((kind, code, down)),
        user=SimpleNamespace(GetForegroundWindow=lambda: 1),
    ))
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *ks: key_events.append(("combo", ks)))
    monkeypatch.setattr(wd.time, "sleep", lambda _s: None)
    monkeypatch.setattr(wd, "grab_desktop_bgr", lambda: np.full((240, 320, 3), 80, dtype=np.uint8))

    drv = wd.WindowsDesktopDriver()
    ok_h, note_h = drv.execute(AgentAction(action="key_hold", keys="w", timeout=0.5, confidence=0.9))
    assert ok_h and "held W" in note_h
    assert key_events[0][2] is True and key_events[-1][2] is False  # guaranteed release

    key_events.clear()
    ok_s, note_s = drv.execute(AgentAction(action="key_sequence", keys="q,w,e", confidence=0.9))
    assert ok_s and "q -> w -> e" in note_s
    assert len(key_events) == 3

    ok_c, note_c = drv.execute(AgentAction(action="office_tool", scope="calc", query="50*4", confidence=0.98))
    assert ok_c and "200" in note_c

    ok_g, note_g = drv.execute(AgentAction(action="game_hud", scope="hud", confidence=0.95))
    assert ok_g and "画面状态" in note_g

    # Risk check: office_tool & game_hud are SAFE
    assert classify_risk(AgentAction(action="office_tool", scope="read_doc", target="合同.docx", confidence=0.95))[0] == RiskLevel.SAFE
    assert classify_risk(AgentAction(action="game_hud", scope="hud", confidence=0.95))[0] == RiskLevel.SAFE


# ═══════════════════════ 4. Desktop Assistant Intents & Server Office/Game APIs ═══════════════════════

def test_desktop_assistant_office_and_game_intents(tmp_path, monkeypatch):
    monkeypatch.setattr("autogame.assistant.desktop.data", lambda *p: tmp_path.joinpath(*p))
    monkeypatch.setattr("autogame.office_tools.data", lambda *p: tmp_path.joinpath(*p))
    asst = DesktopAssistant(PostQueue(tmp_path / "posts"))

    csv_p = office_tools.create_csv(tmp_path / "budget.csv", [["项目", "费用"], ["服务器", 500], ["域名", 100]])

    # Intent checks
    assert intent(f"读取文档 {csv_p}")[0] == "read_doc"
    assert intent(f"分析表格 {csv_p}")[0] == "analyze_table"
    assert intent("算一下 (500+100)*2")[0] == "calc"
    assert intent("写周报：完成办公引擎；完成游戏预设")[0] == "office_report"
    assert intent("游戏方案")[0] == "game_presets"
    assert intent("检测游戏")[0] == "detect_games"

    # Execution checks
    r_calc = asst.handle(intent("算一下 (500+100)*2"), "s1")
    assert r_calc["ok"] and "1,200" in r_calc["reply"]

    r_ana = asst.handle(intent(f"分析表格 {csv_p}"), "s1")
    assert r_ana["ok"] and "合计=600.00" in r_ana["reply"]

    r_rep = asst.handle(intent("写周报：完成办公引擎；完成游戏预设"), "s1")
    assert r_rep["ok"] and ".docx" in r_rep["reply"]

    r_gp = asst.handle(intent("游戏方案"), "s1")
    assert r_gp["ok"] and "9 套跨品类游戏操作方案" in r_gp["reply"]


def test_server_office_and_game_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    cfg = AppConfig()
    cfg.server.require_token = True
    cfg.server.token = "tok123"
    hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
    app = create_app(cfg, hub, "<html></html>", profile=None)
    client = TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-Token": "tok123"})

    xlsx_p = office_tools.create_xlsx(tmp_path / "kpi.xlsx", [["姓名", "分数"], ["张三", 92], ["李四", 88]])

    r_read = client.get("/api/office/read", params={"path": str(xlsx_p)})
    assert r_read.status_code == 200 and "张三" in r_read.json()["content"]

    r_ana = client.get("/api/office/analyze", params={"path": str(xlsx_p)})
    assert r_ana.status_code == 200 and "合计=180.00" in r_ana.json()["report"]

    r_calc = client.post("/api/office/calc", json={"expression": "92 + 88"})
    assert r_calc.status_code == 200 and "180" in r_calc.json()["result"]

    r_rep = client.post("/api/office/report", json={"kind": "weekly", "content": "完成核心交付；零线上故障"})
    assert r_rep.status_code == 200 and Path(r_rep.json()["docx_path"]).exists()

    r_gp = client.get("/api/game/presets")
    assert r_gp.status_code == 200
    gp_body = r_gp.json()
    assert len(gp_body["presets"]) >= 9 and "daily_checkin" in gp_body["recipes"]
