"""Tests for the expanded built-in skills catalog, GUI agent human-like actions, system tools, and desktop intents."""
from __future__ import annotations

import datetime as dt
import time
from email.message import EmailMessage
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autogame import system_tools
from autogame.assistant import desktop_services as services
from autogame.assistant.desktop import DesktopAssistant, intent
from autogame.config import AppConfig
from autogame.desktop_posts import PostQueue
from autogame.executor import DryRunExecutor
from autogame.gui_agent import (
    ActionVerifier,
    AgentAction,
    BUILTIN_SKILLS,
    CATEGORY_LABELS,
    GuiAgentExecutor,
    LocatedElement,
    RiskLevel,
    SkillCard,
    SkillLibrary,
    classify_risk,
)
from autogame.gui_agent.benchmark import SimDesktop
from autogame.server.app import create_app
from autogame.server.hub import Hub
from autogame.vision.pipeline import VisionPipeline


# ═══════════════════════ 1. Built-in Skill Library & Smart Guidance ═══════════════════════

def test_builtin_skills_catalog_richness_and_validity(tmp_path):
    assert len(BUILTIN_SKILLS) >= 30
    names = [c.name for c in BUILTIN_SKILLS]
    assert len(names) == len(set(names)), "Built-in skill names must be unique"

    # Must cover every major domain requested by the user
    categories = {c.category for c in BUILTIN_SKILLS}
    for expected_cat in ("email", "messaging", "web", "guide", "game", "time", "system", "office", "recovery", "productivity"):
        assert expected_cat in categories, f"Missing category: {expected_cat}"

    # Every single built-in skill must render cleanly when its required params are supplied
    for card in BUILTIN_SKILLS:
        assert card.category in CATEGORY_LABELS
        assert card.triggers, f"{card.name} has no triggers"
        assert card.steps, f"{card.name} has no steps"
        dummy_params = {p: f"val_{p}" for p in card.required_params()}
        actions = card.render_steps(dummy_params)
        assert actions and all(isinstance(a, AgentAction) for a in actions)

    # Disk persistence + ensure_builtin_skills idempotency
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=True)
    loaded = lib.load_all()
    assert len(loaded) == len(BUILTIN_SKILLS)
    assert lib.ensure_builtin_skills() == []
    assert lib.delete("calc_quick_compute") is True
    assert lib.ensure_builtin_skills() == ["calc_quick_compute"]


@pytest.mark.parametrize("goal,expected_skill", [
    ("现在几点了，帮我看时间", "system_check_time_date"),
    ("查一下电脑系统状态和CPU内存", "system_check_status"),
    ("看看C盘还剩多少可用空间", "system_check_disk_space"),
    ("查一下当前连的什么Wi-Fi和IP地址", "system_check_network_wifi"),
    ("看看后台有哪些进程占内存", "system_check_processes"),
    ("读取一下我刚复制的剪贴板内容", "clipboard_read_and_process"),
])
def test_zero_param_skills_match_directly_and_execute(tmp_path, goal, expected_skill):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=True)
    matches = lib.match(goal)
    assert matches, f"Expected direct match for: {goal}"
    assert matches[0][0].name == expected_skill

    driver = SimDesktop()
    ex = GuiAgentExecutor(
        driver=driver,
        skills=lib,
        log_root=tmp_path / "logs",
        fast_decide=lambda _ctx: {"action": "done", "result": "完成查询", "confidence": 1.0},
    )
    out = ex.run(goal, task_id=f"zero_{expected_skill}")
    assert out.status == "done"
    assert out.used_skill == expected_skill
    assert any(op == "system_info" for op, _ in driver.history)


@pytest.mark.parametrize("goal,expected_skill", [
    ("帮我给老板发一封邮件汇报本周进度", "email_compose_send"),
    ("看看我的网易邮箱未读账单邮件", "email_check_inbox"),
    ("回复刚才那封邮件说收到", "email_reply_message"),
    ("帮我看看QQ群最新消息", "im_qq_check_messages"),
    ("帮我回一下微信消息给文件传输助手", "im_wechat_reply_message"),
    ("去百度搜一下Python异步编程", "web_search_baidu"),
    ("帮我找一下黑神话悟空大圣残躯攻略", "game_search_guide"),
    ("在B站搜一个教程视频并全屏播放", "bilibili_search_video"),
    ("帮我启动游戏推主线过任务", "game_launch_and_play"),
    ("把桌面上的月度报表移动到归档文件夹", "file_organize_move"),
    ("在Excel里把A1到A10求和保存", "excel_edit_formula"),
    ("打开VS Code运行pytest测试", "vscode_run_command"),
    ("把剪贴板里的英文翻译成中文", "translate_selected_or_clipboard"),
])
def test_parameterized_skills_inject_guidance_sop_without_hijacking_direct_match(tmp_path, goal, expected_skill):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=True)
    guidance = lib.match_guidance(goal, limit=3)
    matched_names = [c.name for c, _ in guidance]
    assert expected_skill in matched_names, f"Expected {expected_skill} in {matched_names} for '{goal}'"

    sop_text = lib.format_guidance(guidance[0][0], guidance[0][1])
    assert "[技能参考]" in sop_text and "参考流程:" in sop_text


def test_executor_supports_progressive_load_skill_and_guidance_injection(tmp_path):
    lib = SkillLibrary(tmp_path / "skills", seed_defaults=True)
    driver = SimDesktop()
    seen_contexts: list[str] = []

    steps = iter([
        {"action": "load_skill", "target": "email_compose_send", "confidence": 0.98},
        {"action": "web_search", "query": "黑神话悟空攻略", "scope": "guide", "confidence": 0.95},
        {"action": "done", "result": "已查完攻略并加载发邮件SOP", "confidence": 1.0},
    ])

    def decider(ctx):
        seen_contexts.append(ctx["text"])
        return next(steps)

    ex = GuiAgentExecutor(driver=driver, skills=lib, log_root=tmp_path / "logs", fast_decide=decider)
    out = ex.run("帮我找黑神话悟空攻略然后发邮件给朋友", task_id="prog_skill")
    assert out.status == "done"
    # First context already contains injected SOP guidance
    assert "[技能参考]" in seen_contexts[0]
    # Second context received the full YAML SOP from load_skill
    assert "email_compose_send" in seen_contexts[1] and "ask_human" in seen_contexts[1]
    # Third context received web_search results
    assert "sim_web_search" in seen_contexts[2]


# ═══════════════════════ 2. New GUI Actions, Risk Rules & WindowsDriver ═══════════════════════

def test_new_actions_risk_classification_and_coord_guard():
    # Read-only new actions must be SAFE even if query contains sensitive words
    assert classify_risk(AgentAction(action="system_info", query="删除进程列表", confidence=0.98))[0] == RiskLevel.SAFE
    assert classify_risk(AgentAction(action="web_search", query="怎么删除多余字体", scope="web", confidence=0.92))[0] == RiskLevel.SAFE
    assert classify_risk(AgentAction(action="load_skill", target="download_and_manage_files", confidence=0.98))[0] == RiskLevel.SAFE

    # Double/right click still reject coordinates and enforce sensitive keyword checks
    assert classify_risk(AgentAction(action="right_click", target="删除全部", confidence=0.9))[0] == RiskLevel.CONFIRM_REQUIRED
    with pytest.raises(ValueError, match="像素坐标"):
        AgentAction(action="double_click", target="(100, 200)", confidence=0.9)
    with pytest.raises(ValueError, match="像素坐标"):
        AgentAction(action="right_click", target="图标", x=10, y=20, confidence=0.9)


def test_verifier_passes_readonly_system_info_and_web_search_without_frame_diff():
    v = ActionVerifier()
    same = np.zeros((40, 40, 3), dtype=np.uint8)
    assert v.verify(AgentAction(action="system_info", query="time", confidence=0.98), same, same, ok_exec=True).passed
    assert v.verify(AgentAction(action="web_search", query="python", confidence=0.92), same, same, ok_exec=True).passed
    assert not v.verify(AgentAction(action="web_search", query="python", confidence=0.92), same, same, ok_exec=False, exec_note="超时").passed


def test_windows_driver_new_actions_and_wechat_ocr(monkeypatch):
    from autogame.gui_agent import windows_driver as wd

    events: list[tuple] = []
    fg = {"hwnd": 50, "exe": "explorer.exe", "title": "桌面"}

    monkeypatch.setattr(wd, "Desktop", lambda: SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (50, 50),
        region=lambda _h: (0, 0, 1280, 800),
        move=lambda x, y: events.append(("move", x, y)),
        press=lambda kind, btn, down: events.append(("press", kind, btn, down)),
        user=SimpleNamespace(
            IsIconic=lambda _h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda _h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    ))
    monkeypatch.setattr(wd, "smooth_move", lambda _d, x, y, **_kw: (events.append(("smooth", x, y)), (50, 50))[1])
    monkeypatch.setattr(wd.time, "sleep", lambda _s: None)

    drv = wd.WindowsDesktopDriver()
    fake_rows = [
        ("报告.xlsx", (100, 100, 220, 130)),
        ("归档", (400, 300, 480, 330)),
    ]
    monkeypatch.setattr(drv, "_scan_ocr", lambda **_kw: fake_rows)
    drv._ocr_rows = list(fake_rows)

    ok_dbl, note_dbl = drv.execute(AgentAction(action="double_click", target="报告.xlsx", confidence=0.9))
    assert ok_dbl and "double-clicked" in note_dbl
    assert events.count(("press", "mouse", "left", True)) == 2

    events.clear()
    ok_r, note_r = drv.execute(AgentAction(action="right_click", target="报告.xlsx", confidence=0.9))
    assert ok_r and "right-clicked" in note_r
    assert ("press", "mouse", "right", True) in events and ("press", "mouse", "right", False) in events

    events.clear()
    ok_drag, note_drag = drv.execute(AgentAction(action="drag", from_element="报告.xlsx", to_element="归档", confidence=0.9))
    assert ok_drag and "dragged" in note_drag
    assert ("smooth", 160, 115) in events and ("smooth", 440, 315) in events

    ok_sys, note_sys = drv.execute(AgentAction(action="system_info", query="time", confidence=0.98))
    assert ok_sys and "星期" in note_sys

    # WeChat OCR spatial zoning
    wx_rows = [
        ("文件传输助手", (380, 35, 520, 62)),
        ("同事小李", (140, 180, 230, 210)),
        ("早上好", (380, 200, 480, 230)),
        ("测试已完成，请查收", (380, 520, 620, 550)),
        ("发送(S)", (900, 650, 960, 680)),
    ]
    wx_out = wd.format_wechat_ocr(wx_rows, (0, 0, 1000, 700))
    assert "【顶部当前微信会话】" in wx_out and "文件传输助手" in wx_out
    assert "测试已完成，请查收" in wx_out.split("【>>> 最底部最新消息", 1)[1]


# ═══════════════════════ 3. System Tools & Reminders ═══════════════════════

def test_system_tools_time_status_and_reminders(tmp_path):
    fixed = dt.datetime(2026, 11, 27, 14, 30, 5, tzinfo=dt.timezone(dt.timedelta(hours=8)))
    report = system_tools.current_time_report(now=fixed)
    assert "2026年11月27日" in report and "星期五" in report and "14:30:05" in report

    overview = system_tools.system_status_report("overview")
    assert "【系统概览】" in overview and "当前时间" in overview
    disk_rep = system_tools.system_status_report("disk")
    assert "【磁盘空间】" in disk_rep

    mgr = system_tools.ReminderManager(tmp_path / "reminders.json")
    r1 = mgr.add("喝水", 60, now=1000.0)
    r2 = mgr.add("开会", 600, now=1000.0)
    assert len(mgr.list_items(now=1010.0)) == 2
    due = mgr.pop_due(now=1100.0)
    assert [d["id"] for d in due] == [r1["id"]]
    assert [d["id"] for d in mgr.list_items(now=1100.0)] == [r2["id"]]
    assert mgr.cancel_all() == 1
    assert mgr.list_items(now=1100.0) == []


# ═══════════════════════ 4. Expanded DesktopAssistant Intents & Reply Mail ═══════════════════════

@pytest.mark.parametrize("text,expected_kind", [
    ("现在几点了？", "time"),
    ("今天星期几", "time"),
    ("查一下系统状态", "sysinfo"),
    ("看看C盘还剩多少空间", "sysinfo"),
    ("看看连的什么Wi-Fi", "sysinfo"),
    ("帮我找一下黑神话悟空攻略", "guide"),
    ("保存攻略到黑神话悟空", "save_guide"),
    ("回复第2封邮件说好的，明天见", "reply_mail"),
    ("回复这封邮件：收到", "reply_mail"),
    ("10分钟后提醒我开会", "remind"),
    ("查看提醒", "reminders"),
    ("取消提醒", "cancel_reminders"),
    ("你有哪些技能？", "skills"),
    ("查看技能 email_compose_send", "skill_detail"),
])
def test_new_desktop_intents_parsed_cleanly(text, expected_kind):
    parsed = intent(text)
    assert parsed is not None and parsed[0] == expected_kind, f"Got {parsed} for '{text}'"


def test_desktop_assistant_new_skills_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr("autogame.assistant.desktop.data", lambda *p: tmp_path.joinpath(*p))
    monkeypatch.setattr("autogame.game_guides.paths.data", lambda *p: tmp_path.joinpath(*p))
    asst = DesktopAssistant(PostQueue(tmp_path / "posts"))

    # Time & system
    assert "星期" in asst.handle(intent("现在几点了"), "s1")["reply"]
    assert "【系统概览】" in asst.handle(intent("查一下系统状态"), "s1")["reply"]
    assert "【磁盘空间】" in asst.handle(intent("看看磁盘空间"), "s1")["reply"]

    # Skills listing & detail
    sk_res = asst.handle(intent("你有哪些技能"), "s1")
    assert sk_res["ok"] and "email_compose_send" in sk_res["reply"] and "game_search_guide" in sk_res["reply"]
    det_res = asst.handle(intent("查看技能 game_search_guide"), "s1")
    assert det_res["ok"] and "steps:" in det_res["reply"]

    # Game guide search + save to game_guides
    monkeypatch.setattr(services, "search_web", lambda q: f"1. {q} 完整攻略\n先清小怪再打Boss\nhttps://example.com/guide")
    g_res = asst.handle(intent("帮我找一下火炬之光攻略"), "s1")
    assert g_res["ok"] and "火炬之光" in g_res["reply"] and "先清小怪再打Boss" in g_res["reply"]
    s_res = asst.handle(intent("保存攻略到火炬之光"), "s1")
    assert s_res["ok"] and "火炬之光" in s_res["reply"]

    # Reminders
    r_add = asst.handle(intent("10分钟后提醒我喝水"), "s1")
    assert r_add["ok"] and "喝水" in r_add["reply"]
    r_list = asst.handle(intent("查看提醒"), "s1")
    assert r_list["ok"] and "喝水" in r_list["reply"]
    assert asst.handle(intent("取消提醒"), "s1")["ok"]

    # Email reply requires confirmation draft and passes Re: subject
    monkeypatch.setattr(services, "mail", lambda cfg, **kw: (
        [("ref_1", "Alice <alice@example.com> ｜ 周报")] if "ref" not in kw else "周报\n请确认进度"
    ))
    monkeypatch.setattr(services, "mail_reply_info", lambda cfg, ref: ("alice@example.com", "Re: 周报"))
    delivered = []
    monkeypatch.setattr(services, "deliver", lambda cfg, ch, tgt, body, **kw: delivered.append((ch, tgt, body, kw.get("subject"))))

    assert asst.handle(intent("看看邮件"), "s1")["ok"]
    draft_res = asst.handle(intent("回复第1封邮件说进度正常"), "s1")
    assert draft_res["ok"] and "确认发送" in draft_res["reply"] and "Re: 周报" in draft_res["reply"]
    assert not delivered
    send_res = asst.handle(intent("确认发送"), "s1")
    assert send_res["ok"]
    assert delivered == [("email", "alice@example.com", "进度正常", "Re: 周报")]


# ═══════════════════════ 5. Server Skills & System Info REST APIs ═══════════════════════

def test_server_skills_and_system_info_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    cfg = AppConfig()
    cfg.server.require_token = True
    cfg.server.token = "secret_tok"
    hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
    app = create_app(cfg, hub, "<html></html>", profile=None)
    client = TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-Token": "secret_tok"})

    # List skills
    r = client.get("/api/skills")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] and body["total"] >= 30 and "email" in body["categories"]

    # Filter by category
    r_mail = client.get("/api/skills?category=email")
    assert r_mail.status_code == 200 and r_mail.json()["total"] >= 3

    # Detail view
    r_one = client.get("/api/skills/game_search_guide")
    assert r_one.status_code == 200 and "steps:" in r_one.json()["yaml"]

    # Match API returns direct & guidance hits
    r_match = client.post("/api/skills/match", json={"task": "帮我找黑神话悟空攻略"})
    assert r_match.status_code == 200
    assert any(g["name"] == "game_search_guide" for g in r_match.json()["guidance"])

    # Create draft, promote, delete
    r_create = client.post("/api/skills", json={
        "name": "my_custom_daily",
        "category": "productivity",
        "description": "每天打卡签到",
        "triggers": ["打卡", "签到"],
        "steps": [{"action": "system_info", "query": "time", "confidence": 0.95}],
        "status": "draft",
    })
    assert r_create.status_code == 200 and r_create.json()["skill"]["status"] == "draft"
    r_prom = client.post("/api/skills/my_custom_daily/promote")
    assert r_prom.status_code == 200 and r_prom.json()["skill"]["status"] == "active"
    r_del = client.delete("/api/skills/my_custom_daily")
    assert r_del.status_code == 200

    # System info & reminders endpoints
    r_sys = client.get("/api/system/info?topic=time")
    assert r_sys.status_code == 200 and "星期" in r_sys.json()["report"]
    r_rem = client.get("/api/reminders")
    assert r_rem.status_code == 200 and r_rem.json()["ok"]
