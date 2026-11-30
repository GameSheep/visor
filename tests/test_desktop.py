"""桌面任务（NodeSeek 采集、网页搜索、IMAP 读邮件、SMTP/Telegram 发消息）回归测试。"""
from __future__ import annotations

import io
import json
import struct
import time
from email.message import EmailMessage
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from autogame.assistant.desktop import DesktopAssistant, intent, number
from autogame.assistant import desktop_services as services
from autogame.config import AppConfig
from autogame.desktop_posts import PostQueue, describe
from autogame.executor import DryRunExecutor
from autogame.server.app import create_app
from autogame.server.hub import Hub
from autogame.vision.pipeline import VisionPipeline


# ═══════════════════════ 1. 意图识别与数字解析 ═══════════════════════

@pytest.mark.parametrize("raw,expected", [
    ("1", 1),
    ("10", 10),
    ("一", 1),
    ("两", 2),
    ("十", 10),
    ("十二", 12),
    ("二十", 20),
    ("二十三", 23),
])
def test_number_parses_arabic_and_chinese(raw, expected):
    assert number(raw) == expected


@pytest.mark.parametrize("text,expected_kind,expected_args", [
    ("桌面任务：对照这两条记录", "goal", ("对照这两条记录",)),
    ("采集进度", "采集进度", ()),
    ("取消采集！", "取消采集", ()),
    ("确认发送", "确认发送", ()),
    ("取消发送", "取消发送", ()),
    ("桌面任务帮助", "桌面任务帮助", ()),
    ("请帮我上网搜索一下 RK3566", "search", ("RK3566",)),
    ("看看今天的未读重要邮件？", "mail", (True, True, True)),
    ("读第二封", "read", ("二",)),
    ("把第 3 封邮件念给我听。", "read", ("3",)),
    ("给小王发消息说晚十分钟到", "send", ("小王", "消息", "晚十分钟到")),
    ("给 alice@example.com 发一封邮件：明天开会", "send", ("alice@example.com", "邮件", "明天开会")),
])
def test_intent_recognizes_desktop_commands(text, expected_kind, expected_args):
    parsed = intent(text)
    assert parsed == (expected_kind, expected_args)


@pytest.mark.parametrize("text", [
    "不想采集帖子",
    "怎么采集 NodeSeek 帖子",
    "停",
    "取消",
    "刷三局 K7",
])
def test_intent_ignores_negations_questions_and_game_commands(text):
    assert intent(text) is None


# ═══════════════════════ 2. PostQueue 与纯键鼠采集器 ═══════════════════════

def test_post_queue_lifecycle_saves_file_and_stops_at_target(tmp_path):
    q = PostQueue(tmp_path)
    q.prepare(2)
    assert q.snapshot()["state"] == "pending"

    with pytest.raises(ValueError):
        q.prepare(2)

    job_id = q.start("NodeSeek - Google Chrome")
    assert job_id

    # 第一篇（同标题去重）
    r1 = q.add_post(job_id, title="帖子一", body="正文一")
    assert r1["stop"] is False and r1["done"] is False
    r1_dup = q.add_post(job_id, title="帖子一", body="正文一")
    assert r1_dup["stop"] is False

    # 第二篇达到目标，自动标记 done
    r2 = q.add_post(job_id, title="帖子二", body="正文二")
    assert r2["stop"] is True and r2["done"] is True
    saved = Path(r2["path"])
    assert saved.exists()
    content = saved.read_text(encoding="utf-8-sig")
    assert "1. 帖子一" in content and "2. 帖子二" in content

    q.finish(job_id, "已保存并启动 Notepad++", state="done")
    snap = q.snapshot()
    assert snap["state"] == "done"
    assert "2/2" in describe(snap)


def test_post_queue_cancel(tmp_path):
    q = PostQueue(tmp_path)
    q.prepare(3)
    assert q.cancel() is True
    assert q.snapshot()["state"] == "stopped"


def test_extract_first_post_local_rule_and_model_fallback(monkeypatch):
    from autogame import desktop_collector as dc

    # L0 本地规则：有 #0 / #1 边界时不调模型，且跳过英文时间/板块元数据行
    called = []
    monkeypatch.setattr(dc, "chat", lambda *a, **kw: called.append(1))
    raw = (
        "NodeSeek\n首页\n快讯-RakSmart活动开始了\nauthor\n"
        "53min ago edited 38min ago in 情报\n#0\n"
        "实测满载 62 度，很稳。\n引用\n#1\n楼下说得对"
    )
    res = dc.extract_first_post(raw)
    assert res == ("快讯-RakSmart活动开始了", "实测满载 62 度，很稳。", "local_rule")
    assert called == []

    # L2 复杂情况：无 #0 边界时交给大模型提取
    cfg = AppConfig()
    cfg.decision.arbiter.planner.base_url = "http://127.0.0.1:9/v1"
    cfg.decision.arbiter.planner.model = "deepseek-chat"
    monkeypatch.setattr(dc, "chat", lambda *a, **kw: '{"title": "复杂帖", "body": "提取出的正文"}')
    res2 = dc.extract_first_post("杂乱网页文本没有楼层号", cfg=cfg)
    assert res2 == ("复杂帖", "提取出的正文", "model:deepseek-chat")


def test_collect_posts_pure_mouse_keyboard_loop(tmp_path, monkeypatch):
    import threading
    import numpy as np
    from autogame import desktop_collector as dc

    q = PostQueue(tmp_path)
    q.prepare(1)
    job_id = q.start("NodeSeek")
    stopped = threading.Event()
    actions = []
    opened = []

    class _FakeUser:
        def GetForegroundWindow(self):
            return 100

    class _FakeDesktop:
        user = _FakeUser()
        def __init__(self):
            self.title = "情报版块 - Google Chrome"
        def cursor(self): return (10, 10)
        def window_title(self, hwnd): return self.title
        def region(self, hwnd): return (0, 0, 1200, 800)
        def move(self, x, y): actions.append(("move", x, y))
        def press(self, kind, code, down):
            actions.append(("press", kind, code, down))
            if kind == "mouse" and code == "left" and not down:
                self.title = "黑五机子测评与跑分记录 - NodeSeek - Google Chrome"
            if kind == "key" and code == 37 and not down:  # ALT+LEFT
                self.title = "情报版块 - Google Chrome"

    frames = [
        np.zeros((800, 1200, 3), dtype=np.uint8),       # 列表页
        np.full((800, 1200, 3), 25, dtype=np.uint8),    # 进帖后变化帧
        np.full((800, 1200, 3), 25, dtype=np.uint8),    # 稳定帧
    ]
    idx = {"i": 0}

    class _FakeCap:
        def grab(self):
            f = frames[min(idx["i"], len(frames) - 1)]
            idx["i"] += 1
            return f
        def close(self): pass

    class _FakeReader:
        async def read(self, frame):
            return [
                ("00000000的", (240, 400, 600, 450)),
                ("只heekkll0454《10》u2025gmin3g0", (240, 460, 800, 500)),
                ("黑五机子测评与跑分记录", (300, 480, 1040, 540)),
            ]

    monkeypatch.setattr(dc, "write_clipboard_text", lambda _: True)
    monkeypatch.setattr(dc, "read_clipboard_text", lambda: "黑五机子测评与跑分记录\n#0\n这是纯键鼠复制的正文内容。\n#1\n回复")
    monkeypatch.setattr(dc, "open_editor", lambda p: opened.append(p))
    monkeypatch.setattr(dc.time, "sleep", lambda _: None)

    dc.collect_posts(
        AppConfig(), _FakeDesktop(), 100, (0, 0, 1200, 800), q, job_id, stopped,
        reader=_FakeReader(), capture=_FakeCap(),
    )
    snap = q.snapshot()
    assert snap["state"] == "done"
    assert len(snap["posts"]) == 1
    assert snap["posts"][0]["title"] == "黑五机子测评与跑分记录"
    assert len(opened) == 1
    moves = [a for a in actions if a[0] == "move"]
    assert len(moves) >= 18  # 平滑轨迹包含多步插值移动


def test_collect_posts_stops_after_consecutive_no_nav_clicks(tmp_path, monkeypatch):
    import threading
    import numpy as np
    from autogame import desktop_collector as dc

    q = PostQueue(tmp_path)
    q.prepare(5)
    job_id = q.start("情报版块")
    stopped = threading.Event()
    clicked = []

    class _FakeUser:
        def GetForegroundWindow(self): return 100

    class _FakeDesktop:
        user = _FakeUser()
        def cursor(self): return (10, 10)
        def window_title(self, hwnd): return "情报版块 - Google Chrome"
        def region(self, hwnd): return (0, 0, 1200, 800)
        def move(self, x, y): pass
        def press(self, kind, code, down):
            if kind == "mouse" and not down:
                clicked.append(1)

    class _FakeCap:
        def grab(self): return np.zeros((800, 1200, 3), dtype=np.uint8)
        def close(self): pass

    class _FakeReader:
        async def read(self, frame):
            return [
                ("不可点击的普通文本一行", (300, 400, 900, 440)),
                ("不可点击的普通文本二行", (300, 460, 900, 500)),
                ("不可点击的普通文本三行", (300, 520, 900, 560)),
            ]

    monkeypatch.setattr(dc.time, "sleep", lambda _: None)
    monkeypatch.setattr(dc, "_wait_title_change", lambda *a, **kw: False)

    dc.collect_posts(
        AppConfig(), _FakeDesktop(), 100, (0, 0, 1200, 800), q, job_id, stopped,
        reader=_FakeReader(), capture=_FakeCap(),
    )
    snap = q.snapshot()
    assert snap["state"] == "stopped"
    assert len(clicked) == 2  # 连续两次未跳转即停止，不会把整屏文字点遍


def test_desktop_agent_plans_executes_and_uses_l0_experience(tmp_path, monkeypatch):
    import threading
    import numpy as np
    from autogame import desktop_agent as da
    from autogame.decision.page_choice import PageExperience

    q = PostQueue(tmp_path)
    q.prepare_goal("去 GitHub 复制前两条项目标题到 Notepad++")
    job_id = q.start("去 GitHub 复制前两条项目标题到 Notepad++")
    stopped = threading.Event()
    pasted = []

    class _FakeUser:
        def GetForegroundWindow(self): return 100
        def IsWindowVisible(self, h): return True
        def IsIconic(self, h): return False
        def ShowWindow(self, h, n): pass
        def SetForegroundWindow(self, h): pass

    class _FakeDesktop:
        user = _FakeUser()
        def cursor(self): return (10, 10)
        def foreground_exe(self): return "notepad++.exe" if pasted else "chrome.exe"
        def window_title(self, hwnd): return Path(pasted[-1]).name if pasted else "GitHub Trending - Google Chrome"
        def region(self, hwnd): return (0, 0, 1200, 800)
        def move(self, x, y): pass
        def press(self, kind, code, down): pass

    class _FakeCap:
        def grab(self): return np.zeros((800, 1200, 3), dtype=np.uint8)
        def close(self): pass

    class _FakeReader:
        async def read(self, frame):
            return [("repo-alpha", (300, 300, 700, 340)), ("repo-beta", (300, 360, 700, 400))]

    plan_steps = iter([
        '{"mode":"execute","checks":{"count":2,"editor":"notepad++"},"observation": "当前在 GitHub Trending 列表页", "plan": ["1. 读取前两条标题", "2. 粘贴到记事本"], "success_criteria": "记事本收到两条标题"}',
        '{"op":"done","summary":"尚未采集就声称完成"}',
        '{"op":"collect","items":["编造的标题"]}',
        '{"op": "collect", "items": ["repo-alpha", "repo-beta"], "thought": "按计划第1步提取两条标题", "reason": "提取两条标题"}',
        '{"op": "paste_collected", "target": "notepad++", "thought": "按计划第2步粘贴到记事本", "reason": "粘贴到记事本"}',
    ])
    cfg = AppConfig()
    cfg.decision.arbiter.planner.base_url = "http://127.0.0.1:9/v1"
    cfg.decision.arbiter.planner.model = "deepseek-chat"

    monkeypatch.setattr(da, "chat", lambda *a, **kw: next(plan_steps))
    monkeypatch.setattr(da, "_switch_to_window", lambda d, t: (200, f"切换到 {t}"))
    monkeypatch.setattr(da, "open_editor", pasted.append)
    monkeypatch.setattr(da.time, "sleep", lambda _: None)

    exp = PageExperience(tmp_path / "exp.json", verify_hits=1)
    da.run_desktop_goal(
        cfg, _FakeDesktop(), q, job_id, "去 GitHub 复制前两条项目标题到 Notepad++", stopped,
        reader=_FakeReader(), capture_factory=lambda _r: _FakeCap(), experience=exp,
    )
    snap = q.snapshot()
    assert snap["state"] == "done"
    assert len(snap["posts"]) == 2
    assert len(pasted) == 1
    assert Path(pasted[0]).read_text(encoding="utf-8-sig").splitlines() == ["1. repo-alpha","2. repo-beta"]

    # 验证 L0 经验命中时不再调用模型
    exp.record("test_goal", ("chrome.exe::GitHub::repo-alpha",), ("repo-alpha",), '{"op":"click_text","id":0,"label":"repo-alpha"}', strict_labels=False)
    exp.feedback("test_goal", ("chrome.exe::GitHub::repo-alpha",), ("repo-alpha",), '{"op":"click_text","id":0,"label":"repo-alpha"}', succeeded=True)
    act, src = da.plan_next_action(
        cfg, goal="test_goal", exe="chrome.exe", title="GitHub",
        elements=[[0, "repo-alpha", 100, 100]], collected=[], clipboard_preview="", history=[], experience=exp,
    )
    assert src == "l0_experience" and act["op"] == "click_text"


# ═══════════════════════ 3. 桌面服务（搜索 / 邮件 / 发送） ═══════════════════════

def test_plain_strips_scripts_and_keeps_paragraphs():
    html = "<html><style>x{}</style><script>alert(1)</script><p>第一行</p><div>第二行</div></html>"
    assert services.plain(html) == "第一行\n第二行"


def test_search_web_parses_rss(monkeypatch):
    rss = b"""<?xml version="1.0" encoding="utf-8"?>
    <rss><channel>
      <item><title>RK3566</title><description>&lt;b&gt;Rockchip&lt;/b&gt; SoC</description><link>https://example.com/rk</link></item>
      <item><title>Bad</title><description>skip</description><link>javascript:alert(1)</link></item>
    </channel></rss>"""
    monkeypatch.setattr(services.httpx, "get",
                        lambda *a, **kw: SimpleNamespace(content=rss, raise_for_status=lambda: None))
    out = services.search_web("RK3566")
    assert "1. RK3566" in out
    assert "https://example.com/rk" in out
    assert "javascript:" not in out


def test_destination_and_deliver_telegram_and_smtp(monkeypatch):
    cfg = {
        "contacts": {"小王": {"telegram": "12345"}},
        "telegram": {"bot_token": "tok"},
        "smtp": {"host": "smtp.example.com", "port": 465, "user": "u@example.com", "password": "pw"},
    }
    assert services.destination(cfg, "小王", "telegram") == "12345"
    assert services.destination(cfg, "a@b.com", "email") == "a@b.com"
    with pytest.raises(ValueError):
        services.destination(cfg, "不存在", "telegram")

    tg_calls = []

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"ok": true}'

    def fake_urlopen(req, timeout=15):
        tg_calls.append((req.full_url, json.loads(req.data.decode())))
        return _Resp()

    monkeypatch.setattr(services, "urlopen", fake_urlopen)
    services.deliver(cfg, "telegram", "12345", "晚十分钟到")
    assert tg_calls == [("https://api.telegram.org/bottok/sendMessage",
                         {"chat_id": "12345", "text": "晚十分钟到"})]

    sent_msgs = []

    class _FakeSMTP:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def login(self, u, p): pass
        def send_message(self, msg):
            sent_msgs.append(msg)
            return {}

    monkeypatch.setattr(services.smtplib, "SMTP_SSL", _FakeSMTP)
    services.deliver(cfg, "email", "a@b.com", "标题\n正文内容")
    assert len(sent_msgs) == 1
    assert sent_msgs[0]["To"] == "a@b.com"
    assert sent_msgs[0]["Subject"] == "标题"


def test_mail_list_and_read_with_mock_imap(monkeypatch):
    msg = EmailMessage()
    msg["From"] = "boss@example.com"
    msg["Subject"] = "周报"
    msg["Date"] = "Wed, 25 Nov 2026 09:00:00 +0800"
    msg.set_content("本周进度正常。")
    raw_bytes = msg.as_bytes()

    class _FakeIMAP:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def login(self, u, p): return ("OK", [b""])
        def select(self, box, readonly=True): return ("OK", [b"1"])
        def response(self, key): return ("UIDVALIDITY", [b"42"])
        def uid(self, cmd, *args):
            if cmd == "search":
                return ("OK", [b"10"])
            if cmd == "fetch":
                return ("OK", [(b"10 (BODY[] ...)", raw_bytes)])
            raise AssertionError(cmd)

    monkeypatch.setattr(services.imaplib, "IMAP4_SSL", _FakeIMAP)
    cfg = {"imap": {"host": "imap.example.com", "user": "u@example.com", "password": "pw"}}
    rows = services.mail(cfg, unread=True, important=True)
    assert len(rows) == 1
    ref, desc = rows[0]
    assert "boss@example.com" in desc and "周报" in desc

    body = services.mail(cfg, ref=ref)
    assert "周报" in body and "本周进度正常" in body

    with pytest.raises(ValueError):
        services.mail(cfg, ref=("imap.example.com", "u@example.com", "99", b"10"))


# ═══════════════════════ 4. DesktopAssistant 会话与服务端集成 ═══════════════════════

def test_desktop_assistant_mail_and_send_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr("autogame.assistant.desktop.data", lambda *p: tmp_path.joinpath(*p))
    asst = DesktopAssistant(PostQueue(tmp_path / "posts"))

    monkeypatch.setattr(services, "mail", lambda cfg, **kw: (
        [("ref1", "Alice ｜ 测试")] if "ref" not in kw else "测试\n你好"
    ))
    monkeypatch.setattr(services, "destination", lambda cfg, p, c: "10001")
    delivered = []
    monkeypatch.setattr(services, "deliver", lambda cfg, c, t, b: delivered.append((c, t, b)))

    r_list = asst.handle(intent("看看邮件"), "sid1")
    assert "1. Alice ｜ 测试" in r_list["reply"]
    # 不同会话互不串台
    r_other = asst.handle(intent("读第一封"), "sid2")
    assert "请先说" in r_other["reply"]
    r_read = asst.handle(intent("读第一封"), "sid1")
    assert "你好" in r_read["reply"]

    # 发送草稿必须确认且仅发送一次
    r_draft = asst.handle(intent("给小王发消息说马上到"), "sid1")
    assert "确认发送" in r_draft["reply"]
    r_confirm = asst.handle(intent("确认发送"), "sid1")
    assert "已接受" in r_confirm["reply"]
    assert delivered == [("telegram", "10001", "马上到")]
    r_again = asst.handle(intent("确认发送"), "sid1")
    assert "没有待发送" in r_again["reply"]


def test_server_routes_desktop_tasks_without_profile_and_keeps_cookie(tmp_path, monkeypatch):
    monkeypatch.setattr("autogame.assistant.desktop.data", lambda *p: tmp_path.joinpath(*p))
    monkeypatch.setattr(services, "search_web", lambda q: f"结果:{q}")

    cfg = AppConfig()
    cfg.server.require_token = True
    cfg.server.token = "t"
    hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
    app = create_app(cfg, hub, "<html></html>", profile=None)
    client = TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-Token": "t"})

    # /api/command 无需 profile 也能处理桌面任务
    r1 = client.post("/api/command", json={"text": "搜索 RK3566"})
    assert r1.status_code == 200
    assert r1.json()["reply"] == "结果:RK3566"
    assert "autogame_desktop" in r1.cookies

    # /api/assistant/ask 复用同一个 cookie 会话完成"发草稿 → 取消发送"
    monkeypatch.setattr(services, "destination", lambda c, p, ch: "10001")
    r2 = client.post("/api/assistant/ask", json={"text": "给小王发消息说测试"})
    assert r2.status_code == 200 and "确认发送" in r2.json()["reply"]

    r3 = client.post("/api/assistant/ask", json={"text": "取消发送"})
    assert r3.status_code == 200 and r3.json()["reply"] == "已取消发送。"

    # 跨源请求被拒绝
    r4 = client.post("/api/assistant/ask", json={"text": "搜索 x"},
                     headers={"Origin": "https://evil.example"})
    assert r4.status_code == 403


# ═══════════════════════ 6. 后台执行器版本心跳 ═══════════════════════

def test_listener_heartbeat_flags_old_code_and_expires(tmp_path):
    """监听器常驻，改完代码不重启它就跑旧逻辑 —— 这件事要能被看见。"""
    from autogame import desktop_build as build

    logs = tmp_path / "logs"
    build.beat("old-stamp", 1000.0, now=1_700_000_000.0, directory=logs)
    assert build.listener(logs)["stamp"] == "old-stamp"

    note = build.stale_note(now=1_700_000_010.0, directory=logs)
    assert "start_webgame.cmd --stop" in note

    # 心跳过期说明监听器已经不在跑了，这时不该再报“旧代码”
    assert build.stale_note(now=1_700_000_000.0 + build.BEAT_TTL + 1, directory=logs) == ""


def test_listener_heartbeat_is_quiet_when_code_matches(tmp_path):
    from autogame import desktop_build as build

    logs = tmp_path / "logs"
    build.beat(build.stamp(), time.time(), directory=logs)
    assert build.stale_note(directory=logs) == ""


def test_goal_reply_says_which_step_to_restart(tmp_path):
    from autogame import desktop_build as build

    logs = tmp_path / "logs"
    build.beat("old-stamp", 1000.0, directory=logs)
    queue = PostQueue(logs / "desktop")
    reply = DesktopAssistant(queue).handle(("goal", ("打开浏览器找帖子",)), "sid")["reply"]
    assert "已排队" in reply and "start_webgame.cmd --stop" in reply


# ═══════════════════════ 7. 交付文件去重与桌面轨迹日志 ═══════════════════════

def test_delivered_file_does_not_repeat_the_title_as_body(tmp_path):
    """采集到的"正文"就是标题时，文件里只留一行。

    15:25 那次的结果是每条都写两遍（编号标题 + 同样的标题当正文），
    看上去像采集器把版面抄错了。
    """
    q = PostQueue(tmp_path)
    q.prepare(1, mode="full")
    ident = q.start("测试")
    res = q.add_post(ident, title="1. 2025黑五18.66的racknerd dc02有必要续费吗",
                     body="1. 2025黑五18.66的racknerd dc02有必要续费吗")
    text = Path(res["path"]).read_text(encoding="utf-8-sig")
    assert text.strip() == "1. 2025黑五18.66的racknerd dc02有必要续费吗"


def test_title_numbering_is_stripped_but_prices_are_kept(tmp_path):
    q = PostQueue(tmp_path)
    q.prepare(2, mode="titles")
    ident = q.start("测试")
    q.add_post(ident, title="1. 黑五套餐", body="")
    res = q.add_post(ident, title="3.99 的 CN2 套餐", body="")
    text = Path(res["path"]).read_text(encoding="utf-8-sig")
    assert "1. 黑五套餐" in text
    assert "2. 3.99 的 CN2 套餐" in text
    assert "2. 99 的 CN2" not in text


def test_trace_writes_readable_lines_and_can_be_followed(tmp_path, monkeypatch):
    import threading as _threading

    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    from autogame import desktop_trace as track

    track.trace("step", "第 3 步 find_tab，待验收：条目 0/10", job="abc12345")
    seen = []
    stop = _threading.Event()

    def show(record):
        seen.append(record)
        stop.set()

    track.follow(show, stop=stop, from_start=True, poll_s=0.05)
    assert seen and seen[0]["msg"] == "第 3 步 find_tab，待验收：条目 0/10"
    assert seen[0]["event"] == "step" and seen[0]["job"] == "abc12345"
    assert track.path().exists()


def test_mouse_path_is_reported_step_by_step_and_click_lands_on_target():
    from autogame.desktop_collector import _click_point

    points, clicks = [], []
    desktop = SimpleNamespace(cursor=lambda: (0, 0),
                              move=lambda x, y: None,
                              press=lambda *args: None)
    sx, sy = _click_point(desktop, 10, 4, on_point=lambda x, y: points.append((x, y)),
                          on_click=lambda x, y: clicks.append((x, y)))
    assert (sx, sy) == (0, 0)
    assert len(points) > 3 and points[-1] == (10, 4)
    assert clicks == [(10, 4)]
