"""Regression cases from the November project audit. No system input or external HTTP."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from autogame import desktop_agent, upgrade
from autogame.desktop_posts import PostQueue


@pytest.mark.parametrize("damage", ["missing", "modified"])
def test_restore_validates_every_member_before_touching_live_data(tmp_path, damage):
    for name in ("a.yaml", "b.yaml"):
        (tmp_path / name).write_text("original")
    archive = Path(upgrade.snapshot(tmp_path, "one")["path"])
    member = archive / "b.yaml"
    if damage == "missing":
        member.unlink()
    else:
        member.write_text("damaged")
    (tmp_path / "a.yaml").write_text("current")
    assert not upgrade.restore_snapshot(tmp_path, archive)["ok"]
    assert (tmp_path / "a.yaml").read_text() == "current"


def test_oldest_snapshot_survives_restore_and_ids_are_unique(tmp_path):
    path = tmp_path / "cfg.yaml"
    archives = []
    for i in range(5):
        path.write_text(str(i))
        archives.append(upgrade.snapshot(tmp_path, "same")["path"])
    assert len(set(archives)) == 5
    assert upgrade.restore_snapshot(tmp_path, archives[0])["ok"]
    assert path.read_text() == "0"


def test_history_and_read_only_snapshot_under_writer(tmp_path):
    import contextlib
    import sqlite3
    queue = PostQueue(tmp_path)
    first = queue.prepare_goal("第一项")
    queue.start("window")
    queue.finish(first, "结果", state="done")
    second = queue.prepare_goal("第二项")
    with contextlib.closing(sqlite3.connect(tmp_path / "tasks.db")) as writer:
        with writer:
            writer.execute("BEGIN IMMEDIATE")
            assert queue.snapshot(first)["note"] == "结果"
            assert queue.snapshot()["id"] == second


def test_zhihu_followup_retains_scrolling_constraint():
    goal = "先前目标：打开知乎，一直往下翻，直到找到目标就停下\n待澄清：哪个词？\n用户最新回答或新要求：毁三观"
    assert desktop_agent._zhihu_scroll_keyword(goal) == "毁三观"


def test_model_budget_preserves_late_target():
    rows = [[i, f"栏目{i}", 0, i] for i in range(100)] + [[100, "搜索", 4, 99]]
    assert rows[-1] in desktop_agent._model_elements(rows, "输入搜索词", 40)


def test_checked_mouse_down_rejects_cursor_drift():
    desktop = SimpleNamespace(user=SimpleNamespace(GetForegroundWindow=lambda: 1),
                              window_title=lambda hwnd: "window", cursor=lambda: (10, 10))
    guard = desktop_agent.ObservedInput(desktop, 1, "window", SimpleNamespace(is_set=lambda: False))
    with pytest.raises(desktop_agent.WindowChanged):
        guard.check_point(8, 8)


def test_release_identity_is_a_single_component(tmp_path):
    with pytest.raises(ValueError):
        upgrade.release_dir(tmp_path, "sub/version")


def test_baidu_evidence_cannot_come_from_background_window(monkeypatch):
    desktop = SimpleNamespace(user=SimpleNamespace(GetForegroundWindow=lambda: 10))
    monkeypatch.setattr(desktop_agent, "_find_window", lambda *_: [(11, "", ""), (10, "", "")])
    calls = []
    def observe(hwnd):
        calls.append(hwnd)
        return {"url": "https://www.baidu.com" if hwnd == 11 else "https://example.org"}
    monkeypatch.setattr(desktop_agent, "_page_doc", observe)
    assert not desktop_agent._browser_links(desktop, "baidu.com")
    assert calls == [10]


def test_query_string_is_part_of_page_identity(monkeypatch):
    from autogame import desktop_tabs as tabs
    monkeypatch.setattr(tabs, "_windows", lambda _: [(1, "", "")])
    monkeypatch.setattr(tabs, "_bring_forward", lambda *_: True)
    monkeypatch.setattr(tabs, "inventory", lambda *a, **kw: {"matched":{"url":"https://example.org/s?q=old"}})
    assert tabs.focus_site(None, "https://example.org/s?q=new") == ("", {})


def test_log_keeps_model_identity_without_document_contents(tmp_path, monkeypatch):
    from autogame import desktop_trace
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    desktop_trace.trace("plan", "private-example", checks={"visible":["private-example"]})
    desktop_trace.trace("model_request", "调用 本机模型 · decision", provider="chinese_decision")
    log = desktop_trace.path().read_text(encoding="utf8")
    assert "private-example" not in log and "调用 本机模型" in log


def test_release_pin_and_same_version_switch(tmp_path):
    from test_upgrade import make_pkg
    root = tmp_path / "install"
    data = tmp_path / "data"
    pkg = make_pkg(tmp_path / "pkg.tar.gz", "1.0.0")
    assert not upgrade.install(pkg, install_root=root, data_root=data, expected_sha256="0"*64)["ok"]
    assert not (root / "releases").exists()
    params = dict(install_root=root, data_root=data, expected_sha256=upgrade.sha256_file(pkg))
    assert upgrade.install(pkg, **params)["ok"]
    replacement = upgrade.install(pkg, force=True, **params)
    assert replacement["ok"] and replacement["restart_required"]
    assert upgrade.previous_version(root) == "1.0.0"
    assert replacement["version"] != "1.0.0"
    assert upgrade.rollback(install_root=root, data_root=data)["ok"]


def test_new_dependencies_isolated_when_doctor_rejects(tmp_path, monkeypatch):
    from test_upgrade import make_pkg, DOCTOR_FAIL
    root, data = tmp_path / "opt", tmp_path / "data"
    good = make_pkg(tmp_path / "ok.tar.gz", "1")
    assert upgrade.install(good, install_root=root, data_root=data)["ok"]
    bad = make_pkg(tmp_path / "bad.tar.gz", "2", doctor_src=DOCTOR_FAIL, extra={"requirements.txt": ""})
    monkeypatch.setenv("PIP_NO_INDEX","1")
    monkeypatch.setenv("PIP_DISABLE_PIP_VERSION_CHECK","1")
    result = upgrade.install(bad, install_root=root, data_root=data, with_deps=True)
    assert not result["ok"] and result["doctor"]
    assert upgrade.current_version(root) == "1"
    assert upgrade.verify_release(upgrade.release_dir(root, "1"))["ok"]


@pytest.mark.parametrize("unknown", [False, True])
def test_delivery_retry_state(tmp_path, monkeypatch, unknown):
    from autogame.assistant import desktop as module
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    assistant = module.DesktopAssistant(PostQueue(tmp_path))
    monkeypatch.setattr(module.services, "destination", lambda *_: "contact")
    def refuse(*a):
        raise TimeoutError if unknown else ValueError("refused")
    monkeypatch.setattr(module.services, "deliver", refuse)
    assistant.execute(("send", ("name","邮件","hello")), "sid")
    with pytest.raises(ValueError):
        assistant.execute(("确认发送", ()), "sid")
    assert (assistant.sessions["sid"]["draft"] is None) == unknown


def test_browser_completion_requires_foreground_site_and_query():
    missing = desktop_agent._document_missing
    assert missing("打开目标站", {"url":"http://localhost/settings"}, "example.org", "")
    assert missing("搜索新品", {"url":"https://example.org/s?q=旧品"}, "example.org", "新品")
    assert not missing("搜索新品", {"url":"https://example.org/s?q=新品"}, "example.org", "新品")
    assert not missing("打开 Chrome", {}, "", "")


def test_stale_arrivals_do_not_replace_valid_frame():
    import time
    from unittest.mock import Mock
    from test_settings import _hub, _cfg
    hub = _hub(_cfg())
    hub.bind_loop(Mock())
    hub._latest_jpeg = b"last valid"
    hub._latest_ts = time.time() - 30
    result = hub.on_frame(b"old", int((time.time()-60)*1000) & 0xffffffff)
    assert result["dropped"] == "stale"
    assert hub._latest_jpeg == b"last valid" and hub._last_received - hub._latest_ts >= 30


def test_media_ticket_only_authorizes_media(tmp_path, monkeypatch):
    from test_settings import _cfg, _hub, _client, _h
    monkeypatch.setenv("AUTOGAME_DATA",str(tmp_path))
    cfg = _cfg()
    cfg.server.host = "0.0.0.0"
    c = _client(cfg, _hub(cfg))
    assert c.get("/api/config").status_code == 401
    assert c.post("/api/media-session", headers=_h()).status_code == 200
    assert "ag_media" in c.cookies
    assert c.get("/api/config").status_code == 401
    assert c.get("/api/assistant/frame").status_code != 401
    assert c.get("/api/config", headers=_h()).status_code == 200


def test_topic_matcher_accepts_only_observed_question_ids(monkeypatch):
    endpoint = SimpleNamespace(provider="ollama")
    candidates = {"one":"盆栽芒果如何浇水？", "two":"深度求索为何开放模型权重？", "none":"无匹配"}
    monkeypatch.setattr(desktop_agent,"chat",lambda *_:'{"index":1}')
    assert desktop_agent._related_question(endpoint, "DeepSeek", candidates) == "two"
    monkeypatch.setattr(desktop_agent,"chat",lambda *_:'{"index":9}')
    assert desktop_agent._related_question(endpoint, "DeepSeek", candidates) is None


def test_worker_restarts_after_failed_pipe(monkeypatch, tmp_path):
    import os
    if os.name != "nt":
        pytest.skip("Windows PowerShell")
    from autogame.desktop_tabs import ChromeFeedReader
    monkeypatch.setenv("AUTOGAME_DATA",str(tmp_path))
    reader = ChromeFeedReader()
    try:
        first = reader.process
        first.kill()
        first.wait(timeout=3)
        reader.read(0)
        reader.read(0)
        assert reader.process.pid != first.pid and reader.process.poll() is None
    finally:
        reader.close()


def test_zhihu_and_external_actions_recover_differently(tmp_path):
    queue = PostQueue(tmp_path)
    ident = queue.prepare_goal("打开知乎，一直往下翻，直到出现目标相关的问题就停下")
    queue.start("Chrome")
    queue.progress(ident,"第 75 屏")
    queue.recover_interrupted()
    assert queue.snapshot()["state"] == "pending" and queue.snapshot()["checkpoint"] == "第 75 屏"
    queue.cancel()
    ident = queue.prepare_goal("提交表单")
    queue.start("Chrome")
    queue.progress(ident, "已按提交")
    queue.recover_interrupted()
    assert queue.snapshot()["state"] == "stopped" and "已按提交" in queue.snapshot()["note"]


def test_new_agent_does_not_replace_live_session_before_hello():
    from test_settings import _cfg, _hub, _client
    cfg = _cfg()
    hub = _hub(cfg)
    with _client(cfg, hub) as client:
        with client.websocket_connect("/ws/agent") as first:
            first.send_json({"type":"hello", "agent":"one", "version":"1"})
            first.receive_json()
            assert first.receive_json()["ok"]
            with client.websocket_connect("/ws/agent") as pending:
                first.send_json({"type":"ping","ts_ms":19})
                assert first.receive_json()["ts_ms"] == 19
                pending.send_json({"type":"hello", "agent":"two", "version":"1"})
                pending.receive_json()
                assert pending.receive_json()["ok"]


def test_windows_chrome_document_reader_on_fixed_page(tmp_path):
    """Read only a newly launched disposable Chrome profile and a local test page."""
    import os
    import subprocess
    import time
    import uuid
    if os.name != "nt" or os.environ.get("AUTOGAME_WINDOWS_SMOKE") != "1":
        pytest.skip("requires an interactive Windows test session")
    from autogame.desktop_collector import _find_window
    from autogame.executor.windows_local import Desktop
    chrome = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
    if not chrome.is_file():
        pytest.fail("Chrome missing from Windows test image")
    desktop = Desktop()
    desktop.physical_pixels()
    title = "AutoGameFixture-" + uuid.uuid4().hex[:10]
    page = tmp_path / "fixture.html"
    page.write_text(f"<title>{title}</title><main><h1>Audit Sample 75</h1><input aria-label='Search fixture' autofocus></main>", encoding="utf8")
    proc = subprocess.Popen([str(chrome), "--user-data-dir="+str(tmp_path/"profile"),
                             "--no-first-run", "--disable-sync", "--disable-background-networking",
                             "--no-default-browser-check", "--force-renderer-accessibility", "--app="+page.as_uri()],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    hwnd = None
    focus_requested = False
    try:
        deadline = time.monotonic()+25
        doc = {}
        while time.monotonic()<deadline:
            windows = _find_window(desktop, lambda h, exe, text: exe.lower()=="chrome.exe" and title in text)
            if windows:
                hwnd = windows[0][0]
                if not focus_requested:
                    # Set focus through UIA only on the named control of our disposable fixture.
                    script = """
                    Add-Type -AssemblyName UIAutomationClient
                    Add-Type -AssemblyName UIAutomationTypes
                    $root = [System.Windows.Automation.AutomationElement]::FromHandle([intptr]HWND)
                    $condition = [System.Windows.Automation.PropertyCondition]::new(
                        [System.Windows.Automation.AutomationElement]::NameProperty, "Search fixture")
                    $el = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $condition)
                    if (!$el) { exit 1 }
                    $el.SetFocus()
                    """
                    focus_requested = subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",
                                                      script.replace("HWND", str(hwnd))], capture_output=True,
                                                     creationflags=subprocess.CREATE_NO_WINDOW, timeout=5).returncode == 0
                doc = desktop_agent._page_doc(hwnd)
                if "Audit Sample 75" in doc.get("visible_text", "") and doc.get("focused_input"):
                    break
            time.sleep(0.2)
        assert doc.get("url", "").startswith("file:")
        assert "Audit Sample 75" in doc.get("visible_text", "")
        assert "Audit Sample 75" in doc.get("document_text", "")
        assert (doc.get("focused_input") or {}).get("name") == "Search fixture"
    finally:
        if hwnd:
            desktop.user.PostMessageW(hwnd, 0x0010, 0, 0)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)


def test_d2_focus_site_distinguishes_root_and_subpaths(monkeypatch):
    from autogame import desktop_tabs as tabs
    monkeypatch.setattr(tabs, "_windows", lambda _: [(1, "", "Example")])
    monkeypatch.setattr(tabs, "_bring_forward", lambda *_: True)
    monkeypatch.setattr(tabs, "inventory", lambda *a, **kw: {"matched": {"url": "https://example.org/post/1", "index": 0, "name": "Post"}})
    assert tabs.focus_site(None, "https://example.org/") == ("", {})
    assert tabs.focus_site(None, "https://example.org/post/2") == ("", {})
    note, info = tabs.focus_site(None, "https://example.org/post/1")
    assert note and info["url"] == "https://example.org/post/1"


def test_d3_baidu_activates_background_window_and_rereads_foreground(monkeypatch):
    import threading
    from autogame import desktop_tabs as tabs
    front = {"hwnd": 10}
    docs = {
        10: {"url": "http://localhost/console", "links": []},
        11: {"url": "https://www.baidu.com/s?wd=%E6%B5%8B%E8%AF%95",
             "links": [{"name": "测试结果", "url": "https://www.baidu.com/link?url=ok"}]},
    }
    desktop = SimpleNamespace(user=SimpleNamespace(GetForegroundWindow=lambda: front["hwnd"]))
    monkeypatch.setattr(desktop_agent, "_find_window", lambda *_: [(10, "chrome.exe", "Console"), (11, "chrome.exe", "Baidu")])
    monkeypatch.setattr(desktop_agent, "_page_doc", lambda hwnd: docs[hwnd])
    monkeypatch.setattr(tabs, "_windows", lambda _: [(10, "chrome.exe", "Console"), (11, "chrome.exe", "Baidu")])
    monkeypatch.setattr(tabs, "_bring_forward", lambda _, h: front.update(hwnd=h) or True)
    monkeypatch.setattr(tabs, "inventory", lambda hwnd, **kw: {"matched": {"url": docs[hwnd]["url"], "index": 0, "name": "Baidu"}} if "baidu.com" in docs[hwnd]["url"] else {"matched": {}})
    events = []
    note, ok = desktop_agent._run_baidu_search(
        desktop, "测试", threading.Event(), lambda: True,
        lambda msg, kind, **kw: events.append((kind, kw.get("url", ""))),
    )
    assert ok and front["hwnd"] == 11
    assert ("done", docs[11]["url"]) in events


def test_d4_clarification_flow_preserves_zhihu_scroll_and_hits_75(tmp_path, monkeypatch):
    import threading
    queue = PostQueue(tmp_path)
    assert desktop_agent._zhihu_scroll_keyword("打开知乎，一直往下翻") == ""
    ident = queue.prepare_goal("打开知乎，一直往下翻")
    queue.start("Chrome")
    queue.finish(ident, "要找什么关键词？", state="clarify")
    followup_id = queue.prepare_goal("毁三观", followup=ident)
    queue.start("Chrome")
    goal = queue.snapshot(followup_id)["goal"]
    keyword = desktop_agent._zhihu_scroll_keyword(goal)
    assert keyword == "毁三观"

    scrolls = []
    stopped = threading.Event()
    monkeypatch.setattr(stopped, "wait", lambda *_: None)
    monkeypatch.setattr(desktop_agent, "trail_enabled", lambda: False)
    desktop = SimpleNamespace(
        user=SimpleNamespace(GetForegroundWindow=lambda: 17),
        foreground_exe=lambda: "chrome.exe", window_title=lambda _: "知乎",
        owns_point=lambda *_: True, move=lambda *_: None,
        cursor=lambda: (300, 500), scroll_down=lambda: scrolls.append("wheel_down"),
    )
    monkeypatch.setattr(desktop_agent, "_page_doc", lambda _: {
        "url": "https://www.zhihu.com/", "viewport": [0, 100, 1000, 800],
        "visible_questions": [{"title": "普通问题", "url": "https://www.zhihu.com/question/1", "y": 400}]
        if len(scrolls) < 75 else [{"title": "哪些操作很毁三观？", "url": "https://www.zhihu.com/question/75", "y": 500}],
    })
    note, ok = desktop_agent._run_zhihu_scroll(desktop, keyword, stopped, lambda: True, lambda *a, **kw: None)
    assert ok and len(scrolls) == 75 and "毁三观" in note


def test_d5_type_text_aborts_paste_and_submit_on_focus_drift(tmp_path, monkeypatch):
    import json
    import threading
    import numpy as np
    from autogame.config import AppConfig
    from autogame.decision.page_choice import PageExperience

    queue = PostQueue(tmp_path)
    queue.prepare_goal("在页面搜索测试")
    ident = queue.start("Example")
    sent_keys = []
    monkeypatch.setattr(desktop_agent, "_send_combo", lambda _, *keys: sent_keys.append(keys))
    monkeypatch.setattr(desktop_agent, "write_clipboard_text", lambda _: True)
    monkeypatch.setattr(desktop_agent, "trail_enabled", lambda: False)
    doc_calls = {"n": 0}
    def page_doc(_hwnd):
        doc_calls["n"] += 1
        # First 2 reads see search box focused; 3rd read (right before CTRL+V) sees focus drifted to comment box.
        field = {"id": "1", "name": "搜索"} if doc_calls["n"] <= 2 else {"id": "2", "name": "评论"}
        return {"title": "Example", "url": "https://example.org/", "focused_input": field, "links": []}
    monkeypatch.setattr(desktop_agent, "_page_doc", page_doc)
    monkeypatch.setattr(desktop_agent, "_find_window", lambda *_: [])
    desktop = SimpleNamespace(
        kernel=object(),
        user=SimpleNamespace(GetForegroundWindow=lambda: 17, GetClipboardSequenceNumber=lambda: 1),
        foreground_exe=lambda: "chrome.exe", window_title=lambda _: "Example",
        region=lambda _: (0, 0, 300, 200),
    )
    class Reader:
        async def read(self, _frame):
            return [("搜索", (10, 10, 80, 30))]
    calls = {"n": 0}
    def chat(_ep, system, _payload):
        calls["n"] += 1
        if system == desktop_agent._PLAN_SYSTEM:
            return json.dumps({"mode": "execute", "plan": ["输入搜索"], "checks": {"site": "example.org"}})
        return json.dumps({"op": "type_text", "text": "hello", "enter": True})
    monkeypatch.setattr(desktop_agent, "chat", chat)
    stop = threading.Event()
    desktop_agent.run_desktop_goal(
        AppConfig(), desktop, queue, ident, "在页面搜索测试", stop,
        reader=Reader(), capture_factory=lambda r: SimpleNamespace(grab=lambda: np.zeros((200, 300, 3), np.uint8)),
        experience=PageExperience(), max_steps=1,
    )
    assert ("CTRL", "V") not in sent_keys and ("ENTER",) not in sent_keys


def test_d6_read_page_prefers_document_without_ctrl_a(tmp_path, monkeypatch):
    import json
    import threading
    import numpy as np
    from autogame.config import AppConfig
    from autogame.decision.page_choice import PageExperience

    queue = PostQueue(tmp_path)
    queue.prepare_goal("读取正文")
    ident = queue.start("Example")
    sent_keys = []
    monkeypatch.setattr(desktop_agent, "_send_combo", lambda _, *keys: sent_keys.append(keys))
    monkeypatch.setattr(desktop_agent, "trail_enabled", lambda: False)
    monkeypatch.setattr(desktop_agent, "_page_doc", lambda _: {
        "title": "Example", "url": "https://example.org/post", "document_text": "完整正文内容", "links": [],
    })
    monkeypatch.setattr(desktop_agent, "_find_window", lambda *_: [])
    desktop = SimpleNamespace(
        kernel=object(),
        user=SimpleNamespace(GetForegroundWindow=lambda: 17, GetClipboardSequenceNumber=lambda: 1),
        foreground_exe=lambda: "chrome.exe", window_title=lambda _: "Example",
        region=lambda _: (0, 0, 300, 200),
    )
    class Reader:
        async def read(self, _frame):
            return [("正文", (10, 10, 80, 30))]
    def chat(_ep, system, _payload):
        if system == desktop_agent._PLAN_SYSTEM:
            return json.dumps({"mode": "execute", "plan": ["读页"], "checks": {"site": "example.org"}})
        return json.dumps({"op": "read_page"})
    monkeypatch.setattr(desktop_agent, "chat", chat)
    desktop_agent.run_desktop_goal(
        AppConfig(), desktop, queue, ident, "读取正文", threading.Event(),
        reader=Reader(), capture_factory=lambda r: SimpleNamespace(grab=lambda: np.zeros((200, 300, 3), np.uint8)),
        experience=PageExperience(), max_steps=1,
    )
    assert ("CTRL", "A") not in sent_keys and ("CTRL", "C") not in sent_keys


def test_d7_occluding_window_blocks_mouse_down():
    from autogame.desktop_collector import _click_point
    clicks = []
    desktop = SimpleNamespace(
        user=SimpleNamespace(GetForegroundWindow=lambda: 1),
        window_title=lambda _: "window",
        cursor=lambda: (50, 50),
        move=lambda *_: None,
        owns_point=lambda *_: False,
        press=lambda kind, code, down: clicks.append((kind, code, down)),
    )
    guard = desktop_agent.ObservedInput(desktop, 1, "window", SimpleNamespace(is_set=lambda: False))
    with pytest.raises(desktop_agent.WindowChanged):
        _click_point(guard, 50, 50)
    assert not clicks


def test_d9_zhihu_scroll_handles_reader_error_occlusion_and_destroyed_hwnd(monkeypatch):
    import threading
    stopped = threading.Event()
    monkeypatch.setattr(stopped, "wait", lambda *_: None)
    monkeypatch.setattr(desktop_agent, "trail_enabled", lambda: False)
    front = {"hwnd": 17, "alive": True}
    scrolls = []
    events = []
    docs = iter([
        {"url": "https://www.zhihu.com/", "viewport": [0, 100, 1000, 800], "visible_questions": []},
        {"error": "uia_read_failed"},
        {"url": "https://www.zhihu.com/", "viewport": [0, 100, 1000, 800], "visible_questions": []},
        {"url": "https://www.zhihu.com/", "viewport": [0, 100, 1000, 800], "visible_questions": []},
        {"url": "https://www.zhihu.com/", "viewport": [0, 100, 1000, 800],
         "visible_questions": [{"title": "目标话题", "url": "https://www.zhihu.com/question/9", "y": 400}]},
    ])
    def next_doc(_hwnd):
        d = next(docs)
        if d.get("url") and front["hwnd"] == 17 and len(scrolls) == 1:
            front["alive"] = False
            front["hwnd"] = 29
        return d
    desktop = SimpleNamespace(
        user=SimpleNamespace(GetForegroundWindow=lambda: front["hwnd"], IsWindow=lambda h: h == 29 or front["alive"]),
        foreground_exe=lambda: "chrome.exe", window_title=lambda _: "知乎",
        owns_point=lambda *_: True, move=lambda *_: None,
        cursor=lambda: (300, 500), scroll_down=lambda: scrolls.append(1),
    )
    monkeypatch.setattr(desktop_agent, "_page_doc", next_doc)
    note, ok = desktop_agent._run_zhihu_scroll(
        desktop, "目标话题", stopped, lambda: True,
        lambda msg, kind, **kw: events.append((kind, msg)),
    )
    assert ok and "目标话题" in note
    assert any(kind == "scroll_wait" and "读取页面失败" in msg for kind, msg in events)
    assert any(kind == "scroll_resume" for kind, _ in events)


def test_d11_irrelevant_title_change_does_not_reinforce_experience(tmp_path, monkeypatch):
    import json
    import threading
    import numpy as np
    from autogame.config import AppConfig
    from autogame.decision.page_choice import PageExperience

    queue = PostQueue(tmp_path)
    queue.prepare_goal("点开目标链接")
    ident = queue.start("Example")
    exp = PageExperience()
    recorded, fed = [], []
    monkeypatch.setattr(exp, "record", lambda *a, **kw: recorded.append(a))
    monkeypatch.setattr(exp, "feedback", lambda *a, **kw: fed.append(a))
    monkeypatch.setattr(desktop_agent, "_click_point", lambda *a, **kw: (0, 0))
    monkeypatch.setattr(desktop_agent, "trail_enabled", lambda: False)
    monkeypatch.setattr(desktop_agent, "_page_doc", lambda _: {
        "title": "Changed Title", "url": "https://example.org/",
        "links": [{"name": "错误按钮", "url": "https://example.org/target"}],
    })
    monkeypatch.setattr(desktop_agent, "_find_window", lambda *_: [])
    titles = iter(["Example", "Changed Title", "Changed Title"])
    desktop = SimpleNamespace(
        kernel=object(),
        user=SimpleNamespace(GetForegroundWindow=lambda: 17, GetClipboardSequenceNumber=lambda: 1),
        foreground_exe=lambda: "chrome.exe", window_title=lambda _: next(titles, "Changed Title"),
        region=lambda _: (0, 0, 300, 200),
    )
    class Reader:
        async def read(self, _frame):
            return [("错误按钮", (10, 10, 80, 30))]
    def chat(_ep, system, _payload):
        if system == desktop_agent._PLAN_SYSTEM:
            return json.dumps({"mode": "execute", "plan": ["点击"], "checks": {"site": "example.org"}})
        return json.dumps({"op": "click_text", "id": 0})
    monkeypatch.setattr(desktop_agent, "chat", chat)
    desktop_agent.run_desktop_goal(
        AppConfig(), desktop, queue, ident, "点开目标链接", threading.Event(),
        reader=Reader(), capture_factory=lambda r: SimpleNamespace(grab=lambda: np.zeros((200, 300, 3), np.uint8)),
        experience=exp, max_steps=1,
    )
    assert not recorded and not fed


def test_d13_concurrent_reads_during_updates_and_cancel(tmp_path):
    import threading
    import time
    queue = PostQueue(tmp_path)
    ident = queue.prepare_goal("长任务")
    queue.start("Chrome")
    errors = []
    stop = threading.Event()
    def reader():
        while not stop.is_set():
            try:
                queue.snapshot(ident)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
    threads = [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    for i in range(15):
        queue.progress(ident, f"第 {i} 屏")
    t0 = time.monotonic()
    assert queue.cancel("用户取消")
    latency = time.monotonic() - t0
    stop.set()
    for t in threads:
        t.join(timeout=2)
    assert not errors
    assert latency < 1.0
    assert queue.snapshot(ident)["state"] == "stopped"


def test_s1_auth_matrix_loopback_and_non_loopback(tmp_path, monkeypatch):
    from test_settings import _cfg, _hub, _client, _h
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    cfg = _cfg()
    cfg.server.host = "127.0.0.1"
    cfg.server.require_token = False
    c_open = _client(cfg, _hub(cfg))
    assert c_open.get("/api/config").status_code == 200
    assert c_open.post("/api/locate", json={"target": "gold"}).status_code == 200

    cfg_lan = _cfg()
    cfg_lan.server.host = "0.0.0.0"
    cfg_lan.server.require_token = False
    c_lan = _client(cfg_lan, _hub(cfg_lan))
    assert c_lan.get("/api/config").status_code == 401
    assert c_lan.post("/api/locate", json={"target": "gold"}).status_code == 401
    assert c_lan.get("/api/config", headers=_h()).status_code == 200
    assert c_lan.post("/api/locate", json={"target": "gold"}, headers=_h()).status_code == 200


def test_s2_sensitive_marker_never_appears_in_default_logs(tmp_path, monkeypatch):
    from autogame import desktop_trace
    from autogame.decision.model_io import observe_model_requests, post_json
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    marker = "SENSITIVE_MARKER_XYZ_98765"
    for event in ("goal", "plan", "observe", "click", "paste", "done", "finish"):
        desktop_trace.trace(event, marker, text=marker, url="https://example.org/?q=" + marker, job="j1")
    resp = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"ok": True})
    with observe_model_requests(lambda name, model, provider: desktop_trace.trace("model_request", f"调用 {name}", provider=provider, model=model)):
        post_json(lambda *_a, **_kw: resp, "https://api.deepseek.com/v1/chat/completions",
                  provider="openai", model="deepseek-chat", payload={"secret": marker})
    log_text = desktop_trace.path().read_text(encoding="utf-8")
    assert marker not in log_text
    assert "调用 DeepSeek" in log_text


def test_g2_locate_does_not_rerun_detector_or_mutate_persistence(monkeypatch):
    from test_settings import _cfg, _hub, _client
    from autogame.protocol import Pillar, SceneState
    cfg = _cfg()
    hub = _hub(cfg)
    calls = []
    monkeypatch.setattr(hub.pipeline.detector, "process", lambda *_: calls.append(1) or SceneState(ts_ms=1000, w=1280, h=720, character=(640, 360)))
    hub._latest_scene = SceneState(
        ts_ms=1000, w=1280, h=720, character=(640, 360),
        pillars=[Pillar(color="gold", cx=100, cy=200, x=100, y=210, w=20, h=40, area=800, distance=5.0)],
    )
    c = _client(cfg, hub)
    r1 = c.post("/api/locate", json={"target": "gold"}).json()
    r2 = c.post("/api/locate", json={"target": "gold"}).json()
    assert r1 == r2 and r1["found"] is True and r1["target"] == "gold"
    assert not calls


def test_full_trace_switch_is_opt_in(tmp_path, monkeypatch):
    """默认日志不含页面原文；要看全文必须显式打开 AUTOGAME_TRACE_FULL。"""
    from autogame import desktop_trace
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    monkeypatch.delenv("AUTOGAME_TRACE_FULL", raising=False)
    desktop_trace.trace("observe", "页面原文 MARKER_DEFAULT_XYZ")
    text = desktop_trace.path().read_text(encoding="utf-8")
    assert "MARKER_DEFAULT_XYZ" not in text
    monkeypatch.setenv("AUTOGAME_TRACE_FULL", "1")
    desktop_trace.trace("observe", "页面原文 MARKER_FULL_XYZ")
    assert "MARKER_FULL_XYZ" in desktop_trace.path().read_text(encoding="utf-8")
