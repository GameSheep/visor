"""桌面闭环回放。设置 AUTOGAME_LIVE_REPLAY=1 可额外验证已配置的真实模型。"""
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from autogame import desktop_agent as agent
from autogame.config import AppConfig, load_config
from autogame.decision.page_choice import PageExperience
from autogame.desktop_posts import PostQueue


def replay(tmp_path, monkeypatch, goal, respond=None, stop=None):
    queue = PostQueue(tmp_path)
    queue.prepare_goal(goal)
    ident = queue.start("样品登记")
    event = stop or threading.Event()
    opened = []
    clipboard = {"sequence":0, "text":""}
    def copy_keys(_, *keys):
        if keys == ("CTRL","C"):
            clipboard.update(sequence=clipboard["sequence"]+1, text="样品编号\nAX-41\nCZ-92")
    monkeypatch.setattr(agent,"_send_combo",copy_keys)
    monkeypatch.setattr(agent,"read_clipboard_text",lambda:clipboard["text"])
    desktop = SimpleNamespace(
        user=SimpleNamespace(GetForegroundWindow=lambda: 17,
                             GetClipboardSequenceNumber=lambda:clipboard["sequence"]),
        window_title=lambda hwnd: Path(opened[-1]).name if opened else "样品登记",
        foreground_exe=lambda: "notepad++.exe" if opened else "samples.exe",
        region=lambda hwnd: (0,0,300,200),
    )
    class Reader:
        async def read(self, frame):
            labels = (Path(opened[-1]).read_text(encoding="utf-8-sig").splitlines() if opened
                      else ["样品编号","编号 AX-41","编号 CZ-92"])
            return [(text,(20,20*i,180,20*i+16)) for i,text in enumerate(labels)]
    monkeypatch.setattr(agent,"open_editor",opened.append)
    if respond:
        monkeypatch.setattr(agent,"chat",respond)
    agent.run_desktop_goal(AppConfig() if respond else load_config("config.yaml"),
                           desktop,queue,ident,goal,event,reader=Reader(),
                           capture_factory=lambda region: SimpleNamespace(grab=lambda:np.zeros((200,300,3),np.uint8)),
                           experience=PageExperience(),max_steps=18)
    return queue.snapshot(),opened


PLAN = {"mode":"execute","plan":["读取编号","交付文件"],"checks":{"count":2,"editor":"notepad++"}}


def test_baidu_search_checks_result_document_before_finishing(tmp_path, monkeypatch):
    query = "当前美元的汇率"
    search_url = "https://www.baidu.com/s?" + agent.urlencode({"wd": query})
    result_link = {"name": "美元汇率", "url": "https://www.baidu.com/link?url=sample"}
    documents = iter([
        {"url": "http://127.0.0.1:8765/settings", "links": [result_link]},
        {"url": search_url, "links": []},
        {"url": search_url, "links": [result_link]},
    ])
    navigations = []
    monkeypatch.setattr(agent, "_browser_links", lambda *_: next(documents))
    monkeypatch.setattr(agent, "_open_site", lambda url: navigations.append(url) or "已向 Chrome 发出打开网址请求")
    job, _ = replay(tmp_path, monkeypatch, f"打开百度，搜索一下{query}",
                    lambda *_: pytest.fail("The explicit search should not need a model plan"))
    assert navigations == [search_url]
    assert job["state"] == "done"
    assert next(documents, None) is None


@pytest.mark.parametrize(("target_scroll", "cancel"), [(1, False), (75, False), (75, True)])
def test_zhihu_scroll_until_visible_match_or_cancel(tmp_path, monkeypatch, target_scroll, cancel):
    goal = "打开知乎，一直往下翻，直到问题标题包含deepseek就停下"
    queue = PostQueue(tmp_path)
    queue.prepare_goal(goal)
    ident = queue.start("知乎")
    events = []
    positions = []
    waits = []
    stopped = threading.Event()

    def scroll_down():
        events.append("wheel_down")
        if cancel and len(events) == target_scroll:
            stopped.set()

    unrelated = {"title": "另一个问题", "url": "https://www.zhihu.com/question/1", "y": 400}
    related = {"title": "为什么 DeepSeek 要开源？", "url": "https://www.zhihu.com/question/2", "y": 500}
    desktop = SimpleNamespace(
        user=SimpleNamespace(GetForegroundWindow=lambda: 17),
        foreground_exe=lambda: "chrome.exe", window_title=lambda _: "知乎",
        owns_point=lambda *_: True, move=lambda *point: positions.append(point),
        cursor=lambda: positions[-1] if positions else (-900, 350),
        scroll_down=scroll_down,
    )
    monkeypatch.setattr(agent, "trail_enabled", lambda: False)
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    monkeypatch.setattr(stopped, "wait", lambda delay: waits.append(delay))
    monkeypatch.setattr(agent, "_page_doc", lambda _: {
        "url": "https://www.zhihu.com/", "viewport": [0, 100, 1000, 800],
        "links": [{"name": related["title"], "url": related["url"]}],
        "visible_questions": [unrelated] if len(events) < target_scroll else [unrelated, related],
    })
    monkeypatch.setattr(agent, "chat", lambda *_: pytest.fail("Explicit scrolling must not invoke the model"))
    agent.run_desktop_goal(AppConfig(), desktop, queue, ident, goal, stopped)
    assert agent._zhihu_scroll_keyword("打开知乎，一直往下翻，直到有问题的标题包含毁三观 就停下") == "毁三观"
    assert events == ["wheel_down"] * target_scroll
    assert positions[0][0] < 0 and positions[-1] == (300, 500)
    assert (1.5 in waits) == (target_scroll > 8)
    job = queue.snapshot()
    assert job["state"] == ("stopped" if cancel else "done")
    assert (related["title"] in job["note"]) is not cancel


def test_model_request_logging_uses_actual_endpoint():
    from autogame.decision.model_io import observe_model_requests, post_json

    calls = []
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {})
    with observe_model_requests(lambda *fields: calls.append(fields)):
        for url, provider, model in [
            ("https://api.deepseek.com/v1/chat/completions", "openai", "deepseek-chat"),
            ("http://10.0.0.103:8011/v1/decide", "chinese_decision", "chinese-decision-unified-0.8b"),
        ]:
            post_json(lambda *_a, **_kw: response, url, provider=provider, model=model, payload={})
    assert calls == [
        ("DeepSeek", "deepseek-chat", "openai"),
        ("本机/局域网模型", "chinese-decision-unified-0.8b", "chinese_decision"),
    ]


@pytest.mark.parametrize("result",[
    {"mode":"answer","reply":"这里只讨论。"},
    {"mode":"clarify","reply":"需要哪两个编号？"},
    {"mode":"execute","plan":["随便点"],"checks":{}},
])
def test_no_action_without_verifiable_goal(tmp_path,monkeypatch,result):
    job,opened = replay(tmp_path,monkeypatch,"看看能做些什么",lambda *a:json.dumps(result))
    assert job["state"]==("clarify" if result["mode"]=="clarify" else "stopped")
    assert not opened and not job["posts"]


def test_replan_recovers_without_lowering_target(tmp_path,monkeypatch):
    plans = []
    def respond(endpoint,system,payload):
        if system == agent._PLAN_SYSTEM:
            plans.append(json.loads(payload))
            result = PLAN
        elif len(plans)==1:
            result = {"op":"done"}
        else:
            result = ({"op":"collect","items":["AX-41","CZ-92"]} if not json.loads(payload)["collected_count"]
                      else {"op":"paste_collected"})
        return json.dumps(result)
    job,opened = replay(tmp_path,monkeypatch,"收集两个编号",respond)
    assert len(plans)==2 and plans[1]["recent_feedback"]
    assert job["state"]=="done" and len(opened)==1 and len(job["posts"])==2


def test_stop_during_model_call_discards_late_action(tmp_path,monkeypatch):
    stop = threading.Event()
    def respond(endpoint,system,payload):
        if system == agent._PLAN_SYSTEM:
            return json.dumps(PLAN)
        stop.set()
        return '{"op":"collect","items":["AX-41","CZ-92"]}'
    job,opened = replay(tmp_path,monkeypatch,"摘录编号",respond,stop)
    assert not job["posts"] and not opened


@pytest.mark.skipif(os.getenv("AUTOGAME_LIVE_REPLAY")!="1",reason="显式开启真实模型回放")
def test_live_desktop_goal(tmp_path,monkeypatch):
    job,opened = replay(tmp_path,monkeypatch,"把面板上的两个编号摘下来放到 Notepad++，方便我对照。")
    assert job["state"]=="done", job["note"]
    assert len(opened)==1
    result=Path(opened[0]).read_text(encoding="utf-8-sig")
    assert "AX-41" in result and "CZ-92" in result

@pytest.mark.parametrize("path", ["/api/assistant/ask","/api/command","/api/assistant/voice"])
def test_semantic_entry_uses_original_goal_and_tracks_real_status(tmp_path, monkeypatch, path):
    from autogame.assistant import voice
    from autogame.decision import llm_client
    from autogame.executor import DryRunExecutor
    from autogame.server.app import create_app
    from autogame.server.hub import Hub
    from autogame.vision.pipeline import VisionPipeline
    from fastapi.testclient import TestClient
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    goal = "把两行样品编号摘出来，交给我对照"
    monkeypatch.setattr(llm_client,"chat",lambda *a,**kw:json.dumps({
        "action":"desktop_goal","action_arg":{"goal":"不能替换原话"},"reply":"准备处理"}))
    monkeypatch.setattr(voice,"transcribe",lambda *a:goal)
    cfg=AppConfig()
    cfg.server.require_token=True
    cfg.server.token="test"
    hub=Hub(cfg,DryRunExecutor(cfg.executor),VisionPipeline(cfg.vision))
    client=TestClient(create_app(cfg,hub,""),headers={"X-Token":"test"})
    response=client.post(path,**({"content":b"sample"} if path.endswith("voice") else {"json":{"text":goal}}))
    ident=response.json()["desktop_job"]
    queue=PostQueue()
    assert queue.snapshot()["goal"]==goal
    assert client.get("/api/desktop/jobs/"+ident).json()["state"]=="pending"
    queue.start("登记")
    queue.progress(ident,"核对编号")
    assert client.get("/api/desktop/jobs/"+ident).json()["note"]=="核对编号"
    queue.finish(ident,"放到哪个编辑器？",state="clarify")
    reply=client.post("/api/assistant/ask",json={"text":"Notepad++"})
    assert reply.json()["desktop_job"] != ident
    assert goal in queue.snapshot()["goal"] and "Notepad++" in queue.snapshot()["goal"]

def test_full_text_uses_local_clipboard_span(tmp_path, monkeypatch):
    plan = {"mode":"execute","plan":["复制原文","提取正文"],"checks":{"count":1,"body":True}}
    actions = iter([
        {"op":"collect","items":[{"title":"样品编号","body":"伪造的文字"}]},
        {"op":"read_page"},
        {"op":"collect","items":[{"title":"样品编号","body_lines":[2,3]}]},
    ])
    def respond(endpoint, system, payload):
        result = plan if system == agent._PLAN_SYSTEM else next(actions)
        return json.dumps(result)
    job,_ = replay(tmp_path,monkeypatch,"把样品清单连同正文保存",respond)
    assert job["state"] == "done"
    assert job["posts"] == [{"title":"样品编号","body":"AX-41\nCZ-92","url":""}]


def test_replan_cannot_reduce_count(tmp_path,monkeypatch):
    calls = []
    def respond(endpoint,system,payload):
        if system == agent._PLAN_SYSTEM:
            calls.append(1)
            result = PLAN if len(calls)==1 else {**PLAN,"checks":{"count":1}}
        else:
            result = {"op":"blocked","reason":"找不到第二条"}
        return json.dumps(result)
    job,opened = replay(tmp_path,monkeypatch,"收集两条",respond)
    assert len(calls)>1 and job["state"]=="stopped" and not opened


def test_stop_between_keys_releases_modifiers(monkeypatch):
    from autogame.desktop_collector import _send_combo
    event = threading.Event()
    keys = []
    def press(kind,code,down):
        keys.append((code,down))
        if down:
            event.set()
    desktop = SimpleNamespace(user=SimpleNamespace(GetForegroundWindow=lambda:1),
                              window_title=lambda hwnd:"文档",press=press)
    with pytest.raises(agent.WindowChanged):
        _send_combo(agent.ObservedInput(desktop,1,"文档",event), "CTRL","V")
    assert keys == [(17,True),(17,False)]

def test_find_tab_keeps_the_tab_already_on_the_site(monkeypatch):
    """NodeSeek 的「情报版块」标题里没有站名，但当前标签页的网址就是目标站点。

    这时既不该切走，更不该新开一个 —— 以前按标题匹配不到就开新标签，
    用户看到的就是"明明开着，它又开了一个"。
    """
    from autogame import desktop_tabs as tabs

    user = SimpleNamespace(GetForegroundWindow=lambda: 8, IsIconic=lambda _: False,
                           SetForegroundWindow=lambda hwnd: None)
    desktop = SimpleNamespace(user=user, window_title=lambda hwnd: "情报版块")
    monkeypatch.setattr(tabs, "_find_window", lambda d, p: [(8, "chrome.exe", "情报版块")])
    calls = []

    def fake_inventory(hwnd, **kw):
        calls.append(kw)
        return {
            "window": "情报版块 - Google Chrome",
            "tabs": [{"index": 0, "name": "情报版块", "selected": True}],
            "selectedIndex": 0,
            "matched": {"index": 0, "name": "情报版块",
                        "url": "https://www.nodeseek.com/categories/info"},
        }

    monkeypatch.setattr(tabs, "inventory", fake_inventory)
    note, info = tabs.find(desktop, "nodeseek.com", threading.Event())
    assert "当前就停在" in note and "没有新开标签" in note
    assert info["url"].endswith("/categories/info")
    assert calls and calls[0]["match"] == "nodeseek" and calls[0]["match_url"] == "nodeseek"


def test_find_tab_switches_to_existing_background_tab(monkeypatch):
    from autogame import desktop_tabs as tabs

    user = SimpleNamespace(GetForegroundWindow=lambda: 8, IsIconic=lambda _: False,
                           SetForegroundWindow=lambda hwnd: None)
    desktop = SimpleNamespace(user=user, window_title=lambda hwnd: "控制台")
    monkeypatch.setattr(tabs, "_find_window", lambda d, p: [(8, "chrome.exe", "控制台")])
    monkeypatch.setattr(tabs, "inventory", lambda hwnd, **kw: {
        "window": "控制台 - Google Chrome",
        "tabs": [{"index": 0, "name": "控制台"}, {"index": 1, "name": "NodeSeek"}],
        "selectedIndex": 0,
        "matched": {"index": 1, "name": "NodeSeek", "url": "https://www.nodeseek.com/"},
    })
    note, info = tabs.find(desktop, "nodeseek", threading.Event())
    assert "已切到已有标签页" in note and "第 2 个" in note
    assert info["name"] == "NodeSeek"


def test_find_tab_without_chrome_says_to_open_the_site(monkeypatch):
    from autogame import desktop_tabs as tabs

    desktop = SimpleNamespace(user=SimpleNamespace(GetForegroundWindow=lambda: 1))
    monkeypatch.setattr(tabs, "_find_window", lambda d, p: [])
    note, info = tabs.find(desktop, "nodeseek", threading.Event())
    assert "open_site" in note and info == {}


def test_find_tab_without_keyword_explains_required_field(monkeypatch):
    """模型偶尔只写 op 不写 keyword。以前这会白占一步，现在直接告诉它缺什么。"""
    from autogame import desktop_tabs as tabs

    note, info = tabs.find(SimpleNamespace(user=SimpleNamespace()), "", threading.Event())
    assert "keyword" in note and "未执行" in note and info == {}


def test_keyword_of_accepts_url_host_and_chinese_board():
    from autogame.desktop_tabs import keyword_of

    assert keyword_of("https://www.nodeseek.com/categories/info") == "nodeseek"
    assert keyword_of("nodeseek.com") == "nodeseek"
    assert keyword_of("NodeSeek") == "nodeseek"
    assert keyword_of("情报") == "情报"


def test_same_site_is_not_opened_twice(tmp_path, monkeypatch):
    plan = {"mode":"execute","plan":["打开站点"],"checks":{"count":1,"editor":"notepad++"}}
    actions = iter([
        {"op":"open_site","url":"https://www.nodeseek.com"},
        {"op":"open_site","url":"https://www.nodeseek.com"},
        {"op":"blocked","reason":"测试结束"},
    ])
    opened = []
    def respond(endpoint, system, payload):
        if system == agent._PLAN_SYSTEM:
            return json.dumps(plan)
        return json.dumps(next(actions,{"op":"blocked","reason":"测试结束"}))
    monkeypatch.setattr(agent,"focus_site",lambda desktop,url:("",{}))
    monkeypatch.setattr(agent,"_open_site",
                        lambda url:opened.append(url) or "已向 Chrome 发出打开网址请求，请在新画面核对目标站点")
    monkeypatch.setattr(agent,"_find_window",lambda d,p:[])
    monkeypatch.setattr(agent,"_browser_links",lambda d,site:{})
    job,_ = replay(tmp_path,monkeypatch,"打开站点",respond)
    assert opened == ["https://www.nodeseek.com"]
    assert job["state"] == "stopped"


def test_open_site_focuses_existing_tab_instead_of_opening(tmp_path, monkeypatch):
    plan = {"mode":"execute","plan":["打开站点"],"checks":{"count":1,"editor":"notepad++"}}
    actions = iter([
        {"op":"open_site","url":"https://www.nodeseek.com"},
        {"op":"blocked","reason":"测试结束"},
    ])
    opened = []
    def respond(endpoint, system, payload):
        if system == agent._PLAN_SYSTEM:
            return json.dumps(plan)
        return json.dumps(next(actions,{"op":"blocked","reason":"测试结束"}))
    monkeypatch.setattr(agent,"focus_site",
                        lambda desktop,url:("Chrome 已经开着 nodeseek.com，已切过去，没有新开标签",
                                            {"url":"https://www.nodeseek.com/categories/info"}))
    monkeypatch.setattr(agent,"_open_site",lambda url:opened.append(url) or "已打开")
    monkeypatch.setattr(agent,"_browser_links",lambda d,site:{})
    replay(tmp_path,monkeypatch,"打开站点",respond)
    assert opened == []


def test_repeated_identical_action_stops_instead_of_looping(tmp_path, monkeypatch):
    """第 13 步还在 find_tab 的那次：模型每轮都发同一个缺关键词的动作。

    以前"相同现场"的判重键里带着 OCR 全文，字符一抖就当成新动作，一路点到
    第 15 步。现在同样动作连续三次就改路，四次就停。
    """
    plan = {"mode":"execute","plan":["找标签页"],"checks":{"count":1,"editor":"notepad++"}}
    def respond(endpoint, system, payload):
        if system == agent._PLAN_SYSTEM:
            return json.dumps(plan)
        return json.dumps({"op":"find_tab","reason":"按域名查找最稳"})
    job,_ = replay(tmp_path,monkeypatch,"找到 nodeseek 的标签页",respond)
    assert job["state"] == "stopped"
    assert "连续重复" in job["note"] or "keyword" in job["note"]


def test_open_site_without_url_explains_the_expected_shape():
    message = agent._open_site("")
    assert "HTTPS" in message and "https://" in message


def test_open_site_starts_installed_chrome_without_open_window(tmp_path,monkeypatch):
    exe = tmp_path/"Google/Chrome/Application/chrome.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    calls=[]
    monkeypatch.setattr(agent.subprocess,"Popen",calls.append)
    agent._open_site("https://www.nodeseek.com/")
    agent._open_site("file:///C:/example")
    assert calls == [[str(exe),"--new-tab","https://www.nodeseek.com/"]]


@pytest.mark.skipif(os.getenv("AUTOGAME_LIVE_REPLAY")!="1",reason="显式开启真实模型回放")
def test_live_plan_from_console_without_preopened_editor():
    cfg = load_config("config.yaml")
    scene = dict(goal="找 Chrome 的 NodeSeek 情报板块 10 条帖子，把标题和正文复制到 Notepad++ 新文件",
                 title="autogame 控制台", exe="cmd.exe", elements=[[0,"autogame 控制台",40,40]])
    plan = agent.make_initial_plan(cfg, **scene, windows=["chrome.exe: 首页 - Google Chrome"])
    assert plan["mode"] == "execute",plan
    checks = agent.Completion.parse(plan["checks"])
    assert checks.count == 10 and checks.editor == "notepad++" and checks.body
    action,_ = agent.plan_next_action(cfg,**scene,plan=plan["plan"],collected=[],clipboard_preview="",
                                      history=[],missing=["条目 0/10","编辑器中打开结果文件"])
    assert action["op"] in {"find_tab","open_site","switch_window"},action


def test_focus_site_reuses_the_same_page(monkeypatch):
    from autogame import desktop_tabs as tabs

    desktop = SimpleNamespace(user=SimpleNamespace(GetForegroundWindow=lambda: 8,
                                                   IsIconic=lambda _: False,
                                                   SetForegroundWindow=lambda hwnd: None))
    monkeypatch.setattr(tabs, "_find_window", lambda d, p: [(8, "chrome.exe", "情报版块")])
    monkeypatch.setattr(tabs, "inventory", lambda hwnd, **kw: {
        "tabs": [{"index": 0, "name": "情报版块"}], "selectedIndex": 0,
        "matched": {"index": 0, "name": "情报版块",
                    "url": "https://www.nodeseek.com/categories/info"},
    })
    note, info = tabs.focus_site(desktop, "https://www.nodeseek.com/categories/info")
    assert "没有新开标签" in note and info["url"].endswith("/categories/info")


def test_focus_site_does_not_reuse_a_different_page_on_the_same_host(monkeypatch):
    """站点开着但停在别的栏目，不能拿它冒充用户要的那一页。"""
    from autogame import desktop_tabs as tabs

    desktop = SimpleNamespace(user=SimpleNamespace(GetForegroundWindow=lambda: 8,
                                                   IsIconic=lambda _: False,
                                                   SetForegroundWindow=lambda hwnd: None))
    monkeypatch.setattr(tabs, "_find_window", lambda d, p: [(8, "chrome.exe", "NodeSeek")])
    monkeypatch.setattr(tabs, "inventory", lambda hwnd, **kw: {
        "tabs": [{"index": 0, "name": "NodeSeek"}], "selectedIndex": 0,
        "matched": {"index": 0, "name": "NodeSeek", "url": "https://www.nodeseek.com/"},
    })
    note, info = tabs.focus_site(desktop, "https://www.nodeseek.com/categories/tech")
    assert note == "" and info == {}


def test_find_tab_tries_shorter_chinese_name_when_one_char_differs(monkeypatch):
    """用户/模型写「情报板块」，页面标题是「情报版块」—— 差一个字也要找到。"""
    from autogame import desktop_tabs as tabs

    desktop = SimpleNamespace(user=SimpleNamespace(GetForegroundWindow=lambda: 8,
                                                   IsIconic=lambda _: False,
                                                   SetForegroundWindow=lambda hwnd: None))
    monkeypatch.setattr(tabs, "_find_window", lambda d, p: [(8, "chrome.exe", "情报版块 - Google Chrome")])
    tried = []

    def fake_inventory(hwnd, **kw):
        tried.append(kw["match"])
        hit = kw["match"] == "情报"
        return {
            "tabs": [{"index": 0, "name": "情报版块"}], "selectedIndex": 0,
            "matched": {"index": 0, "name": "情报版块",
                        "url": "https://www.nodeseek.com/categories/info"} if hit else None,
        }

    monkeypatch.setattr(tabs, "inventory", fake_inventory)
    note, info = tabs.find(desktop, "情报板块", threading.Event())
    assert "已有标签页" in note and info["name"] == "情报版块"
    assert tried == ["情报板块", "情报"]


def test_powershell_scripts_are_utf8_with_bom():
    """没 BOM 时 Windows PowerShell 5.1 会按 GBK 解析 .ps1。

    中文注释里恰好出现 0x5C / 0x7B 这类字节时，脚本会被解析坏，报
    “意外的标记 }” —— 而从 PowerShell 里直接跑却是好的，很难查。
    """
    for name in ("scripts/chrome_tabs.ps1", "scripts/read_chrome_links.ps1"):
        raw = (Path(__file__).resolve().parents[1] / name).read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf"), f"{name} 缺少 UTF-8 BOM"


def test_inventory_decodes_gbk_output(monkeypatch):
    """重定向输出可能是 GBK。严格按 utf-8 解码会把中文标题整个丢掉。"""
    from autogame import desktop_tabs as tabs

    class Result:
        stdout = '{"tabs":[{"index":0,"name":"情报版块"}]}'.encode("gbk")
        returncode = 0

    monkeypatch.setattr(tabs.subprocess, "run", lambda *a, **kw: Result())
    doc = tabs.inventory(1)
    assert doc["tabs"][0]["name"] == "情报版块"


def test_page_doc_uses_persistent_reader_and_does_not_retry_slow_path(monkeypatch):
    """常驻读取进程是这一步的主要提速点：热读 0.1-0.9s，而新起进程要 3-4s。"""
    docs = iter([{"url": "https://www.nodeseek.com/categories/info"}, {}])

    class Reader:
        def read(self, hwnd, *, full=False):
            assert full is True and hwnd == 17
            return next(docs)

    monkeypatch.setattr(agent, "_page_reader", lambda: Reader())
    called = []
    monkeypatch.setattr(agent, "powershell_json", lambda *a, **k: called.append(a) or {"url": "慢路径"})
    assert agent._page_doc(17)["url"].endswith("/categories/info")
    # 常驻进程这一帧读失败：本步按"读不到"处理，不再补一次 8s 的一次性读取
    assert agent._page_doc(17) == {}
    assert called == []


def test_page_doc_falls_back_when_reader_cannot_start(monkeypatch):
    monkeypatch.setattr(agent, "_page_reader", lambda: None)
    monkeypatch.setattr(agent, "powershell_json", lambda *a, **k: {"url": "https://x.test"})
    assert agent._page_doc(17)["url"] == "https://x.test"


def test_prompt_carries_url_and_real_links(monkeypatch):
    """模型要能判断"是不是已经在目标页"，并且用 DOM 原文抄标题，而不是 OCR 噪声。"""
    seen = {}

    def respond(cfg, system, user):
        seen["payload"] = json.loads(user)
        return json.dumps({"op": "wait", "reason": "看一眼"})

    monkeypatch.setattr(agent, "chat", respond)
    act, source = agent.plan_next_action(
        AppConfig(), goal="整理情报 10 条", plan=["进入情报板块"],
        exe="chrome.exe", title="情报版块 - Google Chrome",
        elements=[[0, "情报", 100, 40]], collected=[], clipboard_preview="", history=[],
        url="https://www.nodeseek.com/categories/info",
        links=[{"name": "CloudCone 补货了", "url": "https://www.nodeseek.com/post-1"},
               {"name": "CloudCone", "url": "javascript:void(0)"}],
    )
    payload = seen["payload"]
    assert payload["page"]["url"] == "https://www.nodeseek.com/categories/info"
    assert [l["text"] for l in payload["page"]["links"]] == ["CloudCone 补货了"]
    assert act["op"] == "wait" and source.startswith("model:")


def test_page_doc_uses_persistent_reader_and_does_not_retry_slow_path(monkeypatch):
    """常驻读取进程是这一步的主要提速点：热读 0.1-0.9s，而新起进程要 3-4s。"""
    docs = iter([{"url": "https://www.nodeseek.com/categories/info"}, {}])

    class Reader:
        def read(self, hwnd, *, full=False):
            assert full is True and hwnd == 17
            return next(docs)

    monkeypatch.setattr(agent, "_page_reader", lambda: Reader())
    called = []
    monkeypatch.setattr(agent, "powershell_json", lambda *a, **k: called.append(a) or {"url": "慢路径"})
    assert agent._page_doc(17)["url"].endswith("/categories/info")
    # 常驻进程这一帧读失败：本步按"读不到"处理，不再补一次 8s 的一次性读取
    assert agent._page_doc(17) == {}
    assert called == []


def test_page_doc_falls_back_when_reader_cannot_start(monkeypatch):
    monkeypatch.setattr(agent, "_page_reader", lambda: None)
    monkeypatch.setattr(agent, "powershell_json", lambda *a, **k: {"url": "https://x.test"})
    assert agent._page_doc(17)["url"] == "https://x.test"


def test_prompt_carries_url_and_real_links(monkeypatch):
    """模型要能判断"是不是已经在目标页"，并且用 DOM 原文抄标题，而不是 OCR 噪声。"""
    seen = {}

    def respond(cfg, system, user):
        seen["payload"] = json.loads(user)
        return json.dumps({"op": "wait", "reason": "看一眼"})

    monkeypatch.setattr(agent, "chat", respond)
    act, source = agent.plan_next_action(
        AppConfig(), goal="整理情报 10 条", plan=["进入情报板块"],
        exe="chrome.exe", title="情报版块 - Google Chrome",
        elements=[[0, "情报", 100, 40]], collected=[], clipboard_preview="", history=[],
        url="https://www.nodeseek.com/categories/info",
        links=[{"name": "CloudCone 补货了", "url": "https://www.nodeseek.com/post-1"},
               {"name": "CloudCone", "url": "javascript:void(0)"}],
    )
    payload = seen["payload"]
    assert payload["page"]["url"] == "https://www.nodeseek.com/categories/info"
    assert [l["text"] for l in payload["page"]["links"]] == ["CloudCone 补货了"]
    assert act["op"] == "wait" and source.startswith("model:")
