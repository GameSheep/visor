"""卡死判定：同一个入口反复点必须被封死，不能靠模型自觉。

16:23 那次同一个「搜索（/或ctrl+/）」被点了 12 次。原因是 OCR 每帧给它的
id 和中心坐标都不一样，按动作 JSON 判重永远判成"新动作"。这里锁住的正是这条：
目标按文字认，点两次没推进就封路，第三次连执行都不执行。
"""
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from autogame import desktop_agent as agent
from autogame.desktop_posts import PostQueue
from autogame.desktop_stall import (
    StallGuard,
    compare,
    norm,
    shortcuts,
    target_of,
)
from autogame.config import AppConfig


# ═══════════════════════ 1. 纯函数 ═══════════════════════

def test_same_label_with_different_ids_is_one_target():
    """OCR 的编号每帧都变，文字不变——判重必须按文字。"""
    first = [["元素"] and [3, "搜索（/或ctrl+/）", 900, 140]]
    second = [[7, "搜索 (/或ctrl+/)", 940, 144]]
    assert target_of({"op": "click_text", "id": 3}, first) == \
           target_of({"op": "click_text", "id": 7}, second)


def test_compare_ignores_ocr_punctuation_noise():
    """同一屏 OCR 两次结果只差标点，不能被当成"画面变了"。"""
    before = ["127．0", "情报版块", "[NQ+TQ] AaITR：日本 KDDI 静态家宽"]
    after = ["127.0", "情报版块", "[NQ+TQ] AaITR: 日本 KDDI 静态家宽"]
    diff = compare(before, after)
    assert diff.similarity > 0.95 and not diff.changed


def test_compare_reports_what_appeared():
    diff = compare(["首页", "情报版块"], ["首页", "情报版块", "搜索 CloudCone", "结果 1", "结果 2"])
    assert diff.changed and "搜索 CloudCone" in diff.added
    assert "新增" in diff.describe()


def test_shortcut_hint_is_read_off_the_label():
    """「搜索（/或ctrl+/）」这行字里就写着快捷键，别只看见"搜索"。"""
    found = shortcuts(["搜索（/或ctrl+/）", "情报版块"])
    assert "CTRL+/" in found


# ═══════════════════════ 2. 封路规则 ═══════════════════════

def test_two_clicks_without_progress_seal_the_target():
    guard = StallGuard()
    quiet = compare(["情报版块", "2025黑五"], ["情报版块", "2025黑五", "广告位一"])
    first = guard.judge("click:搜索", progress=False, diff=quiet)
    assert not first.dead
    second = guard.judge("click:搜索", progress=False, diff=quiet)
    assert second.dead and "封了" in second.dead
    assert guard.dead_reason("click:搜索")

    note, stop = guard.refusal("click:搜索", "CTRL+/")
    assert not stop and "CTRL+/" in note and "hotkey" in note
    note, stop = guard.refusal("click:搜索")
    assert stop, "同一个封死的入口第二次被选中就该收工"


def test_progress_resets_only_the_target_that_made_it():
    """「下一页」每点一次都有新条目，不该被封；封死的「搜索」也不该被顺带解封。"""
    guard = StallGuard()
    for _ in range(2):
        guard.judge("click:搜索", progress=False)
    assert guard.dead_reason("click:搜索")

    guard.judge("click:下一页", progress=True, diff=compare(["1"], ["1", "2"]))
    assert not guard.dead_reason("click:下一页")
    assert guard.dead_reason("click:搜索"), "别的路通了，不等于这条路通了"


def test_no_progress_for_six_steps_stops_the_task():
    guard = StallGuard()
    verdict = None
    for _ in range(6):
        verdict = guard.judge("collect", progress=False)
    assert verdict.stop and guard.no_progress >= 6


def test_new_page_reopens_previously_sealed_labels():
    guard = StallGuard()
    guard.judge("click:下一页", progress=False)
    guard.judge("click:下一页", progress=False)
    assert guard.dead_reason("click:下一页")
    guard.bind("/page/2")
    assert not guard.dead_reason("click:下一页")


def test_big_page_change_is_not_counted_as_a_dead_click():
    """站内换页常常不改网址：画面换掉一大半，说明点击是有效的。"""
    guard = StallGuard()
    diff = compare(["首页 板块 A", "首页 板块 B", "首页 板块 C"],
                   ["搜索结果 一条", "搜索结果 二条", "搜索结果 三条"])
    for _ in range(3):
        guard.judge("click:搜索", progress=False, diff=diff)
    assert not guard.dead_reason("click:搜索")


# ═══════════════════════ 3. 主循环里的封锁 ═══════════════════════

SEARCH_ROWS = ["搜索（/或ctrl+/）", "情报版块", "2025黑五18.66的racknerd dc02有必要续费吗",
               "chatGPT 疑似又出现0元 team 套餐", "土区gemini", "CloudCone 2026 黑五全系列促销汇总",
               "Colocrossing黑五VPS上线了"]


def _run_stuck_click(tmp_path, monkeypatch, *, rotate=True):
    """模型每轮都点同一个「搜索」入口，id 每帧都不一样。

    真实原因：页面上别处多出一行 OCR（悬停提示、广告位）就会让它后面的元素
    编号整体后移。位置不一定变，编号一定变——旧判重键正是被这个带偏的。
    """
    queue = PostQueue(tmp_path)
    goal = "在 NodeSeek 搜索 CloudCone，把前 10 条标题放到 Notepad++"
    queue.prepare_goal(goal)
    ident = queue.start("样品登记")
    frame_index = {"n": 0}
    clicks = []

    desktop = SimpleNamespace(
        user=SimpleNamespace(GetForegroundWindow=lambda: 17, GetClipboardSequenceNumber=lambda: 0),
        window_title=lambda hwnd: "NodeSeek - Google Chrome",
        foreground_exe=lambda: "chrome.exe",
        region=lambda hwnd: (0, 0, 300, 200),
        cursor=lambda: (0, 0),
        move=lambda x, y: None,
        press=lambda *a: None,
    )

    class Reader:
        async def read(self, frame):
            rows = list(SEARCH_ROWS)
            if rotate:                      # 顶部多出一行 ⇒ 后面所有元素的 id 后移 1
                rows.insert(0, "广告位一" if frame_index["n"] % 2 else "广告位二")
            frame_index["n"] += 1
            return [(text, (10, 20 * i, 280, 20 * i + 16)) for i, text in enumerate(rows)]

    plan = {"mode": "execute", "plan": ["在站内搜索 CloudCone", "采集前 10 条标题"],
            "checks": {"count": 10, "editor": "notepad++"}}

    def respond(endpoint, system, payload):
        if system == agent._PLAN_SYSTEM:
            return json.dumps(plan)
        data = json.loads(payload)
        wanted = next((el for el in data["elements"]
                       if "搜索" in str(el[1])), data["elements"][0])
        return json.dumps({"op": "click_text", "id": wanted[0], "reason": "点搜索入口"})

    monkeypatch.setattr(agent, "chat", respond)
    monkeypatch.setattr(agent, "_click_point",
                        lambda controls, x, y, **kw: clicks.append((x, y)) or (0, 0))
    monkeypatch.setattr(agent, "open_editor", lambda path: None)
    monkeypatch.setattr(agent.time, "sleep", lambda seconds: None)

    agent.run_desktop_goal(
        AppConfig(), desktop, queue, ident, goal, threading.Event(), reader=Reader(),
        capture_factory=lambda region: SimpleNamespace(grab=lambda: np.zeros((200, 300, 3), np.uint8)),
        max_steps=20,
    )
    return queue.snapshot(), clicks


def test_repeated_clicks_on_one_entry_are_sealed_not_looped(tmp_path, monkeypatch):
    job, clicks = _run_stuck_click(tmp_path, monkeypatch)
    assert job["state"] == "stopped"
    assert len(clicks) <= 2, f"同一个入口只该点两次，实际 {len(clicks)} 次：{clicks}"
    assert "封" in job["note"] or "没有任何推进" in job["note"]


def test_sealed_click_stops_before_max_steps(tmp_path, monkeypatch):
    """封锁要在几步之内收工，不能一路耗到 max_steps。"""
    job, clicks = _run_stuck_click(tmp_path, monkeypatch)
    assert "达到最大步数" not in job["note"]


def test_trace_explains_the_refusal(tmp_path, monkeypatch):
    """拒绝要留痕，而且要说清为什么、下一步怎么走。"""
    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    from autogame import desktop_trace

    _run_stuck_click(tmp_path / "data", monkeypatch)
    raw = Path(desktop_trace.path()).read_text(encoding="utf-8")
    lines = [json.loads(line) for line in raw.splitlines() if line.strip()]
    events = [line for line in lines if line["event"] in ("stall", "refuse")]
    assert events, "卡死判定必须写进轨迹"
    assert any("点" in line["msg"] and ("封" in line["msg"] or "没有推进" in line["msg"])
               for line in events)


# ═══════════════════════ 4. 快捷键这条路要真的能走 ═══════════════════════

def test_slash_key_is_sendable():
    """页面写着「Ctrl+/」，如果按键表里没有 "/"，给的替代方案会当场抛异常。"""
    from autogame.executor.windows_local import virtual_key

    assert virtual_key("/") == 0xBF
    assert virtual_key("CTRL") == 17


def test_sealed_search_advice_is_a_usable_action():
    """拒绝时给的动作要能直接照着发，不是一句"换个方法"。"""
    guard = StallGuard()
    note, _ = guard.refusal("click:搜索或ctrl", "CTRL+/")
    assert '["CTRL","/"]' in note.replace(" ", "")
    assert "hotkey" in note


# ═══════════════════════ 5. 封路之后要能把活干完 ═══════════════════════

TITLES = [f"CloudCone 2026 黑五促销第 {i} 条" for i in range(1, 11)]


@pytest.mark.parametrize("focused_document", [False, True])
def test_search_input_or_shortcut_finishes(tmp_path, monkeypatch, focused_document):
    """封路不等于放弃：模型看到 dead_paths 和快捷键后，改用键盘把任务做完。

    这是这次修复真正的验收点——不是"停下来别转了"，而是"换条路走通"。
    """
    queue = PostQueue(tmp_path)
    goal = "在 NodeSeek 搜索 CloudCone，把前 10 条标题放到 Notepad++"
    queue.prepare_goal(goal)
    ident = queue.start("登记")
    state = {"focused": False, "typed": False}
    opened = []
    clicks = []

    desktop = SimpleNamespace(
        user=SimpleNamespace(GetForegroundWindow=lambda: 17, GetClipboardSequenceNumber=lambda: 0),
        window_title=lambda hwnd: (Path(opened[-1]).name if opened else "NodeSeek - Google Chrome"),
        foreground_exe=lambda: ("notepad++.exe" if opened else "chrome.exe"),
        region=lambda hwnd: (0, 0, 300, 200),
        cursor=lambda: (0, 0), move=lambda x, y: None, press=lambda *a: None,
    )

    class Reader:
        async def read(self, frame):
            rows = (TITLES + ["搜索（/或ctrl+/）"] if state["typed"]
                    else ["输入框 CloudCone", "搜索（/或ctrl+/）", "情报版块"] if state["focused"]
                    else ["搜索（/或ctrl+/）", "情报版块", "2025黑五 18.66 的 racknerd"])
            return [(text, (10, 20 * i, 280, 20 * i + 16)) for i, text in enumerate(rows)]

    plan = {"mode": "execute", "plan": ["站内搜索", "采集标题"], "checks": {"count": 10, "editor": "notepad++"}}
    if focused_document:
        plan["search_query"] = "CloudCone"
        plan["checks"].update(window="Notepad++", visible=["CloudCone"])
        desktop.kernel = object()
        monkeypatch.setattr(agent, "_find_window", lambda *args: [])
        monkeypatch.setattr(agent, "_page_doc", lambda hwnd: {
            "url": ("https://www.nodeseek.com/search?q=CloudCone" if state["typed"]
                    else "https://www.nodeseek.com/categories/info"),
            "links": [
                {"name": "last reply", "url": "https://www.nodeseek.com/post-99-1#2"},
                {"name": "profile", "url": "https://www.nodeseek.com/space/123"},
                *({"name": title, "url": f"https://www.nodeseek.com/post-{i}-1"}
                  for i, title in enumerate(TITLES, 1)),
            ],
            "focused_input": {"name": "搜索 全部 帖子..."} if state["focused"] and not state["typed"] else None,
        })

    def respond(endpoint, system, payload):
        if system == agent._PLAN_SYSTEM:
            return json.dumps(plan)
        if focused_document and state["typed"]:
            pytest.fail("Verified search results must be collected and delivered without a model call")
        data = json.loads(payload)
        if data["collected_count"]:
            return json.dumps({"op": "paste_collected"})
        if not state["typed"] and "搜索" not in " ".join(data.get("dead_paths") or []):
            el = next(e for e in data["elements"] if "搜索" in str(e[1]))
            return json.dumps({"op": "click_text", "id": el[0], "reason": "点搜索入口"})
        if not state["focused"]:
            return json.dumps({"op": "hotkey", "keys": ["CTRL+/"], "reason": "页面提示的快捷键"})
        if not state["typed"]:
            return json.dumps({"op": "type_text", "text": "CloudCone", "enter": True})
        return json.dumps({"op": "collect", "items": TITLES})

    def keys(controls, *pressed):
        if tuple(pressed) == ("CTRL", "/"):
            state["focused"] = True
        if tuple(pressed) == ("ENTER",):
            state["typed"] = True

    def click(controls, x, y, **kwargs):
        clicks.append((x, y))
        if focused_document:
            state["focused"] = not state["focused"]
        return 0, 0

    monkeypatch.setattr(agent, "chat", respond)
    monkeypatch.setattr(agent, "_send_combo", keys)
    monkeypatch.setattr(agent, "write_clipboard_text", lambda text: True)
    monkeypatch.setattr(agent, "_click_point", click)
    monkeypatch.setattr(agent, "open_editor", opened.append)
    monkeypatch.setattr(agent.time, "sleep", lambda seconds: None)

    agent.run_desktop_goal(
        AppConfig(), desktop, queue, ident, goal, threading.Event(), reader=Reader(),
        capture_factory=lambda region: SimpleNamespace(grab=lambda: np.zeros((200, 300, 3), np.uint8)),
        max_steps=20,
    )
    job = queue.snapshot()
    assert job["state"] == "done", job["note"]
    assert len(clicks) == (1 if focused_document else 2)
    lines = Path(opened[0]).read_text(encoding="utf-8-sig").splitlines()
    assert len(lines) == 10
    assert all(title in lines[i] for i, title in enumerate(TITLES))
    assert not any("https://" in line for line in lines)


def test_click_without_id_is_resolved_from_the_text_it_named():
    """模型把要点的文字写进来了、只是漏了 id —— 不该白占一步。"""
    act = agent.normalize_action({"op": "click_text", "text": "搜索（/或ctrl+/）"},
                                 [[3, "情报版块", 10, 10], [5, "搜索 (/或ctrl+/)", 900, 140]])
    assert act["id"] == 5 and act["label"] == "搜索 (/或ctrl+/)"
    assert agent.action_problem("click_text", act) == ""


def test_click_without_id_and_without_match_still_reports_the_shape():
    act = agent.normalize_action({"op": "click_text", "text": "不存在的按钮"},
                                 [[3, "情报版块", 10, 10]])
    assert "缺少 id" in agent.action_problem("click_text", act)
