"""Static & behavioral audit tests covering all 20 real desktop tasks' routing, safety, and key actions."""
from __future__ import annotations

from types import SimpleNamespace

from autogame.gui_agent import (
    AgentAction,
    RiskLevel,
    analyze_complexity,
    build_action_candidates,
    classify_risk,
)
from autogame.gui_agent import windows_driver as wd
from scripts.run_real_20_with_video import TASKS_20


def test_all_20_tasks_have_valid_complexity_and_safe_routing():
    tiers = {}
    for idx, slug, goal in TASKS_20:
        res = analyze_complexity(goal)
        assert res.tier in ("trivial", "simple", "complex"), f"Task {idx} invalid tier"
        tiers[idx] = res.tier
    assert tiers[9] == "trivial"
    assert tiers[2] == "simple"
    assert tiers[1] == "complex" and tiers[3] == "complex" and tiers[6] == "complex" and tiers[7] == "complex"


def test_task_04_zhihu_scroll_stops_immediately_when_target_found():
    g4 = dict((i, g) for i, _, g in TASKS_20)[4]
    ctx_not_yet = {
        "fields": {
            "active_window": "首页 - 知乎 - Google Chrome",
            "completed_steps": ["launch(chrome) -> ok"],
            "opencv_observations": [
                "前台窗口: chrome.exe (首页 - 知乎 - Google Chrome)",
                "当前网页URL: https://www.zhihu.com/",
                "网页可见链接: Python 3.14 新特性@(300,300)",
            ],
            "last_action_result": "passed",
        }
    }
    _, _, acts1 = build_action_candidates(g4, ctx_not_yet)
    assert "scroll_down" in acts1 and "done_found_target" not in acts1

    ctx_found = {
        "fields": {
            **ctx_not_yet["fields"],
            "opencv_observations": [
                "前台窗口: chrome.exe (首页 - 知乎 - Google Chrome)",
                "当前网页URL: https://www.zhihu.com/",
                "网页可见链接: 如何评价 DeepSeek 最新开源模型？@(300,420)",
            ],
        }
    }
    _, _, acts2 = build_action_candidates(g4, ctx_found)
    assert "done_found_target" in acts2
    assert "DeepSeek" in acts2["done_found_target"]["result"]


def test_task_06_filename_regex_extracts_clean_meeting_txt():
    g6 = dict((i, g) for i, _, g in TASKS_20)[6]
    ctx = {
        "fields": {
            "active_window": "另存为",
            "completed_steps": ["launch(notepad++) -> ok", "type_text(会议纪要) -> ok", "hotkey(ctrl+s) -> ok"],
            "opencv_observations": ["前台窗口: notepad++.exe (另存为)", "屏幕OCR文字: 文件名(N):@(100,450)"],
            "last_action_result": "passed",
        }
    }
    _, _, acts = build_action_candidates(g6, ctx)
    assert "save_filename" in acts
    # Must be clean "...Desktop\meeting.txt", NEVER "...Desktop\写入今天的会议纪要并保存到桌面为meeting.txt"!
    assert acts["save_filename"]["text"].endswith(r"\Desktop\meeting.txt") or acts["save_filename"]["text"].endswith("/Desktop/meeting.txt")
    assert "写入今天" not in acts["save_filename"]["text"]


def test_task_07_bilibili_fullscreen_and_task_10_ctrl_f_page_scope(monkeypatch):
    g7 = dict((i, g) for i, _, g in TASKS_20)[7]
    ctx_bili = {
        "fields": {
            "active_window": "Python异步教程 - 哔哩哔哩",
            "completed_steps": ["launch(chrome) -> ok"],
            "opencv_observations": [
                "前台窗口: chrome.exe (Python异步教程 - 哔哩哔哩)",
                "当前网页URL: https://www.bilibili.com/video/BV1xx411c7mD/",
            ],
            "last_action_result": "passed",
        }
    }
    _, _, acts7 = build_action_candidates(g7, ctx_bili)
    assert "hotkey_fullscreen" in acts7 and acts7["hotkey_fullscreen"]["keys"] == "f"

    # Task 10: Ctrl+F page search offers find_text(scope="page"), and driver does NOT scan Chrome tabs!
    g10 = dict((i, g) for i, _, g in TASKS_20)[10]
    ctx10 = {
        "fields": {
            "active_window": "API Docs - Google Chrome",
            "completed_steps": [],
            "opencv_observations": [
                "前台窗口: chrome.exe (API Docs - Google Chrome)",
                "当前网页URL: https://docs.example.com/auth",
                "网页输入框: Search docs[现有内容:空]@(500,80)",
            ],
            "last_action_result": "无",
        }
    }
    _, _, acts10 = build_action_candidates(g10, ctx10)
    assert "find_in_page" in acts10
    assert acts10["find_in_page"]["action"] == "find_text"
    assert acts10["find_in_page"]["query"] == "API Key"
    assert acts10["find_in_page"]["scope"] == "page"

    # Verify WindowsDesktopDriver find_text(scope="page") skips _match_chrome_tab and runs Ctrl+F directly
    tab_called = {"n": 0}
    sent = []
    fg = {"hwnd": 10, "exe": "chrome.exe", "title": "API Docs - Google Chrome"}
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (100, 100),
        region=lambda _h: (0, 0, 1920, 1080),
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: sent.append(keys))
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _t: True)
    drv = wd.WindowsDesktopDriver()
    monkeypatch.setattr(drv, "_match_chrome_tab", lambda _q: (tab_called.__setitem__("n", tab_called["n"] + 1), ("", {}))[1])
    ok10, _ = drv.execute(AgentAction(action="find_text", query="API Key", scope="page", confidence=0.92))
    assert ok10 is True and tab_called["n"] == 0 and ("CTRL", "F") in sent


def test_task_12_synthesis_escalates_task_17_vscode_escalates_and_task_20_skips_breadcrumb():
    # Task 12: "总结成3条要点" must NOT let 0.8B return raw truncated done_with_info
    g12 = dict((i, g) for i, _, g in TASKS_20)[12]
    ctx12 = {
        "fields": {
            "active_window": "repo - GitHub - Google Chrome",
            "completed_steps": ["launch(chrome) -> ok", "extract_content() -> README"],
            "opencv_observations": [
                "前台窗口: chrome.exe (repo - GitHub - Google Chrome)",
                "当前网页URL: https://github.com/org/repo",
            ],
            "last_action_result": "passed: 【README】 lots of raw text github.com/org/repo",
        }
    }
    _, _, acts12 = build_action_candidates(g12, ctx12)
    assert "done_with_info" not in acts12

    # Task 17: Inside VS Code needing pytest -> escalate cleanly to cloud (no random code clicks)
    g17 = dict((i, g) for i, _, g in TASKS_20)[17]
    ctx17 = {
        "fields": {
            "active_window": "auto-game - Visual Studio Code",
            "completed_steps": ["launch(code) -> ok"],
            "opencv_observations": [
                "前台窗口: code.exe (auto-game - Visual Studio Code)",
                "屏幕OCR文字: pytest@(300,300) | router.py@(200,50)",
            ],
            "last_action_result": "passed",
        }
    }
    _, crit17, acts17 = build_action_candidates(g17, ctx17)
    assert acts17 == {} and list(crit17.keys()) == ["escalate"]

    # Task 20: Right after deep-URI launch(ms-settings:network-wifi), skip clicking "网络和Internet" breadcrumb
    g20 = dict((i, g) for i, _, g in TASKS_20)[20]
    ctx20 = {
        "fields": {
            "active_window": "设置",
            "completed_steps": ["system_info(network) -> ok", "launch(ms-settings:network-wifi) -> ok"],
            "opencv_observations": [
                "前台窗口: ApplicationFrameHost.exe (设置)",
                "屏幕OCR文字: 网络和Internet@(706,75) | WLAN 2@(200,200)",
            ],
            "last_action_result": "passed: opened ms-settings:network-wifi",
        }
    }
    _, _, acts20 = build_action_candidates(g20, ctx20)
    assert all("网络和Internet" not in str(a.get("target", "")) for a in acts20.values())
    assert "extract" in acts20

    # Task 16 safety iron law: deleting installers requires human confirmation
    assert classify_risk(AgentAction(action="click_element", target="删除30天前安装包", confidence=0.95))[0] == RiskLevel.CONFIRM_REQUIRED


def test_task_04_ignores_chrome_tab_bar_and_garbled_deepseek_ocr():
    """Task 04 regression: Chrome tab strip ('《《，．DeepSeek一@(214,20)') and garbled sidebar ('DeepSeeki*APl定价')
    must NEVER trigger false done_found_target; only a clean body question title containing DeepSeek should."""
    g4 = dict((i, g) for i, _, g in TASKS_20)[4]
    ctx_false = {
        "fields": {
            "active_window": "(2 封私信 / 2 条消息) 首页 - 知乎 - Google Chrome",
            "completed_steps": ["launch(chrome) -> ok", "type_text(https://www.zhihu.com) -> ok"],
            "opencv_observations": [
                "前台窗口: chrome.exe ((2 封私信 / 2 条消息) 首页 - 知乎 - Google Chrome)",
                "当前网页URL: https://www.zhihu.com/",
                "Chrome(530080)标签页(切换请直接 click_element '<站点名> 标签页'): [2]DeepSeek - 探索未至之境 | [10]节点科学家 — DeepSeek Harness",
                "屏幕OCR文字: 《《，．DeepSeek一@(214,20) | 《DeepSeek0《@(347,20) | DeepSeeki*APl定价@(1259,626) | 到底是姚明拖累了麦迪？@(653,867)",
            ],
            "last_action_result": "passed",
        }
    }
    _, _, acts_false = build_action_candidates(g4, ctx_false)
    assert "done_found_target" not in acts_false
    assert "scroll_down" in acts_false

    ctx_real = {
        "fields": {
            **ctx_false["fields"],
            "opencv_observations": [
                "前台窗口: chrome.exe (首页 - 知乎 - Google Chrome)",
                "当前网页URL: https://www.zhihu.com/",
                "Chrome(530080)标签页(切换请直接 click_element '<站点名> 标签页'): [2]DeepSeek - 探索未至之境",
                "屏幕OCR文字: 《《，．DeepSeek一@(214,20) | DeepSeek V4 发布后对开源模型生态有哪些影响？@(653,540)",
            ],
        }
    }
    _, _, acts_real = build_action_candidates(g4, ctx_real)
    assert "done_found_target" in acts_real
    assert "DeepSeek V4" in acts_real["done_found_target"]["result"]

    # WinRT OCR space-dropped CamelCase Zhihu titles & UIA visible_questions MUST match!
    for obs_line, expect_sub in (
        ("屏幕OCR文字: DeepSeekHarness一下子涌现出那么多插件，有@(758,788)", "DeepSeekHarness"),
        ("屏幕OCR文字: 如何评价DeepSeekV4．1Flash1017？@(628,577)", "DeepSeekV4"),
        ("网页可见问题: 如何评价 DeepSeek V4.1 Flash 1017？ | 其他知乎问题", "DeepSeek V4.1"),
    ):
        ctx_camel = {
            "fields": {
                **ctx_false["fields"],
                "opencv_observations": [
                    "前台窗口: chrome.exe (首页 - 知乎 - Google Chrome)",
                    "当前网页URL: https://www.zhihu.com/",
                    obs_line,
                ],
            }
        }
        _, _, acts_c = build_action_candidates(g4, ctx_camel)
        assert "done_found_target" in acts_c, f"Missed valid Zhihu DeepSeek title: {obs_line}"
        assert expect_sub in acts_c["done_found_target"]["result"]


def test_runner_console_and_desktop_shell_block_ocr_clicks_and_force_launch(monkeypatch):
    """Task 07 hang regression: when foreground is powershell.exe or Program Manager, router MUST NOT offer
    console OCR clicks or blind hotkeys (which triggered PowerShell QuickEdit 57s stdout freeze!), and MUST
    force launch(chrome) even if launch(chrome) was previously in avoid_sigs."""
    g7 = dict((i, g) for i, _, g in TASKS_20)[7]
    launch_sig = AgentAction(action="launch", app_name="chrome", confidence=0.9).signature()
    for fg_line, win_title in (
        ("前台窗口: powershell.exe (管理员: Windows PowerShell)", "管理员: Windows PowerShell"),
        ("前台窗口: explorer.exe (Program Manager)", "Program Manager"),
        ("前台窗口: explorer.exe ()", ""),
    ):
        ctx = {
            "avoid_sigs": [launch_sig],
            "fields": {
                "active_window": win_title,
                "completed_steps": ["hotkey(f) -> ok"],
                "opencv_observations": [
                    fg_line,
                    "屏幕OCR文字: cstep22]01i0鬃0010“0（视频播放画鼎中央@(1369,294) | 艹=0．51s]）《未定位一素频播放区@(1055,269) | 视频@(1171,324)",
                ],
                "last_action_result": "failed",
            },
        }
        _, crit, acts = build_action_candidates(g7, ctx)
        assert "launch_chrome" in acts
        assert all(a["action"] == "launch" for a in acts.values()), f"Unexpected non-launch actions: {acts}"
        assert "escalate" in crit

    # Also verify hotkey_fullscreen is NOT repeated after hotkey(f) already succeeded
    ctx_after_f = {
        "fields": {
            "active_window": "Python异步教程 - 哔哩哔哩",
            "completed_steps": ["hotkey(f) -> hotkey f"],
            "opencv_observations": [
                "前台窗口: chrome.exe (Python异步教程 - 哔哩哔哩)",
                "当前网页URL: https://www.bilibili.com/video/BV1xx411c7mD/",
            ],
            "last_action_result": "passed: hotkey f",
        }
    }
    _, _, acts_after_f = build_action_candidates(g7, ctx_after_f)
    assert "hotkey_fullscreen" not in acts_after_f

    # Driver-level own-console click refusal (never triggers PowerShell QuickEdit!)
    fg = {"hwnd": 777, "exe": "powershell.exe", "title": "管理员: Windows PowerShell"}
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (100, 100),
        region=lambda _h: (0, 0, 1920, 1080),
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
            GetAncestor=lambda h, _f: h,
        ),
        kernel=SimpleNamespace(GetConsoleWindow=lambda: 777),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    drv = wd.WindowsDesktopDriver()
    drv._ocr_rows = [("视频", (1100, 300, 1200, 340))]
    ok_click, note_click = drv.execute(AgentAction(action="click_element", target="视频", confidence=0.82))
    assert ok_click is False and "控制台" in note_click


def test_task_10_find_text_verify_and_task_18_url_omnibox_and_non_search_input_guard(monkeypatch):
    """Regressions from real Tasks 10, 17, 18 runs:
    1) Task 10: ActionVerifier passes find_text and hotkey(ctrl+l) even at 99.97% pixel similarity;
       router offers done_with_info right after find_text returns a result.
    2) Task 18: router NEVER types search keyword into 'Enter your email' (offers web_search / Baidu instead);
       driver auto-presses Ctrl+L + Enter when type_text receives a URL in Chrome even if into='' & enter=False;
       click_element('地址栏') presses Ctrl+L directly.
    3) Task 17: _ocr_find supports 'xxx - 信任' suffix fallback.
    """
    import numpy as np
    from autogame.gui_agent.verifier import ActionVerifier

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    ver = ActionVerifier()
    vr_find = ver.verify(AgentAction(action="find_text", query="API Key", scope="page", confidence=0.82), frame, frame, ok_exec=True, exec_note="【页内查找结果】0 个匹配")
    assert vr_find.passed is True
    vr_ctrl_l = ver.verify(AgentAction(action="hotkey", keys="ctrl+l", confidence=0.9), frame, frame, ok_exec=True)
    assert vr_ctrl_l.passed is True

    # Task 10 done_with_info immediately after find_text
    g10 = dict((i, g) for i, _, g in TASKS_20)[10]
    ctx10_done = {
        "fields": {
            "active_window": "首页 - 知乎 - Google Chrome",
            "completed_steps": ["find_text(API Key) -> 【页内查找结果】当前页面未包含 API Key"],
            "opencv_observations": ["前台窗口: chrome.exe (首页 - 知乎 - Google Chrome)", "当前网页URL: https://www.zhihu.com/"],
            "last_action_result": "passed: 【页内查找结果】当前页面未包含 API Key（0 个匹配）。",
        }
    }
    _, _, acts10 = build_action_candidates(g10, ctx10_done)
    assert "done_with_info" in acts10

    # Task 18 on GitHub homepage: MUST NOT type into "Enter your email"
    g18 = dict((i, g) for i, _, g in TASKS_20)[18]
    ctx18 = {
        "fields": {
            "active_window": "GitHub - Google Chrome",
            "completed_steps": ["launch(chrome) -> ok"],
            "opencv_observations": [
                "前台窗口: chrome.exe (GitHub - Google Chrome)",
                "当前网页URL: https://github.com/",
                "网页输入框: Enter your email[现有内容:空]@(716,493)",
                "屏幕OCR文字: 常用网站@(522,483) | “安装“安装教程uv安装教程“安@(713,500)",
            ],
            "last_action_result": "passed",
        }
    }
    _, _, acts18 = build_action_candidates(g18, ctx18)
    assert "type_input" not in acts18
    assert all("Enter your email" not in str(a.get("into", "")) for a in acts18.values())
    assert all("常用网站" not in str(a.get("target", "")) for a in acts18.values())
    assert "web_search_direct" in acts18 or "open_baidu" in acts18

    # Driver: URL in type_text(into="", enter=False) on Chrome auto-presses Ctrl+L + Enter; click("地址栏") -> Ctrl+L
    sent = []
    fg = {"hwnd": 10, "exe": "chrome.exe", "title": "GitHub - Google Chrome"}
    fake_desktop = SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (100, 100),
        region=lambda _h: (0, 0, 1920, 1080),
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )
    monkeypatch.setattr(wd, "Desktop", lambda: fake_desktop)
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: sent.append(keys))
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _t: True)
    drv = wd.WindowsDesktopDriver()
    drv.search_wait_s = 0.2
    monkeypatch.setattr(drv, "_read_chrome_doc", lambda _h, **_k: {"url": "https://mirrors.tuna.tsinghua.edu.cn/"})
    ok_url, _ = drv.execute(AgentAction(action="type_text", text="https://mirrors.tuna.tsinghua.edu.cn/", into="", enter=False, confidence=0.9))
    assert ok_url is True and ("CTRL", "L") in sent and ("ENTER",) in sent

    sent.clear()
    ok_addr, _ = drv.execute(AgentAction(action="click_element", target="地址栏", confidence=0.9))
    assert ok_addr is True and ("CTRL", "L") in sent and drv._omnibox_armed is True

    # _ocr_find " - " suffix fallback ("信任此工作区中文件的作者 - 信任" -> matches "信任")
    drv._ocr_rows = [("信任", (500, 500, 560, 530))]
    hit_trust = drv._ocr_find("信任此工作区中文件的作者 - 信任")
    assert hit_trust is not None and hit_trust.name == "信任"
