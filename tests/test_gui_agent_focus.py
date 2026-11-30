"""GUI 驱动的"别乱点、别错窗口"回归：坐标越界、粘贴错窗口、地址栏搜词、QQ 左栏精读。"""
from __future__ import annotations

from types import SimpleNamespace

from autogame.gui_agent import AgentAction
from autogame.gui_agent import windows_driver as wd


def _fake_desktop(fg: dict, *, region=(200, 100, 1000, 700)):
    return SimpleNamespace(
        physical_pixels=lambda: None,
        foreground_exe=lambda: fg["exe"],
        window_title=lambda _h: fg["title"],
        cursor=lambda: (100, 100),
        region=lambda _h: region,
        user=SimpleNamespace(
            IsIconic=lambda h: False,
            ShowWindow=lambda *a: None,
            SetForegroundWindow=lambda h: None,
            GetForegroundWindow=lambda: fg["hwnd"],
        ),
    )


def test_type_text_fails_when_paste_lands_in_another_window(monkeypatch):
    """Notepad++ 那次的真实故障：点坐标落到窗口外，CTRL+V 粘进了别的窗口，
    模型却收到 "typed 373 chars" 的成功回执。现在必须报失败。"""
    fg = {"hwnd": 88, "exe": "notepad++.exe", "title": "*新文件1 - Notepad++"}
    monkeypatch.setattr(wd, "Desktop", lambda: _fake_desktop(fg))
    monkeypatch.setattr(wd, "_find_window", lambda _d, _pred: [])
    # 点击把前台抢走，变成控制台
    monkeypatch.setattr(wd, "_click_point",
                        lambda _d, x, y: (fg.update(hwnd=1, exe="cmd.exe", title="Terminal"), (100, 100))[1])
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: None)
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _t: True)

    drv = wd.WindowsDesktopDriver()
    drv._ocr_rows = [("编辑区", (600, 400, 700, 430))]
    ok, note = drv.execute(AgentAction(action="type_text", text="1. 标题", into="编辑区", confidence=0.9))
    assert ok is False and "前台" in note and "cmd.exe" in note


def test_notepad_paste_without_modify_marker_is_failure(monkeypatch):
    """前台没变但标题也没出现修改标记 → 文本多半没写进去，不能报成功。"""
    fg = {"hwnd": 88, "exe": "notepad++.exe", "title": "新文件1 - Notepad++"}
    monkeypatch.setattr(wd, "Desktop", lambda: _fake_desktop(fg))
    monkeypatch.setattr(wd, "_find_window", lambda _d, _pred: [])
    monkeypatch.setattr(wd, "_click_point", lambda _d, x, y: (100, 100))
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: None)
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _t: True)
    drv = wd.WindowsDesktopDriver()
    drv._ocr_rows = [("编辑区", (600, 400, 700, 430))]
    ok, note = drv.execute(AgentAction(action="type_text", text="1. 标题", into="编辑区", confidence=0.9))
    assert ok is False and "修改标记" in note


def test_omnibox_refuses_search_words(monkeypatch):
    fg = {"hwnd": 10, "exe": "chrome.exe", "title": "NodeSeek - Google Chrome"}
    monkeypatch.setattr(wd, "Desktop", lambda: _fake_desktop(fg))
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: None)
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _t: True)
    drv = wd.WindowsDesktopDriver()

    ok, note = drv.execute(AgentAction(action="type_text", text="gemini怎么取消jio", into="地址栏",
                                       enter=True, confidence=0.9))
    assert ok is False and "地址栏只接受网址" in note and "baidu.com" in note
    assert wd._looks_like_url("https://www.baidu.com")
    assert wd._looks_like_url("nodeseek.com")
    assert not wd._looks_like_url("gemini怎么取消jio")
    assert not wd._looks_like_url("机械键盘 青轴")


def test_ctrl_l_then_chinese_text_is_refused_as_omnibox_search(monkeypatch):
    """模型常见走法：hotkey ctrl+l 之后直接 type_text(中文)。那是地址栏直搜，
    会落到默认搜索引擎，不是"打开百度再站内搜索"。"""
    fg = {"hwnd": 10, "exe": "chrome.exe", "title": "NodeSeek - Google Chrome"}
    monkeypatch.setattr(wd, "Desktop", lambda: _fake_desktop(fg))
    monkeypatch.setattr(wd, "_send_combo", lambda _d, *keys: None)
    monkeypatch.setattr(wd, "write_clipboard_text", lambda _t: True)
    drv = wd.WindowsDesktopDriver()
    ok_hotkey, _ = drv.execute(AgentAction(action="hotkey", keys="ctrl+l", confidence=0.95))
    assert ok_hotkey
    ok, note = drv.execute(AgentAction(action="type_text", text="机械键盘 青轴", enter=True, confidence=0.9))
    assert ok is False and "站内搜索框" in note


def test_click_outside_foreground_window_is_skipped(monkeypatch):
    fg = {"hwnd": 88, "exe": "notepad++.exe", "title": "*新文件1 - Notepad++"}
    clicked = []
    monkeypatch.setattr(wd, "Desktop", lambda: _fake_desktop(fg))
    monkeypatch.setattr(wd, "_click_point", lambda _d, x, y: (clicked.append((x, y)), (100, 100))[1])
    drv = wd.WindowsDesktopDriver()
    traces = []
    drv.on_input = traces.append
    assert drv._move_and_click(1628, 744, label="编辑区") is False
    assert clicked == []
    assert any("跳过点击" in ev for ev in traces)
    assert drv._move_and_click(700, 400, label="编辑区") is True
    assert clicked == [(700, 400)]


def test_ocr_find_ignores_text_from_background_windows(monkeypatch):
    fg = {"hwnd": 88, "exe": "notepad++.exe", "title": "*新文件1 - Notepad++"}
    monkeypatch.setattr(wd, "Desktop", lambda: _fake_desktop(fg))
    drv = wd.WindowsDesktopDriver()
    # 只有背景窗口里的文字（窗口矩形 x 200..1200）
    drv._ocr_rows = [("编辑区入口", (1500, 700, 1700, 740))]
    assert drv._ocr_find("编辑区") is None
    drv._ocr_rows = [("编辑区", (500, 400, 620, 440))]
    hit = drv._ocr_find("编辑区")
    assert hit is not None and (hit.cx, hit.cy) == (560, 420)


def test_qq_left_crop_maps_coordinates_back_to_screen(monkeypatch):
    """左栏是裁剪+放大后 OCR 的，坐标必须换算回全屏坐标，否则会点错群。"""
    import time

    import numpy as np

    fg = {"hwnd": 30, "exe": "qq.exe", "title": "QQ"}
    monkeypatch.setattr(wd, "Desktop", lambda: _fake_desktop(fg, region=(100, 50, 1000, 800)))
    drv = wd.WindowsDesktopDriver()
    monkeypatch.setattr(drv, "_last_frame", (time.monotonic(), np.zeros((900, 1600, 3), dtype=np.uint8)))

    class _Reader:
        async def read(self, img):
            # 裁剪块被放大 2 倍后是 480x1600，这里只关心坐落在裁剪区里的那行
            return [("繁花云|下一站", (80, 600, 240, 660))]

    monkeypatch.setattr(drv, "_get_reader", lambda: _Reader())
    rows = drv._qq_left_list(30)
    assert rows == [("繁花云|下一站", (100 + 40, 50 + 48 + 300, 100 + 120, 50 + 48 + 330))]


def test_qq_left_list_is_read_precisely_and_clickable(monkeypatch):
    """全屏 OCR 会把「繁花云|下一站」读成「花云]下一站」；左栏裁剪放大后才读得准，
    而且这些坐标要能直接用于 click_element。"""
    fg = {"hwnd": 30, "exe": "qq.exe", "title": "QQ"}
    monkeypatch.setattr(wd, "Desktop", lambda: _fake_desktop(fg, region=(0, 0, 1000, 800)))
    monkeypatch.setattr(wd, "_find_window", lambda _d, _pred: [])
    drv = wd.WindowsDesktopDriver()
    monkeypatch.setattr(drv, "_scan_ocr", lambda **_k: [
        ("流放者柯俱乐部（814）", (300, 30, 600, 60)),
        ("花云]下一站", (40, 300, 160, 330)),
    ])
    monkeypatch.setattr(drv, "_qq_left_list", lambda _h: [
        ("繁花云|下一站", (40, 300, 160, 330)),
        ("流放者柯南交流", (40, 400, 160, 430)),
    ])
    items = drv.observe_elements()
    text = "\n".join(items)
    assert "QQ左侧会话列表" in text and "繁花云|下一站" in text
    hit = drv._ocr_find("繁花云|下一站")
    assert hit is not None and (hit.cx, hit.cy) == (100, 315)
