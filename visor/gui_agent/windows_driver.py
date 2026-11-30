"""Real Windows DesktopDriver connecting GuiAgentExecutor to OS input, mss, UIA, and WinRT OCR."""
from __future__ import annotations

import asyncio
import atexit
from concurrent.futures import ThreadPoolExecutor
import ctypes
import ctypes.wintypes as wt
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlsplit

import cv2
import mss
import numpy as np

from ..desktop_collector import (
    _click_point,
    _find_window,
    _read_upscaled,
    _send_combo,
    read_clipboard_text,
    smooth_move,
    write_clipboard_text,
)
from ..desktop_tabs import (
    LINKS_SCRIPT,
    ChromeFeedReader,
    find as find_chrome_tab,
    inventory as chrome_inventory,
    powershell_json,
)
from ..executor.windows_local import Desktop, virtual_key
from ..system_tools import system_status_report
from .actions import AgentAction
from .codeact import CodeActRunner
from .locator import ElementResolver, LocatedElement
from .uia_inspector import WindowControlInspector, format_controls_observation, print_window_bgr
from .verifier import frame_similarity

_ORIG_POWERSHELL_JSON = powershell_json

_APP_NAME_SYNONYMS: dict[str, str] = {
    "谷歌浏览器": "chrome",
    "浏览器": "chrome",
    "google chrome": "chrome",
    "微信": "wechat",
    "weixin": "wechat",
    "电报": "telegram",
    "tg": "telegram",
    "钉钉": "dingtalk",
    "飞书": "feishu",
    "记事本": "notepad",
    "资源管理器": "explorer",
    "文件资源管理器": "explorer",
    "此电脑": "explorer",
    "计算器": "calc",
    "任务管理器": "taskmgr",
    "画图": "mspaint",
    "命令行": "cmd",
    "终端": "terminal",
    "系统设置": "ms-settings:",
    "设置": "ms-settings:",
    "vs code": "code",
    "vscode": "code",
    "网易邮箱": "chrome",
    "邮箱": "outlook",
    "ppt": "powerpoint",
    "powerpoint": "powerpoint",
    "演示": "powerpoint",
    "word": "word",
    "wps": "wps",
    "表格": "excel",
    "文档": "word",
}

_APP_ALIASES: dict[str, list[str]] = {
    "chrome": [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ],
    "edge": [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ],
    "notepad++": [
        r"C:\Program Files\Notepad++\notepad++.exe",
        r"C:\Program Files (x86)\Notepad++\notepad++.exe",
    ],
    "qq": [
        r"C:\Program Files\Tencent\QQNT\QQ.exe",
        r"C:\Program Files (x86)\Tencent\QQ\Bin\QQ.exe",
    ],
    "wechat": [
        r"C:\Program Files\Tencent\WeChat\WeChat.exe",
        r"C:\Program Files (x86)\Tencent\WeChat\WeChat.exe",
        r"C:\Program Files\Tencent\Weixin\Weixin.exe",
    ],
    "telegram": [
        str(Path.home() / r"AppData\Roaming\Telegram Desktop\Telegram.exe"),
        r"C:\Program Files\Telegram Desktop\Telegram.exe",
    ],
    "dingtalk": [r"C:\Program Files (x86)\DingDing\DingtalkLauncher.exe"],
    "feishu": [str(Path.home() / r"AppData\Local\Feishu\Feishu.exe")],
    "outlook": [
        r"C:\Program Files\Microsoft Office\root\Office16\OUTLOOK.EXE",
        r"C:\Program Files (x86)\Microsoft Office\root\Office16\OUTLOOK.EXE",
    ],
    "foxmail": [r"C:\Program Files\Foxmail 7.2\Foxmail.exe"],
    "code": [
        str(Path.home() / r"AppData\Local\Programs\Microsoft VS Code\Code.exe"),
        r"C:\Program Files\Microsoft VS Code\Code.exe",
    ],
    "steam": [
        r"C:\Program Files (x86)\Steam\steam.exe",
        r"C:\Program Files\Steam\steam.exe",
    ],
    "wegame": [r"C:\Program Files (x86)\WeGame\wegame.exe"],
    "notepad": [r"C:\Windows\System32\notepad.exe"],
    "explorer": [r"C:\Windows\explorer.exe"],
    "calc": [r"C:\Windows\System32\calc.exe"],
    "taskmgr": [r"C:\Windows\System32\Taskmgr.exe"],
    "mspaint": [r"C:\Windows\System32\mspaint.exe"],
    "cmd": [r"C:\Windows\System32\cmd.exe"],
    "powershell": [r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"],
    "terminal": ["wt.exe", r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"],
}

_EXE_ALIASES: dict[str, tuple[str, ...]] = {
    "chrome": ("chrome.exe",),
    "edge": ("msedge.exe",),
    "firefox": ("firefox.exe",),
    "notepad++": ("notepad++.exe",),
    "qq": ("qq.exe", "qqnt.exe"),
    "wechat": ("wechat.exe", "weixin.exe"),
    "telegram": ("telegram.exe",),
    "dingtalk": ("dingtalk.exe",),
    "feishu": ("feishu.exe", "lark.exe"),
    "outlook": ("outlook.exe", "olk.exe"),
    "foxmail": ("foxmail.exe",),
    "thunderbird": ("thunderbird.exe",),
    "notepad": ("notepad.exe",),
    "explorer": ("explorer.exe",),
    "code": ("code.exe",),
    "excel": ("excel.exe", "et.exe"),
    "word": ("winword.exe", "wps.exe"),
    "powerpoint": ("powerpnt.exe", "wpp.exe"),
    "wps": ("wps.exe", "et.exe", "wpp.exe"),
    "steam": ("steam.exe", "steamwebhelper.exe"),
    "wegame": ("wegame.exe",),
    "calc": ("calculatorapp.exe", "calc.exe"),
    "taskmgr": ("taskmgr.exe",),
    "mspaint": ("mspaint.exe",),
    "cmd": ("cmd.exe",),
    "powershell": ("powershell.exe", "pwsh.exe"),
    "terminal": ("windowsterminal.exe", "powershell.exe", "pwsh.exe"),
}

_BAIDU_NOISE_SECTIONS = (
    "热搜榜",
    "百度热搜",
    "大家还在搜",
    "相关搜索",
    "热门推荐",
    "查看更多热搜",
    "使用百度前必读",
    "意见反馈",
    "帮助中心",
    "京ICP",
)

_BAIDU_SKIP_LINES = {
    "百度一下",
    "网页",
    "资讯",
    "视频",
    "图片",
    "贴吧",
    "知道",
    "文库",
    "笔记",
    "采购",
    "地图",
    "更多",
    "筛选",
    "全部时间",
    "展开",
    "收起",
    "换一换",
    "广告",
    "商业推广",
    "播报",
    "暂停",
    "百度快照",
    "保障",
    "下一页",
    "上一页",
    "登录",
    "百度首页",
    "设置",
    "搜索工具",
    "正在搜索",
}

_NODESEEK_NAV_EXACT = {
    "NodeSeek",
    "NodeSeekbeta",
    "日常",
    "技术",
    "广场",
    "情报",
    "测评",
    "交易",
    "拼车",
    "推广",
    "贴图",
    "文档",
    "登录",
    "注册",
    "关于",
    "隐私",
}

_MSS_LOCK = threading.Lock()
_LAST_GRAB_ERROR = ""


def last_grab_error() -> str:
    """Return the most recent screen-capture failure reason + session diagnostics."""
    return _LAST_GRAB_ERROR


def desktop_capture_diagnostics() -> str:
    """Inspect Win32 session, thread desktop, input desktop, and foreground HWND (read-only)."""
    try:
        user = ctypes.WinDLL("user32", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        sid = ctypes.c_uint()
        kernel.ProcessIdToSessionId(os.getpid(), ctypes.byref(sid))

        def _dname(hd: int) -> str:
            if not hd:
                return ""
            buf = ctypes.create_unicode_buffer(256)
            needed = wt.DWORD()
            if user.GetUserObjectInformationW(wt.HANDLE(hd), 2, buf, ctypes.sizeof(buf), ctypes.byref(needed)):
                return buf.value
            return ""

        td = int(user.GetThreadDesktop(kernel.GetCurrentThreadId()) or 0)
        idsk = int(user.OpenInputDesktop(0, False, 0x0001) or 0)
        fg = int(user.GetForegroundWindow() or 0)
        td_name = _dname(td)
        id_name = _dname(idsk)
        if idsk:
            user.CloseDesktop(wt.HANDLE(idsk))
        return f"session={sid.value} thread_desktop={td_name or '?'} input_desktop={id_name or '?'} fg={fg}"
    except Exception as exc:  # noqa: BLE001
        return f"diag_err={type(exc).__name__}: {exc}"


def _grab_gdi_srccopy(mon: dict[str, int]) -> np.ndarray | None:
    """Fallback GDI BitBlt(SRCCOPY only) when CAPTUREBLT fails on an unlocked interactive desktop."""
    user = ctypes.WinDLL("user32", use_last_error=True)
    gdi = ctypes.WinDLL("gdi32", use_last_error=True)
    if not int(user.GetForegroundWindow() or 0):
        return None
    w, h = int(mon.get("width") or 0), int(mon.get("height") or 0)
    left, top = int(mon.get("left") or 0), int(mon.get("top") or 0)
    if w <= 0 or h <= 0:
        return None
    srcdc = user.GetDC(0)
    if not srcdc:
        return None
    memdc = gdi.CreateCompatibleDC(srcdc)
    hbmp = 0
    try:
        hbmp = gdi.CreateCompatibleBitmap(srcdc, w, h)
        if not memdc or not hbmp:
            return None
        old = gdi.SelectObject(memdc, hbmp)
        try:
            ok = gdi.BitBlt(memdc, 0, 0, w, h, srcdc, left, top, 0x00CC0020)
            if not ok:
                return None

            class _BITMAPINFOHEADER(ctypes.Structure):
                _fields_ = [
                    ("biSize", wt.DWORD),
                    ("biWidth", wt.LONG),
                    ("biHeight", wt.LONG),
                    ("biPlanes", wt.WORD),
                    ("biBitCount", wt.WORD),
                    ("biCompression", wt.DWORD),
                    ("biSizeImage", wt.DWORD),
                    ("biXPelsPerMeter", wt.LONG),
                    ("biYPelsPerMeter", wt.LONG),
                    ("biClrUsed", wt.DWORD),
                    ("biClrImportant", wt.DWORD),
                ]

            bmi = _BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            buf = np.empty((h, w, 4), dtype=np.uint8)
            rows = gdi.GetDIBits(memdc, hbmp, 0, h, buf.ctypes.data_as(ctypes.c_void_p), ctypes.byref(bmi), 0)
            if rows != h:
                return None
            bgr = buf[:, :, :3].copy()
            return bgr if np.any(bgr) else None
        finally:
            if old:
                gdi.SelectObject(memdc, old)
    finally:
        if hbmp:
            gdi.DeleteObject(hbmp)
        if memdc:
            gdi.DeleteDC(memdc)
        user.ReleaseDC(0, srcdc)


def grab_desktop_bgr() -> np.ndarray | None:
    """Grab primary monitor as BGR ndarray using mss (thread-safe)."""
    global _LAST_GRAB_ERROR
    with _MSS_LOCK:
        last_exc: Exception | None = None
        mon: dict[str, int] | None = None
        for attempt in range(2):
            try:
                with mss.MSS() as sct:
                    idx = 1 if len(sct.monitors) > 1 else 0
                    mon = sct.monitors[idx]
                    raw = np.array(sct.grab(mon))
                    _LAST_GRAB_ERROR = ""
                    return raw[:, :, :3].copy()
            except (OSError, RuntimeError, IndexError, ValueError, mss.exception.ScreenShotError) as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.05)
        if mon is not None:
            try:
                fallback = _grab_gdi_srccopy(mon)
                if fallback is not None and fallback.size > 0:
                    _LAST_GRAB_ERROR = ""
                    return fallback
            except Exception as fb_exc:  # noqa: BLE001
                last_exc = fb_exc
        # Microsoft UFO fallback: PrintWindow(PW_RENDERFULLCONTENT=2) captures an active window even when
        # BitBlt fails (e.g. minimized RDP window with a live foreground HWND).
        try:
            fg_hwnd = int(ctypes.WinDLL("user32", use_last_error=True).GetForegroundWindow() or 0)
            if fg_hwnd:
                pw_frame = print_window_bgr(fg_hwnd)
                if pw_frame is not None and pw_frame.size > 0:
                    _LAST_GRAB_ERROR = ""
                    return pw_frame
        except Exception:  # noqa: BLE001
            pass
        _LAST_GRAB_ERROR = f"{type(last_exc).__name__}: {last_exc} ({desktop_capture_diagnostics()})" if last_exc else desktop_capture_diagnostics()
        return None


def _frame_sig(frame: np.ndarray | None) -> bytes:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return b""
    tiny = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
    return tiny.tobytes()


def clean_baidu_doc(doc: dict) -> str:
    """Filter Baidu search document_text/links to keep organic results and remove hot-search/ads."""
    parts: list[str] = []
    if doc.get("title"):
        parts.append(f"Title: {doc['title']}")

    raw = str(doc.get("document_text") or doc.get("visible_text") or "")
    lines = [ln.strip() for ln in raw.replace("\r\n", "\n").split("\n") if ln.strip()]

    start = 0
    for i, ln in enumerate(lines[:40]):
        if "百度为您找到相关结果" in ln or "为您找到相关结果" in ln or ln == "正在搜索":
            start = i + 1
            break
    lines = lines[start:]

    cleaned: list[str] = []
    ad_skip = 0
    in_hot_rail = False
    for ln in lines:
        if any(sec in ln for sec in ("大家还在搜", "相关搜索", "使用百度前必读", "意见反馈", "帮助中心", "京ICP")) and len(ln) <= 32:
            if cleaned:
                break
            in_hot_rail = True
            continue
        if any(sec in ln for sec in ("热搜榜", "百度热搜", "热门推荐", "查看更多热搜")) and len(ln) <= 28:
            if len(cleaned) >= 1:
                break
            in_hot_rail = True
            continue
        if in_hot_rail:
            if re.fullmatch(r"(?:\d{1,2}|[]+|换一换|热|新|沸|爆)", ln) or len(ln) < 28:
                continue
            in_hot_rail = False
        if ln in _BAIDU_SKIP_LINES or re.fullmatch(r"\d{1,2}|[]+", ln):
            if ln in ("广告", "商业推广") and cleaned:
                ad_skip = 2
            continue
        if ad_skip > 0:
            ad_skip -= 1
            continue
        if re.fullmatch(r"(?:第?\d+页|相关搜索.*)", ln):
            continue
        if ln not in cleaned[-3:]:
            cleaned.append(ln)

    if cleaned:
        parts.append("【搜索结果摘要】\n" + "\n".join(cleaned)[:3000])

    result_links: list[str] = []
    seen_urls: set[str] = set()
    for item in doc.get("links") or []:
        name = str(item.get("name") or "").strip()
        href = str(item.get("url") or "").strip()
        if not name or not href or href.startswith("javascript:"):
            continue
        host = (urlsplit(href).hostname or "").lower()
        path = urlsplit(href).path
        if name in _BAIDU_SKIP_LINES or re.fullmatch(r"\d{1,2}", name):
            continue
        if host.endswith("baidu.com") and path != "/link":
            continue
        if "广告" in name or href in seen_urls:
            continue
        seen_urls.add(href)
        result_links.append(f"{len(result_links) + 1}. {name} ({href})")
        if len(result_links) >= 15:
            break
    if result_links:
        parts.append("【有效结果链接】\n" + "\n".join(result_links))

    if doc.get("url"):
        raw_u = str(doc["url"])
        parts.append(f"URL: {raw_u[:120]}")

    return "\n".join(parts).strip() or "未读取到百度搜索结果"


def clean_nodeseek_doc(doc: dict) -> str:
    """Extract ordered post titles cleanly from NodeSeek list/search pages."""
    parts: list[str] = []
    if doc.get("url"):
        parts.append(f"URL: {doc['url']}")
    if doc.get("title"):
        parts.append(f"Title: {doc['title']}")

    posts: list[str] = []
    seen_paths: set[str] = set()
    for item in doc.get("links") or []:
        name = str(item.get("name") or "").strip()
        href = str(item.get("url") or "").strip()
        if not name or not href:
            continue
        parsed = urlsplit(href)
        p = parsed.path.rstrip("/")
        if re.fullmatch(r"/post-\d+(?:-\d+)?", p) and p not in seen_paths and name not in _NODESEEK_NAV_EXACT:
            seen_paths.add(p)
            posts.append(f"{len(posts) + 1}. {name} ({href})")
            if len(posts) >= 20:
                break
    if posts:
        parts.append("【帖子列表（按页面顺序）】\n" + "\n".join(posts))

    raw = str(doc.get("document_text") or doc.get("visible_text") or "")
    lines = [
        ln.strip() for ln in raw.replace("\r\n", "\n").split("\n")
        if ln.strip() and ln.strip() not in _NODESEEK_NAV_EXACT
    ]
    if lines:
        parts.append("【页面正文】\n" + "\n".join(lines)[:1800])
    return "\n".join(parts).strip() or "未读取到 NodeSeek 页面内容"


def _group_ocr_lines(rows: list[tuple[str, tuple[int, int, int, int]]]) -> list[str]:
    """Merge horizontally adjacent OCR tokens on the same visual line sorted top-to-bottom."""
    if not rows:
        return []
    ordered = sorted(rows, key=lambda r: ((r[1][1] + r[1][3]) // 2, r[1][0]))
    lines: list[list[tuple[str, tuple[int, int, int, int]]]] = []
    for item in ordered:
        cy = (item[1][1] + item[1][3]) // 2
        if lines:
            prev_cy = sum((x[1][1] + x[1][3]) // 2 for x in lines[-1]) / len(lines[-1])
            if abs(cy - prev_cy) <= 14:
                lines[-1].append(item)
                continue
        lines.append([item])
    out: list[str] = []
    for grp in lines:
        grp.sort(key=lambda r: r[1][0])
        out.append(" ".join(t.strip() for t, _ in grp if t.strip()))
    return [ln for ln in out if ln]


def _point_in_rect(x: int, y: int, rect: tuple[int, int, int, int], margin: int = 6) -> bool:
    """点是否落在窗口矩形内（留一点边距，标题栏/边框也算）。"""
    rx, ry, rw, rh = rect
    return rx - margin <= x <= rx + rw + margin and ry - margin <= y <= ry + rh + margin


def _rows_in_rect(
    rows: list[tuple[str, tuple[int, int, int, int]]],
    rect: tuple[int, int, int, int],
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """只留下中心点落在窗口内的 OCR 行。

    全屏 OCR 会把背景窗口的字一起读进来：点"编辑区"时命中 Chrome 里的某段文字，
    鼠标一移过去前台就换了，CTRL+V 直接粘到别的窗口——这就是内容进不去
    Notepad++ 的真实原因。
    """
    out = []
    for text, box in rows:
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        if _point_in_rect(cx, cy, rect, margin=0):
            out.append((text, box))
    return out


_URL_RE = re.compile(r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}(/\S*)?")


def _looks_like_url(text: str) -> bool:
    """地址栏里能直接回车的东西：带 scheme 的网址，或者长得像域名的串。"""
    s = text.strip()
    if not s or any(ch.isspace() for ch in s):
        return False
    if s.startswith(("http://", "https://", "file://", "about:", "chrome://", "edge://")):
        return True
    return bool(_URL_RE.fullmatch(s))


def format_qq_ocr(
    rows: list[tuple[str, tuple[int, int, int, int]]],
    win_rect: tuple[int, int, int, int] | None = None,
) -> str:
    """Group QQ OCR boxes into spatial zones so bottom-most latest messages are clearly isolated."""
    if not rows:
        return "未识别到 QQ 界面文字"
    if win_rect and win_rect[2] > 200 and win_rect[3] > 200:
        wl, wt, ww, wh = win_rect
    else:
        max_x = max(b[2] for _, b in rows)
        max_y = max(b[3] for _, b in rows)
        wl, wt, ww, wh = 0, 0, max(1280, max_x), max(720, max_y)

    header: list[tuple[str, tuple[int, int, int, int]]] = []
    sidebar: list[tuple[str, tuple[int, int, int, int]]] = []
    right_panel: list[tuple[str, tuple[int, int, int, int]]] = []
    input_box: list[tuple[str, tuple[int, int, int, int]]] = []
    chat_body: list[tuple[str, tuple[int, int, int, int]]] = []

    for text, box in rows:
        rx = (box[0] + box[2]) / 2.0 - wl
        ry = (box[1] + box[3]) / 2.0 - wt
        if rx < 0.21 * ww:
            if ry >= 0.06 * wh:
                sidebar.append((text, box))
        elif ry < 0.12 * wh:
            header.append((text, box))
        elif rx > 0.78 * ww:
            right_panel.append((text, box))
        elif ry > 0.80 * wh:
            input_box.append((text, box))
        else:
            chat_body.append((text, box))

    header_lines = _group_ocr_lines(header)
    chat_lines = _group_ocr_lines(chat_body)
    right_lines = _group_ocr_lines(right_panel)
    side_lines = _group_ocr_lines(sidebar)
    input_lines = _group_ocr_lines(input_box)

    sections: list[str] = []
    if header_lines:
        sections.append("【顶部当前群标题】\n" + " | ".join(header_lines[:4]))
    if chat_lines:
        sections.append("【中央聊天消息区（从上到下排列；最底部为最新消息）】\n" + "\n".join(chat_lines[-50:]))
        sections.append("【>>> 最底部最新消息（以最下面几条为最新发言）<<<】\n" + "\n".join(chat_lines[-12:]))
    if right_lines:
        sections.append("【右侧栏（群公告/群成员，非最新发言）】\n" + "\n".join(right_lines[:15]))
    if side_lines:
        sections.append("【左侧会话列表】\n" + "\n".join(side_lines[:15]))
    if input_lines:
        sections.append("【底部输入区】\n" + " | ".join(input_lines[:6]))
    return "\n\n".join(sections).strip() or "未识别到 QQ 有效聊天内容"


def format_wechat_ocr(
    rows: list[tuple[str, tuple[int, int, int, int]]],
    win_rect: tuple[int, int, int, int] | None = None,
) -> str:
    """Group WeChat desktop OCR boxes into header, conversation list, chat body, and input zone."""
    if not rows:
        return "未识别到微信界面文字"
    if win_rect and win_rect[2] > 200 and win_rect[3] > 200:
        wl, wt, ww, wh = win_rect
    else:
        max_x = max(b[2] for _, b in rows)
        max_y = max(b[3] for _, b in rows)
        wl, wt, ww, wh = 0, 0, max(1000, max_x), max(680, max_y)

    header: list[tuple[str, tuple[int, int, int, int]]] = []
    sidebar: list[tuple[str, tuple[int, int, int, int]]] = []
    chat_body: list[tuple[str, tuple[int, int, int, int]]] = []
    input_box: list[tuple[str, tuple[int, int, int, int]]] = []

    for text, box in rows:
        rx = (box[0] + box[2]) / 2.0 - wl
        ry = (box[1] + box[3]) / 2.0 - wt
        if rx < 0.06 * ww:
            continue  # leftmost icon rail
        if rx < 0.28 * ww:
            sidebar.append((text, box))
        elif ry < 0.11 * wh:
            header.append((text, box))
        elif ry > 0.76 * wh:
            input_box.append((text, box))
        else:
            chat_body.append((text, box))

    header_lines = _group_ocr_lines(header)
    chat_lines = _group_ocr_lines(chat_body)
    side_lines = _group_ocr_lines(sidebar)
    input_lines = _group_ocr_lines(input_box)

    sections: list[str] = []
    if header_lines:
        sections.append("【顶部当前微信会话】\n" + " | ".join(header_lines[:4]))
    if chat_lines:
        sections.append("【中央聊天消息区（从上到下排列；最底部为最新消息）】\n" + "\n".join(chat_lines[-50:]))
        sections.append("【>>> 最底部最新消息 <<<】\n" + "\n".join(chat_lines[-10:]))
    if side_lines:
        sections.append("【左侧会话列表】\n" + "\n".join(side_lines[:15]))
    if input_lines:
        sections.append("【底部输入区】\n" + " | ".join(input_lines[:6]))
    return "\n\n".join(sections).strip() or "未识别到微信有效聊天内容"


class WindowsDesktopDriver:
    """Real Windows OS driver implementing the GuiAgentExecutor DesktopDriver protocol."""

    def __init__(
        self,
        resolver: ElementResolver | None = None,
        on_input: Callable[[str], None] | None = None,
    ) -> None:
        self.desktop = Desktop()
        self.desktop.physical_pixels()
        self._reader = None
        self._ocr_rows: list[tuple[str, tuple[int, int, int, int]]] = []
        self._ocr_sig: bytes = b""
        self._feed_reader: ChromeFeedReader | None = None
        self._last_chrome_doc: tuple[int, float, dict, bool] = (0, 0.0, {}, False)
        self._chrome_tabs_cache: dict[int, tuple[float, list[dict[str, Any]]]] = {}
        self._chrome_tab_coords: dict[str, tuple[int, int]] = {}
        self._step_events: list[str] = []
        self._omnibox_armed = False
        self._last_frame: tuple[float, np.ndarray] | None = None
        self.search_wait_s: float = 4.5
        self.on_input = on_input
        self.last_timings: dict[str, float] = {}
        self.codeact = CodeActRunner()
        self._control_inspector = WindowControlInspector()
        self.resolver = resolver or ElementResolver(uia_finder=self._uia_find, ocr_finder=self._ocr_find)
        atexit.register(self.close)

    def reset_timings(self) -> None:
        self.last_timings = {"tabs_s": 0.0, "uia_s": 0.0, "ocr_s": 0.0}

    def close(self) -> None:
        if self._feed_reader is not None:
            try:
                self._feed_reader.close()
            except Exception:  # noqa: BLE001
                pass
            self._feed_reader = None
        if getattr(self, "_control_inspector", None) is not None:
            try:
                self._control_inspector.close()
            except Exception:  # noqa: BLE001
                pass

    def _emit_input(self, msg: str) -> None:
        self._step_events.append(msg)
        if callable(self.on_input):
            self.on_input(msg)

    def drain_events(self) -> list[str]:
        ev = list(self._step_events)
        self._step_events.clear()
        return ev

    def _invalidate_caches(self, *, clear_tabs: bool = False) -> None:
        self._ocr_sig = b""
        self._ocr_rows = []
        self._last_frame = None
        self._last_chrome_doc = (0, 0.0, {}, False)
        if getattr(self, "_control_inspector", None) is not None:
            self._control_inspector.invalidate()
        if clear_tabs:
            self._chrome_tabs_cache.clear()
            self._chrome_tab_coords.clear()

    def _fg_rect(self) -> tuple[int, int, int, int] | None:
        """前台窗口的屏幕矩形；拿不到就返回 None（此时不做边界约束）。"""
        try:
            hwnd = self.desktop.user.GetForegroundWindow()
            reg_fn = getattr(self.desktop, "region", None)
            if not hwnd or not callable(reg_fn):
                return None
            reg = reg_fn(hwnd)
        except OSError:
            return None
        if not reg or len(reg) < 4 or reg[2] < 40 or reg[3] < 40:
            return None
        return (int(reg[0]), int(reg[1]), int(reg[2]), int(reg[3]))

    def _input_value_at(self, cx: int, cy: int) -> str | None:
        """刚点到的 Chrome 输入框里现存的文字（"是否为空"）。

        只认**已经读过的**那份页面文档：为了判断空不空再花 1.4s 重读一遍不值当，
        读不到就返回 None，上层照旧先按 CTRL+A。
        """
        try:
            hwnd = self.desktop.user.GetForegroundWindow()
            if not hwnd or self.desktop.foreground_exe().casefold() != "chrome.exe":
                return None
        except OSError:
            return None
        cached_hwnd, _ts, doc, _is_full = self._last_chrome_doc
        if cached_hwnd != hwnd or not doc:
            return None
        best, best_d = None, 10**9
        for inp in doc.get("inputs") or []:
            ix, iy = int(inp.get("cx") or 0), int(inp.get("cy") or 0)
            dist = abs(ix - cx) + abs(iy - cy)
            if dist < best_d:
                best, best_d = str(inp.get("value") or ""), dist
        return best if best_d <= 16 else None

    def _qq_left_list(self, hwnd: int) -> list[tuple[str, tuple[int, int, int, int]]]:
        """单独把 QQ 左侧会话列表裁出来放大 OCR。

        全屏 OCR 在这个区域会把「繁花云|下一站」读成「花云]下一站」，
        裁出来放大 2 倍就能读准——群名读不准，模型就永远点不到那个群。
        """
        reader = self._get_reader()
        reg_fn = getattr(self.desktop, "region", None)
        if reader is None or not hwnd or not callable(reg_fn):
            return []
        rect = reg_fn(hwnd)
        if not rect or rect[2] < 200 or rect[3] < 200:
            return []
        wx, wy, ww, wh = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
        frame = self._last_frame[1] if self._last_frame and (time.monotonic() - self._last_frame[0]) < 0.6 else None
        if frame is None:
            frame = grab_desktop_bgr()
        if frame is None or frame.size == 0:
            return []
        top = wy + int(wh * 0.06)
        bottom = wy + int(wh * 0.96)
        crop = frame[max(0, top):bottom, wx:wx + int(ww * 0.24)]
        if crop.size == 0:
            return []
        t0 = time.perf_counter()
        try:
            big = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            rows = asyncio.run(reader.read(big))
        except Exception:  # noqa: BLE001
            return []
        self.last_timings["ocr_s"] = round(self.last_timings.get("ocr_s", 0.0) + (time.perf_counter() - t0), 3)
        mapped = []
        for text, (x1, y1, x2, y2) in rows:
            mapped.append((text, (wx + x1 // 2, top + y1 // 2, wx + x2 // 2, top + y2 // 2)))
        return mapped

    def _get_reader(self):
        if self._reader is None:
            try:
                from ..vision.webgame_page import PageReader
                reader = PageReader()
                reader.browser_chrome = False
                self._reader = reader
            except Exception:  # noqa: BLE001
                self._reader = False
        return self._reader if self._reader is not False else None

    def _read_chrome_doc(self, hwnd: int, *, fresh: bool = False, fast: bool = False, light: bool = False) -> dict:
        if not hwnd:
            return {}
        now = time.monotonic()
        # Cache detail level: 0=fast (url/title), 1=light (inputs+visible links, skips 3s TextPattern!), 2=full (TextPattern)
        want_lvl = 0 if fast else (1 if light else 2)
        cached_hwnd, cached_ts, cached_doc, cached_lvl = self._last_chrome_doc
        c_lvl_int = 2 if cached_lvl is True else (0 if cached_lvl is False else int(cached_lvl))
        if not fresh and cached_hwnd == hwnd and cached_doc and (now - cached_ts) < 3.0 and c_lvl_int >= want_lvl:
            return cached_doc

        t0 = time.perf_counter()
        doc: dict = {}
        use_stream = powershell_json is _ORIG_POWERSHELL_JSON and hasattr(self.desktop, "kernel")
        broken = False
        if use_stream:
            try:
                if self._feed_reader is None:
                    self._feed_reader = ChromeFeedReader()
                doc = self._feed_reader.read(hwnd, full=(want_lvl == 2), light=(want_lvl == 1))
                broken = bool(getattr(self._feed_reader, "last_error", False))
            except Exception:  # noqa: BLE001
                doc, broken = {}, True
        # 常驻进程活着但读不到文档（比如窗口是个没有页面的气泡），那是"这个窗口没内容"，
        # 不是"读取坏了"：别再花 4s 起一个一次性进程（之前每步 uia 4.5s 全是这么白等的）。
        if broken or (isinstance(doc, dict) and doc.get("error")):
            doc = powershell_json(LINKS_SCRIPT, hwnd, timeout=3)
        self.last_timings["uia_s"] = round(self.last_timings.get("uia_s", 0.0) + (time.perf_counter() - t0), 3)
        if isinstance(doc, dict) and doc:
            self._last_chrome_doc = (hwnd, now, doc, want_lvl)
        return doc if isinstance(doc, dict) else {}

    def _scan_ocr(
        self,
        *,
        frame: np.ndarray | None = None,
        force: bool = False,
        roi: tuple[int, int, int, int] | None = None,
    ) -> list[tuple[str, tuple[int, int, int, int]]]:
        """ROI-aware WinRT OCR: crops to foreground window by default (cuts 50-80% pixels & latency)."""
        reader = self._get_reader()
        if reader is None:
            return []
        if frame is None:
            if self._last_frame is not None and (time.monotonic() - self._last_frame[0]) < 0.35:
                frame = self._last_frame[1]
            else:
                frame = grab_desktop_bgr()
        if frame is None or frame.size == 0:
            return []
        fh, fw = frame.shape[:2]
        use_roi = roi if roi is not None else self._fg_rect()
        ox, oy = 0, 0
        target_img = frame
        if use_roi is not None:
            rx, ry, rw, rh = (int(use_roi[0]), int(use_roi[1]), int(use_roi[2]), int(use_roi[3]))
            x1, y1 = max(0, rx), max(0, ry)
            x2, y2 = min(fw, rx + rw), min(fh, ry + rh)
            cw, ch = x2 - x1, y2 - y1
            if cw >= 120 and ch >= 120 and (cw * ch) < int(fw * fh * 0.92):
                target_img = frame[y1:y2, x1:x2]
                ox, oy = x1, y1
        sig = f"{ox},{oy},{target_img.shape[1]},{target_img.shape[0]}:".encode("ascii") + _frame_sig(target_img)
        if not force and self._ocr_rows and sig == self._ocr_sig:
            return self._ocr_rows
        t0 = time.perf_counter()
        try:
            h, w = target_img.shape[:2]
            if max(h, w) >= 1200:
                rows = asyncio.run(reader.read(target_img))
            else:
                rows = _read_upscaled(reader, target_img)
            if ox or oy:
                rows = [(txt, (b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy)) for txt, b in rows]
            self._ocr_rows = rows
            self._ocr_sig = sig
        except Exception:  # noqa: BLE001
            self._ocr_rows = []
            self._ocr_sig = b""
        self.last_timings["ocr_s"] = round(self.last_timings.get("ocr_s", 0.0) + (time.perf_counter() - t0), 3)
        return self._ocr_rows

    def foreground_rect(self) -> tuple[int, int, int, int] | None:
        """Public accessor for foreground window ROI `(x, y, w, h)` used by lazy VLM JPEG cropper."""
        return self._fg_rect()

    def _move_and_click(self, x: int, y: int, *, label: str = "") -> bool:
        """点一个点。目标不在前台窗口内就**不点**——点过去等于换前台，
        后面所有键盘输入都会打进那个窗口（Notepad++ 那次的教训）。"""
        rect = self._fg_rect()
        if rect is not None and not _point_in_rect(x, y, rect):
            self._emit_input(f"⚠️ 跳过点击 ({x},{y}) [{label}]：不在前台窗口 {rect} 内")
            return False
        cursor_fn = getattr(self.desktop, "cursor", None)
        sx, sy = cursor_fn() if callable(cursor_fn) else (x, y)
        try:
            res = _click_point(self.desktop, x, y)
            if isinstance(res, tuple) and len(res) == 2:
                sx, sy = res
        except Exception:
            raise
        suffix = f" [{label}]" if label else ""
        if (sx, sy) != (x, y):
            self._emit_input(f"🖱️ 鼠标移动 ({sx},{sy}) -> ({x},{y}){suffix}")
        self._emit_input(f"🖱️ 左键点击 ({x},{y}){suffix}")
        return True

    def _move_and_double_click(self, x: int, y: int, *, label: str = "") -> bool:
        """前台窗口内双击（用于打开文件/文件夹/图标）。"""
        rect = self._fg_rect()
        if rect is not None and not _point_in_rect(x, y, rect):
            self._emit_input(f"⚠️ 跳过双击 ({x},{y}) [{label}]：不在前台窗口 {rect} 内")
            return False
        sx, sy = smooth_move(self.desktop, x, y, duration_s=0.18, steps=10)
        self.desktop.press("mouse", "left", True)
        time.sleep(0.03)
        self.desktop.press("mouse", "left", False)
        time.sleep(0.08)
        self.desktop.press("mouse", "left", True)
        time.sleep(0.03)
        self.desktop.press("mouse", "left", False)
        suffix = f" [{label}]" if label else ""
        if (sx, sy) != (x, y):
            self._emit_input(f"🖱️ 鼠标移动 ({sx},{sy}) -> ({x},{y}){suffix}")
        self._emit_input(f"🖱️ 左键双击 ({x},{y}){suffix}")
        return True

    def _move_and_right_click(self, x: int, y: int, *, label: str = "") -> bool:
        """前台窗口内右键点击（呼出上下文菜单）。"""
        rect = self._fg_rect()
        if rect is not None and not _point_in_rect(x, y, rect):
            self._emit_input(f"⚠️ 跳过右键 ({x},{y}) [{label}]：不在前台窗口 {rect} 内")
            return False
        sx, sy = smooth_move(self.desktop, x, y, duration_s=0.10, steps=6)
        self.desktop.press("mouse", "right", True)
        time.sleep(0.03)
        self.desktop.press("mouse", "right", False)
        suffix = f" [{label}]" if label else ""
        if (sx, sy) != (x, y):
            self._emit_input(f"🖱️ 鼠标移动 ({sx},{sy}) -> ({x},{y}){suffix}")
        self._emit_input(f"🖱️ 右键点击 ({x},{y}){suffix}")
        return True

    def _drag_between(self, x1: int, y1: int, x2: int, y2: int, *, label: str = "") -> bool:
        """前台窗口内按住左键平滑拖拽。"""
        rect = self._fg_rect()
        if rect is not None and (not _point_in_rect(x1, y1, rect) or not _point_in_rect(x2, y2, rect)):
            self._emit_input(f"⚠️ 跳过拖拽 ({x1},{y1})->({x2},{y2}) [{label}]：超出前台窗口 {rect}")
            return False
        smooth_move(self.desktop, x1, y1, duration_s=0.10, steps=6)
        self.desktop.press("mouse", "left", True)
        time.sleep(0.06)
        try:
            smooth_move(self.desktop, x2, y2, duration_s=0.22, steps=12)
            time.sleep(0.05)
        finally:
            self.desktop.press("mouse", "left", False)
        suffix = f" [{label}]" if label else ""
        self._emit_input(f"🖱️ 拖拽 ({x1},{y1}) -> ({x2},{y2}){suffix}")
        return True

    def _hover_point(self, x: int, y: int, *, label: str = "") -> None:
        if not callable(getattr(self.desktop, "move", None)):
            return
        try:
            sx, sy = smooth_move(self.desktop, x, y, duration_s=0.08, steps=5)
            suffix = f" [{label}]" if label else ""
            if (sx, sy) != (x, y):
                self._emit_input(f"🖱️ 鼠标移动 ({sx},{sy}) -> ({x},{y}){suffix}")
        except OSError:
            pass

    def _press_keys(self, *keys: str, detail: str = "") -> None:
        _send_combo(self.desktop, *keys)
        combo = "+".join(keys)
        self._emit_input(f"⌨️ 按键 {combo}" + (f" ({detail})" if detail else ""))

    def _uia_find(self, target: str) -> LocatedElement | None:
        hwnd = self.desktop.user.GetForegroundWindow()
        if not hwnd:
            return None
        fg_fn = getattr(self.desktop, "foreground_exe", None)
        fg_exe = fg_fn().casefold() if callable(fg_fn) else ""
        # Microsoft UFO Universal UIA Control Inspector: resolves `#id` (Set-of-Marks) and native controls
        # on ANY Windows app (VS Code, Notepad++, Save-As dialogs, Explorer, Settings, Excel, QQ, WeChat)!
        if fg_exe != "chrome.exe":
            if getattr(self, "_control_inspector", None) is not None:
                controls = self._control_inspector._cache[2] if self._control_inspector._cache[0] == hwnd else []
                if not controls and hasattr(self.desktop, "kernel") and fg_exe not in {"powershell.exe", "pwsh.exe", "cmd.exe", "windowsterminal.exe"}:
                    controls = self._control_inspector.inspect(hwnd)
                if controls:
                    return self._control_inspector.resolve_target(target, controls)
            return None
        doc = self._read_chrome_doc(hwnd)
        raw = target.strip()
        # Strip VLM descriptive annotations like "（播放量183.1万）" or " 视频卡片" before link/input matching
        clean_raw = re.sub(r"[（(][^（）()]{0,40}[）)]", "", raw).strip()
        for desc_sfx in ("视频卡片", "商品卡片", "结果卡片", "卡片", "链接", "条目", "选项"):
            if clean_raw.endswith(desc_sfx) and len(clean_raw) > len(desc_sfx) + 1:
                clean_raw = clean_raw[: -len(desc_sfx)].strip()
        key = (clean_raw or raw).casefold()
        inputs = doc.get("inputs") or []
        if inputs and any(tok in raw for tok in ("搜索", "输入", "查找", "框", "search", "Search", "edit")):
            # 1. If a visible input already has keyboard focus (e.g. opened search modal), prefer it!
            focused_info = doc.get("focused_input")
            focused_name = str(focused_info.get("name") or "").strip().casefold() if isinstance(focused_info, dict) else ""
            if focused_name:
                for inp in inputs:
                    iname = str(inp.get("name") or "").strip()
                    cx, cy = int(inp.get("cx") or 0), int(inp.get("cy") or 0)
                    if cx > 0 and cy > 0 and iname.casefold() == focused_name:
                        return LocatedElement(tier="uia", name=iname or raw, cx=cx, cy=cy)
            # 2. If a search modal/body input (cy >= 200) coexists with a top-bar trigger (cy < 200),
            #    pick the modal input instead of clicking the trigger again (which closes the modal!).
            if len(inputs) >= 2:
                modal_inputs = [
                    inp for inp in inputs
                    if int(inp.get("cx") or 0) > 0 and int(inp.get("cy") or 0) >= 200
                ]
                for inp in modal_inputs:
                    iname = str(inp.get("name") or "").strip()
                    if any(w in iname.casefold() for w in ("搜索", "search", "帖子", "查找", "输入")) or key in iname.casefold():
                        return LocatedElement(tier="uia", name=iname or raw, cx=int(inp["cx"]), cy=int(inp["cy"]))
            # 3. Standard matching on remaining inputs
            for inp in inputs:
                iname = str(inp.get("name") or "").strip()
                cx, cy = int(inp.get("cx") or 0), int(inp.get("cy") or 0)
                if cx > 0 and cy > 0 and (not iname or key in iname.casefold() or "搜索" in iname or "search" in iname.casefold()):
                    return LocatedElement(tier="uia", name=iname or raw, cx=cx, cy=cy)
            first = inputs[0]
            if int(first.get("cx") or 0) > 0:
                return LocatedElement(tier="uia", name=str(first.get("name") or raw), cx=int(first["cx"]), cy=int(first["cy"]))

        # Chrome link matching: exact/substring first (preferring body links cy>=240 over top nav), then fuzzy token overlap
        all_links = doc.get("links") or []
        sub_hits: list[tuple[int, str, int, int]] = []
        for link in all_links:
            lname = str(link.get("name") or "").strip()
            cx, cy = int(link.get("cx") or 0), int(link.get("cy") or 0)
            if not lname or not (cx > 0 or cy > 0):
                continue
            llow = lname.casefold()
            if key and (key in llow or (len(llow) >= 6 and llow in key)):
                sub_hits.append((1 if cy >= 240 else 0, lname, cx, cy))
        if sub_hits:
            sub_hits.sort(key=lambda x: x[0], reverse=True)
            _, lname, cx, cy = sub_hits[0]
            return LocatedElement(tier="uia", name=lname, cx=cx, cy=cy)
        if len(key) >= 4 and all_links:
            from .router import fuzzy_text_score
            best_link: tuple[float, int, str, int, int] | None = None
            for link in all_links:
                lname = str(link.get("name") or "").strip()
                cx, cy = int(link.get("cx") or 0), int(link.get("cy") or 0)
                if len(lname) < 3 or not (cx > 0 or cy > 0):
                    continue
                sc = fuzzy_text_score(key, lname)
                # Slightly boost main content links (cy >= 260) over top navigation links
                rank = sc + (0.08 if cy >= 260 else 0.0)
                if sc >= 0.52 and (best_link is None or rank > best_link[0]):
                    best_link = (rank, cy, lname, cx, cy)
            if best_link is not None:
                _, _, lname, cx, cy = best_link
                return LocatedElement(tier="uia", name=lname, cx=cx, cy=cy)
        return None

    def _ocr_find(self, target: str) -> LocatedElement | None:
        rows = self._ocr_rows or self._scan_ocr()
        rect = self._fg_rect()
        if rect is not None and rows:
            # 只认前台窗口里的字。背景窗口的文字点不得：点过去等于换前台，
            # 后面的按键就全打进那个窗口了（Notepad++ 粘贴落空的根因）。
            rows = _rows_in_rect(rows, rect)
        raw = target.strip()
        raw_low = raw.casefold()
        fg_fn = getattr(self.desktop, "foreground_exe", None)
        fg_exe = fg_fn().casefold() if callable(fg_fn) else ""
        is_tab_or_omnibox = any(k in raw_low for k in ("标签页", "标签", "tab", "地址栏", "网址栏", "omnibox"))
        # CRITICAL GUARD: On Chrome/Edge, never let page-element targets (e.g. "淘宝搜索框", "宝贝搜索输入框")
        # accidentally match the browser tab strip / omnibox (y < win_top + 115) and switch tabs!
        if fg_exe in {"chrome.exe", "msedge.exe"} and not is_tab_or_omnibox and rows:
            top_cutoff = (rect[1] + 115) if rect is not None else 115
            rows = [r for r in rows if (r[1][1] + r[1][3]) // 2 >= top_cutoff]
        is_input_hint = any(s in raw for s in ("输入框", "搜索框", "查找框", "搜索", "Search", "search"))
        # Strip trailing VLM parenthetical notes (e.g. "（播放量183.1万）") & descriptive card nouns
        if not is_input_hint and not is_tab_or_omnibox:
            stripped_paren = re.sub(r"[（(][^（）()]{0,40}[）)]", "", raw).strip()
            if len(stripped_paren) >= 2:
                raw = stripped_paren
        for suffix in ("群聊标签", "标签页", "群聊", "视频卡片", "商品卡片", "结果卡片", "卡片", "输入框", "搜索框", "查找框", "按钮", "标签", "图标"):
            if raw.endswith(suffix) and len(raw) > len(suffix):
                raw = raw[: -len(suffix)].strip()
        # On Chrome body clicks (e.g. Bilibili video card), avoid mis-clicking the page search bar (y < win_top + 335)
        # whenever body rows exist below the header/search band!
        if fg_exe in {"chrome.exe", "msedge.exe"} and not is_input_hint and not is_tab_or_omnibox and len(raw) >= 6:
            body_y_cut = (rect[1] + 335) if rect is not None else 335
            below_search = [r for r in rows if (r[1][1] + r[1][3]) // 2 >= body_y_cut]
            if len(below_search) >= 5:
                rows = below_search
        # Filter out site/app prefix words that won't literally appear inside placeholder
        for prefix in ("站内", "网页", "百度", "淘宝", "京东", "拼多多", "微博", "抖音", "B站", "小红书", "宝贝", "商品", "QQ", "微信", "Bilibili", "知乎"):
            if is_input_hint and raw.startswith(prefix) and len(raw) > len(prefix):
                raw = raw[len(prefix) :].strip()
        key = raw.casefold()

        # Special geometry heuristic for filename boxes in Windows Save As / Open dialogs
        if any(s in raw for s in ("文件名", "file name", "filename")):
            fn_lbl = next((r for r in rows if "文件名" in r[0] or "file name" in r[0].casefold()), None)
            if fn_lbl is not None:
                _, (fx1, fy1, fx2, fy2) = fn_lbl
                return LocatedElement(
                    tier="ocr",
                    name="文件名输入框",
                    cx=fx2 + 120,
                    cy=(fy1 + fy2) // 2,
                    bbox=(fx2 + 8, fy1, fx2 + 260, fy2),
                )
            return None

        # Special geometry heuristic for search boxes next to "百度一下" or an e-commerce "搜索" button
        if is_input_hint:
            baidu_btn = next((r for r in rows if "百度一下" in r[0]), None)
            if baidu_btn is not None:
                _, (bx1, by1, bx2, by2) = baidu_btn
                return LocatedElement(
                    tier="ocr",
                    name="百度搜索框",
                    cx=max(40, bx1 - 160),
                    cy=(by1 + by2) // 2,
                    bbox=(max(40, bx1 - 360), by1, bx1 - 8, by2),
                )
            # Prefer body OCR elements (y >= 115 on browser, >= 60 elsewhere) over top tab/title bar
            body_min_y = ((rect[1] + 115) if rect is not None else 115) if fg_exe in {"chrome.exe", "msedge.exe"} else 60
            body_rows = [r for r in rows if r[1][1] >= body_min_y] or rows
            # E-commerce / portal search button ("搜索" / "搜宝贝") -> input box sits immediately to its left!
            if fg_exe in {"chrome.exe", "msedge.exe"}:
                search_btn = next(
                    (
                        r for r in body_rows
                        if r[0].strip() in ("搜索", "搜宝贝", "搜全站")
                        and r[1][0] >= (rect[0] + 220 if rect is not None else 220)
                        and r[1][1] <= (rect[1] + 420 if rect is not None else 420)
                    ),
                    None,
                )
                if search_btn is not None:
                    _, (sx1, sy1, sx2, sy2) = search_btn
                    min_x = (rect[0] + 80) if rect is not None else 80
                    return LocatedElement(
                        tier="ocr",
                        name="站内搜索框",
                        cx=max(min_x, sx1 - 180),
                        cy=(sy1 + sy2) // 2,
                        bbox=(max(min_x, sx1 - 360), sy1, sx1 - 12, sy2),
                    )
            for probe in ([key] if key else []) + ["搜索", "查找", "请输入", "search"]:
                hit = next((r for r in body_rows if probe and probe in r[0].strip().casefold()), None)
                if hit is not None:
                    text, (x1, y1, x2, y2) = hit
                    return LocatedElement(tier="ocr", name=text, cx=(x1 + x2) // 2, cy=(y1 + y2) // 2, bbox=(x1, y1, x2, y2))

        if not key:
            return None
        # Popup/modal close icon guard: never let "红包弹窗右上角关闭按钮 X" fuzzy-match a random
        # English letter "x" inside a product title (e.g. "MAX"/"108x")!
        is_close_icon_hint = any(k in raw_low for k in ("关闭", "弹窗", "close", "×", "✕")) or raw_low.endswith(" x")
        if is_close_icon_hint:
            close_exact = next(
                (r for r in rows if r[0].strip().casefold() in {"关闭", "跳过", "暂不", "取消", "以后再说", "我知道了", "close", "×", "✕", "✖", "x"}),
                None,
            )
            if close_exact is not None:
                text, (x1, y1, x2, y2) = close_exact
                return LocatedElement(tier="ocr", name=text, cx=(x1 + x2) // 2, cy=(y1 + y2) // 2, bbox=(x1, y1, x2, y2))
            return None
        exact = next((r for r in rows if r[0].strip().casefold() == key), None)
        hit = exact or next((r for r in rows if key in r[0].strip().casefold()), None)
        if hit is None:
            head = key.split("|")[0].split("（")[0].split("(")[0].strip()
            if len(head) >= 2:
                hit = next((r for r in rows if head in r[0].strip().casefold()), None)
        if hit is None and (" - " in raw or "：" in raw or ":" in raw):
            # Support descriptive button targets like "信任此工作区中文件的作者 - 信任" -> try right-hand label "信任"
            tail = re.split(r"\s+-\s+|[：:]", raw)[-1].strip().casefold()
            if len(tail) >= 2:
                hit = next((r for r in rows if r[0].strip().casefold() == tail), None) or next(
                    (r for r in rows if tail in r[0].strip().casefold()), None
                )
        if hit is None and len(key) >= 2:
            # Fuzzy character/token intersection fallback (e.g. "繁华云" -> "繁花云|下一站")
            from .router import fuzzy_text_score
            scored_rows = [(fuzzy_text_score(key, r[0]), r) for r in rows]
            scored_rows.sort(key=lambda x: x[0], reverse=True)
            if scored_rows and scored_rows[0][0] >= 0.58:
                hit = scored_rows[0][1]
        if hit is None:
            return None
        text, (x1, y1, x2, y2) = hit
        return LocatedElement(tier="ocr", name=text, cx=(x1 + x2) // 2, cy=(y1 + y2) // 2, bbox=(x1, y1, x2, y2))

    def active_window(self) -> str:
        try:
            hwnd = self.desktop.user.GetForegroundWindow()
            return self.desktop.window_title(hwnd) if hwnd else ""
        except OSError:
            return ""

    def screenshot(self) -> np.ndarray | None:
        frame = grab_desktop_bgr()
        if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
            self._last_frame = (time.monotonic(), frame)
        return frame

    def observe_elements(self) -> list[str]:
        """Concurrent, module/ROI-scoped window observer (runs Chrome DOM+tabs, UIA+ROI-OCR, QQ main+sidebar in parallel)."""
        self.last_timings.setdefault("tabs_s", 0.0)
        self.last_timings.setdefault("uia_s", 0.0)
        self.last_timings.setdefault("ocr_s", 0.0)
        try:
            hwnd = self.desktop.user.GetForegroundWindow()
            items: list[str] = []
            fg_exe = ""
            fg_title = ""
            if hwnd:
                fg_exe = self.desktop.foreground_exe()
                fg_title = self.desktop.window_title(hwnd)
                items.append(f"前台窗口: {fg_exe} ({fg_title})")
            fg_low = fg_exe.casefold()
            fg_rect = self._fg_rect()

            wins = _find_window(self.desktop, lambda _h, exe, title: bool(title.strip()))
            win_list_line = (
                "已打开窗口: " + "；".join(f"{exe}:{title[:24]}" for _h, exe, title in wins[:10])
                if wins else ""
            )

            is_chrome = fg_low == "chrome.exe"
            is_qq = fg_low in {"qq.exe", "qqnt.exe"}
            is_wechat = fg_low in {"wechat.exe", "weixin.exe"}
            is_console = fg_low in {"powershell.exe", "pwsh.exe", "cmd.exe", "windowsterminal.exe"}
            is_dialog = any(k in fg_title.casefold() for k in ("另存为", "save as", "保存", "打开", "open"))

            def _fetch_chrome_tabs() -> list[tuple[int, list[dict]]]:
                if fg_low and not is_chrome:
                    return []
                chrome_wins = [w for w in wins if w[1].casefold() == "chrome.exe" and "翻译" not in w[2]]
                chrome_wins.sort(key=lambda w: w[0] != hwnd)
                now_t = time.monotonic()
                out_tabs: list[tuple[int, list[dict]]] = []
                for ch_hwnd, _exe, _t in chrome_wins[:2]:
                    cached = self._chrome_tabs_cache.get(ch_hwnd)
                    if cached and (now_t - cached[0]) < 30.0:
                        raw_tabs = cached[1]
                    else:
                        t_tab = time.perf_counter()
                        inv = chrome_inventory(ch_hwnd)
                        self.last_timings["tabs_s"] = round(self.last_timings.get("tabs_s", 0.0) + (time.perf_counter() - t_tab), 3)
                        raw_tabs = list(inv.get("tabs") or [])
                        self._chrome_tabs_cache[ch_hwnd] = (now_t, raw_tabs)
                    out_tabs.append((ch_hwnd, raw_tabs))
                    if is_chrome and ch_hwnd == hwnd:
                        break
                return out_tabs

            doc: dict = {}
            ctls: list[Any] = []
            tab_groups: list[tuple[int, list[dict]]] = []
            rows: list[tuple[str, tuple[int, int, int, int]]] = []
            left_rows: list[tuple[str, tuple[int, int, int, int]]] = []
            rich_structured_dom = False

            if is_chrome and hwnd:
                # Fan out Chrome LIGHT DOM (skips 3s TextPattern!) + Chrome tab strip CONCURRENTLY!
                def _read_light_doc() -> dict:
                    try:
                        return self._read_chrome_doc(hwnd, light=True)
                    except TypeError:
                        return self._read_chrome_doc(hwnd)

                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_doc = pool.submit(_read_light_doc)
                    fut_tabs = pool.submit(_fetch_chrome_tabs)
                    doc = fut_doc.result() or {}
                    tab_groups = fut_tabs.result() or []
                if doc.get("url"):
                    items.append(f"当前网页URL: {doc['url']}")
                inputs = doc.get("inputs") or []
                if inputs:
                    foc = doc.get("focused_input")
                    foc_name = str(foc.get("name") or "").strip().casefold() if isinstance(foc, dict) else ""
                    inp_desc = " | ".join(
                        f"{str(i.get('name') or '搜索框')[:20]}"
                        + ("[已聚焦]" if foc_name and str(i.get("name") or "").strip().casefold() == foc_name else "")
                        + f"[现有内容:{(str(i.get('value') or '')[:24] or '空')}]"
                        + f"@({i['cx']},{i['cy']})"
                        for i in inputs[:6]
                    )
                    items.append("网页输入框: " + inp_desc)
                top_links: list[str] = []
                body_links: list[str] = []
                for ln in (doc.get("links") or []):
                    nm = str(ln.get("name") or "").strip()
                    if not nm:
                        continue
                    ly = int(ln.get("cy") or 0)
                    fmt = f"{nm[:26]}@({ln['cx']},{ly})" if ln.get("cx") else nm[:28]
                    if 0 < ly < 240:
                        if len(top_links) < 5:
                            top_links.append(fmt)
                    else:
                        if len(body_links) < 16:
                            body_links.append(fmt)
                    if len(top_links) >= 5 and len(body_links) >= 16:
                        break
                links = body_links + top_links
                if links:
                    items.append("网页可见链接: " + " | ".join(links))
                vqs = [
                    str(q.get("title") or "").strip()[:64]
                    for q in (doc.get("visible_questions") or [])
                    if isinstance(q, dict) and str(q.get("title") or "").strip()
                ]
                if vqs:
                    items.append("网页可见问题: " + " | ".join(vqs[:12]))
                # Module-scoped skip: when Chrome DOM already provides rich structured inputs/links/questions,
                # skip slow full-screen OCR (OCR stays lazily available in _ocr_find & VLM sees ROI JPEG directly!)
                rich_structured_dom = bool(doc.get("url") and (len(inputs) + len(links) + len(vqs) >= 5))
                if not rich_structured_dom:
                    rows = self._scan_ocr()
            else:
                use_uia = (
                    bool(hwnd)
                    and hasattr(self.desktop, "kernel")
                    and not is_console
                    and getattr(self, "_control_inspector", None) is not None
                )
                must_ocr = is_qq or is_wechat or fg_low in {"notepad++.exe", "notepad.exe"} or is_dialog or not use_uia

                def _inspect_uia() -> list[Any]:
                    t_ctl = time.perf_counter()
                    res_c = self._control_inspector.inspect(hwnd)
                    self.last_timings["uia_s"] = round(self.last_timings.get("uia_s", 0.0) + (time.perf_counter() - t_ctl), 3)
                    return res_c

                if is_qq:
                    # Run QQ foreground-ROI OCR + zoomed left sidebar OCR + optional UIA IN PARALLEL!
                    with ThreadPoolExecutor(max_workers=3 if use_uia else 2) as pool:
                        fut_ocr = pool.submit(self._scan_ocr)
                        fut_left = pool.submit(self._qq_left_list, hwnd)
                        fut_uia = pool.submit(_inspect_uia) if use_uia else None
                        rows = fut_ocr.result() or []
                        left_rows = fut_left.result() or []
                        ctls = fut_uia.result() if fut_uia is not None else []
                elif use_uia and must_ocr:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        fut_uia = pool.submit(_inspect_uia)
                        fut_ocr = pool.submit(self._scan_ocr)
                        ctls = fut_uia.result() or []
                        rows = fut_ocr.result() or []
                elif use_uia:
                    ctls = _inspect_uia()
                    # Module-scoped skip: native apps with >=6 interactive UIA controls (VS Code/Settings/Explorer)
                    # don't need redundant full-window OCR!
                    if len(ctls) < 6:
                        rows = self._scan_ocr()
                else:
                    if not fg_low:
                        tab_groups = _fetch_chrome_tabs()
                    if not is_console:
                        rows = self._scan_ocr()

                if ctls:
                    ctl_line = format_controls_observation(ctls)
                    if ctl_line:
                        items.append(ctl_line)

            if win_list_line:
                items.append(win_list_line)

            for ch_hwnd, raw_tabs in tab_groups:
                for tb in raw_tabs:
                    tname = str(tb.get("name") or "").strip()
                    if tname and tb.get("cx") and tb.get("cy"):
                        self._chrome_tab_coords[tname] = (int(tb["cx"]), int(tb["cy"]))
                tabs = [f"[{int(t.get('index', 0)) + 1}]{str(t.get('name') or '')[:24]}" for t in raw_tabs[:25]]
                if tabs:
                    items.append(f"Chrome({ch_hwnd})标签页(切换请直接 click_element '<站点名> 标签页'): " + " | ".join(tabs))

            if fg_rect is not None and rows:
                # 严格过滤到前台窗口内：绝不把背景 PowerShell / VS Code 日志当成前景页面元素！
                rows = _rows_in_rect(rows, fg_rect)
            win_rect = fg_rect if (is_qq or is_wechat) else None
            if is_qq and left_rows:
                known = {r[0] for r in rows}
                self._ocr_rows = rows + [r for r in left_rows if r[0] not in known]
            if rows:
                if is_qq:
                    body = rows
                    if win_rect and win_rect[2] > 200:
                        wl, wt, ww, wh = win_rect
                        body = [r for r in rows
                                if (r[1][0] + r[1][2]) / 2 - wl >= 0.24 * ww]
                    items.append("QQ空间分区识别:\n" + format_qq_ocr(body, win_rect))
                    if left_rows:
                        wl_bar = (win_rect[0] + int(win_rect[2] * 0.05)) if (win_rect and win_rect[2] > 200) else -1
                        clean_left = [
                            (t, b) for t, b in left_rows
                            if len(t.strip()) >= 2
                            and not re.fullmatch(r"\d{1,2}[:：]\d{2}|昨天|星期[一二三四五六日天]", t.strip())
                            and (wl_bar < 0 or (b[0] + b[2]) // 2 >= wl_bar)
                        ] or left_rows
                        items.append(
                            "QQ左侧会话列表（精确读取；点群直接 click_element '<群名>'）: "
                            + " | ".join(
                                f"{t[:24]}@({(b[0] + b[2]) // 2},{(b[1] + b[3]) // 2})"
                                for t, b in clean_left[:30]))
                elif is_wechat:
                    items.append("微信空间分区识别:\n" + format_wechat_ocr(rows, win_rect))
                else:
                    top_rows = [r for r in rows if r[1][1] < 120][:20]
                    body_rows = [r for r in rows if r[1][1] >= 120][:55]
                    picked = top_rows + body_rows
                    preview = [f"{t[:28]}@({(b[0]+b[2])//2},{(b[1]+b[3])//2})" for t, b in picked]
                    items.append("屏幕OCR文字: " + " | ".join(preview))
            return items
        except OSError:
            return []

    def _read_chrome_doc_fast(self, hwnd: int, *, fresh: bool = False) -> dict:
        try:
            return self._read_chrome_doc(hwnd, fresh=fresh, fast=True)
        except TypeError:
            return self._read_chrome_doc(hwnd, fresh=fresh)

    def state(self) -> dict[str, Any]:
        try:
            hwnd = self.desktop.user.GetForegroundWindow()
            url = ""
            if hwnd and self.desktop.foreground_exe().casefold() == "chrome.exe":
                doc = self._read_chrome_doc_fast(hwnd)
                url = str(doc.get("url") or "")
            return {"active_window": self.active_window(), "url": url, "popups": [], "loading": False}
        except OSError:
            return {"active_window": "", "url": "", "popups": [], "loading": False}

    def _is_own_console(self, hwnd: int) -> bool:
        """Return True if `hwnd` is the runner's own Windows console window (clicking it triggers QuickEdit freeze!)."""
        if not hwnd:
            return False
        kernel = getattr(self.desktop, "kernel", None)
        get_con = getattr(kernel, "GetConsoleWindow", None) if kernel is not None else None
        if not callable(get_con):
            return False
        try:
            con_hwnd = int(get_con() or 0)
            if not con_hwnd:
                return False
            if int(hwnd) == con_hwnd:
                return True
            get_anc = getattr(self.desktop.user, "GetAncestor", None)
            if callable(get_anc) and int(get_anc(hwnd, 2) or 0) == con_hwnd:
                return True
        except Exception:  # noqa: BLE001
            return False
        return False

    def _force_foreground(self, hwnd: int) -> bool:
        user = self.desktop.user
        get_fg = getattr(user, "GetForegroundWindow", None)
        if callable(getattr(user, "IsIconic", None)) and user.IsIconic(hwnd):
            user.ShowWindow(hwnd, 9)
        user.SetForegroundWindow(hwnd)
        if not callable(get_fg):
            time.sleep(0.08)
            return True
        if get_fg() == hwnd:
            time.sleep(0.08)
            return True

        kernel = getattr(self.desktop, "kernel", None)
        cur_fg = get_fg()
        fg_tid = 0
        tgt_tid = 0
        cur_tid = 0
        attached_fg = False
        attached_tgt = False
        try:
            if callable(getattr(user, "GetWindowThreadProcessId", None)) and kernel is not None:
                cur_tid = int(kernel.GetCurrentThreadId() or 0)
                if cur_fg:
                    fg_tid = int(user.GetWindowThreadProcessId(cur_fg, None) or 0)
                tgt_tid = int(user.GetWindowThreadProcessId(hwnd, None) or 0)
                if callable(getattr(user, "AttachThreadInput", None)):
                    if fg_tid and cur_tid and fg_tid != cur_tid:
                        attached_fg = bool(user.AttachThreadInput(cur_tid, fg_tid, True))
                    if tgt_tid and cur_tid and tgt_tid != cur_tid and tgt_tid != fg_tid:
                        attached_tgt = bool(user.AttachThreadInput(cur_tid, tgt_tid, True))
            if callable(getattr(user, "AllowSetForegroundWindow", None)):
                try:
                    user.AllowSetForegroundWindow(-1)
                except Exception:  # noqa: BLE001
                    pass
            if callable(getattr(user, "BringWindowToTop", None)):
                user.BringWindowToTop(hwnd)
            if callable(getattr(user, "ShowWindow", None)):
                user.ShowWindow(hwnd, 5)
            user.SetForegroundWindow(hwnd)
        finally:
            if attached_tgt:
                try:
                    user.AttachThreadInput(cur_tid, tgt_tid, False)
                except Exception:  # noqa: BLE001
                    pass
            if attached_fg:
                try:
                    user.AttachThreadInput(cur_tid, fg_tid, False)
                except Exception:  # noqa: BLE001
                    pass

        time.sleep(0.15)
        if get_fg() == hwnd:
            return True

        # Topmost toggle + SwitchToThisWindow fallback when Windows blocks background focus steal
        if callable(getattr(user, "SwitchToThisWindow", None)):
            try:
                user.SwitchToThisWindow(hwnd, True)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.15)
            if get_fg() == hwnd:
                return True

        if callable(getattr(user, "SetWindowPos", None)):
            try:
                user.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0003)
                user.SetWindowPos(hwnd, -2, 0, 0, 0, 0, 0x0003)
                user.SetForegroundWindow(hwnd)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.15)
            if get_fg() == hwnd:
                return True

        # Last-resort documented Win32 unlock when shell/taskbar holds ForegroundLockTimeout:
        # brief ALT key pulse grants SetForegroundWindow permission to our process.
        press_fn = getattr(self.desktop, "press", None)
        if callable(press_fn):
            try:
                vk_alt = virtual_key("ALT")
                press_fn("key", vk_alt, True)
                press_fn("key", vk_alt, False)
                user.SetForegroundWindow(hwnd)
                time.sleep(0.15)
            except Exception:  # noqa: BLE001
                pass
        return get_fg() == hwnd

    def _focus_existing_app(self, app_name: str) -> tuple[bool, str] | None:
        key = app_name.strip().lower()
        exes = _EXE_ALIASES.get(key, (key + ".exe",))
        title_pat = re.compile(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", re.IGNORECASE) if key.isascii() else None

        def _match_win(_h: int, exe: str, title: str) -> bool:
            if exe.lower() in exes:
                return True
            if not title:
                return False
            if title_pat is not None:
                return bool(title_pat.search(title))
            return key in title.lower()

        matches = _find_window(self.desktop, _match_win)
        if not matches:
            return None
        # Always prioritize exact executable match (e.g. Code.exe over ZCode.exe!) before title fallback
        matches.sort(
            key=lambda item: (
                item[1].lower() in exes,
                ("Google Chrome" in item[2]) if key == "chrome" else True,
                "翻译" not in item[2],
            ),
            reverse=True,
        )
        hwnd, exe, title = matches[0]
        user = self.desktop.user
        get_fg = getattr(user, "GetForegroundWindow", None)
        already_fg = callable(get_fg) and get_fg() == hwnd
        ok_fg = self._force_foreground(hwnd)
        if not ok_fg:
            cur_title = self.active_window()
            return False, f"找到 {exe} ({title})，但未能切到前台（当前前台：{cur_title}）"

        # Window focus uses OS API directly; do NOT perform theatrical hover moves on browsers/other apps.
        # Only click the editor body for notepad++/notepad so the text caret is genuinely focused for typing.
        self._emit_input(f"⚡ 切换窗口 -> {exe} ({title[:28]})")
        is_dlg = any(k in title.casefold() for k in ("另存为", "保存", "打开", "save", "open"))
        if key in {"notepad++", "notepad"} and not is_dlg:
            reg_fn = getattr(self.desktop, "region", None)
            reg = reg_fn(hwnd) if callable(reg_fn) else None
            if reg and reg[2] > 40 and reg[3] > 40:
                self._move_and_click(reg[0] + reg[2] // 2, reg[1] + int(reg[3] * 0.45), label=f"{exe} 编辑区")
        suffix = "（已在前台）" if already_fg else ""
        return True, f"focused existing {exe} ({title}){suffix}"

    def _extract_foreground_text(self) -> str:
        hwnd = self.desktop.user.GetForegroundWindow()
        fg_exe = ""
        try:
            fg_exe = self.desktop.foreground_exe().casefold()
        except OSError:
            pass
        if hwnd and fg_exe == "chrome.exe":
            doc = self._read_chrome_doc(hwnd, fresh=True)
            url = str(doc.get("url") or "")
            if "baidu.com/s" in url:
                return clean_baidu_doc(doc)
            if "nodeseek.com" in url:
                return clean_nodeseek_doc(doc)
            parts: list[str] = []
            if url:
                parts.append(f"URL: {url}")
            if doc.get("title"):
                parts.append(f"Title: {doc['title']}")
            body = str(doc.get("document_text") or doc.get("visible_text") or "")
            if body:
                parts.append(body[:3200])
            links = [
                f"{l.get('name')} ({l.get('url')})"
                for l in (doc.get("links") or [])
                if l.get("name") and not str(l.get("url") or "").startswith("javascript:")
            ][:20]
            if links:
                parts.append("Links:\n" + "\n".join(links))
            if parts:
                return "\n".join(parts).strip()
            # Fallback to foreground OCR if Chrome UIA document tree returned empty (e.g. while Find bar is open)
            rect = self._fg_rect()
            rows = self._scan_ocr()
            if rect is not None and rows:
                rows = _rows_in_rect(rows, rect)
            rows = sorted(rows, key=lambda r: (r[1][1] // 20, r[1][0]))
            if rows:
                return "OCR:\n" + "\n".join(t for t, _ in rows[-120:])
            return "未读取到前景内容"

        if fg_exe in {"qq.exe", "qqnt.exe"}:
            rows = self._scan_ocr()
            win_rect = self.desktop.region(hwnd) if hwnd and callable(getattr(self.desktop, "region", None)) else None
            return format_qq_ocr(rows, win_rect)

        if fg_exe in {"wechat.exe", "weixin.exe"}:
            rows = self._scan_ocr()
            win_rect = self.desktop.region(hwnd) if hwnd and callable(getattr(self.desktop, "region", None)) else None
            return format_wechat_ocr(rows, win_rect)

        parts = []
        if hwnd and fg_exe in {"notepad++.exe", "notepad.exe", "code.exe", "winword.exe"}:
            nat = powershell_json(LINKS_SCRIPT, hwnd, "-Native", timeout=4)
            if nat.get("document_text"):
                parts.append(str(nat["document_text"])[:2000])
        rows = sorted(self._scan_ocr(), key=lambda r: (r[1][1] // 20, r[1][0]))
        if rows:
            parts.append("OCR:\n" + "\n".join(t for t, _ in rows[-150:]))
        return "\n".join(parts).strip() or "未读取到前景内容"

    def _match_chrome_tab(self, raw_target: str) -> tuple[str, dict]:
        cleaned = re.sub(r"Chrome|标签页|\btab\b|\[\d+\]", " ", raw_target, flags=re.IGNORECASE).strip()
        candidates = [cleaned] if cleaned else []
        for part in re.split(r"[\s\-|_/]+", cleaned):
            if len(part) >= 2 and part not in candidates:
                candidates.append(part)

        # If Chrome is already foreground and a visible tab title directly matches, genuinely click it once.
        fg_is_chrome = False
        try:
            fg_is_chrome = self.desktop.foreground_exe().casefold() == "chrome.exe"
        except OSError:
            pass
        if fg_is_chrome and self._chrome_tab_coords:
            from .router import fuzzy_text_score
            cur_title = self.active_window().casefold()
            best_tab: tuple[float, str, tuple[int, int]] | None = None
            for cand in candidates:
                clow = cand.casefold()
                for tname, coords in self._chrome_tab_coords.items():
                    if coords[0] <= 0 or coords[1] <= 0:
                        continue
                    sc = fuzzy_text_score(clow, tname)
                    if sc >= 0.65 and (best_tab is None or sc > best_tab[0]):
                        best_tab = (sc, tname, coords)
            if best_tab is not None:
                _, tname, coords = best_tab
                if tname.casefold() in cur_title:
                    return f"当前已在标签页「{tname}」", {"name": tname, "url": ""}
                if self._move_and_click(coords[0], coords[1], label=f"标签页 {tname[:20]}"):
                    time.sleep(0.3)
                    return f"已鼠标点击切换到标签页「{tname}」", {"name": tname, "url": ""}

        # Otherwise use UIA tab matching (handles URL matches like nodeseek.com) WITHOUT fake trailing mouse clicks!
        for cand in candidates:
            note, info = find_chrome_tab(self.desktop, cand, threading.Event())
            if info:
                tname = str(info.get("name") or cand)
                self._emit_input(f"⚡ 切换 Chrome 标签页 -> 「{tname[:24]}」")
                return note, info
        return "", {}

    def execute(self, action: AgentAction, *, secret_value: str | None = None) -> tuple[bool, str]:
        self._step_events.clear()
        mutating = action.action not in {"extract_content"}
        if action.action not in {"hotkey", "type_text"}:
            self._omnibox_armed = False
        if action.action == "launch":
            raw_name = action.app_name.strip()
            key = _APP_NAME_SYNONYMS.get(raw_name.lower(), raw_name.lower())
            if key.startswith("ms-settings:"):
                try:
                    os.startfile(key if raw_name.lower() in _APP_NAME_SYNONYMS else raw_name)  # noqa: S606
                except OSError as exc:
                    return False, f"无法打开系统设置 {raw_name}: {exc}"
                time.sleep(1.0)
                self._invalidate_caches(clear_tabs=True)
                return True, f"opened {raw_name}"
            focused = self._focus_existing_app(key)
            if focused is not None:
                ok_focus, focus_msg = focused
                if ok_focus:
                    self._invalidate_caches(clear_tabs=(key == "chrome"))
                return ok_focus, focus_msg
            last_err = ""
            for cand in _APP_ALIASES.get(key, [raw_name]):
                if Path(cand).is_file() or "\\" not in cand:
                    try:
                        subprocess.Popen([cand])
                    except OSError as exc:
                        last_err = f"{type(exc).__name__}: {exc}"
                        continue
                    time.sleep(1.5)
                    self._invalidate_caches(clear_tabs=True)
                    return True, f"launched {cand}"
            return False, f"未找到应用 {action.app_name}" + (f"（{last_err}）" if last_err else "")

        if action.action == "find_text":
            if action.scope == "tabs":
                note, info = self._match_chrome_tab(action.query)
                if info:
                    self._invalidate_caches(clear_tabs=True)
                    return True, note
            self._press_keys("CTRL", "F", detail=f"查找 {action.query}")
            time.sleep(0.2)
            if write_clipboard_text(action.query):
                self._press_keys("CTRL", "V", detail=action.query)
                self._press_keys("ENTER", detail="确认查找")
            time.sleep(0.25)
            self._invalidate_caches()
            # Inspect current page text to report whether the query actually matched and extract its paragraph!
            q_str = (action.query or "").strip()
            if q_str:
                page_txt = self._extract_foreground_text()
                lines_p = [ln.strip() for ln in page_txt.splitlines() if ln.strip()]
                matched_idx = [i for i, ln in enumerate(lines_p) if q_str.casefold() in ln.casefold()]
                if matched_idx:
                    snippets: list[str] = []
                    seen_i: set[int] = set()
                    for mi in matched_idx[:3]:
                        for j in range(max(0, mi - 1), min(len(lines_p), mi + 3)):
                            if j not in seen_i:
                                seen_i.add(j)
                                snippets.append(lines_p[j])
                    excerpt = "\n".join(snippets)[:1200]
                    return True, f"【页内查找命中「{q_str}」】\n{excerpt}"
                win_now = self.active_window() or "当前页面"
                return True, f"【页内查找结果】已在「{win_now[:40]}」执行 Ctrl+F 查找「{q_str}」，但当前页面未包含「{q_str}」（0 个匹配）。"
            return True, f"ctrl+f {action.query}"

        if action.action == "extract_content":
            return True, self._extract_foreground_text()

        if action.action == "hotkey":
            keys = [k.strip().upper() for k in action.keys.split("+") if k.strip()]
            fg_exe = ""
            try:
                fg_exe = self.desktop.foreground_exe().casefold()
            except OSError:
                pass
            if fg_exe in {"powershell.exe", "cmd.exe", "windowsterminal.exe"} and len(keys) == 2 and keys[0] == "CTRL" and keys[1] in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "L", "T"}:
                return False, f"当前前台是 {fg_exe} 不是 Chrome，请先 launch('chrome') 或 click_element('... 标签页')"
            self._press_keys(*keys, detail="快捷键")
            time.sleep(0.35)
            # On Bilibili / video playback pages, pressing `F` right after tab load can miss keyboard focus
            # before the HTML5 player mounts; wait briefly and double-click the video canvas if screen didn't enter fullscreen!
            if fg_exe == "chrome.exe" and keys == ["F"]:
                try:
                    fg_h = int(self.desktop.user.GetForegroundWindow() or 0)
                    doc_v = self._read_chrome_doc_fast(fg_h) if fg_h else {}
                    url_v = str(doc_v.get("url") or "").casefold()
                    if "/video/" in url_v:
                        f_before = self._last_frame[1] if self._last_frame else None
                        time.sleep(0.45)
                        f_after = grab_desktop_bgr()
                        if f_before is not None and f_after is not None and frame_similarity(f_before, f_after) >= 0.96:
                            rect_v = self._fg_rect()
                            if rect_v and rect_v[2] >= 400 and rect_v[3] >= 300:
                                # Double-clicking HTML5 video canvas enters fullscreen directly without pausing playback
                                vx = rect_v[0] + int(rect_v[2] * 0.35)
                                vy = rect_v[1] + int(rect_v[3] * 0.45)
                                self._move_and_double_click(vx, vy, label="视频播放器双击全屏")
                                time.sleep(0.5)
                except Exception:  # noqa: BLE001
                    pass
            self._invalidate_caches(clear_tabs=(fg_exe == "chrome.exe"))
            # 记下"地址栏已被聚焦"：下一步若来一句中文就往地址栏回车，
            # 那就是用默认搜索引擎搜，不是站内搜索。
            self._omnibox_armed = (
                fg_exe == "chrome.exe" and keys == ["CTRL", "L"])
            return True, f"hotkey {action.keys}"

        if action.action == "type_text":
            fg_hwnd = self.desktop.user.GetForegroundWindow()
            fg_exe = ""
            try:
                fg_exe = self.desktop.foreground_exe().casefold()
            except OSError:
                pass
            into_low = (action.into or "").lower()
            armed = bool(getattr(self, "_omnibox_armed", False)) and fg_exe == "chrome.exe"
            self._omnibox_armed = False
            text = secret_value if secret_value is not None else action.text
            is_explicit_non_url_field = any(
                k in into_low for k in ("搜索", "查找", "编辑", "正文", "消息", "评论", "email", "邮箱", "文件名", "filename")
            )
            is_omnibox = (
                any(k in into_low for k in ("地址栏", "网址栏", "omnibox", "address bar"))
                or into_low in {"url", "address"}
                or (armed and not action.into)
                or (fg_exe == "chrome.exe" and _looks_like_url(text) and not is_explicit_non_url_field)
            )
            is_filename_field = any(k in into_low for k in ("文件名", "filename", "file name", "保存路径"))
            is_search_field = is_omnibox or any(
                k in into_low for k in ("搜索", "查找", "search"))
            should_enter = bool(action.enter or (is_omnibox and fg_exe == "chrome.exe" and _looks_like_url(text)))
            before_title = self.active_window()
            is_dialog_title = any(
                k in before_title.casefold()
                for k in ("另存为", "保存", "打开", "save", "open", "查找", "替换", "确认", "confirm")
            )
            chrome_doc: dict = {}
            before_url = ""
            if fg_hwnd and fg_exe == "chrome.exe":
                chrome_doc = self._read_chrome_doc(fg_hwnd)
                before_url = str(chrome_doc.get("url") or "")

            # 地址栏只用来开网址。把一句中文丢进地址栏回车＝用默认搜索引擎搜，
            # 用户要的是"先打开站点，再用站内搜索框"，这里直接拒掉让它改路。
            if is_omnibox and fg_exe == "chrome.exe" and not _looks_like_url(text):
                return False, (
                    f"地址栏只接受网址，'{text[:20]}' 是搜索词。请先打开目标站点"
                    "（地址栏输入 https://www.baidu.com 回车），再点站内搜索框输入关键词。")

            field_value: str | None = None
            clicked = False
            if is_filename_field:
                # Windows standard Save As / Open dialogs natively focus & select the Filename edit box via Alt+N!
                self._press_keys("ALT", "N", detail="聚焦文件名输入框")
                time.sleep(0.15)
                self._press_keys("CTRL", "A", detail="全选原文件名")
                time.sleep(0.08)
                clicked = True
                field_value = ""
            elif action.into and not is_omnibox:
                # If a Chrome search modal/input is ALREADY focused, do NOT re-click the top-bar trigger
                # (clicking the trigger again closes/blurs the search modal on sites like NodeSeek!).
                if fg_exe == "chrome.exe" and is_search_field and chrome_doc:
                    foc = chrome_doc.get("focused_input")
                    foc_name = str(foc.get("name") or "").strip().casefold() if isinstance(foc, dict) else ""
                    if foc_name:
                        for inp in chrome_doc.get("inputs") or []:
                            iname = str(inp.get("name") or "").strip().casefold()
                            icy = int(inp.get("cy") or 0)
                            if iname == foc_name and (icy >= 200 or any(k in iname for k in ("搜索", "search", "帖子", "查找"))):
                                clicked = True
                                field_value = str(inp.get("value") or "")
                                break
                if not clicked:
                    res = self.resolver.resolve(action.into)
                    elem = res.element if res.found and res.element and (res.element.cx or res.element.cy) else self._ocr_find(action.into)
                    rect = self._fg_rect()
                    if (elem is not None and (elem.cx or elem.cy)
                            and (rect is None or _point_in_rect(elem.cx, elem.cy, rect))):
                        clicked = self._move_and_click(elem.cx, elem.cy, label=action.into)
                        if clicked:
                            # Give web search modals (e.g. NodeSeek) enough time to mount in Chrome UIA tree
                            time.sleep(0.45 if (fg_exe == "chrome.exe" and is_search_field and elem.cy < 200) else 0.18)
                            # If clicking a top-bar search trigger opened a search modal (cy >= 200),
                            # ensure keyboard focus is inside the newly opened modal input.
                            if fg_exe == "chrome.exe" and is_search_field and elem.cy < 200:
                                doc2 = self._read_chrome_doc(fg_hwnd, fresh=True)
                                modal_inp = next(
                                    (inp for inp in (doc2.get("inputs") or [])
                                     if int(inp.get("cx") or 0) > 0 and int(inp.get("cy") or 0) >= 200),
                                    None,
                                )
                                if modal_inp is not None:
                                    foc2 = doc2.get("focused_input")
                                    foc2_name = str(foc2.get("name") or "").strip().casefold() if isinstance(foc2, dict) else ""
                                    m_name = str(modal_inp.get("name") or "").strip()
                                    if foc2_name != m_name.casefold():
                                        self._move_and_click(int(modal_inp["cx"]), int(modal_inp["cy"]), label=m_name or "搜索弹窗输入框")
                                        time.sleep(0.18)
                                    field_value = str(modal_inp.get("value") or "")
                            if field_value is None:
                                field_value = self._input_value_at(elem.cx, elem.cy)
                if not clicked and fg_exe in {"notepad++.exe", "notepad.exe"}:
                    reg_fn = getattr(self.desktop, "region", None)
                    reg = reg_fn(fg_hwnd) if fg_hwnd and callable(reg_fn) else None
                    if reg:
                        clicked = self._move_and_click(
                            reg[0] + reg[2] // 2, reg[1] + int(reg[3] * 0.45), label="编辑器主体")
                        time.sleep(0.15)
                elif not clicked and fg_exe in {"weixin.exe", "wechat.exe", "qq.exe", "qqnt.exe"} and not is_search_field:
                    reg_fn = getattr(self.desktop, "region", None)
                    reg = reg_fn(fg_hwnd) if fg_hwnd and callable(reg_fn) else None
                    if reg and reg[2] > 200 and reg[3] > 200:
                        clicked = self._move_and_click(
                            reg[0] + int(reg[2] * 0.62), reg[1] + int(reg[3] * 0.86), label="聊天底部输入框")
                        time.sleep(0.15)
            elif is_omnibox and fg_exe == "chrome.exe":
                self._press_keys("CTRL", "L", detail="聚焦地址栏")
                time.sleep(0.12)
                field_value = ""  # CTRL+L 已经整段选中，不必再补 CTRL+A

            # 空框不必先 CTRL+A：用户看到"进页面先按一下 ctrl+A"会以为走错了路。
            # 但 IM 底部聊天草稿框可能有上次测试残留，先 CTRL+A 清空再粘贴避免重复拼接！
            is_im_draft_box = (
                fg_exe in {"weixin.exe", "wechat.exe", "qq.exe", "qqnt.exe"}
                and not is_search_field
                and any(k in into_low for k in ("输入框", "底部输入框", "消息框", "聊天框"))
            )
            if (is_search_field and field_value != "") or is_im_draft_box:
                self._press_keys("CTRL", "A", detail="清空旧输入")
                time.sleep(0.08)

            if not write_clipboard_text(text):
                return False, "剪贴板写入失败"
            self._press_keys("CTRL", "V", detail=f"输入 {len(text)} 字符: {text[:32]}")
            # 粘贴后前台必须还是同一个程序。曾经点坐标落到窗口外，CTRL+V 打进了
            # 运行脚本的控制台，模型却收到 "typed 373 chars" 的成功回执。
            after_exe = ""
            try:
                after_exe = self.desktop.foreground_exe().casefold()
            except OSError:
                pass
            if fg_exe and after_exe and after_exe != fg_exe:
                return False, (f"粘贴时前台从 {fg_exe} 被切到 {after_exe}，文本没进入目标窗口"
                               "（多半是点击坐标不在窗口内）")
            if fg_exe in {"notepad++.exe", "notepad.exe"} and not is_dialog_title and not is_filename_field:
                after_title = self.active_window()
                if before_title and after_title == before_title and "*" not in after_title:
                    return False, ("粘贴后 Notepad++ 没有出现修改标记（标题未变），"
                                   "文本很可能没写进去")
            if should_enter:
                time.sleep(0.12)
                self._press_keys("ENTER", detail="提交输入")
            # Loading-aware wait for Chrome web search / URL navigation:
            # Websites don't update their URL instantaneously; poll until URL changes or search_wait_s elapses!
            if should_enter and (is_search_field or is_omnibox) and fg_exe == "chrome.exe":
                want_low = text.strip().casefold()
                want_host = (urlsplit(want_low).hostname or "").removeprefix("www.") if _looks_like_url(text) else ""
                wait_budget = max(0.2, float(getattr(self, "search_wait_s", 4.5)))
                deadline = time.monotonic() + wait_budget
                after_url = before_url
                navigated = False
                while time.monotonic() < deadline:
                    time.sleep(min(0.45, max(0.05, deadline - time.monotonic())))
                    after_doc = self._read_chrome_doc_fast(fg_hwnd, fresh=True)
                    after_url = str(after_doc.get("url") or "")
                    if after_url and (
                        (before_url and after_url != before_url)
                        or (want_host and want_host in after_url.casefold())
                        or (want_low and not want_host and want_low in unquote(after_url).casefold())
                    ):
                        navigated = True
                        # Give SPA / search results a short settle beat to render after URL switches
                        time.sleep(min(0.8, wait_budget * 0.25))
                        break
                already_search_url = bool(before_url and any(tok in before_url.lower() for tok in ("/search?", "?q=", "&q=", "/s?", "wd=")))
                if is_search_field and already_search_url and not navigated and after_url == before_url:
                    self._invalidate_caches(clear_tabs=True)
                    return False, (
                        f"提交搜索「{text[:24]}」等待 {wait_budget:.1f}s 后网页 URL 仍未变化（{after_url[:90]}），"
                        "可能未聚焦到真正的搜索输入框"
                    )
            else:
                time.sleep(0.18)
            self._invalidate_caches(clear_tabs=bool(should_enter and is_omnibox))
            return True, f"typed {len(text)} chars"

        if action.action == "fill_credentials":
            if secret_value is None:
                return False, "缺少凭据"
            if not write_clipboard_text(secret_value):
                return False, "剪贴板写入失败"
            self._press_keys("CTRL", "V", detail="填充凭据")
            time.sleep(0.3)
            self._invalidate_caches()
            return True, "filled credential"

        if action.action == "scroll":
            fg_hwnd = 0
            try:
                fg_hwnd = self.desktop.user.GetForegroundWindow()
            except OSError:
                pass
            reg_fn = getattr(self.desktop, "region", None)
            reg = reg_fn(fg_hwnd) if fg_hwnd and callable(reg_fn) else None
            if reg and reg[2] > 40 and reg[3] > 40:
                self._hover_point(reg[0] + reg[2] // 2, reg[1] + reg[3] // 2, label="滚动区域")
            for _ in range(max(1, action.amount)):
                if action.direction.lower() == "up":
                    if hasattr(self.desktop, "scroll_up"):
                        self.desktop.scroll_up()
                    else:
                        self._press_keys("PAGEUP", detail="向上翻页")
                else:
                    self.desktop.scroll_down()
                time.sleep(0.15)
            self._emit_input(f"🖱️ 滚轮 {action.direction} x{max(1, action.amount)}")
            self._invalidate_caches()
            return True, f"scrolled {action.direction}"

        if action.action == "click_element":
            if "标签页" in action.target or "tab" in action.target.lower():
                note, info = self._match_chrome_tab(action.target)
                if info:
                    self._invalidate_caches(clear_tabs=(not note.startswith("当前已在")))
                    return True, note
                # Tab not found: fail fast instead of falling through to random OCR clicks on page body!
                return False, f"Chrome 中未找到匹配的「{action.target}」，请直接用 type_text(网址, into='地址栏', enter=True) 打开目标站点"
            fg_hwnd = 0
            fg_exe = ""
            try:
                fg_hwnd = int(self.desktop.user.GetForegroundWindow() or 0)
                fg_exe = self.desktop.foreground_exe().casefold()
            except OSError:
                pass
            # Never click inside our own runner console (clicking PowerShell triggers QuickEdit and freezes stdout!)
            if fg_hwnd and self._is_own_console(fg_hwnd):
                return False, "当前前台是助手自身的控制台窗口，禁止点击控制台日志（避免触发 QuickEdit 冻结输出），请先 launch 切换到目标应用"
            if fg_exe in {"powershell.exe", "pwsh.exe", "cmd.exe", "windowsterminal.exe"} and re.search(
                r"(?:cstep\d+|\[step\s*\d+|exec=\d|obs=\d|未定位|艹=)", action.target or "", re.IGNORECASE
            ):
                return False, f"当前前台是控制台 {fg_exe}，禁止点击日志文本「{action.target[:24]}」，请先 launch 切换到目标应用"
            # Direct Chrome address-bar focus via Ctrl+L (never fuzzy-click random body OCR text!)
            if fg_exe == "chrome.exe" and any(k in action.target.casefold() for k in ("地址栏", "网址栏", "omnibox", "address bar")):
                self._press_keys("CTRL", "L", detail="聚焦地址栏")
                time.sleep(0.15)
                self._omnibox_armed = True
                self._invalidate_caches(clear_tabs=False)
                return True, f"focused {action.target} via Ctrl+L"
            # Direct filename-box focus via native Windows Alt+N inside Save As / Open dialogs (never mis-clicks "新建文件夹"!)
            if any(k in action.target.casefold() for k in ("文件名", "filename", "file name")):
                self._press_keys("ALT", "N", detail="聚焦文件名输入框")
                time.sleep(0.15)
                self._invalidate_caches()
                return True, f"focused {action.target} via Alt+N"
            # Direct Save confirmation via native Windows Alt+S inside Save As dialogs
            # (prevents clicking "保存类型(T):" ComboBox on the left instead of "保存(S)" button!)
            tgt_clean_save = action.target.strip().lstrip("#").strip().casefold()
            if fg_exe != "chrome.exe" and tgt_clean_save in {"保存", "保存(s)", "保存按钮", "save"}:
                cur_win_low = self.active_window().casefold()
                if any(k in cur_win_low for k in ("另存为", "save as")):
                    self._press_keys("ALT", "S", detail="确认保存对话框")
                    time.sleep(0.35)
                    self._invalidate_caches()
                    return True, f"confirmed {action.target} via Alt+S"
            # Direct editor client-area click for blank text editors (blank Notepad++ never contains OCR word "编辑区"!)
            if fg_exe in {"notepad++.exe", "notepad.exe", "code.exe", "winword.exe"} and any(
                k in action.target.casefold() for k in ("编辑区", "正文", "文本区", "输入区", "空白处", "editor")
            ):
                rect = self._fg_rect()
                if rect and rect[2] > 40 and rect[3] > 40:
                    cx, cy = rect[0] + rect[2] // 2, rect[1] + int(rect[3] * 0.45)
                    if self._move_and_click(cx, cy, label=f"{fg_exe} 编辑区"):
                        time.sleep(0.2)
                        self._invalidate_caches()
                        return True, f"clicked {action.target} via editor_area @ ({cx},{cy})"
            # Direct HTML5 video fullscreen toggle on Chrome when VLM asks to click "播放器全屏按钮" / "全屏"
            if fg_exe == "chrome.exe" and "全屏" in action.target:
                res_fs = self.resolver.resolve(action.target)
                if res_fs.found and res_fs.element and (res_fs.element.cx or res_fs.element.cy):
                    self._move_and_click(res_fs.element.cx, res_fs.element.cy, label=action.target)
                    time.sleep(0.45)
                    self._invalidate_caches(clear_tabs=False)
                    return True, f"clicked {action.target} via {res_fs.element.tier} @ ({res_fs.element.cx},{res_fs.element.cy})"
                rect_fs = self._fg_rect()
                if rect_fs and rect_fs[2] >= 400 and rect_fs[3] >= 300:
                    vx = rect_fs[0] + int(rect_fs[2] * 0.35)
                    vy = rect_fs[1] + int(rect_fs[3] * 0.45)
                    self._move_and_double_click(vx, vy, label="视频播放器双击全屏")
                    time.sleep(0.5)
                    self._invalidate_caches(clear_tabs=False)
                    return True, f"toggled fullscreen via player double-click @ ({vx},{vy})"
            res = self.resolver.resolve(action.target)
            if res.found and res.element and (res.element.cx or res.element.cy):
                self._move_and_click(res.element.cx, res.element.cy, label=action.target)
                time.sleep(0.35)
                self._invalidate_caches(clear_tabs=False)
                return True, f"clicked {action.target} via {res.element.tier} @ ({res.element.cx},{res.element.cy})"
            return False, f"未定位到元素 {action.target}"

        if action.action == "system_info":
            q = (action.query or "overview").strip()
            ql = q.casefold()
            if ql in {"clipboard", "剪贴板"}:
                txt = read_clipboard_text()
                return True, (f"【剪贴板内容】({len(txt)} 字)\n{txt[:2200]}" if txt else "【剪贴板内容】当前剪贴板为空。")
            if ql in {"windows", "窗口", "已打开窗口"}:
                wins = _find_window(self.desktop, lambda _h, exe, title: bool(title.strip()))
                if not wins:
                    return True, "【已打开窗口】未检测到可见窗口。"
                lines = [f"{i}. {exe} — {title[:60]}" for i, (_h, exe, title) in enumerate(wins[:20], 1)]
                return True, "【已打开窗口】\n" + "\n".join(lines)
            return True, system_status_report(q)

        if action.action == "web_search":
            q = (action.query or "").strip()
            if not q:
                return False, "web_search 缺少搜索关键词 query"
            try:
                from ..assistant import desktop_services as dsvc
                if (action.scope or "").strip().casefold() == "guide":
                    return True, dsvc.search_game_guide(q)
                return True, dsvc.search_web(q)
            except Exception as exc:  # noqa: BLE001
                return False, f"联网搜索失败（{type(exc).__name__}）"

        if action.action == "office_tool":
            from .. import office_tools as ot

            op = (action.scope or "read_doc").strip().casefold()
            try:
                if op == "read_doc":
                    return True, ot.read_document(action.target or action.query)
                if op == "analyze_table":
                    return True, ot.analyze_table(action.target, keyword=action.query)
                if op == "find_files":
                    rows = ot.find_files(action.query, directory=action.target)
                    if not rows:
                        return True, f"未在指定目录找到包含「{action.query}」的文件。"
                    lines = [f"【找到 {len(rows)} 个文件】"]
                    for i, r in enumerate(rows[:15], 1):
                        lines.append(f"{i}. {r['name']} ({r['modified']}) — {r['path']}")
                    return True, "\n".join(lines)
                if op == "organize_preview":
                    return True, ot.organize_folder_preview(action.target or "桌面")
                if op == "calc":
                    return True, ot.safe_eval_math(action.query or action.text)
                if op == "create_report":
                    kind = (action.query or "weekly").strip().casefold()
                    res = ot.create_office_report(kind, action.text or action.instruction, title=action.target)
                    return True, f"已生成「{res['title']}」\nWord 文件：{res['docx_path']}\nMarkdown：{res['md_path']}"
                return False, f"未知 office_tool 类型：{op}"
            except Exception as exc:  # noqa: BLE001
                return False, f"office_tool({op}) 失败：{exc}"

        if action.action == "game_hud":
            from .. import game_runtime as gr
            from .. import game_tools as gt

            op = (action.scope or "hud").strip().casefold()
            if op == "presets":
                return True, gt.format_game_presets_report()
            if op == "tier":
                target_game = action.target or action.query or self.active_window()
                tier = gr.recommend_latency_tier(target_game)
                advice = {
                    gr.GameLatencyTier.TURN_BASED: "回合制/解谜档：推荐 LLM + Markdown 跨局经验库 + 语义宏动作（延迟容忍高）",
                    gr.GameLatencyTier.STRATEGY_SLOW: "策略/模拟档：推荐 OpenRA-RL 风格 DropOldest 异步通道 + MCP 语义宏动作 + 跨局经验",
                    gr.GameLatencyTier.REALTIME_ACTION: "高频动作档：推荐 Royale-RL/SerpentAI 风格本地高频视觉/规则/RL 策略 + 低频战略顾问",
                }[tier]
                return True, f"【游戏控制档位推荐】目标={target_game or '未知'} -> {tier.value}（{advice}）"
            if op == "memory":
                store = gr.GameExperienceStore(Path("logs") / "game_memory")
                game_name = action.target or self.active_window() or "default_game"
                recalled = store.format_for_prompt(game_name, action.query or "", limit=5)
                return True, recalled or f"【{game_name} 跨局战术记忆】暂无记录（Markdown 路径：{store.markdown_path(game_name)}）"
            if op == "detect_games":
                wins = _find_window(self.desktop, lambda _h, exe, title: bool(title.strip()))
                games = gt.detect_running_games(wins)
                if not games:
                    return True, "未检测到已知游戏窗口正在运行。"
                lines = ["【检测到运行中的游戏/平台】"]
                for i, g in enumerate(games, 1):
                    gd = "已有攻略" if g["has_guide"] else "暂无攻略"
                    tier = gr.recommend_latency_tier(g["recommended_preset"]).value
                    lines.append(f"{i}. {g['game']}（{g['exe']}｜方案 {g['recommended_preset']}｜档位 {tier}｜{gd}）— {g['title'][:40]}")
                return True, "\n".join(lines)
            frame = self.screenshot()
            info = gt.analyze_game_hud(frame)
            return True, info["summary"]

        if action.action == "code_act":
            lang = (action.language or "python").strip().casefold()
            res = self.codeact.run(
                action.code,
                language=lang,
                params=action.params or None,
                timeout_s=action.timeout or 15.0,
            )
            tag = action.target[:24] or lang
            self._emit_input(
                f"💻 CodeAct({lang}) [{tag}] -> {'OK' if res.ok else f'ERR({res.returncode})'} ({res.duration_ms}ms)"
            )
            self._invalidate_caches(clear_tabs=False)
            return res.ok, res.format_observation()

        if action.action == "key_hold":
            keys = [k.strip().upper() for k in action.keys.split("+") if k.strip()]
            if not keys:
                return False, "key_hold 缺少按键 keys"
            dur = min(3.0, max(0.05, float(action.timeout or 0.6)))
            vks = [virtual_key(k) for k in keys]
            try:
                for vk in vks:
                    self.desktop.press("key", vk, True)
                time.sleep(dur)
            finally:
                for vk in reversed(vks):
                    try:
                        self.desktop.press("key", vk, False)
                    except Exception:  # noqa: BLE001
                        pass
            combo = "+".join(keys)
            self._emit_input(f"⌨️ 长按 {combo} ({dur:.2f}s)")
            self._invalidate_caches()
            return True, f"held {combo} for {dur:.2f}s"

        if action.action == "key_sequence":
            steps = [s.strip() for s in re.split(r"[,，;；\s]+", action.keys or "") if s.strip()]
            if not steps:
                return False, "key_sequence 缺少按键序列 keys"
            steps = steps[:12]
            for idx_k, token in enumerate(steps):
                parts = [k.strip().upper() for k in token.split("+") if k.strip()]
                self._press_keys(*parts, detail=f"连招 {idx_k + 1}/{len(steps)}")
                time.sleep(0.11)
            self._invalidate_caches()
            return True, f"sequence {' -> '.join(steps)}"

        if action.action == "double_click":
            fg_hwnd = int(getattr(self.desktop.user, "GetForegroundWindow", lambda: 0)() or 0)
            if fg_hwnd and self._is_own_console(fg_hwnd):
                return False, "当前前台是助手自身的控制台窗口，禁止双击控制台区域，请先 launch 切换到目标应用"
            res = self.resolver.resolve(action.target)
            if res.found and res.element and (res.element.cx or res.element.cy):
                ok = self._move_and_double_click(res.element.cx, res.element.cy, label=action.target)
                if not ok:
                    return False, f"目标 {action.target} 不在前台窗口内"
                time.sleep(0.4)
                self._invalidate_caches(clear_tabs=True)
                return True, f"double-clicked {action.target} via {res.element.tier} @ ({res.element.cx},{res.element.cy})"
            return False, f"未定位到元素 {action.target}"

        if action.action == "right_click":
            fg_hwnd = int(getattr(self.desktop.user, "GetForegroundWindow", lambda: 0)() or 0)
            if fg_hwnd and self._is_own_console(fg_hwnd):
                return False, "当前前台是助手自身的控制台窗口，禁止右键控制台区域，请先 launch 切换到目标应用"
            res = self.resolver.resolve(action.target)
            if res.found and res.element and (res.element.cx or res.element.cy):
                ok = self._move_and_right_click(res.element.cx, res.element.cy, label=action.target)
                if not ok:
                    return False, f"目标 {action.target} 不在前台窗口内"
                time.sleep(0.35)
                self._invalidate_caches()
                return True, f"right-clicked {action.target} via {res.element.tier} @ ({res.element.cx},{res.element.cy})"
            return False, f"未定位到元素 {action.target}"

        if action.action == "drag":
            src = self.resolver.resolve(action.from_element)
            dst = self.resolver.resolve(action.to_element)
            if not (src.found and src.element and (src.element.cx or src.element.cy)):
                return False, f"未定位到拖拽源元素 {action.from_element}"
            if not (dst.found and dst.element and (dst.element.cx or dst.element.cy)):
                return False, f"未定位到拖拽目标元素 {action.to_element}"
            ok = self._drag_between(
                src.element.cx, src.element.cy, dst.element.cx, dst.element.cy,
                label=f"{action.from_element}->{action.to_element}",
            )
            if not ok:
                return False, f"拖拽起止坐标超出前台窗口"
            time.sleep(0.35)
            self._invalidate_caches(clear_tabs=True)
            return True, f"dragged {action.from_element} -> {action.to_element}"

        if action.action == "wait_until":
            cond = (action.condition or "").strip()
            budget = min(12.0, max(0.2, float(action.timeout or 2.0)))
            num_m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:s|sec|秒)?", cond, re.IGNORECASE)
            if num_m:
                secs = min(budget, max(0.1, float(num_m.group(1))))
                time.sleep(secs)
                self._invalidate_caches()
                return True, f"waited {secs:.1f}s"
            deadline = time.monotonic() + budget
            if any(k in cond for k in ("稳定", "加载", "stable", "loaded")):
                prev = grab_desktop_bgr()
                stable_hits = 0
                while time.monotonic() < deadline:
                    time.sleep(0.35)
                    cur = grab_desktop_bgr()
                    if prev is None or cur is None:
                        time.sleep(min(0.6, max(0.0, deadline - time.monotonic())))
                        break
                    if frame_similarity(prev, cur) >= 0.992:
                        stable_hits += 1
                        if stable_hits >= 2:
                            self._invalidate_caches()
                            return True, f"画面已稳定（{cond}）"
                    else:
                        stable_hits = 0
                    prev = cur
                self._invalidate_caches()
                return True, f"waited for {cond}"
            if cond and not any(k in cond for k in ("消失", "关闭", "disappear")):
                probe = re.sub(r"出现|显示|可见", "", cond).strip()
                if len(probe) >= 2:
                    while time.monotonic() < deadline:
                        hit = self._ocr_find(probe)
                        if hit is not None:
                            self._invalidate_caches()
                            return True, f"检测到「{probe}」已出现"
                        time.sleep(0.4)
                        self._invalidate_caches()
                    return False, f"等待「{cond}」超时（{budget:.1f}s）"
            time.sleep(min(2.0, budget))
            if mutating:
                self._invalidate_caches()
            return True, f"waited for {cond}"

        return True, f"noop {action.action}"

    def release_all(self) -> None:
        for key in ("CTRL", "ALT", "SHIFT", "WIN"):
            try:
                self.desktop.press("key", virtual_key(key), False)
            except Exception:  # noqa: BLE001
                pass

    def cursor_pos(self) -> tuple[int, int]:
        try:
            return self.desktop.cursor()
        except OSError:
            return (0, 0)
