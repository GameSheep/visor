"""纯键鼠 + 屏幕 OCR + 分层模型的网页帖子采集器（无需浏览器插件）。"""
import ctypes
from ctypes import wintypes as wt
import logging
import re
import time

import cv2
import numpy as np

from .decision.llm_client import chat, extract_json
from .desktop_posts import open_editor
from .executor.windows_local import is_browser, virtual_key

log = logging.getLogger("webgame")

_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002
_NAV_EXACT = frozenset({
    "NodeSeek", "首页", "广场", "日常", "技术", "情报", "测评", "交易", "拼车", "推广",
    "曝光", "生活", "贴图", "内版", "登录", "注册", "签到", "发布", "发帖", "搜索",
    "上一页", "下一页", "置顶", "精华", "最新", "最热", "回复", "评论", "收藏", "赞",
})
_META_LINE = re.compile(
    r"^(?:\d+\s*(?:分钟|小时|天|秒)前"
    r"|\d+\s*(?:s|sec|secs|m|min|mins|h|hr|hrs|d|day|days)\b.*\bago\b.*"
    r"|edited\s+\d+.*"
    r"|\d{4}-\d{2}-\d{2}.*|回复\s*\d+|查看\s*\d+|#\d+)$",
    re.I,
)
_LIST_META_NOISE = re.compile(
    r"(?:days?\s*ago|hours?\s*ago|mins?\s*ago|minutes?\s*ago|aysago|minago|mingo|[《》])",
    re.I,
)
_FOOTER_BUTTONS = frozenset({"引用", "编辑", "回复", "赞", "踩", "收藏", "分享", "举报"})


def _clipboard_dlls():
    user = ctypes.WinDLL("user32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    user.OpenClipboard.argtypes = [wt.HWND]
    user.OpenClipboard.restype = wt.BOOL
    user.EmptyClipboard.argtypes = []
    user.EmptyClipboard.restype = wt.BOOL
    user.GetClipboardData.argtypes = [wt.UINT]
    user.GetClipboardData.restype = wt.HANDLE
    user.SetClipboardData.argtypes = [wt.UINT, wt.HANDLE]
    user.SetClipboardData.restype = wt.HANDLE
    user.CloseClipboard.argtypes = []
    user.CloseClipboard.restype = wt.BOOL
    kernel.GlobalAlloc.argtypes = [wt.UINT, ctypes.c_size_t]
    kernel.GlobalAlloc.restype = wt.HGLOBAL
    kernel.GlobalLock.argtypes = [wt.HANDLE]
    kernel.GlobalLock.restype = ctypes.c_void_p
    kernel.GlobalUnlock.argtypes = [wt.HANDLE]
    kernel.GlobalUnlock.restype = wt.BOOL
    return user, kernel


def read_clipboard_text() -> str:
    """读取 Windows 剪贴板中的纯文本（仅在 Windows 下可用）。"""
    user, kernel = _clipboard_dlls()
    if not user.OpenClipboard(None):
        return ""
    try:
        handle = user.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return ""
        ptr = kernel.GlobalLock(handle)
        if not ptr:
            return ""
        try:
            return ctypes.wstring_at(ptr) or ""
        finally:
            kernel.GlobalUnlock(handle)
    finally:
        user.CloseClipboard()


def write_clipboard_text(text: str) -> bool:
    """写入纯文本到 Windows 剪贴板。"""
    user, kernel = _clipboard_dlls()
    data = (text or "").encode("utf-16-le") + b"\x00\x00"
    hmem = kernel.GlobalAlloc(_GMEM_MOVEABLE, len(data))
    if not hmem:
        return False
    ptr = kernel.GlobalLock(hmem)
    if not ptr:
        return False
    ctypes.memmove(ptr, data, len(data))
    kernel.GlobalUnlock(hmem)
    if not user.OpenClipboard(None):
        return False
    try:
        user.EmptyClipboard()
        return bool(user.SetClipboardData(_CF_UNICODETEXT, hmem))
    finally:
        user.CloseClipboard()


def extract_first_post(raw_text: str, *, cfg=None) -> tuple[str, str, str] | None:
    """从整页复制文本中提取首楼标题与正文。

    先走 L0 本地规则（零模型）；无法确定边界时再交由 DeepSeek / 大模型处理。
    返回 ``(title, body, source)`` 或 ``None``。
    """
    lines = [line.strip() for line in (raw_text or "").replace("\r\n", "\n").split("\n")]
    lines = [line for line in lines if line]
    if not lines:
        return None

    # L0 本地规则：查找 #0（楼主标记）与 #1 / 评论区起点
    floor0 = next((i for i, line in enumerate(lines) if line == "#0" or line.startswith("#0 ")), None)
    if floor0 is not None:
        header_candidates = [
            lines[i] for i in range(max(0, floor0 - 8), floor0)
            if lines[i] not in _NAV_EXACT and not _META_LINE.match(lines[i]) and len(lines[i]) >= 4
        ]
        title = max(header_candidates, key=len, default="")
        end = len(lines)
        for j in range(floor0 + 1, len(lines)):
            line = lines[j]
            if (line == "#1" or line.startswith("#1 ")
                    or re.fullmatch(r"(?:全部评论|评论区|发表回复|登录后回复|共\s*\d+\s*条回复).*", line)):
                end = j
                break
        body_lines = [
            line for line in lines[floor0 + 1:end]
            if line not in _FOOTER_BUTTONS and not _META_LINE.match(line)
        ]
        body = "\n".join(body_lines).strip()
        if title and len(body) >= 4:
            return title, body, "local_rule"

    # L2 复杂情况：交由 DeepSeek（planner）或决策模型提取
    arbiter = getattr(getattr(cfg, "decision", None), "arbiter", None)
    if arbiter is not None:
        for endpoint in (arbiter.planner, arbiter.laya):
            if not getattr(endpoint, "base_url", "") or not getattr(endpoint, "model", ""):
                continue
            if getattr(endpoint, "provider", "") == "chinese_decision":
                continue
            try:
                system = (
                    "你是网页正文提取器。从下面复制的论坛网页文本中，只提取主帖（楼主 #0）的标题和正文，"
                    "忽略导航栏、广告和所有回帖。只返回 JSON：{\"title\": \"...\", \"body\": \"...\"}。"
                )
                reply = extract_json(chat(endpoint, system, raw_text[:6000]))
                title = str(reply.get("title") or "").strip()
                body = str(reply.get("body") or "").strip()
                if title and body:
                    return title, body, f"model:{endpoint.model}"
            except Exception as exc:  # noqa: BLE001
                log.warning("复杂正文提取模型 %s 不可用（%s）", endpoint.model, type(exc).__name__)
    return None


def _is_garbage_ocr(text: str) -> bool:
    """过滤头像/图标误识别（如 00000000的）和作者/时间元数据行。"""
    if len(set(text)) <= 3 and len(text) >= 5:
        return True
    if text.count("0") >= 5:
        return True
    if _LIST_META_NOISE.search(text):
        return True
    # 纯英文/数字/符号拼接且不含中文的短杂串（多为用户名+时间）
    if not re.search(r"[\u4e00-\u9fff]", text) and re.search(r"\d", text) and " " not in text and len(text) < 28:
        return True
    return False


def filter_post_candidates(rows, region, visited: set[str]):
    """从 OCR 行中筛选列表页里的未读帖子标题及点击框。"""
    _, _, w, h = region
    candidates = []
    for text, box in rows:
        t = (text or "").strip()
        if len(t) < 6 or t in _NAV_EXACT or t in visited or _META_LINE.match(t) or _is_garbage_ocr(t):
            continue
        x1, y1, x2, y2 = box
        if y1 < h * 0.14 or y2 > h * 0.94 or x1 < w * 0.08 or (x2 - x1) < w * 0.14 or (y2 - y1) < 12:
            continue
        candidates.append((t, box))
    return candidates


def smooth_move(desktop, tx: int, ty: int, *, duration_s: float = 0.12, steps: int = 10,
                on_point=None) -> tuple[int, int]:
    """平滑移动鼠标到目标坐标，让用户能清楚看到移动轨迹。

    `on_point(x, y)` 每走一步调一次，用来画轨迹；返回起点，日志里能写清
    "从哪移到哪"。
    """
    cursor_fn = getattr(desktop, "cursor", None)
    sx, sy = cursor_fn() if callable(cursor_fn) else (tx, ty)
    if sx == tx and sy == ty:
        desktop.move(tx, ty)
        if on_point:
            on_point(tx, ty)
        return sx, sy
    delay = duration_s / max(1, steps)
    for i in range(1, steps + 1):
        t = i / steps
        # ease-out 插值，起点慢、终点稳
        ease = 1 - (1 - t) * (1 - t)
        nx = round(sx + (tx - sx) * ease)
        ny = round(sy + (ty - sy) * ease)
        desktop.move(nx, ny)
        if on_point:
            on_point(nx, ny)
        time.sleep(delay)
    return sx, sy


def _send_combo(desktop, *keys: str):
    codes = [virtual_key(k) for k in keys]
    held = []
    try:
        for code in codes:
            desktop.press("key", code, True)
            held.append(code)
        time.sleep(0.05)
    finally:
        for code in reversed(held):
            desktop.press("key", code, False)


def _click_point(desktop, x: int, y: int, *, on_point=None, on_click=None) -> tuple[int, int]:
    sx, sy = smooth_move(desktop, x, y, on_point=on_point)
    time.sleep(0.03)
    if hasattr(desktop, "check_point"):
        desktop.check_point(x, y)
    desktop.press("mouse", "left", True)
    time.sleep(0.03)
    desktop.press("mouse", "left", False)
    if on_click:
        on_click(x, y)
    return sx, sy


def _wait_frame_change(cap, prev_frame, stopped, *, timeout_s: float = 4.0) -> np.ndarray | None:
    deadline = time.monotonic() + timeout_s
    while not stopped.is_set() and time.monotonic() < deadline:
        time.sleep(0.35)
        frame = cap.grab()
        diff = float(np.mean(np.abs(frame.astype(np.int16) - prev_frame.astype(np.int16))))
        if diff > 4.0:
            time.sleep(0.6)
            return cap.grab()
    return None


def _find_window(desktop, predicate):
    """枚举可见窗口，返回第一个满足 predicate(hwnd, exe, title) 的句柄。"""
    user = desktop.user
    kernel = desktop.kernel
    matches = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def enum_cb(hwnd, _):
        if not user.IsWindowVisible(hwnd):
            return True
        pid = wt.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc = kernel.OpenProcess(0x1000, False, pid.value)
        if not proc:
            return True
        try:
            buf = ctypes.create_unicode_buffer(260)
            size = wt.DWORD(260)
            if kernel.QueryFullProcessImageNameW(proc, 0, buf, ctypes.byref(size)):
                exe = buf.value.rsplit("\\", 1)[-1]
                title = desktop.window_title(hwnd)
                if title and predicate(hwnd, exe, title):
                    matches.append((hwnd, exe, title))
        finally:
            kernel.CloseHandle(proc)
        return True

    user.EnumWindows(enum_cb, 0)
    return matches


_FORUM_KEYWORDS = ("nodeseek", "情报", "日常", "技术", "广场", "测评", "交易", "拼车")
_BOARD_KEYWORDS = ("版块", "nodeseek -")


def _matches_forum(title: str, keyword: str) -> bool:
    low = (title or "").lower()
    if "autogame" in low or "控制台" in low:
        return False
    return keyword.lower() in low or any(k in low for k in _FORUM_KEYWORDS)


def _is_board_title(title: str) -> bool:
    low = (title or "").lower()
    return any(k in low for k in _BOARD_KEYWORDS) or low.startswith("nodeseek")


def focus_browser_tab(desktop, keyword: str = "nodeseek"):
    """自动找到浏览器窗口并切到前台；若当前不是目标标签页，先尝试平滑点击标签栏，再 Ctrl+Tab 轮询。"""
    import asyncio
    from .agent.capture import MsseCapture
    from .vision.webgame_page import PageReader

    windows = _find_window(desktop, lambda _h, exe, _t: is_browser(exe))
    if not windows:
        return None
    windows.sort(
        key=lambda item: (_is_board_title(item[2]), _matches_forum(item[2], keyword), item[1].lower() == "chrome.exe"),
        reverse=True,
    )
    hwnd, _, title = windows[0]
    user = desktop.user
    if user.IsIconic(hwnd):
        user.ShowWindow(hwnd, 9)
    user.SetForegroundWindow(hwnd)
    time.sleep(0.35)
    region = desktop.region(hwnd)
    if not region:
        return None
    if not _matches_forum(title, keyword):
        left, top, width, height = region
        tab_region = (left, top, width, min(110, height))
        cap = MsseCapture(tab_region)
        try:
            frame = cap.grab()
        finally:
            cap.close()
        reader = PageReader()
        reader.browser_chrome = False
        enlarged = cv2.resize(frame, (frame.shape[1] * 2, frame.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
        rows = asyncio.run(reader.read(enlarged))
        for text, (x1, y1, x2, y2) in rows:
            if _matches_forum(text, keyword):
                tx = left + (x1 + x2) // 4
                ty = top + (y1 + y2) // 4
                log.info("自动切换标签页：%s", text)
                _click_point(desktop, tx, ty)
                time.sleep(0.45)
                break
    for _ in range(8):
        cur_title = desktop.window_title(hwnd)
        if _is_board_title(cur_title):
            log.info("已定位列表标签页：%s", cur_title)
            return hwnd
        _send_combo(desktop, "CTRL", "TAB")
        time.sleep(0.25)
    for _ in range(8):
        cur_title = desktop.window_title(hwnd)
        if _matches_forum(cur_title, keyword):
            log.info("已定位目标标签页：%s", cur_title)
            return hwnd
        _send_combo(desktop, "CTRL", "TAB")
        time.sleep(0.25)
    return hwnd


def _paste_to_notepad_pp(desktop, text: str) -> bool:
    """把结果写入剪贴板，找到已打开的 Notepad++ 窗口，平滑移动鼠标过去并 Ctrl+V 粘贴。"""
    if not write_clipboard_text(text):
        return False
    found = _find_window(desktop, lambda _h, exe, _t: exe.lower() == "notepad++.exe")
    if not found:
        return False
    hwnd = found[0][0]
    user = desktop.user
    if user.IsIconic(hwnd):
        user.ShowWindow(hwnd, 9)  # SW_RESTORE
    user.SetForegroundWindow(hwnd)
    time.sleep(0.35)
    region = desktop.region(hwnd)
    if not region:
        return False
    left, top, w, h = region
    _click_point(desktop, left + w // 2, top + h // 2)
    time.sleep(0.12)
    _send_combo(desktop, "CTRL", "V")
    return True


def _read_upscaled(reader, frame):
    """对网页列表区域做 2 倍放大后再 OCR，显著降低小字号误识别。"""
    import asyncio
    h, w = frame.shape[:2]
    enlarged = cv2.resize(frame, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    rows = asyncio.run(reader.read(enlarged))
    return [(text, (x1 // 2, y1 // 2, x2 // 2, y2 // 2)) for text, (x1, y1, x2, y2) in rows]


def _wait_title_change(desktop, hwnd, old_title: str, stopped, *, timeout_s: float = 4.5) -> bool:
    deadline = time.monotonic() + timeout_s
    while not stopped.is_set() and time.monotonic() < deadline:
        if desktop.window_title(hwnd) != old_title:
            return True
        time.sleep(0.15)
    return False


def _ensure_back_to_list(desktop, hwnd, list_title: str, stopped) -> bool:
    """确认浏览器已回到列表页；若还在帖子页则补发 Alt+Left，避免把帖子正文当列表点。"""
    for _ in range(2):
        if stopped.is_set():
            return False
        if desktop.window_title(hwnd) == list_title:
            return True
        _send_combo(desktop, "ALT", "LEFT")
        deadline = time.monotonic() + 3.5
        while not stopped.is_set() and time.monotonic() < deadline:
            if desktop.window_title(hwnd) == list_title:
                time.sleep(0.35)
                return True
            time.sleep(0.15)
    return desktop.window_title(hwnd) == list_title


def _looks_like_post_page(rows) -> bool:
    """判断当前画面是不是帖子详情页（有 #0 / 楼主 / 发表回复），而非帖子列表页。"""
    for text, _ in rows:
        t = (text or "").strip()
        if t == "#0" or t.startswith("#0 ") or "楼主" in t or "发表回复" in t:
            return True
    return False


def collect_posts(cfg, desktop, hwnd, region, queue, job_id, stopped, *, reader=None, capture=None):
    """纯键鼠循环采集帖子：OCR 找标题 → 平滑移动点击进帖 → Ctrl+A/C 拿准确标题/正文 → Alt+Left 返回。"""
    from mss.exception import ScreenShotError
    from .agent.capture import MsseCapture
    from .vision.webgame_page import PageReader

    left, top, width, height = region
    if reader is None:
        reader = PageReader()
    cap = capture or MsseCapture(region)
    visited: set[str] = set()
    scroll_misses = 0
    click_misses = 0
    saved_path = ""
    titles_only = queue.snapshot().get("mode") == "titles"
    list_title = desktop.window_title(hwnd)

    def active() -> bool:
        return (not stopped.is_set()
                and desktop.user.GetForegroundWindow() == hwnd
                and desktop.region(hwnd) == region)

    try:
        while active():
            if list_title and desktop.window_title(hwnd) != list_title:
                if not _ensure_back_to_list(desktop, hwnd, list_title, stopped):
                    log.warning("未能返回列表页，停止采集以防误操作")
                    queue.finish(job_id, "未返回列表页，已安全停止", state="stopped")
                    break
            frame = cap.grab()
            rows = _read_upscaled(reader, frame)
            if _looks_like_post_page(rows):
                log.info("当前停留在帖子详情页而非列表页，尝试退回列表页")
                old_title = desktop.window_title(hwnd)
                _send_combo(desktop, "ALT", "LEFT")
                if _wait_title_change(desktop, hwnd, old_title, stopped, timeout_s=3.5):
                    list_title = desktop.window_title(hwnd)
                    time.sleep(0.4)
                    continue
                queue.finish(job_id, "当前停在帖子详情页且无法退回列表，请切到列表页后重试", state="stopped")
                break
            candidates = filter_post_candidates(rows, region, visited)
            if not candidates:
                scroll_misses += 1
                if scroll_misses > 4:
                    queue.finish(job_id, "列表页已无更多未读帖子", state="stopped")
                    break
                log.info("当前屏无未读帖子，向下翻页 (%d/4)", scroll_misses)
                _send_combo(desktop, "PAGEDOWN")
                time.sleep(0.8)
                continue

            scroll_misses = 0
            title_hint, box = candidates[0]
            visited.add(title_hint)
            cx = left + (box[0] + box[2]) // 2
            cy = top + (box[1] + box[3]) // 2
            log.info("移动鼠标并点击帖子：%s", title_hint)
            _click_point(desktop, cx, cy)

            # 优先以窗口标题变化确认已进入帖子，避免页面未加载就复制旧剪贴板
            if list_title:
                if not _wait_title_change(desktop, hwnd, list_title, stopped, timeout_s=4.5):
                    click_misses += 1
                    log.info("点击后页面未跳转，跳过：%s", title_hint)
                    if click_misses >= 2:
                        log.warning("连续 %d 次点击未跳转，当前可能不在帖子列表页，停止采集", click_misses)
                        queue.finish(job_id, "连续点击未跳转，请确认当前在帖子列表页", state="stopped")
                        break
                    continue
                click_misses = 0
                time.sleep(0.55)
            else:
                entered = _wait_frame_change(cap, frame, stopped, timeout_s=4.5)
                if entered is None:
                    continue
            if not active():
                continue

            # 清空旧剪贴板后再全选复制，防止读到上一篇残留内容
            write_clipboard_text("")
            _click_point(desktop, left + width // 2, top + int(height * 0.45))
            time.sleep(0.15)
            _send_combo(desktop, "CTRL", "A")
            time.sleep(0.12)
            _send_combo(desktop, "CTRL", "C")
            time.sleep(0.25)
            raw = read_clipboard_text()
            extracted = extract_first_post(raw, cfg=cfg)
            if extracted:
                post_title, body, source = extracted
                visited.add(post_title)
                res = queue.add_post(job_id, title=post_title, body="" if titles_only else body)
                saved_path = res.get("path") or saved_path
                log.info("已采集 [%s]：%s", source, post_title)
                if res.get("done"):
                    snap = queue.snapshot()
                    if titles_only:
                        text_out = "\n".join(f"{i}. {p['title']}" for i, p in enumerate(snap["posts"], 1)) + "\n"
                        if _paste_to_notepad_pp(desktop, text_out):
                            queue.finish(job_id, "已粘贴到 Notepad++", state="done")
                            break
                    try:
                        open_editor(saved_path)
                        queue.finish(job_id, "已保存并启动 Notepad++", state="done")
                    except OSError:
                        queue.finish(job_id, "已保存（未启动 Notepad++）", state="done")
                    break
            else:
                log.info("未能从当前页提取首楼，跳过：%s", title_hint)

            if not active():
                break
            if list_title:
                if not _ensure_back_to_list(desktop, hwnd, list_title, stopped):
                    log.warning("未能返回列表页，停止采集以防误操作")
                    queue.finish(job_id, "未返回列表页，已安全停止", state="stopped")
                    break
            else:
                _send_combo(desktop, "ALT", "LEFT")
                time.sleep(0.8)
    except ScreenShotError:
        if stopped.is_set():
            log.info("采集已停止")
        else:
            log.warning("屏幕截图中断（可能切屏或锁屏），采集已停止")
            queue.finish(job_id, "屏幕截图中断，已停止", state="stopped")
    except Exception:
        log.exception("纯键鼠采集异常停止")
        queue.finish(job_id, "采集异常停止", state="stopped")
    finally:
        if capture is None:
            cap.close()
