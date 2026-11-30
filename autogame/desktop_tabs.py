"""Chrome 标签页清单：先看已经开着的，再决定要不要新开。

以前 `find_tab` 只拿窗口标题和地址栏硬碰，遇到 NodeSeek 这种把页面标题
写成「情报版块」的站点就会判定"没有这个标签"，然后老老实实开一个新标签 ——
用户看着就是"明明开着，它又开了一个"。

现在走 UI Automation 的标签栏：一次拿到全部标签的名字和顺序，按名字或
网址匹配，用 `SelectionItemPattern` 精确切过去，不靠 Ctrl+Tab 盲轮询。
匹配不到时把原来的标签放回去，不把用户的浏览器翻乱。
"""
from __future__ import annotations

import atexit
import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from .desktop_collector import _find_window
from .desktop_trace import trace

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/chrome_tabs.ps1"
LINKS_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/read_chrome_links.ps1"


def _decode(raw: bytes) -> str:
    """PowerShell 重定向输出不一定是 UTF-8。

    Windows PowerShell 5.1 在管道里常按系统代码页（中文机器是 GBK）输出，
    严格用 utf-8 解码会抛异常 —— 以前 NodeSeek 的中文标题就是这么丢的，
    表现为"读不到页面链接"，然后误判成"标签页不存在"。
    """
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", "replace")


def powershell_json(script: Path, *args, timeout: float = 20.0) -> dict:
    """跑一个输出 JSON 的 PowerShell 脚本，按实际编码解码。"""
    command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script)]
    command += [str(a) for a in args]
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise subprocess.CalledProcessError(result.returncode, command)
        doc = json.loads(_decode(result.stdout or b"") or "{}")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        trace("uia_error", f"{getattr(script, 'name', script)} 读取失败（{type(exc).__name__}）")
        return {}
    return doc if isinstance(doc, dict) else {}


class ChromeFeedReader:
    """Keep the UI Automation runtime loaded while reading successive viewports."""

    def __init__(self):
        self._start()

    def _start(self):
        self.process = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(LINKS_SCRIPT), "-Stream"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.responses = queue.Queue()
        self.last_error = False
        self.reader = threading.Thread(target=self._read_responses, daemon=True)
        self.reader.start()

    def _read_responses(self):
        for line in self.process.stdout:
            self.responses.put(line)
        self.responses.put(b"")

    def read(self, hwnd: int, *, full: bool = False, light: bool = False) -> dict:
        try:
            if self.process.stdin.closed:
                self._start()
            if full:
                cmd = f"FULL {int(hwnd)}\n"
                timeout = 8
            elif light:
                cmd = f"LIGHT {int(hwnd)}\n"
                timeout = 5
            else:
                cmd = f"{int(hwnd)}\n"
                timeout = 5
            self.process.stdin.write(cmd.encode("ascii"))
            self.process.stdin.flush()
            line = self.responses.get(timeout=timeout)
            if not line:
                raise BrokenPipeError
            doc = json.loads(_decode(line))
        except (OSError, ValueError, queue.Empty) as exc:
            trace("uia_error", f"连续页面读取失败（{type(exc).__name__}），下次重新启动")
            self.last_error = True
            self.close()
            return {}
        self.last_error = False
        return doc if isinstance(doc, dict) else {}

    def read_light(self, hwnd: int) -> dict:
        return self.read(hwnd, light=True)

    def read_full(self, hwnd: int) -> dict:
        return self.read(hwnd, full=True)

    def close(self):
        if self.process.stdin.closed:
            return
        try:
            self.process.stdin.close()
        except OSError:
            pass
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        self.reader.join(timeout=1)
        self.process.stdout.close()


_ORIG_POWERSHELL_JSON = powershell_json


class ChromeTabReader:
    """Persistent streaming Chrome tab-strip reader (`chrome_tabs.ps1 -Stream`).

    Keeps PowerShell + .NET UIAutomationClient warm across steps, cutting Chrome tab
    inventory from ~2.7-3.4s cold spawn down to ~0.05-0.12s.
    """

    def __init__(self, script_path: Path | None = None) -> None:
        self.script_path = script_path or SCRIPT
        self._proc: subprocess.Popen | None = None
        self._responses: queue.Queue[bytes] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._lock = threading.Lock()
        self.last_error = False

    def _ensure_started(self) -> bool:
        if not self.script_path.exists():
            return False
        if self._proc is not None and self._proc.poll() is None and self._proc.stdin and not self._proc.stdin.closed:
            return True
        self.close()
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._proc = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(self.script_path), "-Stream"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            self._responses = queue.Queue()
            proc = self._proc

            def _pump() -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._responses.put(line)
                self._responses.put(b"")

            self._reader = threading.Thread(target=_pump, daemon=True)
            self._reader.start()
            return True
        except OSError:
            self._proc = None
            return False

    def read(self, hwnd: int, *, timeout: float = 6.0) -> dict:
        with self._lock:
            if not self._ensure_started():
                self.last_error = True
                return {}
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(f"LIST {int(hwnd)}\n".encode("ascii"))
                self._proc.stdin.flush()
                line = self._responses.get(timeout=timeout)
                if not line:
                    raise BrokenPipeError("chrome tab stream closed")
                doc = json.loads(_decode(line) or "{}")
            except (OSError, ValueError, queue.Empty):
                self.last_error = True
                self.close()
                return {}
        if not isinstance(doc, dict) or doc.get("error"):
            self.last_error = True
            return {}
        self.last_error = False
        return doc

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        try:
            if proc.stdout and not proc.stdout.closed:
                proc.stdout.close()
        except OSError:
            pass


_TAB_READER_LOCK = threading.Lock()
_SHARED_TAB_READER: ChromeTabReader | None = None


def _get_tab_reader() -> ChromeTabReader:
    global _SHARED_TAB_READER
    with _TAB_READER_LOCK:
        if _SHARED_TAB_READER is None:
            _SHARED_TAB_READER = ChromeTabReader()
            atexit.register(_SHARED_TAB_READER.close)
        return _SHARED_TAB_READER


def keyword_of(value) -> str:
    """把用户/模型给的"站点"整理成能匹配标签页的关键词。

    `https://www.nodeseek.com/categories/info`、`nodeseek.com`、`NodeSeek`
    都应该落到 `nodeseek`；中文栏目名（「情报」）原样保留。
    """
    raw = str(value or "").strip()
    if not raw:
        return ""
    if "://" not in raw and "/" not in raw and " " not in raw and "." in raw:
        raw = "https://" + raw
    if "://" in raw:
        host = (urlsplit(raw).hostname or "").removeprefix("www.")
        if not host:
            return ""
        return host.split(".")[0].casefold()
    return raw.casefold()


def _host(url) -> str:
    return (urlsplit(str(url or "")).hostname or "").removeprefix("www.")


def inventory(hwnd: int, *, match: str = "", match_url: str = "", timeout: float = 20.0) -> dict:
    """列出一个 Chrome 窗口的标签页；给了 match/match_url 时顺带切过去。"""
    if not match and not match_url and powershell_json is _ORIG_POWERSHELL_JSON:
        doc = _get_tab_reader().read(hwnd, timeout=min(timeout, 8.0))
        if doc:
            return doc
    args = [str(int(hwnd))]
    if match:
        args += ["-Match", match]
    if match_url:
        args += ["-MatchUrl", match_url]
    return powershell_json(SCRIPT, *args, timeout=timeout)


def _candidates(key: str):
    """匹配用的关键词。中文栏目名常被写成「情报板块」而页面是「情报版块」，
    差一个字就找不到；退一步用前两个字再试一次。"""
    yield key
    if len(key) > 2 and any("\u4e00" <= ch <= "\u9fff" for ch in key):
        yield key[:2]


def describe(doc: dict, limit: int = 12) -> str:
    """把标签页清单压成一行，给日志看。"""
    tabs = doc.get("tabs") or []
    names = [str(t.get("name") or "?") for t in tabs[:limit]]
    more = "…" if len(tabs) > limit else ""
    return "／".join(names) + more


def _bring_forward(desktop, hwnd: int) -> bool:
    user = desktop.user
    try:
        if user.IsIconic(hwnd):
            user.ShowWindow(hwnd, 9)
        user.SetForegroundWindow(hwnd)
    except Exception:  # noqa: BLE001
        return False
    time.sleep(0.2)
    return user.GetForegroundWindow() == hwnd


def _windows(desktop):
    try:
        return _find_window(desktop, lambda _h, exe, _t: exe.casefold() == "chrome.exe")
    except Exception:  # noqa: BLE001  桌面对象不完整（测试替身）时当作没有窗口
        return []


def find(desktop, keyword, stopped) -> tuple[str, dict]:
    """在所有 Chrome 窗口里找标签页；找到了就切过去，找不到说清看过哪些。

    返回 ``(给人看的一句话, {"url": ..., "name": ...})``；第二个元素没命中时为空。
    """
    key = keyword_of(keyword)
    if not key:
        return 'find_tab 需要 keyword（例如 keyword="nodeseek" 或 "情报"），本次未执行', {}
    windows = _windows(desktop)
    if not windows:
        return "没有找到 Chrome 窗口；可用 open_site 打开目标网站", {}

    notes = []
    for hwnd, _, win_title in windows:
        if stopped.is_set():
            return "已停止", {}
        if not _bring_forward(desktop, hwnd):
            notes.append(f"「{win_title}」没能切到前台")
            continue
        doc = {}
        matched = {}
        for candidate in _candidates(key):
            doc = inventory(hwnd, match=candidate, match_url=candidate)
            matched = doc.get("matched") or {}
            if matched:
                break
        if not doc:
            notes.append(f"「{win_title}」读不到标签页")
            continue
        names = describe(doc)
        trace("tabs", f"Chrome「{win_title}」共 {len(doc.get('tabs') or [])} 个标签：{names}",
              keyword=key, matched=matched or None)
        if not matched:
            notes.append(f"「{win_title}」的 {len(doc.get('tabs') or [])} 个标签里没有匹配「{key}」的")
            continue
        index = int(matched.get("index") or 0)
        was = doc.get("selectedIndex")
        where = f"第 {index + 1} 个标签「{matched.get('name')}」"
        url = str(matched.get("url") or "")
        info = {"url": url, "name": matched.get("name")}
        if was == index:
            return f"当前就停在已有标签页{where}（{url}），没有新开标签", info
        return f"已切到已有标签页{where}（{url}），没有新开标签", info
    return ("Chrome 里没有匹配「" + key + "」的标签页：" + "；".join(notes)
            + "。可用 open_site(url) 打开目标站点"), {}


def focus_site(desktop, url) -> tuple[str, dict]:
    """站点已经开着时切过去，返回说明；确实没开返回空串。

    `open_site` 先问这一句，就不会出现"已经开着还新开一个"。
    只对"同一页"复用它：站点开着但停在别的栏目时，仍然按用户给的地址打开。
    """
    host = _host(url)
    if not host:
        return "", {}
    key = host.split(".")[0].casefold()
    for hwnd, _, win_title in _windows(desktop):
        if not _bring_forward(desktop, hwnd):
            continue
        doc = inventory(hwnd, match=key, match_url=host)
        matched = doc.get("matched") or {}
        if not matched:
            continue
        have = urlsplit(str(matched.get("url") or ""))
        wanted = urlsplit(str(url))
        if (have.scheme, have.netloc.lower(), have.path or "/", have.query, have.fragment) != (
                wanted.scheme, wanted.netloc.lower(), wanted.path or "/", wanted.query, wanted.fragment):
            continue
        index = int(matched.get("index") or 0)
        note = (f"Chrome 已经开着这一页 {matched.get('url') or host}（第 {index + 1} 个标签"
                f"「{matched.get('name')}」），已切过去，没有新开标签")
        trace("open_site", note, host=host, url=matched.get("url"))
        return note, {"url": matched.get("url"), "name": matched.get("name")}
    return "", {}
