"""屏幕角上的状态框：F8 之后，你得看得见它到底在不在跑。

## 为什么需要它

按 F8 之后浏览器全屏，控制台被压在后面。这时"它到底跑起来了没有、是不是已经
停了、现在第几局"全靠猜 —— 而猜错的代价是：以为在跑，其实早就停了；或者以为
停了，其实它还在按你的键鼠。

所以放一个**永远在最上层、点得穿、不抢焦点、不被截进画面**的小窗：

- 最上层：全屏浏览器也压不住它
- 点得穿（`WS_EX_TRANSPARENT` + `WS_EX_LAYERED`）：它挡不住你点游戏
- 不抢焦点（`WS_EX_NOACTIVATE` + `WS_EX_TOOLWINDOW`）：不进 Alt-Tab，不会把
  浏览器挤到后面
- 不被截进画面（`SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`）：这点最要紧 ——
  否则它会被 `mss` 一起截进去，变成画面里的一个假 UI，直接影响检测

## 状态

    idle     待机 · F8 开始
    running  运行中 · 分辨率 / 帧率 / 已完成几局
    stopped  已停止 · F8 重开
    error    出错 · 原因（例如"前台不是浏览器"）

窗口只在**状态变化**时重画，静止时零开销；所有更新走队列，Tk 只在自己的线程里
被碰 —— 从决策线程直接改控件是 tkinter 最容易炸的地方。
"""

from __future__ import annotations

import ctypes
import gc
import logging
import queue
import sys
import threading
from typing import Any

try:  # 非 Windows 上 ctypes.wintypes 根本导不进来
    from ctypes import wintypes
except Exception:  # noqa: BLE001
    wintypes = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

#: 状态 → (文字, 颜色)
STATES: dict[str, tuple[str, str]] = {
    "idle": ("待机", "#9aa0a6"),
    "running": ("运行中", "#3ddc84"),
    "paused": ("已暂停", "#f5c542"),
    "stopped": ("已停止", "#ff6b6b"),
    "error": ("出错", "#ff6b6b"),
}

#: 队列里的退出哨兵。**不要**从别的线程调 `root.destroy()` —— tkinter 的窗口
#: 对象不是线程安全的，跨线程销毁会让进程直接 access violation 崩掉（不是 Python
#: 异常，抓不住，pytest 一起陪葬）。只放哨兵，让窗口线程自己收尾。
_QUIT = object()

_BG = "#14161a"
_FG = "#e8eaed"
_DIM = "#9aa0a6"
_PAD = 10
_MIN_W = 180
_MAX_W = 420

#: 窗口扩展样式
_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x8
_WS_EX_TRANSPARENT = 0x20
_WS_EX_TOOLWINDOW = 0x80
_WS_EX_LAYERED = 0x80000
_WS_EX_NOACTIVATE = 0x8000000
#: 不被截屏/录屏 API 抓到（Win10 2004+）。拿不到就退化成"会被截进画面"，
#: 所以调用失败要吼一声，别让人以为它天然隐形。
_WDA_EXCLUDEFROMCAPTURE = 0x11
#: SetWindowPos
_HWND_TOPMOST = -1
_SWP_NOSIZE = 0x1
_SWP_NOMOVE = 0x2
_SWP_NOACTIVATE = 0x10


def available() -> bool:
    """这台机器能不能显示悬浮框（Windows + tkinter）。"""
    return why_unavailable() is None


def why_unavailable() -> str | None:
    """不能显示的原因，能显示时返回 None。失败要能说出理由 ——
    "没有那个框"如果只能靠猜，就变成了最费时间的那类问题。"""
    if sys.platform != "win32":
        return f"不是 Windows（{sys.platform}）"
    try:
        import tkinter  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return f"这个 Python 没有 tkinter（{exc}）"
    return None


class Overlay:
    """一个常驻的小状态窗。`set()` 可以在任意线程调。"""

    def __init__(self, *, corner: str = "top-right", alpha: float = 0.88,
                 width: int = 210) -> None:
        self.corner = corner if corner in (
            "top-right", "top-left", "bottom-right", "bottom-left") else "top-right"
        self.alpha = float(alpha)
        self.width = int(width)
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._root: Any = None
        self._hwnd: int = 0
        self._shown: tuple[str, str, str] | None = None
        self._ready = threading.Event()
        self._dot = self._title = self._detail = None
        self._fonts: tuple[Any, Any] | None = None
        self._where = ""

    # ---------------- 对外 ----------------

    def start(self) -> bool:
        """起线程建窗。失败只记日志、返回 False —— 悬浮框坏了不该拖死游戏。"""
        if not available():
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        # 上一轮可能留下哨兵或旧状态：清干净，否则新窗口一起来就自杀。
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._shown = None
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="overlay", daemon=True)
        self._thread.start()
        self._ready.wait(3.0)
        return self._thread.is_alive()

    def set(self, kind: str, text: str = "", detail: str = "") -> None:
        """更新状态。重复的内容会被丢掉（只在真变化时重画）。"""
        thread = self._thread
        if thread is None or not thread.is_alive():
            # 窗口线程已经没了（没起来或已经关掉）：别往队列里堆，
            # 每半秒一次会慢慢涨内存。
            return
        self._q.put((str(kind), str(text), str(detail)))

    def stop(self) -> None:
        """请窗口线程退出。**只**往队列里放哨兵，收尾全在它自己线程里做。"""
        thread = self._thread
        if thread is None:
            return
        self._q.put(_QUIT)
        thread.join(2.0)
        if thread.is_alive():
            # 卡住的是 daemon 线程，进程照样能退；这里只记一笔，不硬杀。
            log.warning("悬浮框没能按时退出（不影响游戏）")
        self._thread = None

    # ---------------- 窗口线程 ----------------

    def _run(self) -> None:
        root = None
        try:
            import tkinter as tk
            from tkinter import font as tkfont

            self._dpi()
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.SetForegroundWindow.argtypes = [wintypes.HWND]
            user32.SetForegroundWindow.restype = wintypes.BOOL
            prev = user32.GetForegroundWindow()   # 建窗前的前台，稍后还给它

            root = tk.Tk()
            self._root = root
            root.overrideredirect(True)
            root.attributes("-alpha", self.alpha)
            root.configure(bg=_BG)

            ui = tkfont.Font(family="Microsoft YaHei UI", size=10)
            small = tkfont.Font(family="Microsoft YaHei UI", size=9)
            top = tk.Frame(root, bg=_BG)
            top.pack(fill="x", padx=_PAD, pady=(6, 0))
            self._dot = tk.Label(top, text="●", fg=STATES["idle"][1], bg=_BG, font=ui)
            self._dot.pack(side="left")
            self._title = tk.Label(top, text="待机", fg=_FG, bg=_BG, font=ui)
            self._title.pack(side="left", padx=(4, 0))
            self._detail = tk.Label(root, text="F8 开始 · F9 急停", fg=_DIM, bg=_BG,
                                    font=small, anchor="w", justify="left")
            self._detail.pack(fill="x", padx=_PAD, pady=(0, 6))
            self._fonts = (ui, small)

            self._place(root, self.width, 52)
            # 先让窗口真正显示出来，再取句柄上样式：顺序反了，样式会落在
            # 一个马上被替换掉的旧句柄上（看着成功，其实没生效）。
            root.update_idletasks()
            root.update()
            self._hwnd = self._style(root)
            # 建窗时 Tk 会把窗口显示出来，顺手把前台也抢走了。不还回去的话，
            # 用户紧接着按 F8，程序看到的前台就是这个框自己（python.exe），
            # 会被判成"前台不是浏览器"直接拒掉 —— 表现是"按了 F8 没反应"。
            self._give_back_foreground(prev, self._hwnd)
            log.info("状态框 %s，hwnd=%s", self._where, self._hwnd)
            root.after(100, self._pump)
            self._ready.set()
            root.mainloop()          # 只有 _pump 收到哨兵才会返回
        except Exception:  # noqa: BLE001
            log.exception("悬浮框启动失败（不影响游戏）")
            self._ready.set()
        finally:
            # 收尾必须在这个线程里做：destroy / 字体对象都绑在线程上。
            self._root = None
            if root is not None:
                try:
                    root.destroy()
                except Exception:  # noqa: BLE001
                    pass
            # Tcl 解释器如果在**别的**线程被回收，会直接以
            # "Tcl_AsyncDelete: async handler deleted by the wrong thread"
            # 崩掉进程（不是 Python 异常，抓不住）。所以这里先把还握着 root 的
            # 控件/字体引用断掉，再在本线程强制回收一次，别留给主线程的 GC。
            self._dot = self._title = self._detail = None
            self._fonts = None
            root = None
            gc.collect()
            try:
                if self._hwnd:
                    ctypes.windll.user32.SetWindowDisplayAffinity(self._hwnd, 0)
            except Exception:  # noqa: BLE001
                pass
            self._hwnd = 0

    def _dpi(self) -> None:
        """按物理像素算坐标：不设这个，缩放 125% 时窗会偏、字会糊。

        `argtypes` 不能省：`DPI_AWARENESS_CONTEXT` 是句柄，`-4` 不声明类型时会被
        当成 32 位整数，64 位下变成 0x00000000FFFFFFFC —— 一个不存在的上下文，
        调用直接失败，线程留在"DPI 不感知"，于是 2560 宽的屏报成 2048（被 1.25
        除过），窗口还会被系统拉伸得发虚。
        """
        try:
            user32 = ctypes.windll.user32
            user32.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
            user32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
            if not user32.SetThreadDpiAwarenessContext(wintypes.HANDLE(-4)):
                log.warning("状态框线程设不了 DPI 感知，坐标可能偏、字会糊")
        except Exception:  # noqa: BLE001
            log.warning("状态框设置 DPI 感知失败", exc_info=True)

    def _style(self, root: Any) -> int:
        """点穿、不进 Alt-Tab、不抢焦点、不被截进画面。返回真实顶层 HWND。

        **必须在窗口已经显示之后调**：Tk 首次映射时会重建顶层窗口，映射前拿到的
        句柄随后就失效，样式会设在一个废弃窗口上 —— 表现是"看着设了，其实全没
        生效"，而且不报错。
        """
        user32 = ctypes.windll.user32
        user32.GetAncestor.restype = ctypes.c_void_p
        hwnd = int(user32.GetAncestor(root.winfo_id(), 2) or root.winfo_id())
        style = user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
        user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, style | _WS_EX_TOPMOST
                              | _WS_EX_TRANSPARENT | _WS_EX_TOOLWINDOW
                              | _WS_EX_LAYERED | _WS_EX_NOACTIVATE)
        # WS_EX_TOPMOST 靠 SetWindowLong 设不上（系统只认 SetWindowPos）。
        # 不补这一下，全屏浏览器会把它压在后面 —— 那这个框就白做了。
        # 注意 argtypes 不能省：HWND_TOPMOST 是 -1，不声明参数类型时 64 位下
        # 会被零扩展成 0xFFFFFFFF，变成一个不存在的窗口句柄，调用直接失败。
        user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        wintypes.UINT]
        user32.SetWindowPos.restype = wintypes.BOOL
        if not user32.SetWindowPos(wintypes.HWND(hwnd), wintypes.HWND(_HWND_TOPMOST),
                                   0, 0, 0, 0,
                                   _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE):
            log.warning("悬浮框无法置顶，可能被全屏浏览器挡住")
        try:
            if not user32.SetWindowDisplayAffinity(hwnd, _WDA_EXCLUDEFROMCAPTURE):
                log.warning("悬浮框无法排除出画面采集：它可能被截进游戏画面"
                            "（Windows 10 2004 以下不支持）")
        except Exception:  # noqa: BLE001
            log.warning("悬浮框设置采集排除失败", exc_info=True)
        return hwnd

    def _screen_size(self, root: Any) -> tuple[int, int]:
        """屏幕尺寸。Tk 报的在混合 DPI 下不一定准，系统这个更可靠。"""
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        try:
            sys_w = ctypes.windll.user32.GetSystemMetrics(0)
            sys_h = ctypes.windll.user32.GetSystemMetrics(1)
            if sys_w > 0 and sys_h > 0:
                sw, sh = sys_w, sys_h
        except Exception:  # noqa: BLE001
            pass
        return sw, sh

    def _give_back_foreground(self, prev: int, hwnd: int) -> None:
        """如果建窗把前台抢走了，还回原来那个窗口。

        只在自己**确实抢到了**前台时才还 —— 别的进程正用着前台就不该动它。
        """
        try:
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.SetForegroundWindow.argtypes = [wintypes.HWND]
            if not prev or int(user32.GetForegroundWindow() or 0) != int(hwnd):
                return
            user32.SetForegroundWindow(wintypes.HWND(prev))
        except Exception:  # noqa: BLE001
            log.warning("状态框没能把前台还回去", exc_info=True)

    def _place(self, root: Any, w: int, h: int) -> None:
        """贴到指定角。**必须夹回屏幕内** —— 尺寸算错时窗口会跑到屏幕外，
        表现就是"根本没有这个框"，而且没有任何报错。"""
        sw, sh = self._screen_size(root)
        m = 16
        x = sw - w - m if self.corner.endswith("right") else m
        y = sh - h - m if self.corner.startswith("bottom") else m
        x = max(0, min(x, max(0, sw - w)))
        y = max(0, min(y, max(0, sh - h)))
        self._where = f"{w}x{h}+{x}+{y}（屏幕 {sw}x{sh}）"
        root.geometry(f"{w}x{h}+{x}+{y}")

    def _pump(self) -> None:
        """每 100ms 取一次队列。Tk 控件只在**这个**线程里被改。"""
        quit_now = False
        try:
            while True:
                item = self._q.get_nowait()
                if item is _QUIT:
                    quit_now = True
                    break
                self._apply(*item)
        except queue.Empty:
            pass
        except Exception:  # noqa: BLE001
            log.exception("悬浮框刷新失败")
        if quit_now:
            # 退出 mainloop，剩下的 destroy 由 _run 的 finally 在本线程做。
            try:
                if self._root is not None:
                    self._root.quit()
            except Exception:  # noqa: BLE001
                pass
            return
        if self._root is not None:
            self._root.after(100, self._pump)

    def _apply(self, kind: str, text: str, detail: str) -> None:
        if self._root is None or self._fonts is None or (kind, text, detail) == self._shown:
            return
        self._shown = (kind, text, detail)
        label, color = STATES.get(kind, (kind or "?", _FG))
        ui, small = self._fonts
        inner = _MAX_W - _PAD * 2 - 8
        # 按字体实测宽度截断：宁可显示"…"，也不要半截字 —— 半截字会让人
        # 以为状态框坏了，或者把关键信息（第几局 / 出错原因）读错。
        title = _fit(ui, label if not text else f"{label} · {text}", inner)
        line = _fit(small, detail or "F8 开始 · F9 急停", inner)
        self._dot.configure(fg=color)
        self._title.configure(text=title)
        self._detail.configure(text=line)
        want = max(ui.measure(title), small.measure(line)) + _PAD * 2 + 8
        self._place(self._root, max(_MIN_W, min(_MAX_W, want)), 52)


def _fit(font: Any, text: str, limit: int) -> str:
    """把文字裁到 `limit` 像素内，末尾补省略号。"""
    if font.measure(text) <= limit:
        return text
    cut = text
    while cut and font.measure(cut + "…") > limit:
        cut = cut[:-1]
    return cut + "…"
