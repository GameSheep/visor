"""看得见的鼠标轨迹。

自动化在后台按坐标点东西，屏幕上只有"东西突然被点了"的结果。想确认它到底
走到哪、有没有点偏，最直接的办法是把轨迹画出来：一条会淡出的点线，加一个
点击时的圆环和动作标签。

三个硬要求，缺一个就不能用：

- **点得穿**（`WS_EX_TRANSPARENT`）：轨迹不能挡住它自己要点的东西。
- **不抢焦点**（`WS_EX_NOACTIVATE`）：抢了前台，桌面智能体的"前台窗口没变"
  检查会立刻判失败。
- **不被截进画面**（`WDA_EXCLUDEFROMCAPTURE`）：否则下一帧 OCR 会把红点当成
  页面元素。这条拿不到就宁可不开轨迹 —— 看不见比看错强。
"""
from __future__ import annotations

import ctypes
import gc
import logging
import os
import queue
import sys
import threading
import time
from typing import Any

try:
    from ctypes import wintypes
except Exception:  # noqa: BLE001
    wintypes = None  # type: ignore[assignment]

log = logging.getLogger("webgame")

KEY = "#0b0c0e"          # 透明色键：这个颜色会被系统抠掉
DOT = "#ff4d4f"          # 新点
DOT_OLD = "#ffb020"      # 旧点
RING = "#ff4d4f"
TAG_BG = "#1f2329"
TAG_FG = "#ffffff"

_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x8
_WS_EX_TRANSPARENT = 0x20
_WS_EX_TOOLWINDOW = 0x80
_WS_EX_LAYERED = 0x80000
_WS_EX_NOACTIVATE = 0x8000000
_WDA_EXCLUDEFROMCAPTURE = 0x11
_HWND_TOPMOST = -1
_SWP_NOACTIVATE = 0x10

_QUIT = object()


def enabled() -> bool:
    if os.environ.get("AUTOGAME_TRAIL", "1").strip() in ("0", "false", "False"):
        return False
    return sys.platform == "win32"


class CursorTrail:
    """把鼠标位置画在全屏透明层上。`point()` 可以在任何线程调。"""

    def __init__(self, *, ttl: float = 2.4, max_points: int = 120) -> None:
        self.ttl = float(ttl)
        self.max_points = int(max_points)
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._root: Any = None
        self._canvas: Any = None
        self._hwnd = 0
        self._ready = threading.Event()
        self._dots: list[tuple[int, float]] = []
        self._tags: list[tuple[int, int, float]] = []
        self._origin = (0, 0)
        self._last_point: tuple[int, int] | None = None
        self._why = ""

    # ---------------- 对外 ----------------

    @property
    def why(self) -> str:
        """没开起来的原因，能开时是空串。"""
        return self._why

    def start(self) -> bool:
        if not enabled():
            self._why = "轨迹已关闭（非 Windows 或 AUTOGAME_TRAIL=0）"
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        try:
            import tkinter  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            self._why = f"没有 tkinter（{exc}）"
            log.warning("鼠标轨迹不可用：%s", self._why)
            return False
        self._thread = threading.Thread(target=self._run, name="cursor-trail", daemon=True)
        self._thread.start()
        self._ready.wait(2.5)
        if not self._thread.is_alive() or self._why:
            log.info("鼠标轨迹未启用：%s", self._why or "窗口没起来")
            return False
        return True

    def point(self, x, y) -> None:
        if self._thread is None or not self._thread.is_alive():
            return
        self._q.put(("p", int(x), int(y), time.monotonic(), ""))

    def click(self, x, y, label: str = "") -> None:
        if self._thread is None or not self._thread.is_alive():
            return
        self._q.put(("c", int(x), int(y), time.monotonic(), str(label or "")))

    def stop(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._q.put(_QUIT)
        thread.join(2.0)
        self._thread = None

    # ---------------- 窗口线程 ----------------

    def _run(self) -> None:
        root = None
        try:
            import tkinter as tk

            self._dpi()
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.SetForegroundWindow.argtypes = [wintypes.HWND]
            prev = user32.GetForegroundWindow()

            vx = user32.GetSystemMetrics(76)          # SM_XVIRTUALSCREEN
            vy = user32.GetSystemMetrics(77)
            vw = user32.GetSystemMetrics(78) or user32.GetSystemMetrics(0)
            vh = user32.GetSystemMetrics(79) or user32.GetSystemMetrics(1)
            self._origin = (vx, vy)

            root = tk.Tk()
            self._root = root
            root.overrideredirect(True)
            root.configure(bg=KEY)
            root.attributes("-topmost", True)
            try:
                root.attributes("-transparentcolor", KEY)
            except Exception:  # noqa: BLE001
                self._why = "这个 Tk 不支持透明色键"
                self._ready.set()
                return
            root.geometry(f"{vw}x{vh}+0+0")
            canvas = tk.Canvas(root, bg=KEY, highlightthickness=0, bd=0)
            canvas.pack(fill="both", expand=True)
            self._canvas = canvas
            root.update_idletasks()
            root.update()
            self._hwnd = self._style(root, (vx, vy, vw, vh))
            if not self._hwnd:
                self._why = "无法把自己排除出屏幕采集"
                self._ready.set()
                return
            self._give_back_foreground(prev, self._hwnd)
            self._ready.set()
            root.after(40, self._pump)
            root.mainloop()
        except Exception as exc:  # noqa: BLE001
            self._why = f"轨迹窗口启动失败（{type(exc).__name__}）"
            log.warning("鼠标轨迹启动失败", exc_info=True)
            self._ready.set()
        finally:
            self._root = None
            self._canvas = None
            if root is not None:
                try:
                    root.destroy()
                except Exception:  # noqa: BLE001
                    pass
            root = None
            gc.collect()
            try:
                if self._hwnd:
                    ctypes.windll.user32.SetWindowDisplayAffinity(self._hwnd, 0)
            except Exception:  # noqa: BLE001
                pass
            self._hwnd = 0

    def _dpi(self) -> None:
        try:
            user32 = ctypes.windll.user32
            user32.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
            user32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
            user32.SetThreadDpiAwarenessContext(wintypes.HANDLE(-4))
        except Exception:  # noqa: BLE001
            log.warning("轨迹线程设不了 DPI 感知，坐标可能偏")

    def _style(self, root: Any, bounds: tuple[int, int, int, int]) -> int:
        user32 = ctypes.windll.user32
        user32.GetAncestor.restype = ctypes.c_void_p
        hwnd = int(user32.GetAncestor(root.winfo_id(), 2) or root.winfo_id())
        style = user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
        user32.SetWindowLongW(hwnd, _GWL_EXSTYLE,
                              style | _WS_EX_TOPMOST | _WS_EX_TRANSPARENT
                              | _WS_EX_TOOLWINDOW | _WS_EX_LAYERED | _WS_EX_NOACTIVATE)
        user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        wintypes.UINT]
        user32.SetWindowPos.restype = wintypes.BOOL
        if not user32.SetWindowPos(wintypes.HWND(hwnd), wintypes.HWND(_HWND_TOPMOST),
                                   *bounds, _SWP_NOACTIVATE):
            return 0
        try:
            if not user32.SetWindowDisplayAffinity(hwnd, _WDA_EXCLUDEFROMCAPTURE):
                log.warning("轨迹窗口无法排除出采集，已放弃显示")
                return 0
        except Exception:  # noqa: BLE001
            log.warning("轨迹窗口设置采集排除失败", exc_info=True)
            return 0
        return hwnd

    def _give_back_foreground(self, prev: int, hwnd: int) -> None:
        try:
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.SetForegroundWindow.argtypes = [wintypes.HWND]
            if prev and int(user32.GetForegroundWindow() or 0) == int(hwnd):
                user32.SetForegroundWindow(wintypes.HWND(prev))
        except Exception:  # noqa: BLE001
            pass

    # ---------------- 绘制 ----------------

    def _at(self, x: int, y: int) -> tuple[int, int]:
        return x - self._origin[0], y - self._origin[1]

    def _draw_point(self, x: int, y: int) -> None:
        canvas = self._canvas
        if canvas is None or (x, y) == self._last_point:
            return
        self._last_point = (x, y)
        cx, cy = self._at(x, y)
        item = canvas.create_oval(cx - 3, cy - 3, cx + 3, cy + 3,
                                  fill=DOT, outline="")
        self._dots.append((item, time.monotonic()))
        # 旧的转成暖色，让方向看得出来（红 → 橙 是时间顺序）。
        if len(self._dots) > 6:
            aged = self._dots[-6][0]
            try:
                canvas.itemconfigure(aged, fill=DOT_OLD)
            except Exception:  # noqa: BLE001
                pass
        while len(self._dots) > self.max_points:
            item, _ = self._dots.pop(0)
            try:
                canvas.delete(item)
            except Exception:  # noqa: BLE001
                pass

    def _draw_click(self, x: int, y: int, label: str) -> None:
        canvas = self._canvas
        if canvas is None:
            return
        cx, cy = self._at(x, y)
        ring = canvas.create_oval(cx - 8, cy - 8, cx + 8, cy + 8,
                                  outline=RING, width=2)
        steps = [(8, 14), (14, 20), (20, 16)]
        for index, radius in enumerate((8, 14, 20)):
            canvas.after(index * 90, lambda r=radius: self._resize_ring(ring, cx, cy, r))
        canvas.after(500, lambda: self._safe_delete(ring))
        if label:
            text_id = canvas.create_text(cx + 16, cy + 10, text=label[:18],
                                         anchor="nw", fill=TAG_FG,
                                         font=("Microsoft YaHei UI", 9))
            box = canvas.bbox(text_id)
            if box:
                bg = canvas.create_rectangle(box[0] - 4, box[1] - 2, box[2] + 4,
                                             box[3] + 2, fill=TAG_BG, outline="")
                canvas.tag_lower(bg, text_id)
                self._tags.append((bg, text_id, time.monotonic()))

    def _resize_ring(self, item, cx, cy, radius) -> None:
        if self._canvas is None:
            return
        try:
            self._canvas.coords(item, cx - radius, cy - radius, cx + radius, cy + radius)
        except Exception:  # noqa: BLE001
            pass

    def _safe_delete(self, item) -> None:
        if self._canvas is None:
            return
        try:
            self._canvas.delete(item)
        except Exception:  # noqa: BLE001
            pass

    def _pump(self) -> None:
        canvas = self._canvas
        if canvas is None:
            return
        quit_now = False
        try:
            while True:
                item = self._q.get_nowait()
                if item is _QUIT:
                    quit_now = True
                    break
                kind, x, y, _, label = item
                if kind == "p":
                    self._draw_point(x, y)
                elif kind == "c":
                    self._draw_click(x, y, label)
        except queue.Empty:
            pass
        except Exception:  # noqa: BLE001
            log.exception("鼠标轨迹绘制失败")
        if not quit_now:
            cursor = wintypes.POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(cursor)):
                self._draw_point(cursor.x, cursor.y)
        now = time.monotonic()
        keep = []
        for item, born in self._dots:
            if now - born > self.ttl:
                self._safe_delete(item)
            else:
                keep.append((item, born))
        self._dots = keep
        tags = []
        for bg, text, born in self._tags:
            if now - born > 1.8:
                self._safe_delete(bg)
                self._safe_delete(text)
            else:
                tags.append((bg, text, born))
        self._tags = tags
        if quit_now:
            try:
                self._root.quit()
            except Exception:  # noqa: BLE001
                pass
            return
        try:
            canvas.after(40, self._pump)
        except Exception:  # noqa: BLE001
            pass
