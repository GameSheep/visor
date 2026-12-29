"""Windows local input for one foreground browser session."""
import ctypes
from ctypes import wintypes as wt
from pathlib import Path

from .base import BaseExecutor, _InputCancelled


class ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("size", wt.DWORD), ("usage", wt.DWORD), ("pid", wt.DWORD),
        ("heap", ctypes.c_size_t), ("module_id", wt.DWORD),
        ("threads", wt.DWORD), ("parent_pid", wt.DWORD),
        ("priority", wt.LONG), ("flags", wt.DWORD),
        ("exe", wt.WCHAR * 260),
    ]


class MouseInput(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("data", wt.DWORD),
                ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", ctypes.c_size_t)]


class KeyInput(ctypes.Structure):
    _fields_ = [("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("extra", ctypes.c_size_t)]


class InputData(ctypes.Union):
    _fields_ = [("mouse", MouseInput), ("key", KeyInput)]


class Input(ctypes.Structure):
    _fields_ = [("kind", wt.DWORD), ("data", InputData)]


#: 认哪些进程是"游戏浏览器"。国内常用的几个也列上 —— 用户装的往往不是
#: Chrome/Edge，而 F8 只按前台进程名判断，漏一个就会一直提示"请切到浏览器"。
BROWSER_EXES = {
    "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "vivaldi.exe",
    "opera.exe", "chromium.exe",
    "qqbrowser.exe", "360se.exe", "360chrome.exe", "360chromex.exe",
    "sogouexplorer.exe", "liebao.exe", "ucbrowser.exe", "maxthon.exe",
    "thebrowser.exe", "2345explorer.exe", "115chrome.exe",
}


def is_browser(exe: str) -> bool:
    """进程名是不是浏览器。纯函数，方便单测 —— 不用真的开一个浏览器。"""
    return Path(str(exe or "")).name.lower() in BROWSER_EXES


class Desktop:
    def __init__(self):
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.user.GetForegroundWindow.restype = wt.HWND
        self.user.GetAncestor.argtypes = [wt.HWND, wt.UINT]
        self.user.GetAncestor.restype = wt.HWND
        self.user.WindowFromPoint.argtypes = [wt.POINT]
        self.user.WindowFromPoint.restype = wt.HWND
        self.user.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
        self.user.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
        self.user.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
        self.kernel.OpenProcess.restype = wt.HANDLE
        self.kernel.QueryFullProcessImageNameW.argtypes = [
            wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
        self.kernel.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
        self.kernel.CreateToolhelp32Snapshot.restype = wt.HANDLE
        self.kernel.Process32FirstW.argtypes = [wt.HANDLE, ctypes.POINTER(ProcessEntry)]
        self.kernel.Process32NextW.argtypes = [wt.HANDLE, ctypes.POINTER(ProcessEntry)]
        self.kernel.CloseHandle.argtypes = [wt.HANDLE]
        self.user.SetThreadDpiAwarenessContext.argtypes = [wt.HANDLE]
        self.user.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]
        self.user.MapVirtualKeyW.restype = wt.UINT

    def physical_pixels(self):
        if not self.user.SetThreadDpiAwarenessContext(-4):
            raise ctypes.WinError(ctypes.get_last_error())

    def region(self, hwnd):
        rect, point = wt.RECT(), wt.POINT()
        if (self.user.GetForegroundWindow() == hwnd
                and self.user.GetClientRect(hwnd, ctypes.byref(rect))
                and self.user.ClientToScreen(hwnd, ctypes.byref(point))
                and rect.right > 0 and rect.bottom > 0):
            return point.x, point.y, rect.right, rect.bottom
        return None

    def foreground_exe(self):
        """当前前台窗口的进程名。F8 失败时要说清"现在前台是谁"，不然用户只能猜。"""
        hwnd = self.user.GetForegroundWindow()
        pid = wt.DWORD()
        self.user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        handle = self.kernel.OpenProcess(0x1000, False, pid.value)
        if not handle:
            # Some games allow standard foreground input but deny image path queries.
            if ctypes.get_last_error() == 5:
                exe = self._listed_executable(pid.value)
                if self.user.GetForegroundWindow() == hwnd:
                    return exe
            return ""
        try:
            buf = ctypes.create_unicode_buffer(32768)
            length = wt.DWORD(len(buf))
            if self.kernel.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(length)):
                return Path(buf.value).name
        finally:
            self.kernel.CloseHandle(handle)
        return ""

    def _listed_executable(self, pid):
        snapshot = self.kernel.CreateToolhelp32Snapshot(0x00000002, 0)
        if not snapshot or snapshot == ctypes.c_void_p(-1).value:
            return ""
        try:
            entry = ProcessEntry()
            entry.size = ctypes.sizeof(entry)
            found = self.kernel.Process32FirstW(snapshot, ctypes.byref(entry))
            while found:
                if entry.pid == pid:
                    return entry.exe
                found = self.kernel.Process32NextW(snapshot, ctypes.byref(entry))
            return ""
        finally:
            self.kernel.CloseHandle(snapshot)

    def browser(self):
        hwnd = self.user.GetForegroundWindow()
        return hwnd if is_browser(self.foreground_exe()) else None

    def window_title(self, hwnd):
        buf = ctypes.create_unicode_buffer(1024)
        self.user.GetWindowTextW(wt.HWND(hwnd), buf, len(buf))
        return buf.value

    def owns_point(self, hwnd, x, y):
        child = self.user.WindowFromPoint(wt.POINT(x, y))
        return self.user.GetAncestor(child, 2) == hwnd

    def move(self, x, y):
        if not self.user.SetCursorPos(x, y):
            raise ctypes.WinError(ctypes.get_last_error())

    def cursor(self):
        point = wt.POINT()
        if not self.user.GetCursorPos(ctypes.byref(point)):
            raise ctypes.WinError(ctypes.get_last_error())
        return point.x, point.y

    def press(self, kind, code, down):
        event = Input()
        if kind == "key":
            event.kind = 1
            event.data.key.vk = code
            event.data.key.scan = self.user.MapVirtualKeyW(code, 0) & 0xFF
            event.data.key.flags = (0 if down else 2) | (1 if code in range(33, 47) else 0)
        else:
            event.data.mouse.flags = (2 if down else 4) if code == "left" else (8 if down else 16)
        if self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise OSError("Windows 拒绝键鼠输入，请检查浏览器和助手的运行权限")

    def scroll_down(self):
        event = Input()
        event.data.mouse.flags = 0x0800
        event.data.mouse.data = ctypes.c_uint32(-120).value
        if self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise OSError("Windows 拒绝滚轮输入")

    def scroll_up(self):
        event = Input()
        event.data.mouse.flags = 0x0800
        event.data.mouse.data = ctypes.c_uint32(120).value
        if self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise OSError("Windows 拒绝滚轮输入")


#: 单个 ASCII 符号的虚拟键码（US 布局，不带 Shift）。
_SYMBOLS = {"/": 0xBF, "\\": 0xDC, "-": 0xBD, "=": 0xBB, ",": 0xBC, ".": 0xBE,
            ";": 0xBA, "'": 0xDE, "[": 0xDB, "]": 0xDD, "`": 0xC0}


def virtual_key(key):
    name = (key or "").upper()
    if len(name) == 1 and name.isascii() and name.isalnum():
        return ord(name)
    if len(name) == 1 and name.isascii() and name in _SYMBOLS:
        # 页面上的快捷键常常写成「Ctrl+/」这类符号键。没有这张表就会抛
        # ValueError，而调用方在动作循环里，一个按键不支持不该让整个任务停。
        return _SYMBOLS[name]
    keys = {"ESC": 27, "ESCAPE": 27, "SPACE": 32, "ENTER": 13, "TAB": 9,
            "SHIFT": 0xA0, "CTRL": 17, "ALT": 18, "BACKSPACE": 8,
            "PAGEUP": 33, "PAGEDOWN": 34, "END": 35, "HOME": 36,
            "INSERT": 45, "DELETE": 46, "DEL": 46, "WIN": 91,
            "LEFT": 37, "UP": 38, "RIGHT": 39, "DOWN": 40}
    keys.update({f"F{i}": 111 + i for i in range(1, 13) if i not in (8, 9)})
    if name not in keys:
        raise ValueError(f"未支持的本机按键 {key!r}")
    return keys[name]


class WindowExecutor(BaseExecutor):
    backend_name = "windows_local"

    def __init__(self, cfg, desktop, hwnd, region, stopped):
        super().__init__(cfg)
        self.desktop, self.hwnd, self.region = desktop, hwnd, region
        self.stopped = stopped
        self.held = set()

    def _check_window(self):
        self.desktop.physical_pixels()
        if self.stopped.is_set() or self.desktop.region(self.hwnd) != self.region:
            self.stopped.set()
            raise _InputCancelled("window_changed_or_stopped")

    def _move(self, x, y):
        self._check_window()
        left, top, w, h = self.region
        if not (0 <= x < w and 0 <= y < h and self.desktop.owns_point(self.hwnd, left+x, top+y)):
            self.stopped.set()
            raise _InputCancelled("point_outside_window")
        self.desktop.move(left+x, top+y)

    def _press(self, item, expected=None):
        self._check_window()
        if item[0] == "mouse":
            x, y = self.desktop.cursor()
            left, top, w, h = self.region
            if ((expected is not None and (x, y) != expected)
                    or not (left <= x < left+w and top <= y < top+h)
                    or not self.desktop.owns_point(self.hwnd, x, y)):
                self.stopped.set()
                raise _InputCancelled("cursor_changed_or_obscured")
        # Keep a release obligation even if the OS call raises after injection.
        self.held.add(item)
        self.desktop.press(*item, True)

    def _release(self, item):
        if item in self.held:
            self.desktop.press(*item, False)
            self.held.remove(item)

    def _emit(self, cmd, bypass=False):
        if cmd.op == "stop_all":
            errors = []
            for item in tuple(self.held):
                try:
                    self._release(item)
                except OSError as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]
            return
        expected = None
        if cmd.op.startswith("mouse"):
            self._walk_path(self.last_path, lambda x, y: self._write_input(self._move, x, y))
            if not self.last_path and cmd.x is not None and cmd.y is not None:
                self._write_input(self._move, cmd.x, cmd.y)
            if cmd.op == "mouse_move":
                return
            self._wait_input(self.click_hover_ms / 1000)
            if cmd.expired():
                raise _InputCancelled("frame_expired")
            item = ("mouse", cmd.button)
            hold = self.click_press_ms
            if cmd.x is not None and cmd.y is not None:
                expected = self.region[0] + cmd.x, self.region[1] + cmd.y
        else:
            item = ("key", virtual_key(cmd.key))
            if cmd.op == "key_up":
                self._write_input(self._release, item)
                return
            hold = cmd.hold_ms
        self._write_input(self._press, item, expected)
        if cmd.op != "key_down":
            self._wait_input(hold / 1000)
            self._write_input(self._release, item)
