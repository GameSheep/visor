"""Live WoW 1.12 client bridge.

The client runs the VisorField addon, which paints a small state strip in the
top-left corner (10 px cells, three rows):

  row 0  y=5 : 31 cells  [magenta][flags 1..29][cyan]
  row 1  y=19: 42 cells  [magenta][zone16][x12][y12][cyan]
  row 2  y=33: 21 cells  [magenta][hp7][mana7][quests5][cyan]

Every cell is a solid black/white texture, so reading it is exact and cheap.
The first 8 cells double as context buttons: clicking cell (mode+1) runs the
addon's current contextual action (loot / dialog / attack / ...), and the
addon itself refuses the click when the mode no longer matches.

Geometry and input are for the fixed 1280x960 client used on this desktop.
"""

from __future__ import annotations

import ctypes
import math
import time
from ctypes import wintypes as w

import cv2
import mss
import numpy as np

user32 = ctypes.windll.user32
user32.SetProcessDPIAware()

SW, SH = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
UL = ctypes.c_ulonglong


class MI(ctypes.Structure):
    _fields_ = [("dx", w.LONG), ("dy", w.LONG), ("md", w.DWORD), ("f", w.DWORD),
                ("t", w.DWORD), ("e", UL)]


class KI(ctypes.Structure):
    _fields_ = [("vk", w.WORD), ("sc", w.WORD), ("f", w.DWORD), ("t", w.DWORD), ("e", UL)]


class HI(ctypes.Structure):
    _fields_ = [("m", w.DWORD), ("l", w.WORD), ("h", w.WORD)]


class U(ctypes.Union):
    _fields_ = [("mi", MI), ("ki", KI), ("hi", HI)]


class IN(ctypes.Structure):
    _fields_ = [("type", w.DWORD), ("u", U)]


VK_W, VK_A, VK_S, VK_D = 0x57, 0x41, 0x53, 0x44
VK_LEFT, VK_RIGHT, VK_UP = 0x25, 0x27, 0x26
VK_1, VK_TAB, VK_ESC, VK_ENTER, VK_X = 0x31, 0x09, 0x1B, 0x0D, 0x58

CELL, Y0, ROW_STEP = 10, 5, 14
MAGENTA = (1, 0, 1)
CYAN = (0, 1, 1)


def _find_window() -> int:
    """Largest visible WoW client window (1.12 GxWindowClassD3d or 1.14+ GxWindowClass)."""
    best = (0, 0)

    @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    def cb(h, _lp):
        nonlocal best
        buf = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(h, buf, 128)
        if buf.value not in ("GxWindowClassD3d", "GxWindowClass") or not user32.IsWindowVisible(h):
            return True
        r = w.RECT()
        user32.GetClientRect(h, ctypes.byref(r))
        area = r.right * r.bottom
        if area > best[0]:
            best = (area, h)
        return True

    user32.EnumWindows(cb, 0)
    return best[1]


class Client:
    def __init__(self) -> None:
        self.hwnd = _find_window()
        if not self.hwnd:
            raise RuntimeError("没有找到魔兽世界窗口 (GxWindowClassD3d / GxWindowClass)")
        self.start = time.time()

    # ---- geometry -------------------------------------------------------
    def origin(self) -> tuple[int, int, int, int]:
        r = w.RECT()
        user32.GetClientRect(self.hwnd, ctypes.byref(r))
        pt = w.POINT(0, 0)
        user32.ClientToScreen(self.hwnd, ctypes.byref(pt))
        return pt.x, pt.y, r.right, r.bottom

    def focus(self) -> bool:
        if user32.GetForegroundWindow() != self.hwnd:
            user32.SetForegroundWindow(self.hwnd)
            time.sleep(0.35)
        return user32.GetForegroundWindow() == self.hwnd

    # ---- capture --------------------------------------------------------
    def grab(self) -> np.ndarray:
        ox, oy, cw, ch = self.origin()
        with mss.mss() as s:
            raw = np.array(s.grab({"left": ox, "top": oy, "width": cw, "height": ch}))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    # ---- strip ----------------------------------------------------------
    @staticmethod
    def _cell(f: np.ndarray, idx: int, row: int) -> bool:
        y = Y0 + row * ROW_STEP
        x = Y0 + (idx - 1) * CELL
        p = f[y + 3:y + 8, x + 3:x + 8].reshape(-1, 3).mean(axis=0)
        return float(p.max()) > 120.0

    def _bits(self, f, row, off, width) -> int:
        v = 0
        for b in range(width):
            if self._cell(f, off + b, row):
                v |= 1 << b
        return v

    def state(self, f: np.ndarray | None = None) -> dict:
        f = self.grab() if f is None else f
        flags = [False] + [self._cell(f, i + 1, 0) for i in range(1, 30)]
        hp = self._bits(f, 2, 2, 7)
        mana = self._bits(f, 2, 9, 7)
        quests = self._bits(f, 2, 16, 5)
        xb = self._bits(f, 1, 18, 12)
        yb = self._bits(f, 1, 30, 12)
        zen = self._bits(f, 1, 2, 16)
        mode = 0
        for m in range(1, 9):
            if flags[16 + m]:
                mode = m
        if flags[17] and flags[18]:
            mode = 10
        if flags[17] and flags[19]:
            mode = 11
        return {
            "t": round(time.time(), 3),
            "hp": hp, "mana": mana, "quests": quests,
            "x": round(xb / 4095.0 * 100, 2), "y": round(yb / 4095.0 * 100, 2),
            "zone": zen, "mode": mode, "flags": flags,
            # frequently used flags
            "blocked": not flags[1],
            "combat": flags[2],
            "hp_low": flags[3],
            "hp_mid": flags[4],
            "friendly": flags[5],
            "corpse": flags[6],
            "quest_target": flags[7],
            "is_target": flags[8],
            "suitable": flags[9],
            "target_dead": flags[10],
            "action": flags[11],
            "auto_interact": flags[12],
            "target_on_me": flags[13],
            "mouseover_on_me": flags[14],
            "mana_low": flags[15],
            "beat": flags[16],
            "panel": flags[25],
            "target_attackable": flags[26],
            "service_panel": flags[27],
            "char_panel": flags[28],
            "object_needed": flags[29],
        }

    # ---- minimap facing -------------------------------------------------
    @staticmethod
    def facing(f: np.ndarray) -> float | None:
        c = f[118 - 24:118 + 24, 1175 - 24:1175 + 24]
        b, g, r = cv2.split(c)
        white = ((b > 128) & (g > 128) & (r > 128)).astype(np.uint8)
        blue = ((b > 62) & (b.astype(np.int16) - r.astype(np.int16) > 18)
                & (b.astype(np.int16) - g.astype(np.int16) > 10)).astype(np.uint8)
        if int(white.sum()) < 12 or int(blue.sum()) < 4:
            return None
        wy, wx = np.nonzero(white)
        by, bx = np.nonzero(blue)
        dx, dy = wx.mean() - bx.mean(), wy.mean() - by.mean()
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return None
        return round(math.degrees(math.atan2(dx, -dy)) % 360.0, 1)

    # ---- input ----------------------------------------------------------
    def _send(self, flags, sx, sy):
        i = IN(type=0)
        i.u.mi = MI(int(sx * 65535 / max(1, SW - 1)), int(sy * 65535 / max(1, SH - 1)), 0,
                    0x0001 | 0x8000 | flags, 0, 0)
        user32.SendInput(1, ctypes.byref(i), ctypes.sizeof(IN))

    def move(self, cx, cy):
        ox, oy, _, _ = self.origin()
        self._send(0, ox + cx, oy + cy)
        time.sleep(0.06)

    def wheel(self, notches: int):
        """Scroll the camera; positive zooms in, negative zooms out."""
        i = IN(type=0)
        i.u.mi = MI(0, 0, int(notches * 120) & 0xFFFFFFFF, 0x0800, 0, 0)
        user32.SendInput(1, ctypes.byref(i), ctypes.sizeof(IN))
        time.sleep(0.08)

    def click(self, cx, cy, right=False, settle=0.25):
        self.focus()
        ox, oy, _, _ = self.origin()
        sx, sy = ox + cx, oy + cy
        self._send(0, sx, sy)
        time.sleep(0.08)
        self._send(0x0008 if right else 0x0002, sx, sy)
        time.sleep(0.04)
        self._send(0x0010 if right else 0x0004, sx, sy)
        time.sleep(settle)

    def key_down(self, vk):
        i = IN(type=1)
        i.u.ki = KI(vk, 0, 0, 0, 0)
        user32.SendInput(1, ctypes.byref(i), ctypes.sizeof(IN))

    def key_up(self, vk):
        i = IN(type=1)
        i.u.ki = KI(vk, 0, 0x0002, 0, 0)
        user32.SendInput(1, ctypes.byref(i), ctypes.sizeof(IN))

    def tap(self, vk, hold=0.06):
        self.key_down(vk)
        time.sleep(hold)
        self.key_up(vk)
        time.sleep(0.02)

    def walk(self, seconds, vk=None):
        vk = VK_W if vk is None else vk
        self.key_down(vk)
        time.sleep(seconds)
        self.key_up(vk)
        time.sleep(0.05)

    def action(self, mode: int):
        """Click the strip button that runs the addon's contextual action."""
        if 1 <= mode <= 11:
            cx = Y0 + mode * CELL + CELL // 2
            self.click(cx, Y0 + CELL // 2, settle=0.18)

    def strip_mode(self) -> int:
        return self.state()["mode"]

    # ---- navigation -----------------------------------------------------
    @staticmethod
    def angle_diff(a: float, b: float) -> float:
        return (b - a + 180.0) % 360.0 - 180.0

    def turn_to(self, target: float, tolerance=9.0, tries=10) -> float | None:
        for _ in range(tries):
            f = self.grab()
            cur = self.facing(f)
            if cur is None:
                time.sleep(0.12)
                continue
            err = self.angle_diff(cur, target)
            if abs(err) <= tolerance:
                return cur
            vk = VK_RIGHT if err > 0 else VK_LEFT
            hold = min(0.42, max(0.05, abs(err) / 180.0 * 0.90))
            self.key_down(vk)
            time.sleep(hold)
            self.key_up(vk)
            time.sleep(0.14)
        return self.facing(self.grab())

    def goto(self, tx: float, ty: float, tol=0.45, max_s=40.0, log=None) -> bool:
        """Walk to map percentages using the addon coordinates and arrow facing."""
        t0 = time.time()
        lastpos, stuck = None, 0
        while time.time() - t0 < max_s:
            if not self.focus():
                time.sleep(0.3)
                continue
            st = self.state()
            if st["hp"] == 0:
                return False
            dx, dy = tx - st["x"], ty - st["y"]
            dist = math.hypot(dx, dy)
            if dist <= tol:
                return True
            bearing = math.degrees(math.atan2(dx, -dy)) % 360.0
            cur = self.facing(self.grab())
            if cur is None:
                time.sleep(0.15)
                continue
            err = self.angle_diff(cur, bearing)
            if abs(err) > 14:
                vk = VK_RIGHT if err > 0 else VK_LEFT
                hold = min(0.40, max(0.05, abs(err) / 180.0 * 0.85))
                self.key_down(vk)
                time.sleep(hold)
                self.key_up(vk)
                time.sleep(0.10)
                continue
            self.walk(0.42)
            if lastpos is not None:
                moved = math.hypot(st["x"] - lastpos[0], st["y"] - lastpos[1])
                if moved < 0.06:
                    stuck += 1
                else:
                    stuck = 0
                if stuck >= 2:
                    side = VK_A if int(time.time()) % 2 else VK_D
                    self.walk(0.75, side)
                    self.walk(0.55)
                    stuck = 0
                    if log:
                        log(event="unstick", x=st["x"], y=st["y"])
            lastpos = (st["x"], st["y"])
        return False


if __name__ == "__main__":
    c = Client()
    print("hwnd", c.hwnd, "client", c.origin())
    st = c.state()
    print({k: st[k] for k in ("hp", "mana", "quests", "x", "y", "mode", "combat")})
    print("facing", c.facing(c.grab()))
