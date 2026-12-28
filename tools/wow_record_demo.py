"""Synced Read-Only WoW Gameplay Demonstration Recorder (Video + Keys + Mouse + Raw Camera Delta).

Records a continuous gameplay session cleanly on Windows with zero external input-hook packages
and zero synthetic input sent to the game:
  - `video.mp4`   : Raw WoW client window frames (default 12 fps, original resolution).
  - `frames.jsonl`: Per-frame monotonic timestamp, held keys/mouse, cursor coords, accumulated
                    Raw Input camera-drag deltas (`rmb_dx/dy`, `lmb_dx/dy`), and optional
                    VisorField lamp telemetry (`x, y, hp, combat, xp, quest`).
  - `events.jsonl`: ~100 Hz input event stream (`key_down`/`key_up` with `hold_ms`,
                    `mouse_down`/`mouse_up` with client `(x, y)` and normalized `(nx, ny)`,
                    `mouse_turn` raw deltas during RMB/LMB camera drag, `mouse_wheel`, `bookmark`).
  - `meta.json`   : Session summary & calibration metadata for `tools/wow_analyze_demo.py`.

Privacy & Safety:
  - Purely read-only: NEVER calls `SendInput` or injects anything into WoW.
  - ONLY records while the target WoW window (`WoW.exe`, etc.) is in the foreground;
    automatically pauses when you alt-tab away and resumes when you return.
  - ONLY polls a fixed gameplay hotkey whitelist (movement, skills, map/UI, mouse buttons,
    raw mouse delta) — never logs chat typing or passwords.

Usage:
    .venv\\Scripts\\python -X utf8 tools\\wow_record_demo.py
    .venv\\Scripts\\python -X utf8 tools\\wow_record_demo.py --fps 12 --name tirisfal_run1

Hotkeys (while running):
    F8  : Drop a timestamped bookmark ("look closely here")
    F9  : Pause / Resume recording manually
    F12 : Stop and finalize cleanly (or press Ctrl+C in terminal)
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes as wt
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visor.games.wow_classic.lamp_state import (
    decode_lamp_frame,
    read_minimap_facing,
    read_minimap_objective_bearing,
)

# ---------------------------------------------------------------------------
# Gameplay Key Whitelist (ONLY gameplay keys — never general text / chat!)
# ---------------------------------------------------------------------------

VK_LBUTTON = 0x01
VK_RBUTTON = 0x02
VK_MBUTTON = 0x04
VK_XBUTTON1 = 0x05
VK_XBUTTON2 = 0x06

VK_F8 = 0x77
VK_F9 = 0x78
VK_F12 = 0x7B

MOUSE_BUTTON_VKS: dict[str, int] = {
    "LMB": VK_LBUTTON,
    "RMB": VK_RBUTTON,
    "MMB": VK_MBUTTON,
    "X1": VK_XBUTTON1,
    "X2": VK_XBUTTON2,
}

GAMEPLAY_KEY_VKS: dict[str, int] = {
    # Movement & camera
    "W": ord("W"),
    "A": ord("A"),
    "S": ord("S"),
    "D": ord("D"),
    "Q": ord("Q"),
    "E": ord("E"),
    "UP": 0x26,
    "DOWN": 0x28,
    "LEFT": 0x25,
    "RIGHT": 0x27,
    "SPACE": 0x20,
    "NUMLOCK": 0x90,
    "INSERT": 0x2D,
    "DELETE": 0x2E,
    "HOME": 0x24,
    "END": 0x23,
    "PAGEUP": 0x21,
    "PAGEDOWN": 0x22,
    # Targeting & action bar / common WoW binds
    "TAB": 0x09,
    "1": ord("1"),
    "2": ord("2"),
    "3": ord("3"),
    "4": ord("4"),
    "5": ord("5"),
    "6": ord("6"),
    "7": ord("7"),
    "8": ord("8"),
    "9": ord("9"),
    "0": ord("0"),
    "MINUS": 0xBD,
    "EQUAL": 0xBB,
    "TILDE": 0xC0,
    "F1": 0x70,
    "F2": 0x71,
    "F3": 0x72,
    "F4": 0x73,
    "F5": 0x74,
    "F6": 0x75,
    "F7": 0x76,
    "R": ord("R"),
    "F": ord("F"),
    "G": ord("G"),
    "Z": ord("Z"),
    "X": ord("X"),
    "C": ord("C"),
    "V": ord("V"),
    "CAPSLOCK": 0x14,
    # UI / panels / modifiers (never full chat alphabet!)
    "ESC": 0x1B,
    "M": ord("M"),
    "B": ord("B"),
    "L": ord("L"),
    "I": ord("I"),
    "P": ord("P"),
    "N": ord("N"),
    "K": ord("K"),
    "SHIFT": 0x10,
    "CTRL": 0x11,
    "ALT": 0x12,
}

DEFAULT_WOW_EXES: tuple[str, ...] = (
    "wow.exe",
    "wow-64.exe",
    "wowclassic.exe",
    "wowclassic_x64.exe",
    "wowt.exe",
)


def _beep(freq: int, dur_ms: int, *, enabled: bool) -> None:
    if not enabled or sys.platform != "win32":
        return
    try:
        import winsound

        threading.Thread(target=winsound.Beep, args=(freq, dur_ms), daemon=True).start()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Pure stdlib Windows Raw Input Mouse Delta Observer (captures locked RMB drag!)
# ---------------------------------------------------------------------------

WM_INPUT = 0x00FF
WM_QUIT = 0x0012
RID_INPUT = 0x10000003
RIM_TYPEMOUSE = 0
RIDEV_INPUTSINK = 0x00000100
RI_MOUSE_WHEEL = 0x0400
HWND_MESSAGE = ctypes.c_void_p(-3)

LRESULT = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, WPARAM, LPARAM)


class _RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [
        ("usUsagePage", wt.USHORT),
        ("usUsage", wt.USHORT),
        ("dwFlags", wt.DWORD),
        ("hwndTarget", wt.HWND),
    ]


class _RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [
        ("dwType", wt.DWORD),
        ("dwSize", wt.DWORD),
        ("hDevice", wt.HANDLE),
        ("wParam", WPARAM),
    ]


class _RAWMOUSE_BUTTONS(ctypes.Structure):
    _fields_ = [
        ("usButtonFlags", wt.USHORT),
        ("usButtonData", wt.USHORT),
    ]


class _RAWMOUSE_UNION(ctypes.Union):
    _fields_ = [
        ("ulButtons", wt.ULONG),
        ("buttons", _RAWMOUSE_BUTTONS),
    ]


class _RAWMOUSE(ctypes.Structure):
    _fields_ = [
        ("usFlags", wt.USHORT),
        ("_pad", wt.USHORT),
        ("u", _RAWMOUSE_UNION),
        ("ulRawButtons", wt.ULONG),
        ("lLastX", wt.LONG),
        ("lLastY", wt.LONG),
        ("ulExtraInformation", wt.ULONG),
    ]


class _RAWINPUT_MOUSE(ctypes.Structure):
    _fields_ = [
        ("header", _RAWINPUTHEADER),
        ("mouse", _RAWMOUSE),
    ]


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.UINT),
        ("style", wt.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wt.HINSTANCE),
        ("hIcon", wt.HANDLE),
        ("hCursor", wt.HANDLE),
        ("hbrBackground", wt.HANDLE),
        ("lpszMenuName", wt.LPCWSTR),
        ("lpszClassName", wt.LPCWSTR),
        ("hIconSm", wt.HANDLE),
    ]


class RawMouseObserver:
    """Passive Windows WM_INPUT mouse-delta reader.

    WoW locks and hides the OS cursor whenever you hold RMB/LMB to rotate the camera,
    making `GetCursorPos()` stay stationary. `RawMouseObserver` listens to hardware
    relative motion (`lLastX`, `lLastY`) and wheel ticks passively so every camera turn
    is captured accurately.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dx = 0
        self._dy = 0
        self._wheel = 0
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._tid: int = 0
        self.available = False
        self.error: str = ""

    def start(self, timeout: float = 1.5) -> bool:
        if sys.platform != "win32":
            self.error = "non-windows"
            return False
        self._thread = threading.Thread(target=self._run, name="wow-raw-mouse", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=timeout)
        return self.available

    def drain(self) -> tuple[int, int, int]:
        """Atomically consume accumulated `(dx, dy, wheel_notches)` since last drain."""
        with self._lock:
            dx, dy, wh = self._dx, self._dy, self._wheel
            self._dx = 0
            self._dy = 0
            self._wheel = 0
            return dx, dy, wh

    def close(self) -> None:
        self._stop.set()
        if sys.platform == "win32" and self._tid:
            try:
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.PostThreadMessageW.argtypes = [wt.DWORD, wt.UINT, WPARAM, LPARAM]
                user32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _run(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, WPARAM, LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
        user32.RegisterClassExW.restype = wt.ATOM
        user32.CreateWindowExW.argtypes = [
            wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
        ]
        user32.CreateWindowExW.restype = wt.HWND
        user32.DestroyWindow.argtypes = [wt.HWND]
        user32.UnregisterClassW.argtypes = [wt.LPCWSTR, wt.HINSTANCE]
        user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(_RAWINPUTDEVICE), wt.UINT, wt.UINT]
        user32.RegisterRawInputDevices.restype = wt.BOOL
        user32.GetRawInputData.argtypes = [
            wt.HANDLE, wt.UINT, wt.LPVOID, ctypes.POINTER(wt.UINT), wt.UINT
        ]
        user32.GetRawInputData.restype = wt.UINT
        user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
        user32.GetMessageW.restype = wt.BOOL
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wt.MSG)]
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
        kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wt.HMODULE
        kernel32.GetCurrentThreadId.restype = wt.DWORD

        self._tid = int(kernel32.GetCurrentThreadId())
        raw_buf = _RAWINPUT_MOUSE()
        hdr_size = ctypes.sizeof(_RAWINPUTHEADER)

        def _wndproc(hwnd: Any, msg: int, wparam: int, lparam: int) -> int:
            if msg == WM_INPUT:
                cb = wt.UINT(ctypes.sizeof(raw_buf))
                got = user32.GetRawInputData(
                    wt.HANDLE(lparam), RID_INPUT, ctypes.byref(raw_buf), ctypes.byref(cb), hdr_size
                )
                if got != 0xFFFFFFFF and raw_buf.header.dwType == RIM_TYPEMOUSE:
                    dx = int(raw_buf.mouse.lLastX)
                    dy = int(raw_buf.mouse.lLastY)
                    wh = 0
                    if raw_buf.mouse.u.buttons.usButtonFlags & RI_MOUSE_WHEEL:
                        raw_d = int(ctypes.c_short(raw_buf.mouse.u.buttons.usButtonData).value)
                        wh = int(round(raw_d / 120.0)) if raw_d else 0
                    if dx or dy or wh:
                        with self._lock:
                            self._dx += dx
                            self._dy += dy
                            self._wheel += wh
                return 0
            return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

        wndproc_ref = WNDPROC(_wndproc)
        hinst = kernel32.GetModuleHandleW(None)
        cls_name = f"VisorWoWRawMouse_{self._tid}_{int(time.perf_counter() * 1000)}"
        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.lpfnWndProc = wndproc_ref
        wc.hInstance = hinst
        wc.lpszClassName = cls_name

        atom = user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            self.error = f"RegisterClassExW failed ({ctypes.get_last_error()})"
            self._ready.set()
            return

        hwnd = user32.CreateWindowExW(
            0, cls_name, cls_name, 0, 0, 0, 0, 0, HWND_MESSAGE, None, hinst, None
        )
        if not hwnd:
            self.error = f"CreateWindowExW failed ({ctypes.get_last_error()})"
            user32.UnregisterClassW(cls_name, hinst)
            self._ready.set()
            return

        rid = _RAWINPUTDEVICE(
            usUsagePage=0x01,  # HID_USAGE_PAGE_GENERIC
            usUsage=0x02,      # HID_USAGE_GENERIC_MOUSE
            dwFlags=RIDEV_INPUTSINK,
            hwndTarget=hwnd,
        )
        if not user32.RegisterRawInputDevices(ctypes.byref(rid), 1, ctypes.sizeof(_RAWINPUTDEVICE)):
            self.error = f"RegisterRawInputDevices failed ({ctypes.get_last_error()})"
            user32.DestroyWindow(hwnd)
            user32.UnregisterClassW(cls_name, hinst)
            self._ready.set()
            return

        self.available = True
        self._ready.set()
        msg = wt.MSG()
        try:
            while not self._stop.is_set():
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            user32.DestroyWindow(hwnd)
            user32.UnregisterClassW(cls_name, hinst)


# ---------------------------------------------------------------------------
# Pure Python State Machine for Input Transitions (directly unit-testable!)
# ---------------------------------------------------------------------------

class InputTracker:
    """Tracks key/mouse transitions, hold durations, and accumulated camera-turn deltas."""

    def __init__(self) -> None:
        self.keys_down_at: dict[str, int] = {}
        self.mouse_down_at: dict[str, tuple[int, tuple[int, int] | None]] = {}
        self._frame_rmb_dx = 0
        self._frame_rmb_dy = 0
        self._frame_lmb_dx = 0
        self._frame_lmb_dy = 0
        self._frame_wheel = 0
        self._turn_buf_dx = 0
        self._turn_buf_dy = 0
        self._turn_buf_btn: str = ""
        self._turn_last_flush_ms = 0

    def update(
        self,
        t_ms: int,
        *,
        keys_now: set[str],
        mouse_now: set[str],
        cursor_xy: tuple[int, int] | None,
        client_wh: tuple[int, int] | None,
        raw_dx: int = 0,
        raw_dy: int = 0,
        raw_wheel: int = 0,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        w, h = client_wh if client_wh else (0, 0)

        def _norm(pt: tuple[int, int] | None) -> list[float] | None:
            if pt is None or w <= 0 or h <= 0:
                return None
            return [round(pt[0] / float(w), 4), round(pt[1] / float(h), 4)]

        # 1) Keyboard transitions
        for k in sorted(keys_now - self.keys_down_at.keys()):
            self.keys_down_at[k] = t_ms
            events.append({"t_ms": t_ms, "type": "key_down", "key": k})
        for k in sorted(self.keys_down_at.keys() - keys_now):
            start_ms = self.keys_down_at.pop(k)
            events.append({"t_ms": t_ms, "type": "key_up", "key": k, "hold_ms": max(0, t_ms - start_ms)})

        # 2) Raw mouse camera drag & wheel while held
        active_turn_btn = "RMB" if "RMB" in mouse_now else ("LMB" if "LMB" in mouse_now else "")
        if raw_dx or raw_dy:
            if "RMB" in mouse_now:
                self._frame_rmb_dx += raw_dx
                self._frame_rmb_dy += raw_dy
            elif "LMB" in mouse_now:
                self._frame_lmb_dx += raw_dx
                self._frame_lmb_dy += raw_dy
            if active_turn_btn:
                if self._turn_buf_btn and self._turn_buf_btn != active_turn_btn:
                    events.extend(self._flush_turn(t_ms))
                if not self._turn_buf_btn:
                    self._turn_last_flush_ms = t_ms
                self._turn_buf_btn = active_turn_btn
                self._turn_buf_dx += raw_dx
                self._turn_buf_dy += raw_dy

        if raw_wheel:
            self._frame_wheel += raw_wheel
            events.append({"t_ms": t_ms, "type": "mouse_wheel", "delta": int(raw_wheel)})

        # Flush accumulated drag turns every ~35ms so timeline stays crisp without flooding JSONL
        if self._turn_buf_btn and (self._turn_buf_dx or self._turn_buf_dy):
            if (t_ms - self._turn_last_flush_ms) >= 35 or not active_turn_btn:
                events.extend(self._flush_turn(t_ms))

        # 3) Mouse button transitions
        for b in sorted(mouse_now - self.mouse_down_at.keys()):
            self.mouse_down_at[b] = (t_ms, cursor_xy)
            events.append(
                {
                    "t_ms": t_ms,
                    "type": "mouse_down",
                    "button": b,
                    "xy": list(cursor_xy) if cursor_xy else None,
                    "nxy": _norm(cursor_xy),
                }
            )
        for b in sorted(self.mouse_down_at.keys() - mouse_now):
            if b == self._turn_buf_btn:
                events.extend(self._flush_turn(t_ms))
            start_ms, start_xy = self.mouse_down_at.pop(b)
            events.append(
                {
                    "t_ms": t_ms,
                    "type": "mouse_up",
                    "button": b,
                    "hold_ms": max(0, t_ms - start_ms),
                    "xy": list(cursor_xy) if cursor_xy else None,
                    "start_xy": list(start_xy) if start_xy else None,
                    "nxy": _norm(cursor_xy),
                }
            )

        return events

    def _flush_turn(self, t_ms: int) -> list[dict[str, Any]]:
        if not self._turn_buf_btn or (self._turn_buf_dx == 0 and self._turn_buf_dy == 0):
            self._turn_buf_btn = ""
            return []
        ev = {
            "t_ms": t_ms,
            "type": "mouse_turn",
            "button": self._turn_buf_btn,
            "dx": int(self._turn_buf_dx),
            "dy": int(self._turn_buf_dy),
        }
        self._turn_buf_dx = 0
        self._turn_buf_dy = 0
        self._turn_last_flush_ms = t_ms
        return [ev]

    def release_all(self, t_ms: int, reason: str = "pause") -> list[dict[str, Any]]:
        events = self._flush_turn(t_ms)
        for k in sorted(list(self.keys_down_at.keys())):
            start_ms = self.keys_down_at.pop(k)
            events.append(
                {"t_ms": t_ms, "type": "key_up", "key": k, "hold_ms": max(0, t_ms - start_ms), "reason": reason}
            )
        for b in sorted(list(self.mouse_down_at.keys())):
            start_ms, _ = self.mouse_down_at.pop(b)
            events.append(
                {"t_ms": t_ms, "type": "mouse_up", "button": b, "hold_ms": max(0, t_ms - start_ms), "reason": reason}
            )
        return events

    def consume_frame_deltas(self) -> dict[str, int]:
        out = {
            "rmb_dx": self._frame_rmb_dx,
            "rmb_dy": self._frame_rmb_dy,
            "lmb_dx": self._frame_lmb_dx,
            "lmb_dy": self._frame_lmb_dy,
            "wheel": self._frame_wheel,
        }
        self._frame_rmb_dx = 0
        self._frame_rmb_dy = 0
        self._frame_lmb_dx = 0
        self._frame_lmb_dy = 0
        self._frame_wheel = 0
        return out

    @property
    def held_keys(self) -> list[str]:
        return sorted(self.keys_down_at.keys())

    @property
    def held_mouse(self) -> list[str]:
        return sorted(self.mouse_down_at.keys())


# ---------------------------------------------------------------------------
# Full Telemetry Serialization, Lossless Keyframe Selector & SHA-256 Archive
# ---------------------------------------------------------------------------

def _lamp_to_dict(frame: np.ndarray) -> dict[str, Any] | None:
    """Extract the FULL 50+ field VisorField telemetry snapshot directly from the lossless raw frame."""
    snap = decode_lamp_frame(frame, robust=True)
    if snap is None:
        return None
    out = snap.to_summary()
    out.update(
        {
            "has_coords": bool(snap.has_coords),
            "ready": bool(snap.ready),
            "hp_critical": bool(snap.hp_critical),
            "need_food": bool(snap.need_food),
            "need_water": bool(snap.need_water),
            "hover_friendly": bool(snap.hover_friendly),
            "hover_corpse": bool(snap.hover_corpse),
            "hover_quest_enemy": bool(snap.hover_quest_enemy),
            "hover_is_target": bool(snap.hover_is_target),
            "hover_suitable": bool(snap.hover_suitable),
            "target_dead": bool(snap.target_dead),
            "context_action": bool(snap.context_action),
            "auto_interact": bool(snap.auto_interact),
            "target_on_me": bool(snap.target_on_me),
            "dialog_open": bool(snap.dialog_open),
            "service_panel": bool(snap.service_panel),
            "inventory_panel": bool(snap.inventory_panel),
            "reward_seq": snap.reward_seq,
            "beat": bool(snap.beat),
        }
    )
    return out


def _detect_keyframe_reason(
    *,
    frame_idx: int,
    now: float,
    last_kf_at: float,
    last_click_kf_at: float,
    keyframe_sec: float,
    bookmarked_since_frame: bool,
    clicked_since_frame: bool,
    lamp_prev: dict[str, Any] | None,
    lamp_now: dict[str, Any] | None,
) -> str | None:
    """Decide whether to archive a pixel-exact lossless PNG keyframe for future reference."""
    if frame_idx == 0:
        return "session_start"
    if bookmarked_since_frame:
        return "bookmark"
    if lamp_now is not None and lamp_prev is not None:
        if bool(lamp_now.get("combat")) != bool(lamp_prev.get("combat")):
            return "combat_enter" if lamp_now.get("combat") else "combat_exit"
        if bool(lamp_now.get("dialog_open")) != bool(lamp_prev.get("dialog_open")):
            return "dialog_open" if lamp_now.get("dialog_open") else "dialog_close"
        if lamp_now.get("lvl") != lamp_prev.get("lvl"):
            return "level_up"
        if lamp_now.get("xp") != lamp_prev.get("xp"):
            return "xp_gain"
        if lamp_now.get("q_rem") != lamp_prev.get("q_rem") or lamp_now.get("q_key") != lamp_prev.get("q_key"):
            return "quest_progress"
        if lamp_now.get("zone") != lamp_prev.get("zone"):
            return "zone_change"
        if bool(lamp_now.get("dead")) != bool(lamp_prev.get("dead")):
            return "death_state"
    elif lamp_now is not None and lamp_prev is None:
        return "lamp_lock"
    if clicked_since_frame and (now - last_click_kf_at) >= 0.45:
        return "mouse_click"
    if keyframe_sec > 0.0 and (now - last_kf_at) >= keyframe_sec:
        return "periodic"
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_raw_archive_manifest(out_dir: Path, meta: dict[str, Any]) -> Path:
    """Write an immutable SHA-256 integrity manifest + schema guide for all raw recording artifacts."""
    files_to_hash: list[Path] = []
    for name in ("video.mp4", "frames.jsonl", "events.jsonl", "keyframes.jsonl", "meta.json",
                 "performance.jsonl", "environment.json"):
        p = out_dir / name
        if p.is_file():
            files_to_hash.append(p)
    kf_dir = out_dir / "raw_keyframes"
    if kf_dir.is_dir():
        files_to_hash.extend(sorted(kf_dir.glob("*.png")))

    lines = [f"{_sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in files_to_hash]
    chk_path = out_dir / "checksums.sha256"
    chk_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    readme = (
        "# WoW 真人示范原始备份档案 (Raw Immutable Archive)\n"
        f"- 会话名: {meta.get('session_name')}\n"
        f"- 录制时间: {meta.get('started_at')} ~ {meta.get('ended_at')}\n"
        f"- 有效时长: {meta.get('active_duration_s')}s | 视频帧: {meta.get('frames')} | 键鼠事件: {meta.get('events')}\n"
        f"- 无损参考关键帧: {meta.get('keyframes')} 张 (raw_keyframes/*.png)\n"
        "- 说明: 本目录下原始文件（video.mp4 / frames.jsonl / events.jsonl / keyframes.jsonl / raw_keyframes / meta.json / checksums.sha256）\n"
        "  均为只读原始备份，所有离线分析/训练/对照视频均输出到独立的 analysis/ 子目录，绝不覆盖原始录像与原始遥测。\n"
    )
    (out_dir / "README_RAW_ARCHIVE.txt").write_text(readme, encoding="utf-8")
    return chk_path


def _fit_frame(frame: np.ndarray, target_wh: tuple[int, int]) -> np.ndarray:
    tw, th = target_wh
    fh, fw = frame.shape[:2]
    if fw == tw and fh == th:
        return frame
    return cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Live Windows Recording Loop
# ---------------------------------------------------------------------------

def run_recorder(args: argparse.Namespace, *, monitor=None) -> int:
    from visor.agent.capture import MsseCapture
    from visor.executor.windows_local import Desktop

    target_exes = {e.strip().casefold() for e in args.exe.split(",") if e.strip()}
    if not target_exes:
        target_exes = set(DEFAULT_WOW_EXES)

    ts_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    sess_name = args.name.strip() or f"demo-{ts_tag}"
    out_dir = Path(args.out_dir) / sess_name
    out_dir.mkdir(parents=True, exist_ok=True)

    video_path = out_dir / "video.mp4"
    frames_path = out_dir / "frames.jsonl"
    events_path = out_dir / "events.jsonl"
    keyframes_path = out_dir / "keyframes.jsonl"
    keyframes_dir = out_dir / "raw_keyframes"
    meta_path = out_dir / "meta.json"
    if not args.no_keyframes:
        keyframes_dir.mkdir(parents=True, exist_ok=True)

    desktop = Desktop()
    desktop.physical_pixels()
    user32 = desktop.user
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.ScreenToClient.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
    user32.ScreenToClient.restype = wt.BOOL

    raw_mouse = RawMouseObserver()
    raw_ok = raw_mouse.start(timeout=1.5)

    fps = max(2.0, min(30.0, float(args.fps)))
    frame_interval_s = 1.0 / fps
    poll_interval_s = 1.0 / 100.0  # ~100 Hz keyboard/mouse polling

    print("================================================================", flush=True)
    print(f"  WoW 真人示范同步录制器 -> {out_dir}", flush=True)
    print(f"  目标进程: {', '.join(sorted(target_exes))} | 帧率: {fps:.0f} fps", flush=True)
    print(f"  原生鼠标转向采集 (WM_INPUT): {'已启用' if raw_ok else f'降级 ({raw_mouse.error})'}", flush=True)
    print("  安全隔离: 仅在魔兽窗口前台时录制，切出自动暂停；只记录游戏键位白名单。", flush=True)
    print("  --------------------------------------------------------------", flush=True)
    print("  操作方法: 直接切到魔兽窗口正常玩游戏即可自动开录！", flush=True)
    print("    F8  = 打重点标记（事后重点分析这一刻）", flush=True)
    print("    F9  = 手动暂停 / 恢复", flush=True)
    print("    F12 = 停止录制并安全保存（或在控制台按 Ctrl+C）", flush=True)
    print("================================================================", flush=True)

    tracker = InputTracker()
    prev_hotkeys = {VK_F8: False, VK_F9: False, VK_F12: False}
    manual_paused = bool(args.start_paused)
    resume_reason = "wow_focus"
    if manual_paused:
        print("[等待] 已启用 --start-paused，请按 F9 开始录制...", flush=True)
    else:
        print("[等待] 请切换到魔兽世界窗口，切入后自动开始录制...", flush=True)

    def _edge(vk: int) -> bool:
        down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
        fired = down and not prev_hotkeys[vk]
        prev_hotkeys[vk] = down
        return fired

    def _read_cursor_client(hwnd: Any, region: tuple[int, int, int, int]) -> tuple[int, int] | None:
        pt = wt.POINT()
        if not user32.GetCursorPos(ctypes.byref(pt)):
            return None
        # Compute directly relative to physical client screen origin from Desktop.region()
        rx, ry, rw, rh = region
        cx = int(pt.x - rx)
        cy = int(pt.y - ry)
        if -50 <= cx <= rw + 50 and -50 <= cy <= rh + 50:
            return (max(0, min(rw, cx)), max(0, min(rh, cy)))
        return None

    t0 = time.perf_counter()
    stop_reason = "F12"
    started_at_iso = datetime.now().isoformat(timespec="seconds")
    next_frame_t = t0
    last_status_t = t0

    cap: Any = None
    cap_region: tuple[int, int, int, int] | None = None
    writer: cv2.VideoWriter | None = None
    video_wh: tuple[int, int] | None = None
    matched_exe = ""

    was_recording = False
    frame_idx = 0
    event_count = 0
    bookmark_count = 0
    lamp_frames = 0
    keyframe_count = 0
    active_ms = 0
    last_active_tick: float | None = None
    last_kf_at = -1e9
    last_click_kf_at = -1e9
    bookmarked_since_frame = False
    clicked_since_frame = False
    prev_lamp_info: dict[str, Any] | None = None
    max_duration_s = float(args.max_minutes) * 60.0 if args.max_minutes > 0 else 0.0

    with (
        frames_path.open("w", encoding="utf-8") as f_frames,
        events_path.open("w", encoding="utf-8") as f_events,
        keyframes_path.open("w", encoding="utf-8") as f_kfs,
    ):
        def _write_events(evs: list[dict[str, Any]]) -> None:
            nonlocal event_count
            for ev in evs:
                f_events.write(json.dumps(ev, ensure_ascii=False) + "\n")
                event_count += 1

        try:
            while True:
                now = time.perf_counter()
                t_ms = int(round((now - t0) * 1000.0))

                if _edge(VK_F12):
                    print("\n[停止] 检测到 F12，正在封盘保存...", flush=True)
                    break

                if monitor is not None:
                    reason = monitor.poll(t_ms, was_recording)
                    if reason:
                        stop_reason = reason
                        print(f"[停止] {reason}", flush=True)
                        break

                if _edge(VK_F9):
                    manual_paused = not manual_paused
                    if manual_paused:
                        was_recording = False
                        last_active_tick = None
                        _write_events(tracker.release_all(t_ms, reason="manual_pause"))
                        _write_events([{"t_ms": t_ms, "type": "session_pause", "reason": "manual"}])
                        _beep(520, 110, enabled=not args.no_beep)
                        print(f"[{t_ms / 1000:6.1f}s] 已手动暂停 (按 F9 恢复 / F12 结束)", flush=True)
                    else:
                        # The next valid foreground frame owns the single resume event.
                        resume_reason = "manual"
                        print(f"[{t_ms / 1000:6.1f}s] 已解除暂停，等待游戏窗口", flush=True)

                if _edge(VK_F8):
                    bookmark_count += 1
                    bookmarked_since_frame = True
                    _write_events([{"t_ms": t_ms, "type": "bookmark", "index": bookmark_count, "frame_idx": frame_idx}])
                    _beep(1100, 70, enabled=not args.no_beep)
                    print(f"[{t_ms / 1000:6.1f}s] ★ 已打重点标记 #{bookmark_count} (帧 #{frame_idx})", flush=True)

                if max_duration_s > 0 and (active_ms / 1000.0) >= max_duration_s:
                    stop_reason = "time_limit"
                    print(f"\n[停止] 已达到最大录制时长 {args.max_minutes:.1f} 分钟，正在保存...", flush=True)
                    break

                hwnd = user32.GetForegroundWindow()
                exe_now = desktop.foreground_exe().casefold()
                region = desktop.region(hwnd) if not manual_paused and exe_now in target_exes else None
                in_wow = bool(region and region[2] >= 320 and region[3] >= 240)

                if not in_wow:
                    raw_mouse.drain()  # discard desktop mouse movement outside WoW
                    if was_recording:
                        _write_events(tracker.release_all(t_ms, reason="focus_lost"))
                        _write_events([{"t_ms": t_ms, "type": "session_pause", "reason": "focus_lost"}])
                        was_recording = False
                        last_active_tick = None
                        if not manual_paused:
                            print(f"[{t_ms / 1000:6.1f}s] 离开魔兽窗口，自动暂停录制...", flush=True)
                    time.sleep(0.05)
                    continue

                if not was_recording:
                    if monitor is not None:
                        pid = wt.DWORD()
                        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                        monitor.attach(pid.value, t_ms)
                    matched_exe = exe_now
                    raw_mouse.drain()
                    was_recording = True
                    last_active_tick = now
                    next_frame_t = now
                    _write_events([{"t_ms": t_ms, "type": "session_resume", "reason": resume_reason}])
                    resume_reason = "wow_focus"
                    _beep(780, 90, enabled=not args.no_beep)
                    print(
                        f"[{t_ms / 1000:6.1f}s] ● 录制中 [{exe_now}] 窗口 {region[2]}x{region[3]} (F8标记 / F9暂停 / F12结束)",
                        flush=True,
                    )

                if last_active_tick is not None:
                    active_ms += int(round((now - last_active_tick) * 1000.0))
                last_active_tick = now

                # 1) Poll gameplay whitelist keys + mouse buttons + raw mouse delta at ~100 Hz
                keys_now = {name for name, vk in GAMEPLAY_KEY_VKS.items() if user32.GetAsyncKeyState(vk) & 0x8000}
                mouse_now = {name for name, vk in MOUSE_BUTTON_VKS.items() if user32.GetAsyncKeyState(vk) & 0x8000}
                cursor_xy = _read_cursor_client(hwnd, region)
                rdx, rdy, rwh = raw_mouse.drain()
                if user32.GetForegroundWindow() != hwnd:
                    continue
                evs = tracker.update(
                    t_ms,
                    keys_now=keys_now,
                    mouse_now=mouse_now,
                    cursor_xy=cursor_xy,
                    client_wh=(region[2], region[3]),
                    raw_dx=rdx,
                    raw_dy=rdy,
                    raw_wheel=rwh,
                )
                if evs:
                    _write_events(evs)
                    if any(e.get("type") == "mouse_down" for e in evs):
                        clicked_since_frame = True

                # 2) Grab synced video frame at target FPS
                if now >= next_frame_t:
                    if cap is None or cap_region != region:
                        if cap is not None:
                            cap.close()
                        cap = MsseCapture(region)
                        cap_region = region
                    grab_at = time.perf_counter()
                    frame = cap.grab()
                    grab_ms = round((time.perf_counter() - grab_at) * 1000, 3)
                    if desktop.region(hwnd) != region:
                        continue
                    if frame is not None and frame.size > 0:
                        fh, fw = frame.shape[:2]
                        if writer is None:
                            # Ensure even dimensions for MP4 codecs
                            vw, vh = fw - (fw % 2), fh - (fh % 2)
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(video_path), fourcc, fps, (vw, vh))
                            if not writer.isOpened():
                                raise RuntimeError(f"无法创建视频文件: {video_path}")
                            video_wh = (vw, vh)
                        assert video_wh is not None
                        out_frame = _fit_frame(frame, video_wh)
                        writer.write(out_frame)

                        deltas = tracker.consume_frame_deltas()
                        lamp_info = _lamp_to_dict(frame) if not args.no_lamp else None
                        if lamp_info is not None:
                            lamp_frames += 1
                        hdg_raw = read_minimap_facing(frame)
                        rim_obj_raw = read_minimap_objective_bearing(frame)

                        kf_rel: str | None = None
                        kf_reason: str | None = None
                        if not args.no_keyframes:
                            kf_reason = _detect_keyframe_reason(
                                frame_idx=frame_idx,
                                now=now,
                                last_kf_at=last_kf_at,
                                last_click_kf_at=last_click_kf_at,
                                keyframe_sec=float(args.keyframe_sec),
                                bookmarked_since_frame=bookmarked_since_frame,
                                clicked_since_frame=clicked_since_frame,
                                lamp_prev=prev_lamp_info,
                                lamp_now=lamp_info,
                            )
                            if kf_reason is not None:
                                kf_name = f"kf_{frame_idx:06d}_{t_ms}ms_{kf_reason}.png"
                                if not cv2.imwrite(str(keyframes_dir / kf_name), frame):
                                    raise OSError("写入关键帧失败，请检查磁盘空间")
                                kf_rel = f"raw_keyframes/{kf_name}"
                                keyframe_count += 1
                                last_kf_at = now
                                if kf_reason == "mouse_click":
                                    last_click_kf_at = now
                                f_kfs.write(
                                    json.dumps(
                                        {
                                            "frame_idx": frame_idx,
                                            "t_ms": t_ms,
                                            "reason": kf_reason,
                                            "path": kf_rel,
                                            "hdg": hdg_raw,
                                            "rim_obj": rim_obj_raw,
                                            "keys": tracker.held_keys,
                                            "mouse": tracker.held_mouse,
                                            "cursor": list(cursor_xy) if cursor_xy else None,
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                        bookmarked_since_frame = False
                        clicked_since_frame = False
                        if lamp_info is not None:
                            prev_lamp_info = lamp_info

                        f_rec: dict[str, Any] = {
                            "frame_idx": frame_idx,
                            "t_ms": t_ms,
                            "grab_ms": grab_ms,
                            "grab_at_ms": round((grab_at - t0) * 1000),
                            "w": video_wh[0],
                            "h": video_wh[1],
                            "window_rect": list(region),
                            "keys": tracker.held_keys,
                            "mouse": tracker.held_mouse,
                            "cursor": list(cursor_xy) if cursor_xy else None,
                            "rmb_dx": deltas["rmb_dx"],
                            "rmb_dy": deltas["rmb_dy"],
                            "lmb_dx": deltas["lmb_dx"],
                            "lmb_dy": deltas["lmb_dy"],
                            "wheel": deltas["wheel"],
                            "hdg": hdg_raw,
                            "rim_obj": rim_obj_raw,
                        }
                        if monitor is not None and frame[::24, ::24].max() < 8:
                            f_rec["near_black"] = True
                        if kf_rel is not None:
                            f_rec["keyframe"] = kf_rel
                            f_rec["keyframe_reason"] = kf_reason
                        if lamp_info is not None:
                            f_rec["lamp"] = lamp_info
                        f_frames.write(json.dumps(f_rec, ensure_ascii=False) + "\n")
                        frame_idx += 1
                    else:
                        _write_events([{"t_ms": t_ms, "type": "capture_empty"}])

                    next_frame_t += frame_interval_s
                    if next_frame_t < now - frame_interval_s:
                        next_frame_t = now + frame_interval_s

                # 3) Periodic compact console status
                if (now - last_status_t) >= 3.0:
                    last_status_t = now
                    f_frames.flush()
                    f_events.flush()
                    f_kfs.flush()
                    keys_str = "+".join(tracker.held_keys + tracker.held_mouse) or "-"
                    print(
                        f"  [录制中] 时长={active_ms / 1000:5.1f}s | 帧={frame_idx:<5} | 无损关键帧={keyframe_count:<4} "
                        f"| 事件={event_count:<5} | 灯条帧={lamp_frames:<5} | 当前键=[{keys_str}]",
                        flush=True,
                    )

                sleep_s = min(poll_interval_s, max(0.002, next_frame_t - time.perf_counter()))
                time.sleep(sleep_s)

        except KeyboardInterrupt:
            stop_reason = "Ctrl+C"
            print("\n[停止] 收到 Ctrl+C，正在封盘保存...", flush=True)
        finally:
            end_ms = int(round((time.perf_counter() - t0) * 1000.0))
            _write_events(tracker.release_all(end_ms, reason="session_end"))
            f_frames.flush()
            f_events.flush()
            f_kfs.flush()
            if writer is not None:
                writer.release()
            if cap is not None:
                cap.close()
            raw_mouse.close()

    meta = {
        "schema_version": "wow_demo_v2",
        "session_name": sess_name,
        "stop_reason": stop_reason,
        "wall_s": round(end_ms / 1000, 3),
        "started_at": started_at_iso,
        "ended_at": datetime.now().isoformat(timespec="seconds"),
        "matched_exe": matched_exe,
        "fps": fps,
        "video_wh": list(video_wh) if video_wh else None,
        "frames": frame_idx,
        "keyframes": keyframe_count,
        "events": event_count,
        "bookmarks": bookmark_count,
        "lamp_frames": lamp_frames,
        "active_duration_s": round(active_ms / 1000.0, 2),
        "raw_mouse_available": bool(raw_ok),
        "files": {
            "video": video_path.name,
            "frames": frames_path.name,
            "events": events_path.name,
            "keyframes": keyframes_path.name,
            "raw_keyframes_dir": keyframes_dir.name,
            "checksums": "checksums.sha256",
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("正在生成原始文件校验清单，请勿关闭窗口…", flush=True)
    chk_path = write_raw_archive_manifest(out_dir, meta)
    _beep(440, 140, enabled=not args.no_beep)

    print("================================================================", flush=True)
    print(f"  录制完成（已生成只读原始备份 + SHA-256 校验清单）: {out_dir}", flush=True)
    print(
        f"  有效时长: {meta['active_duration_s']:.1f}s | 视频帧: {frame_idx} | 无损关键帧: {keyframe_count} | "
        f"键鼠事件: {event_count} | 状态灯帧: {lamp_frames} | 重点标记: {bookmark_count}",
        flush=True,
    )
    print(f"  校验清单: {chk_path}", flush=True)
    print("  下一步分析命令:", flush=True)
    print(f"    .venv\\Scripts\\python -X utf8 tools\\wow_analyze_demo.py \"{out_dir}\" --video", flush=True)
    print("================================================================", flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WoW 真人示范同步录制器（画面 + 键盘 + 鼠标 + 原生镜头转向）")
    p.add_argument("--out-dir", default="logs/demos", help="输出根目录（默认 logs/demos）")
    p.add_argument("--name", default="", help="本次录制子目录名（默认 demo-YYYYMMDD-HHMMSS）")
    p.add_argument("--fps", type=float, default=12.0, help="录像帧率（默认 12 fps，适合光流与小地图分析）")
    p.add_argument(
        "--exe",
        default=",".join(DEFAULT_WOW_EXES),
        help="允许录制的进程名列表（逗号分隔，默认 wow.exe 等）",
    )
    p.add_argument("--max-minutes", type=float, default=30.0, help="最大有效录制分钟数（0=不限，默认 30）")
    p.add_argument("--start-paused", action="store_true", help="启动后先暂停，按 F9 再开始录")
    p.add_argument("--keyframe-sec", type=float, default=4.0, help="定时无损 PNG 关键帧间隔秒数（默认 4 秒，点击/战斗/任务/标记即时另存）")
    p.add_argument("--no-keyframes", action="store_true", help="关闭无损 PNG 关键帧备份（仅保存 mp4）")
    p.add_argument("--no-lamp", action="store_true", help="不实时解码 VisorField 状态灯条")
    p.add_argument("--no-beep", action="store_true", help="关闭开始/暂停/标记提示音")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return run_recorder(args)


if __name__ == "__main__":
    raise SystemExit(main())
