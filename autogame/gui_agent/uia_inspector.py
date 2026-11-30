"""Universal Windows UIA Control Inspector & Set-of-Marks (SoM) Grounding.

Adapted from Microsoft UFO (`ufo/automator/ui_control/inspector.py` & `screenshot.py`):
- Uses a persistent streaming PowerShell UIA worker (`read_window_controls.ps1 -Stream`)
  with `CacheRequest` batched reads to inspect interactive controls (Button, Edit, MenuItem,
  ListItem, TabItem, CheckBox, ComboBox, TreeItem, Hyperlink) across ANY Windows app
  (VS Code, Notepad++, Explorer, Save-As dialogs, Settings, Excel, QQ, WeChat, etc.).
- Assigns deterministic 1-based `#id` labels so the model can click controls via semantic
  name OR `#id` (e.g. `click_element('#3')` or `click_element('[#3] 信任')`) without ever
  emitting raw pixel coordinates.
- Includes `annotate_som_frame()` for Set-of-Marks visual overlays and `print_window_bgr()`
  (UFO's RDP-safe `PrintWindow(PW_RENDERFULLCONTENT=2)` fallback when `BitBlt` fails).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .locator import LocatedElement

CONTROLS_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "read_window_controls.ps1"


@dataclass
class UIAControl:
    id: int
    control_type: str
    name: str
    cx: int
    cy: int
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    value: str = ""

    def format_compact(self) -> str:
        val_part = f"[值:{self.value[:18]}]" if self.value else ""
        return f"[#{self.id} {self.control_type}] {self.name[:26]}{val_part}"


def _decode_ps(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", "replace")


class WindowControlInspector:
    """Persistent streaming UIA control inspector for arbitrary Windows foreground apps."""

    def __init__(self, script_path: Path | None = None, *, cache_ttl_s: float = 2.0) -> None:
        self.script_path = script_path or CONTROLS_SCRIPT
        self.cache_ttl_s = float(cache_ttl_s)
        self._proc: subprocess.Popen | None = None
        self._queue: queue.Queue[bytes] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._cache: tuple[int, float, list[UIAControl]] = (0, 0.0, [])
        self._lock = threading.Lock()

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
            self._queue = queue.Queue()
            proc = self._proc

            def _pump() -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._queue.put(line)
                self._queue.put(b"")

            self._reader_thread = threading.Thread(target=_pump, daemon=True)
            self._reader_thread.start()
            return True
        except OSError:
            self._proc = None
            return False

    def invalidate(self) -> None:
        self._cache = (0, 0.0, [])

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

    def inspect(self, hwnd: int, *, fresh: bool = False, timeout_s: float = 3.5) -> list[UIAControl]:
        """Inspect visible interactive controls of `hwnd` via batched UIA CacheRequest."""
        if not hwnd:
            return []
        now = time.monotonic()
        c_hwnd, c_ts, c_rows = self._cache
        if not fresh and c_hwnd == hwnd and c_rows and (now - c_ts) < self.cache_ttl_s:
            return list(c_rows)

        with self._lock:
            if not self._ensure_started():
                return []
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(f"{int(hwnd)}\n".encode("ascii"))
                self._proc.stdin.flush()
                raw = self._queue.get(timeout=timeout_s)
                if not raw:
                    raise BrokenPipeError("uia control stream closed")
                data = json.loads(_decode_ps(raw) or "{}")
            except (OSError, ValueError, queue.Empty):
                self.close()
                return []

        controls: list[UIAControl] = []
        for item in (data.get("controls") or []) if isinstance(data, dict) else []:
            if not isinstance(item, dict):
                continue
            cx, cy = int(item.get("cx") or 0), int(item.get("cy") or 0)
            if cx <= 0 and cy <= 0:
                continue
            raw_box = item.get("bbox") or [cx - 10, cy - 10, cx + 10, cy + 10]
            bbox = (int(raw_box[0]), int(raw_box[1]), int(raw_box[2]), int(raw_box[3]))
            controls.append(
                UIAControl(
                    id=int(item.get("id") or (len(controls) + 1)),
                    control_type=str(item.get("type") or "Control"),
                    name=str(item.get("name") or "").strip(),
                    cx=cx,
                    cy=cy,
                    bbox=bbox,
                    value=str(item.get("value") or ""),
                )
            )
        self._cache = (hwnd, now, controls)
        return list(controls)

    def resolve_target(self, target: str, controls: list[UIAControl] | None = None) -> LocatedElement | None:
        """Resolve either a Set-of-Marks `#id` (e.g. `#3`, `[#3] 信任`) or semantic control name."""
        pool = controls if controls is not None else self._cache[2]
        if not pool:
            return None
        raw = str(target or "").strip()
        if not raw:
            return None

        # 1. Explicit Set-of-Marks ID match: "#3", "[#3]", "[#3 Button] 信任", "控件#3"
        m_id = re.search(r"#(\d{1,3})\b", raw)
        if m_id:
            want_id = int(m_id.group(1))
            hit_id = next((c for c in pool if c.id == want_id), None)
            if hit_id is not None:
                return LocatedElement(
                    tier="uia",
                    name=f"#{hit_id.id} {hit_id.name}",
                    cx=hit_id.cx,
                    cy=hit_id.cy,
                    bbox=hit_id.bbox,
                    score=1.0,
                )

        # 2. Semantic exact / substring / suffix ("描述 - 按钮名") / fuzzy match
        clean = raw.lstrip("#").strip() if not m_id else raw
        for suffix in ("按钮", "输入框", "菜单", "标签", "选项", "图标"):
            if clean.endswith(suffix) and len(clean) > len(suffix):
                clean = clean[: -len(suffix)].strip()
        key = clean.casefold()

        probes = [key]
        if " - " in raw or "：" in raw or ":" in raw:
            tail = re.split(r"\s+-\s+|[：:]", raw)[-1].strip().casefold()
            if len(tail) >= 2 and tail not in probes:
                probes.append(tail)

        # Prefer exact match first, and among substring matches prefer clickable buttons/items over ComboBox/Text
        _ACTION_TYPES = frozenset({"Button", "MenuItem", "TabItem", "Hyperlink", "ListItem", "CheckBox"})
        for probe in probes:
            exact = next((c for c in pool if c.name.casefold() == probe), None)
            if exact is not None:
                return LocatedElement(tier="uia", name=exact.name, cx=exact.cx, cy=exact.cy, bbox=exact.bbox, score=1.0)
        for probe in probes:
            sub_btn = next(
                (c for c in pool if probe and probe in c.name.casefold() and c.control_type in _ACTION_TYPES),
                None,
            )
            if sub_btn is not None:
                return LocatedElement(tier="uia", name=sub_btn.name, cx=sub_btn.cx, cy=sub_btn.cy, bbox=sub_btn.bbox, score=0.94)
            sub = next((c for c in pool if probe and probe in c.name.casefold()), None)
            if sub is not None:
                return LocatedElement(tier="uia", name=sub.name, cx=sub.cx, cy=sub.cy, bbox=sub.bbox, score=0.90)

        # 3. Fuzzy score fallback for minor Chinese/English phrasing differences
        from .router import fuzzy_text_score

        best: tuple[float, UIAControl] | None = None
        for c in pool:
            sc = fuzzy_text_score(key, c.name)
            if sc >= 0.65 and (best is None or sc > best[0]):
                best = (sc, c)
        if best is not None:
            sc, c = best
            return LocatedElement(tier="uia", name=c.name, cx=c.cx, cy=c.cy, bbox=c.bbox, score=sc)
        return None


def format_controls_observation(controls: list[UIAControl], *, limit: int = 35) -> str:
    """Format native UIA controls into a compact observation line for local & cloud models."""
    if not controls:
        return ""
    body = " | ".join(c.format_compact() for c in controls[:limit])
    return f"窗口原生控件(UIA, 可直接 click_element '#编号' 或控件名): {body}"


def annotate_som_frame(frame: np.ndarray | None, controls: list[UIAControl], *, limit: int = 40) -> np.ndarray | None:
    """Draw Microsoft UFO Set-of-Marks numbered bounding boxes (`#1`, `#2`, ...) onto a screenshot copy."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or not controls:
        return frame
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    for c in controls[:limit]:
        x1, y1, x2, y2 = c.bbox
        x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        x2, y2 = max(0, min(w - 1, x2)), max(0, min(h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        color = (0, 180, 255) if c.control_type == "Edit" else (40, 200, 60)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        tag = f"#{c.id}"
        ty = max(14, y1 - 2)
        cv2.rectangle(canvas, (x1, max(0, ty - 14)), (min(w - 1, x1 + 8 * len(tag) + 6), ty + 2), (20, 20, 20), -1)
        cv2.putText(canvas, tag, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def print_window_bgr(hwnd: int) -> np.ndarray | None:
    """RDP-safe Win32 PrintWindow(PW_RENDERFULLCONTENT=2) fallback adapted from Microsoft UFO screenshot.py."""
    if not hwnd:
        return None
    try:
        user = ctypes.WinDLL("user32", use_last_error=True)
        gdi = ctypes.WinDLL("gdi32", use_last_error=True)
        rect = wt.RECT()
        if not user.GetWindowRect(wt.HWND(hwnd), ctypes.byref(rect)):
            return None
        w = int(rect.right - rect.left)
        h = int(rect.bottom - rect.top)
        if w < 32 or h < 32 or w > 8192 or h > 4320:
            return None
        srcdc = user.GetWindowDC(wt.HWND(hwnd))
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
                # PW_RENDERFULLCONTENT = 2, fallback PW_CLIENTONLY = 1
                ok = user.PrintWindow(wt.HWND(hwnd), memdc, 2) or user.PrintWindow(wt.HWND(hwnd), memdc, 1)
                if not ok:
                    return None

                class _BMI(ctypes.Structure):
                    _fields_ = [
                        ("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                        ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                        ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG),
                        ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD),
                    ]

                bmi = _BMI(biSize=ctypes.sizeof(_BMI), biWidth=w, biHeight=-h, biPlanes=1, biBitCount=32)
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
            user.ReleaseDC(wt.HWND(hwnd), srcdc)
    except Exception:  # noqa: BLE001
        return None
