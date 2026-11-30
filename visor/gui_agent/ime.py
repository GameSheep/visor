"""Windows IME controller inspired by uiu-agent/ime_controller.py."""
from __future__ import annotations

import ctypes
import sys
from contextlib import contextmanager
from typing import Iterator

IME_CMODE_ALPHANUMERIC = 0x0000
WM_IME_CONTROL = 0x0283
IMC_SETCONVERSIONMODE = 0x0002


def get_ime_conversion_status(hwnd: int | None = None) -> tuple[int, int] | None:
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    target = hwnd or user32.GetForegroundWindow()
    if not target:
        return None
    try:
        imm32 = ctypes.windll.imm32
        himc = imm32.ImmGetContext(int(target))
        if himc:
            try:
                conv = ctypes.c_ulong()
                sent = ctypes.c_ulong()
                if imm32.ImmGetConversionStatus(himc, ctypes.byref(conv), ctypes.byref(sent)):
                    return int(conv.value), int(sent.value)
            finally:
                imm32.ImmReleaseContext(int(target), himc)
    except Exception:
        pass
    return None


def set_ime_to_english(hwnd: int | None = None) -> bool:
    """Force target/foreground window into English alphanumeric mode."""
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    target = hwnd or user32.GetForegroundWindow()
    if not target:
        return False
    try:
        imm32 = ctypes.windll.imm32
        himc = imm32.ImmGetContext(int(target))
        if himc:
            try:
                imm32.ImmSetConversionStatus(himc, IME_CMODE_ALPHANUMERIC, 0)
                user32.SendMessageW(int(target), WM_IME_CONTROL, IMC_SETCONVERSIONMODE, IME_CMODE_ALPHANUMERIC)
                return True
            finally:
                imm32.ImmReleaseContext(int(target), himc)
        default_ime = imm32.ImmGetDefaultIMEWnd(int(target))
        if default_ime:
            user32.SendMessageW(default_ime, WM_IME_CONTROL, IMC_SETCONVERSIONMODE, IME_CMODE_ALPHANUMERIC)
            return True
    except Exception:
        pass
    return False


@contextmanager
def preserve_ime_mode(hwnd: int | None = None, *, force_english: bool = True) -> Iterator[None]:
    """Temporarily force English IME for automated keystrokes, then restore."""
    if sys.platform != "win32" or not force_english:
        yield
        return
    user32 = ctypes.windll.user32
    target = hwnd or user32.GetForegroundWindow()
    orig = get_ime_conversion_status(target)
    set_ime_to_english(target)
    try:
        yield
    finally:
        if orig is not None and target:
            try:
                imm32 = ctypes.windll.imm32
                himc = imm32.ImmGetContext(int(target))
                if himc:
                    try:
                        imm32.ImmSetConversionStatus(himc, orig[0], orig[1])
                    finally:
                        imm32.ImmReleaseContext(int(target), himc)
            except Exception:
                pass
