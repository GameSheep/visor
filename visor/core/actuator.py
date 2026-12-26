"""Pure HID-compatible action execution layer (zero game API / memory coupling).

Translates semantic `PrimitiveAction` objects into standard `visor.protocol.Command`
streams (keyboard + mouse) suitable for:
  - Windows local foreground executor
  - RP2040 USB HID hardware bridge
  - Raspberry Pi USB gadget HID
  - Dry-run & interactive 3D/2D simulators

Key invariant: `brake()` is non-blocking, idempotent, and immediately releases
every held movement key so the bot can NEVER stay pinned against a wall.
"""

from __future__ import annotations

import logging
from typing import Callable, Protocol

from ..protocol import Command
from .contracts import CoreConfig, PrimitiveAction

log = logging.getLogger(__name__)


_KEY_ALIASES: dict[str, str] = {
    "ESCAPE": "ESC",
    "RETURN": "ENTER",
    " ": "SPACE",
    "SPACEBAR": "SPACE",
    "ARROWLEFT": "LEFT",
    "ARROWRIGHT": "RIGHT",
    "ARROWUP": "UP",
    "ARROWDOWN": "DOWN",
    "BACK": "BACKSPACE",
}

# Intersection of keys cleanly supported by BOTH WindowExecutor and RP2040 hid_bridge.ino
# (deliberately excludes F8/F9 global control hotkeys).
_SAFE_HID_KEYS: frozenset[str] = frozenset(
    [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    + [str(d) for d in range(10)]
    + ["ENTER", "ESC", "BACKSPACE", "TAB", "SPACE", "UP", "DOWN", "LEFT", "RIGHT"]
    + [f"F{i}" for i in range(1, 13) if i not in (8, 9)]
)


def normalize_hid_key(raw: str | None) -> str | None:
    """Normalize a key name to the safe cross-backend HID set, or None if invalid."""
    if not raw:
        return None
    cleaned = str(raw).strip().upper()
    cleaned = _KEY_ALIASES.get(cleaned, cleaned)
    if cleaned in _SAFE_HID_KEYS:
        return cleaned
    return None


class CommandSink(Protocol):
    """Minimal executor protocol satisfied by BaseExecutor, simulators, and mocks."""

    def execute(self, cmd: Command) -> bool: ...


class PureHIDActuator:
    """Non-blocking semantic-to-HID translator with active key-hold tracking."""

    def __init__(
        self,
        sink: CommandSink,
        cfg: CoreConfig,
        *,
        drag_fn: Callable[[str, int, int, int, int], bool] | None = None,
        coord_size: tuple[int, int] | None = None,
    ) -> None:
        self._sink = sink
        self._cfg = cfg
        self._drag_fn = drag_fn
        self._coord_size = coord_size
        self._held_keys: set[str] = set()
        self.commands_sent: int = 0
        # Keyboard turn speed is calibrated live from measured rotation (see observe_turn).
        # A fresh process starts from cfg.key_turn_deg_per_s and adapts after the first turn.
        self._turn_dps: float = max(10.0, float(cfg.key_turn_deg_per_s))
        self._turn_calibrated: bool = False

    def observe_turn(self, yaw_deg: float, hold_s: float) -> None:
        """Self-calibrate keyboard turn speed from a verified turn's measured rotation."""
        if hold_s < 0.05 or abs(yaw_deg) < 4.0:
            return
        measured = max(8.0, min(400.0, abs(yaw_deg) / hold_s))
        if not self._turn_calibrated:
            self._turn_dps = measured
            self._turn_calibrated = True
        else:
            self._turn_dps = 0.60 * self._turn_dps + 0.40 * measured

    @property
    def turn_dps(self) -> float:
        return self._turn_dps

    @property
    def held_keys(self) -> frozenset[str]:
        return frozenset(self._held_keys)

    def _emit(self, cmd: Command) -> bool:
        self.commands_sent += 1
        return bool(self._sink.execute(cmd))

    def _hold_key(self, key: str) -> None:
        k = normalize_hid_key(key)
        if k is None:
            log.warning("忽略不支持的按住键名: %r", key)
            return
        if k not in self._held_keys:
            if self._emit(Command(op="key_down", key=k)):
                self._held_keys.add(k)

    def _release_key(self, key: str) -> None:
        k = key.upper()
        if k in self._held_keys:
            ok = self._emit(Command(op="key_up", key=k))
            self._held_keys.discard(k)
            if not ok:
                # BaseExecutor rate limiter may drop key_up; stop_all bypasses rate limit
                # so a movement key can NEVER stay stuck down!
                self._held_keys.clear()
                self._emit(Command(op="stop_all"))

    def brake(self) -> None:
        """Unbypassable emergency/reflex brake: immediately release all held keys."""
        if self._held_keys:
            for k in list(self._held_keys):
                self._emit(Command(op="key_up", key=k))
            self._held_keys.clear()
        self._emit(Command(op="stop_all"))

    def start_primitive(
        self,
        action: PrimitiveAction,
        frame_w: int,
        frame_h: int,
    ) -> float:
        """Begin executing `action`; returns expected active duration in seconds.

        Continuous primitives (`walk_forward`, `step_back`, `strafe_*`, `turn_*`)
        either hold a key (so the main loop keeps verifying frames every 100ms!)
        or emit a bounded tap/click/drag.
        """
        kind = action.kind

        if kind in ("stop", "done", "wait"):
            self.brake()
            return max(0.15, min(action.duration_s, 1.0)) if kind == "wait" else 0.0

        if kind == "walk_forward":
            self._release_non_matching({"W"})
            self._hold_key("W")
            return max(0.45, min(action.duration_s, 3.5))

        if kind == "step_back":
            self._release_non_matching({"S"})
            self._hold_key("S")
            return max(0.25, min(action.duration_s, 1.5))

        if kind == "strafe_left":
            key = "Q" if self._cfg.control_mode == "3d" else "A"
            self._release_non_matching({key})
            self._hold_key(key)
            return max(0.30, min(action.duration_s, 2.0))

        if kind == "strafe_right":
            key = "E" if self._cfg.control_mode == "3d" else "D"
            self._release_non_matching({key})
            self._hold_key(key)
            return max(0.30, min(action.duration_s, 2.0))

        if kind in ("turn_left", "turn_right"):
            self.brake()
            if self._cfg.control_mode == "2d":
                # 2D games have no 3D camera yaw; map turn requests cleanly to lateral movement
                key = "A" if kind == "turn_left" else "D"
                self._hold_key(key)
                return max(0.30, min(action.duration_s, 1.5))
            sign = -1 if kind == "turn_left" else 1
            # Two ways to express a turn:
            #   angle_deg > 0  -> legacy calibrated angle request (hold = deg / measured turn rate)
            #   angle_deg == 0 -> plain timed key hold: the brain says how long to hold the turn key
            #                     and looks at the next frame to see how far it actually turned.
            angle_mode = bool(action.angle_deg and action.angle_deg > 0)
            deg = max(12.0, min(180.0, action.angle_deg)) if angle_mode else 0.0
            if angle_mode and self._cfg.use_mouse_turn and self._drag_fn is not None and self._cfg.control_mode == "3d":
                cx, cy = frame_w // 2, int(frame_h * 0.45)
                dx = int(round(sign * deg * self._cfg.mouse_px_per_deg))
                self._drag_fn("right", cx, cy, cx + dx, cy)
                return max(0.22, min(0.70, deg / 260.0))
            key = "LEFT" if sign < 0 else "RIGHT"
            if angle_mode:
                hold_s = max(0.06, min(4.20, deg / max(8.0, self._turn_dps)))
            else:
                hold_s = max(0.12, min(4.50, action.duration_s))
            self._hold_key(key)
            return hold_s

        if kind in ("back_and_turn_left", "back_and_turn_right"):
            # Two-phase reflex escape: brief 0.20s un-wedge step back (just enough to clear
            # wall collision mesh without undoing corridor progress!), then clean rotation.
            self._release_non_matching({"S"})
            self._hold_key("S")
            return 0.20

        if kind == "scan_around":
            self.brake()
            if self._cfg.control_mode != "3d":
                return 0.25
            self._hold_key("RIGHT")
            deg = max(60.0, min(180.0, action.angle_deg or 85.0))
            return max(0.10, min(4.20, deg / max(8.0, self._turn_dps)))

        if kind in ("click_norm", "right_click_norm"):
            self.brake()
            u, v = action.target_norm if action.target_norm is not None else (0.5, 0.5)
            u = max(0.02, min(0.98, float(u)))
            v = max(0.02, min(0.98, float(v)))
            cw, ch = self._coord_size if self._coord_size is not None else (frame_w, frame_h)
            px = int(round(u * max(1, cw - 1)))
            py = int(round(v * max(1, ch - 1)))
            btn = "right" if kind == "right_click_norm" else "left"
            self._emit(Command(op="mouse_click", button=btn, x=px, y=py))
            return max(0.25, min(action.duration_s, 1.0))

        if kind == "press_key":
            self.brake()
            key = normalize_hid_key(action.key)
            if key is None:
                log.warning("忽略不支持的按键名 %r，跳过执行", action.key)
                return 0.20
            hold_ms = int(max(45, min(400, action.duration_s * 1000.0 if action.duration_s < 0.4 else 75)))
            self._emit(Command(op="key_tap", key=key, hold_ms=hold_ms))
            return max(0.22, min(action.duration_s, 0.9))

        self.brake()
        return 0.25

    def start_second_phase_turn(
        self,
        action: PrimitiveAction,
        frame_w: int,
        frame_h: int,
    ) -> float:
        """Second phase of `back_and_turn_left/right`: release S, rotate cleanly."""
        self.brake()
        if self._cfg.control_mode == "2d":
            key = "A" if action.kind == "back_and_turn_left" else "D"
            self._hold_key(key)
            return 0.45
        deg = max(8.0, min(180.0, action.angle_deg or 85.0))
        sign = -1 if action.kind == "back_and_turn_left" else 1
        if self._cfg.use_mouse_turn and self._drag_fn is not None and self._cfg.control_mode == "3d":
            cx, cy = frame_w // 2, int(frame_h * 0.45)
            dx = int(round(sign * deg * self._cfg.mouse_px_per_deg))
            self._drag_fn("right", cx, cy, cx + dx, cy)
            return max(0.25, min(0.75, deg / 240.0))
        key = "LEFT" if sign < 0 else "RIGHT"
        hold_s = max(0.08, min(4.20, deg / max(8.0, self._turn_dps)))
        self._hold_key(key)
        return hold_s

    def finish_primitive(self) -> None:
        """Cleanly release held movement keys and clear hardware hold watchdog."""
        if not self._held_keys:
            return
        for k in list(self._held_keys):
            self._emit(Command(op="key_up", key=k))
        self._held_keys.clear()
        # Follow final release with `stop_all`:
        #   1) bypasses BaseExecutor ActionRateLimiter (prevents stuck keys)
        #   2) resets RP2040 firmware `hold_dirty = false` (prevents spurious 5s watchdog)
        self._emit(Command(op="stop_all"))

    def _release_non_matching(self, keep: set[str]) -> None:
        for k in list(self._held_keys):
            if k not in keep:
                self._release_key(k)
