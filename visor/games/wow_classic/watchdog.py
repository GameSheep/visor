"""Anti-deadlock watchdog and candidate cooldown tracking for WoW Classic field execution.

Provides:
- `SelfRecoveryWatchdog`: monitors observable progress across ticks and runs a bounded,
  escalating self-recovery ladder (soft release -> modal/target clear -> spatial unstick
  -> objective/route pivot -> cycle reset) while strictly respecting black-screen and
  active-cast safety gates.
- `CandidateBlacklist`: short-TTL memory of recently rejected screen candidates so the
  agent cycles through alternatives instead of clicking the same non-quest unit forever.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from visor.protocol import Command

from .state import WorldSnapshot

ProgressFingerprint = tuple[Any, ...]


@dataclass(frozen=True)
class WatchdogAction:
    """One concrete self-recovery action emitted by `SelfRecoveryWatchdog`."""

    level: int  # 1=soft_reset, 2=clear_ui_target, 3=spatial_unstick, 4=pivot_objective
    reason: str
    label: str
    command: Command | None
    reset_transient_locks: bool = False
    pivot_objective: bool = False


class SelfRecoveryWatchdog:
    """Global anti-deadlock monitor with bounded, escalating self-recovery.

    Never emits actions when the screen is unverified (`unknown`, `loading`,
    `disconnected`, or HUD hidden) or during legitimate waits (active cast bars,
    active HP/mana regeneration ticks).
    """

    def __init__(
        self,
        *,
        soft_reset_s: float = 15.0,
        clear_ui_s: float = 25.0,
        spatial_unstick_s: float = 35.0,
        pivot_objective_s: float = 48.0,
        cycle_reset_s: float = 65.0,
        action_cooldown_s: float = 2.0,
    ) -> None:
        self.soft_reset_s = float(soft_reset_s)
        self.clear_ui_s = float(clear_ui_s)
        self.spatial_unstick_s = float(spatial_unstick_s)
        self.pivot_objective_s = float(pivot_objective_s)
        self.cycle_reset_s = float(cycle_reset_s)
        self.action_cooldown_s = float(action_cooldown_s)

        self._last_fingerprint: ProgressFingerprint | None = None
        self._stagnant_since: float | None = None
        self._last_level_fired: int = 0
        self._last_action_at: float = -1e9
        self._spatial_step: int = 0
        self.recovery_events: list[dict[str, Any]] = []

    def reset(self, now: float | None = None) -> None:
        self._stagnant_since = float(now) if now is not None else None
        self._last_level_fired = 0

    def fingerprint(
        self, snap: WorldSnapshot, *, current_landmark: str | None = None
    ) -> ProgressFingerprint:
        """Build a coarse progress signature; any meaningful change resets stagnation."""
        quest_sig = tuple(
            (q.title, q.status, tuple((o.current, o.completed) for o in q.objectives))
            for q in snap.quest_bag.quests
        )
        hp_bucket = None if snap.self_state.hp_pct is None else int(snap.self_state.hp_pct // 5)
        tgt_hp_bucket = None if snap.target.hp_pct is None else int(snap.target.hp_pct // 5)
        res_bucket = (
            None if snap.self_state.resource_pct is None else int(snap.self_state.resource_pct // 10)
        )
        return (
            snap.ui.screen_mode,
            snap.ui.zone_name,
            current_landmark,
            snap.self_state.posture,
            snap.self_state.in_combat,
            hp_bucket,
            res_bucket,
            snap.target.name,
            snap.target.alive,
            tgt_hp_bucket,
            snap.quest_bag.bag_free_slots,
            quest_sig,
        )

    def observe(
        self,
        snap: WorldSnapshot,
        *,
        current_landmark: str | None = None,
        legitimate_wait: bool = False,
    ) -> WatchdogAction | None:
        """Observe one frame; return a self-recovery action only if genuinely stagnant."""
        now = float(snap.now)
        mode = snap.ui.screen_mode
        if not snap.ui.hud_visible or mode in ("unknown", "loading", "disconnected"):
            self._stagnant_since = None
            self._last_level_fired = 0
            return None

        if legitimate_wait or (
            snap.self_state.cast_bar is not None
            and (snap.self_state.cast_bar.remaining_s or 0.0) > 0.05
        ):
            self._stagnant_since = now
            self._last_level_fired = 0
            return None

        fp = self.fingerprint(snap, current_landmark=current_landmark)
        if fp != self._last_fingerprint or self._stagnant_since is None:
            self._last_fingerprint = fp
            self._stagnant_since = now
            self._last_level_fired = 0
            return None

        stagnant_s = now - self._stagnant_since
        if stagnant_s < self.soft_reset_s or (now - self._last_action_at) < self.action_cooldown_s:
            return None

        if stagnant_s >= self.cycle_reset_s:
            # Start a fresh recovery cycle instead of ever wedging permanently
            self._stagnant_since = now - self.soft_reset_s
            self._last_level_fired = 0
            stagnant_s = self.soft_reset_s

        action: WatchdogAction | None = None
        if stagnant_s >= self.pivot_objective_s and self._last_level_fired < 4:
            self._last_level_fired = 4
            action = WatchdogAction(
                level=4,
                reason="watchdog_pivot",
                label="长时间无进展，自救切换目标与路线",
                command=Command(op="key_tap", key="RIGHT", hold_ms=320),
                reset_transient_locks=True,
                pivot_objective=True,
            )
        elif stagnant_s >= self.spatial_unstick_s and self._last_level_fired < 3:
            self._last_level_fired = 3
            step_keys = ("SPACE", "S", "E", "Q")
            key = step_keys[self._spatial_step % len(step_keys)]
            self._spatial_step += 1
            action = WatchdogAction(
                level=3,
                reason="watchdog_spatial_unstick",
                label=f"长时间停滞，执行空间脱困动作({key})",
                command=Command(op="key_tap", key=key, hold_ms=380),
                reset_transient_locks=True,
            )
        elif stagnant_s >= self.clear_ui_s and self._last_level_fired < 2:
            self._last_level_fired = 2
            action = WatchdogAction(
                level=2,
                reason="watchdog_clear_ui",
                label="长时间无进展，按 ESC 清理隐藏弹窗或卡住目标",
                command=Command(op="key_tap", key="ESC"),
                reset_transient_locks=True,
            )
        elif self._last_level_fired < 1:
            self._last_level_fired = 1
            action = WatchdogAction(
                level=1,
                reason="watchdog_soft_reset",
                label="检测到短暂停滞，释放按键并重置临时状态锁",
                command=Command(op="stop_all"),
                reset_transient_locks=True,
            )

        if action is not None:
            self._last_action_at = now
            self.recovery_events.append(
                {
                    "t": round(now, 2),
                    "stagnant_s": round(stagnant_s, 1),
                    "level": action.level,
                    "reason": action.reason,
                }
            )
            if len(self.recovery_events) > 64:
                del self.recovery_events[:-64]
        return action


@dataclass
class _RejectedPoint:
    xy: tuple[int, int]
    expires_at: float


@dataclass
class CandidateBlacklist:
    """Short-TTL blacklist preventing repeated clicks on the same rejected candidate."""

    ttl_s: float = 6.0
    radius_px: int = 28
    _entries: list[_RejectedPoint] = field(default_factory=list)

    def _prune(self, now: float) -> None:
        self._entries = [e for e in self._entries if e.expires_at > now]

    def reject(self, xy: tuple[int, int], now: float) -> None:
        self._prune(now)
        self._entries.append(_RejectedPoint(xy=xy, expires_at=float(now) + self.ttl_s))
        if len(self._entries) > 32:
            del self._entries[:-32]

    def is_rejected(self, xy: tuple[int, int], now: float) -> bool:
        self._prune(now)
        rx, ry = xy
        r2 = self.radius_px * self.radius_px
        return any((e.xy[0] - rx) ** 2 + (e.xy[1] - ry) ** 2 <= r2 for e in self._entries)

    def clear(self) -> None:
        self._entries.clear()
