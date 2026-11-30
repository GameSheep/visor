"""Tier-0 Spinal Reflex / Instinct Layer (`InstinctLayer`) for Desktop & Game Agents.

Completes the 3-tier human-like nervous architecture:
  1. **Spinal Cord / Instinct (`InstinctLayer`, <2ms, highest priority, zero LLM)**:
     - Preempts or transparently maintains homeostasis before the cerebellum/cerebrum even runs.
     - Innate desktop reflexes: human takeover emergency yield, cloud-PC anti-lock mouse jiggle,
       accidental F1 Help window dismissal, console QuickEdit click shield.
     - Innate game reflexes: critical-HP emergency heal, boss danger-flash dodge, wall-stuck /
       frozen-frame automatic reset (`unstuck_reset`).
     - **Pain-to-Reflex Conditioning (`record_pain_event` / `promote_conditioned_reflex`)**:
       when the Cerebrum (Brain / `SelfEvolver` / `StrategyEvolver`) suffers the same painful
       interruption repeatedly, it solidifies a strictly safe conditioned reflex persisted to disk.
  2. **Cerebellum (`router.py` 0ms gates, `skills.py`, `codeact.py`, `game_rl.py`, 5–50ms)**:
     - Practiced, fluid, zero-LLM skills & CPU policies.
  3. **Cerebrum (`deepseek-flash`, `completion_judge.py`, `strategy_evolver.py`, 0.8–5s)**:
     - Novel reasoning, visual verification, post-task summary, and evolutionary optimization.
"""
from __future__ import annotations

import enum
import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

log = logging.getLogger(__name__)


class InstinctPriority(int, enum.Enum):
    """Spinal reflex priority bands (higher preempts lower)."""

    CONDITIONED = 40  # Learned pain-to-reflex rules promoted from repeated pitfalls
    UNSTUCK = 60      # Freeze / wall-stuck recovery
    HOMEOSTASIS = 80  # Session/environment maintenance (anti-lock jiggle, stray help tab)
    SURVIVAL = 100    # Emergency yield, lethal-HP survival, hard safety shield


# Strict safety whitelist: conditioned reflexes may ONLY execute non-destructive safe actions!
_SAFE_CONDITIONED_ACTION_KINDS: frozenset[str] = frozenset({
    "jiggle_mouse",
    "hotkey",
    "game_action",
    "dismiss_window",
})

_SAFE_CONDITIONED_HOTKEYS: frozenset[str] = frozenset({
    "escape",
    "esc",
    "r",
    "space",
    "f",
    "ctrl+w",
    "alt+f4",
    "enter",
})


@dataclass
class InstinctSignal:
    """Compact <1ms sensory snapshot inspected by all spinal reflex rules."""

    domain: str = "desktop"  # "desktop" | "game"
    active_window: str = ""
    goal: str = ""
    observations_text: str = ""
    state: dict[str, Any] = field(default_factory=dict)
    human_active: bool = False
    stale_frame_s: float = 0.0
    hp_ratio: float | None = None
    speed: float | None = None
    proposed_action: dict[str, Any] | None = None
    timestamp: float = field(default_factory=time.monotonic)


@dataclass
class InstinctResponse:
    """Concrete reflex triggered by an `InstinctRule`."""

    reflex_name: str
    priority: int
    action_kind: str  # halt | jiggle_mouse | hotkey | dismiss_window | game_action | block_action
    payload: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    preempt_step: bool = False
    source: str = "innate"  # innate | conditioned
    executed: bool = False
    exec_detail: str = ""

    def summary(self) -> str:
        tag = "抢占" if self.preempt_step else "后台稳态"
        return f"[{self.reflex_name}|{tag}|p={self.priority}] {self.reason}" + (
            f" -> {self.exec_detail}" if self.exec_detail else ""
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InstinctRule:
    """One deterministic spinal reflex rule with cooldown & fire accounting."""

    name: str
    priority: int
    domain: str  # "desktop" | "game" | "any"
    cooldown_s: float
    predicate: Callable[[InstinctSignal], InstinctResponse | None]
    source: str = "innate"
    description: str = ""
    fire_count: int = 0
    last_fired_mono: float = -1e9
    spec: dict[str, Any] = field(default_factory=dict)  # serializable spec for conditioned rules


class InstinctLayer:
    """Unified Tier-0 spinal reflex engine shared by desktop GUI agents and real-time game runtimes."""

    def __init__(
        self,
        *,
        store_path: str | Path | None = None,
        load_conditioned: bool = True,
    ) -> None:
        self._rules: dict[str, InstinctRule] = {}
        self._pain_counts: dict[str, int] = {}
        self._lock = threading.Lock()
        self.store_path: Path | None = Path(store_path) if store_path else None
        self.event_log: list[dict[str, Any]] = []
        if load_conditioned and self.store_path is not None and self.store_path.exists():
            self._load_conditioned()

    def register(self, rule: InstinctRule) -> None:
        with self._lock:
            self._rules[rule.name] = rule

    def unregister(self, name: str) -> bool:
        with self._lock:
            return self._rules.pop(name, None) is not None

    def list_rules(self) -> list[InstinctRule]:
        with self._lock:
            return sorted(self._rules.values(), key=lambda r: (-int(r.priority), r.name))

    def list_conditioned_specs(self) -> list[dict[str, Any]]:
        """Return serializable specs for all learned/human-promoted conditioned reflexes."""
        return [dict(r.spec) for r in self.list_rules() if r.source == "conditioned" and r.spec]

    def remove_conditioned_reflex(self, name: str) -> tuple[bool, str]:
        """Remove a conditioned reflex and persist to disk (innate survival reflexes cannot be deleted)."""
        clean = str(name or "").strip()
        if not clean:
            return False, "反射名称不能为空"
        with self._lock:
            rule = self._rules.get(clean)
            if rule is None:
                return False, f"未找到条件反射 `{clean}`"
            if rule.source != "conditioned":
                return False, f"安全限制：`{clean}` 为先天生存反射，不可删除"
            self._rules.pop(clean, None)
        self._save_conditioned()
        return True, f"已删除条件反射 `{clean}`"

    def evaluate(self, signal: InstinctSignal) -> list[InstinctResponse]:
        """Run all matching rules in descending priority order (<1ms, pure deterministic)."""
        now = float(signal.timestamp or time.monotonic())
        triggered: list[InstinctResponse] = []
        with self._lock:
            ordered = sorted(self._rules.values(), key=lambda r: (-int(r.priority), r.name))
        for rule in ordered:
            if rule.domain != "any" and rule.domain != signal.domain:
                continue
            if rule.cooldown_s > 0 and (now - rule.last_fired_mono) < rule.cooldown_s:
                continue
            try:
                resp = rule.predicate(signal)
            except Exception as exc:  # noqa: BLE001
                log.debug("Instinct rule %s error: %s", rule.name, exc)
                continue
            if resp is None:
                continue
            with self._lock:
                rule.last_fired_mono = now
                rule.fire_count += 1
            triggered.append(resp)
            if resp.preempt_step:
                break
        return triggered

    # ------------------------------------------------------------------ Desktop Execution Hook

    def react_desktop(self, signal: InstinctSignal, driver: Any) -> list[InstinctResponse]:
        """Evaluate & execute desktop spinal reflexes directly against `driver` (<5ms)."""
        responses = self.evaluate(signal)
        for resp in responses:
            if resp.action_kind == "halt":
                if hasattr(driver, "release_all"):
                    try:
                        driver.release_all()
                    except Exception:  # noqa: BLE001
                        pass
                resp.executed = True
                resp.exec_detail = "已立即释放全部键鼠控制权"
            elif resp.action_kind == "jiggle_mouse":
                # Subtle 3px back-and-forth cursor nudge resets idle/lock timers without clicking anything!
                desktop_obj = getattr(driver, "desktop", None)
                move_fn = getattr(desktop_obj, "move", None) if desktop_obj is not None else None
                cur_fn = getattr(driver, "cursor_pos", None)
                if callable(move_fn) and callable(cur_fn):
                    try:
                        cx, cy = cur_fn()
                        dx = int(resp.payload.get("dx", 3))
                        move_fn(max(2, cx + dx), max(2, cy))
                        time.sleep(0.02)
                        move_fn(max(2, cx), max(2, cy))
                        resp.executed = True
                        resp.exec_detail = f"已轻晃鼠标 ({cx},{cy}) 防止锁屏"
                    except Exception as exc:  # noqa: BLE001
                        resp.exec_detail = f"轻晃失败({type(exc).__name__})"
                else:
                    resp.executed = True
                    resp.exec_detail = "已触发防锁屏微动信号"
            elif resp.action_kind in ("hotkey", "dismiss_window"):
                keys_str = str(resp.payload.get("keys") or ("alt+f4" if resp.action_kind == "dismiss_window" else "escape"))
                press_fn = getattr(driver, "_press_keys", None)
                if callable(press_fn):
                    try:
                        parts = [k.strip().upper() for k in keys_str.split("+") if k.strip()]
                        press_fn(*parts, detail=f"本能反应:{resp.reflex_name}")
                        time.sleep(0.18)
                        if hasattr(driver, "_invalidate_caches"):
                            driver._invalidate_caches(clear_tabs=False)
                        resp.executed = True
                        resp.exec_detail = f"已本能发送 {keys_str}"
                    except Exception as exc:  # noqa: BLE001
                        resp.exec_detail = f"按键失败({type(exc).__name__})"
                elif hasattr(driver, "execute"):
                    from .gui_agent.actions import AgentAction

                    ok, note = driver.execute(AgentAction(action="hotkey", keys=keys_str, confidence=0.95))
                    resp.executed = bool(ok)
                    resp.exec_detail = note or f"hotkey {keys_str}"
            elif resp.action_kind == "block_action":
                resp.executed = True
                resp.exec_detail = "已在脊髓层拦截高风险/误触动作"

            self._record_event(resp)
        return responses

    # ------------------------------------------------------------------ Game Execution Hook

    def react_game(
        self,
        signal: InstinctSignal,
        dispatcher: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> InstinctResponse | None:
        """Evaluate & dispatch highest-priority game spinal reflex (<1ms)."""
        responses = self.evaluate(signal)
        if not responses:
            return None
        top = responses[0]
        if top.action_kind == "game_action" and dispatcher is not None:
            act_name = str(top.payload.get("action") or "")
            act_args = dict(top.payload.get("args") or {})
            if act_name:
                try:
                    out = dispatcher(act_name, act_args)
                    top.executed = True
                    top.exec_detail = f"已执行 {act_name} ({str(out)[:48]})"
                except Exception as exc:  # noqa: BLE001
                    top.exec_detail = f"执行异常({type(exc).__name__})"
        self._record_event(top)
        return top

    # ------------------------------------------------------------------ Brain -> Spinal Cord Conditioning ("痛觉固化")

    def promote_conditioned_reflex(
        self,
        name: str,
        *,
        trigger_keywords: Sequence[str],
        action_kind: str,
        payload: dict[str, Any],
        domain: str = "desktop",
        reason: str = "",
        window_keywords: Sequence[str] = (),
        cooldown_s: float = 6.0,
        preempt_step: bool = False,
    ) -> tuple[bool, str]:
        """Solidify a recurring painful lesson from the Brain into a persistent safe Conditioned Reflex."""
        clean_name = str(name or "").strip()
        if not clean_name:
            return False, "条件反射名称不能为空"
        if action_kind not in _SAFE_CONDITIONED_ACTION_KINDS:
            return False, f"安全限制：不允许将 `{action_kind}` 固化为本能反射"
        if action_kind == "hotkey":
            k_norm = str(payload.get("keys") or "").strip().casefold().replace(" ", "")
            if k_norm not in _SAFE_CONDITIONED_HOTKEYS:
                return False, f"安全限制：快捷键 `{k_norm}` 不在安全本能白名单内"
        kws = [str(k).strip().casefold() for k in trigger_keywords if str(k).strip()]
        win_kws = [str(k).strip().casefold() for k in window_keywords if str(k).strip()]
        if not kws and not win_kws:
            return False, "条件反射必须至少指定一个触发关键词或窗口关键词"

        spec = {
            "name": clean_name,
            "domain": domain,
            "trigger_keywords": kws,
            "window_keywords": win_kws,
            "action_kind": action_kind,
            "payload": dict(payload),
            "reason": reason or f"由大脑痛觉固化生成的条件反射：{clean_name}",
            "cooldown_s": float(cooldown_s),
            "preempt_step": bool(preempt_step),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        rule = self._rule_from_conditioned_spec(spec)
        self.register(rule)
        self._save_conditioned()
        return True, f"已固化条件反射 `{clean_name}`"

    def record_pain_event(
        self,
        pain_sig: str,
        *,
        trigger_keywords: Sequence[str],
        action_kind: str,
        payload: dict[str, Any],
        domain: str = "desktop",
        reason: str = "",
        window_keywords: Sequence[str] = (),
        threshold: int = 2,
    ) -> tuple[bool, str]:
        """Accumulate recurring pain events; auto-promote to Conditioned Reflex once count >= threshold."""
        key = str(pain_sig or "").strip()
        if not key:
            return False, "pain_sig 为空"
        with self._lock:
            self._pain_counts[key] = self._pain_counts.get(key, 0) + 1
            cnt = self._pain_counts[key]
        if cnt < max(1, int(threshold)):
            return False, f"痛觉累计 {cnt}/{threshold}，尚未达到固化阈值"
        return self.promote_conditioned_reflex(
            f"cond_{key[:36]}",
            trigger_keywords=trigger_keywords,
            action_kind=action_kind,
            payload=payload,
            domain=domain,
            reason=reason or f"同类阻断连续触发 {cnt} 次，已自动固化为本能反应",
            window_keywords=window_keywords,
        )

    @staticmethod
    def _rule_from_conditioned_spec(spec: dict[str, Any]) -> InstinctRule:
        kws = [str(k).casefold() for k in (spec.get("trigger_keywords") or [])]
        win_kws = [str(k).casefold() for k in (spec.get("window_keywords") or [])]
        r_name = str(spec["name"])
        a_kind = str(spec["action_kind"])
        payload = dict(spec.get("payload") or {})
        reason = str(spec.get("reason") or r_name)
        preempt = bool(spec.get("preempt_step", False))

        def _pred(sig: InstinctSignal) -> InstinctResponse | None:
            win_low = (sig.active_window or "").casefold()
            obs_low = (sig.observations_text or "").casefold()
            if win_kws and not any(w in win_low for w in win_kws):
                return None
            if kws and not any(k in obs_low or k in win_low for k in kws):
                return None
            return InstinctResponse(
                reflex_name=r_name,
                priority=int(InstinctPriority.CONDITIONED),
                action_kind=a_kind,
                payload=dict(payload),
                reason=reason,
                preempt_step=preempt,
                source="conditioned",
            )

        return InstinctRule(
            name=r_name,
            priority=int(InstinctPriority.CONDITIONED),
            domain=str(spec.get("domain") or "desktop"),
            cooldown_s=float(spec.get("cooldown_s", 6.0)),
            predicate=_pred,
            source="conditioned",
            description=reason,
            spec=dict(spec),
        )

    def _save_conditioned(self) -> None:
        if self.store_path is None:
            return
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            specs = [r.spec for r in self.list_rules() if r.source == "conditioned" and r.spec]
            self.store_path.write_text(json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _load_conditioned(self) -> None:
        if self.store_path is None or not self.store_path.exists():
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for spec in raw:
                    if isinstance(spec, dict) and spec.get("name") and spec.get("action_kind") in _SAFE_CONDITIONED_ACTION_KINDS:
                        self.register(self._rule_from_conditioned_spec(spec))
        except Exception:  # noqa: BLE001
            pass

    def _record_event(self, resp: InstinctResponse) -> None:
        with self._lock:
            self.event_log.append({"ts": time.strftime("%H:%M:%S"), **resp.to_dict()})
            if len(self.event_log) > 100:
                self.event_log = self.event_log[-100:]

    def stats(self) -> dict[str, Any]:
        rules = self.list_rules()
        return {
            "total_rules": len(rules),
            "innate_rules": sum(1 for r in rules if r.source == "innate"),
            "conditioned_rules": sum(1 for r in rules if r.source == "conditioned"),
            "total_fires": sum(r.fire_count for r in rules),
            "by_rule": {r.name: r.fire_count for r in rules if r.fire_count > 0},
        }

    # ------------------------------------------------------------------ Built-in Innate Reflex Presets

    @classmethod
    def default_desktop(
        cls,
        *,
        store_path: str | Path | None = None,
        enabled: bool = True,
        anti_lock_enabled: bool = True,
        auto_dismiss_help: bool = True,
        console_click_shield: bool = True,
    ) -> "InstinctLayer":
        """Create an InstinctLayer preloaded with essential Windows desktop survival & homeostasis reflexes."""
        layer = cls(store_path=store_path, load_conditioned=bool(enabled))
        if not enabled:
            return layer

        # 1. Human takeover survival reflex (highest priority)
        def _human_yield(sig: InstinctSignal) -> InstinctResponse | None:
            if not sig.human_active:
                return None
            return InstinctResponse(
                reflex_name="innate_human_takeover",
                priority=int(InstinctPriority.SURVIVAL),
                action_kind="halt",
                reason="检测到用户接管键鼠，脊髓层立即松开全部按键并暂停",
                preempt_step=True,
            )

        # 2. Cloud-PC / Idle Lock-Screen anti-lock homeostasis reflex
        #    (Directly prevents the "移动云电脑锁屏提示：18s后自动锁屏，请滑动鼠标" toast!)
        def _cloud_pc_anti_lock(sig: InstinctSignal) -> InstinctResponse | None:
            obs_low = (sig.observations_text or "").casefold()
            win_low = (sig.active_window or "").casefold()
            hay = obs_low + " " + win_low
            if any(k in hay for k in ("锁屏提示", "自动锁屏", "即将锁屏", "请滑动鼠标", "云电脑锁屏")):
                return InstinctResponse(
                    reflex_name="innate_cloud_pc_anti_lock",
                    priority=int(InstinctPriority.HOMEOSTASIS),
                    action_kind="jiggle_mouse",
                    payload={"dx": 3},
                    reason="检测到云电脑锁屏倒计时，本能轻晃鼠标维持在线会话",
                    preempt_step=False,
                )
            return None

        # 3. Accidental Windows F1 Help browser popup dismissal (e.g. "get help with file explorer in windows 11")
        def _accidental_help_dismiss(sig: InstinctSignal) -> InstinctResponse | None:
            win_low = (sig.active_window or "").casefold()
            goal_low = (sig.goal or "").casefold()
            if any(k in goal_low for k in ("help", "帮助", "edge")):
                return None
            if (
                "get help with file explorer" in win_low
                or ("microsoft edge" in win_low and "windows 11" in win_low and "help" in win_low)
                or ("获取帮助" in win_low and "文件资源管理器" in win_low)
            ):
                return InstinctResponse(
                    reflex_name="innate_accidental_win_help",
                    priority=int(InstinctPriority.HOMEOSTASIS) - 5,
                    action_kind="dismiss_window",
                    payload={"keys": "alt+f4"},
                    reason="检测到误触发的 Windows 帮助窗口抢占前台，本能关闭以恢复原任务",
                    preempt_step=False,
                )
            return None

        # 4. Console QuickEdit click shield (spinal block before clicking runner PowerShell)
        def _console_shield(sig: InstinctSignal) -> InstinctResponse | None:
            act = sig.proposed_action
            if not isinstance(act, dict) or act.get("action") != "click_element":
                return None
            win_low = (sig.active_window or "").casefold()
            goal_low = (sig.goal or "").casefold()
            if any(w in goal_low for w in ("powershell", "cmd", "终端", "命令行")):
                return None
            if any(c in win_low for c in ("windows powershell", "cmd.exe", "命令提示符")):
                return InstinctResponse(
                    reflex_name="innate_console_click_shield",
                    priority=int(InstinctPriority.SURVIVAL) - 5,
                    action_kind="block_action",
                    reason="前台为控制台窗口，本能拦截点击动作以防触发 QuickEdit 冻结输出",
                    preempt_step=True,
                )
            return None

        layer.register(InstinctRule("innate_human_takeover", int(InstinctPriority.SURVIVAL), "desktop", 0.5, _human_yield, description="用户接管瞬时松键"))
        if anti_lock_enabled:
            layer.register(InstinctRule("innate_cloud_pc_anti_lock", int(InstinctPriority.HOMEOSTASIS), "desktop", 15.0, _cloud_pc_anti_lock, description="云电脑防锁屏微动"))
        if auto_dismiss_help:
            layer.register(InstinctRule("innate_accidental_win_help", int(InstinctPriority.HOMEOSTASIS) - 5, "desktop", 8.0, _accidental_help_dismiss, description="关闭误触 Windows 帮助页"))
        if console_click_shield:
            layer.register(InstinctRule("innate_console_click_shield", int(InstinctPriority.SURVIVAL) - 5, "desktop", 0.5, _console_shield, description="防点击控制台触发 QuickEdit"))
        return layer

    @classmethod
    def default_game(
        cls,
        *,
        hp_threshold: float = 0.28,
        stuck_seconds: float = 1.5,
        store_path: str | Path | None = None,
    ) -> "InstinctLayer":
        """Create an InstinctLayer preloaded with real-time game survival & unstuck spinal reflexes."""
        layer = cls(store_path=store_path)

        # 1. Critical HP emergency heal/shield
        def _low_hp(sig: InstinctSignal) -> InstinctResponse | None:
            hp = sig.hp_ratio if sig.hp_ratio is not None else sig.state.get("hp_ratio")
            if isinstance(hp, (int, float)) and 0.0 < float(hp) < float(hp_threshold):
                return InstinctResponse(
                    reflex_name="innate_game_critical_hp",
                    priority=int(InstinctPriority.SURVIVAL),
                    action_kind="game_action",
                    payload={"action": "emergency_heal", "args": {"hp_ratio": round(float(hp), 3)}},
                    reason=f"血量危险 ({float(hp):.0%} < {hp_threshold:.0%})，脊髓层抢占回血",
                    preempt_step=True,
                )
            return None

        # 2. Lethal danger flash / boss telegraph dodge
        def _danger_dodge(sig: InstinctSignal) -> InstinctResponse | None:
            if bool(sig.state.get("danger_flash")):
                return InstinctResponse(
                    reflex_name="innate_game_danger_dodge",
                    priority=int(InstinctPriority.SURVIVAL) - 5,
                    action_kind="game_action",
                    payload={"action": "dodge_roll", "args": {}},
                    reason="检测到高危红光/大招前摇，脊髓层本能翻滚闪避",
                    preempt_step=True,
                )
            return None

        # 3. Wall-stuck / frozen-screen recovery (essential for racing & 3D action games!)
        def _stuck_reset(sig: InstinctSignal) -> InstinctResponse | None:
            stalled = sig.stale_frame_s >= float(stuck_seconds)
            zero_speed = sig.speed is not None and float(sig.speed) < 2.0 and sig.stale_frame_s >= max(0.8, float(stuck_seconds) * 0.75)
            if stalled or zero_speed:
                return InstinctResponse(
                    reflex_name="innate_game_stuck_recovery",
                    priority=int(InstinctPriority.UNSTUCK),
                    action_kind="game_action",
                    payload={"action": "unstuck_reset", "args": {"stale_s": round(sig.stale_frame_s, 2)}},
                    reason=f"画面/车速连续停滞 {sig.stale_frame_s:.1f}s（疑似撞墙卡死），本能复位脱困",
                    preempt_step=True,
                )
            return None

        layer.register(InstinctRule("innate_game_critical_hp", int(InstinctPriority.SURVIVAL), "game", 1.0, _low_hp, description="危急血量抢占回血"))
        layer.register(InstinctRule("innate_game_danger_dodge", int(InstinctPriority.SURVIVAL) - 5, "game", 0.8, _danger_dodge, description="致命红光本能闪避"))
        layer.register(InstinctRule("innate_game_stuck_recovery", int(InstinctPriority.UNSTUCK), "game", 2.5, _stuck_reset, description="卡墙/静止本能复位"))
        return layer
