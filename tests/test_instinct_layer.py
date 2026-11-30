"""Tests for Tier-0 Spinal Reflex / InstinctLayer (desktop homeostasis, game reflexes, pain conditioning)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from autogame.game_plugins import RealtimeARPGPlugin
from autogame.game_runtime import AsyncGameEnv, GameExperienceStore
from autogame.gui_agent import (
    AgentAction,
    GuiAgentExecutor,
    InstinctLayer,
    InstinctPriority,
    InstinctSignal,
    SkillLibrary,
)


@dataclass
class _MockDesktopDriver:
    window: str = "网易邮箱6.0版 - Google Chrome"
    obs_lines: list[str] = field(default_factory=list)
    moved_points: list[tuple[int, int]] = field(default_factory=list)
    pressed_keys: list[tuple[str, ...]] = field(default_factory=list)
    tick: int = 0

    def __post_init__(self) -> None:
        self.desktop = self

    def move(self, x: int, y: int) -> None:
        self.moved_points.append((x, y))

    def _press_keys(self, *keys: str, detail: str = "") -> None:
        self.pressed_keys.append(tuple(keys))
        if tuple(keys) == ("ALT", "F4"):
            self.window = "Notepad++"

    def active_window(self) -> str:
        return self.window

    def screenshot(self) -> np.ndarray:
        frame = np.zeros((24, 24, 3), dtype=np.uint8)
        frame[:, :, 2] = (self.tick * 47) % 255
        return frame

    def observe_elements(self) -> list[str]:
        return list(self.obs_lines)

    def state(self) -> dict[str, Any]:
        return {"active_window": self.window}

    def execute(self, action: AgentAction, *, secret_value: str | None = None) -> tuple[bool, str]:
        self.tick += 1
        return True, f"ok:{action.action}"

    def release_all(self) -> None:
        pass

    def cursor_pos(self) -> tuple[int, int]:
        return (500, 400)


def test_desktop_innate_reflexes_anti_lock_help_dismiss_and_console_shield(tmp_path):
    """1) Cloud-PC lock-screen countdown triggers transparent 3px mouse jiggle (respects cooldown);
    2) Accidental Windows F1 Help Edge window is dismissed via Alt+F4 unless goal asked for Help;
    3) Console QuickEdit click shield blocks clicking PowerShell console at spinal level."""
    layer = InstinctLayer.default_desktop(store_path=tmp_path / "cond.json")
    drv = _MockDesktopDriver(
        obs_lines=["屏幕OCR文字: 移动云电脑锁屏提示 | 您已长时间未操作桌面，18s后将自动锁屏，请滑动鼠标@(2100,1200)"]
    )

    # 1. Anti-lock jiggle fires cleanly and does NOT preempt task!
    resps = layer.react_desktop(
        InstinctSignal(
            domain="desktop",
            active_window=drv.active_window(),
            goal="打开网易邮箱查看邮件",
            observations_text="；".join(drv.obs_lines),
        ),
        drv,
    )
    assert len(resps) == 1
    assert resps[0].reflex_name == "innate_cloud_pc_anti_lock"
    assert resps[0].preempt_step is False and resps[0].executed is True
    assert drv.moved_points == [(503, 400), (500, 400)]

    # Cooldown prevents immediate re-fire
    resps_cd = layer.react_desktop(
        InstinctSignal(
            domain="desktop",
            active_window=drv.active_window(),
            goal="打开网易邮箱查看邮件",
            observations_text="移动云电脑锁屏提示 请滑动鼠标",
        ),
        drv,
    )
    assert resps_cd == []

    # 2. Accidental F1 Windows Help window dismissed automatically
    drv_help = _MockDesktopDriver(window="get help with file explorer in windows 11 - Microsoft Edge")
    r_help = layer.react_desktop(
        InstinctSignal(domain="desktop", active_window=drv_help.active_window(), goal="把刚才的文档保存"),
        drv_help,
    )
    assert len(r_help) == 1 and r_help[0].reflex_name == "innate_accidental_win_help" and r_help[0].executed
    assert ("ALT", "F4") in drv_help.pressed_keys
    assert drv_help.active_window() == "Notepad++"

    # Intentional help query must NOT dismiss help window
    layer2 = InstinctLayer.default_desktop()
    r_intent = layer2.evaluate(
        InstinctSignal(domain="desktop", active_window="get help with file explorer in windows 11 - Microsoft Edge", goal="打开 Edge 帮助页面")
    )
    assert all(r.reflex_name != "innate_accidental_win_help" for r in r_intent)

    # 3. Console QuickEdit shield blocks clicking PowerShell
    r_con = layer.evaluate(
        InstinctSignal(
            domain="desktop",
            active_window="管理员: Windows PowerShell",
            goal="在淘宝搜键盘",
            proposed_action={"action": "click_element", "target": "视频"},
        )
    )
    assert len(r_con) == 1 and r_con[0].action_kind == "block_action" and r_con[0].preempt_step is True


def test_pain_to_reflex_conditioning_persistence_and_safety_whitelist(tmp_path):
    """Repeated painful interruptions solidify into persistent conditioned reflexes, while unsafe actions are rejected."""
    store = tmp_path / "conditioned_reflexes.json"
    layer = InstinctLayer.default_desktop(store_path=store)

    # Unsafe destructive action or non-whitelisted hotkey MUST be rejected!
    ok_bad1, _ = layer.promote_conditioned_reflex(
        "bad_del", trigger_keywords=["popup"], action_kind="delete_files", payload={}
    )
    assert ok_bad1 is False
    ok_bad2, _ = layer.promote_conditioned_reflex(
        "bad_key", trigger_keywords=["popup"], action_kind="hotkey", payload={"keys": "ctrl+alt+del"}
    )
    assert ok_bad2 is False

    # Pain accumulation: 1st hit accumulates (1/2), 2nd hit promotes & persists!
    ok1, msg1 = layer.record_pain_event(
        "taobao_redpacket",
        trigger_keywords=["天降红包", "立即领取红包"],
        action_kind="hotkey",
        payload={"keys": "escape"},
        reason="淘宝首页红包弹窗反复遮挡，已固化为 Esc 本能关闭",
        threshold=2,
    )
    assert ok1 is False and "1/2" in msg1

    ok2, _ = layer.record_pain_event(
        "taobao_redpacket",
        trigger_keywords=["天降红包", "立即领取红包"],
        action_kind="hotkey",
        payload={"keys": "escape"},
        reason="淘宝首页红包弹窗反复遮挡，已固化为 Esc 本能关闭",
        threshold=2,
    )
    assert ok2 is True and store.is_file()

    # Fresh InstinctLayer instance automatically reloads persisted conditioned reflex!
    reloaded = InstinctLayer.default_desktop(store_path=store)
    drv = _MockDesktopDriver(window="淘宝 - Google Chrome")
    fired = reloaded.react_desktop(
        InstinctSignal(domain="desktop", active_window=drv.active_window(), observations_text="天降红包 立即领取红包"),
        drv,
    )
    assert len(fired) == 1 and fired[0].source == "conditioned" and fired[0].priority == int(InstinctPriority.CONDITIONED)
    assert ("ESCAPE",) in drv.pressed_keys


def test_game_instinct_reflexes_and_executor_transparent_integration(tmp_path):
    """1) Game InstinctLayer preempts on critical HP, danger flash, and wall-stuck freeze inside AsyncGameEnv;
    2) GuiAgentExecutor transparently fires anti-lock instinct and still completes the user task cleanly."""
    # 1. Game spinal reflexes (critical HP + danger flash + stuck reset)
    fired_actions: list[tuple[str, dict[str, Any]]] = []
    plugin = RealtimeARPGPlugin(
        hp_potion_threshold=0.35,
        action_executor=lambda name, args: (fired_actions.append((name, args)), {"ok": True, "action": name})[1],
    )
    game_layer = InstinctLayer.default_game(hp_threshold=0.30, stuck_seconds=1.2)
    r_hp = game_layer.react_game(
        InstinctSignal(domain="game", hp_ratio=0.18, state={"hp_ratio": 0.18}),
        dispatcher=lambda n, a: (fired_actions.append((n, a)), {"ok": True})[1],
    )
    assert r_hp is not None and r_hp.reflex_name == "innate_game_critical_hp" and r_hp.executed

    r_stuck = game_layer.react_game(
        InstinctSignal(domain="game", hp_ratio=0.90, speed=0.0, stale_frame_s=1.8, state={"hp_ratio": 0.90}),
        dispatcher=lambda n, a: (fired_actions.append((n, a)), {"ok": True})[1],
    )
    assert r_stuck is not None and r_stuck.reflex_name == "innate_game_stuck_recovery"
    assert any(n == "emergency_heal" for n, _ in fired_actions)
    assert any(n == "unstuck_reset" for n, _ in fired_actions)

    # Verify AsyncGameEnv initializes with InstinctLayer and runs reflex loop cleanly
    calm_frame = np.full((80, 120, 3), 80, dtype=np.uint8)
    env = AsyncGameEnv(
        plugin,
        frame_provider=lambda: calm_frame,
        experience_store=GameExperienceStore(tmp_path / "gmem"),
        instinct=InstinctLayer.default_game(hp_threshold=0.30),
    )
    env.channel.publish({"screen_state": "active_screen", "hp_ratio": 0.12, "visual_vec": [0.1] * 32})
    env.start_reflex_loop(hz=40.0)
    import time
    time.sleep(0.08)
    env.close()
    assert env.reflex_triggers >= 1

    # 2. GuiAgentExecutor transparent anti-lock instinct while completing task
    drv = _MockDesktopDriver(
        window="网易邮箱 - Google Chrome",
        obs_lines=["前台窗口: chrome.exe (网易邮箱)", "屏幕OCR文字: 移动云电脑锁屏提示 18s后自动锁屏 请滑动鼠标@(2000,1200)"],
    )
    seq = iter([
        {"action": "extract_content", "instruction": "读邮件", "confidence": 0.9},
        {"action": "done", "result": "已完成邮件核对", "confidence": 1.0},
    ])
    ex = GuiAgentExecutor(
        driver=drv,
        skills=SkillLibrary(tmp_path / "skills", seed_defaults=False),
        log_root=tmp_path / "logs",
        fast_decide=lambda _c: next(seq),
        instinct=InstinctLayer.default_desktop(store_path=tmp_path / "ex_cond.json"),
        max_steps=5,
    )
    out = ex.run("查看网易邮箱", task_id="instinct_mail")
    assert out.status == "done"
    assert drv.moved_points == [(503, 400), (500, 400)]
    assert any("[本能反应]" in e and "innate_cloud_pc_anti_lock" in e for e in out.learning_events)
