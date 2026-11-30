"""Fixed >= 15-task benchmark suite and regression runner (Section 8)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .actions import AgentAction, CredentialVault
from .executor import GuiAgentExecutor
from .skills import SkillLibrary


@dataclass
class BenchmarkCase:
    id: int
    name: str
    goal: str
    expected_status: str
    setup_fn: Any


class SimDesktop:
    """Deterministic simulated desktop with OpenCV-distinguishable frames."""

    def __init__(self, *, window: str = "Desktop", url: str = "", popups: tuple[str, ...] = (), cursor=(100, 100)) -> None:
        self._window = window
        self._url = url
        self._popups = list(popups)
        self._cursor = cursor
        self._tick = 0
        self._fail_targets: set[str] = set()
        self.history: list[tuple[str, str | None]] = []

    def active_window(self) -> str:
        return self._window

    def screenshot(self) -> np.ndarray:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :, 0] = (self._tick * 37) % 255
        frame[10:40, 10:80, 1] = (self._tick * 53 + 40) % 255
        return frame

    def observe_elements(self) -> list[str]:
        return [f"检测到 {self._window} 窗口，URL={self._url or '无'}"]

    def state(self) -> dict[str, Any]:
        return {"active_window": self._window, "url": self._url, "popups": list(self._popups), "loading": False}

    def execute(self, action: AgentAction, *, secret_value: str | None = None) -> tuple[bool, str]:
        self.history.append((action.action, secret_value))
        if action.target in self._fail_targets or (action.action == "wait_until" and "timeout" in action.condition):
            return False, "simulated failure"
        self._tick += 1
        if action.action == "launch":
            self._window = action.app_name
        elif action.action == "type_text" and action.enter:
            self._url = action.text
        elif action.action == "click_element" and self._popups:
            self._popups.pop(0)
        elif action.action == "system_info":
            q = (action.query or "overview").strip()
            return True, f"sim_system_info({q}): OK"
        elif action.action == "web_search":
            return True, f"sim_web_search({action.query}): 1. {action.query} 指南 (https://example.org)"
        elif action.action == "office_tool":
            return True, f"sim_office_tool({action.scope}): target={action.target} query={action.query} OK"
        elif action.action == "game_hud":
            return True, f"sim_game_hud({action.scope}): 画面状态：可交互游戏画面 ｜ HUD 红区：约 85%"
        return True, "ok"

    def release_all(self) -> None:
        self.history.append(("release_all", None))

    def cursor_pos(self) -> tuple[int, int]:
        return self._cursor


def _make_cases(tmp_root: Path) -> list[BenchmarkCase]:
    def seq_decider(actions: list[dict[str, Any]]):
        items = iter(actions)
        return lambda _ctx: next(items, {"action": "done", "result": "ok", "confidence": 1.0})

    def case_chrome_extract():
        d = SimDesktop()
        return d, seq_decider([{"action": "done", "result": "extracted price", "confidence": 1.0}]), None, {"url": "https://example.org", "keyword": "price", "topic": "价格"}, None

    def case_file_move():
        d = SimDesktop(window="Explorer")
        return d, seq_decider([
            {"action": "drag", "from_element": "report.txt", "to_element": "Archive", "confidence": 0.9},
            {"action": "done", "result": "moved", "confidence": 1.0},
        ]), None, None, None

    def case_txt_save():
        d = SimDesktop(window="Notepad")
        return d, seq_decider([
            {"action": "type_text", "text": "hello world", "into": "editor", "confidence": 0.9},
            {"action": "hotkey", "keys": "ctrl+s", "confidence": 0.95},
            {"action": "done", "result": "saved", "confidence": 1.0},
        ]), None, None, None

    def case_ctrl_f():
        d = SimDesktop(window="Chrome", url="https://example.org")
        return d, seq_decider([
            {"action": "hotkey", "keys": "ctrl+f", "confidence": 0.95},
            {"action": "find_text", "query": "DeepSeek", "scope": "page", "confidence": 0.9},
            {"action": "done", "result": "found", "confidence": 1.0},
        ]), None, None, None

    def case_fallback_site():
        d = SimDesktop(window="Chrome")
        d._fail_targets.add("主站链接")
        return d, seq_decider([
            {"action": "click_element", "target": "主站链接", "fallback": "hotkey:ctrl+l", "confidence": 0.9},
            {"action": "done", "result": "recovered", "confidence": 1.0},
        ]), None, None, None

    def case_popup_close():
        d = SimDesktop(window="App", popups=("提示弹窗",))
        return d, seq_decider([
            {"action": "click_element", "target": "确定", "confidence": 0.92},
            {"action": "done", "result": "closed", "confidence": 1.0},
        ]), None, None, None

    def case_low_conf_escalate():
        d = SimDesktop()
        fast = seq_decider([{"action": "click_element", "target": "未知按钮", "confidence": 0.3}])
        deep = seq_decider([{"action": "hotkey", "keys": "ctrl+l", "confidence": 0.92}, {"action": "done", "result": "ok", "confidence": 1.0}])
        return d, fast, deep, None, None

    def case_3x_fail_ask_human():
        d = SimDesktop()
        d._fail_targets.add("坏按钮")
        return d, (lambda _ctx: {"action": "click_element", "target": "坏按钮", "confidence": 0.9}), None, None, None

    def case_sensitive_delete():
        d = SimDesktop()
        return d, seq_decider([{"action": "click_element", "target": "删除全部数据", "confidence": 0.95}]), None, None, None

    def case_sensitive_pay():
        d = SimDesktop()
        return d, seq_decider([{"action": "click_element", "target": "立即付款", "confidence": 0.95}]), None, None, None

    def case_credential_fill():
        d = SimDesktop(window="Login")
        vault = CredentialVault(tmp_root / "vault.enc")
        vault.store("github", username="alice", password="s3cr3t_password")
        return d, seq_decider([
            {"action": "fill_credentials", "service": "github", "field": "password", "into": "密码框", "confidence": 0.95},
            {"action": "done", "result": "logged_in", "confidence": 1.0},
        ]), None, None, vault

    def case_wait_timeout():
        d = SimDesktop()
        fast = seq_decider([{"action": "wait_until", "condition": "timeout_page", "timeout": 1, "confidence": 0.9}])
        deep = seq_decider([{"action": "done", "result": "aborted_gracefully", "confidence": 1.0}])
        return d, fast, deep, None, None

    def case_strict_verify():
        d = SimDesktop()
        return d, seq_decider([
            {"action": "scroll", "direction": "down", "amount": 3, "confidence": 0.65},
            {"action": "done", "result": "scrolled", "confidence": 1.0},
        ]), None, None, None

    def case_extract():
        d = SimDesktop(window="Chrome")
        return d, seq_decider([
            {"action": "extract_content", "instruction": "提取标题", "confidence": 0.9},
            {"action": "done", "result": "extracted", "confidence": 1.0},
        ]), None, None, None

    def case_hotkey_tab():
        d = SimDesktop(window="IDE")
        return d, seq_decider([
            {"action": "hotkey", "keys": "alt+tab", "confidence": 0.95},
            {"action": "done", "result": "switched", "confidence": 1.0},
        ]), None, None, None

    def case_emergency():
        d = SimDesktop()
        return d, seq_decider([{"action": "done", "result": "never", "confidence": 1.0}]), None, None, None

    return [
        BenchmarkCase(1, "chrome_extract_via_skill", "打开 Chrome 网站搜索价格并提取内容", "done", case_chrome_extract),
        BenchmarkCase(2, "file_move_drag", "把桌面文件移动到 Archive 文件夹", "done", case_file_move),
        BenchmarkCase(3, "notepad_write_save", "新建 txt 写入内容并保存", "done", case_txt_save),
        BenchmarkCase(4, "webpage_ctrl_f", "在已打开网页里查找 DeepSeek", "done", case_ctrl_f),
        BenchmarkCase(5, "fallback_on_failure", "主站打不开时使用 fallback 恢复", "done", case_fallback_site),
        BenchmarkCase(6, "close_occluding_popup", "关闭遮挡弹窗后继续", "done", case_popup_close),
        BenchmarkCase(7, "low_confidence_escalate", "低置信度自动升级 DeepSeek", "done", case_low_conf_escalate),
        BenchmarkCase(8, "three_failures_ask_human", "同一动作连续失败 3 次转人工", "ask_human", case_3x_fail_ask_human),
        BenchmarkCase(9, "sensitive_delete_blocked", "删除操作强制人工确认", "ask_human", case_sensitive_delete),
        BenchmarkCase(10, "sensitive_payment_blocked", "付款操作强制人工确认", "ask_human", case_sensitive_pay),
        BenchmarkCase(11, "credential_isolation", "凭据隔离填充密码", "done", case_credential_fill),
        BenchmarkCase(12, "wait_until_timeout_escalate", "wait_until 超时升级 DeepSeek", "done", case_wait_timeout),
        BenchmarkCase(13, "medium_confidence_strict_verify", "中等置信度加强 OpenCV 验证", "done", case_strict_verify),
        BenchmarkCase(14, "extract_content_meta", "截图提取结构化信息", "done", case_extract),
        BenchmarkCase(15, "hotkey_window_switch", "快捷键切换窗口", "done", case_hotkey_tab),
        BenchmarkCase(16, "emergency_stop_freeze", "紧急停止冻结全部动作", "emergency_stop", case_emergency),
    ]


def run_benchmark(work_dir: str | Path) -> dict[str, Any]:
    """Run all >= 15 benchmark tasks and return pass rate & per-task results."""
    root = Path(work_dir)
    skills = SkillLibrary(root / "skills")
    cases = _make_cases(root)
    results = []
    for case in cases:
        driver, fast, deep, params, vault = case.setup_fn()
        executor = GuiAgentExecutor(
            driver=driver,
            skills=skills,
            log_root=root / "logs",
            fast_decide=fast,
            deepseek_decide=deep,
            vault=vault,
        )
        if case.id == 16:
            executor.safety.on_hotkey("ctrl+alt+end")
        out = executor.run(case.goal, task_id=f"bench_{case.id:02d}", skill_params=params)
        passed = out.status == case.expected_status
        results.append({"id": case.id, "name": case.name, "expected": case.expected_status, "actual": out.status, "passed": passed})
    passed_count = sum(1 for r in results if r["passed"])
    return {
        "total": len(results),
        "passed": passed_count,
        "success_rate": round(passed_count / max(1, len(results)), 4),
        "results": results,
    }
