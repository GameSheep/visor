"""Deterministic OpenCV post-action result verifier (Section 5)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .actions import AgentAction, route_confidence


@dataclass
class VerificationResult:
    passed: bool
    reason: str
    similarity: float = 1.0
    escalate: bool = False


def _crop_roi(frame: np.ndarray | None, roi: tuple[int, int, int, int] | None) -> np.ndarray | None:
    if frame is None or roi is None or frame.size == 0:
        return frame
    h, w = frame.shape[:2]
    rx, ry, rw, rh = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
    x1, y1 = max(0, rx), max(0, ry)
    x2, y2 = min(w, rx + rw), min(h, ry + rh)
    if (x2 - x1) >= 60 and (y2 - y1) >= 60:
        return frame[y1:y2, x1:x2]
    return frame


def frame_similarity(
    before: np.ndarray | None,
    after: np.ndarray | None,
    *,
    roi: tuple[int, int, int, int] | None = None,
) -> float:
    """Compute normalized pixel similarity in [0.0, 1.0] using OpenCV (optionally scoped to foreground ROI)."""
    if before is None or after is None:
        return 0.0
    if before.shape != after.shape:
        return 0.0
    if before.size == 0:
        return 1.0
    b_img = _crop_roi(before, roi)
    a_img = _crop_roi(after, roi)
    if b_img is None or a_img is None or b_img.shape != a_img.shape:
        return 0.0
    g1 = cv2.cvtColor(b_img, cv2.COLOR_BGR2GRAY) if b_img.ndim == 3 else b_img
    g2 = cv2.cvtColor(a_img, cv2.COLOR_BGR2GRAY) if a_img.ndim == 3 else a_img
    diff = cv2.absdiff(g1, g2)
    # Fraction of pixels within small noise tolerance (<= 3 intensity levels)
    unchanged = float(np.count_nonzero(diff <= 3)) / float(diff.size)
    return round(unchanged, 4)


def changed_pixel_count(
    before: np.ndarray | None,
    after: np.ndarray | None,
    *,
    delta: int = 18,
    roi: tuple[int, int, int, int] | None = None,
) -> int:
    """Count pixels whose grayscale intensity changed by more than `delta` (optionally scoped to foreground ROI).

    On 2K/4K monitors, typing 4-6 characters alters ~400-2,500 high-contrast pixels
    (only ~0.05-0.09% of the full screen), which full-screen `frame_similarity` (>= 99%)
    would falsely flag as "unchanged". Scoping to foreground ROI also ignores background
    taskbar clock ticks and unrelated video animations.
    """
    if before is None or after is None or before.shape != after.shape or before.size == 0:
        return 0
    b_img = _crop_roi(before, roi)
    a_img = _crop_roi(after, roi)
    if b_img is None or a_img is None or b_img.shape != a_img.shape:
        return 0
    g1 = cv2.cvtColor(b_img, cv2.COLOR_BGR2GRAY) if b_img.ndim == 3 else b_img
    g2 = cv2.cvtColor(a_img, cv2.COLOR_BGR2GRAY) if a_img.ndim == 3 else a_img
    diff = cv2.absdiff(g1, g2)
    return int(np.count_nonzero(diff > int(delta)))


class ActionVerifier:
    """Validates action effects via OpenCV frame diff and expected state checks."""

    def __init__(self, normal_sim_threshold: float = 0.99, strict_sim_threshold: float = 0.97) -> None:
        self.normal_sim_threshold = normal_sim_threshold
        self.strict_sim_threshold = strict_sim_threshold

    def verify(
        self,
        action: AgentAction,
        before_frame: np.ndarray | None,
        after_frame: np.ndarray | None,
        *,
        before_state: dict[str, Any] | None = None,
        after_state: dict[str, Any] | None = None,
        timed_out: bool = False,
        ok_exec: bool = True,
        exec_note: str = "",
        roi: tuple[int, int, int, int] | None = None,
    ) -> VerificationResult:
        before_state = before_state or {}
        after_state = after_state or {}

        if action.action in ("ask_human", "done", "extract_content", "load_skill"):
            return VerificationResult(passed=True, reason="元动作无需画面变化验证", similarity=1.0)

        if not ok_exec and action.action != "wait_until":
            return VerificationResult(
                passed=False,
                reason=exec_note or f"{action.action} 执行失败",
                similarity=frame_similarity(before_frame, after_frame, roi=roi),
            )

        if action.action in ("system_info", "web_search", "office_tool", "game_hud", "find_text", "code_act", "call_code_agent"):
            return VerificationResult(
                passed=True,
                reason=exec_note or f"{action.action} 信息查询或脚本执行成功",
                similarity=1.0,
            )

        if action.action == "hotkey" and action.keys.strip().casefold().replace(" ", "") in ("ctrl+l", "control+l"):
            return VerificationResult(
                passed=True,
                reason="已按 Ctrl+L 聚焦地址栏",
                similarity=frame_similarity(before_frame, after_frame, roi=roi),
            )

        if action.action == "wait_until":
            if timed_out:
                return VerificationResult(
                    passed=False,
                    reason=f"wait_until({action.condition}) 超时，需升级 DeepSeek 决策",
                    similarity=frame_similarity(before_frame, after_frame, roi=roi),
                    escalate=True,
                )
            return VerificationResult(
                passed=True,
                reason=f"等待条件「{action.condition}」已满足",
                similarity=frame_similarity(before_frame, after_frame, roi=roi),
            )

        sim = frame_similarity(before_frame, after_frame, roi=roi)
        route = route_confidence(action.confidence)
        threshold = self.strict_sim_threshold if route == "strict_verify" else self.normal_sim_threshold

        # Expected state checks (Section 5.2)
        if action.action == "type_text":
            if action.enter:
                url_changed = after_state.get("url") != before_state.get("url") and bool(after_state.get("url"))
                loading = bool(after_state.get("loading"))
                if url_changed or loading:
                    return VerificationResult(passed=True, reason="输入并回车后检测到页面跳转或加载", similarity=sim)
            if sim >= threshold and before_frame is not None and after_frame is not None:
                # Typing short text on a 2K/4K screen alters ~300-2500 high-contrast pixels inside the foreground ROI
                local_px = changed_pixel_count(before_frame, after_frame, delta=18, roi=roi)
                min_px = 60 if before_frame.shape[0] * before_frame.shape[1] >= 400_000 else 25
                if local_px >= min_px:
                    return VerificationResult(
                        passed=True,
                        reason=f"检测到局部文字输入变化（{local_px} px 显著变化，全局相似度 {sim:.2%}）",
                        similarity=sim,
                    )

        # Popup/close clicks must actually change the modal center area (not just a flickering sidebar ad!)
        if action.action == "click_element" and any(k in action.target for k in ("确定", "关闭", "取消", "弹窗", "OK", "Close")):
            before_popups = set(before_state.get("popups") or ())
            after_popups = set(after_state.get("popups") or ())
            if before_popups and len(after_popups) < len(before_popups):
                return VerificationResult(passed=True, reason="检测到弹窗已消失", similarity=sim)
            if before_frame is not None and after_frame is not None and before_frame.shape[0] >= 200 and before_frame.shape[1] >= 200:
                h, w = before_frame.shape[:2]
                center_roi = (int(w * 0.20), int(h * 0.20), int(w * 0.60), int(h * 0.60))
                center_sim = frame_similarity(before_frame, after_frame, roi=center_roi)
                if center_sim < 0.975:
                    return VerificationResult(passed=True, reason=f"点击关闭后主体弹窗区域发生预期变化（中心相似度 {center_sim:.2%}）", similarity=center_sim)
                return VerificationResult(passed=False, reason=f"点击关闭后主体弹窗区域未消失（中心相似度 {center_sim:.2%} ≥ 97.50%）", similarity=center_sim)
            if sim < threshold:
                return VerificationResult(passed=True, reason="点击确认/关闭后画面发生预期变化", similarity=sim)
            return VerificationResult(passed=False, reason="点击后弹窗未消失且画面未变化", similarity=sim)

        if action.action == "launch":
            if after_state.get("active_window") and after_state.get("active_window") != before_state.get("active_window"):
                return VerificationResult(passed=True, reason=f"应用窗口已切换到 {after_state['active_window']}", similarity=sim)
            if "已在前台" in exec_note:
                return VerificationResult(passed=True, reason=f"目标应用已在前台（{after_state.get('active_window', '')}）", similarity=sim)

        # Clicking an empty search/input box only places a 1px blinking caret (global similarity ~99.9-100%),
        # so accept a verified element click on an input box instead of falsely failing and triggering Ctrl+F!
        if (
            action.action == "click_element"
            and ok_exec
            and any(k in action.target.casefold() for k in ("搜索", "输入", "查找", "框", "search", "edit"))
            and not action.target.strip().endswith("按钮")
            and ("clicked " in exec_note or "focused " in exec_note)
        ):
            return VerificationResult(
                passed=True,
                reason=f"已点击并聚焦输入/搜索框（{action.target[:24]}）",
                similarity=sim,
            )

        if sim >= threshold:
            return VerificationResult(
                passed=False,
                reason=f"画面相似度 {sim:.2%} ≥ {threshold:.2%}，动作未产生有效变化",
                similarity=sim,
            )
        return VerificationResult(
            passed=True,
            reason=f"画面变化验证通过（相似度 {sim:.2%} < {threshold:.2%}）",
            similarity=sim,
        )
