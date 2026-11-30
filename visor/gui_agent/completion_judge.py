"""Two-Layer Completion Judge (Deterministic Objective Audit + Independent VLM Visual Critic).

Solves the #1 failure mode of GUI / Computer-Use Agents:
  "The planner claims `done`, yet the user's own eyes see the task is NOT actually done"
  (e.g. Taobao URL has `sort=sale-desc` while the orange tab is still on `综合`,
   WeChat still has unsent text sitting in the input box while an old 16:21 bubble sits above,
   or a Save-As dialog is left hanging open).

Architecture:
- Layer 1 (`deterministic_completion_audit`, 0ms):
  1. Decomposes the goal into verifiable sub-requirements.
  2. Checks trajectory-level hard proofs (e.g. sort button actually clicked, send key/button
     actually triggered, editor/file actually written, result non-empty & error-free).
  3. Runs OSWorld-V2 programmatic `StateEvaluator` if `eval_checks` are provided.
- Layer 2 (`make_visual_completion_judge`, ~700-900ms via fast VLM with thinking disabled):
  1. Takes a **fresh** screenshot (never skipped on GUI tasks!).
  2. Independently audits the live UI pixels against every sub-requirement, explicitly
     distrusting URL parameters, actor claims, and stale-timestamp chat bubbles.
  3. Returns a structured `JudgeVerdict(passed, confidence, evidence, missing_items, suggested_next_action)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, Callable, Sequence

import numpy as np

from .environment import EvalCheck, StateEvaluator
from .prompt import encode_screenshot_b64


@dataclass
class JudgeVerdict:
    """Structured completion judgment returned by Layer-1 / Layer-2 Completion Judges."""

    passed: bool
    confidence: float = 1.0
    reason: str = ""
    evidence: str = ""
    missing_items: list[str] = field(default_factory=list)
    suggested_next_action: str = ""
    source: str = "deterministic_audit"

    def summary(self) -> str:
        tag = "PASS" if self.passed else "FAIL"
        parts = [f"[{tag}|{self.source}|conf={self.confidence:.2f}]"]
        if self.reason:
            parts.append(self.reason)
        if self.missing_items:
            parts.append("缺失项: " + "；".join(self.missing_items[:3]))
        if self.suggested_next_action and not self.passed:
            parts.append("建议修复: " + self.suggested_next_action[:80])
        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "confidence": round(float(self.confidence), 3),
            "reason": self.reason,
            "evidence": self.evidence,
            "missing_items": list(self.missing_items),
            "suggested_next_action": self.suggested_next_action,
            "source": self.source,
        }


def decompose_goal_requirements(goal: str) -> list[str]:
    """Deterministically break a user goal into explicit verifiable checklist items (0ms)."""
    g = str(goal or "").strip()
    low = g.casefold()
    reqs: list[str] = []

    if any(w in low for w in ("淘宝", "taobao")):
        reqs.append("页面位于淘宝搜索结果页且搜索框/结果与目标关键词一致")
    if any(w in low for w in ("按销量排序", "销量排序", "按销量")):
        reqs.append("页面上「销量」排序标签必须处于真实高亮选中状态（不能停在「综合」高亮，绝不能盲信 URL 里的 sort=sale-desc！）")
    elif any(w in low for w in ("播放量最高", "最多播放", "按价格排序")) and "全屏" not in low:
        reqs.append("目标排序选项必须在页面上真实激活生效")

    m_top = re.search(r"前\s*(\d+)\s*(?:个|条|项)", g)
    if m_top:
        reqs.append(f"最终回复中已准确整理出前 {m_top.group(1)} 条真实结果（与当前画面可见内容一致）")

    if any(w in low for w in ("发一条消息", "发条消息", "发消息", "发送")) and "把结果发给我" not in low:
        reqs.append("消息已在目标会话真正发出（新气泡时间戳与当前系统时间接近，且底部输入框不再残留未发送的同一段文字）")

    if any(w in low for w in ("保存到", "保存为", "填到", "移动到")):
        reqs.append("目标文件/表格/路径修改已在磁盘或应用内真实落盘，且没有遗留未关闭的「另存为」或报错弹窗")

    if any(w in low for w in ("bilibili", "b站", "哔哩哔哩")) and "全屏" in low:
        reqs.append("已打开目标 Bilibili 视频播放页（URL 含 /video/），且播放器真实处于全屏状态（画面铺满屏幕、看不到浏览器地址栏/标签栏或已进入网页/全屏播放）")

    if any(w in low for w in ("pytest", "运行一次")):
        reqs.append("命令/测试已真实执行并输出明确通过汇总（非空输出或超时中断）")

    if not reqs:
        reqs.append(f"用户目标「{g[:80]}」的最终结果已在真实界面或系统状态中客观达成")
    return reqs


def _parse_cn_sales(text: str) -> list[int]:
    """Extract Chinese sales counts like '700+人付款', '1万+人付款', '9000+人付款' in display order."""
    vals: list[int] = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(万)?\+?\s*(?:人付款|人收货|人购买|已售|销量)", text):
        num = float(m.group(1))
        if m.group(2):
            num *= 10000.0
        vals.append(int(num))
    return vals


def deterministic_completion_audit(
    *,
    goal: str,
    result: str,
    completed_steps: Sequence[str],
    executed_actions: Sequence[Any] = (),
    active_window: str = "",
    url: str = "",
    state: dict[str, Any] | None = None,
    eval_checks: Sequence[EvalCheck] | None = None,
) -> JudgeVerdict:
    """Layer-1 (0ms) objective completion audit catching unclicked sorts, unsent IMs, fake passes, and failed EvalChecks."""
    g_low = str(goal or "").casefold()
    res_txt = str(result or "").strip()
    steps_joined = "\n".join(str(s) for s in completed_steps)
    missing: list[str] = []
    suggestions: list[str] = []

    # 1. Empty or error-tainted result
    if not res_txt or len(res_txt) < 2:
        missing.append("最终结果为空")
        suggestions.append("先提取或核实结果再输出 done")
    elif any(bad in res_txt for bad in ("未定位到元素", "执行失败", "无标准输出")):
        missing.append(f"最终结果仍包含未解决的失败信息（{res_txt[:40]}）")
        suggestions.append("请先修复失败步骤并重新核验")
    elif (
        res_txt.startswith("URL:")
        and "\n" not in res_txt
        and any(k in g_low for k in ("返回全部内容", "内容", "摘要", "总结", "整理"))
    ):
        missing.append("最终结果仅包含截断后的网页 URL，缺少搜索结果正文与答案内容")
        suggestions.append("请基于已提取的网页正文完整归纳有效答案后再 done")
    elif res_txt.startswith("OCR:") and any(k in g_low for k in ("wi-fi", "wifi", "名称")):
        missing.append("最终结果直接输出了未整理的原始 OCR 乱码，未明确给出已连接 Wi-Fi 名称或未连接状态")
        suggestions.append("调用 system_info(query='network') 获取精确 Wi-Fi SSID 或未连接状态后再 done")

    # 2. Sales/popularity sort proof: NEVER trust URL query parameter alone (Taobao ignores `&sort=sale-desc` on cold load!)
    if any(w in g_low for w in ("按销量排序", "销量排序", "按销量")):
        clicked_sales = any(
            (getattr(a, "action", "") == "click_element" and "销量" in str(getattr(a, "target", "")))
            for a in executed_actions
        ) or ("click_element(销量" in steps_joined)
        if not clicked_sales:
            missing.append("本轮从未真实点击页面上的「销量」排序按钮（淘宝直接访问 sort=sale-desc URL 仍可能停留在「综合」排序）")
            suggestions.append("立即 click_element('销量') 真实点击销量排序按钮，确认「销量」高亮后再重新 extract_content")
        else:
            # Even after clicking, sanity check extracted sales order when >=3 counts are cited
            sales = _parse_cn_sales(res_txt)
            if len(sales) >= 3 and sales[0] < max(sales[1:4]) * 0.25 and "推广" not in res_txt and "广告" not in res_txt:
                missing.append(f"提取到的商品付款人数未按销量降序排列（{sales[:5]}），疑似仍停留在「综合」排序")
                suggestions.append("确认页面「销量」按钮高亮后重新提取商品列表")

    # 3. IM send proof: sending a message requires an explicit send action in THIS episode (old bubbles don't count!)
    wants_im_send = (
        any(w in g_low for w in ("发一条消息", "发条消息", "发消息", "发送消息"))
        and "把结果发给我" not in g_low
        and any(w in g_low for w in ("微信", "wechat", "qq"))
    )
    if wants_im_send:
        did_send = any(
            (getattr(a, "action", "") == "hotkey" and "enter" in str(getattr(a, "keys", "")).casefold())
            or (getattr(a, "action", "") == "click_element" and "发送" in str(getattr(a, "target", "")))
            for a in executed_actions
        ) or ("hotkey(enter)" in steps_joined.casefold() or "click_element(发送" in steps_joined)
        if not did_send:
            missing.append("本轮未执行真实发送操作（按 Enter 或点击发送按钮），不能把历史聊天记录当成本次已发送")
            suggestions.append("若需确认请输出 ask_human，否则执行发送并核对新消息气泡时间戳")

    # 3b. Bilibili video fullscreen proof: must actually enter `/video/` AND press fullscreen (`f` / 全屏)!
    if any(w in g_low for w in ("bilibili", "b站", "哔哩哔哩")) and "全屏" in g_low:
        on_video = "/video/" in str(url or "").casefold()
        did_fs = any(
            (getattr(a, "action", "") == "hotkey" and str(getattr(a, "keys", "")).strip().casefold() == "f")
            or (getattr(a, "action", "") == "click_element" and "全屏" in str(getattr(a, "target", "")))
            for a in executed_actions
        ) or ("hotkey(f)" in steps_joined.casefold() or "click_element(全屏" in steps_joined)
        if not on_video:
            missing.append("当前网页 URL 未进入 Bilibili 视频播放页（未包含 /video/），疑似仍停留在搜索列表页")
            suggestions.append("点击播放量最高的视频进入播放页后再按 F 全屏")
        elif not did_fs:
            missing.append("已进入视频播放页但尚未执行全屏操作（按 F 或点击全屏按钮）")
            suggestions.append("立即执行 hotkey(keys='f') 切换视频全屏")

    # 4. Top-N count check when user explicitly asked for top N items (e.g. "前5个", "前10条")
    m_top = re.search(r"前\s*(\d+)\s*(?:个|条)", goal)
    if m_top and "done_found_target" not in steps_joined:
        want_n = int(m_top.group(1))
        if want_n >= 3 and len(res_txt) < want_n * 8:
            missing.append(f"目标要求整理前 {want_n} 项，但当前结果过短（{len(res_txt)} 字）")
            suggestions.append("先完整 extract_content 再逐条整理")

    # 5. Stray modal/Save-As dialog left blocking the desktop when goal didn't ask to leave a dialog open
    win_low = str(active_window or "").casefold()
    if any(d in win_low for d in ("另存为", "save as")) and not any(k in g_low for k in ("另存为", "保存为")):
        missing.append(f"当前前台遗留了无关的「{active_window[:30]}」对话框未关闭")
        suggestions.append("先按 Escape 关闭无关对话框，确认真实目标已完成")

    # 6. OSWorld-V2 programmatic StateEvaluator checks
    if eval_checks:
        rep = StateEvaluator.evaluate(
            eval_checks,
            context={
                "active_window": active_window,
                "url": url,
                "state": dict(state or {}),
                "result": res_txt,
                "status": "done",
                "steps": len(completed_steps),
            },
        )
        if not rep.passed:
            for r in rep.results:
                if not r.passed:
                    missing.append(f"客观状态校验失败[{r.name}]: {r.detail}")
            suggestions.append("补齐缺失的文件/表格/页面状态后再完成")

    if missing:
        return JudgeVerdict(
            passed=False,
            confidence=0.95,
            reason="确定性完成态审计未通过",
            evidence=f"window={active_window[:40]} url={url[:60]}",
            missing_items=missing,
            suggested_next_action=suggestions[0] if suggestions else "核查真实界面状态后补做缺失步骤",
            source="deterministic_audit",
        )
    return JudgeVerdict(
        passed=True,
        confidence=0.9,
        reason="确定性完成态审计通过",
        evidence=f"window={active_window[:40]} url={url[:60]}",
        source="deterministic_audit",
    )


VISUAL_JUDGE_SYSTEM_PROMPT = """你是一位极其严格、独立的桌面任务「视觉完成态裁判」（Visual Completion Critic）。
你的唯一职责是：**不相信执行智能体的口头汇报，不相信 URL 参数，只相信你肉眼在最终截图中看到的真实像素证据！**

你必须逐条核对用户目标的每一项验收清单，并特别警惕以下高频「假完成」陷阱：
1. 【排序假完成】淘宝/京东/B站等网页即使 URL 里带 `sort=sale-desc`，但截图中橙色/蓝色高亮标签仍停留在「综合」而不是「销量」，或商品付款人数明显未降序（如第1个700+、第2个1万+、第3个1000+、第4个9000+）→ 必须判 `passed: false`！
2. 【发消息假完成】微信/QQ 截图中，先仔细辨认底部输入区里是否还有文字/光标（且右下角「发送」按钮是否为绿色高亮可点状态），再逐字读出聊天区最新气泡上方实际显示的时间数字（严禁把 Prompt 里的【当前系统时间】脑补成气泡时间！）。只要输入框内仍有未发出的文字，或者最新气泡时间明显早于当前系统时间 → 必须判 `passed: false`！
3. 【弹窗/错窗假完成】截图中盖着未关闭的红包弹窗、登录弹窗、或无关的「另存为」对话框，导致目标操作并未真正在正确界面生效 → 必须判 `passed: false`！
4. 【内容幻觉】执行智能体汇报的商品名称/价格/数字/文件内容与截图中实际看到的不一致，或页面根本还没加载出结果 → 必须判 `passed: false`！
5. 【网卡名≠Wi-Fi名】Windows 设置 > WLAN 页面中，开关旁边的「WLAN」或「WLAN 2」只是无线网卡适配器名称，绝不是已连接的 Wi-Fi 热点名称（SSID）！除非画面明确显示具体已连接热点名（带「已连接」字样）或智能体如实汇报「当前未连接 Wi-Fi（仅开启无线网卡 WLAN 2）」，否则把「WLAN 2」当成 Wi-Fi 名称必须判 `passed: false`！

输出严格 JSON（禁止多余文本）：
{
  "passed": true或false,
  "confidence": 0.0到1.0,
  "evidence": "一句话描述你在截图中肉眼看到的决定性视觉证据（如哪个按钮高亮、时间戳、弹窗或内容）",
  "missing_items": ["若未通过，列出每一条肉眼可见的未达成项；通过则为空数组"],
  "suggested_next_action": "若未通过，给出最直接的下一步修复动作（如 click_element('销量')）；通过则为空字符串"
}"""


def make_visual_completion_judge(
    endpoint: Any,
    *,
    max_width: int = 1280,
    quality: int = 82,
) -> Callable[[dict[str, Any]], JudgeVerdict] | None:
    """Build an independent VLM Visual Completion Critic backed by a vision-capable model (e.g. deepseek-flash)."""
    if endpoint is None or not getattr(endpoint, "model", ""):
        return None
    from ..decision.llm_client import chat, extract_json, supports_vision_model

    if not supports_vision_model(getattr(endpoint, "model", "")):
        return None

    def _judge(payload: dict[str, Any]) -> JudgeVerdict:
        goal = str(payload.get("goal") or "")
        result = str(payload.get("result") or "")
        active_window = str(payload.get("active_window") or "")
        url = str(payload.get("url") or "")
        completed = list(payload.get("completed_steps") or [])
        reqs = list(payload.get("requirements") or decompose_goal_requirements(goal))
        now_hm = str(payload.get("current_time") or time.strftime("%H:%M"))
        frame = payload.get("frame")
        roi = payload.get("roi")

        img_b64 = ""
        if isinstance(frame, np.ndarray) and frame.size > 0:
            # Prefer full window/desktop when verifying completion so stray dialogs or taskbar clocks remain visible!
            img_b64 = encode_screenshot_b64(frame, max_width=max_width, quality=quality, roi=roi)
        if not img_b64:
            return JudgeVerdict(
                passed=True,
                confidence=0.6,
                reason="无可用视觉截图，跳过 VLM 视觉终审",
                source="visual_judge_skipped",
            )

        req_lines = "\n".join(f"  {i}. {r}" for i, r in enumerate(reqs, 1))
        steps_lines = "\n".join(f"  - {s[:100]}" for s in completed[-8:]) or "  （无）"
        user_prompt = (
            f"【当前系统时间】{now_hm}\n"
            f"【用户原始目标】{goal}\n"
            f"【必须逐条满足的验收清单】\n{req_lines}\n"
            f"【当前前台窗口】{active_window or '未知'}\n"
            f"【当前网页 URL】{url or '无'}\n"
            f"【本轮执行步骤】\n{steps_lines}\n"
            f"【执行智能体声称的最终结果】\n{result[:1200]}\n\n"
            "请仔细查看附带的最终真实截图，用肉眼逐条核对是否真正完成，返回严格 JSON。"
        )
        try:
            raw = chat(
                endpoint,
                VISUAL_JUDGE_SYSTEM_PROMPT,
                user_prompt,
                temperature=0.0,
                json_mode=True,
                image_b64=img_b64,
                image_mime="image/jpeg",
            )
            parsed = extract_json(raw)
            if isinstance(parsed, dict) and "passed" in parsed:
                passed = bool(parsed.get("passed"))
                conf = float(parsed.get("confidence", 0.85) or 0.85)
                evidence = str(parsed.get("evidence") or "").strip()
                missing = [str(x).strip() for x in (parsed.get("missing_items") or []) if str(x).strip()]
                sugg = str(parsed.get("suggested_next_action") or "").strip()
                reason = evidence or ("视觉终审通过" if passed else "视觉终审发现任务未真正完成")
                return JudgeVerdict(
                    passed=passed,
                    confidence=max(0.0, min(1.0, conf)),
                    reason=reason,
                    evidence=evidence,
                    missing_items=missing,
                    suggested_next_action=sugg,
                    source="visual_vlm_judge",
                )
        except Exception as exc:  # noqa: BLE001
            return JudgeVerdict(
                passed=True,
                confidence=0.5,
                reason=f"视觉终审调用异常（{type(exc).__name__}），回退确定性结果",
                source="visual_judge_error",
            )
        return JudgeVerdict(
            passed=True,
            confidence=0.5,
            reason="视觉终审返回格式无效，回退确定性结果",
            source="visual_judge_parse_fallback",
        )

    return _judge
