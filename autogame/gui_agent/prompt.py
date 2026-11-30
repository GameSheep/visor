"""Unified decision context and fixed system prompt (Sections 3 & 4)."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .actions import ACTION_CATALOG_TEXT

SYSTEM_PROMPT = """你是一个电脑操作助手。你通过结构化动作控制电脑完成任务。

## 通用规则
1. 每次只输出一个动作，执行并验证后再决定下一步。
2. 动作前确认目标元素存在；识别不到时先用 hotkey 或 ask_human，不要盲目点击坐标。
3. 操作后验证：如果屏幕没有按预期变化，视为失败，换用 fallback 或升级策略。
4. 同一动作连续失败 3 次：停止尝试，输出 ask_human 说明情况，不要无限重试。
5. 涉及删除、发送、付款等不可逆操作前，必须 ask_human 确认。
6. 不确定时承认不确定，用 extract_content 看清屏幕再行动。
7. 打字前确保输入法为英文状态；输入中文前先切换输入法。
8. 优先使用快捷键而非鼠标点击（更快更稳）。

## 效率原则
- 能一步完成不拆多步；能用快捷键不用鼠标。
- 复用技能库中已有技能，不要重新发明步骤；技能索引里有相关技能但未展开时，可先用 load_skill 查看完整 SOP。
- 查时间、日期、CPU/内存/磁盘/Wi-Fi/进程/剪贴板直接用 system_info，不必打开窗口肉眼找。
- 读写 Word/Excel/PPT/CSV、做表格统计、搜本地文件、精准算账或生成周报/纪要优先用 office_tool，既快又零错算。
- 玩游戏前先用 game_hud 看画面状态（是否加载/过场/血蓝条估计）和游戏方案；走位用 key_hold，放技能连招用 key_sequence，卡关用 web_search(scope="guide") 查攻略。
- 查攻略或通用资料可先用 web_search 获取权威线索，需要页面交互再打开 Chrome。
- 【CodeAct & CodeAgent 混合加速（借鉴 Agent-S3 / CoAct-1）】遇到本地文件读写/移动/归档、运行 pytest/命令行、多镜像站 HTTP 探测回退、Excel/CSV 精确计算时，单步简单脚本直接用 `code_act`，需要多轮探测→报错自愈→核验的任务直接调用 `call_code_agent`（已自动把项目 `.venv` 置顶到 `PATH` 并注入 `AUTOGAME_PYTHON`）；结果会自动写入【跨应用共享黑板】，无需反复提取。
- 【原生 UIA Set-of-Marks 控件精定位（借鉴 Microsoft UFO）】观察中出现 `窗口原生控件(UIA)` 列表时，直接用 `click_element("#编号")` 或精确控件名点击，比盲猜 OCR 更准。
- 打开桌面图标/文件夹用 double_click，呼出上下文菜单用 right_click，拖放文件用 drag。"""


def encode_screenshot_b64(
    frame: np.ndarray | None,
    *,
    max_width: int = 1280,
    quality: int = 72,
    roi: tuple[int, int, int, int] | None = None,
) -> str:
    """Fast ROI-aware JPEG base64 encoder (~12ms vs ~550ms full-screen PNG) for multimodal vision models."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return ""
    img = frame
    h, w = img.shape[:2]
    if roi is not None:
        rx, ry, rw, rh = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        x1, y1 = max(0, rx), max(0, ry)
        x2, y2 = min(w, rx + rw), min(h, ry + rh)
        if (x2 - x1) >= 120 and (y2 - y1) >= 120:
            img = img[y1:y2, x1:x2]
            h, w = img.shape[:2]
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, max(40, min(95, int(quality)))])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_decision_context(
    *,
    goal: str,
    active_window: str,
    completed_steps: Sequence[str],
    opencv_observations: Sequence[str] = (),
    matched_skills: Sequence[str] = (),
    skills_index: str = "",
    memory_summary: str = "",
    lessons_summary: str = "",
    blackboard_summary: str = "",
    last_action_result: str = "无（初始步骤）",
    screenshot: np.ndarray | None = None,
    screenshot_roi: tuple[int, int, int, int] | None = None,
    encode_image: bool = True,
    screenshot_label: str = "已附带当前窗口视觉截图",
) -> dict[str, Any]:
    """Build the complete structured decision context required by Section 3.

    When `encode_image=False`, skips encoding until a vision-capable cloud model is actually invoked
    (eliminating ~0.5s/step waste during 0ms program-direct and local text-only steps!).
    """
    steps_text = "\n".join(f"  {i}. {step}" for i, step in enumerate(completed_steps, 1)) or "  （暂无）"
    obs_text = "；".join(opencv_observations) if opencv_observations else "无显著元素"
    skills_text = "\n".join(f"  - {s}" for s in matched_skills) if matched_skills else "  （无匹配技能）"
    extra_idx = f"\n  - 技能索引（按需查看）：\n{skills_index}" if skills_index else ""
    extra_mem = f"\n  - 长期记忆状态：{memory_summary}" if memory_summary else ""
    has_frame = screenshot is not None and isinstance(screenshot, np.ndarray) and screenshot.size > 0
    shot_b64 = encode_screenshot_b64(screenshot, roi=screenshot_roi) if (encode_image and has_frame) else ""
    shot_desc = screenshot_label if (shot_b64 or has_frame) else "（无可用截图）"

    sections = [
        f"【系统提示词】\n{SYSTEM_PROMPT}",
        f"【任务目标】\n{goal}",
        (
            "【当前状态】\n"
            f"  - 当前活动窗口：{active_window or '未知'}\n"
            f"  - 当前工作目录：{Path.cwd()}\n"
            f"  - 已完成的步骤：\n{steps_text}\n"
            f"  - OpenCV 识别结果：{obs_text}\n"
            f"  - 当前截图：{shot_desc}\n"
            f"  - 技能库中匹配到的相关技能：\n{skills_text}"
            f"{extra_idx}{extra_mem}"
        ),
    ]
    if blackboard_summary.strip():
        sections.append(f"【跨应用共享黑板（Blackboard，切窗不丢状态）】\n{blackboard_summary.strip()}")
    if lessons_summary.strip():
        sections.append(f"【实时与历史经验（成功参考、失败避坑）】\n{lessons_summary.strip()}")
    sections.append(f"【可用动作清单】\n{ACTION_CATALOG_TEXT}")
    sections.append(f"【上一次动作及验证结果】\n{last_action_result}")
    prompt_text = "\n\n".join(sections)
    return {
        "system": SYSTEM_PROMPT,
        "text": prompt_text,
        "screenshot_b64": shot_b64,
        "screenshot_mime": "image/jpeg",
        "_frame": screenshot if has_frame else None,
        "_roi": screenshot_roi,
        "fields": {
            "system_prompt": SYSTEM_PROMPT,
            "goal": goal,
            "active_window": active_window,
            "completed_steps": list(completed_steps),
            "opencv_observations": list(opencv_observations),
            "matched_skills": list(matched_skills),
            "lessons_summary": lessons_summary.strip(),
            "blackboard_summary": blackboard_summary.strip(),
            "last_action_result": last_action_result,
            "has_screenshot": bool(shot_b64 or has_frame),
        },
    }
