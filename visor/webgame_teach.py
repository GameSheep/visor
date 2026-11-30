"""未适配网页的按钮示教。每个页面标题单独保存样本。"""
import asyncio
from hashlib import sha256
import logging
import time
from pathlib import Path
from queue import Empty

import cv2
import numpy as np

from .agent.capture import MsseCapture
from .paths import data
from .game_guides import apply_guide, guide_for, read_guides
from .protocol import Command
from .vision.imgio import imread_any, imwrite_any
from .vision.webgame_page import PageReader, page_choices, prompt_key, task_buttons, unchanged
from .decision.page_choice import PageDecision, PageExperience

log = logging.getLogger("webgame")


class LearnedButtons:
    def __init__(self, root: Path, title: str):
        self.directory = root / sha256(title.encode("utf-8")).hexdigest()
        self.buttons = {}
        for path in sorted(self.directory.glob("*.png")):
            fields = path.stem.split("-")
            if len(fields) == 2 and all(v.isdigit() for v in fields):
                image = imread_any(path)
                if image is not None:
                    self.buttons[path.stem] = image

    def teach(self, frame, x, y):
        h, w = frame.shape[:2]
        if not (36 <= x < w-36 and 16 <= y < h-16):
            return False
        sample = frame[y-16:y+16, x-36:x+36].copy()
        if cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY).std() < 12:
            return False
        key = f"{round(10000*x/w)}-{round(10000*y/h)}"
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / (key + ".png")
        tmp = path.with_suffix(".tmp.png")
        if not imwrite_any(tmp, sample):
            return False
        tmp.replace(path)
        self.buttons[key] = sample
        return True

    def find(self, frame):
        h, w = frame.shape[:2]
        for key, sample in self.buttons.items():
            px, py = map(int, key.split("-"))
            cx, cy = round(px*w/10000), round(py*h/10000)
            left, top = max(0, cx-w//8), max(0, cy-h//8)
            roi = frame[top:cy+h//8+1, left:cx+w//8+1]
            sh, sw = sample.shape[:2]
            if roi.shape[0] < sh or roi.shape[1] < sw:
                continue
            scores = cv2.matchTemplate(roi, sample, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < 0.91:
                continue
            scores[max(0,y-sh//2):y+sh//2+1, max(0,x-sw//2):x+sw//2+1] = 0
            if np.max(scores) > score - 0.045:
                continue
            return key, (left+x+sw//2, top+y+sh//2)
        return "", None


async def play_taught(session, title, known_action=None):
    output = session.output
    desktop = output.desktop
    buttons = LearnedButtons(data("webgame-buttons"), title)
    cap = MsseCapture(output.region)
    left, top, _, _ = output.region
    previous = ("", None)
    latched = ""
    absent = 0
    last_summary = None
    summary_at = float("-inf")
    guide = guide_for(title, read_guides())
    experience = PageExperience(data("webgame-experience") / "experiences.json")
    selector = PageDecision(session.cfg.decision.arbiter, guide, experience=experience) if hasattr(session, "cfg") else None
    def status(message):
        if session.guide_status != message:
            session.guide_status = message
            log.info("网页示教：%s", message)

    session.teaching = True
    try:
        reader = PageReader()
        reader.browser_chrome = getattr(session, "browser_window", True)
    except (ImportError, RuntimeError, OSError) as exc:
        reader = None
        log.warning("中文页面识别不可用：%s", exc)
    log.info("网页示教已启动：%s（已保存 %d 个按钮）", title, len(buttons.buttons))
    try:
        while not session.stopped.is_set():
            if desktop.region(output.hwnd) != output.region or desktop.window_title(output.hwnd) != title:
                return
            frame = cap.grab()
            session.frames += 1
            try:
                cursor = session.teach_points.get_nowait()
            except Empty:
                cursor = None
            if cursor is not None and desktop.owns_point(output.hwnd, *cursor):
                if buttons.teach(frame, cursor[0]-left, cursor[1]-top):
                    status("按钮已记住，正在核对画面")
                    previous = ("", None)
                else:
                    status("取样失败，请指向有文字或图标的按钮中心再按 F7")
                    await asyncio.sleep(0.6)
                    continue
            key, point = buttons.find(frame)
            source = "已保存的按钮图像匹配"
            if not key and known_action:
                label, point = known_action(frame)
                key = "template:" + label if label else ""
                source = "游戏专用模板匹配"
            visible = {key} if key else set()
            press_key = None
            if (not key or guide) and (reader is not None or key):
                try:
                    rows = await reader.read(frame) if reader else []
                    choices = page_choices(frame, rows)
                    require_model = not choices
                    source = "任务文字规则"
                    if require_model:
                        choices = task_buttons(frame, rows)
                        source = "任务短语与按钮边框匹配"
                    if key and guide:
                        label = key.removeprefix("template:") if key.startswith("template:") else "用户示教的按钮"
                        if not any(text == label for text, _ in choices):
                            x, y = point
                            choices.append((label, (max(0,x-12), max(0,y-8), x+12, y+8)))
                        key, point = "", None
                        require_model = True
                    before = tuple(t for t, _ in choices)
                    if guide:
                        choices = apply_guide(choices, rows, guide)
                    labels = tuple(t for t, _ in choices)
                    hints = tuple(t[:56] for t, _ in rows if any(
                        word in t for word in ("任务", "目标", "主线", "对话", "继续")))[:4]
                    summary = (labels, hints, before)
                    now = time.monotonic()
                    if (summary != last_summary and now-summary_at >= 1.5) or now-summary_at >= 15:
                        log.info("画面 #%d | OCR %d 行 | 任务线索：%s | 可选操作：%s",
                                 session.frames, len(rows), "；".join(hints) or "未识别到",
                                 "、".join(labels) or "无")
                        removed = [t for t in before if t not in labels]
                        if removed:
                            log.info("玩法筛选 | 根据用户说明排除：%s", "、".join(removed))
                        if not labels:
                            log.info("等待原因 | 当前没有可定位的任务按钮或按键提示，继续读下一帧")
                        last_summary, summary_at = summary, now
                    visible.update("ocr:" + text for text, _ in choices)
                    choice = choices[0] if len(choices) == 1 and not require_model else None
                    if selector:
                        choice = selector.observe(choices, rows, require_model=require_model)
                        if choice and (require_model or guide or len(choices) > 1):
                            source = "模型从当前画面的候选中选择"
                except (RuntimeError, OSError, ValueError, cv2.error) as exc:
                    log.warning("读取页面失败：%s", exc)
                    await asyncio.sleep(0.5)
                    continue
                if choice:
                    label, box = choice
                    if session.stopped.is_set() or desktop.region(output.hwnd) != output.region:
                        return
                    if not unchanged(frame, cap.grab(), box):
                        if previous != ("", None):
                            log.info("画面复核 | 「%s」目标区域已变化，取消本次输入", label)
                        previous = ("", None)
                        continue
                    key = "ocr:" + label
                    press_key = prompt_key(label)
                    x, y, right, bottom = box
                    point = ((x+right)//2, (y+bottom)//2)
            elif selector:
                selector.observe([], [])
            if latched:
                absent = absent+1 if latched not in visible else 0
                if absent >= 2:
                    log.info("执行反馈 | 连续两帧未再识别到「%s」，解除重复操作限制", latched.split(":", 1)[-1])
                    if selector:
                        selector.confirm_progress(succeeded=True)
                    latched = ""
            if not latched:
                prev_key, prev_point = previous
                if key and key == prev_key and max(abs(a-b) for a,b in zip(point, prev_point)) <= 3:
                    if desktop.window_title(output.hwnd) != title:
                        return
                    with output.burst_paused():
                        command = (Command(op="key_tap", key=press_key) if press_key
                                   else Command(op="mouse_click", x=point[0], y=point[1]))
                        log.info("动作依据 #%d | %s →「%s」 | 连续两帧落点偏差 ≤3px，"
                                 "窗口与标题复核通过 | 下发 %s", session.frames, source,
                                 key.split(":", 1)[-1], command.model_dump(exclude_unset=True))
                        if not output.execute(command):
                            log.warning("执行反馈 | 执行器未确认发送，本轮结束")
                            return
                    latched, absent = key, 0
                    if press_key:
                        status(f"已按 {press_key}，等待画面变化")
                    else:
                        status(f"已点击「{key.split(':', 1)[-1]}」，等待画面变化")
                elif not key and reader and len(visible) > 1 and selector:
                    if selector.cfg.mode == "shadow" and selector.result:
                        status(f"观察模式建议：{selector.result}")
                    else:
                        status("正在比较画面中的多个操作" if selector.task else "多个操作待确认，继续观察")
                elif not key:
                    status("自动读取任务和按钮" if reader else "中文 OCR 不可用，可用 F7 教按钮")
            previous = key, point
            await asyncio.sleep(0.2)
    finally:
        if selector and selector.task:
            selector.task.cancel()
        if experience is not None:
            experience.summarize()
        session.teaching = False
        cap.close()
