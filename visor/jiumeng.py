"""九梦仙域的连续引导识别。"""
from pathlib import Path
import time

import cv2

from .vision.imgio import imread_any
from .vision.ui_panels import match_button

TEMPLATES = Path(__file__).resolve().parents[1] / "profiles/jiumeng_web/templates"


def locate(frame, guide, button):
    # 先找引导文案，再在文案右侧的小范围内找按钮，两者来自同一张画面。
    for scale in dict.fromkeys((1.0, round(frame.shape[1] / 1899, 2), 0.8, 1.25)):
        if scale <= 0.1:
            continue
        text = cv2.resize(guide, None, fx=scale, fy=scale)
        anchor = match_button(frame, text, None, threshold=0.88)
        if anchor is None:
            continue
        roi = [anchor.x + int(157*scale), anchor.y - int(12*scale),
               int(190*scale), int(104*scale)]
        hit = match_button(frame, cv2.resize(button, None, fx=scale, fy=scale), roi, threshold=0.88)
        if hit:
            return hit.x, hit.y
    return None


def next_action(frame, guide, button, dialogue):
    h, w = frame.shape[:2]
    roi = [0, 0, w // 3, h // 3]
    for scale in dict.fromkeys((1.0, round(w / 1899, 2), 0.8, 1.25)):
        if scale <= 0.1:
            continue
        template = cv2.resize(dialogue, None, fx=scale, fy=scale)
        hit = match_button(frame, template, roi, threshold=0.91)
        if hit:
            return "跳过对话", (hit.x, hit.y)
    point = locate(frame, guide, button)
    return ("点击前往", point) if point else ("", None)


async def click_guide(session):
    from .webgame_teach import play_taught

    templates = [imread_any(TEMPLATES / name) for name in ("guide.png", "go.png", "skip_dialogue.png")]
    title = session.output.desktop.window_title(session.output.hwnd)
    if "九梦仙域" not in title:
        return
    matcher = None
    if all(image is not None for image in templates):
        matcher = lambda frame: next_action(frame, *templates)
    session.started_at = time.time()
    await play_taught(session, title, known_action=matcher)
