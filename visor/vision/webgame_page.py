"""从 Windows 中文 OCR 的行框中定位普通任务按钮和带下划线的对话回复。"""
import re

import cv2
import numpy as np


class PageReader:
    def __init__(self):
        from winrt.windows.globalization import Language
        from winrt.windows.media.ocr import OcrEngine

        self.max_dimension = OcrEngine.max_image_dimension
        self.browser_chrome = True
        self.engine = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
        if self.engine is None:
            raise RuntimeError("Windows 中文文字识别组件不可用")

    async def read(self, frame):
        from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.storage.streams import DataWriter

        height, width = frame.shape[:2]
        # 浏览器地址栏和书签不用参与页面判断。
        top = min(180, height // 6) if self.browser_chrome else 0
        gray = cv2.cvtColor(frame[top:], cv2.COLOR_BGR2GRAY)
        scale = min(1.0, self.max_dimension / max(gray.shape))
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale)
        with DataWriter() as writer:
            writer.write_bytes(gray.tobytes())
            with SoftwareBitmap.create_copy_from_buffer(writer.detach_buffer(), BitmapPixelFormat.GRAY8,
                                                       gray.shape[1], gray.shape[0]) as bitmap:
                result = await self.engine.recognize_async(bitmap)
        rows = []
        for line in result.lines:
            boxes = [w.bounding_rect for w in line.words]
            if not boxes:
                continue
            x = int(min(b.x for b in boxes) / scale)
            y = int(min(b.y for b in boxes) / scale) + top
            right = int(max(b.x+b.width for b in boxes) / scale)
            bottom = int(max(b.y+b.height for b in boxes) / scale) + top
            if right > x and bottom > y:
                rows.append((re.sub(r"\s+", "", line.text), (x, y, right, bottom)))
        return rows


_FORBIDDEN_GAME_WORDS = (
    "充值", "首充", "特惠", "礼包", "购买", "消耗", "付费", "元宝", "钻石",
    "点券", "氪金", "vip", "会员", "商城", "商店", "出售", "删除", "销毁",
    "分解红装", "分解橙装", "绑定", "原地复活",
)


def prompt_key(text):
    upper = text.upper()
    match = re.fullmatch(
        r"(?:请)?按(?:下)?[【\[(]?(空格键?|回车键?|SPACE|ENTER|ESC|F|E|G)[】\])]?(?:键)?(?:继续|开始|对话|交谈|跳过|确认|交互|拾取|关闭|打开)?",
        upper,
    )
    if match:
        tok = match[1]
        if tok in ("空格", "空格键", "SPACE"):
            return "SPACE"
        if tok in ("回车", "回车键", "ENTER"):
            return "ENTER"
        if tok == "ESC":
            return "ESCAPE"
        if len(tok) == 1 and tok in ("F", "E", "G") and len(upper) >= 3:
            return tok
    return None


def page_choices(frame, rows):
    buttons = {
        "点击前往", "前往任务", "继续对话", "跳过对话", "跳过剧情", "接受任务", "提交任务", "完成任务",
        "交付任务", "下一步", "进入下一关", "下一关", "继续冒险", "继续游戏", "开始游戏", "进入游戏",
        "领取任务奖励", "领取奖励", "一键领取", "每日签到", "立即签到", "再次挑战", "继续挑战",
        "自动战斗", "自动寻路", "免费复活", "返回主城", "继续剧情",
        "next", "continue", "acceptquest", "completequest", "claim", "startgame",
    }
    rewards = [box for text, box in rows if "任务奖励" in text]
    candidates = []
    quests = []
    for text, box in rows:
        x, y, right, bottom = box
        low = text.lower()
        if any(word in low for word in _FORBIDDEN_GAME_WORDS):
            continue
        if text.strip("【】[]〈〉<>。").lower() in buttons or prompt_key(text):
            candidates.append((text, box))
            continue
        # 任务奖励下方同一栏的彩色下划线是对话选项的可点击证据。
        h = bottom-y
        if x < frame.shape[1] * 0.4 and re.match(r"^[\[【（(]?(?:主线|支线|日常)", text):
            if any(0 <= ny-bottom <= 2*h and abs(nx-x) < 3*h
                   and re.match(r"^(找到|寻找|前往|对话|击败|击杀|收集|采集|交付|探索)", hint)
                   for hint, (nx, ny, _, _) in rows):
                quests.append((text, box))
        if not any(abs(rx-x) < 3*h and 0 <= y-rb <= 3*h for rx, _, _, rb in rewards):
            continue
        if len(text) < 5 or right-x < 3*h:
            continue
        strip = frame[max(y,bottom-4):bottom+max(6,h//2), x:right]
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, (14, 75, 90), (43, 255, 255))
        if np.max(np.mean(yellow > 0, axis=1)) >= 0.55:
            candidates.append((text, box))
    return candidates or ([] if rewards else quests)


def candidate(frame, rows):
    choices = page_choices(frame, rows)
    return choices[0] if len(choices) == 1 else None


def task_buttons(frame, rows):
    """识别带独立按钮边框的任务短语，例如尚未录入的「前往山谷」。"""
    choices = []
    for text, box in rows:
        if not re.fullmatch(r"(?:前往|寻找|询问|交谈|查看|交付|继续|进入|拜访|追踪|挑战|领取).{1,9}", text):
            continue
        if any(word in text.lower() for word in _FORBIDDEN_GAME_WORDS):
            continue
        x, y, right, bottom = box
        h, w = bottom-y, right-x
        left, top = max(0, x-3*h), max(0, y-h)
        roi = frame[top:bottom+h, left:right+3*h]
        edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 45, 130)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            bx, by, bw, bh = cv2.boundingRect(contour)
            if (w < bw <= w+5*h and h < bh <= 3*h
                    and bx+left < x and by+top < y and bx+left+bw >= right and by+top+bh >= bottom
                    and cv2.contourArea(contour) > 0.7*bw*bh):
                choices.append((text, box))
                break
    return choices


def unchanged(old, new, box):
    x, y, r, b = box
    return old.shape == new.shape and cv2.absdiff(old[y:b, x:r], new[y:b, x:r]).mean() < 9


