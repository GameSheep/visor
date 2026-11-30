"""桌面执行链的关键节点日志：让人看得见它到底在干什么。

桌面的动作全在另一个进程里（`run_webgame.py` 起的子进程，`pythonw` 没有
控制台），只写 `logs/webgame.log` 的话，用户开着 `start_desktop.cmd` 的窗口
也只能看到网页服务的几行字。这条链上真正需要解释的东西是：

- 请求了哪个模型、发了多少内容、回来了什么动作、用了多久
- 本机经验库（L0）有没有命中
- OCR 看到了哪些行、坐标在哪
- 为什么会认定"没有这个标签页"，于是开了新标签
- 鼠标从哪移到哪、点了哪个坐标、按了哪些键

所以：每条事件同时写一份 JSONL（`logs/desktop/trace.log`，给复盘和测试用）
和一行人能读的日志；网页服务（`run_server.py`，那个窗口有控制台）会跟着这个
文件把行打出来。**不要**在这里塞截图或整页原文 —— 日志要能一眼扫完。
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time

from .paths import data

log = logging.getLogger("webgame")

#: 超过这个大小就换一份，免得长期跑把盘写满。
MAX_BYTES = 4 << 20

_lock = threading.Lock()


def path():
    """当前数据目录下的轨迹文件。"""
    return data("logs", "desktop", "trace.log")


def full_enabled() -> bool:
    """是否连页面原文和模型回复一起记。

    默认关闭：轨迹是给"一眼扫完"用的，而且页面文字可能含私密内容（有回归
    测试守着"默认日志里不出现页面文字"）。本地排障时设
    `AUTOGAME_TRACE_FULL=1` 再跑，才能看到模型拿到的提示和它原样的回复。
    """
    return os.environ.get("AUTOGAME_TRACE_FULL", "").strip().lower() not in (
        "", "0", "false", "no", "off")


def trace(event: str, message: str = "", **fields) -> None:
    """记一条关键节点。`message` 应该是**能直接读**的一句话。"""
    # Keep external document text and model replies out of operational logs.
    content_events = {
        "goal": "已观察任务起点", "plan": "规划阶段", "l0": "本机经验命中",
        "tabs": "已读取标签页", "find_tab": "查找目标标签", "open_site": "导航至目标页面",
        "switch": "核对前台窗口", "click": "核对点击目标", "collect": "核对采集条目",
        "paste": "交付结果文件", "refuse": "已封锁无进展的点击或按键",
        "stall": "动作没有推进，检查重复点击", "judge": "已核对动作反馈", "done": "已核对完成条件",
        "finish": "任务结束", "observe": "观察前台窗口", "invalid": "动作参数无效",
    }
    if event in content_events and not full_enabled():
        fields = {key: value for key, value in fields.items()
                  if key in {"job", "model", "state", "collected", "attempts", "scrolls", "similarity",
                             "ocr_rows", "visual", "x", "y", "from_x", "from_y", "count", "dead"}}
        detail = " ".join(f"{k}={v}" for k, v in fields.items() if k != "job")
        message = (content_events[event] + " " + detail).strip()
    line = {"at": time.time(), "event": str(event), "msg": str(message or event)}
    for key, value in fields.items():
        if value is not None and value != "":
            line[key] = value
    target = path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with _lock:
            if target.exists() and target.stat().st_size > MAX_BYTES:
                target.replace(target.with_name("trace.1.log"))
            with target.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
    except OSError:
        # 日志写不了不该让任务停下来，控制台那一路还在。
        pass
    log.info("[桌面] %s", line["msg"])


def follow(on_line, *, stop=None, poll_s: float = 0.4, from_start: bool = False) -> None:
    """把新写入的行交给 `on_line`，直到 `stop` 被置位。

    `run_server.py` 用它把桌面进程的日志搬到控制台窗口。只处理**完整行**：
    另一头可能正写到一半，半行读出来会变成乱码，下一次又重复。
    """
    target = path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch(exist_ok=True)
    except OSError:
        return
    offset = 0 if from_start else target.stat().st_size
    pending = b""
    while not (stop is not None and stop.is_set()):
        try:
            size = target.stat().st_size
            if size < offset:  # 被换过或清空过，从头再来
                offset, pending = 0, b""
            if size == offset:
                if stop is not None:
                    stop.wait(poll_s)
                else:
                    time.sleep(poll_s)
                continue
            with target.open("rb") as handle:
                handle.seek(offset)
                chunk = handle.read()
                offset = handle.tell()
        except OSError:
            if stop is not None:
                stop.wait(poll_s)
            else:
                time.sleep(poll_s)
            continue
        pending += chunk
        *lines, pending = pending.split(b"\n")
        for raw in lines:
            text = raw.decode("utf-8", "replace").strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except ValueError:
                record = {"msg": text, "at": time.time()}
            on_line(record)
