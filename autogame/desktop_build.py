"""桌面执行链的代码版本戳：分清「新代码」和「还在跑旧代码的进程」。

后台监听器（`run_webgame.py --background`）是常驻进程，改动磁盘上的代码
不会让它自动换掉。桌面任务本身每次起新进程、读新代码，但按 F8/F9 的那层
循环仍是启动时那一份。曾经的表现是：网页服务重启了，任务却像"不知道有
find_tab / open_site"，答复看上去像模型胡言乱语。

所以监听器每隔十几秒在会上写一次心跳，附上**它启动时载入的**版本戳；
网页服务收单时把磁盘上的版本戳和心跳比一下，不一致就在对话里说清楚
"重启哪一步"，而不是让人猜。
"""
from __future__ import annotations

import json
import time
from hashlib import sha256

from .paths import code, data

#: 心跳超过这个秒数就当作监听器没在跑（对话页另有一条排队超时提示）。
BEAT_TTL = 120.0

FILES = (
    "run_webgame.py",
    "autogame/desktop_agent.py",
    "autogame/desktop_posts.py",
    "autogame/desktop_collector.py",
    "autogame/desktop_tabs.py",
    "autogame/desktop_trace.py",
    "autogame/desktop_stall.py",
    "autogame/cursor_trail.py",
    "autogame/assistant/desktop.py",
    "autogame/assistant/desktop_services.py",
    "scripts/chrome_tabs.ps1", "scripts/read_chrome_links.ps1",
    "autogame/executor/windows_local.py", "autogame/decision/model_io.py",
)


def stamp() -> str:
    """磁盘上桌面执行链的版本戳（文件内容 SHA-256）。"""
    parts = []
    for name in FILES:
        try:
            digest = sha256(code(name).read_bytes()).hexdigest()
        except OSError:
            parts.append(name + ":-")
        else:
            parts.append(f"{name}:{digest}")
    return sha256("|".join(parts).encode()).hexdigest()[:12]


def _path(directory=None):
    return (data("logs") if directory is None else directory) / "listener.json"


def beat(loaded: str, started: float, *, now: float | None = None, directory=None) -> None:
    """监听器定期调用。`loaded` 是它启动时载入的版本戳，不能在心跳里重算。"""
    path = _path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"stamp": str(loaded), "started": float(started), "at": now or time.time()}
    from .atomic import atomic_write_json
    atomic_write_json(path, record)


def listener(directory=None) -> dict:
    try:
        record = json.loads(_path(directory).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(record, dict) or not record.get("stamp"):
        return {}
    return record


def stale_note(*, now: float | None = None, directory=None) -> str:
    """后台监听器还在跑旧代码时返回一句可照做的说明，否则返回空串。"""
    record = listener(directory)
    if not record:
        return ""
    now = now or time.time()
    try:
        beat_at = float(record.get("at") or 0)
        started = float(record.get("started") or 0)
    except (TypeError, ValueError):
        return ""
    if now - beat_at > BEAT_TTL:
        # 没在跑：排队超时的提示比这条更准，这里不重复说。
        return ""
    if record.get("stamp") == stamp():
        return ""
    origin = time.strftime("%H:%M", time.localtime(started)) if started else "未知时间"
    return (f"后台执行器启动于 {origin}，早于这次代码改动。"
            "本次任务会用新代码执行；要连 F8/F9 监听一起更新，先运行 "
            "start_webgame.cmd --stop，再重新启动。")
