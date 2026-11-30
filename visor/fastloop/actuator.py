"""快环执行契约：`press(key, hold_ms)`。

方向盘不能等一个控制周期结束才松键，也不能让串口回显堵住采集循环，所以
`ExecutorKeyActuator` 用一个独立线程做「按下 → 精确等 → 抬起」，控制线程只
投递最新一条命令：

    key_down → hold_ms → key_up

队列只保留最新一条，旧的直接丢（转向命令过期就没价值了）。新命令到达时
当前按住会立刻松开再按新的，避免左右键同时按着。

`build_fast_executor()` 会把 ARPG 那套限速和连按关掉：赛车需要 15~30Hz 的
连续输出，而刷图执行器的默认下限是 25ms / 20 次每秒，且连按会把转向节奏
打乱。急停仍然走 `stop_all`，不受这里影响。
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Protocol

from ..config import ExecutorConfig
from ..executor import BaseExecutor, build_executor
from ..protocol import Command

log = logging.getLogger(__name__)

#: 队列里的「立即松键」唤醒哨兵（与 None=停止、tuple=按键 区分）
_RELEASE = object()


class KeyActuator(Protocol):
    """控制层只依赖这三个方法。"""

    def press(self, key: str, hold_ms: int) -> None: ...

    def release(self) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class Actuation:
    timestamp: float
    key: str
    hold_ms: int


class RecordingActuator:
    """只记录、不输出 —— 回放、单测和离线调参用。"""

    def __init__(self, *, hold_sleep: bool = False,
                 clock=time.perf_counter) -> None:
        self._clock = clock
        self._hold_sleep = hold_sleep
        self.events: list[Actuation] = []
        self.releases = 0

    def press(self, key: str, hold_ms: int) -> None:
        self.events.append(Actuation(self._clock(), key, int(hold_ms)))
        if self._hold_sleep:
            time.sleep(max(0, hold_ms) / 1000.0)

    def release(self) -> None:
        self.releases += 1

    def close(self) -> None:
        pass


class ExecutorKeyActuator:
    """把 `(key, hold_ms)` 落到真实执行器上。

    线程模型：
      - 控制线程 `press()` 只做一次非阻塞投递，绝不等待串口/按键；
      - 工作线程负责按下、精确保持、抬起；新命令会打断当前保持。
    """

    def __init__(self, executor: BaseExecutor, *, max_hold_ms: int = 1000,
                 poll_s: float = 0.002) -> None:
        self._executor = executor
        self._max_hold_ms = max(1, int(max_hold_ms))
        self._poll_s = max(0.0005, float(poll_s))
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._release_requested = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._current: str | None = None
        self._thread = threading.Thread(
            target=self._run, name="fastloop-keys", daemon=True)
        self.presses = 0
        self.dropped = 0
        self.errors = 0
        self._thread.start()

    # ---------------- 控制线程侧 ----------------

    def press(self, key: str, hold_ms: int) -> None:
        if self._stop.is_set():
            return
        # 新命令优先于尚未执行的松键请求
        self._release_requested.clear()
        item = (str(key).lower(), max(1, min(int(hold_ms), self._max_hold_ms)))
        self._idle.clear()
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            # 转向命令只认最新：挤掉旧的一条
            self.dropped += 1
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                pass

    def release(self) -> None:
        """松键并清空尚未执行的命令。"""
        self._drain()
        self._release_requested.set()
        # 唤醒可能正阻塞在 50ms 空闲等待里的工作线程
        try:
            self._queue.put_nowait(_RELEASE)
        except queue.Full:
            pass

    def wait_idle(self, timeout: float = 1.0) -> bool:
        return self._idle.wait(timeout)

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._release_requested.set()
        self._drain()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)
        try:
            self._executor.execute(Command(op="stop_all"))
        except Exception:  # noqa: BLE001
            log.exception("快环关闭时 stop_all 失败")
        close = getattr(self._executor, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                log.exception("关闭快环执行器失败")

    # ---------------- 工作线程侧 ----------------

    def _drain(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def _execute(self, cmd: Command) -> None:
        try:
            self._executor.execute(cmd)
        except Exception:  # noqa: BLE001
            self.errors += 1
            log.exception("快环按键失败 op=%s key=%s", cmd.op, cmd.key)

    def _down(self, key: str) -> None:
        self._current = key
        self.presses += 1
        self._execute(Command(op="key_down", key=key))

    def _sleep_short(self, seconds: float) -> None:
        """短睡一个轮询片。

        不用 `queue.get(timeout=...)`：Windows 的 Condition.wait 粒度可达
        ~15ms，会把 40ms 的按住拖成 55ms。`time.sleep` 的精度足够（实测
        平均误差 <1ms），下一轮用绝对 deadline 校正即可。
        """
        if seconds > 0:
            time.sleep(seconds)

    def _up(self) -> None:
        key = self._current
        self._current = None
        if key is not None:
            self._execute(Command(op="key_up", key=key))

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if self._release_requested.is_set():
                    self._release_requested.clear()
                    self._up()
                    self._idle.set()

                try:
                    item = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._current is None:
                        self._idle.set()
                    continue
                if item is None:
                    break
                if item is _RELEASE or self._release_requested.is_set():
                    self._release_requested.clear()
                    self._up()
                    self._idle.set()
                    continue

                key, hold = item
                self._down(key)
                deadline = time.perf_counter() + hold / 1000.0
                interrupted = False
                while not self._stop.is_set():
                    if self._release_requested.is_set():
                        self._release_requested.clear()
                        interrupted = True
                        break
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    # 不用 queue.get(timeout=...)：Windows 的 Condition.wait 粒度
                    # 可达 ~15ms，会把 40ms 的按住拖成 55ms。用 get_nowait + 短睡，
                    # 每 2ms 检查一次新命令/松键，按压时长才准。
                    try:
                        nxt = self._queue.get_nowait()
                    except queue.Empty:
                        self._sleep_short(min(remaining, self._poll_s))
                        continue
                    if nxt is None:
                        self._stop.set()
                        interrupted = True
                        break
                    if nxt is _RELEASE:
                        self._release_requested.clear()
                        interrupted = True
                        break
                    # 新命令比旧命令新：立刻换向
                    self._up()
                    key, hold = nxt
                    self._down(key)
                    deadline = time.perf_counter() + hold / 1000.0
                self._up()
                if interrupted:
                    self._idle.set()
        finally:
            self._up()
            self._idle.set()


def build_fast_executor(cfg: ExecutorConfig) -> BaseExecutor:
    """按现有执行器配置构建一个「无 ARPG 限速 / 无连按」的快环执行器。"""
    updates = {
        "min_action_interval_ms": 0,
        "max_actions_per_sec": 120,
        "rate_floor_jitter": 0.0,
    }
    mash = getattr(cfg, "mash", None)
    if mash is not None:
        updates["mash"] = mash.model_copy(update={"enabled": False})
    fast_cfg = cfg.model_copy(update=updates)
    return build_executor(fast_cfg)
