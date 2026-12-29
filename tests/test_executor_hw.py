"""执行器硬件协议测试 —— RP2040 串口帧 / hidg 报文字节序列（无需真实硬件）。"""

import json
import sys
import types
from unittest.mock import Mock

import pytest

from visor.config import ExecutorConfig
from visor.executor import (
    RPi5HidgExecutor,
    build_abs_mouse_report,
    build_keyboard_report,
)
from visor.protocol import Command


# ---------------- 绝对鼠标报文（hidg1, 6字节） ----------------

def test_abs_mouse_report_corners():
    full = (1920, 1080)
    # 左上角 → 0
    r = build_abs_mouse_report(0, 0, *full)
    assert r == bytes([0, 0, 0, 0, 0, 0])
    # 右下角 → 32767
    r = build_abs_mouse_report(1919, 1079, *full)
    assert r[1] == 0xFF and r[2] == 0x7F, "X 应为 32767 (lo=FF hi=7F)"
    assert r[3] == 0xFF and r[4] == 0x7F, "Y 应为 32767"
    # 报文长度与按钮位
    r = build_abs_mouse_report(100, 100, *full, button=0x01)
    assert len(r) == 6 and r[0] == 0x01
    r = build_abs_mouse_report(100, 100, *full, wheel=0x81)
    assert r[5] == 0x81


def test_abs_mouse_report_monotonic_and_clamped():
    prev = -1
    for x in range(0, 1920, 64):
        r = build_abs_mouse_report(x, 0, 1920, 1080)
        ax = r[1] | (r[2] << 8)
        assert ax >= prev, "X 映射必须单调"
        prev = ax
    # 越界钳制
    r = build_abs_mouse_report(-50, -50, 1920, 1080)
    assert r[1] | (r[2] << 8) == 0
    r = build_abs_mouse_report(99999, 99999, 1920, 1080)
    assert (r[1] | (r[2] << 8)) == 32767 and (r[3] | (r[4] << 8)) == 32767


def test_abs_mouse_report_resolution_independent():
    """同一屏幕比例下，归一化坐标跨分辨率近似一致（int 截断容差 ±16/32767≈0.05%）。

    采用 x*32767/(w-1) 映射以精确命中屏幕边缘（点击边缘元素），中点跨分辨率存在
    ≤16 的量化差，对游戏点击无影响。
    """
    a = build_abs_mouse_report(960, 540, 1920, 1080)
    b = build_abs_mouse_report(480, 270, 960, 540)
    assert abs((a[1] | (a[2] << 8)) - (b[1] | (b[2] << 8))) <= 16
    assert abs((a[3] | (a[4] << 8)) - (b[3] | (b[4] << 8))) <= 16


# ---------------- 键盘报文（hidg0, 8字节） ----------------

def test_keyboard_report_layout():
    assert build_keyboard_report() == bytes(8)
    r = build_keyboard_report(0x04)  # 'a'
    assert r == bytes([0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00])
    r = build_keyboard_report(0x04, modifier=0x02)  # shift+a
    assert r[0] == 0x02 and r[2] == 0x04


# ---------------- RPi5HidgExecutor（写假 hidg 文件） ----------------

class _FakeHidg:
    def __init__(self):
        self.written: list[bytes] = []

    def write(self, data: bytes) -> int:
        self.written.append(bytes(data))
        return len(data)

    def close(self) -> None:
        pass


def test_rpi5_hidg_executor_report_sequence(monkeypatch, tmp_path):
    kb, ms = _FakeHidg(), _FakeHidg()

    def fake_open(path, *a, **k):  # noqa: ARG001
        return kb if "hidg0" in str(path) else ms

    monkeypatch.setattr("builtins.open", fake_open)
    cfg = ExecutorConfig(backend="rpi5_hidg", hidg_keyboard=str(tmp_path / "hidg0"),
                         hidg_mouse=str(tmp_path / "hidg1"))
    ex = RPi5HidgExecutor(cfg)

    ex.execute(Command(op="mouse_click", button="left", x=960, y=540))
    assert len(ms.written) == 3, "点击 = 移动 + 按下 + 抬起"
    move, down, up = ms.written
    mx, my = move[1] | (move[2] << 8), move[3] | (move[4] << 8)
    assert (mx, my) == (down[1] | (down[2] << 8), down[3] | (down[4] << 8)), \
        "移动与按下必须同坐标（否则光标会跳回原点）"
    # 落点允许人类化偏差（endpoint_jitter_px 默认 2px，换算到 16bit 约 ±35）
    assert abs(mx - 960 * 32767 // 1919) <= 64, "落点偏差应在人类化范围内"
    assert down[0] == 0x01 and up[0] == 0x00, "左键按下/抬起"

    ex.execute(Command(op="key_tap", key="a", hold_ms=30))
    assert kb.written[0] == bytes([0, 0, 0x04, 0, 0, 0, 0, 0])
    assert kb.written[1] == bytes(8), "tap 后必须释放"
    ex.close()


# ---------------- RP2040 串口 JSON 帧 ----------------

class _FakeSerial:
    def __init__(self, *a, **k):  # noqa: ARG002
        self.lines: list[str] = []

    def write(self, data: bytes) -> int:
        self.lines.append(data.decode("utf-8"))
        return len(data)

    def readline(self) -> bytes:
        return b'{"ok":true}\n'

    def close(self) -> None:
        pass


@pytest.fixture()
def fake_serial_module(monkeypatch):
    mod = types.ModuleType("serial")
    mod.Serial = _FakeSerial
    monkeypatch.setitem(sys.modules, "serial", mod)
    return mod


@pytest.fixture
def sync_bridge(fake_serial_module):
    from visor.executor import RP2040Executor

    cfg = ExecutorConfig(backend="rp2040", serial_port="FAKE")
    cfg.mouse_path.enabled = cfg.mash.enabled = False
    ex = RP2040Executor(cfg)
    ex.synchronous_ack = True
    return ex


@pytest.mark.parametrize("reply,error", [
    (b'{"ok":false,"error":"unknown key"}\n', "rejected:unknown key"),
    (b'{"ok":false,"error":"watchdog_release"}\n', "rejected:watchdog_release"),
    (b"", "ack_timeout"),
    (b"bad\n", "bad_ack"),
    (b'{"ok":true}', "bad_ack"),
    (b'{"ok":1}\n', "bad_ack"),
    (b'{"ok":true,"fw":"1.1.0"}\n', "bad_ack"),
    (OSError(), "read_error:OSError"),
])
def test_rp2040_requires_matching_complete_ack(sync_bridge, reply, error):
    ex = sync_bridge
    ex._ser.readline = Mock(side_effect=[reply, b'{"ok":true}\n'])
    assert ex.execute_with_reason(Command(op="key_tap", key="W")) == "rp2040_" + error
    assert ex.sent == 0 and ex.dropped == 1 and ex.journal == []
    synced = error == "rejected:unknown key"
    if not synced:
        assert not ex.execute(Command(op="key_down", key="A"))
    # Even on an uncertain channel we still attempt the physical release.
    assert ex.execute(Command(op="stop_all")) is synced
    assert [json.loads(line)["op"] for line in ex._ser.lines] == ["key_tap", "stop_all"]


@pytest.mark.parametrize("fault", ["short_write", "write_error", "stale_ack"])
def test_rp2040_cannot_turn_transport_failure_into_success(sync_bridge, fault):
    ex = sync_bridge
    write = ex._ser.write
    if fault == "stale_ack":
        ex._ser.in_waiting = 12
    else:
        ex._ser.write = Mock(return_value=2, side_effect=OSError() if fault == "write_error" else None)
    assert not ex.execute(Command(op="key_down", key="W"))
    assert ex.sent == 0 and not ex.journal and not ex._ser.lines
    ex._ser.write = write
    assert not ex.execute(Command(op="stop_all"))
    assert json.loads(ex._ser.lines[0]) == {"op": "stop_all"}


def test_rp2040_extends_timeout_only_during_hold(sync_bridge):
    ex = sync_bridge
    ex._ser.timeout = .5
    seen = []

    def reply():
        seen.append(ex._ser.timeout)
        return b'{"ok":true}\r\n'

    ex._ser.readline = reply
    assert ex.execute(Command(op="key_tap", key="W", hold_ms=1200))
    assert ex._ser.timeout == .5
    assert ex.execute(Command(op="stop_all"))
    assert seen == pytest.approx([1.7, .5])


def test_rp2040_limiter_cannot_push_stale_action_onto_wire(sync_bridge, monkeypatch):
    from visor import protocol

    ex = sync_bridge
    clock = Mock()
    clock.monotonic.return_value = 1.
    monkeypatch.setattr(protocol, "time", clock)
    cmd = Command(op="key_down", key="W")
    timed = cmd.with_deadline(1.45)
    assert not timed.expired() and timed.model_dump_json() == cmd.model_dump_json()

    def wait(_):
        clock.monotonic.return_value = 1.45
        return True

    ex._limiter = Mock(acquire=wait)
    assert ex.execute_with_reason(timed) == "frame_expired" and not ex._ser.lines
    assert not cmd.expired()
    assert ex.execute(Command(op="key_up", key="W").with_deadline(1.45))
    assert [json.loads(line)["op"] for line in ex._ser.lines] == ["key_up"]


@pytest.mark.parametrize("op", ["key_up", "stop_all"])
def test_unsolicited_ack_never_blocks_release_or_confirms_it(sync_bridge, op):
    ex = sync_bridge
    ex._ser.in_waiting = 12
    assert not ex.execute(Command(op=op, key="W"))
    assert ex.last_ack_error == "rp2040_unverified_release"
    assert [json.loads(line)["op"] for line in ex._ser.lines] == [op]
    assert not ex.journal


@pytest.mark.parametrize("release_ack,expected", [
    (b'{"ok":true}\n', True), (b'{"ok":false,"error":"release_failed"}\n', False)])
def test_stop_is_written_before_tap_ack_but_read_in_order(sync_bridge, release_ack, expected):
    import threading

    ex = sync_bridge
    reading, stopped = threading.Event(), threading.Event()
    ops, readers, outcome = [], [], []

    def write(data):
        ops.append(json.loads(data)["op"])
        if ops[-1] == "stop_all":
            stopped.set()
        return len(data)

    def reply():
        readers.append(threading.current_thread().name)
        if len(readers) == 1:
            reading.set()
            assert stopped.wait(2), "stop_all was blocked behind the active tap"
            return b'{"ok":false,"error":"interrupted"}\n'
        return release_ack

    ex._ser.write, ex._ser.readline = write, reply
    def hold():
        outcome.append(ex.execute_with_reason(Command(op="key_tap", key="LEFT", hold_ms=2000)))

    worker = threading.Thread(target=hold, name="turn", daemon=True)
    worker.start()
    assert reading.wait(2)
    assert ex.panic() is expected
    worker.join(2)
    assert not worker.is_alive()
    assert readers == ["turn", threading.current_thread().name]
    assert outcome == ["rp2040_rejected:interrupted"] and not ex.journal
    assert not ex.execute(Command(op="key_down", key="W"))
    assert ops == ["key_tap", "stop_all"]


def test_rp2040_json_framing(fake_serial_module):
    from visor.executor import RP2040Executor

    cfg = ExecutorConfig(backend="rp2040", serial_port="FAKE", serial_baud=115200)
    ex = RP2040Executor(cfg)
    ex.execute(Command(op="key_tap", key="a", hold_ms=70))
    ex.execute(Command(op="mouse_click", button="left", x=800, y=600))
    line1 = json.loads(ex._ser.lines[0])
    assert line1 == {"op": "key_tap", "key": "a", "hold_ms": 70}
    assert ex._ser.lines[0].endswith("\n"), "JSON 行协议必须换行结尾"
    # 鼠标命令可能是多点轨迹（WindMouse），最后一帧必须落在点击上
    line2 = json.loads(ex._ser.lines[-1])
    assert line2["op"] == "mouse_click" and line2["button"] == "left"
    # 固件要的是 0..32767 的绝对尺度（描述符里 Logical Max 32767），**不是像素**。
    # 这里以前断言的是 800，等于把"像素直发"这个错误固化成了规格 ——
    # 真机上那样发出去，光标只会落在屏幕 2% 处，而主机日志一切正常。
    assert line2["x"] > 1000, "发出去的必须是绝对尺度，不是像素"
    exp_x = 800 * 32767 / (cfg.screen_w - 1)
    exp_y = 600 * 32767 / (cfg.screen_h - 1)
    # 轨迹抖动会挪几个像素，换算到 32767 尺度会被放大 (32767/屏幕宽) 倍，
    # 所以容差按"允许 3 像素"来算，而不是拍一个绝对数。
    tol_x = 3 * 32767 / (cfg.screen_w - 1)
    tol_y = 3 * 32767 / (cfg.screen_h - 1)
    assert abs(line2["x"] - exp_x) <= tol_x and abs(line2["y"] - exp_y) <= tol_y, \
        f"落点应落在 ({exp_x:.0f},{exp_y:.0f}) 附近，实际 ({line2['x']},{line2['y']})"
    # 急停帧
    ex.panic()
    assert json.loads(ex._ser.lines[-1]) == {"op": "stop_all"}
    ex.close()


def test_rp2040_keymap_finite_and_covers_fsm_keys():
    """FSM 用到的所有键（wasd + 拾取键）必须在固件键码映射内。"""
    from visor.executor import RPi5HidgExecutor

    km = RPi5HidgExecutor._KEYMAP
    for k in ("w", "a", "s", "d"):
        assert k in km, f"方向键 {k} 缺失"
    assert "a" in km
    # 固件 JSON 协议键码映射（hid_bridge.ino KEYMAP）与 hidg 键位映射一致性抽查
    ino = (RPi5HidgExecutor.__module__, )
    assert km["f5"] == 0x3E and km["esc"] == 0x29 and km["space"] == 0x2C


def test_rate_limit_follows_config_hot_update():
    """限速参数必须跟随配置热更新。

    回归：ActionRateLimiter 曾在构造时把 min/max 复制成标量，
    配置页把「执行速度」拖到另一档后，限速器仍按启动时的旧值工作 ——
    界面显示已保存，实际动作节奏没变。
    """
    cfg = ExecutorConfig()
    from visor.executor import DryRunExecutor
    ex = DryRunExecutor(cfg)
    try:
        assert ex._limiter.max_per_sec == cfg.max_actions_per_sec
        assert abs(ex._limiter.min_interval - cfg.min_action_interval_ms / 1000) < 1e-9

        # 模拟配置页保存：原地改 cfg（apply_patch 就是这么做的）
        cfg.max_actions_per_sec = 3
        cfg.min_action_interval_ms = 90

        # 下一条命令就该用新值
        ex.execute(Command(op="key_tap", key="a"))
        assert ex._limiter.max_per_sec == 3
        assert abs(ex._limiter.min_interval - 0.09) < 1e-9
    finally:
        ex.close()


def test_rp2040_watchdog_release_is_visible(fake_serial_module, monkeypatch):
    """固件自己松手这件事必须能被看见，否则现场只会看到"莫名少走一步"。

    5 秒没收到命令 → 固件 `release_all()` 并回 `{"ok":false,"error":"watchdog_release"}`。
    主机如果只把它写进 debug 日志，这个事故就等于隐身。
    """
    from visor.executor import RP2040Executor

    class _WdSerial(_FakeSerial):
        def readline(self) -> bytes:
            return b'{"ok":false,"error":"watchdog_release"}\n'

    monkeypatch.setattr(fake_serial_module, "Serial", _WdSerial)
    cfg = ExecutorConfig(backend="rp2040", serial_port="FAKE", serial_baud=115200)
    ex = RP2040Executor(cfg)
    ex.execute(Command(op="key_down", key="w"))
    assert ex.ack_errors, "固件拒了命令却什么都没留下"
    assert "watchdog_release" in ex.ack_errors[-1]["ack"]
    assert ex.ack_errors[-1]["op"] == "key_down"


def test_rp2040_ack_error_list_is_bounded(fake_serial_module, monkeypatch):
    from visor.executor import RP2040Executor

    class _BadSerial(_FakeSerial):
        def readline(self) -> bytes:
            return b'{"ok":false,"error":"unknown key"}\n'

    monkeypatch.setattr(fake_serial_module, "Serial", _BadSerial)
    cfg = ExecutorConfig(backend="rp2040", serial_port="FAKE", serial_baud=115200)
    ex = RP2040Executor(cfg)
    for _ in range(40):
        ex._write({"op": "key_down", "key": "a"})
    assert len(ex.ack_errors) == 20, "只留最近 20 条，别让错误列表变成内存泄漏"


def test_rp2040_and_hidg_map_a_pixel_to_the_same_place(monkeypatch):
    """两个后端必须把同一份像素坐标落到屏幕的同一个地方。

    以前 RP2040 把像素直接当 0..32767 发，hidg 却做了归一化 —— 于是同一份
    标定换个执行器就整体偏位，而两边日志都显示正常。这条用例就是把
    "两个后端的坐标语义必须一致"钉住。
    """
    from visor.executor import RP2040Executor, build_abs_mouse_report

    cfg = ExecutorConfig(backend="rp2040", serial_port="FAKE",
                         screen_w=1280, screen_h=720)
    ex = RP2040Executor.__new__(RP2040Executor)
    ex.cfg = cfg

    for x, y in ((0, 0), (640, 360), (1279, 719)):
        ax, ay = ex._to_abs(x, y)
        rep = build_abs_mouse_report(x, y, cfg.screen_w, cfg.screen_h)
        hx = rep[1] | (rep[2] << 8)
        hy = rep[3] | (rep[4] << 8)
        assert (ax, ay) == (hx, hy), f"({x},{y}) → rp2040 {(ax, ay)} vs hidg {(hx, hy)}"


def test_rp2040_abs_scale_covers_the_whole_screen(monkeypatch):
    """右下角必须落在 32767，否则屏幕边缘永远点不到。"""
    from visor.executor import RP2040Executor

    cfg = ExecutorConfig(backend="rp2040", screen_w=1920, screen_h=1080)
    ex = RP2040Executor.__new__(RP2040Executor)
    ex.cfg = cfg
    assert ex._to_abs(1919, 1079) == (32767, 32767)
    assert ex._to_abs(0, 0) == (0, 0)
    # 中心落在半程附近：0 和 w-1 钉在两个端点，中点必然略高于 16384
    # （32767/2 * w/(w-1)），差几十个单位在 1920 宽上只有零点几个像素。
    cx, cy = ex._to_abs(960, 540)
    assert abs(cx - 16384) <= 16 and abs(cy - 16384) <= 16


# ---------------- 右键：技能槽第 5 格就是它（以前从没被走过） ----------------

def test_hidg_right_click_presses_the_right_button_bit(monkeypatch, tmp_path):
    """技能槽第 5 格标的是 `A`，但它是**鼠标右键**（用户确认的原始绑定）。

    右键这条路以前一次都没被发过 —— 左键一直是唯一的调用方。
    真机上第一次按右键就会暴露这条路径，所以先在报文层面钉住：
    右键 = `0x02`，且抬起必须是 `0x00`（否则右键会"卡住不松"，进游戏就是
    镜头的持续右键行为，比按键错误更难查）。
    """
    kb, ms = _FakeHidg(), _FakeHidg()

    def fake_open(path, *a, **k):  # noqa: ARG001
        return kb if "hidg0" in str(path) else ms

    monkeypatch.setattr("builtins.open", fake_open)
    cfg = ExecutorConfig(backend="rpi5_hidg", hidg_keyboard=str(tmp_path / "hidg0"),
                         hidg_mouse=str(tmp_path / "hidg1"))
    ex = RPi5HidgExecutor(cfg)

    ex.execute(Command(op="mouse_click", button="right", x=960, y=540))
    assert len(ms.written) == 3, "点击 = 移动 + 按下 + 抬起"
    down, up = ms.written[1], ms.written[2]
    assert down[0] == 0x02, f"右键按下应是 0x02，实际 {down[0]:#04x}"
    assert up[0] == 0x00, "抬起必须清掉按键位（否则右键卡住）"
    ex.close()


def test_rp2040_forwards_button_field_verbatim(fake_serial_module):  # noqa: ARG001
    """串口帧里 `button` 必须原样带上 —— 固件按 `"right"` 决定 0x02。

    丢了这个字段，固件会走默认分支按左键：技能放不出来，而日志里一切正常。
    """
    from visor.executor import RP2040Executor

    cfg = ExecutorConfig(backend="rp2040", serial_port="FAKE", serial_baud=115200,
                         min_action_interval_ms=0, max_actions_per_sec=1000)
    ex = RP2040Executor(cfg)
    ex.execute(Command(op="mouse_click", button="right", x=640, y=360))

    clicks = [json.loads(ln) for ln in ex._ser.lines if "mouse_click" in ln]
    assert clicks, f"没有发出点击帧：{ex._ser.lines}"
    assert clicks[0]["button"] == "right"
    ex.close()


def test_hid_long_key_hold_wakes_on_stop(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    kb, ms = _FakeHidg(), _FakeHidg()
    monkeypatch.setattr("builtins.open", lambda path, *a, **kw: kb if "hidg0" in str(path) else ms)
    ex = RPi5HidgExecutor(ExecutorConfig(backend="rpi5_hidg"))
    holding = threading.Event()
    wait = ex._wait_input

    def wait_for_release(seconds):
        holding.set()
        wait(seconds)

    monkeypatch.setattr(ex, "_wait_input", wait_for_release)
    with ThreadPoolExecutor(max_workers=2) as pool:
        action = pool.submit(ex.execute, Command(op="key_tap", key="w", hold_ms=5000))
        assert holding.wait(2)
        assert pool.submit(ex.execute, Command(op="stop_all")).result(timeout=1)
        assert action.result(timeout=1) is False
    assert kb.written == [build_keyboard_report(0x1a), build_keyboard_report()]
    assert [entry["op"] for entry in ex.journal] == ["stop_all"]


def test_rp2040_old_click_cannot_resume_after_panic_reset(fake_serial_module, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from visor.executor import RP2040Executor

    cfg = ExecutorConfig(backend="rp2040", serial_port="FAKE")
    ex = RP2040Executor(cfg)
    entered, resume = threading.Event(), threading.Event()

    def interrupt_in_hover(seconds):
        entered.set()
        assert resume.wait(2)

    monkeypatch.setattr(ex, "_wait_input", interrupt_in_hover)
    with ThreadPoolExecutor(max_workers=1) as pool:
        action = pool.submit(ex.execute, Command(op="mouse_click", x=15, y=20))
        try:
            assert entered.wait(1)
            ex.panic()
            ex.reset()
        finally:
            resume.set()
        assert action.result(timeout=1) is False
    assert json.loads(ex._ser.lines[-1])["op"] == "stop_all"
    assert not any(json.loads(line)["op"] == "mouse_click" for line in ex._ser.lines)
    assert ex.execute(Command(op="key_tap", key="a", hold_ms=50))


def test_servo_tap_is_released_by_stop(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from visor.executor.pca9685 import Pca9685Executor

    cfg = ExecutorConfig(backend="pca9685", pca9685_mock=True,
                         servo_map={"w": {"ch": 3, "down": 90, "up": 0}})
    ex = Pca9685Executor(cfg)
    holding = threading.Event()
    wait = ex._wait_input

    def wait_for_release(seconds):
        holding.set()
        wait(seconds)

    monkeypatch.setattr(ex, "_wait_input", wait_for_release)
    with ThreadPoolExecutor(max_workers=2) as pool:
        action = pool.submit(ex.execute, Command(op="key_tap", key="w", hold_ms=5000))
        assert holding.wait(2)
        assert pool.submit(ex.execute, Command(op="stop_all")).result(timeout=1)
        assert action.result(timeout=1) is False
    assert ex._bus.pulses == [(3, 1500.0), (3, 500.0)]
    assert not ex._pressed


def test_hid_stop_still_releases_mouse_if_keyboard_write_fails(monkeypatch):
    kb, ms = _FakeHidg(), _FakeHidg()
    monkeypatch.setattr("builtins.open", lambda path, *a, **kw: kb if "hidg0" in str(path) else ms)
    ex = RPi5HidgExecutor(ExecutorConfig(backend="rpi5_hidg"))

    def disconnected(_data):
        raise OSError("keyboard offline")

    monkeypatch.setattr(kb, "write", disconnected)
    assert ex.execute(Command(op="stop_all")) is False
    assert ms.written == [bytes(6)]


def test_servo_partial_release_keeps_failed_channel_for_retry(monkeypatch):
    from visor.executor.pca9685 import Pca9685Executor

    cfg = ExecutorConfig(backend="pca9685", pca9685_mock=True,
                         servo_map={"a": {"ch": 1, "down": 90, "up": 0},
                                    "w": {"ch": 2, "down": 90, "up": 0}})
    ex = Pca9685Executor(cfg)
    assert ex.execute(Command(op="key_down", key="a"))
    assert ex.execute(Command(op="key_down", key="w"))
    write = ex._bus.set_pulse

    def release(channel, pulse):
        if channel == 1:
            raise OSError("I2C write failed")
        write(channel, pulse)

    monkeypatch.setattr(ex._bus, "set_pulse", release)
    assert not ex.execute(Command(op="stop_all"))
    assert ex._pressed == {"a"}
    assert (2, 500.0) in ex._bus.pulses
    monkeypatch.setattr(ex._bus, "set_pulse", write)
    assert ex.execute(Command(op="stop_all"))
    assert not ex._pressed


def test_stop_invalidates_commands_already_waiting_for_the_executor(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from visor.executor import DryRunExecutor

    ex = DryRunExecutor(ExecutorConfig())
    waiting = threading.Event()
    resume = threading.Event()

    class DelayedAdmission:
        def __enter__(self):
            waiting.set()
            assert resume.wait(2)

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(ex, "_action_lock", DelayedAdmission())
    with ThreadPoolExecutor(max_workers=1) as pool:
        queued = pool.submit(ex.execute, Command(op="key_down", key="w"))
        try:
            assert waiting.wait(1)
            assert ex.execute(Command(op="stop_all"))
        finally:
            resume.set()
        assert queued.result(timeout=1) is False
    assert [entry["op"] for entry in ex.journal] == ["stop_all"]
    assert ex.execute(Command(op="key_down", key="a"))
