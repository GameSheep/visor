"""异动触发上传测试（对话定稿：发现异动才传图）。"""

import numpy as np

from autogame.config import AppConfig, CaptureConfig
from autogame.agent.client import AgentClient


def _mk_agent(motion=True):
    cfg = AppConfig()
    cfg.capture = CaptureConfig(motion_trigger=motion, motion_hash_thresh=4, motion_force_s=2.0)
    return AgentClient(cfg, "http://localhost")


def test_motion_trigger_static_scene_skips():
    """静止画面：首帧发送，紧随帧跳过。"""
    agent = _mk_agent(motion=True)
    frame = np.full((720, 1280, 3), (28, 24, 22), dtype=np.uint8)
    assert agent.should_upload(frame) is True   # 首帧必发
    assert agent.should_upload(frame) is False  # 无异动跳过
    assert agent.should_upload(frame) is False


def test_motion_trigger_change_sends():
    """画面变化 → 立即发送。"""
    agent = _mk_agent(motion=True)
    f1 = np.full((720, 1280, 3), (28, 24, 22), dtype=np.uint8)
    assert agent.should_upload(f1) is True
    f2 = f1.copy()
    f2[100:400, 200:900] = (255, 200, 60)  # 大变化
    assert agent.should_upload(f2) is True


def test_motion_trigger_force_keepalive():
    """无异动超时后强制发送保活帧。"""
    agent = _mk_agent(motion=True)
    frame = np.full((720, 1280, 3), (28, 24, 22), dtype=np.uint8)
    assert agent.should_upload(frame) is True
    assert agent.should_upload(frame) is False
    agent._last_sent_t -= 3.0  # 模拟时间流逝超过 motion_force_s
    assert agent.should_upload(frame) is True


def test_motion_trigger_disabled_sends_all():
    agent = _mk_agent(motion=False)
    frame = np.full((720, 1280, 3), (28, 24, 22), dtype=np.uint8)
    assert all(agent.should_upload(frame) for _ in range(5))


def test_motion_trigger_small_change_still_skipped():
    """细微变化（光标闪烁级）不触发上传。"""
    agent = _mk_agent(motion=True)
    f1 = np.full((720, 1280, 3), (28, 24, 22), dtype=np.uint8)
    assert agent.should_upload(f1) is True
    f2 = f1.copy()
    f2[50:56, 50:56] = (255, 255, 255)  # 6x6 小点
    assert agent.should_upload(f2) is False


async def test_capture_fps_update_changes_pacing_in_same_session():
    import asyncio
    from types import SimpleNamespace

    cfg = AppConfig()
    cfg.capture.fps = 30
    cfg.capture.motion_trigger = False
    timestamps = []
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    agent = AgentClient(cfg, "http://localhost", capture=SimpleNamespace(grab=lambda: frame))
    first_frame = asyncio.Event()
    updated = asyncio.Event()

    class Socket:
        async def send(self, data):
            if isinstance(data, str):
                return
            timestamps.append(asyncio.get_running_loop().time())
            if len(timestamps) == 1:
                first_frame.set()
                await updated.wait()
            elif len(timestamps) == 3:
                agent.stop()

        async def __aiter__(self):
            await first_frame.wait()
            yield '{"type":"set_capture","fps":5}'
            updated.set()

    await asyncio.wait_for(agent._session(Socket()), timeout=3)
    assert len(timestamps) == 3
    assert timestamps[2] - timestamps[1] >= 0.18
