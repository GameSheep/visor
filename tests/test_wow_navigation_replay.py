"""Waypoint navigation through the field agent and the live frame extractor."""
from types import SimpleNamespace

import cv2
import numpy as np

from visor.games.wow_classic.agent import WoWFieldAgent
from visor.games.wow_classic.perception import (
    ScreenPerceptionExtractor,
    estimate_camera_shift,
)
from visor.games.wow_classic.state import WorldSnapshot


def navigation_agent():
    return WoWFieldAgent(field_config={
        "navigation_goal": "hill", "travel_input": "keyboard",
        "nodes": [
            {"node_id": n, "name": n, "continent": "EK", "zone": "Westfall", "kind": "road"}
            for n in ("farm", "bridge", "hill")
        ],
        "edges": [
            {"src": a, "dst": b, "cost": c}
            for a, b, c in (("farm", "hill", 1), ("farm", "bridge", 2), ("bridge", "hill", 2))
        ],
    })


def world():
    snap = WorldSnapshot(now=10)
    snap.ui.screen_mode = "world"
    snap.ui.hud_visible = True
    snap.ui.screen_w, snap.ui.screen_h = 800, 600
    snap.self_state.in_combat = False
    return snap


def test_waypoint_turn_walk_cancel_detour_arrive():
    agent, snap = navigation_agent(), world()
    hits = {"at:farm": (1, 1), "toward:hill": (700, 250), "toward:bridge": (140, 240)}
    assert agent.step(snap, hits=hits).command.key == "RIGHT"
    hits["toward:hill"] = (400, 260)
    snap.now += 1
    walk = agent.step(snap, hits=hits)
    assert walk.command.key == "W" and not agent.movement.moving_forward
    agent.action_sent(walk, snap.now)
    snap.self_state.level = 10
    snap.target.level, snap.target.reaction, snap.target.screen_xy = 17, "hostile", (404, 260)
    snap.now += 1
    stop = agent.step(snap, hits=hits)
    assert stop.reason == "cancel_unsafe_walk" and stop.command.key == "S"
    agent.action_sent(stop, snap.now)
    snap.now += 1
    assert agent.step(snap, hits=hits).command.key == "LEFT"
    snap.now += 1
    arrive = agent.step(snap, hits={"at:hill": (1, 1)})
    assert arrive.reason == "navigation_arrived" and arrive.command is None


def test_stall_requires_two_sent_keyboard_pulses():
    agent, snap = navigation_agent(), world()
    hits = {"at:farm": (1, 1), "toward:hill": (400, 250)}
    for _ in range(2):
        d = agent.step(snap, hits=hits)
        assert d.command.key == "W"
        agent.action_sent(d, snap.now)
        snap.now += 2
    assert agent.step(snap, hits=hits).reason == "wall_stuck"


def test_motion_ignores_ui_and_local_animation_but_measures_scene_translation():
    prev = np.random.default_rng(9).integers(0, 255, (600, 800), dtype=np.uint8)
    cur = prev.copy()
    cur[:80] = 0
    cur[280:325, 380:420] = 255
    assert estimate_camera_shift(prev, cur) == (0, 0, 0)
    dx, dy, motion = estimate_camera_shift(prev, np.roll(prev, 10, axis=1))
    assert abs(dx - 10) < 2 and abs(dy) < 2 and motion > 0.8


def test_loading_then_world_and_calibrated_map_position():
    frame = np.full((450, 800, 3), 55, dtype=np.uint8)
    hits = {"loading": (10, 10)}
    profile = SimpleNamespace(observe=lambda im: (im, hits.copy()), regions={"map_canvas": (20, 40, 201, 101)})
    ex = ScreenPerceptionExtractor(profile)
    agent = navigation_agent()
    def step(t):
        snap, _, observed = ex.extract(frame, now=t)
        return snap, agent.step(snap, hits=observed)
    assert step(1)[1].command is None
    hits.clear()
    hits["hud"] = (25, 25)
    snap, dec = step(2)
    assert snap.ui.screen_mode == "stabilizing_world" and dec.command is None
    assert step(3)[0].ui.screen_mode == "world"
    hits.update(world_map=(10, 10), map_player=(120, 65))
    snap, _ = step(4)
    assert snap.ui.map_pct == (50, 25)
    hits["map_player"] = (0, 0)
    assert step(5)[0].ui.map_pct is None

def test_coordinates_require_same_zone_and_single_heading():
    agent = navigation_agent()
    from dataclasses import replace
    agent.navigator.nodes["hill"] = replace(agent.navigator.nodes["hill"], map_pct=(60, 40))
    agent.ops.cfg["map_aspects"] = {"Westfall": 1.5}
    agent.ops.observe({"at:farm": (1, 1)})
    snap = world()
    snap.ui.zone_name, snap.ui.map_pct = "Westfall", (50, 40)
    assert agent.ops.travel("hill", snap, {"heading:E": (1, 1)})[1].key == "W"
    assert agent.ops.travel("hill", snap, {"heading:N": (1, 1)})[1].key == "RIGHT"
    snap.ui.map_pct = (60, 40)
    assert agent.ops.travel("hill", snap, {"heading:N": (1, 1)})[1] is None
    snap.ui.zone_name = "Duskwood"
    assert agent.ops.travel("hill", snap, {"heading:E": (1, 1)})[0].endswith("hill")
    assert agent.ops.travel("hill", snap, {"heading:E": (1, 1)})[1].key != "W"


def test_jump_then_bounded_forward_after_ack():
    agent, snap = navigation_agent(), world()
    hits = {"at:farm": (1, 1), "toward:hill": (400, 250), "jump:hill": (400, 240)}
    jump = agent.step(snap, hits=hits)
    assert jump.command.key == "SPACE"
    agent.action_sent(jump, snap.now)
    snap.now += .25
    assert agent.step(snap, hits=hits).command.key == "W"

def test_archive_waypoint_command_is_rejected_when_next_capture_loses_hud(tmp_path):
    import json
    from pathlib import Path

    import pytest

    from visor.games.wow_classic.pixels import PixelPolicy, ScreenProfile
    from visor.games.wow_classic.screen_runner import _verify_and_dispatch

    archive = Path(__file__).resolve().parents[1] / ".scratch/wow-vanilla-outdoors-1204"
    seen, hidden = archive / "Westfall-3.jpg", archive / "Westfall-1.jpg"
    if not seen.exists() or not hidden.exists():
        pytest.skip("Vanilla archive screenshots unavailable")
    world_frame = cv2.imread(str(seen))
    hidden_frame = cv2.imread(str(hidden))
    h, w = world_frame.shape[:2]
    hidden_frame = cv2.resize(hidden_frame, (w, h))
    norm = cv2.resize(world_frame, (800, 600), interpolation=cv2.INTER_AREA)
    templates = {}
    for key, filename, (x, y, bw, bh) in [
        ("hud", "hud.png", (18, 16, 35, 30)),
        ("toward:hill", "landmark.png", (380, 158, 36, 40)),
    ]:
        assert cv2.imwrite(str(tmp_path / filename), norm[y:y+bh, x:x+bw])
        templates[key] = {"file": filename, "region": [x-5, y-5, bw+10, bh+10]}
    (tmp_path / "profile.json").write_text(json.dumps({"size": [800, 600], "regions": {}, "templates": templates}))
    profile = ScreenProfile(tmp_path)
    ex = ScreenPerceptionExtractor(profile)
    snap, image, hits = ex.extract(world_frame, now=1)
    agent = navigation_agent()
    decision = agent.step(snap, hits=hits)
    assert decision.reason == "field/walk:hill"
    commands = []
    backend = SimpleNamespace(width=w, height=h, grab=lambda: hidden_frame, emit=commands.append)
    kwargs = {
        "cmd": decision.command,
        "backend": backend,
        "profile": profile,
        "extractor": ex,
        "use_agent": True,
        "image": image,
        "hits": hits,
        "policy": PixelPolicy(),
    }
    assert not _verify_and_dispatch(**kwargs) and not commands
    backend.grab = lambda: world_frame
    assert _verify_and_dispatch(**kwargs)
    assert [c.key for c in commands] == ["W"]
