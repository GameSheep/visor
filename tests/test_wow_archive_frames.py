"""Vanilla archive regression cases. The replay uses pixels and never opens an input backend."""

import base64
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import Mock
from urllib.request import urlopen

import cv2
import numpy as np
import pytest

from visor.games.wow_classic.agent import WoWFieldAgent
from visor.games.wow_classic.perception import (
    ScreenPerceptionExtractor,
    measure_bar_fill,
)
from visor.games.wow_classic.pixels import ScreenProfile
from visor.games.wow_classic.screen_runner import _AgentFrameHydrator
from visor.games.wow_classic.state import NearbyUnit

ARCHIVE = Path(__file__).resolve().parents[1] / ".scratch/wow-archive-audit"
CASES = {
    "E2": (
        "930ea95f99a529f5cbb6204894c395d2982c5d48",
        (17, 16, 37, 34),
        {
            "player_hp": [64, 32, 81, 7],
            "target_name": [181, 19, 81, 12],
            "target_hp": [181, 32, 81, 7],
        },
    ),
    "E3": (
        "ec93ac408d53d1d7ed6a52dd531e0d5f7eb77a3a",
        (18, 15, 39, 32),
        {
            "player_hp": [71, 35, 90, 9],
            "target_name": [199, 21, 94, 14],
            "target_hp": [200, 36, 92, 8],
        },
    ),
    "E4": ("0d37bde44de53dfd009073ce5854aecff47c8aac", (19, 368, 42, 25), {}),
    "D4": ("d278de37dc34a4474bb786762c3f1fcf4345be1a", (20, 14, 37, 35), {}),
    "D5": (
        "fd15bde4a26ee8067a06a63ff03e0ab7923ea0a5",
        (20, 14, 37, 35),
        {"target_name": [187, 18, 87, 16], "target_hp": [188, 35, 87, 9]},
    ),
    "D6": (
        "16307cfc9ccc57a12becf65b5b0d6fe93f8ad71c",
        (436, 554, 30, 27),
        {
            "player_hp": [132, 467, 127, 7],
            "target_name": [287, 440, 138, 15],
            "target_hp": [285, 442, 156, 12],
        },
    ),
}


def test_hp_reader_separates_fill_track_and_overlaid_text():
    frame = np.full((10, 100, 3), (20, 20, 125), np.uint8)
    frame[:, :89] = (0, 180, 0)
    frame[2:4, 30:70] = 255
    assert measure_bar_fill(frame, (0, 0, 100, 10), bar_kind="hp") == 89
    frame[:, 12:36] = 255
    frame[:, 50:81] = 255
    ocr = Mock()
    ocr.read_text.return_value = "Health 199 / 322"
    extractor = ScreenPerceptionExtractor(None, ocr)
    regions = {"player_hp": (0, 0, 100, 10)}
    assert (
        extractor._read_hp(frame, frame, regions, "player_hp", 1, selected=True) == 61.8
    )
    frame[0, 0] = 0
    assert (
        extractor._read_hp(frame, frame, regions, "player_hp", 1.1, selected=True)
        is None
    )


@pytest.mark.parametrize("label", CASES)
def test_archive_frame(label, tmp_path):
    source = ARCHIVE / (label + ".jpg")
    blob, box, regions = CASES[label]
    if source.is_file():
        data = source.read_bytes()
    elif os.getenv("WOW_FETCH_ARCHIVE") == "1":
        url = f"https://api.github.com/repos/Daribon/Vanilla-Screenshot-Archive/git/blobs/{blob}"
        with urlopen(url, timeout=40) as response:
            data = base64.b64decode(json.load(response)["content"])
    else:
        pytest.skip("set WOW_FETCH_ARCHIVE=1 to fetch the pinned archive frame")
    assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == blob
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(data)
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    h, w = frame.shape[:2]
    size = (800, round(800 * h / w))
    reference = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    x, y, bw, bh = box
    cv2.imwrite(str(tmp_path / "hud.png"), reference[y : y + bh, x : x + bw])
    spec = {
        "size": size,
        "regions": regions,
        "templates": {
            "hud": {"file": "hud.png", "region": [x - 5, y - 5, bw + 10, bh + 10]}
        },
    }
    (tmp_path / "profile.json").write_text(json.dumps(spec), encoding="utf-8")
    profile = ScreenProfile(tmp_path)
    snap, scaled, hits = ScreenPerceptionExtractor(profile).extract(frame, now=10)
    agent = WoWFieldAgent()
    _AgentFrameHydrator().hydrate(
        snap, scaled, hits, profile, None, agent, "unknown", 10
    )
    decision = agent.step(snap, hits=hits)
    assert snap.ui.hud_visible
    if label == "E2":
        assert not any(u.kind == "quest" for u in snap.surroundings.nearby_units)
        assert not decision.command or decision.command.op != "mouse_click"
        snap.surroundings.nearby_units = [NearbyUnit("candidate", "quest", (250, 260))]
        decision = agent.step(snap, hits=hits)
        assert decision.command.op == "mouse_move"
        agent.action_sent(decision, 10)
        assert agent.step(snap, hits=hits).command is None
        # A matching cursor over this NPC is positive evidence after dispatch.
        point = (decision.command.x, decision.command.y)
        confirmed = agent.step(snap, hits={**hits, "quest_cursor": point})
        assert (
            confirmed.command.op == "mouse_click"
            and confirmed.command.button == "right"
        )
    elif label == "E3":
        assert snap.self_state.hp_pct is None
        assert snap.target.reaction == "hostile" and 10 < snap.target.hp_pct < 25
    elif label in ("E4", "D4"):
        assert (
            snap.ui.screen_mode == {"E4": "npc_dialog", "D4": "character_panel"}[label]
        )
        assert "accept" not in hits and decision.command is None
    elif label == "D5":
        assert snap.target.alive is False and snap.target.hp_pct == 0
        assert decision.phase == "loot" and decision.command is None
    else:
        assert snap.self_state.hp_pct == pytest.approx(89, abs=2)
        x, y = snap.target.screen_xy
        assert 300 < x < 375 and 315 < y < 345
