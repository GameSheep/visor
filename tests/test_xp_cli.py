"""Tests for `tools/xp.py` — CMD experience-farming & J1900 brain-pack portability."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools import xp


def test_xp_teach_ingest_status_pack_and_unpack_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    src_data = tmp_path / "win_pc"
    dst_j1900 = tmp_path / "j1900_box"
    src_data.mkdir()
    dst_j1900.mkdir()
    monkeypatch.setenv("AUTOGAME_DATA", str(src_data))

    # Create a config.runtime.yaml with a secret to verify scrubbing on pack
    (src_data / "config.runtime.yaml").write_text(
        "server:\n  token: super-secret-do-not-pack\nneural:\n  always_summarize: true\n",
        encoding="utf-8",
    )

    # 1. Teach a rule and a conditioned spinal reflex from CMD
    assert xp.main(["teach", "以后跑跑卡丁车入弯前0.3秒先松油门入漂"]) == 0
    assert xp.main(["teach", "遇到弹窗广告就秒按 Esc 关掉"]) == 0

    # 2. Ingest a local markdown guide file
    guide_file = tmp_path / "torchlight_guide.md"
    guide_file.write_text(
        "1. 进图先清小怪，看到金色光柱优先拾取\n"
        "2. 血量低于 30% 立刻喝药不要硬抗 Boss 红圈\n"
        "3. 背包满时先回城卖白装\n",
        encoding="utf-8",
    )
    assert xp.main(["ingest", str(guide_file), "--game", "火炬之光"]) == 0

    # 3. Offline video study (pure CPU OpenCV keyframe extraction -> 3-tier memory!)
    vid_path = tmp_path / "sample_gameplay.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    for i in range(25):
        frame = np.full((180, 320, 3), (i * 10) % 255, dtype=np.uint8)
        cv2.rectangle(frame, (10, 10), (120, 30), (20, 20, 220), -1)  # red HP bar cue
        writer.write(frame)
    writer.release()
    assert xp.main(["video", str(vid_path), "--game", "火炬之光", "--every", "0.5", "--max-frames", "4"]) == 0

    # 4. Status JSON check
    capsys.readouterr()
    assert xp.main(["status", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["xp"] > 100
    assert rep["human_notes"] >= 3
    assert rep["conditioned_reflexes"] >= 1
    assert rep["game_guides"] >= 1
    assert "huo-ju-zhi-guang.md" in rep["game_memory_files"] or len(rep["game_memory_files"]) >= 1

    root = Path(rep["knowledge_root"])
    scoped = root / "games" / "supertuxkart" / "tracks" / "sandtrack"
    scoped.mkdir(parents=True)
    (scoped / "champion.json").write_text('{"name": "SuperTuxKart_sandtrack", "best_score": 10}', encoding="utf-8")
    (scoped / "debug").mkdir()
    (scoped / "debug" / "latest_view.png").write_bytes(b"screen capture")
    (scoped.parent.parent / "geometry_policy.npz").write_bytes(b"shared weights")
    assert xp.main(["status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["champions"] == rep["champions"] + 1

    # 5. Pack portable J1900 brain archive (secrets scrubbed!)
    pack_path = tmp_path / "j1900_brain.tar.gz"
    assert xp.main(["pack", "--out", str(pack_path), "--hid-only"]) == 0
    assert pack_path.exists()

    with tarfile.open(pack_path, "r:gz") as tar:
        names = tar.getnames()
        assert "manifest.json" in names
        assert "knowledge/human_notes.json" in names
        assert "knowledge/conditioned_reflexes.json" in names
        assert "knowledge/MEMORY.md" in names
        assert "data/game-guides.json" in names
        assert "data/config.runtime.yaml" in names
        assert "knowledge/games/supertuxkart/geometry_policy.npz" in names
        assert "knowledge/games/supertuxkart/tracks/sandtrack/champion.json" in names
        assert "knowledge/games/supertuxkart/tracks/sandtrack/debug/latest_view.png" not in names
        cfg_txt = tar.extractfile("data/config.runtime.yaml").read().decode("utf-8")
        assert "super-secret-do-not-pack" not in cfg_txt
        assert "always_summarize: true" in cfg_txt

    # 6. Unpack onto simulated fresh J1900 data directory and verify XP survives intact!
    assert xp.main(["unpack", str(pack_path), "--target", str(dst_j1900)]) == 0
    monkeypatch.setenv("AUTOGAME_DATA", str(dst_j1900))
    capsys.readouterr()
    assert xp.main(["status", "--json"]) == 0
    dst_rep = json.loads(capsys.readouterr().out)
    assert dst_rep["human_notes"] == rep["human_notes"]
    assert dst_rep["conditioned_reflexes"] == rep["conditioned_reflexes"]
    assert dst_rep["game_guides"] == rep["game_guides"]
    assert dst_rep["memory"]["entries"] == rep["memory"]["entries"]


def test_xp_background_api_learn_web_pack_download_and_omni_trigger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import time as _time
    from fastapi.testclient import TestClient

    from autogame.config import load_config
    from autogame.executor import DryRunExecutor
    from autogame.server.app import create_app
    from autogame.server.hub import Hub
    from autogame.vision.pipeline import VisionPipeline
    from autogame.xp_runner import XPJobManager

    monkeypatch.setenv("AUTOGAME_DATA", str(tmp_path))
    base_cfg = tmp_path / "config.yaml"
    base_cfg.write_text("decision:\n  tick_hz: 2.0\n", encoding="utf-8")
    cfg = load_config(base_cfg)
    cfg.server.token = "xp-tok"
    cfg.executor.min_action_interval_ms = 0
    cfg.executor.max_actions_per_sec = 1000
    hub = Hub(cfg, DryRunExecutor(cfg.executor), VisionPipeline(cfg.vision))
    app = create_app(cfg, hub, Path("web/dashboard.html").read_text(encoding="utf-8"), config_path=str(base_cfg))
    c = TestClient(app)

    # Mock online search inside XPJobManager test to stay 100% deterministic offline
    from autogame.assistant import desktop_services as ds

    monkeypatch.setattr(
        ds,
        "search_game_guide",
        lambda q: (
            "1. 火炬之光进图先清小怪，金色光柱第一时间捡起\n"
            "2. Boss 放红色大招前摇立刻按空格位移躲避\n"
            "3. 背包满时先回城卖白装不要原地卡住\n"
        ),
    )

    # 1. Trigger learn_web via /api/xp/jobs (zero PowerShell!)
    r_job = c.post("/api/xp/jobs", json={"kind": "learn_web", "topic": "火炬之光", "use_llm": False})
    assert r_job.status_code == 200, r_job.text
    jid = r_job.json()["job"]["id"]

    # Poll until finished
    final = None
    for _ in range(40):
        j = c.get(f"/api/xp/jobs/{jid}").json()["job"]
        if j["status"] in ("done", "failed", "stopped"):
            final = j
            break
        _time.sleep(0.05)
    assert final is not None and final["status"] == "done", final
    assert final["xp_delta"] > 0
    assert final["result"]["rules_added"] >= 2

    # 2. Trigger J1900 brain pack via Omni-Bar natural language!
    r_pk = c.post("/api/omni", json={"text": "打包 J1900 大脑"})
    assert r_pk.status_code == 200, r_pk.text
    assert r_pk.json()["intent"] == "pack"
    pk_id = r_pk.json()["job"]["id"]
    for _ in range(40):
        pj = c.get(f"/api/xp/jobs/{pk_id}").json()["job"]
        if pj["status"] in ("done", "failed", "stopped"):
            break
        _time.sleep(0.05)
    assert pj["status"] == "done", pj

    # 3. Direct browser download endpoint returns valid .tar.gz
    dl = c.get("/api/xp/pack/download")
    assert dl.status_code == 200
    assert len(dl.content) > 200

    # 4. Unified workbench state exposes xp_hub with latest pack ready
    ws = c.get("/api/workbench/state").json()
    assert ws["xp_hub"]["latest_pack"]["exists"] is True
    assert ws["xp_hub"]["xp"]["xp"] >= final["xp_after"]

