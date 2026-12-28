"""Tests for plugin-agnostic outer-layer VLM UI compilation and local fast tracking."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np

from visor.games.wow_classic import screen_runner as runner
from visor.games.wow_classic.perception import (
    ScreenPerceptionExtractor,
    measure_bar_fill,
)
from visor.games.wow_classic.pixels import ScreenProfile
from visor.games.wow_classic.ui_compiler import (
    AsyncUICompiler,
    compile_ui_from_frame,
    configured_vlm_api_key,
    find_semantic_buttons,
    parse_compiled_layout,
    sample_bar_style,
)


def _section(base_url, api_key=None):
    return SimpleNamespace(base_url=base_url, api_key=api_key)


def test_configured_vlm_api_key_only_trusts_deepseek_endpoints():
    """A key saved in config is lent to vision only when its own section already points at
    a known vision provider (DeepSeek / OpenCode Go); another provider's key must never
    be forwarded there."""
    cfg = SimpleNamespace(
        decision=SimpleNamespace(
            vlm=_section("http://127.0.0.1:11434"),
            arbiter=SimpleNamespace(planner=_section("https://api.deepseek.com", "sk-planner")),
        ),
        assistant=_section("https://api.deepseek.com/v1"),
    )
    assert configured_vlm_api_key(cfg) == "sk-planner"
    cfg.decision.arbiter.planner.base_url = "https://api.openai.com/v1"
    cfg.decision.arbiter.planner.api_key = "sk-openai"
    assert configured_vlm_api_key(cfg) == ""
    cfg.decision.arbiter.planner.base_url = "https://api.deepseek.com.example.org/v1"
    assert configured_vlm_api_key(cfg) == ""
    cfg.decision.arbiter.planner.base_url = "https://opencode.ai/inference/go/openai/v1"
    cfg.decision.arbiter.planner.api_key = "sk-opencode"
    assert configured_vlm_api_key(cfg) == "sk-opencode"
    cfg.decision.arbiter.planner.base_url = "https://api.openai.com/v1"
    cfg.assistant.api_key = "sk-assistant"
    assert configured_vlm_api_key(cfg) == "sk-assistant"
    cfg.decision.vlm.base_url, cfg.decision.vlm.api_key = "https://api.deepseek.com", "sk-vlm"
    assert configured_vlm_api_key(cfg) == "sk-vlm"


def _make_elvui_frame(hp_ratio: float = 1.0, seed: int = 7) -> np.ndarray:
    """Synthesize a dark flat ElvUI/pfUI-like 16:9 frame with NO stock green HUD or round minimap.

    - Square textured minimap in top-right (non-circular)
    - Bottom-center Paladin pink class-colored HP bar (HSV hue ~160, BGR ~(180, 105, 245))
    - Flat dark panel on left side (would false-trigger stock character_panel if stock heuristics ran)
    """
    rng = np.random.default_rng(seed)
    frame = np.full((450, 800, 3), (48, 72, 52), dtype=np.uint8)
    # Textured square minimap border (HUD anchor) at [700..780, 12..92]
    frame[12:92, 700:780] = rng.integers(30, 220, (80, 80, 3), dtype=np.uint8)
    cv2.rectangle(frame, (700, 12), (779, 91), (25, 25, 25), 2)

    # Bottom-center dark player unit frame at [200..360, 330..366]
    frame[330:366, 200:360] = (24, 24, 26)
    # Paladin pink class-colored HP bar at [204..356, 334..350] (w=152, h=16)
    bar_x, bar_y, bar_w, bar_h = 204, 334, 152, 16
    frame[bar_y : bar_y + bar_h, bar_x : bar_x + bar_w] = (22, 22, 24)
    fill_w = max(0, min(bar_w, round(bar_w * hp_ratio)))
    if fill_w > 0:
        frame[bar_y : bar_y + bar_h, bar_x : bar_x + fill_w] = (180, 105, 245)

    # Flat dark accept button with distinct pattern at [120..200, 380..404]
    frame[380:404, 120:200] = rng.integers(40, 210, (24, 80, 3), dtype=np.uint8)
    return frame


def _fake_vlm_post(payload_box: dict):
    """Build a mock `httpx.post` returning an OpenAI-compatible `deepseek-flash` response."""
    captured: list[dict] = []

    def _post(url, headers=None, json=None, timeout=None):
        captured.append({"url": url, "headers": headers, "json": json})
        body = {
            "choices": [
                {
                    "message": {
                        "content": __import__("json").dumps(
                            payload_box, ensure_ascii=False
                        )
                    }
                }
            ]
        }
        return SimpleNamespace(
            status_code=200,
            headers={"content-type": "application/json"},
            json=lambda: body,
            text=__import__("json").dumps(body),
            raise_for_status=lambda: None,
        )

    return _post, captured


def test_compile_ui_from_elvui_frame_and_run_purely_locally(tmp_path):
    full_frame = _make_elvui_frame(hp_ratio=1.0)
    vlm_json = {
        "screen_mode": "world",
        "ui_style": "elvui",
        "hud_anchor": [875, 27, 975, 204],  # maps to [700..780, 12..92]
        "regions": {
            "player_hp": [255, 742, 445, 778],  # maps to [204..356, 334..350]
        },
        "controls": {
            "accept": [150, 844, 250, 898],  # maps to [120..200, 380..404]
        },
    }
    post_fn, calls = _fake_vlm_post(vlm_json)
    compiled = compile_ui_from_frame(
        full_frame,
        "sk-test",
        ref_size=(800, 450),
        post_fn=post_fn,
    )
    assert len(calls) == 1
    assert calls[0]["url"] == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    assert calls[0]["json"]["model"] == "deepseek-v4.1-flash"
    assert calls[0]["headers"]["x-opencode-session"].startswith("visor-bot-")
    assert calls[0]["json"]["messages"][0]["content"][1]["type"] == "image_url"
    assert compiled.ui_style == "elvui"
    assert "player_hp" in compiled.bar_styles
    assert compiled.bar_styles["player_hp"]["mode"] == "hsv"

    # Merge into a brand-new empty profile and persist to disk
    profile = ScreenProfile(tmp_path, allow_empty=True)
    counts = profile.merge_compiled_layout(full_frame, compiled, save=True)
    assert counts == {"templates": 2, "regions": 1}
    assert (tmp_path / "profile.json").exists()

    # Reload strictly (allow_empty=False) and verify local J1900 extraction with ZERO VLM calls
    reloaded = ScreenProfile(tmp_path)
    assert reloaded.ui_style == "elvui"
    ext = ScreenPerceptionExtractor(reloaded)

    # Full HP frame
    snap_full, _, hits_full = ext.extract(full_frame, now=10.0)
    assert snap_full.ui.hud_visible is True
    assert "hud" in hits_full
    assert snap_full.self_state.hp_pct is not None and snap_full.self_state.hp_pct >= 96.0

    # Half HP frame (50% pink Paladin bar) — read accurately via sampled bar_style!
    half_frame = _make_elvui_frame(hp_ratio=0.5)
    snap_half, _, _ = ext.extract(half_frame, now=11.0)
    assert snap_half.self_state.hp_pct is not None
    assert 45.0 <= snap_half.self_state.hp_pct <= 55.0

    # Zero HP frame
    dead_frame = _make_elvui_frame(hp_ratio=0.0)
    snap_dead, _, _ = ext.extract(dead_frame, now=12.0)
    assert snap_dead.self_state.hp_pct == 0.0


def test_luma_monochrome_bar_sampling_and_reading():
    # Dark-mode monochrome bar (white fill on charcoal track, zero color saturation)
    frame = np.full((60, 200, 3), (30, 30, 30), dtype=np.uint8)
    frame[20:36, 20:180] = (25, 25, 25)
    frame[20:36, 20:140] = (210, 210, 210)  # 75% filled
    style = sample_bar_style(frame, (20, 20, 160, 16))
    assert style is not None and style["mode"] == "luma"
    pct = measure_bar_fill(frame, (20, 20, 160, 16), bar_style=style)
    assert pct is not None and 72.0 <= pct <= 78.0


def test_find_semantic_buttons_bilingual_skin_agnostic():
    words = [
        ("释放", 200, 260, 28, 14, 88.0),
        ("灵魂", 232, 260, 28, 14, 90.0),
        ("Accept", 110, 410, 46, 14, 95.0),
        ("全部修理", 340, 390, 56, 14, 85.0),
        ("一口价", 520, 405, 42, 14, 92.0),
        ("Enter", 400, 430, 36, 14, 91.0),
        ("World", 442, 430, 38, 14, 93.0),
    ]
    found = find_semantic_buttons(words)
    assert found["release_spirit"] == (216, 260)
    assert found["accept"] == (110, 410)
    assert found["repair_all"] == (340, 390)
    assert found["buyout"] == (520, 405)
    assert found["resume_character"] == (421, 430)


def test_parse_compiled_layout_sanitizes_invalid_and_disallowed_boxes():
    raw = json.dumps(
        {
            "screen_mode": "not_a_real_mode",
            "ui_style": "bigfoot",
            "hud_anchor": [-10, 0, 50, 50],  # invalid negative coord -> ignored
            "regions": {
                "player_hp": [100, 100, 250, 120],
                "bogus_key": [10, 10, 50, 50],  # disallowed key -> ignored
                "target_hp": [300, 100, 200, 120],  # x2 < x1 -> ignored
            },
            "controls": {
                "finish": [100, 800, 200, 860],
                "hacked_control": [10, 10, 40, 40],  # disallowed -> ignored
            },
        }
    )
    layout = parse_compiled_layout(raw, (800, 450))
    assert layout.screen_mode == "unknown"
    assert layout.ui_style == "bigfoot"
    assert layout.hud_anchor is None
    assert list(layout.regions) == ["player_hp"]
    assert list(layout.controls) == ["finish"]


def test_async_ui_compiler_deduplicates_frames_and_backs_off_on_errors():
    calls = 0

    def flaky_compile(_frame):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("network down")
        return parse_compiled_layout('{"screen_mode":"world","ui_style":"bigfoot"}', (800, 450))

    frame = _make_elvui_frame(hp_ratio=1.0)
    black = np.zeros((450, 800, 3), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=1) as pool:
        comp = AsyncUICompiler(pool, flaky_compile, min_interval_s=5.0, retry_backoff_s=20.0)
        # Solid black frame is rejected immediately
        assert comp.request(black, now=1.0) is False
        # First real frame triggers compile -> fails -> sets 20s backoff
        assert comp.request(frame, now=10.0) is True
        comp._pending[1].exception(timeout=5.0)
        assert comp.poll(now=10.5) is None
        # During backoff, request is refused
        assert comp.request(frame, now=15.0) is False
        # After backoff with changed frame, succeeds
        frame2 = _make_elvui_frame(hp_ratio=0.5, seed=99)
        assert comp.request(frame2, now=35.0) is True
        comp._pending[1].result(timeout=5.0)
        res = comp.poll(now=35.5)
        assert res is not None and res[1].ui_style == "bigfoot"
        # Identical frame immediately after is deduplicated
        assert comp.request(frame2, now=50.0) is False


def test_screen_runner_auto_ui_cold_start_and_cli_compile_screenshot(tmp_path, monkeypatch):
    frame = _make_elvui_frame(hp_ratio=0.8)
    vlm_json = {
        "screen_mode": "world",
        "ui_style": "bigfoot",
        "hud_anchor": [875, 27, 975, 204],
        "regions": {"player_hp": [255, 742, 445, 778]},
        "controls": {},
    }
    compile_calls = []

    def fake_compile(img, key, **kwargs):
        compile_calls.append(key)
        return parse_compiled_layout(json.dumps(vlm_json), (800, 450), frame_bgr=img)

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-bigfoot")
    monkeypatch.setattr(runner, "compile_ui_from_frame", fake_compile)

    # 1. One-shot CLI `--compile-screenshot`
    shot = tmp_path / "bigfoot.png"
    cv2.imwrite(str(shot), frame)
    cli_prof = tmp_path / "cli-prof"
    rc = runner.main(["--profile", str(cli_prof), "--compile-screenshot", str(shot)])
    assert rc == 0
    assert (cli_prof / "profile.json").exists()
    loaded = ScreenProfile(cli_prof)
    assert loaded.ui_style == "bigfoot" and loaded.has_hud()

    # 2. Cold-start `--auto-ui` inside live `runner.run()` on empty directory
    live_prof = tmp_path / "live-prof"
    compile_calls.clear()
    ticks = 0
    emitted = []

    def grab():
        nonlocal ticks
        ticks += 1
        return frame.copy()

    backend = runner._RuntimeBackend(grab, emitted.append, lambda: ticks < 8, 800, 450)
    monkeypatch.setattr(runner, "_open_backend", lambda args, stack: backend)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    args = SimpleNamespace(profile=live_prof, auto_ui=True)
    runner.run(args)
    # VLM was called once (deduplicated!), saved profile.json, and emitted zero blind commands while bootstrapping
    assert len(compile_calls) == 1
    assert (live_prof / "profile.json").exists()
    assert ScreenProfile(live_prof).has_hud()
