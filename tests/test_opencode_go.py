"""OpenCode Go 端点切换测试：URL 归一化、请求头、Key/模型自动选择。"""

from __future__ import annotations

from visor.decision.opencode_go import (
    OPENCODE_GO_BASE_URL,
    OPENCODE_GO_CHAT_URL,
    OPENCODE_GO_MODEL,
    chat_completions_url,
    is_opencode_url,
    request_headers,
)

_ENV_VARS = (
    "VISOR_VLM_BASE_URL", "VISOR_VLM_API_KEY", "VISOR_VLM_KEY", "VISOR_VLM_MODEL",
    "VISOR_ARBITER_KEY", "DEEPSEEK_API_KEY", "OPENCODE_API_KEY",
    "DASHSCOPE_API_KEY", "OPENAI_API_KEY", "VISOR_ASSISTANT_KEY",
)


def test_chat_completions_url_normalizes_v1_and_full_path():
    assert chat_completions_url("https://api.deepseek.com") == "https://api.deepseek.com/v1/chat/completions"
    assert chat_completions_url("https://api.deepseek.com/") == "https://api.deepseek.com/v1/chat/completions"
    assert chat_completions_url(OPENCODE_GO_BASE_URL) == OPENCODE_GO_CHAT_URL
    assert chat_completions_url(OPENCODE_GO_BASE_URL + "/") == OPENCODE_GO_CHAT_URL
    assert chat_completions_url(OPENCODE_GO_CHAT_URL) == OPENCODE_GO_CHAT_URL


def test_opencode_request_headers_only_for_opencode_hosts():
    headers = request_headers(OPENCODE_GO_CHAT_URL, session="wow-coach")
    assert headers["User-Agent"].startswith("visor-bot/")
    assert headers["x-opencode-session"] == "visor-bot-wow-coach"
    assert request_headers("https://api.deepseek.com/v1/chat/completions") == {}
    assert request_headers("https://opencode.ai.example.org/v1/chat/completions") == {}
    assert is_opencode_url("https://opencode.ai.example.org/x") is False
    assert is_opencode_url("https://opencode.ai") is True
    assert is_opencode_url("https://www.opencode.ai/x") is True


def test_build_chat_request_opencode_url_headers_vision_and_no_thinking():
    from visor.config import ArbiterModelConfig
    from visor.decision.llm_client import _build_chat_request, supports_vision_model

    assert supports_vision_model(OPENCODE_GO_MODEL) is True
    ep = ArbiterModelConfig(
        provider="openai", base_url=OPENCODE_GO_BASE_URL,
        model=OPENCODE_GO_MODEL, api_key="sk-oc",
    )
    _, _, url, _, payload, headers = _build_chat_request(
        ep, "sys", "看图回答", image_b64="AAAA", image_mime="image/jpeg",
    )
    assert url == OPENCODE_GO_CHAT_URL
    assert headers["Authorization"] == "Bearer sk-oc"
    assert headers["User-Agent"].startswith("visor-bot/")
    assert headers["x-opencode-session"].startswith("visor-bot-")
    assert "thinking" not in payload
    u_content = payload["messages"][1]["content"]
    assert isinstance(u_content, list) and u_content[1]["image_url"]["url"] == "data:image/jpeg;base64,AAAA"

    # DeepSeek 官方端点行为保持不变：仍下发 thinking=disabled，且不加 OpenCode 头
    ds = ArbiterModelConfig(
        provider="openai", base_url="https://api.deepseek.com",
        model="deepseek-flash", api_key="sk-ds",
    )
    _, _, ds_url, _, ds_payload, ds_headers = _build_chat_request(ds, "sys", "hi")
    assert ds_url == "https://api.deepseek.com/v1/chat/completions"
    assert ds_payload["thinking"] == {"type": "disabled"}
    assert "x-opencode-session" not in ds_headers


def _clear_env(monkeypatch):
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_wow_coach_prefers_opencode_key_and_falls_back_to_deepseek(tmp_path, monkeypatch):
    from visor.games.wow_classic.experience_coach import WoWLLMCoach

    _clear_env(monkeypatch)
    env = tmp_path / "both.env"
    env.write_text(
        "OPENCODE_API_KEY=sk-oc-test\nDEEPSEEK_API_KEY=sk-ds-old\n",
        encoding="utf-8",
    )
    coach = WoWLLMCoach(env_file=env, backlog_path=None)
    assert coach.base_url == OPENCODE_GO_BASE_URL
    assert coach.model == OPENCODE_GO_MODEL
    assert coach.api_key == "sk-oc-test"
    assert coach.has_llm is True and coach.has_vision is True
    # OpenCode Go 不接收 DeepSeek 专有的 thinking 字段
    assert coach._is_deepseek_thinking_model() is False
    headers = coach._request_headers("wow-coach")
    assert headers["x-opencode-session"] == "visor-bot-wow-coach"
    assert headers["User-Agent"].startswith("visor-bot/")

    # 只有 DEEPSEEK_API_KEY 时保持旧的 DeepSeek 官方端点
    env_ds = tmp_path / "ds.env"
    env_ds.write_text("DEEPSEEK_API_KEY=sk-ds-only\n", encoding="utf-8")
    legacy = WoWLLMCoach(env_file=env_ds, backlog_path=None)
    assert legacy.base_url == "https://api.deepseek.com/v1"
    assert legacy.model == "deepseek-flash"
    assert legacy._is_deepseek_thinking_model() is True

    # 显式指定 DeepSeek 官方地址时，即使有 OPENCODE_API_KEY 也用 DeepSeek Key
    env_mix = tmp_path / "mix.env"
    env_mix.write_text(
        "OPENCODE_API_KEY=sk-oc-test\nDEEPSEEK_API_KEY=sk-ds-old\n"
        "VISOR_VLM_BASE_URL=https://api.deepseek.com/v1\n",
        encoding="utf-8",
    )
    mixed = WoWLLMCoach(env_file=env_mix, backlog_path=None)
    assert mixed.base_url == "https://api.deepseek.com/v1"
    assert mixed.model == "deepseek-flash"
    assert mixed.api_key == "sk-ds-old"


def test_tiers_vlm_endpoint_prefers_opencode(monkeypatch, tmp_path):
    from visor.core.contracts import CoreConfig
    from visor.core.tiers import Tier2VisionBrain

    _clear_env(monkeypatch)
    monkeypatch.setenv("OPENCODE_API_KEY", "sk-oc-test")
    base_url, api_key, model = Tier2VisionBrain._resolve_endpoint(CoreConfig(), tmp_path / ".env")
    assert base_url == OPENCODE_GO_BASE_URL
    assert api_key == "sk-oc-test"
    assert model == OPENCODE_GO_MODEL


def test_config_defaults_point_to_opencode_go():
    from visor.config import ArbiterConfig, AssistantConfig

    planner = ArbiterConfig().planner
    assert planner.base_url == OPENCODE_GO_BASE_URL
    assert planner.model == OPENCODE_GO_MODEL
    assert planner.api_key_env == "OPENCODE_API_KEY"
    assistant = AssistantConfig()
    assert assistant.base_url == OPENCODE_GO_BASE_URL
    assert assistant.model == OPENCODE_GO_MODEL
    assert assistant.api_key_env == "OPENCODE_API_KEY"


def test_default_vlm_endpoint_follows_saved_config_key(monkeypatch):
    from types import SimpleNamespace

    from visor.games.wow_classic.ui_compiler import (
        DEEPSEEK_VLM_MODEL,
        DEEPSEEK_VLM_URL,
        DEFAULT_VLM_MODEL,
        DEFAULT_VLM_URL,
        default_vlm_endpoint,
    )

    _clear_env(monkeypatch)
    cfg = SimpleNamespace(
        decision=SimpleNamespace(
            vlm=SimpleNamespace(base_url="http://127.0.0.1:11434", api_key=None, model="qwen2.5vl:7b"),
            arbiter=SimpleNamespace(planner=SimpleNamespace(
                base_url="https://api.deepseek.com/v1", api_key="sk-ds", model="deepseek-flash")),
        ),
        assistant=SimpleNamespace(base_url=OPENCODE_GO_BASE_URL, api_key=None, model=OPENCODE_GO_MODEL),
    )
    # 没环境变量时跟随 config.yaml 里真正持有密钥的 section，Key 与端点不串台
    assert default_vlm_endpoint(cfg) == (DEEPSEEK_VLM_URL, DEEPSEEK_VLM_MODEL)
    cfg.decision.arbiter.planner.api_key = None
    cfg.assistant.api_key = "sk-oc"
    assert default_vlm_endpoint(cfg) == (OPENCODE_GO_CHAT_URL, OPENCODE_GO_MODEL)
    # 环境变量优先
    monkeypatch.setenv("OPENCODE_API_KEY", "sk-oc-env")
    cfg.decision.arbiter.planner.api_key = "sk-ds"
    assert default_vlm_endpoint(cfg) == (DEFAULT_VLM_URL, DEFAULT_VLM_MODEL)
    monkeypatch.delenv("OPENCODE_API_KEY")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-env")
    assert default_vlm_endpoint(cfg) == (DEEPSEEK_VLM_URL, DEEPSEEK_VLM_MODEL)


def test_tiers_vlm_explicit_endpoint_picks_matching_key_and_model(monkeypatch, tmp_path):
    from visor.core.contracts import CoreConfig
    from visor.core.tiers import Tier2VisionBrain

    _clear_env(monkeypatch)
    monkeypatch.setenv("OPENCODE_API_KEY", "sk-oc-test")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test")
    cfg = CoreConfig(vlm_base_url="https://api.deepseek.com/v1")
    base_url, api_key, model = Tier2VisionBrain._resolve_endpoint(cfg, tmp_path / ".env")
    assert base_url == "https://api.deepseek.com/v1"
    assert api_key == "sk-ds-test"
    assert model == "deepseek-flash"

    cfg_oc = CoreConfig(vlm_base_url=OPENCODE_GO_BASE_URL)
    base_url, api_key, model = Tier2VisionBrain._resolve_endpoint(cfg_oc, tmp_path / ".env")
    assert base_url == OPENCODE_GO_BASE_URL
    assert api_key == "sk-oc-test"
    assert model == OPENCODE_GO_MODEL


def test_default_vlm_endpoint_respects_explicit_base_url(monkeypatch):
    from visor.games.wow_classic.ui_compiler import DEEPSEEK_VLM_MODEL, default_vlm_endpoint

    _clear_env(monkeypatch)
    monkeypatch.setenv("VISOR_VLM_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test")
    monkeypatch.setenv("OPENCODE_API_KEY", "sk-oc-test")
    url, model = default_vlm_endpoint()
    assert url == "https://api.deepseek.com/v1/chat/completions"
    assert model == DEEPSEEK_VLM_MODEL
    monkeypatch.setenv("VISOR_VLM_BASE_URL", OPENCODE_GO_BASE_URL)
    url, model = default_vlm_endpoint()
    assert url == OPENCODE_GO_CHAT_URL
    assert model == OPENCODE_GO_MODEL


def test_vlm_api_key_for_matches_endpoint(monkeypatch):
    from visor.games.wow_classic.ui_compiler import vlm_api_key_for

    _clear_env(monkeypatch)
    monkeypatch.setenv("OPENCODE_API_KEY", "sk-oc-test")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test")
    assert vlm_api_key_for(None) == "sk-oc-test"
    assert vlm_api_key_for(OPENCODE_GO_CHAT_URL) == "sk-oc-test"
    assert vlm_api_key_for("https://api.deepseek.com/chat/completions") == "sk-ds-test"
    monkeypatch.setenv("WOW_VLM_URL", "https://api.deepseek.com/v1/chat/completions")
    assert vlm_api_key_for(None) == "sk-ds-test"


def test_compile_ui_normalizes_explicit_base_url_and_timeout(monkeypatch):
    import numpy as np
    from types import SimpleNamespace

    from visor.games.wow_classic.ui_compiler import compile_ui_from_frame

    _clear_env(monkeypatch)
    calls = []

    def _post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "timeout": timeout, "headers": headers})
        body = {
            "choices": [
                {
                    "message": {
                        "content": '{"screen_mode": "world", "ui_style": "custom", "regions": {}}'
                    }
                }
            ]
        }
        return SimpleNamespace(
            status_code=200,
            headers={"content-type": "application/json"},
            json=lambda: body,
            text="{}",
            raise_for_status=lambda: None,
        )

    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    compile_ui_from_frame(
        frame, "sk-test", api_url=OPENCODE_GO_BASE_URL, post_fn=_post
    )
    assert calls and calls[0]["url"] == OPENCODE_GO_CHAT_URL
    assert calls[0]["timeout"] >= 60.0


def test_tesseract_ocr_locates_configured_binary(monkeypatch, tmp_path):
    from visor.vision.ocr import _locate_tesseract

    fake = tmp_path / "tesseract.exe"
    fake.write_bytes(b"")
    (tmp_path / "tessdata").mkdir()
    monkeypatch.setenv("TESSERACT_CMD", str(fake))
    monkeypatch.delenv("TESSDATA_PREFIX", raising=False)

    class _FakePy:
        class pytesseract:
            tesseract_cmd = ""

    found = _locate_tesseract(_FakePy)
    assert found == str(fake)
    assert _FakePy.pytesseract.tesseract_cmd == str(fake)
    import os

    assert os.environ.get("TESSDATA_PREFIX") == str(tmp_path / "tessdata")

