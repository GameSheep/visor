"""OpenCode Go（opencode.ai）OpenAI 兼容端点常量与请求辅助。

OpenCode Go 的 Chat Completions 基地址是
``https://opencode.ai/inference/go/openai/v1``（注意自带有 ``/v1``，不能再拼一次）。
官方要求客户端自带 User-Agent（不能用默认 SDK 名）并发送稳定的
``x-opencode-session``，以便路由与 prompt 缓存；所有对 opencode.ai 的请求都由
这里的 `request_headers()` 统一补齐。
"""

from __future__ import annotations

from urllib.parse import urlsplit

OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
OPENCODE_GO_CHAT_URL = OPENCODE_GO_BASE_URL + "/chat/completions"
OPENCODE_GO_MODEL = "deepseek-v4.1-flash"
OPENCODE_GO_API_KEY_ENV = "OPENCODE_API_KEY"
OPENCODE_GO_USER_AGENT = "visor-bot/1.0"


def is_opencode_url(url: str | None) -> bool:
    host = (urlsplit(str(url or "")).hostname or "").lower()
    return host == "opencode.ai" or host.endswith(".opencode.ai")


def is_deepseek_url(url: str | None) -> bool:
    host = (urlsplit(str(url or "")).hostname or "").lower()
    return host == "deepseek.com" or host.endswith(".deepseek.com")


def chat_completions_url(base_url: str) -> str:
    """把基地址补成 chat/completions 完整地址，兼容带/不带 ``/v1`` 两种写法。"""
    base = str(base_url or "").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _session_id(name: str) -> str:
    raw = str(name or "default")
    if not raw.isascii():
        raw = raw.encode("ascii", "ignore").decode("ascii") or "default"
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in raw)
    return ("visor-bot-" + cleaned[:40]).strip("-")


def request_headers(url: str | None, session: str = "default") -> dict[str, str]:
    """OpenCode Go 要求的额外请求头；非 opencode.ai 主机返回空字典。"""
    if not is_opencode_url(url):
        return {}
    return {
        "User-Agent": OPENCODE_GO_USER_AGENT,
        "x-opencode-session": _session_id(session),
    }
