"""模型调用客户端 —— ollama 与 OpenAI 兼容接口的唯一出口。

抽出来的原因：supervisor（对账/刹车）和 arbiter（三级裁决）都要调模型，
如果各写一份 HTTP，迟早会出现"改了一边忘了另一边"（比如超时、温度、JSON 模式）。
这里只做一件事：把 (system, user) 变成一段文本。解析、校验、降级都在调用方。
"""

from __future__ import annotations

import atexit
import json
import os
import threading
from typing import Any
from .model_io import apost_json, post_json
from .opencode_go import chat_completions_url, is_opencode_url, request_headers

_POOL_LOCK = threading.Lock()
_SYNC_CLIENTS: dict[tuple[bool, float], Any] = {}
_ORIG_HTTPX_POST: Any = None
_ORIG_HTTPX_CLIENT: Any = None
_ORIG_HTTPX_CLIENT_POST: Any = None


def _ensure_orig_httpx():
    global _ORIG_HTTPX_POST, _ORIG_HTTPX_CLIENT, _ORIG_HTTPX_CLIENT_POST
    import httpx
    if _ORIG_HTTPX_POST is None:
        _ORIG_HTTPX_POST = httpx.post
        _ORIG_HTTPX_CLIENT = httpx.Client
        _ORIG_HTTPX_CLIENT_POST = httpx.Client.post
    return httpx


def _get_sync_client(*, trust_env: bool = True, timeout: float = 30.0):
    """Return a shared keep-alive httpx.Client so repeated calls skip TCP+TLS handshakes."""
    httpx = _ensure_orig_httpx()
    key = (bool(trust_env), round(float(timeout), 2))
    with _POOL_LOCK:
        client = _SYNC_CLIENTS.get(key)
        if client is None or client.is_closed:
            client = httpx.Client(
                trust_env=trust_env,
                timeout=timeout,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=60.0),
            )
            _SYNC_CLIENTS[key] = client
        return client


def _close_sync_clients() -> None:
    with _POOL_LOCK:
        for c in list(_SYNC_CLIENTS.values()):
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        _SYNC_CLIENTS.clear()


atexit.register(_close_sync_clients)


def supports_vision_model(model: str) -> bool:
    """Detect whether a configured model supports multimodal image_url inputs."""
    m = str(model or "").strip().casefold()
    if not m:
        return False
    return any(
        tok in m
        for tok in (
            "deepseek-flash",
            "deepseek-vl",
            "deepseek-v4",
            "gpt-4o",
            "gpt-4.1",
            "gpt-5",
            "gemini",
            "claude",
            "qwen-vl",
            "qwen2-vl",
            "qwen2.5-vl",
            "qwen3-vl",
            "vl",
            "vision",
            "llava",
            "minicpm-v",
            "glm-4v",
        )
    )


def _should_disable_thinking(model: str) -> bool:
    """Fast DeepSeek flash/non-reasoner models default to hidden reasoning tokens (adding 3-5s/step).
    Explicitly disabling thinking cuts latency 3-5x while keeping vision & JSON accuracy intact."""
    m = str(model or "").strip().casefold()
    if not m or "reasoner" in m or "-r1" in m:
        return False
    return "deepseek-flash" in m


def _build_chat_request(
    cfg: Any,
    system: str,
    user: str,
    *,
    temperature: float = 0.0,
    json_mode: bool = True,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    disable_thinking: bool | None = None,
) -> tuple[str, str, str, float, dict[str, Any], dict[str, str]]:
    provider = str(getattr(cfg, "provider", "ollama"))
    base = str(getattr(cfg, "base_url", "")).rstrip("/")
    model = str(getattr(cfg, "model", ""))
    timeout = float(getattr(cfg, "timeout_s", 12.0))
    if not base or not model:
        raise ValueError("模型配置不完整（base_url / model 为空）")

    use_image = bool(image_b64 and (provider == "ollama" or supports_vision_model(model)))
    if provider == "ollama":
        url = f"{base}/api/chat"
        user_msg: dict[str, Any] = {"role": "user", "content": user}
        if use_image:
            user_msg["images"] = [image_b64]
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, user_msg],
            "stream": False,
            "options": {"temperature": temperature},
        }
        if json_mode:
            payload["format"] = "json"
        headers: dict[str, str] = {}
    else:
        url = chat_completions_url(base)
        if use_image:
            user_content: Any = [
                {"type": "text", "text": user},
                {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{image_b64}"}},
            ]
        else:
            user_content = user
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_content}],
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        want_no_think = _should_disable_thinking(model) if disable_thinking is None else bool(disable_thinking)
        if want_no_think and not is_opencode_url(base):
            payload["thinking"] = {"type": "disabled"}
        key = getattr(cfg, "api_key", None) or os.environ.get(
            str(getattr(cfg, "api_key_env", "")), "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
    headers.update(request_headers(url, session=model or provider))
    return provider, model, url, timeout, payload, headers


def chat(cfg: Any, system: str, user: str, *, temperature: float = 0.0,
         json_mode: bool = True, image_b64: str = "", image_mime: str = "image/jpeg") -> str:
    """发一次对话请求（自动复用 Keep-Alive 连接池，支持多模态图片），返回模型输出的文本。

    cfg 需要具备：provider / base_url / model / timeout_s，
    以及可选的 api_key / api_key_env。用 duck typing 是为了让不同的配置类
    （SupervisorConfig / ArbiterModelConfig）都能直接传进来。
    """
    httpx = _ensure_orig_httpx()
    provider, model, url, timeout, payload, headers = _build_chat_request(
        cfg, system, user, temperature=temperature, json_mode=json_mode,
        image_b64=image_b64, image_mime=image_mime,
    )
    # Respect unit-test monkeypatching of httpx.post; use persistent keep-alive pool in production
    post_fn = httpx.post if (httpx.post is not _ORIG_HTTPX_POST) else _get_sync_client(trust_env=True, timeout=timeout).post
    try:
        data = post_json(post_fn, url, provider=provider, model=model,
                         payload=payload, headers=headers, timeout=timeout)
    except Exception as exc:
        # Graceful fallback: if an endpoint rejects `thinking` or `image_url` with HTTP 400, retry cleanly
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code == 400 and (image_b64 or "thinking" in payload):
            _, _, _, _, fallback_payload, _ = _build_chat_request(
                cfg, system, user, temperature=temperature, json_mode=json_mode,
                image_b64="", disable_thinking=False,
            )
            data = post_json(post_fn, url, provider=provider, model=model,
                             payload=fallback_payload, headers=headers, timeout=timeout)
        else:
            raise
    if provider == "ollama":
        return data["message"]["content"]
    return data["choices"][0]["message"]["content"]


async def achat(
    cfg: Any,
    system: str,
    user: str,
    *,
    temperature: float = 0.0,
    json_mode: bool = True,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    client: Any = None,
) -> str:
    """True async non-blocking chat call backed by httpx.AsyncClient (supports vision)."""
    import httpx

    provider, model, url, timeout, payload, headers = _build_chat_request(
        cfg, system, user, temperature=temperature, json_mode=json_mode,
        image_b64=image_b64, image_mime=image_mime,
    )
    owns_client = client is None
    ac = client or httpx.AsyncClient(
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=60.0),
    )
    try:
        try:
            data = await apost_json(
                ac.post, url, provider=provider, model=model,
                payload=payload, headers=headers, timeout=timeout,
            )
        except Exception as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if code == 400 and (image_b64 or "thinking" in payload):
                _, _, _, _, fallback_payload, _ = _build_chat_request(
                    cfg, system, user, temperature=temperature, json_mode=json_mode,
                    image_b64="", disable_thinking=False,
                )
                data = await apost_json(
                    ac.post, url, provider=provider, model=model,
                    payload=fallback_payload, headers=headers, timeout=timeout,
                )
            else:
                raise
    finally:
        if owns_client:
            await ac.aclose()
    if provider == "ollama":
        return data["message"]["content"]
    return data["choices"][0]["message"]["content"]


def select_action(cfg: Any, scenario: str, criteria: dict[str, str], *,
                  question: str = "根据场景，从候选中选出最优的一项。") -> dict[str, Any]:
    """使用 Chinese Decision 单选接口，模型给每个候选打分，我们只取选中项。

    接口契约（本机 chinese-decision 服务）::

        POST /v1/decide
        {"scenario": "现在的情况…", "question": "当前最优操作是什么？",
         "candidates": ["立即翻滚闪避（侧移躲开全屏伤害）", "原地硬抗贪刀"]}

        → {"model": "chinese-decision-0.8b",
           "answers": {"action": {"type": "choice", "choice": "立即翻滚闪避（…）",
                                   "probabilities": {"…": 0.54, "…": 0.46},
                                   "confidence": 0.08}}}

    两处必须小心的地方：

    1. **候选文案就是回传的键**。服务把 candidates 里的字符串原样递回来，
       不回传我们自己的 action_id，所以这里要维护 文案→ID 的映射；映射不上
       就报错交给上层降级——猜错一个字符就会执行错动作。
    2. **confidence 的语义不是概率**。服务给的是归一化边际
       ``(pmax - 1/k) / (1 - 1/k)``，k 个候选时"纯随机"= 0；同一个 0.5 在
       13 个候选里是强信号，在 2 个候选里只是平局。而本程序所有阈值
       （ArbiterConfig.min_confidence 等）都按"选中项的概率"标定，所以返回
       的 confidence 取 probabilities 里选中项的概率；边际另放 margin，
       服务没给 probabilities 时才按边际保守换算（宁可低估，多升级一次规划）。
    """
    import httpx

    if not criteria:
        raise ValueError("没有候选可选")

    candidates: list[str] = []
    owner: dict[str, str] = {}
    for action_id, desc in criteria.items():
        text = str(desc or "").strip() or str(action_id)
        if text in owner:  # 两个动作描述一模一样时补 ID，否则无法回指
            text = f"{text}（{action_id}）"
        owner[text] = str(action_id)
        candidates.append(text)

    payload = {"scenario": str(scenario), "question": question, "candidates": candidates}
    httpx = _ensure_orig_httpx()
    url = cfg.base_url.rstrip("/") + "/v1/decide"
    if httpx.Client is not _ORIG_HTTPX_CLIENT or httpx.Client.post is not _ORIG_HTTPX_CLIENT_POST:
        with httpx.Client(trust_env=False, timeout=cfg.timeout_s) as client:
            data = post_json(client.post, url,
                             provider="chinese_decision", model=cfg.model, payload=payload)
    else:
        client = _get_sync_client(trust_env=False, timeout=cfg.timeout_s)
        data = post_json(client.post, url,
                         provider="chinese_decision", model=cfg.model, payload=payload)

    if data.get("model") != cfg.model:
        raise ValueError(f"决策服务返回的模型名与配置不符：{data.get('model')!r} != {cfg.model!r}")
    answers = data.get("answers")
    answer = answers.get("action") if isinstance(answers, dict) else None
    if not isinstance(answer, dict):
        raise ValueError("决策服务没有返回 answers.action")
    if answer.get("type") != "choice":
        raise ValueError(f"决策服务没有给出单选结果（type={answer.get('type')!r}）")

    choice = str(answer.get("choice") or "").strip()
    action_id = choice if choice in criteria else owner.get(choice)
    if action_id is None:  # 只容忍空白差异，绝不模糊匹配
        action_id = next((v for k, v in owner.items() if _squeeze(k) == _squeeze(choice)), None)
    if action_id is None:
        raise ValueError(f"决策服务返回了候选之外的选项：{choice[:40]!r}")

    confidence, margin = _choice_confidence(answer, choice, len(candidates))
    return {"action": action_id, "confidence": confidence, "margin": margin,
            "reason": criteria[action_id]}


async def aselect_action(
    cfg: Any,
    scenario: str,
    criteria: dict[str, str],
    *,
    question: str = "根据场景，从候选中选出最优的一项。",
    client: Any = None,
) -> dict[str, Any]:
    """True async counterpart of `select_action` for local chinese-decision-0.8b."""
    import httpx

    if not criteria:
        raise ValueError("没有候选可选")
    candidates: list[str] = []
    owner: dict[str, str] = {}
    for action_id, desc in criteria.items():
        text = str(desc or "").strip() or str(action_id)
        if text in owner:
            text = f"{text}（{action_id}）"
        owner[text] = str(action_id)
        candidates.append(text)

    payload = {"scenario": str(scenario), "question": question, "candidates": candidates}
    url = cfg.base_url.rstrip("/") + "/v1/decide"
    owns_client = client is None
    ac = client or httpx.AsyncClient(trust_env=False, timeout=cfg.timeout_s)
    try:
        data = await apost_json(
            ac.post, url, provider="chinese_decision", model=cfg.model, payload=payload, timeout=cfg.timeout_s,
        )
    finally:
        if owns_client:
            await ac.aclose()

    if data.get("model") != cfg.model:
        raise ValueError(f"决策服务返回的模型名与配置不符：{data.get('model')!r} != {cfg.model!r}")
    answers = data.get("answers")
    answer = answers.get("action") if isinstance(answers, dict) else None
    if not isinstance(answer, dict) or answer.get("type") != "choice":
        raise ValueError("决策服务没有给出合法单选结果")

    choice = str(answer.get("choice") or "").strip()
    action_id = choice if choice in criteria else owner.get(choice)
    if action_id is None:
        action_id = next((v for k, v in owner.items() if _squeeze(k) == _squeeze(choice)), None)
    if action_id is None:
        raise ValueError(f"决策服务返回了候选之外的选项：{choice[:40]!r}")

    confidence, margin = _choice_confidence(answer, choice, len(candidates))
    return {"action": action_id, "confidence": confidence, "margin": margin, "reason": criteria[action_id]}


def _squeeze(text: Any) -> str:
    """去掉全部空白：服务回传的候选文案可能被 shim 重新排版过。"""
    return "".join(str(text).split())


def _prob(value: Any) -> float | None:
    """把一个可能是数字/字符串的分数收成 [0,1] 的浮点，非法返回 None。"""
    import math

    if type(value) not in (int, float):
        try:
            value = float(value)  # 有的服务把概率序列化成字符串
        except (TypeError, ValueError):
            return None
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return None
    return float(value)


def _choice_confidence(answer: dict[str, Any], choice: str, k: int) -> tuple[float, float]:
    """返回 (选中项的概率, 服务原本的归一化边际)。

    有 probabilities 就用概率；没有就把 confidence 当边际换算。两者都拿不到
    时取较小值，宁可低估置信度（多升级一次规划）也不虚高（错动作直接执行）。
    """
    probs = answer.get("probabilities")
    if isinstance(probs, dict):
        p = _prob(probs.get(choice))
        if p is None:
            p = next((_prob(v) for key, v in probs.items()
                      if _squeeze(key) == _squeeze(choice)), None)
        if p is not None:
            margin = p if k < 2 else (p - 1 / k) / (1 - 1 / k)
            return p, max(0.0, min(1.0, margin))
    raw = _prob(answer.get("confidence"))
    if raw is None:
        raise ValueError("决策服务返回的置信度无效")
    if k < 2:
        return raw, raw
    converted = raw * (1 - 1 / k) + 1 / k
    return min(raw, converted), raw


def extract_json(text: str) -> dict[str, Any]:
    """从模型输出里抠出第一个 JSON 对象。

    不开 json_mode 的模型经常会写"好的，分析如下：{...} 希望有帮助"，
    所以不能直接 json.loads。但也**不能**宽松到"猜它想说什么"——
    找不到 JSON 就抛错，让调用方降级，而不是用正则拼一个猜测出来。
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("模型返回空")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"模型返回里没有 JSON 对象: {text[:120]}")
    obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("模型返回的 JSON 不是对象")
    return obj
