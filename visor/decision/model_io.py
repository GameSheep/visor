"""可按进程启用的模型收发日志。统计采用接口响应中的计数。"""
import itertools
import json
import logging
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from ipaddress import ip_address
from urllib.parse import urlsplit

log = logging.getLogger("visor.model_io")
_ids = itertools.count(1)
_totals = {}
_lock = threading.Lock()
_request_observer = ContextVar("model_request_observer", default=None)


@contextmanager
def observe_model_requests(observer):
    token = _request_observer.set(observer)
    try:
        yield
    finally:
        _request_observer.reset(token)


def _request_service(url):
    host = (urlsplit(url).hostname or "").lower()
    if host == "api.deepseek.com" or host.endswith(".deepseek.com"):
        return "DeepSeek"
    if host == "opencode.ai" or host.endswith(".opencode.ai"):
        return "OpenCode Go"
    if host in ("localhost",) or host.endswith(".local"):
        return "本机模型"
    try:
        address = ip_address(host)
    except ValueError:
        return "模型服务"
    if address.is_loopback:
        return "本机模型"
    if address.is_private:
        return "本机/局域网模型"
    return "模型服务"


def _display(value, secret):
    def clean(item):
        if isinstance(item, list):
            return [clean(v) for v in item]
        if isinstance(item, dict):
            out = {}
            for k, v in item.items():
                if k.lower() in {"api_key", "authorization", "access_token", "password"}:
                    out[k] = "[已隐藏]"
                elif k in {"images", "image_url"}:
                    out[k] = "[已附图片，省略图像数据]"
                else:
                    out[k] = clean(v)
            return out
        if isinstance(item, str):
            if secret:
                item = item.replace(secret, "[已隐藏]")
            return re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[已隐藏]", item)
        return item
    value = clean(value)
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _usage(provider, data):
    usage = data.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    if provider == "ollama":
        incoming, outgoing = data.get("prompt_eval_count"), data.get("eval_count")
    elif provider == "chinese_decision":
        incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
    else:
        incoming, outgoing = usage.get("prompt_tokens"), usage.get("completion_tokens")
    incoming, outgoing = _count(incoming), _count(outgoing)
    total = _count(usage.get("total_tokens"))
    if total is None and incoming is not None and outgoing is not None:
        total = incoming + outgoing
    return incoming, outgoing, total


def _classifier_tokens(post, url, payload):
    """旧版分类服务通过相同的编译接口报告每个问题的输入长度。"""
    try:
        response = post(url.rsplit("/", 1)[0] + "/compile", json=payload, timeout=0.5)
        response.raise_for_status()
        questions = response.json()["questions"]
        counts = [_count(questions[name]["input_tokens"]) for name in payload["questions"]]
        if counts and None not in counts:
            return sum(counts)
    except (KeyError, TypeError, ValueError, OSError):
        pass
    except Exception as exc:
        # 统计端点可选，失败不能丢弃已成功返回的决策。
        log.debug("模型编译计数不可用（%s）", type(exc).__name__)
    return None


def post_json(post, url, *, provider, model, payload, headers=None, timeout=None):
    service = _request_service(url)
    observer = _request_observer.get()
    if observer is not None:
        observer(service, model, provider)
    else:
        log.info("调用 %s · %s", service, model)
    trace = log.isEnabledFor(logging.DEBUG)
    if trace:
        tag = f"模型 #{next(_ids)} [{provider} / {model}]"
        started = time.monotonic()
        secret = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
        log.debug("%s 输入\n%s", tag, _display(payload, secret))
    try:
        kwargs = {"json": payload}
        if headers:
            kwargs["headers"] = headers
        if timeout is not None:
            kwargs["timeout"] = timeout
        response = post(url, **kwargs)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        if trace:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            log.debug("%s 失败 | %s%s | 耗时 %.2fs | token 未报告", tag, type(exc).__name__,
                      f" HTTP {code}" if code else "", time.monotonic()-started)
        raise
    if trace and isinstance(data, dict):
        if provider == "chinese_decision":
            output = data.get("answers")
        elif provider == "ollama":
            output = (data.get("message") or {}).get("content")
        else:
            choices = data.get("choices") or []
            output = (choices[0].get("message") or {}).get("content") if choices else None
        elapsed = time.monotonic() - started
        incoming, outgoing, total = _usage(provider, data)
        source = "接口响应"
        if provider == "chinese_decision" and incoming is None and "questions" in payload:
            compiled = _classifier_tokens(post, url, payload)
            if compiled is not None:
                incoming, outgoing, total = compiled, 0, compiled
                source = "服务端编译计数，候选分类无生成 token"
        with _lock:
            key = (provider, model)
            if total is not None:
                _totals[key] = _totals.get(key, 0) + total
            accumulated = _totals.get(key, "未报告")
        usage = [str(v) if v is not None else "未报告" for v in (incoming, outgoing, total)]
        log.debug("%s 输出\n%s\n%s token | 输入 %s | 输出 %s | 合计 %s | 进程内该模型已知累计 %s | %s | 耗时 %.2fs",
                  tag, _display(output, secret), tag, *usage, accumulated, source, elapsed)
    return data


async def apost_json(async_post, url, *, provider, model, payload, headers=None, timeout=None):
    """Async counterpart of `post_json` for non-blocking HTTP model calls."""
    service = _request_service(url)
    observer = _request_observer.get()
    if observer is not None:
        observer(service, model, provider)
    else:
        log.info("异步调用 %s · %s", service, model)
    trace = log.isEnabledFor(logging.DEBUG)
    if trace:
        tag = f"模型 #{next(_ids)} [{provider} / {model}]"
        started = time.monotonic()
        secret = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
        log.debug("%s 输入\n%s", tag, _display(payload, secret))
    try:
        kwargs = {"json": payload}
        if headers:
            kwargs["headers"] = headers
        if timeout is not None:
            kwargs["timeout"] = timeout
        response = await async_post(url, **kwargs)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        if trace:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            log.debug("%s 失败 | %s%s | 耗时 %.2fs | token 未报告", tag, type(exc).__name__,
                      f" HTTP {code}" if code else "", time.monotonic() - started)
        raise
    if trace and isinstance(data, dict):
        if provider == "chinese_decision":
            output = data.get("answers")
        elif provider == "ollama":
            output = (data.get("message") or {}).get("content")
        else:
            choices = data.get("choices") or []
            output = (choices[0].get("message") or {}).get("content") if choices else None
        elapsed = time.monotonic() - started
        incoming, outgoing, total = _usage(provider, data)
        with _lock:
            key = (provider, model)
            if total is not None:
                _totals[key] = _totals.get(key, 0) + total
            accumulated = _totals.get(key, "未报告")
        usage = [str(v) if v is not None else "未报告" for v in (incoming, outgoing, total)]
        log.debug("%s 输出\n%s\n%s token | 输入 %s | 输出 %s | 合计 %s | 进程内该模型已知累计 %s | 接口响应 | 耗时 %.2fs",
                  tag, _display(output, secret), tag, *usage, accumulated, elapsed)
    return data
