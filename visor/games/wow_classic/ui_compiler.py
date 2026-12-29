"""Plugin-agnostic outer-layer UI compiler powered by Vision LLM (default: deepseek-flash).

Bridges ANY WoW UI addon (Stock 1.12, BigFoot / 类大脚, pfUI, ElvUI, Luna, Aux, etc.)
into the local J1900 millisecond OpenCV/OCR pipeline:

  1. Slow outer layer (rare — cold start, unseen panel, or UI mismatch):
     Sends one JPEG frame to a Vision LLM (`deepseek-flash` or any OpenAI-compatible VLM)
     and requests semantic bounding boxes in normalized 0..1000 coordinates.
  2. Automatic local compilation:
     Maps boxes to reference pixels, crops high-contrast template patches (`hud`, controls,
     panel anchors), samples actual HP/resource/cast bar HSV colors from live pixels, and
     persists everything atomically into `profile.json`.
  3. Fast local loop (J1900):
     All subsequent frames run purely in local OpenCV + targeted OCR with zero VLM calls.
"""

from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import cv2
import httpx
import numpy as np

from visor.decision.model_io import post_json
from visor.decision.opencode_go import (
    OPENCODE_GO_API_KEY_ENV,
    OPENCODE_GO_CHAT_URL,
    OPENCODE_GO_MODEL,
    chat_completions_url,
    is_deepseek_url,
    is_opencode_url,
    request_headers,
)

# 默认端点：OpenCode Go（OpenAI 兼容，模型 deepseek-v4.1-flash）。
# 只配了 DEEPSEEK_API_KEY、没配 OPENCODE_API_KEY 的老配置继续走 DeepSeek 官方接口。
DEFAULT_VLM_URL = OPENCODE_GO_CHAT_URL
DEFAULT_VLM_MODEL = OPENCODE_GO_MODEL
DEEPSEEK_VLM_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_VLM_MODEL = "deepseek-flash"


def _config_vlm_section(cfg: Any = None):
    if cfg is None:
        try:
            from visor import paths
            from visor.config import load_config

            cfg = load_config(paths.data("config.yaml"))
        except Exception:  # noqa: BLE001
            return None
    for section in (cfg.decision.vlm, cfg.decision.arbiter.planner, cfg.assistant):
        base = getattr(section, "base_url", None)
        key = str(getattr(section, "api_key", None) or "").strip()
        if key and (is_deepseek_url(base) or is_opencode_url(base)):
            return section
    return None


def default_vlm_endpoint(cfg: Any = None) -> tuple[str, str]:
    """返回当前凭据对应的 (chat/completions 完整地址, 模型)。

    优先环境变量（OPENCODE_API_KEY 先于 DEEPSEEK_API_KEY），否则跟随
    config.yaml 里保存了 key 且端点属于已知厂商的 section，避免把 DeepSeek
    Key 发到 OpenCode Go（或反过来）。
    """
    explicit = (os.getenv("VISOR_VLM_BASE_URL") or "").strip()
    if explicit:
        url = chat_completions_url(explicit)
        model = (os.getenv("VISOR_VLM_MODEL") or "").strip()
        if is_opencode_url(explicit):
            return url, model or OPENCODE_GO_MODEL
        if is_deepseek_url(explicit):
            return url, model or DEEPSEEK_VLM_MODEL
        return url, model or DEFAULT_VLM_MODEL
    if os.getenv(OPENCODE_GO_API_KEY_ENV):
        return DEFAULT_VLM_URL, DEFAULT_VLM_MODEL
    if os.getenv("DEEPSEEK_API_KEY"):
        return DEEPSEEK_VLM_URL, DEEPSEEK_VLM_MODEL
    section = _config_vlm_section(cfg)
    if section is not None:
        base = getattr(section, "base_url", None)
        model = str(getattr(section, "model", None) or "").strip()
        if is_opencode_url(base):
            url = chat_completions_url(base) if base else OPENCODE_GO_CHAT_URL
            return url, (model or OPENCODE_GO_MODEL)
        if is_deepseek_url(base):
            return DEEPSEEK_VLM_URL, (model or DEEPSEEK_VLM_MODEL)
    return DEFAULT_VLM_URL, DEFAULT_VLM_MODEL


def vlm_api_key_for(url: str | None = None, cfg: Any = None) -> str:
    """按目标端点挑钥匙：显式指到 DeepSeek 官方时不把 OpenCode Key 发过去。"""
    target = str(url or "").strip() or (os.getenv("WOW_VLM_URL") or "").strip()
    visor_key = (os.getenv("VISOR_VLM_API_KEY") or "").strip()
    if target and is_deepseek_url(target):
        return (
            visor_key
            or (os.getenv("DEEPSEEK_API_KEY") or "").strip()
            or (os.getenv("VISOR_ASSISTANT_KEY") or "").strip()
            or configured_vlm_api_key(cfg)
        )
    return (
        visor_key
        or (os.getenv(OPENCODE_GO_API_KEY_ENV) or "").strip()
        or (os.getenv("DEEPSEEK_API_KEY") or "").strip()
        or (os.getenv("VISOR_ASSISTANT_KEY") or "").strip()
        or configured_vlm_api_key(cfg)
    )


def configured_vlm_api_key(cfg: Any = None) -> str:
    """Key already saved in config (VLM / planner / assistant section).

    Used when no `*_API_KEY` environment variable is set, so a key written to
    config.yaml / config.runtime.yaml is enough. Only sections whose own
    `base_url` points at a known vision provider (DeepSeek / OpenCode Go) are
    trusted: a key issued by another provider must never be forwarded there.
    """
    if cfg is None:
        from visor import paths
        from visor.config import load_config

        # load_config() without a path yields built-in defaults only; the real file
        # lives in the data root (same place runtime_overlay_path() looks).
        cfg = load_config(paths.data("config.yaml"))
    for section in (cfg.decision.vlm, cfg.decision.arbiter.planner, cfg.assistant):
        base = getattr(section, "base_url", None)
        if is_deepseek_url(base) or is_opencode_url(base):
            key = str(getattr(section, "api_key", None) or "").strip()
            if key:
                return key
    return ""

VALID_SCREEN_MODES = frozenset(
    {
        "world",
        "quest_dialog",
        "loot",
        "vendor",
        "trainer",
        "service_panel",
        "world_map",
        "flight_map",
        "character_panel",
        "release_spirit",
        "resurrect_popup",
        "spirit_healer",
        "loading",
        "disconnected",
        "character_select",
        "unknown",
    }
)

ALLOWED_REGION_KEYS = frozenset(
    {
        "player_hp",
        "player_resource",
        "player_level",
        "target_name",
        "target_hp",
        "target_level",
        "target_cast_bar",
        "cast_bar",
        "breath_bar",
        "action_bar",
        "quest_text",
        "error_text",
        "zone_text",
        "minimap_coords",
        "map_canvas",
        "durability_pct",
        "free_slots",
        "copper",
        "stance_name",
        "combo_points",
        "soul_shards",
        "offer_title",
    }
)

ALLOWED_REGION_PREFIXES = (
    "title:",
    "objective:",
    "count:",
    "price:",
    "timer:",
    "stat:",
    "talent:",
    "profession:",
    "gear:",
    "worn:",
    "order:",
)

ALLOWED_CONTROL_KEYS = frozenset(
    {
        "hud",
        "combat",
        "loot",
        "accept",
        "continue",
        "finish",
        "reward_choice",
        "chat_input",
        "release_spirit",
        "resurrect_now",
        "spirit_healer",
        "vendor_sell",
        "repair_all",
        "world_map",
        "flight_map",
        "loading",
        "disconnected",
        "reconnect",
        "character_select",
        "resume_character",
        "logout_button",
        "confirm_logout",
        "self_buff",
        "bags_open",
        "quests_open",
        "empty_log",
        "full_log",
        "mount_toggle",
        "mount_ready",
        "hearth_ready",
    }
)

ALLOWED_CONTROL_PREFIXES = (
    "panel:",
    "panel_guard:",
    "tab:",
    "listing:",
    "reward:",
    "spell:",
    "dialog:",
    "retry:",
)

# Bilingual semantic keywords for skin-agnostic OCR button discovery
SEMANTIC_BUTTON_KEYWORDS: dict[str, tuple[str, ...]] = {
    "accept": ("接受", "accept"),
    "continue": ("继续", "continue"),
    "finish": ("完成任务", "完成", "complete quest", "complete"),
    "release_spirit": ("释放灵魂", "release spirit"),
    "resurrect_now": ("现在复活", "立即复活", "accept", "resurrect now"),
    "repair_all": ("全部修理", "修理全部", "repair all"),
    "buyout": ("一口价", "buyout"),
    "create_auction": ("开始拍卖", "上架", "create auction", "post"),
    "send": ("发送", "send"),
    "abandon": ("放弃", "abandon"),
    "logout_button": ("登出", "返回角色", "logout"),
    "reconnect": ("重新连接", "确定", "reconnect", "okay"),
    "resume_character": ("进入魔兽世界", "enter world"),
}

_COMPILE_PROMPT = """你是一个魔兽世界（含原生1.12、类大脚、pfUI、ElvUI、Luna、Aux等任意界面插件）的UI结构解析器。
请观察这张游戏截图，忽略插件皮肤差异，按语义找出当前画面里真实可见的UI控件和区域。
所有坐标均使用归一化 0..1000 的整数四元组 [x1, y1, x2, y2]（左上到右下，0=左/上边缘，1000=右/下边缘）。
严格只输出一个 JSON 对象，不要 markdown 代码块，不要额外解释：
{
  "screen_mode": "world|quest_dialog|loot|vendor|trainer|service_panel|world_map|flight_map|character_panel|release_spirit|resurrect_popup|spirit_healer|loading|disconnected|character_select|unknown",
  "ui_style": "stock|bigfoot|pfui|elvui|custom",
  "hud_anchor": [x1, y1, x2, y2],
  "regions": {
    "player_hp": [x1, y1, x2, y2],
    "player_resource": [x1, y1, x2, y2],
    "player_level": [x1, y1, x2, y2],
    "target_name": [x1, y1, x2, y2],
    "target_hp": [x1, y1, x2, y2],
    "target_level": [x1, y1, x2, y2],
    "target_cast_bar": [x1, y1, x2, y2],
    "cast_bar": [x1, y1, x2, y2],
    "action_bar": [x1, y1, x2, y2],
    "quest_text": [x1, y1, x2, y2],
    "zone_text": [x1, y1, x2, y2],
    "minimap_coords": [x1, y1, x2, y2],
    "error_text": [x1, y1, x2, y2]
  },
  "controls": {
    "accept": [x1, y1, x2, y2],
    "continue": [x1, y1, x2, y2],
    "finish": [x1, y1, x2, y2],
    "loot": [x1, y1, x2, y2],
    "release_spirit": [x1, y1, x2, y2],
    "resurrect_now": [x1, y1, x2, y2],
    "repair_all": [x1, y1, x2, y2],
    "panel:browse": [x1, y1, x2, y2],
    "panel_guard:browse": [x1, y1, x2, y2]
  }
}
规则：
1. 只输出画面中**确实可见**的字段，不可见的字段必须省略，严禁猜测或编造坐标。
2. hud_anchor 选一个在当前皮肤下位置固定、有明显图案/边框特征的小区域（例如角色头像框、小地图边框或动作条角标，宽高建议在 30..140 归一化单位内）。
3. player_hp / target_hp / player_resource 紧贴对应血条/资源条的彩色填充条本身（不要框进整张头像）。
4. 若当前是加载画面、黑屏、桌面或非魔兽世界窗口，screen_mode 填 loading 或 unknown，regions 和 controls 留空对象 {}。"""


@dataclass
class CompiledUILayout:
    """Validated, pixel-coordinate UI layout compiled from a single VLM observation."""

    screen_mode: str = "unknown"
    ui_style: str = "custom"
    hud_anchor: tuple[int, int, int, int] | None = None
    regions: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    controls: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    bar_styles: dict[str, dict[str, Any]] = field(default_factory=dict)


def _is_allowed_region(name: str) -> bool:
    return name in ALLOWED_REGION_KEYS or name.startswith(ALLOWED_REGION_PREFIXES)


def _is_allowed_control(name: str) -> bool:
    return name in ALLOWED_CONTROL_KEYS or name.startswith(ALLOWED_CONTROL_PREFIXES)


def _norm_box_to_xywh(
    box: Any, ref_w: int, ref_h: int
) -> tuple[int, int, int, int] | None:
    """Convert normalized 0..1000 `[x1, y1, x2, y2]` box into clamped `(x, y, w, h)`."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if not all(0.0 <= v <= 1000.0 for v in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    px1 = max(0, min(ref_w - 1, round(x1 * ref_w / 1000.0)))
    py1 = max(0, min(ref_h - 1, round(y1 * ref_h / 1000.0)))
    px2 = max(px1 + 1, min(ref_w, round(x2 * ref_w / 1000.0)))
    py2 = max(py1 + 1, min(ref_h, round(y2 * ref_h / 1000.0)))
    bw, bh = px2 - px1, py2 - py1
    if bw < 4 or bh < 2:
        return None
    return (px1, py1, bw, bh)


def sample_bar_style(
    frame_bgr: np.ndarray,
    region: tuple[int, int, int, int],
) -> dict[str, Any] | None:
    """Sample filled-bar HSV bounds & empty-track brightness from an actual UI bar crop.

    Works on ANY addon color scheme (Stock green, BigFoot orange/red, ElvUI/pfUI class-colored
    pink/purple/cyan/white or dark-mode grey bars).
    """
    x, y, w, h = (int(v) for v in region)
    fh, fw = frame_bgr.shape[:2]
    if w < 8 or h < 2 or x < 0 or y < 0 or x + w > fw or y + h > fh:
        return None
    crop = frame_bgr[y : y + h, x : x + w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    val = hsv[:, :, 2]

    # Left half of a live HUD bar usually holds the filled portion (even at 50%+ HP).
    left = hsv[:, : max(4, w // 2)]
    l_sat = left[:, :, 1]
    l_val = left[:, :, 2]
    colored = (l_sat >= 40) & (l_val >= 45)
    if colored.mean() >= 0.25:
        pts_h = left[:, :, 0][colored].astype(np.float64)
        pts_s = l_sat[colored].astype(np.float64)
        pts_v = l_val[colored].astype(np.float64)
        # Circular hue statistics (OpenCV Hue is 0..179 representing 0..358 deg)
        angles = pts_h * (2.0 * np.pi / 180.0)
        mean_ang = float(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()))
        center_h = (mean_ang * 180.0 / (2.0 * np.pi)) % 180.0
        rel = ((pts_h - center_h + 90.0) % 180.0) - 90.0
        tol_h = float(min(30.0, max(12.0, np.percentile(np.abs(rel), 90) + 6.0)))
        s_min = int(max(25, np.percentile(pts_s, 10) - 20))
        v_min = int(max(30, np.percentile(pts_v, 10) - 25))
        return {
            "mode": "hsv",
            "hue_center": round(center_h, 1),
            "hue_tol": round(tol_h, 1),
            "s_min": s_min,
            "v_min": v_min,
        }

    # Dark / low-saturation monochrome bars (e.g. dark ElvUI / Priest white bars):
    # track luminance separation between filled foreground and empty track.
    bright_p80 = float(np.percentile(l_val, 80))
    dark_p20 = float(np.percentile(val, 20))
    if bright_p80 - dark_p20 >= 25.0:
        return {
            "mode": "luma",
            "v_min": int(max(25, (bright_p80 + dark_p20) * 0.5)),
            "s_max": int(min(255, float(np.percentile(l_sat, 90)) + 30)),
        }
    return None


def encode_frame_jpeg_b64(
    frame_bgr: np.ndarray, *, max_width: int = 1024, quality: int = 82
) -> str:
    """Resize BGR frame proportionally and encode to base64 JPEG for Vision LLM."""
    h, w = frame_bgr.shape[:2]
    img = frame_bgr
    if w > max_width:
        nh = max(1, round(h * max_width / w))
        img = cv2.resize(frame_bgr, (max_width, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("截图 JPEG 编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def parse_compiled_layout(
    raw_text: str,
    ref_size: tuple[int, int],
    *,
    frame_bgr: np.ndarray | None = None,
) -> CompiledUILayout:
    """Parse and validate Vision LLM JSON output into clamped pixel coordinates."""
    match = re.search(r"\{.*\}", raw_text or "", flags=re.DOTALL)
    if not match:
        raise ValueError("视觉模型返回内容缺少有效 JSON")
    data = json.loads(match.group())
    if not isinstance(data, dict):
        raise TypeError("视觉模型返回顶层不是 JSON 对象")

    ref_w, ref_h = int(ref_size[0]), int(ref_size[1])
    mode = str(data.get("screen_mode") or "unknown").strip().casefold()
    if mode not in VALID_SCREEN_MODES:
        mode = "unknown"
    ui_style = str(data.get("ui_style") or "custom").strip().casefold()
    if ui_style not in ("stock", "bigfoot", "pfui", "elvui", "custom"):
        ui_style = "custom"

    hud_anchor = _norm_box_to_xywh(data.get("hud_anchor"), ref_w, ref_h)

    regions: dict[str, tuple[int, int, int, int]] = {}
    raw_regions = data.get("regions")
    if isinstance(raw_regions, dict):
        for name, box in raw_regions.items():
            if not isinstance(name, str) or not _is_allowed_region(name):
                continue
            xywh = _norm_box_to_xywh(box, ref_w, ref_h)
            if xywh is not None:
                regions[name] = xywh

    controls: dict[str, tuple[int, int, int, int]] = {}
    raw_controls = data.get("controls")
    if isinstance(raw_controls, dict):
        for name, box in raw_controls.items():
            if not isinstance(name, str) or not _is_allowed_control(name):
                continue
            xywh = _norm_box_to_xywh(box, ref_w, ref_h)
            if xywh is not None:
                controls[name] = xywh

    bar_styles: dict[str, dict[str, Any]] = {}
    if frame_bgr is not None:
        scaled = (
            frame_bgr
            if (frame_bgr.shape[1], frame_bgr.shape[0]) == (ref_w, ref_h)
            else cv2.resize(frame_bgr, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
        )
        for bar_key in ("player_hp", "target_hp", "player_resource", "cast_bar"):
            if bar_key in regions:
                style = sample_bar_style(scaled, regions[bar_key])
                if style is not None:
                    bar_styles[bar_key] = style

    return CompiledUILayout(
        screen_mode=mode,
        ui_style=ui_style,
        hud_anchor=hud_anchor,
        regions=regions,
        controls=controls,
        bar_styles=bar_styles,
    )


def compile_ui_from_frame(
    frame_bgr: np.ndarray,
    api_key: str,
    *,
    ref_size: tuple[int, int] | None = None,
    model: str | None = None,
    api_url: str | None = None,
    post_fn: Callable[..., Any] = httpx.post,
    timeout: float = 90.0,
) -> CompiledUILayout:
    """Call Vision LLM (default: OpenCode Go `deepseek-v4.1-flash`) once to compile current UI layout."""
    if not api_key:
        raise ValueError("自动界面编译需要视觉模型 API Key（OPENCODE_API_KEY / DEEPSEEK_API_KEY / VISOR_VLM_API_KEY）")
    h, w = frame_bgr.shape[:2]
    target_size = ref_size or (800, max(1, round(800 * h / max(1, w))))
    default_url, default_model = default_vlm_endpoint()
    use_url = chat_completions_url(api_url or os.getenv("WOW_VLM_URL") or default_url)
    if is_deepseek_url(use_url):
        url_default_model = DEEPSEEK_VLM_MODEL
    elif is_opencode_url(use_url):
        url_default_model = OPENCODE_GO_MODEL
    else:
        url_default_model = default_model
    use_model = (
        model
        or os.getenv("WOW_VLM_MODEL")
        or os.getenv("WOW_DEEPSEEK_MODEL")
        or url_default_model
    )
    img_b64 = encode_frame_jpeg_b64(frame_bgr)
    payload: dict[str, Any] = {
        "model": use_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _COMPILE_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                    },
                ],
            }
        ],
        "temperature": 0.1,
        "stream": False,
    }
    if is_deepseek_url(use_url):
        payload["thinking"] = {"type": "disabled"}
    headers = {"Authorization": "Bearer " + api_key}
    headers.update(request_headers(use_url, session=use_model))

    result = post_json(
        post_fn,
        use_url,
        provider="openai",
        model=use_model,
        headers=headers,
        payload=payload,
        timeout=timeout,
    )
    content = result["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("视觉模型未返回文本内容")  # noqa: TRY004
    return parse_compiled_layout(content, target_size, frame_bgr=frame_bgr)


def find_semantic_buttons(
    words: list[tuple[str, int, int, int, int, float]],
    *,
    keywords: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, tuple[int, int]]:
    """Map OCR word boxes `(text, cx, cy, w, h, conf)` to canonical control click points.

    Completely skin-agnostic: works on Stock, BigFoot, pfUI, ElvUI, or any custom button art.
    """
    table = keywords or SEMANTIC_BUTTON_KEYWORDS
    found: dict[str, tuple[int, int]] = {}
    if not words:
        return found

    # Group adjacent words on the same visual line so two-word labels like "Complete Quest"
    # or "释放 灵魂" match cleanly.
    sorted_words = sorted(words, key=lambda item: (item[2] // 14, item[1]))
    lines: list[list[tuple[str, int, int, int, int, float]]] = []
    for item in sorted_words:
        if (
            lines
            and abs(item[2] - lines[-1][-1][2]) <= max(12, item[4])
            and item[1] - lines[-1][-1][1] <= max(80, item[3] * 3)
        ):
            lines[-1].append(item)
        else:
            lines.append([item])

    candidates: list[tuple[str, int, int]] = []
    for text, cx, cy, _, _, conf in words:
        if conf >= 30.0 and text.strip():
            candidates.append((text.strip().casefold(), cx, cy))
    for group in lines:
        if len(group) >= 2:
            joined = " ".join(w[0].strip() for w in group if w[0].strip()).casefold()
            compact = re.sub(r"\s+", "", joined)
            cx = round(sum(w[1] for w in group) / len(group))
            cy = round(sum(w[2] for w in group) / len(group))
            candidates.append((joined, cx, cy))
            if compact != joined:
                candidates.append((compact, cx, cy))

    for control_name, phrases in table.items():
        if control_name in found:
            continue
        for phrase in phrases:
            p = phrase.casefold()
            for text, cx, cy in candidates:
                if text == p or (len(p) >= 2 and p in text):
                    found[control_name] = (cx, cy)
                    break
            if control_name in found:
                break
    return found


class AsyncUICompiler:
    """Rate-limited, frame-deduplicated background VLM compiler for live J1900 loops."""

    def __init__(
        self,
        worker: ThreadPoolExecutor,
        compile_fn: Callable[[np.ndarray], CompiledUILayout],
        *,
        min_interval_s: float = 8.0,
        retry_backoff_s: float = 30.0,
        max_calls_per_hour: int = 40,
    ) -> None:
        self._worker = worker
        self._compile_fn = compile_fn
        self._min_interval_s = float(min_interval_s)
        self._retry_backoff_s = float(retry_backoff_s)
        self._max_calls_per_hour = max(1, int(max_calls_per_hour))
        self._pending: tuple[np.ndarray, Future[CompiledUILayout]] | None = None
        self._last_request_at: float = -float("inf")
        self._retry_after: float = 0.0
        self._last_thumb: np.ndarray | None = None
        self._call_times: list[float] = []

    @staticmethod
    def _thumb(frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (48, 27), interpolation=cv2.INTER_AREA)

    def poll(self, now: float) -> tuple[np.ndarray, CompiledUILayout] | None:
        if self._pending is None or not self._pending[1].done():
            return None
        frame_bgr, future = self._pending
        self._pending = None
        try:
            return frame_bgr, future.result()
        except Exception as exc:  # noqa: BLE001
            print("自动界面解析失败：", type(exc).__name__, flush=True)
            self._retry_after = float(now) + self._retry_backoff_s
            self._last_thumb = None
            return None

    def request(self, frame_bgr: np.ndarray, now: float, *, force: bool = False) -> bool:
        t = float(now)
        if self._pending is not None or t < self._retry_after:
            return False
        if not force and (t - self._last_request_at) < self._min_interval_s:
            return False
        self._call_times = [ts for ts in self._call_times if t - ts < 3600.0]
        if len(self._call_times) >= self._max_calls_per_hour:
            return False

        thumb = self._thumb(frame_bgr)
        # Never waste VLM calls on solid black / uniform frames
        if float(thumb.std()) < 8.0:
            return False
        # Skip duplicate request if screen hasn't changed meaningfully since last compile
        if (
            not force
            and self._last_thumb is not None
            and float(cv2.absdiff(thumb, self._last_thumb).mean()) < 4.5
        ):
            return False

        self._last_thumb = thumb
        self._last_request_at = t
        self._call_times.append(t)
        snap_copy = frame_bgr.copy()
        self._pending = (snap_copy, self._worker.submit(self._compile_fn, snap_copy))
        return True
