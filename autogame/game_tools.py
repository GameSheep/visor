"""Game intelligence helpers: multi-genre presets, OpenCV HUD analysis, and running game detection."""
from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from .game_guides import guide_for, read_guides
from .input.scheme import PRESETS, preset

# Common game processes & title keywords for detection and genre recommendation
_KNOWN_GAMES: tuple[tuple[str, str, str], ...] = (
    ("torchlight", "火炬之光：无限", "tli_pc"),
    ("火炬之光", "火炬之光：无限", "tli_pc"),
    ("diablo", "暗黑破坏神", "arpg_diablo"),
    ("pathofexile", "流放之路", "arpg_diablo"),
    ("wow", "魔兽世界", "wow"),
    ("魔兽世界", "魔兽世界", "wow"),
    ("b1-win64", "黑神话：悟空", "action_3d"),
    ("黑神话", "黑神话：悟空", "action_3d"),
    ("yuanshen", "原神", "action_3d"),
    ("genshin", "原神", "action_3d"),
    ("原神", "原神", "action_3d"),
    ("eldenring", "艾尔登法环", "action_3d"),
    ("wuthering", "鸣潮", "action_3d"),
    ("league of legends", "英雄联盟", "moba_rts"),
    ("英雄联盟", "英雄联盟", "moba_rts"),
    ("dota2", "Dota 2", "moba_rts"),
    ("starrail", "崩坏：星穹铁道", "turn_based"),
    ("星穹铁道", "崩坏：星穹铁道", "turn_based"),
    ("hearthstone", "炉石传说", "turn_based"),
    ("slaythespire", "杀戮尖塔", "turn_based"),
    ("minecraft", "Minecraft", "sandbox_survival"),
    ("palworld", "幻兽帕鲁", "sandbox_survival"),
    ("terraria", "泰拉瑞亚", "sandbox_survival"),
    ("九梦仙域", "九梦仙域（页游）", "webgame_idle"),
    ("原始传奇", "原始传奇（页游）", "webgame_idle"),
    ("cs2", "Counter-Strike 2", "fps_tps"),
    ("valorant", "无畏契约", "fps_tps"),
    ("apex", "Apex Legends", "fps_tps"),
    ("steam.exe", "Steam 平台", "action_3d"),
    ("wegame.exe", "WeGame 平台", "arpg_diablo"),
)


def list_game_presets() -> list[dict[str, Any]]:
    """Return structured summaries of all built-in multi-genre game control presets."""
    out: list[dict[str, Any]] = []
    for key in sorted(PRESETS):
        sch = preset(key)
        out.append({
            "id": key,
            "name": sch.name,
            "game": sch.game,
            "move_kind": sch.move.kind,
            "camera": sch.move.camera if sch.move.kind == "wasd" else "top_down",
            "summary": sch.describe(),
            "errors": [c.message for c in sch.errors()],
        })
    return out


def format_game_presets_report() -> str:
    rows = list_game_presets()
    lines = [f"当前内置 {len(rows)} 套跨品类游戏操作方案（零键位冲突）："]
    for i, r in enumerate(rows, 1):
        lines.append(f"{i}. [{r['id']}] {r['summary']}")
    return "\n".join(lines)


def detect_running_games(windows: Sequence[tuple[int, str, str]]) -> list[dict[str, Any]]:
    """Identify running game or launcher windows and attach recommended preset + saved guide."""
    guides = read_guides()
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for hwnd, exe, title in windows:
        hay = f"{exe} {title}".casefold()
        for needle, label, rec_preset in _KNOWN_GAMES:
            if needle.casefold() in hay:
                key = (exe.casefold(), title[:40])
                if key in seen:
                    continue
                seen.add(key)
                gtext = guide_for(title or label, guides)
                found.append({
                    "hwnd": hwnd,
                    "exe": exe,
                    "title": title,
                    "game": label,
                    "recommended_preset": rec_preset,
                    "has_guide": bool(gtext),
                })
                break
    return found


def analyze_game_hud(frame: np.ndarray | None) -> dict[str, Any]:
    """Lightweight OpenCV game screen & HUD analyzer (loading, cutscene, HP/MP bar estimates)."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return {"state": "no_frame", "brightness": 0.0, "hp_ratio_est": None, "mp_ratio_est": None, "summary": "无可用游戏画面"}

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    if brightness < 14.0 and contrast < 16.0:
        state = "loading_or_black"
    elif brightness > 235.0 and contrast < 18.0:
        state = "white_transition"
    else:
        state = "active_screen"

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if frame.ndim == 3 else None
    hp_est: float | None = None
    mp_est: float | None = None

    if hsv is not None and h >= 60 and w >= 120:
        # Inspect classic HUD bands: top-left (RPG/3D) and bottom-center/left (ARPG/MOBA)
        top_left = hsv[0:int(h * 0.22), 0:int(w * 0.38)]
        bottom_band = hsv[int(h * 0.78):h, int(w * 0.12):int(w * 0.88)]

        def _color_ratio(roi: np.ndarray, lo1, hi1, lo2=None, hi2=None) -> float:
            if roi.size == 0:
                return 0.0
            m = cv2.inRange(roi, np.array(lo1, dtype=np.uint8), np.array(hi1, dtype=np.uint8))
            if lo2 is not None and hi2 is not None:
                m = cv2.bitwise_or(m, cv2.inRange(roi, np.array(lo2, dtype=np.uint8), np.array(hi2, dtype=np.uint8)))
            return float(np.count_nonzero(m)) / float(m.size)

        # Saturated red (HP) and saturated blue (MP/Shield)
        red_tl = _color_ratio(top_left, (0, 120, 90), (10, 255, 255), (168, 120, 90), (179, 255, 255))
        red_bt = _color_ratio(bottom_band, (0, 120, 90), (10, 255, 255), (168, 120, 90), (179, 255, 255))
        blue_tl = _color_ratio(top_left, (95, 110, 80), (135, 255, 255))
        blue_bt = _color_ratio(bottom_band, (95, 110, 80), (135, 255, 255))

        red_peak = max(red_tl, red_bt)
        blue_peak = max(blue_tl, blue_bt)
        if red_peak >= 0.004:
            hp_est = round(min(1.0, red_peak / 0.08), 2)
        if blue_peak >= 0.004:
            mp_est = round(min(1.0, blue_peak / 0.08), 2)

    # Detect letterboxing (cutscene black bars top & bottom)
    if state == "active_screen" and h >= 100:
        top_strip = float(np.mean(gray[:int(h * 0.08), :]))
        bot_strip = float(np.mean(gray[int(h * 0.92):, :]))
        mid_strip = float(np.mean(gray[int(h * 0.25):int(h * 0.75), :]))
        if top_strip < 12.0 and bot_strip < 12.0 and mid_strip > 30.0:
            state = "cutscene_letterbox"

    state_cn = {
        "loading_or_black": "黑屏/加载中（建议等待）",
        "white_transition": "白屏转场中（建议等待）",
        "cutscene_letterbox": "剧情过场动画（上下黑边）",
        "active_screen": "可交互游戏画面",
    }.get(state, state)

    parts = [f"画面状态：{state_cn}（亮度 {brightness:.0f}，对比度 {contrast:.0f}，分辨率 {w}×{h}）"]
    if hp_est is not None:
        parts.append(f"HUD 红区（血量估算）：约 {int(hp_est * 100)}%")
    if mp_est is not None:
        parts.append(f"HUD 蓝区（蓝量/能量估算）：约 {int(mp_est * 100)}%")
    return {
        "state": state,
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "width": w,
        "height": h,
        "hp_ratio_est": hp_est,
        "mp_ratio_est": mp_est,
        "summary": " ｜ ".join(parts),
    }
