"""Fast pure-OpenCV WoW 1.12 screen-state & visual combat context detector (<2.5 ms/frame).

Detects high-priority screen overlays and visual cues directly from BGR gameplay frames
(zero OCR dependency, works both in live CleanBot loops and offline review without lamps):
  1. Modal UI overlays that MUST suppress corridor obstacle steering:
     - `game_menu`: Centered ESC system menu with stacked crimson WoW buttons (click 返回游戏 / ESC)
     - `system_options`: Full-screen Interface / Video / Audio settings modal (click close X / ESC)
     - `world_map`: Full-screen parchment world map (press M / ESC)
     - `death_popup`: Center-top StaticPopup "释放灵魂" death confirmation dialog (click button)
     - `quest_dialog`: Left-side parchment NPC quest/gossip/reward dialog (wait / accept / complete)
     - `quest_log`: Left-side Quest Log panel (`任务日志`)
  2. Visual combat & HUD cues:
     - `red_error_text`: Center-top WoW UIErrorsFrame red warning text (e.g. 你距离太远 / 必须面对目标)
     - `target_kind`: Top-left target unit frame disposition (`hostile` / `neutral` / `friendly` / `none`)
     - `target_ring_xy` & `target_ring_rel_deg` & `target_melee_close` & `target_behind`:
       Ground red/yellow target selection circle position & melee-foot proximity
     - `player_dead_bar`: Top-left player HP bar empty (0 HP)
     - `minimap_occluded`: Minimap center covered by addon clock box (explains heading=None)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import cv2
import numpy as np


from .lamp_state import (
    detect_enemy_nameplates,
    detect_quest_markers,
    dim_hostile_bars,
    dim_neutral_bars,
)


UI_MODAL_LABELS_ZH: dict[str, str] = {
    "none": "正常3D画面",
    "game_menu": "系统主菜单",
    "system_options": "系统界面设置",
    "world_map": "世界地图",
    "death_popup": "角色死亡弹窗",
    "quest_dialog": "任务接交对话框",
    "quest_log": "任务日志面板",
}


@dataclass(frozen=True)
class ScreenContext:
    """Structured pure-OpenCV understanding of WoW UI overlays and visual combat cues."""

    ui_modal: str = "none"  # none | game_menu | system_options | world_map | death_popup | quest_dialog | quest_log
    ui_modal_zh: str = "正常3D画面"
    action_hint: str = ""
    click_xy: tuple[int, int] | None = None
    red_error_text: bool = False
    red_error_px: int = 0
    target_kind: str = "none"  # none | hostile | neutral | friendly
    target_hp_frac: float = 0.0
    target_ring_xy: tuple[int, int] | None = None
    target_ring_color: str = "none"  # none | red | yellow | green
    target_ring_rel_deg: float | None = None
    target_melee_close: bool = False
    target_behind: bool = False
    friendly_ring_close: bool = False
    near_quest_npc: bool = False
    near_attackable_mob: bool = False
    near_mob_rel_deg: float | None = None
    player_hp_empty: bool = False
    minimap_occluded: bool = False
    elapsed_ms: float = 0.0

    @property
    def blocks_navigation(self) -> bool:
        return self.ui_modal != "none"


_EMPTY_CTX = ScreenContext()


def _detect_wow_red_buttons(ri: np.ndarray, gi: np.ndarray, bi: np.ndarray) -> np.ndarray:
    """Boolean mask of classic WoW 1.12 crimson/dark-red UI button fills (excludes warm tan parchment)."""
    return (ri >= 66) & ((ri - gi) >= 44) & ((ri - bi) >= 44) & (gi <= 58) & (bi <= 58)


def _detect_minimap_clock_occlusion(img: np.ndarray) -> bool:
    """Detect when a dark addon clock box (e.g. '4:24 PM') sits directly over the minimap arrow."""
    h, w = img.shape[:2]
    scale = h / 960.0
    cx = int(round(w - 107.0 * scale))
    cy = int(round(113.0 * scale))
    rx = max(14, int(round(26 * scale)))
    ry = max(8, int(round(11 * scale)))
    x0, x1 = max(0, cx - rx), min(w, cx + rx)
    y0, y1 = max(0, cy - ry), min(h, cy + ry)
    patch = img[y0:y1, x0:x1]
    if patch.size == 0:
        return False
    bgr = patch.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    # Semi-translucent dark clock box + bright golden-yellow digits directly over minimap center
    dark_bg = float(((r < 96) & (g < 96) & (b < 96)).mean())
    yellow_digits = int(((r > 140) & (g > 110) & (b < 80) & ((np.minimum(r, g) - b) > 65)).sum())
    min_ypx = max(18, int(round(55 * scale * scale)))
    return dark_bg >= 0.48 and yellow_digits >= min_ypx


def _detect_target_ring(
    img: np.ndarray,
    *,
    target_kind: str,
) -> tuple[tuple[int, int] | None, str, float | None, bool, bool, bool]:
    """Locate glowing red (hostile), yellow (neutral), or green (friendly NPC) ground selection ring."""
    if target_kind not in ("hostile", "neutral", "friendly"):
        return None, "none", None, False, False, False
    h, w = img.shape[:2]
    y0, y1 = int(h * 0.40), int(h * 0.93)
    x0, x1 = int(w * 0.12), int(w * 0.88)
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return None, "none", None, False, False, False
    bgr = roi.astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]

    # Mask out bottom-right Quest Tracker / KTM and bottom tutorial [!][!] buttons
    rh, rw = roi.shape[:2]
    ui_excl = np.zeros((rh, rw), dtype=bool)
    ktm_y = max(0, int(h * 0.55) - y0)
    ktm_x = max(0, int(w * 0.62) - x0)
    ui_excl[ktm_y:, ktm_x:] = True
    # Tutorial [!] buttons sit at y in [0.80h, 0.88h], x in [0.45w, 0.66w]
    tut_y0, tut_y1 = max(0, int(h * 0.80) - y0), min(rh, int(h * 0.88) - y0)
    tut_x0, tut_x1 = max(0, int(w * 0.45) - x0), min(rw, int(w * 0.67) - x0)
    ui_excl[tut_y0:tut_y1, tut_x0:tut_x1] = True

    scale = w / 1280.0
    if target_kind == "friendly":
        grn_m = (
            (g > 135) & ((g - r) > 58) & ((g - b) > 58) & (~ui_excl)
        ).astype(np.uint8) * 255
        search_masks: tuple[tuple[str, np.ndarray], ...] = (("green", grn_m),)
    else:
        red_m = (
            (r > 165) & ((r - b) > 115) & ((r - g) > 55) & (b < 58) & (~ui_excl)
        ).astype(np.uint8) * 255
        yel_m = (
            (r > 175) & (g > 140) & (b < 55) & ((np.minimum(r, g) - b) > 110) & (np.abs(r - g) < 55) & (~ui_excl)
        ).astype(np.uint8) * 255
        search_masks = (("red", red_m), ("yellow", yel_m))

    best_score = 0.0
    best_out: tuple[tuple[int, int] | None, str, float | None, bool, bool, bool] = (
        None,
        "none",
        None,
        False,
        False,
        False,
    )

    for col_name, mask in search_masks:
        # Close curved ellipse segments into one component
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 11), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            area = int(cv2.countNonZero(mask[by : by + bh, bx : bx + bw]))
            min_w = max(10, int(round(34 * scale)))
            max_w = int(round(300 * scale))
            min_h = max(3, int(round(10 * scale)))
            max_h = int(round(150 * scale))
            if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
                continue
            aspect = bw / max(1.0, float(bh))
            max_aspect = 4.2 if col_name == "green" else 5.5
            if not (1.20 <= aspect <= max_aspect):
                continue
            min_px = max(16, int(round((220 if col_name == "green" else 115) * scale * scale)))
            if area < min_px:
                continue
            # A ground target ring is hollow/elliptical (not a solid rectangular UI panel)
            fill = area / max(1.0, float(bw * bh))
            if fill > 0.68:
                continue
            fcx = x0 + bx + bw // 2
            fcy = y0 + by + bh // 2
            # Score prefers red rings (active aggro/attack target), large close rings, near player
            score = float(area) * (1.5 if col_name == "red" else 1.0)
            if score > best_score:
                best_score = score
                rel_x = (fcx - w * 0.5) / (w * 0.5)
                rel_deg = round(max(-55.0, min(55.0, rel_x * 46.0)), 1)
                if col_name == "green":
                    # Large centered green ring right in front of player = face-to-face friendly NPC
                    friendly_close = (
                        abs(fcx - w * 0.5) <= w * 0.22
                        and (bw >= int(115 * scale) or (fcy >= int(h * 0.55) and bw >= int(85 * scale)))
                    )
                    best_out = ((fcx, fcy), col_name, rel_deg, False, False, friendly_close)
                else:
                    # Player avatar feet sit around (0.50w, 0.72h). Ring below 0.67h & close to center = melee range!
                    melee_close = (fcy >= int(h * 0.67) and abs(fcx - w * 0.5) <= w * 0.20) or (bw >= int(115 * scale))
                    behind = fcy >= int(h * 0.78) and abs(fcx - w * 0.5) <= w * 0.16
                    best_out = ((fcx, fcy), col_name, rel_deg, melee_close, behind, False)
    return best_out


def detect_screen_context(frame: np.ndarray | None) -> ScreenContext:
    """Detect modal WoW UI panels, death dialog, red error text, and visual target/combat cues."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return _EMPTY_CTX
    fh, fw = frame.shape[:2]
    if fw < 320 or fh < 240:
        return _EMPTY_CTX

    t0 = time.perf_counter()
    # Compact contiguous 320x240 working copy for <2 ms CPU budget (nearest resize is ~0.2 ms)
    if fw > 360:
        img = cv2.resize(frame, (320, max(180, int(round(fh * 320.0 / fw)))), interpolation=cv2.INTER_NEAREST)
    else:
        img = frame
    h, w = img.shape[:2]
    sx, sy = fw / float(w), fh / float(h)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    bgr = img.astype(np.int16)
    bi, gi, ri = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    red_btn = _detect_wow_red_buttons(ri, gi, bi)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- 1. Player HP bar & Target Unit Frame (top-left standard WoW 1.12 layout) ---
    # Check whether player unit frame portrait/bar region looks like WoW 4:3/16:9 standard HUD
    p_hp = bgr[int(h * 0.056) : int(h * 0.068), int(w * 0.088) : int(w * 0.188)]
    p_hp_green = float(((p_hp[:, :, 1] > 95) & ((p_hp[:, :, 1] - p_hp[:, :, 2]) > 35)).mean()) if p_hp.size else 0.0
    p_hp_dark = float((gray[int(h * 0.056) : int(h * 0.068), int(w * 0.088) : int(w * 0.188)] < 48).mean())
    player_hp_empty = p_hp_green < 0.04 and p_hp_dark >= 0.55

    tf_name = bgr[int(h * 0.032) : int(h * 0.055), int(w * 0.288) : int(w * 0.392)]
    tf_hp = bgr[int(h * 0.057) : int(h * 0.072), int(w * 0.288) : int(w * 0.392)]
    tf_hp_frac = (
        float(((tf_hp[:, :, 1] > 100) & ((tf_hp[:, :, 1] - tf_hp[:, :, 2]) > 40) & ((tf_hp[:, :, 1] - tf_hp[:, :, 0]) > 40)).mean())
        if tf_hp.size
        else 0.0
    )
    target_kind = "none"
    if tf_hp_frac >= 0.14 and tf_name.size:
        tf_yel = float(((tf_name[:, :, 2] > 105) & (tf_name[:, :, 1] > 90) & (tf_name[:, :, 0] < 48)).mean())
        tf_red = float(((tf_name[:, :, 2] > 105) & ((tf_name[:, :, 2] - tf_name[:, :, 1]) > 50) & ((tf_name[:, :, 2] - tf_name[:, :, 0]) > 50)).mean())
        tf_grn = float(((tf_name[:, :, 1] > 90) & ((tf_name[:, :, 1] - tf_name[:, :, 2]) > 40)).mean())
        if tf_red >= 0.25:
            target_kind = "hostile"
        elif tf_yel >= 0.28:
            target_kind = "neutral"
        elif tf_grn >= 0.25:
            target_kind = "friendly"

    # --- 2. Modal UI Overlay Detection (strict geometric + color signatures) ---
    ui_modal = "none"
    action_hint = ""
    click_xy: tuple[int, int] | None = None

    # 2a. ESC System Game Menu (6+ stacked identical-width centered crimson menu buttons)
    menu_col = red_btn[int(h * 0.28) : int(h * 0.75), int(w * 0.455) : int(w * 0.545)]
    menu_row_hits = menu_col.mean(axis=1) > 0.45
    bands: list[tuple[int, int]] = []
    b_start = -1
    for ridx, hit in enumerate(menu_row_hits):
        if hit and b_start < 0:
            b_start = ridx
        elif not hit and b_start >= 0:
            if ridx - b_start >= 2:
                bands.append((b_start, ridx))
            b_start = -1
    if b_start >= 0 and len(menu_row_hits) - b_start >= 2:
        bands.append((b_start, len(menu_row_hits)))
    if len(bands) >= 6:
        # Reject solid reddish-brown desert canyons/caves: true GameMenuFrame has a neutral dark-grey
        # dialog border directly flanking the crimson button column (low chroma, not red rock!).
        fl_l = bgr[int(h * 0.30) : int(h * 0.72), int(w * 0.405) : int(w * 0.440)]
        fl_r = bgr[int(h * 0.30) : int(h * 0.72), int(w * 0.560) : int(w * 0.595)]
        fl_ch_l = float((fl_l.max(axis=2) - fl_l.min(axis=2)).mean()) if fl_l.size else 99.0
        fl_ch_r = float((fl_r.max(axis=2) - fl_r.min(axis=2)).mean()) if fl_r.size else 99.0
        fl_dk = float((gray[int(h * 0.30) : int(h * 0.72), int(w * 0.405) : int(w * 0.440)] < 75).mean())
        if fl_ch_l <= 34.0 and fl_ch_r <= 34.0 and fl_dk >= 0.35:
            # Bottommost button in WoW 1.12 GameMenuFrame is always "返回游戏" (Return to Game)
            by0, by1 = bands[-1]
            cy_btn = int(round((int(h * 0.28) + (by0 + by1) * 0.5) * sy))
            cx_btn = int(round(fw * 0.5))
            ui_modal = "game_menu"
            action_hint = "系统主菜单已打开：点击「返回游戏」或按 ESC 退出，禁止输出移动方向"
            click_xy = (cx_btn, cy_btn)

    # 2b. Full-screen System Options (界面设置/视频设置) vs Full-screen / Windowed World Map (世界地图)
    parch = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 29)
        & (hsv[:, :, 1] >= 46)
        & (hsv[:, :, 1] <= 195)
        & (hsv[:, :, 2] >= 95)
        & (hsv[:, :, 2] <= 240)
    )
    center_parch = float(parch[int(h * 0.14) : int(h * 0.86), int(w * 0.18) : int(w * 0.82)].mean())
    if ui_modal == "none" and p_hp_green < 0.08:
        full_parch = float(parch[int(h * 0.14) : int(h * 0.86), int(w * 0.08) : int(w * 0.92)].mean())
        top_bar_dark = float((gray[int(h * 0.045) : int(h * 0.090), int(w * 0.06) : int(w * 0.84)] < 60).mean())
        top_bar_hi = float((gray[0 : int(h * 0.070), int(w * 0.06) : int(w * 0.94)] < 55).mean())
        side_dark = min(
            float((gray[int(h * 0.12) : int(h * 0.82), 0 : int(w * 0.08)] < 28).mean()),
            float((gray[int(h * 0.12) : int(h * 0.82), int(w * 0.92) : w] < 28).mean()),
        )
        # Full-screen modals completely cover WoW's bottom skill icon action bar (low luminance variance)
        bot_bar_std = float(gray[int(h * 0.945) : int(h * 0.992), int(w * 0.22) : int(w * 0.68)].std())
        opt_bot_red = float(red_btn[int(h * 0.955) : h, int(w * 0.72) : int(w * 0.97)].mean())
        body_v_mean = float(hsv[int(h * 0.16) : int(h * 0.84), int(w * 0.12) : int(w * 0.88), 2].mean())
        is_169_pillar_wmap = (
            side_dark >= 0.85
            and (top_bar_dark >= 0.35 or top_bar_hi >= 0.55)
            and center_parch >= 0.35
            and bot_bar_std < 48.0
        )
        if is_169_pillar_wmap or (
            bot_bar_std < 38.0
            and (
                (full_parch >= 0.42 and top_bar_dark >= 0.58)
                or (center_parch >= 0.62 and top_bar_dark >= 0.42)
            )
        ):
            if (not is_169_pillar_wmap) and (opt_bot_red >= 0.04 or body_v_mean < 133.0):
                ui_modal = "system_options"
                action_hint = "系统界面设置页已打开：点击右上角关闭 / 「取消」或按 ESC 退出，禁止输出方向"
                click_xy = (int(round(fw * 0.965)), int(round(fh * 0.045)))
            else:
                ui_modal = "world_map"
                action_hint = "世界地图已打开：按 M 键关闭地图，禁止输出避障方向"
                click_xy = (int(round(fw * 0.955)), int(round(fh * 0.055)))

    # 2b-ii. Centered Windowed / Borderless Large World Map (Turtle WoW / Leatrix Maps / Classic)
    #        Distinguished cleanly from Barrens/Westfall sand by strict center-vs-margin parchment
    #        contrast PLUS either a dark top title bar OR dual razor-sharp vertical window borders.
    if ui_modal == "none":
        win_p = float(parch[int(h * 0.14) : int(h * 0.72), int(w * 0.24) : int(w * 0.76)].mean())
        out_p = 0.5 * (
            float(parch[int(h * 0.14) : int(h * 0.72), 0 : int(w * 0.16)].mean())
            + float(parch[int(h * 0.14) : int(h * 0.72), int(w * 0.84) : w].mean())
        )
        win_top_dk = float((gray[int(h * 0.03) : int(h * 0.10), int(w * 0.18) : int(w * 0.82)] < 60).mean())
        win_title_dk = float((gray[int(h * 0.05) : int(h * 0.13), int(w * 0.24) : int(w * 0.76)] < 55).mean())
        is_titled_win_wmap = (
            win_p >= 0.44 and out_p <= 0.16 and (win_p - out_p) >= 0.34 and win_top_dk >= 0.35 and win_title_dk >= 0.20
        )
        is_borderless_wmap = False
        if not is_titled_win_wmap:
            l_pblk = float((gray[int(h * 0.15) : int(h * 0.85), 0 : int(w * 0.06)] < 18).mean())
            r_pblk = float((gray[int(h * 0.15) : int(h * 0.85), int(w * 0.94) : w] < 18).mean())
            b_bar_std = float(gray[int(h * 0.945) : int(h * 0.992), int(w * 0.22) : int(w * 0.68)].std())
            wp_big = float(parch[int(h * 0.14) : int(h * 0.80), int(w * 0.20) : int(w * 0.80)].mean())
            edge_p = 0.5 * (
                float(parch[int(h * 0.14) : int(h * 0.80), 0 : int(w * 0.07)].mean())
                + float(parch[int(h * 0.14) : int(h * 0.80), int(w * 0.93) : w].mean())
            )
            # Reject 4:3-inside-16:9 black video pillarboxes (`min(l_pblk,r_pblk)>=0.60` with active bottom bar)
            if (
                min(l_pblk, r_pblk) < 0.60
                and b_bar_std < 46.0
                and wp_big >= 0.34
                and edge_p <= 0.28
                and (wp_big - edge_p) >= 0.28
            ):
                gx = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
                by0, by1 = int(h * 0.14), int(h * 0.80)
                l_vcol = float((gx[by0:by1, int(w * 0.04) : int(w * 0.24)] > 55).mean(axis=0).max())
                r_vcol = float((gx[by0:by1, int(w * 0.76) : int(w * 0.96)] > 55).mean(axis=0).max())
                if l_vcol >= 0.78 and r_vcol >= 0.78:
                    is_borderless_wmap = True
        if is_titled_win_wmap or is_borderless_wmap:
            ui_modal = "world_map"
            action_hint = "窗口化世界地图已打开：按 M 键关闭地图，禁止输出避障方向"
            click_xy = (int(round(fw * 0.77)), int(round(fh * 0.085)))

    # 2c. Death Confirmation StaticPopup ("你死亡了。要释放灵魂到最近的墓地吗？" + centered crimson button)
    if ui_modal == "none":
        pop_btn = red_btn[int(h * 0.218) : int(h * 0.256), int(w * 0.445) : int(w * 0.555)]
        pop_box_gray = gray[int(h * 0.170) : int(h * 0.278), int(w * 0.355) : int(w * 0.645)]
        pop_btn_frac = float(pop_btn.mean()) if pop_btn.size else 0.0
        pop_dark_frac = float((pop_box_gray < 55).mean()) if pop_box_gray.size else 0.0
        pop_txt_roi = gray[int(h * 0.182) : int(h * 0.228), int(w * 0.37) : int(w * 0.63)]
        pop_white_px = int((pop_txt_roi > 165).sum())
        if pop_btn_frac >= 0.28 and pop_dark_frac >= 0.60 and pop_white_px >= 6:
            flank_l_bgr = bgr[int(h * 0.220) : int(h * 0.256), int(w * 0.38) : int(w * 0.44)]
            flank_r_bgr = bgr[int(h * 0.220) : int(h * 0.256), int(w * 0.56) : int(w * 0.62)]
            flank_l = float((gray[int(h * 0.220) : int(h * 0.256), int(w * 0.38) : int(w * 0.44)] < 60).mean())
            flank_r = float((gray[int(h * 0.220) : int(h * 0.256), int(w * 0.56) : int(w * 0.62)] < 60).mean())
            ch_l = float((flank_l_bgr.max(axis=2) - flank_l_bgr.min(axis=2)).mean()) if flank_l_bgr.size else 99.0
            ch_r = float((flank_r_bgr.max(axis=2) - flank_r_bgr.min(axis=2)).mean()) if flank_r_bgr.size else 99.0
            if flank_l >= 0.65 and flank_r >= 0.65 and ch_l <= 30.0 and ch_r <= 30.0:
                ui_modal = "death_popup"
                action_hint = "角色已死亡：点击中央「释放灵魂」按钮，禁止寻路转向"
                click_xy = (int(round(fw * 0.50)), int(round(fh * 0.235)))

    # 2d. Left-side Quest/Gossip Dialog or Quest Log Panel
    if ui_modal == "none":
        parch_l = (
            (hsv[:, :, 0] >= 10)
            & (hsv[:, :, 0] <= 28)
            & (hsv[:, :, 1] >= 48)
            & (hsv[:, :, 1] <= 190)
            & (hsv[:, :, 2] >= 110)
            & (hsv[:, :, 2] <= 240)
        )
        left_top_p = float(parch_l[int(h * 0.18) : int(h * 0.44), int(w * 0.02) : int(w * 0.26)].mean())
        left_bot_p = float(parch_l[int(h * 0.44) : int(h * 0.64), int(w * 0.02) : int(w * 0.26)].mean())
        dlg_btn_frac = float(red_btn[int(h * 0.58) : int(h * 0.82), int(w * 0.015) : int(w * 0.44)].mean())
        # Dark-ink text/border pixels inside the left parchment panel separate real UI dialogs
        # (~0.25-0.35) cleanly from warm Barrens/Westfall desert sand (~0.00-0.02)!
        left_ink = float((gray[int(h * 0.18) : int(h * 0.60), int(w * 0.015) : int(w * 0.22)] < 82).mean())
        left_r_border = float((gray[int(h * 0.18) : int(h * 0.64), int(w * 0.25) : int(w * 0.30)] < 72).mean())
        std_quest_dlg = (
            left_top_p >= 0.45
            and left_bot_p >= 0.55
            and left_ink >= 0.07
            and (0.5 * (left_top_p + left_bot_p) >= center_parch + 0.10 or left_ink >= 0.15)
            and (
                dlg_btn_frac >= 0.012
                or (left_bot_p >= 0.64 and left_ink >= 0.15 and center_parch <= 0.25 and left_r_border >= 0.22)
            )
        )
        # 16:9 small-UI narrow left quest dialog (e.g. 1280x720 with UI scale 0.65-0.85)
        narrow_p = float(parch_l[int(h * 0.13) : int(h * 0.52), int(w * 0.005) : int(w * 0.175)].mean())
        narrow_ink = float((gray[int(h * 0.16) : int(h * 0.50), int(w * 0.01) : int(w * 0.17)] < 78).mean())
        narrow_btn = float(red_btn[int(h * 0.48) : int(h * 0.62), int(w * 0.005) : int(w * 0.24)].mean())
        narrow_border = float((gray[int(h * 0.14) : int(h * 0.52), int(w * 0.17) : int(w * 0.21)] < 68).mean())
        narrow_quest_dlg = (
            narrow_p >= 0.48
            and narrow_ink >= 0.14
            and center_parch <= 0.22
            and (narrow_btn >= 0.010 or narrow_border >= 0.35)
        )
        if std_quest_dlg or narrow_quest_dlg:
            ui_modal = "quest_dialog"
            action_hint = "任务/NPC 对话框已打开：停步等待接取或完成任务，禁止移动转向"
            click_xy = (int(round(fw * 0.065)), int(round(fh * (0.68 if std_quest_dlg else 0.55))))
        else:
            # 4:3 stacked quest log (dark top list + parchment bottom) OR 16:9 two-column quest log
            # (dark left list + warm inked parchment right description column)
            is_stacked_qlog = False
            if left_bot_p >= 0.68 and left_top_p < 0.35:
                ql_top_dark = float((gray[int(h * 0.19) : int(h * 0.39), int(w * 0.025) : int(w * 0.40)] < 52).mean())
                is_stacked_qlog = ql_top_dark >= 0.50
            ql_l_dk = float((gray[int(h * 0.16) : int(h * 0.66), int(w * 0.02) : int(w * 0.22)] < 58).mean())
            ql_r_p = float(parch_l[int(h * 0.16) : int(h * 0.66), int(w * 0.24) : int(w * 0.46)].mean())
            ql_r_ink = float((gray[int(h * 0.18) : int(h * 0.62), int(w * 0.25) : int(w * 0.45)] < 78).mean())
            is_twocol_qlog = ql_l_dk >= 0.65 and ql_r_p >= 0.45 and ql_r_ink >= 0.08 and center_parch <= 0.40
            if is_stacked_qlog or is_twocol_qlog:
                ui_modal = "quest_log"
                action_hint = "任务日志面板已打开：正在查看/接交任务，等待完成后再移动"
                click_xy = (int(round(fw * 0.435)), int(round(fh * 0.125)))

    # --- 3. Center-Top Red WoW UIErrorsFrame Text on FULL-RES crop (<0.15 ms, preserves thin 1px Chinese strokes!) ---
    red_err_px = 0
    red_error_text = False
    if ui_modal == "none":
        er_full = frame[int(fh * 0.13) : int(fh * 0.22), int(fw * 0.36) : int(fw * 0.64)].astype(np.int16)
        if er_full.size:
            er_m = (
                (er_full[:, :, 2] > 160)
                & ((er_full[:, :, 2] - er_full[:, :, 1]) > 96)
                & ((er_full[:, :, 2] - er_full[:, :, 0]) > 96)
                & (er_full[:, :, 0] < 58)
            ).astype(np.uint8)
            red_err_px = int(er_m.sum())
            min_er_px = max(35, int(round(85 * (fw / 1280.0) * (fh / 960.0))))
            if red_err_px >= min_er_px:
                ys, xs = np.nonzero(er_m)
                bw = int(xs.max() - xs.min() + 1)
                bh = int(ys.max() - ys.min() + 1)
                density = red_err_px / max(1.0, float(bw * bh))
                if bw >= int(fw * 0.035) and 6 <= bh <= int(fh * 0.085) and density <= 0.38:
                    red_error_text = True

    # --- 4. Ground Target Ring, Close-Up NPC/Melee Readiness & Minimap Clock Occlusion ---
    ring_xy: tuple[int, int] | None = None
    ring_col = "none"
    ring_rel: float | None = None
    melee_close = False
    behind = False
    friendly_ring_close = False
    near_quest_npc = False
    near_attackable_mob = False
    near_mob_rel_deg: float | None = None
    if ui_modal == "none":
        r_xy, ring_col, ring_rel, melee_close, behind, friendly_ring_close = _detect_target_ring(
            img, target_kind=target_kind
        )
        if r_xy is not None:
            ring_xy = (int(round(r_xy[0] * sx)), int(round(r_xy[1] * sy)))

        # 4a. Face-to-face friendly NPC (giant green ground ring) or giant centered gold '?'/'!' quest icon
        if friendly_ring_close:
            near_quest_npc = True
            if not action_hint:
                action_hint = "已贴近友方/任务 NPC（绿色选定光圈在正前方），无需转向，直接交互或等待对话"
        else:
            # 0.04ms 320x240 pre-gate: close-up gold '?'/'!' (bh>=6.5%h, |rel|<=14d -> x in [0.34w..0.66w], y>=0.07h)
            qy0, qy1 = int(h * 0.07), int(h * 0.54)
            qx0, qx1 = int(w * 0.34), int(w * 0.66)
            qh_roi = hsv[qy0:qy1, qx0:qx1]
            qr, qg, qb = ri[qy0:qy1, qx0:qx1], gi[qy0:qy1, qx0:qx1], bi[qy0:qy1, qx0:qx1]
            has_gold_cand = bool(
                qh_roi.size
                and int(
                    (
                        (qh_roi[:, :, 0] >= 20)
                        & (qh_roi[:, :, 0] <= 32)
                        & (qh_roi[:, :, 1] >= 135)
                        & (qh_roi[:, :, 2] >= 160)
                        & (qr >= 160)
                        & (qg >= 130)
                        & (qb <= 110)
                        & ((np.minimum(qr, qg) - qb) >= 75)
                    ).sum()
                )
                >= 8
            )
            qms = [m for m in detect_quest_markers(frame) if m.actionable] if has_gold_cand else []
            if qms:
                qm0 = qms[0]
                qm_rel = (qm0.cx - fw * 0.5) / max(1.0, fw * 0.5) * 46.0
                if qm0.bh >= int(fh * 0.065) and abs(qm_rel) <= 14.0:
                    near_quest_npc = True
                    click_xy = (qm0.click_x, qm0.click_y)
                    if not action_hint:
                        action_hint = "已贴近可接/可交任务 NPC，无需移动，直接右键交互或等待接交任务"

        # 4b. Close-up melee mob readiness (ground red/yellow ring OR close-up bright/dimmed enemy nameplate)
        if melee_close or behind:
            near_attackable_mob = True
            near_mob_rel_deg = ring_rel
            if not action_hint:
                action_hint = (
                    "敌方目标已在脚下/背后：停止前进，原地转身面向目标攻击"
                    if behind
                    else "敌方目标已进入近战范围：停止前进，直接面向攻击"
                )
        elif not near_quest_npc:
            # 0.08ms 320x240 contiguous horizontal-run pre-gate: a close-up bar (bw>=9.2%w >= 29px)
            # forms a solid >=16px horizontal span on 320x240 (scattered grass/dirt fails morph open).
            py0, py1 = int(h * 0.18), int(h * 0.56)
            px0, px1 = int(w * 0.20), int(w * 0.80)
            pr, pg, pb = ri[py0:py1, px0:px1], gi[py0:py1, px0:px1], bi[py0:py1, px0:px1]
            cand_bar = (
                ((pr >= 85) & ((pr - pg) >= 52) & ((pr - pb) >= 52) & (pb <= 75))
                | (
                    (pr >= 80)
                    & (pg >= 74)
                    & (pb <= 52)
                    & (np.abs(pr - pg) <= 32)
                    & ((np.minimum(pr, pg) - pb) >= 50)
                )
            ).astype(np.uint8)
            bar_runs = cv2.morphologyEx(cand_bar, cv2.MORPH_OPEN, np.ones((1, 16), np.uint8))
            has_bar_cand = bool(cv2.countNonZero(bar_runs) >= 16)
            if has_bar_cand:
                bright_plates = detect_enemy_nameplates(frame)
                dim_h = dim_hostile_bars(frame, bright_plates)
                dim_n = dim_neutral_bars(frame, bright_plates + dim_h)
                all_plates = bright_plates + dim_h + dim_n
                best_plate_dist = 1e9
                for pcx, pcy, pbw, _pbh in all_plates:
                    # Close-up mob right in front of the player puts its fixed-width bar in the front melee band
                    if (
                        pbw >= int(fw * 0.092)
                        and int(fh * 0.20) <= pcy <= int(fh * 0.54)
                        and abs(pcx - fw * 0.5) <= fw * 0.20
                    ):
                        d_center = abs(pcx - fw * 0.5) + abs(pcy - fh * 0.36) * 0.5
                        if d_center < best_plate_dist:
                            best_plate_dist = d_center
                            near_attackable_mob = True
                            near_mob_rel_deg = round(
                                max(-48.0, min(48.0, (pcx - fw * 0.5) / max(1.0, fw * 0.5) * 44.0)), 1
                            )
                if near_attackable_mob and not action_hint:
                    action_hint = "正前方近战距离内有可攻击目标（含未选中淡化血条），可直接选定攻击，无需绕行"

    mm_occluded = False
    if ui_modal in ("none", "quest_dialog", "quest_log", "death_popup"):
        mm_occluded = _detect_minimap_clock_occlusion(frame)

    elapsed = (time.perf_counter() - t0) * 1000.0
    return ScreenContext(
        ui_modal=ui_modal,
        ui_modal_zh=UI_MODAL_LABELS_ZH.get(ui_modal, ui_modal),
        action_hint=action_hint,
        click_xy=click_xy,
        red_error_text=red_error_text,
        red_error_px=red_err_px,
        target_kind=target_kind,
        target_hp_frac=round(tf_hp_frac, 3),
        target_ring_xy=ring_xy,
        target_ring_color=ring_col,
        target_ring_rel_deg=ring_rel,
        target_melee_close=melee_close,
        target_behind=behind,
        friendly_ring_close=friendly_ring_close,
        near_quest_npc=near_quest_npc,
        near_attackable_mob=near_attackable_mob,
        near_mob_rel_deg=near_mob_rel_deg,
        player_hp_empty=player_hp_empty,
        minimap_occluded=mm_occluded,
        elapsed_ms=round(elapsed, 2),
    )
