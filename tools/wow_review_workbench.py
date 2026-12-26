"""Lightweight lazy-loading local web workbench for reviewing WoW 1.12 visual & decision replay.

Design goals:
- Zero bulk image payloads: list endpoint is paginated JSON-only metadata; images, OpenCV
  9-sector overlays, and minimap heading magnifiers are rendered strictly on demand per item.
- Shows for every real frame: original screenshot, before-vs-after vision judgments
  (minimap heading, OpenCV corridor scan, indoor SLAM, nameplates/markers), nearby VLM scout,
  historical commands from logs/wow-bot.jsonl, and live single-frame dry-run commands from the
  updated CleanBot.
- Persists user review verdicts & comments atomically to logs/wow-review-feedback.json so the
  AI assistant can read and act directly on every `fix` item.

Usage:
    .venv/Scripts/python -X utf8 tools/wow_review_workbench.py --port 8778
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
import glob
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.experience_coach import WoWLLMCoach
from visor.games.wow_classic.indoor_slam import extract_indoor_minimap
from visor.games.wow_classic.lamp_state import (
    QUEST_MARKER_LABELS_ZH,
    decode_lamp_frame,
    detect_enemy_nameplates,
    detect_minimap_pivot,
    detect_quest_markers,
    dim_hostile_bars,
    dim_neutral_bars,
    read_minimap_facing,
    read_minimap_objective_bearing,
)
from visor.games.wow_classic.minimap_nav import OutdoorMinimapNavigator
from visor.games.wow_classic.nav_graph import NavGraph
from visor.games.wow_classic.screen_state import ScreenContext, detect_screen_context
from visor.games.wow_classic.visual_depth import AsyncDepth3DEngine, DEFAULT_DEPTH_MODEL_PATH
from visor.games.wow_classic.visual_fusion import fuse_visual_corridor
from visor.games.wow_classic.visual_obstacle import (
    CUE_LABELS_ZH,
    _BH,
    _H,
    _SECTOR_EDGES,
    _W,
    _Y_END,
    _Y_OFF,
    VisualCorridorScan,
    scan_forward_corridor,
)

_WORKBENCH_DEPTH_LOCK = threading.Lock()
_WORKBENCH_DEPTH_ENGINE: AsyncDepth3DEngine | None = None
_WORKBENCH_DEPTH_INIT = False
_WORKBENCH_MM_NAV = OutdoorMinimapNavigator()


def _scan_corridor_multimodal(
    img: np.ndarray,
    *,
    desired_rel_deg: float = 0.0,
    prefer_side: int = 0,
    heading_deg: float | None = None,
) -> VisualCorridorScan:
    """Run OpenCV + Outdoor Minimap + local ONNX Depth Anything V2 multimodal fusion (lazy-loaded)."""
    global _WORKBENCH_DEPTH_ENGINE, _WORKBENCH_DEPTH_INIT
    cv_scan = scan_forward_corridor(img, desired_rel_deg=desired_rel_deg, prefer_side=prefer_side)
    if not cv_scan.valid:
        return cv_scan
    with _WORKBENCH_DEPTH_LOCK:
        _WORKBENCH_MM_NAV.reset_temporal()
        mm_scan = _WORKBENCH_MM_NAV.scan(
            img,
            cur_heading_deg=heading_deg,
            goal_bearing_deg=heading_deg,
        )
        if not _WORKBENCH_DEPTH_INIT:
            _WORKBENCH_DEPTH_INIT = True
            mpath = REPO_ROOT / DEFAULT_DEPTH_MODEL_PATH
            if mpath.is_file():
                eng = AsyncDepth3DEngine(model_path=mpath, enabled=True)
                if eng.available:
                    _WORKBENCH_DEPTH_ENGINE = eng
        eng_cur = _WORKBENCH_DEPTH_ENGINE
    d_scan = None
    if eng_cur is not None and eng_cur.available:
        with _WORKBENCH_DEPTH_LOCK:
            d_scan = eng_cur.analyze_frame(img, heading_deg=heading_deg)
    return fuse_visual_corridor(
        cv_scan,
        depth=d_scan,
        minimap=mm_scan,
        desired_rel_deg=desired_rel_deg,
        prefer_side=prefer_side,
    )

DEFAULT_FEEDBACK_PATH = REPO_ROOT / "logs" / "wow-review-feedback.json"
DEFAULT_SIG_CACHE_PATH = REPO_ROOT / "logs" / ".wow-review-dedup-cache.npz"
DEFAULT_HTML_PATH = REPO_ROOT / "web" / "wow_review.html"

H45_BLOCKED_REL = [
    ("logs/wow-chapel-bypass-0.png", "H45阻挡对照 · 教堂围栏(应左绕)"),
    ("logs/wow-chapel-bypass-1.png", "H45阻挡对照 · 铁栏死胡同"),
    ("logs/wow-chapel-bypass-2.png", "H45阻挡对照 · 门柱(应右绕)"),
    ("logs/wow-chapel-bypass-3.png", "H45阻挡对照 · 门柱左挡(应右绕)"),
    ("logs/wow-chapel-front-01-before.png", "H45阻挡对照 · 教堂前障"),
    ("logs/wow-chapel-next-03.png", "H45阻挡对照 · 马车/木头(应右绕)"),
    ("logs/wow-chapel-next-09.png", "H45阻挡对照 · 陡峭土壁"),
    ("logs/wow-turnin-shots/20261206-225319/road-01-30.62-66.52.jpg", "H45阻挡对照 · 树干挡路"),
    ("logs/wow-turnin-shots/20261206-223832/road-01-30.09-66.54.jpg", "H45阻挡对照 · 教堂墙体"),
    ("logs/wow-turnin-shots/20261206-225918/road-01-30.38-66.45.jpg", "H45阻挡对照 · 教堂转角(应左绕)"),
]
H45_CLEAR_REL = [
    ("logs/wow-chapel-door-0.png", "H45畅通对照 · 教堂门口"),
    ("logs/wow-chapel-leg-02.png", "H45畅通对照 · 道路畅通"),
    ("logs/wow-chapel-leg-04.png", "H45畅通对照 · 草坡畅通"),
    ("logs/wow-zombie-loop-050.png", "H45畅通对照 · 练级开阔草地"),
    ("logs/wow-zombie-loop-100.png", "H45畅通对照 · 练级野区"),
    ("logs/wow-turnin-shots/20261206-230536/walk-01-31.55-66.18.jpg", "H45畅通对照 · 教堂门洞"),
]


def _ang_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(((float(b) - float(a) + 180.0) % 360.0) - 180.0, 1)


def _format_cmd_human(cmd: dict[str, Any]) -> str:
    op = str(cmd.get("op") or "")
    key = cmd.get("key")
    hold_ms = cmd.get("hold_ms")
    if op == "key_down":
        return f"按住 {key}"
    if op == "key_up":
        return f"松开 {key}"
    if op == "key_tap":
        ms = f" {hold_ms}ms" if hold_ms else ""
        return f"点按 {key}{ms}"
    if op == "mouse_move":
        return f"移动鼠标 ({cmd.get('x')}, {cmd.get('y')})"
    if op == "mouse_click":
        btn = "右键" if cmd.get("button") == "right" else "左键"
        return f"{btn}点击 ({cmd.get('x')}, {cmd.get('y')})"
    return json.dumps(cmd, ensure_ascii=False)


def _cmd_to_dict(c: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"op": c.op}
    if getattr(c, "key", None) is not None:
        d["key"] = c.key
    if getattr(c, "hold_ms", None) is not None:
        d["hold_ms"] = c.hold_ms
    if getattr(c, "button", None) is not None and c.op == "mouse_click":
        d["button"] = c.button
    if getattr(c, "x", None) is not None:
        d["x"] = c.x
    if getattr(c, "y", None) is not None:
        d["y"] = c.y
    return d


def _dry_run_single_frame(
    img: np.ndarray,
    log_rec: dict[str, Any] | None,
    new_heading: float | None,
) -> dict[str, Any]:
    """Run an isolated single-frame CleanBot decision (zero external I/O, zero real inputs)."""
    snap = decode_lamp_frame(img)
    if snap is None:
        return {
            "available": False,
            "note": "该图不含 VisorField 状态灯条（对照组/局部小地图），仅展示视觉检测结果。",
        }
    hist_state = str((log_rec or {}).get("state") or "")
    run_mode = "quest" if hist_state.startswith(("QUEST_", "NPC_", "TURNIN", "PICKUP")) else "walk"
    bot = CleanBot(
        NavGraph(),
        mode=run_mode,
        vision_first=True,
        coach=WoWLLMCoach(api_key="", base_url="", backlog_path=None),
    )
    bot.setup_done = True
    now = 100.0
    if log_rec:
        diag = log_rec.get("diag") or {}
        gates = diag.get("gates") or {}
        bot.w_held = bool(log_rec.get("w_held", False))
        bot.recent_speed_yps = float(diag.get("spd") or 0.0)
        bot.visual_block_streak = int(gates.get("block_streak") or 0)
        if new_heading is not None:
            bot.est_heading = new_heading
            bot.est_heading_at = now
            bot.last_minimap_raw = new_heading
            bot.last_minimap_raw_at = now
        det = diag.get("detour")
        if isinstance(det, dict) and det.get("hdg") is not None and (det.get("rem_s") or 0) > 0:
            bot.vision_detour_heading = float(det["hdg"])
            bot.vision_detour_until = now + float(det["rem_s"])
            bot.vision_detour_reason = str(det.get("reason") or "历史绕障")
        # Prevent single-frame dry run from triggering a fresh cold-start TAB scan when not in SCAN
        if hist_state not in ("SCAN", "ENGAGE"):
            bot.last_acquire_at = now
    try:
        res = bot.step(snap, img, now=now)
        cmds_raw = [_cmd_to_dict(c) for c in res.commands]
        return {
            "available": True,
            "state": res.state,
            "reason": res.reason,
            "cmds": cmds_raw,
            "cmds_human": [_format_cmd_human(c) for c in cmds_raw],
            "w_held_after": bool(bot.w_held),
            "note": f"单帧独立试跑（{run_mode}+vision_first，已注入 w_held/速度/绕障上下文，无真实按键输出）",
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"available": False, "note": f"单帧试跑异常: {exc}"}


def _load_session8_logs(repo_root: Path) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    steps: dict[int, dict[str, Any]] = {}
    vlm_by_step: dict[int, dict[str, Any]] = {}
    log_path = repo_root / "logs" / "wow-bot.jsonl"
    if not log_path.is_file():
        return steps, vlm_by_step
    with log_path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if "204825" not in str(rec.get("run_id") or ""):
                continue
            ev = rec.get("event")
            sid = rec.get("step_id")
            if sid is None:
                continue
            if ev == "step":
                steps[int(sid)] = rec
            elif ev == "vlm_scout":
                vlm_by_step[int(sid)] = rec
    return steps, vlm_by_step


def _render_overlay_image(
    img: np.ndarray,
    scan: VisualCorridorScan,
    markers: list[Any],
    plates: list[Any],
    sctx: ScreenContext | None = None,
) -> np.ndarray:
    """Draw OpenCV UI modal / combat / 4-type quest markers / 9-sector corridor & backstep overlays."""
    vis = img.copy()
    h, w = vis.shape[:2]

    # 1. Modal UI overlay takes top priority: never draw bogus corridor steering arrows over menus/dialogs/maps!
    if sctx is not None and sctx.ui_modal != "none":
        modal_map = {
            "game_menu": ("OPENCV UI: GAME MENU -> CLICK RETURN / ESC", (190, 95, 245)),
            "system_options": ("OPENCV UI: SYSTEM OPTIONS -> CLOSE X / ESC", (190, 95, 245)),
            "world_map": ("OPENCV UI: WORLD MAP -> PRESS M TO CLOSE", (70, 175, 245)),
            "death_popup": ("OPENCV UI: DEAD -> CLICK RELEASE SPIRIT", (65, 70, 245)),
            "quest_dialog": ("OPENCV UI: QUEST DIALOG -> WAIT / ACCEPT", (70, 210, 145)),
            "quest_log": ("OPENCV UI: QUEST LOG -> WAIT / CLOSE", (70, 210, 145)),
        }
        badge_txt, badge_col = modal_map.get(sctx.ui_modal, (f"OPENCV UI: {sctx.ui_modal.upper()}", (180, 120, 240)))
        bx0, by0 = int(w * 0.28), int(h * 0.012)
        bx1, by1 = int(w * 0.80), int(h * 0.056)
        b_sub = vis[by0:by1, bx0:bx1]
        cv2.addWeighted(np.full_like(b_sub, (16, 20, 28)), 0.82, b_sub, 0.18, 0.0, b_sub)
        cv2.rectangle(vis, (bx0, by0), (bx1, by1), badge_col, 2)
        cv2.putText(
            vis, badge_txt, (bx0 + 10, by1 - max(6, (by1 - by0) // 4)),
            cv2.FONT_HERSHEY_SIMPLEX, max(0.46, w / 2300.0), (245, 248, 252), 1, cv2.LINE_AA,
        )
        if sctx.click_xy is not None:
            cx, cy = sctx.click_xy
            cv2.circle(vis, (cx, cy), max(12, w // 64), badge_col, 3, cv2.LINE_AA)
            cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, max(16, w // 50), 2, cv2.LINE_AA)
        return vis

    # 2. Check for higher-priority 3D directives (close quest NPC, melee/behind target, side gold quest marker)
    actionable_qms = [m for m in markers if getattr(m, "actionable", True)]
    close_quest_npc = None
    side_quest_rel: float | None = None
    if actionable_qms:
        qm0 = actionable_qms[0]
        qm_rel = max(-52.0, min(52.0, (qm0.cx - w * 0.5) / max(1.0, w * 0.5) * 46.0))
        if qm0.bh >= int(h * 0.065) and abs(qm_rel) <= 14.0:
            close_quest_npc = qm0
        elif abs(qm_rel) >= 18.0:
            side_quest_rel = qm_rel

    if scan.valid:
        bar_y0 = int(h * 0.67)
        bar_y1 = int(h * 0.72)
        cues = scan.sector_cues if len(scan.sector_cues) == 9 else ("OPEN",) * 9
        font_s = max(0.45, w / 2200.0)
        cue_fs = max(0.36, w / 2900.0)
        for si in range(9):
            x0 = int(round(int(_SECTOR_EDGES[si]) / _W * w))
            x1 = int(round(int(_SECTOR_EDGES[si + 1]) / _W * w))
            risk = float(scan.sector_risks[si])
            if risk >= 0.72:
                col = (52, 58, 220)  # red (BGR)
            elif risk >= 0.55:
                col = (46, 178, 232)  # amber
            else:
                col = (72, 184, 88)  # green
            sub = vis[bar_y0:bar_y1, x0:x1]
            overlay = np.full_like(sub, col)
            cv2.addWeighted(overlay, 0.58, sub, 0.42, 0.0, sub)
            border_col = (245, 225, 80) if si == 4 else (20, 24, 30)
            border_thk = 3 if si == 4 else 2
            cv2.rectangle(vis, (x0, bar_y0), (x1, bar_y1), border_col, border_thk)
            label = f"{risk:.2f}"
            cv2.putText(
                vis,
                label,
                (x0 + max(4, (x1 - x0) // 6), bar_y0 + (bar_y1 - bar_y0) * 2 // 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_s,
                (250, 250, 250),
                2,
                cv2.LINE_AA,
            )
            cue_tag = cues[si]
            if cue_tag != "OPEN" or si == 4:
                tag_txt = f"MID:{cue_tag}" if si == 4 else cue_tag
                ty = max(18, bar_y0 - 6)
                cv2.putText(vis, tag_txt, (x0 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, cue_fs, (12, 16, 22), 3, cv2.LINE_AA)
                tcol = (110, 240, 255) if si == 4 else (235, 238, 245)
                cv2.putText(vis, tag_txt, (x0 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, cue_fs, tcol, 1, cv2.LINE_AA)

        # Crisp translucent top-center scene badge showing what OpenCV understood
        draw_steer = True
        steer_angle = scan.best_steer_deg
        arrow_col = (55, 110, 255) if scan.dead_end else (45, 224, 245)
        if close_quest_npc is not None:
            badge_txt = f"OPENCV: QUEST NPC [{close_quest_npc.kind.upper()}] -> STOP & INTERACT"
            badge_col = (55, 215, 250)
            draw_steer = False
        elif sctx is not None and sctx.friendly_ring_close:
            badge_txt = "OPENCV: FRIENDLY NPC FACE-TO-FACE -> STOP & INTERACT"
            badge_col = (72, 225, 120)
            draw_steer = False
        elif sctx is not None and sctx.target_behind:
            badge_txt = "OPENCV: MELEE TARGET AT FEET/BEHIND -> STOP W & FACE"
            badge_col = (60, 72, 240)
            draw_steer = False
        elif sctx is not None and (sctx.target_melee_close or sctx.near_attackable_mob):
            rel_t = float(
                sctx.target_ring_rel_deg
                if sctx.target_ring_rel_deg is not None
                else (sctx.near_mob_rel_deg or 0.0)
            )
            badge_txt = f"OPENCV: MELEE MOB IN RANGE -> STOP W & ATTACK ({rel_t:+.0f}d)"
            badge_col = (55, 130, 245)
            steer_angle = rel_t
            draw_steer = abs(rel_t) >= 12.0
            arrow_col = (55, 130, 245)
        elif sctx is not None and sctx.target_ring_rel_deg is not None and abs(sctx.target_ring_rel_deg) >= 12.0:
            badge_txt = f"OPENCV: TARGET LOCKED -> TURN {sctx.target_ring_rel_deg:+.0f}d TO ATTACK"
            badge_col = (55, 150, 245)
            steer_angle = float(sctx.target_ring_rel_deg)
            arrow_col = (55, 150, 245)
        elif side_quest_rel is not None:
            badge_txt = f"OPENCV: QUEST MARKER -> TURN {side_quest_rel:+.0f}d TO NPC"
            badge_col = (50, 215, 250)
            steer_angle = side_quest_rel
            arrow_col = (50, 215, 250)
        elif scan.need_backstep:
            badge_txt = f"OPENCV: WALL HUG -> BACKSTEP (S) + TURN {scan.best_steer_deg:+.0f}d"
            badge_col = (40, 150, 250)
            arrow_col = (40, 165, 250)
        elif scan.dead_end:
            badge_txt = f"OPENCV: DEAD-END [{scan.blocked_cue}] -> TURN {scan.best_steer_deg:+.0f}d | SKY:{'YES' if scan.sky_visible else 'NO'}"
            badge_col = (60, 72, 235)
        elif scan.center_blocked:
            badge_txt = f"OPENCV: BLOCKED [{scan.blocked_cue}] -> STEER {scan.best_steer_deg:+.0f}d | GAP:{scan.corridor_width}s"
            badge_col = (46, 175, 235)
        else:
            err_tag = " | RED-ERR" if (sctx is not None and sctx.red_error_text) else ""
            tgt_tag = f" | TGT:{sctx.target_kind.upper()}" if (sctx is not None and sctx.target_kind in ("hostile", "neutral")) else ""
            badge_txt = f"OPENCV: CLEAR (C={scan.center_risk:.2f}) | GAP:{scan.corridor_width}s{tgt_tag}{err_tag}"
            badge_col = (68, 195, 110)

        bx0, by0 = int(w * 0.30), int(h * 0.012)
        bx1, by1 = int(w * 0.79), int(h * 0.052)
        b_sub = vis[by0:by1, bx0:bx1]
        cv2.addWeighted(np.full_like(b_sub, (16, 20, 28)), 0.78, b_sub, 0.22, 0.0, b_sub)
        cv2.rectangle(vis, (bx0, by0), (bx1, by1), badge_col, 2)
        cv2.putText(
            vis, badge_txt, (bx0 + 10, by1 - max(6, (by1 - by0) // 4)),
            cv2.FONT_HERSHEY_SIMPLEX, max(0.44, w / 2420.0), (245, 248, 252), 1, cv2.LINE_AA,
        )

        # Compact legend directly below the 9-sector risk bar
        lx0 = int(round(int(_SECTOR_EDGES[0]) / _W * w))
        lx1 = int(round(int(_SECTOR_EDGES[9]) / _W * w))
        ly0, ly1 = bar_y1 + 3, min(h - 2, bar_y1 + int(h * 0.032))
        if ly1 > ly0 + 8:
            l_sub = vis[ly0:ly1, lx0:lx1]
            cv2.addWeighted(np.full_like(l_sub, (14, 18, 24)), 0.72, l_sub, 0.28, 0.0, l_sub)
            leg = "9-Sector Risk [0.00=Clear .. 1.00=Wall] | Yellow=Center | Arrow=Turn | Orange Down=Backstep(S)"
            cv2.putText(
                vis, leg, (lx0 + 8, ly1 - max(4, (ly1 - ly0) // 4)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.37, w / 2980.0), (205, 218, 232), 1, cv2.LINE_AA,
            )

        # Steering arrow (and backstep downward arrow when jammed against doorframe)
        ax0, ay0 = w // 2, bar_y0 - int(h * 0.028)
        if draw_steer:
            ang_rad = math.radians(steer_angle)
            length = int(h * 0.14)
            ax1 = int(round(ax0 + math.sin(ang_rad) * length))
            ay1 = int(round(ay0 - math.cos(ang_rad) * length))
            cv2.arrowedLine(
                vis, (ax0, ay0), (ax1, ay1), arrow_col, max(2, w // 320), cv2.LINE_AA, tipLength=0.28
            )
            if scan.need_backstep and side_quest_rel is None:
                cv2.arrowedLine(
                    vis, (ax0, ay0), (ax0, min(bar_y0 - 4, ay0 + int(h * 0.06))), (30, 140, 255), max(2, w // 320), cv2.LINE_AA, tipLength=0.45
                )

    # 3. Highlight red UIErrorsFrame text & ground target ring if detected
    if sctx is not None and sctx.red_error_text:
        rx0, ry0, rx1, ry1 = int(w * 0.36), int(h * 0.13), int(w * 0.64), int(h * 0.22)
        cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), (60, 70, 245), 2)
        cv2.putText(vis, "RED ERROR TEXT", (rx0 + 4, ry0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 90, 255), 2, cv2.LINE_AA)
    if sctx is not None and sctx.target_ring_xy is not None:
        tcx, tcy = sctx.target_ring_xy
        if sctx.target_ring_color == "green":
            rcol = (75, 230, 115)
            tlbl = "FRIENDLY NPC" if sctx.friendly_ring_close else "FRIENDLY"
        else:
            rcol = (60, 80, 255) if sctx.target_ring_color == "red" else (55, 215, 250)
            tlbl = "TARGET BEHIND" if sctx.target_behind else ("MELEE TARGET" if sctx.target_melee_close else "TARGET")
        cv2.circle(vis, (tcx, tcy), max(16, w // 48), rcol, 2, cv2.LINE_AA)
        cv2.putText(vis, tlbl, (max(6, tcx - 42), max(18, tcy - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, rcol, 2, cv2.LINE_AA)

    for cx, cy, bw, bh in plates:
        cv2.rectangle(vis, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), (60, 70, 255), 2)

    mk_styles = {
        "gold_bang": ((40, 225, 255), "![GET]"),
        "gold_qmark": ((30, 185, 255), "?[DONE]"),
        "silver_qmark": ((210, 215, 225), "?[WIP]"),
        "silver_bang": ((175, 180, 190), "![LOW]"),
    }
    for mk in markers:
        mcol, mlbl = mk_styles.get(getattr(mk, "kind", "gold_bang"), ((40, 215, 255), "!"))
        x0, y0 = mk.cx - mk.bw // 2, mk.cy - mk.bh // 2
        x1, y1 = mk.cx + mk.bw // 2, mk.cy + mk.bh // 2
        cv2.rectangle(vis, (x0, y0), (x1, y1), mcol, 2)
        cv2.putText(vis, mlbl, (max(4, x0 - 4), max(16, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (12, 16, 22), 3, cv2.LINE_AA)
        cv2.putText(vis, mlbl, (max(4, x0 - 4), max(16, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, mcol, 1, cv2.LINE_AA)
    return vis


def _render_minimap_zoom(
    img: np.ndarray,
    *,
    is_indoor_crop: bool,
    old_deg: float | None,
    new_deg: float | None,
    gps_deg: float | None,
    obj_deg: float | None = None,
) -> np.ndarray:
    """Create a crisp 200x200 magnified minimap arrow view anchored on the TRUE dark-navy pivot disc."""
    h, w = img.shape[:2]
    if is_indoor_crop:
        # 240x240 standalone minimap crop
        canvas = np.zeros((960, 1280, 3), dtype=np.uint8)
        canvas[0 : min(960, h), max(0, 1280 - w) : 1280] = img[: min(960, h), : min(1280, w)]
        src = canvas
        sh, sw = 960, 1280
    else:
        src = img
        sh, sw = h, w
    scale = sh / 960.0
    cx = int(round(sw - 107.0 * scale))
    cy = int(round(113.0 * scale))
    rad = max(16, int(round(20 * scale)))
    y0, y1 = max(0, cy - rad), min(sh, cy + rad)
    x0, x1 = max(0, cx - rad), min(sw, cx + rad)
    patch = src[y0:y1, x0:x1]
    if patch.size == 0:
        return np.zeros((200, 200, 3), dtype=np.uint8)
    ph, pw = patch.shape[:2]
    big = cv2.resize(patch, (200, 200), interpolation=cv2.INTER_NEAREST)

    # Anchor player-heading vectors directly at the detected dark-navy pivot center so NEW visibly
    # bisects the exact white dart tip (eliminating the patch-center parallax illusion!).
    piv = detect_minimap_pivot(src)
    if piv is not None and x0 <= piv[0] < x1 and y0 <= piv[1] < y1:
        ox = int(round((piv[0] - x0 + 0.5) / pw * 200.0))
        oy = int(round((piv[1] - y0 + 0.5) / ph * 200.0))
    else:
        ox, oy = 100, 100
    cv2.circle(big, (ox, oy), 4, (245, 225, 65), -1)

    def _draw_vec(deg: float | None, color: tuple[int, int, int], length: float, thickness: int, tag: str, origin: tuple[int, int]) -> None:
        if deg is None:
            return
        r = math.radians(deg)
        p0 = origin
        p1 = (
            max(8, min(192, int(round(p0[0] + math.sin(r) * length)))),
            max(12, min(192, int(round(p0[1] - math.cos(r) * length)))),
        )
        cv2.arrowedLine(big, p0, p1, color, thickness, cv2.LINE_AA, tipLength=0.22)
        tx = max(4, min(158, p1[0] - 10))
        ty = max(14, min(194, p1[1] - 4))
        cv2.putText(big, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (12, 14, 18), 3, cv2.LINE_AA)
        cv2.putText(big, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    _draw_vec(gps_deg, (75, 168, 215), 62.0, 1, "GPS", (100, 100))
    _draw_vec(obj_deg, (245, 205, 55), 82.0, 2, "OBJ", (100, 100))
    _draw_vec(old_deg, (72, 82, 245), 72.0, 2, "OLD", (ox, oy))
    _draw_vec(new_deg, (88, 232, 128), 86.0, 3, "NEW", (ox, oy))
    return big


def _compute_scene_sig(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute a compact, HUD-masked playfield signature (g24, lab12, hist2x2) for near-duplicate folding."""
    img = cv2.imread(path)
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    y0, y1 = int(h * 0.16), max(int(h * 0.16) + 8, int(h * 0.78))
    x0, x1 = int(w * 0.10), max(int(w * 0.10) + 8, int(w * 0.84))
    roi = img[y0:y1, x0:x1]
    g24 = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (24, 16), interpolation=cv2.INTER_AREA)
    lab12 = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2LAB), (12, 8), interpolation=cv2.INTER_AREA)
    hsv = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (96, 64), interpolation=cv2.INTER_AREA)
    hists: list[np.ndarray] = []
    for r0, r1 in ((0, 32), (32, 64)):
        for c0, c1 in ((0, 48), (48, 96)):
            ch = cv2.calcHist(
                [hsv[r0:r1, c0:c1]], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]
            ).flatten()
            s = float(ch.sum())
            if s > 0.0:
                ch /= s
            hists.append(ch)
    hist = np.concatenate(hists).astype(np.float16)
    return g24.astype(np.uint8), lab12.astype(np.uint8), hist


def _load_sig_cache(cache_path: Path | None) -> dict[str, tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
    """Load persisted playfield signatures safely (no pickle) keyed by image_rel."""
    out: dict[str, tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = {}
    if cache_path is None or not cache_path.is_file():
        return out
    try:
        with np.load(str(cache_path), allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
            g_arr = z["g24"]
            l_arr = z["lab12"]
            h_arr = z["hist"]
            for i, entry in enumerate(meta):
                out[str(entry[0])] = (int(entry[1]), int(entry[2]), g_arr[i], l_arr[i], h_arr[i])
    except Exception:
        return {}
    return out


def _save_sig_cache(
    cache_path: Path | None,
    cache: dict[str, tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    if cache_path is None or not cache:
        return
    try:
        keys = sorted(cache.keys())
        meta = [[k, cache[k][0], cache[k][1]] for k in keys]
        g_arr = np.stack([cache[k][2] for k in keys], axis=0)
        l_arr = np.stack([cache[k][3] for k in keys], axis=0)
        h_arr = np.stack([cache[k][4] for k in keys], axis=0)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + ".tmp.npz")
        np.savez_compressed(
            str(tmp),
            meta_json=np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8),
            g24=g_arr,
            lab12=l_arr,
            hist=h_arr,
        )
        os.replace(tmp, cache_path)
    except Exception:
        pass


def _is_visually_similar(
    s1: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    s2: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> bool:
    """Shift-tolerant playfield similarity check (catches -before/-after pairs, idle loops, tiny camera wiggles)."""
    g1, tpl1, l1, h1 = s1
    g2, _tpl2, l2, h2 = s2
    lab_mad = float(np.mean(np.abs(l1 - l2)))
    if lab_mad > 11.5:
        return False
    hs = float(np.minimum(h1, h2).sum()) / 4.0
    if hs < 0.65:
        return False
    ncc = float(cv2.matchTemplate(g2, tpl1, cv2.TM_CCOEFF_NORMED).max())
    return (
        (ncc >= 0.70 and hs >= 0.70)
        or (ncc >= 0.58 and hs >= 0.78 and lab_mad <= 5.5)
        or (lab_mad <= 3.6 and hs >= 0.75)
    )


def _deduplicate_items(
    items: list[dict[str, Any]],
    *,
    protected_ids: set[str],
    sig_cache_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fold near-duplicate unreviewed frames while strictly preserving all protected IDs & stable item_ids."""
    cache = _load_sig_cache(sig_cache_path)
    cache_dirty = False
    sigs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = {}

    for it in items:
        if it.get("is_indoor_crop"):
            sigs[it["id"]] = None
            continue
        rel = it["image_rel"]
        abs_p = Path(it["image_abs"])
        try:
            st = abs_p.stat()
            sz, mt = int(st.st_size), int(st.st_mtime_ns)
        except OSError:
            sigs[it["id"]] = None
            continue
        hit = cache.get(rel)
        if hit is not None and hit[0] == sz and hit[1] == mt:
            g_u8, l_u8, h_f16 = hit[2], hit[3], hit[4]
        else:
            computed = _compute_scene_sig(str(abs_p))
            if computed is None:
                sigs[it["id"]] = None
                continue
            g_u8, l_u8, h_f16 = computed
            cache[rel] = (sz, mt, g_u8, l_u8, h_f16)
            cache_dirty = True
        g_f = g_u8.astype(np.float32)
        sigs[it["id"]] = (g_f, g_f[2:14, 3:21], l_u8.astype(np.float32), h_f16.astype(np.float32))

    if cache_dirty:
        _save_sig_cache(sig_cache_path, cache)

    # Seed with controls + already-reviewed items so zero user work or regression controls are ever lost.
    kept_ids: set[str] = set()
    kept_pool: list[tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]] = []
    for it in items:
        if it["source"].startswith("control") or it["id"] in protected_ids:
            kept_ids.add(it["id"])
            kept_pool.append((it, sigs.get(it["id"])))

    # Order unreviewed candidates so highest-signal Session 8 frames win over idle frames in each cluster.
    def _candidate_rank(idx_it: tuple[int, dict[str, Any]]) -> tuple[int, int]:
        idx, it = idx_it
        if it["source"] == "session8_raw":
            tags = set(it.get("tags") or [])
            score = (
                (8 if "heading_flip" in tags else 0)
                + (6 if "cliff_stuck" in tags else 0)
                + (4 if "moving_fp" in tags else 0)
                + (2 if "diff" in tags else 0)
            )
            return (-score, idx)
        return (0, idx)

    candidates = [(i, it) for i, it in enumerate(items) if it["id"] not in kept_ids]
    dropped_by_source: dict[str, int] = {}

    for _orig_idx, it in sorted(candidates, key=_candidate_rank):
        src = it["source"]
        sg = sigs.get(it["id"])
        pos = (it.get("context") or {}).get("pos") or [None, None]
        hdg = (it.get("new_vision") or {}).get("heading_deg")
        cv_s = (it.get("new_vision") or {}).get("cv_scan") or {}
        verd = (bool(cv_s.get("center_blocked")), bool(cv_s.get("dead_end")), cv_s.get("blocked_cue"))

        is_dup = False
        for kit, ksg in kept_pool:
            # 1. Session 8 same-spot + same-heading + same-OpenCV-verdict burst dedup
            if src == "session8_raw" and kit["source"] == "session8_raw":
                kpos = (kit.get("context") or {}).get("pos") or [None, None]
                khdg = (kit.get("new_vision") or {}).get("heading_deg")
                kcv = (kit.get("new_vision") or {}).get("cv_scan") or {}
                kverd = (bool(kcv.get("center_blocked")), bool(kcv.get("dead_end")), kcv.get("blocked_cue"))
                if (
                    verd == kverd
                    and pos[0] is not None
                    and kpos[0] is not None
                    and hdg is not None
                    and khdg is not None
                ):
                    d_map = math.hypot(float(pos[0]) - float(kpos[0]), float(pos[1]) - float(kpos[1]))
                    d_ang = abs(((float(hdg) - float(khdg) + 180.0) % 360.0) - 180.0)
                    if d_map <= 0.14 and d_ang <= 20.0:
                        is_dup = True
                        break
            # 2. Shift-tolerant playfield visual similarity dedup
            if sg is not None and ksg is not None and _is_visually_similar(sg, ksg):
                is_dup = True
                break

        if is_dup:
            dropped_by_source[src] = dropped_by_source.get(src, 0) + 1
        else:
            kept_ids.add(it["id"])
            kept_pool.append((it, sg))

    # Preserve original deterministic chronological/group ordering
    kept_items = [it for it in items if it["id"] in kept_ids]
    stats = {
        "enabled": True,
        "raw_total": len(items),
        "kept_total": len(kept_items),
        "dropped_total": len(items) - len(kept_items),
        "dropped_by_source": dropped_by_source,
        "protected_reviewed": len(protected_ids),
    }
    return kept_items, stats


@dataclass
class ReviewDataset:
    items: list[dict[str, Any]]
    by_id: dict[str, dict[str, Any]]
    feedback_path: Path
    feedback: dict[str, dict[str, Any]]
    lock: threading.Lock
    img_cache: OrderedDict[str, bytes]
    max_cache: int = 96
    dedup_stats: dict[str, Any] | None = None

    def load_feedback(self) -> None:
        if not self.feedback_path.is_file():
            self.feedback = {}
            return
        try:
            raw = json.loads(self.feedback_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("items"), dict):
                self.feedback = raw["items"]
            elif isinstance(raw, dict):
                self.feedback = raw
            else:
                self.feedback = {}
        except Exception:
            self.feedback = {}

    def save_feedback(self, item_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "item_id": item_id,
            "status": str(payload.get("status") or ""),
            "tags": [str(t) for t in (payload.get("tags") or []) if str(t).strip()],
            "comment": str(payload.get("comment") or "").strip(),
            "expected_action": str(payload.get("expected_action") or "").strip(),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        if item_id in self.by_id and not self.by_id[item_id].get("_deep_done"):
            self._ensure_deep_analyzed(self.by_id[item_id])
        with self.lock:
            if not entry["status"] and not entry["comment"] and not entry["tags"] and not entry["expected_action"]:
                self.feedback.pop(item_id, None)
            else:
                # Enrich with image path & step_id so AI can directly locate every item from JSON!
                meta = self.by_id.get(item_id) or {}
                entry["step_id"] = meta.get("step_id")
                entry["image_rel"] = meta.get("image_rel")
                entry["title"] = meta.get("title")
                entry["old_heading"] = (meta.get("old_vision") or {}).get("measured_deg")
                entry["new_heading"] = (meta.get("new_vision") or {}).get("heading_deg")
                entry["old_center_risk"] = ((meta.get("old_vision") or {}).get("cv_scan") or {}).get("c")
                entry["new_center_risk"] = ((meta.get("new_vision") or {}).get("cv_scan") or {}).get("center_risk")
                entry["old_cmds"] = (meta.get("old_decision") or {}).get("cmds")
                entry["new_cmds"] = (meta.get("new_decision") or {}).get("cmds")
                self.feedback[item_id] = entry

            self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            doc = {
                "schema_version": 1,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "counts": self._review_counts_unlocked(),
                "items": self.feedback,
            }
            tmp = self.feedback_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.feedback_path)
        return entry

    def _review_counts_unlocked(self) -> dict[str, int]:
        counts = {"total": len(self.items), "reviewed": 0, "approve": 0, "fix": 0, "question": 0}
        for it in self.items:
            fb = self.feedback.get(it["id"])
            st = (fb or {}).get("status") or ""
            if st in ("approve", "fix", "question"):
                counts["reviewed"] += 1
                counts[st] += 1
        return counts

    def summary_counts(self) -> dict[str, Any]:
        with self.lock:
            rc = self._review_counts_unlocked()
        cats: dict[str, int] = {
            "all": len(self.items),
            "logs_history": 0,
            "video_biomes": 0,
            "diff": 0,
            "heading_flip": 0,
            "cliff_stuck": 0,
            "moving_fp": 0,
            "vlm_stale": 0,
            "control": 0,
        }
        for it in self.items:
            for t in it.get("tags") or []:
                if t in cats:
                    cats[t] += 1
        return {
            "reviews": rc,
            "categories": cats,
            "dedup": self.dedup_stats or {"enabled": False, "raw_total": len(self.items), "kept_total": len(self.items), "dropped_total": 0},
            "feedback_path": str(self.feedback_path),
        }

    def query_list(
        self,
        *,
        category: str = "all",
        status: str = "all",
        search: str = "",
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        q = search.strip().lower()
        with self.lock:
            fb_snapshot = dict(self.feedback)
        filtered: list[dict[str, Any]] = []
        for it in self.items:
            if category != "all" and category not in (it.get("tags") or []):
                continue
            fb = fb_snapshot.get(it["id"]) or {}
            st = fb.get("status") or ""
            if status == "unreviewed" and st:
                continue
            elif status in ("approve", "fix", "question") and st != status:
                continue
            if q:
                hay = f"{it['id']} {it.get('step_id') or ''} {it.get('title','')} {it.get('summary','')} {fb.get('comment','')}".lower()
                if q not in hay:
                    continue
            filtered.append(
                {
                    "id": it["id"],
                    "step_id": it.get("step_id"),
                    "title": it["title"],
                    "source": it["source"],
                    "tags": it["tags"],
                    "summary": it["summary"],
                    "old_state": (it.get("old_decision") or {}).get("state"),
                    "new_state": (it.get("new_decision") or {}).get("state"),
                    "review_status": st,
                    "has_note": bool(fb.get("comment") or fb.get("tags") or fb.get("expected_action")),
                }
            )
        total = len(filtered)
        page_size = max(1, min(100, int(page_size)))
        total_pages = max(1, math.ceil(total / page_size))
        page = max(1, min(total_pages, int(page)))
        start = (page - 1) * page_size
        return {
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
            "items": filtered[start : start + page_size],
            "all_ids": [x["id"] for x in filtered],
        }

    def _ensure_deep_analyzed(self, it: dict[str, Any]) -> None:
        if it.get("_deep_done"):
            return
        src = it.get("source") or ""
        if src not in ("session8_raw", "logs_history", "turnin_shots", "video_biomes"):
            with self.lock:
                it["_deep_done"] = True
            return
        img = cv2.imread(it["image_abs"])
        if img is None:
            with self.lock:
                it["_deep_done"] = True
            return

        ind = extract_indoor_minimap(img)
        plates = detect_enemy_nameplates(img)
        plates = plates + dim_hostile_bars(img, plates) + dim_neutral_bars(img, plates)
        markers = detect_quest_markers(img, include_silver=True)
        sctx = detect_screen_context(img)
        sctx_dict = {
            "ui_modal": sctx.ui_modal,
            "ui_modal_zh": sctx.ui_modal_zh,
            "action_hint": sctx.action_hint,
            "click_xy": list(sctx.click_xy) if sctx.click_xy else None,
            "red_error_text": sctx.red_error_text,
            "target_kind": sctx.target_kind,
            "target_ring_color": sctx.target_ring_color,
            "target_ring_rel_deg": sctx.target_ring_rel_deg,
            "target_melee_close": sctx.target_melee_close,
            "target_behind": sctx.target_behind,
            "friendly_ring_close": sctx.friendly_ring_close,
            "near_quest_npc": sctx.near_quest_npc,
            "near_attackable_mob": sctx.near_attackable_mob,
            "near_mob_rel_deg": sctx.near_mob_rel_deg,
            "minimap_occluded": sctx.minimap_occluded,
        }
        markers_detail = [
            {
                "kind": m.kind,
                "label": QUEST_MARKER_LABELS_ZH.get(m.kind, m.kind),
                "actionable": m.actionable,
                "cx": m.cx,
                "cy": m.cy,
            }
            for m in markers
        ]

        if src == "session8_raw":
            new_hdg = (it.get("new_vision") or {}).get("heading_deg")
            dry = _dry_run_single_frame(img, it.get("_log_rec"), new_hdg)
            with self.lock:
                nv = it.setdefault("new_vision", {})
                nv["indoor"] = {
                    "is_indoor": ind.is_indoor,
                    "void_frac": ind.void_frac,
                    "area_px": ind.area_px,
                    "tips": len(ind.tips),
                }
                nv["plates_count"] = len(plates)
                nv["markers_count"] = len(markers)
                nv["markers_detail"] = markers_detail
                nv["screen_ctx"] = sctx_dict
                it["new_decision"] = dry
                it["_deep_done"] = True
            return

        # Lazy full OpenCV + screen_state + lamp/CleanBot analysis for historical logs & multi-biome frames
        fh_i, fw_i = img.shape[:2]
        new_hdg = read_minimap_facing(img)
        rim_obj_deg = read_minimap_objective_bearing(img)
        rel_obj_deg = _ang_diff(new_hdg, rim_obj_deg)
        actionable_qms = [m for m in markers if m.actionable]
        qm_rel_deg: float | None = None
        close_qm = None
        if actionable_qms:
            qm0 = actionable_qms[0]
            qm_rel_deg = round(max(-52.0, min(52.0, (qm0.cx - fw_i * 0.5) / max(1.0, fw_i * 0.5) * 46.0)), 1)
            if qm0.bh >= int(fh_i * 0.065) and abs(qm_rel_deg) <= 14.0:
                close_qm = qm0
        prefer_s = (1 if qm_rel_deg > 0 else -1) if (qm_rel_deg is not None and abs(qm_rel_deg) >= 18.0) else 0
        desired_rel = float(qm_rel_deg if qm_rel_deg is not None else (rel_obj_deg or 0.0))
        sc = _scan_corridor_multimodal(
            img, desired_rel_deg=desired_rel, prefer_side=prefer_s, heading_deg=new_hdg
        )
        cue_zh = CUE_LABELS_ZH.get(sc.blocked_cue, sc.blocked_cue)

        snap = decode_lamp_frame(img)
        has_lamps = snap is not None and snap.x is not None and (snap.x > 0 or snap.y > 0)
        if has_lamps:
            dry = _dry_run_single_frame(img, None, new_hdg)
            ctx_update: dict[str, Any] = {
                "pos": [round(float(snap.x), 2), round(float(snap.y), 2)],
                "lvl": snap.level,
                "xp": snap.xp_pct,
                "hp": snap.hp_pct,
                "q_key": snap.quest_key,
                "q_rem": snap.quest_remaining,
                "combat": bool(snap.combat),
            }
        else:
            if sctx.ui_modal != "none":
                st_lbl = "RELEASE_SPIRIT" if sctx.ui_modal == "death_popup" else (
                    "WAIT_DIALOG" if sctx.ui_modal in ("quest_dialog", "quest_log") else "UI_DISMISS"
                )
                rsn = sctx.action_hint
                if sctx.ui_modal == "game_menu":
                    cmds_h = [f"点击「返回游戏」 {sctx.click_xy}" if sctx.click_xy else "按 ESC 返回游戏"]
                elif sctx.ui_modal == "system_options":
                    cmds_h = ["点击右上角关闭 / 按 ESC 退出系统设置"]
                elif sctx.ui_modal == "world_map":
                    cmds_h = ["按 M 键关闭世界地图"]
                elif sctx.ui_modal == "death_popup":
                    cmds_h = [f"点击中央「释放灵魂」 {sctx.click_xy}"]
                else:
                    cmds_h = ["停步等待任务接交完成，禁止移动转向"]
            elif close_qm is not None:
                st_lbl = "INTERACT_NPC"
                rsn = f"已贴近{QUEST_MARKER_LABELS_ZH.get(close_qm.kind, '任务标')} NPC，停步并右键交互，不执行绕障"
                cmds_h = [f"右键交互 ({close_qm.click_x}, {close_qm.click_y})"]
            elif sctx.friendly_ring_close:
                st_lbl = "INTERACT_NPC"
                rsn = "已贴近选中的友方/任务 NPC（正前方绿色选定光圈），无需转向或移动"
                cmds_h = ["保持原地交互/等待对话"]
            elif sctx.target_behind:
                st_lbl = "COMBAT_MELEE_STOP"
                rsn = "检测到敌方目标红圈已贴近脚下/背后（切勿继续按 W 前冲），停止前进并转身面向目标攻击"
                cmds_h = ["松开 W", "原地转身面向目标攻击"]
            elif sctx.target_melee_close or sctx.near_attackable_mob:
                st_lbl = "COMBAT_MELEE_STOP"
                rel_t = float(
                    sctx.target_ring_rel_deg
                    if sctx.target_ring_rel_deg is not None
                    else (sctx.near_mob_rel_deg or 0.0)
                )
                rsn = f"正前方近战范围内有可攻击目标（偏角 {rel_t:+.0f}°），停止前冲直接选定并攻击"
                cmds_h = ["松开 W", f"转向 {rel_t:+.0f}° 攻击目标" if abs(rel_t) >= 12 else "原地直接攻击"]
            elif sctx.target_ring_rel_deg is not None and abs(sctx.target_ring_rel_deg) >= 12.0:
                st_lbl = "COMBAT_FACE_TARGET"
                rsn = f"检测到已选中敌方目标地面光圈（偏角 {sctx.target_ring_rel_deg:+.0f}°），优先转向目标交战"
                cmds_h = [f"转向 {sctx.target_ring_rel_deg:+.0f}° 面向目标"]
            elif qm_rel_deg is not None and abs(qm_rel_deg) >= 18.0:
                st_lbl = "QUEST_MARKER_TURN"
                rsn = f"画面检测到{QUEST_MARKER_LABELS_ZH.get(actionable_qms[0].kind, '可接/可交任务标')}（偏角 {qm_rel_deg:+.0f}°），优先转向任务 NPC"
                cmds_h = [f"朝任务标转向 {qm_rel_deg:+.0f}°"]
            elif sctx.target_kind in ("hostile", "neutral") and not sc.center_blocked:
                st_lbl = "COMBAT_ENGAGE"
                err_n = "（检测到上方红字提示，需调整朝向或距离）" if sctx.red_error_text else ""
                rsn = f"已选中可攻击目标{err_n}，可直接接近/施放攻击技能"
                cmds_h = ["调整朝向/距离并攻击目标" if sctx.red_error_text else "进入攻击距离直接输出"]
            elif sc.need_backstep:
                st_lbl = "BACKSTEP_REALIGN"
                rsn = f"正前方紧贴门框/墙角 [{cue_zh}]（C={sc.center_risk:.2f}），直接侧走易挤墙，先后退两步再转向 {sc.best_steer_deg:+.0f}°"
                cmds_h = ["点按 S 420ms（后退两步）", f"再转向 {sc.best_steer_deg:+.0f}° 进入通道"]
            elif sc.dead_end:
                st_lbl = "DEAD_END_TURN"
                rsn = f"OpenCV 判定死胡同 [{cue_zh}]（C={sc.center_risk:.2f}），建议果断转向 {sc.best_steer_deg:+.0f}°"
                cmds_h = [f"死胡同脱困：转向 {sc.best_steer_deg:+.0f}°"]
            elif sc.center_blocked:
                st_lbl = "VISUAL_AVOID"
                rsn = f"OpenCV 判定前方阻挡 [{cue_zh}]（C={sc.center_risk:.2f}），建议绕障 {sc.best_steer_deg:+.0f}°"
                cmds_h = [f"视觉绕障：转向 {sc.best_steer_deg:+.0f}°"]
            else:
                st_lbl = "CLEAR_WALK"
                err_n = " · 注意上方红字告警" if sctx.red_error_text else ""
                rsn = f"OpenCV 判定前方畅通（C={sc.center_risk:.2f}，净宽 {sc.corridor_width} 格{err_n}），继续直行"
                cmds_h = ["保持直行"]
            dry = {
                "available": True,
                "state": st_lbl,
                "reason": rsn,
                "cmds": [],
                "cmds_human": cmds_h,
                "note": "历史/多地图截图无状态灯条，展示当前 OpenCV 画面语义 + 实时视觉判断。",
            }
            ctx_update = {}

        if sctx.ui_modal != "none":
            verdict_zh = sctx.ui_modal_zh
            hl = f"OpenCV 识别界面状态: {sctx.ui_modal_zh} · {sctx.action_hint}"
        else:
            verdict_zh = "贴墙后退" if sc.need_backstep else ("死胡同" if sc.dead_end else ("阻挡" if sc.center_blocked else "畅通"))
            hl = f"OpenCV 实时判定: {verdict_zh} [{cue_zh}] · C={sc.center_risk:.2f} · 建议 {sc.best_steer_deg:+.0f}°"
            if sctx.red_error_text:
                hl += " · 检测到上方红字提示"
            if sctx.minimap_occluded:
                hl += " · 小地图中心被时钟遮挡"
            if new_hdg is not None:
                hl += f" · 小地图朝向 {new_hdg:.1f}°"
            if has_lamps:
                hl += f" · 灯条坐标 ({snap.x:.2f}, {snap.y:.2f})"

        with self.lock:
            if ctx_update:
                it.setdefault("context", {}).update(ctx_update)
            it["new_vision"] = {
                "heading_deg": new_hdg,
                "heading_delta_deg": None,
                "heading_vs_gps_deg": None,
                "rim_obj_deg": rim_obj_deg,
                "facing_vs_obj_deg": rel_obj_deg,
                "cv_scan": {
                    "valid": sc.valid,
                    "center_risk": sc.center_risk,
                    "left_risk": sc.left_risk,
                    "right_risk": sc.right_risk,
                    "center_blocked": sc.center_blocked,
                    "dead_end": sc.dead_end,
                    "need_backstep": sc.need_backstep,
                    "best_steer_deg": sc.best_steer_deg,
                    "slope_continuity": sc.slope_continuity,
                    "sector_risks": list(sc.sector_risks),
                    "sector_cues": list(sc.sector_cues),
                    "blocked_cue": sc.blocked_cue,
                    "blocked_cue_zh": cue_zh,
                    "sky_visible": sc.sky_visible,
                    "corridor_width": sc.corridor_width,
                    "elapsed_ms": sc.elapsed_ms,
                },
                "indoor": {
                    "is_indoor": ind.is_indoor,
                    "void_frac": ind.void_frac,
                    "area_px": ind.area_px,
                    "tips": len(ind.tips),
                },
                "plates_count": len(plates),
                "markers_count": len(markers),
                "markers_detail": markers_detail,
                "screen_ctx": sctx_dict,
            }
            it["new_decision"] = dry
            it["highlights"] = [hl]
            it["summary"] = (
                f"[{sctx.ui_modal_zh}] {dry.get('state', '')}"
                if sctx.ui_modal != "none"
                else f"{verdict_zh}·{cue_zh} · C={sc.center_risk:.2f} · {sc.best_steer_deg:+.0f}°"
                + (f" · Hdg {new_hdg:.0f}°" if new_hdg is not None else "")
            )
            it["_deep_done"] = True

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        it = self.by_id.get(item_id)
        if it is None:
            return None
        # Lazy per-item deep analysis (plates, markers, indoor SLAM, OpenCV scan & CleanBot dry-run)
        self._ensure_deep_analyzed(it)
        with self.lock:
            fb = dict(self.feedback.get(item_id) or {})
        out = {k: v for k, v in it.items() if not k.startswith("_")}
        out["review"] = fb
        return out

    def get_image_bytes(self, item_id: str, *, view: str = "raw", max_w: int = 960) -> bytes | None:
        it = self.by_id.get(item_id)
        if it is None:
            return None
        max_w = max(200, min(1280, int(max_w)))
        cache_key = f"{item_id}:{view}:{max_w}"
        with self.lock:
            cached = self.img_cache.get(cache_key)
            if cached is not None:
                self.img_cache.move_to_end(cache_key)
                return cached

        if view in ("overlay", "minimap") and not it.get("_deep_done"):
            self._ensure_deep_analyzed(it)
        if view == "debug" and it.get("debug_img_abs") and Path(it["debug_img_abs"]).is_file():
            img = cv2.imread(it["debug_img_abs"])
        else:
            img = cv2.imread(it["image_abs"])
        if img is None:
            return None

        if view == "minimap":
            old_v = it.get("old_vision") or {}
            new_v = it.get("new_vision") or {}
            out = _render_minimap_zoom(
                img,
                is_indoor_crop=bool(it.get("is_indoor_crop")),
                old_deg=old_v.get("measured_deg"),
                new_deg=new_v.get("heading_deg"),
                gps_deg=old_v.get("gps_deg"),
                obj_deg=new_v.get("rim_obj_deg"),
            )
            ok, buf = cv2.imencode(".png", out)
            if not ok:
                return None
            data = buf.tobytes()
        else:
            if view == "overlay" and not it.get("is_indoor_crop"):
                new_v = it.get("new_vision") or {}
                rel_obj = new_v.get("facing_vs_obj_deg")
                sctx_ov = detect_screen_context(img)
                plates = detect_enemy_nameplates(img)
                plates = plates + dim_hostile_bars(img, plates) + dim_neutral_bars(img, plates)
                markers = detect_quest_markers(img, include_silver=True)
                act_qms = [m for m in markers if m.actionable]
                pref_s = 0
                des_rel = float(rel_obj or 0.0)
                if act_qms:
                    q_rel = max(-52.0, min(52.0, (act_qms[0].cx - img.shape[1] * 0.5) / max(1.0, img.shape[1] * 0.5) * 46.0))
                    if abs(q_rel) >= 18.0:
                        pref_s = 1 if q_rel > 0 else -1
                        des_rel = q_rel
                scan = _scan_corridor_multimodal(
                    img,
                    desired_rel_deg=des_rel,
                    prefer_side=pref_s,
                    heading_deg=new_v.get("heading_deg"),
                )
                img = _render_overlay_image(img, scan, markers, plates, sctx=sctx_ov)
            ih, iw = img.shape[:2]
            if iw > max_w:
                nh = max(1, int(round(ih * (max_w / iw))))
                img = cv2.resize(img, (max_w, nh), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            if not ok:
                return None
            data = buf.tobytes()

        with self.lock:
            self.img_cache[cache_key] = data
            while len(self.img_cache) > self.max_cache:
                self.img_cache.popitem(last=False)
        return data

    def export_markdown(self) -> str:
        with self.lock:
            fb_map = dict(self.feedback)
        lines = [
            "# WoW 视觉与决策逐帧审核意见清单",
            f"- 导出时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- 反馈文件: `{self.feedback_path}`",
            "",
        ]
        for bucket, label in (("fix", "需修改"), ("question", "待确认"), ("approve", "已通过")):
            rows = [
                (it, fb_map[it["id"]])
                for it in self.items
                if it["id"] in fb_map and (fb_map[it["id"]].get("status") or "") == bucket
            ]
            if not rows:
                continue
            lines.append(f"## {label} ({len(rows)})")
            for it, fb in rows:
                tags_s = ", ".join(fb.get("tags") or [])
                lines.append(f"### {it['id']} · {it['title']}")
                lines.append(f"- 图片: `{it['image_rel']}`")
                if tags_s:
                    lines.append(f"- 问题标签: {tags_s}")
                if fb.get("comment"):
                    lines.append(f"- 审核意见: {fb['comment']}")
                if fb.get("expected_action"):
                    lines.append(f"- 期望判断/命令: {fb['expected_action']}")
                lines.append("")
        return "\n".join(lines)


def build_dataset(
    repo_root: Path = REPO_ROOT,
    *,
    feedback_path: Path = DEFAULT_FEEDBACK_PATH,
    max_raw: int | None = None,
    dedup: bool = True,
    sig_cache_path: Path | None = DEFAULT_SIG_CACHE_PATH,
) -> ReviewDataset:
    """Scan local real screenshots + Session 8 JSONL logs and compute before/after comparisons."""
    s8_steps, s8_vlm = _load_session8_logs(repo_root)
    items: list[dict[str, Any]] = []

    # 1. Raw Session 8 real 1280x960 frames (logs/debug-frames/raw/*)
    raw_dir = repo_root / "logs" / "debug-frames" / "raw"
    raw_files = sorted(glob.glob(str(raw_dir / "*")))
    if max_raw is not None:
        raw_files = raw_files[:max_raw]

    for fpath in raw_files:
        p = Path(fpath)
        img = cv2.imread(str(p))
        if img is None:
            continue
        m = re.search(r"-(\d+)\.\w+$", p.name)
        sid = int(m.group(1)) if m else -1
        rec = s8_steps.get(sid)
        vlm_ev = s8_vlm.get(sid) or s8_vlm.get(sid + 1) or s8_vlm.get(sid - 1)

        new_hdg = read_minimap_facing(img)
        rim_obj_deg = read_minimap_objective_bearing(img)
        rel_obj_deg = _ang_diff(new_hdg, rim_obj_deg)
        new_scan = scan_forward_corridor(img, desired_rel_deg=float(rel_obj_deg or 0.0))

        nav = (rec or {}).get("nav") or {}
        fb = (rec or {}).get("feedback") or {}
        diag = (rec or {}).get("diag") or {}
        snap_d = (rec or {}).get("snap") or {}
        old_cv = diag.get("cv_scan") or {}
        old_meas = nav.get("measured_deg")
        gps_deg = nav.get("gps_deg")
        moved_yd = fb.get("moved_yd")
        w_was_held = bool(fb.get("w_was_held"))
        old_cmds = (rec or {}).get("cmds") or []
        hdg_delta = _ang_diff(old_meas, new_hdg)

        tags: list[str] = []
        highlights: list[str] = []

        if hdg_delta is not None and abs(hdg_delta) >= 35.0:
            tags.append("heading_flip")
            highlights.append(f"小地图翻转纠偏: {old_meas}° → {new_hdg}° (修正 {hdg_delta:+.1f}°)")

        old_c = float(old_cv.get("c") or 0.0) if isinstance(old_cv, dict) else 0.0
        is_stuck_frame = w_was_held and moved_yd is not None and float(moved_yd) <= 0.15
        if is_stuck_frame or sid in (11679, 11878, 12079, 12653):
            tags.append("cliff_stuck")
            if old_c < 0.62 and new_scan.center_blocked:
                highlights.append(f"山壁/夹缝漏检已补: center {old_c:.2f} → {new_scan.center_risk:.2f}")

        if w_was_held and moved_yd is not None and float(moved_yd) >= 1.2 and new_scan.center_blocked:
            tags.append("moving_fp")
            highlights.append(f"行进中({float(moved_yd):.2f}yd)视觉仍报阻挡({new_scan.center_risk:.2f})")

        if vlm_ev and vlm_ev.get("action") == "discarded_stale_turn":
            tags.append("vlm_stale")
            highlights.append("附近曾触发过期 VLM (discarded_stale_turn)")

        if highlights:
            tags.append("diff")

        dbg_img = (rec or {}).get("debug_img")
        dbg_abs = str(Path(dbg_img)) if dbg_img and Path(dbg_img).is_file() else None
        rel = str(p.relative_to(repo_root)).replace("\\", "/")
        summary_txt = highlights[0] if highlights else f"{(rec or {}).get('state', '?')} · Hdg {new_hdg}° · C={new_scan.center_risk:.2f}"

        items.append(
            {
                "id": f"s8_{sid:05d}",
                "step_id": sid,
                "source": "session8_raw",
                "title": f"Step #{sid} · ({snap_d.get('x', '?')}, {snap_d.get('y', '?')})",
                "ts": (rec or {}).get("ts") or "",
                "image_rel": rel,
                "image_abs": str(p),
                "debug_img_abs": dbg_abs,
                "is_indoor_crop": False,
                "tags": sorted(set(tags)),
                "highlights": highlights,
                "summary": summary_txt,
                "_log_rec": rec,
                "_deep_done": False,
                "context": {
                    "pos": [snap_d.get("x"), snap_d.get("y")],
                    "lvl": snap_d.get("lvl"),
                    "xp": snap_d.get("xp"),
                    "hp": snap_d.get("hp"),
                    "q_key": snap_d.get("q_key"),
                    "q_rem": snap_d.get("q_rem"),
                    "w_held": bool((rec or {}).get("w_held")),
                    "w_was_held": w_was_held,
                    "moved_yd": moved_yd,
                    "spd_yps": diag.get("spd"),
                    "combat": bool(snap_d.get("combat")),
                },
                "old_vision": {
                    "measured_deg": old_meas,
                    "estimated_deg": round(float(nav["estimated_deg"]), 1) if nav.get("estimated_deg") is not None else None,
                    "gps_deg": round(float(gps_deg), 1) if gps_deg is not None else None,
                    "gps_age_s": nav.get("gps_age_s"),
                    "minimap_trusted": nav.get("minimap_trusted"),
                    "indoor": diag.get("indoor"),
                    "cv_scan": old_cv,
                },
                "new_vision": {
                    "heading_deg": new_hdg,
                    "heading_delta_deg": hdg_delta,
                    "heading_vs_gps_deg": _ang_diff(gps_deg, new_hdg),
                    "rim_obj_deg": rim_obj_deg,
                    "facing_vs_obj_deg": rel_obj_deg,
                    "cv_scan": {
                        "valid": new_scan.valid,
                        "center_risk": new_scan.center_risk,
                        "left_risk": new_scan.left_risk,
                        "right_risk": new_scan.right_risk,
                        "center_blocked": new_scan.center_blocked,
                        "dead_end": new_scan.dead_end,
                        "best_steer_deg": new_scan.best_steer_deg,
                        "slope_continuity": new_scan.slope_continuity,
                        "sector_risks": list(new_scan.sector_risks),
                        "sector_cues": list(new_scan.sector_cues),
                        "blocked_cue": new_scan.blocked_cue,
                        "blocked_cue_zh": CUE_LABELS_ZH.get(new_scan.blocked_cue, new_scan.blocked_cue),
                        "sky_visible": new_scan.sky_visible,
                        "corridor_width": new_scan.corridor_width,
                        "elapsed_ms": new_scan.elapsed_ms,
                    },
                    "indoor": None,
                    "plates_count": None,
                    "markers_count": None,
                },
                "old_decision": {
                    "state": (rec or {}).get("state"),
                    "reason": (rec or {}).get("reason"),
                    "why": (rec or {}).get("why"),
                    "cmds": old_cmds,
                    "cmds_human": [_format_cmd_human(c) for c in old_cmds],
                },
                "new_decision": {"available": False, "note": "点击后按需计算单帧试跑结果"},
                "vlm_event": (
                    {
                        "action": vlm_ev.get("action"),
                        "kind": vlm_ev.get("kind"),
                        "rel_deg": vlm_ev.get("rel_deg"),
                        "description": vlm_ev.get("description"),
                        "latency_ms": vlm_ev.get("latency_ms"),
                    }
                    if vlm_ev
                    else None
                ),
            }
        )

    # 2. Standalone real indoor minimap capture (logs/debug-indoor-minimap.png)
    indoor_p = repo_root / "logs" / "debug-indoor-minimap.png"
    if indoor_p.is_file():
        dm = cv2.imread(str(indoor_p))
        if dm is not None:
            c1280 = np.zeros((960, 1280, 3), dtype=np.uint8)
            h, w = dm.shape[:2]
            c1280[0:h, 1280 - w : 1280] = dm
            hdg_in = read_minimap_facing(c1280)
            ind_in = extract_indoor_minimap(c1280)
            items.append(
                {
                    "id": "ctrl_indoor_crypt",
                    "step_id": None,
                    "source": "control_indoor",
                    "title": "室内对照 · 灰影墓穴小地图",
                    "ts": "2026-12-13 21:38:27",
                    "image_rel": "logs/debug-indoor-minimap.png",
                    "image_abs": str(indoor_p),
                    "debug_img_abs": None,
                    "is_indoor_crop": True,
                    "tags": ["control"],
                    "highlights": [f"室内箭头读数 {hdg_in}°，识别可走面积 {ind_in.area_px}px / {len(ind_in.tips)} 个通道端点"],
                    "summary": f"灰影墓穴室内小地图 · 朝向 {hdg_in}° · 通道 {len(ind_in.tips)}",
                    "context": {"indoor_crop": True},
                    "old_vision": {"measured_deg": 332.0, "indoor": True},
                    "new_vision": {
                        "heading_deg": hdg_in,
                        "heading_delta_deg": _ang_diff(332.0, hdg_in),
                        "indoor": {
                            "is_indoor": ind_in.is_indoor,
                            "void_frac": ind_in.void_frac,
                            "area_px": ind_in.area_px,
                            "tips": len(ind_in.tips),
                        },
                    },
                    "old_decision": {"state": "INDOOR_SLAM", "reason": "历史灰影墓穴室内小地图截图", "cmds": [], "cmds_human": []},
                    "new_decision": {"available": False, "note": "仅含局部小地图截图，无状态灯条。"},
                    "vlm_event": None,
                }
            )

    # 3. H45 clear & blocked real control frames
    for idx, (rel, label, expect_blocked) in enumerate(
        [(r, lb, False) for r, lb in H45_CLEAR_REL] + [(r, lb, True) for r, lb in H45_BLOCKED_REL],
        start=1,
    ):
        p = repo_root / rel
        if not p.is_file():
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        sc = scan_forward_corridor(img)
        hdg = read_minimap_facing(img)
        rim_h45 = read_minimap_objective_bearing(img)
        plates = detect_enemy_nameplates(img)
        markers = detect_quest_markers(img)
        ok_match = sc.center_blocked == expect_blocked
        items.append(
            {
                "id": f"ctrl_h45_{idx:02d}",
                "step_id": None,
                "source": "control_h45",
                "title": label,
                "ts": "",
                "image_rel": rel,
                "image_abs": str(p),
                "debug_img_abs": None,
                "is_indoor_crop": False,
                "tags": ["control"],
                "highlights": [
                    f"预期{'阻挡' if expect_blocked else '畅通'} · 实测 {'阻挡' if sc.center_blocked else '畅通'} [{CUE_LABELS_ZH.get(sc.blocked_cue, sc.blocked_cue)}] (center={sc.center_risk:.3f}, steer={sc.best_steer_deg:+.0f}°)"
                ],
                "summary": f"{'PASS' if ok_match else 'MISMATCH'} · C={sc.center_risk:.2f} · {CUE_LABELS_ZH.get(sc.blocked_cue, sc.blocked_cue)} · {sc.best_steer_deg:+.0f}°",
                "context": {"expected_blocked": expect_blocked, "matched": ok_match},
                "old_vision": {"measured_deg": None},
                "new_vision": {
                    "heading_deg": hdg,
                    "rim_obj_deg": rim_h45,
                    "facing_vs_obj_deg": _ang_diff(hdg, rim_h45),
                    "cv_scan": {
                        "valid": sc.valid,
                        "center_risk": sc.center_risk,
                        "left_risk": sc.left_risk,
                        "right_risk": sc.right_risk,
                        "center_blocked": sc.center_blocked,
                        "dead_end": sc.dead_end,
                        "best_steer_deg": sc.best_steer_deg,
                        "slope_continuity": sc.slope_continuity,
                        "sector_risks": list(sc.sector_risks),
                        "sector_cues": list(sc.sector_cues),
                        "blocked_cue": sc.blocked_cue,
                        "blocked_cue_zh": CUE_LABELS_ZH.get(sc.blocked_cue, sc.blocked_cue),
                        "sky_visible": sc.sky_visible,
                        "corridor_width": sc.corridor_width,
                        "elapsed_ms": sc.elapsed_ms,
                    },
                    "plates_count": len(plates),
                    "markers_count": len(markers),
                },
                "old_decision": {"state": "CONTROL", "reason": label, "cmds": [], "cmds_human": []},
                "new_decision": {
                    "available": True,
                    "state": "VISUAL_AVOID" if sc.center_blocked else "CLEAR_WALK",
                    "reason": f"OpenCV 判定{'阻挡，建议转向 ' + str(sc.best_steer_deg) + '°' if sc.center_blocked else '前方畅通，继续前进'}",
                    "cmds": [],
                    "cmds_human": [f"建议转向 {sc.best_steer_deg:+.0f}°" if sc.center_blocked else "保持直行"],
                    "note": "对照组视觉回归帧（无灯条状态）。",
                },
                "vlm_event": None,
            }
        )

    # Track already-included paths & file fingerprints to prevent duplicates across sources
    seen_rels: set[str] = {it["image_rel"] for it in items}
    seen_size_md5: dict[int, set[str]] = {}

    # Index size -> first path for lazy MD5 collision check
    size_first_path: dict[int, Path] = {}
    for it in items:
        p0 = Path(it["image_abs"])
        try:
            sz0 = p0.stat().st_size
        except OSError:
            continue
        size_first_path.setdefault(sz0, p0)

    def _register_unique(path: Path) -> bool:
        rel_s = str(path.relative_to(repo_root)).replace("\\", "/")
        if rel_s in seen_rels:
            return False
        try:
            sz = path.stat().st_size
        except OSError:
            return False
        if sz in size_first_path:
            bucket = seen_size_md5.setdefault(sz, set())
            if not bucket:
                try:
                    bucket.add(hashlib.md5(size_first_path[sz].read_bytes()).hexdigest())
                except OSError:
                    pass
            try:
                digest = hashlib.md5(path.read_bytes()).hexdigest()
            except OSError:
                return False
            if digest in bucket:
                return False
            bucket.add(digest)
        else:
            size_first_path[sz] = path
        seen_rels.add(rel_s)
        return True

    def _history_group_label(stem: str) -> str:
        low = stem.lower()
        for prefix, zh in (
            ("wow-chapel", "丧钟镇礼拜堂"),
            ("wow-zombie", "野外僵尸区"),
            ("wow-exit", "礼拜堂出门"),
            ("wow-north", "北路探索"),
            ("wow-combat", "野外战斗"),
            ("wow-engage", "接怪交战"),
            ("wow-first-zombie", "首怪战斗"),
            ("wow-face-zombie", "转向迎敌"),
            ("wow-ghost", "灵魂跑尸"),
            ("wow-healer", "墓地复活"),
            ("wow-release", "释放灵魂"),
            ("wow-rez", "复活恢复"),
            ("wow-awakening", "任务交接"),
            ("wow-quest", "任务定位"),
            ("wow-zombies", "任务日志"),
            ("wow-loot", "拾取战利品"),
            ("wow-plates", "敌方血条"),
            ("wow-warrior", "战士开局"),
            ("wow-turn", "转向礼拜堂"),
            ("wow-second", "连续战斗"),
            ("wow-recovery", "脱困恢复"),
            ("wow-resume", "继续寻路"),
            ("wow-ctm", "点击移动/设置"),
            ("wow-settings", "系统设置"),
            ("wow-interface", "界面设置"),
            ("wow-map", "世界地图"),
        ):
            if low.startswith(prefix):
                return zh
        return "历史实机"

    def _biome_group_label(stem: str) -> str:
        low = stem.lower()
        for prefix, zh in (
            ("elwynn", "艾尔文森林"),
            ("barrens", "贫瘠之地"),
            ("durotar", "杜隆塔尔"),
            ("mulgore", "莫高雷/草原"),
            ("winterspring", "冬泉谷雪山"),
            ("snow", "雪地地形"),
            ("lava", "岩浆火山"),
            ("murlocs", "鱼人水域"),
            ("balnir", "巴尼尔/幽暗城"),
            ("ogre", "食人魔营地"),
            ("griffin", "狮鹫飞行"),
            ("human_journey", "人类练级路程"),
            ("warrior2006", "2006战士实况"),
            ("classic_replay", "怀旧服实况"),
            ("vanilla2005", "60级经典实况"),
        ):
            if low.startswith(prefix):
                return zh
        return "多地图实况"

    # 4. All other real user-client WoW screenshots in logs/ root (logs/wow-*.png/.jpg)
    # Zero eager cv2.imread at startup — analyzed on demand in get_item() / get_image_bytes()!
    hist_candidates = sorted(
        Path(f)
        for f in glob.glob(str(repo_root / "logs" / "wow-*.*"))
        if Path(f).suffix.lower() in {".png", ".jpg", ".jpeg"}
        and not Path(f).name.lower().startswith("wow-review-")
    )
    if max_raw is not None:
        hist_candidates = hist_candidates[:max_raw]
    lh_idx = 0
    for p in hist_candidates:
        if not _register_unique(p):
            continue
        lh_idx += 1
        rel = str(p.relative_to(repo_root)).replace("\\", "/")
        grp = _history_group_label(p.stem)
        mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        items.append(
            {
                "id": f"lh_{lh_idx:03d}",
                "step_id": None,
                "source": "logs_history",
                "title": f"历史实机 · {grp} ({p.stem})",
                "ts": mtime,
                "image_rel": rel,
                "image_abs": str(p),
                "debug_img_abs": None,
                "is_indoor_crop": False,
                "tags": ["logs_history"],
                "highlights": [],
                "summary": f"{grp} · {p.name}（点击实时运行 OpenCV 视觉解析）",
                "_deep_done": False,
                "context": {"source_group": grp},
                "old_vision": {"measured_deg": None},
                "new_vision": {},
                "old_decision": {"state": "LOG_SHOT", "reason": f"历史日志目录实机截图 ({p.name})", "cmds": [], "cmds_human": []},
                "new_decision": {"available": False, "note": "点击后按需运行当前 OpenCV 视觉判断"},
                "vlm_event": None,
            }
        )

    # 5. Real user-client turn-in & road screenshots with live VisorField lamps (logs/wow-turnin-shots/**)
    turnin_candidates = sorted(
        Path(f)
        for f in glob.glob(str(repo_root / "logs" / "wow-turnin-shots" / "**" / "*.*"), recursive=True)
        if Path(f).suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if max_raw is not None:
        turnin_candidates = turnin_candidates[:max_raw]
    ti_idx = 0
    for p in turnin_candidates:
        if not _register_unique(p):
            continue
        ti_idx += 1
        rel = str(p.relative_to(repo_root)).replace("\\", "/")
        mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        batch = p.parent.name
        items.append(
            {
                "id": f"ti_{ti_idx:03d}",
                "step_id": None,
                "source": "turnin_shots",
                "title": f"交任务实机 · {p.stem}",
                "ts": mtime,
                "image_rel": rel,
                "image_abs": str(p),
                "debug_img_abs": None,
                "is_indoor_crop": False,
                "tags": ["logs_history", "turnin"],
                "highlights": [],
                "summary": f"交任务抓拍 ({batch}) · 含状态灯条（点击实时试跑 CleanBot）",
                "_deep_done": False,
                "context": {"batch": batch},
                "old_vision": {"measured_deg": None},
                "new_vision": {},
                "old_decision": {"state": "TURNIN_SHOT", "reason": f"历史交任务链路抓拍 ({batch}/{p.name})", "cmds": [], "cmds_human": []},
                "new_decision": {"available": False, "note": "点击后按需解码灯条并试跑 CleanBot 决策"},
                "vlm_event": None,
            }
        )

    # 6. Multi-biome real WoW Classic gameplay video frames (frames, frames_v2, frames_v3)
    biome_candidates: list[Path] = []
    for sub in ("frames", "frames_v2", "frames_v3"):
        bdir = repo_root / "logs" / "real_videos" / "games" / "wow_classic" / sub
        if bdir.is_dir():
            fs = sorted(
                p for p in bdir.iterdir()
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
            if max_raw is not None:
                fs = fs[: max(1, max_raw // 2)]
            biome_candidates.extend(fs)
    vb_idx = 0
    for p in biome_candidates:
        if not _register_unique(p):
            continue
        vb_idx += 1
        rel = str(p.relative_to(repo_root)).replace("\\", "/")
        grp = _biome_group_label(p.stem)
        sub_name = p.parent.name
        items.append(
            {
                "id": f"vb_{vb_idx:03d}",
                "step_id": None,
                "source": "video_biomes",
                "title": f"多地图 · {grp} ({p.stem})",
                "ts": "",
                "image_rel": rel,
                "image_abs": str(p),
                "debug_img_abs": None,
                "is_indoor_crop": False,
                "tags": ["video_biomes"],
                "highlights": [],
                "summary": f"{grp} ({sub_name}) · {p.name}（点击实时运行 OpenCV 解析）",
                "_deep_done": False,
                "context": {"biome": grp, "batch": sub_name},
                "old_vision": {"measured_deg": None},
                "new_vision": {},
                "old_decision": {"state": "BIOME_FRAME", "reason": f"跨地貌 WoW Classic 实况抽帧 ({sub_name}/{p.name})", "cmds": [], "cmds_human": []},
                "new_decision": {"available": False, "note": "点击后按需运行当前 OpenCV 视觉判断"},
                "vlm_event": None,
            }
        )

    # Sort diff / high-signal items first in 'all'? Keep chronological step order for easy sequential review!
    ds = ReviewDataset(
        items=items,
        by_id={it["id"]: it for it in items},
        feedback_path=feedback_path,
        feedback={},
        lock=threading.Lock(),
        img_cache=OrderedDict(),
    )
    ds.load_feedback()
    if dedup:
        # Use cache for full default dataset runs or when caller supplies an explicit cache path
        cache_p = sig_cache_path if (max_raw is None or sig_cache_path != DEFAULT_SIG_CACHE_PATH) else None
        kept_items, dstats = _deduplicate_items(
            ds.items,
            protected_ids=set(ds.feedback.keys()),
            sig_cache_path=cache_p,
        )
        ds.items = kept_items
        ds.by_id = {it["id"]: it for it in kept_items}
        ds.dedup_stats = dstats
    else:
        ds.dedup_stats = {
            "enabled": False,
            "raw_total": len(ds.items),
            "kept_total": len(ds.items),
            "dropped_total": 0,
            "dropped_by_source": {},
            "protected_reviewed": len(ds.feedback),
        }
    return ds


def make_handler(dataset: ReviewDataset, html_path: Path = DEFAULT_HTML_PATH):
    class ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, data: bytes, content_type: str, cache_s: int = 0) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header(
                "Cache-Control",
                f"public, max-age={cache_s}" if cache_s > 0 else "no-store",
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                if not html_path.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "wow_review.html not found")
                    return
                self._send_bytes(html_path.read_bytes(), "text/html; charset=utf-8", cache_s=0)
                return

            if path == "/api/meta":
                self._send_json(dataset.summary_counts())
                return

            if path == "/api/list":
                res = dataset.query_list(
                    category=(qs.get("category") or ["all"])[0],
                    status=(qs.get("status") or ["all"])[0],
                    search=(qs.get("search") or [""])[0],
                    page=int((qs.get("page") or ["1"])[0]),
                    page_size=int((qs.get("page_size") or ["20"])[0]),
                )
                self._send_json(res)
                return

            if path.startswith("/api/item/"):
                item_id = path[len("/api/item/") :].strip("/")
                item = dataset.get_item(item_id)
                if item is None:
                    self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(item)
                return

            if path.startswith("/api/image/"):
                item_id = path[len("/api/image/") :].strip("/")
                view = (qs.get("view") or ["raw"])[0]
                max_w = int((qs.get("w") or ["960"])[0])
                data = dataset.get_image_bytes(item_id, view=view, max_w=max_w)
                if data is None:
                    self.send_error(HTTPStatus.NOT_FOUND, "image not found")
                    return
                ctype = "image/png" if view == "minimap" else "image/jpeg"
                self._send_bytes(data, ctype, cache_s=3600)
                return

            if path == "/api/export":
                fmt = (qs.get("format") or ["md"])[0]
                if fmt == "json":
                    with dataset.lock:
                        self._send_json({"counts": dataset._review_counts_unlocked(), "items": dataset.feedback})
                else:
                    md = dataset.export_markdown().encode("utf-8")
                    self._send_bytes(md, "text/markdown; charset=utf-8", cache_s=0)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "unknown endpoint")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if not path.startswith("/api/review/"):
                self._send_json({"error": "unknown endpoint"}, status=HTTPStatus.NOT_FOUND)
                return
            item_id = path[len("/api/review/") :].strip("/")
            if item_id not in dataset.by_id:
                self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(min(length, 65536))
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json({"error": "invalid_json"}, status=HTTPStatus.BAD_REQUEST)
                return
            saved = dataset.save_feedback(item_id, payload)
            self._send_json({"ok": True, "review": saved, "meta": dataset.summary_counts()})

    return ReviewHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="WoW 1.12 视觉与决策逐帧审核工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8778)
    parser.add_argument("--feedback", default=str(DEFAULT_FEEDBACK_PATH))
    parser.add_argument("--no-dedup", action="store_true", help="关闭视觉相似帧自动去重，展示全部原始帧")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ds = build_dataset(REPO_ROOT, feedback_path=Path(args.feedback), dedup=not args.no_dedup)
    elapsed = time.perf_counter() - t0
    dd = ds.dedup_stats or {}
    if dd.get("dropped_total"):
        print(
            f"[wow-review] 已索引 {len(ds.items)} 帧（去重折叠 {dd['dropped_total']} 张重复/相近帧，保留已审 {dd.get('protected_reviewed', 0)} 帧，耗时 {elapsed:.2f}s）",
            flush=True,
        )
    else:
        print(f"[wow-review] 已索引 {len(ds.items)} 帧实机图与日志 ({elapsed:.2f}s)", flush=True)
    print(f"[wow-review] 反馈落盘路径: {ds.feedback_path}", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(ds))
    print(f"[wow-review] 服务已启动: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
