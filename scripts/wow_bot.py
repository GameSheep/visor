"""Clean graph-driven WoW 1.12 visual bot & 2-minute NavGraph recorder.

Zero memory reads. Identical controller runs on Windows PC and J1900 + USB camera + RP2040.

Usage:
  1) Record your real walkable map (2 minutes walking normally in-game; never sends input):
       python scripts/wow_bot.py --record-graph profiles/wow-map/tirisfal.json
     Hotkeys while walking in WoW:
       F6 = mark GRIND zone | F7 = mark ROAD/doorway | F8 = drop NPC marker | F9 = save | F12 = save & exit

  2) Verify pure walking (zero combat, zero wall-hitting):
       python scripts/wow_bot.py --graph profiles/wow-map/tirisfal.json --mode walk

  3) Run outdoor grinding (walk + fight + loot + rest + graph corpse-run):
       python scripts/wow_bot.py --graph profiles/wow-map/tirisfal.json --mode grind --target-level 10

  4) Run grinding + NPC quest turn-in at recorded NPC nodes:
       python scripts/wow_bot.py --graph profiles/wow-map/tirisfal.json --mode quest --target-level 10

  5) Deploy on J1900 + USB camera/capture card + RP2040 HID:
       python scripts/wow_bot.py --backend rp2040 --camera 0 --port COM5 --graph profiles/wow-map/tirisfal.json --mode grind
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from time import perf_counter, process_time

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visor.config import ExecutorConfig
from visor.executor import RP2040Executor
from visor.games.wow_classic.camera_io import (
    LatestFrameCamera,
    ScreenHomography,
    calibrate_camera_homography,
)
from visor.games.wow_classic.clean_bot import CleanBot
from visor.games.wow_classic.input_watch import InputInterrupted, InputWatch, Release
from visor.games.wow_classic.quest_actions import QuestActions
from visor.games.wow_classic.quest_trace import QuestTrace
from visor.games.wow_classic.experience_coach import ExperienceMemory, ProgressAnomaly, WoWLLMCoach
from visor.games.wow_classic.lamp_state import decode_lamp_frame
from visor.games.wow_classic.screen_state import detect_screen_context
from visor.games.wow_classic.ui_recovery import ModalRecovery
from visor.games.status_lamps import STRIP_ROW_MAGIC, probe_strip, strip_lattice
from visor.games.wow_classic.local_map import LocalOccupancyGrid
from visor.games.wow_classic.minimap_nav import OutdoorMinimapNavigator
from visor.games.wow_classic.nav_graph import NavGraph, NavGraphRecorder
from visor.games.wow_classic.visual_depth import AsyncDepth3DEngine, DEFAULT_DEPTH_MODEL_PATH
from visor.games.wow_classic.visual_flow import OpticalFlow3DEngine
from visor.games.wow_classic.visual_learner import SectorTraversabilityModel
from visor.games.wow_classic.visual_memory import VisualSceneMemory
from visor.protocol import Command

VK_F6, VK_F7, VK_F8, VK_F9, VK_F12 = 0x75, 0x76, 0x77, 0x78, 0x7B


def _parse_roi(text: str | None) -> tuple[int, int, int, int] | None:
    if not text:
        return None
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError("--roi 必须为 x,y,w,h 且宽高大于 0")
    return parts[0], parts[1], parts[2], parts[3]


def _crop(frame, roi: tuple[int, int, int, int] | None):
    if roi is None or frame is None:
        return frame
    x, y, w, h = roi
    return frame[y : y + h, x : x + w]


QUEST_HOLD_S = 3.0
_QUEST_FIELDS = (
    "quest_remaining",
    "quest_key",
    "objective_kill",
    "objective_stage2",
    "quest_min_level",
    "quest_incomplete",
    "quest_kill_pending",
)


def _pause_for_lost_strip(bot, emit, logger, reason, streak):
    """Release forward on the first lost frame, before sleeping or diagnosing."""
    held = bot.w_held
    if held:
        if emit(Command(op="key_up", key="W")) is False:
            raise RuntimeError("观测中断后未能松开前进键")
        bot.w_held = False
        logger.write(event="recovery_input", op="key_up", key="W", reason=reason)
    bot.interrupt_observation()
    logger.write(event="observation_gap", reason=reason, streak=streak, stopped=True, released_w=held)


def _ui_modal_recovery(ui_rec: ModalRecovery, frame, now: float, emit, logger, experiences) -> tuple[bool, bool]:
    """灯条读不到时先看画面是不是 ESC 菜单/设置页等模态 UI，按经验做关闭动作。

    返回 (acted, hold)：acted=刚发了一个关闭动作；hold=正在等动作生效/刚恢复的安静期。
    两者都为 False 时调用方继续走原有的丢失恢复（LLM 教练等）。
    """
    if frame is None:
        return False, False
    sctx = detect_screen_context(frame)
    dec = ui_rec.observe(sctx, frame.shape[:2], now)
    if dec.learned is not None:
        learned_key, ok = dec.learned
        wins, fails = dec.learn_counts
        logger.write(event="ui_modal_learn", modal=dec.learned_modal, action_key=learned_key,
                     success=ok, wins=wins, fails=fails)
        print(
            f"[UI经验] {dec.learned_modal} · {learned_key} {'生效' if ok else '无效'}"
            f"（胜{wins}/负{fails}）",
            flush=True,
        )
        experiences.dirty = True
        try:
            experiences.save()
        except OSError:
            pass
    if dec.command is not None:
        cmd = Command(**dec.command)
        if emit(cmd) is False:
            raise RuntimeError("UI 遮挡恢复动作发送失败")
        dump = cmd.model_dump(exclude_none=True)
        logger.write(event="recovery_input", command=dump)
        logger.write(event="ui_modal_action", modal=dec.modal, action_key=dec.action_key,
                     source=dec.source, wins=dec.wins, fails=dec.fails, command=dump)
        tag = "复用经验" if dec.source == "experience" else "首次默认"
        print(
            f"[UI恢复] 识别到 {dec.modal}，{tag}动作 {dec.action_key}（胜{dec.wins}/负{dec.fails}）",
            flush=True,
        )
        return True, False
    return False, bool(dec.hold)


class _SampleGate:
    """Only run the planner on a new client update. Legacy strips have no counter."""
    def __init__(self):
        self.seq = None
        self.at = None
        self.skipped = 0
        self.stopped = False
        self.candidate = None

    def accept(self, snap, now, bot, emit, logger):
        seq = snap.sample_seq
        if self.seq is None and seq is None:
            return True
        reason = None
        if seq is None:
            reason = "feedback_missing"
        elif self.seq is not None:
            delta = (seq-self.seq) % 256
            if not delta:
                reason = "duplicate_sample"
                self.candidate = None
            elif delta > 127:
                # One old frame is not a reset. Require a second advancing
                # sample to rebase after ReloadUI or a long capture outage.
                if (self.candidate is None or now-self.at < .45
                        or not 0 < (seq-self.candidate)%256 < 128):
                    self.candidate = seq
                    reason = "sample_reordered"
        if reason:
            self.skipped += 1
            age = now-self.at
            if not self.stopped and age >= .45:
                _pause_for_lost_strip(bot, emit, logger, reason, self.skipped)
                self.stopped = True
            if self.skipped == 1:
                logger.write(event="sample_skip", reason=reason, previous=self.seq, sample=seq)
            return False
        if self.skipped:
            logger.write(event="sample_resumed", skipped=self.skipped,
                         age_ms=round((now-self.at)*1000), sample=seq)
        self.at, self.seq, self.candidate = now, seq, None
        self.skipped, self.stopped = 0, False
        return True


def _settle_inputs(bot, commands, observed, finished):
    """Keep the planned post-tap settle time, without counting key holds twice."""
    if not any(c.op not in ("stop_all","key_up") for c in commands):
        return 0
    held = sum(c.hold_ms for c in commands if c.op == "key_tap") / 1000
    delay = max(0., finished-observed-held)
    if bot.next_action_at > observed:
        bot.next_action_at = max(finished, bot.next_action_at+delay)
    if any(c.op=="key_tap" and c.key in ("LEFT","RIGHT") for c in commands):
        for name in ("turn_busy_until","turn_commit_until","turn_predicted_until"):
            if getattr(bot,name) > observed:
                setattr(bot,name,getattr(bot,name)+delay)
        if bot.camp.aim_error is not None and bot.camp.aim_at == observed:
            bot.camp.aim_at += delay
    if any(c.op == "mouse_move" for c in commands) and getattr(bot, "loot_move_at", 0.0) == observed:
        bot.loot_move_at = finished
    return round(delay*1000,1)


def _hold_quest_fields(snap, cache: dict, now: float):
    """Bridge frames whose strip lost its quest tail.

    Rows 8..10 are the last thing the client paints, so a frame grabbed while it is still
    compositing -- which is exactly what a fast camera turn produces -- shows rows 0..7 and nothing
    below them. Read as data, that says "this quest has no counter", and the controller drops its
    quest state, relearns its spawn cells and (worst of all) the run logs a bogus "addon is out of
    date" warning. A quest counter cannot move faster than a kill, so holding the last good reading
    for a few seconds is safe: it never invents progress, it only stops a read failure from being
    mistaken for a fact about the game.
    """
    if cache.get("zone_hash") != snap.zone_hash:
        cache.clear()
        cache["zone_hash"] = snap.zone_hash
    if any(getattr(snap, field) is not None and getattr(snap, field) != cache.get(field)
           for field in ("quest_key", "objective_stage2", "objective_kill")):
        for field in ("objective_kill", "objective_stage2", "quest_remaining"):
            cache.pop(field, None)
    for field in _QUEST_FIELDS:
        value = getattr(snap, field)
        if value is not None:
            cache[field] = value
            cache[field + "_at"] = now
    fill = {
        field: cache[field]
        for field in _QUEST_FIELDS
        if getattr(snap, field) is None
        and field in cache
        and now - cache.get(field + "_at", -1e9) <= QUEST_HOLD_S
    }
    return replace(snap, **fill) if fill else snap


def _dump_strip(frame, logger, tag: str) -> None:
    """Persist the raw (un-annotated) strip plus what the reader could actually see.

    A frozen heartbeat looks identical in the log whether the addon stopped painting or the
    reader locked onto the wrong pixels, and those need opposite fixes. So on start, and every
    time the beat stalls, write the raw crop and a per-row probe to logs/debug-frames.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return
    try:
        out_dir = REPO_ROOT / "logs" / "debug-frames"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = out_dir / f"strip_{tag}_{stamp}.png"
        h, w = frame.shape[:2]
        cv2.imwrite(str(path), frame[: min(h, 420), : min(w, 640)])
        probe = probe_strip(frame)
        lat = strip_lattice(frame)
        probe["tag"] = tag
        probe["path"] = str(path)
        probe["lattice"] = lat
        logger.write(event="strip_probe", **probe)
        # Only report magics we know, and only those the lattice could place: rows 0..3 have no
        # magic, and a count-keyed probe reports one row per width, so listing probe magics here
        # would look like half the strip is missing when it is not.
        magics = sorted({STRIP_ROW_MAGIC[i] for i in (lat or {}).get("rows", [])})
        print(
            f"[灯条] {tag}: 尺寸 {probe.get('shape')} 粉帽{len(probe.get('pink') or [])}"
            f" 青帽{len(probe.get('cyan') or [])} 认出的magic {magics} -> {path.name}",
            flush=True,
        )
        if lat is None:
            print(
                "[灯条] 一条自带 magic 的行都没看到：插件没画 / 没装 / 被别的窗口盖住了。"
                "请确认游戏窗口在最前面，然后游戏里输入 /script ReloadUI()",
                flush=True,
            )
        else:
            # Rows 0..3 carry no magic, so they can never appear in `rows`; only rows 4..10 can
            # be reported missing, and a missing one is a real hole in the strip.
            missing = [i for i in range(4, 11) if i not in lat["rows"]]
            print(
                f"[灯条] {lat['note']} 步距{lat['step']} 格距{lat['pitch']:g}"
                + (f" 缺第{'+'.join(map(str, missing))}行" if missing else " 带magic的7行齐全"),
                flush=True,
            )
    except Exception as exc:  # a diagnostic must never take the run down
        print(f"[灯条] 诊断失败: {type(exc).__name__} {exc}", flush=True)


def _visor_lost_coach_cmds(bot: CleanBot, frame, now: float, lost_since: float, last_req: float) -> tuple[list[Command], float]:
    """When VisorField lamp strip is missing/frozen >=15s, stop everything and ask LLM Coach on raw frame."""
    if frame is None or (now - lost_since) < 15.0:
        return [], last_req
    rec = bot.coach.poll_ready()
    if rec is not None and (rec.anomaly_kind != "VISOR_LOST" or last_req < lost_since
                            or now-last_req > 10):
        rec = None
    if rec is not None:
        fh, fw = frame.shape[:2]
        cmds: list[Command] = [Command(op="stop_all")]
        if rec.plan_type == "click_world":
            px = int(round(fw * float(rec.plan_args["fx"])))
            py = int(round(fh * float(rec.plan_args["fy"])))
            source = bot.recovery_frame
            if source is not None and source.shape == frame.shape:
                roi = (slice(max(0,py-20),py+20),slice(max(0,px-48),px+48))
                delta = cv2.absdiff(source[roi],frame[roi])
                if delta.mean() < 10 and rec.plan_args.get("button","left") == "left":
                    cmds.append(Command(op="mouse_click", button="left", x=px, y=py))
        elif rec.plan_type == "macro_keys":
            # No position feedback: never navigate or fight blind.
            if any(k == "ESC" for k, _ in rec.plan_args.get("keys", [])):
                cmds.append(Command(op="key_tap", key="ESC", hold_ms=70))
        elif rec.plan_type == "clear_and_unstuck":
            cmds.append(Command(op="key_tap", key="ESC", hold_ms=70))
        bot.recovery_frame = None
        print(f"[VISOR_LOST 教练] {rec.plan_type}: {rec.diagnosis}", flush=True)
        return cmds, now
    if not bot.coach.is_busy() and (now - last_req) >= 20.0:
        anom = ProgressAnomaly(
            kind="VISOR_LOST",
            zone_hash=0,
            x=0.0,
            y=0.0,
            level=bot.last_level,
            xp_pct=0,
            quests=0,
            kills=bot.kills,
            recent_states=[bot.last_step_state, "VISOR_LOST"],
            detail=f"VisorField 灯条丢失或心跳冻结已达 {now - lost_since:.0f} 秒，疑似遮挡/掉线/弹窗，停步呼叫大模型",
            detected_at=now,
        )
        if not bot.coach.request_async(anom, frame):
            return [], last_req
        bot.recovery_frame = frame.copy()
        print(f"[COACH_WAIT] VisorField 异常超过 {now - lost_since:.0f}s，已停步呼叫大模型诊断...", flush=True)
        return [Command(op="stop_all")], now
    return [], last_req


class _JsonlLog:
    """Append-only jsonl writer with a size cap (a 15 Hz step log grows ~1.7 MB/min)."""

    def __init__(self, path: Path, *, max_mb: float = 64.0) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.step_id = 0
        self._path = path
        self._fp = path.open("a", encoding="utf-8", buffering=1)
        self.max_bytes = max(1, int(max_mb * 1024 * 1024))
        self._bytes = path.stat().st_size if path.exists() else 0

    def write(self, **fields) -> None:
        fields["run_id"] = self.run_id
        if self.step_id:
            fields["step_id"] = self.step_id
        fields["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        line = json.dumps(fields, ensure_ascii=False) + "\n"
        self._fp.write(line)
        self._bytes += len(line.encode("utf-8"))
        if self._bytes >= self.max_bytes:
            self._rotate()

    def _rotate(self) -> None:
        self._fp.close()
        previous = self._path.with_name(self._path.name + ".1")
        archive = self._path.parent / "archive"
        try:
            # Preserve the preceding segment before replacing .1. Rename on
            # the same volume to keep compression off the input loop.
            if previous.exists():
                archive.mkdir(exist_ok=True)
                name = f"{self._path.name}.{time.time_ns()}"
                previous.rename(archive / name)
            self._path.rename(previous)
        except OSError as exc:
            print(f"[日志] 轮转失败，继续追加并稍后重试 {exc}", file=sys.stderr)
        finally:
            self._fp = self._path.open("a", encoding="utf-8", buffering=1)
            # Count only new writes after a failed rotation, avoiding retries every frame.
            self._bytes = 0
        # Only our timestamped segments expire. Never touch user-named exports.
        cutoff = time.time_ns() - 7 * 86400 * 1_000_000_000
        for segment in archive.glob(self._path.name + ".*"):
            stamp = segment.suffix[1:]
            if len(stamp) == 19 and stamp.isdecimal() and int(stamp) < cutoff:
                try:
                    segment.unlink()
                except OSError as exc:
                    print(f"[日志] 旧归档清理失败 {exc}", file=sys.stderr)

    def close(self) -> None:
        self._fp.close()


class _DebugFrameRecorder:
    """Saves lightweight annotated 640x480 JPEGs on key visual/stuck events (ring-buffered)."""

    def __init__(self, out_dir: Path | None, *, max_files: int = 80, max_raw: int = 2000) -> None:
        self.out_dir = out_dir
        self.max_files = max_files
        self.max_raw = max(180, int(max_raw))
        self.seq = 0
        self.last_heartbeat_at = -100.0
        self._written: list[Path] = []
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            existing = sorted(self.out_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
            self._written = existing[-max_files:]
            for old in existing[:-max_files]:
                try:
                    old.unlink()
                except OSError:
                    pass

    def raw(self, frame, run_id, step_id):
        """Keep unannotated frames readable for lamp decoding and marker review."""
        if self.out_dir is None:
            return None
        folder = self.out_dir / "raw"
        folder.mkdir(exist_ok=True)
        if not hasattr(self, "_raw_files"):
            self._raw_files = sorted(folder.glob("quest-*.jpg"))
        path = folder / f"quest-{run_id}-{step_id:07d}.jpg"
        ok, data = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return None
        path.write_bytes(data.tobytes())
        self._raw_files.append(path)
        while len(self._raw_files) > self.max_raw:
            self._raw_files.pop(0).unlink(missing_ok=True)
        return path.as_posix()

    def maybe_save(self, frame, bot: CleanBot, res, now: float, *, force_tag: str = "") -> str | None:
        if self.out_dir is None or frame is None:
            return None
        key_state = res.state in ("COACH", "SLOPE_CLIMB", "DEEP_UNSTICK", "DEAD")
        heartbeat = (now - self.last_heartbeat_at) >= 12.0 and res.state not in ("WAIT", "REST")
        if not force_tag and not key_state and not heartbeat:
            return None
        self.last_heartbeat_at = now
        self.seq += 1
        fh, fw = frame.shape[:2]
        out_w, out_h = 640, 480
        vis = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        sx, sy = out_w / max(1.0, float(fw)), out_h / max(1.0, float(fh))
        diag = bot.last_diag or {}

        # 1. Draw OpenCV VFH obstacle corridor risks across mid-playfield
        scan = bot.last_visual_scan
        if scan is not None and scan.valid and getattr(scan, "sector_risks", None):
            n_sec = len(scan.sector_risks)
            bar_x0, bar_x1 = int(out_w * 0.14), int(out_w * 0.86)
            bar_y0, bar_y1 = int(out_h * 0.68), int(out_h * 0.72)
            sec_w = max(1, (bar_x1 - bar_x0) // max(1, n_sec))
            for idx, risk in enumerate(scan.sector_risks):
                rx0 = bar_x0 + idx * sec_w
                rx1 = min(bar_x1, rx0 + sec_w - 2)
                color = (40, 200, 40) if risk < 0.55 else ((0, 200, 240) if risk < 0.78 else (30, 40, 235))
                cv2.rectangle(vis, (rx0, bar_y0), (rx1, bar_y1), color, -1)
                cv2.putText(vis, f"{risk:.2f}", (rx0 + 4, bar_y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (10, 10, 10), 1)
            steer_px = int(out_w * 0.5 + (scan.best_steer_deg / 45.0) * (out_w * 0.32))
            steer_px = max(20, min(out_w - 20, steer_px))
            cv2.arrowedLine(vis, (out_w // 2, bar_y0 - 4), (steer_px, bar_y0 - 28), (0, 255, 255), 2, tipLength=0.35)

        # 2. Draw detected quest markers (cyan) and enemy nameplates (red)
        for m in bot.quest_scan_cache[:6]:
            mx, my = int(m.cx * sx), int(m.cy * sy)
            bw, bh = max(8, int(m.bw * sx)), max(10, int(m.bh * sy))
            cv2.rectangle(vis, (mx - bw, my - bh), (mx + bw, my + bh), (255, 255, 0), 2)
            cv2.putText(vis, f"Q h={m.bh}", (mx - bw, max(14, my - bh - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
        for p in bot.last_plates_cache[:6]:
            px, py = int(p[0] * sx), int(p[1] * sy)
            cv2.rectangle(vis, (px - 22, py - 6), (px + 22, py + 6), (40, 40, 255), 2)

        # 3. Bottom diagnostic banner (ASCII for crisp cv2 font rendering).
        # It used to sit at the top, 64 px tall -- exactly over the lamp strip's rows 0..6, which
        # meant every saved debug frame hid the very rows that decide whether the strip decoded.
        # The strip lives in the top-left corner, so the banner goes to the bottom.
        band = out_h - 66
        cv2.rectangle(vis, (0, band), (out_w, out_h), (15, 15, 20), -1)
        hdg = diag.get("hdg")
        spd = diag.get("spd", 0.0)
        cv_s = diag.get("cv_scan") or {}
        mem = diag.get("mem") or {}
        line1 = (
            f"{res.state} Hdg={hdg} Spd={spd:.1f} CV={cv_s.get('c','-')}/{cv_s.get('l','-')}/{cv_s.get('r','-')} "
            f"dead={int(bool(cv_s.get('dead')))} M={len(diag.get('markers',[]))} P={len(diag.get('plates',[]))}"
        )
        goal = diag.get("vlm_goal") or {}
        det = diag.get("detour") or {}
        line2 = (
            f"Goal={goal.get('kind','-')}({goal.get('dist_yd','-')}yd,{goal.get('src','-')}) "
            f"Det={det.get('hdg','-')}({det.get('rem_s','-')}s) "
            f"VLM={mem.get('vlm_calls',0)} Skip={mem.get('skips',0)} Rec={mem.get('recalls',0)} Tok={mem.get('vlm_tok',0)}"
        )
        plan = diag.get("plan") or {}
        if plan.get("destination"):
            line2 = (f"{plan['phase']} {plan['destination']} {plan['distance_yd']}yd via {plan['waypoint']} "
                     f"stalled={plan.get('stalled_s')}s bypass={plan.get('bypass') or '-'}")
        cv2.putText(vis, line1[:92], (6, band + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, line2[:92], (6, band + 37), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 240, 180), 1, cv2.LINE_AA)
        # 4. Gate banner (ASCII only: cv2's Hershey font cannot render Chinese).
        g = diag.get("gates") or {}
        tg = diag.get("target") or {}
        vt = diag.get("vitals") or {}
        line3 = (
            f"next={g.get('next_in','-')} acq={g.get('acquire_cd','-')} "
            f"stuck={g.get('stuck_s','-')}s/net{g.get('stuck_net','-')} esc={g.get('escape_in','-')}s "
            f"TAB={g.get('tabs',0)} pick={g.get('picked',0)}/{g.get('q_pick',0)}q "
            f"skip={g.get('q_skip',0)}/{g.get('far',0)}far adds={g.get('adds',0)}/{g.get('add_retreats',0)}r "
            f"tgt={int(bool(tg.get('live')))}/{int(bool(tg.get('suit')))}/{int(bool(tg.get('melee')))} "
            f"thp={tg.get('thp','-')} hp={vt.get('hp','-')}"
        )
        cv2.putText(vis, line3[:116], (6, band + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 210, 120), 1, cv2.LINE_AA)

        tag = (force_tag or res.state).replace("/", "_")[:24]
        ts_str = datetime.now().strftime("%H%M%S")
        fname = self.out_dir / f"f{self.seq:04d}_{ts_str}_{tag}.jpg"
        cv2.imwrite(str(fname), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        self._written.append(fname)
        while len(self._written) > self.max_files:
            old = self._written.pop(0)
            try:
                old.unlink()
            except OSError:
                pass
        return str(fname.as_posix())


def _format_vision_event(ev: dict) -> str:
    kind = ev.get("event", "")
    if kind == "bypass_transfer":
        basis = {"local_pair": "本地验证", "local_counterexample": "本地反例，撤回偏好",
                 "cross_zone": "跨地图支持",
                 "other_sites": "其他地点支持" if ev["preferred"] == 125 else "沿用默认顺序"}
        flank = "另一侧" if ev["chosen"] < 0 else "首选侧"
        selected = "回头" if ev["chosen"] == 180 else f"{flank}{abs(ev['chosen'])}°"
        return (f"  [绕行选择] {basis.get(ev['basis'], ev['basis'])}，支持斜后 {ev['support']} 处，"
                f"反例 {ev['against']} 处，优先 {ev['preferred']}°，实际{selected}")
    if kind == "bypass_lesson":
        outcome = "成功" if ev["success"] else "失败"
        tag = "延伸" if ev.get("extended") else ""
        return f"  [绕行学习] {ev['pos']} 首选侧 {ev['angle']}°{tag} {outcome}，依据 {ev['reason']}"
    if kind == "bypass_cancelled":
        reason = "动作中断" if ev["reason"] == "interrupted" else "反馈过期"
        return f"  [绕行取消] {reason}，本次不计成败"
    if kind == "wall_extension":
        cnt = ev.get("count", 1)
        return f"  [沿墙继续#{cnt}] 已横移 {abs(ev['lateral_yd'])} 码，回到原路线时碰壁，沿 {ev['bearing']:.0f}° 再探一次"
    if kind == "habit_transfer":
        basis_map = {"local_pair": "本地验证", "local_counterexample": "本地反例，撤回偏好",
                     "other_sites": "同区多点支持", "cross_zone": "跨地图支持"}
        b = basis_map.get(ev.get("basis", ""), ev.get("basis", ""))
        return (f"  [避障习惯] {ev['family']}({ev['context']}) {b} -> {ev['chosen']}")
    if kind == "habit_lesson":
        outcome = "成功" if ev["success"] else "失败"
        return f"  [习惯学习] {ev['family']} {ev['pos']} {ev['action']} {outcome}，依据 {ev['reason']}"
    if kind == "policy_override":
        return (f"  [策略拦截] {ev['anomaly']} 避开零胜策略 {ev['original']}({ev['fail_sites']}处/{ev['scope']})，"
                f"改用 {ev['chosen']}({ev['basis']})")
    if kind == "policy_transfer":
        return (f"  [策略迁移] {ev['anomaly']} 采用 {ev['policy']}({ev['basis']}，"
                f"胜{ev['win_sites']}/败{ev['fail_sites']}地点)")
    if kind == "indoor_wall_escape":
        return f"  [室内破局] 顶墙转向无收敛，朝 {ev['key']} 大转 {ev['hold_ms']}ms 重算出口"
    if kind == "coach_prior_failures":
        return f"  [历史失败] {ev['kind']} 同类动作零成功的地点数 {ev['sites']}，不计入本轮失败"
    if kind == "scene_verified":
        return f"  [经验验证] {ev['entry_id']} 沿建议方向实际推进 {ev['gain_yd']} 码"
    if kind == "edge_corrected":
        return f"  [地图纠错] 实际穿过 {ev['edge']}，撤销该方向受阻记录"
    if kind == "recipe_verified":
        return (f"  [脱困复核] {ev['recipe']} 成功={ev['succeeded']} 净移动={ev['moved_yd']}码 "
                f"连续失败={ev['consecutive_failures']} 可复用={ev['eligible']}")
    if kind == "target_changed":
        return f"  [目标变化] 序号 {ev['previous']} → {ev['current']}，重新核对距离和朝向"
    if kind == "vlm_scout":
        tok = ev.get("tokens") or {}
        t_str = f"tok={tok.get('total',0)}(hit={tok.get('cached',0)})" if tok else "tok=0"
        if ev.get("error"):
            return f"  [VLM看图失败 {ev.get('latency_ms',0):.0f}ms] {ev.get('error')}"
        tag = f"/{ev.get('request_tag')}" if ev.get("request_tag") and ev.get("request_tag") != "scout" else ""
        fl = f" floor={ev.get('floor_hint')}" if ev.get("floor_hint") and ev.get("floor_hint") != "unknown" else ""
        hyp = f" | 推理:{ev.get('hypothesis')}" if ev.get("hypothesis") else ""
        return (
            f"  [VLM看图{tag} {ev.get('latency_ms',0):.0f}ms | {t_str} | {ev.get('action')}] "
            f"kind={ev.get('kind')} rel={ev.get('rel_deg')}° dist={ev.get('dist_yd')}yd "
            f"hdg={ev.get('hdg')}°{fl} -> {ev.get('description','')}{hyp}"
        )
    if kind == "vlm_directive_start":
        fl = f" 楼层={ev.get('floor')}" if ev.get("floor") and ev.get("floor") != "unknown" else ""
        hyp = f" | 假设:{ev.get('hypothesis')}" if ev.get("hypothesis") else ""
        return (
            f"  [VLM高优指令接管] {ev.get('kind')} 朝向{ev.get('bearing')}°(偏{ev.get('rel_deg'):+.0f}°) "
            f"步距{ev.get('dist_yd')}码{fl} -> {ev.get('description','')}{hyp}"
        )
    if kind == "vlm_quest_dispatch":
        return (
            f"  [VLM异步思考] 触发={ev.get('trigger')} 阶段={ev.get('phase')} 楼层={ev.get('floor')} "
            f"距目标={ev.get('dist_yd')}码（后台思考中，程序继续运行）"
        )
    if kind == "quest_access_learned":
        return (
            f"  [建筑寻人记忆] 目标{ev.get('target')} 入口{ev.get('entry')} 朝向{ev.get('bearing')}° "
            f"楼层={ev.get('floor')} 路径={ev.get('steps')} (胜{ev.get('wins')}次)"
        )
    if kind == "vlm_skip":
        return f"  [视觉省流·跳过] sim={ev.get('sim')} 画面大差不差沿用主目标 (累计跳过{ev.get('skips')}次)"
    if kind == "vlm_recall":
        return (
            f"  [视觉记忆·复用] {ev.get('entry_id')} sim={ev.get('sim')} 胜{ev.get('wins')} "
            f"kind={ev.get('kind')} rel={ev.get('rel_deg')}° dist={ev.get('dist_yd')}yd -> {ev.get('description','')}"
        )
    if kind == "vlm_evict":
        return f"  [视觉记忆·淘汰] {ev.get('entry_id')} 触发={ev.get('reason')} evicted={ev.get('evicted')} -> 已唤醒视觉模型重看"
    if kind == "structural_recall":
        mir = "镜像" if ev.get("mirrored") else "正向"
        return (
            f"  [结构记忆·跨皮复用] {ev.get('habit_id')}({ev.get('archetype')}/{mir}) "
            f"sim={ev.get('sim')} {ev.get('sites',0)}处胜{ev.get('wins',0)} "
            f"kind={ev.get('kind')} rel={ev.get('rel_deg')}° dist={ev.get('dist_yd')}yd -> {ev.get('description','')}"
        )
    if kind == "structural_lesson":
        src = "复核" if ev.get("source") == "recall" else "提炼"
        arch = f" {ev.get('archetype')}" if ev.get("archetype") else ""
        sites = f" {ev.get('sites')}处" if ev.get("sites") is not None else ""
        return (
            f"  [结构记忆·{src}] {ev.get('habit_id')}{arch}{sites} kind={ev.get('kind')} "
            f"实际推进 {ev.get('gain_yd')} 码"
        )
    if kind == "structural_evict":
        return (
            f"  [结构记忆·局部撤回] {ev.get('habit_id')} 触发={ev.get('reason')} "
            f"evicted={ev.get('evicted')}"
        )
    if kind == "vision_calibrated":
        lbl = "阻挡" if ev.get("label") else "可通"
        st = "已生效" if ev.get("ready") else "积累中"
        return (
            f"  [OpenCV自校准] {ev.get('reason')} 实测={lbl} "
            f"原判={ev.get('prior_risk')}->概率={ev.get('new_prob')} "
            f"(正{ev.get('pos_n',0)}/负{ev.get('neg_n',0)} · {st})"
        )
    if kind == "terrain_slip":
        action = "沿坡绕行" if ev["via"] else "重选路线"
        return f"  [地形反馈] 前向 {ev['forward']:+.1f} 码，横向 {ev['lateral']:+.1f} 码，{action}"
    if kind == "terrain_end":
        return "  [地形反馈] 完成绕坡，恢复原目标" if ev["reached"] else "  [地形反馈] 绕坡受阻"
    if kind == "cave_return_start":
        source = "本次进洞轨迹" if ev["source"] == "trace" else "历史通行记录"
        return f"  [夜行蜘蛛洞穴] 从 {ev['pos']} 沿{source}返回洞口，再去 {ev['receiver']}"
    if kind == "cave_mouth_reached":
        return f"  [夜行蜘蛛洞穴] 已到达洞外路点 {ev['pos']}，沿山路返回交任务"
    if kind == "corpse_route":
        return f"  [跑尸路线] 起点 {ev['pos']}，途经 {ev['points']}，终点 {ev['goal']}"
    if kind == "east_crossed":
        return f"  [跑尸通道] 已绕过丧钟镇东侧木墙，记录通行位置 {ev['pos']}"
    if kind == "corpse_bypass":
        return f"  [跑尸绕障] {ev['pos']} 第 {ev['attempt']} 次改道，经 {ev['via']}"
    if kind == "corpse_vis_bypass":
        side = "右" if ev["side"] > 0 else "左"
        kind_zh = "满屏障" if ev["dead_end"] else "阻挡"
        return (f"  [跑尸前瞻] 前方{kind_zh}(中{ev['center']:.2f}/左{ev['left']:.2f}/右{ev['right']:.2f})"
                f" 提前向{side}绕行，经 {ev['via']}")
    if kind == "corpse_pin":
        return f"  [跑尸卡住] {ev['pos']} {ev['window']:.1f}秒仅移动{ev['moved']:.2f}码，立即侧向绕行"
    if kind in ("corpse_stalled", "corpse_rez_failed"):
        return f"  [跑尸暂停] {ev['pos']} 距尸体 {ev['distance']:.1f} 码，停止重复操作"
    if kind == "corpse_recovered":
        return f"  [复活确认] {ev['pos']}，恢复任务"
    if kind == "combat_reacquire":
        return f"  [重新锁定攻击者] 自身 {ev['hp']}%，原目标 {ev['target_hp']}%，第 {ev['tries']} 次"
    if kind == "field_attack_result":
        received = {True: "已收到", False: "未确认", None: "无回执数据"}[ev["received"]]
        return (f"  [开怪反馈] {ev['result']}，点击 {ev['clicks']} 次，插件{received}，"
                f"自动攻击={ev['armed']}，目标血量 {ev['hp']}，耗时 {ev['elapsed']} 秒")
    if kind == "field_skip":
        return f"  [换搜索点] {ev['reason']}，{ev['failed']} 冷却 {ev['cooldown']} 秒，下一处 {ev['goal']}"
    if kind == "box_scan":
        if ev.get("kind") == "grave":
            return f"  [寻找玛拉的坟墓] {ev['pos']} 待核对 {len(ev['candidates'])} 个位置"
        return (f"  [搜箱] {ev['pos']} 已学 {ev['learned']} 处，外观匹配 {ev['matches']}，"
                f"待核对 {len(ev['candidates'])} 个位置")
    if kind == "box_pickup_start":
        return f"  [开始拾取] {ev['pos']} 像素 {ev['pixel']} 剩余 {ev['remaining']}"
    if kind == "box_pickup_result":
        return (f"  [拾取反馈] {ev['result']} {ev['origin']} → {ev['pos']}，"
                f"耗时 {ev['elapsed_s']} 秒，界面忙碌={ev['busy']}，剩余 {ev['remaining']}")
    if kind == "box_view_result":
        return (f"  [观察点] {ev['goal']} {ev['result']}，连续未取得进展 {ev['misses']} 次，"
                f"冷却 {ev['retry_s']} 秒")
    if kind == "indoor_wall_veto":
        return f"  [室内避障] {ev['pos']} 曾在 {ev['heading']}° 受阻，改走 {ev['alternate']}°"
    if kind == "turn_alias":
        return f"  [转向复核] 箭头读数 {ev['measured']}° 疑似误判，暂用预测朝向 {ev['predicted']}°"
    if kind == "rest_start":
        mana = f"，法力 {ev['mp']}%→{ev['mp_goal']}%" if ev['mp_goal'] else ""
        return f"  [坐下恢复] {ev['pos']} 生命 {ev['hp']}%→{ev['hp_goal']}%" + mana
    if kind == "rest_done":
        return f"  [恢复结束] 生命 {ev['hp']}%，重新观察周围"
    if kind == "fight_cost":
        mana = f"，法力消耗 {ev['last'][1]}%，下限 {ev['mp_min']}%" if ev['mp_min'] else ""
        return f"  [战后评估] 生命损失 {ev['last'][0]}%，下次开怪下限 {ev['hp_min']}%" + mana
    if kind == "pull_back":
        place = "接近前的位置" if ev['source']=="approach" else "最近清理过的位置"
        return f"  [引怪回撤] 返回{place} {ev['goal']}，剩 {ev['distance']} 码，附近姓名板 {ev['nearby']}"
    if kind == "camp_approach":
        return f"  [接近目标] {ev['pos']} 可见 {ev['visible']}，已确认 {ev['level']} 级任务怪，偏角 {ev['err']}°"
    if kind == "camp_abort":
        return (f"  [停止追击] {ev['steps']} 步移动 {ev['moved']} 码，可见 {ev['visible']}，"
                f"任务目标有效={ev['target']} 视线受阻={ev['los']} 位移不足={ev['stalled']} "
                f"微调={ev.get('corrections',0)} 收到试砍回执={ev.get('received')} 超时={ev.get('expired')} "
                f"对准转向={ev.get('aim_turns',0)} 连续无改善={ev.get('aim_misses',0)} "
                f"转向受阻={ev.get('aim_stalled',False)} 距离或视线冲突={ev.get('conflict',False)}")
    if kind == "camp_clear":
        return (f"  [清理后推进] 接战点 {ev['contact']}，击杀点 {ev['kill']}，"
                f"接下来 {ev['seconds']} 秒内优先探索附近的 {len(ev['goals'])} 个位置")
    if kind == "camp_leg":
        reason = {"arrived":"到达观察点","dense":"出现怪群，停止推进","blocked":"通路受阻"}[ev["result"]]
        return f"  [扩大搜索] {ev['pos']} {reason}"
    if kind == "attacker_switch":
        action = "近战接敌" if ev["melee"] else "转向并接近"
        return f"  [接战] 仍被{ev['level']}级怪攻击，当前血量{ev['hp']}%，{action}"
    if kind == "unmapped_objective":
        return f"  [未映射任务] 编号 {ev['key']}，剩余 {ev['remaining']}，起点 {ev['origin']}"
    if kind == "objective_probe":
        return f"  [分区搜索] 任务 {ev['key']}，从 {ev['pos']} 前往 {ev['goal']}"
    if kind == "corpse_replan":
        return f"  [跑尸重规划] 第{ev['attempt']}次，从 {ev['pos']} 重新规划至 {ev['goal']}"
    if kind == "arren_return":
        return f"  [交付改道] 阿伦北侧受阻，从 {ev['pos']} 改走西侧通路"
    if kind == "camp_selected":
        return f"  [Tab 确认] 第{ev['tries']}次选中{ev['level']}级任务怪，高亮血条 x={ev['x']}"
    if kind == "camp_observe":
        return f"  [外围观察] 位置 {ev['pos']} 可见 {ev['visible']}（暗血条 {ev.get('dim',0)}），疑似落单 {ev['isolated']}"
    if kind in ("repair_start","repair_done"):
        return f"  [装备] {'开始寻找修理商' if kind=='repair_start' else '耐久告警解除'} {ev['pos']}"
    if kind == "repair_request":
        return f"  [装备] 请求全部修理，第 {ev['attempt']} 次，等待耐久确认"
    if kind == "field_target":
        return f"  [任务区域] {ev.get('purpose',ev['kind'])} 目标 {ev['goal']}，当前位置 {ev['pos']}"
    if kind == "field_progress":
        return f"  [任务进展] 编号 {ev['key']} 剩余 {ev['remaining']}，位置 {ev['pos']}"
    if kind == "indoor_stalled":
        return f"  [室内停滞] 45 秒没有发现新区域，已探索 {ev['cells']} 格，位置 {ev['pos']}"
    if kind == "indoor_contact":
        return f"  [室内受阻] {ev['pos']} 朝向 {ev['heading']}°，标记障碍并重选通道"
    if kind == "indoor_replan":
        return f"  [室内重规划] 最远移动 {ev['moved']} 码，保留墙体记录"
    if kind == "quest_exit_start":
        return f"  [出门] 路线 {ev['source']}，{len(ev['route'])} 个路点，出门后恢复 {ev['resume']}"
    if kind == "door_clearance":
        return f"  [穿过门框] 室内末点 {ev['inside']}，当前位置 {ev['pos']}，继续到 {ev['goal']} 再转向"
    if kind == "quest_exit_done":
        return f"  [出门完成] 小地图已确认室外，位置 {ev['pos']}，恢复 {ev['resume']}"
    if kind == "quest_exit_blocked":
        return f"  [出门受阻] {ev['waypoint']}，第 {ev['attempt']} 次，位置 {ev['pos']}"
    if kind == "quest_entry_gate":
        return f"  [通过入口] {ev['gate']}，横向偏差 {ev['lateral']:+.2f} 码，位置 {ev['pos']}"
    if kind == "quest_entry_retry":
        return f"  [重新对齐] {ev['reason']}，第 {ev['attempt']} 次，位置 {ev['pos']}"
    if kind == "quest_bypass_verified":
        outcome = "已接回原路线" if ev["success"] else "未靠近，记为失败方向"
        return f"  [绕行复核] {ev['waypoint']} 净靠近 {ev['gain_yd']:+.1f} 码，{outcome}"
    if kind == "heading_recovered":
        return f"  [朝向恢复] 静止多帧一致，朝向 {ev['heading']}°"
    if kind == "quest_wall_veto":
        return f"  [避免折返] {ev['reason']}，拒绝 {ev['bearing']}°，改走 {ev['alternate']}°"
    if kind == "quest_contact":
        return f"  [前进受阻] 位置 {ev['pos']}，朝向 {ev['heading']}°，记录至障碍地图"
    if kind == "quest_lane_change":
        target = f"改走通道{ev['lane']}" if ev["lane"] is not None else "候选通道用尽，按障碍地图重规划"
        return f"  [改道] 通道{ev['failed']}受阻，{target}"
    if kind == "quest_crossed":
        return f"  [通过南侧] 通道{ev['lane']}，已到 {ev['pos']}"
    if kind == "quest_route_stalled":
        return f"  [导航停滞] 路点 {ev['waypoint']}，最近 {ev['best_yd']} 码，暂停30秒"
    if kind == "quest_bypass":
        source = "视觉模型" if ev["source"] == "vision" else "本地"
        return f"  [任务绕行] 第{ev['attempt']}次 · {source}选择临时路点 {ev['via']}，保留原目的地"
    if kind == "quest_blacklist":
        return f"  [黄标拉黑] ({ev.get('cx')},{ev.get('cy')}) h={ev.get('bh')}px 原因={ev.get('reason')}"
    if kind == "goal_dropped":
        return f"  [放弃不可达目标] kind={ev.get('kind')} src={ev.get('source')} 遇障{ev.get('reroutes')}次 -> {ev.get('description','')}"
    if kind == "indoor_false_alarm":
        at = ev.get("at") or [0.0, 0.0]
        return (
            f"  [假室内熔断] ({at[0]:.2f},{at[1]:.2f}) 6.5s 只挪 {ev.get('best_yd')} 码 "
            f"-> 放弃找门，{ev.get('cooldown_s', 0):.0f}s 内不再尝试（第{ev.get('n')}次）"
        )
    if kind == "addon_stale":
        return (
            f"  [插件过旧] 队列 {ev.get('quests')} 个任务，但 {ev.get('seconds', 0):.0f}s 内收不到任务进度行"
            f"（q_kill/q_rem 全空）-> 任务导航与任务怪识别处于降级状态，"
            f"请重装 VisorField（sync_visorfield.cmd）并在游戏内 /script ReloadUI()"
        )
    return f"  [视觉事件] {ev}"


def _format_status_line(res, summary: dict, bot: CleanBot) -> str:
    diag = bot.last_diag or {}
    hdg = diag.get("hdg")
    hdg_s = f"{hdg:>5.1f}°" if hdg is not None else "  None"
    spd = diag.get("spd", 0.0)
    cv_s = diag.get("cv_scan")
    cv_str = f"CV:{cv_s['c']:.2f}/{cv_s['l']:.2f}/{cv_s['r']:.2f}{'!' if cv_s.get('dead') else ''}" if cv_s else "CV:-"
    m_cnt = len(diag.get("markers") or [])
    p_cnt = len(diag.get("plates") or [])
    mem = diag.get("mem") or {}
    plan = diag.get("plan")
    intent = ""
    if plan:
        phase = {"pickup": "接任务", "turnin": "交任务", "kill": "击杀任务",
                 "objective": "执行任务", "explore": "探索升级", "corpse": "跑尸复活", "repair": "装备修理"}[plan["phase"]]
        detail = plan.get("waypoint") or plan.get("receiver") or ""
        if plan.get("destination"):
            detail = f"{plan['destination']} 距{plan['distance_yd']:.0f}码 · 经{detail}"
            if plan.get("lane") is not None:
                detail += f" · 通道{plan['lane']}"
            if plan.get("bypass"):
                detail += " · 绕行中"
        if plan["phase"] in ("kill", "objective") and plan.get("remaining") is not None:
            detail = f"剩余{plan['remaining']}"
            if (plan.get("waypoint") or "").startswith("exit_"):
                detail += f" · 正在出门 {plan['waypoint']}"
        if (diag.get("terrain") or {}).get("via"):
            detail += " · 绕坡中"
        intent = f"目标Lv{plan['target_level']} → {phase} {detail} | "
    xp_text = "灵魂状态" if summary.get("ghost") else f"{summary['xp']:>2}%"
    head = (
        f"[{res.state:<13}] {intent}Lv{summary['lvl']}({xp_text}) HP:{summary['hp']:>3}% "
        f"Pos:({summary['x']:>5.2f},{summary['y']:>5.2f}) Hdg:{hdg_s} Spd:{spd:.1f} {cv_str} "
        f"M:{m_cnt} P:{p_cnt} VLM:{mem.get('vlm_calls',0)}(省{mem.get('skips',0)}/复{mem.get('recalls',0)}) "
        f"K:{bot.kills} W:{int(bot.w_held)} | {res.reason}"
    )
    why = diag.get("why")
    return f"{head}\n    ↳ {why}" if why else head


def _run_recorder(args: argparse.Namespace) -> int:
    from visor.agent.capture import MsseCapture
    from visor.executor.windows_local import Desktop

    out_path = Path(args.record_graph)
    graph = NavGraph.load(out_path) if out_path.is_file() else NavGraph()
    rec = NavGraphRecorder(graph, step_dist=args.step_dist, merge_dist=args.merge_dist)
    rec.set_mode(args.start_kind, min_lvl=args.min_lvl, max_lvl=args.max_lvl)
    roi = _parse_roi(args.roi)

    desktop = Desktop()
    desktop.physical_pixels()
    print("============================================================", flush=True)
    print(f"  路网录制模式 -> {out_path}", flush=True)
    print(f"  已有节点: {len(graph.nodes)} | 当前标注类型: [{rec.current_kind}] (Lv{rec.min_lvl}-{rec.max_lvl})", flush=True)
    print("  操作方法（在魔兽窗口正常手动走路，脚本绝不发键鼠）：", flush=True)
    print("    F6 = 切换为【刷怪区 grind】   F7 = 切换为【道路/门洞 road】", flush=True)
    print("    F8 = 在脚下打一个【任务NPC标记】   F9 = 立即保存   F12 = 保存并退出", flush=True)
    print("============================================================", flush=True)

    prev_keys = {vk: False for vk in (VK_F6, VK_F7, VK_F8, VK_F9, VK_F12)}
    added_since_save = 0
    cap = None
    cap_region = None

    def edge_pressed(vk: int) -> bool:
        down = bool(desktop.user.GetAsyncKeyState(vk) & 0x8000)
        fired = down and not prev_keys[vk]
        prev_keys[vk] = down
        return fired

    try:
        while True:
            if edge_pressed(VK_F12):
                graph.save(out_path)
                print(f"[完成] 已保存路网 ({len(graph.nodes)} 节点) 到 {out_path}", flush=True)
                return 0
            if edge_pressed(VK_F6):
                rec.set_mode("grind")
                print("[模式] 切换为 -> [grind 刷怪区]", flush=True)
            if edge_pressed(VK_F7):
                rec.set_mode("road")
                print("[模式] 切换为 -> [road 道路/门洞]", flush=True)
            if edge_pressed(VK_F9):
                graph.save(out_path)
                added_since_save = 0
                print(f"[保存] 已保存 {len(graph.nodes)} 节点 -> {out_path}", flush=True)

            if desktop.foreground_exe().casefold() != "wow.exe":
                time.sleep(0.2)
                continue

            hwnd = desktop.user.GetForegroundWindow()
            region = desktop.region(hwnd)
            if not region:
                time.sleep(0.2)
                continue
            if cap is None or cap_region != region:
                if cap is not None:
                    cap.close()
                cap = MsseCapture(region)
                cap_region = region

            frame = _crop(cap.grab(), roi)
            snap = decode_lamp_frame(frame, robust=True)
            if snap is None or not snap.has_coords:
                time.sleep(0.15)
                continue

            if edge_pressed(VK_F8):
                node = rec.mark_npc(snap.x, snap.y, snap.zone_hash)
                graph.save(out_path)
                added_since_save = 0
                print(
                    f"[NPC标记] #{node.id} tag={node.tag} ({node.x:.2f}, {node.y:.2f}) 已保存",
                    flush=True,
                )
                time.sleep(0.15)
                continue

            node = rec.feed(snap.x, snap.y, snap.zone_hash)
            if node is not None:
                added_since_save += 1
                edge_cnt = sum(len(v) for v in graph.adj.values()) // 2
                print(
                    f"  + 节点 #{node.id:<3} [{node.kind:<5}] ({node.x:5.2f}, {node.y:5.2f}) "
                    f"| 总节点={len(graph.nodes)} 总边={edge_cnt}",
                    flush=True,
                )
                if added_since_save >= 10:
                    graph.save(out_path)
                    added_since_save = 0
            time.sleep(0.18)
    except KeyboardInterrupt:
        graph.save(out_path)
        print(f"\n[完成] 已保存路网 ({len(graph.nodes)} 节点) 到 {out_path}", flush=True)
        return 0
    finally:
        if cap is not None:
            cap.close()


def _record_stop(report, logger, actions):
    if actions:
        actions.recovery(Command(op="stop_all"), None, report.requested, report.finished, report.ok)
        actions.gap(report.reason)
    logger.write(event="input_preempted", reason=report.reason, released=report.ok,
                 detected_at=report.detected, requested_at=report.requested, finished_at=report.finished,
                 request_ms=round(1000 * (report.requested - report.detected), 2),
                 release_ms=round(1000 * (report.finished - report.requested), 2))


class ReleaseFailed(RuntimeError):
    """Foreground reattachment must not undo a failed safety stop."""


def _drain_stop(watch, bot, logger, actions, trace=None):
    report = watch.consume()
    if report:
        bot.interrupt_motion()
        bot.interrupt_observation()
        if trace:
            trace.gap()
        _record_stop(report, logger, actions)
        if not report.ok:
            raise ReleaseFailed("无法确认抢占后输入已释放")
    return report


def _admit_input_frame(watch, bot, snap, captured, logger, actions, trace=None):
    if watch.observe(snap, captured):
        return True
    report = _drain_stop(watch, bot, logger, actions, trace)
    # An incoming fight can authorize defense immediately, never an old walk.
    if report and report.reason == "combat" and snap.combat:
        return watch.observe(snap, captured)
    return False


def _recovery_sender(send, actions, captured, watch=None):
    if not actions and not watch:
        return send

    def emit(cmd):
        started = time.monotonic()
        success = False
        try:
            result = send(cmd)
            success = result is not False
            if success and watch and cmd.op in ("stop_all", "key_up"):
                watch.disarm()
            return result
        finally:
            if actions:
                actions.recovery(cmd, captured, started, time.monotonic(), success)
    return emit


def _emit_pc_batch(game, logger, res, frame, bot, actions=None):
    return _emit_batch(game.emit, logger, res, frame, bot, actions, pc=True)


def _emit_batch(send, logger, res, frame, bot, actions, *, pc=False, clock=None):
    """Preserve backend pacing. A rejected prerequisite cancels its entire suffix."""
    clock = clock or time
    completed = []
    elapsed_ms = []
    skipped = 0
    cancel_reason = None
    ids = actions.plan(res.commands, res.state, bot.quest_phase) if actions else None

    def emit(cmd, slot, *, strip_click=False, auxiliary=False, deadline=None):
        nonlocal cancel_reason
        detail = cmd.model_dump(exclude_none=True)
        attempts = 1
        success = False
        reason = None
        started = clock.monotonic()
        if deadline is not None and started >= deadline:
            cancel_reason = "frame_expired"
            return False
        if deadline is not None:
            cmd = cmd.with_deadline(deadline)
        try:
            try:
                if send(cmd) is False:
                    raise RuntimeError("输入执行失败，已中止后续命令")
            except RuntimeError as exc:
                # Only the addon's own strip can legitimately change the cursor.
                if not (pc and strip_click and "cursor" in str(exc)):
                    raise
                if deadline is not None and clock.monotonic() >= deadline:
                    cancel_reason = reason = "frame_expired"
                    return False
                attempts += 1
                if send(cmd) is False:
                    raise RuntimeError("输入重试失败")
            success = True
        except RuntimeError as exc:
            reason = str(exc)
            if reason in ("frame_expired", "renewal_denied", "combat_walk_blocked", "hold_conflict"):
                cancel_reason = reason
                return False
            if res.state == "SETUP":
                bot.setup_done = any(c["op"] == "mouse_click" for c in completed)
            if attempts == 2 and "cursor" in reason:
                cancel_reason = "strip_click_skipped"
                logger.write(event="strip_click_skipped", state=res.state, failed=detail,
                             reason=reason, streak=1)
                return False
            logger.write(event="input_interrupted", state=res.state, completed=completed,
                         failed=detail, reason=reason)
            raise
        finally:
            finished = clock.monotonic()
            if actions:
                if auxiliary:
                    actions.auxiliary(cmd, slot, started, finished, success, reason)
                else:
                    guard = actions.receipt(ids[slot], started, finished, "completed" if success else "failed",
                                            None if success else reason or "interrupted", attempts)
                    if cmd.op == "mouse_click":
                        bot.on_quest_click(ids[slot], guard, finished, success)
        completed.append(detail)
        elapsed_ms.append(round((finished - started) * 1000, 1))
        return True

    try:
        for i, cmd in enumerate(res.commands):
            if i and cmd.op not in ("key_up", "stop_all"):
                clock.sleep(.03)
            strip = (cmd.op == "mouse_click" and cmd.y is not None and cmd.y < 85
                     and (cmd.x is None or cmd.x < 460))
            deadline = actions.deadline(cmd) if actions else None
            if not emit(cmd, i, strip_click=strip, deadline=deadline):
                skipped = 1
                emit(Command(op="stop_all"), f"{i}.release", auxiliary=True)
                bot.w_held = False
                if cancel_reason != "strip_click_skipped":
                    if res.state == "SETUP":
                        bot.setup_done = any(c["op"] == "mouse_click" for c in completed)
                    bot.interrupt_observation()
                    if actions:
                        actions.gap(cancel_reason)
                logger.write(event="batch_cancelled", state=res.state, reason=cancel_reason,
                             remaining=len(res.commands)-i-1)
                break
            if cmd.op == "mouse_click":
                if pc:
                    clock.sleep(.04)
                if strip:
                    fh, fw = frame.shape[:2]
                    emit(Command(op="mouse_move", x=fw // 2, y=int(fh * .14)),
                         f"{i}.park", auxiliary=True)
            elif pc and cmd.op == "key_tap":
                clock.sleep(.02)
    except InputInterrupted:
        skipped = 1
        cancel_reason = "input_preempted"
        logger.write(event="batch_cancelled", state=res.state, reason=cancel_reason,
                     remaining=len(res.commands)-i-1)
    finally:
        if actions:
            actions.cancel(cancel_reason or "batch_interrupted")
    return dict(completed=completed, call_ms=elapsed_ms, skipped=skipped)


def _wait_next_tick(start, interval):
    """Each frame owns one interval. Overruns never build up catch-up ticks."""
    remaining = start + interval - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)


def _write_step(logger, res, bot, summary, diagnostic, debug_img=None):
    diag = bot.last_diag or {}
    if debug_img:
        diagnostic["debug_img"] = debug_img
    logger.write(event="step", **diagnostic, state=res.state, reason=res.reason,
                 why=diag.get("why", ""), kills=bot.kills, deaths=bot.deaths,
                 w_held=bot.w_held, snap=summary, diag=diag,
                 cmds=[c.model_dump(exclude_defaults=True, exclude_none=True) for c in res.commands])


def _dispatch_frame(watch, logger, bot, res, frame, snap, actions, now, captured, diagnostic, *, pc=False, trace=None):
    """Keep frame validation and command receipts ahead of optional JPEG work."""
    if not res.commands:
        return None, None
    started = time.monotonic()
    try:
        with watch.batch(bot):
            receipt = _emit_batch(watch.emit, logger, res, frame, bot, actions, pc=pc)
    except (RuntimeError, KeyboardInterrupt):
        # Preserve the source frame of a rejected or interrupted input. Never
        # wait for JPEG work on this path, which must release the device.
        _write_step(logger, res, bot, snap.to_summary(), diagnostic)
        raise
    finished = time.monotonic()
    delay = 0 if receipt["skipped"] else _settle_inputs(bot, res.commands, now, finished)
    if (not receipt["skipped"] and res.state == "LOOT"
            and any(c.op == "mouse_move" for c in res.commands)):
        bot.on_loot_mouse_moved(finished)
    if trace:
        if receipt["skipped"]:
            trace.gap()
        else:
            trace.receipt(receipt, bot.turn_rate_dps)
    return finished, dict(event="input_result", state=res.state, sample=snap.sample_seq,
                          settle_shift_ms=delay, **receipt,
                          frame_to_emit_ms=round((started-captured)*1000, 1),
                          batch_ms=round((finished-started)*1000, 1))


def _run_pc(
    args: argparse.Namespace,
    bot: CleanBot,
    logger: _JsonlLog,
    debug_rec: _DebugFrameRecorder,
    *,
    checkpoint_fn=None,
) -> int:
    from visor.executor.windows_local import Desktop
    from visor.games.foreground import ForegroundGame

    roi = _parse_roi(args.roi)
    desktop = Desktop()
    desktop.physical_pixels()
    nav_desc = "纯视觉双眼(零静态路网)" if bot.vision_first else f"节点={len(bot.graph.nodes)}"
    print(
        f"[PC模式 | mode={args.mode}] 等待切到 WoW.exe / WowClassic.exe 窗口... "
        f"{nav_desc} | Alt-Tab 暂停 | F12 退出",
        flush=True,
    )

    last_print = 0.0
    last_state = ""
    last_logged_state = ""
    seen_v2 = False
    v2_drop_streak = 0
    last_beat = None
    last_beat_at = time.monotonic()

    wow_exes = ("WoW.exe", "WowClassic.exe")
    wow_exes_cf = {e.casefold() for e in wow_exes}
    actions = QuestActions(logger, "pc") if args.mode == "quest" else None
    while not (desktop.user.GetAsyncKeyState(VK_F12) & 0x8000):
        fg_exe = desktop.foreground_exe().casefold()
        if fg_exe not in wow_exes_cf:
            time.sleep(0.25)
            continue

        game = ForegroundGame(desktop, wow_exes)
        watch = InputWatch(game.output, game.emit, clock=time.monotonic)
        samples = _SampleGate()
        bot.w_held = False  # fresh key state on every re-attach
        ui_rec = ModalRecovery(bot.experiences.ui_modals)
        last_beat = None
        last_beat_at = time.monotonic()
        print(f"[PC模式] 已接管 WoW {game.region}，开始运行。", flush=True)
        trace = QuestTrace() if args.mode == "quest" else None
        pause_reason = None
        manual_stop = False
        last_raw = -100.0
        last_observed = None
        logger.write(event="attach", backend="pc", mode=args.mode, target_level=args.target_level,
                     region=list(game.region), detailed=bool(trace), vision_first=bot.vision_first,
                     scout_enabled=bot.coach.has_vision, model=bot.coach.model)
        if trace:
            print(f"[任务诊断] 会话 {logger.run_id}，逐帧记录输入和反馈，每10秒汇总进度", flush=True)
        try:
            probe = game.strip_probe(roi) if hasattr(type(game), "strip_probe") else ()
            watch.start(*probe)
            snap_miss_streak = 0
            visor_lost_since: float | None = None
            visor_coach_req_at = -100.0
            strip_dumped = False
            strip_probe_at = -100.0
            strip_note_shown = ""
            beat_warned = False
            quest_hold: dict = {}
            while game.active():
                if desktop.user.GetAsyncKeyState(VK_F12) & 0x8000:
                    manual_stop = True
                    game.emergency_stop()
                    break
                _drain_stop(watch, bot, logger, actions, trace)
                now = time.monotonic()
                if trace:
                    logger.step_id += 1
                frame = _crop(game.capture.grab(), roi)
                grabbed = time.monotonic()
                recover = _recovery_sender(game.emit, actions, grabbed, watch)
                if frame is not None and not strip_dumped:
                    # One raw (un-annotated) copy of the strip on every start: when the lamp
                    # reader fails, this frame is the only way to tell "strip missing" from
                    # "strip scaled/positioned differently" without another round trip.
                    strip_dumped = True
                    _dump_strip(frame, logger, "startup")
                # Normal V2/V3 chains need no lattice. On a broken chain
                # decode_lamp_frame reconstructs it from this frame alone.
                snap = decode_lamp_frame(frame, robust=True)
                note = (snap.strip_note if snap is not None else "") or ""
                if note != strip_note_shown:
                    strip_note_shown = note
                    if note:
                        print(
                            f"[灯条] {note}：第 0~3 行没进画面，心跳和坐标读不到。"
                            "把游戏窗口放到最前、关掉压在左上角的东西，再 /script ReloadUI()",
                            flush=True,
                        )
                if snap is None:
                    snap_miss_streak += 1
                    _pause_for_lost_strip(bot, recover, logger, "strip_missing", snap_miss_streak)
                    if actions:
                        actions.gap("strip_missing")
                    if frame is not None and snap_miss_streak in (4, 40):
                        _dump_strip(frame, logger, f"strip_lost_{snap_miss_streak}")
                        try:
                            raw_dir = Path(args.debug_frames) / "raw"
                            raw_dir.mkdir(parents=True, exist_ok=True)
                            raw_lost = raw_dir / f"strip-lost-{logger.run_id}-{logger.step_id:07d}.jpg"
                            cv2.imwrite(str(raw_lost), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                            logger.write(event="strip_lost_frame", streak=snap_miss_streak, path=str(raw_lost))
                        except (OSError, cv2.error):
                            pass
                    if trace:
                        trace.gap()
                    if visor_lost_since is None:
                        visor_lost_since = now
                    acted, hold = _ui_modal_recovery(ui_rec, frame, now, recover, logger, bot.experiences)
                    if acted or hold:
                        time.sleep(0.10 if acted else 0.15)
                        continue
                    vcmds, visor_coach_req_at = _visor_lost_coach_cmds(
                        bot, frame, now, visor_lost_since, visor_coach_req_at
                    )
                    for vc in vcmds:
                        recover(vc)
                        if trace:
                            logger.write(event="recovery_input", command=vc.model_dump(exclude_none=True))
                        bot.w_held = False
                    time.sleep(0.15)
                    continue
                snap_miss_streak = 0
                visor_lost_since = None
                raw_snap = snap
                if snap.v2_ready:
                    seen_v2 = True
                    v2_drop_streak = 0
                elif seen_v2:
                    v2_drop_streak += 1
                    _pause_for_lost_strip(bot, recover, logger, "v2_missing", v2_drop_streak)
                    if actions:
                        actions.gap("v2_missing")
                    if v2_drop_streak == 5:
                        print("[灯条] 坐标或生命值持续缺失，已停步等待完整信号", flush=True)
                    if trace:
                        trace.gap()
                    time.sleep(0.05)
                    continue

                if not samples.accept(snap, now, bot, recover, logger):
                    if samples.stopped and trace:
                        trace.gap()
                        actions.gap("sample_stalled")
                    time.sleep(.04)
                    continue
                if not _admit_input_frame(watch, bot, snap, grabbed, logger, actions, trace):
                    continue
                if (bot.observation_lost or bot.quest_state.interruptions or snap.combat
                        or snap.player_ghost or snap.player_dead or snap.drowning):
                    quest_hold.clear()
                else:
                    snap = _hold_quest_fields(snap, quest_hold, now)
                if snap.sample_seq is not None or last_beat is None or snap.beat != last_beat:
                    last_beat = snap.beat
                    last_beat_at = now
                    beat_warned = False
                elif now - last_beat_at > 6.0:
                    # One line per stall, not one per loop: 22 identical warnings in the log said
                    # nothing a single warning with the strip geometry would not.
                    if not beat_warned:
                        beat_warned = True
                        why = (
                            f"（{snap.strip_note}：灯条上面几行没进画面）"
                            if snap.strip_note
                            else "（灯条是画着的，但心跳位一直是 0：插件比预期旧或主循环没在跑）"
                        )
                        print(f"[警告] VisorField 心跳超时 >6s，释放按键等待恢复{why}", flush=True)
                    # Say WHY, once per 20 s: a frozen beat has two very different causes (strip
                    # misread -> everything decodes as defaults, or addon stalled -> the strip is
                    # simply not painted) and the log cannot tell them apart without geometry.
                    if now - strip_probe_at > 20.0:
                        strip_probe_at = now
                        _dump_strip(frame, logger, "stall")
                    recover(Command(op="stop_all"))
                    bot.interrupt_observation()
                    if trace:
                        trace.gap()
                        actions.gap("beat_stalled")
                        logger.write(event="observation_gap", reason="beat_stalled", stopped=True)
                    bot.w_held = False
                    time.sleep(0.5)
                    continue

                decoded = time.monotonic()
                res = bot.step(snap, frame, now)
                decided = time.monotonic()
                summary = snap.to_summary()
                diagnostic = {}
                if trace:
                    last_observed = (snap, now)
                    nav, feedback = trace.observe(bot, snap, frame, now, logger.step_id, logger,
                                                  heading=bot.measured_heading)
                    actions.observe(logger.step_id, grabbed, raw_snap, nav["measured_deg"])
                    diagnostic = dict(nav=nav, feedback=feedback, scene=actions.scene, captured_at=grabbed,
                                      host_wall_s=perf_counter(), host_cpu_s=process_time(),
                                      sensors=trace.sensors(snap, raw_snap, now-last_beat_at),
                                      capture_ms=round((grabbed-now)*1000, 1), decode_ms=round((decoded-grabbed)*1000, 1),
                                      decision_ms=round((decided-decoded)*1000, 1))
                    trace.progress(logger, snap, res, now)
                    if bot.quest_travel.scout_at == now:
                        logger.write(event="quest_scout_request", waypoint=nav["route"][:1],
                                     measured_deg=nav["measured_deg"], pos=[snap.x, snap.y])
                _, input_result = _dispatch_frame(
                    watch, logger, bot, res, frame, snap, actions, now, grabbed, diagnostic, pc=True, trace=trace)
                if trace:
                    if (now - last_raw >= 2.0 or bot.quest_travel.scout_at == now or
                            (res.state in ("QUEST_NPC", "DIALOG", "ENGAGE", "COMBAT", "LOOT") and now-last_raw >= 0.6)):
                        last_raw = now
                        try:
                            diagnostic["raw_img"] = debug_rec.raw(frame, logger.run_id, logger.step_id)
                        except (OSError, cv2.error) as exc:
                            logger.write(event="raw_frame_error", reason=str(exc))
                force_img_tag = ""
                for vev in bot.vision_events:
                    print(_format_vision_event(vev), flush=True)
                    logger.write(**vev)
                    if vev.get("event") in ("vlm_scout", "vlm_directive_start", "quest_access_learned", "vlm_evict", "quest_blacklist", "quest_bypass",
                                               "quest_lane_change", "quest_crossed", "quest_route_stalled",
                                               "terrain_slip", "terrain_end", "quest_entry_gate", "quest_entry_retry",
                                               "quest_bypass_verified", "quest_exit_start", "door_clearance", "quest_exit_done",
                                               "quest_exit_blocked", "field_skip", "field_attack_result", "box_pickup_start", "box_pickup_result"):
                        force_img_tag = str(vev.get("event"))
                if res.state != last_state or now - last_print >= 1.2:
                    print(_format_status_line(res, summary, bot), flush=True)
                    last_print = now
                    last_state = res.state
                for outcome in bot.outcome_events:
                    logger.write(**outcome)
                debug_img = debug_rec.maybe_save(frame, bot, res, now, force_tag=force_img_tag)
                diag = bot.last_diag or {}
                # Log every tick that actually decides something: a command, a state change, or a
                # gate that VETOED an action (refused turn / aborted engage / skipped acquire).
                # Without the veto case the log jumps straight from "VISION_GOAL" to "VISION_GOAL"
                # and the reviewer cannot see why nothing happened in between.
                vetoed = any("veto" in t for t in diag.get("trace") or ())
                if (
                    trace is not None
                    or res.commands
                    or res.done
                    or res.state in ("COACH", "COACH_WAIT")
                    or debug_img
                    or vetoed
                    or res.state != last_logged_state
                    or getattr(args, "log_every", False)
                ):
                    last_logged_state = res.state
                    _write_step(logger, res, bot, summary, diagnostic, debug_img)

                if trace and input_result:
                    logger.write(**input_result)

                if res.done:
                    if res.state == "RECOVERY_EXHAUSTED":
                        print(f"[停止] {res.reason}", flush=True)
                        return 2
                    print(f"[完成] {res.reason} | 击杀 {bot.kills} 死亡 {bot.deaths}", flush=True)
                    return 0

                if checkpoint_fn is not None:
                    checkpoint_fn(now)

                _wait_next_tick(now, args.tick if args.tick > 0 else res.tick_hint)
        except ReleaseFailed:
            raise
        except RuntimeError as exc:
            pause_reason = str(exc)
        finally:
            bot.w_held = False
            watch.closed.set()
            release_at = time.monotonic()
            try:
                released = game.close()
            finally:
                watch.close()
            closed_at = time.monotonic()
            _drain_stop(watch, bot, logger, actions, trace)
            if isinstance(game.stop_report, tuple):
                _record_stop(Release(*game.stop_report), logger, actions)
            manual_stop = manual_stop or pause_reason == "F12" or game.stop_reason == "F12"
            bot.interrupt_observation()
            if actions:
                actions.recovery(Command(op="stop_all"), None, release_at, closed_at, released is True)
                actions.gap("F12" if manual_stop else pause_reason or "detached")
            if released is False:
                raise RuntimeError("关闭窗口会话时释放输入失败，停止重新接管")
            if trace and last_observed:
                trace.progress(logger, last_observed[0], None, last_observed[1], finish=True)
        if manual_stop:
            break
        if pause_reason is not None:
            print(f"[暂停] {pause_reason} — 切回魔兽自动继续，按 F12 退出。", flush=True)
            logger.write(event="pause", reason=pause_reason)
            time.sleep(0.5)

    print("[停止] 检测到 F12，已安全退出。", flush=True)
    logger.write(event="stop", reason="F12", kills=bot.kills, deaths=bot.deaths)
    return 0


def _run_rp2040(
    args: argparse.Namespace,
    bot: CleanBot,
    logger: _JsonlLog,
    debug_rec: _DebugFrameRecorder,
    *,
    checkpoint_fn=None,
) -> int:
    if not args.port:
        raise ValueError("rp2040 后端必须指定 --port（如 COM5 或 /dev/ttyACM0）")
    roi = _parse_roi(args.roi)
    homography = ScreenHomography.load(args.homography) if args.homography and Path(args.homography).is_file() else None
    cap = cv2.VideoCapture(args.camera)
    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开采集设备 camera={args.camera}")

    cam = LatestFrameCamera(cap, roi=roi, homography=homography, lock_auto=args.lock_camera).start()
    sample, _, last_frame_at = cam.read_latest(timeout=2.0)
    if sample is None:
        cam.close()
        raise RuntimeError(f"采集设备 camera={args.camera} 读帧失败")
    sh, sw = sample.shape[:2]

    cfg = ExecutorConfig(
        backend="rp2040",
        serial_port=args.port,
        serial_baud=args.baud,
        screen_w=sw,
        screen_h=sh,
    )
    cfg.mouse_path.enabled = False
    cfg.mash.enabled = False
    try:
        executor = RP2040Executor(cfg)
    except Exception:
        cam.close()
        raise
    executor.synchronous_ack = True
    last_input_end = 0.

    def send(cmd):
        nonlocal last_input_end
        reason = executor.execute_with_reason(cmd)
        if reason is not None:
            raise RuntimeError(reason)
        last_input_end = time.monotonic()
        return True

    hom_tag = f" homography={args.homography}" if homography else ""
    print(
        f"[J1900/RP2040 | mode={args.mode}] cam={args.camera} ({sw}x{sh}){hom_tag} port={args.port} | 后台实时抓帧 | Ctrl+C 退出",
        flush=True,
    )

    last_print = 0.0
    last_state = ""
    last_logged_state = ""
    seen_v2 = False
    v2_drop_streak = 0
    snap_miss_streak = 0
    visor_lost_since: float | None = None
    visor_coach_req_at = -100.0
    ui_rec = ModalRecovery(bot.experiences.ui_modals)
    last_beat = None
    last_beat_at = time.monotonic()
    stream_lost = False
    samples = _SampleGate()
    last_fid = -1
    actions = QuestActions(logger, "rp2040") if args.mode == "quest" else None
    watch = InputWatch(executor, send, clock=time.monotonic)
    try:
        watch.start(cam.peek_strip if hasattr(type(cam), "peek_strip") else None)
        if actions:
            logger.write(event="attach", backend="rp2040", mode=args.mode, detailed=True)
        while True:
            report = _drain_stop(watch, bot, logger, actions)
            if report:
                last_input_end = report.finished
            # Wait only until the next stall check. A duplicate must not
            # trigger a full-frame copy or advance observation freshness.
            wait = min(.05, max(0., last_frame_at + .45 - time.monotonic()))
            frame, fid, captured_at = cam.read_latest(timeout=wait, after_id=last_fid, copy=False)
            now = time.monotonic()
            if frame is not None and fid != last_fid:
                last_frame_at = captured_at
            if now - last_frame_at >= .45:
                if not stream_lost:
                    released = _recovery_sender(executor.execute, actions, None, watch)(Command(op="stop_all"))
                    last_input_end = time.monotonic()
                    if actions:
                        actions.gap("camera_stalled")
                    logger.write(event="camera_stalled", frame_id=last_fid, released=released)
                    if not released:
                        raise RuntimeError("采集卡断流，释放输入失败")
                    bot.w_held = False
                    bot.interrupt_observation()
                    stream_lost = True
                time.sleep(0.05)
                continue
            if frame is None or fid == last_fid:
                continue
            if stream_lost:
                logger.write(event="camera_resumed", frame_id=fid)
                stream_lost = False
            last_fid = fid
            if actions:
                logger.step_id += 1
            if captured_at <= last_input_end:
                logger.write(event="sample_skip", reason="captured_during_input", frame_id=fid)
                continue
            recover = _recovery_sender(send, actions, captured_at, watch)
            snap = decode_lamp_frame(frame, robust=True)
            if snap is None:
                snap_miss_streak += 1
                if visor_lost_since is None:
                    visor_lost_since = now
                _pause_for_lost_strip(bot, recover, logger, "strip_missing", snap_miss_streak)
                if actions:
                    actions.gap("strip_missing")
                acted, hold = _ui_modal_recovery(ui_rec, frame, now, recover, logger, bot.experiences)
                if acted:
                    bot.w_held = False
                if acted or hold:
                    time.sleep(0.10 if acted else 0.15)
                    continue
                vcmds, visor_coach_req_at = _visor_lost_coach_cmds(
                    bot, frame, now, visor_lost_since, visor_coach_req_at
                )
                for vc in vcmds:
                    if not recover(vc):
                        raise RuntimeError("观测恢复命令未完成，取消本批输入")
                    bot.w_held = False
                time.sleep(0.15)
                continue
            snap_miss_streak = 0
            visor_lost_since = None
            if snap.v2_ready:
                seen_v2 = True
                v2_drop_streak = 0
            elif seen_v2:
                v2_drop_streak += 1
                _pause_for_lost_strip(bot, recover, logger, "v2_missing", v2_drop_streak)
                if actions:
                    actions.gap("v2_missing")
                time.sleep(0.05)
                continue

            if not samples.accept(snap, now, bot, recover, logger):
                if actions and samples.stopped:
                    actions.gap("sample_stalled")
                time.sleep(.04)
                continue
            if snap.sample_seq is not None or last_beat is None or snap.beat != last_beat:
                last_beat = snap.beat
                last_beat_at = now
            elif now - last_beat_at > 6.0:
                print("[警告] J1900/VisorField 心跳超时 >6s，释放全部按键等待恢复", flush=True)
                if not recover(Command(op="stop_all")):
                    raise RuntimeError("心跳超时，释放输入失败")
                if actions:
                    actions.gap("beat_stalled")
                bot.w_held = False
                bot.interrupt_observation()
                time.sleep(0.5)
                continue

            if not _admit_input_frame(watch, bot, snap, captured_at, logger, actions):
                continue
            decoded = time.monotonic()
            res = bot.step(snap, frame, now)
            decided = time.monotonic()
            summary = snap.to_summary()
            diagnostic = {}
            if actions:
                heading = bot.measured_heading
                actions.observe(logger.step_id, captured_at, snap, heading)
                diagnostic = dict(frame_id=fid, scene=actions.scene, captured_at=captured_at,
                                  host_wall_s=perf_counter(), host_cpu_s=process_time(),
                                  frame_age_ms=round((now-captured_at)*1000, 1),
                                  decode_ms=round((decoded-now)*1000, 1),
                                  decision_ms=round((decided-decoded)*1000, 1),
                                  measured_deg=heading, sensors=QuestTrace.sensors(snap, snap, now-last_beat_at))
            finished, input_result = _dispatch_frame(
                watch, logger, bot, res, frame, snap, actions, now, captured_at, diagnostic)
            if finished is not None:
                last_input_end = finished
            force_img_tag = ""
            for vev in bot.vision_events:
                print(_format_vision_event(vev), flush=True)
                logger.write(**vev)
                if vev.get("event") in ("vlm_scout", "vlm_directive_start", "quest_access_learned", "vlm_evict", "quest_blacklist", "quest_bypass",
                                           "quest_entry_gate", "quest_entry_retry", "quest_bypass_verified",
                                           "quest_exit_start", "door_clearance", "quest_exit_done", "quest_exit_blocked", "field_skip", "field_attack_result", "box_pickup_start", "box_pickup_result"):
                    force_img_tag = str(vev.get("event"))
            if res.state != last_state or now - last_print >= 1.2:
                print(_format_status_line(res, summary, bot), flush=True)
                last_print = now
                last_state = res.state
            for outcome in bot.outcome_events:
                logger.write(**outcome)
            debug_img = debug_rec.maybe_save(frame, bot, res, now, force_tag=force_img_tag)
            diag = bot.last_diag or {}
            vetoed = any("veto" in t for t in diag.get("trace") or ())
            if (
                actions or res.commands
                or res.done
                or res.state in ("COACH", "COACH_WAIT")
                or debug_img
                or vetoed
                or res.state != last_logged_state
                or getattr(args, "log_every", False)
            ):
                last_logged_state = res.state
                _write_step(logger, res, bot, summary, diagnostic, debug_img)
            if input_result:
                logger.write(**input_result)
            if res.done:
                return 2 if res.state == "RECOVERY_EXHAUSTED" else 0
            if checkpoint_fn is not None:
                checkpoint_fn(now)
            _wait_next_tick(now, args.tick if args.tick > 0 else res.tick_hint)
    except KeyboardInterrupt:
        return 0
    finally:
        watch.closed.set()
        bot.w_held = False
        try:
            released = _recovery_sender(executor.execute, actions, None)(Command(op="stop_all"))
            _drain_stop(watch, bot, logger, actions)
            if actions:
                actions.gap("shutdown")
            if released is False:
                reason = executor.last_ack_error or "release_failed"
                logger.write(event="release_unconfirmed", backend="rp2040", reason=reason)
                raise RuntimeError(f"RP2040 停止时无法确认输入已释放 ({reason})")
        finally:
            try:
                watch.close()
                executor.close()
            finally:
                cam.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="WoW 1.12 极简路网图纯视觉机器人（PC 与 J1900+USB采集+RP2040 通用）"
    )
    p.add_argument("--record-graph", default=None, help="进入路网录制模式并保存到指定 JSON 文件")
    p.add_argument("--start-kind", choices=["road", "grind"], default="road", help="录制初始类型")
    p.add_argument("--min-lvl", type=int, default=1, help="录制节点的最低适用等级")
    p.add_argument("--max-lvl", type=int, default=10, help="录制节点的最高适用等级")
    p.add_argument("--step-dist", type=float, default=0.35, help="录制步长（地图百分比，0.35≈10码）")
    p.add_argument("--merge-dist", type=float, default=0.28, help="路口自动缝合距离")

    p.add_argument("--graph", default="profiles/wow-map/tirisfal.json", help="路网图 JSON 路径")
    p.add_argument("--obstacles", default="profiles/wow-map/obstacles.json", help="在线学习到的墙体/障碍网格文件")
    p.add_argument("--experiences", default="profiles/wow-map/experiences.json", help="持久化自学习经验库 JSON 路径")
    p.add_argument("--vision-memory", default="profiles/wow-map/vision_memory.json", help="OpenCV 视觉场景与怪物习惯记忆库 JSON 路径（零网格跨游戏复用）")
    p.add_argument("--sector-model", default="profiles/wow-map/sector_model.npz", help="OpenCV 9扇区可通行性在线自校准模型路径")
    p.add_argument("--minimap-model", default="profiles/wow-map/minimap_model.json", help="室外小地图2D地形在线自学习模型 JSON 路径")
    p.add_argument("--depth-model", default=str(DEFAULT_DEPTH_MODEL_PATH), help="异步单目3D深度 ONNX 模型路径（默认 Depth Anything V2 Small 量化版；缺失或慢机自动降级光流+小地图）")
    p.add_argument("--no-depth", action="store_true", help="显式关闭单目3D深度 ONNX 推理（低配 J1900 推荐，自动使用小地图2D+光流3D）")
    p.add_argument("--env-file", default=".env", help="大模型 API Key 配置文件路径（默认项目根目录 .env）")
    p.add_argument("--coach-model", default=None, help="异常卡死时按需介入的大模型名称（默认读 .env / 环境变量）")
    p.add_argument("--no-graph", action="store_true", help="不使用静态路网，纯靠在线障碍记忆网格绕障寻路")
    p.add_argument(
        "--vision-first",
        action="store_true",
        help="双眼纯视觉模式（DeepSeek-Flash/VLM 视觉领航持续目标 + OpenCV 实时3D避障打怪，零静态网格、通用跨游戏）",
    )
    p.add_argument("--mode", choices=["walk", "grind", "quest"], default="grind", help="运行模式")
    p.add_argument("--goto-npc", default=None, help="walk 模式下导航至指定 NPC 节点 tag 后停止")
    p.add_argument("--goto", default=None, help="walk 模式下零地图直奔指定坐标 x,y（自动贴墙绕障找入口）")
    p.add_argument("--backend", choices=["pc", "rp2040"], default="pc")
    p.add_argument("--target-level", type=int, default=10)
    p.add_argument("--rest-low", type=int, default=72)
    p.add_argument("--rest-high", type=int, default=92)
    p.add_argument("--opencv-threads", type=int, default=1,
                   help="运行循环的 OpenCV 线程数，默认 1，设为 0 沿用环境配置")
    p.add_argument("--tick", type=float, default=0.0, help="固定主循环间隔（默认 0 = 自适应：战斗60ms/赶路90ms/恢复180ms）")
    p.add_argument("--log-max-mb", type=float, default=64.0, help="日志超过该体积后轮转为 .1，更早的分段在 archive 保留七天")
    p.add_argument(
        "--log-every",
        action="store_true",
        help="每个 tick 都写日志（quest 模式已默认开启）",
    )
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--roi", default=None)
    p.add_argument("--homography", default=None, help="USB 摄像头拍屏四角透视校正 JSON 路径")
    p.add_argument("--calibrate-camera", default=None, help="启动摄像头四角透视校准工具并保存到指定 JSON 路径")
    p.add_argument("--lock-camera", action="store_true", help="锁定摄像头自动曝光/对焦/白平衡（拍屏推荐开启）")
    p.add_argument("--port", default="")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--log", default="logs/wow-bot.jsonl")
    p.add_argument("--debug-frames", default="logs/debug-frames", help="关键视觉/卡障时刻自动保存带标注的诊断截图目录")
    p.add_argument("--max-raw", type=int, default=2000, help="原始无标注训练截图最大环形保留张数（默认 2000，原为 180）")
    p.add_argument("--no-debug-frames", action="store_true", help="关闭带标注的视觉诊断截图保存")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.opencv_threads < 0:
        raise ValueError("--opencv-threads 不能小于 0")
    if args.opencv_threads and not (args.calibrate_camera or args.record_graph):
        cv2.setNumThreads(args.opencv_threads)
    if args.calibrate_camera:
        out_w = args.width if args.width > 0 else 1280
        out_h = args.height if args.height > 0 else 960
        calibrate_camera_homography(args.camera, args.calibrate_camera, out_size=(out_w, out_h))
        print(f"[校准完成] 已保存摄像头四角透视矩阵 -> {args.calibrate_camera}", flush=True)
        return 0
    if args.record_graph:
        return _run_recorder(args)

    goto_xy = None
    if args.goto:
        px, py = [float(v.strip()) for v in args.goto.split(",")]
        goto_xy = (px, py)

    if args.vision_first or args.no_graph or goto_xy is not None:
        graph = NavGraph()
    else:
        gpath = Path(args.graph)
        if not gpath.is_file():
            from scripts.build_tirisfal_graph import build_tirisfal_graph

            print(f"[初始化] 自动从公开 1.12 提瑞斯法林地数据生成路网图 -> {gpath}", flush=True)
            build_tirisfal_graph().save(gpath)
        graph = NavGraph.load(gpath)
        if len(graph.nodes) < 2:
            print(f"[提示] 路网图 {gpath} 只有 {len(graph.nodes)} 个节点。", file=sys.stderr)
            return 2

    obs_path = Path(args.obstacles)
    grid = LocalOccupancyGrid.load(obs_path) if obs_path.is_file() else LocalOccupancyGrid()
    if grid.blocked and not args.vision_first:
        print(f"[障碍记忆] 已加载 {len(grid.blocked)} 个历史障碍格 / {len(grid.free)} 个通路格 <- {obs_path}", flush=True)

    exp_path = Path(args.experiences)
    experiences = ExperienceMemory(exp_path, save_min_interval_s=15.0)
    if experiences.detours.trials or experiences.habits.trials or experiences.policies.trials:
        print(
            f"[跨点学习] 已加载 {len(experiences.detours.trials)} 条绕行 / "
            f"{len(experiences.habits.trials)} 条避障习惯 / "
            f"{len(experiences.policies.trials)} 条策略复核",
            flush=True,
        )
    if experiences.recipes:
        eligible = sum(r.wins>r.fails and r.consecutive_failures<2 for r in experiences.recipes)
        print(f"[经验记忆] 已加载 {len(experiences.recipes)} 条，{eligible} 条可按场景复核 <- {exp_path}", flush=True)
    vmem_path = Path(args.vision_memory)
    visual_memory = VisualSceneMemory(vmem_path)
    if visual_memory.scenes or visual_memory.mobs or visual_memory.structural.habits:
        print(
            f"[视觉记忆] 已加载 {len(visual_memory.scenes)} 条场景习惯 / "
            f"{len(visual_memory.structural.habits)} 条跨皮结构习惯 / "
            f"{len(visual_memory.mobs)} 条怪物记忆 <- {vmem_path}",
            flush=True,
        )
    sector_model_path = Path(args.sector_model) if args.sector_model else None
    sector_model = SectorTraversabilityModel()
    if sector_model_path is not None and sector_model_path.is_file():
        try:
            sector_model = SectorTraversabilityModel.load(sector_model_path)
            st = "已启用" if sector_model.ready else "待积累"
            print(
                f"[OpenCV自校准] 已加载9扇区模型（正{sector_model.trained_pos}/负{sector_model.trained_neg} · {st}）<- {sector_model_path}",
                flush=True,
            )
        except (OSError, ValueError, KeyError) as exc:
            print(f"[OpenCV自校准] 读取失败，回退默认物理规则 {exc}", flush=True)
            sector_model = SectorTraversabilityModel()
    minimap_model_path = Path(args.minimap_model) if args.minimap_model else None
    minimap_nav = OutdoorMinimapNavigator()
    if minimap_model_path is not None and minimap_model_path.is_file():
        try:
            minimap_nav = OutdoorMinimapNavigator.load(minimap_model_path)
            if minimap_nav.models:
                print(
                    f"[室外小地图2D] 已加载 {len(minimap_nav.models)} 个地图地形外观模型 (scale={minimap_nav.px_per_yd:.2f}px/yd) <- {minimap_model_path}",
                    flush=True,
                )
        except (OSError, ValueError, KeyError) as exc:
            print(f"[室外小地图2D] 读取失败，重新自学习 {exc}", flush=True)
            minimap_nav = OutdoorMinimapNavigator()
    depth_path = Path(args.depth_model) if args.depth_model else None
    if depth_path is not None and not depth_path.is_absolute():
        depth_path = REPO_ROOT / depth_path
    depth_engine = AsyncDepth3DEngine(
        model_path=depth_path,
        enabled=(not args.no_depth),
    )
    if depth_engine.available:
        depth_engine.start()
        depth_desc = f"单目3D深度ONNX({depth_engine.provider_name}, {depth_engine.input_size}px异步)"
    else:
        depth_desc = "单目3D深度未启用(自动降级小地图2D+光流3D)"
    print(
        f"[多模态视觉] 已启用 A+B+C 融合：室外小地图2D自学习 + 连续视频流光流3D(DIS) + {depth_desc}",
        flush=True,
    )
    flow_engine = OpticalFlow3DEngine()
    coach = WoWLLMCoach(
        model=args.coach_model,
        env_file=REPO_ROOT / args.env_file if not Path(args.env_file).is_absolute() else args.env_file,
        backlog_path=REPO_ROOT / "logs/wow-evolution-backlog.jsonl",
    )
    if coach.has_llm:
        vis_tag = "含实时视觉领航(VLM)" if coach.has_vision else "纯文本诊断(配置 OPENCODE_API_KEY / deepseek-flash / qwen-vl-plus 可开启主动看图领航)"
        print(f"[大模型教练] 已接入 {coach.model} ({coach.base_url}) [{vis_tag}]", flush=True)
    else:
        print(
            f"[大模型教练] 当前未检测到 API Key（使用离线多策略自救）；把 Key 填进 {args.env_file} 即可开启真大模型诊断",
            flush=True,
        )
    if args.vision_first:
        eye_desc = f"{coach.model} 原生多模态看图" if coach.has_vision else "未配置视觉模型（纯 OpenCV 探索）"
        print(
            f"[双眼纯视觉] 已开启零网格模式：战略眼={eye_desc} | 反射眼=OpenCV 实时3D走廊/坡度/打怪/拾取",
            flush=True,
        )

    bot = CleanBot(
        graph,
        grid=grid,
        experiences=experiences,
        coach=coach,
        mode=args.mode,
        target_level=args.target_level,
        rest_low_hp=args.rest_low,
        rest_high_hp=args.rest_high,
        goto_npc=args.goto_npc,
        goto_xy=goto_xy,
        vision_first=args.vision_first,
        visual_memory=visual_memory,
        corridor_model=sector_model,
        minimap_nav=minimap_nav,
        flow_engine=flow_engine,
        depth_engine=depth_engine if depth_engine.available else None,
    )
    yield_path = vmem_path.with_suffix(".yield.json")
    task_path = vmem_path.with_suffix(".tasks.json") if args.mode == "quest" and args.vision_first else None
    if task_path:
        try:
            bot.continuity.load(task_path, restore_intent=bot.quest_state.restore)
            if any(t.after for t in bot.continuity.tasks.values()):
                bot.yields.switch_after = time.monotonic() + 180
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            print(f"[任务续接] 读取失败，保留原文件 {exc}", flush=True)
            task_path = None
    use_yield = args.mode in ("quest", "grind") and args.vision_first
    if use_yield:
        try:
            bot.yields.load(yield_path)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            print(f"[区域经验] 读取失败，保留原文件 {exc}", flush=True)
            yield_path = None
    logger = _JsonlLog(REPO_ROOT / args.log, max_mb=args.log_max_mb)
    debug_dir = None if args.no_debug_frames else (REPO_ROOT / args.debug_frames)
    debug_rec = _DebugFrameRecorder(debug_dir, max_files=80, max_raw=args.max_raw)
    if debug_dir is not None:
        if args.backend == "pc" and args.mode == "quest":
            print(f"[任务诊断] 原始游戏截图最多保留{debug_rec.max_raw}张 -> {debug_dir / 'raw'}", flush=True)
        print(f"[视觉诊断] 已开启带标注关键帧截图（环形保留最近80张） -> {debug_dir}", flush=True)

    last_checkpoint_at = [time.monotonic()]
    CHECKPOINT_INTERVAL_S = 90.0

    def _checkpoint_memory(now_mono: float, *, force: bool = False) -> None:
        if not force and (now_mono - last_checkpoint_at[0]) < CHECKPOINT_INTERVAL_S:
            return
        last_checkpoint_at[0] = now_mono
        bot.export_learned_state()
        saved_any: list[str] = []
        if task_path and (bot.quest_state.goal or bot.continuity.tasks or bot.continuity.trials or task_path.exists()):
            try:
                bot.continuity.save(task_path, intent=bot.quest_state.checkpoint())
                saved_any.append("tasks")
            except OSError as exc:
                print(f"[任务续接] 保存失败 {exc}", flush=True)
        if yield_path and use_yield and (force or bot.yields.samples or bot.yields.dangers):
            try:
                bot.yields.save(yield_path)
                saved_any.append("yield")
            except OSError as exc:
                print(f"[区域经验] 保存失败 {exc}", flush=True)
        if grid.dirty or (force and (grid.blocked or grid.free or grid.extra_meta)):
            try:
                grid.save(obs_path)
                saved_any.append("obstacles")
                if force:
                    print(f"[障碍记忆] 已保存 {len(grid.blocked)} 个障碍格 / {len(grid.free)} 个通路格 -> {obs_path}", flush=True)
            except OSError as exc:
                print(f"[障碍记忆] 保存失败 {exc}", flush=True)
        if experiences.dirty or (force and (experiences.recipes or experiences.detours.trials or experiences.habits.trials or experiences.policies.trials)):
            try:
                experiences.save(exp_path)
                saved_any.append("experiences")
                if force:
                    print(
                        f"[经验记忆] 已保存 {len(experiences.recipes)} 条方案、"
                        f"{len(experiences.detours.trials)} 条绕行、"
                        f"{len(experiences.habits.trials)} 条习惯、"
                        f"{len(experiences.policies.trials)} 条策略 -> {exp_path}",
                        flush=True,
                    )
            except OSError as exc:
                print(f"[经验记忆] 保存失败 {exc}", flush=True)
        if visual_memory.dirty or (
            force and (visual_memory.scenes or visual_memory.mobs or visual_memory.structural.habits)
        ):
            try:
                visual_memory.save(vmem_path)
                saved_any.append("vision_memory")
                if force:
                    print(
                        f"[视觉记忆] 已保存 {len(visual_memory.scenes)} 条场景 / "
                        f"{len(visual_memory.structural.habits)} 条跨皮结构 / "
                        f"{len(visual_memory.mobs)} 条怪物记忆 -> {vmem_path} "
                        f"(本轮跳过重复看图 {bot.vision_mem_skips} 次 / 零Token复用 {bot.vision_mem_recalls} 次，其中跨皮结构 {bot.structural_recalls} 次)",
                        flush=True,
                    )
            except OSError as exc:
                print(f"[视觉记忆] 保存失败 {exc}", flush=True)
        if sector_model_path is not None and (sector_model.dirty or (force and sector_model.ready)):
            try:
                sector_model.save(sector_model_path)
                saved_any.append("sector_model")
                if force:
                    print(
                        f"[OpenCV自校准] 已保存9扇区模型（正{sector_model.trained_pos}/负{sector_model.trained_neg}，"
                        f"本轮在线校准 {bot.vision_calibrations} 次）-> {sector_model_path}",
                        flush=True,
                    )
            except OSError as exc:
                print(f"[OpenCV自校准] 保存失败 {exc}", flush=True)
        if minimap_model_path is not None and (minimap_nav.dirty or (force and minimap_nav.models)):
            try:
                minimap_nav.save(minimap_model_path)
                saved_any.append("minimap_model")
                if force:
                    print(
                        f"[室外小地图2D] 已保存 {len(minimap_nav.models)} 个地图模型（本轮自学习 {minimap_nav.updates} 次）-> {minimap_model_path}",
                        flush=True,
                    )
            except OSError as exc:
                print(f"[室外小地图2D] 保存失败 {exc}", flush=True)
        if not force and saved_any:
            logger.write(event="memory_checkpoint", saved=saved_any)

    try:
        if args.backend == "pc":
            return _run_pc(args, bot, logger, debug_rec, checkpoint_fn=_checkpoint_memory)
        return _run_rp2040(args, bot, logger, debug_rec, checkpoint_fn=_checkpoint_memory)
    finally:
        bot.close()
        _checkpoint_memory(time.monotonic(), force=True)
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
