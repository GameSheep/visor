"""Raw screen field runner for development PC and external J1900 + RP2040 capture."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from visor.atomic import atomic_write_json, file_lock, load_json_tolerant
from visor.config import ExecutorConfig
from visor.executor import RP2040Executor
from visor.protocol import Command
from visor.vision.ocr import TesseractOCR

from .agent import AgentDecision, WoWFieldAgent
from .assignments import SERVICES, FieldAction, OrderReader
from .combat import default_class_spellbook
from .field_session import FieldSession, render_status
from .journal import FightJournal, compare_file
from .macros import format_macro_guide
from .order_book import OrderBook
from .perception import ScreenPerceptionExtractor
from .pixels import PixelPolicy, ScreenProfile, calibrate
from .research import lookup, lookup_structured
from .state import QuestEntry, WorldSnapshot
from .tracker import (
    apply_notes,
    apply_readings,
    query_for,
    read_field_rows,
    tracker_entries,
)
from .ui_compiler import (
    AsyncUICompiler,
    compile_ui_from_frame,
    configured_vlm_api_key,
    vlm_api_key_for,
)

_CLICK_DIFF_THRESHOLD = 4.0
_KEY_DIFF_THRESHOLD = 10.0
_OCR_INTERVAL_S = 3.0
_LOG_CACHE_TTL_S = 30.0
_RESEARCH_RETRY_BACKOFF_S = 60.0
_TICK_SLEEP_S = 0.2
_VERIFY_SKIP_SLEEP_S = 0.05


@dataclass(frozen=True)
class _RuntimeBackend:
    grab: Callable[[], Any]
    emit: Callable[[Command], None]
    active: Callable[[], bool]
    width: int
    height: int


class TurninCheckpoint:
    """Crash-tolerant persistence of pending quest turn-ins across runner restarts."""

    def __init__(self, profile_dir: Path) -> None:
        self.profile_dir = Path(profile_dir)
        self.path = self.profile_dir / "pending-turnin.json"
        self.saved_title: str | None = None
        self.saved_awaiting = False

    def load_into(self, agent: WoWFieldAgent | None) -> None:
        if agent is None or not self.path.exists():
            return
        saved = load_json_tolerant(self.path, {})
        self.saved_title = saved.get("title") if isinstance(saved, dict) else None
        if self.saved_title:
            agent.session.mark_turnin_clicked(self.saved_title)
            self.saved_awaiting = bool(saved.get("awaiting_log", True))
            agent.session.awaiting_turnin_log = self.saved_awaiting
            agent.session.pending_verification = True

    def sync(self, agent: WoWFieldAgent | None) -> None:
        if agent is None or not self.profile_dir.is_dir():
            return
        title = agent.session.pending_turnin_quest
        awaiting = agent.session.awaiting_turnin_log
        if (title, awaiting) == (self.saved_title, self.saved_awaiting):
            return
        data = {"title": title}
        if title and not awaiting:
            data["awaiting_log"] = False
        atomic_write_json(self.path, data)
        self.saved_title, self.saved_awaiting = title, awaiting


class AsyncQuestResearcher:
    """Single-worker background DeepSeek quest researcher with cache and failure backoff."""

    def __init__(
        self,
        worker: ThreadPoolExecutor,
        lookup_fn: Callable[[str, str], Any],
        api_key: str | None,
        *,
        retry_backoff_s: float = _RESEARCH_RETRY_BACKOFF_S,
    ) -> None:
        self._worker = worker
        self._lookup_fn = lookup_fn
        self._api_key = api_key
        self._retry_backoff_s = float(retry_backoff_s)
        self.cache: dict[str, Any] = {}
        self._pending: tuple[str, Future[Any]] | None = None
        self._retry_after: float = 0.0

    def poll(self, now: float) -> None:
        if self._pending is None or not self._pending[1].done():
            return
        topic, future = self._pending
        try:
            self.cache[topic] = future.result()
        except Exception as exc:  # noqa: BLE001
            print("任务查询失败：", type(exc).__name__, flush=True)
            self._retry_after = float(now) + self._retry_backoff_s
        self._pending = None

    def request(self, quest: str, now: float) -> None:
        if (
            quest
            and self._api_key
            and quest not in self.cache
            and self._pending is None
            and float(now) >= self._retry_after
        ):
            self._pending = (quest, self._worker.submit(self._lookup_fn, quest, self._api_key))

    def get(self, quest: str, default: Any) -> Any:
        return self.cache.get(quest, default)


class _AgentFrameHydrator:
    """Hydrates a `WorldSnapshot` with throttled OCR rows, cached log, and action-bar readiness."""

    def __init__(self) -> None:
        self.readings: dict[str, str] = {}
        self.next_read: float = 0.0
        self.last_panel: tuple[str, bool, bool, bool] | None = None
        self.last_visible_quests: list[QuestEntry] = []
        self.log_read_at: float = 0.0
        self.empty_log_at = -float("inf")

    def hydrate(
        self,
        snap: WorldSnapshot,
        image: Any,
        hits: dict[str, tuple[int, int]],
        profile: Any,
        ocr: Any,
        agent: WoWFieldAgent,
        class_name: str,
        now: float,
    ) -> tuple[QuestEntry | None, str]:
        snap.self_state.class_name = class_name
        panel = (
            snap.ui.screen_mode,
            "full_log" in hits,
            "bags_open" in hits,
            "empty_log" in hits,
        )
        if panel != self.last_panel:
            self.last_panel = panel
            self.next_read = 0.0

        fresh_read = False
        if ("hud" not in hits and "flight_map" not in hits) or snap.ui.screen_mode in (
            "loading",
            "disconnected",
        ):
            self.readings = {}
            self.next_read = 0.0
        elif now >= self.next_read:
            self.readings = read_field_rows(image, profile.regions, ocr)
            fresh_read = True
            self.next_read = now + _OCR_INTERVAL_S

        apply_readings(snap, self.readings)
        if snap.ui.screen_mode == "quest_dialog":
            # A blank dialog title is unknown even if the tracker lists another quest.
            snap.client_meta["offer_title"] = self.readings.get("offer_title") if fresh_read else None
        snap.quest_bag.quests = tracker_entries(self.readings, hits, profile.regions)
        snap.client_meta["fresh_objectives"] = (
            bool(snap.quest_bag.quests) and fresh_read
        )
        snap.quest_bag.quest_log_opened = (
            bool(snap.quest_bag.quests) or "empty_log" in hits
        )
        log_rows = [k for k in profile.regions if k.startswith(("objective:", "title:"))]
        full_log_read = (
            fresh_read and "full_log" in hits and "empty_log" not in hits
            and any(k.startswith("title:") for k in log_rows)
            and bool(snap.quest_bag.quests)
            and all(k in self.readings for k in log_rows)
        )
        snap.client_meta["complete_log"] = snap.ui.screen_mode == "world" and (
            full_log_read or (
                "empty_log" in hits and not snap.quest_bag.quests
                and not any(k in self.readings for k in log_rows)
            )
        )
        snap.quest_bag.bag_opened = (
            "bags_open" in hits and snap.quest_bag.bag_free_slots is not None
        )
        if "empty_log" in hits and not snap.quest_bag.quests:
            self.empty_log_at = now
        elif snap.quest_bag.quests or snap.ui.screen_mode in ("loading", "disconnected", "quest_dialog"):
            self.empty_log_at = -float("inf")
        snap.client_meta["recent_empty_log"] = now - self.empty_log_at < _LOG_CACHE_TTL_S

        if (
            snap.ui.screen_mode in ("loading", "disconnected", "quest_dialog")
            or "empty_log" in hits
        ):
            self.last_visible_quests = []
        elif snap.client_meta["complete_log"]:
            self.last_visible_quests = deepcopy(snap.quest_bag.quests)
            self.log_read_at = now
        elif (
            not snap.quest_bag.quests
            and not ("quests_open" in hits or "full_log" in hits)
            and (now - self.log_read_at) < _LOG_CACHE_TTL_S
        ):
            snap.quest_bag.quests = deepcopy(self.last_visible_quests)

        selected = agent.quests.schedule_next_quest(snap)
        self._apply_screen_spellbook(snap, hits, class_name)
        snap.quest_bag.quest_items.update(
            obj.item_name
            for q in snap.quest_bag.quests
            for obj in q.objectives
            if obj.item_name
        )
        return selected, query_for(selected)

    @staticmethod
    def _apply_screen_spellbook(
        snap: WorldSnapshot, hits: dict[str, tuple[int, int]], class_name: str
    ) -> None:
        spellbook = default_class_spellbook(class_name)
        snap.client_meta["screen_spellbook"] = True
        slots = snap.client_meta.get("slots", [])
        for cue in hits:
            if not cue.startswith("spell:"):
                continue
            parts = cue.split(":", 2)
            if len(parts) != 3:
                continue
            _, spell_id, binding = parts
            if spell_id not in spellbook:
                continue
            number = "1234567890-=".find(binding) + 1 if len(binding) == 1 else 0
            slot_info = next((s for s in slots if s["slot"] == number), None)
            spell = spellbook[spell_id]
            spell.key = binding
            if slot_info is not None:
                spell.ready = bool(slot_info["ready"])
            snap.capabilities.spells[spell_id] = spell


def _open_backend(args: argparse.Namespace, stack: ExitStack) -> _RuntimeBackend | None:
    if args.backend == "rp2040":
        cap = cv2.VideoCapture(args.camera)
        stack.callback(cap.release)
        if not cap.isOpened():
            raise ValueError("无法打开原始视频采集源")

        def grab() -> Any:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("采集源断开")
            return frame

        first = grab()
        h, w = first.shape[:2]
        cfg = ExecutorConfig(serial_port=args.port, screen_w=w, screen_h=h)
        cfg.mouse_path.enabled = False
        cfg.mash.enabled = False
        output = RP2040Executor(cfg)
        stack.callback(output.close)
        if not output.probe()["ok"]:
            raise RuntimeError("RP2040 探活失败")
        stack.callback(output.execute, Command(op="stop_all"))

        def emit(cmd: Command) -> None:
            if not output.execute(cmd) or output.ack_errors:
                raise RuntimeError("RP2040 拒绝输入")

        return _RuntimeBackend(grab=grab, emit=emit, active=lambda: True, width=w, height=h)

    from visor.executor.windows_local import Desktop
    from visor.games.foreground import ForegroundGame

    desktop = Desktop()
    desktop.physical_pixels()
    print("等待前台 WoW.exe / WowClassic.exe，F12 结束", flush=True)
    client = getattr(args, "client_process", None)
    wow_exes = ("WoW.exe", "WowClassic.exe")
    wow_exes_cf = {e.casefold() for e in wow_exes}

    def client_window(hwnd):
        if client is None:
            return True
        import ctypes
        from ctypes import wintypes
        pid = wintypes.DWORD()
        desktop.user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value == client.pid

    while desktop.foreground_exe().casefold() not in wow_exes_cf or not client_window(desktop.user.GetForegroundWindow()):
        if client is not None and client.poll() is not None:
            return None
        if desktop.user.GetAsyncKeyState(0x7B) & 0x8000:
            return None
        time.sleep(0.1)
    if getattr(args, "record_commands", None):
        from visor.agent.capture import MsseCapture
        hwnd = desktop.user.GetForegroundWindow()
        region = desktop.region(hwnd)
        if not region or desktop.foreground_exe().casefold() not in wow_exes_cf or not client_window(hwnd):
            return None
        capture = MsseCapture(region)
        stack.callback(capture.close)
        log = stack.enter_context(args.record_commands.open("a", encoding="utf-8"))
        def active():
            return (desktop.user.GetForegroundWindow() == hwnd and desktop.region(hwnd) == region
                    and not desktop.user.GetAsyncKeyState(0x7B) & 0x8000)
        def record(cmd):
            if active():
                print(json.dumps({"time": time.time(), "command": cmd.model_dump(exclude_none=True)}), file=log, flush=True)
        return _RuntimeBackend(capture.grab, record, active, region[2], region[3])

    game = ForegroundGame(desktop, wow_exes)
    stack.callback(game.close)
    if client is not None and not client_window(game.hwnd):
        return None
    _, _, w, h = game.region
    return _RuntimeBackend(
        grab=game.capture.grab, emit=game.emit, active=game.active, width=w, height=h
    )


def _verify_and_dispatch(
    *,
    cmd: Command,
    backend: _RuntimeBackend,
    profile: Any,
    extractor: ScreenPerceptionExtractor | None,
    use_agent: bool,
    image: Any,
    hits: dict[str, tuple[int, int]],
    policy: PixelPolicy,
    before_emit: Callable[[Any], bool] | None = None,
) -> bool:
    """Re-verify frame & target ROI right before emitting HID/local input to prevent misclicks."""
    fresh = backend.grab()
    if fresh.shape[:2] != (backend.height, backend.width):
        raise RuntimeError("视频分辨率改变，需要重新校准")

    current, current_hits = (
        extractor.verify_frame(fresh)
        if (use_agent and extractor is not None)
        else profile.observe(fresh)
    )
    diff_limit = _CLICK_DIFF_THRESHOLD if cmd.x is not None else _KEY_DIFF_THRESHOLD
    if current_hits != hits or float(cv2.absdiff(current, image).mean()) > diff_limit:
        policy.selected = None
        return False

    if cmd.x is not None and cmd.y is not None:
        cx, cy = cmd.x, cmd.y
        roi = current[max(0, cy - 15) : cy + 16, max(0, cx - 15) : cx + 16]
        previous = image[max(0, cy - 15) : cy + 16, max(0, cx - 15) : cx + 16]
        if roi.size and float(cv2.absdiff(roi, previous).mean()) > _CLICK_DIFF_THRESHOLD:
            policy.selected = None
            return False
        ref_w = max(2, int(profile.size[0]))
        ref_h = max(2, int(profile.size[1]))
        cmd = cmd.model_copy(
            update={
                "x": round(cx * (backend.width - 1) / (ref_w - 1)),
                "y": round(cy * (backend.height - 1) / (ref_h - 1)),
            }
        )

    if before_emit is not None and not before_emit(current):
        return False
    backend.emit(cmd)
    return True


def _make_order_verifier(
    *,
    origin: str,
    activity: FieldAction | None,
    service_spec: tuple[str, str, str, str] | None,
    assignments: Any,
    order: dict[str, Any],
    snap: WorldSnapshot | None,
    hits: dict[str, tuple[int, int]],
    order_reader: OrderReader,
    backend: _RuntimeBackend,
    extractor: ScreenPerceptionExtractor | None,
    book: OrderBook | None,
    recording: bool,
) -> Callable[[Any], bool]:
    """Bind per-tick order verification state cleanly (no loop-variable capture)."""

    def _verify(pixels: Any) -> bool:
        if origin != "order" or not activity or not service_spec or activity.travel:
            return True
        confirmed = assignments.service(
            order, snap, hits, order_reader.read(pixels, verify=True)
        )
        if confirmed != activity:
            return False
        if activity.receipt:
            # OCR may take seconds on J1900. Compare the actual fields and
            # panel controls once more without OCR before committing input.
            last = backend.grab()
            if last.shape[:2] != (backend.height, backend.width):
                return False
            if extractor is None:
                return False
            latest, last_hits = extractor.verify_frame(last)
            if last_hits != hits or not order_reader.unchanged(pixels, latest):
                return False
        if activity.receipt and not recording and book is not None:
            book.prepare(order, activity.receipt)
        return True

    return _verify


def run(args: argparse.Namespace) -> None:
    cv2.setNumThreads(1)
    auto_ui = bool(getattr(args, "auto_ui", False))
    profile = (
        ScreenProfile(args.profile, allow_empty=True)
        if auto_ui
        else ScreenProfile(args.profile)
    )
    saved_key = configured_vlm_api_key()
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("VISOR_ASSISTANT_KEY") or saved_key
    vlm_key = vlm_api_key_for(getattr(args, "vlm_url", None))
    if auto_ui and not vlm_key:
        raise ValueError("自动界面编译需要 OPENCODE_API_KEY、VISOR_VLM_API_KEY 或 DEEPSEEK_API_KEY")
    ocr = None
    if profile.regions:
        ocr = TesseractOCR(getattr(args, "lang", "chi_sim+eng"))
    elif auto_ui:
        try:
            ocr = TesseractOCR(getattr(args, "lang", "chi_sim+eng"))
        except (ImportError, RuntimeError):
            ocr = None
    if (
        any(k == "quest_text" or k.startswith("objective:") for k in profile.regions)
        and not api_key
    ):
        raise ValueError("任务联网查询需要 DEEPSEEK_API_KEY 或 VISOR_ASSISTANT_KEY")

    use_agent = getattr(args, "mode", "agent") != "legacy"
    class_name = getattr(args, "class_name", "unknown")
    strategy = getattr(args, "strategy", "default")
    policy = PixelPolicy()
    field_cfg = dict(getattr(profile, "field_config", {}) or {})
    if getattr(args, "navigate_to", None):
        field_cfg["navigation_goal"] = args.navigate_to
    if getattr(args, "faction", None) and "faction" not in field_cfg:
        field_cfg["faction"] = args.faction
    agent = WoWFieldAgent(field_config=field_cfg) if use_agent else None
    if agent and agent.navigation_goal and "at:" + agent.navigation_goal not in profile.templates:
        raise ValueError(f"指定地标缺少到达校准图案 at:{agent.navigation_goal}")
    extractor = ScreenPerceptionExtractor(profile, ocr=ocr) if use_agent else None
    hydrator = _AgentFrameHydrator()
    checkpoint = TurninCheckpoint(Path(args.profile))
    recording = bool(getattr(args, "record_commands", None))
    if not recording:
        checkpoint.load_into(agent)

    legacy_quest = ""
    legacy_next_read = 0.0
    status: str | None = None
    prev_image: Any = None
    last_frame_saved = -1e9

    with ExitStack() as stack:
        session = FieldSession(Path(args.profile), field_cfg.get("session", {}), time.monotonic())
        orders_file = getattr(args, "orders", None)
        order_reader = OrderReader(profile.regions, ocr)
        book = None
        if orders_file:
            if not recording:
                stack.enter_context(file_lock(Path(args.profile) / "field-orders"))
            book = OrderBook(orders_file, Path(args.profile), field_cfg.get("protected_items", []), recording)
        log_path = getattr(args, "fight_log", None)
        journal = (
            FightJournal(stack.enter_context(log_path.open("a", encoding="utf-8")), strategy)
            if log_path
            else None
        )
        worker = ThreadPoolExecutor(max_workers=1)
        stack.callback(worker.shutdown, wait=False, cancel_futures=True)
        researcher = AsyncQuestResearcher(
            worker, lookup_structured if use_agent else lookup, api_key
        )
        ui_compiler: AsyncUICompiler | None = None
        if auto_ui and use_agent and vlm_key:
            ui_worker = ThreadPoolExecutor(max_workers=1)
            stack.callback(ui_worker.shutdown, wait=False, cancel_futures=True)
            vlm_model = getattr(args, "vlm_model", None)
            vlm_url = getattr(args, "vlm_url", None)

            def _compile_current(img: Any) -> Any:
                return compile_ui_from_frame(
                    img,
                    vlm_key,
                    ref_size=profile.size if profile.has_hud() else None,
                    model=vlm_model,
                    api_url=vlm_url,
                )

            ui_compiler = AsyncUICompiler(ui_worker, _compile_current)

        backend = _open_backend(args, stack)
        if backend is None:
            return

        while backend.active():
            frame = backend.grab()
            if frame.shape[:2] != (backend.height, backend.width):
                raise RuntimeError("视频分辨率改变，需要重新校准")
            now = time.monotonic()

            snap: WorldSnapshot | None = None
            dec: AgentDecision | None = None
            activity = None
            origin = ""
            sent = False
            assignments: Any = None
            order: dict[str, Any] = {}
            service_spec: tuple[str, str, str, str] | None = None
            if use_agent and extractor is not None and agent is not None:
                if ui_compiler is not None:
                    compiled_pack = ui_compiler.poll(now)
                    if compiled_pack is not None:
                        src_frame, compiled_layout = compiled_pack
                        counts = profile.merge_compiled_layout(
                            src_frame, compiled_layout, save=not recording
                        )
                        if counts["templates"] or counts["regions"]:
                            order_reader = OrderReader(profile.regions, ocr)
                            hydrator.next_read = 0.0
                            print(
                                f"视觉模型已编译当前插件界面（{compiled_layout.ui_style}）："
                                f"新增 {counts['templates']} 模板、{counts['regions']} 区域",
                                flush=True,
                            )
                snap, image, hits = extractor.extract(frame, now=now)
                if ui_compiler is not None and (
                    not profile.has_hud()
                    or snap.ui.screen_mode
                    in ("unknown", "uncalibrated_hud", "npc_dialog", "character_panel")
                ):
                    ui_compiler.request(frame, now)
                selected, quest = hydrator.hydrate(
                    snap, image, hits, profile, ocr, agent, class_name, now
                )
                if snap.ui.screen_mode in ("world", "character_panel") and snap.ui.hud_visible:
                    for key, value in snap.client_meta.items():
                        if key.startswith(("talent:", "stat:", "profession:")):
                            session.character[key] = value
                    for profession, progress in agent.professions.learned.items():
                        if "profession:" + profession in snap.client_meta:
                            progress.skill = snap.client_meta["profession:" + profession]
                    session.character["spells"] = sorted(snap.capabilities.spells)
                researcher.poll(now)
                researcher.request(quest, now)
                result = researcher.get(quest, {}) or {}
                apply_notes(selected, result)
                activity = session.decide(snap, hits)
                origin = "session"
                if activity is None and book is not None:
                    error = book.refresh(now)
                    if error:
                        activity = FieldAction("等候有效的作业配置 " + error)
                if activity is None and book is not None:
                    assignments = book.active
                    origin = "order"
                    agent.ops.observe(hits)
                    old_index = assignments.index
                    order = assignments.orders[old_index] if old_index < len(assignments.orders) else {}
                    service_spec = SERVICES.get(order.get("kind"))
                    rows = order_reader.read(image) if service_spec and "panel:" + service_spec[0] in hits and not assignments.pending else {}
                    fishing_frame = (
                        image
                        if (
                            order.get("kind") == "fish_cook"
                            and (
                                agent.professions.fishing_cast_at is not None
                                or "water_edge" in hits
                            )
                        )
                        else None
                    )
                    activity = assignments.step(
                        snap,
                        hits,
                        rows,
                        agent.ops,
                        agent.professions,
                        frame_bgr=fishing_frame,
                        prev_bgr=prev_image if fishing_frame is not None else None,
                    )
                    if old_index != assignments.index:
                        book.complete(order)
                if activity is None:
                    fishing_frame = (
                        image
                        if (
                            agent.professions.fishing_cast_at is not None
                            or "water_edge" in hits
                        )
                        else None
                    )
                    dec = agent.step(
                        snap,
                        hits=hits,
                        researched_sources=set(result.get("targets", [])),
                        opener_strategy=strategy,
                        frame_bgr=fishing_frame,
                        prev_bgr=prev_image if fishing_frame is not None else None,
                    )
                    activity = session.route_variation(dec, snap, hits)
                    origin = "session"
                elif origin == "order" and activity.travel and agent.ops.travel_goal:
                    # Reuse the normal obstacle, breath, danger and movement feedback loop.
                    previous_goal = agent.navigation_goal
                    try:
                        agent.navigation_goal = agent.ops.travel_goal
                        dec = agent.step(snap, hits=hits)
                    finally:
                        agent.navigation_goal = previous_goal
                    activity = None
                if activity is not None:
                    dec = AgentDecision(activity.label, activity.command, origin, activity.label)
                    if activity.terminal:
                        print(activity.label, flush=True)
                        break
                if not recording:
                    checkpoint.sync(agent)
                label, cmd = dec.label, dec.command
                if dec.reason == "navigation_arrived":
                    print(label, flush=True)
                    break
            else:
                image, hits = profile.observe(frame)
                target = ""
                if "hud" in hits and ocr is not None:
                    if "quest_text" in profile.regions and now >= legacy_next_read:
                        legacy_quest = ocr.read_text(
                            image, *profile.regions["quest_text"]
                        ).strip()
                        legacy_next_read = now + _OCR_INTERVAL_S
                    if "target_name" in profile.regions and (
                        policy.selected or "combat" in hits
                    ):
                        target = ocr.read_text(
                            image, *profile.regions["target_name"]
                        ).strip()
                elif "hud" not in hits:
                    legacy_quest = ""
                    legacy_next_read = 0.0
                researcher.poll(now)
                researcher.request(legacy_quest, now)
                label, cmd = policy.decide(
                    image, hits, target, researcher.get(legacy_quest, set()), now
                )

            if label != status:
                print(label, flush=True)
                status = label
                if use_agent and not recording:
                    reason = getattr(dec, "reason", "") if dec is not None else ""
                    screen_mode = getattr(getattr(snap, "ui", None), "screen_mode", None)
                    _append_vision_log(
                        {
                            "ts": round(time.time(), 3),
                            "label": label,
                            "reason": reason,
                            "phase": getattr(dec, "phase", "") if dec is not None else "",
                            "command": (
                                cmd.model_dump(exclude_none=True) if cmd is not None else None
                            ),
                            "screen_mode": screen_mode,
                            "hp": getattr(getattr(snap, "self_state", None), "hp_pct", None),
                            "facing": (snap.client_meta or {}).get("facing_deg") if snap is not None else None,
                            "hits": sorted(k for k in (hits or {}) if isinstance(k, str))[:24],
                            "target": getattr(getattr(snap, "target", None), "name", None),
                        }
                    )
                    if now - last_frame_saved >= 1.0:
                        last_frame_saved = now
                        _save_debug_frame(frame, f"{screen_mode}_{reason}")
            if not use_agent and label.endswith("停止"):
                break

            if cmd is not None:
                verify_order = _make_order_verifier(
                    origin=origin,
                    activity=activity,
                    service_spec=service_spec,
                    assignments=assignments,
                    order=order,
                    snap=snap,
                    hits=hits,
                    order_reader=order_reader,
                    backend=backend,
                    extractor=extractor,
                    book=book,
                    recording=recording,
                )
                dispatched = _verify_and_dispatch(
                    cmd=cmd,
                    backend=backend,
                    profile=profile,
                    extractor=extractor,
                    use_agent=use_agent,
                    image=image,
                    hits=hits,
                    policy=policy,
                    before_emit=verify_order,
                )
                if not dispatched:
                    # Sleep briefly on skipped dispatch to prevent 100% CPU spin on J1900
                    time.sleep(_VERIFY_SKIP_SLEEP_S)
                    continue
                if use_agent and agent is not None and dec is not None and not recording:
                    sent = True
                    if activity and origin == "order":
                        assignments.sent(activity, now)
                        if activity.travel:
                            agent.action_sent(AgentDecision(activity.label, activity.command, "travel",
                                                            "field/" + activity.label), now)
                    elif activity:
                        session.sent(activity, now)
                    else:
                        agent.action_sent(dec, now)

            if use_agent and journal is not None and snap is not None and dec is not None:
                journal.observe(snap, dec)
            if not recording:
                checkpoint.sync(agent)
            if snap is not None and dec is not None:
                session.observe(snap, dec.reason, image, sent)
            prev_image = image
            time.sleep(session.delay(_TICK_SLEEP_S))


def _save_debug_frame(
    frame: Any, tag: str, *, directory: Path | None = None, keep: int = 160
) -> Path | None:
    """保存一张调试截图（<毫秒>_<标签>.png），方便离线复现感知/决策判断。"""
    try:
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        import re as _re

        safe = _re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tag)).strip("_")[:48] or "frame"
        root = directory or (Path(__file__).resolve().parents[3] / "logs" / "vision-frames")
        root.mkdir(parents=True, exist_ok=True)
        dest = root / f"{int(time.time() * 1000)}_{safe}.png"
        ok, buf = cv2.imencode(".png", frame)
        if not ok:
            return None
        buf.tofile(str(dest))
        oldest = sorted(root.glob("*.png"), key=lambda p: p.stat().st_mtime)
        for old in oldest[:-keep]:
            try:
                old.unlink()
            except OSError:
                pass
        return dest
    except Exception:  # noqa: BLE001
        return None


def _append_vision_log(line: dict[str, Any]) -> None:
    """把纯画面代理每一步的决策追加到 logs/wow-vision.jsonl，方便排查“卡在哪一步”。"""
    try:
        import json as _json

        path = Path(__file__).resolve().parents[3] / "logs" / "wow-vision.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(_json.dumps(line, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        pass


def main(argv: list[str] | None = None) -> int:
    try:
        from visor.core.tiers import load_dotenv_simple

        for _k, _v in load_dotenv_simple(Path(__file__).resolve().parents[3] / ".env").items():
            if _v:
                os.environ.setdefault(_k, _v)
    except Exception:  # noqa: BLE001
        pass
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["pc", "rp2040"], default="pc")
    p.add_argument(
        "--mode",
        choices=["agent", "legacy", "grind", "quest", "walk"],
        default="agent",
        help="agent=纯画面代理；legacy=旧像素策略；grind/quest/walk 兼容旧入口并走纯画面",
    )
    # 兼容旧 start_wow_bot.cmd 的常用参数（纯画面模式不使用）
    p.add_argument("--target-level", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--vision-first", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-graph", action="store_true", help=argparse.SUPPRESS)
    p.add_argument(
        "--class-name",
        default="unknown",
        help="角色职业，例如 warrior/hunter/mage/rogue/priest/warlock/druid/shaman/paladin",
    )
    p.add_argument(
        "--faction",
        choices=["alliance", "horde"],
        default="alliance",
        help="阵营（用于选择对应职业训练师、飞行点网络与跨海船艇/飞艇）",
    )
    p.add_argument("--profile", type=Path, default=Path("profiles/wow-local"))
    p.add_argument("--orders", type=Path, help="按顺序执行指定的组队、专业或城镇作业 JSON")
    p.add_argument("--status", action="store_true", help="显示当前角色最近一次状态面板")
    p.add_argument("--client-exe", type=Path, help="PC 启动指定 WoW.exe，异常退出后最多重启三次")
    p.add_argument("--navigate-to", metavar="LANDMARK", help="前往指定地标，识别到达标记后退出")
    p.add_argument("--record-commands", type=Path, help="PC 只采集前台魔兽画面，将拟发送的输入追加到 JSONL")
    p.add_argument("--calibrate", type=Path, metavar="SCREENSHOT")
    p.add_argument(
        "--auto-ui",
        action="store_true",
        help="启用外层视觉模型（默认 deepseek-flash）自动编译任意插件 UI，无需手工校准",
    )
    p.add_argument(
        "--compile-screenshot",
        type=Path,
        metavar="SCREENSHOT",
        help="使用视觉模型一次编译任意插件截图到当前 --profile 目录并退出",
    )
    p.add_argument("--vlm-model", help="视觉编译模型名（默认 deepseek-flash）")
    p.add_argument("--vlm-url", help="视觉编译 OpenAI 兼容接口地址")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--port", help="RP2040 串口，例如 COM5 或 /dev/ttyACM0")
    p.add_argument("--lang", default="chi_sim+eng")
    field = p.add_mutually_exclusive_group()
    field.add_argument("--cue", help="从截图校准单个命名图案")
    field.add_argument("--region", help="从截图校准单个 OCR 文本区域")
    p.add_argument(
        "--strategy",
        choices=["default", "reserve_hamstring", "macro_compact"],
        default="default",
    )
    p.add_argument("--export-macros", action="store_true", help="输出指定职业的精简技能宏并退出")
    p.add_argument("--client-dialect", choices=["1.12", "classic"], default="1.12")
    p.add_argument("--macro-lang", choices=["zh", "en"], default="zh")
    p.add_argument("--fight-log", type=Path, help="追加真实战斗记录 JSONL")
    p.add_argument("--compare", type=Path, help="按同条件比较已记录战斗")
    args = p.parse_args(argv)
    try:
        if args.status:
            print(render_status(json.loads((args.profile / "status.json").read_text(encoding="utf-8"))))
            return 0
        if args.orders and (args.mode == "legacy" or args.navigate_to):
            p.error("--orders 需要独立的 agent 模式")
        if args.export_macros:
            print(
                format_macro_guide(
                    args.class_name, dialect=args.client_dialect, lang=args.macro_lang
                )
            )
            return 0
        if args.compare:
            print(json.dumps(compare_file(args.compare), ensure_ascii=False, indent=2))
            return 0
        if (args.cue or args.region) and not args.calibrate:
            p.error("命名图案或区域需要 --calibrate 截图")
        if args.compile_screenshot:
            vlm_key = vlm_api_key_for(args.vlm_url)
            if not vlm_key:
                raise ValueError("编译截图需要 OPENCODE_API_KEY、VISOR_VLM_API_KEY 或 DEEPSEEK_API_KEY")
            raw = cv2.imdecode(
                np.fromfile(args.compile_screenshot, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if raw is None:
                raise ValueError("截图无法读取")
            compiled = compile_ui_from_frame(
                raw,
                vlm_key,
                model=args.vlm_model,
                api_url=args.vlm_url,
            )
            prof = ScreenProfile(args.profile, allow_empty=True)
            counts = prof.merge_compiled_layout(raw, compiled, save=True)
            print(
                json.dumps(
                    {
                        "profile": str(args.profile),
                        "screen_mode": compiled.screen_mode,
                        "ui_style": compiled.ui_style,
                        "added": counts,
                        "regions": sorted(compiled.regions),
                        "controls": sorted(compiled.controls),
                        "bar_styles": compiled.bar_styles,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.calibrate:
            calibrate(args.profile, args.calibrate, cue=args.cue, region=args.region)
            return 0
        if args.record_commands and args.backend != "pc":
            p.error("--record-commands 需要 PC 采集模式")
        if args.navigate_to and args.mode == "legacy":
            p.error("--navigate-to 需要 agent 模式")
        if args.backend == "rp2040" and not args.port:
            p.error("RP2040 模式需要 --port")
        if args.client_exe:
            exe = args.client_exe.resolve(strict=True)
            if args.backend != "pc" or exe.name.casefold() != "wow.exe":
                p.error("--client-exe 需要 PC 模式与 WoW.exe 的完整路径")
            for attempt in range(4):
                client = subprocess.Popen([str(exe)], cwd=exe.parent)
                args.client_process = client
                try:
                    run(args)
                except (OSError, RuntimeError, cv2.error):
                    if client.poll() in (None, 0):
                        raise
                if client.poll() in (None, 0):
                    break
                if attempt == 3:
                    raise RuntimeError("客户端连续异常退出")
                time.sleep(2 ** attempt)
        else:
            run(args)
        return 0
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, ImportError, cv2.error) as exc:
        print("魔兽视觉执行器：", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
