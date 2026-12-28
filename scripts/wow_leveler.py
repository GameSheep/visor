"""Unified WoW 1.12 visual auto-leveler (PC local & J1900 + USB Camera + RP2040 HID).

Zero memory reads. All game state is read visually from the VisorField lamp strip
and minimap/nameplate pixels.

Examples:
  # 1) Sync upgraded VisorField v2 addon into your WoW 1.12 client (then type /script ReloadUI() in-game)
  python scripts/wow_leveler.py --install-addon "D:\\WoW112"

  # 2) Run on local Windows PC (switch to WoW window; Alt-Tab pauses, F12 stops)
  python scripts/wow_leveler.py --backend pc --target-level 10

  # 3) Run on J1900 with USB capture card / USB webcam + RP2040 HID
  python scripts/wow_leveler.py --backend rp2040 --camera 0 --port /dev/ttyACM0 --target-level 10

  # 4) Inspect any saved screenshot offline
  python scripts/wow_leveler.py --inspect .scratch/contour.png
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import time

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visor.config import ArbiterSelectorConfig, ExecutorConfig
from visor.executor import RP2040Executor
from visor.games.wow_classic.lamp_state import (
    decode_lamp_frame,
    detect_enemy_nameplates,
    read_minimap_facing,
)
from visor.games.wow_classic.leveler import LevelerController
from visor.games.wow_classic.pursuit import CameraModel, MobScan
from dataclasses import asdict
from visor.protocol import Command


def _parse_roi(text: str | None) -> tuple[int, int, int, int] | None:
    if not text:
        return None
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError("--roi 格式必须为 x,y,w,h 且宽高大于 0")
    return parts[0], parts[1], parts[2], parts[3]


def _crop_roi(frame, roi: tuple[int, int, int, int] | None):
    if roi is None or frame is None:
        return frame
    x, y, w, h = roi
    return frame[y : y + h, x : x + w]


def _load_custom_route(path: str | None) -> tuple[tuple[float, float], ...] | None:
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    pts = tuple((float(p[0]), float(p[1])) for p in data)
    if len(pts) < 2:
        raise ValueError("自定义路线至少需要 2 个 [x, y] 坐标点")
    return pts


def _detect_wow_dir() -> str | None:
    """Best-effort detection of running WoW.exe / WowClassic.exe folder via PowerShell CIM."""
    import subprocess

    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='WowClassic.exe' OR Name='WoW.exe'\" "
                "| Select-Object -First 1 -ExpandProperty ExecutablePath",
            ],
            text=True,
            timeout=5,
        ).strip()
        if out:
            return str(Path(out).parent)
    except Exception:
        pass
    return None


def _resolve_wow_client_root(root: Path) -> Path:
    """Accept 1.12 root (WoW.exe), 1.14 flavor dir (WowClassic.exe), or 1.14 launcher root (_classic_era_)."""
    for exe in ("WoW.exe", "Wow.exe", "WowClassic.exe"):
        if (root / exe).is_file():
            return root
    for sub in ("_classic_era_", "_classic_", "_classic_ptr_"):
        cand = root / sub
        if (cand / "WowClassic.exe").is_file() or (cand / "WoW.exe").is_file():
            return cand
    raise FileNotFoundError(
        f"在 {root} 下未找到 WoW.exe 或 WowClassic.exe（支持 1.12 根目录或 1.14/_classic_era_ 目录）"
    )


def install_addon(wow_dir: str) -> Path:
    if wow_dir.strip().lower() == "auto":
        detected = _detect_wow_dir()
        if not detected:
            detected = input("请输入魔兽 1.12 / 1.14 客户端目录（包含 WoW.exe 或 _classic_era_）: ").strip().strip('"')
        wow_dir = detected
    root = _resolve_wow_client_root(Path(wow_dir.strip().strip('"')))
    src = REPO_ROOT / "visor" / "games" / "wow_classic" / "addon" / "VisorField"
    dst = root / "Interface" / "AddOns" / "VisorField"
    dst.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    backup_dir = dst / "_backups"
    is_modern = (root / "WowClassic.exe").is_file()
    for item in src.iterdir():
        if not item.is_file():
            continue
        target = dst / item.name
        payload = item.read_bytes()
        if is_modern and item.name == "VisorField.toc":
            # Ensure classic-era 1.14.2 loads VisorField cleanly without "out of date" warnings.
            payload = payload.replace(b"## Interface: 11200", b"## Interface: 11402")
        if target.exists() and target.read_bytes() != payload:
            bak = dst / f"{item.name}.bak"
            shutil.copy2(target, bak)
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup_dir / f"{item.name}.{ts}.bak")
        target.write_bytes(payload)
    return dst


def inspect_image(path: str, roi: tuple[int, int, int, int] | None = None, *, camera=None, overlay=None) -> int:
    frame = cv2.imread(path)
    if frame is None:
        print(f"无法读取图片: {path}", file=sys.stderr)
        return 1
    frame = _crop_roi(frame, roi)
    snap = decode_lamp_frame(frame, robust=True)
    facing = read_minimap_facing(frame)
    plates = detect_enemy_nameplates(frame)
    print(f"image={path} shape={frame.shape[1]}x{frame.shape[0]}")
    print(f"facing={facing} enemy_nameplates={plates}")
    mobs = MobScan(camera or CameraModel()).update(frame, 0)
    from visor.games.wow_classic.visual_escape import ground_lanes
    print("ground_lanes (left/Q, forward/W, right/E)=", json.dumps(ground_lanes(frame)))
    print("visible_mobs=", json.dumps([asdict(m) for m in mobs]))
    if overlay:
        marked = frame.copy()
        for m in mobs:
            cv2.drawMarker(marked, (m.x, m.y), (0, 255, 0), markerSize=18)
            label = f"#{m.id} {m.bearing:+.0f}deg"
            if m.eta is not None:
                label += f" ~{m.yards:.1f}yd {m.eta:.2f}s"
            cv2.putText(marked, label, (m.x, m.y-12), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,0), 1)
        if not cv2.imwrite(str(overlay), marked):
            raise OSError(f"Cannot write overlay: {overlay}")
    if snap is None:
        print("lamp_strip=NOT_FOUND (请确认游戏内已启用 VisorField 插件)")
        return 2
    print("snapshot=", json.dumps(snap.to_summary(), ensure_ascii=False))
    ctrl = LevelerController(target_level=10, camera=camera)
    ctrl.setup_done = True
    step = ctrl.step(snap, frame, now=10.0)
    print(
        "next_action=",
        json.dumps(
            {
                "state": step.state,
                "reason": step.reason,
                "commands": [c.model_dump(exclude_none=True) for c in step.commands],
            },
            ensure_ascii=False,
        ),
    )
    return 0


class _JsonlLogger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = path.open("a", encoding="utf-8", buffering=1)

    def write(self, **fields) -> None:
        fields["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        self._fp.write(json.dumps(fields, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self._fp.close()


class _Shots:
    """Screenshots of the steps that matter when walking in to a quest NPC.

    A turn-in that comes to nothing leaves a one-line reason and a map position; guessing the
    chapel's doorway from those alone has been wrong twice. Per step the first two frames are
    kept, and for the two that move the character also the latest one.
    """

    TAGS = (
        ("绕到教堂门前", "road"), ("定位最近的友方NPC", "look"), ("进门走向任务NPC", "walk"),
        ("被墙挡住", "wall"), ("悬停任务标记", "mark"), ("悬停确认", "click"),
        ("扫寻任务NPC", "sweep"), ("打怪", "gaveup"),
    )
    ROLLING = ("walk", "wall")

    def __init__(self, folder: Path, keep_runs: int = 6) -> None:
        self.folder = folder / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.keep_runs = keep_runs
        self.seen: dict[str, int] = {}

    def keep(self, frame, res, snap) -> None:
        if res.state == "DIALOG" and "交付" in res.reason:
            tag = "panel"  # the quest panel is open: the NPC was reached
        elif res.state != "TURNIN":
            return
        else:
            tag = next((tag for part, tag in self.TAGS if part in res.reason), None)
            if tag is None:
                return
        n = self.seen.get(tag, 0) + 1
        self.seen[tag] = n
        if n > 2 and tag not in self.ROLLING:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            name = f"{tag}-{n:02d}-{snap.x:.2f}-{snap.y:.2f}.jpg" if n <= 2 else f"latest-{tag}.jpg"
            if not cv2.imwrite(str(self.folder / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                return
            if n == 1:
                print(f"[截图] 交任务过程截图保存到 {self.folder}", flush=True)
                for old in sorted(self._runs())[: -self.keep_runs]:
                    shutil.rmtree(old, ignore_errors=True)
        except (OSError, cv2.error):
            pass  # a screenshot is a nicety; it must never stop the run

    def _runs(self) -> list[Path]:
        parent = self.folder.parent
        return sorted(
            p for p in parent.iterdir()
            if p.is_dir() and len(p.name) == 15 and p.name[:8].isdigit() and p.name[8] == "-"
        )


class _TelemetryGate:
    def __init__(self, logger, log_path):
        self.logger = logger
        self.image = Path(log_path).with_name("wow-status-pause.png")
        self.seen_v2 = False
        self.warned_v1 = False
        self.control_y = None
        self.beat = None
        self.beat_since = 0.0
        self.paused_at = None
        self.next_report = 0.0
        self.reported = False

    def accepts(self, snap, frame, now):
        reason = None
        # Under occlusion, the tolerant decoder can mistake a lower row for row 1.
        shifted_partial = (snap is not None and not snap.v2_ready and self.control_y is not None
                           and abs(snap.row0.center[1] - self.control_y) > snap.row0.pitch)
        if snap is None or shifted_partial:
            reason = "第1行控制状态未识别"
        else:
            if snap.beat != self.beat:
                self.beat, self.beat_since = snap.beat, now
            if snap.v2_ready:
                self.control_y = snap.row0.center[1]
                self.seen_v2 = True
            if snap.first_missing_row in (2, 3) or (self.seen_v2 and not snap.v2_ready):
                reason = f"第{snap.first_missing_row}行未识别"
            elif not snap.has_coords and not snap.v2_ready:
                reason = "地图坐标尚未同步"
            elif now - self.beat_since > 6:
                reason = "VisorField 心跳超过 6 秒未更新"
            elif not snap.v2_ready and not self.warned_v1:
                self.warned_v1 = True
                print("[提示] 当前识别到三行状态条，使用旧版遥测。", flush=True)

        if reason is None:
            if self.reported:
                print(f"[恢复] 状态条已恢复，坐标 ({snap.x:.2f},{snap.y:.2f})", flush=True)
                self.logger.write(event="telemetry_resume", seconds=round(now-self.paused_at, 2),
                                  x=snap.x, y=snap.y)
            self.paused_at = None
            self.reported = False
            return True

        if self.paused_at is None:
            self.paused_at = now
            self.next_report = now + .5
        if now >= self.next_report:
            seconds = round(now - self.paused_at, 2)
            fields = {}
            if not self.reported:
                h, w = frame.shape[:2]
                strip = frame[:max(80, h//4), :max(120, 3*w//4)]
                try:
                    if strip.size and cv2.imwrite(str(self.image), strip):
                        fields["image"] = str(self.image)
                except (OSError, cv2.error):
                    pass
            print(f"[等待] {reason}，已暂停 {seconds:.1f} 秒", flush=True)
            self.logger.write(event="telemetry_pause", reason=reason, seconds=seconds, **fields)
            self.reported = True
            self.next_report = now + 5
        return False


def _run_pc(args: argparse.Namespace, ctrl: LevelerController, logger: _JsonlLogger) -> int:
    from visor.executor.windows_local import Desktop
    from visor.games.foreground import ForegroundGame

    roi = _parse_roi(args.roi)
    desktop = Desktop()
    desktop.physical_pixels()
    print(
        f"[PC模式] 等待你切到 WoW.exe / WowClassic.exe 窗口... 目标等级: {args.target_level} | "
        f"Alt-Tab 自动暂停 | F12 立即退出",
        flush=True,
    )

    last_print = 0.0
    last_state = ""
    telemetry = _TelemetryGate(logger, args.log)
    shots = _Shots(Path(args.log).with_name("wow-turnin-shots"))
    wow_exes = ("WoW.exe", "WowClassic.exe")
    wow_exes_cf = {e.casefold() for e in wow_exes}

    while not (desktop.user.GetAsyncKeyState(0x7B) & 0x8000):
        if desktop.foreground_exe().casefold() not in wow_exes_cf:
            time.sleep(0.25)
            continue

        ctrl.escape.reset()
        ctrl.setup_done = False  # A previous SETUP click may have been cancelled on focus loss.
        game = ForegroundGame(desktop, wow_exes)
        print(f"[PC模式] 已接管前台 WoW 窗口 {game.region}，开始运行。", flush=True)
        logger.write(event="attach", backend="pc", region=list(game.region))
        try:
            while game.active() and not (desktop.user.GetAsyncKeyState(0x7B) & 0x8000):
                now = time.monotonic()
                frame = _crop_roi(game.capture.grab(), roi)
                snap = decode_lamp_frame(frame, robust=True)
                if not telemetry.accepts(snap, frame, now):
                    time.sleep(.10)
                    continue

                res = ctrl.step(snap, frame, now)
                shots.keep(frame, res, snap)
                if res.state != last_state or now - last_print >= 2.0 or res.commands or res.state in ("QUEST_PICKUP", "QUEST_ACCEPT"):
                    summary = snap.to_summary()
                    if res.state != last_state or now - last_print >= 2.0:
                        print(
                            f"[{res.state:<9}] Lv{summary['lvl']}({summary['xp']:>2}%) "
                            f"HP:{summary['hp']:>3}% Pos:({summary['x']:>5.2f},{summary['y']:>5.2f}) "
                            f"K:{ctrl.kills} D:{ctrl.deaths} | {res.reason}",
                            flush=True,
                        )
                        last_print = now
                        last_state = res.state
                    if res.commands or res.done or res.state in ("NAV_WAIT", "AVOID", "QUEST_ACCEPT", "QUEST_PICKUP"):
                        logger.write(
                            event="step",
                            state=res.state,
                            reason=res.reason,
                            visible_mobs=[asdict(m) for m in ctrl.scan.visible] if ctrl.scan.last_time == now else [],
                            kills=ctrl.kills,
                            deaths=ctrl.deaths,
                            snap=summary,
                            cmds=[c.model_dump(exclude_none=True) for c in res.commands],
                        )

                for cmd in res.commands:
                    game.emit(cmd)
                    if cmd.op == "key_tap" and cmd.hold_ms:
                        time.sleep(0.03)
                    elif cmd.op == "mouse_click":
                        time.sleep(0.05)
                        # Park cursor off the top-left lamp strip so it never occludes Row 1..3
                        if cmd.y is not None and cmd.y < 85 and (cmd.x is None or cmd.x < 460):
                            fh, fw = frame.shape[:2]
                            game.emit(Command(op="mouse_move", x=fw // 2, y=int(fh * 0.14)))

                if res.done:
                    print(f"[完成] {res.reason}！累计击杀 {ctrl.kills}，死亡 {ctrl.deaths}。", flush=True)
                    return 0

                time.sleep(args.tick)
        except RuntimeError as exc:
            print(f"[暂停] {exc} — 切回 WoW 窗口将自动恢复，按 F12 退出。", flush=True)
            logger.write(event="pause", reason=str(exc))
            time.sleep(0.5)
        finally:
            game.close()

    print("[停止] 检测到 F12，已安全释放全部按键并退出。", flush=True)
    logger.write(event="stop", reason="F12", kills=ctrl.kills, deaths=ctrl.deaths)
    return 0


def _run_rp2040(args: argparse.Namespace, ctrl: LevelerController, logger: _JsonlLogger) -> int:
    if not args.port:
        raise ValueError("rp2040 后端必须指定 --port（如 COM5 或 /dev/ttyACM0）")
    roi = _parse_roi(args.roi)
    cap = cv2.VideoCapture(args.camera)
    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频采集设备 camera={args.camera}")

    ok, sample = cap.read()
    if not ok or sample is None:
        cap.release()
        raise RuntimeError(f"采集设备 camera={args.camera} 读帧失败")
    sample = _crop_roi(sample, roi)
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
    executor = RP2040Executor(cfg)
    print(
        f"[J1900/RP2040模式] camera={args.camera} ({sw}x{sh}) port={args.port} "
        f"目标等级: {args.target_level} | Ctrl+C 退出",
        flush=True,
    )
    logger.write(event="start", backend="rp2040", camera=args.camera, size=[sw, sh], port=args.port)

    last_print = 0.0
    last_state = ""
    telemetry = _TelemetryGate(logger, args.log)
    shots = _Shots(Path(args.log).with_name("wow-turnin-shots"))
    try:
        while True:
            ok, raw = cap.read()
            if not ok or raw is None:
                time.sleep(0.1)
                continue
            frame = _crop_roi(raw, roi)
            now = time.monotonic()
            snap = decode_lamp_frame(frame, robust=True)
            if not telemetry.accepts(snap, frame, now):
                time.sleep(.10)
                continue

            res = ctrl.step(snap, frame, now)
            summary = snap.to_summary()
            shots.keep(frame, res, snap)
            if res.state != last_state or now - last_print >= 2.0:
                print(
                    f"[{res.state:<9}] Lv{summary['lvl']}({summary['xp']:>2}%) "
                    f"HP:{summary['hp']:>3}% Pos:({summary['x']:>5.2f},{summary['y']:>5.2f}) "
                    f"K:{ctrl.kills} D:{ctrl.deaths} | {res.reason}",
                    flush=True,
                )
                last_print = now
                last_state = res.state
            if res.commands or res.done or res.state in ("NAV_WAIT", "AVOID", "QUEST_ACCEPT", "QUEST_PICKUP"):
                logger.write(
                    event="step",
                    state=res.state,
                    reason=res.reason,
                    visible_mobs=[asdict(m) for m in ctrl.scan.visible] if ctrl.scan.last_time == now else [],
                    kills=ctrl.kills,
                    deaths=ctrl.deaths,
                    snap=summary,
                    cmds=[c.model_dump(exclude_none=True) for c in res.commands],
                )
            for cmd in res.commands:
                executor.execute(cmd)
                if cmd.op == "mouse_click" and cmd.y is not None and cmd.y < 85 and (cmd.x is None or cmd.x < 460):
                    executor.execute(Command(op="mouse_move", x=sw // 2, y=int(sh * 0.14)))
            if res.done:
                print(f"[完成] {res.reason}！累计击杀 {ctrl.kills}，死亡 {ctrl.deaths}。", flush=True)
                return 0
            time.sleep(args.tick)
    except KeyboardInterrupt:
        print("\n[停止] 收到 Ctrl+C，已释放全部按键。", flush=True)
        return 0
    finally:
        try:
            executor.execute(Command(op="stop_all"))
        finally:
            cap.release()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="WoW 1.12 纯视觉确定性 1-10 级自动升级器（PC 与 J1900+USB采集+RP2040 通用）"
    )
    p.add_argument("--backend", choices=["pc", "rp2040"], default="pc", help="运行后端")
    p.add_argument("--aggro-radius", type=float, default=12.0, help="视觉避怪预警半径（估算码数）")
    p.add_argument("--combat-role", choices=("solo", "damage", "healer"), default="solo",
                   help="单人、组队输出或小队治疗；组队时按目标匹配的 KTM 估算控制输出仇恨")
    p.add_argument("--target-level", type=int, default=10, help="目标等级，默认 10")
    p.add_argument("--rest-low", type=int, default=72, help="低于此血量百分比进入脱战回血")
    p.add_argument("--rest-high", type=int, default=92, help="回血至此百分比后继续打怪")
    p.add_argument("--no-turnin", action="store_true", help="禁用任务完成后自动回教堂交任务")
    p.add_argument("--travel-graph", default=str(REPO_ROOT / "profiles/wow-map/tirisfal.json"),
                   help="任务导航路网（WoW 1.12 提瑞斯法）")
    p.add_argument("--route", default=None, help="可选自定义路线 JSON 文件 [[x,y], ...]")
    p.add_argument("--tick", type=float, default=0.10, help="主循环间隔秒数（默认 0.10 = 10Hz）")
    p.add_argument("--camera", type=int, default=0, help="rp2040 后端使用的 USB 采集设备编号")
    p.add_argument("--width", type=int, default=0, help="USB 采集请求宽度（0=默认）")
    p.add_argument("--height", type=int, default=0, help="USB 采集请求高度（0=默认）")
    p.add_argument("--roi", default=None, help="可选画面裁剪区域 x,y,w,h（外置摄像头拍显示器时使用）")
    p.add_argument("--port", default="", help="RP2040 USB 串口（如 COM5 或 /dev/ttyACM0）")
    p.add_argument("--baud", type=int, default=115200, help="RP2040 串口波特率")
    p.add_argument("--log", default="logs/wow-leveler.jsonl", help="运行日志路径")
    p.add_argument("--install-addon", default=None, help="同步新版 VisorField 到魔兽客户端根目录")
    p.add_argument("--inspect", default=None, help="离线解析一张截图并打印状态与决策")
    p.add_argument('--overlay', help='保存 --inspect 的候选目标标记图')
    p.add_argument('--camera-model', help='固定镜头的 CameraModel 参数 JSON 文件')
    p.add_argument("--no-nav-vlm", action="store_true", help="通路不明时停步，仅使用本地 OpenCV")
    return p


def _navigation_advisor():
    from visor.config import load_config
    from visor.decision.opencode_go import OPENCODE_GO_API_KEY_ENV
    from visor.decision.vlm import VisionAdvisor
    from visor.games.wow_classic.ui_compiler import (
        configured_vlm_api_key,
        default_vlm_endpoint,
    )

    from visor.decision.opencode_go import is_deepseek_url

    defaults = load_config().decision.vlm
    explicit_url = (os.getenv("VISOR_VLM_BASE_URL") or "").strip()
    opencode_key = os.getenv(OPENCODE_GO_API_KEY_ENV)
    if explicit_url and is_deepseek_url(explicit_url):
        opencode_key = None  # 显式指向 DeepSeek 官方时不能把 OpenCode Key 发过去
    key = (
        os.getenv("VISOR_VLM_API_KEY")
        or opencode_key
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("VISOR_ASSISTANT_KEY")
        or configured_vlm_api_key()
    )
    vlm_url, vlm_model = default_vlm_endpoint()
    cfg = defaults.model_copy(update={
        "provider": "openai",
        "base_url": vlm_url.removesuffix("/chat/completions"),
        "model": vlm_model,
        "enabled": bool(key),
        "api_key": key,
        "api_key_env": OPENCODE_GO_API_KEY_ENV if opencode_key else "DEEPSEEK_API_KEY",
        "min_confidence": max(.7, defaults.min_confidence),
    })
    return VisionAdvisor(cfg)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.install_addon:
        dest = install_addon(args.install_addon)
        print(f"[成功] 已同步 VisorField v3（精简顶边版，原文件已时间戳备份至 _backups/）到: {dest}")
        print("请在魔兽世界聊天框输入 /reload 或 /script ReloadUI() 重新加载插件（支持 /vf hud /vf compact /vf legacy）。")
        return 0
    model_params = json.loads(Path(args.camera_model).read_text(encoding="utf-8-sig")) if args.camera_model else {}
    samples = model_params.pop("measurements", None)
    camera = CameraModel.from_measurements(**samples, **model_params) if samples is not None else CameraModel(**model_params)
    if args.inspect:
        return inspect_image(args.inspect, _parse_roi(args.roi), camera=camera, overlay=args.overlay)

    advisor = None if args.no_nav_vlm else _navigation_advisor()
    if advisor:
        if advisor.cfg.enabled:
            source = "环境变量" if (
                os.getenv("OPENCODE_API_KEY")
                or os.getenv("DEEPSEEK_API_KEY")
                or os.getenv("VISOR_VLM_API_KEY")
                or os.getenv("VISOR_ASSISTANT_KEY")
            ) else "配置文件"
            print(f"[导航] 视觉模型 {advisor.cfg.model} 已启用（密钥来源：{source}）。", flush=True)
        else:
            print(
                f"[导航] {advisor.cfg.model} 缺少 API 密钥，识图未启用；可用通路交给内网决断选择，需要看图时停步。\n"
                "       设置环境变量 OPENCODE_API_KEY（OpenCode Go），或在 config.yaml 的 decision.arbiter.planner.api_key 填入 Key。",
                flush=True,
            )

    decision_endpoint = ArbiterSelectorConfig(
        provider="chinese_decision", model="chinese-decision-0.8b",
        base_url=os.getenv("WOW_DECISION_BASE_URL", "http://10.0.0.103:8787"), timeout_s=2,
    )
    print(f"[导航] 内网决断 {decision_endpoint.base_url}/v1/decide", flush=True)
    from visor.games.wow_classic.nav_graph import NavGraph
    graph = None
    if not args.route and not args.no_turnin:
        graph = NavGraph.load(args.travel_graph)
        if graph.zone_hash not in (32560, 43052, 65130) or not graph.nodes:
            raise ValueError("任务导航需要提瑞斯法地图路网")
    ctrl = LevelerController(
        travel_graph=graph,
        combat_role=args.combat_role,
        aggro_radius=args.aggro_radius,
        decision_endpoint=decision_endpoint,
        target_level=args.target_level,
        navigation_advisor=advisor,
        camera=camera,
        rest_low_hp=args.rest_low,
        rest_high_hp=args.rest_high,
        auto_turnin=not args.no_turnin,
        custom_waypoints=_load_custom_route(args.route),
    )
    logger = _JsonlLogger(REPO_ROOT / args.log)
    try:
        if args.backend == "pc":
            return _run_pc(args, ctrl, logger)
        return _run_rp2040(args, ctrl, logger)
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
