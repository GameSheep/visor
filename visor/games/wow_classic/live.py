"""Start the standalone Windows field runner for a Vanilla 1.12 client."""

import json
import math
import shutil
import tempfile
import time
from pathlib import Path

from visor.executor.windows_local import Desktop
from visor.games.foreground import ForegroundGame
from visor.games.status_lamps import read_lamp_row
from visor.games.waypoints import TrailFollower

from .field import FieldController, Lamp
from .vision import candidates


def install(client):
    client = Path(client)
    if (client / "_classic_era_" / "WowClassic.exe").is_file():
        client = client / "_classic_era_"
    elif (client / "_classic_" / "WowClassic.exe").is_file():
        client = client / "_classic_"
    if not ((client / "WoW.exe").is_file() or (client / "Wow.exe").is_file() or (client / "WowClassic.exe").is_file()):
        raise ValueError("请选择包含 WoW.exe 或 WowClassic.exe 的客户端目录")
    source = Path(__file__).with_name("addon") / "VisorField"
    parent = client / "Interface" / "AddOns"
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / source.name
    if dest.exists():
        if all(
            (dest / p.name).is_file() and (dest / p.name).read_bytes() == p.read_bytes()
            for p in source.iterdir()
        ):
            return dest
        raise ValueError(f"已有不同版本，请备份并移开后再安装：{dest}")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / source.name
        shutil.copytree(source, stage)
        stage.rename(dest)
    return dest


def map_fix(frame):
    row = read_lamp_row(frame, 40)
    if not row:
        return None

    zone, x, y = row.number(0, 16), row.number(16, 28), row.number(28, 40)
    return (zone, x, y) if (x or y) else None


def load_trail(path):
    points = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("路线至少需要两个位置点")
    for p in points:
        if (
            not isinstance(p, list)
            or len(p) != 3
            or any(type(v) != int for v in p)
            or not 0 <= p[0] <= 65535
            or not all(0 <= v <= 4095 for v in p[1:])
        ):
            raise ValueError("路线位置点格式错误")
    return TrailFollower(points)


def run(args):
    follower = load_trail(args.route) if args.route else None
    desktop = Desktop()
    desktop.physical_pixels()
    print("等待前台 WoW.exe / WowClassic.exe。进入角色后自动开始，F12 结束。", flush=True)
    wow_exes = ("WoW.exe", "WowClassic.exe")
    wow_exes_cf = {e.casefold() for e in wow_exes}
    while desktop.foreground_exe().casefold() not in wow_exes_cf:
        if desktop.user.GetAsyncKeyState(0x7B) & 0x8000:
            return
        time.sleep(0.12)
    game = ForegroundGame(desktop, wow_exes)
    brain = FieldController()
    points = []
    journal = None
    last_evidence = None
    last_status = None
    last_beat = None
    changed = None
    first = time.monotonic()
    before_walk = None
    stalled = 0
    walked = 0
    try:
        if getattr(args, "journal", None):
            journal = args.journal.open("x", encoding="utf-8", buffering=1)
        while game.active() and not desktop.user.GetAsyncKeyState(0x7B) & 0x8000:
            frame = game.capture.grab()
            row = read_lamp_row(frame, 29)
            now = time.monotonic()
            if (
                row is None
                or last_beat is None
                or row.bits[Lamp.HEARTBEAT - 1] == last_beat
            ):
                if now - (changed or first) > (4 if changed is not None else 90):
                    raise RuntimeError(
                        "没有收到角色状态更新。请安装并启用 VisorField，进入角色后再运行"
                    )
                if row is not None and last_beat is None:
                    last_beat = row.bits[Lamp.HEARTBEAT - 1]
                time.sleep(0.045)
                continue
            last_beat = row.bits[Lamp.HEARTBEAT - 1]
            changed = now
            fix = map_fix(frame)
            if args.record:
                if (
                    fix
                    and row.bits[Lamp.READY - 1]
                    and (
                        not points
                        or points[-1][0] != fix[0]
                        or math.dist(points[-1][1:], fix[1:]) >= 3
                    )
                ):
                    points.append(fix)
                time.sleep(0.05)
                continue
            x0, y0, w, h = game.region
            mx, my = desktop.cursor()
            cursor = (mx - x0, my - y0)
            objects = candidates(frame)
            if row.bits[Lamp.DEAD_TARGET - 1] and brain.corpse_point:
                cx, cy = brain.corpse_point
                for dx, dy in ((0, 0.04), (-0.04, 0.06), (0.04, 0.06), (0, 0.10)):
                    objects.append(
                        (
                            "corpse",
                            min(w - 1, max(0, int(cx + w * dx))),
                            min(h - 1, int(cy + h * dy)),
                        )
                    )
            if not row.bits[Lamp.COMBAT - 1]:
                # Ground objects have no unit frame. Hover samples for tooltip confirmation.
                for xx, yy in ((0.45, 0.55), (0.55, 0.55), (0.5, 0.64)):
                    objects.append(("object", int(w * xx), int(h * yy)))
            status, cmd = brain.step(row, objects, now, grind=args.grind, cursor=cursor)
            if follower and status == "转向观察周围" and not row.bits[Lamp.COMBAT - 1]:
                key = follower.advance(fix)
                if key in ("done", "wrong_map", "stuck"):
                    print("路线结束或需要重新定位：", key)
                    break
                if key == "wait":
                    cmd = None
                    status = "等待地图定位"
                else:
                    cmd.key = key
                    cmd.hold_ms = 450 if key == "UP" else 190
                    status = "沿路线移动 " + key
                brain.turns = 0
            elif (
                status == "转向观察周围"
                and fix
                and not row.bits[Lamp.COMBAT - 1]
                and not any(kind == "enemy" for kind, _, _ in objects)
            ):
                if before_walk and fix[0] == before_walk[0]:
                    stalled = (
                        stalled + 1 if math.dist(fix[1:], before_walk[1:]) < 1 else 0
                    )
                if stalled >= 3 or walked >= 28:
                    print("短程探索结束或位置未变化，需确认下一段路")
                    break
                before_walk = fix
                walked += 1
                cmd.key = "UP"
                cmd.hold_ms = 450
                status = "向前探索并核对位移"
                brain.turns = 0
            if journal:
                stats = read_lamp_row(frame, 19)
                evidence = (
                    tuple(stats.bits) if stats else (),
                    row.bits[Lamp.COMBAT - 1],
                    row.bits[Lamp.DEAD_TARGET - 1],
                    row.bits[Lamp.DIALOG - 1],
                )
                if cmd or evidence != last_evidence:
                    print(
                        json.dumps(
                            {
                                "seconds": round(now - first, 2),
                                "status": status,
                                "command": cmd.model_dump(exclude_none=True)
                                if cmd
                                else None,
                                "combat": evidence[1],
                                "target_dead": evidence[2],
                                "map_fix": fix,
                                "health_pct": stats.number(0, 7) if stats else None,
                                "resource_pct": stats.number(7, 14) if stats else None,
                                "active_quests": stats.number(14, 19)
                                if stats
                                else None,
                            },
                            ensure_ascii=False,
                        ),
                        file=journal,
                    )
                    last_evidence = evidence
            if status != last_status and status != "等待动作反馈":
                print(status, flush=True)
                last_status = status
            if "停机接管" in status:
                break
            if cmd:
                game.emit(cmd)
            time.sleep(0.045)
    finally:
        if journal:
            journal.close()
        game.close()
        if args.record and len(points) >= 2:
            with args.record.open("x", encoding="utf-8") as out:
                json.dump(points, out)
            print(f"已保存 {len(points)} 个路线点：{args.record}")


# Historical fixture helpers above are kept for protocol regression tests.
# Both user-facing invocation paths dispatch to the raw-screen runtime.
from .screen_runner import main

if __name__ == "__main__":
    raise SystemExit(main())
