"""Local read-only system diagnostics, clock/date reporting, and reminders.

Zero extra third-party dependencies: uses Python stdlib + Windows ctypes/CLI
fallbacks with tight timeouts so every query is fast, deterministic, and safe.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import json
import os
import platform
import re
import shutil
import socket
import string
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .paths import data

_WEEKDAYS_CN = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


def format_bytes(num_bytes: int | float) -> str:
    val = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} TB"


def _day_period_cn(hour: int) -> str:
    if hour < 6:
        return "凌晨"
    if hour < 9:
        return "早上"
    if hour < 12:
        return "上午"
    if hour < 14:
        return "中午"
    if hour < 18:
        return "下午"
    if hour < 23:
        return "晚上"
    return "深夜"


def _uptime_seconds() -> float | None:
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetTickCount64.restype = ctypes.c_ulonglong
            return float(k32.GetTickCount64()) / 1000.0
        except Exception:  # noqa: BLE001
            return None
    proc_uptime = Path("/proc/uptime")
    if proc_uptime.exists():
        try:
            return float(proc_uptime.read_text(encoding="utf-8").split()[0])
        except Exception:  # noqa: BLE001
            return None
    return None


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days} 天")
    if hours:
        parts.append(f"{hours} 小时")
    if mins:
        parts.append(f"{mins} 分钟")
    if not parts:
        parts.append(f"{secs} 秒")
    return " ".join(parts)


def current_time_info(now: dt.datetime | None = None) -> dict[str, Any]:
    cur = now or dt.datetime.now().astimezone()
    weekday = _WEEKDAYS_CN[cur.weekday()]
    period = _day_period_cn(cur.hour)
    tz_name = cur.tzname() or ""
    offset = cur.strftime("%z")
    tz_label = f"{tz_name} (UTC{offset[:3]}:{offset[3:]})" if len(offset) == 5 else (tz_name or "本地时区")
    uptime = _uptime_seconds()
    return {
        "iso": cur.isoformat(timespec="seconds"),
        "date": cur.strftime("%Y-%m-%d"),
        "date_cn": f"{cur.year}年{cur.month}月{cur.day}日",
        "time": cur.strftime("%H:%M:%S"),
        "weekday": weekday,
        "period": period,
        "timezone": tz_label,
        "uptime_s": round(uptime, 1) if uptime is not None else None,
    }


def current_time_report(now: dt.datetime | None = None) -> str:
    info = current_time_info(now)
    lines = [
        f"现在是 {info['date_cn']} {info['weekday']} {info['period']} {info['time']}（{info['timezone']}）",
    ]
    if info["uptime_s"] is not None:
        lines.append(f"本机已持续运行：{_format_duration(info['uptime_s'])}")
    return "\n".join(lines)


def _memory_info() -> dict[str, Any]:
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total = int(stat.ullTotalPhys)
                avail = int(stat.ullAvailPhys)
                used = max(0, total - avail)
                return {
                    "total": total,
                    "available": avail,
                    "used": used,
                    "percent": int(stat.dwMemoryLoad),
                }
        except Exception:  # noqa: BLE001
            pass
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            raw = meminfo.read_text(encoding="utf-8")
            m_tot = re.search(r"MemTotal:\s+(\d+)\s+kB", raw)
            m_avail = re.search(r"MemAvailable:\s+(\d+)\s+kB", raw)
            if m_tot and m_avail:
                total = int(m_tot.group(1)) * 1024
                avail = int(m_avail.group(1)) * 1024
                used = max(0, total - avail)
                pct = int(round(used * 100 / max(1, total)))
                return {"total": total, "available": avail, "used": used, "percent": pct}
        except Exception:  # noqa: BLE001
            pass
    return {}


def _battery_info() -> dict[str, Any]:
    if sys.platform == "win32":
        try:
            class _SYSTEM_POWER_STATUS(ctypes.Structure):
                _fields_ = [
                    ("ACLineStatus", ctypes.c_byte),
                    ("BatteryFlag", ctypes.c_byte),
                    ("BatteryLifePercent", ctypes.c_byte),
                    ("SystemStatusFlag", ctypes.c_byte),
                    ("BatteryLifeTime", ctypes.c_ulong),
                    ("BatteryFullLifeTime", ctypes.c_ulong),
                ]

            sps = _SYSTEM_POWER_STATUS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps)):
                flag = sps.BatteryFlag & 0xFF
                pct = sps.BatteryLifePercent & 0xFF
                ac = sps.ACLineStatus & 0xFF
                if flag == 128 or pct == 255:
                    return {"has_battery": False, "ac_online": ac == 1}
                return {
                    "has_battery": True,
                    "percent": pct,
                    "ac_online": ac == 1,
                    "charging": bool(flag & 8),
                }
        except Exception:  # noqa: BLE001
            pass
    return {"has_battery": False}


def _disk_info(drive: str = "") -> list[dict[str, Any]]:
    drives: list[str] = []
    if drive:
        cleaned = drive.strip().rstrip(":\\/")
        if sys.platform == "win32" and len(cleaned) == 1 and cleaned.isalpha():
            drives = [f"{cleaned.upper()}:\\"]
        else:
            drives = [drive]
    elif sys.platform == "win32":
        for letter in string.ascii_uppercase:
            root = f"{letter}:\\"
            if os.path.exists(root):
                drives.append(root)
    else:
        drives = ["/"]

    rows: list[dict[str, Any]] = []
    for root in drives:
        try:
            usage = shutil.disk_usage(root)
            pct = round(usage.used * 100.0 / max(1, usage.total), 1)
            rows.append({
                "mount": root,
                "total": usage.total,
                "used": usage.used,
                "free": usage.free,
                "percent": pct,
            })
        except OSError:
            continue
    return rows


def _run_cmd_quiet(args: list[str], *, timeout: float = 3.0) -> str:
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": timeout,
            "errors": "replace",
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(args, **kwargs)
        return (proc.stdout or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def _cpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "name": platform.processor() or platform.machine(),
        "cores": os.cpu_count() or 1,
        "load_percent": None,
    }
    if sys.platform == "win32":
        out = _run_cmd_quiet(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average"],
            timeout=3.5,
        )
        m = re.search(r"(\d+(?:\.\d+)?)", out)
        if m:
            info["load_percent"] = float(m.group(1))
    else:
        try:
            load1, _, _ = os.getloadavg()
            info["load_percent"] = round(min(100.0, load1 * 100.0 / max(1, info["cores"])), 1)
        except (OSError, AttributeError):
            pass
    return info


def _network_info() -> dict[str, Any]:
    hostname = socket.gethostname()
    local_ip = ""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
    except OSError:
        try:
            local_ip = socket.gethostbyname(hostname)
        except OSError:
            local_ip = ""

    wifi_ssid = ""
    wifi_signal = ""
    wifi_adapter = ""
    wifi_state = ""
    if sys.platform == "win32":
        out = _run_cmd_quiet(["netsh", "wlan", "show", "interfaces"], timeout=2.5)
        for line in out.splitlines():
            if not wifi_adapter:
                m = re.match(r"^\s*(?:Name|名称)\s*:\s*(.+)$", line, re.IGNORECASE)
                if m and m.group(1).strip():
                    wifi_adapter = m.group(1).strip()
            if not wifi_state:
                m = re.match(r"^\s*(?:State|状态)\s*:\s*(.+)$", line, re.IGNORECASE)
                if m and m.group(1).strip():
                    wifi_state = m.group(1).strip()
            if not wifi_ssid:
                m = re.match(r"^\s*SSID\s*:\s*(.+)$", line, re.IGNORECASE)
                if m and m.group(1).strip():
                    wifi_ssid = m.group(1).strip()
            if not wifi_signal:
                m = re.match(r"^\s*(?:Signal|信号)\s*:\s*(.+)$", line, re.IGNORECASE)
                if m:
                    wifi_signal = m.group(1).strip()
        if any(tok in wifi_state.casefold() for tok in ("disconnect", "断开", "未连接")):
            wifi_ssid = ""
    return {
        "hostname": hostname,
        "local_ip": local_ip or "未获取到",
        "wifi_ssid": wifi_ssid,
        "wifi_signal": wifi_signal,
        "wifi_adapter": wifi_adapter,
        "wifi_state": wifi_state,
    }


def _top_processes(limit: int = 10) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if sys.platform == "win32":
        out = _run_cmd_quiet(["tasklist", "/FO", "CSV", "/NH"], timeout=3.0)
        agg: dict[str, int] = {}
        counts: dict[str, int] = {}
        for line in out.splitlines():
            parts = [p.strip().strip('"') for p in line.split('","')]
            if len(parts) < 5:
                continue
            name = parts[0]
            mem_digits = re.sub(r"[^0-9]", "", parts[4])
            mem_kb = int(mem_digits) if mem_digits else 0
            agg[name] = agg.get(name, 0) + mem_kb
            counts[name] = counts.get(name, 0) + 1
        for name, mem_kb in sorted(agg.items(), key=lambda kv: kv[1], reverse=True)[:limit]:
            rows.append({"name": name, "count": counts[name], "memory_mb": round(mem_kb / 1024.0, 1)})
    return rows


def system_snapshot(topic: str = "overview") -> dict[str, Any]:
    """Return structured read-only system metrics for the requested topic."""
    q = (topic or "overview").strip().casefold()
    snap: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "time": current_time_info(),
    }
    drive_match = re.search(r"\b([a-zA-Z])\s*(?:盘|:)", topic or "")
    drive = drive_match.group(1) if drive_match else ""

    if q in ("time", "date", "clock", "时间", "日期"):
        return snap
    if q in ("disk", "storage", "磁盘", "空间", "硬盘") or drive:
        snap["disks"] = _disk_info(drive)
        return snap
    if q in ("memory", "ram", "内存"):
        snap["memory"] = _memory_info()
        return snap
    if q in ("cpu", "处理器"):
        snap["cpu"] = _cpu_info()
        return snap
    if q in ("network", "wifi", "wi-fi", "ip", "网络"):
        snap["network"] = _network_info()
        return snap
    if q in ("battery", "power", "电池", "电量"):
        snap["battery"] = _battery_info()
        return snap
    if q in ("processes", "process", "apps", "进程", "程序"):
        snap["processes"] = _top_processes(limit=12)
        return snap

    # overview
    snap["cpu"] = _cpu_info()
    snap["memory"] = _memory_info()
    snap["disks"] = _disk_info()
    snap["network"] = _network_info()
    snap["battery"] = _battery_info()
    return snap


def system_status_report(topic: str = "overview") -> str:
    """Format a concise, human-readable Chinese report for system/time queries."""
    q = (topic or "overview").strip().casefold()
    if q in ("time", "date", "clock", "时间", "日期"):
        return current_time_report()

    snap = system_snapshot(topic)
    lines: list[str] = []

    if "disks" in snap and len(snap) == 3:
        lines.append("【磁盘空间】")
        for d in snap["disks"]:
            lines.append(
                f"- {d['mount']} 可用 {format_bytes(d['free'])} / 共 {format_bytes(d['total'])}（已用 {d['percent']}%）"
            )
        return "\n".join(lines) if len(lines) > 1 else "未检测到磁盘分区信息。"

    if "memory" in snap and len(snap) == 3:
        m = snap["memory"]
        if not m:
            return "暂无法读取内存占用信息。"
        return (
            f"【内存状态】已用 {format_bytes(m['used'])} / 共 {format_bytes(m['total'])}"
            f"（使用率 {m['percent']}%，可用 {format_bytes(m['available'])}）"
        )

    if "cpu" in snap and len(snap) == 3:
        c = snap["cpu"]
        load = f"{c['load_percent']}%" if c.get("load_percent") is not None else "未知"
        return f"【CPU 状态】{c['name']} · {c['cores']} 核 · 当前负载 {load}"

    if "network" in snap and len(snap) == 3:
        n = snap["network"]
        adapter = str(n.get("wifi_adapter") or "").strip()
        state_str = str(n.get("wifi_state") or "").strip()
        if n.get("wifi_ssid"):
            meta_parts = []
            if adapter:
                meta_parts.append(f"网卡 {adapter}")
            if n.get("wifi_signal"):
                meta_parts.append(f"信号 {n['wifi_signal']}")
            suffix = f"（{'，'.join(meta_parts)}）" if meta_parts else ""
            wifi = f"Wi-Fi 已连接：{n['wifi_ssid']}{suffix}"
        elif adapter:
            wifi = f"Wi-Fi：当前未连接任何无线网络（仅检测到无线网卡「{adapter}」，状态：{state_str or '未连接'}；当前可能使用有线/以太网）"
        else:
            wifi = "Wi-Fi：当前未连接或未检测到无线网卡（可能使用有线网络）"
        return f"【网络状态】主机名：{n['hostname']} ｜ 本机 IP：{n['local_ip']} ｜ {wifi}"

    if "battery" in snap and len(snap) == 3:
        b = snap["battery"]
        if not b.get("has_battery"):
            return "【电源状态】台式机或未检测到电池（使用外接电源）。"
        st = "充电中" if b.get("charging") else ("已接电源" if b.get("ac_online") else "使用电池")
        return f"【电源状态】电量 {b['percent']}%（{st}）"

    if "processes" in snap and len(snap) == 3:
        procs = snap["processes"]
        if not procs:
            return "暂无法读取运行中的进程列表。"
        lines = ["【内存占用前 10 的进程】"]
        for i, p in enumerate(procs[:10], 1):
            cnt = f" ×{p['count']}" if p["count"] > 1 else ""
            lines.append(f"{i}. {p['name']}{cnt} — {p['memory_mb']} MB")
        return "\n".join(lines)

    # Full overview
    ti = snap["time"]
    lines.append(f"【系统概览】{snap['os']}")
    lines.append(f"- 当前时间：{ti['date_cn']} {ti['weekday']} {ti['time']}")
    if ti.get("uptime_s") is not None:
        lines.append(f"- 运行时长：{_format_duration(ti['uptime_s'])}")
    c = snap.get("cpu") or {}
    if c:
        load = f"，负载 {c['load_percent']}%" if c.get("load_percent") is not None else ""
        lines.append(f"- CPU：{c.get('cores', '?')} 核{load}")
    m = snap.get("memory") or {}
    if m:
        lines.append(f"- 内存：已用 {format_bytes(m['used'])} / {format_bytes(m['total'])}（{m['percent']}%，可用 {format_bytes(m['available'])}）")
    disks = snap.get("disks") or []
    if disks:
        d_parts = [f"{d['mount']} 剩 {format_bytes(d['free'])}/{format_bytes(d['total'])}" for d in disks[:6]]
        lines.append("- 磁盘：" + " ｜ ".join(d_parts))
    n = snap.get("network") or {}
    if n:
        wifi = f" ｜ Wi-Fi {n['wifi_ssid']}" if n.get("wifi_ssid") else ""
        lines.append(f"- 网络：IP {n.get('local_ip', '未知')}{wifi}")
    b = snap.get("battery") or {}
    if b.get("has_battery"):
        st = "充电中" if b.get("charging") else ("外接电源" if b.get("ac_online") else "电池供电")
        lines.append(f"- 电量：{b['percent']}%（{st}）")
    return "\n".join(lines)


class ReminderManager:
    """Persistent lightweight timer/reminder store for desktop & voice assistant."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else data("logs", "desktop", "reminders.json")
        self._lock = threading.Lock()

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except Exception:  # noqa: BLE001
            return []

    def _save(self, items: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, text: str, delay_seconds: float, *, now: float | None = None) -> dict[str, Any]:
        message = str(text or "").strip()
        if not message:
            raise ValueError("请说明要提醒的内容")
        delay = float(delay_seconds)
        if delay <= 0 or delay > 86400 * 30:
            raise ValueError("提醒时间需在 1 秒到 30 天之间")
        ts = time.time() if now is None else float(now)
        due_ts = ts + delay
        due_dt = dt.datetime.fromtimestamp(due_ts, tz=dt.timezone.utc).astimezone()
        item = {
            "id": uuid.uuid4().hex[:8],
            "text": message,
            "created_at": ts,
            "due_at": due_ts,
            "due_label": due_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "done": False,
        }
        with self._lock:
            items = self._load()
            items.append(item)
            self._save(items[-50:])
        return item

    def list_items(self, *, now: float | None = None) -> list[dict[str, Any]]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            items = self._load()
        out = []
        for it in items:
            if it.get("done"):
                continue
            rem = float(it.get("due_at", 0)) - ts
            row = dict(it)
            row["remaining_s"] = round(rem, 1)
            row["is_due"] = rem <= 0
            out.append(row)
        out.sort(key=lambda r: float(r.get("due_at", 0)))
        return out

    def pop_due(self, *, now: float | None = None) -> list[dict[str, Any]]:
        ts = time.time() if now is None else float(now)
        due: list[dict[str, Any]] = []
        with self._lock:
            items = self._load()
            changed = False
            for it in items:
                if not it.get("done") and float(it.get("due_at", 0)) <= ts:
                    it["done"] = True
                    due.append(dict(it))
                    changed = True
            if changed:
                self._save(items)
        return due

    def cancel_all(self) -> int:
        with self._lock:
            items = self._load()
            active = [it for it in items if not it.get("done")]
            if not active:
                return 0
            for it in items:
                it["done"] = True
            self._save(items)
            return len(active)
