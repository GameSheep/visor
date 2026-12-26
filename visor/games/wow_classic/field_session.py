"""Optional per-character session controls. All decisions consume current screen evidence."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

import cv2

from visor.atomic import atomic_write_json
from visor.protocol import Command

from .assignments import FieldAction
from .operations import click


class FieldSession:
    def __init__(self, directory: Path, config: dict, now: float):
        self.directory, self.start = directory, now
        self.cfg = dict(config)
        self.set_options(self.cfg)
        self.next_break = now + self.cfg.get("work_s", 0)
        self.rest_until = self.next_write = self.next_screen = self.next_poll = 0.0
        self.last_balance = None
        self.income = self.expenses = self.commands = 0
        self.phases = Counter()
        self.last_phase = ""
        self.logout_reason = None
        self.logout_sent_at = -float("inf")
        self.rest_seated = False
        self.reconnect_attempts = 0
        self.dead = False
        self.deaths = Counter()
        self.character = {}
        self.stamp = None
        self.reload_error = ""
        self.last_reaction = {}
        self.reply_seen = False
        self.next_lateral = now + 4

    def set_options(self, new):
        for key in (
            "max_online_s",
            "work_s",
            "rest_s",
            "jitter_s",
            "snapshot_s",
            "gold_goal",
            "lateral_ms",
        ):
            v = new.get(key, 0)
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError("无效会话参数 " + key)
        self.cfg = dict(new)

    def refresh(self, now):
        if now < self.next_poll:
            return
        self.next_poll = now + 2
        path = self.directory / "session.json"
        if not path.is_file():
            return
        stamp = path.stat().st_mtime_ns
        if stamp != self.stamp:
            try:
                options = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(options, dict):
                    raise TypeError("session.json 需要对象")
                self.set_options(options)
                self.next_break = now + self.cfg.get("work_s", 0)
                self.rest_until = 0
                self.reload_error = ""
            except (ValueError, TypeError, OSError) as exc:
                self.reload_error = str(exc)
            self.stamp = stamp

    def decide(self, snap, hits):
        now, mode = snap.now, snap.ui.screen_mode
        self.refresh(now)
        if self.cfg.get("gm_logout") and "gm_notice" in hits:
            self.logout_reason = "管理员通知"
        limit = self.cfg.get("max_online_s", 0)
        if limit and now - self.start >= limit:
            self.logout_reason = "在线时间已到"
        if self.logout_reason:
            if "character_select" in hits:
                return FieldAction("已退出到角色选择", terminal=True)
            if snap.self_state.in_combat is True and mode == "world":
                return None
            if mode in ("loading", "unknown", "disconnected", "stabilizing_world"):
                return FieldAction("等待安全下线")
            if "logout_countdown" in hits or (
                "confirm_logout" not in hits and now - self.logout_sent_at < 25
            ):
                return FieldAction("等待退出倒计时")
            for cue in ("confirm_logout", "logout_button"):
                if cue in hits:
                    return self.throttle(cue, click(hits[cue]), now, 4)
            if (
                mode == "world"
                and snap.ui.hud_visible
                and "logout_countdown" not in hits
            ):
                return self.throttle(
                    "open_logout_menu", Command(op="key_tap", key="ESC"), now, 5
                )
            return FieldAction("等待角色下线")
        if self.cfg.get("reconnect") and mode == "disconnected" and "reconnect" in hits:
            if self.reconnect_attempts >= 3:
                return FieldAction("重连次数已用尽")
            return self.throttle("reconnect", click(hits["reconnect"]), now, 10)
        if (
            self.cfg.get("reconnect")
            and "character_select" in hits
            and "resume_character" in hits
        ):
            return self.throttle(
                "resume_character", click(hits["resume_character"]), now, 10
            )
        if mode == "world" and snap.ui.hud_visible:
            self.reconnect_attempts = 0
        if (
            mode != "world"
            or not snap.ui.hud_visible
            or snap.self_state.posture in ("dead", "ghost")
        ):
            return None
        for danger in ("enemy_guard", "enemy_player", "surrounded"):
            if danger in hits:
                for direction, key in (("left", "Q"), ("right", "E"), ("rear", "S")):
                    if "escape:" + direction in hits:
                        return self.throttle(
                            "escape:" + danger,
                            Command(op="key_tap", key=key, hold_ms=300),
                            now,
                            0.8,
                        )
                if snap.self_state.in_combat is False:
                    return FieldAction("等待安全撤离方向")
        if snap.self_state.in_combat is True:
            if snap.self_state.hp_pct is not None and snap.self_state.hp_pct <= 35:
                return None
            for cue in self.cfg.get("boss_phases", []):
                if "phase:" + cue in hits and "response:" + cue in hits:
                    return self.throttle(
                        "boss:" + cue, click(hits["response:" + cue]), now, 1.5
                    )
            for warning, ability in (
                ("threat_high", "reduce_threat"),
                ("dispellable", "dispel_ready"),
                ("multiple_engaged", "aoe_ready"),
                ("behind_target", "backstab_ready"),
                ("pet_special", "pet_special_ready"),
            ):
                if warning in hits and ability in hits:
                    if warning == "multiple_engaged" and (
                        "cc_active" in hits or "aoe_clear" not in hits
                    ):
                        continue
                    return self.throttle(ability, click(hits[ability]), now, 1.5)
            if "bad_melee_angle" in hits:
                for cue, key in (("flank_left", "Q"), ("flank_right", "E")):
                    if cue in hits:
                        return self.throttle(
                            cue, Command(op="key_tap", key=key, hold_ms=160), now, 0.6
                        )
            if "threat_high" in hits and "party_non_tank" in hits:
                return FieldAction("仇恨预警，暂停主动输出")
            return None
        if snap.self_state.in_combat is not False:
            return None
        for need, button in (
            ("food_buff_needed", "buff_food_ready"),
            ("elixir_needed", "elixir_ready"),
        ):
            if need in hits and button in hits and "safe_camp" in hits:
                return self.throttle(button, click(hits[button]), now, 10)
        if "whisper" not in hits:
            self.reply_seen = False
        if (
            self.cfg.get("whisper_reply")
            and "whisper" in hits
            and "reply_macro" in hits
            and not self.reply_seen
        ):
            return FieldAction("reply_macro", click(hits["reply_macro"]))
        if self.cfg.get("work_s") and self.cfg.get("rest_s"):
            if now >= self.next_break:
                self.rest_until = now + self.cfg["rest_s"]
                self.next_break = self.rest_until + self.cfg["work_s"]
                self.rest_seated = False
            if now < self.rest_until:
                if (
                    "safe_camp" in hits
                    and snap.self_state.posture == "standing"
                    and not self.rest_seated
                ):
                    return FieldAction("rest_sit", Command(op="key_tap", key="X"))
                return FieldAction("计划休息")
        return None

    def route_variation(self, decision, snap, hits):
        if (
            not self.cfg.get("lateral_ms")
            or snap.now < self.next_lateral
            or not decision.reason.startswith("field/walk:")
            or snap.self_state.in_combat is not False
        ):
            return None
        keys = [
            key
            for side, key in (("left", "Q"), ("right", "E"))
            if "clear_side:" + side in hits
        ]
        if keys:
            return FieldAction(
                "route_lateral",
                Command(
                    op="key_tap",
                    key=random.choice(keys),
                    hold_ms=max(40, min(200, int(self.cfg["lateral_ms"]))),
                ),
            )
        return None

    def throttle(self, label, cmd, now, interval):
        if now - self.last_reaction.get(label, -float("inf")) < interval:
            return FieldAction("等待反馈 " + label)
        return FieldAction(label, cmd)

    def sent(self, action, now):
        self.last_reaction[action.label] = now
        if action.label == "reconnect":
            self.reconnect_attempts += 1
        if action.label == "reply_macro":
            self.reply_seen = True
        if action.label == "rest_sit":
            self.rest_seated = True
        if action.label in ("logout_button", "confirm_logout"):
            self.logout_sent_at = now
        if action.label == "route_lateral":
            self.next_lateral = now + random.uniform(4, 9)

    def delay(self, base):
        return base + random.uniform(0, min(1, self.cfg.get("jitter_s", 0)))

    def observe(self, snap, phase, image, sent):
        self.commands += int(sent)
        changed = self.last_phase != phase
        if changed:
            self.phases[phase] += 1
            self.last_phase = phase
        balance = snap.quest_bag.gold_copper
        if balance is not None:
            if self.last_balance is not None:
                delta = balance - self.last_balance
                self.income += max(0, delta)
                self.expenses += max(0, -delta)
            self.last_balance = balance
        if snap.self_state.posture in ("dead", "ghost"):
            if not self.dead:
                self.deaths[snap.ui.zone_name or "unknown"] += 1
            self.dead = True
        elif snap.self_state.posture in ("standing", "sitting"):
            self.dead = False
        if not self.cfg.get("telemetry"):
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        now = snap.now
        if changed or sent:
            with (self.directory / "session.jsonl").open("a", encoding="utf-8") as log:
                print(
                    json.dumps(
                        {
                            "elapsed_s": round(now - self.start, 2),
                            "screen": snap.ui.screen_mode,
                            "state": phase,
                            "sent": sent,
                            "zone": snap.ui.zone_name,
                        },
                        ensure_ascii=False,
                    ),
                    file=log,
                )
        if now >= self.next_write:
            self.next_write = now + 3
            atomic_write_json(
                self.directory / "status.json",
                {
                    "elapsed_s": round(now - self.start),
                    "screen": snap.ui.screen_mode,
                    "state": phase,
                    "commands": self.commands,
                    "phase_entries": dict(self.phases),
                    "balance": self.last_balance,
                    "income": self.income,
                    "expenses": self.expenses,
                    "gold_goal": self.cfg.get("gold_goal"),
                    "goal_remaining": (
                        max(0, self.cfg["gold_goal"] - self.last_balance)
                        if self.cfg.get("gold_goal") and self.last_balance is not None
                        else None
                    ),
                    "deaths_by_zone": dict(self.deaths),
                    "reload_error": self.reload_error,
                    "character": self.character,
                },
            )
        if self.cfg.get("snapshot_s") and now >= self.next_screen:
            self.next_screen = now + self.cfg["snapshot_s"]
            dest = self.directory / "screenshots"
            dest.mkdir(exist_ok=True)
            cv2.imencode(".jpg", image)[1].tofile(dest / f"{int(now * 1000)}.jpg")


def render_status(data):
    """Display the last atomic snapshot, including the timestamp of this observation."""
    lines = [
        f"魔兽运行状态  {data['screen']}  {data['state']}",
        f"运行 {data['elapsed_s']} 秒    已发送 {data['commands']} 条指令",
    ]
    if data.get("balance") is not None:
        lines.append(
            f"余额 {data['balance']} 铜    流入 {data['income']} 铜    流出 {data['expenses']} 铜"
        )
    if data.get("goal_remaining") is not None:
        lines.append(f"距金币目标还差 {data['goal_remaining']} 铜")
    for zone, count in data.get("deaths_by_zone", {}).items():
        lines.append(f"{zone}    死亡 {count} 次")
    for key, value in data.get("character", {}).items():
        lines.append(f"{key}    {value}")
    if data.get("reload_error"):
        lines.append(f"配置载入错误    {data['reload_error']}")
    return "\n".join(lines)
