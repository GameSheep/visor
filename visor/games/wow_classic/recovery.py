"""Section 8: Stuck-action diagnosis, death & corpse run, disconnect/relogin session
recovery, and missing-target diagnosis with bounded retries and evidence preservation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from visor.protocol import Command

from .state import QuestEntry, WorldSnapshot


@dataclass
class StuckDiagnosis:
    cause: str  # chat_focus|window_occlusion|out_of_range|not_facing|no_los|on_cooldown|no_resource|unknown_blocker|none
    label: str
    command: Command | None
    exhausted: bool = False
    evidence: dict[str, Any] = field(default_factory=dict)


class StuckActionDiagnoser:
    """Section 8.1: Release movement -> read error text -> eliminate causes in strict order."""

    def __init__(self, *, max_retries: int = 4) -> None:
        self.max_retries = max(1, int(max_retries))
        self._failure_counts: dict[str, int] = {}
        self.last_reliable_obs: dict[str, Any] = {}

    def record_reliable(self, snap: WorldSnapshot) -> None:
        self.last_reliable_obs = {
            "t": round(snap.now, 2),
            "zone": snap.ui.zone_name,
            "map_pct": snap.ui.map_pct,
            "hp_pct": snap.self_state.hp_pct,
            "screen_mode": snap.ui.screen_mode,
        }

    def reset_key(self, key: str) -> None:
        self._failure_counts.pop(key, None)

    def diagnose(self, snap: WorldSnapshot, *, action_key: str) -> StuckDiagnosis:
        cnt = self._failure_counts.get(action_key, 0) + 1
        self._failure_counts[action_key] = cnt
        ev = {
            "action": action_key,
            "attempt": cnt,
            "error_code": snap.ui.error_code,
            "error_message": snap.ui.error_message,
            "screen_mode": snap.ui.screen_mode,
            "last_reliable": dict(self.last_reliable_obs),
        }

        if cnt > self.max_retries:
            cause = snap.ui.error_code or (snap.ui.screen_mode if snap.ui.screen_mode != "world" else "unknown_blocker")
            return StuckDiagnosis(
                cause=cause,
                label=f"同一操作连续失败 {cnt} 次，明确障碍：{cause}，停止盲重试",
                command=Command(op="stop_all"),
                exhausted=True,
                evidence=ev,
            )

        # 1. Chat focus eating movement/skill keys
        if snap.ui.screen_mode == "chat_focus":
            return StuckDiagnosis("chat_focus", "检测到聊天输入框占用焦点，按 ESC 退出聊天框", Command(op="key_tap", key="ESC"), evidence=ev)

        # 2. Occluding modal window
        if snap.ui.open_windows - {"loot", "quest_dialog"}:
            return StuckDiagnosis("window_occlusion", f"检测到遮挡窗口 {sorted(snap.ui.open_windows)}，先按 ESC 关闭", Command(op="key_tap", key="ESC"), evidence=ev)

        # 3. Error text checks: range -> facing -> LOS -> cooldown -> resource
        ec = snap.ui.error_code
        if ec == "out_of_range":
            return StuckDiagnosis("out_of_range", "报错超出距离，短步前进靠近", Command(op="key_tap", key="W", hold_ms=320), evidence=ev)
        if ec == "too_close":
            return StuckDiagnosis("too_close", "报错距离太近，后退一步拉开射程", Command(op="key_tap", key="S", hold_ms=320), evidence=ev)
        if ec == "not_facing":
            return StuckDiagnosis("not_facing", "报错未面向目标，微调朝向", Command(op="key_tap", key="D", hold_ms=180), evidence=ev)
        if ec == "no_los":
            return StuckDiagnosis("no_los", "报错视线被遮挡，侧移绕出遮挡物", Command(op="key_tap", key="E" if cnt % 2 else "Q", hold_ms=360), evidence=ev)
        if ec == "on_cooldown":
            return StuckDiagnosis("on_cooldown", "技能仍在冷却中，释放移动键并等待", None, evidence=ev)
        if ec == "no_resource":
            return StuckDiagnosis("no_resource", "职业资源不足，暂缓施法并等待回复", None, evidence=ev)

        # Default first reaction: release movement keys cleanly
        return StuckDiagnosis("unknown_blocker", "先松开移动键并重新观察现场证据", Command(op="stop_all"), evidence=ev)


class DeathAndCorpseRunManager:
    """Section 8.2: Dead -> Release Spirit -> Ghost corpse run -> Safe-side Resurrect -> Post-res audit."""

    def __init__(self, *, max_deaths_same_spot: int = 2) -> None:
        self.max_deaths_same_spot = max(1, int(max_deaths_same_spot))
        self.death_locations: list[tuple[str, tuple[float, float] | None]] = []
        self.awaiting_post_res_audit: bool = False
        self.spirit_healer_warning_read: bool = False

    def record_death(self, zone: str | None, map_pct: tuple[float, float] | None) -> int:
        z = zone or "unknown"
        self.death_locations.append((z, map_pct))
        same = 0
        for dz, dp in self.death_locations:
            if dz != z:
                continue
            if map_pct is None or dp is None or math.hypot(map_pct[0] - dp[0], map_pct[1] - dp[1]) <= 2.5:
                same += 1
        return same

    def should_switch_approach_or_defer(self, zone: str | None, map_pct: tuple[float, float] | None) -> bool:
        z = zone or "unknown"
        same = sum(
            1 for dz, dp in self.death_locations
            if dz == z and (map_pct is None or dp is None or math.hypot(map_pct[0] - dp[0], map_pct[1] - dp[1]) <= 2.5)
        )
        return same >= self.max_deaths_same_spot

    def step(
        self,
        snap: WorldSnapshot,
        *,
        release_btn_xy: tuple[int, int] | None = None,
        resurrect_btn_xy: tuple[int, int] | None = None,
        safe_res_side_available: bool = True,
    ) -> tuple[str, Command | None]:
        st = snap.self_state
        mode = snap.ui.screen_mode

        if mode == "spirit_healer":
            self.spirit_healer_warning_read = True
            return "检测到灵魂医者窗口，先阅读复活虚弱与耐久惩罚提示，默认拒绝虚弱复活并继续跑尸", Command(op="key_tap", key="ESC")

        if mode == "release_spirit" or st.posture == "dead":
            self.awaiting_post_res_audit = True
            if release_btn_xy is not None:
                return "角色已阵亡，点击释放灵魂", Command(op="mouse_click", x=release_btn_xy[0], y=release_btn_xy[1])
            return "角色已阵亡，等待定位释放灵魂按钮", None

        if mode == "resurrect_popup":
            if not safe_res_side_available:
                return "当前复活点附近有敌怪，先在复活半径内移向远离敌人的一侧", Command(op="key_tap", key="S", hold_ms=350)
            self.awaiting_post_res_audit = True
            if resurrect_btn_xy is not None:
                return "已在安全侧就位，点击立即复活并准备复核状态", Command(op="mouse_click", x=resurrect_btn_xy[0], y=resurrect_btn_xy[1])
            return "已进入复活范围，等待确认复活按钮", None

        if st.posture == "ghost":
            return "灵魂状态：按墓地→尸体标记与地标路线跑尸", Command(op="key_tap", key="W", hold_ms=420)

        if self.awaiting_post_res_audit and st.posture == "standing":
            self.awaiting_post_res_audit = False
            return "复活完成：重查血量、增益、装备耐久与背包状态后再行动", None

        return "角色存活", None


class SessionRecoveryManager:
    """Section 8.3: Disconnect / loading / relogin recovery without duplicate accept/turn-in."""

    def __init__(self) -> None:
        self.pending_turnin_quest: str | None = None
        self.awaiting_turnin_log = False
        self.last_reliable_landmark: str | None = None
        self.pending_verification: bool = False
        self.recovery_log: list[dict[str, Any]] = []

    def mark_turnin_clicked(self, quest_title: str) -> None:
        self.pending_turnin_quest = quest_title
        self.awaiting_turnin_log = True

    def verify_turnin(self, snap: WorldSnapshot) -> bool:
        if not self.awaiting_turnin_log or not snap.client_meta.get("complete_log"):
            return False
        self.awaiting_turnin_log = False
        if any(q.title == self.pending_turnin_quest for q in snap.quest_bag.quests):
            return False
        self.pending_turnin_quest = None
        return True

    def on_relogin_or_reload(self, snap: WorldSnapshot, *, last_landmark: str | None = None) -> dict[str, Any]:
        """Rebuild position, quest log, bags, and check if a pending turn-in already completed."""
        self.pending_verification = True
        if last_landmark:
            self.last_reliable_landmark = last_landmark

        turnin_already_done = self.verify_turnin(snap)

        report = {
            "t": round(snap.now, 2),
            "zone": snap.ui.zone_name,
            "last_reliable_landmark": self.last_reliable_landmark,
            "must_read_quest_log": not snap.quest_bag.quest_log_opened,
            "must_read_bag": not snap.quest_bag.bag_opened,
            "turnin_already_completed": turnin_already_done,
            "avoid_duplicate_turnin": bool(turnin_already_done),
        }
        self.recovery_log.append(report)
        if snap.quest_bag.quest_log_opened and snap.quest_bag.bag_opened:
            self.pending_verification = False
        return report


class MissingTargetDiagnoser:
    """Section 8.4: Diagnose persistently missing target and switch to sibling same-zone objectives."""

    def __init__(self, *, search_timeout_s: float = 25.0) -> None:
        self.search_timeout_s = max(5.0, float(search_timeout_s))
        self.search_started_at: float | None = None
        self.saved_return_clues: dict[str, dict[str, Any]] = {}

    def reset(self) -> None:
        self.search_started_at = None

    def diagnose(
        self,
        snap: WorldSnapshot,
        quest: QuestEntry,
        *,
        expected_zone: str | None = None,
        expected_layer: int = 0,
        current_layer: int = 0,
        corpses_nearby: bool = False,
        ocr_low_conf: bool = False,
    ) -> dict[str, Any]:
        if self.search_started_at is None:
            self.search_started_at = float(snap.now)
        elapsed = float(snap.now) - self.search_started_at

        hypotheses: list[str] = []
        if expected_zone and snap.ui.zone_name and expected_zone.casefold() != snap.ui.zone_name.casefold():
            hypotheses.append("wrong_zone")
        if expected_layer != current_layer:
            hypotheses.append("elevation_or_floor_mismatch")
        if corpses_nearby:
            hypotheses.append("killed_awaiting_respawn")
        if ocr_low_conf:
            hypotheses.append("ocr_misread_reverify")
        if not hypotheses:
            hypotheses.extend(["patrol_or_day_night_cycle", "quest_stage_mismatch"])

        switch_other = elapsed >= self.search_timeout_s
        if switch_other:
            self.saved_return_clues[quest.title] = {
                "zone": snap.ui.zone_name,
                "map_pct": snap.ui.map_pct,
                "hypotheses": list(hypotheses),
                "saved_at": round(snap.now, 2),
            }
        return {
            "elapsed_s": round(elapsed, 2),
            "hypotheses": hypotheses,
            "switch_to_other_zone_objective": switch_other,
            "saved_clue": self.saved_return_clues.get(quest.title),
        }
