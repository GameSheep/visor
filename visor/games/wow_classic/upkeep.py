"""Section 7: Looting (multi-corpse & skinning), verified HP/mana recovery, supply & town
batching, bag/gear safety checks, and level-up spell/talent/bar/practice workflows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from visor.protocol import Command

from .state import WorldSnapshot


@dataclass
class CorpseEntry:
    corpse_id: str
    screen_xy: tuple[int, int]
    name: str | None = None
    eligible: bool | None = True
    looted: bool = False
    empty: bool = False
    skinnable: bool = False
    skinned: bool = False
    attempts: int = 0


class LootManager:
    """Section 7.1: Sequential multi-corpse looting with explicit failure classification."""

    def __init__(self, *, max_attempts_per_corpse: int = 3) -> None:
        self.max_attempts_per_corpse = max(1, int(max_attempts_per_corpse))
        self.queue: list[CorpseEntry] = []

    def add_corpse(self, corpse: CorpseEntry) -> None:
        if not any(c.corpse_id == corpse.corpse_id for c in self.queue):
            self.queue.append(corpse)

    def has_pending(self) -> bool:
        return any((not c.looted and c.eligible is not False and c.attempts < self.max_attempts_per_corpse) or (c.looted and c.skinnable and not c.skinned) for c in self.queue)

    def next_corpse(self) -> CorpseEntry | None:
        for c in self.queue:
            if not c.looted and c.eligible is not False and c.attempts < self.max_attempts_per_corpse:
                return c
        for c in self.queue:
            if c.looted and c.skinnable and not c.skinned and c.attempts < self.max_attempts_per_corpse + 2:
                return c
        return None

    def classify_loot_feedback(self, snap: WorldSnapshot, corpse: CorpseEntry) -> str:
        """Distinguish empty corpse, out-of-range, tapped-by-other, bag full, unique limit, or skinning."""
        err = snap.ui.error_code
        if err == "bag_full" or snap.quest_bag.bag_free_slots == 0:
            return "bag_full"
        if err == "unique_limit":
            corpse.looted = True
            return "unique_limit"
        if err == "not_your_loot":
            corpse.eligible = False
            return "not_your_loot"
        if err == "out_of_range":
            return "out_of_range"
        if snap.ui.screen_mode == "loot":
            return "loot_window_open"
        if corpse.attempts >= 1 and snap.ui.screen_mode == "world" and not err:
            corpse.looted = True
            corpse.empty = True
            return "empty_corpse"
        return "retry_interact"

    def step(self, snap: WorldSnapshot, *, loot_button_xy: tuple[int, int] | None = None) -> tuple[str, Command | None]:
        if snap.self_state.in_combat:
            return "仍在战斗中，暂不弯腰拾取", None
        if snap.ui.screen_mode == "loot":
            if loot_button_xy is not None:
                c = self.next_corpse()
                if c is not None:
                    c.looted = True
                return "拾取窗口已打开，点击拾取物品", Command(op="mouse_click", x=loot_button_xy[0], y=loot_button_xy[1])
            return "等待确认拾取窗口内容", None

        corpse = self.next_corpse()
        if corpse is None:
            return "无待拾取尸体", None
        if corpse.looted and corpse.skinnable and not corpse.skinned:
            corpse.attempts += 1
            corpse.skinned = True
            cx, cy = corpse.screen_xy
            return f"对已搜空尸体执行剥皮交互：{corpse.name or corpse.corpse_id}", Command(op="mouse_click", button="right", x=cx, y=cy)
        status = self.classify_loot_feedback(snap, corpse)
        if status == "bag_full":
            return "背包已满，无法继续拾取（先清理杂物或回城）", None
        if status == "not_your_loot":
            return f"尸体 {corpse.name or corpse.corpse_id} 归属他人，跳过", None
        if status == "empty_corpse":
            return f"尸体 {corpse.name or corpse.corpse_id} 为空，继续下一具", None

        corpse.attempts += 1
        cx, cy = corpse.screen_xy
        return f"右键接近并搜尸：{corpse.name or corpse.corpse_id}", Command(op="mouse_click", button="right", x=cx, y=cy)


class RecoveryManager:
    """Section 7.2: Safe out-of-combat eating/drinking with rising-tick verification,
    and in-combat bandage DoT/cooldown guards.
    """

    def __init__(
        self,
        *,
        hp_eat_below: float = 68.0,
        hp_ready_at: float = 88.0,
        mana_drink_below: float = 48.0,
        mana_ready_at: float = 82.0,
        food_key: str = "5",
        water_key: str = "6",
        bandage_key: str = "0",
        max_failed_rest_attempts: int = 2,
        rest_cooldown_s: float = 15.0,
    ) -> None:
        self.hp_eat_below = float(hp_eat_below)
        self.hp_ready_at = float(hp_ready_at)
        self.mana_drink_below = float(mana_drink_below)
        self.mana_ready_at = float(mana_ready_at)
        self.food_key = food_key
        self.water_key = water_key
        self.bandage_key = bandage_key
        self.max_failed_rest_attempts = max(1, int(max_failed_rest_attempts))
        self.rest_cooldown_s = float(rest_cooldown_s)
        self.rest_started_at: float | None = None
        self.last_hp_at_start: float | None = None
        self.last_res_at_start: float | None = None
        self.recovering_hp: bool = False
        self.recovering_mana: bool = False
        self.failed_rest_attempts: int = 0
        self.rest_cooldown_until: float = 0.0

    def can_use_bandage(self, snap: WorldSnapshot) -> tuple[bool, str]:
        """Section 5.6 & 7.2: Bandage cannot be used during DoT ticks or Recently Bandaged debuff."""
        st = snap.self_state
        if st.dot_active:
            return False, "dot_would_interrupt_bandage"
        if snap.now < st.bandage_debuff_until:
            return False, "recently_bandaged_debuff_active"
        if snap.capabilities.consumables.get("bandage") in (None, 0):
            return False, "no_verified_bandage"
        return True, "bandage_ok"

    def step(self, snap: WorldSnapshot) -> tuple[str, Command | None]:
        st = snap.self_state
        if st.in_combat:
            self.rest_started_at = None
            self.recovering_hp = False
            self.recovering_mana = False
            return "战斗中不进入坐地吃喝恢复", None

        hp = st.hp_pct
        uses_mana = st.resource_type == "mana" or st.class_name in ("mage", "priest", "warlock", "druid", "shaman", "paladin", "hunter")
        mana = st.resource_pct if uses_mana else None

        # Check if already sufficiently recovered for the next pull
        hp_ok = hp is None or hp >= (self.hp_ready_at if self.recovering_hp else self.hp_eat_below)
        mana_ok = (not uses_mana) or mana is None or mana >= (self.mana_ready_at if self.recovering_mana else self.mana_drink_below)
        if hp_ok and mana_ok:
            self.rest_started_at = None
            self.recovering_hp = False
            self.recovering_mana = False
            self.failed_rest_attempts = 0
            return "生命与法力足以应付下一场战斗，结束恢复", None

        if snap.now < self.rest_cooldown_until and self.rest_started_at is None:
            return "吃喝恢复暂冷却，等待自然回复或补给", None

        # Do not sit down if a patrol is actively approaching
        if any(u.approaching is True and u.kind in ("enemy", "patrol") for u in snap.surroundings.nearby_units):
            return "附近有巡逻怪靠近，先移动至无巡逻安全点再恢复", Command(op="key_tap", key="S", hold_ms=350)

        # Verify actual rising values (sitting alone does NOT prove eating/drinking!)
        if self.rest_started_at is not None and (snap.now - self.rest_started_at) >= 3.0:
            hp_stalled = self.recovering_hp and hp is not None and self.last_hp_at_start is not None and hp <= self.last_hp_at_start + 0.5 and st.hp_rate_per_s <= 0.1
            mana_stalled = self.recovering_mana and mana is not None and self.last_res_at_start is not None and mana <= self.last_res_at_start + 0.5
            if hp_stalled or mana_stalled:
                self.rest_started_at = None
                self.recovering_hp = False
                self.recovering_mana = False
                self.failed_rest_attempts += 1
                if self.failed_rest_attempts >= self.max_failed_rest_attempts:
                    self.rest_cooldown_until = float(snap.now) + self.rest_cooldown_s
                    self.failed_rest_attempts = 0
                    return "吃喝多次未见回升，暂退恢复避免空转", None
            else:
                self.failed_rest_attempts = 0

        if self.rest_started_at is not None:
            return "恢复中，持续验证生命/法力上升", None

        # Trigger food, bandage fallback, or drink
        if not hp_ok:
            if snap.capabilities.consumables.get("food") == 0:
                bandage_ok, _ = self.can_use_bandage(snap)
                if bandage_ok and "recently_bandaged" not in st.debuffs:
                    self.rest_started_at = float(snap.now)
                    self.last_hp_at_start = hp
                    self.recovering_hp = True
                    return "食物已耗尽且无持续伤害，使用绷带急救恢复生命", Command(
                        op="key_tap", key=self.bandage_key
                    )
                return "食物已确认耗尽，自然回血或回城补给", None
            self.rest_started_at = float(snap.now)
            self.last_hp_at_start = hp
            self.recovering_hp = True
            return "脱战安全处进食恢复生命", Command(op="key_tap", key=self.food_key)

        if not mana_ok:
            if snap.capabilities.consumables.get("water") == 0:
                return "饮水已确认耗尽，自然回蓝或回城补给", None
            self.rest_started_at = float(snap.now)
            self.last_res_at_start = mana
            self.recovering_mana = True
            return "脱战安全处饮水恢复法力", Command(op="key_tap", key=self.water_key)

        return "保持待命", None


@dataclass
class TownTripPlan:
    should_return: bool
    reasons: list[str] = field(default_factory=list)
    batched_tasks: list[str] = field(default_factory=list)
    spendable_copper: int | None = None


class SupplyAndBagManager:
    """Sections 7.3, 7.4, 7.5: Supply audit, gold reserve, town batching, bag/gear safety, and level-up."""

    def __init__(
        self,
        *,
        reserve_flight_copper: int = 200,
        reserve_train_copper: int = 1000,
        reserve_repair_copper: int = 300,
    ) -> None:
        self.reserve_flight_copper = int(reserve_flight_copper)
        self.reserve_train_copper = int(reserve_train_copper)
        self.reserve_repair_copper = int(reserve_repair_copper)

    def audit_supplies_and_town_trip(self, snap: WorldSnapshot) -> TownTripPlan:
        """Check supplies, bag slots, turn-ins, trainable spells, and reserved gold."""
        reasons: list[str] = []
        tasks: list[str] = []
        cons = snap.capabilities.consumables
        cls = snap.self_state.class_name
        qb = snap.quest_bag

        if cons.get("food") == 0:
            reasons.append("food_empty")
            tasks.append("buy_food")
        if cls in ("mage", "priest", "warlock", "druid", "shaman", "paladin", "hunter") and cons.get("water") == 0:
            reasons.append("water_empty")
            tasks.append("buy_water")
        if cls == "hunter" and cons.get("ammo") is not None and cons["ammo"] < 60:
            reasons.append("ammo_low")
            tasks.append("buy_ammo")
        if qb.bag_free_slots is not None and qb.bag_free_slots <= 2:
            reasons.append("bag_nearly_full")
            tasks.append("sell_junk")
        if snap.capabilities.trainable_spells_pending:
            tasks.append("train_spells")
        if any(q.all_objectives_done() is True for q in qb.quests):
            tasks.append("turn_in_quests")

        # Always batch repair & flight-path unlock when heading to town
        if tasks:
            if "sell_junk" not in tasks and qb.junk_items:
                tasks.append("sell_junk")
            tasks.append("repair_gear")
            tasks.append("unlock_flight_path_if_new")

        reserve = self.reserve_flight_copper + self.reserve_train_copper + self.reserve_repair_copper
        spendable = max(0, qb.gold_copper - reserve) if qb.gold_copper is not None else None
        return TownTripPlan(
            should_return=bool(reasons),
            reasons=reasons,
            batched_tasks=tasks,
            spendable_copper=spendable,
        )

    def classify_bag_item(self, item_name: str, *, quest_items: set[str], known_supplies: set[str], quality: str = "gray") -> str:
        """Section 7.4: Preserve unknown quest items; never auto-sell quest/ambiguous items."""
        if item_name in quest_items or quality == "quest":
            return "keep_quest"
        if item_name in known_supplies:
            return "keep_supply"
        if quality == "gray":
            return "sell_junk"
        if quality in ("green", "blue", "purple"):
            return "evaluate_gear"
        return "keep_unknown"

    def evaluate_weapon_equip(
        self,
        candidate: dict[str, Any],
        snap: WorldSnapshot,
    ) -> tuple[bool, str]:
        """Section 7.4: Check class eligibility, weapon skill, speed, type, and skill dependencies."""
        cls = (snap.self_state.class_name or "unknown").casefold()
        allowed = [str(c).casefold() for c in candidate.get("allowed_classes", [])]
        if allowed and cls not in allowed:
            return False, "class_not_eligible"
        wtype = str(candidate.get("weapon_type") or "")
        known_skill = candidate.get("weapon_skill")
        if known_skill is not None and int(known_skill) <= 5 and (snap.self_state.level or 1) >= 10:
            return False, "weapon_skill_too_low_practice_on_low_risk_first"
        # Check if equipping a 2H weapon disables a shield-dependent active skill (e.g. Shield Bash)
        if (
            candidate.get("slot") == "two_hand"
            and any(sp.requires_shield for sp in snap.capabilities.spells.values())
            and not candidate.get("allow_drop_shield", False)
        ):
            return False, "breaks_shield_dependent_skills"
        dps_gain = float(candidate.get("dps_gain", 0.0))
        if dps_gain <= 0.0:
            return False, "no_upgrade_over_current_weapon"
        return True, f"equip_ok:{wtype}:+{dps_gain:.1f}dps"

    def handle_level_up(self, old_level: int | None, new_level: int | None, snap: WorldSnapshot) -> dict[str, Any]:
        """Section 7.5: Plan spell training, talent points, class quest check, bar update, and low-risk practice."""
        if old_level is None or new_level is None or new_level <= old_level:
            return {"leveled_up": False, "actions": []}
        actions: list[str] = ["check_class_trainer_new_ranks"]
        if new_level >= 10:
            actions.append("allocate_talent_point")
            snap.capabilities.unspent_talent_points = (snap.capabilities.unspent_talent_points or 0) + (new_level - old_level)
        if new_level in (10, 20, 30, 40, 50, 60):
            actions.append("check_class_quest_unlock")
        actions.extend(["bind_new_spells_and_reverify_action_bar", "practice_new_skill_on_low_risk_mob"])
        snap.capabilities.trainable_spells_pending = True
        snap.capabilities.bar_verified = False
        return {"leveled_up": True, "old_level": old_level, "new_level": new_level, "actions": actions}
