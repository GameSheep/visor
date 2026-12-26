"""Sections 5 & 6: Tactical pulling, unexpected-event combat handling (all 7 scenarios),
3-stage skill execution model, all 9 Classic WoW class playbooks, and controlled
multi-fight strategy comparison (`TacticComparator`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from visor.protocol import Command

from ..effects import ObjectEffectLearner
from .state import SpellSpec, WorldSnapshot

CLASSIC_CLASSES = (
    "warrior",
    "hunter",
    "mage",
    "rogue",
    "priest",
    "warlock",
    "druid",
    "shaman",
    "paladin",
)


def default_class_spellbook(class_name: str) -> dict[str, SpellSpec]:
    """Provide canonical Classic 1.12 starter/field spell definitions per class (overridable by live bar)."""
    cls = (class_name or "unknown").casefold()
    if cls == "warrior":
        return {
            "charge": SpellSpec("冲锋", role="opener", key="1", min_range_yd=8, max_range_yd=25, cooldown_s=15, requires_stance="battle"),
            "ranged_pull": SpellSpec("投掷/射击", role="ranged_pull", key="2", min_range_yd=8, max_range_yd=30, cast_s=0.5),
            "heroic_strike": SpellSpec("英勇打击", role="attack", key="3", resource_cost=15, replaces_auto_attack=True),
            "rend": SpellSpec("撕裂", role="dot", key="4", resource_cost=10, dot_s=12, requires_stance="battle"),
            "hamstring": SpellSpec("断筋", role="slow", key="7", resource_cost=10, requires_stance="battle"),
            "shield_bash": SpellSpec("盾击", role="interrupt", key="8", resource_cost=10, cooldown_s=12, requires_shield=True),
            "shield_wall": SpellSpec("盾墙/保命", role="defensive", key="9", cooldown_s=180, requires_shield=True),
        }
    if cls == "hunter":
        return {
            "ranged_shot": SpellSpec("奥术射击/自动射击", role="ranged_pull", key="3", min_range_yd=8, max_range_yd=35, requires_ammo=True),
            "concussive_shot": SpellSpec("震荡射击", role="slow", key="7", min_range_yd=8, max_range_yd=35, cooldown_s=12, requires_ammo=True),
            "raptor_strike": SpellSpec("猛禽一击", role="attack", key="1", max_range_yd=5, cooldown_s=6),
            "wing_clip": SpellSpec("摔绊", role="slow", key="4", max_range_yd=5, resource_cost=10),
            "mend_pet": SpellSpec("治疗宠物", role="pet", key="8", target_type="pet", cast_s=1.5, channeled=True, resource_cost=15),
            "feign_death": SpellSpec("假死", role="disengage", key="9", target_type="self", cooldown_s=30),
        }
    if cls == "mage":
        return {
            "frostbolt": SpellSpec("寒冰箭", role="ranged_pull", key="3", school="frost", max_range_yd=30, cast_s=2.0, resource_cost=12),
            "fireball": SpellSpec("火球术", role="attack", key="2", school="fire", max_range_yd=35, cast_s=2.5, resource_cost=14),
            "fire_blast": SpellSpec("火焰冲击", role="finisher", key="4", school="fire", max_range_yd=20, cooldown_s=8, resource_cost=10),
            "frost_nova": SpellSpec("冰霜新星", role="cc", key="7", school="frost", max_range_yd=10, cooldown_s=25, is_aoe=True, breaks_cc=False),
            "polymorph": SpellSpec("变形术", role="cc", key="8", school="arcane", max_range_yd=30, cast_s=1.5, breaks_cc=False),
            "counterspell": SpellSpec("法术反制", role="interrupt", key="9", school="arcane", max_range_yd=30, cooldown_s=30),
            "ice_block": SpellSpec("寒冰屏障", role="defensive", key="-", school="frost", target_type="self"),
        }
    if cls == "rogue":
        return {
            "stealth": SpellSpec("潜行", role="opener", key="1", target_type="self", cooldown_s=10),
            "sinister_strike": SpellSpec("邪恶攻击", role="attack", key="3", resource_cost=40, max_range_yd=5),
            "eviscerate": SpellSpec("剔骨", role="finisher", key="4", resource_cost=35, max_range_yd=5),
            "kick": SpellSpec("脚踢", role="interrupt", key="7", resource_cost=25, cooldown_s=10, max_range_yd=5),
            "gouge": SpellSpec("凿击", role="cc", key="8", resource_cost=45, cooldown_s=10, breaks_cc=False),
            "evasion": SpellSpec("闪避/疾跑", role="defensive", key="9", target_type="self", cooldown_s=180),
            "vanish": SpellSpec("消失", role="disengage", key="-", target_type="self"),
        }
    if cls == "priest":
        return {
            "pw_shield": SpellSpec("真言术：盾", role="shield", key="1", school="holy", target_type="self", resource_cost=12, cooldown_s=15),
            "smite": SpellSpec("惩击", role="ranged_pull", key="3", school="holy", max_range_yd=30, cast_s=2.0, resource_cost=12),
            "sw_pain": SpellSpec("暗言术：痛", role="dot", key="4", school="shadow", max_range_yd=30, dot_s=18, resource_cost=10),
            "wand": SpellSpec("魔杖射击", role="wand", key="2", school="arcane", max_range_yd=30, resource_cost=0),
            "heal": SpellSpec("治疗术", role="heal", key="7", school="holy", target_type="self", cast_s=2.0, resource_cost=18),
            "psychic_scream": SpellSpec("心灵尖啸", role="cc", key="9", school="shadow", is_aoe=True, cooldown_s=30),
        }
    if cls == "warlock":
        return {
            "shadow_bolt": SpellSpec("暗影箭", role="ranged_pull", key="3", school="shadow", max_range_yd=30, cast_s=2.0, resource_cost=12),
            "corruption": SpellSpec("腐蚀术", role="dot", key="4", school="shadow", max_range_yd=30, dot_s=18, resource_cost=10),
            "drain_soul": SpellSpec("吸取灵魂", role="finisher", key="2", school="shadow", max_range_yd=30, cast_s=3.0, channeled=True),
            "life_tap": SpellSpec("生命分流", role="buff", key="7", school="shadow", target_type="self"),
            "fear": SpellSpec("恐惧术", role="cc", key="9", school="shadow", max_range_yd=20, cast_s=1.5),
        }
    if cls == "druid":
        return {
            "wrath": SpellSpec("愤怒", role="ranged_pull", key="3", school="nature", max_range_yd=30, cast_s=1.8, resource_cost=10, requires_stance="caster"),
            "moonfire": SpellSpec("月火术", role="dot", key="4", school="arcane", max_range_yd=30, dot_s=12, resource_cost=10, requires_stance="caster"),
            "claw_or_maul": SpellSpec("爪击/槌击", role="attack", key="3", school="physical", max_range_yd=5, resource_cost=25, requires_stance="form"),
            "healing_touch": SpellSpec("治疗之触", role="heal", key="7", school="nature", target_type="self", cast_s=2.0, resource_cost=18, requires_stance="caster"),
            "entangling_roots": SpellSpec("纠缠根须", role="cc", key="8", school="nature", max_range_yd=30, cast_s=1.5, breaks_cc=False),
        }
    if cls == "shaman":
        return {
            "lightning_bolt": SpellSpec("闪电箭", role="ranged_pull", key="3", school="nature", max_range_yd=30, cast_s=2.0, resource_cost=10),
            "earth_shock": SpellSpec("大地震击", role="interrupt", key="4", school="nature", max_range_yd=20, cooldown_s=6, resource_cost=12),
            "frost_shock": SpellSpec("冰霜震击", role="slow", key="2", school="frost", max_range_yd=20, cooldown_s=6, resource_cost=12),
            "searing_totem": SpellSpec("灼热图腾", role="totem", key="8", school="fire", target_type="ground", resource_cost=8),
            "healing_wave": SpellSpec("治疗波", role="heal", key="7", school="nature", target_type="self", cast_s=2.0, resource_cost=18),
        }
    if cls == "paladin":
        return {
            "devotion_aura": SpellSpec("虔诚光环", role="buff", key="1", school="holy", target_type="self"),
            "seal": SpellSpec("正义圣印", role="seal", key="3", school="holy", target_type="self", resource_cost=8),
            "judgement": SpellSpec("审判", role="judgement", key="4", school="holy", max_range_yd=10, cooldown_s=10, resource_cost=8),
            "holy_light": SpellSpec("圣光术", role="heal", key="7", school="holy", target_type="self", cast_s=2.5, resource_cost=18),
            "hammer_of_justice": SpellSpec("制裁之锤", role="interrupt", key="8", school="holy", max_range_yd=10, cooldown_s=60, breaks_cc=False),
            "divine_shield": SpellSpec("圣盾术/保护祝福", role="defensive", key="9", school="holy", target_type="self", cooldown_s=300),
        }
    return {
        "attack": SpellSpec("单体技能", role="attack", key="3", max_range_yd=5),
    }


def compact_macro_spellbook(class_name: str) -> dict[str, SpellSpec]:
    """Minimal 4-combat-key universal macro layout (`1` opener, `2` core, `3` control, `4` survival)."""
    cls = (class_name or "unknown").casefold()
    ranged_opener = cls in ("hunter", "mage", "priest", "warlock", "druid", "shaman")
    return {
        "macro_opener": SpellSpec(
            "起手宏",
            role="ranged_pull" if ranged_opener else "opener",
            key="1",
            max_range_yd=30 if ranged_opener else 25,
        ),
        "macro_core": SpellSpec("主力一键宏", role="attack", key="2", max_range_yd=30 if ranged_opener else 5),
        "macro_control": SpellSpec("控制打断宏", role="interrupt", key="3", max_range_yd=20 if ranged_opener else 5),
        "macro_survival": SpellSpec("保命回血宏", role="defensive", key="4", target_type="self"),
    }


@dataclass
class CombatDecision:
    tactic: str  # wait_patrol|pull_ranged|pull_melee|los_corner_pull|step_back_kite|cast_skill|interrupt|cc_add|defensive|retreat|stop_evade|wait_gcd|wait_cast|switch_target|clear_to_loot
    label: str
    command: Command | None
    spell_used: str = ""
    disable_aoe: bool = False
    recall_pet: bool = False
    stop_auto_attack: bool = False


class CombatTactician:
    """Section 5 & 6 combat planner: pull discipline, 7 unexpected situations, and all 9 classes."""

    def __init__(
        self,
        *,
        gcd_s: float = 1.5,
        effect_learner: ObjectEffectLearner | None = None,
    ) -> None:
        self.gcd_s = float(gcd_s)
        self.effect_learner = effect_learner
        self.gcd_until: float = 0.0
        self._cooldowns_until: dict[str, float] = {}
        self.cc_active_count: int = 0
        self.pull_phase: str = "idle"  # idle|observing_patrol|pulling|backing_to_safe|los_corner|engaged
        self.consecutive_no_hp_hits: int = 0
        self.switched_after_protection: bool = False

    def on_combat_end(self) -> None:
        """Reset per-fight transient flags (CC lock, pull phase, no-damage streak) after leaving combat."""
        self.cc_active_count = 0
        self.pull_phase = "idle"
        self.consecutive_no_hp_hits = 0
        self.switched_after_protection = False

    def record_spell_moment(self, spell: SpellSpec, moment: str, now: float) -> None:
        """Section 6: Distinguish `sent`, `bar_lit`, and `hit_confirmed` timestamps."""
        t = float(now)
        if moment == "sent":
            spell.last_sent_at = t
        elif moment == "bar_lit":
            spell.last_lit_at = t
            self.gcd_until = max(self.gcd_until, t + self.gcd_s)
            if spell.cooldown_s > 0:
                until = t + spell.cooldown_s
                spell.cooldown_until = until
                self._cooldowns_until[spell.name] = max(
                    self._cooldowns_until.get(spell.name, 0.0), until
                )
        elif moment == "hit_confirmed":
            spell.last_hit_at = t
            self.consecutive_no_hp_hits = 0

    def _spell_usable(self, snap: WorldSnapshot, spell: SpellSpec | None, now: float) -> bool:
        if spell is None:
            return False
        if (
            spell.ready is False
            or now < spell.cooldown_until
            or now < self._cooldowns_until.get(spell.name, 0.0)
        ):
            return False
        st = snap.self_state
        if "stun" in st.cc_effects or "fear" in st.cc_effects:
            return False
        if "silence" in st.cc_effects and spell.school != "physical":
            return False
        if "disarm" in st.cc_effects and spell.school == "physical" and spell.role in ("attack", "finisher", "opener"):
            return False
        if spell.requires_shield and snap.capabilities.has_shield is False:
            return False
        if spell.requires_ammo and snap.capabilities.consumables.get("ammo") == 0:
            return False
        if spell.requires_stance and spell.requires_stance not in ("default", "form") and st.stance_or_form not in ("default", spell.requires_stance):
            return False
        if st.resource_pct is not None and spell.resource_cost > 0 and st.resource_pct < spell.resource_cost:
            return False
        if spell.target_type == "enemy" and spell.school in snap.target.immune_schools:
            return False
        if self.cc_active_count > 0 and spell.is_aoe:
            # Never cast AoE when an add is crowd-controlled
            return False
        return not (
            self.effect_learner is not None
            and self.effect_learner.should_avoid(f"spell:{spell.name}")
        )

    def decide_pull(
        self,
        snap: WorldSnapshot,
        pull_risk: dict[str, Any],
        *,
        camp_inner_caster: bool = False,
        opener_strategy: str = "default",
    ) -> CombatDecision:
        """Section 5 pull planner: observe patrol -> check retreat -> wait separation -> pull -> back up / LOS."""
        now = float(snap.now)
        if opener_strategy == "macro_compact":
            spells = compact_macro_spellbook(snap.self_state.class_name)
        else:
            spells = (
                snap.capabilities.spells
                if snap.client_meta.get("screen_spellbook")
                else (snap.capabilities.spells or default_class_spellbook(snap.self_state.class_name))
            )
        risk = pull_risk.get("risk", "low")

        # High risk or blocked retreat -> do not pull
        if risk == "high":
            self.pull_phase = "observing_patrol"
            return CombatDecision("wait_patrol", f"引怪风险高({','.join(pull_risk.get('reasons', []))})，暂缓开怪或换目标", None)
        if risk == "wait_patrol":
            self.pull_phase = "observing_patrol"
            return CombatDecision("wait_patrol", "外侧巡逻正在远离，等待拉开距离后再开怪", None)

        # Caster sitting inside camp -> try verified LOS corner pull
        if camp_inner_caster and snap.surroundings.cover_corners:
            self.pull_phase = "los_corner"
            cx, cy = snap.surroundings.cover_corners[0]
            return CombatDecision("los_corner_pull", "利用已确认拐角卡视角迫使施法怪走出营地", Command(op="mouse_click", button="right", x=cx, y=cy))

        # Prefer safe ranged pull if available
        ranged = next((s for s in spells.values() if s.role == "ranged_pull" and self._spell_usable(snap, s, now)), None)
        if ranged is not None:
            self.pull_phase = "backing_to_safe"
            self.record_spell_moment(ranged, "sent", now)
            return CombatDecision("pull_ranged", f"使用单体远程技能 {ranged.name} 开怪并准备退回空地", Command(op="key_tap", key=ranged.key), spell_used=ranged.name)

        # Warrior Charge / macro opener only when landing area has zero nearby adds
        charge = spells.get("charge") or spells.get("macro_opener")
        if charge and self._spell_usable(snap, charge, now) and pull_risk.get("crowded_neighbors", 0) == 0:
            self.pull_phase = "engaged"
            self.record_spell_moment(charge, "sent", now)
            return CombatDecision("pull_melee", f"落点无邻近怪，使用 {charge.name} 开怪", Command(op="key_tap", key=charge.key), spell_used=charge.name)

        self.pull_phase = "engaged"
        return CombatDecision("pull_melee", "仅近战能力，从外围安全侧接战", Command(op="key_tap", key="W", hold_ms=300))

    def decide_combat(
        self,
        snap: WorldSnapshot,
        *,
        opener_strategy: str = "default",
        keep_target_alive_weakened: bool = False,
        do_not_chase_far: bool = False,
    ) -> CombatDecision:
        """Section 5 & 6 in-combat tactical decision across all 7 unexpected situations & 9 classes."""
        now = float(snap.now)
        st = snap.self_state
        tgt = snap.target
        sur = snap.surroundings
        if opener_strategy == "macro_compact":
            spells = compact_macro_spellbook(st.class_name)
        else:
            spells = (
                snap.capabilities.spells
                if snap.client_meta.get("screen_spellbook")
                else (snap.capabilities.spells or default_class_spellbook(st.class_name))
            )

        # 0. Target evading/resetting -> stop chasing immediately (Section 5.7)
        if tgt.evading or snap.ui.error_code == "evade":
            self.pull_phase = "idle"
            return CombatDecision("stop_evade", "目标闪避脱战重置，立刻停止追击并重选安全交战点", Command(op="stop_all"), stop_auto_attack=True)

        # 1. Weakened quest-item guard: stop auto-attack & recall pet so we don't kill it
        if keep_target_alive_weakened and tgt.hp_pct is not None and tgt.hp_pct <= 35.0:
            stop_key = "7" if opener_strategy == "macro_compact" else "ESC"
            return CombatDecision("wait_gcd", "目标已虚弱，停止普攻并召回宠物等待使用任务物品", Command(op="key_tap", key=stop_key), stop_auto_attack=True, recall_pet=True)

        # 2. If currently backing up to clear ground after ranged pull
        if self.pull_phase == "backing_to_safe" and sur.retreat_path_clear is not False:
            self.pull_phase = "engaged"
            return CombatDecision("step_back_kite", "拉怪后退回已观察空地并确认实际跟来数量", Command(op="key_tap", key="S", hold_ms=420))

        # 3. Respect active cast bar unless survival emergency or urgent interrupt (Section 6)
        if st.cast_bar is not None and (st.cast_bar.remaining_s or 0.0) > 0.15:
            urgent_danger = st.hp_pct is not None and st.hp_pct <= 22.0
            if not urgent_danger:
                return CombatDecision("wait_cast", f"读条中({st.cast_bar.spell_name or '施法'})，避免误移动打断", None)

        # 3b. Real-frame combat positioning fixes: facing / range / LOS / combo-point errors
        if st.hp_pct is not None and st.hp_pct <= 22.0:
            require_verified_ready = bool(snap.client_meta.get("screen_spellbook"))
            for spell_id in ("ice_block", "vanish", "divine_shield", "feign_death"):
                emergency = spells.get(spell_id)
                if (
                    emergency is not None
                    and (emergency.ready is True if require_verified_ready else emergency.ready is not False)
                    and self._spell_usable(snap, emergency, now)
                ):
                    if st.class_name == "paladin" and emergency.role == "defensive":
                        self.switched_after_protection = True
                    self.record_spell_moment(emergency, "sent", now)
                    return CombatDecision(
                        "defensive",
                        "危急保命：" + emergency.name,
                        Command(op="key_tap", key=emergency.key),
                        spell_used=emergency.name,
                    )
        if snap.ui.error_code == "not_facing" or tgt.facing_ok is False:
            return CombatDecision("step_back_kite", "目标不在正面朝向，微调角色转向对准目标", Command(op="key_tap", key="D", hold_ms=190))
        if snap.ui.error_code == "out_of_range":
            return CombatDecision("pull_melee", "报错超出施法/攻击距离，短步前移靠近目标", Command(op="key_tap", key="W", hold_ms=300))
        if snap.ui.error_code == "no_los":
            return CombatDecision("step_back_kite", "报错目标不在视野中，侧移绕开柱子/遮挡", Command(op="key_tap", key="E", hold_ms=340))
        if snap.ui.error_code == "no_combo_points" and st.class_name == "rogue":
            ss = spells.get("sinister_strike")
            if ss and self._spell_usable(snap, ss, now):
                self.record_spell_moment(ss, "sent", now)
                return CombatDecision("cast_skill", "报错缺少连击点，切回邪恶攻击攒星", Command(op="key_tap", key=ss.key), spell_used=ss.name)

        # 4. Self CC & critical survival (Section 5.6)
        if "stun" in st.cc_effects or "fear" in st.cc_effects:
            return CombatDecision("wait_gcd", "自身处于昏迷/恐惧控制中，等待控制结束或可用解控", None)

        hp = st.hp_pct if st.hp_pct is not None else 100.0
        attackers = max(sur.active_attackers, snap.client_meta.get("engaged_count",0), 1 if st.in_combat else 0)

        # Critical HP or overwhelming multi-add -> defensive / heal / disengage-retreat
        if hp <= 30.0 or (attackers >= 3 and hp <= 55.0):
            # Never bandage while DoT is ticking (Section 5.6 & 7.2)
            heal = next(
                (
                    s
                    for s in spells.values()
                    if s.role in ("heal", "shield", "defensive", "disengage")
                    and self._spell_usable(snap, s, now)
                ),
                None,
            )
            if heal is not None:
                if st.class_name == "paladin" and heal.role == "defensive":
                    self.switched_after_protection = True
                self.record_spell_moment(heal, "sent", now)
                return CombatDecision("defensive", f"危急保命/治疗：{heal.name}", Command(op="key_tap", key=heal.key), spell_used=heal.name)
            if snap.capabilities.consumables.get("potion") not in (None, 0):
                return CombatDecision("defensive", "危急饮用治疗药水", Command(op="key_tap", key="0"))
            if "root" not in st.cc_effects and sur.retreat_path_clear is not False:
                return CombatDecision("retreat", "资源不足且退路明确，立即撤离至安全地标", Command(op="key_tap", key="S", hold_ms=650), recall_pet=True)

        # 5. Multi-add control (Section 5.4): CC an add when 2+ attackers, disable AoE, adjust pet!
        if attackers >= 2 and self.cc_active_count == 0:
            # Fear is strictly forbidden near camps/narrow spaces (Section 6 Priest/Warlock)
            cc = next(
                (
                    s for s in spells.values()
                    if s.role == "cc"
                    and self._spell_usable(snap, s, now)
                    and not (s.name in ("恐惧术", "心灵尖啸") and (sur.narrow_space or sur.camp_respawn_risk or len(sur.nearby_units) >= 2))
                ),
                None,
            )
            if cc is not None and (tgt.hp_pct is None or tgt.hp_pct > 25.0):
                self.cc_active_count = 1
                self.record_spell_moment(cc, "sent", now)
                return CombatDecision(
                    "cc_add",
                    f"多怪进战({attackers}只)，先用 {cc.name} 控制一只并关闭范围技能避免破控",
                    Command(op="key_tap", key=cc.key),
                    spell_used=cc.name,
                    disable_aoe=True,
                )

        # 6. Target immune to current school or repeated zero-damage hits (Section 5.5)
        if snap.ui.error_code == "immune" or self.consecutive_no_hp_hits >= 3:
            alt = next(
                (
                    s for s in spells.values()
                    if s.role in ("attack", "ranged_pull", "finisher", "wand")
                    and s.school not in tgt.immune_schools
                    and self._spell_usable(snap, s, now)
                ),
                None,
            )
            if alt is not None:
                self.consecutive_no_hp_hits = 0
                self.record_spell_moment(alt, "sent", now)
                return CombatDecision("cast_skill", f"目标免疫或连击无伤害，切换技能/伤害类型：{alt.name}", Command(op="key_tap", key=alt.key), spell_used=alt.name)
            return CombatDecision("switch_target", "当前目标免疫且无替代伤害手段，放弃该目标", Command(op="stop_all"))

        # 7. Target casting -> interrupt if available (Section 5.2)
        if tgt.casting is not None and tgt.casting.interruptible is not False:
            intr = next((s for s in spells.values() if s.role == "interrupt" and self._spell_usable(snap, s, now)), None)
            if intr is not None:
                self.record_spell_moment(intr, "sent", now)
                return CombatDecision("interrupt", f"打断目标施法：{intr.name}", Command(op="key_tap", key=intr.key), spell_used=intr.name)

        # 8. Target fleeing toward camp (Section 5.3)
        if tgt.fleeing:
            slow = next(
                (
                    s
                    for s in spells.values()
                    if (s.role in ("slow", "finisher") or (opener_strategy == "macro_compact" and s.key == "3"))
                    and self._spell_usable(snap, s, now)
                ),
                None,
            )
            if slow is not None:
                self.record_spell_moment(slow, "sent", now)
                return CombatDecision("cast_skill", f"目标残血逃跑，施放 {slow.name} 留住/收尾", Command(op="key_tap", key=slow.key), spell_used=slow.name)
            if do_not_chase_far or sur.narrow_space or len(sur.nearby_units) >= 2:
                return CombatDecision("wait_patrol", "目标奔向怪群/护送受限，停止深追并观察引怪情况", Command(op="stop_all"))

        # 9. Respect GCD
        if now < self.gcd_until:
            return CombatDecision("wait_gcd", "公共冷却期间等待", None)

        # 10. Class-specific combat loop (Section 6 — all 9 Classic classes!)
        return self._select_class_rotation(snap, spells, now, opener_strategy=opener_strategy)

    def _select_class_rotation(
        self,
        snap: WorldSnapshot,
        spells: dict[str, SpellSpec],
        now: float,
        *,
        opener_strategy: str = "default",
    ) -> CombatDecision:
        st = snap.self_state
        tgt = snap.target
        sur = snap.surroundings
        cls = (st.class_name or "unknown").casefold()
        tgt_hp = tgt.hp_pct if tgt.hp_pct is not None else 100.0
        res = st.resource_pct if st.resource_pct is not None else 100.0
        disable_aoe = self.cc_active_count > 0

        def use(sp: SpellSpec, why: str) -> CombatDecision:
            self.record_spell_moment(sp, "sent", now)
            return CombatDecision("cast_skill", why, Command(op="key_tap", key=sp.key), spell_used=sp.name, disable_aoe=disable_aoe)

        if opener_strategy == "macro_compact":
            core = spells.get("macro_core")
            if core and self._spell_usable(snap, core, now):
                return use(core, "精简宏模式：执行 2 号主力一键宏")
            return CombatDecision("wait_gcd", "精简宏模式等待公共冷却", None, disable_aoe=disable_aoe)

        if cls == "warrior":
            # Strategy comparison example from Section 6: reserve rage for Hamstring on runners vs spend on Heroic Strike
            if opener_strategy == "reserve_hamstring" and tgt_hp <= 35.0 and "hamstring" in spells and self._spell_usable(snap, spells["hamstring"], now):
                return use(spells["hamstring"], "留怒策略：残血先上断筋防逃跑")
            if tgt_hp >= 65.0 and "撕裂" not in tgt.debuffs and "rend" in spells and self._spell_usable(snap, spells["rend"], now):
                return use(spells["rend"], "目标预计存活时间够长，施放撕裂")
            hs = spells.get("heroic_strike")
            min_rage = 30.0 if opener_strategy == "reserve_hamstring" else 15.0
            if hs and self._spell_usable(snap, hs, now) and res >= min_rage:
                return use(hs, f"怒气充足({res:.0f})，排队英勇打击")
            return CombatDecision("wait_gcd", "战士等待普攻攒怒", None, disable_aoe=disable_aoe)

        if cls == "hunter":
            if sur.pet.present and sur.pet.alive and sur.pet.hp_pct is not None and sur.pet.hp_pct < 45.0:
                mp = spells.get("mend_pet")
                if mp and self._spell_usable(snap, mp, now):
                    return use(mp, "宠物血量偏低，施放治疗宠物")
            if tgt.distance_band == "melee" or snap.ui.error_code == "too_close":
                # Deadzone: either wing_clip + step back if retreat clear, or switch to melee strike
                wc = spells.get("wing_clip")
                if wc and self._spell_usable(snap, wc, now) and sur.retreat_path_clear is not False:
                    return use(wc, "猎人被贴身，先摔绊准备拉开射程")
                rs = spells.get("raptor_strike")
                if rs and self._spell_usable(snap, rs, now):
                    return use(rs, "猎人近战补刀猛禽一击")
            shot = spells.get("ranged_shot")
            if shot and self._spell_usable(snap, shot, now):
                return use(shot, "猎人保持远程射击输出")

        if cls == "mage":
            # Rooted mobs still hit adjacent players -> step back right after Frost Nova!
            if "frost_nova" in tgt.debuffs and tgt.distance_band == "melee" and sur.retreat_path_clear is not False:
                return CombatDecision("step_back_kite", "目标被定身但仍可近战攻击，立刻后撤拉开距离", Command(op="key_tap", key="S", hold_ms=420))
            if tgt.distance_band == "melee" and "frost_nova" in spells and self._spell_usable(snap, spells["frost_nova"], now) and not disable_aoe:
                return use(spells["frost_nova"], "近身先冰霜新星定身准备拉开")
            if tgt_hp <= 22.0 and "fire_blast" in spells and self._spell_usable(snap, spells["fire_blast"], now):
                return use(spells["fire_blast"], "残血瞬发火焰冲击收尾")
            for k in ("frostbolt", "fireball"):
                sp = spells.get(k)
                if sp and self._spell_usable(snap, sp, now):
                    return use(sp, f"法师远程施放 {sp.name}")

        if cls == "rogue":
            cp = st.combo_points or 0
            same_tgt = (st.combo_target is None) or (st.combo_target == tgt.name)
            ev = spells.get("eviscerate")
            if ev and same_tgt and (cp >= 4 or (cp >= 2 and tgt_hp <= 30.0)) and self._spell_usable(snap, ev, now):
                return use(ev, f"连击点 {cp}（同目标），施放剔骨终结")
            ss = spells.get("sinister_strike")
            if ss and self._spell_usable(snap, ss, now):
                return use(ss, "盗贼邪恶攻击攒连击点")

        if cls == "priest":
            sh = spells.get("pw_shield")
            if sh and "真言术：盾" not in st.buffs and self._spell_usable(snap, sh, now):
                return use(sh, "牧师补真言术：盾减少施法推条")
            dot = spells.get("sw_pain")
            if dot and "暗言术：痛" not in tgt.debuffs and tgt_hp >= 35.0 and self._spell_usable(snap, dot, now):
                return use(dot, "牧师补暗言术：痛持续伤害")
            wand = spells.get("wand")
            if wand and snap.capabilities.has_wand is not False and (res <= 38.0 or tgt_hp <= 45.0):
                return use(wand, "进入控蓝收尾窗口，改用魔杖节约法力")
            sm = spells.get("smite")
            if sm and self._spell_usable(snap, sm, now):
                return use(sm, "牧师惩击输出")

        if cls == "warlock":
            lt = spells.get("life_tap")
            if lt and res <= 20.0 and (st.hp_pct or 0.0) >= 65.0 and self._spell_usable(snap, lt, now):
                return use(lt, "血量安全且法力告急，生命分流换蓝")
            ds = spells.get("drain_soul")
            if ds and tgt_hp <= 20.0 and (st.soul_shards is None or st.soul_shards < 3) and self._spell_usable(snap, ds, now):
                return use(ds, "残血吸取灵魂补充灵魂碎片")
            cor = spells.get("corruption")
            if cor and "腐蚀术" not in tgt.debuffs and tgt_hp >= 40.0 and self._spell_usable(snap, cor, now):
                return use(cor, "术士施加腐蚀术")
            sb = spells.get("shadow_bolt")
            if sb and self._spell_usable(snap, sb, now):
                return use(sb, "术士暗影箭输出")

        if cls == "druid":
            if st.hp_pct is not None and st.hp_pct <= 45.0 and res >= 20.0:
                ht = spells.get("healing_touch")
                if ht and self._spell_usable(snap, ht, now):
                    return use(ht, "德鲁伊切人形窗口治疗之触")
            if st.stance_or_form in ("cat", "bear") and "claw_or_maul" in spells and self._spell_usable(snap, spells["claw_or_maul"], now):
                return use(spells["claw_or_maul"], f"德鲁伊 {st.stance_or_form} 形态近战输出")
            mf = spells.get("moonfire")
            if mf and "月火术" not in tgt.debuffs and tgt_hp >= 35.0 and self._spell_usable(snap, mf, now):
                return use(mf, "德鲁伊补月火术")
            wr = spells.get("wrath")
            if wr and self._spell_usable(snap, wr, now):
                return use(wr, "德鲁伊愤怒输出")

        if cls == "shaman":
            # Only drop totem if not planning to pull far away immediately
            tot = spells.get("searing_totem")
            if tot and sur.totem_anchor_xy is None and not sur.narrow_space and self._spell_usable(snap, tot, now):
                return use(tot, "安全原地开打，放置灼热图腾")
            es = spells.get("earth_shock")
            if es and tgt_hp <= 28.0 and self._spell_usable(snap, es, now):
                return use(es, "萨满大地震击收尾")
            lb = spells.get("lightning_bolt")
            if lb and self._spell_usable(snap, lb, now):
                return use(lb, "萨满闪电箭输出")

        if cls == "paladin":
            if self.switched_after_protection and tgt.target_of_target_is_self is False:
                self.switched_after_protection = False
            aura = spells.get("devotion_aura")
            if aura and "虔诚光环" not in st.buffs and self._spell_usable(snap, aura, now):
                return use(aura, "圣骑士开启光环")
            seal = spells.get("seal")
            if seal and "圣印" not in " ".join(st.buffs) and self._spell_usable(snap, seal, now):
                return use(seal, "圣骑士补圣印")
            jdg = spells.get("judgement")
            if jdg and "圣印" in " ".join(st.buffs) and self._spell_usable(snap, jdg, now):
                return use(jdg, "圣骑士释放审判")

        # Fallback: first usable attack spell
        for sp in spells.values():
            if sp.role in ("attack", "ranged_pull", "finisher") and self._spell_usable(snap, sp, now):
                return use(sp, f"执行可用技能：{sp.name}")
        return CombatDecision("wait_gcd", "等待普攻或资源恢复", None, disable_aoe=disable_aoe)


@dataclass
class FightRecord:
    """One full observe -> kill -> loot -> recover -> ready cycle record (Section 6)."""

    strategy_name: str
    bucket_key: str  # e.g. "warrior|lvl10|normal|low_density"
    duration_s: float
    quest_progress_delta: int
    kills: int = 1
    drops: int = 0
    extra_adds: int = 0
    retreated: bool = False
    died: bool = False
    consumables_used: int = 0


class TacticComparator:
    """Section 6: Controlled strategy comparator under matched class/level/target/density.

    1. Eliminates unstable strategies (repeated deaths/retreats/extra adds) first;
    2. Ranks stable strategies by seconds per quest-progress unit;
    3. Separates `kills` vs `drops` on collection quests so one lucky drop is never
       mistaken for a superior combat tactic!
    """

    def __init__(self) -> None:
        self.records: list[FightRecord] = []

    def record(self, rec: FightRecord) -> None:
        self.records.append(rec)

    def compare(self, bucket_key: str) -> dict[str, Any]:
        rows = [r for r in self.records if r.bucket_key == bucket_key]
        by_strat: dict[str, list[FightRecord]] = {}
        for r in rows:
            by_strat.setdefault(r.strategy_name, []).append(r)

        stats: dict[str, dict[str, Any]] = {}
        for name, group in by_strat.items():
            n = len(group)
            deaths = sum(int(r.died) for r in group)
            retreats = sum(int(r.retreated) for r in group)
            adds = sum(r.extra_adds for r in group)
            kills = sum(r.kills for r in group)
            drops = sum(r.drops for r in group)
            prog = sum(r.quest_progress_delta for r in group)
            total_s = sum(r.duration_s for r in group)
            cons = sum(r.consumables_used for r in group)
            unstable_rate = (deaths + retreats) / max(1, n)
            stable = deaths == 0 and unstable_rate <= 0.15 and (adds / max(1, n)) <= 0.35
            sec_per_kill = round(total_s / max(1, kills), 2)
            sec_per_prog = round(total_s / max(1, prog), 2) if prog > 0 else None
            stats[name] = {
                "fights": n,
                "stable": stable,
                "deaths": deaths,
                "retreats": retreats,
                "extra_adds": adds,
                "kills": kills,
                "drops": drops,
                "quest_progress": prog,
                "total_s": round(total_s, 2),
                "sec_per_kill": sec_per_kill,
                "sec_per_progress": sec_per_prog,
                "consumables_used": cons,
            }

        stable_names = [k for k, v in stats.items() if v["stable"]]
        if stable_names:
            # Compare stable tactics by sec_per_kill (decoupled from drop RNG!) then consumables
            winner = min(stable_names, key=lambda k: (stats[k]["sec_per_kill"], stats[k]["consumables_used"]))
            verdict = f"推荐稳定打法 {winner}（单杀全周期耗时 {stats[winner]['sec_per_kill']}s，零死亡；已区分击杀与掉落避免运气偏差）"
        elif stats:
            winner = min(stats, key=lambda k: (stats[k]["deaths"], stats[k]["retreats"], stats[k]["sec_per_kill"]))
            verdict = f"暂无完全稳定打法，暂选失控最少的 {winner} 并需调整拉怪/防逃策略"
        else:
            winner = ""
            verdict = "尚无同条件对比记录"

        return {
            "bucket": bucket_key,
            "winner": winner,
            "verdict": verdict,
            "strategies": stats,
        }
