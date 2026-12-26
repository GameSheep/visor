"""Minimal questing hotbar, Vanilla 1.12.1 & Classic 1.13+ macro kits, custom macro designer,
and strict 255-character macro validator for all 9 WoW Classic classes.

Key WoW 1.12.1 design fact:
- Authentic 1.12.1 Vanilla clients use `/cast SpellName` + `/script ...` Lua macros (and do NOT
  support TBC/1.13+ bracket conditionals like `[@player]`, `/startattack`, or `/cast !Shoot`).
- Classic Era 1.13+ clients support modern `#showtooltip`, `/startattack`, `/cast [@player]`,
  and `/cast !Auto Shot` / `/cast !Shoot`.

Supporting BOTH dialects cleanly guarantees macros work out of the box on either a 1.12.1
private server or a 1.13+ Classic client with zero addons required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .combat import CLASSIC_CLASSES

MAX_MACRO_CHARS = 255

# Unified universal keybind layout shared across all 9 classes for minimal questing
UNIVERSAL_HOTBAR_ROLES: dict[str, str] = {
    "1": "opener",       # Safe pull / opener
    "2": "core",         # Primary 1-button quest grinding rotation
    "3": "control",      # Interrupt / slow runner / finisher
    "4": "survival",     # Emergency defensive / self-heal / disengage
    "5": "recover_hp",   # Eat food (or bandage)
    "6": "recover_mana", # Drink water (or bandage for non-mana classes)
    "7": "stop_attack",  # Stop auto-attack + recall pet (weakened capture quests & safety)
    "8": "self_buff",    # Core self-buff (Shout / AI / Fortitude / Mark / Aspect / Blessing / Weapon)
}


@dataclass(frozen=True)
class MacroSlot:
    key: str
    role: str  # opener|core|control|survival|recover_hp|recover_mana|stop_attack|self_buff
    name: str
    body: str
    dialect: str  # 1.12 | classic
    lang: str  # zh | en
    summary: str


@dataclass(frozen=True)
class ClassMacroKit:
    class_name: str
    dialect: str
    lang: str
    slots: tuple[MacroSlot, ...]
    notes: str

    def by_key(self) -> dict[str, MacroSlot]:
        return {s.key: s for s in self.slots}

    def by_role(self) -> dict[str, MacroSlot]:
        return {s.role: s for s in self.slots}


@dataclass(frozen=True)
class MacroValidationResult:
    valid: bool
    char_count: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


# ------------------------------------------------------------------ Localized spell names

_SPELLS: dict[str, tuple[str, str]] = {
    # Warrior
    "charge": ("冲锋", "Charge"),
    "shoot": ("射击", "Shoot"),
    "throw": ("投掷", "Throw"),
    "heroic_strike": ("英勇打击", "Heroic Strike"),
    "execute": ("斩杀", "Execute"),
    "rend": ("撕裂", "Rend"),
    "hamstring": ("断筋", "Hamstring"),
    "shield_wall": ("盾墙", "Shield Wall"),
    "retaliation": ("反击风暴", "Retaliation"),
    "battle_shout": ("战斗怒吼", "Battle Shout"),
    # Hunter
    "hunters_mark": ("猎人印记", "Hunter's Mark"),
    "auto_shot": ("自动射击", "Auto Shot"),
    "arcane_shot": ("奥术射击", "Arcane Shot"),
    "raptor_strike": ("猛禽一击", "Raptor Strike"),
    "concussive_shot": ("震荡射击", "Concussive Shot"),
    "wing_clip": ("摔绊", "Wing Clip"),
    "mend_pet": ("治疗宠物", "Mend Pet"),
    "feign_death": ("假死", "Feign Death"),
    "aspect_hawk": ("雄鹰守护", "Aspect of the Hawk"),
    # Mage
    "frostbolt": ("寒冰箭", "Frostbolt"),
    "fire_blast": ("火焰冲击", "Fire Blast"),
    "frost_nova": ("冰霜新星", "Frost Nova"),
    "blink": ("闪现术", "Blink"),
    "arcane_intellect": ("奥术智慧", "Arcane Intellect"),
    # Rogue
    "sinister_strike": ("邪恶攻击", "Sinister Strike"),
    "eviscerate": ("剔骨", "Eviscerate"),
    "stealth": ("潜行", "Stealth"),
    "kick": ("脚踢", "Kick"),
    "gouge": ("凿击", "Gouge"),
    "evasion": ("闪避", "Evasion"),
    "slice_and_dice": ("切割", "Slice and Dice"),
    # Priest
    "sw_pain": ("暗言术：痛", "Shadow Word: Pain"),
    "smite": ("惩击", "Smite"),
    "mind_blast": ("心灵震爆", "Mind Blast"),
    "pw_shield": ("真言术：盾", "Power Word: Shield"),
    "heal": ("治疗术", "Heal"),
    "renew": ("恢复", "Renew"),
    "pw_fortitude": ("真言术：韧", "Power Word: Fortitude"),
    # Warlock
    "corruption": ("腐蚀术", "Corruption"),
    "shadow_bolt": ("暗影箭", "Shadow Bolt"),
    "drain_soul": ("吸取灵魂", "Drain Soul"),
    "drain_life": ("吸取生命", "Drain Life"),
    "life_tap": ("生命分流", "Life Tap"),
    "demon_skin": ("恶魔皮肤", "Demon Skin"),
    # Druid
    "moonfire": ("月火术", "Moonfire"),
    "wrath": ("愤怒", "Wrath"),
    "claw": ("爪击", "Claw"),
    "ferocious_bite": ("凶猛撕咬", "Ferocious Bite"),
    "entangling_roots": ("纠缠根须", "Entangling Roots"),
    "regrowth": ("愈合", "Regrowth"),
    "healing_touch": ("治疗之触", "Healing Touch"),
    "mark_wild": ("野性印记", "Mark of the Wild"),
    # Shaman
    "lightning_bolt": ("闪电箭", "Lightning Bolt"),
    "earth_shock": ("大地震击", "Earth Shock"),
    "frost_shock": ("冰霜震击", "Frost Shock"),
    "searing_totem": ("灼热图腾", "Searing Totem"),
    "healing_wave": ("治疗波", "Healing Wave"),
    "rockbiter": ("石化武器", "Rockbiter Weapon"),
    "lightning_shield": ("闪电之盾", "Lightning Shield"),
    # Paladin
    "seal_righteousness": ("正义圣印", "Seal of Righteousness"),
    "judgement": ("审判", "Judgement"),
    "hammer_justice": ("制裁之锤", "Hammer of Justice"),
    "holy_light": ("圣光术", "Holy Light"),
    "divine_protection": ("圣佑术", "Divine Protection"),
    "blessing_might": ("力量祝福", "Blessing of Might"),
    # Shared
    "attack": ("攻击", "Attack"),
}


def _sp(spell_id: str, lang: str) -> str:
    zh, en = _SPELLS[spell_id]
    return zh if lang == "zh" else en


# ------------------------------------------------------------------ Vanilla 1.12.1 vs Classic 1.13+ snippets

_VANILLA_SAFE_ATTACK = (
    "/script for i=1,120 do if IsAttackAction(i) and not IsCurrentAction(i) then UseAction(i) end end"
)
_VANILLA_STOP_ATTACK = (
    "/script for i=1,120 do if IsAttackAction(i) and IsCurrentAction(i) then UseAction(i) end end\n"
    "/script PetFollow()"
)
_CLASSIC_STOP_ATTACK = "/stopattack\n/petfollow"


def _self_cast(spell_name: str, dialect: str) -> str:
    if dialect == "1.12":
        return f'/script CastSpellByName("{spell_name}",1)'
    return f"#showtooltip {spell_name}\n/cast [@player] {spell_name}"


def _safe_attack_cast(spell_name: str, dialect: str, *, include_pet: bool = False) -> str:
    if dialect == "1.12":
        lines = [_VANILLA_SAFE_ATTACK]
        if include_pet:
            lines.append("/script PetAttack()")
        lines.append(f"/cast {spell_name}")
        return "\n".join(lines)
    lines = [f"#showtooltip {spell_name}", "/startattack"]
    if include_pet:
        lines.append("/petattack")
    lines.append(f"/cast {spell_name}")
    return "\n".join(lines)


def _hp_finisher_macro(
    main_spell: str,
    finisher_spell: str,
    threshold_pct: int,
    dialect: str,
    *,
    safe_attack: bool = False,
) -> str:
    if dialect == "1.12":
        lines: list[str] = []
        if safe_attack:
            lines.append(_VANILLA_SAFE_ATTACK)
        ratio = threshold_pct / 100.0
        lines.append(
            f'/script if UnitHealth("target")/math.max(1,UnitHealthMax("target"))<={ratio:.2f} '
            f'then CastSpellByName("{finisher_spell}") else CastSpellByName("{main_spell}") end'
        )
        return "\n".join(lines)
    # Classic 1.13+ does not allow HP-based CastSpellByName in macros -> clean main cast + optional /startattack
    lines = [f"#showtooltip {main_spell}"]
    if safe_attack:
        lines.append("/startattack")
    lines.append(f"/cast {main_spell}")
    return "\n".join(lines)


def _combo_macro(builder: str, finisher: str, min_cp: int, dialect: str) -> str:
    if dialect == "1.12":
        return (
            f"{_VANILLA_SAFE_ATTACK}\n"
            f'/script if GetComboPoints()>={min_cp} then CastSpellByName("{finisher}") '
            f'else CastSpellByName("{builder}") end'
        )
    return f"#showtooltip {builder}\n/startattack\n/cast {builder}"


# ------------------------------------------------------------------ Macro validator & custom designer


def validate_macro(body: str, *, dialect: str = "1.12") -> MacroValidationResult:
    """Validate macro length (<=255 chars), dialect compatibility, and solo-questing safety."""
    text = (body or "").strip()
    errors: list[str] = []
    warnings: list[str] = []
    n = len(text)

    if not text:
        errors.append("宏内容为空")
    if n > MAX_MACRO_CHARS:
        errors.append(f"宏长度 {n} 超过魔兽世界 {MAX_MACRO_CHARS} 字符上限")

    if dialect == "1.12":
        if re.search(r"/cast\s+\[[^\]]+\]", text):
            errors.append("1.12.1 原版客户端不支持 /cast [...] 条件语法，请改用 /script")
        if "/startattack" in text or "/stopattack" in text or "#showtooltip" in text:
            errors.append("1.12.1 原版客户端不支持 /startattack、/stopattack 或 #showtooltip")
        if re.search(r"(^|\n)/use\s+", text):
            errors.append("1.12.1 原版客户端不支持 /use 命令，请改用 UseContainerItem 或直接拖放物品到动作条")
        if "/cast !" in text:
            errors.append("1.12.1 原版客户端不支持 /cast ! 叹号防取消语法")
    else:
        if "CastSpellByName(" in text or "UseAction(" in text:
            errors.append("1.13+ 怀旧服已禁用受保护的 CastSpellByName/UseAction Lua 接口，请改用 /cast")

    # Safety warnings for solo questing
    if re.search(r"^/cast\s+(攻击|Attack)\s*$", text, flags=re.MULTILINE):
        warnings.append("直接 /cast 攻击 连续按键会误关自动攻击，请使用安全普攻宏")
    if any(w in text for w in ("恐惧术", "心灵尖啸", "Fear", "Psychic Scream")):
        warnings.append("宏中包含恐惧类技能，在营地或洞穴内易导致额外引怪")

    return MacroValidationResult(
        valid=not errors,
        char_count=n,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def design_custom_macro(
    *,
    name: str,
    primary_spell: str,
    dialect: str = "1.12",
    safe_auto_attack: bool = False,
    pet_attack: bool = False,
    self_cast: bool = False,
    stop_casting: bool = False,
    finisher_spell: str | None = None,
    finisher_hp_pct: int = 20,
    combo_finisher: str | None = None,
    min_combo_points: int = 4,
) -> tuple[MacroSlot, MacroValidationResult]:
    """Programmatically design and validate a WoW questing macro for 1.12.1 or Classic 1.13+."""
    lines: list[str] = []
    if dialect != "1.12":
        lines.append(f"#showtooltip {primary_spell}")
    if stop_casting:
        lines.append("/script SpellStopCasting()" if dialect == "1.12" else "/stopcasting")

    if self_cast:
        if dialect == "1.12":
            lines.append(f'/script CastSpellByName("{primary_spell}",1)')
        else:
            lines.append(f"/cast [@player] {primary_spell}")
    elif finisher_spell and dialect == "1.12":
        if safe_auto_attack:
            lines.append(_VANILLA_SAFE_ATTACK)
        if pet_attack:
            lines.append("/script PetAttack()")
        ratio = max(5, min(95, int(finisher_hp_pct))) / 100.0
        lines.append(
            f'/script if UnitHealth("target")/math.max(1,UnitHealthMax("target"))<={ratio:.2f} '
            f'then CastSpellByName("{finisher_spell}") else CastSpellByName("{primary_spell}") end'
        )
    elif combo_finisher and dialect == "1.12":
        if safe_auto_attack:
            lines.append(_VANILLA_SAFE_ATTACK)
        lines.append(
            f'/script if GetComboPoints()>={int(min_combo_points)} then CastSpellByName("{combo_finisher}") '
            f'else CastSpellByName("{primary_spell}") end'
        )
    else:
        if safe_auto_attack:
            lines.append(_VANILLA_SAFE_ATTACK if dialect == "1.12" else "/startattack")
        if pet_attack:
            lines.append("/script PetAttack()" if dialect == "1.12" else "/petattack")
        lines.append(f"/cast {primary_spell}")

    body = "\n".join(lines)
    res = validate_macro(body, dialect=dialect)
    slot = MacroSlot(
        key="custom",
        role="core",
        name=name,
        body=body,
        dialect=dialect,
        lang="zh" if any("\u4e00" <= ch <= "\u9fff" for ch in primary_spell) else "en",
        summary=f"自定义宏：{primary_spell}",
    )
    return slot, res


# ------------------------------------------------------------------ Built-in 9-class minimal questing macro kits


def build_class_macro_kit(
    class_name: str,
    *,
    dialect: str = "1.12",
    lang: str = "zh",
) -> ClassMacroKit:
    """Build the standardized 6+2 minimal questing macro kit for any of the 9 Classic classes."""
    cls = (class_name or "warrior").casefold()
    if cls not in CLASSIC_CLASSES:
        cls = "warrior"
    dia = "1.12" if dialect == "1.12" else "classic"
    lg = "zh" if lang == "zh" else "en"
    def sp(sid: str) -> str:
        return _sp(sid, lg)

    stop_slot = MacroSlot(
        "7",
        "stop_attack",
        "停攻收宠",
        _VANILLA_STOP_ATTACK if dia == "1.12" else _CLASSIC_STOP_ATTACK,
        dia,
        lg,
        "立刻停止普攻并召回宠物（用于虚弱抓捕任务与紧急止损）",
    )

    if cls == "warrior":
        opener = MacroSlot(
            "1", "opener", "安全起手",
            f"/cast {sp('charge')}" if dia == "1.12" else f"#showtooltip {sp('charge')}\n/cast {sp('charge')}\n/startattack",
            dia, lg, "空旷落点冲锋接怪并起手攒怒",
        )
        core = MacroSlot(
            "2", "core", "战士一键主攻",
            _hp_finisher_macro(sp("heroic_strike"), sp("execute"), 20, dia, safe_attack=True),
            dia, lg, "防误关普攻 + 20%血以下自动斩杀、平时英勇打击",
        )
        ctrl = MacroSlot(
            "3", "control", "断筋留怪",
            _safe_attack_cast(sp("hamstring"), dia),
            dia, lg, "人形怪残血防逃跑",
        )
        surv = MacroSlot(
            "4", "survival", "保命减伤",
            f"/cast {sp('retaliation')}" if dia == "1.12" else f"#showtooltip {sp('retaliation')}\n/cast {sp('retaliation')}",
            dia, lg, "危急开反击风暴/盾墙",
        )
        buff = MacroSlot(
            "8", "self_buff", "战斗怒吼",
            f"/cast {sp('battle_shout')}" if dia == "1.12" else f"#showtooltip {sp('battle_shout')}\n/cast {sp('battle_shout')}",
            dia, lg, "常驻战斗怒吼增伤",
        )
        notes = "战士只需 1冲锋 + 2主攻(含防关普攻与自动斩杀) + 3断筋 + 5吃肉 + 6绷带，即可轻松应对绝大部分单人任务。"

    elif cls == "hunter":
        opener_body = (
            f"/script PetAttack()\n/cast {sp('hunters_mark')}"
            if dia == "1.12"
            else f"#showtooltip {sp('hunters_mark')}\n/petattack\n/cast {sp('hunters_mark')}\n/cast !{sp('auto_shot')}"
        )
        core_body = (
            f"/script PetAttack()\n/cast {sp('auto_shot')}\n/cast {sp('arcane_shot')}"
            if dia == "1.12"
            else f"#showtooltip {sp('arcane_shot')}\n/petattack\n/cast !{sp('auto_shot')}\n/cast {sp('arcane_shot')}"
        )
        ctrl_body = (
            f"/cast {sp('concussive_shot')}\n/cast {sp('wing_clip')}"
            if dia == "1.12"
            else f"#showtooltip {sp('concussive_shot')}\n/cast {sp('concussive_shot')}\n/cast {sp('wing_clip')}"
        )
        opener = MacroSlot("1", "opener", "猎人印记开怪", opener_body, dia, lg, "宠物先上拉仇恨 + 上猎人印记")
        core = MacroSlot("2", "core", "猎人一键射击", core_body, dia, lg, "宠物攻击 + 稳定自动射击与奥术射击")
        ctrl = MacroSlot("3", "control", "减速风筝", ctrl_body, dia, lg, "远距震荡射击、近身摔绊拉开盲区")
        surv = MacroSlot(
            "4", "survival", "治疗宠物",
            f"/cast {sp('mend_pet')}" if dia == "1.12" else f"#showtooltip {sp('mend_pet')}\n/cast {sp('mend_pet')}",
            dia, lg, "保持宠物血线，野外零停机",
        )
        buff = MacroSlot(
            "8", "self_buff", "雄鹰守护",
            f"/cast {sp('aspect_hawk')}" if dia == "1.12" else f"#showtooltip {sp('aspect_hawk')}\n/cast {sp('aspect_hawk')}",
            dia, lg, "常驻雄鹰守护增伤",
        )
        notes = "猎人核心是 1印记派宠 + 2一键射击 + 3减速 + 4治疗宠物，宠物顶住后几乎不掉血。"

    elif cls == "mage":
        opener = MacroSlot(
            "1", "opener", "寒冰箭开怪",
            f"/cast {sp('frostbolt')}" if dia == "1.12" else f"#showtooltip {sp('frostbolt')}\n/cast {sp('frostbolt')}",
            dia, lg, "最远距离寒冰箭起手减速",
        )
        core = MacroSlot(
            "2", "core", "法师一键输出",
            _hp_finisher_macro(sp("frostbolt"), sp("fire_blast"), 22, dia, safe_attack=False),
            dia, lg, "常规读寒冰箭，22%残血自动火焰冲击瞬发收尾",
        )
        ctrl = MacroSlot(
            "3", "control", "冰环控场",
            f"/script SpellStopCasting()\n/cast {sp('frost_nova')}" if dia == "1.12" else f"#showtooltip {sp('frost_nova')}\n/stopcasting\n/cast {sp('frost_nova')}",
            dia, lg, "打断当前读条立刻冰霜新星定身后撤",
        )
        surv = MacroSlot(
            "4", "survival", "闪现脱身",
            f"/script SpellStopCasting()\n/cast {sp('blink')}" if dia == "1.12" else f"#showtooltip {sp('blink')}\n/stopcasting\n/cast {sp('blink')}",
            dia, lg, "解昏迷并瞬间拉开安全距离",
        )
        buff = MacroSlot("8", "self_buff", "奥术智慧", _self_cast(sp("arcane_intellect"), dia), dia, lg, "给自己补奥术智慧")
        notes = "法师日常做任务核心只需 2寒冰箭/火冲 + 3冰环 + 4闪现 + 6造水回蓝。"

    elif cls == "rogue":
        opener = MacroSlot(
            "1", "opener", "潜行起手",
            f"/cast {sp('stealth')}" if dia == "1.12" else f"#showtooltip {sp('stealth')}\n/cast !{sp('stealth')}",
            dia, lg, "进入潜行接近目标",
        )
        core = MacroSlot(
            "2", "core", "盗贼一键攒星剔骨",
            _combo_macro(sp("sinister_strike"), sp("eviscerate"), 4, dia),
            dia, lg, "防误关普攻 + 邪恶攻击攒星，4星自动剔骨终结",
        )
        ctrl = MacroSlot("3", "control", "脚踢打断", _safe_attack_cast(sp("kick"), dia), dia, lg, "低能耗打断施法怪读条")
        surv = MacroSlot(
            "4", "survival", "闪避保命",
            f"/cast {sp('evasion')}" if dia == "1.12" else f"#showtooltip {sp('evasion')}\n/cast {sp('evasion')}",
            dia, lg, "危急/多怪开启闪避减伤",
        )
        buff = MacroSlot("8", "self_buff", "切割加速", _safe_attack_cast(sp("slice_and_dice"), dia), dia, lg, "有星时开启切割提速")
        notes = "盗贼 1.12.1 用 2号一键宏自动判定连击点释放剔骨，日常打怪基本按 2 和 3 即可。"

    elif cls == "priest":
        opener = MacroSlot(
            "1", "opener", "盾+痛起手",
            f"{_self_cast(sp('pw_shield'), dia)}\n/cast {sp('sw_pain')}" if dia == "1.12" else f"#showtooltip {sp('sw_pain')}\n/cast {sp('sw_pain')}",
            dia, lg, "先给自己套盾再上暗言术：痛安全开怪",
        )
        core_body = (
            f'/script if not IsAutoRepeatAction(2) then CastSpellByName("{sp("shoot")}") end'
            if dia == "1.12"
            else f"#showtooltip {sp('shoot')}\n/cast !{sp('shoot')}"
        )
        core = MacroSlot("2", "core", "防取消魔杖射击", core_body, dia, lg, "挂上痛后用魔杖零耗蓝稳健收尾（连按不取消）")
        ctrl = MacroSlot(
            "3", "control", "心灵震爆",
            f"/cast {sp('mind_blast')}" if dia == "1.12" else f"#showtooltip {sp('mind_blast')}\n/cast {sp('mind_blast')}",
            dia, lg, "爆发补伤与收尾",
        )
        surv = MacroSlot("4", "survival", "自我治疗", _self_cast(sp("heal"), dia), dia, lg, "不切目标直接给自己读治疗术")
        buff = MacroSlot("8", "self_buff", "真言术：韧", _self_cast(sp("pw_fortitude"), dia), dia, lg, "给自己补耐力增益")
        notes = "牧师经典练级法：1套盾上痛 → 3心灵震爆 → 2魔杖平射到死，精神回蓝几乎不用坐地喝水。"

    elif cls == "warlock":
        opener_body = (
            f"/script PetAttack()\n/cast {sp('corruption')}"
            if dia == "1.12"
            else f"#showtooltip {sp('corruption')}\n/petattack\n/cast {sp('corruption')}"
        )
        core = MacroSlot(
            "2", "core", "术士一键吸血吸魂",
            _hp_finisher_macro(sp("drain_life"), sp("drain_soul"), 20, dia, safe_attack=False),
            dia, lg, "常规吸取生命续航，20%残血自动吸取灵魂补碎片",
        )
        opener = MacroSlot("1", "opener", "虚空顶怪+腐蚀", opener_body, dia, lg, "虚空行者先嘲讽 + 挂腐蚀术")
        ctrl = MacroSlot(
            "3", "control", "暗影箭补伤",
            f"/cast {sp('shadow_bolt')}" if dia == "1.12" else f"#showtooltip {sp('shadow_bolt')}\n/cast {sp('shadow_bolt')}",
            dia, lg, "远程暗影箭爆发",
        )
        surv = MacroSlot(
            "4", "survival", "生命分流换蓝",
            f"/cast {sp('life_tap')}" if dia == "1.12" else f"#showtooltip {sp('life_tap')}\n/cast {sp('life_tap')}",
            dia, lg, "高血低蓝时生命分流保持永动",
        )
        buff = MacroSlot("8", "self_buff", "恶魔皮肤", _self_cast(sp("demon_skin"), dia), dia, lg, "常驻护甲与回血增益")
        notes = "术士用 1虚空+腐蚀 + 2吸生命/自动吸魂 + 4生命分流，野外真正实现永动零喝水。"

    elif cls == "druid":
        opener = MacroSlot(
            "1", "opener", "月火拉怪",
            f"/cast {sp('moonfire')}" if dia == "1.12" else f"#showtooltip {sp('moonfire')}\n/cast {sp('moonfire')}",
            dia, lg, "瞬发月火术安全拉单怪",
        )
        core = MacroSlot(
            "2", "core", "猫德一键爪击撕咬",
            _combo_macro(sp("claw"), sp("ferocious_bite"), 4, dia),
            dia, lg, "防误关普攻 + 爪击攒星、4星自动凶猛撕咬",
        )
        ctrl = MacroSlot(
            "3", "control", "纠缠根须",
            f"/cast {sp('entangling_roots')}" if dia == "1.12" else f"#showtooltip {sp('entangling_roots')}\n/cast {sp('entangling_roots')}",
            dia, lg, "室外多怪定身控场",
        )
        surv = MacroSlot("4", "survival", "自我愈合", _self_cast(sp("regrowth"), dia), dia, lg, "危机直接对自己施放愈合抬血")
        buff = MacroSlot("8", "self_buff", "野性印记", _self_cast(sp("mark_wild"), dia), dia, lg, "常驻全属性野性印记")
        notes = "德鲁伊 20 级后猎豹形态按 2 号一键宏就能流畅清怪，打完直接人形态按 4 自奶。"

    elif cls == "shaman":
        opener = MacroSlot(
            "1", "opener", "闪电箭开怪",
            f"/cast {sp('lightning_bolt')}" if dia == "1.12" else f"#showtooltip {sp('lightning_bolt')}\n/cast {sp('lightning_bolt')}",
            dia, lg, "远距闪电箭把怪拉回空地",
        )
        core = MacroSlot("2", "core", "萨满主攻+震击", _safe_attack_cast(sp("earth_shock"), dia), dia, lg, "防误关普攻 + 大地震击打断/收尾")
        ctrl = MacroSlot("3", "control", "冰霜震击留怪", _safe_attack_cast(sp("frost_shock"), dia), dia, lg, "减速防逃跑或风筝")
        surv = MacroSlot("4", "survival", "自我治疗波", _self_cast(sp("healing_wave"), dia), dia, lg, "不切目标直接对自己读治疗波")
        buff = MacroSlot("8", "self_buff", "闪电之盾", _self_cast(sp("lightning_shield"), dia), dia, lg, "常驻闪电之盾反伤")
        notes = "萨满保持武器石化/风怒与闪电之盾，开怪 1闪电箭 → 2普攻+大地震击 → 残血 3冰震，简单稳健。"

    else:  # paladin
        opener = MacroSlot("1", "opener", "正义圣印起手", _safe_attack_cast(sp("seal_righteousness"), dia), dia, lg, "开启普攻并挂正义圣印")
        core = MacroSlot("2", "core", "圣骑士审判循环", _safe_attack_cast(sp("judgement"), dia), dia, lg, "防误关普攻 + 冷却好了就释放审判")
        ctrl = MacroSlot("3", "control", "制裁之锤", _safe_attack_cast(sp("hammer_justice"), dia), dia, lg, "眩晕打断施法或留住逃跑怪")
        surv = MacroSlot("4", "survival", "自我圣光术", _self_cast(sp("holy_light"), dia), dia, lg, "不切目标直接给自己读圣光术")
        buff = MacroSlot("8", "self_buff", "力量祝福", _self_cast(sp("blessing_might"), dia), dia, lg, "给自己补力量祝福")
        notes = "圣骑士日常任务只需 1圣印 + 2审判 + 3制裁 + 4自我圣光，全程极低死亡率。"

    food_kw = "肉" if lg == "zh" else "Meat"
    drink_kw = ("绷带" if cls in ("warrior", "rogue") else "水") if lg == "zh" else ("Bandage" if cls in ("warrior", "rogue") else "Water")
    if dia == "1.12":
        rec_hp_body = f'/script for b=0,4 do for s=1,16 do local l=GetContainerItemLink(b,s) if l and strfind(l,"{food_kw}") then UseContainerItem(b,s) return end end end'
        rec_mp_body = f'/script for b=0,4 do for s=1,16 do local l=GetContainerItemLink(b,s) if l and strfind(l,"{drink_kw}") then UseContainerItem(b,s) return end end end'
    else:
        rec_hp_body = f"/use {food_kw}"
        rec_mp_body = f"/use {drink_kw}"
    recover_hp = MacroSlot("5", "recover_hp", "食物恢复", rec_hp_body, dia, lg, "自动食用背包食物（或直接拖食物图标到 5 号位）")
    recover_mana = MacroSlot("6", "recover_mana", "饮水/绷带", rec_mp_body, dia, lg, "法系喝水、战士/盗贼用绷带（或直接拖到 6 号位）")

    return ClassMacroKit(
        class_name=cls,
        dialect=dia,
        lang=lg,
        slots=(opener, core, ctrl, surv, recover_hp, recover_mana, stop_slot, buff),
        notes=notes,
    )


def format_macro_guide(class_name: str, *, dialect: str = "1.12", lang: str = "zh") -> str:
    """Render a copy-paste-ready in-game `/macro` setup guide for the user."""
    kit = build_class_macro_kit(class_name, dialect=dialect, lang=lang)
    lines = [
        f"# 魔兽世界 ({kit.dialect}) 精简任务宏方案 — {kit.class_name}",
        "",
        f"说明：{kit.notes}",
        "进入游戏输入 `/macro` 新建宏，将下列宏拖放到对应动作条键位 `1~8` 即可配合 `--strategy macro_compact` 运行。",
        "",
    ]
    for slot in kit.slots:
        val = validate_macro(slot.body, dialect=kit.dialect)
        lines.append(f"## 键位 [{slot.key}] {slot.name}（{slot.role}，{val.char_count}/255 字符）")
        lines.append(f"- 用途：{slot.summary}")
        lines.append("```text")
        lines.append(slot.body)
        lines.append("```")
        lines.append("")
    return "\n".join(lines)
