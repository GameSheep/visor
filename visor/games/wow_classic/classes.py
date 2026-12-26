"""Classic 1.12 all-9-class trainer directory, spell training priorities, and class quests.

Helps the agent:
- Route each of the 9 Classic classes to the right faction-specific Class Trainer NPC
- Prioritize which spells to train when gold is limited (protecting Level 40 mount savings!)
- Track mandatory class quests (stances, hunter pet, warlock demons, druid forms, shaman totems, paladin mount)
"""

from __future__ import annotations

from dataclasses import dataclass

from .combat import CLASSIC_CLASSES

LEVEL_40_MOUNT_RESERVE_COPPER = 900_000  # 90g (with Honored 10% discount from 100g)
_FACTION_CLASSES: dict[str, frozenset[str]] = {
    "alliance": frozenset(
        {"warrior", "hunter", "mage", "rogue", "priest", "warlock", "druid", "paladin"}
    ),
    "horde": frozenset(
        {"warrior", "hunter", "mage", "rogue", "priest", "warlock", "druid", "shaman"}
    ),
}


@dataclass(frozen=True)
class SpellPriorityEntry:
    """One trainable spell with leveling priority so gold is spent wisely."""

    spell_id: str
    name_zh: str
    name_en: str
    min_level: int
    priority: str  # essential | useful | skip_save_mount
    cost_copper_est: int
    reason: str


@dataclass(frozen=True)
class ClassTrainerInfo:
    """One Classic 1.12 class trainer NPC anchored to a zone & hub tier."""

    class_name: str
    faction: str  # alliance | horde
    npc_zh: str
    npc_en: str
    zone_zh: str
    zone_en: str
    hub_id: str
    tier: str  # starter | town | capital


@dataclass(frozen=True)
class ClassQuestMilestone:
    """Mandatory/high-value class quest milestone in Classic 1.12."""

    class_name: str
    min_level: int
    quest_zh: str
    quest_en: str
    reward_ability: str
    faction: str = "both"  # both | alliance | horde


@dataclass(frozen=True)
class TrainingRecommendation:
    """Prioritized shopping list for one visit to a class trainer."""

    class_name: str
    level: int
    train_now: tuple[SpellPriorityEntry, ...]
    defer_for_mount: tuple[SpellPriorityEntry, ...]
    estimated_cost_copper: int
    reserve_kept_copper: int
    pending_class_quests: tuple[ClassQuestMilestone, ...]


# ------------------------------------------------------------------ Spell training priorities (all 9 classes)

CLASS_SPELL_PRIORITIES: dict[str, tuple[SpellPriorityEntry, ...]] = {
    "warrior": (
        SpellPriorityEntry("battle_shout", "战斗怒吼", "Battle Shout", 1, "essential", 100, "常驻攻强增益，显著提高普攻与攒怒速度"),
        SpellPriorityEntry("charge", "冲锋", "Charge", 4, "essential", 100, "快速接敌并直接提供起手怒气"),
        SpellPriorityEntry("rend", "撕裂", "Rend", 4, "essential", 100, "低级阶段极高怒气伤害比"),
        SpellPriorityEntry("hamstring", "断筋", "Hamstring", 8, "essential", 200, "阻止人形怪残血逃跑引到营地"),
        SpellPriorityEntry("heroic_strike", "英勇打击", "Heroic Strike", 1, "essential", 100, "稳定泄怒与主力近战伤害"),
        SpellPriorityEntry("overpower", "压制", "Overpower", 12, "essential", 900, "目标闪避后极低耗怒高爆发"),
        SpellPriorityEntry("sunder_armor", "破甲攻击", "Sunder Armor", 10, "useful", 800, "对高护甲目标显著提高物理输出"),
        SpellPriorityEntry("shield_bash", "盾击", "Shield Bash", 12, "useful", 900, "打断施法怪读条（需持盾）"),
        SpellPriorityEntry("execute", "斩杀", "Execute", 24, "essential", 4500, "20% 血量以下快速收尾"),
        SpellPriorityEntry("whirlwind", "旋风斩", "Whirlwind", 36, "essential", 12000, "狂暴姿态主力爆发技能"),
        SpellPriorityEntry("thunder_clap", "雷霆一击", "Thunder Clap", 6, "skip_save_mount", 1000, "单人野外容易打破控制或额外引怪，可省钱"),
        SpellPriorityEntry("slam", "猛击", "Slam", 30, "skip_save_mount", 8000, "重置普攻条，单人练级性价比低"),
    ),
    "hunter": (
        SpellPriorityEntry("serpent_sting", "毒蛇钉刺", "Serpent Sting", 4, "essential", 100, "核心远程持续伤害"),
        SpellPriorityEntry("arcane_shot", "奥术射击", "Arcane Shot", 6, "essential", 200, "瞬发远程补伤与拉怪"),
        SpellPriorityEntry("hunters_mark", "猎人印记", "Hunter's Mark", 6, "essential", 200, "提升远程攻强并标记目标"),
        SpellPriorityEntry("concussive_shot", "震荡射击", "Concussive Shot", 8, "essential", 300, "风筝与防止目标逃跑的核心减速"),
        SpellPriorityEntry("aspect_of_the_hawk", "雄鹰守护", "Aspect of the Hawk", 10, "essential", 600, "常驻远程攻强加成"),
        SpellPriorityEntry("mend_pet", "治疗宠物", "Mend Pet", 12, "essential", 900, "保持宠物血线，野外零停机核心"),
        SpellPriorityEntry("wing_clip", "摔绊", "Wing Clip", 12, "essential", 900, "被近身时减速拉开盲区"),
        SpellPriorityEntry("multi_shot", "多重射击", "Multi-Shot", 18, "essential", 2000, "高伤害技能，注意避开未参战怪"),
        SpellPriorityEntry("aspect_of_the_cheetah", "猎豹守护", "Aspect of the Cheetah", 20, "essential", 3000, "野外跑图提速 30%，练级神技"),
        SpellPriorityEntry("feign_death", "假死", "Feign Death", 30, "essential", 7000, "失控多怪时的终极脱战保命"),
        SpellPriorityEntry("eyes_of_the_beast", "野兽之眼", "Eyes of the Beast", 14, "skip_save_mount", 1500, "常规练级非必需，可留金买马"),
        SpellPriorityEntry("track_mechanicals", "追踪机械", "Track Mechanicals", 24, "skip_save_mount", 4000, "低频追踪，可跳过"),
    ),
    "mage": (
        SpellPriorityEntry("frostbolt", "寒冰箭", "Frostbolt", 4, "essential", 100, "主力输出兼减速，大幅降低受伤"),
        SpellPriorityEntry("arcane_intellect", "奥术智慧", "Arcane Intellect", 1, "essential", 100, "常驻智力与法力上限提升"),
        SpellPriorityEntry("conjure_water", "造水术", "Conjure Water", 4, "essential", 100, "无限免费回蓝，节省大量补给开销"),
        SpellPriorityEntry("conjure_food", "造食术", "Conjure Food", 6, "essential", 200, "免费回血食物"),
        SpellPriorityEntry("fire_blast", "火焰冲击", "Fire Blast", 6, "essential", 200, "残血瞬发收尾防逃跑"),
        SpellPriorityEntry("polymorph", "变形术", "Polymorph", 8, "essential", 300, "多怪进战时最稳的单体控制"),
        SpellPriorityEntry("frost_nova", "冰霜新星", "Frost Nova", 10, "essential", 600, "近身定身后拉开施法距离"),
        SpellPriorityEntry("blink", "闪现术", "Blink", 20, "essential", 3000, "解昏迷、赶路与瞬间拉开距离"),
        SpellPriorityEntry("evocation", "唤醒", "Evocation", 20, "essential", 3000, "极速回蓝减少坐地喝水"),
        SpellPriorityEntry("counterspell", "法术反制", "Counterspell", 24, "useful", 4500, "打断施法怪并迫使其近身"),
        SpellPriorityEntry("amplify_magic", "魔法增效", "Amplify Magic", 18, "skip_save_mount", 2000, "单人练级收益极低，可跳过"),
        SpellPriorityEntry("dampen_magic", "魔法抑制", "Dampen Magic", 12, "skip_save_mount", 900, "可延后至满级再学"),
    ),
    "rogue": (
        SpellPriorityEntry("sinister_strike", "邪恶攻击", "Sinister Strike", 1, "essential", 100, "主力攒星技能"),
        SpellPriorityEntry("eviscerate", "剔骨", "Eviscerate", 1, "essential", 100, "主力终结爆发技能"),
        SpellPriorityEntry("stealth", "潜行", "Stealth", 1, "essential", 100, "安全侦察与起手控制"),
        SpellPriorityEntry("gouge", "凿击", "Gouge", 6, "essential", 200, "打断施法或控制目标配合绷带回血"),
        SpellPriorityEntry("evasion", "闪避", "Evasion", 8, "essential", 300, "多怪或精英战关键保命"),
        SpellPriorityEntry("slice_and_dice", "切割", "Slice and Dice", 10, "essential", 600, "提升攻速，单人持续输出最高收益"),
        SpellPriorityEntry("sprint", "疾跑", "Sprint", 10, "essential", 600, "紧急脱战与跑图提速"),
        SpellPriorityEntry("kick", "脚踢", "Kick", 12, "essential", 900, "低耗能稳定打断施法怪"),
        SpellPriorityEntry("vanish", "消失", "Vanish", 22, "essential", 3500, "危险多怪立刻脱战保命"),
        SpellPriorityEntry("distract", "扰乱", "Distract", 22, "skip_save_mount", 3500, "非必需，攒马阶段可延后"),
        SpellPriorityEntry("detect_traps", "侦测陷阱", "Detect Traps", 24, "skip_save_mount", 4000, "单人野外几乎无用"),
    ),
    "priest": (
        SpellPriorityEntry("pw_fortitude", "真言术：韧", "Power Word: Fortitude", 1, "essential", 100, "常驻耐力与生命上限提升"),
        SpellPriorityEntry("sw_pain", "暗言术：痛", "Shadow Word: Pain", 4, "essential", 100, "高效率暗影持续伤害，配合魔杖省蓝"),
        SpellPriorityEntry("pw_shield", "真言术：盾", "Power Word: Shield", 6, "essential", 200, "吸收伤害并防止施法推条"),
        SpellPriorityEntry("renew", "恢复", "Renew", 8, "essential", 300, "移动中持续回血"),
        SpellPriorityEntry("mind_blast", "心灵震爆", "Mind Blast", 10, "essential", 600, "高爆发开怪法术"),
        SpellPriorityEntry("psychic_scream", "心灵尖啸", "Psychic Scream", 14, "useful", 1200, "空旷区域紧急控场（营地慎用）"),
        SpellPriorityEntry("heal", "治疗术", "Heal", 16, "essential", 1600, "高性价比主力回血"),
        SpellPriorityEntry("mind_vision", "心灵视界", "Mind Vision", 22, "skip_save_mount", 3500, "练级无直接战斗收益，跳过省钱"),
        SpellPriorityEntry("fade", "渐隐术", "Fade", 8, "skip_save_mount", 300, "单人无队友可转仇恨，可延后"),
    ),
    "warlock": (
        SpellPriorityEntry("corruption", "腐蚀术", "Corruption", 4, "essential", 100, "核心持续伤害"),
        SpellPriorityEntry("life_tap", "生命分流", "Life Tap", 6, "essential", 200, "血换蓝永动机，极大降低喝水频率"),
        SpellPriorityEntry("curse_of_agony", "痛苦诅咒", "Curse of Agony", 8, "essential", 300, "稳定低耗持续伤害"),
        SpellPriorityEntry("fear", "恐惧术", "Fear", 8, "essential", 300, "空旷地控场与反杀精英（营地慎用）"),
        SpellPriorityEntry("drain_soul", "吸取灵魂", "Drain Soul", 10, "essential", 600, "补灵魂碎片（一级即可满足补碎片）"),
        SpellPriorityEntry("drain_life", "吸取生命", "Drain Life", 14, "essential", 1200, "边打边回血，配合生命分流零停机"),
        SpellPriorityEntry("shadow_bolt", "暗影箭", "Shadow Bolt", 1, "useful", 100, "开怪与触发暗影冥思时补爆发"),
        SpellPriorityEntry("detect_invisibility", "侦测隐形", "Detect Lesser Invisibility", 26, "skip_save_mount", 5000, "单人练级极少需要，可省钱"),
        SpellPriorityEntry("curse_of_weakness", "虚弱诅咒", "Curse of Weakness", 4, "skip_save_mount", 500, "不如痛苦诅咒效率高"),
    ),
    "druid": (
        SpellPriorityEntry("mark_of_the_wild", "野性印记", "Mark of the Wild", 1, "essential", 100, "全属性与护甲常驻增益"),
        SpellPriorityEntry("moonfire", "月火术", "Moonfire", 4, "essential", 100, "瞬发开怪拉怪与补刀"),
        SpellPriorityEntry("thorns", "荆棘术", "Thorns", 6, "essential", 200, "近战形态反伤，免费提速"),
        SpellPriorityEntry("entangling_roots", "纠缠根须", "Entangling Roots", 8, "essential", 300, "室外定身控制与保命"),
        SpellPriorityEntry("regrowth", "愈合", "Regrowth", 12, "essential", 900, "变人形快速抬血再切形态"),
        SpellPriorityEntry("cat_form", "猎豹形态", "Cat Form", 20, "essential", 3000, "20 级起主力高效零喝水输出形态"),
        SpellPriorityEntry("claw", "爪击", "Claw", 20, "essential", 3000, "猎豹形态主力攒星技能"),
        SpellPriorityEntry("ferocious_bite", "凶猛撕咬", "Ferocious Bite", 32, "essential", 9000, "猎豹形态主力终结爆发"),
        SpellPriorityEntry("travel_form", "旅行形态", "Travel Form", 30, "essential", 7000, "30 级提前获得 40% 野外跑图加速"),
        SpellPriorityEntry("soothe_animal", "安抚动物", "Soothe Animal", 22, "skip_save_mount", 3500, "单人极少用到，可跳过"),
    ),
    "shaman": (
        SpellPriorityEntry("rockbiter_weapon", "石化武器", "Rockbiter Weapon", 1, "essential", 100, "前期最稳定的近战攻强附魔"),
        SpellPriorityEntry("earth_shock", "大地震击", "Earth Shock", 4, "essential", 100, "瞬发打断施法与收尾"),
        SpellPriorityEntry("searing_totem", "灼热图腾", "Searing Totem", 10, "essential", 600, "低耗蓝持续自动补伤"),
        SpellPriorityEntry("lightning_shield", "闪电之盾", "Lightning Shield", 8, "essential", 300, "近战挨打自动反伤，极高蓝伤比"),
        SpellPriorityEntry("frost_shock", "冰霜震击", "Frost Shock", 20, "essential", 3000, "防逃跑与风筝减速"),
        SpellPriorityEntry("ghost_wolf", "幽魂之狼", "Ghost Wolf", 20, "essential", 3000, "20 级即享 40% 野外跑图提速"),
        SpellPriorityEntry("windfury_weapon", "风怒武器", "Windfury Weapon", 30, "essential", 7000, "增强萨满中后期主力爆发附魔"),
        SpellPriorityEntry("healing_wave", "治疗波", "Healing Wave", 1, "essential", 100, "高效率自保回血"),
        SpellPriorityEntry("far_sight", "视界术", "Far Sight", 26, "skip_save_mount", 5000, "纯侦察技能，练级可跳过"),
        SpellPriorityEntry("sentry_totem", "岗哨图腾", "Sentry Totem", 34, "skip_save_mount", 9000, "野外单人无用"),
    ),
    "paladin": (
        SpellPriorityEntry("seal_of_righteousness", "正义圣印", "Seal of Righteousness", 1, "essential", 100, "核心近战附加神圣伤害"),
        SpellPriorityEntry("judgement", "审判", "Judgement", 4, "essential", 100, "释放圣印造成瞬发爆发"),
        SpellPriorityEntry("blessing_of_might", "力量祝福", "Blessing of Might", 4, "essential", 100, "常驻攻强增益"),
        SpellPriorityEntry("divine_protection", "圣佑术", "Divine Protection", 6, "essential", 200, "无敌抬血核心保命"),
        SpellPriorityEntry("hammer_of_justice", "制裁之锤", "Hammer of Justice", 8, "essential", 300, "稳定眩晕打断或防逃跑"),
        SpellPriorityEntry("retribution_aura", "惩罚光环", "Retribution Aura", 16, "essential", 1600, "挨打反伤加速单人清怪"),
        SpellPriorityEntry("holy_light", "圣光术", "Holy Light", 1, "essential", 100, "主力战斗/战后治疗"),
        SpellPriorityEntry("blessing_of_wisdom", "智慧祝福", "Blessing of Wisdom", 14, "useful", 1200, "长续航回蓝祝福"),
        SpellPriorityEntry("divine_shield", "圣盾术", "Divine Shield", 34, "essential", 10000, "终极无敌保命或无敌炉石"),
        SpellPriorityEntry("sense_undead", "感知亡灵", "Sense Undead", 20, "skip_save_mount", 3000, "可省钱跳过"),
        SpellPriorityEntry("turn_undead", "超度亡灵", "Turn Undead", 24, "skip_save_mount", 4500, "恐惧易引怪，非必需"),
    ),
}


# ------------------------------------------------------------------ Faction & class trainers (all 9 classes)

CLASS_TRAINERS: tuple[ClassTrainerInfo, ...] = (
    # Alliance — Starter & Town & Capital
    ClassTrainerInfo("warrior", "alliance", "莱尼·拜尔斯", "Llane Beshere", "北郡山谷", "Northshire Valley", "northshire", "starter"),
    ClassTrainerInfo("warrior", "alliance", "里瑞亚·杜拉克", "Lyria Du Lac", "闪金镇", "Elwynn Forest", "goldshire", "town"),
    ClassTrainerInfo("warrior", "alliance", "吴平/安德尔·洛曼", "Ander Germaine", "暴风城", "Stormwind City", "stormwind", "capital"),
    ClassTrainerInfo("paladin", "alliance", "萨缪尔森修士", "Brother Sammuel", "北郡山谷", "Northshire Valley", "northshire", "starter"),
    ClassTrainerInfo("paladin", "alliance", "威尔海姆修士", "Brother Wilhelm", "闪金镇", "Elwynn Forest", "goldshire", "town"),
    ClassTrainerInfo("paladin", "alliance", "达索瑞安·拉尔", "Duthorian Rall", "暴风城", "Stormwind City", "stormwind", "capital"),
    ClassTrainerInfo("mage", "alliance", "凯尔登·布雷门", "Khelden Bremen", "北郡山谷", "Northshire Valley", "northshire", "starter"),
    ClassTrainerInfo("mage", "alliance", "扎尔迪玛·维夫希尔特", "Zaldimar Wefhellt", "闪金镇", "Elwynn Forest", "goldshire", "town"),
    ClassTrainerInfo("mage", "alliance", "拉瑞安娜", "Larimaine Purdue", "暴风城", "Stormwind City", "stormwind", "capital"),
    ClassTrainerInfo("priest", "alliance", "女牧师安妮塔", "Priestess Anetta", "北郡山谷", "Northshire Valley", "northshire", "starter"),
    ClassTrainerInfo("priest", "alliance", "女牧师洁塞塔", "Priestess Josetta", "闪金镇", "Elwynn Forest", "goldshire", "town"),
    ClassTrainerInfo("priest", "alliance", "大主教本尼迪塔斯", "Brother Joshua", "暴风城", "Stormwind City", "stormwind", "capital"),
    ClassTrainerInfo("rogue", "alliance", "乔里尔·波茨", "Jorik Kerridan", "北郡山谷", "Northshire Valley", "northshire", "starter"),
    ClassTrainerInfo("rogue", "alliance", "科瑞恩·塞尔留斯", "Keryn Sylvius", "闪金镇", "Elwynn Forest", "goldshire", "town"),
    ClassTrainerInfo("rogue", "alliance", "马迪亚斯·肖尔", "Osborne the Night Man", "暴风城", "Stormwind City", "stormwind", "capital"),
    ClassTrainerInfo("warlock", "alliance", "德鲁斯·拉扎克", "Drusilla La Salle", "北郡山谷", "Northshire Valley", "northshire", "starter"),
    ClassTrainerInfo("warlock", "alliance", "玛克西米利安·克洛文", "Maximillian Crowe", "闪金镇", "Elwynn Forest", "goldshire", "town"),
    ClassTrainerInfo("warlock", "alliance", "乌苏拉·德林", "Ursula Deline", "暴风城", "Stormwind City", "stormwind", "capital"),
    ClassTrainerInfo("hunter", "alliance", "萨尔戈", "Thorgas Grimson", "寒脊山谷", "Dun Morogh", "kharanos", "town"),
    ClassTrainerInfo("hunter", "alliance", "艾尼娅·夜风", "Ayanna Everstride", "泰达希尔", "Teldrassil", "darnassus", "capital"),
    ClassTrainerInfo("hunter", "alliance", "达尔纳斯", "Dargh Trueaim", "铁炉堡", "Ironforge", "ironforge", "capital"),
    ClassTrainerInfo("druid", "alliance", "玛丹·夜风", "Mardant Strongoak", "幽影谷", "Teldrassil", "dolanaar", "town"),
    ClassTrainerInfo("druid", "alliance", "玛斯雷·驭熊者", "Mathrengyl Bearwalker", "达纳苏斯", "Darnassus", "darnassus", "capital"),
    # Horde — Starter & Town & Capital
    ClassTrainerInfo("warrior", "horde", "弗朗克", "Frang", "试炼谷", "Durotar", "valley_of_trials", "starter"),
    ClassTrainerInfo("warrior", "horde", "塔肖", "Tarshaw Jaggedscar", "剃刀岭", "Durotar", "razor_hill", "town"),
    ClassTrainerInfo("warrior", "horde", "索瑞克", "Sorek", "奥格瑞玛", "Orgrimmar", "orgrimmar", "capital"),
    ClassTrainerInfo("hunter", "horde", "詹尚", "Jen'shan", "试炼谷", "Durotar", "valley_of_trials", "starter"),
    ClassTrainerInfo("hunter", "horde", "索塔尔", "Thotar", "剃刀岭", "Durotar", "razor_hill", "town"),
    ClassTrainerInfo("hunter", "horde", "奥尔曼", "Ormak Grimshot", "奥格瑞玛", "Orgrimmar", "orgrimmar", "capital"),
    ClassTrainerInfo("shaman", "horde", "希克瓦", "Shikrik", "试炼谷", "Durotar", "valley_of_trials", "starter"),
    ClassTrainerInfo("shaman", "horde", "斯瓦特", "Swart", "剃刀岭", "Durotar", "razor_hill", "town"),
    ClassTrainerInfo("shaman", "horde", "卡德里斯", "Kardris Dreamseeker", "奥格瑞玛", "Orgrimmar", "orgrimmar", "capital"),
    ClassTrainerInfo("rogue", "horde", "鲁瓦格", "Rwag", "试炼谷", "Durotar", "valley_of_trials", "starter"),
    ClassTrainerInfo("rogue", "horde", "卡普拉克", "Kaplak", "剃刀岭", "Durotar", "razor_hill", "town"),
    ClassTrainerInfo("rogue", "horde", "申苏尔", "Shenthul", "奥格瑞玛", "Orgrimmar", "orgrimmar", "capital"),
    ClassTrainerInfo("warlock", "horde", "纳萨尔", "Nartok", "试炼谷", "Durotar", "valley_of_trials", "starter"),
    ClassTrainerInfo("warlock", "horde", "杜格鲁·血怒", "Dhugru Gorelust", "剃刀岭", "Durotar", "razor_hill", "town"),
    ClassTrainerInfo("warlock", "horde", "米尔科特", "Mirket", "奥格瑞玛", "Orgrimmar", "orgrimmar", "capital"),
    ClassTrainerInfo("mage", "horde", "麦安", "Mai'ah", "剃刀岭", "Durotar", "razor_hill", "town"),
    ClassTrainerInfo("mage", "horde", "伊拉·暗影行者", "Uthel'nay", "奥格瑞玛", "Orgrimmar", "orgrimmar", "capital"),
    ClassTrainerInfo("mage", "horde", "安娜斯塔西娅·哈特威尔", "Anastasia Hartwell", "幽暗城", "Undercity", "undercity", "capital"),
    ClassTrainerInfo("priest", "horde", "泰金", "Tai'jin", "剃刀岭", "Durotar", "razor_hill", "town"),
    ClassTrainerInfo("priest", "horde", "乌尔约", "Ur'kyo", "奥格瑞玛", "Orgrimmar", "orgrimmar", "capital"),
    ClassTrainerInfo("priest", "horde", "艾尔菲斯", "Aelthalyste", "幽暗城", "Undercity", "undercity", "capital"),
    ClassTrainerInfo("druid", "horde", "吉恩·野蹄", "Gennia Runetotem", "血蹄村", "Mulgore", "bloodhoof", "town"),
    ClassTrainerInfo("druid", "horde", "图拉克·符文图腾", "Turak Runetotem", "雷霆崖", "Thunder Bluff", "thunder_bluff", "capital"),
)


# ------------------------------------------------------------------ Mandatory / key class quest milestones

CLASS_QUEST_MILESTONES: tuple[ClassQuestMilestone, ...] = (
    ClassQuestMilestone("warrior", 10, "防御姿态与嘲讽职业任务", "Defensive Stance & Taunt", "防御姿态 / 嘲讽"),
    ClassQuestMilestone("warrior", 30, "狂暴姿态与旋风武器", "Berserker Stance & Whirlwind Weapon", "狂暴姿态 / 旋风之斧"),
    ClassQuestMilestone("hunter", 10, "驯服野兽", "Taming the Beast", "驯服野兽 / 喂养宠物 / 复活宠物"),
    ClassQuestMilestone("warlock", 10, "召唤虚空行者", "Summon Voidwalker", "虚空行者（核心坦克宠物）"),
    ClassQuestMilestone("warlock", 40, "召唤地狱战马", "Summon Felsteed", "免费 40 级职业坐骑"),
    ClassQuestMilestone("druid", 10, "巨熊形态", "Bear Form", "巨熊形态 / 低吼"),
    ClassQuestMilestone("druid", 14, "驱毒术", "Cure Poison", "驱毒术"),
    ClassQuestMilestone("druid", 16, "水栖形态", "Aquatic Form", "水栖形态"),
    ClassQuestMilestone("shaman", 4, "大地之力（大地图腾）", "Call of Earth", "大地图腾", "horde"),
    ClassQuestMilestone("shaman", 10, "火焰之力（火焰图腾）", "Call of Fire", "火焰图腾", "horde"),
    ClassQuestMilestone("shaman", 20, "流水之力（水之图腾）", "Call of Water", "水之图腾", "horde"),
    ClassQuestMilestone("shaman", 30, "空气之力（空气图腾）", "Call of Air", "空气图腾", "horde"),
    ClassQuestMilestone("paladin", 12, "救赎之书", "Tome of Divinity", "救赎", "alliance"),
    ClassQuestMilestone("paladin", 40, "召唤军马", "Summon Warhorse", "免费 40 级职业坐骑", "alliance"),
    ClassQuestMilestone("rogue", 20, "毒药职业任务", "Poisons Quest", "制毒与上毒能力"),
)


def is_class_valid_for_faction(class_name: str, faction: str) -> bool:
    cls = (class_name or "").casefold()
    fac = (faction or "").casefold()
    return cls in _FACTION_CLASSES.get(fac, frozenset(CLASSIC_CLASSES))


def find_nearest_class_trainer(
    class_name: str,
    faction: str,
    *,
    current_zone: str | None = None,
    prefer_capital: bool = False,
) -> ClassTrainerInfo | None:
    """Return the most suitable Classic 1.12 class trainer for `(class_name, faction, zone)`."""
    cls = (class_name or "").casefold()
    fac = (faction or "").casefold()
    matches = [t for t in CLASS_TRAINERS if t.class_name == cls and t.faction == fac]
    if not matches:
        return None
    if current_zone:
        z = current_zone.casefold()
        for t in matches:
            if z in t.zone_zh.casefold() or z in t.zone_en.casefold() or t.zone_zh.casefold() in z:
                return t
    tier_order = ("capital", "town", "starter") if prefer_capital else ("town", "capital", "starter")
    for tier in tier_order:
        for t in matches:
            if t.tier == tier:
                return t
    return matches[0]


def plan_spell_training(
    class_name: str,
    level: int,
    *,
    learned_spells: set[str] | None = None,
    gold_copper: int | None = None,
    reserve_mount_gold: bool = True,
    faction: str = "both",
) -> TrainingRecommendation:
    """Decide which spells to train immediately vs skip/defer to preserve Level 40 mount gold."""
    cls = (class_name or "").casefold()
    known = {s.casefold() for s in (learned_spells or ())}
    catalog = CLASS_SPELL_PRIORITIES.get(cls, ())

    # Warlock and Paladin receive free Level 40 class mounts -> no 90g mount squeeze!
    needs_mount_reserve = (
        reserve_mount_gold
        and 30 <= level < 40
        and cls not in ("warlock", "paladin")
    )
    reserve = LEVEL_40_MOUNT_RESERVE_COPPER if needs_mount_reserve else 500

    eligible = [
        sp
        for sp in catalog
        if sp.min_level <= level
        and sp.spell_id.casefold() not in known
        and sp.name_zh.casefold() not in known
        and sp.name_en.casefold() not in known
    ]

    priority_rank = {"essential": 0, "useful": 1, "skip_save_mount": 2}
    eligible.sort(key=lambda sp: (priority_rank.get(sp.priority, 9), sp.min_level))

    train_now: list[SpellPriorityEntry] = []
    defer: list[SpellPriorityEntry] = []
    spent = 0
    budget = None if gold_copper is None else max(0, gold_copper - reserve)

    for sp in eligible:
        if sp.priority == "skip_save_mount":
            defer.append(sp)
            continue
        if sp.priority == "useful" and needs_mount_reserve and budget is not None and spent + sp.cost_copper_est > budget:
            defer.append(sp)
            continue
        if budget is not None and spent + sp.cost_copper_est > budget:
            # Always still prioritize essential spells if total gold actually covers them (even dipping into mount savings below 40)
            if sp.priority == "essential" and gold_copper is not None and (spent + sp.cost_copper_est) <= gold_copper:
                train_now.append(sp)
                spent += sp.cost_copper_est
            else:
                defer.append(sp)
            continue
        train_now.append(sp)
        spent += sp.cost_copper_est

    fac = (faction or "both").casefold()
    quests = tuple(
        q
        for q in CLASS_QUEST_MILESTONES
        if q.class_name == cls
        and q.min_level <= level
        and (q.faction == "both" or fac == "both" or q.faction == fac)
    )
    return TrainingRecommendation(
        class_name=cls,
        level=level,
        train_now=tuple(train_now),
        defer_for_mount=tuple(defer),
        estimated_cost_copper=spent,
        reserve_kept_copper=reserve,
        pending_class_quests=quests,
    )
