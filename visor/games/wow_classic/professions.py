"""Classic 1.12 primary professions & secondary skills knowledge base, OpenCV fishing detector,
and bounded field execution state machine.

Covers:
- Secondary skills: Cooking (烹饪), Fishing (钓鱼), First Aid (急救)
- Primary gathering: Skinning (剥皮), Mining (采矿), Herbalism (采药)
- Primary crafting: Leatherworking (制皮), Blacksmithing (锻造), Alchemy (炼金),
  Tailoring (裁缝), Enchanting (附魔), Engineering (工程学)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from visor.protocol import Command

from .state import WorldSnapshot

MAX_PRIMARY_PROFESSIONS = 2
FISHING_CAST_TIMEOUT_S = 22.0
CRAFT_RETRY_COOLDOWN_S = 2.0
MAX_PROFESSION_STALLS = 4


@dataclass(frozen=True)
class ProfessionTier:
    tier_name: str  # apprentice | journeyman | expert | artisan
    name_zh: str
    skill_cap: int
    min_char_level: int
    train_at_skill: int


@dataclass(frozen=True)
class ProfessionSpec:
    prof_id: str
    name_zh: str
    name_en: str
    category: str  # secondary | gathering | crafting
    required_tools: tuple[str, ...] = ()
    required_station: str | None = None  # cooking_fire | forge | anvil | None
    tracking_spell: str | None = None
    trainer_hub_alliance: str = "stormwind"
    trainer_hub_horde: str = "orgrimmar"
    notes: str = ""


@dataclass(frozen=True)
class RecipePlan:
    prof_id: str
    recipe_zh: str
    recipe_en: str
    min_skill: int
    ingredients: dict[str, int]
    output_item: str
    utility_score: float = 1.0  # Higher = more useful for solo leveling (food/bandage/gear)


@dataclass
class ProfessionProgress:
    prof_id: str
    skill: int = 0
    cap: int = 75
    enabled: bool = True


PROFESSION_TIERS: tuple[ProfessionTier, ...] = (
    ProfessionTier("apprentice", "初级", 75, 5, 0),
    ProfessionTier("journeyman", "中级", 150, 10, 50),
    ProfessionTier("expert", "高级", 225, 20, 125),
    ProfessionTier("artisan", "大师级", 300, 35, 200),
)


PROFESSION_SPECS: dict[str, ProfessionSpec] = {
    p.prof_id: p
    for p in (
        # Secondary skills (every character can learn all 3!)
        ProfessionSpec("cooking", "烹饪", "Cooking", "secondary", (), "cooking_fire", None, "goldshire", "razor_hill", "利用打怪掉落的肉类和鱼制作耐力/精神回血食物，大幅减少买食物开支"),
        ProfessionSpec("fishing", "钓鱼", "Fishing", "secondary", ("fishing_pole",), "water_edge", None, "goldshire", "razor_hill", "在安全水域甩竿并监听浮漂水花，稳定产出烹饪食材与零钱"),
        ProfessionSpec("first_aid", "急救", "First Aid", "secondary", (), None, None, "stormwind", "orgrimmar", "将掉落布料制成绷带，战士/盗贼/猎人野外续航神技"),
        # Primary gathering
        ProfessionSpec("skinning", "剥皮", "Skinning", "gathering", ("skinning_knife",), None, None, "goldshire", "razor_hill", "搜空野兽尸体后直接剥皮，稳定产出皮革供制皮或卖店攒马钱"),
        ProfessionSpec("mining", "采矿", "Mining", "gathering", ("mining_pick",), "forge", "find_minerals", "ironforge", "orgrimmar", "开启寻找矿物沿途挖矿，回城在熔炉旁熔炼矿石冲点"),
        ProfessionSpec("herbalism", "采药", "Herbalism", "gathering", (), None, "find_herbs", "goldshire", "razor_hill", "开启寻找草药沿途采集草药，配合炼金或出售换金"),
        # Primary crafting
        ProfessionSpec("leatherworking", "制皮", "Leatherworking", "crafting", (), None, None, "goldshire", "thunder_bluff", "消耗剥皮皮革制作护甲片与皮甲/锁甲装备，适合猎人/盗贼/德鲁伊/萨满"),
        ProfessionSpec("blacksmithing", "锻造", "Blacksmithing", "crafting", ("blacksmith_hammer",), "anvil", None, "ironforge", "orgrimmar", "在铁砧旁消耗矿锭打造武器/板锁甲与磨刀石，适合战士/圣骑士"),
        ProfessionSpec("alchemy", "炼金", "Alchemy", "crafting", (), None, None, "goldshire", "undercity", "消耗草药酿造红蓝药水与常驻药剂，极大提高野外容错"),
        ProfessionSpec("tailoring", "裁缝", "Tailoring", "crafting", (), None, None, "stormwind", "undercity", "消耗人形怪布料制作背包与布甲，法师/牧师/术士首选"),
        ProfessionSpec("enchanting", "附魔", "Enchanting", "crafting", ("runed_copper_rod",), None, None, "stormwind", "orgrimmar", "分解多余绿装获得附魔材料并强化装备"),
        ProfessionSpec("engineering", "工程学", "Engineering", "crafting", ("blacksmith_hammer", "gyromatic_micro_adjustor"), "anvil", None, "ironforge", "orgrimmar", "制作手雷晕怪、假人脱战与护目镜，练级保命上限最高"),
    )
}


STARTER_RECIPES: tuple[RecipePlan, ...] = (
    # Cooking
    RecipePlan("cooking", "炭烤狼肉", "Charred Wolf Meat", 1, {"stringy_wolf_meat": 1}, "food", 2.5),
    RecipePlan("cooking", "烤野猪肉", "Roasted Boar Meat", 1, {"chunk_of_boar_meat": 1}, "food", 2.5),
    RecipePlan("cooking", "美味小鱼", "Brilliant Smallfish", 1, {"raw_brilliant_smallfish": 1}, "food", 2.4),
    RecipePlan("cooking", "烤鼠尾鱼", "Smoked Sagefish", 80, {"raw_sagefish": 1}, "food", 3.0),
    # First Aid
    RecipePlan("first_aid", "亚麻绷带", "Linen Bandage", 1, {"linen_cloth": 1}, "bandage", 3.0),
    RecipePlan("first_aid", "厚亚麻绷带", "Heavy Linen Bandage", 40, {"linen_cloth": 2}, "bandage", 3.2),
    RecipePlan("first_aid", "绒线绷带", "Wool Bandage", 80, {"wool_cloth": 1}, "bandage", 3.5),
    RecipePlan("first_aid", "丝质绷带", "Silk Bandage", 150, {"silk_cloth": 1}, "bandage", 3.8),
    # Leatherworking
    RecipePlan("leatherworking", "轻型护甲片", "Light Armor Kit", 1, {"light_leather": 1}, "armor_kit", 2.2),
    RecipePlan("leatherworking", "手工皮靴", "Handstitched Leather Boots", 1, {"light_leather": 2, "coarse_thread": 1}, "gear", 1.8),
    RecipePlan("leatherworking", "中型护甲片", "Medium Armor Kit", 100, {"medium_leather": 4, "coarse_thread": 1}, "armor_kit", 2.6),
    # Mining (smelting)
    RecipePlan("mining", "熔炼铜锭", "Smelt Copper", 1, {"copper_ore": 1}, "copper_bar", 2.0),
    RecipePlan("mining", "熔炼锡锭", "Smelt Tin", 65, {"tin_ore": 1}, "tin_bar", 2.2),
    RecipePlan("mining", "熔炼青铜锭", "Smelt Bronze", 65, {"copper_bar": 1, "tin_bar": 1}, "bronze_bar", 2.5),
    # Alchemy
    RecipePlan("alchemy", "初级治疗药水", "Minor Healing Potion", 1, {"peacebloom": 1, "silverleaf": 1, "empty_vial": 1}, "potion", 3.2),
    # Tailoring
    RecipePlan("tailoring", "亚麻布卷", "Bolt of Linen Cloth", 1, {"linen_cloth": 2}, "bolt_of_linen", 1.8),
    RecipePlan("tailoring", "亚麻包", "Linen Bag", 45, {"bolt_of_linen": 3, "coarse_thread": 3}, "bag", 3.5),
)


def recommend_professions(
    class_name: str, *, goal: str = "leveling_gold"
) -> dict[str, tuple[str, ...]]:
    """Recommend optimal 2 primary + 3 secondary professions for any of the 9 Classic classes."""
    cls = (class_name or "unknown").casefold()
    secondary = ("first_aid", "cooking", "fishing")
    if goal == "leveling_gold":
        if cls in ("mage", "priest", "warlock"):
            return {"primary": ("herbalism", "skinning"), "secondary": secondary}
        return {"primary": ("mining", "skinning"), "secondary": secondary}

    # Self-crafted synergy pairings
    pairings: dict[str, tuple[str, str]] = {
        "warrior": ("mining", "blacksmithing"),
        "paladin": ("mining", "blacksmithing"),
        "hunter": ("skinning", "leatherworking"),
        "rogue": ("skinning", "leatherworking"),
        "druid": ("skinning", "leatherworking"),
        "shaman": ("skinning", "leatherworking"),
        "mage": ("tailoring", "enchanting"),
        "priest": ("tailoring", "enchanting"),
        "warlock": ("herbalism", "alchemy"),
    }
    return {"primary": pairings.get(cls, ("mining", "skinning")), "secondary": secondary}


def next_tier_upgrade_needed(
    progress: ProfessionProgress, *, char_level: int | None
) -> ProfessionTier | None:
    """Return the next profession tier to train when approaching current skill cap."""
    if not progress.enabled or progress.skill < max(0, progress.cap - 10):
        return None
    for tier in PROFESSION_TIERS:
        if tier.skill_cap > progress.cap:
            if char_level is None or char_level >= tier.min_char_level:
                return tier
            return None
    return None


def pick_craftable_recipe(
    prof_id: str,
    skill: int,
    bag_items: dict[str, int | None],
) -> RecipePlan | None:
    """Pick the highest-utility craftable recipe for `prof_id` given current skill & bag materials."""
    eligible: list[RecipePlan] = []
    for rec in STARTER_RECIPES:
        if rec.prof_id != prof_id or rec.min_skill > skill:
            continue
        if all(
            isinstance(bag_items.get(mat), int) and bag_items[mat] >= qty
            for mat, qty in rec.ingredients.items()
        ):
            eligible.append(rec)
    if not eligible:
        return None
    eligible.sort(key=lambda r: (r.utility_score, r.min_skill), reverse=True)
    return eligible[0]


# ------------------------------------------------------------------ Pure-OpenCV Fishing Bobber & Splash Detection


def detect_fishing_bobber(
    frame_bgr: np.ndarray,
) -> tuple[int, int] | None:
    """Locate the Classic WoW red-and-blue feathered cork bobber on water purely via OpenCV.

    Works on real Classic screenshots (validated on `FishingLine.jpg` and `FishingSplash.jpg`):
    looks for a compact crimson-red feather contour paired with nearby water/cork contrast
    inside the middle water viewport.
    """
    h, w = frame_bgr.shape[:2]
    top, bottom = int(h * 0.22), int(h * 0.90)
    left, right = int(w * 0.08), int(w * 0.92)
    roi = frame_bgr[top:bottom, left:right]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red_feather = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 95, 50), (12, 255, 255)),
        cv2.inRange(hsv, (165, 95, 50), (179, 255, 255)),
    )
    red_feather = cv2.morphologyEx(red_feather, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(red_feather, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best: tuple[float, int, int] | None = None
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if not (6 <= area <= int(w * h * 0.03) and 0.30 <= bw / max(bh, 1) <= 3.5):
            continue
        # Reject tall red cloaks / character models
        if bh > int(h * 0.16):
            continue
        # Bobber floats surrounded by cool teal/blue water (NOT warm brown wood/cloaks!)
        pad = max(20, max(bw, bh))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(roi.shape[1], x + bw + pad), min(roi.shape[0], y + bh + pad)
        surround = hsv[y0:y1, x0:x1]
        water_ratio = float(
            ((surround[:, :, 0] >= 75) & (surround[:, :, 0] <= 125) & (surround[:, :, 1] >= 35)).mean()
        )
        warm_ratio = float(
            (((surround[:, :, 0] <= 25) | (surround[:, :, 0] >= 165)) & (surround[:, :, 1] >= 40)).mean()
        )
        if water_ratio < 0.45 or warm_ratio > 0.30:
            continue
        score = (water_ratio**2) * (1.0 - warm_ratio) * math.log1p(area)
        cx, cy = left + x + bw // 2, top + y + bh // 2
        if best is None or score > best[0]:
            best = (score, cx, cy)
    if best is None:
        return None
    return best[1], best[2]


def detect_bobber_splash(
    frame_bgr: np.ndarray,
    bobber_xy: tuple[int, int],
    *,
    prev_bgr: np.ndarray | None = None,
) -> tuple[bool, float]:
    """Detect Classic WoW fishing bite splash around `bobber_xy`.

    Combines two pure-pixel signals:
    1. Bright low-saturation white water-spray droplets bursting just above/around the bobber
       (works even on single frames like `FishingSplash.jpg` vs calm `FishingLine.jpg`).
    2. Optional frame-to-frame local motion spike when `prev_bgr` is provided.
    """
    h, w = frame_bgr.shape[:2]
    bx, by = int(bobber_xy[0]), int(bobber_xy[1])
    rx = max(24, int(w * 0.06))
    ry_up = max(36, int(h * 0.14))
    ry_dn = max(18, int(h * 0.06))
    x0, x1 = max(0, bx - rx), min(w, bx + rx)
    y0, y1 = max(0, by - ry_up), min(h, by + ry_dn)
    patch = frame_bgr[y0:y1, x0:x1]
    if patch.size == 0:
        return False, 0.0

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Bright white/pale-cyan water spray droplets (high V, low-to-moderate S)
    spray = (hsv[:, :, 2] >= 185) & (hsv[:, :, 1] <= 95)
    spray_ratio = float(spray.mean())

    motion_score = 0.0
    if prev_bgr is not None and prev_bgr.shape == frame_bgr.shape:
        prev_patch = prev_bgr[y0:y1, x0:x1]
        motion_score = float(cv2.absdiff(patch, prev_patch).mean()) / 255.0

    combined = spray_ratio + motion_score * 0.8
    return (spray_ratio >= 0.025 or combined >= 0.055), round(combined, 4)


# ------------------------------------------------------------------ Bounded Profession Execution State Machine


@dataclass
class ProfessionAction:
    prof_id: str
    phase: str  # gather | fishing | craft | train_upgrade
    reason: str
    label: str
    command: Command | None


class ProfessionExecutor:
    """Deadlock-free execution engine for roadside gathering, fishing, and camp/town crafting."""

    def __init__(self, learned: dict[str, ProfessionProgress] | None = None) -> None:
        self.learned: dict[str, ProfessionProgress] = learned or {}
        self.fishing_cast_at: float | None = None
        self.fishing_bobber_xy: tuple[int, int] | None = None
        self.last_craft_at: float = 0.0
        self.stall_count: int = 0
        self.cooldown_until: float = 0.0

    def has_profession(self, prof_id: str) -> bool:
        prog = self.learned.get(prof_id)
        return bool(prog is not None and prog.enabled)

    def reset_transient(self) -> None:
        self.fishing_cast_at = None
        self.fishing_bobber_xy = None
        self.stall_count = 0

    def step_roadside_gather(
        self,
        snap: WorldSnapshot,
        hits: dict[str, tuple[int, int]],
    ) -> ProfessionAction | None:
        """Harvest a visible herb or ore node while traveling if safe and tool requirements are met."""
        if (
            snap.ui.screen_mode != "world"
            or snap.self_state.in_combat is not False
            or snap.self_state.cast_bar is not None
            or snap.now < self.cooldown_until
        ):
            return None
        if any(
            u.approaching is True and u.kind in ("enemy", "patrol", "floating_enemy")
            for u in snap.surroundings.nearby_units
        ):
            return None

        for prof_id, cue_key, label_zh in (
            ("mining", "ore_node", "矿脉"),
            ("herbalism", "herb_node", "草药"),
        ):
            if not self.has_profession(prof_id) or cue_key not in hits:
                continue
            spec = PROFESSION_SPECS[prof_id]
            for tool in spec.required_tools:
                if snap.quest_bag.items.get(tool) == 0:
                    return ProfessionAction(
                        prof_id, "gather", f"missing_tool:{tool}", f"缺少{label_zh}所需工具({tool})，跳过采集", None
                    )
            px, py = hits[cue_key]
            return ProfessionAction(
                prof_id,
                "gather",
                f"gather_{prof_id}",
                f"周围安全，右键采集路边{label_zh}",
                Command(op="mouse_click", button="right", x=px, y=py),
            )
        return None

    def step_fishing(
        self,
        snap: WorldSnapshot,
        hits: dict[str, tuple[int, int]],
        *,
        frame_bgr: np.ndarray | None = None,
        prev_bgr: np.ndarray | None = None,
    ) -> ProfessionAction | None:
        """Bounded Classic fishing cycle: equip/cast -> locate bobber -> detect splash -> right-click loot."""
        if (
            not self.has_profession("fishing")
            or snap.ui.screen_mode != "world"
            or snap.self_state.in_combat is not False
            or snap.now < self.cooldown_until
        ):
            return None
        if "water_edge" not in hits and self.fishing_cast_at is None:
            return None

        now = float(snap.now)
        if snap.quest_bag.items.get("fishing_pole") == 0:
            return ProfessionAction("fishing", "fishing", "missing_fishing_pole", "背包缺少鱼竿，暂停钓鱼", None)

        # Active cast monitoring
        if self.fishing_cast_at is not None:
            if (now - self.fishing_cast_at) >= FISHING_CAST_TIMEOUT_S:
                self.fishing_cast_at = None
                self.fishing_bobber_xy = None
                self.stall_count += 1
                if self.stall_count >= MAX_PROFESSION_STALLS:
                    self.cooldown_until = now + 30.0
                    self.stall_count = 0
                    return ProfessionAction("fishing", "fishing", "fishing_backoff", "连续多次未上钩，暂停钓鱼防空转", None)
                return ProfessionAction("fishing", "fishing", "fishing_recast_timeout", "单次钓鱼超时，准备重新甩竿", None)

            bobber = hits.get("bobber") or self.fishing_bobber_xy
            if bobber is None and frame_bgr is not None:
                bobber = detect_fishing_bobber(frame_bgr)
                if bobber is not None:
                    self.fishing_bobber_xy = bobber

            splash = "bobber_splash" in hits
            if not splash and bobber is not None and frame_bgr is not None:
                splash, _ = detect_bobber_splash(frame_bgr, bobber, prev_bgr=prev_bgr)
            if splash and bobber is not None:
                self.fishing_cast_at = None
                self.fishing_bobber_xy = None
                self.stall_count = 0
                return ProfessionAction(
                    "fishing",
                    "fishing",
                    "fishing_reel_in",
                    "检测到浮漂水花，右键收竿拾取渔获",
                    Command(op="mouse_click", button="right", x=bobber[0], y=bobber[1]),
                )
            return ProfessionAction("fishing", "fishing", "fishing_wait_bite", "垂钓等待浮漂水花", None)

        # Optional lure application before casting
        if "fishing_lure_needed" in hits and "fishing_lure" in hits:
            lx, ly = hits["fishing_lure"]
            return ProfessionAction(
                "fishing", "fishing", "apply_lure", "先给鱼竿上鱼饵提高垂钓技能", Command(op="mouse_click", x=lx, y=ly)
            )

        cast_btn = hits.get("cast_fishing")
        if cast_btn is not None:
            self.fishing_cast_at = now
            self.fishing_bobber_xy = None
            return ProfessionAction(
                "fishing",
                "fishing",
                "cast_fishing",
                "安全水域甩竿钓鱼",
                Command(op="mouse_click", x=cast_btn[0], y=cast_btn[1]),
            )
        return None

    def step_crafting(
        self,
        snap: WorldSnapshot,
        hits: dict[str, tuple[int, int]],
        *,
        prof_id: str,
    ) -> ProfessionAction | None:
        """Bounded camp/town crafting for Cooking, First Aid, Leatherworking, Smelting, etc."""
        prog = self.learned.get(prof_id)
        if (
            prog is None
            or not prog.enabled
            or snap.self_state.in_combat is not False
            or snap.self_state.cast_bar is not None
            or snap.now < self.cooldown_until
        ):
            return None

        spec = PROFESSION_SPECS.get(prof_id)
        if spec is None:
            return None

        recipe = pick_craftable_recipe(prof_id, prog.skill, snap.quest_bag.items)
        if recipe is None:
            return None

        # Check required station (e.g. light Basic Campfire for Cooking if not near a fire)
        if spec.required_station and spec.required_station not in hits:
            if spec.required_station == "cooking_fire" and "basic_campfire" in hits:
                cx, cy = hits["basic_campfire"]
                return ProfessionAction(
                    prof_id, "craft", "light_campfire", "点燃基础营火准备烹饪", Command(op="mouse_click", x=cx, y=cy)
                )
            return ProfessionAction(
                prof_id, "craft", f"need_station:{spec.required_station}", f"{spec.name_zh}需要靠近{spec.required_station}", None
            )

        if (snap.now - self.last_craft_at) < CRAFT_RETRY_COOLDOWN_S:
            return ProfessionAction(prof_id, "craft", "craft_cooldown", f"等待{spec.name_zh}制作反馈", None)

        craft_btn = hits.get(f"craft:{prof_id}") or hits.get("craft_button")
        if craft_btn is not None:
            self.last_craft_at = float(snap.now)
            return ProfessionAction(
                prof_id,
                "craft",
                f"craft:{recipe.recipe_en}",
                f"{spec.name_zh}制作：{recipe.recipe_zh}",
                Command(op="mouse_click", x=craft_btn[0], y=craft_btn[1]),
            )
        open_btn = hits.get(f"open:{prof_id}")
        if open_btn is not None:
            return ProfessionAction(
                prof_id,
                "craft",
                f"open:{prof_id}",
                f"打开{spec.name_zh}专业界面",
                Command(op="mouse_click", x=open_btn[0], y=open_btn[1]),
            )
        return None
