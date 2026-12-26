"""Classic 1.12 Eastern Kingdoms & Kalimdor flight network, boats/zeppelins, and simplest route planner.

Understands:
- Alliance, Horde, and Neutral flight hubs across both continents (1.12 Vanilla)
- Cross-continent boat & zeppelin connections
- Simplest-route selection (minimum transfers/hops, then travel time & fee)
- Strict faction separation, discovered-node gating, gold-budget verification,
  and en-route undiscovered flight master hints so the character unlocks nodes while questing.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from .navigation import LandmarkEdge, LandmarkNavigator, LandmarkNode


@dataclass(frozen=True)
class FlightNode:
    node_id: str
    name_zh: str
    name_en: str
    zone_zh: str
    zone_en: str
    continent: str  # eastern_kingdoms | kalimdor
    faction: str  # alliance | horde | neutral
    flight_master_zh: str
    flight_master_en: str
    level_band: tuple[int, int] = (1, 60)


@dataclass(frozen=True)
class TransitLink:
    src: str
    dst: str
    kind: str  # flight | boat | zeppelin | walk
    duration_s: float
    fee_copper: int = 0
    faction: str = "neutral"  # alliance | horde | neutral


@dataclass(frozen=True)
class RoutePlan:
    reachable: bool
    nodes: tuple[str, ...]
    legs: tuple[TransitLink, ...]
    total_transfers: int
    total_duration_s: float
    total_fee_copper: int
    unlock_along_way: tuple[str, ...]
    summary: str


# ------------------------------------------------------------------ Classic 1.12 Flight Network

CLASSIC_FLIGHT_NODES: dict[str, FlightNode] = {
    n.node_id: n
    for n in (
        # Eastern Kingdoms — Alliance
        FlightNode("stormwind", "暴风城", "Stormwind", "暴风城", "Stormwind City", "eastern_kingdoms", "alliance", "杜加尔·朗德瑞克", "Dungar Longdrink", (1, 60)),
        FlightNode("sentinel_hill", "哨兵岭", "Sentinel Hill", "西部荒野", "Westfall", "eastern_kingdoms", "alliance", "索尔", "Thor", (10, 20)),
        FlightNode("lakeshire", "湖畔镇", "Lakeshire", "赤脊山", "Redridge Mountains", "eastern_kingdoms", "alliance", "艾蕾娜·斯托姆菲瑟", "Ariena Stormfeather", (15, 25)),
        FlightNode("darkshire", "夜色镇", "Darkshire", "暮色森林", "Duskwood", "eastern_kingdoms", "alliance", "费利西亚·玛拉", "Felicia Maline", (18, 30)),
        FlightNode("ironforge", "铁炉堡", "Ironforge", "铁炉堡", "Ironforge", "eastern_kingdoms", "alliance", "格莱斯·瑟登", "Gryth Thurden", (1, 60)),
        FlightNode("thelsamar", "塞尔萨玛", "Thelsamar", "洛克莫丹", "Loch Modan", "eastern_kingdoms", "alliance", "索格鲁姆·波尔森", "Thorgrum Borrelson", (10, 20)),
        FlightNode("menethil", "米奈希尔港", "Menethil Harbor", "湿地", "Wetlands", "eastern_kingdoms", "alliance", "谢尔雷·布莱恩", "Shellei Brondir", (20, 30)),
        FlightNode("southshore", "南海镇", "Southshore", "希尔斯布莱德丘陵", "Hillsbrad Foothills", "eastern_kingdoms", "alliance", "达琳·斯托姆菲瑟", "Darla Harris", (20, 35)),
        FlightNode("refuge_pointe", "避难谷地", "Refuge Pointe", "阿拉希高地", "Arathi Highlands", "eastern_kingdoms", "alliance", "塞德里克·斯托姆菲瑟", "Cedrik Prose", (30, 40)),
        FlightNode("aerie_peak", "鹰巢山", "Aerie Peak", "辛特兰", "The Hinterlands", "eastern_kingdoms", "alliance", "古斯塔夫", "Guthrum Thunderfist", (40, 50)),
        FlightNode("chillwind_camp", "冰风岗", "Chillwind Camp", "西瘟疫之地", "Western Plaguelands", "eastern_kingdoms", "alliance", "比尔布·布莱恩", "Bibilfaz Featherwhistle", (50, 58)),
        FlightNode("thorium_point", "瑟银哨塔", "Thorium Point", "灼热峡谷", "Searing Gorge", "eastern_kingdoms", "neutral", "拉格努斯", "Lanie Reed", (43, 52)),
        FlightNode("morgans_vigil", "摩根的岗哨", "Morgan's Vigil", "燃烧平原", "Burning Steppes", "eastern_kingdoms", "alliance", "博格", "Borgus Stoutarm", (50, 58)),
        FlightNode("nethergarde", "守望堡", "Nethergarde Keep", "诅咒之地", "Blasted Lands", "eastern_kingdoms", "alliance", "亚历山德拉", "Alexandra Constantine", (45, 55)),
        # Eastern Kingdoms — Neutral
        FlightNode("booty_bay", "藏宝海湾", "Booty Bay", "荆棘谷", "Stranglethorn Vale", "eastern_kingdoms", "neutral", "格林戈 / 格里莫", "Gyll / Gringer", (30, 45)),
        FlightNode("lights_hope", "圣光之愿礼拜堂", "Light's Hope Chapel", "东瘟疫之地", "Eastern Plaguelands", "eastern_kingdoms", "neutral", "卡琳 / 乔治", "Khaelyn Steelwing / Georgia", (53, 60)),
        # Eastern Kingdoms — Horde
        FlightNode("undercity", "幽暗城", "Undercity", "幽暗城", "Undercity", "eastern_kingdoms", "horde", "迈克尔·加勒特", "Michael Garrett", (1, 60)),
        FlightNode("sepulcher", "瑟伯切尔", "The Sepulcher", "银松森林", "Silverpine Forest", "eastern_kingdoms", "horde", "卡洛斯", "Karos Razok", (10, 20)),
        FlightNode("tarren_mill", "塔伦米尔", "Tarren Mill", "希尔斯布莱德丘陵", "Hillsbrad Foothills", "eastern_kingdoms", "horde", "扎里希", "Zarise", (20, 32)),
        FlightNode("hammerfall", "落锤镇", "Hammerfall", "阿拉希高地", "Arathi Highlands", "eastern_kingdoms", "horde", "乌尔达", "Urda", (30, 40)),
        FlightNode("revantusk", "恶齿村", "Revantusk Village", "辛特兰", "The Hinterlands", "eastern_kingdoms", "horde", "冈特", "Gorkas", (40, 50)),
        FlightNode("kargath", "卡加斯", "Kargath", "荒芜之地", "Badlands", "eastern_kingdoms", "horde", "戈里克", "Gorrik", (35, 45)),
        FlightNode("flame_crest", "烈焰峰", "Flame Crest", "燃烧平原", "Burning Steppes", "eastern_kingdoms", "horde", "瓦克", "Vahgruk", (50, 58)),
        FlightNode("gromgol", "格罗姆高营地", "Grom'gol Base Camp", "荆棘谷", "Stranglethorn Vale", "eastern_kingdoms", "horde", "塞斯塔", "Thysta", (30, 42)),
        FlightNode("stonard", "斯通纳德", "Stonard", "悲伤沼泽", "Swamp of Sorrows", "eastern_kingdoms", "horde", "布克", "Breyk", (35, 45)),
        # Kalimdor — Alliance
        FlightNode("ruttheran", "鲁瑟兰村", "Rut'theran Village", "泰达希尔", "Teldrassil", "kalimdor", "alliance", "维斯普里斯", "Vesprystus", (1, 15)),
        FlightNode("auberdine", "奥伯丁", "Auberdine", "黑海岸", "Darkshore", "kalimdor", "alliance", "凯尔多", "Caylais Moonfeather", (10, 20)),
        FlightNode("astranaar", "阿斯特兰纳", "Astranaar", "灰谷", "Ashenvale", "kalimdor", "alliance", "达尔纳", "Daelyshia", (18, 30)),
        FlightNode("theramore", "塞拉摩", "Theramore", "尘泥沼泽", "Dustwallow Marsh", "kalimdor", "alliance", "巴尔德鲁斯", "Baldruc", (35, 45)),
        FlightNode("nijels_point", "尼耶尔前哨站", "Nijel's Point", "凄凉之地", "Desolace", "kalimdor", "alliance", "巴尔多", "Baritanas Skyriver", (30, 40)),
        FlightNode("feathermoon", "羽月要塞", "Feathermoon Stronghold", "菲拉斯", "Feralas", "kalimdor", "alliance", "菲拉斯风行者", "Fyldren Moonfeather", (40, 50)),
        FlightNode("talonbranch", "刺枝林地", "Talonbranch Glade", "费伍德森林", "Felwood", "kalimdor", "alliance", "米斯拉", "Mishellena", (48, 55)),
        # Kalimdor — Neutral
        FlightNode("ratchet", "棘齿城", "Ratchet", "贫瘠之地", "The Barrens", "kalimdor", "neutral", "布拉高克", "Bragok", (12, 25)),
        FlightNode("gadgetzan", "加基森", "Gadgetzan", "塔纳利斯", "Tanaris", "kalimdor", "neutral", "布莱克 / 布尔克", "Bera Stonehammer / Bulkrek", (40, 50)),
        FlightNode("marshals_refuge", "马绍尔营地", "Marshal's Refuge", "安戈洛环形山", "Un'Goro Crater", "kalimdor", "neutral", "格里兹", "Gryfe", (48, 55)),
        FlightNode("everlook", "永望镇", "Everlook", "冬泉谷", "Winterspring", "kalimdor", "neutral", "玛尔 / 亚尔", "Maethrya / Yugrek", (53, 60)),
        FlightNode("cenarion_hold", "塞纳里奥要塞", "Cenarion Hold", "希利苏斯", "Silithus", "kalimdor", "neutral", "克劳德 / 鲁尔", "Cloud Skydancer / Runk Windtamer", (55, 60)),
        # Kalimdor — Horde
        FlightNode("orgrimmar", "奥格瑞玛", "Orgrimmar", "奥格瑞玛", "Orgrimmar", "kalimdor", "horde", "多拉斯", "Doras", (1, 60)),
        FlightNode("crossroads", "十字路口", "The Crossroads", "贫瘠之地", "The Barrens", "kalimdor", "horde", "迪弗拉克", "Devrak", (10, 25)),
        FlightNode("camp_taurajo", "陶拉祖营地", "Camp Taurajo", "贫瘠之地", "The Barrens", "kalimdor", "horde", "奥姆萨", "Omusa Thunderhorn", (18, 28)),
        FlightNode("thunder_bluff", "雷霆崖", "Thunder Bluff", "雷霆崖", "Thunder Bluff", "kalimdor", "horde", "塔尔", "Tal", (1, 60)),
        FlightNode("sun_rock", "烈日石居", "Sun Rock Retreat", "石爪山脉", "Stonetalon Mountains", "kalimdor", "horde", "萨尔克", "Tharm", (15, 27)),
        FlightNode("splintertree", "碎木岗哨", "Splintertree Post", "灰谷", "Ashenvale", "kalimdor", "horde", "维尔克", "Vhulgra", (18, 30)),
        FlightNode("freewind_post", "乱风岗", "Freewind Post", "千针石林", "Thousand Needles", "kalimdor", "horde", "尼拉斯", "Nyse", (25, 35)),
        FlightNode("brackenwall", "蕨墙村", "Brackenwall Village", "尘泥沼泽", "Dustwallow Marsh", "kalimdor", "horde", "舒里克", "Shardi", (35, 45)),
        FlightNode("camp_mojache", "莫沙彻营地", "Camp Mojache", "菲拉斯", "Feralas", "kalimdor", "horde", "希尔克", "Shyn", (40, 50)),
        FlightNode("shadowprey", "葬影村", "Shadowprey Village", "凄凉之地", "Desolace", "kalimdor", "horde", "萨尔丹", "Thalon", (30, 40)),
        FlightNode("bloodvenom", "血毒岗哨", "Bloodvenom Post", "费伍德森林", "Felwood", "kalimdor", "horde", "布拉克", "Brakkar", (48, 55)),
        FlightNode("valormok", "瓦罗莫克", "Valormok", "艾萨拉", "Azshara", "kalimdor", "horde", "克罗姆", "Kroum", (45, 55)),
    )
}


def _bidir(
    a: str, b: str, kind: str, duration_s: float, fee_copper: int, faction: str
) -> tuple[TransitLink, TransitLink]:
    return (
        TransitLink(a, b, kind, duration_s, fee_copper, faction),
        TransitLink(b, a, kind, duration_s, fee_copper, faction),
    )


CLASSIC_TRANSIT_LINKS: tuple[TransitLink, ...] = tuple(
    link
    for pair in (
        # Alliance Eastern Kingdoms flights
        _bidir("stormwind", "sentinel_hill", "flight", 78, 50, "alliance"),
        _bidir("stormwind", "lakeshire", "flight", 112, 80, "alliance"),
        _bidir("stormwind", "darkshire", "flight", 115, 80, "alliance"),
        _bidir("stormwind", "ironforge", "flight", 210, 150, "alliance"),
        _bidir("stormwind", "booty_bay", "flight", 245, 250, "alliance"),
        _bidir("stormwind", "morgans_vigil", "flight", 155, 180, "alliance"),
        _bidir("stormwind", "nethergarde", "flight", 175, 200, "alliance"),
        _bidir("sentinel_hill", "darkshire", "flight", 85, 60, "alliance"),
        _bidir("sentinel_hill", "booty_bay", "flight", 185, 200, "alliance"),
        _bidir("darkshire", "lakeshire", "flight", 70, 60, "alliance"),
        _bidir("darkshire", "booty_bay", "flight", 170, 180, "alliance"),
        _bidir("darkshire", "nethergarde", "flight", 105, 140, "alliance"),
        _bidir("ironforge", "thelsamar", "flight", 95, 60, "alliance"),
        _bidir("ironforge", "menethil", "flight", 125, 100, "alliance"),
        _bidir("ironforge", "southshore", "flight", 205, 160, "alliance"),
        _bidir("ironforge", "refuge_pointe", "flight", 230, 180, "alliance"),
        _bidir("ironforge", "thorium_point", "flight", 95, 150, "alliance"),
        _bidir("ironforge", "aerie_peak", "flight", 255, 220, "alliance"),
        _bidir("ironforge", "chillwind_camp", "flight", 275, 260, "alliance"),
        _bidir("ironforge", "lights_hope", "flight", 345, 350, "alliance"),
        _bidir("menethil", "thelsamar", "flight", 115, 90, "alliance"),
        _bidir("menethil", "southshore", "flight", 110, 100, "alliance"),
        _bidir("menethil", "refuge_pointe", "flight", 120, 110, "alliance"),
        _bidir("southshore", "refuge_pointe", "flight", 75, 80, "alliance"),
        _bidir("southshore", "aerie_peak", "flight", 80, 100, "alliance"),
        _bidir("southshore", "chillwind_camp", "flight", 90, 120, "alliance"),
        _bidir("aerie_peak", "lights_hope", "flight", 160, 200, "alliance"),
        _bidir("chillwind_camp", "lights_hope", "flight", 145, 180, "alliance"),
        _bidir("thorium_point", "morgans_vigil", "flight", 105, 150, "alliance"),
        # Alliance Kalimdor flights
        _bidir("ruttheran", "auberdine", "flight", 85, 50, "alliance"),
        _bidir("auberdine", "astranaar", "flight", 165, 120, "alliance"),
        _bidir("auberdine", "nijels_point", "flight", 285, 220, "alliance"),
        _bidir("auberdine", "feathermoon", "flight", 440, 320, "alliance"),
        _bidir("auberdine", "theramore", "flight", 480, 360, "alliance"),
        _bidir("auberdine", "talonbranch", "flight", 190, 220, "alliance"),
        _bidir("astranaar", "theramore", "flight", 355, 260, "alliance"),
        _bidir("astranaar", "ratchet", "flight", 210, 180, "alliance"),
        _bidir("theramore", "ratchet", "flight", 115, 120, "alliance"),
        _bidir("theramore", "gadgetzan", "flight", 155, 180, "alliance"),
        _bidir("theramore", "feathermoon", "flight", 315, 260, "alliance"),
        _bidir("gadgetzan", "marshals_refuge", "flight", 105, 150, "alliance"),
        _bidir("gadgetzan", "cenarion_hold", "flight", 195, 240, "alliance"),
        _bidir("talonbranch", "everlook", "flight", 130, 180, "alliance"),
        # Horde Eastern Kingdoms flights
        _bidir("undercity", "sepulcher", "flight", 105, 60, "horde"),
        _bidir("undercity", "tarren_mill", "flight", 140, 100, "horde"),
        _bidir("undercity", "hammerfall", "flight", 240, 180, "horde"),
        _bidir("undercity", "revantusk", "flight", 260, 210, "horde"),
        _bidir("undercity", "lights_hope", "flight", 265, 260, "horde"),
        _bidir("undercity", "kargath", "flight", 435, 320, "horde"),
        _bidir("sepulcher", "tarren_mill", "flight", 95, 80, "horde"),
        _bidir("tarren_mill", "hammerfall", "flight", 115, 110, "horde"),
        _bidir("tarren_mill", "revantusk", "flight", 135, 140, "horde"),
        _bidir("hammerfall", "revantusk", "flight", 90, 100, "horde"),
        _bidir("hammerfall", "kargath", "flight", 250, 220, "horde"),
        _bidir("revantusk", "lights_hope", "flight", 155, 190, "horde"),
        _bidir("kargath", "thorium_point", "flight", 65, 100, "horde"),
        _bidir("kargath", "flame_crest", "flight", 85, 130, "horde"),
        _bidir("kargath", "stonard", "flight", 215, 200, "horde"),
        _bidir("kargath", "gromgol", "flight", 290, 260, "horde"),
        _bidir("kargath", "booty_bay", "flight", 365, 320, "horde"),
        _bidir("gromgol", "booty_bay", "flight", 80, 90, "horde"),
        _bidir("gromgol", "stonard", "flight", 145, 160, "horde"),
        _bidir("stonard", "booty_bay", "flight", 210, 200, "horde"),
        # Horde Kalimdor flights
        _bidir("orgrimmar", "crossroads", "flight", 110, 60, "horde"),
        _bidir("orgrimmar", "splintertree", "flight", 95, 80, "horde"),
        _bidir("orgrimmar", "thunder_bluff", "flight", 205, 140, "horde"),
        _bidir("orgrimmar", "valormok", "flight", 95, 110, "horde"),
        _bidir("orgrimmar", "everlook", "flight", 260, 240, "horde"),
        _bidir("orgrimmar", "bloodvenom", "flight", 230, 210, "horde"),
        _bidir("orgrimmar", "gadgetzan", "flight", 355, 290, "horde"),
        _bidir("crossroads", "ratchet", "flight", 52, 40, "horde"),
        _bidir("crossroads", "camp_taurajo", "flight", 75, 50, "horde"),
        _bidir("crossroads", "thunder_bluff", "flight", 105, 80, "horde"),
        _bidir("crossroads", "sun_rock", "flight", 135, 100, "horde"),
        _bidir("crossroads", "splintertree", "flight", 145, 110, "horde"),
        _bidir("crossroads", "brackenwall", "flight", 150, 140, "horde"),
        _bidir("crossroads", "freewind_post", "flight", 175, 150, "horde"),
        _bidir("crossroads", "gadgetzan", "flight", 265, 230, "horde"),
        _bidir("camp_taurajo", "freewind_post", "flight", 110, 110, "horde"),
        _bidir("camp_taurajo", "thunder_bluff", "flight", 90, 80, "horde"),
        _bidir("thunder_bluff", "sun_rock", "flight", 145, 120, "horde"),
        _bidir("thunder_bluff", "shadowprey", "flight", 160, 150, "horde"),
        _bidir("thunder_bluff", "camp_mojache", "flight", 220, 200, "horde"),
        _bidir("thunder_bluff", "freewind_post", "flight", 185, 170, "horde"),
        _bidir("freewind_post", "gadgetzan", "flight", 100, 120, "horde"),
        _bidir("freewind_post", "camp_mojache", "flight", 130, 150, "horde"),
        _bidir("camp_mojache", "gadgetzan", "flight", 185, 190, "horde"),
        _bidir("gadgetzan", "marshals_refuge", "flight", 105, 150, "horde"),
        _bidir("gadgetzan", "cenarion_hold", "flight", 195, 240, "horde"),
        _bidir("bloodvenom", "everlook", "flight", 140, 180, "horde"),
        # Cross-continent Boats & Zeppelins (zero ticket fee)
        _bidir("menethil", "theramore", "boat", 240, 0, "alliance"),
        _bidir("menethil", "auberdine", "boat", 240, 0, "alliance"),
        _bidir("auberdine", "ruttheran", "boat", 120, 0, "alliance"),
        _bidir("booty_bay", "ratchet", "boat", 240, 0, "neutral"),
        _bidir("orgrimmar", "undercity", "zeppelin", 210, 0, "horde"),
        _bidir("orgrimmar", "gromgol", "zeppelin", 210, 0, "horde"),
        _bidir("undercity", "gromgol", "zeppelin", 210, 0, "horde"),
    )
    for link in pair
)


class ClassicFlightRouter:
    """Computes the simplest faction-safe Classic 1.12 route across flights, boats, and zeppelins."""

    def __init__(self) -> None:
        self.nodes = CLASSIC_FLIGHT_NODES
        self.adj: dict[str, list[TransitLink]] = {}
        for link in CLASSIC_TRANSIT_LINKS:
            self.adj.setdefault(link.src, []).append(link)

    def resolve_node(self, name_or_id: str, *, faction: str | None = None) -> str | None:
        """Resolve a Chinese/English hub or zone name to a canonical `FlightNode.node_id`."""
        q = (name_or_id or "").strip().casefold()
        if not q:
            return None
        if q in self.nodes:
            node = self.nodes[q]
            if faction is None or node.faction in ("neutral", faction.casefold()):
                return q
        for nid, node in self.nodes.items():
            if faction and node.faction not in ("neutral", faction.casefold()):
                continue
            if q in (
                node.name_zh.casefold(),
                node.name_en.casefold(),
                node.zone_zh.casefold(),
                node.zone_en.casefold(),
            ):
                return nid
        return None

    def plan_simplest_route(
        self,
        origin: str,
        destination: str,
        *,
        faction: str,
        discovered_nodes: set[str] | None = None,
        gold_copper: int | None = None,
        prefer_simplest: bool = True,
    ) -> RoutePlan:
        """Plan the simplest route (fewest hops/transfers first, then shortest duration & lowest fee).

        If `discovered_nodes` is provided, flight edges require both endpoints discovered;
        boats & zeppelins are always usable regardless of flight-path discovery.
        """
        fac = (faction or "alliance").casefold()
        src = self.resolve_node(origin, faction=fac)
        dst = self.resolve_node(destination, faction=fac)
        if src is None or dst is None:
            return RoutePlan(False, (), (), 0, 0.0, 0, (), f"无法识别节点：{origin} -> {destination}")
        if src == dst:
            return RoutePlan(True, (src,), (), 0, 0.0, 0, (), f"已在目标飞行点 {self.nodes[src].name_zh}")

        # Lexicographic Dijkstra: minimize (transfers_penalty, duration_s, fee_copper)
        hop_weight = 180.0 if prefer_simplest else 20.0
        pq: list[tuple[float, int, float, int, str]] = [(0.0, 0, 0.0, 0, src)]
        best_cost: dict[str, float] = {src: 0.0}
        prev: dict[str, tuple[str, TransitLink]] = {}

        while pq:
            score, hops, dur, fee, u = heapq.heappop(pq)
            if u == dst:
                break
            if score > best_cost.get(u, math.inf):
                continue
            for link in self.adj.get(u, ()):
                if link.faction not in ("neutral", fac):
                    continue
                target_node = self.nodes.get(link.dst)
                if target_node is None or target_node.faction not in ("neutral", fac):
                    continue
                if (
                    link.kind == "flight"
                    and discovered_nodes is not None
                    and (
                        link.src not in discovered_nodes
                        or link.dst not in discovered_nodes
                    )
                ):
                    continue
                new_fee = fee + link.fee_copper
                if gold_copper is not None and new_fee > gold_copper:
                    continue
                new_dur = dur + link.duration_s
                new_hops = hops + 1
                new_score = new_hops * hop_weight + new_dur + new_fee * 0.02
                if new_score < best_cost.get(link.dst, math.inf):
                    best_cost[link.dst] = new_score
                    prev[link.dst] = (u, link)
                    heapq.heappush(pq, (new_score, new_hops, new_dur, new_fee, link.dst))

        if dst not in prev:
            # Suggest an ideal route ignoring discovery so the agent knows which flight points to unlock
            ideal = self.plan_simplest_route(
                src, dst, faction=fac, discovered_nodes=None, gold_copper=None, prefer_simplest=prefer_simplest
            ) if discovered_nodes is not None else None
            missing = tuple(
                n for n in (ideal.nodes if ideal and ideal.reachable else ())
                if discovered_nodes is not None and n not in discovered_nodes
            )
            hint = f"需先开航点：{','.join(self.nodes[m].name_zh for m in missing)}" if missing else "无可用路线或金币不足"
            return RoutePlan(False, (), (), 0, 0.0, 0, missing, hint)

        node_path: list[str] = [dst]
        legs: list[TransitLink] = []
        cur = dst
        while cur != src:
            parent, link = prev[cur]
            legs.append(link)
            node_path.append(parent)
            cur = parent
        node_path.reverse()
        legs.reverse()

        total_dur = sum(leg.duration_s for leg in legs)
        total_fee = sum(leg.fee_copper for leg in legs)
        unlock = tuple(
            n for n in node_path if discovered_nodes is not None and n not in discovered_nodes
        )
        chain_text = " -> ".join(
            f"{self.nodes[leg.src].name_zh}[{leg.kind}]" for leg in legs
        ) + f" -> {self.nodes[dst].name_zh}"
        return RoutePlan(
            reachable=True,
            nodes=tuple(node_path),
            legs=tuple(legs),
            total_transfers=max(0, len(legs) - 1),
            total_duration_s=round(total_dur, 1),
            total_fee_copper=total_fee,
            unlock_along_way=unlock,
            summary=f"{chain_text}（{len(legs)}段，约{int(total_dur)}秒，费用{total_fee}铜）",
        )

    def seed_navigator(
        self,
        navigator: LandmarkNavigator,
        *,
        faction: str,
        discovered_nodes: set[str] | None = None,
    ) -> None:
        """Populate a `LandmarkNavigator` with faction-allowed Classic 1.12 flight & vessel routes."""
        fac = (faction or "alliance").casefold()
        for nid, fn in self.nodes.items():
            if fn.faction not in ("neutral", fac):
                continue
            navigator.add_node(
                LandmarkNode(
                    node_id=nid,
                    name=fn.name_zh,
                    continent=fn.continent,
                    zone=fn.zone_zh,
                    kind="flight_master",
                    meta={"name_en": fn.name_en, "flight_master_zh": fn.flight_master_zh},
                )
            )
        for link in CLASSIC_TRANSIT_LINKS:
            if link.faction not in ("neutral", fac):
                continue
            if link.src in navigator.nodes and link.dst in navigator.nodes:
                navigator.add_edge(
                    LandmarkEdge(
                        src=link.src,
                        dst=link.dst,
                        cost=link.duration_s,
                        kind=link.kind,
                        fee_copper=link.fee_copper,
                    ),
                    bidirectional=False,
                )
        if discovered_nodes:
            navigator.discovered_flight_nodes.update(discovered_nodes)
