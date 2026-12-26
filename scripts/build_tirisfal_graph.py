"""Build profiles/wow-map/tirisfal.json automatically from public WoW 1.12.1 data.

Zero manual walking required. Uses public ClassicDB / WorldMapArea.dbc 1.12.1
Tirisfal Glades (AreaID 85, 45.19 x 30.125 yd/unit) coordinates for Deathknell
chapel doorway, courtyard roads, graveyard, Lv1-10 outdoor grind loops, and the
northeast Deathknell Gate road via Calvin Montague (38.1, 56.8), Deathguard Simmer
(41.0, 54.1), and Gordo (46.0, 56.8) to Brill (60.0, 52.2).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visor.games.wow_classic.nav_graph import NavGraph


def _add_chain(
    g: NavGraph,
    points: list[tuple[float, float]],
    *,
    kind: str,
    min_lvl: int = 1,
    max_lvl: int = 10,
    max_seg: float = 0.45,
    merge_dist: float = 0.22,
    closed: bool = False,
) -> list[int]:
    """Insert a dense interpolated chain of nodes, snapping to existing nodes within merge_dist."""
    seq = list(points)
    if closed and len(seq) >= 2:
        seq.append(seq[0])

    def get_or_add(x: float, y: float) -> int:
        near = g.nearest_node(x, y)
        if near is not None and math.hypot(near.x - x, near.y - y) <= merge_dist:
            if kind == "grind" and near.kind == "road":
                near.kind = "grind"
                near.min_lvl = min_lvl
                near.max_lvl = max_lvl
            return near.id
        return g.add_node(x, y, kind=kind, min_lvl=min_lvl, max_lvl=max_lvl).id

    ids: list[int] = []
    prev_id: int | None = None
    for i, (x, y) in enumerate(seq):
        if i == 0:
            nid = get_or_add(x, y)
            ids.append(nid)
            prev_id = nid
            continue
        px, py = seq[i - 1]
        d = math.hypot(x - px, y - py)
        steps = max(1, int(math.ceil(d / max_seg)))
        for s in range(1, steps + 1):
            t = s / steps
            ix = round(px + (x - px) * t, 2)
            iy = round(py + (y - py) * t, 2)
            nid = get_or_add(ix, iy)
            if prev_id is not None:
                g.add_edge(prev_id, nid)
            ids.append(nid)
            prev_id = nid
    return ids


def build_tirisfal_graph() -> NavGraph:
    g = NavGraph(zone_hash=32560)

    # 1. Deathknell Chapel NPCs -> Exact East Doorway -> Courtyard Hub
    #    ClassicDB 1.12: Sarvis (30.84, 66.20), Elreth (30.86, 66.05), Arren (32.20, 66.00)
    sarvis = g.add_node(30.84, 66.20, kind="npc", tag="npc_sarvis", min_lvl=1, max_lvl=5)
    elreth = g.add_node(30.86, 66.05, kind="npc", tag="npc_elreth", min_lvl=1, max_lvl=5)
    nave = g.add_node(31.02, 66.15, kind="road", min_lvl=1, max_lvl=5)
    door = g.add_node(31.28, 66.21, kind="road", tag="chapel_door", min_lvl=1, max_lvl=5)
    stairs = g.add_node(31.50, 66.23, kind="road", tag="chapel_stairs", min_lvl=1, max_lvl=5)
    yard = g.add_node(31.85, 66.20, kind="road", tag="deathknell_yard", min_lvl=1, max_lvl=5)
    arren = g.add_node(32.15, 66.05, kind="npc", tag="npc_arren", min_lvl=1, max_lvl=5)
    saltain = g.add_node(31.70, 65.65, kind="npc", tag="npc_saltain", min_lvl=1, max_lvl=5)

    for a, b in [
        (sarvis.id, nave.id),
        (elreth.id, nave.id),
        (nave.id, door.id),
        (door.id, stairs.id),
        (stairs.id, yard.id),
        (yard.id, arren.id),
        (yard.id, saltain.id),
    ]:
        g.add_edge(a, b)

    # 2. Wide-open North Road out of Deathknell Courtyard
    #    Strictly stays west (x=31.7..32.0) of the bookshelf house at (32.48, 65.08)!
    _add_chain(
        g,
        [
            (31.70, 65.65),
            (31.80, 65.25),
            (31.85, 64.85),
            (31.95, 64.40),
            (32.05, 64.00),
        ],
        kind="road",
        min_lvl=1,
        max_lvl=5,
    )

    # 3. Deathknell Graveyard spur (clean ghost exit onto open road, never hits chapel wall)
    _add_chain(
        g,
        [
            (31.10, 64.90),
            (31.48, 64.85),
            (31.85, 64.85),
        ],
        kind="road",
        min_lvl=1,
        max_lvl=5,
    )

    # 4. Lv 1-3 Open Outdoor Grind Loop: North Deathknell Zombies & Rattlecage Skeletons
    #    Stays strictly north of y=64.45 (clear of bookshelf house & south fence!)
    _add_chain(
        g,
        [
            (32.05, 64.00),
            (32.15, 63.40),
            (32.35, 62.75),
            (32.65, 62.20),
            (33.15, 62.35),
            (33.55, 62.95),
            (33.85, 63.60),
            (33.50, 64.25),
            (32.90, 64.45),
            (32.45, 64.35),
        ],
        kind="grind",
        min_lvl=1,
        max_lvl=3,
        closed=True,
    )

    # 5. NOTE: South side of Deathknell Chapel (31.15..31.75, 66.43..67.00) is sealed by an
    #    unbroken solid iron fence (verified on live screenshot 2026-12-07 23:07)!
    #    West Deathknell connects to the Courtyard strictly via the open North Road
    #    (29.90,67.45 -> 29.55,65.90 -> 29.30,64.85 -> 31.10,64.90 -> 31.85,64.85 -> 31.85,66.20).

    # 6. Lv 3-5 Open Grind Loop: West/Southwest Deathknell (Skeletons, Duskbats, Young Scavengers)
    _add_chain(
        g,
        [
            (29.90, 67.45),
            (29.20, 68.15),
            (28.50, 68.80),
            (28.00, 67.90),
            (28.10, 66.60),
            (28.50, 65.50),
            (29.30, 64.85),
            (30.20, 64.80),
            (31.10, 64.90),
        ],
        kind="grind",
        min_lvl=3,
        max_lvl=5,
        closed=False,
    )
    # Close West loop via South road back to (29.90, 67.45)
    _add_chain(
        g,
        [(29.30, 64.85), (29.55, 65.90), (29.75, 66.75), (29.90, 67.45)],
        kind="grind",
        min_lvl=3,
        max_lvl=5,
    )

    # 7. Lv 4-5 Northwest Deathknell (Night Web Hollow exterior — open ground outside cave)
    _add_chain(
        g,
        [
            (29.30, 64.85),
            (28.80, 63.90),
            (28.20, 62.90),
            (27.85, 61.80),
            (28.60, 61.30),
            (29.60, 61.85),
            (30.65, 62.45),
            (31.50, 62.90),
            (32.15, 63.40),
        ],
        kind="grind",
        min_lvl=4,
        max_lvl=5,
    )

    # 8. Official 1.12 Deathknell Northeast Exit Road -> Brill
    #    Passes Calvin Montague (38.1, 56.8) -> Deathguard Simmer (41.0, 54.1) -> Gordo (46.0, 56.8) -> Brill (60.0, 52.2)
    _add_chain(
        g,
        [
            (33.55, 62.95),
            (34.40, 62.15),
            (35.30, 61.15),
            (36.20, 59.80),
            (37.15, 58.30),
            (38.10, 56.80),  # Calvin Montague / Deathknell Gate
            (39.50, 55.40),
            (41.00, 54.10),  # Deathguard Simmer
            (42.60, 54.80),
            (44.30, 55.80),
            (46.00, 56.80),  # Gordo road
            (48.00, 56.80),
            (50.00, 56.20),
            (52.00, 55.60),  # Cold Hearth Manor road
            (54.20, 55.00),
            (56.40, 54.20),
            (58.20, 53.20),
            (60.00, 52.20),  # Brill Town Center road
        ],
        kind="road",
        min_lvl=1,
        max_lvl=10,
        max_seg=0.55,
    )

    # 9. Lv 6-7 Open Grind Loop: Stillwater Pond / West Cold Hearth Plains
    _add_chain(
        g,
        [
            (48.00, 56.80),
            (48.00, 54.80),
            (48.30, 52.80),
            (49.50, 51.80),
            (51.00, 52.60),
            (51.60, 54.30),
            (50.00, 56.20),
        ],
        kind="grind",
        min_lvl=6,
        max_lvl=7,
        max_seg=0.55,
        closed=True,
    )

    # 10. Lv 8-10 Open Grind Loop: Brill North / Garren's Haunt Plains
    _add_chain(
        g,
        [
            (60.00, 52.20),
            (59.40, 50.20),
            (58.80, 48.20),
            (60.20, 46.80),
            (62.00, 47.40),
            (63.00, 49.00),
            (62.20, 50.80),
        ],
        kind="grind",
        min_lvl=8,
        max_lvl=10,
        max_seg=0.55,
        closed=True,
    )

    # 11. Repair & General Vendors (mod-playerbots RpgStrategy / WoWClassicGrindBot vendor loop)
    #     Deathknell: Archibald Kava / Joshua Kien near courtyard (32.30, 65.60)
    #     Brill: Mrs. Winters / Abigail Shiel in Brill (60.60, 52.30)
    vnd_dk = g.add_node(32.30, 65.60, kind="vendor", tag="vendor_deathknell", min_lvl=1, max_lvl=6)
    g.add_edge(yard.id, vnd_dk.id)
    brill_hub = g.nearest_node(60.00, 52.20)
    if brill_hub is not None:
        vnd_brill = g.add_node(60.60, 52.30, kind="vendor", tag="vendor_brill", min_lvl=5, max_lvl=10)
        g.add_edge(brill_hub.id, vnd_brill.id)

    return g


def main() -> int:
    out = REPO_ROOT / "profiles" / "wow-map" / "tirisfal.json"
    g = build_tirisfal_graph()
    g.save(out)
    edges = sum(len(v) for v in g.adj.values()) // 2
    by_kind = {}
    for n in g.nodes.values():
        by_kind[n.kind] = by_kind.get(n.kind, 0) + 1
    print(f"Generated {out}: {len(g.nodes)} nodes, {edges} edges, kinds={by_kind}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
