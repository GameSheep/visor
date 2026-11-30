from pathlib import Path

import cv2
import numpy as np

from autogame.games.artifacts import GameArtifacts
from autogame.games.control import StableSignal
from autogame.games.navigation import fit_projected_loop


def test_broad_ribbon_alignment_uses_outline_when_the_center_has_no_edge():
    points = np.array([(0, 0), (36, -3), (63, -22), (81, -12), (109, 8), (116, 45),
                       (79, 71), (41, 64), (15, 77), (-8, 52), (-18, 31)], dtype=np.float32)
    halfwidths = np.full(len(points), 6.5, dtype=np.float32)
    heights = np.zeros_like(halfwidths)
    projected = (points - points.min(axis=0)) * 0.83 + (13, 42)
    tone = np.full((179, 140), 0.48, dtype=np.float32)
    cv2.polylines(tone, [np.rint(projected).astype(np.int32)], True, 0.72, 9)
    center_support = np.zeros_like(tone)
    matched = fit_projected_loop(points, halfwidths, heights, center_support=center_support, tone=tone)
    assert matched is not None
    assert np.max(np.abs(matched.points - projected)) < 4.0
    assert fit_projected_loop(points, halfwidths, heights, center_support=center_support, tone=np.full_like(tone, 0.78)) is None


def test_game_scene_import_keeps_existing_files_and_other_scopes_separate(tmp_path: Path):
    legacy = tmp_path / "strategy_evolution" / "old"
    legacy.mkdir(parents=True)
    legacy_file = legacy / "champion.json"
    legacy_file.write_text("old", encoding="utf-8")
    racing = GameArtifacts(tmp_path, "racing")
    track = racing.scene("tracks", "coast")
    combat = GameArtifacts(tmp_path, "combat")
    room = combat.scene("maps", "coast")

    GameArtifacts.import_legacy(track, legacy, ("champion.json",))
    assert (track / "champion.json").read_text(encoding="utf-8") == "old"
    (track / "champion.json").write_text("new", encoding="utf-8")
    GameArtifacts.import_legacy(track, legacy, ("champion.json",))
    assert (track / "champion.json").read_text(encoding="utf-8") == "new"
    assert legacy_file.read_text(encoding="utf-8") == "old"
    assert not room.exists()


def test_stability_distinguishes_waiting_from_a_new_game_state():
    signal = StableSignal()
    assert signal.observe(("room-1", 4), now=1.0) == 0.0
    assert signal.observe(("room-1", 4), now=2.5) == 1.5
    assert signal.observe(("room-1", 3), now=3.0) == 0.0
    assert signal.observe(("room-2", 3), now=3.75) == 0.0
