"""Filesystem scopes for game-wide state and scene-specific evidence."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from ..atomic import atomic_write_bytes, file_lock


def scope_id(name: str) -> str:
    if re.fullmatch(r"[\w-]{1,64}", name) is None:
        raise ValueError(f"Invalid game or scene identifier: {name!r}")
    return name


class GameArtifacts:
    def __init__(self, knowledge_root: Path, game: str) -> None:
        self.directory = knowledge_root / "games" / scope_id(game)

    def scene(self, collection: str, name: str) -> Path:
        return self.directory / scope_id(collection) / scope_id(name)

    @staticmethod
    def load_scene_json(scene_dir: Path | str, filename: str) -> dict[str, Any] | None:
        """Safely load an optional per-scene JSON config (e.g. `track_profile.json`)."""
        if Path(filename).name != filename:
            raise ValueError(f"Scene config filename must be single-segment: {filename!r}")
        path = Path(scene_dir) / filename
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def import_legacy(destination: Path, source: Path, filenames: Iterable[str]) -> None:
        """Seed a scope from the old layout without replacing an artifact already in use."""
        marker = destination / ".legacy-imported"
        if marker.exists() or not source.is_dir():
            return
        destination.mkdir(parents=True, exist_ok=True)
        with file_lock(destination / ".migration.lock"):
            if marker.exists():
                return
            for name in filenames:
                if Path(name).name == name and (source / name).is_file() and not (destination / name).exists():
                    atomic_write_bytes(destination / name, (source / name).read_bytes())
            atomic_write_bytes(marker, b"migrated\n")
