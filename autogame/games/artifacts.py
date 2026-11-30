"""Filesystem scopes for game-wide state and scene-specific evidence."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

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
