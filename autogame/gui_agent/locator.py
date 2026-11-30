"""4-tier self-healing element resolver inspired by uiu-agent/smart_interact.py."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class LocatedElement:
    tier: str  # "uia" | "ocr" | "icon_anchor" | "icon_template"
    name: str
    cx: int
    cy: int
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    score: float = 1.0


@dataclass
class ResolutionResult:
    found: bool
    element: LocatedElement | None = None
    attempts: list[str] = field(default_factory=list)


class ElementResolver:
    """Resolves high-level element targets via UIA -> OCR -> Icon Anchor -> Icon Template."""

    def __init__(
        self,
        *,
        uia_finder: Callable[[str], LocatedElement | None] | None = None,
        ocr_finder: Callable[[str], LocatedElement | None] | None = None,
        anchor_finder: Callable[[str], LocatedElement | None] | None = None,
        template_finder: Callable[[str], LocatedElement | None] | None = None,
    ) -> None:
        self.uia_finder = uia_finder
        self.ocr_finder = ocr_finder
        self.anchor_finder = anchor_finder
        self.template_finder = template_finder

    def resolve(self, target: str, *, chain: tuple[str, ...] = ("uia", "ocr", "icon_anchor", "icon_template")) -> ResolutionResult:
        attempts: list[str] = []
        finders: dict[str, Callable[[str], LocatedElement | None] | None] = {
            "uia": self.uia_finder,
            "ocr": self.ocr_finder,
            "icon_anchor": self.anchor_finder,
            "icon_template": self.template_finder,
        }
        for tier in chain:
            fn = finders.get(tier)
            if fn is None:
                continue
            try:
                elem = fn(target)
                if elem is not None:
                    attempts.append(f"{tier}: 命中 '{elem.name}' @ ({elem.cx}, {elem.cy})")
                    return ResolutionResult(found=True, element=elem, attempts=attempts)
                attempts.append(f"{tier}: 未找到 '{target}'")
            except Exception as exc:  # noqa: BLE001
                attempts.append(f"{tier}: 异常 {type(exc).__name__}: {exc}")
        return ResolutionResult(found=False, element=None, attempts=attempts)
