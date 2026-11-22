from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class LayoutRegion:
    region_id: str
    label: str
    bbox: tuple[float, float, float, float]  # normalized x1,y1,x2,y2
    confidence: float = 1.0
    column_id: str | None = None
    reading_order: int | None = None
    text: str = ""


class LayoutDetector(Protocol):
    def detect(self, image) -> list[LayoutRegion]:
        """Return regions in original-image normalized coordinates."""
        ...
