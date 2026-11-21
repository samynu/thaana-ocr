from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class TableCell:
    text: str = ""
    row: int = 0
    column: int = 0
    bbox: tuple[float, float, float, float] | None = None
    row_span: int = 1
    col_span: int = 1


@dataclass
class TableResult:
    table_id: str
    bbox: tuple[float, float, float, float]
    cells: list[TableCell]


class TableRecognizer(Protocol):
    def recognize(self, image, region_bbox=None) -> list[TableResult]:
        ...
