from __future__ import annotations

from dataclasses import replace

from .base import LayoutRegion


_HEADER_LABELS = {"header", "page_header"}
_FOOTER_LABELS = {"footer", "page_footer"}
_FULL_WIDTH = 0.6
_COLUMN_OVERLAP = 0.5


def assign_reading_order(regions: list[LayoutRegion]) -> list[LayoutRegion]:
    """
    Order regions for an RTL page.

    Full-width headers come first and full-width footers last. The remaining
    regions are clustered into columns by horizontal overlap, columns are read
    right to left, and regions inside a column are read top to bottom.
    Region text is copied unchanged.
    """
    headers = []
    footers = []
    body = []
    for region in regions:
        if _is_full_width(region) and region.label in _HEADER_LABELS:
            headers.append(region)
        elif _is_full_width(region) and region.label in _FOOTER_LABELS:
            footers.append(region)
        else:
            body.append(region)

    ordered: list[tuple[LayoutRegion, str | None]] = []
    for region in sorted(headers, key=_top_then_left):
        ordered.append((region, None))
    for column_index, column in enumerate(_columns_right_to_left(body)):
        column_id = f"column_{column_index}"
        for region in sorted(column, key=_top_then_left):
            ordered.append((region, column_id))
    for region in sorted(footers, key=_top_then_left):
        ordered.append((region, None))

    return [
        replace(region, reading_order=index, column_id=column_id)
        for index, (region, column_id) in enumerate(ordered)
    ]


def order_regions(regions: list[LayoutRegion]) -> list[LayoutRegion]:
    """Keep an explicit reading order when every region already has one."""
    if regions and all(region.reading_order is not None for region in regions):
        return sorted(regions, key=lambda region: int(region.reading_order))
    return assign_reading_order(regions)


def _is_full_width(region: LayoutRegion) -> bool:
    x_min, _, x_max, _ = region.bbox
    return (x_max - x_min) >= _FULL_WIDTH


def _top_then_left(region: LayoutRegion) -> tuple[float, float]:
    return (region.bbox[1], region.bbox[0])


def _columns_right_to_left(regions: list[LayoutRegion]) -> list[list[LayoutRegion]]:
    columns: list[_Column] = []
    seeded = sorted(regions, key=lambda region: -_center_x(region))
    for region in seeded:
        for column in columns:
            if column.accepts(region):
                column.add(region)
                break
        else:
            columns.append(_Column(region))
    return [column.regions for column in columns]


def _center_x(region: LayoutRegion) -> float:
    return (region.bbox[0] + region.bbox[2]) / 2


class _Column:
    def __init__(self, region: LayoutRegion):
        self.regions = [region]
        self.x_min = region.bbox[0]
        self.x_max = region.bbox[2]

    def accepts(self, region: LayoutRegion) -> bool:
        return _overlap_fraction(
            (self.x_min, self.x_max),
            (region.bbox[0], region.bbox[2]),
        ) >= _COLUMN_OVERLAP

    def add(self, region: LayoutRegion) -> None:
        self.regions.append(region)
        self.x_min = min(self.x_min, region.bbox[0])
        self.x_max = max(self.x_max, region.bbox[2])


def _overlap_fraction(left: tuple[float, float], right: tuple[float, float]) -> float:
    overlap = max(0.0, min(left[1], right[1]) - max(left[0], right[0]))
    narrower = min(left[1] - left[0], right[1] - right[0])
    if narrower <= 0:
        return 0.0
    return overlap / narrower
