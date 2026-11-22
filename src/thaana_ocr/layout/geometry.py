from __future__ import annotations


def normalize_docling_bbox(bbox, page_width: float, page_height: float) -> tuple[float, float, float, float]:
    """Convert a Docling box to normalized top-left [x_min, y_min, x_max, y_max]."""
    if page_width <= 0 or page_height <= 0:
        raise ValueError("page size must be positive")

    left = _coord(bbox, "l", "left")
    right = _coord(bbox, "r", "right")
    top = _coord(bbox, "t", "top")
    bottom = _coord(bbox, "b", "bottom")
    origin = _origin_name(bbox)

    x_min = min(left, right) / page_width
    x_max = max(left, right) / page_width
    if "BOTTOMLEFT" in origin:
        y_min = (page_height - max(top, bottom)) / page_height
        y_max = (page_height - min(top, bottom)) / page_height
    else:
        y_min = min(top, bottom) / page_height
        y_max = max(top, bottom) / page_height

    return tuple(_clamp(value) for value in (x_min, y_min, x_max, y_max))


def intersection_over_union(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    x_min = max(left[0], right[0])
    y_min = max(left[1], right[1])
    x_max = min(left[2], right[2])
    y_max = min(left[3], right[3])
    if x_max <= x_min or y_max <= y_min:
        return 0.0
    intersection = (x_max - x_min) * (y_max - y_min)
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = area_left + area_right - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def center_inside(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
) -> bool:
    center_x = (inner[0] + inner[2]) / 2
    center_y = (inner[1] + inner[3]) / 2
    return outer[0] <= center_x <= outer[2] and outer[1] <= center_y <= outer[3]


def _coord(bbox, *names: str) -> float:
    for name in names:
        if isinstance(bbox, dict) and name in bbox:
            return float(bbox[name])
        if hasattr(bbox, name):
            return float(getattr(bbox, name))
    raise ValueError(f"bbox is missing coordinates {names}")


def _origin_name(bbox) -> str:
    origin = bbox.get("coord_origin", "BOTTOMLEFT") if isinstance(bbox, dict) else getattr(
        bbox, "coord_origin", "BOTTOMLEFT"
    )
    name = getattr(origin, "value", origin)
    return str(name).split(".")[-1].upper()


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))
