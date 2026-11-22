from __future__ import annotations

from PIL import Image


def crop_normalized(image: Image.Image, bbox: tuple[float, float, float, float]) -> Image.Image:
    """Crop a normalized [x_min, y_min, x_max, y_max] box from the original image."""
    if len(bbox) != 4:
        raise ValueError("bbox must contain four normalized coordinates")
    x_min, y_min, x_max, y_max = (float(value) for value in bbox)
    if x_min > x_max or y_min > y_max:
        raise ValueError("bbox coordinates are inverted")

    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError("image has no pixels")

    left = _edge(x_min, width)
    right = _edge(x_max, width)
    top = _edge(y_min, height)
    bottom = _edge(y_max, height)
    right = min(width, max(left + 1, right))
    bottom = min(height, max(top + 1, bottom))
    left = min(left, right - 1)
    top = min(top, bottom - 1)
    return image.crop((left, top, right, bottom))


def _edge(value: float, size: int) -> int:
    clamped = min(1.0, max(0.0, value))
    return min(size, max(0, round(clamped * size)))
