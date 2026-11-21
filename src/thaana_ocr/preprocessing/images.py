from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageOps


def load_image(path: str | Path) -> Image.Image:
    """Load an image with EXIF orientation applied; preserve the original file."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def resize_longest_side(image: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        raise ValueError("max_side must be positive")
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image.copy()
    scale = max_side / longest
    return image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
