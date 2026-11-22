import pytest
from PIL import Image

from thaana_ocr.preprocessing.crops import crop_normalized


def test_crop_uses_normalized_top_left_coordinates():
    image = Image.new("RGB", (100, 100), "white")
    image.putpixel((10, 20), (1, 2, 3))

    crop = crop_normalized(image, (0.1, 0.2, 0.5, 0.6))

    assert crop.size == (40, 40)
    assert crop.getpixel((0, 0)) == (1, 2, 3)


def test_crop_rejects_inverted_boxes():
    image = Image.new("RGB", (10, 10), "white")
    with pytest.raises(ValueError):
        crop_normalized(image, (0.8, 0.1, 0.2, 0.4))
