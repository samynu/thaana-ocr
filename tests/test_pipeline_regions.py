import json

from PIL import Image

from thaana_ocr.inference.pipeline import ThaanaOCRPipeline
from thaana_ocr.layout.base import LayoutRegion
from thaana_ocr.tables.base import TableCell, TableResult


class ColorOCR:
    def recognize(self, image, prompt=None):
        pixel = image.getpixel((0, 0))
        if pixel == (255, 0, 0):
            return "right"
        if pixel == (0, 0, 255):
            return "left"
        return "cell"


class TwoColumnLayout:
    def detect(self, image):
        return [
            LayoutRegion("left", "paragraph", (0.0, 0.0, 0.5, 1.0), reading_order=1),
            LayoutRegion("right", "paragraph", (0.5, 0.0, 1.0, 1.0), reading_order=0),
        ]


class TableLayout:
    def detect(self, image):
        return [LayoutRegion("table", "table", (0.0, 0.0, 1.0, 1.0), reading_order=0)]


class OneCell:
    def recognize(self, image, region_bbox=None):
        return [TableResult(
            "t1",
            (0.0, 0.0, 0.5, 0.5),
            [TableCell(text="", row=0, column=0, bbox=(0.0, 0.0, 0.25, 0.25))],
        )]


def test_region_text_follows_reading_order(tmp_path):
    image = Image.new("RGB", (40, 20), (0, 0, 255))
    for x in range(20, 40):
        for y in range(20):
            image.putpixel((x, y), (255, 0, 0))
    path = tmp_path / "page.png"
    image.save(path)

    result = ThaanaOCRPipeline(ColorOCR(), TwoColumnLayout(), OneCell()).process(path)

    assert result["text"] == "right\n\nleft"
    assert result["regions"][0]["text"] == "right"
    assert result["warnings"] == []
    json.dumps(result)


def test_table_cells_are_filled_by_the_ocr_backend(tmp_path):
    path = tmp_path / "page.png"
    Image.new("RGB", (20, 20), "white").save(path)

    result = ThaanaOCRPipeline(ColorOCR(), TableLayout(), OneCell()).process(path)

    assert result["tables"][0]["cells"][0]["text"] == "cell"
    assert result["text"] == "cell"
    assert result["warnings"] == []


def test_noop_adapters_keep_the_placeholder_warnings(tmp_path):
    path = tmp_path / "page.png"
    Image.new("RGB", (20, 20), "white").save(path)

    class PageOCR:
        def recognize(self, image, prompt=None):
            return "ދިވެހި"

    result = ThaanaOCRPipeline(PageOCR()).process(path)

    assert result["text"] == "ދިވެހި"
    assert result["warnings"] == [
        "NoOpLayoutDetector is active; region detection is not implemented.",
        "NoOpTableRecognizer is active; table structure extraction is not implemented.",
        "Full-page OCR text is not yet aligned to individual layout regions.",
    ]
