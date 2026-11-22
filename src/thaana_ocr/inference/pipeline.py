from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone

from thaana_ocr.layout.base import LayoutRegion
from thaana_ocr.layout.noop import NoOpLayoutDetector
from thaana_ocr.layout.reading_order import order_regions
from thaana_ocr.preprocessing.crops import crop_normalized
from thaana_ocr.preprocessing.images import load_image
from thaana_ocr.tables.base import TableCell, TableResult
from thaana_ocr.tables.noop import NoOpTableRecognizer
from thaana_ocr.tables.text import table_to_plaintext


_LAYOUT_WARNING = "NoOpLayoutDetector is active; region detection is not implemented."
_TABLE_WARNING = "NoOpTableRecognizer is active; table structure extraction is not implemented."
_ALIGNMENT_WARNING = "Full-page OCR text is not yet aligned to individual layout regions."


class ThaanaOCRPipeline:
    def __init__(self, ocr_backend, layout_detector=None, table_recognizer=None):
        self.ocr = ocr_backend
        self.layout = layout_detector or NoOpLayoutDetector()
        self.tables = table_recognizer or NoOpTableRecognizer()

    def process(self, image_path: str) -> dict:
        image = load_image(image_path)
        detected = order_regions(self.layout.detect(image))
        warnings = _warnings(self.layout, self.tables)

        if isinstance(self.layout, NoOpLayoutDetector):
            text = self.ocr.recognize(image)
            regions = [replace(region, text=text) for region in detected]
            table_results = self.tables.recognize(image)
        else:
            regions, table_results = self._recognize_regions(image, detected)
            text = "\n\n".join(
                region.text.strip() for region in regions if region.text.strip()
            )

        return {
            "source_image": str(image_path),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "language": "dv",
            "script": "Thaana",
            "direction": "rtl",
            "text": text,
            "regions": [_jsonable(asdict(region)) for region in regions],
            "tables": [_jsonable(_table_dict(table)) for table in table_results],
            "warnings": warnings,
        }

    def _recognize_regions(self, image, regions: list[LayoutRegion]):
        filled_regions: list[LayoutRegion] = []
        table_results: list[TableResult] = []
        for region in regions:
            if region.label == "image":
                filled_regions.append(replace(region, text=""))
                continue
            if region.label == "table":
                found = self.tables.recognize(image, region.bbox)
                if found:
                    filled = [self._fill_table(image, table) for table in found]
                    table_results.extend(filled)
                    text = "\n\n".join(
                        part for part in (table_to_plaintext(table) for table in filled) if part
                    )
                    filled_regions.append(replace(region, text=text))
                    continue
            crop = crop_normalized(image, region.bbox)
            filled_regions.append(replace(region, text=self.ocr.recognize(crop)))
        return filled_regions, table_results

    def _fill_table(self, image, table: TableResult) -> TableResult:
        cells: list[TableCell] = []
        for cell in table.cells:
            text = cell.text
            if cell.bbox is not None and not text:
                text = self.ocr.recognize(crop_normalized(image, cell.bbox))
            cells.append(replace(cell, text=text))
        return replace(table, cells=cells)


def _warnings(layout, tables) -> list[str]:
    warnings = []
    if isinstance(layout, NoOpLayoutDetector):
        warnings.append(_LAYOUT_WARNING)
    if isinstance(tables, NoOpTableRecognizer):
        warnings.append(_TABLE_WARNING)
    if isinstance(layout, NoOpLayoutDetector):
        warnings.append(_ALIGNMENT_WARNING)
    return warnings


def _table_dict(table: TableResult) -> dict:
    return {
        "table_id": table.table_id,
        "bbox": table.bbox,
        "cells": [asdict(cell) for cell in table.cells],
    }


def _jsonable(value):
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value
