from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone

from thaana_ocr.layout.noop import NoOpLayoutDetector
from thaana_ocr.tables.noop import NoOpTableRecognizer
from thaana_ocr.preprocessing.images import load_image


class ThaanaOCRPipeline:
    def __init__(self, ocr_backend, layout_detector=None, table_recognizer=None):
        self.ocr = ocr_backend
        self.layout = layout_detector or NoOpLayoutDetector()
        self.tables = table_recognizer or NoOpTableRecognizer()

    def process(self, image_path: str) -> dict:
        image = load_image(image_path)
        regions = self.layout.detect(image)
        text = self.ocr.recognize(image)
        table_results = self.tables.recognize(image)

        return {
            "source_image": str(image_path),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "language": "dv",
            "script": "Thaana",
            "direction": "rtl",
            "text": text,
            "regions": [asdict(region) for region in regions],
            "tables": [
                {
                    "table_id": table.table_id,
                    "bbox": table.bbox,
                    "cells": [asdict(cell) for cell in table.cells],
                }
                for table in table_results
            ],
            "warnings": [
                "NoOpLayoutDetector is active; region detection is not implemented.",
                "NoOpTableRecognizer is active; table structure extraction is not implemented.",
                "Full-page OCR text is not yet aligned to individual layout regions.",
            ],
        }
