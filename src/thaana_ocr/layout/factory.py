from __future__ import annotations

from thaana_ocr.layout.noop import NoOpLayoutDetector


def build_layout_detector(backend: str = "noop"):
    if backend == "noop":
        return NoOpLayoutDetector()
    if backend == "docling":
        from thaana_ocr.layout.docling import DoclingLayoutDetector
        return DoclingLayoutDetector()
    raise ValueError(f"Unknown layout backend {backend!r}. Choose noop or docling.")
