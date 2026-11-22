from __future__ import annotations

from thaana_ocr.tables.noop import NoOpTableRecognizer


def build_table_recognizer(backend: str = "noop"):
    if backend == "noop":
        return NoOpTableRecognizer()
    if backend == "docling":
        from thaana_ocr.tables.docling import DoclingTableRecognizer
        return DoclingTableRecognizer()
    raise ValueError(f"Unknown table backend {backend!r}. Choose noop or docling.")
