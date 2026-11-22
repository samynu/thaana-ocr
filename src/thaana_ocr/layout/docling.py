from __future__ import annotations

import tempfile
from pathlib import Path

from thaana_ocr.layout.base import LayoutRegion
from thaana_ocr.layout.geometry import normalize_docling_bbox
from thaana_ocr.layout.reading_order import assign_reading_order


LABEL_MAP = {
    "title": "heading",
    "section_header": "heading",
    "heading": "heading",
    "text": "paragraph",
    "paragraph": "paragraph",
    "list_item": "list",
    "caption": "caption",
    "footnote": "footnote",
    "page_header": "header",
    "header": "header",
    "page_footer": "footer",
    "footer": "footer",
    "picture": "image",
    "figure": "image",
    "chart": "image",
    "image": "image",
    "table": "table",
    "form": "form_field",
    "key_value_region": "form_field",
    "checkbox_selected": "form_field",
    "checkbox_unselected": "form_field",
    "field_region": "form_field",
    "field_heading": "form_field",
    "field_item": "form_field",
    "field_key": "form_field",
    "field_value": "form_field",
    "field_hint": "form_field",
    "handwritten_text": "paragraph",
    "formula": "other",
    "code": "other",
}

_CONVERTER = None
_CACHE: dict[str, object] = {"key": None, "document": None}


def map_docling_label(label) -> str:
    name = getattr(label, "value", label)
    name = str(name).split(".")[-1].lower()
    return LABEL_MAP.get(name, "other")


def convert_pil(image):
    """Convert one PIL image, reusing the last result when the same object is passed again."""
    key = id(image)
    if _CACHE["key"] == key and _CACHE["document"] is not None:
        return _CACHE["document"]
    document = _convert_uncached(image)
    _CACHE["key"] = key
    _CACHE["document"] = document
    return document


def clear_conversion_cache() -> None:
    _CACHE["key"] = None
    _CACHE["document"] = None


def regions_from_document(document, fallback_size: tuple[float, float]) -> list[LayoutRegion]:
    sizes = page_sizes(document, fallback_size)
    regions: list[LayoutRegion] = []
    for index, item in enumerate(_iter_items(document)):
        provenance = _provenance(item)
        if provenance is None:
            continue
        bbox_raw, page_no = provenance
        width, height = sizes.get(page_no, fallback_size)
        regions.append(LayoutRegion(
            region_id=f"r{index}",
            label=map_docling_label(_label(item)),
            bbox=normalize_docling_bbox(bbox_raw, width, height),
        ))
    return regions


def layout_from_document(document, fallback_size: tuple[float, float]) -> list[LayoutRegion]:
    return assign_reading_order(regions_from_document(document, fallback_size))


class DoclingLayoutDetector:
    """Layout adapter. Docling is imported only when this detector is constructed."""

    def __init__(self):
        _converter()

    def detect(self, image) -> list[LayoutRegion]:
        document = convert_pil(image)
        width, height = image.size
        return layout_from_document(document, (float(width), float(height)))


def _convert_uncached(image):
    path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            path = Path(handle.name)
        image.save(path, format="PNG")
        result = _converter().convert(str(path))
    finally:
        if path is not None:
            path.unlink(missing_ok=True)

    document = getattr(result, "document", None)
    if document is None:
        status = getattr(result, "status", "unknown")
        raise RuntimeError(f"Docling conversion failed: {status}")
    return document


def _converter():
    global _CONVERTER
    if _CONVERTER is None:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:
            raise RuntimeError(
                "Docling is not installed. Sync the env/mac environment or select the noop layout backend."
            ) from exc
        _CONVERTER = DocumentConverter()
    return _CONVERTER


def page_sizes(document, fallback_size: tuple[float, float]) -> dict[int, tuple[float, float]]:
    sizes = {1: fallback_size}
    pages = getattr(document, "pages", None) or {}
    for key, page in pages.items():
        size = getattr(page, "size", None)
        if size is None and isinstance(page, dict):
            size = page.get("size")
        if size is None:
            continue
        width = getattr(size, "width", None)
        height = getattr(size, "height", None)
        if isinstance(size, dict):
            width = size.get("width", width)
            height = size.get("height", height)
        if not width or not height:
            continue
        page_no = getattr(page, "page_no", None)
        if page_no is None and isinstance(page, dict):
            page_no = page.get("page_no", key)
        if page_no is None:
            page_no = key
        sizes[int(page_no)] = (float(width), float(height))
    return sizes


def _iter_items(document):
    if hasattr(document, "iterate_items"):
        iterator = document.iterate_items
        try:
            from docling_core.types.doc.document import ContentLayer
            pairs = iterator(included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE})
        except Exception:
            pairs = iterator()
        return [pair[0] if isinstance(pair, tuple) else pair for pair in pairs]
    if hasattr(document, "items"):
        return list(document.items)
    return []


def _label(item):
    if isinstance(item, dict):
        return item.get("label", "other")
    return getattr(item, "label", "other")


def _provenance(item):
    prov = item.get("prov") if isinstance(item, dict) else getattr(item, "prov", None)
    if not prov:
        return None
    first = prov[0]
    bbox = first.get("bbox") if isinstance(first, dict) else getattr(first, "bbox", None)
    if bbox is None:
        return None
    page_no = first.get("page_no", 1) if isinstance(first, dict) else getattr(first, "page_no", 1)
    return bbox, int(page_no or 1)
