from __future__ import annotations

from thaana_ocr.layout.docling import convert_pil, page_sizes
from thaana_ocr.layout.geometry import center_inside, intersection_over_union, normalize_docling_bbox
from thaana_ocr.tables.base import TableCell, TableResult


class DoclingTableRecognizer:
    """Table-structure adapter. Cell text is left blank when a cell box exists."""

    def __init__(self):
        from thaana_ocr.layout.docling import _converter
        _converter()

    def recognize(self, image, region_bbox=None) -> list[TableResult]:
        document = convert_pil(image)
        width, height = image.size
        tables = tables_from_document(document, (float(width), float(height)))
        return select_tables(tables, region_bbox)


def tables_from_document(document, fallback_size: tuple[float, float]) -> list[TableResult]:
    sizes = page_sizes(document, fallback_size)
    results: list[TableResult] = []
    for index, table in enumerate(getattr(document, "tables", None) or []):
        provenance = _table_provenance(table)
        page_no = provenance[1] if provenance else 1
        width, height = sizes.get(page_no, fallback_size)
        cells = [
            _cell_from_docling(cell, width, height)
            for cell in _table_cells(table)
        ]
        bbox = _table_bbox(table, cells, width, height, provenance)
        table_id = str(getattr(table, "id", None) or f"t{index}")
        results.append(TableResult(table_id=table_id, bbox=bbox, cells=cells))
    return results


def select_tables(tables: list[TableResult], region_bbox) -> list[TableResult]:
    if region_bbox is None:
        return list(tables)
    region = tuple(region_bbox)
    selected = []
    for table in tables:
        if center_inside(table.bbox, region) or intersection_over_union(table.bbox, region) >= 0.3:
            selected.append(table)
    return selected


def _table_cells(table):
    data = getattr(table, "data", None)
    if data is None and isinstance(table, dict):
        data = table.get("data")
    if data is None:
        return []
    cells = getattr(data, "table_cells", None)
    if cells is None and isinstance(data, dict):
        cells = data.get("table_cells", [])
    return list(cells or [])


def _cell_from_docling(cell, page_width: float, page_height: float) -> TableCell:
    raw_bbox = cell.get("bbox") if isinstance(cell, dict) else getattr(cell, "bbox", None)
    bbox = None
    if raw_bbox is not None:
        bbox = normalize_docling_bbox(raw_bbox, page_width, page_height)
    source_text = cell.get("text", "") if isinstance(cell, dict) else getattr(cell, "text", "")
    text = "" if bbox is not None else str(source_text or "")
    row = _int_attr(cell, "start_row_offset_idx", 0)
    column = _int_attr(cell, "start_col_offset_idx", 0)
    return TableCell(
        text=text,
        row=row,
        column=column,
        bbox=bbox,
        row_span=max(1, _int_attr(cell, "row_span", 1)),
        col_span=max(1, _int_attr(cell, "col_span", 1)),
    )


def _table_bbox(table, cells: list[TableCell], page_width: float, page_height: float, provenance):
    if provenance is not None:
        return normalize_docling_bbox(provenance[0], page_width, page_height)
    boxes = [cell.bbox for cell in cells if cell.bbox is not None]
    if not boxes:
        return (0.0, 0.0, 1.0, 1.0)
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _table_provenance(table):
    prov = table.get("prov") if isinstance(table, dict) else getattr(table, "prov", None)
    if not prov:
        return None
    first = prov[0]
    bbox = first.get("bbox") if isinstance(first, dict) else getattr(first, "bbox", None)
    if bbox is None:
        return None
    page_no = first.get("page_no", 1) if isinstance(first, dict) else getattr(first, "page_no", 1)
    return bbox, int(page_no or 1)


def _int_attr(cell, name: str, default: int) -> int:
    value = cell.get(name, default) if isinstance(cell, dict) else getattr(cell, name, default)
    if value is None:
        return default
    return int(value)
