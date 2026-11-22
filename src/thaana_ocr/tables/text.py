from __future__ import annotations

from thaana_ocr.tables.base import TableResult


def table_to_plaintext(table) -> str:
    """Render a table as row-wise cell text. Strings are not reversed."""
    lines = []
    for row in _rows(table):
        lines.append("\t".join(str(cell.get("text", "") or "") for cell in row))
    return "\n".join(lines)


def _rows(table) -> list[list[dict]]:
    if isinstance(table, TableResult):
        return _rows_from_cells([
            {
                "text": cell.text,
                "row": cell.row,
                "column": cell.column,
            }
            for cell in table.cells
        ])
    if isinstance(table, dict) and table.get("rows"):
        return [
            [dict(cell) for cell in row.get("cells", [])]
            for row in table["rows"]
        ]
    if isinstance(table, dict) and table.get("cells"):
        return _rows_from_cells(table["cells"])
    return []


def _rows_from_cells(cells: list[dict]) -> list[list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for cell in cells:
        grouped.setdefault(int(cell.get("row", 0)), []).append(cell)
    rows = []
    for row_index in sorted(grouped):
        rows.append(sorted(grouped[row_index], key=lambda cell: int(cell.get("column", 0))))
    return rows
