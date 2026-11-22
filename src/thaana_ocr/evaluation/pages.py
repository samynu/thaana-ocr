from __future__ import annotations

from thaana_ocr.layout.geometry import intersection_over_union
from thaana_ocr.tables.text import table_to_plaintext


def page_plaintext(record: dict) -> str:
    """Reading-order transcription. Thaana stays in logical Unicode order."""
    blocks = sorted(record.get("blocks") or [], key=lambda block: block.get("reading_order", 0))
    tables = list(record.get("tables") or [])
    used: set[int] = set()
    parts: list[str] = []

    for block in blocks:
        if block.get("type") == "image":
            continue
        if block.get("type") == "table":
            match = _match_table(block, tables, used)
            if match is not None:
                used.add(id(match))
                rendered = table_to_plaintext(match)
                if rendered:
                    parts.append(rendered)
            elif block.get("text"):
                parts.append(block["text"])
            continue
        text = block.get("text") or ""
        if text:
            parts.append(text)

    for table in tables:
        if id(table) in used:
            continue
        rendered = table_to_plaintext(table)
        if rendered:
            parts.append(rendered)
    return "\n\n".join(parts)


def _match_table(block: dict, tables: list, used: set[int]):
    best = None
    best_score = 0.5
    block_bbox = block.get("bbox")
    for table in tables:
        if id(table) in used:
            continue
        table_bbox = table.get("bbox") if isinstance(table, dict) else None
        if block_bbox and table_bbox:
            score = intersection_over_union(tuple(block_bbox), tuple(table_bbox))
            if score > best_score:
                best = table
                best_score = score
    if best is not None:
        return best
    unused = [table for table in tables if id(table) not in used]
    if len(unused) == 1:
        return unused[0]
    return None
