from __future__ import annotations

from thaana_ocr.evaluation.text import normalize_thaana
from thaana_ocr.tables.base import TableResult


def teds(reference, hypothesis, structure_only: bool = False) -> float:
    """Tree-edit distance similarity for one table, in the range 0 to 1."""
    left = _to_tree(reference, structure_only)
    right = _to_tree(hypothesis, structure_only)
    distance = _edit_distance(left, right)
    denom = max(_size(left), _size(right))
    if denom == 0:
        return 1.0
    return max(0.0, 1.0 - (distance / denom))


def mean_teds(references, hypotheses, structure_only: bool = False) -> float | None:
    """Average TEDS after pairing tables. None when both pages have no tables."""
    if not references and not hypotheses:
        return None
    pairs = _pair_tables(list(references), list(hypotheses))
    if not pairs:
        return None
    scores = [teds(reference, hypothesis, structure_only) for reference, hypothesis in pairs]
    return sum(scores) / len(scores)


def _pair_tables(references: list, hypotheses: list) -> list[tuple]:
    if not references and not hypotheses:
        return []
    remaining = list(hypotheses)
    pairs = []
    for reference in references:
        match_index = _best_match(reference, remaining)
        if match_index is None:
            pairs.append((reference, {"rows": []}))
            continue
        pairs.append((reference, remaining.pop(match_index)))
    for hypothesis in remaining:
        pairs.append(({"rows": []}, hypothesis))
    return pairs


def _best_match(reference, hypotheses: list) -> int | None:
    if not hypotheses:
        return None
    ref_bbox = _bbox(reference)
    if ref_bbox is None:
        return 0
    best_index = 0
    best_score = -1.0
    for index, hypothesis in enumerate(hypotheses):
        hyp_bbox = _bbox(hypothesis)
        score = _iou(ref_bbox, hyp_bbox) if hyp_bbox is not None else 0.0
        if score > best_score:
            best_score = score
            best_index = index
    return best_index


def _to_tree(table, structure_only: bool):
    rows = _table_rows(table)
    row_nodes = []
    for row in rows:
        cells = []
        for cell in row:
            rowspan = int(cell.get("row_span") or 1)
            colspan = int(cell.get("col_span") or 1)
            label = f"td[{rowspan},{colspan}]"
            if not structure_only:
                label = f"{label}:{normalize_thaana(str(cell.get('text') or ''))}"
            cells.append(_Node(label))
        row_nodes.append(_Node("tr", cells))
    return _Node("table", row_nodes)


def _table_rows(table) -> list[list[dict]]:
    if isinstance(table, TableResult):
        return _group_cells([
            {
                "text": cell.text,
                "row": cell.row,
                "column": cell.column,
                "row_span": cell.row_span,
                "col_span": cell.col_span,
            }
            for cell in table.cells
        ])
    if isinstance(table, dict) and table.get("rows"):
        return [list(row.get("cells", [])) for row in table["rows"]]
    if isinstance(table, dict) and table.get("cells"):
        return _group_cells(table["cells"])
    return []


def _group_cells(cells: list[dict]) -> list[list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for cell in cells:
        grouped.setdefault(int(cell.get("row", 0)), []).append(cell)
    return [
        sorted(grouped[row], key=lambda cell: int(cell.get("column", 0)))
        for row in sorted(grouped)
    ]


def _bbox(table):
    if isinstance(table, TableResult):
        return tuple(table.bbox)
    if isinstance(table, dict) and table.get("bbox"):
        return tuple(table["bbox"])
    return None


def _iou(left, right) -> float:
    x_min = max(left[0], right[0])
    y_min = max(left[1], right[1])
    x_max = min(left[2], right[2])
    y_max = min(left[3], right[3])
    if x_max <= x_min or y_max <= y_min:
        return 0.0
    intersection = (x_max - x_min) * (y_max - y_min)
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = area_left + area_right - intersection
    if union <= 0:
        return 0.0
    return intersection / union


class _Node:
    def __init__(self, name: str, children: list | None = None):
        self.name = name
        self.children = children or []


def _size(node: _Node) -> int:
    return 1 + sum(_size(child) for child in node.children)


def _edit_distance(left: _Node, right: _Node) -> float:
    from apted import APTED, Config

    class _Cost(Config):
        def rename(self, node1, node2):
            return 0 if node1.name == node2.name else 1

        def children(self, node):
            return node.children

    return float(APTED(left, right, _Cost()).compute_edit_distance())
