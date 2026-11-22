from thaana_ocr.evaluation.tables import mean_teds, teds


def _table(text, row_span=1):
    return {
        "bbox": [0.1, 0.1, 0.5, 0.4],
        "rows": [{"cells": [{"text": text, "row_span": row_span, "col_span": 1}]}],
    }


def test_identical_tables_score_one():
    table = _table("ދިވެހި")
    assert teds(table, table) == 1.0
    assert teds(table, table, structure_only=True) == 1.0


def test_structure_only_ignores_cell_text():
    reference = _table("ދިވެހި")
    hypothesis = _table("other")
    assert teds(reference, hypothesis, structure_only=True) == 1.0
    assert teds(reference, hypothesis) < 1.0


def test_span_changes_structure_score():
    assert teds(_table("ދިވެހި"), _table("ދިވެހި", row_span=2), structure_only=True) < 1.0


def test_mean_teds_is_empty_when_neither_page_has_tables():
    assert mean_teds([], []) is None
