from thaana_ocr.evaluation.text import (
    character_error_rate,
    grapheme_character_error_rate,
    normalize_thaana,
)


def test_grapheme_cer_keeps_thaana_order():
    assert grapheme_character_error_rate("ދިވެހި", "ދިވެހި") == 0.0
    assert normalize_thaana("ދިވެހި") == "ދިވެހި"


def test_grapheme_cer_counts_a_combining_mark_with_its_base():
    reference = "q\u0301"
    assert list(normalize_thaana(reference)) == ["q", "\u0301"]
    assert character_error_rate(reference, "q") == 0.5
    assert grapheme_character_error_rate(reference, "q") == 1.0
