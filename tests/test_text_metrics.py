from thaana_ocr.evaluation.text import character_error_rate, normalize_thaana


def test_normalize_preserves_thaana_order():
    sample = "ދިވެހި  ބަސް"
    assert normalize_thaana(sample) == "ދިވެހި ބަސް"


def test_cer_identical():
    assert character_error_rate("ދިވެހި", "ދިވެހި") == 0.0
