from __future__ import annotations

import unicodedata

import regex


def normalize_thaana(text: str) -> str:
    """
    Conservative normalization: Unicode NFC and whitespace cleanup only.
    Does not reverse RTL strings or remove diacritics.
    """
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def character_error_rate(reference: str, hypothesis: str) -> float:
    return _error_rate(list(normalize_thaana(reference)), list(normalize_thaana(hypothesis)))


def grapheme_character_error_rate(reference: str, hypothesis: str) -> float:
    """CER over Unicode grapheme clusters. Does not reverse RTL text."""
    return _error_rate(_graphemes(reference), _graphemes(hypothesis))


def word_error_rate(reference: str, hypothesis: str) -> float:
    return _error_rate(normalize_thaana(reference).split(), normalize_thaana(hypothesis).split())


def _graphemes(text: str) -> list[str]:
    return regex.findall(r"\X", normalize_thaana(text))


def _error_rate(reference: list, hypothesis: list) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0

    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            cost = 0 if ref_item == hyp_item else 1
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + cost,
            ))
        previous = current
    return previous[-1] / len(reference)
