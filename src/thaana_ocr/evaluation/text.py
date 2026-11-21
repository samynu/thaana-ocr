from __future__ import annotations

import unicodedata


def normalize_thaana(text: str) -> str:
    """
    Conservative normalization: Unicode NFC and whitespace cleanup only.
    Does not reverse RTL strings or remove diacritics.
    """
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def character_error_rate(reference: str, hypothesis: str) -> float:
    ref = list(normalize_thaana(reference))
    hyp = list(normalize_thaana(hypothesis))
    if not ref:
        return 0.0 if not hyp else 1.0

    previous = list(range(len(hyp) + 1))
    for i, ref_char in enumerate(ref, start=1):
        current = [i]
        for j, hyp_char in enumerate(hyp, start=1):
            cost = 0 if ref_char == hyp_char else 1
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + cost,
            ))
        previous = current
    return previous[-1] / len(ref)


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = normalize_thaana(reference).split()
    hyp = normalize_thaana(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0

    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i]
        for j, hyp_word in enumerate(hyp, start=1):
            cost = 0 if ref_word == hyp_word else 1
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + cost,
            ))
        previous = current
    return previous[-1] / len(ref)
