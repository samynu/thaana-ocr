from __future__ import annotations

import argparse
import json
from pathlib import Path

from thaana_ocr.data.annotations import read_jsonl
from thaana_ocr.evaluation.pages import page_plaintext
from thaana_ocr.evaluation.tables import mean_teds
from thaana_ocr.evaluation.text import (
    character_error_rate,
    grapheme_character_error_rate,
    word_error_rate,
)


def main():
    parser = argparse.ArgumentParser(description="Score OCR hypotheses against page annotations.")
    parser.add_argument("--references", required=True)
    parser.add_argument("--hypotheses", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()

    summary = score_predictions(args.references, args.hypotheses)
    payload = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


def score_predictions(reference_path, hypothesis_path) -> dict:
    hypotheses = {
        _image_key(record): record
        for record in read_jsonl(hypothesis_path)
    }
    page_scores = []
    missing = 0
    content_scores = []
    structure_scores = []

    for reference in read_jsonl(reference_path):
        key = _image_key(reference)
        hypothesis = hypotheses.get(key)
        if hypothesis is None:
            missing += 1
            hypothesis = {"text": "", "tables": []}
        reference_text = page_plaintext(reference)
        hypothesis_text = hypothesis.get("text")
        if hypothesis_text is None:
            hypothesis_text = page_plaintext(hypothesis)
        page_scores.append({
            "image": key,
            "cer": character_error_rate(reference_text, hypothesis_text),
            "wer": word_error_rate(reference_text, hypothesis_text),
            "grapheme_cer": grapheme_character_error_rate(reference_text, hypothesis_text),
        })
        content = mean_teds(reference.get("tables") or [], hypothesis.get("tables") or [])
        structure = mean_teds(
            reference.get("tables") or [],
            hypothesis.get("tables") or [],
            structure_only=True,
        )
        if content is not None:
            content_scores.append(content)
        if structure is not None:
            structure_scores.append(structure)

    return {
        "pages": len(page_scores),
        "missing_hypotheses": missing,
        "cer": _mean(score["cer"] for score in page_scores),
        "wer": _mean(score["wer"] for score in page_scores),
        "grapheme_cer": _mean(score["grapheme_cer"] for score in page_scores),
        "teds": _mean(content_scores) if content_scores else None,
        "teds_structure": _mean(structure_scores) if structure_scores else None,
    }


def _image_key(record: dict) -> str:
    return str(record.get("image") or record.get("source_image") or "")


def _mean(values) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)


if __name__ == "__main__":
    main()
