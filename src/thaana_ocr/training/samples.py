from __future__ import annotations

from thaana_ocr.evaluation.pages import page_plaintext
from thaana_ocr.ocr.gemma4 import DEFAULT_PROMPT


def build_messages(record: dict, image) -> dict:
    """One chat example: image, OCR prompt, then the reading-order transcription."""
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": DEFAULT_PROMPT},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": page_plaintext(record)},
                ],
            },
        ]
    }
