from __future__ import annotations

from pathlib import Path

from thaana_ocr.evaluation.pages import page_plaintext
from thaana_ocr.ocr.gemma4 import DEFAULT_PROMPT


def mlx_chat_row(record: dict, image_path: Path, prompt: str = DEFAULT_PROMPT) -> dict:
    """One mlx-vlm chat row. The assistant text stays in logical Unicode order."""
    completion = page_plaintext(record)
    if not completion:
        raise ValueError(f"{record.get('image', image_path)} has no trainable text.")
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ],
        "images": [str(image_path)],
    }
