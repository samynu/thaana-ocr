from __future__ import annotations

from typing import Protocol


class OCRBackend(Protocol):
    def recognize(self, image, prompt: str | None = None) -> str:
        ...
