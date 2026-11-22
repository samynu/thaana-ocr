from __future__ import annotations

from pathlib import Path

import yaml

from thaana_ocr.ocr.gemma4 import SUPPORTED_IMAGE_TOKEN_BUDGETS


def load_training_config(path: str | Path) -> dict:
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} did not contain a configuration mapping")
    for section in ("model", "lora", "training"):
        if section not in config:
            raise ValueError(f"{path} is missing the {section} section")
    budget = int(config["model"].get("max_image_tokens", 560))
    if budget not in SUPPORTED_IMAGE_TOKEN_BUDGETS:
        allowed = ", ".join(str(value) for value in SUPPORTED_IMAGE_TOKEN_BUDGETS)
        raise ValueError(f"model.max_image_tokens must be one of {allowed}, got {budget}")
    config["model"]["max_image_tokens"] = budget
    return config
