from __future__ import annotations

from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from .annotations import read_jsonl


def validate_annotations(annotation_path: str | Path, schema_path: str | Path) -> list[str]:
    import json

    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    errors: list[str] = []

    for index, record in enumerate(read_jsonl(annotation_path), start=1):
        for error in sorted(validator.iter_errors(record), key=lambda e: list(e.path)):
            location = ".".join(str(part) for part in error.path) or "<root>"
            errors.append(f"record {index}, {location}: {error.message}")

        for block in record.get("blocks", []):
            bbox = block.get("bbox", [])
            if len(bbox) == 4 and (bbox[0] > bbox[2] or bbox[1] > bbox[3]):
                errors.append(f"record {index}, block {block.get('id')}: bbox coordinates are inverted")

        orders = [b.get("reading_order") for b in record.get("blocks", [])]
        if len(orders) != len(set(orders)):
            errors.append(f"record {index}: duplicate reading_order values")

    return errors
