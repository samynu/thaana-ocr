from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .annotations import read_jsonl


def split_by_document(
    annotation_path: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> dict[str, int]:
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("Split ratios must be between 0 and 1.")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1.")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(annotation_path):
        document_id = row.get("document_id")
        if not document_id:
            raise ValueError("Every record must have document_id for leakage-safe splitting.")
        groups[str(document_id)].append(row)

    ids = list(groups)
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_train = int(n * train_ratio)
    n_val = int(n * validation_ratio)
    if n >= 3:
        n_train = max(1, min(n_train, n - 2))
        n_val = max(1, min(n_val, n - n_train - 1))

    assignments = {
        "train": ids[:n_train],
        "validation": ids[n_train:n_train + n_val],
        "test": ids[n_train + n_val:],
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split, doc_ids in assignments.items():
        rows = [row for doc_id in doc_ids for row in groups[doc_id]]
        target = out / f"{split}.jsonl"
        with target.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = len(rows)
    return counts
