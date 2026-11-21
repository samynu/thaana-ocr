import json
from pathlib import Path

from thaana_ocr.data.splitting import split_by_document


def test_split_keeps_document_pages_together(tmp_path: Path):
    source = tmp_path / "all.jsonl"
    rows = [
        {"image": f"{doc}-{page}.png", "document_id": doc, "direction": "rtl", "blocks": []}
        for doc in ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
        for page in [1, 2]
    ]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "splits"
    counts = split_by_document(source, out, seed=5)
    assert sum(counts.values()) == len(rows)
    assignments = {}
    for split in ["train", "validation", "test"]:
        for line in (out / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            assignments.setdefault(row["document_id"], set()).add(split)
    assert all(len(splits) == 1 for splits in assignments.values())
