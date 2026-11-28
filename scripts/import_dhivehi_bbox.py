from __future__ import annotations

import argparse
import io
from pathlib import Path

from thaana_ocr.data.annotations import write_jsonl
from thaana_ocr.data.dhivehi_bbox import page_record


_DATASET = "alakxender/dhivehi-image-bbox-prompt"
_SHARDS = {"train": 184, "validation": 25}


def main():
    parser = argparse.ArgumentParser(
        description="Import a small subset of alakxender/dhivehi-image-bbox-prompt."
    )
    parser.add_argument("--train-count", type=int, default=24)
    parser.add_argument("--validation-count", type=int, default=8)
    parser.add_argument("--image-dir", default="data/raw/dhivehi-bbox")
    parser.add_argument("--annotation-dir", default="data/annotations")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    annotation_dir = Path(args.annotation_dir)
    for split, count in (("train", args.train_count), ("validation", args.validation_count)):
        if count < 1:
            continue
        records = list(_import_split(split, count, image_dir))
        destination = annotation_dir / f"dhivehi-bbox-{split}.jsonl"
        write_jsonl(iter(records), destination)
        print(f"{split}: {len(records)} page(s) -> {destination}")


def _import_split(split: str, count: int, image_dir: Path):
    rows = _read_rows(split, count)
    for row in rows:
        image_path = image_dir / split / f"{row['image_id']}.jpg"
        _save_image(row.pop("image"), image_path)
        yield page_record(row, image_path.as_posix())


def _read_rows(split: str, count: int) -> list[dict]:
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
    except ImportError as exc:
        raise SystemExit(
            "Importing this dataset needs pyarrow and huggingface_hub from env/mac."
        ) from exc

    shard = (
        f"datasets/{_DATASET}/data/{split}-00000-of-{_SHARDS[split]:05d}.parquet"
    )
    table = pq.ParquetFile(shard, filesystem=HfFileSystem()).read_row_group(
        0,
        columns=["image", "width", "height", "image_id", "annotations"],
    )
    available = min(count, table.num_rows)
    rows = []
    for index in range(available):
        rows.append({
            "image": table.column("image")[index].as_py(),
            "width": table.column("width")[index].as_py(),
            "height": table.column("height")[index].as_py(),
            "image_id": table.column("image_id")[index].as_py(),
            "annotations": table.column("annotations")[index].as_py(),
        })
    return rows


def _save_image(cell, path: Path) -> None:
    from PIL import Image

    raw = cell["bytes"] if isinstance(cell, dict) else cell
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(io.BytesIO(raw))
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(path, format="JPEG", quality=90)


if __name__ == "__main__":
    main()
