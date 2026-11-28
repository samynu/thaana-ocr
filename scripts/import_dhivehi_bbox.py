from __future__ import annotations

import argparse
import io
from pathlib import Path

from thaana_ocr.data.annotations import write_jsonl
from thaana_ocr.data.dhivehi_bbox import SHARD_COUNTS, page_record, shard_path, should_reuse_image


def main():
    parser = argparse.ArgumentParser(
        description="Import alakxender/dhivehi-image-bbox-prompt into annotation JSONL and JPEGs."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Import every training and validation shard. Ignores the count limits.",
    )
    parser.add_argument("--train-count", type=int, default=24)
    parser.add_argument("--validation-count", type=int, default=8)
    parser.add_argument("--image-dir", default="data/raw/dhivehi-bbox")
    parser.add_argument("--annotation-dir", default="data/annotations")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    annotation_dir = Path(args.annotation_dir)
    for split, count in (("train", args.train_count), ("validation", args.validation_count)):
        if not args.all and count < 1:
            continue
        limit = None if args.all else count
        progress = _Progress(_import_split(split, limit, image_dir), split)
        destination = annotation_dir / f"dhivehi-bbox-{split}.jsonl"
        write_jsonl(progress, destination)
        print(f"{split}: {progress.count} page(s) -> {destination}")


def _import_split(split: str, limit: int | None, image_dir: Path):
    for row in _iter_rows(split, limit):
        image_path = image_dir / split / f"{row['image_id']}.jpg"
        if not should_reuse_image(image_path):
            _save_image(row["image"], image_path)
        row.pop("image", None)
        yield page_record(row, image_path.as_posix())


def _iter_rows(split: str, limit: int | None):
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
    except ImportError as exc:
        raise SystemExit(
            "Importing this dataset needs pyarrow and huggingface_hub. "
            "Sync env/mac or env/train, then rerun with uv run."
        ) from exc

    filesystem = HfFileSystem()
    shard_total = SHARD_COUNTS[split] if limit is None else 1
    produced = 0
    columns = ["image", "width", "height", "image_id", "annotations"]
    for index in range(shard_total):
        parquet = pq.ParquetFile(shard_path(split, index), filesystem=filesystem)
        for batch in parquet.iter_batches(batch_size=4, columns=columns):
            for row in batch.to_pylist():
                if limit is not None and produced >= limit:
                    return
                produced += 1
                yield row
            if limit is not None and produced >= limit:
                return


def _save_image(cell, path: Path) -> None:
    from PIL import Image

    raw = cell["bytes"] if isinstance(cell, dict) else cell
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(io.BytesIO(raw))
    if image.mode != "RGB":
        image = image.convert("RGB")
    temporary = path.with_name(path.name + ".partial")
    image.save(temporary, format="JPEG", quality=90)
    temporary.replace(path)


class _Progress:
    def __init__(self, records, split: str):
        self.records = records
        self.split = split
        self.count = 0

    def __iter__(self):
        for record in self.records:
            self.count += 1
            if self.count % 500 == 0:
                print(f"{self.split}: {self.count} pages", flush=True)
            yield record


if __name__ == "__main__":
    main()
