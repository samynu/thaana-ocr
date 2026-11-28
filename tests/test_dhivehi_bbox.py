from thaana_ocr.data.dhivehi_bbox import SHARD_COUNTS, page_record, shard_path, should_reuse_image
from thaana_ocr.evaluation.pages import page_plaintext


def test_page_record_normalizes_boxes_and_reads_columns_right_to_left():
    record = page_record({
        "image_id": 7,
        "width": 1000,
        "height": 2000,
        "annotations": [
            {"bbox": [50, 20, 900, 80], "category": "Title", "text": "ސުރުޙީ"},
            {"bbox": [40, 200, 400, 600], "category": "Text", "text": "ވާތް"},
            {"bbox": [560, 200, 400, 600], "category": "Text", "text": "ކަނާ"},
            {"bbox": [100, 900, 200, 200], "category": "Picture", "text": ""},
            {"bbox": [0, 0, 1000, 2000], "category": "Columns", "text": ""},
        ],
    }, "data/raw/dhivehi-bbox/train/7.jpg")

    assert record["document_id"] == "dhivehi-7"
    assert record["direction"] == "rtl"
    assert record["tables"] == []
    assert [block["type"] for block in record["blocks"]] == [
        "heading", "paragraph", "paragraph", "image",
    ]
    assert record["blocks"][0]["bbox"] == [0.05, 0.01, 0.95, 0.05]
    assert record["blocks"][0]["column_id"] is None
    assert record["blocks"][1]["text"] == "ކަނާ"
    assert record["blocks"][1]["column_id"] == "column_0"
    assert record["blocks"][2]["text"] == "ވާތް"
    assert page_plaintext(record) == "ސުރުޙީ\n\nކަނާ\n\nވާތް"


def test_shard_paths_cover_every_split_file():
    assert SHARD_COUNTS == {"train": 184, "validation": 25}
    assert shard_path("train", 0) == (
        "datasets/alakxender/dhivehi-image-bbox-prompt/data/train-00000-of-00184.parquet"
    )
    assert shard_path("train", 183).endswith("train-00183-of-00184.parquet")
    assert shard_path("validation", 0).endswith("validation-00000-of-00025.parquet")
    assert shard_path("validation", 24).endswith("validation-00024-of-00025.parquet")


def test_existing_jpeg_is_reused(tmp_path):
    image = tmp_path / "7.jpg"
    assert should_reuse_image(image) is False
    image.write_bytes(b"jpeg")
    assert should_reuse_image(image) is True
