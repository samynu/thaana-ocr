from __future__ import annotations

from thaana_ocr.layout.base import LayoutRegion
from thaana_ocr.layout.reading_order import assign_reading_order


# Columns are page containers, not text. Pictures stay so the layout is kept;
# their text is empty and page plaintext skips image blocks.
_BLOCK_TYPES = {
    "Title": "heading",
    "Text": "paragraph",
    "Caption": "caption",
    "Picture": "image",
}


def page_record(row: dict, image_path: str) -> dict:
    """Convert one COCO-style Dhivehi page into an annotation record.

    Boxes arrive as absolute ``[x, y, width, height]``. Text is copied in the
    logical Unicode order stored by the dataset.
    """
    width = int(row["width"])
    height = int(row["height"])
    regions: list[LayoutRegion] = []
    for index, annotation in enumerate(row["annotations"]):
        block_type = _BLOCK_TYPES.get(annotation["category"])
        if block_type is None:
            continue
        bbox = _normalized_bbox(annotation["bbox"], width, height)
        if bbox is None:
            continue
        regions.append(LayoutRegion(
            region_id=f"b{index}",
            label="header" if block_type == "heading" and bbox[2] - bbox[0] >= 0.6 else block_type,
            bbox=tuple(bbox),
            text=annotation.get("text") or "",
        ))

    blocks = []
    for order, region in enumerate(assign_reading_order(regions)):
        blocks.append({
            "id": f"b{order}",
            "type": "heading" if region.label == "header" else region.label,
            "bbox": [round(value, 4) for value in region.bbox],
            "reading_order": order,
            "column_id": region.column_id,
            "text": region.text,
        })

    return {
        "image": image_path,
        "document_id": f"dhivehi-{row['image_id']}",
        "page_number": 1,
        "direction": "rtl",
        "blocks": blocks,
        "tables": [],
    }


def _normalized_bbox(bbox, width: int, height: int) -> list[float] | None:
    x, y, box_width, box_height = (float(value) for value in bbox)
    if width <= 0 or height <= 0 or box_width <= 0 or box_height <= 0:
        return None
    x_min = min(max(x / width, 0.0), 1.0)
    y_min = min(max(y / height, 0.0), 1.0)
    x_max = min(max((x + box_width) / width, 0.0), 1.0)
    y_max = min(max((y + box_height) / height, 0.0), 1.0)
    if x_max <= x_min or y_max <= y_min:
        return None
    return [x_min, y_min, x_max, y_max]
