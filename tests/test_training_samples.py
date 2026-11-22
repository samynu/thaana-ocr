from PIL import Image

from thaana_ocr.evaluation.pages import page_plaintext
from thaana_ocr.training.samples import build_messages


def test_page_text_follows_reading_order_and_table_rows():
    record = {
        "blocks": [
            {"type": "paragraph", "reading_order": 2, "text": "ފަހު"},
            {"type": "image", "reading_order": 1, "text": "skip"},
            {
                "type": "table",
                "reading_order": 0,
                "bbox": [0.0, 0.0, 1.0, 0.4],
                "text": "do not use this",
            },
        ],
        "tables": [{
            "bbox": [0.0, 0.0, 1.0, 0.4],
            "rows": [{"cells": [{"text": "އަ"}, {"text": "އާ"}]}],
        }],
    }

    text = page_plaintext(record)

    assert text == "އަ\tއާ\n\nފަހު"
    assert "do not use this" not in text
    assert "skip" not in text


def test_messages_put_the_image_before_the_prompt():
    image = Image.new("RGB", (8, 8), "white")
    record = {
        "blocks": [
            {"type": "paragraph", "reading_order": 1, "text": "second"},
            {"type": "heading", "reading_order": 0, "text": "ދިވެހި"},
        ],
        "tables": [],
    }

    messages = build_messages(record, image)["messages"]

    assert messages[0]["content"][0]["type"] == "image"
    assert messages[0]["content"][0]["image"] is image
    assert messages[0]["content"][1]["type"] == "text"
    assert messages[1]["content"][0]["text"] == "ދިވެހި\n\nsecond"
