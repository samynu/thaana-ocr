from thaana_ocr.layout.base import LayoutRegion
from thaana_ocr.layout.reading_order import assign_reading_order


def test_rtl_columns_read_right_to_left_and_keep_text():
    regions = [
        LayoutRegion("header", "header", (0.05, 0.01, 0.95, 0.08), text="ސުރުޙީ"),
        LayoutRegion("left", "paragraph", (0.05, 0.15, 0.45, 0.80), text="ވާތަށް"),
        LayoutRegion("right_low", "paragraph", (0.55, 0.45, 0.95, 0.80), text="ކަނާ 2"),
        LayoutRegion("right_high", "paragraph", (0.55, 0.15, 0.95, 0.40), text="ކަނާ 1"),
        LayoutRegion("footer", "footer", (0.05, 0.90, 0.95, 0.98), text="ފުޓް"),
    ]

    ordered = assign_reading_order(regions)

    assert [region.region_id for region in ordered] == [
        "header", "right_high", "right_low", "left", "footer",
    ]
    assert [region.reading_order for region in ordered] == [0, 1, 2, 3, 4]
    assert ordered[1].column_id == ordered[2].column_id == "column_0"
    assert ordered[3].column_id == "column_1"
    assert ordered[0].column_id is None
    assert ordered[0].text == "ސުރުޙީ"
    assert ordered[1].text == "ކަނާ 1"
