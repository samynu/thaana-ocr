from thaana_ocr.layout.docling import layout_from_document, map_docling_label
from thaana_ocr.layout.geometry import normalize_docling_bbox
from thaana_ocr.tables.base import TableCell
from thaana_ocr.tables.docling import select_tables, tables_from_document
from thaana_ocr.tables.base import TableResult


class Box:
    def __init__(self, left, top, right, bottom, origin="BOTTOMLEFT"):
        self.l = left
        self.t = top
        self.r = right
        self.b = bottom
        self.coord_origin = origin


class Provenance:
    def __init__(self, bbox, page_no=1):
        self.bbox = bbox
        self.page_no = page_no


class Item:
    def __init__(self, label, bbox):
        self.label = label
        self.prov = [Provenance(bbox)]


class Size:
    width = 100
    height = 100


class Page:
    page_no = 1
    size = Size()


class Cell:
    def __init__(self, text, bbox=None, row=0, column=0, row_span=1, col_span=1):
        self.text = text
        self.bbox = bbox
        self.start_row_offset_idx = row
        self.start_col_offset_idx = column
        self.row_span = row_span
        self.col_span = col_span


class TableData:
    def __init__(self, cells):
        self.table_cells = cells


class Table:
    def __init__(self, cells, bbox):
        self.data = TableData(cells)
        self.prov = [Provenance(bbox)]


class Document:
    def __init__(self, items, tables):
        self.pages = {1: Page()}
        self.items = items
        self.tables = tables


def test_bottom_left_box_becomes_top_left_normalized():
    bbox = normalize_docling_bbox(Box(10, 180, 50, 100), 100, 200)
    assert bbox == (0.1, 0.1, 0.5, 0.5)


def test_label_map_uses_annotation_names():
    assert map_docling_label("section_header") == "heading"
    assert map_docling_label("text") == "paragraph"
    assert map_docling_label("page_footer") == "footer"


def test_layout_orders_docling_items_right_to_left():
    document = Document(
        items=[
            Item("page_header", Box(5, 95, 95, 88)),
            Item("text", Box(5, 80, 45, 20)),
            Item("text", Box(55, 80, 95, 20)),
            Item("page_footer", Box(5, 8, 95, 2)),
        ],
        tables=[],
    )

    ordered = layout_from_document(document, (100, 100))

    assert [region.label for region in ordered] == ["header", "paragraph", "paragraph", "footer"]
    assert ordered[1].bbox[0] > ordered[2].bbox[0]
    assert ordered[0].reading_order == 0
    assert ordered[-1].reading_order == 3


def test_cell_text_is_cleared_when_a_box_exists():
    document = Document(
        items=[],
        tables=[Table(
            cells=[
                Cell("from-detector", Box(10, 40, 40, 10), row_span=2, col_span=1),
                Cell("kept", None, row=0, column=1),
            ],
            bbox=Box(10, 40, 80, 10),
        )],
    )

    tables = tables_from_document(document, (100, 100))

    assert tables[0].cells[0].text == ""
    assert tables[0].cells[0].row_span == 2
    assert tables[0].cells[1].text == "kept"
    assert tables[0].cells[1].column == 1


def test_select_tables_keeps_the_region_that_contains_the_table():
    inside = TableResult("inside", (0.2, 0.2, 0.4, 0.4), [TableCell("a")])
    outside = TableResult("outside", (0.7, 0.7, 0.9, 0.9), [TableCell("b")])

    selected = select_tables([inside, outside], (0.1, 0.1, 0.5, 0.5))

    assert [table.table_id for table in selected] == ["inside"]
