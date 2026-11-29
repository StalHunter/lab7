import unittest

import fitz

from classifier.pipeline import _normalize_page_bbox, classify_page
from classifier.rules import apply_classification_rules
from layout_extractor import LayoutExtractor
from visualizer import (
    _is_composite_raster_background,
    _is_nested_table_text,
    _valid_clipped_bbox,
)


class _FakePage:
    number = 0
    rect = fitz.Rect(0, 0, 100, 100)

    def get_text(self, mode):
        self.assert_mode = mode
        return {
            "blocks": [
                {"bbox": (0, 0, 100, 20), "lines": [{
                    "bbox": (0, 0, 100, 20),
                    "spans": [{"text": "", "font": "Arial", "size": 12, "flags": 0}],
                }]},
                {"bbox": (-5, 25, 110, 40), "lines": [{
                    "bbox": (-5, 25, 110, 40),
                    "spans": [{"text": "real text", "font": "Arial", "size": 12, "flags": 0}],
                }]},
            ]
        }

    def get_images(self, full=True):
        return []

    def get_drawings(self):
        return []


class _DrawingPage:
    number = 0
    rect = fitz.Rect(0, 0, 100, 100)

    def __init__(self, drawings):
        self.drawings = drawings

    def get_text(self, mode):
        return {"blocks": []}

    def get_images(self, full=True):
        return []

    def get_drawings(self):
        return [{"rect": fitz.Rect(*bbox)} for bbox in self.drawings]


class _TextBlocksPage:
    number = 0
    rect = fitz.Rect(0, 0, 300, 120)

    def __init__(self, blocks):
        self.blocks = blocks

    def get_text(self, mode):
        self.assert_mode = mode
        return {"blocks": self.blocks}

    def get_images(self, full=True):
        return []

    def get_drawings(self):
        return []


def _text_line(text, bbox, font, baseline, flags=0):
    return {
        "bbox": bbox,
        "spans": [{
            "text": text,
            "font": font,
            "size": 12,
            "flags": flags,
            "origin": (bbox[0], baseline),
        }],
    }


def _formula_test_page(include_neighbors=False):
    symbol = "SymbolMT"
    serif = "TimesNewRomanPSMT"
    italic = "TimesNewRomanPS-ItalicMT"
    blocks = [
        {
            "bbox": [20, 22, 26, 59],
            "lines": [
                _text_line("\uf0ec", [20, 22, 26, 35], symbol, 33),
                _text_line("\uf0ed", [20, 34, 26, 47], symbol, 45),
                _text_line("\uf0ee", [20, 46, 26, 59], symbol, 57),
            ],
        },
        {
            "bbox": [39, 22, 68, 35],
            "lines": [
                _text_line("\uf02b \uf03d", [39, 22, 68, 35], symbol, 33),
            ],
        },
        {
            "bbox": [34, 46, 68, 59],
            "lines": [
                _text_line("\uf02d \uf03d", [34, 46, 68, 59], symbol, 57),
            ],
        },
        {
            "bbox": [27, 22, 75, 59],
            "lines": [
                {
                    "bbox": [27, 22, 75, 35],
                    "spans": [
                        {"text": "2", "font": serif, "size": 12, "flags": 4, "origin": (27, 33)},
                        {"text": "x", "font": italic, "size": 12, "flags": 6, "origin": (34, 33)},
                        {"text": "5", "font": serif, "size": 12, "flags": 4, "origin": (50, 33)},
                        {"text": "y", "font": italic, "size": 12, "flags": 6, "origin": (57, 33)},
                        {"text": "1", "font": serif, "size": 12, "flags": 4, "origin": (70, 33)},
                    ],
                },
                {
                    "bbox": [27, 46, 75, 59],
                    "spans": [
                        {"text": "x", "font": italic, "size": 12, "flags": 6, "origin": (27, 57)},
                        {"text": "1", "font": serif, "size": 12, "flags": 4, "origin": (44, 57)},
                        {"text": "0", "font": serif, "size": 12, "flags": 4, "origin": (51, 57)},
                        {"text": "y", "font": italic, "size": 12, "flags": 6, "origin": (58, 57)},
                        {"text": "3", "font": serif, "size": 12, "flags": 4, "origin": (70, 57)},
                    ],
                },
            ],
        },
    ]
    if include_neighbors:
        blocks.extend([
            {
                "bbox": [20, 5, 180, 17],
                "lines": [_text_line("The result is shown below.", [20, 5, 180, 17], serif, 16, 4)],
            },
            {
                "bbox": [80, 23, 104, 35],
                "lines": [_text_line("Age", [80, 23, 104, 35], serif, 33, 4)],
            },
            {
                "bbox": [80, 46, 88, 59],
                "lines": [_text_line("4", [80, 46, 88, 59], serif, 57, 4)],
            },
            {
                "bbox": [24, 57, 88, 70],
                "lines": [_text_line("print(x)", [24, 57, 88, 70], "CourierNewPSMT", 68, 12)],
            },
        ])
    return _TextBlocksPage(blocks)


class LayoutGeometryTests(unittest.TestCase):
    def test_empty_text_is_not_classified_and_bbox_is_clipped(self):
        elements = LayoutExtractor.extract_page_data(_FakePage())
        self.assertEqual(len(elements), 2)
        classified = classify_page(elements, 100, 100)
        self.assertEqual(len(classified), 1)
        self.assertEqual(classified[0]["text"], "real text")
        self.assertEqual(classified[0]["bbox"], [0.0, 25.0, 100.0, 40.0])

    def test_invalid_and_out_of_page_bboxes_are_rejected_or_clipped(self):
        self.assertIsNone(_normalize_page_bbox([5, 5, 5, 10], 100, 100))
        self.assertEqual(_normalize_page_bbox([-10, -2, 110, 105], 100, 100), [0.0, 0.0, 100.0, 100.0])
        self.assertIsNone(_valid_clipped_bbox({"bbox": [0, 0, 0, 4]}, 100, 100))

    def test_cluster_margin_does_not_join_distant_graphics(self):
        rects = [fitz.Rect(0, 0, 10, 1), fitz.Rect(20, 0, 30, 1)]
        clusters = LayoutExtractor._cluster_rects(rects, margin=2)
        self.assertEqual(len(clusters), 2)

    def test_drawing_without_table_geometry_is_not_text(self):
        result = apply_classification_rules(
            {"bbox": [0, 0, 20, 20], "text": "", "width": 20, "height": 20},
            {"id": 1, "source": "pymupdf_drawing", "bbox": [0, 0, 20, 20]},
            [],
        )
        self.assertEqual(result.type, "unknown")

    def test_distant_text_lines_split_but_paragraph_lines_stay_together(self):
        block = {
            "bbox": [10, 10, 100, 100],
            "lines": [
                {"bbox": [10, 10, 90, 20], "spans": [{"text": "first paragraph line"}]},
                {"bbox": [10, 22, 90, 32], "spans": [{"text": "second paragraph line"}]},
                {"bbox": [40, 80, 70, 90], "spans": [{"text": "separate label"}]},
            ],
        }

        elements = LayoutExtractor._expand_text_block(block, 3)

        self.assertEqual(
            [element["text"] for element in elements],
            ["first paragraph line second paragraph line", "separate label"],
        )
        self.assertEqual(elements[0]["bbox"], [10, 10, 90, 32])
        self.assertEqual(elements[1]["bbox"], [40, 80, 70, 90])

    def test_symbol_font_fragments_from_separate_blocks_form_one_formula_region(self):
        elements = LayoutExtractor.extract_page_data(_formula_test_page())

        formulas = [element for element in elements if element.get("source_fragments")]

        self.assertEqual(len(formulas), 1)
        self.assertEqual(len(formulas[0]["source_fragments"]), 4)
        self.assertEqual(formulas[0]["bbox"], [20.0, 22.0, 75.0, 59.0])
        classified = classify_page(elements, 300, 120)
        formula = next(
            element for element in classified
            if element.get("source_fragments")
            and element["classification"]["type"] == "formula"
        )
        self.assertEqual(formula["bbox"], formulas[0]["bbox"])

    def test_formula_grouping_keeps_nearby_prose_table_cells_and_code_separate(self):
        elements = LayoutExtractor.extract_page_data(_formula_test_page(include_neighbors=True))
        formula = next(element for element in elements if element.get("source_fragments"))
        remaining_text = [
            element.get("text") for element in elements
            if element.get("source") == "pymupdf_text" and element is not formula
        ]

        self.assertEqual(formula["bbox"], [20.0, 22.0, 75.0, 59.0])
        self.assertTrue(any(text.startswith("The result") for text in remaining_text))
        self.assertIn("Age", remaining_text)
        self.assertIn("4", remaining_text)
        self.assertIn("print(x)", remaining_text)

    def test_thin_table_borders_and_small_graphics_are_retained(self):
        page = _DrawingPage([
            [20, 20, 60, 21], [20, 40, 60, 41],
            [20, 20, 21, 41], [60, 20, 61, 41],
            [75, 75, 83, 83],
        ])

        drawings = [
            element for element in LayoutExtractor.extract_page_data(page)
            if element["source"] == "pymupdf_drawing"
        ]

        self.assertEqual(len(drawings), 2)
        grid = next(element for element in drawings if len(element["paths"]) == 4)
        small_shape = next(element for element in drawings if len(element["paths"]) == 1)
        self.assertEqual(grid["bbox"], [20.0, 20.0, 61.0, 41.0])
        self.assertEqual(small_shape["bbox"], [75.0, 75.0, 83.0, 83.0])

    def test_text_inside_table_is_suppressed_only_for_visualization(self):
        element = {
            "source": "pymupdf_text",
            "bbox": [20, 20, 40, 30],
            "classification": {"type": "text"},
        }
        self.assertTrue(_is_nested_table_text(element, (20, 20, 40, 30), [(10, 10, 50, 50)]))
        caption = dict(element, classification={"type": "table_caption"})
        self.assertFalse(_is_nested_table_text(caption, (20, 20, 40, 30), [(10, 10, 50, 50)]))

    def test_composite_raster_duplicate_is_suppressed_only_for_visualization(self):
        elements = [
            {"source": "pymupdf_image", "bbox": [0, 0, 100, 100]},
            {"source": "pymupdf_image", "bbox": [20, 20, 80, 40]},
            {"source": "pymupdf_text", "bbox": [0, 0, 100, 20]},
            {"source": "pymupdf_text", "bbox": [0, 40, 100, 60]},
        ]
        self.assertTrue(_is_composite_raster_background(
            elements[0], (0, 0, 100, 100), elements, 100, 100
        ))
        self.assertFalse(_is_composite_raster_background(
            elements[1], (20, 20, 80, 40), elements, 100, 100
        ))


if __name__ == "__main__":
    unittest.main()
