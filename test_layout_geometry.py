import unittest

import fitz

from classifier.pipeline import _normalize_page_bbox, classify_page
from classifier.rules import apply_classification_rules
from layout_extractor import LayoutExtractor
from visualizer import _is_nested_table_text, _valid_clipped_bbox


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

    def test_text_inside_table_is_suppressed_only_for_visualization(self):
        element = {
            "source": "pymupdf_text",
            "bbox": [20, 20, 40, 30],
            "classification": {"type": "text"},
        }
        self.assertTrue(_is_nested_table_text(element, (20, 20, 40, 30), [(10, 10, 50, 50)]))
        caption = dict(element, classification={"type": "table_caption"})
        self.assertFalse(_is_nested_table_text(caption, (20, 20, 40, 30), [(10, 10, 50, 50)]))


if __name__ == "__main__":
    unittest.main()
