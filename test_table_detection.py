"""Regression tests for PDF table-region integration."""

import unittest
from pathlib import Path

import pymupdf

from layout_extractor import LayoutExtractor
from classifier.pipeline import (
    _canonicalize_table_element,
    _link_captions,
    classify_page,
)


PDF_PATH = Path(__file__).with_name("my_book.pdf")


class TableDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = pymupdf.open(str(PDF_PATH))

    @classmethod
    def tearDownClass(cls):
        cls.doc.close()

    def test_find_tables_detects_vector_tables(self):
        expected = {7: (1, 4, 2), 8: (1, 6, 2), 10: (1, 3, 3), 11: (0, 0, 0)}
        for page_number, (table_count, rows, cols) in expected.items():
            with self.subTest(page=page_number):
                tables = list(self.doc[page_number - 1].find_tables().tables)
                self.assertEqual(len(tables), table_count)
                if tables:
                    self.assertEqual((tables[0].row_count, tables[0].col_count), (rows, cols))

    def test_classify_page_uses_explicit_page_index(self):
        for page_number in (7, 8, 10):
            with self.subTest(page=page_number):
                page_index = page_number - 1
                page = self.doc[page_index]
                elements = LayoutExtractor.extract_page_data(page)
                classified = classify_page(
                    elements,
                    page.rect.width,
                    page.rect.height,
                    doc=self.doc,
                    page_index=page_index,
                )
                tables = [e for e in classified if e["classification"]["type"] == "table"]
                self.assertEqual(len(tables), 1)
                regions = tables[0].get("_table_regions", [])
                self.assertEqual(len(regions), 1)
                self.assertEqual(len(regions[0]["bbox"]), 4)
                direct_bbox = list(self.doc[page_index].find_tables().tables[0].bbox)
                for actual, expected in zip(regions[0]["bbox"], direct_bbox):
                    self.assertAlmostEqual(actual, expected, places=1)

    def test_canonical_table_bbox_and_source_bbox_are_serialized(self):
        page_index = 7 - 1
        page = self.doc[page_index]
        elements = LayoutExtractor.extract_page_data(page)
        source_bboxes = {element["id"]: list(element["bbox"]) for element in elements}
        classified = classify_page(
            elements, page.rect.width, page.rect.height, doc=self.doc, page_index=page_index
        )
        table = next(element for element in classified
                     if element["classification"]["type"] == "table")
        detected_bbox = list(self.doc[page_index].find_tables().tables[0].bbox)
        for actual, expected in zip(table["bbox"], detected_bbox):
            self.assertAlmostEqual(actual, expected, places=1)
        self.assertEqual(table["source_bbox"], source_bboxes[table["id"]])
        self.assertEqual(table["classification"]["features"]["bbox"], table["bbox"])

    def test_large_drawing_bbox_does_not_replace_precise_table_bbox(self):
        element = {
            "id": 99,
            "bbox": [0, 0, 600, 800],
            "_table_regions": [{"bbox": [100, 200, 300, 350]}],
            "classification": {"type": "table", "features": {"bbox": [0, 0, 600, 800]}},
        }
        _canonicalize_table_element(element)
        self.assertEqual(element["bbox"], [100.0, 200.0, 300.0, 350.0])
        self.assertEqual(element["source_bbox"], [0, 0, 600, 800])
        self.assertEqual(element["classification"]["features"]["bbox"], element["bbox"])

    def test_non_table_bbox_is_preserved(self):
        element = {
            "id": 100,
            "bbox": [10, 20, 30, 40],
            "classification": {"type": "text", "features": {"bbox": [10, 20, 30, 40]}},
        }
        _canonicalize_table_element(element)
        self.assertEqual(element["bbox"], [10, 20, 30, 40])
        self.assertNotIn("source_bbox", element)

    def test_caption_linking_uses_canonical_table_bbox(self):
        caption = {
            "id": "caption",
            "bbox": [120, 80, 280, 100],
            "classification": {"type": "table_caption", "linked_elements": []},
        }
        table = {
            "id": "table",
            "bbox": [0, 0, 600, 800],
            "_table_regions": [{"bbox": [100, 120, 400, 300]}],
            "classification": {"type": "table", "linked_elements": []},
        }
        _canonicalize_table_element(table)
        linked = _link_captions([caption, table])
        self.assertEqual(linked[0]["classification"]["linked_elements"], ["table"])
        self.assertEqual(linked[1]["classification"]["linked_elements"], ["caption"])

    def test_drawing_geometry_is_preserved(self):
        page = self.doc[7]
        elements = LayoutExtractor.extract_page_data(page)
        drawings = [e for e in elements if e["source"] == "pymupdf_drawing"]
        self.assertTrue(drawings)
        self.assertTrue(drawings[0].get("paths"))
        classified = classify_page(
            elements, page.rect.width, page.rect.height, doc=self.doc, page=page
        )
        table = next(e for e in classified if e["classification"]["type"] == "table")
        features = table["classification"]["features"]
        self.assertGreaterEqual(features.get("_line_count", 0), 4)
        self.assertGreaterEqual(features.get("_line_intersections", 0), 4)

    def test_raster_table_is_marked_not_classified(self):
        page = self.doc[10]
        elements = LayoutExtractor.extract_page_data(page)
        classified = classify_page(
            elements, page.rect.width, page.rect.height, doc=self.doc, page=page
        )
        candidates = [e for e in classified if e.get("_raster_table_candidate")]
        self.assertTrue(candidates)
        self.assertTrue(all(e["classification"]["type"] != "table" for e in candidates))
        self.assertTrue(all(
            e["_raster_table_candidate"]["status"] == "pending_image_processing"
            for e in candidates
        ))


if __name__ == "__main__":
    unittest.main()
