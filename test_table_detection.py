"""Regression tests for PDF table-region integration."""

import unittest
from pathlib import Path

import pymupdf

from layout_extractor import LayoutExtractor
from classifier.pipeline import classify_page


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
