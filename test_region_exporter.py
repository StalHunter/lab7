"""Tests for exporting classified PDF regions as PNG crops."""

import json
import tempfile
import unittest
from pathlib import Path

from region_exporter import export_region_images
import fitz


class RegionExporterTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.pdf = fitz.open()
        self.page = self.pdf.new_page(width=100, height=100)
        self.page.draw_rect(fitz.Rect(10, 10, 30, 20), color=(1, 0, 0), fill=(1, 0, 0))
        self.results_path = self.root / "results_classified.json"
        self.output_dir = self.root / "output"

    def tearDown(self):
        self.pdf.close()
        self.temp_dir.cleanup()

    def _export(self, elements, page_number=1):
        with self.results_path.open("w", encoding="utf-8") as handle:
            json.dump({"pages": [{"page": page_number, "elements": elements}]}, handle)
        return export_region_images(self.pdf, str(self.results_path), str(self.output_dir))

    def test_exports_only_requested_classes_using_classification_type(self):
        elements = [
            {"id": 3, "type": "unknown", "classification": {"type": "text"}, "bbox": [10, 10, 30, 20]},
            {"id": 4, "classification": {"type": "heading_1"}, "bbox": [30, 10, 50, 20]},
            {"id": 5, "classification": {"type": "running_header"}, "bbox": [50, 10, 70, 20]},
            {"id": 6, "classification": {"type": "page_number"}, "bbox": [70, 10, 90, 20]},
            {"id": 7, "classification": {"type": "table"}, "bbox": [10, 30, 30, 50]},
            {"id": 8, "type": "text", "classification": {"type": "figure"}, "bbox": [30, 30, 50, 50]},
            {"id": 9, "classification": {"type": "heading_2"}, "bbox": [50, 30, 70, 50]},
            {"id": 10, "classification": {"type": "code"}, "bbox": [70, 30, 90, 50]},
        ]

        counts = self._export(elements)

        self.assertEqual(counts, {"text": 4, "tables": 1})
        text_dir = self.output_dir / "crops" / "text"
        table_dir = self.output_dir / "crops" / "tables"
        self.assertEqual(
            {path.name for path in text_dir.glob("*.png")},
            {
                "page_001_region_3.png",
                "page_001_region_4.png",
                "page_001_region_5.png",
                "page_001_region_6.png",
            },
        )
        self.assertEqual(
            {path.name for path in table_dir.glob("*.png")},
            {"page_001_region_7.png"},
        )

        text_crop = fitz.Pixmap(str(text_dir / "page_001_region_3.png"))
        table_crop = fitz.Pixmap(str(table_dir / "page_001_region_7.png"))
        self.assertEqual((text_crop.width, text_crop.height), (40, 20))
        self.assertEqual((table_crop.width, table_crop.height), (40, 40))

    def test_skips_invalid_empty_and_out_of_page_boxes(self):
        elements = [
            {"id": 1, "classification": {"type": "text"}, "bbox": [0, 0, 0, 10]},
            {"id": 2, "classification": {"type": "text"}, "bbox": [-1, 0, 10, 10]},
            {"id": 3, "classification": {"type": "table"}, "bbox": [0, 0, 101, 10]},
            {"id": 4, "classification": {"type": "text"}, "bbox": [0, 0, float("nan"), 10]},
            {"id": 5, "classification": {"type": "text"}, "bbox": [0, 0, 10]},
            {"id": 6, "classification": {"type": "text"}, "bbox": ["bad", 0, 10, 10]},
        ]

        counts = self._export(elements)

        self.assertEqual(counts, {"text": 0, "tables": 0})
        self.assertEqual(list((self.output_dir / "crops" / "text").glob("*.png")), [])
        self.assertEqual(list((self.output_dir / "crops" / "tables").glob("*.png")), [])

    def test_skips_text_inside_tables_but_keeps_partial_overlaps(self):
        elements = [
            {"id": 1, "classification": {"type": "table"}, "bbox": [40, 40, 80, 80]},
            {"id": 2, "classification": {"type": "text"}, "bbox": [45, 45, 55, 55]},
            {"id": 3, "classification": {"type": "text"}, "bbox": [30, 45, 50, 55]},
            {"id": 4, "classification": {"type": "text"}, "bbox": [10, 60, 30, 70]},
        ]

        counts = self._export(elements)

        self.assertEqual(counts, {"text": 2, "tables": 1})
        self.assertEqual(
            {path.name for path in (self.output_dir / "crops" / "text").glob("*.png")},
            {"page_001_region_3.png", "page_001_region_4.png"},
        )

    def test_skips_page_references_outside_the_pdf(self):
        elements = [
            {"id": 1, "classification": {"type": "text"}, "bbox": [10, 10, 30, 20]},
        ]

        counts = self._export(elements, page_number=2)

        self.assertEqual(counts, {"text": 0, "tables": 0})


if __name__ == "__main__":
    unittest.main()
