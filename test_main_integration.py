"""Regression tests for classified-result integration in main.py."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from main import _export_text_files, _replace_page_elements, compute_statistics


class MainIntegrationTests(unittest.TestCase):
    def test_main_text_includes_figure_ocr_in_order_but_excludes_tables(self):
        classified_results = {
            "pages": [{
                "page": 1,
                "elements": [
                    {
                        "source": "pymupdf_text",
                        "order": 0,
                        "text": "Text before",
                        "classification": {"type": "text"},
                    },
                    {
                        "source": "pymupdf_image",
                        "order": 1,
                        "text": None,
                        "ocr_text": "Recognized figure text",
                        "classification": {"type": "figure"},
                    },
                    {
                        "source": "pymupdf_text",
                        "order": 2,
                        "text": "Text after",
                        "classification": {"type": "text"},
                    },
                    {
                        "source": "pymupdf_image",
                        "order": 3,
                        "text": None,
                        "ocr_text": "Table image text",
                        "classification": {"type": "table"},
                    },
                ],
            }]
        }

        with tempfile.TemporaryDirectory() as output_dir:
            _export_text_files(classified_results, output_dir)
            output = Path(output_dir)

            self.assertEqual(
                (output / "text_no_pict_table.txt").read_text(encoding="utf-8"),
                "Text before\nRecognized figure text\nText after",
            )
            self.assertFalse((output / "text_with_figure_ocr.txt").exists())

    def test_complete_classified_list_replaces_page_elements(self):
        page = {"page": 8, "width": 600, "height": 800, "elements": [{"id": 1}, {"id": 2}]}
        classified = [{"id": 1}, {"id": 2}, {"id": "2::table-2"}]
        page_results = {7: page}

        _replace_page_elements(page_results, 7, classified)

        self.assertIs(page["elements"], classified)
        self.assertEqual(len(page["elements"]), 3)

    def test_synthetic_table_does_not_inflate_drawing_clusters(self):
        results = {
            "pages": [{
                "page": 8,
                "width": 600,
                "height": 800,
                "elements": [
                    {"id": "drawing", "source": "pymupdf_drawing"},
                    {
                        "id": "drawing::table-2",
                        "source": "pymupdf_drawing",
                        "source_element_id": "drawing",
                        "classification": {"type": "table"},
                    },
                    {"id": "text", "source": "pymupdf_text"},
                ],
            }]
        }

        stats = compute_statistics(results)

        self.assertEqual(stats["pages"][0]["drawing_clusters"], 1)
        self.assertEqual(stats["pages"][0]["total_elements"], 3)

    def test_single_table_drawing_remains_a_drawing_cluster(self):
        results = {
            "pages": [{
                "page": 7,
                "width": 600,
                "height": 800,
                "elements": [{
                    "id": "drawing",
                    "source": "pymupdf_drawing",
                    "classification": {"type": "table"},
                }],
            }]
        }

        stats = compute_statistics(results)

        self.assertEqual(stats["pages"][0]["drawing_clusters"], 1)


class TableExportTests(unittest.TestCase):
    def test_table_caption_and_cells_export_as_separated_objects(self):
        table_bbox = [100, 100, 300, 180]

        class FakeTable:
            bbox = table_bbox

            def extract(self):
                return [["Name", "Value"], ["A", "1"], ["B", "2"]]

        class FakePage:
            def find_tables(self):
                return SimpleNamespace(tables=[FakeTable()])

        class FakeDocument:
            def __getitem__(self, _page_index):
                return FakePage()

        results = {
            "pages": [{
                "page": 1,
                "elements": [
                    {
                        "id": "caption",
                        "order": 1,
                        "text": "Table 1: Sample",
                        "classification": {
                            "type": "table_caption",
                            "linked_elements": ["table"],
                        },
                    },
                    {
                        "id": "table",
                        "order": 2,
                        "bbox": table_bbox,
                        "_table_regions": [{"bbox": table_bbox}],
                        "classification": {"type": "table"},
                    },
                    {
                        "id": "table-text",
                        "order": 3,
                        "text": "duplicate extracted text",
                        "bbox": table_bbox,
                        "classification": {"type": "body_text"},
                    },
                    {
                        "id": "figure-caption",
                        "order": 4,
                        "text": "Figure 1: Example",
                        "classification": {"type": "figure_caption"},
                    },
                ],
            }]
        }

        with tempfile.TemporaryDirectory() as output_dir:
            _export_text_files(results, output_dir=output_dir, doc=FakeDocument())

            with open(
                os.path.join(output_dir, "pict_и_table.txt"),
                "r",
                encoding="utf-8",
            ) as output_file:
                exported = output_file.read()

        self.assertEqual(
            exported,
            "Table 1: Sample\nName\tValue\nA\t1\nB\t2\n\nFigure 1: Example",
        )

    def test_raster_table_ocr_is_exported_with_its_caption(self):
        table_bbox = [100, 100, 300, 180]

        class FakeDocument:
            def extract_image(self, xref):
                self.extracted_xref = xref
                return {"image": b"raster bytes"}

        results = {
            "pages": [{
                "page": 1,
                "elements": [
                    {
                        "id": "raster-caption",
                        "order": 1,
                        "text": "Таблица 2 – Из изображения",
                        "classification": {
                            "type": "table_caption",
                            "linked_elements": ["raster-table"],
                        },
                    },
                    {
                        "id": "raster-table",
                        "order": 2,
                        "source": "pymupdf_image",
                        "xref": 42,
                        "bbox": table_bbox,
                        "_raster_table_candidate": {
                            "status": "probable_raster_table",
                            "caption_ids": ["raster-caption"],
                        },
                        "classification": {"type": "table"},
                    },
                ],
            }]
        }
        document = FakeDocument()

        with tempfile.TemporaryDirectory() as output_dir:
            with patch("main.extract_raster_table_text", return_value="A\tB\n1\t2") as ocr:
                _export_text_files(results, output_dir=output_dir, doc=document)

            with open(
                os.path.join(output_dir, "pict_и_table.txt"),
                "r",
                encoding="utf-8",
            ) as output_file:
                exported = output_file.read()

        ocr.assert_called_once_with(b"raster bytes")
        self.assertEqual(document.extracted_xref, 42)
        self.assertEqual(exported, "Таблица 2 – Из изображения\nA\tB\n1\t2")


if __name__ == "__main__":
    unittest.main()
