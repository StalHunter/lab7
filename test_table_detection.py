"""Regression tests for PDF table-region integration."""

import unittest
from pathlib import Path

import pymupdf

from layout_extractor import LayoutExtractor
from classifier.pipeline import (
    _canonicalize_table_element,
    _expand_multi_table_elements,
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

    def test_page7_caption_is_line_bounded(self):
        elements = LayoutExtractor.extract_page_data(self.doc[6])
        captions = [e for e in elements if (e.get("text") or "").startswith("Таблица 3")]
        self.assertEqual(len(captions), 1)
        caption = captions[0]
        self.assertEqual(caption["text"], "Таблица 3 Методы списков")
        self.assertNotIn("l.append", caption["text"])
        self.assertLessEqual(caption["bbox"][3], 666.53)
        self.assertEqual(caption["source_element_id"], 8)
        self.assertEqual(caption["source_bbox"], [119.18, 639.21, 537.46, 745.27])

    def test_page8_continuation_caption_is_separate(self):
        elements = LayoutExtractor.extract_page_data(self.doc[7])
        caption = next(e for e in elements if (e.get("text") or "").startswith("Продолжение таблицы 3"))
        self.assertEqual(caption["text"], "Продолжение таблицы 3")
        self.assertNotIn("l.index", caption["text"])
        table_bbox = list(self.doc[7].find_tables().tables[0].bbox)
        self.assertLess(caption["bbox"][3], table_bbox[1])

    def test_page10_mixed_caption_block_splits_in_reading_order(self):
        elements = LayoutExtractor.extract_page_data(self.doc[9])
        split = [e for e in elements if e.get("source_element_id") == 2]
        self.assertEqual([e["text"] for e in split], [
            "Рис. 7.",
            "В таблицах 6 и 7 перечислены флаги.",
            "Таблица 6 – Флаги 1",
        ])
        self.assertEqual([e["order"] for e in split], sorted(e["order"] for e in split))
        self.assertEqual(split[0]["bbox"], [280.85, 158.05, 320.35, 171.33])
        self.assertEqual(split[1]["bbox"], [56.52, 174.25, 262.97, 187.53])
        self.assertEqual(split[2]["bbox"], [56.52, 190.09, 171.5, 203.37])

    def test_ordinary_multiline_block_remains_intact(self):
        block = {
            "bbox": [10, 20, 100, 50],
            "lines": [
                {"bbox": [10, 20, 100, 30], "spans": [{"text": "Обычный первый абзац", "font": "F", "size": 10, "flags": 0}]},
                {"bbox": [10, 35, 95, 50], "spans": [{"text": "Обычный второй абзац", "font": "F", "size": 10, "flags": 0}]},
            ],
        }
        elements = LayoutExtractor._expand_text_block(block, 0)
        self.assertEqual(len(elements), 1)
        self.assertIn("Обычный первый абзац", elements[0]["text"])
        self.assertIn("Обычный второй абзац", elements[0]["text"])

    def test_single_word_table_heading_is_not_caption_title(self):
        block = {
            "bbox": [0, 0, 200, 60],
            "lines": [
                {"bbox": [140, 0, 200, 12], "spans": [{"text": "Таблица 12", "size": 12, "flags": 0}]},
                {"bbox": [10, 16, 55, 28], "spans": [{"text": "Метод", "size": 12, "flags": 16}]},
                {"bbox": [10, 32, 120, 44], "spans": [{"text": "Описание", "size": 12, "flags": 0}]},
            ],
        }
        groups = LayoutExtractor._semantic_line_groups(block)
        self.assertEqual([" ".join(LayoutExtractor._line_text(line) for line in group) for group in groups], [
            "Таблица 12", "Метод Описание"
        ])

    def test_multiword_table_row_is_not_caption_title_without_style_geometry(self):
        block = {
            "bbox": [0, 0, 240, 70],
            "lines": [
                {"bbox": [150, 0, 220, 12], "spans": [{"text": "Таблица 14", "size": 12, "flags": 0}]},
                {"bbox": [10, 16, 130, 28], "spans": [{"text": "Описание метода", "size": 12, "flags": 16}]},
                {"bbox": [12, 32, 140, 44], "spans": [{"text": "Параметр значения", "size": 12, "flags": 16}]},
            ],
        }
        groups = LayoutExtractor._semantic_line_groups(block)
        self.assertEqual([" ".join(LayoutExtractor._line_text(line) for line in group) for group in groups], [
            "Таблица 14", "Описание метода Параметр значения"
        ])

    def test_continuation_caption_stays_separate_without_punctuation(self):
        block = {
            "bbox": [0, 0, 240, 70],
            "lines": [
                {"bbox": [120, 0, 230, 12], "spans": [{"text": "Продолжение таблицы 3", "size": 12, "flags": 0}]},
                {"bbox": [10, 16, 180, 28], "spans": [{"text": "Описание метода списка", "size": 12, "flags": 0}]},
                {"bbox": [10, 32, 180, 44], "spans": [{"text": "Параметр значения", "size": 12, "flags": 0}]},
            ],
        }
        groups = LayoutExtractor._semantic_line_groups(block)
        self.assertEqual([" ".join(LayoutExtractor._line_text(line) for line in group) for group in groups], [
            "Продолжение таблицы 3", "Описание метода списка Параметр значения"
        ])

    def test_english_continuation_caption_stays_separate(self):
        block = {
            "bbox": [0, 0, 240, 70],
            "lines": [
                {"bbox": [120, 0, 230, 12], "spans": [{"text": "Continuation of table 3", "size": 12, "flags": 0}]},
                {"bbox": [10, 16, 180, 28], "spans": [{"text": "Description of method", "size": 12, "flags": 0}]},
            ],
        }
        groups = LayoutExtractor._semantic_line_groups(block)
        self.assertEqual([" ".join(LayoutExtractor._line_text(line) for line in group) for group in groups], [
            "Continuation of table 3", "Description of method"
        ])

    def test_single_word_caption_requires_strong_evidence(self):
        block = {
            "bbox": [0, 0, 200, 70],
            "lines": [
                {"bbox": [150, 0, 200, 12], "spans": [{"text": "Таблица 13", "size": 12, "flags": 0}]},
                {"bbox": [96, 20, 104, 34], "spans": [{"text": "Сводка", "size": 14, "flags": 16}]},
                {"bbox": [10, 40, 180, 52], "spans": [{"text": "Данные таблицы", "size": 12, "flags": 0}]},
            ],
        }
        groups = LayoutExtractor._semantic_line_groups(block)
        self.assertEqual([" ".join(LayoutExtractor._line_text(line) for line in group) for group in groups], [
            "Таблица 13 Сводка", "Данные таблицы"
        ])

    def test_mixed_markers_keep_intervening_ordinary_lines_together(self):
        block = {
            "bbox": [0, 0, 300, 80],
            "lines": [
                {"bbox": [0, 0, 50, 12], "spans": [{"text": "Рис. 8.", "size": 12, "flags": 0}]},
                {"bbox": [0, 16, 220, 28], "spans": [{"text": "Первое описание рисунка.", "size": 12, "flags": 0}]},
                {"bbox": [0, 32, 220, 44], "spans": [{"text": "Второе описание рисунка.", "size": 12, "flags": 0}]},
                {"bbox": [0, 48, 130, 60], "spans": [{"text": "Таблица 9 – Пример", "size": 12, "flags": 16}]},
            ],
        }
        groups = LayoutExtractor._semantic_line_groups(block)
        self.assertEqual([" ".join(LayoutExtractor._line_text(line) for line in group) for group in groups], [
            "Рис. 8.", "Первое описание рисунка. Второе описание рисунка.", "Таблица 9 – Пример"
        ])

    def test_split_ids_are_deterministic_unique_and_provenance_preserved(self):
        first = LayoutExtractor.extract_page_data(self.doc[9])
        second = LayoutExtractor.extract_page_data(self.doc[9])
        first_ids = [e["id"] for e in first if e.get("source_element_id") == 2]
        second_ids = [e["id"] for e in second if e.get("source_element_id") == 2]
        self.assertEqual(first_ids, second_ids)
        self.assertEqual(len(first_ids), len(set(first_ids)))
        self.assertTrue(all(e["source"] == "pymupdf_text" for e in first if e.get("source_element_id") == 2))
        self.assertTrue(all(e["source_bbox"] == [56.52, 158.05, 320.35, 203.37] for e in first if e.get("source_element_id") == 2))

    def test_split_text_is_not_lost_or_duplicated(self):
        page = self.doc[9]
        elements = LayoutExtractor.extract_page_data(page)
        split = [e for e in elements if e.get("source_element_id") == 2]
        self.assertEqual(" ".join(e["text"] for e in split), " ".join([
            "Рис. 7.",
            "В таблицах 6 и 7 перечислены флаги.",
            "Таблица 6 – Флаги 1",
        ]))

    def test_split_ids_are_unique_across_affected_pages(self):
        ids = []
        for page_number in (7, 8, 10):
            elements = LayoutExtractor.extract_page_data(self.doc[page_number - 1])
            ids.extend(e["id"] for e in elements if e.get("source_element_id") is not None)
        self.assertEqual(len(ids), len(set(ids)))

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

    def test_multiple_regions_create_independent_tables_with_provenance(self):
        source_bbox = [0, 0, 600, 800]
        regions = [
            {"bbox": [100, 100, 300, 250], "rows": 2, "cols": 2},
            {"bbox": [100, 400, 300, 550], "rows": 3, "cols": 2},
        ]
        element = {
            "id": "drawing-1",
            "source": "pymupdf_drawing",
            "bbox": source_bbox,
            "_table_regions": regions,
            "classification": {
                "type": "table",
                "linked_elements": [],
                "features": {"bbox": source_bbox},
            },
        }
        tables = _expand_multi_table_elements([element])
        self.assertEqual(len(tables), 2)
        self.assertEqual([table["bbox"] for table in tables], [
            [100.0, 100.0, 300.0, 250.0],
            [100.0, 400.0, 300.0, 550.0],
        ])
        self.assertEqual([table["source_bbox"] for table in tables], [source_bbox, source_bbox])
        self.assertEqual(tables[0]["id"], "drawing-1")
        self.assertEqual(tables[1]["source_element_id"], "drawing-1")
        self.assertEqual([table["table_region_index"] for table in tables], [0, 1])
        self.assertEqual([len(table["_table_regions"]) for table in tables], [1, 1])

    def test_ordinary_drawing_without_table_region_is_unchanged(self):
        drawing = {
            "id": "drawing-plain",
            "source": "pymupdf_drawing",
            "bbox": [10, 20, 30, 40],
            "paths": [{"type": "line"}],
            "classification": {"type": "drawing", "features": {"bbox": [10, 20, 30, 40]}},
        }
        result = _expand_multi_table_elements([drawing])
        self.assertEqual(result, [drawing])

    def test_overlapping_source_elements_do_not_duplicate_assigned_regions(self):
        from classifier.pipeline import _assign_table_regions
        elements = [
            {"id": "drawing", "source": "pymupdf_drawing", "bbox": [0, 0, 600, 800]},
            {"id": "text", "source": "pymupdf_text", "bbox": [50, 50, 550, 750]},
        ]
        _assign_table_regions(elements, [{"bbox": [100, 100, 300, 250]}])
        self.assertEqual(len(elements[0].get("_table_regions", [])), 1)
        self.assertEqual(elements[1].get("_table_regions", []), [])

    def test_captions_link_to_individual_expanded_tables(self):
        table_source = {
            "id": "drawing-2", "source": "pymupdf_drawing", "bbox": [0, 0, 600, 800],
            "_table_regions": [
                {"bbox": [100, 120, 300, 300]},
                {"bbox": [100, 420, 300, 600]},
            ],
            "classification": {"type": "table", "linked_elements": [], "features": {"bbox": [0, 0, 600, 800]}},
        }
        tables = _expand_multi_table_elements([table_source])
        captions = [
            {"id": "cap-1", "bbox": [120, 80, 280, 100], "classification": {"type": "table_caption", "linked_elements": []}},
            {"id": "cap-2", "bbox": [120, 380, 280, 400], "classification": {"type": "table_caption", "linked_elements": []}},
        ]
        linked = _link_captions(captions + tables)
        self.assertEqual(linked[0]["classification"]["linked_elements"], ["drawing-2"])
        self.assertEqual(linked[1]["classification"]["linked_elements"], [tables[1]["id"]])
        self.assertEqual(tables[0]["classification"]["linked_elements"], ["cap-1"])
        self.assertEqual(tables[1]["classification"]["linked_elements"], ["cap-2"])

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
