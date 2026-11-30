"""Regression tests for PDF table-region integration."""

import unittest
from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from layout_extractor import LayoutExtractor
from classifier.pipeline import (
    _canonicalize_table_element,
    _expand_multi_table_elements,
    _link_captions,
    _mark_raster_table_candidates,
    classify_page,
)
from classifier.raster_tables import (
    MIN_GRID_COHERENCE,
    _grid_coherence,
    _has_strong_grid_evidence,
    analyze_image_bytes,
)
from classifier.rules import classify_table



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

    def test_title_page_fragments_do_not_inherit_the_full_source_block_bbox(self):
        elements = LayoutExtractor.extract_page_data(self.doc[0])
        publisher = next(
            e for e in elements
            if (e.get("text") or "").startswith("Петрозаводск Издательство")
        )
        self.assertGreater(publisher["bbox"][1], 640)
        self.assertLess(publisher["bbox"][3] - publisher["bbox"][1], 30)

    def test_title_page_publisher_year_is_not_a_heading(self):
        page = self.doc[0]
        classified = classify_page(
            LayoutExtractor.extract_page_data(page),
            page.rect.width,
            page.rect.height,
            doc=self.doc,
            page=page,
            page_index=0,
        )
        year = next(element for element in classified if element.get("text") == "2023")
        self.assertNotEqual(year["classification"]["type"], "heading_1")

    def test_page_six_paragraph_is_not_classified_as_a_page_number(self):
        page = self.doc[5]
        elements = LayoutExtractor.extract_page_data(page)
        classified = classify_page(elements, page.rect.width, page.rect.height, page=page)
        paragraph = next(
            e for e in classified
            if (e.get("text") or "").startswith("Тип")
        )
        self.assertNotEqual(paragraph["classification"]["type"], "page_number")

    def test_page_six_centered_heading_is_separate_from_following_paragraph(self):
        elements = LayoutExtractor.extract_page_data(self.doc[5])
        heading = next(e for e in elements if e.get("text") == "Строка")
        paragraph = next(
            e for e in elements if (e.get("text") or "").startswith("Тип")
        )

        self.assertLess(heading["bbox"][3], paragraph["bbox"][1])
        self.assertLess(heading["bbox"][2] - heading["bbox"][0], 50)

    def test_real_page_numbers_have_compact_bboxes(self):
        for page_index in (2, 4, 6, 8):
            page = self.doc[page_index]
            classified = classify_page(
                LayoutExtractor.extract_page_data(page),
                page.rect.width,
                page.rect.height,
                page=page,
            )
            page_numbers = [
                e for e in classified
                if e.get("classification", {}).get("type") == "page_number"
            ]
            self.assertEqual(len(page_numbers), 1)
            bbox = page_numbers[0]["bbox"]
            self.assertLess(bbox[2] - bbox[0], page.rect.width * 0.15)
            self.assertLess(bbox[3] - bbox[1], page.rect.height * 0.04)

    def test_page8_continuation_caption_is_separate(self):
        elements = LayoutExtractor.extract_page_data(self.doc[7])
        caption = next(e for e in elements if (e.get("text") or "").startswith("Продолжение таблицы 3"))
        self.assertEqual(caption["text"], "Продолжение таблицы 3")
        self.assertNotIn("l.index", caption["text"])
        table_bbox = list(self.doc[7].find_tables().tables[0].bbox)
        self.assertLess(caption["bbox"][3], table_bbox[1])

    def test_table_rows_and_following_paragraph_have_separate_bboxes(self):
        page = self.doc[8]
        elements = LayoutExtractor.extract_page_data(page)
        table_bbox = list(page.find_tables().tables[1].bbox)
        table_text = next(
            e for e in elements if (e.get("text") or "").startswith("Метод Описание")
        )
        paragraph = next(
            e for e in elements if (e.get("text") or "").startswith("Длины списков")
        )
        self.assertGreaterEqual(table_text["bbox"][0], table_bbox[0] - 0.5)
        self.assertGreaterEqual(table_text["bbox"][1], table_bbox[1] - 0.5)
        self.assertLessEqual(table_text["bbox"][2], table_bbox[2] + 0.5)
        self.assertLessEqual(table_text["bbox"][3], table_bbox[3] + 0.5)
        self.assertGreater(paragraph["bbox"][1], table_bbox[3])

    def test_page_twelve_code_output_remains_separate_from_following_paragraph(self):
        elements = LayoutExtractor.extract_page_data(self.doc[11])
        code_output = next(
            e for e in elements if (e.get("text") or "").startswith("s = range(10, 13)")
        )
        paragraph = next(
            e for e in elements if (e.get("text") or "").startswith("DataFrame")
        )

        self.assertLess(code_output["bbox"][3], paragraph["bbox"][1])

    def test_page_twelve_code_output_is_classified_as_text(self):
        page = self.doc[11]
        elements = LayoutExtractor.extract_page_data(page)
        classified = classify_page(
            elements, page.rect.width, page.rect.height, doc=self.doc, page=page
        )
        code_output = next(
            e for e in classified if (e.get("text") or "").startswith("s = range(10, 13)")
        )

        self.assertEqual(code_output["classification"]["type"], "text")

    def test_reported_pdf_code_and_prose_examples_are_not_formulas(self):
        examples = {
            4: ("Удобным инструментом",),
            5: ("Для того, чтобы подключить",),
            6: ("type(5)", "type(5 + 5j)", "a = 'Hello'"),
            8: ("print(d_1['name'])", "В словаре  d_1", "Некоторые методы словарей"),
            9: ("d_1.clear()", "ax1 = fig.add_subplot"),
            11: ("M = np.array",),
            12: ("pd.Series", "zip()"),
        }

        for page_number, prefixes in examples.items():
            page = self.doc[page_number - 1]
            classified = classify_page(
                LayoutExtractor.extract_page_data(page),
                page.rect.width,
                page.rect.height,
                doc=self.doc,
                page=page,
                page_index=page_number - 1,
            )
            for prefix in prefixes:
                with self.subTest(page=page_number, prefix=prefix):
                    element = next(
                        e for e in classified if prefix in (e.get("text") or "")
                    )
                    self.assertNotEqual(
                        element["classification"]["type"],
                        "formula",
                        element.get("text"),
                    )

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

    def test_table_captions_after_prose_are_split_and_linked(self):
        cases = [
            (8, "Таблица 5", "Список методов", "таблице 5"),
            (9, "Таблица 8", "Таблицы могу содержать", "Пример в таблице 8."),
        ]
        for page_index, caption_prefix, prose_prefix, prose_reference in cases:
            with self.subTest(caption=caption_prefix):
                page = self.doc[page_index]
                extracted = LayoutExtractor.extract_page_data(page)
                caption = next(
                    element for element in extracted
                    if (element.get("text") or "").startswith(caption_prefix)
                )
                prose = next(
                    element for element in extracted
                    if (element.get("text") or "").startswith(prose_prefix)
                )
                self.assertIn(prose_reference, prose["text"])
                self.assertNotIn(caption_prefix, prose["text"])

                classified = classify_page(
                    extracted,
                    page.rect.width,
                    page.rect.height,
                    doc=self.doc,
                    page=page,
                    page_index=page_index,
                )
                classified_caption = next(
                    element for element in classified
                    if element.get("id") == caption.get("id")
                )
                classified_prose = next(
                    element for element in classified
                    if element.get("id") == prose.get("id")
                )
                self.assertEqual(
                    classified_caption["classification"]["type"], "table_caption"
                )
                self.assertEqual(classified_prose["classification"]["type"], "text")
                target_id = classified_caption["classification"]["linked_elements"][0]
                target = next(element for element in classified if element.get("id") == target_id)
                self.assertEqual(target["classification"]["type"], "table")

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
                vector_tables = [
                    e for e in classified
                    if e["classification"]["type"] == "table"
                    and e.get("source") == "pymupdf_drawing"
                ]
                self.assertEqual(len(vector_tables), 1)
                regions = vector_tables[0].get("_table_regions", [])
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

    def test_page_ten_probable_raster_tables_are_classified_without_bbox_changes(self):
        page = self.doc[9]
        elements = LayoutExtractor.extract_page_data(page)
        original_bboxes = {
            (element.get("xref"), element.get("image_placement_index")): list(element["bbox"])
            for element in elements if element.get("source") == "pymupdf_image"
        }
        classified = classify_page(
            elements, page.rect.width, page.rect.height, doc=self.doc, page=page
        )
        captions = {element["id"]: element.get("text", "") for element in classified}
        raster_tables = [
            element for element in classified
            if element.get("_raster_table_candidate", {}).get("status") == "probable_raster_table"
            and any(captions.get(caption_id, "").startswith(("Таблица 6", "Таблица 7"))
                    for caption_id in element["_raster_table_candidate"]["caption_ids"])
        ]
        self.assertEqual(len(raster_tables), 2)
        for element in raster_tables:
            self.assertEqual(element["classification"]["type"], "table")
            key = (element.get("xref"), element.get("image_placement_index"))
            self.assertEqual(element["bbox"], original_bboxes[key])

        diagram = next(
            element for element in classified
            if element.get("source") == "pymupdf_image"
            and element.get("_raster_table_candidate", {}).get("status") == "ordinary_figure"
        )
        self.assertEqual(diagram["classification"]["type"], "figure")
        self.assertTrue(any(
            captions.get(caption_id, "").startswith("Рис. 7")
            for caption_id in diagram["_raster_table_candidate"]["caption_ids"]
        ))
        self.assertEqual(
            diagram["bbox"],
            original_bboxes[(diagram.get("xref"), diagram.get("image_placement_index"))],
        )
        self.assertTrue(any(
            element.get("source") == "pymupdf_drawing"
            and element["classification"]["type"] == "table"
            for element in classified
        ))

    def test_page_eleven_balanced_open_raster_table_is_classified(self):
        page = self.doc[10]
        elements = LayoutExtractor.extract_page_data(page)
        caption_text = {element["id"]: element.get("text", "") for element in elements}
        original_images = {
            (element.get("xref"), element.get("image_placement_index")): element
            for element in elements if element.get("source") == "pymupdf_image"
        }
        classified = classify_page(
            elements, page.rect.width, page.rect.height, doc=self.doc, page=page
        )
        table = next(
            element for element in classified
            if element.get("source") == "pymupdf_image"
            and any(caption_text.get(caption_id, "").startswith("Таблица 9")
                    for caption_id in element.get("_raster_table_candidate", {}).get("caption_ids", []))
        )
        original_image = original_images[
            (table.get("xref"), table.get("image_placement_index"))
        ]

        self.assertTrue(table["_raster_table_candidate"]["geometric_features"]["open_grid_evidence"])
        self.assertEqual(table["_raster_table_candidate"]["status"], "probable_raster_table")
        self.assertEqual(table["classification"]["type"], "table")
        self.assertEqual(table["bbox"], original_image["bbox"])

    def test_page_eleven_equation_fragments_form_one_formula_region(self):
        page = self.doc[10]
        elements = LayoutExtractor.extract_page_data(page)
        formula_regions = [element for element in elements if element.get("source_fragments")]

        self.assertEqual(len(formula_regions), 1)
        self.assertEqual(len(formula_regions[0]["source_fragments"]), 5)
        self.assertLess(formula_regions[0]["bbox"][0], 90)
        self.assertGreater(formula_regions[0]["bbox"][1], 580)
        self.assertLess(formula_regions[0]["bbox"][2], 150)
        self.assertGreater(formula_regions[0]["bbox"][3], 620)

        classified = classify_page(
            elements, page.rect.width, page.rect.height, doc=self.doc, page=page
        )
        formula = next(
            element for element in classified
            if element.get("source_fragments")
            and element["classification"]["type"] == "formula"
        )
        self.assertEqual(formula["bbox"], formula_regions[0]["bbox"])

    def test_conflicting_or_missing_raster_captions_remain_ambiguous(self):
        geometry = analyze_image_bytes(self._png_open_grid(True))
        image = {
            "id": "grid-image",
            "source": "pymupdf_image",
            "bbox": [100, 40, 340, 180],
            "xref": 1,
            "image_metadata": {"status": "available"},
            "raster_geometry": geometry,
        }
        table_caption = {
            "id": "table-caption",
            "source": "pymupdf_text",
            "text": "Таблица 1 – Пример",
            "bbox": [100, 10, 340, 30],
        }
        figure_caption = {
            "id": "figure-caption",
            "source": "pymupdf_text",
            "text": "Рис. 1 – Схема",
            "bbox": [100, 185, 340, 205],
        }

        conflicting = classify_page(
            [dict(table_caption), dict(figure_caption), dict(image)], 400, 220
        )
        conflicting_image = next(e for e in conflicting if e.get("source") == "pymupdf_image")
        self.assertEqual(
            conflicting_image["_raster_table_candidate"]["status"], "ambiguous_image"
        )
        self.assertEqual(conflicting_image["classification"]["type"], "figure")

        uncaptained = classify_page([dict(image)], 400, 220)
        uncaptained_image = next(e for e in uncaptained if e.get("source") == "pymupdf_image")
        self.assertEqual(
            uncaptained_image["_raster_table_candidate"]["status"], "ambiguous_image"
        )
        self.assertEqual(uncaptained_image["classification"]["type"], "figure")

    def test_raster_candidate_overlapping_vector_table_is_not_promoted(self):
        image = {
            "id": "grid-image",
            "source": "pymupdf_image",
            "bbox": [100, 40, 340, 180],
            "image_metadata": {"status": "available"},
            "raster_geometry": {"status": "available", "strong_grid_evidence": True},
        }
        caption = {
            "id": "table-caption",
            "source": "pymupdf_text",
            "text": "Таблица 1 – Пример",
            "bbox": [100, 10, 340, 30],
        }
        vector_regions = [{"bbox": [110, 50, 330, 170]}]

        _mark_raster_table_candidates([caption, image], vector_regions)
        candidate = image["_raster_table_candidate"]

        self.assertEqual(candidate["status"], "ambiguous_image")
        self.assertIn("overlaps_vector_table_region", candidate["evidence"])
        self.assertIsNone(classify_table({}, image, [caption, image]))

    @staticmethod
    def _png_table(border=True):
        image = Image.new("RGB", (240, 140), "white")
        draw = ImageDraw.Draw(image)
        if border:
            for x in (10, 90, 170, 230):
                draw.line((x, 10, x, 130), fill="black", width=3)
            for y in (10, 50, 90, 130):
                draw.line((10, y, 230, y), fill="black", width=3)
        else:
            for y in (20, 50, 80, 110):
                for x in (20, 100, 180):
                    draw.rectangle((x, y, x + 18, y + 8), fill="black")
        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

    def test_image_metadata_and_geometry_are_structured(self):
        elements = LayoutExtractor.extract_page_data(self.doc[7])
        image = next(e for e in elements if e["source"] == "pymupdf_image")
        self.assertEqual(image["xref"], 92)
        self.assertEqual(image["image_metadata"]["pixel_width"], 508)
        self.assertEqual(image["image_metadata"]["pixel_height"], 240)
        self.assertEqual(image["image_metadata"]["format"], "jpeg")
        self.assertEqual(image["image_metadata"]["bits_per_component"], 8)
        self.assertEqual(image["raster_geometry"]["status"], "available")

    def test_bordered_and_borderless_synthetic_images_have_deterministic_features(self):
        bordered = analyze_image_bytes(self._png_table(True))
        borderless = analyze_image_bytes(self._png_table(False))
        self.assertEqual(bordered, analyze_image_bytes(self._png_table(True)))
        self.assertGreaterEqual(bordered["repeated_row_boundaries"], 3)
        self.assertGreaterEqual(bordered["repeated_column_boundaries"], 3)
        self.assertTrue(bordered["strong_grid_evidence"])
        self.assertTrue(borderless["repeated_row_boundaries"] >= 3)
        self.assertTrue(borderless["repeated_column_boundaries"] >= 3)
        self.assertTrue(borderless["strong_grid_evidence"])

    @staticmethod
    def _png_open_grid(balanced=True):
        image = Image.new("RGB", (240, 140), "white")
        draw = ImageDraw.Draw(image)
        horizontal = (47, 93) if balanced else (30, 95)
        vertical = (80, 160) if balanced else (40, 160)
        for y in horizontal:
            draw.line((0, y, 239, y), fill="black", width=2)
        for x in vertical:
            draw.line((x, 0, x, 139), fill="black", width=2)
        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

    def test_balanced_open_grid_is_detected_but_irregular_crossings_are_not(self):
        balanced = analyze_image_bytes(self._png_open_grid(True))
        irregular = analyze_image_bytes(self._png_open_grid(False))

        self.assertTrue(balanced["open_grid_evidence"])
        self.assertTrue(balanced["strong_grid_evidence"])
        self.assertFalse(irregular["open_grid_evidence"])
        self.assertFalse(irregular["strong_grid_evidence"])

    def test_strong_grid_requires_nonzero_coherence_on_both_axes(self):
        self.assertEqual(_grid_coherence(0.0, 0.8), 0.0)  # zero row consistency
        self.assertEqual(_grid_coherence(0.8, 0.0), 0.0)  # zero column consistency
        self.assertEqual(_grid_coherence(0.0, 0.0), 0.0)  # zero harmonic coherence
        self.assertFalse(_has_strong_grid_evidence(True, 0.0, False))
        self.assertFalse(_has_strong_grid_evidence(True, MIN_GRID_COHERENCE - 0.01, False))
        self.assertTrue(_has_strong_grid_evidence(True, MIN_GRID_COHERENCE, False))
        self.assertFalse(_has_strong_grid_evidence(True, 0.8, True))

    def test_caption_association_is_one_to_one_and_aligned(self):
        images = [
            {"id": "img-a", "source": "pymupdf_image", "bbox": [10, 40, 110, 100],
             "image_metadata": {"status": "available"}, "raster_geometry": {"status": "available", "strong_grid_evidence": True}},
            {"id": "img-b", "source": "pymupdf_image", "bbox": [300, 40, 400, 100],
             "image_metadata": {"status": "available"}, "raster_geometry": {"status": "available", "strong_grid_evidence": True}},
        ]
        captions = [
            {"id": "cap-a", "source": "pymupdf_text", "text": "Table 1", "bbox": [20, 10, 100, 25]},
            {"id": "cap-b", "source": "pymupdf_text", "text": "Table 2", "bbox": [310, 10, 390, 25]},
        ]
        _mark_raster_table_candidates(captions + images)
        self.assertEqual(images[0]["_raster_table_candidate"]["caption_ids"], ["cap-a"])
        self.assertEqual(images[1]["_raster_table_candidate"]["caption_ids"], ["cap-b"])

    def test_unavailable_image_metadata_is_explicit_and_pending(self):
        image = {"id": 1, "source": "pymupdf_image", "bbox": [0, 30, 100, 100],
                 "image_metadata": {"status": "unavailable", "reason": "test"},
                 "raster_geometry": {"status": "unavailable", "reason": "image_bytes_unavailable"}}
        caption = {"id": 2, "source": "pymupdf_text", "text": "Table 1", "bbox": [0, 0, 100, 20]}
        _mark_raster_table_candidates([caption, image])
        self.assertEqual(image["_raster_table_candidate"]["status"], "pending_image_processing")
        self.assertEqual(image["_raster_table_candidate"]["image_metadata"]["status"], "unavailable")

    def test_image_without_caption_is_ambiguous(self):
        image = {"id": 1, "source": "pymupdf_image", "bbox": [0, 30, 100, 100],
                 "image_metadata": {"status": "available"},
                 "raster_geometry": {"status": "available", "diagonal_signal": False, "strong_grid_evidence": False}}
        _mark_raster_table_candidates([image])
        self.assertEqual(image["_raster_table_candidate"]["status"], "ambiguous_image")

    def test_illustration_near_table_caption_is_not_automatically_table(self):
        image = {"id": 1, "source": "pymupdf_image", "bbox": [0, 30, 100, 100],
                 "image_metadata": {"status": "available"},
                 "raster_geometry": {"status": "available", "diagonal_signal": True, "strong_grid_evidence": False}}
        caption = {"id": 2, "source": "pymupdf_text", "text": "Table 1", "bbox": [0, 0, 100, 20]}
        _mark_raster_table_candidates([caption, image])
        self.assertEqual(image["_raster_table_candidate"]["status"], "ambiguous_image")

    def test_figure_caption_and_illustration_remain_ordinary_figure(self):
        image = {"id": 1, "source": "pymupdf_image", "bbox": [0, 30, 100, 100],
                 "image_metadata": {"status": "available"},
                 "raster_geometry": {"status": "available", "diagonal_signal": True, "strong_grid_evidence": False}}
        caption = {"id": 2, "source": "pymupdf_text", "text": "Figure 1", "bbox": [0, 105, 100, 120]}
        _mark_raster_table_candidates([caption, image])
        self.assertEqual(image["_raster_table_candidate"]["status"], "ordinary_figure")

    def test_mixed_ids_with_equal_scores_are_sorted_deterministically(self):
        images = [
            {"id": "image-a", "source": "pymupdf_image", "bbox": [0, 40, 100, 100],
             "image_metadata": {"status": "available"},
             "raster_geometry": {"status": "available", "strong_grid_evidence": True}},
            {"id": 2, "source": "pymupdf_image", "bbox": [0, 40, 100, 100],
             "image_metadata": {"status": "available"},
             "raster_geometry": {"status": "available", "strong_grid_evidence": True}},
        ]
        captions = [{"id": 1, "source": "pymupdf_text", "text": "Table 1", "bbox": [0, 0, 100, 20]},
                    {"id": "cap-2", "source": "pymupdf_text", "text": "Table 2", "bbox": [0, 0, 100, 20]}]
        _mark_raster_table_candidates(captions + images)
        assigned = [image["_raster_table_candidate"]["caption_ids"][0] for image in images]
        self.assertEqual(set(assigned), {1, "cap-2"})

    def test_table_and_figure_caption_conflict_is_ambiguous(self):
        image = {"id": 1, "source": "pymupdf_image", "bbox": [0, 30, 100, 100],
                 "image_metadata": {"status": "available"},
                 "raster_geometry": {"status": "available", "strong_grid_evidence": True}}
        captions = [
            {"id": "table-cap", "source": "pymupdf_text", "text": "Таблица 1 – Пример", "bbox": [0, 0, 100, 20]},
            {"id": "figure-cap", "source": "pymupdf_text", "text": "Рисунок 2", "bbox": [0, 105, 100, 120]},
        ]
        _mark_raster_table_candidates(captions + [image])
        candidate = image["_raster_table_candidate"]
        self.assertEqual(candidate["status"], "ambiguous_image")
        self.assertIn("conflicting_caption_types", candidate["evidence"])
        self.assertEqual(set(candidate["caption_ids"]), {"table-cap", "figure-cap"})

    def test_russian_caption_markers_are_supported(self):
        cases = [
            ("Таблица 1 – Название", "table"),
            ("Продолжение таблицы 1", "table"),
            ("Рис. 1 – Название", "figure"),
            ("Рисунок 1 – Название", "figure"),
        ]
        for index, (text, kind) in enumerate(cases, start=1):
            image = {"id": index, "source": "pymupdf_image", "bbox": [0, 30, 100, 100],
                     "image_metadata": {"status": "available"},
                     "raster_geometry": {"status": "available", "strong_grid_evidence": True}}
            caption = {"id": index + 10, "source": "pymupdf_text", "text": text,
                       "bbox": [0, 0, 100, 20]}
            _mark_raster_table_candidates([caption, image])
            candidate = image["_raster_table_candidate"]
            self.assertEqual(candidate["caption_ids"], [index + 10])
            self.assertEqual(candidate["status"],
                             "probable_raster_table" if kind == "table" else "ordinary_figure")

    def test_figure_caption_explicitly_describing_grid_table_is_classified_as_table(self):
        image = {
            "id": "table-image",
            "source": "pymupdf_image",
            "bbox": [100, 40, 340, 180],
            "xref": 59,
            "image_metadata": {"status": "available"},
            "raster_geometry": {"status": "available", "strong_grid_evidence": True},
        }
        caption = {
            "id": "table-figure-caption",
            "source": "pymupdf_text",
            "text": "Рис. 5 Пример таблицы",
            "bbox": [100, 10, 340, 30],
        }

        classified = classify_page([caption, image], 400, 220)
        classified_image = next(
            element for element in classified if element.get("id") == "table-image"
        )
        classified_caption = next(
            element for element in classified
            if element.get("id") == "table-figure-caption"
        )

        self.assertEqual(
            classified_image["_raster_table_candidate"]["status"],
            "probable_raster_table",
        )
        self.assertEqual(classified_image["classification"]["type"], "table")
        self.assertEqual(classified_caption["classification"]["type"], "table_caption")
        self.assertIn("table-image", classified_caption["classification"]["linked_elements"])

    def test_page_five_table_reference_identifies_raster_table_without_reclassifying_prose(self):
        page = self.doc[4]
        elements = LayoutExtractor.extract_page_data(page)
        reference = next(
            element for element in elements
            if (element.get("text") or "").startswith("На рис. 5 приведен пример оформления таблицы")
        )
        classified = classify_page(
            elements, page.rect.width, page.rect.height, doc=self.doc, page=page, page_index=4
        )
        image = next(element for element in classified if element.get("xref") == 59)
        classified_reference = next(
            element for element in classified if element.get("id") == reference.get("id")
        )

        self.assertEqual(
            image["_raster_table_candidate"]["status"], "probable_raster_table"
        )
        self.assertEqual(image["classification"]["type"], "table")
        self.assertEqual(
            image["_raster_table_candidate"]["description_ids"], [reference["id"]]
        )
        self.assertEqual(classified_reference["classification"]["type"], "text")

    def test_table_and_figure_caption_conflict_preserves_both_ids(self):
        image = {"id": 1, "source": "pymupdf_image", "bbox": [0, 30, 100, 100],
                 "image_metadata": {"status": "available"},
                 "raster_geometry": {"status": "available", "strong_grid_evidence": True}}
        captions = [
            {"id": "table", "source": "pymupdf_text", "text": "Таблица 1 – Название", "bbox": [0, 0, 100, 20]},
            {"id": "figure", "source": "pymupdf_text", "text": "Рисунок 1 – Название", "bbox": [0, 105, 100, 125]},
        ]
        _mark_raster_table_candidates(captions + [image])
        candidate = image["_raster_table_candidate"]
        self.assertEqual(candidate["status"], "ambiguous_image")
        self.assertEqual(set(candidate["caption_ids"]), {"table", "figure"})
        self.assertIn("conflicting_caption_types", candidate["evidence"])

    def test_image_analysis_does_not_change_text_extraction(self):
        page = self.doc[7]
        before = [
            (element["id"], element.get("text"), element["bbox"], element["order"])
            for element in LayoutExtractor.extract_page_data(page)
            if element.get("source") == "pymupdf_text"
        ]
        after = [
            (element["id"], element.get("text"), element["bbox"], element["order"])
            for element in LayoutExtractor.extract_page_data(page)
            if element.get("source") == "pymupdf_text"
        ]
        self.assertEqual(before, after)
        self.assertEqual(len(before), 16)

    def test_partial_states_remain_pending(self):
        image = {"id": 1, "source": "pymupdf_image", "bbox": [0, 30, 100, 100],
                 "image_metadata": {"status": "unavailable", "reason": "partial_image_metadata"},
                 "raster_geometry": {"status": "available", "strong_grid_evidence": True}}
        _mark_raster_table_candidates([image])
        self.assertEqual(image["_raster_table_candidate"]["status"], "pending_image_processing")

    def test_missing_image_bytes_are_unavailable(self):
        result = analyze_image_bytes(b"")
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "image_bytes_unavailable")

    def test_perspective_grid_is_not_regular_grid(self):
        image = Image.new("L", (240, 160), 255)
        draw = ImageDraw.Draw(image)
        for y in (20, 60, 100, 140):
            draw.line((20, y, 220, y + 20), fill=0, width=2)
        for x in (30, 90, 150, 210):
            draw.line((x, 20, x + 20, 140), fill=0, width=2)
        output = BytesIO()
        image.save(output, format="PNG")
        result = analyze_image_bytes(output.getvalue())
        self.assertIn("perspective_grid_signal", result)
        self.assertFalse(result["strong_grid_evidence"])


if __name__ == "__main__":
    unittest.main()
