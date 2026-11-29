"""Stage 1 P0 regression tests for geometry and heading classification."""

import unittest

from classifier.features import (
    _count_segment_intersections,
    _looks_like_page_number,
    extract_drawing_features,
)
from classifier.pipeline import _assign_table_regions, _link_captions, classify_page
from classifier.rules import classify_heading, classify_page_number, classify_table


class CaptionLinkingTests(unittest.TestCase):
    @staticmethod
    def _element(element_id, kind, bbox, links=None, regions=None):
        element = {
            "id": element_id,
            "bbox": bbox,
            "classification": {
                "type": kind,
                "linked_elements": list(links or []),
            },
        }
        if regions is not None:
            element["_table_regions"] = regions
        return element

    def test_table_caption_links_to_nearby_table(self):
        caption = self._element("caption", "table_caption", [120, 80, 300, 100])
        table = self._element("table", "table", [100, 120, 400, 300])
        linked = _link_captions([caption, table])
        self.assertEqual(linked[0]["classification"]["linked_elements"], ["table"])
        self.assertEqual(linked[1]["classification"]["linked_elements"], ["caption"])

    def test_figure_caption_links_to_nearby_figure(self):
        caption = self._element("caption", "figure_caption", [120, 80, 300, 100])
        figure = self._element("figure", "figure", [100, 120, 400, 300])
        linked = _link_captions([caption, figure])
        self.assertEqual(linked[0]["classification"]["linked_elements"], ["figure"])
        self.assertEqual(linked[1]["classification"]["linked_elements"], ["caption"])

    def test_caption_does_not_link_to_distant_target(self):
        caption = self._element("caption", "table_caption", [120, 80, 300, 100])
        table = self._element("table", "table", [100, 400, 400, 600])
        linked = _link_captions([caption, table])
        self.assertEqual(linked[0]["classification"]["linked_elements"], [])
        self.assertEqual(linked[1]["classification"]["linked_elements"], [])

    def test_caption_does_not_link_to_horizontally_unrelated_target(self):
        caption = self._element("caption", "table_caption", [50, 80, 100, 100])
        table = self._element("table", "table", [250, 110, 500, 300])
        linked = _link_captions([caption, table])
        self.assertEqual(linked[0]["classification"]["linked_elements"], [])
        self.assertEqual(linked[1]["classification"]["linked_elements"], [])

    def test_table_region_bbox_is_used_over_drawing_cluster_bbox(self):
        caption = self._element("caption", "table_caption", [250, 260, 350, 280])
        table = self._element(
            "table", "table", [0, 0, 600, 1000],
            regions=[{"bbox": [200, 300, 400, 380]}],
        )
        linked = _link_captions([caption, table])
        self.assertEqual(linked[0]["classification"]["linked_elements"], ["table"])

    def test_caption_links_below_table(self):
        table = self._element("table", "table", [100, 100, 400, 200])
        caption = self._element("caption", "table_caption", [120, 220, 300, 240])
        linked = _link_captions([table, caption])
        self.assertEqual(linked[1]["classification"]["linked_elements"], ["table"])
        self.assertEqual(linked[0]["classification"]["linked_elements"], ["caption"])

    def test_bidirectional_links_do_not_duplicate_ids(self):
        caption = self._element("caption", "table_caption", [120, 80, 300, 100], links=["table"])
        table = self._element("table", "table", [100, 120, 400, 300], links=["caption"])
        linked = _link_captions([caption, table])
        linked = _link_captions(linked)
        self.assertEqual(linked[0]["classification"]["linked_elements"], ["table"])
        self.assertEqual(linked[1]["classification"]["linked_elements"], ["caption"])


class Stage1GeometryTests(unittest.TestCase):
    def test_real_intersections_and_endpoints(self):
        horizontal = [(0, 10, 10, 10), (0, 20, 10, 20)]
        vertical = [(0, 10, 0, 20), (5, 10, 5, 20)]
        self.assertEqual(_count_segment_intersections(horizontal, vertical), 4)

    def test_disjoint_segments_are_not_intersections(self):
        horizontal = [(0, 10, 4, 10)]
        vertical = [(8, 0, 8, 20)]
        self.assertEqual(_count_segment_intersections(horizontal, vertical), 0)

    def test_unsorted_lines_have_stable_spacing(self):
        element = {
            "bbox": [0, 0, 100, 100],
            "paths": [
                {"rect": [0, 40, 100, 42]},
                {"rect": [0, 0, 100, 2]},
                {"rect": [0, 20, 100, 22]},
                {"rect": [-1, 80, 1, 0]},
                {"rect": [49, 80, 51, 0]},
                {"rect": [99, 80, 101, 0]},
            ],
        }
        features = extract_drawing_features(element, 200, 200)
        self.assertEqual(features["_line_intersections"], 9)
        self.assertAlmostEqual(features["_grid_coherence"], 1.0)

    def test_geometry_features_are_consumed_by_table_classifier(self):
        element = {"source": "pymupdf_drawing", "bbox": [0, 0, 100, 100]}
        features = {
            "_line_count": 6,
            "_line_intersections": 9,
            "_grid_coherence": 1.0,
            "_rect_count": 0,
        }
        result = classify_table(features, element, [])
        self.assertIsNotNone(result)
        self.assertEqual(result.type, "table")

    def test_decorative_axes_are_not_tables(self):
        element = {"source": "pymupdf_drawing", "bbox": [0, 0, 100, 100]}
        features = {
            "_line_count": 2,
            "_line_intersections": 1,
            "_grid_coherence": 1.0,
            "_rect_count": 0,
        }
        self.assertIsNone(classify_table(features, element, []))


class Stage1PageNumberTests(unittest.TestCase):
    def test_integer_in_page_margin_is_page_number(self):
        result = classify_page_number(
            {"text": "10", "looks_like_page_number": True,
             "bbox_width_ratio": 0.03, "bbox_height_ratio": 0.02},
            {"text": "10", "bbox": [56, 765, 70, 790]},
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.type, "page_number")

    def test_explicit_page_marker_requires_a_compact_bbox(self):
        features = {
            "text": "стр. 10",
            "looks_like_page_number": True,
            "bbox_width_ratio": 0.08,
            "bbox_height_ratio": 0.02,
        }
        result = classify_page_number(features, {"text": "стр. 10"})
        self.assertIsNotNone(result)
        self.assertEqual(result.type, "page_number")

        features["bbox_width_ratio"] = 0.9
        self.assertIsNone(classify_page_number(features, {"text": "стр. 10"}))

    def test_explicit_page_marker_uses_margin_and_compact_geometry(self):
        self.assertTrue(_looks_like_page_number("стр. 10", 765, 778, 800))
        self.assertFalse(_looks_like_page_number(
            "Строка Тип string является строковым типом данных", 765, 778, 800
        ))

    def test_text_starting_with_stroka_is_not_a_page_marker(self):
        result = classify_page_number(
            {"text": "Строка Тип string является строковым типом данных",
             "looks_like_page_number": False,
             "bbox_width_ratio": 0.84, "bbox_height_ratio": 0.08},
            {"text": "Строка Тип string является строковым типом данных"},
        )
        self.assertIsNone(result)

    def test_dotted_section_number_is_not_page_number(self):
        result = classify_page_number(
            {"text": "1.2", "looks_like_page_number": True},
            {"text": "1.2", "bbox": [56, 200, 80, 220]},
        )
        self.assertIsNone(result)

    def test_integer_in_body_is_not_page_number_without_margin_signal(self):
        result = classify_page_number(
            {"text": "10", "looks_like_page_number": False},
            {"text": "10", "bbox": [56, 200, 70, 220]},
        )
        self.assertIsNone(result)


class Stage1HeadingTests(unittest.TestCase):
    def _features(self, text, ratio, bold=True, percentile=0.8):
        return {
            "text": text,
            "text_length": len(text),
            "font_size_ratio": ratio,
            "size_percentile": percentile,
            "is_bold": bold,
            "is_all_caps": text.isupper() and len(text) > 2,
            "is_title_case": text.istitle(),
            "x0_norm": 0.1,
            "x_center_norm": 0.2,
        }

    def test_three_numbered_heading_levels(self):
        for text, expected in (("1 Introduction", "heading_1"),
                               ("1.2 Methods", "heading_2"),
                               ("1.2.3 Details", "heading_3")):
            with self.subTest(text=text):
                result = classify_heading(self._features(text, 1.2), {"text": text})
                self.assertIsNotNone(result)
                self.assertEqual(result.type, expected)

    def test_unstyled_standalone_year_is_not_a_heading(self):
        features = self._features("2023", 0.92, False, 0.57)
        result = classify_heading(
            features, {"text": "2023", "bbox": [286, 674, 311, 686]}
        )
        self.assertIsNone(result)

    def test_unnumbered_levels_use_multiple_signals(self):
        cases = (("Overview", 1.8, 0.95, "heading_1"),
                 ("Methods", 1.4, 0.85, "heading_2"),
                 ("Details", 1.15, 0.7, "heading_3"))
        for text, ratio, percentile, expected in cases:
            with self.subTest(text=text):
                result = classify_heading(
                    self._features(text, ratio, True, percentile), {"text": text}
                )
                self.assertIsNotNone(result)
                self.assertEqual(result.type, expected)

    def test_text_inside_detected_table_is_not_heading(self):
        table_drawing = {
            "id": 1,
            "source": "pymupdf_drawing",
            "bbox": [50, 500, 540, 620],
            "_table_regions": [{"bbox": [50, 500, 540, 620]}],
        }
        cell_text = {
            "id": 2,
            "source": "pymupdf_text",
            "text": "6",
            "bbox": [380, 560, 395, 580],
        }
        result = classify_heading(
            self._features("6", 1.5, True, 0.9),
            cell_text,
            page_elements=[table_drawing, cell_text],
        )
        self.assertIsNone(result)

    def test_heading_outside_detected_table_remains_heading(self):
        table_drawing = {
            "id": 1,
            "source": "pymupdf_drawing",
            "bbox": [50, 500, 540, 620],
            "_table_regions": [{"bbox": [50, 500, 540, 620]}],
        }
        heading = {
            "id": 2,
            "source": "pymupdf_text",
            "text": "2 Methods",
            "bbox": [50, 200, 200, 225],
        }
        result = classify_heading(
            self._features("2 Methods", 1.2),
            heading,
            page_elements=[table_drawing, heading],
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.type, "heading_1")

    def test_heading_immediately_outside_table_boundary_remains_heading(self):
        table_drawing = {
            "id": 1,
            "source": "pymupdf_drawing",
            "bbox": [50, 500, 540, 620],
            "_table_regions": [{"bbox": [50, 500, 540, 620]}],
        }
        heading = {
            "id": 2,
            "source": "pymupdf_text",
            "text": "3 Results",
            "bbox": [50, 621, 200, 646],
        }
        result = classify_heading(
            self._features("3 Results", 1.2),
            heading,
            page_elements=[table_drawing, heading],
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.type, "heading_1")

    def test_non_numeric_text_inside_detected_table_is_not_heading(self):
        table_drawing = {
            "id": 1,
            "source": "pymupdf_drawing",
            "bbox": [50, 500, 540, 620],
            "_table_regions": [{"bbox": [50, 500, 540, 620]}],
        }
        cell_text = {
            "id": 2,
            "source": "pymupdf_text",
            "text": "Summary",
            "bbox": [380, 560, 460, 580],
        }
        result = classify_heading(
            self._features("Summary", 1.5, True, 0.9),
            cell_text,
            page_elements=[table_drawing, cell_text],
        )
        self.assertIsNone(result)

    def test_ambiguous_heading_falls_back(self):
        result = classify_heading(
            self._features("A short sentence", 1.05, False, 0.5),
            {"text": "A short sentence"},
        )
        self.assertIsNone(result)


class Stage1FormulaTests(unittest.TestCase):
    @staticmethod
    def _classify(text, fonts=None, source_fragments=None):
        element = {
            "id": "formula-regression",
            "source": "pymupdf_text",
            "text": text,
            "bbox": [100, 100, 400, 125],
            "fonts": fonts or [{"name": "CourierNewPSMT", "size": 12, "flags": 8}],
        }
        if source_fragments is not None:
            element["source_fragments"] = source_fragments
        return classify_page([element], 600, 800)[0]["classification"]["type"]

    def test_python_and_explanatory_text_are_not_formulas(self):
        examples = (
            "type(5)  # Целое число <class 'int'>",
            "type(5 + 5j)  # Комплексное число <class 'complex'>",
            "a = 'Hello' + ' ' + 'world'",
            "print(d_1['name'])",
            "d_1.clear()",
            "ax1 = fig.add_subplot(2, 2, 1)",
            "M = np.array([[2, 5], [1, -10]])",
            "int(x)",
            "np.sin(x)",
            "Google Colab provides a convenient hosted Python environment.",
        )
        for text in examples:
            with self.subTest(text=text):
                self.assertNotEqual(self._classify(text), "formula")

    def test_mathematical_expressions_and_symbols_remain_formulas(self):
        examples = (
            "x = y + z",
            "x_i + y^2 = z",
            "sin(x)",
            "sin(x) = x^2",
            "∑ i = 1 + n",
        )
        for text in examples:
            with self.subTest(text=text):
                self.assertEqual(self._classify(text), "formula")

    def test_grouped_multiple_font_math_fragments_remain_formulas(self):
        fonts = [
            {"name": "SymbolMT", "size": 12, "flags": 0},
            {"name": "TimesNewRomanPSMT", "size": 12, "flags": 0},
            {"name": "TimesNewRomanPS-ItalicMT", "size": 12, "flags": 2},
        ]
        symbols = "\uf03d \uf02b \uf0ee \uf0ed \uf0ec 3 10 1 x y"

        self.assertEqual(
            self._classify(symbols, fonts, source_fragments=[{}, {}, {}]),
            "formula",
        )


class Stage1ClassificationRegressionTests(unittest.TestCase):
    @staticmethod
    def _text_element(text, bbox, bold=False):
        return {
            "id": text,
            "source": "pymupdf_text",
            "bbox": bbox,
            "text": text,
            "fonts": [{"name": "Helvetica-Bold" if bold else "Helvetica",
                       "size": 12, "flags": 16 if bold else 0}],
        }

    @staticmethod
    def _classify(element, page_elements=None):
        elements = page_elements if page_elements is not None else [element]
        return classify_page(elements, 600, 800)[0]["classification"]["type"]

    def test_bottom_margin_page_numbers_are_page_numbers(self):
        for text in ("10", "11"):
            with self.subTest(text=text):
                element = self._text_element(text, [270, 760, 290, 775])
                self.assertEqual(self._classify(element), "page_number")

    def test_wide_page_number_bbox_is_rejected(self):
        element = self._text_element("3", [56, 765, 541, 790])
        self.assertNotEqual(self._classify(element), "page_number")

    def test_numbered_section_labels_are_not_page_numbers(self):
        for text in ("1.2", "1.2.3"):
            with self.subTest(text=text):
                element = self._text_element(text, [60, 180, 120, 195], bold=True)
                self.assertNotEqual(self._classify(element), "page_number")

    def test_regular_content_number_is_not_page_number(self):
        element = self._text_element("42", [60, 300, 80, 315])
        self.assertNotEqual(self._classify(element), "page_number")

    def test_numeric_element_inside_table_is_not_heading(self):
        element = self._text_element("12", [110, 120, 135, 135], bold=True)
        _assign_table_regions([element], [{"bbox": [100, 100, 300, 250]}])
        self.assertNotEqual(self._classify(element), "heading")
        self.assertFalse(self._classify(element).startswith("heading_"))

    def test_heading_outside_table_is_preserved(self):
        heading = self._text_element("1.2 Methods", [40, 160, 220, 180], bold=True)
        _assign_table_regions([heading], [{"bbox": [300, 200, 500, 400]}])
        self.assertEqual(self._classify(heading), "heading_2")

    def test_heading_near_but_outside_table_is_preserved(self):
        heading = self._text_element("1.2 Methods", [40, 180, 220, 200], bold=True)
        _assign_table_regions([heading], [{"bbox": [230, 100, 500, 300]}])
        self.assertEqual(self._classify(heading), "heading_2")


if __name__ == "__main__":
    unittest.main()
