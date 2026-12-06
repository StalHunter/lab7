import unittest

from formula_ocr import _formula_records


class FormulaOCRTests(unittest.TestCase):
    def test_converts_formula_bbox_from_rendered_pixels_to_pdf_points(self):
        result = {
            "formula_res_list": [
                {
                    "rec_formula": r"\frac{a}{b}",
                    "dt_polys": [20, 40, 100, 80],
                },
            ]
        }

        formulas = _formula_records(
            result,
            page=_FakePage(width=100, height=100),
            pixmap=_FakePixmap(width=200, height=200),
        )

        self.assertEqual(formulas, [{
            "bbox": [10.0, 20.0, 50.0, 40.0],
            "latex": r"\frac{a}{b}",
            "engine": "PP-FormulaNet",
        }])


class _FakeRect:
    def __init__(self, width, height):
        self.width = width
        self.height = height


class _FakePage:
    def __init__(self, width, height):
        self.rect = _FakeRect(width, height)


class _FakePixmap:
    def __init__(self, width, height):
        self.width = width
        self.height = height


if __name__ == "__main__":
    unittest.main()
