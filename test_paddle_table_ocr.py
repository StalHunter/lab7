"""Tests for converting PaddleOCR table results into rows and columns."""

import unittest
from unittest.mock import patch

from classifier import paddle_table_ocr
from classifier.paddle_table_ocr import _table_html_to_text, extract_table_text


class FakePaddleEngine:
    def __init__(self, results):
        self.results = results
        self.received_image = None
        self.received_options = None

    def predict(self, input, **options):
        self.received_image = input
        self.received_options = options
        return self.results


class PaddleTableOCRTests(unittest.TestCase):
    def test_windows_unicode_home_uses_ascii_model_cache(self):
        with patch.object(paddle_table_ocr.os, "name", "nt"), patch.object(
            paddle_table_ocr.os.path, "expanduser", return_value="C:\\Users\\Оля"
        ), patch.dict(
            paddle_table_ocr.os.environ,
            {"PUBLIC": "C:\\Users\\Public"},
            clear=True,
        ):
            paddle_table_ocr._configure_model_cache()

            self.assertEqual(
                paddle_table_ocr.os.environ["PADDLE_PDX_CACHE_HOME"],
                "C:\\Users\\Public\\PaddleXCache",
            )

    def test_explicit_model_cache_is_preserved(self):
        with patch.object(paddle_table_ocr.os, "name", "nt"), patch.dict(
            paddle_table_ocr.os.environ,
            {"PADDLE_PDX_CACHE_HOME": "D:\\models"},
            clear=True,
        ):
            paddle_table_ocr._configure_model_cache()

            self.assertEqual(
                paddle_table_ocr.os.environ["PADDLE_PDX_CACHE_HOME"],
                "D:\\models",
            )

    def test_html_table_preserves_rows_columns_and_merged_cells(self):
        table_html = (
            "<table><tr><th>Name</th><th>Value</th></tr>"
            "<tr><td rowspan='2'>A</td><td>1</td></tr>"
            "<tr><td>2</td></tr></table>"
        )

        self.assertEqual(
            _table_html_to_text(table_html),
            "Name\tValue\nA\t1\n\t2",
        )

    def test_extract_table_text_reads_html_from_paddle_result(self):
        from io import BytesIO

        from PIL import Image

        image_buffer = BytesIO()
        Image.new("RGB", (4, 4), "white").save(image_buffer, format="PNG")
        engine = FakePaddleEngine([{
            "res": {
                "table_res_list": [{
                    "pred_html": "<table><tr><td>left</td><td>right</td></tr></table>"
                }]
            }
        }])

        table_text = extract_table_text(image_buffer.getvalue(), engine=engine)

        self.assertEqual(table_text, "left\tright")
        self.assertEqual(engine.received_image.shape, (4, 4, 3))
        self.assertFalse(engine.received_options["use_layout_detection"])

    def test_missing_table_result_is_reported(self):
        from io import BytesIO

        from PIL import Image

        image_buffer = BytesIO()
        Image.new("RGB", (2, 2), "white").save(image_buffer, format="PNG")

        with self.assertRaisesRegex(RuntimeError, "did not return any table cells"):
            extract_table_text(image_buffer.getvalue(), engine=FakePaddleEngine([{}]))


if __name__ == "__main__":
    unittest.main()
