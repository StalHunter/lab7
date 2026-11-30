"""Tests for local OCR selection and figure-text export."""

from io import BytesIO
import unittest
from unittest.mock import patch
import subprocess

import fitz
from PIL import Image, ImageDraw

from tesseract_ocr import (
    _has_text_figure_ink,
    _is_text_figure,
    _run_tesseract,
    ocr_figure_images,
)


class TesseractOcrTests(unittest.TestCase):
    def setUp(self):
        self.document = fitz.open()
        self.page = self.document.new_page(width=100, height=100)
        self.page.insert_text((20, 30), "figure", fontsize=12)

    def tearDown(self):
        self.document.close()

    def test_text_figure_heuristic_accepts_prose_and_rejects_screenshot_text(self):
        prose = "\n".join([
            "This inserted image contains a full paragraph of ordinary readable text.",
            "The body text continues across the entire width like a printed document.",
            "It should be read as document prose instead of application interface labels.",
        ])
        text_image = Image.new("L", (200, 120), 255)
        draw = ImageDraw.Draw(text_image)
        for top in (10, 30, 50, 70):
            draw.rectangle((0, top, 199, top + 3), fill=0)
        text_bytes = BytesIO()
        text_image.save(text_bytes, format="PNG")

        screenshot_image = Image.new("L", (200, 120), 255)
        screenshot_draw = ImageDraw.Draw(screenshot_image)
        screenshot_draw.rectangle((0, 0, 9, 9), fill=0)
        screenshot_bytes = BytesIO()
        screenshot_image.save(screenshot_bytes, format="PNG")
        screenshot_text = "Python 3.11.2 Setup\nInstall Now\nCustomize installation"

        self.assertTrue(_has_text_figure_ink(text_bytes.getvalue()))
        self.assertTrue(_is_text_figure(prose))
        self.assertFalse(_has_text_figure_ink(screenshot_bytes.getvalue()))
        self.assertFalse(_is_text_figure(screenshot_text))

    @patch("tesseract_ocr._has_text_figure_ink", return_value=True)
    @patch("tesseract_ocr._is_text_figure", return_value=True)
    @patch("tesseract_ocr._run_tesseract", return_value="Recognized figure")
    @patch("tesseract_ocr._find_tesseract", return_value="tesseract")
    def test_only_figure_images_are_sent_to_ocr(
        self, find_tesseract, run_tesseract, is_text_figure, has_text_figure_ink
    ):
        figure = {
            "source": "pymupdf_image",
            "bbox": [10, 10, 90, 50],
            "classification": {"type": "figure"},
        }
        table = {
            "source": "pymupdf_image",
            "bbox": [10, 50, 90, 90],
            "classification": {"type": "table"},
        }
        text = {
            "source": "pymupdf_text",
            "bbox": [10, 10, 90, 50],
            "classification": {"type": "text"},
        }
        results = {
            "pages": [{
                "page": 1,
                "elements": [figure, table, text],
            }]
        }

        processed = ocr_figure_images(self.document, results)

        self.assertEqual(processed, 1)
        self.assertEqual(figure["ocr_text"], "Recognized figure")
        self.assertNotIn("ocr_text", table)
        self.assertNotIn("ocr_text", text)
        self.assertTrue(run_tesseract.call_args.args[0].startswith(b"\x89PNG"))
        find_tesseract.assert_called_once_with(None)
        run_tesseract.assert_called_once()

    @patch("tesseract_ocr._has_text_figure_ink", return_value=True)
    @patch("tesseract_ocr._is_text_figure", return_value=False)
    @patch("tesseract_ocr._run_tesseract", return_value="Screenshot interface labels")
    @patch("tesseract_ocr._find_tesseract", return_value="tesseract")
    def test_screenshot_ocr_is_discarded(
        self, find_tesseract, run_tesseract, is_text_figure, has_text_figure_ink
    ):
        figure = {
            "source": "pymupdf_image",
            "bbox": [10, 10, 90, 50],
            "classification": {"type": "figure"},
        }
        results = {"pages": [{"page": 1, "elements": [figure]}]}

        processed = ocr_figure_images(self.document, results)

        self.assertEqual(processed, 0)
        self.assertNotIn("ocr_text", figure)
        self.assertEqual(figure["ocr_skipped_reason"], "not_text_only_figure")

    @patch("tesseract_ocr._has_text_figure_ink", return_value=False)
    @patch("tesseract_ocr._run_tesseract", return_value="Screenshot interface labels")
    @patch("tesseract_ocr._find_tesseract", return_value="tesseract")
    def test_low_ink_screenshot_is_rejected_before_tesseract(
        self, find_tesseract, run_tesseract, has_text_figure_ink
    ):
        figure = {
            "source": "pymupdf_image",
            "bbox": [10, 10, 90, 50],
            "classification": {"type": "figure"},
        }
        results = {"pages": [{"page": 1, "elements": [figure]}]}

        processed = ocr_figure_images(self.document, results)

        self.assertEqual(processed, 0)
        run_tesseract.assert_not_called()
        self.assertEqual(figure["ocr_skipped_reason"], "not_text_only_figure")

    @patch("tesseract_ocr._has_text_figure_ink", return_value=True)
    @patch("tesseract_ocr._is_text_figure", return_value=True)
    @patch("tesseract_ocr._run_tesseract", return_value="Recognized figure")
    @patch("tesseract_ocr._find_tesseract", return_value="tesseract")
    def test_composite_raster_background_is_skipped(
        self, find_tesseract, run_tesseract, is_text_figure, has_text_figure_ink
    ):
        parent = {
            "source": "pymupdf_image",
            "bbox": [0, 0, 100, 100],
            "classification": {"type": "figure"},
        }
        child = {
            "source": "pymupdf_image",
            "bbox": [20, 20, 80, 80],
            "classification": {"type": "figure"},
        }
        text_blocks = [
            {"source": "pymupdf_text", "bbox": [0, 0, 80, 40], "text": "first"},
            {"source": "pymupdf_text", "bbox": [0, 40, 80, 80], "text": "second"},
        ]
        results = {
            "pages": [{
                "page": 1,
                "elements": [parent, child, *text_blocks],
            }]
        }

        processed = ocr_figure_images(self.document, results)

        self.assertEqual(processed, 1)
        self.assertEqual(parent["ocr_skipped_reason"], "composite_raster_background")
        self.assertNotIn("ocr_text", parent)
        self.assertEqual(child["ocr_text"], "Recognized figure")
        run_tesseract.assert_called_once()

    @patch("tesseract_ocr._has_text_figure_ink", return_value=True)
    @patch("tesseract_ocr._is_text_figure", return_value=True)
    @patch(
        "tesseract_ocr._run_tesseract",
        return_value="Repeated native words with recognition error\nOnly in image",
    )
    @patch("tesseract_ocr._find_tesseract", return_value="tesseract")
    def test_ocr_lines_already_present_in_overlapping_pdf_text_are_removed(
        self, find_tesseract, run_tesseract, is_text_figure, has_text_figure_ink
    ):
        figure = {
            "source": "pymupdf_image",
            "bbox": [10, 10, 90, 50],
            "classification": {"type": "figure"},
        }
        text = {
            "source": "pymupdf_text",
            "bbox": [10, 10, 90, 50],
            "text": "Repeated native words with recognition errors",
        }
        results = {
            "pages": [{
                "page": 1,
                "elements": [figure, text],
            }]
        }

        ocr_figure_images(self.document, results)

        self.assertEqual(figure["ocr_text"], "Only in image")

    @patch("tesseract_ocr._has_text_figure_ink", return_value=True)
    @patch("tesseract_ocr._is_text_figure", return_value=True)
    @patch(
        "tesseract_ocr._run_tesseract",
        side_effect=[
            "Text from nested image\nUnique parent text",
            "Text from nested image",
        ],
    )
    @patch("tesseract_ocr._find_tesseract", return_value="tesseract")
    def test_text_from_nested_figure_is_not_added_twice(
        self, find_tesseract, run_tesseract, is_text_figure, has_text_figure_ink
    ):
        parent = {
            "source": "pymupdf_image",
            "bbox": [10, 10, 90, 90],
            "classification": {"type": "figure"},
        }
        child = {
            "source": "pymupdf_image",
            "bbox": [30, 30, 70, 50],
            "classification": {"type": "figure"},
        }
        results = {
            "pages": [{
                "page": 1,
                "elements": [parent, child],
            }]
        }

        ocr_figure_images(self.document, results)

        self.assertEqual(parent["ocr_text"], "Unique parent text")
        self.assertEqual(child["ocr_text"], "Text from nested image")

    @patch("tesseract_ocr.subprocess.run")
    def test_tesseract_output_filters_low_confidence_words(self, run_process):
        run_process.return_value = subprocess.CompletedProcess(
            args=["tesseract"],
            returncode=0,
            stdout=(
                b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
                b"5\t1\t1\t1\t1\t1\t10\t10\t20\t10\t95.0\tPython\n"
                b"5\t1\t1\t1\t1\t2\t35\t10\t10\t10\t12.0\tnoise\n"
                b"5\t1\t1\t1\t2\t1\t10\t30\t20\t10\t80.0\ttext\n"
            ),
            stderr=b"",
        )

        text = _run_tesseract(b"png", "tesseract", "rus+eng")

        self.assertEqual(text, "Python\ntext")
        self.assertIn("tessedit_create_tsv=1", run_process.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
