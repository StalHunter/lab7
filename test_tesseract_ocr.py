"""Tests for local OCR selection and figure-text export."""

import unittest
from unittest.mock import patch
import subprocess

import fitz

from tesseract_ocr import _run_tesseract, ocr_figure_images


class TesseractOcrTests(unittest.TestCase):
    def setUp(self):
        self.document = fitz.open()
        self.page = self.document.new_page(width=100, height=100)
        self.page.insert_text((20, 30), "figure", fontsize=12)

    def tearDown(self):
        self.document.close()

    @patch("tesseract_ocr._run_tesseract", return_value="Recognized figure")
    @patch("tesseract_ocr._find_tesseract", return_value="tesseract")
    def test_only_figure_images_are_sent_to_ocr(self, find_tesseract, run_tesseract):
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

    @patch(
        "tesseract_ocr._run_tesseract",
        return_value="Repeated native words with recognition error\nOnly in image",
    )
    @patch("tesseract_ocr._find_tesseract", return_value="tesseract")
    def test_ocr_lines_already_present_in_overlapping_pdf_text_are_removed(
        self, find_tesseract, run_tesseract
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

    @patch(
        "tesseract_ocr._run_tesseract",
        side_effect=[
            "Text from nested image\nUnique parent text",
            "Text from nested image",
        ],
    )
    @patch("tesseract_ocr._find_tesseract", return_value="tesseract")
    def test_text_from_nested_figure_is_not_added_twice(
        self, find_tesseract, run_tesseract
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
