import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tesseract_ocr import _run_tesseract


class TesseractOCRTests(unittest.TestCase):
    def test_runs_from_temp_image_and_finds_user_language_data(self):
        with tempfile.TemporaryDirectory() as local_app_data:
            tessdata = os.path.join(local_app_data, "Tesseract-OCR", "tessdata")
            os.makedirs(tessdata)
            captured = {}

            def fake_run(args, **kwargs):
                captured["args"] = args
                captured["env"] = kwargs["env"]
                captured["image_exists"] = os.path.isfile(args[1])
                with open(args[1], "rb") as image_file:
                    captured["image"] = image_file.read()
                return subprocess.CompletedProcess(args, 0, stdout=(
                    b"level\tblock_num\tpar_num\tline_num\tleft\ttop\tconf\ttext\n"
                ), stderr=b"")

            with patch.dict(os.environ, {"LOCALAPPDATA": local_app_data}, clear=True):
                with patch("tesseract_ocr.subprocess.run", side_effect=fake_run):
                    _run_tesseract(b"image-data", "tesseract", "rus+eng")

            self.assertEqual(captured["image"], b"image-data")
            self.assertEqual(captured["env"]["TESSDATA_PREFIX"], tessdata)
            self.assertTrue(captured["image_exists"])
            self.assertNotEqual(captured["args"][1], "stdin")
            self.assertFalse(os.path.exists(captured["args"][1]))


if __name__ == "__main__":
    unittest.main()
