import os
import tempfile
import unittest

from main import _export_text_files


class FormulaExportTests(unittest.TestCase):
    def test_exports_recognized_formulas_separately(self):
        classified_results = {
            "pages": [{
                "page": 2,
                "elements": [],
                "formulas": [{"latex": r"\frac{a}{b}"}],
            }]
        }

        with tempfile.TemporaryDirectory() as output_dir:
            _export_text_files(classified_results, output_dir=output_dir)

            with open(os.path.join(output_dir, "formulas.txt"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), r"[page 2] \frac{a}{b}")


if __name__ == "__main__":
    unittest.main()
