import unittest

from layout_extractor import LayoutExtractor


class SymbolFontTextTests(unittest.TestCase):
    def test_decodes_private_use_symbol_glyphs(self):
        line = {
            "spans": [
                {"font": "SymbolMT", "text": "\uf0e5 \uf0f2 \uf061 \uf03d"},
                {"font": "TimesNewRomanPSMT", "text": "x"},
            ]
        }

        self.assertEqual(LayoutExtractor._line_text(line), "∑ ∫ α = x")

    def test_does_not_decode_private_use_glyphs_from_other_fonts(self):
        line = {
            "spans": [
                {"font": "TimesNewRomanPSMT", "text": "\uf0e5"},
            ]
        }

        self.assertEqual(LayoutExtractor._line_text(line), "\uf0e5")


if __name__ == "__main__":
    unittest.main()
