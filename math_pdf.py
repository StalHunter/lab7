"""Recognize formulas from math.pdf and export them to output/math/formulas.txt."""

from __future__ import annotations

import argparse
import os

from pdf_processor import PDFProcessor
from formula_ocr import recognize_page_formulas


DEFAULT_INPUT_PDF = "math.pdf"
DEFAULT_OUTPUT_DIR = os.path.join("output", "math")


def _export_formula_file(formulas_by_page, output_dir=DEFAULT_OUTPUT_DIR):
    formula_text = [
        f"[page {page_number}] {formula['latex']}"
        for page_number, formulas in formulas_by_page
        for formula in formulas
    ]
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "formulas.txt")
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(formula_text))


def process_math_pdf(input_pdf=DEFAULT_INPUT_PDF, output_dir=DEFAULT_OUTPUT_DIR):
    processor = PDFProcessor(input_pdf)
    try:
        formulas_by_page = []
        for page_index in range(processor.doc.page_count):
            page_number = page_index + 1
            formulas = recognize_page_formulas(processor.get_page(page_index))
            formulas_by_page.append((page_number, formulas))
            print(f"Page {page_number}: {len(formulas)} formulas recognized")
    finally:
        processor.close()

    _export_formula_file(formulas_by_page, output_dir)
    print(f"\nFormula recognition complete. Results saved in '{output_dir}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recognize formulas in math.pdf.")
    parser.add_argument("input_pdf", nargs="?", default=DEFAULT_INPUT_PDF)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    process_math_pdf(args.input_pdf, args.output_dir)
