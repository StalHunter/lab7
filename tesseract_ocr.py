"""Run local Tesseract OCR on figure images detected in the classified PDF."""

from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess
import sys
from difflib import SequenceMatcher
from math import isfinite
from typing import Dict, List, Optional, Tuple

PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages")
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

import fitz


DEFAULT_LANGUAGE = "rus+eng"
DEFAULT_DPI = 300
MIN_OCR_CONFIDENCE = 40.0


def _find_tesseract(executable: Optional[str] = None) -> str:
    command = executable or os.environ.get("TESSERACT_CMD", "tesseract")
    resolved = shutil.which(command)
    if resolved is None and os.name == "nt" and executable is None:
        installed_path = os.path.join(
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            "Tesseract-OCR",
            "tesseract.exe",
        )
        if os.path.isfile(installed_path):
            resolved = installed_path
    if resolved is None:
        raise FileNotFoundError(
            "Tesseract was not found. Install Tesseract OCR, add it to PATH, "
            "or set TESSERACT_CMD to its executable."
        )
    return resolved


def _validated_bbox(bbox: object, page: fitz.Page) -> Tuple[float, float, float, float]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("Figure image has an invalid bbox")
    if any(isinstance(value, bool) for value in bbox):
        raise ValueError("Figure image bbox cannot contain boolean values")
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError("Figure image bbox must contain numeric coordinates") from exc

    page_rect = page.rect
    if not all(isfinite(value) for value in (x0, y0, x1, y1)):
        raise ValueError("Figure image bbox must contain finite coordinates")
    if x0 < page_rect.x0 or y0 < page_rect.y0 or x1 > page_rect.x1 or y1 > page_rect.y1:
        raise ValueError("Figure image bbox is outside its page")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Figure image bbox must have positive area")
    return x0, y0, x1, y1


def _text_bbox_overlap_ratio(
    text_bbox: object,
    image_bbox: Tuple[float, float, float, float],
) -> float:
    if not isinstance(text_bbox, (list, tuple)) or len(text_bbox) != 4:
        return 0.0
    try:
        x0, y0, x1, y1 = (float(value) for value in text_bbox)
    except (TypeError, ValueError):
        return 0.0
    if not all(isfinite(value) for value in (x0, y0, x1, y1)):
        return 0.0
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area == 0:
        return 0.0
    intersection = (
        max(0.0, min(image_bbox[2], x1) - max(image_bbox[0], x0))
        * max(0.0, min(image_bbox[3], y1) - max(image_bbox[1], y0))
    )
    return intersection / area


def _remove_duplicate_ocr_lines(ocr_text: str, existing_texts: List[str]) -> str:
    normalized_existing = [
        re.sub(r"[\W_]+", "", text.casefold())
        for text in existing_texts
    ]
    lines = []
    for line in ocr_text.splitlines():
        normalized_line = re.sub(r"[\W_]+", "", line.casefold())
        duplicate = False
        if normalized_line:
            for existing in normalized_existing:
                if len(normalized_line) >= 3 and normalized_line in existing:
                    duplicate = True
                    break
                if len(normalized_line) >= 12:
                    match_size = SequenceMatcher(
                        None,
                        normalized_line,
                        existing,
                        autojunk=False,
                    ).find_longest_match(
                        0,
                        len(normalized_line),
                        0,
                        len(existing),
                    ).size
                    if match_size / len(normalized_line) >= 0.6:
                        duplicate = True
                        break
        if duplicate:
            continue
        if line.strip():
            lines.append(line.strip())
    return "\n".join(lines)


def _run_tesseract(
    image_data: bytes,
    executable: str,
    language: str,
) -> str:
    environment = os.environ.copy()
    local_tessdata = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".venv",
        "ocrdata",
        "tessdata",
    )
    if not environment.get("TESSDATA_PREFIX") and os.path.isdir(local_tessdata):
        environment["TESSDATA_PREFIX"] = local_tessdata

    result = subprocess.run(
        [
            executable,
            "stdin",
            "stdout",
            "-l",
            language,
            "--psm",
            "6",
            "-c",
            "tessedit_create_tsv=1",
        ],
        input=image_data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            "Tesseract OCR failed. Check that the requested language data "
            f"({language}) is installed. {detail}"
        )
    reader = csv.DictReader(io.StringIO(result.stdout.decode("utf-8")), delimiter="\t")
    required_columns = {"level", "block_num", "par_num", "line_num", "left", "top", "conf", "text"}
    if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
        raise RuntimeError("Tesseract returned TSV with an unexpected format")

    lines: Dict[Tuple[int, int, int], List[Tuple[int, str]]] = {}
    line_tops: Dict[Tuple[int, int, int], int] = {}
    for row in reader:
        text = (row.get("text") or "").strip()
        if row.get("level") != "5" or not text:
            continue
        try:
            confidence = float(row["conf"])
            left = int(row["left"])
            top = int(row["top"])
            key = (int(row["block_num"]), int(row["par_num"]), int(row["line_num"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("Tesseract returned an invalid TSV word row") from exc
        if confidence < MIN_OCR_CONFIDENCE:
            continue
        lines.setdefault(key, []).append((left, text))
        line_tops[key] = min(top, line_tops.get(key, top))

    ordered_lines = sorted(lines, key=lambda key: (line_tops[key], key))
    return "\n".join(
        " ".join(word for _, word in sorted(lines[key]))
        for key in ordered_lines
    )


def ocr_figure_images(
    pdf: fitz.Document,
    classified_results: Dict[str, object],
    language: str = DEFAULT_LANGUAGE,
    dpi: int = DEFAULT_DPI,
    executable: Optional[str] = None,
) -> int:
    """Attach OCR text to figure image elements, leaving tables untouched."""
    pages = classified_results.get("pages")
    if not isinstance(pages, list):
        raise ValueError("Classified results must contain a pages list")

    figure_elements: List[Tuple[Dict[str, object], Dict[str, object]]] = []
    for page_data in pages:
        if not isinstance(page_data, dict):
            continue
        elements = page_data.get("elements")
        if not isinstance(elements, list):
            continue
        for element in elements:
            classification = element.get("classification") if isinstance(element, dict) else None
            if (
                isinstance(element, dict)
                and element.get("source") == "pymupdf_image"
                and isinstance(classification, dict)
                and classification.get("type") == "figure"
            ):
                figure_elements.append((page_data, element))

    if not figure_elements:
        return 0
    if dpi <= 0:
        raise ValueError("OCR render DPI must be positive")

    tesseract = _find_tesseract(executable)
    scale = dpi / 72.0
    for page_data, element in figure_elements:
        page_number = page_data.get("page")
        if (
            isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
            or page_number > pdf.page_count
        ):
            raise ValueError(f"Invalid page number for figure image: {page_number!r}")

        page = pdf[page_number - 1]
        bbox = _validated_bbox(element.get("bbox"), page)
        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(scale, scale),
            clip=fitz.Rect(*bbox),
            alpha=False,
        )
        image_data = pixmap.tobytes("png")
        ocr_text = _run_tesseract(image_data, tesseract, language)
        existing_texts = [
            other["text"]
            for other in page_data["elements"]
            if (
                isinstance(other, dict)
                and other.get("source") == "pymupdf_text"
                and isinstance(other.get("text"), str)
                and _text_bbox_overlap_ratio(other.get("bbox"), bbox) >= 0.4
            )
        ]
        element["ocr_text"] = _remove_duplicate_ocr_lines(ocr_text, existing_texts)
        element["ocr_engine"] = "tesseract"
        element["ocr_language"] = language

    for page_data, parent in figure_elements:
        parent_bbox = parent.get("bbox")
        if not isinstance(parent_bbox, (list, tuple)) or len(parent_bbox) != 4:
            continue
        nested_ocr_texts = [
            child["ocr_text"]
            for child_page, child in figure_elements
            if (
                child_page is page_data
                and child is not parent
                and isinstance(child.get("ocr_text"), str)
                and _text_bbox_overlap_ratio(child.get("bbox"), tuple(parent_bbox)) >= 0.95
            )
        ]
        parent["ocr_text"] = _remove_duplicate_ocr_lines(
            parent.get("ocr_text", ""),
            nested_ocr_texts,
        )

    return len(figure_elements)
