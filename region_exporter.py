"""Export classified PDF layout regions as standalone PNG crops."""

import json
import math
import os
import re
import sys
from typing import Dict, Optional, Tuple

# Match the project's local PyMuPDF package setup.
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages")
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

import fitz


TEXT_REGION_TYPES = {"text", "heading_1", "running_header", "page_number"}


def _validated_bbox(bbox, page_width: float, page_height: float) -> Optional[Tuple[float, ...]]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if any(isinstance(value, bool) for value in bbox):
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None

    if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
        return None
    if x0 < 0 or y0 < 0 or x1 > page_width or y1 > page_height:
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _contains_bbox(outer: Tuple[float, ...], inner: Tuple[float, ...]) -> bool:
    return (
        inner[0] >= outer[0]
        and inner[1] >= outer[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


def _safe_element_id(element_id) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(element_id)).strip("._")
    return safe_id or "unknown"


def export_region_images(pdf, classified_results_path: str, output_dir: str = "output") -> Dict[str, int]:
    """Render supported regions from a PDF using saved classification results."""
    with open(classified_results_path, "r", encoding="utf-8") as handle:
        classified_results = json.load(handle)

    pages = classified_results.get("pages")
    if not isinstance(pages, list):
        raise ValueError("Classified results must contain a pages list")

    text_dir = os.path.join(output_dir, "crops", "text")
    table_dir = os.path.join(output_dir, "crops", "tables")
    os.makedirs(text_dir, exist_ok=True)
    os.makedirs(table_dir, exist_ok=True)

    exported = {"text": 0, "tables": 0}
    for page_data in pages:
        if not isinstance(page_data, dict):
            continue
        page_number = page_data.get("page")
        if (
            isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
            or page_number > pdf.page_count
        ):
            continue

        page = pdf[page_number - 1]
        elements = page_data.get("elements")
        if not isinstance(elements, list):
            continue

        table_bboxes = []
        for element in elements:
            if not isinstance(element, dict):
                continue
            classification = element.get("classification")
            if not isinstance(classification, dict) or classification.get("type") != "table":
                continue
            bbox = _validated_bbox(element.get("bbox"), page.rect.width, page.rect.height)
            if bbox is not None:
                table_bboxes.append(bbox)

        for element in elements:
            if not isinstance(element, dict):
                continue
            classification = element.get("classification")
            if not isinstance(classification, dict):
                continue
            region_type = classification.get("type")
            if region_type == "table":
                target_dir = table_dir
                count_key = "tables"
            elif region_type in TEXT_REGION_TYPES:
                target_dir = text_dir
                count_key = "text"
            else:
                continue

            bbox = _validated_bbox(element.get("bbox"), page.rect.width, page.rect.height)
            if bbox is None:
                continue
            if count_key == "text" and any(_contains_bbox(table_bbox, bbox) for table_bbox in table_bboxes):
                continue

            element_id = _safe_element_id(element.get("id", "unknown"))
            filename = f"page_{page_number:03d}_region_{element_id}.png"
            clip = fitz.Rect(*bbox)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip, alpha=False)
            pixmap.save(os.path.join(target_dir, filename))
            exported[count_key] += 1

    return exported
