import math
import os
import sys

# Относительный путь к локальным пакетам
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

import cv2
import fitz
import numpy as np

# Color map for classification types (BGR format for OpenCV)
CLASSIFICATION_COLORS = {
    "text": (0, 200, 0),          # Green
    "heading": (0, 165, 255),     # Orange
    "table": (0, 0, 200),         # Red
    "figure": (200, 0, 0),        # Blue
    "table_caption": (255, 0, 255), # Magenta
    "figure_caption": (255, 255, 0), # Cyan
    "page_number": (128, 128, 128),  # Gray
    "running_header": (128, 0, 128),  # Purple
    "code": (255, 128, 0),        # Light blue
    "formula": (0, 255, 255),     # Yellow
    "unknown": (200, 200, 200),   # Light gray
}

def _get_classification_color(clf_type: str) -> tuple:
    """Get color for classification type."""
    return CLASSIFICATION_COLORS.get(clf_type, CLASSIFICATION_COLORS["unknown"])


def _valid_clipped_bbox(element: dict, page_width: float, page_height: float):
    bbox = element.get("bbox")
    if not bbox or len(bbox) < 4:
        return None
    try:
        values = [float(value) for value in bbox[:4]]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    x0, x1 = sorted((values[0], values[2]))
    y0, y1 = sorted((values[1], values[3]))
    x0, x1 = max(0.0, min(page_width, x0)), max(0.0, min(page_width, x1))
    y0, y1 = max(0.0, min(page_height, y0)), max(0.0, min(page_height, y1))
    if x1 - x0 <= 0.01 or y1 - y0 <= 0.01:
        return None
    return x0, y0, x1, y1


def _bbox_inside(inner, outer, tolerance=0.5):
    return (inner[0] >= outer[0] - tolerance and
            inner[1] >= outer[1] - tolerance and
            inner[2] <= outer[2] + tolerance and
            inner[3] <= outer[3] + tolerance)


def _is_nested_table_text(element, bbox, table_bboxes):
    if element.get("source") != "pymupdf_text":
        return False
    classification_type = element.get("classification", {}).get("type", "unknown")
    if classification_type in {"table", "table_caption", "figure", "figure_caption"}:
        return False
    return any(_bbox_inside(bbox, table_bbox) for table_bbox in table_bboxes)


def _is_composite_raster_background(element, bbox, elements, page_width, page_height):
    if element.get("source") != "pymupdf_image":
        return False

    image_area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
    page_area = page_width * page_height
    if image_area < page_area * 0.1:
        return False

    has_nested_image = False
    text_intersections = []
    for other in elements:
        other_bbox = _valid_clipped_bbox(other, page_width, page_height)
        if other_bbox is None or other is element:
            continue
        if other.get("source") == "pymupdf_image" and _bbox_inside(other_bbox, bbox):
            if other_bbox != bbox:
                has_nested_image = True
        elif other.get("source") == "pymupdf_text":
            intersection = (
                max(0.0, min(bbox[2], other_bbox[2]) - max(bbox[0], other_bbox[0])) *
                max(0.0, min(bbox[3], other_bbox[3]) - max(bbox[1], other_bbox[1]))
            )
            if intersection:
                text_intersections.append(intersection)

    text_coverage = sum(text_intersections) / image_area
    return has_nested_image and len(text_intersections) >= 2 and text_coverage >= 0.4


def _get_classification_label(element: dict) -> str:
    """Generate label with classification type and confidence."""
    clf = element.get("classification", {})
    clf_type = clf.get("type", "unknown")
    score = clf.get("heuristic_score", 0.0)
    element_id = element.get("id", "?")
    
    # Short type names for labels
    type_short = {
        "text": "T",
        "heading": "H",
        "table": "TB",
        "figure": "F",
        "table_caption": "TC",
        "figure_caption": "FC",
        "page_number": "PN",
        "running_header": "RH",
        "code": "C",
        "formula": "FM",
        "unknown": "?",
    }.get(clf_type, clf_type[:2].upper())
    
    return f"{type_short}{element_id} ({score:.2f})"


class Visualizer:
    @staticmethod
    def draw_elements(page, elements, output_path):
        # Рендерим страницу в более высоком разрешении для четкости
        zoom = 2
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        scale = zoom
        page_width, page_height = float(page.rect.width), float(page.rect.height)
        table_bboxes = []
        for table in elements:
            if table.get("classification", {}).get("type") != "table":
                continue
            table_bbox = _valid_clipped_bbox(table, page_width, page_height)
            if table_bbox is not None:
                table_bboxes.append(table_bbox)
        image_height, image_width = img.shape[:2]

        for el in elements:
            bbox = _valid_clipped_bbox(el, page_width, page_height)
            if (bbox is None or _is_nested_table_text(el, bbox, table_bboxes) or
                    _is_composite_raster_background(
                        el, bbox, elements, page_width, page_height
                    )):
                continue
            x0, y0, x1, y1 = [int(round(coord * scale)) for coord in bbox]
            x0, x1 = max(0, min(image_width - 1, x0)), max(0, min(image_width - 1, x1))
            y0, y1 = max(0, min(image_height - 1, y0)), max(0, min(image_height - 1, y1))
            if x1 <= x0 or y1 <= y0:
                continue
            
            # Цветовая кодировка по классификации
            clf = el.get("classification", {})
            clf_type = clf.get("type", "unknown")
            color = _get_classification_color(clf_type)
            label = _get_classification_label(el)

            cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
            
            # Фоновая подложка для текста метки
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4 * zoom, 1)
            label_top = max(0, y0 - h - 5)
            label_right = min(image_width - 1, x0 + w)
            cv2.rectangle(img, (x0, label_top), (label_right, y0), color, -1)
            cv2.putText(img, label, (x0, max(h + 1, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * zoom, (255, 255, 255), 1)

        cv2.imwrite(output_path, img)
