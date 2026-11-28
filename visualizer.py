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

        for el in elements:
            bbox = el["bbox"]
            x0, y0, x1, y1 = [int(coord * scale) for coord in bbox]
            
            # Цветовая кодировка по классификации
            clf = el.get("classification", {})
            clf_type = clf.get("type", "unknown")
            color = _get_classification_color(clf_type)
            label = _get_classification_label(el)

            cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
            
            # Фоновая подложка для текста метки
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4 * zoom, 1)
            cv2.rectangle(img, (x0, y0 - h - 5), (x0 + w, y0), color, -1)
            cv2.putText(img, label, (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * zoom, (255, 255, 255), 1)

        cv2.imwrite(output_path, img)
