import json
import os
import sys

# Относительный путь к локальным пакетам
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

import fitz

class PDFProcessor:
    def __init__(self, pdf_path):
        self.doc = fitz.open(pdf_path)
        self.pdf_path = pdf_path

    def get_document_info(self):
        return {
            "file": os.path.basename(self.pdf_path),
            "page_count": self.doc.page_count,
            "coordinate_system": {
                "origin": "top_left",
                "unit": "pdf_points",
                "bbox_format": "[x0, y0, x1, y1]"
            }
        }

    def get_page(self, page_num):
        return self.doc[page_num]

    def close(self):
        self.doc.close()
