import os
import sys

# Относительный путь к локальным пакетам
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

import fitz

class LayoutExtractor:
    @staticmethod
    def extract_page_data(page):
        raw_elements = []
        
        # 1. Извлечение текста
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            if "lines" in block:
                text = ""
                fonts = []
                unique_fonts = set()
                for line in block["lines"]:
                    for span in line["spans"]:
                        text += span["text"] + " "
                        font_tuple = (span["font"], round(span["size"], 2), span["flags"])
                        if font_tuple not in unique_fonts:
                            unique_fonts.add(font_tuple)
                            fonts.append({
                                "name": span["font"],
                                "size": round(span["size"], 2),
                                "flags": span["flags"]
                            })
                
                raw_elements.append({
                    "type": "unknown",
                    "bbox": [round(c, 2) for c in block["bbox"]],
                    "text": text.strip() if text.strip() else None,
                    "fonts": fonts,
                    "font": fonts[0] if len(fonts) == 1 else fonts, # Сохраняем для совместимости
                    "source": "pymupdf_text"
                })
        
        # 2. Извлечение изображений
        for img in page.get_images(full=True):
            xref = img[0]
            rects = page.get_image_rects(xref)
            for rect in rects:
                raw_elements.append({
                    "type": "unknown",
                    "bbox": [round(c, 2) for c in rect],
                    "text": None,
                    "font": None,
                    "source": "pymupdf_image"
                })
        
        # 3. Извлечение и кластеризация векторной графики
        drawings = page.get_drawings()
        drawing_rects = []
        drawing_path_rects = []
        for d in drawings:
            if "rect" not in d:
                continue
            r = fitz.Rect(d["rect"])
            if r.width > 0 or r.height > 0:
                drawing_rects.append(r)
                # Keep the primitive geometry needed by table-grid heuristics.
                drawing_path_rects.append(r)
        
        if drawing_rects:
            clusters = LayoutExtractor._cluster_rects(drawing_rects, margin=10)
            for cluster_bbox in clusters:
                cluster_rect = fitz.Rect(cluster_bbox)
                paths = [
                    {"rect": [round(c, 2) for c in rect]}
                    for rect in drawing_path_rects
                    if rect.intersects(cluster_rect)
                ]
                raw_elements.append({
                    "type": "unknown",
                    "bbox": [round(c, 2) for c in cluster_bbox],
                    "text": None,
                    "font": None,
                    "paths": paths,
                    "source": "pymupdf_drawing"
                })
        
        # 4. Пространственная сортировка (порядок чтения: сверху вниз, слева направо)
        # Используем допуск 5 пунктов по вертикали для объединения элементов в одну визуальную строку
        raw_elements.sort(key=lambda x: (round(x["bbox"][1] / 5) * 5, x["bbox"][0]))
        
        # 5. Присвоение ID и финальный формат
        elements = []
        for i, el in enumerate(raw_elements):
            el["id"] = i
            el["order"] = i
            elements.append(el)
            
        return elements

    @staticmethod
    def _cluster_rects(rects, margin=10):
        if not rects:
            return []
            
        num = len(rects)
        expanded = [fitz.Rect(r.x0 - margin, r.y0 - margin, r.x1 + margin, r.y1 + margin) for r in rects]
        parent = list(range(num))
        
        def find(i):
            if parent[i] == i: return i
            parent[i] = find(parent[i])
            return parent[i]
            
        def union(i, j):
            root_i, root_j = find(i), find(j)
            if root_i != root_j: parent[root_i] = root_j

        for i in range(num):
            for j in range(i + 1, num):
                if expanded[i].intersects(expanded[j]):
                    union(i, j)
                    
        clusters_map = {}
        for i in range(num):
            root = find(i)
            if root not in clusters_map:
                clusters_map[root] = fitz.Rect(rects[i])
            else:
                clusters_map[root].include_rect(rects[i])
                
        return [list(r) for r in clusters_map.values()]
