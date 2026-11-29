import math
import os
import re
import sys
from collections import OrderedDict

# Относительный путь к локальным пакетам
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

import fitz

try:
    from classifier.raster_tables import analyze_image_bytes
except ImportError:
    # Optional dependency only; implementation errors must remain visible.
    analyze_image_bytes = None

# Keep the owning document alongside the id-based key.  This prevents a stale
# entry from being reused if Python recycles id(document) after close().
_IMAGE_DATA_CACHE = OrderedDict()
_MAX_IMAGE_DATA_CACHE_ENTRIES = 128

class LayoutExtractor:
    _TABLE_CAPTION_RE = re.compile(r"^(?:table|таблица|tab\.)\s*\d+|^(?:продолжение таблицы|continuation of table)\s*\d*", re.IGNORECASE)

    @staticmethod
    def _normalize_bbox(bbox, page_rect, min_size=0.01):
        """Clip a bbox to the page and reject invalid or degenerate geometry."""
        if not bbox or len(bbox) < 4:
            return None
        try:
            coords = [float(value) for value in bbox[:4]]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(value) for value in coords):
            return None
        x0, x1 = sorted((coords[0], coords[2]))
        y0, y1 = sorted((coords[1], coords[3]))
        x0 = max(float(page_rect.x0), min(float(page_rect.x1), x0))
        x1 = max(float(page_rect.x0), min(float(page_rect.x1), x1))
        y0 = max(float(page_rect.y0), min(float(page_rect.y1), y0))
        y1 = max(float(page_rect.y0), min(float(page_rect.y1), y1))
        if x1 - x0 <= min_size or y1 - y0 <= min_size:
            return None
        return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]
    _FIGURE_CAPTION_RE = re.compile(r"^(?:figure|рисунок|fig\.|рис\.|image|img\.)\s*\d+", re.IGNORECASE)

    @staticmethod
    def _line_text(line):
        return " ".join(span.get("text", "") for span in line.get("spans", [])).strip()

    @staticmethod
    def _union_line_bbox(lines):
        bboxes = [line.get("bbox") for line in lines if line.get("bbox")]
        if not bboxes:
            return [0, 0, 0, 0]
        return [round(min(b[0] for b in bboxes), 2), round(min(b[1] for b in bboxes), 2),
                round(max(b[2] for b in bboxes), 2), round(max(b[3] for b in bboxes), 2)]

    @staticmethod
    def _lexical_word_count(text):
        return len(re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", text, re.UNICODE))

    @staticmethod
    def _line_font_metrics(line):
        spans = line.get("spans", [])
        sizes = [float(span.get("size", 0) or 0) for span in spans]
        flags = [int(span.get("flags", 0) or 0) for span in spans]
        return (max(sizes) if sizes else 0, any(flag & 16 for flag in flags))

    @classmethod
    def _looks_like_caption_title(cls, line, following_line, block_bbox=None):
        text = cls._line_text(line)
        if not text or len(line.get("spans", [])) != 1 or following_line is None:
            return False
        if len(text) > 80 or re.search(r"[()[\]=]", text):
            return False

        word_count = cls._lexical_word_count(text)
        title_size, title_bold = cls._line_font_metrics(line)
        following_size, _ = cls._line_font_metrics(following_line)
        title_bbox = line.get("bbox") or [0, 0, 0, 0]
        following_bbox = following_line.get("bbox") or [0, 0, 0, 0]
        vertical_gap = max(0, float(following_bbox[1]) - float(title_bbox[3]))
        larger = title_size >= following_size + 1.0
        horizontal_shift = abs(((title_bbox[0] + title_bbox[2]) / 2) -
                               ((following_bbox[0] + following_bbox[2]) / 2))

        # A multi-word line is still required to look like a caption rather
        # than an arbitrary table row.  The title must be styled as a heading
        # and either differ materially in horizontal placement from the next
        # row (as on page 7) or use a larger font.
        if word_count >= 2:
            return title_bold and (horizontal_shift >= 80 or larger)
        if word_count != 1:
            return False

        # A one-word title is ambiguous with a table column heading. Accept it
        # only with independent geometric/style evidence, never merely because
        # another line follows it.
        if block_bbox is None:
            return False
        block_center = (block_bbox[0] + block_bbox[2]) / 2
        title_center = (title_bbox[0] + title_bbox[2]) / 2
        centered = abs(title_center - block_center) <= 12
        return centered and title_bold and (larger or vertical_gap >= 4.0)

    @classmethod
    def _semantic_line_groups(cls, block):
        lines = [line for line in block.get("lines", []) if cls._line_text(line)]
        texts = [cls._line_text(line) for line in lines]
        if len(lines) < 2:
            return None
        figure_indexes = [i for i, text in enumerate(texts) if cls._FIGURE_CAPTION_RE.match(text)]
        table_indexes = [i for i, text in enumerate(texts) if cls._TABLE_CAPTION_RE.match(text)]
        marker_indexes = sorted(set(figure_indexes + table_indexes))
        if figure_indexes and table_indexes:
            groups = []
            start = 0
            for marker in marker_indexes:
                if start < marker:
                    groups.append(lines[start:marker])
                groups.append([lines[marker]])
                start = marker + 1
            if start < len(lines):
                groups.append(lines[start:])
            return groups if len(groups) > 1 else None
        if not table_indexes:
            return None
        marker = table_indexes[0]
        # Continuation captions are standalone even when the first table row is
        # punctuation-free and otherwise resembles a short title.
        is_continuation = bool(re.match(
            r"^(?:продолжение таблицы|continuation of table)\s*\d*",
            texts[marker], re.IGNORECASE
        ))
        # Only split standalone table-caption blocks whose caption starts the
        # block. Mixed figure/table blocks are handled above explicitly.
        if marker != 0:
            return None
        caption_end = marker + 1
        if (not is_continuation and marker + 1 < len(lines) and
                cls._looks_like_caption_title(
                    lines[marker + 1], lines[marker + 2] if marker + 2 < len(lines) else None,
                    block.get("bbox"))):
            caption_end = marker + 2
        groups = [lines[marker:caption_end]]
        if marker > 0:
            groups.insert(0, lines[:marker])
        if caption_end < len(lines):
            groups.append(lines[caption_end:])
        return groups if len(groups) > 1 else None

    @classmethod
    def _text_element_from_lines(cls, block, lines):
        content_lines = [line for line in lines if cls._line_text(line)]
        geometry_lines = content_lines or lines
        source_lines = content_lines or lines
        spans = [span for line in source_lines for span in line.get("spans", [])]
        fonts = []
        unique_fonts = set()
        for span in spans:
            font_tuple = (span.get("font"), round(span.get("size", 0), 2), span.get("flags"))
            if font_tuple not in unique_fonts:
                unique_fonts.add(font_tuple)
                fonts.append({"name": span.get("font"), "size": round(span.get("size", 0), 2), "flags": span.get("flags")})
        return {
            "type": "unknown",
            "bbox": cls._union_line_bbox(geometry_lines),
            "text": " ".join(cls._line_text(line) for line in content_lines).strip() or None,
            "fonts": fonts,
            "font": fonts[0] if len(fonts) == 1 else fonts,
            "source": "pymupdf_text",
            "_source_bbox": [round(c, 2) for c in block["bbox"]],
        }

    @classmethod
    def _expand_text_block(cls, block, split_group_key=None):
        groups = cls._semantic_line_groups(block)
        if groups is None:
            element = cls._text_element_from_lines(block, block.get("lines", []))
            element.pop("_source_bbox", None)
            return [element]
        parts = []
        part_count = sum(1 for lines in groups if lines)
        for part_index, lines in enumerate(groups):
            if not lines:
                continue
            part = cls._text_element_from_lines(block, lines)
            part["_split_source_bbox"] = [round(c, 2) for c in block["bbox"]]
            part["_split_group_key"] = split_group_key
            part["_split_part_index"] = part_index
            part["_split_part_count"] = part_count
            parts.append(part)
        return parts

    @staticmethod
    def extract_page_data(page):
        raw_elements = []
        
        # 1. Извлечение текста
        blocks = page.get_text("dict")["blocks"]
        for block_index, block in enumerate(blocks):
            if "lines" in block:
                raw_elements.extend(LayoutExtractor._expand_text_block(block, block_index))
        
        # 2. Извлечение изображений.  A single xref can have several page
        # placements; decode and analyze its intrinsic data only once.
        image_cache = {}
        document = getattr(page, "parent", None)
        for img in page.get_images(full=True):
            xref = img[0]
            cache_key = (id(document), xref)
            cached = image_cache.get(xref)
            if cached is None:
                cached = _IMAGE_DATA_CACHE.get(cache_key)
                if cached is not None:
                    if cached[0] is not document:
                        cached = None
                        _IMAGE_DATA_CACHE.pop(cache_key, None)
                    else:
                        _IMAGE_DATA_CACHE.move_to_end(cache_key)
            if xref not in image_cache and cached is None:
                metadata = {"status": "unavailable", "xref": xref}
                image_bytes = None
                try:
                    if document is None:
                        raise RuntimeError("document_context_unavailable")
                    extracted = document.extract_image(xref) or {}
                    image_bytes = extracted.get("image")
                    metadata.update({
                        "xref": xref,
                        "pixel_width": extracted.get("width"),
                        "pixel_height": extracted.get("height"),
                        "format": extracted.get("ext"),
                        "colorspace": extracted.get("cs-name", extracted.get("colorspace")),
                        "bits_per_component": extracted.get("bpc"),
                    })
                    required = (image_bytes, metadata["pixel_width"], metadata["pixel_height"],
                                metadata["format"], metadata["colorspace"],
                                metadata["bits_per_component"])
                    if all(value is not None for value in required):
                        metadata["status"] = "available"
                    else:
                        metadata["reason"] = "partial_image_metadata"
                except Exception as exc:
                    metadata["reason"] = type(exc).__name__
                if image_bytes and analyze_image_bytes:
                    try:
                        analysis = analyze_image_bytes(image_bytes)
                    except Exception as exc:
                        analysis = {"method": "pixel_projection", "version": "raster-geometry-v1",
                                    "status": "unavailable", "reason": "analysis_failed",
                                    "error": type(exc).__name__}
                else:
                    analysis = {"method": "pixel_projection", "version": "raster-geometry-v1",
                                "status": "unavailable",
                                "reason": "analysis_dependency_unavailable" if image_bytes else "image_bytes_unavailable"}
                _IMAGE_DATA_CACHE[cache_key] = (document, metadata, analysis)
                _IMAGE_DATA_CACHE.move_to_end(cache_key)
                while len(_IMAGE_DATA_CACHE) > _MAX_IMAGE_DATA_CACHE_ENTRIES:
                    _IMAGE_DATA_CACHE.popitem(last=False)
                cached = _IMAGE_DATA_CACHE[cache_key]
            image_cache[xref] = cached
            _, metadata, analysis = image_cache[xref]
            try:
                rects = page.get_image_rects(xref)
            except Exception:
                rects = []
            for placement_index, rect in enumerate(rects):
                raw_elements.append({
                    "type": "unknown",
                    "bbox": [round(c, 2) for c in rect],
                    "text": None,
                    "font": None,
                    "source": "pymupdf_image",
                    "xref": xref,
                    "image_metadata": dict(metadata),
                    "raster_geometry": dict(analysis),
                    "image_placement_index": placement_index,
                })
        
        # 3. Извлечение и кластеризация векторной графики
        drawings = page.get_drawings()
        drawing_rects = []
        drawing_path_rects = []
        for d in drawings:
            if "rect" not in d:
                continue
            try:
                r = fitz.Rect(d["rect"])
            except (TypeError, ValueError):
                continue
            if (math.isfinite(r.x0) and math.isfinite(r.y0) and
                    math.isfinite(r.x1) and math.isfinite(r.y1) and
                    r.width > 0.01 and r.height > 0.01):
                drawing_rects.append(r)
                # Keep the primitive geometry needed by table-grid heuristics.
                drawing_path_rects.append(r)

        if drawing_rects:
            clusters = LayoutExtractor._cluster_rects(drawing_rects, margin=2)
            for cluster_bbox in clusters:
                cluster_rect = fitz.Rect(cluster_bbox)
                # Isolated hairlines are PDF decoration, not useful layout areas.
                if cluster_rect.width <= 2 or cluster_rect.height <= 2:
                    continue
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
        
        # 4. Normalize geometry and discard empty text artifacts before sorting.
        normalized_elements = []
        for element in raw_elements:
            normalized_bbox = LayoutExtractor._normalize_bbox(element.get("bbox"), page.rect)
            if normalized_bbox is None:
                continue
            element["bbox"] = normalized_bbox
            if element.get("_source_bbox") is not None:
                source_bbox = LayoutExtractor._normalize_bbox(element["_source_bbox"], page.rect)
                if source_bbox is not None:
                    element["_source_bbox"] = source_bbox
            if element.get("_split_source_bbox") is not None:
                source_bbox = LayoutExtractor._normalize_bbox(element["_split_source_bbox"], page.rect)
                if source_bbox is not None:
                    element["_split_source_bbox"] = source_bbox
            normalized_elements.append(element)
        raw_elements = normalized_elements

        # 5. Пространственная сортировка (порядок чтения: сверху вниз, слева направо)
        # Используем допуск 5 пунктов по вертикали для объединения элементов в одну визуальную строку
        raw_elements.sort(key=lambda x: (round(x["bbox"][1] / 5) * 5, x["bbox"][0]))

        # 6. Присвоение ID и финальный формат
        elements = []
        page_number = getattr(page, "number", None)
        page_prefix = f"p{page_number + 1}" if isinstance(page_number, int) else "punknown"
        logical_source_id = 0
        split_source_ids = {}
        for el in raw_elements:
            source_bbox = el.pop("_split_source_bbox", None)
            if source_bbox is None:
                el.pop("_source_bbox", None)
                el.pop("_split_part_index", None)
                el.pop("_split_part_count", None)
                el.pop("_split_group_key", None)
                el["id"] = logical_source_id
                el["order"] = len(elements)
                elements.append(el)
                logical_source_id += 1
                continue

            part_index = el.pop("_split_part_index")
            part_count = el.pop("_split_part_count")
            group_key = el.pop("_split_group_key")
            if part_index == 0:
                split_source_ids[group_key] = logical_source_id
                logical_source_id += 1
            source_id = split_source_ids[group_key]
            el["id"] = f"{page_prefix}::{source_id}::split-{part_index + 1}"
            el["order"] = len(elements)
            el["source_element_id"] = source_id
            el["source_bbox"] = source_bbox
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
