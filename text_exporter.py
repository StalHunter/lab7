"""Подготовка текстовых результатов распознавания и их экспорт в файлы."""

import os
import re

from classifier.paddle_table_ocr import extract_table_text as extract_raster_table_text
from geometry import bbox_area, bbox_intersection_area
from table_extractor import expand_table_bbox, extract_table_rows, rows_to_text


# Вычисляет долю пересечения первой области со второй.
# Используется для сопоставления таблиц и классифицированных элементов.
def _bbox_intersection_ratio(first, second):
    if not first or not second or len(first) < 4 or len(second) < 4:
        return 0.0
    first_bbox = [float(value) for value in first[:4]]
    second_bbox = [float(value) for value in second[:4]]
    intersection = bbox_intersection_area(first_bbox, second_bbox)
    area = bbox_area(first_bbox)
    return intersection / area if area > 0 else 0.0


# Тип классификации элемента (раньше выражение повторялось в нескольких местах).
def _type(element):
    return element.get("classification", {}).get("type")


# Растровая таблица, для которой нужно OCR (условие раньше проверялось дважды).
def _is_probable_raster_table(element):
    return (
        element.get("source") == "pymupdf_image"
        and element.get("_raster_table_candidate", {}).get("status") == "probable_raster_table"
    )


# Подпись, состоящая только из метки ("Таблица 1", "Рис. 7.", "Продолжение таблицы 3"):
# название при вёрстке часто оказывается отдельным текстовым блоком рядом.
_LABEL_ONLY = re.compile(
    r"^(?:Продолжение\s+таблицы|Таблица|Рисунок|Рис\.)\s*\d+\s*[.,]?\s*[–—-]?$",
    re.IGNORECASE,
)


# Ищет короткий текстовый блок с названием рядом с подписью (не внутри таблицы).
def _find_caption_fragment(caption, elements, consumed_ids, table_bboxes):
    cap_bbox = caption.get("bbox")
    best = None
    for element in elements:
        text = element.get("text")
        if (element is caption or element.get("id") in consumed_ids
                or _type(element) != "text"
                or not isinstance(text, str) or not text.strip()):
            continue
        text = text.strip()
        # название - короткая строка без точки в конце (иначе это предложение основного текста)
        if len(text) > 100 or len(text.split()) > 12 or text.endswith("."):
            continue
        bbox = element.get("bbox")
        if any(_bbox_intersection_ratio(bbox, table_bbox) >= 0.5 for table_bbox in table_bboxes):
            continue  # строка самой таблицы, а не название
        overlap = min(cap_bbox[3], bbox[3]) - max(cap_bbox[1], bbox[1])
        min_height = max(1.0, min(cap_bbox[3] - cap_bbox[1], bbox[3] - bbox[1]))
        gap = max(bbox[1] - cap_bbox[3], cap_bbox[1] - bbox[3], 0)
        if overlap < 0.4 * min_height and gap > 14:
            continue
        distance = abs((bbox[1] + bbox[3]) / 2 - (cap_bbox[1] + cap_bbox[3]) / 2)
        if best is None or distance < best[0]:
            best = (distance, element)
    return best[1] if best else None


# Текст подписи; если в ней только метка - добавляет название из соседнего блока.
def _caption_text(caption, elements, consumed_ids, table_bboxes):
    text = " ".join(str(caption.get("text") or "").split())
    if text and _LABEL_ONLY.match(text):
        fragment = _find_caption_fragment(caption, elements, consumed_ids, table_bboxes)
        if fragment is not None:
            consumed_ids.add(fragment.get("id"))
            text = f"{text} {' '.join(fragment['text'].split())}"
    return text


# Извлекает векторные таблицы по линиям сетки (с учётом объединённых ячеек).
# Возвращает тексты таблиц и их полные рамки. Таблица, разрезанная на несколько
# элементов классификации, извлекается один раз.
def _extract_classified_tables(page, table_elements):
    extracted = {}
    full_bboxes = {}
    seen_bboxes = []

    for element in table_elements:
        if not element.get("bbox"):
            continue
        full_bbox = expand_table_bbox(page, element["bbox"])
        full_bboxes[element.get("id")] = full_bbox
        if any(_bbox_intersection_ratio(full_bbox, seen) >= 0.9 for seen in seen_bboxes):
            continue
        seen_bboxes.append(full_bbox)
        rows = extract_table_rows(page, full_bbox)
        if rows:
            extracted[element.get("id")] = rows_to_text(rows)

    return extracted, full_bboxes


# Распознаёт вероятные растровые таблицы и повторно использует OCR по xref.
def _extract_raster_tables(doc, table_elements):
    extracted = {}
    text_by_xref = {}

    for element in table_elements:
        xref = element.get("xref")
        if xref not in text_by_xref:
            image_data = doc.extract_image(xref)
            image_bytes = image_data.get("image") if image_data else None
            if not image_bytes:
                raise ValueError(f"Image bytes are unavailable for raster table xref {xref}")
            text_by_xref[xref] = extract_raster_table_text(image_bytes)

        extracted[element.get("id")] = text_by_xref[xref]

    return extracted


def export_text_files(classified_results, output_dir="output", doc=None):
    """Формирует текстовый файл и файл с подписями и содержимым таблиц."""
    excluded_main_types = {
        "table_caption", "table", "figure", "figure_caption",
        "page_number", "running_header",
    }
    main_text = []
    picture_table_objects = []

    for page_index, page in enumerate(classified_results.get("pages", [])):
        elements = page.get("elements", [])
        ordered_elements = sorted(
            elements,
            key=lambda element: element.get("order", 0),
        )
        table_elements = [element for element in ordered_elements if _type(element) == "table"]
        vector_table_elements = [
            element for element in table_elements
            if element.get("source") != "pymupdf_image"
        ]
        raster_table_elements = [
            element for element in table_elements if _is_probable_raster_table(element)
        ]
        table_text_by_id, table_bbox_by_id = (
            _extract_classified_tables(doc[page_index], vector_table_elements)
            if doc is not None and vector_table_elements
            else ({}, {})
        )
        if raster_table_elements and doc is None:
            raise ValueError("A PDF document is required to extract raster table images")
        if raster_table_elements:
            table_text_by_id.update(_extract_raster_tables(doc, raster_table_elements))
        # Полные рамки таблиц: по ним исключается текст таблиц из основного текста.
        table_bboxes = [
            table_bbox_by_id.get(element.get("id"), element.get("bbox"))
            for element in table_elements
            if element.get("bbox")
        ]
        # Тексты подписей (с названием из соседнего блока) собираются один раз.
        consumed_ids = set()
        caption_text_by_id = {
            element.get("id"): _caption_text(element, ordered_elements, consumed_ids, table_bboxes)
            for element in ordered_elements
            if _type(element) in {"table_caption", "figure_caption"}
        }
        table_elements_by_id = {
            element.get("id"): element for element in table_elements
        }
        linked_captions = {}
        linked_caption_ids = set()

        for element in ordered_elements:
            if _type(element) != "table_caption":
                continue
            for target_id in element.get("classification", {}).get("linked_elements", []):
                if target_id in table_elements_by_id:
                    linked_captions.setdefault(target_id, []).append(element)
                    linked_caption_ids.add(element.get("id"))

        for table_element in table_elements:
            table_id = table_element.get("id")
            table_text = table_text_by_id.get(table_id, "")
            captions = linked_captions.get(table_id, [])
            object_parts = [
                caption_text_by_id[caption.get("id")]
                for caption in captions
                if caption_text_by_id.get(caption.get("id"))
            ]
            if table_text:
                object_parts.append(table_text)
            if object_parts:
                order = min(
                    [table_element.get("order", 0)]
                    + [caption.get("order", 0) for caption in captions]
                )
                picture_table_objects.append(
                    (page.get("page", page_index + 1), order, "\n".join(object_parts))
                )

        for element in ordered_elements:
            text = element.get("text")
            classification_type = _type(element)
            in_table = any(
                _bbox_intersection_ratio(element.get("bbox"), table_bbox) >= 0.5
                for table_bbox in table_bboxes
            )
            if isinstance(text, str) and text.strip() and element.get("id") not in consumed_ids:
                if classification_type == "figure_caption" or (
                    classification_type == "table_caption"
                    and element.get("id") not in linked_caption_ids
                ):
                    picture_table_objects.append(
                        (page.get("page", page_index + 1), element.get("order", 0),
                         caption_text_by_id[element.get("id")])
                    )
                if classification_type not in excluded_main_types and not in_table:
                    main_text.append((page.get("page", 0), element.get("order", 0), text))

            # Добавляет OCR-текст рисунка в общий текст согласно порядку элементов.
            ocr_text = element.get("ocr_text")
            if (
                element.get("source") == "pymupdf_image"
                and classification_type == "figure"
                and isinstance(ocr_text, str)
                and ocr_text.strip()
            ):
                main_text.append(
                    (page.get("page", page_index + 1), element.get("order", 0), ocr_text.strip())
                )

    main_text.sort(key=lambda item: (item[0], item[1]))
    picture_table_objects.sort(key=lambda item: (item[0], item[1]))
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "text_no_pict_table.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(item[2] for item in main_text))
    with open(os.path.join(output_dir, "pict_и_table.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n\n".join(item[2] for item in picture_table_objects))


def export_cutted_text_files(output_dir="output"):
    """Создаёт копии двух текстовых файлов без пробельных символов."""
    source_names = {
        "text_no_pict_table.txt": "cutted_text_no_pict_table.txt",
        "pict_и_table.txt": "cutted_pict_table.txt",
    }
    for source_name, target_name in source_names.items():
        source_path = os.path.join(output_dir, source_name)
        target_path = os.path.join(output_dir, target_name)
        with open(source_path, "r", encoding="utf-8") as source_handle:
            source_text = source_handle.read()
        cutted_text = "".join(character for character in source_text if not character.isspace())
        with open(target_path, "w", encoding="utf-8") as target_handle:
            target_handle.write(cutted_text)