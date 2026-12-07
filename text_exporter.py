"""Подготовка текстовых результатов распознавания и их экспорт в файлы."""

import os

from classifier.paddle_table_ocr import extract_table_text as extract_raster_table_text
from geometry import bbox_area, bbox_intersection_area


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


# Преобразует ячейки таблицы в текст с табуляцией между столбцами.
def _format_table_text(table):
    rows = table.extract()
    if not rows:
        return ""

    formatted_rows = []
    has_content = False
    for row in rows:
        cells = []
        for cell in row:
            cell_text = "" if cell is None else str(cell)
            cell_text = " ".join(cell_text.replace("\t", " ").split())
            has_content = has_content or bool(cell_text)
            cells.append(cell_text)
        formatted_rows.append("\t".join(cells))

    return "\n".join(formatted_rows) if has_content else ""


# Возвращает области таблиц из классификации или границы самого элемента.
def _table_region_bboxes(element):
    regions = element.get("_table_regions", []) or []
    bboxes = [
        region.get("bbox")
        for region in regions
        if isinstance(region, dict) and region.get("bbox")
    ]
    return bboxes or ([element.get("bbox")] if element.get("bbox") else [])


# Находит в PDF векторные таблицы и сопоставляет их с элементами классификации.
def _extract_classified_tables(page, table_elements):
    detected_tables = page.find_tables().tables
    extracted = {}
    used_table_indexes = set()

    for element in table_elements:
        candidates = []
        for table_index, table in enumerate(detected_tables):
            if table_index in used_table_indexes:
                continue
            overlap = max(
                (
                    _bbox_intersection_ratio(table.bbox, region_bbox)
                    for region_bbox in _table_region_bboxes(element)
                ),
                default=0.0,
            )
            if overlap >= 0.5:
                candidates.append((overlap, table_index, table))

        if candidates:
            _, table_index, table = max(candidates, key=lambda item: (item[0], -item[1]))
            used_table_indexes.add(table_index)
            extracted[element.get("id")] = _format_table_text(table)

    return extracted


# Распознаёт вероятные растровые таблицы и повторно использует OCR по xref.
def _extract_raster_tables(doc, table_elements):
    extracted = {}
    text_by_xref = {}

    for element in table_elements:
        candidate = element.get("_raster_table_candidate", {})
        if (
            element.get("source") != "pymupdf_image"
            or candidate.get("status") != "probable_raster_table"
        ):
            continue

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
        table_bboxes = [
            element.get("bbox")
            for element in elements
            if element.get("classification", {}).get("type") == "table"
            and element.get("bbox")
        ]
        ordered_elements = sorted(
            elements,
            key=lambda element: element.get("order", 0),
        )
        table_elements = [
            element for element in ordered_elements
            if element.get("classification", {}).get("type") == "table"
        ]
        vector_table_elements = [
            element for element in table_elements
            if element.get("source") != "pymupdf_image"
        ]
        table_text_by_id = (
            _extract_classified_tables(doc[page_index], vector_table_elements)
            if doc is not None and vector_table_elements
            else {}
        )
        raster_table_elements = [
            element for element in table_elements
            if element.get("source") == "pymupdf_image"
            and element.get("_raster_table_candidate", {}).get("status")
            == "probable_raster_table"
        ]
        if raster_table_elements and doc is None:
            raise ValueError("A PDF document is required to extract raster table images")
        if raster_table_elements:
            table_text_by_id.update(_extract_raster_tables(doc, raster_table_elements))
        table_elements_by_id = {
            element.get("id"): element for element in table_elements
        }
        linked_captions = {}
        linked_caption_ids = set()

        for element in ordered_elements:
            classification = element.get("classification", {})
            if classification.get("type") != "table_caption":
                continue
            for target_id in classification.get("linked_elements", []):
                if target_id in table_elements_by_id:
                    linked_captions.setdefault(target_id, []).append(element)
                    linked_caption_ids.add(element.get("id"))

        for table_element in table_elements:
            table_id = table_element.get("id")
            table_text = table_text_by_id.get(table_id, "")
            captions = linked_captions.get(table_id, [])
            object_parts = [
                caption.get("text", "").strip()
                for caption in captions
                if isinstance(caption.get("text"), str) and caption.get("text").strip()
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
            classification_type = element.get("classification", {}).get("type")
            in_table = any(
                _bbox_intersection_ratio(element.get("bbox"), table_bbox) >= 0.5
                for table_bbox in table_bboxes
            )
            if isinstance(text, str) and text.strip():
                if classification_type == "figure_caption" or (
                    classification_type == "table_caption"
                    and element.get("id") not in linked_caption_ids
                ):
                    picture_table_objects.append(
                        (page.get("page", page_index + 1), element.get("order", 0), text.strip())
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
