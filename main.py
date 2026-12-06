import sys
import os
import json
import argparse

# Относительный путь к локальным пакетам
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

from pdf_processor import PDFProcessor
from layout_extractor import LayoutExtractor
from visualizer import Visualizer
from classifier.pipeline import classify_page
from classifier.paddle_table_ocr import extract_table_text as extract_raster_table_text
from classifier.validate import validate_classification, get_classification_summary
from region_exporter import export_region_images
from formula_ocr import recognize_page_formulas

from tesseract_ocr import ocr_figure_images

def _replace_page_elements(page_results_by_index, page_index, classified_elements):
    """Заменяет полный список элементов страницы после классификации."""
    page_results_by_index[page_index]["elements"] = classified_elements


# Вычисляет, какая доля первой области пересекается со второй.
# Используется, чтобы сопоставлять текстовые элементы с границами таблиц.
def _bbox_intersection_ratio(first, second):
    if not first or not second or len(first) < 4 or len(second) < 4:
        return 0.0
    x0 = max(float(first[0]), float(second[0]))
    y0 = max(float(first[1]), float(second[1]))
    x1 = min(float(first[2]), float(second[2]))
    y1 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = max(0.0, float(first[2]) - float(first[0])) * max(0.0, float(first[3]) - float(first[1]))
    return intersection / area if area > 0 else 0.0


# Преобразует найденные ячейки обычной PDF-таблицы в текст:
# ячейки строки разделяются табуляцией, строки — переводом строки.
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


# Возвращает границы таблиц, связанные с элементом классификации.
# Если отдельных границ таблиц нет, использует границы самого элемента.
def _table_region_bboxes(element):
    regions = element.get("_table_regions", []) or []
    bboxes = [
        region.get("bbox")
        for region in regions
        if isinstance(region, dict) and region.get("bbox")
    ]
    return bboxes or ([element.get("bbox")] if element.get("bbox") else [])


# Находит на странице таблицы средствами PyMuPDF и сопоставляет их
# с классифицированными областями по пересечению границ.
# Одну найденную таблицу нельзя сопоставить нескольким элементам.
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


# Распознаёт таблицы, представленные изображениями.
# PaddleOCR вызывается только для изображений, уже классифицированных
# как вероятные растровые таблицы; результат сохраняет строки и ячейки.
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


# Формирует файлы с основным текстом и объектами — подписями рисунков,
# подписями таблиц и содержимым таблиц.
# Связанная подпись таблицы записывается вместе с её содержимым;
# объекты в pict_и_table.txt разделяются пустой строкой.
# OCR-текст обычных рисунков добавляется в основной текстовый файл.
def _export_text_files(classified_results, output_dir="output", doc=None):
    excluded_main_types = {
        "table_caption", "table", "figure", "figure_caption",
        "page_number", "running_header",
    }
    main_text = []
    picture_table_objects = []
    formula_text = []

    for page_index, page in enumerate(classified_results.get("pages", [])):
        for formula in page.get("formulas", []):
            formula_text.append(
                f"[page {page.get('page', page_index + 1)}] {formula['latex']}"
            )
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

            # Вставляем OCR-текст фигур в общий поток согласно порядку элементов страницы.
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
    with open(os.path.join(output_dir, "formulas.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(formula_text))


def _export_cutted_text_files(output_dir="output"):
    """Создаёт копии двух экспортированных текстовых файлов без пробельных символов."""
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


def compute_statistics(results):
    """Вычисляет статистику из итоговых данных"""
    stats = {
        "total_pages": len(results["pages"]),
        "pages": []
    }
    
    for page in results["pages"]:
        elements = page["elements"]
        text_count = sum(1 for e in elements if e["source"] == "pymupdf_text")
        image_count = sum(1 for e in elements if e["source"] == "pymupdf_image")
        # Синтетические элементы таблиц сохраняют ссылку на исходный графический объект,
        # но не считаются отдельными графическими кластерами.
        drawing_count = sum(
            1 for e in elements
            if e["source"] == "pymupdf_drawing"
            and not e.get("source_element_id")
        )
        
        stats["pages"].append({
            "page": page["page"],
            "width": page["width"],
            "height": page["height"],
            "text_elements": text_count,
            "image_elements": image_count,
            "drawing_clusters": drawing_count,
            "total_elements": len(elements)
        })
    
    return stats

def main(input_pdf='my_book.pdf', output_dir='output', recognize_formulas=False):
    processor = PDFProcessor(input_pdf)
    try:
        results = {"document": processor.get_document_info(), "pages": []}
        
        test_pages = list(range(processor.doc.page_count))
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Первый проход: извлекаем все элементы.
        page_elements_map = {}
        page_results_by_index = {}
        for p_idx in test_pages:
            page = processor.get_page(p_idx)
            elements = LayoutExtractor.extract_page_data(page)
            page_elements_map[p_idx] = elements
            
            page_result = {
                "page": p_idx + 1,
                "width": page.rect.width,
                "height": page.rect.height,
                "elements": elements
            }
            results["pages"].append(page_result)
            page_results_by_index[p_idx] = page_result
            
            print(f"Page {p_idx+1}: {len(elements)} elements extracted")
        
        # Второй проход: классифицируем элементы с учётом всего документа.
        print("\n=== CLASSIFICATION ===")
        classified_results = {"document": processor.get_document_info(), "pages": []}
        
        for p_idx in test_pages:
            page = processor.get_page(p_idx)
            elements = page_elements_map[p_idx]
            page_formulas = recognize_page_formulas(page) if recognize_formulas else []
            if recognize_formulas:
                page_results_by_index[p_idx]["formulas"] = page_formulas
                print(f"Page {p_idx+1}: {len(page_formulas)} formulas recognized")
            
            # Классифицируем элементы страницы.
            classified_elements = classify_page(
                elements,
                page.rect.width,
                page.rect.height,
                doc=processor.doc,
                page=page,
                page_index=p_idx
            )
            
            # Заменяем полный список элементов: классификация может добавить
            # синтетические элементы таблиц, поэтому список станет длиннее исходного.
            _replace_page_elements(page_results_by_index, p_idx, classified_elements)
            
            classified_results["pages"].append({
                "page": p_idx + 1,
                "width": page.rect.width,
                "height": page.rect.height,
                "elements": classified_elements,
                "formulas": page_formulas,
            })
            # Создаём изображение после классификации, чтобы подписи и цвета отражали результат.
            Visualizer.draw_elements(
                page, classified_elements,
                os.path.join(output_dir, f"page_{p_idx+1}.png")
            )
            
            # Проверяем результаты классификации.
            validation = validate_classification(classified_elements)
            summary = get_classification_summary(classified_elements)
            print(f"\nPage {p_idx+1} Classification Summary:")
            print(summary["summary"])
            print(f"  Avg confidence: {validation['metrics']['average_confidence']}")
            if validation['issues']:
                print(f"  Issues: {len(validation['issues'])} low-confidence elements")
        
        # Запускаем OCR до экспорта, чтобы распознанный текст попал в итоговый TXT.
        ocr_count = ocr_figure_images(processor.doc, classified_results)
        print(f"\nOCR recognized text in {ocr_count} text-only figures")
        _export_text_files(classified_results, output_dir=output_dir, doc=processor.doc)
        _export_cutted_text_files(output_dir=output_dir)

        # Сохраняем результаты классификации.
        classified_path = os.path.join(output_dir, "results_classified.json")
        with open(classified_path, "w", encoding="utf-8") as f:
            json.dump(classified_results, f, ensure_ascii=False, indent=2)

        export_region_images(
            processor.doc,
            classified_path,
            output_dir,
        )
        
        # Сохраняем исходный JSON.
        with open(os.path.join(output_dir, "results.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # Сохраняем статистику
        stats = compute_statistics(results)
        with open(os.path.join(output_dir, "statistics.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        # Вывод статистики в консоль
        print("\n=== STATISTICS ===")
        for p in stats["pages"]:
            print(f"Page {p['page']}: {p['text_elements']} text, {p['image_elements']} images, "
                  f"{p['drawing_clusters']} drawing clusters, total={p['total_elements']}")
    
    finally:
        processor.close()

    print(f"\nProcessing complete. Files saved in '{output_dir}' directory.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract and classify PDF content.")
    parser.add_argument("input_pdf", nargs="?", default="my_book.pdf")
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--recognize-formulas",
        action="store_true",
        help="Detect formulas and export their LaTeX using PaddleOCR",
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            "output"
            if args.input_pdf == "my_book.pdf"
            else os.path.join("output", os.path.splitext(os.path.basename(args.input_pdf))[0])
        )
    main(args.input_pdf, output_dir, recognize_formulas=args.recognize_formulas)
