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
from classifier.pipeline import classify_all_pages
from classifier.validate import validate_classification, get_classification_summary
from region_exporter import export_region_images
from text_exporter import export_cutted_text_files, export_text_files

from tesseract_ocr import ocr_figure_images

def _replace_page_elements(page_results_by_index, page_index, classified_elements):
    """Заменяет полный список элементов страницы после классификации."""
    page_results_by_index[page_index]["elements"] = classified_elements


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

def main(output_dir='output'):
    processor = PDFProcessor('my_book.pdf')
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
        classified_elements_by_page = classify_all_pages(
            processor.doc,
            page_elements_map,
        )

        for p_idx in test_pages:
            page = processor.get_page(p_idx)
            classified_elements = classified_elements_by_page[p_idx]
            
            # Заменяем полный список элементов: классификация может добавить
            # синтетические элементы таблиц, поэтому список станет длиннее исходного.
            _replace_page_elements(page_results_by_index, p_idx, classified_elements)
            
            classified_results["pages"].append({
                "page": p_idx + 1,
                "width": page.rect.width,
                "height": page.rect.height,
                "elements": classified_elements,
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
        export_text_files(classified_results, output_dir=output_dir, doc=processor.doc)
        export_cutted_text_files(output_dir=output_dir)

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
    parser = argparse.ArgumentParser(description="Extract and classify my_book.pdf.")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    main(args.output_dir or "output")
