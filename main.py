import sys
import os
import json

# Относительный путь к локальным пакетам
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

from pdf_processor import PDFProcessor
from layout_extractor import LayoutExtractor
from visualizer import Visualizer
from classifier.pipeline import classify_page
from classifier.validate import validate_classification, get_classification_summary
from region_exporter import export_region_images
from tesseract_ocr import ocr_figure_images

def _replace_page_elements(page_results_by_index, page_index, classified_elements):
    """Replace a page's complete element list after classification."""
    page_results_by_index[page_index]["elements"] = classified_elements


def _bbox_intersection_ratio(first, second):
    """Return the fraction of the first bbox covered by the second bbox."""
    if not first or not second or len(first) < 4 or len(second) < 4:
        return 0.0
    x0 = max(float(first[0]), float(second[0]))
    y0 = max(float(first[1]), float(second[1]))
    x1 = min(float(first[2]), float(second[2]))
    y1 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = max(0.0, float(first[2]) - float(first[0])) * max(0.0, float(first[3]) - float(first[1]))
    return intersection / area if area > 0 else 0.0


def _export_text_files(classified_results, output_dir="output"):
    """Export main text and picture/table-related text in reading order."""
    excluded_main_types = {
        "table_caption", "table", "figure", "figure_caption",
        "page_number", "running_header",
    }
    main_text = []
    merged_text = []
    picture_table_text = []

    for page in classified_results.get("pages", []):
        table_bboxes = [
            element.get("bbox")
            for element in page.get("elements", [])
            if element.get("classification", {}).get("type") == "table"
            and element.get("bbox")
        ]
        ordered_elements = sorted(
            page.get("elements", []),
            key=lambda element: element.get("order", 0),
        )
        for element in ordered_elements:
            text = element.get("text")
            classification_type = element.get("classification", {}).get("type")
            if isinstance(text, str) and text.strip():
                in_table = any(
                    _bbox_intersection_ratio(element.get("bbox"), table_bbox) >= 0.5
                    for table_bbox in table_bboxes
                )
                if classification_type in {"table_caption", "figure_caption"} or in_table:
                    picture_table_text.append((page.get("page", 0), element.get("order", 0), text))
                if classification_type not in excluded_main_types and not in_table:
                    record = (page.get("page", 0), element.get("order", 0), text)
                    main_text.append(record)
                    merged_text.append(record)
            ocr_text = element.get("ocr_text")
            if (
                element.get("source") == "pymupdf_image"
                and classification_type == "figure"
                and isinstance(ocr_text, str)
                and ocr_text.strip()
            ):
                merged_text.append(
                    (page.get("page", 0), element.get("order", 0), ocr_text.strip())
                )

    main_text.sort(key=lambda item: (item[0], item[1]))
    merged_text.sort(key=lambda item: (item[0], item[1]))
    picture_table_text.sort(key=lambda item: (item[0], item[1]))
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "text_no_pict_table.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(item[2] for item in main_text))
    with open(os.path.join(output_dir, "pict_и_table.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(item[2] for item in picture_table_text))
    with open(os.path.join(output_dir, "text_with_figure_ocr.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(item[2] for item in merged_text))


def _export_cutted_text_files(output_dir="output"):
    """Create whitespace-free copies of the two exported text files."""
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
        # Synthetic table entries preserve the source drawing marker for
        # provenance, but they are not additional drawing clusters.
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

def main():
    processor = PDFProcessor('my_book.pdf')
    try:
        results = {"document": processor.get_document_info(), "pages": []}
        
        test_pages = list(range(processor.doc.page_count))
        
        os.makedirs("output", exist_ok=True)
        
        # First pass: extract all elements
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
        
        # Second pass: classify elements using document-wide profile
        print("\n=== CLASSIFICATION ===")
        classified_results = {"document": processor.get_document_info(), "pages": []}
        
        for p_idx in test_pages:
            page = processor.get_page(p_idx)
            elements = page_elements_map[p_idx]
            
            # Classify
            classified_elements = classify_page(
                elements,
                page.rect.width,
                page.rect.height,
                doc=processor.doc,
                page=page,
                page_index=p_idx
            )
            
            # Replace the complete page list: classification may add synthetic
            # table elements and therefore be longer than the extracted list.
            _replace_page_elements(page_results_by_index, p_idx, classified_elements)
            
            classified_results["pages"].append({
                "page": p_idx + 1,
                "width": page.rect.width,
                "height": page.rect.height,
                "elements": classified_elements
            })
            # Render after classification so labels and colors reflect results.
            Visualizer.draw_elements(page, classified_elements, f"output/page_{p_idx+1}.png")
            
            # Validation
            validation = validate_classification(classified_elements)
            summary = get_classification_summary(classified_elements)
            print(f"\nPage {p_idx+1} Classification Summary:")
            print(summary["summary"])
            print(f"  Avg confidence: {validation['metrics']['average_confidence']}")
            if validation['issues']:
                print(f"  Issues: {len(validation['issues'])} low-confidence elements")
        
        ocr_count = ocr_figure_images(processor.doc, classified_results)
        print(f"\nOCR recognized text in {ocr_count} text-only figures")
        _export_text_files(classified_results)
        _export_cutted_text_files()

        # Save classified results
        with open("output/results_classified.json", "w", encoding="utf-8") as f:
            json.dump(classified_results, f, ensure_ascii=False, indent=2)

        export_region_images(
            processor.doc,
            "output/results_classified.json",
            "output",
        )
        
        # Сохраняем JSON (original)
        with open("output/results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # Сохраняем статистику
        stats = compute_statistics(results)
        with open("output/statistics.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        # Вывод статистики в консоль
        print("\n=== STATISTICS ===")
        for p in stats["pages"]:
            print(f"Page {p['page']}: {p['text_elements']} text, {p['image_elements']} images, "
                  f"{p['drawing_clusters']} drawing clusters, total={p['total_elements']}")
    
    finally:
        processor.close()
        print("\nProcessing complete. Files saved in 'output/' directory.")

if __name__ == "__main__":
    main()