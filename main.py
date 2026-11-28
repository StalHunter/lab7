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

def _replace_page_elements(page_results_by_index, page_index, classified_elements):
    """Replace a page's complete element list after classification."""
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
        
        # Save classified results
        with open("output/results_classified.json", "w", encoding="utf-8") as f:
            json.dump(classified_results, f, ensure_ascii=False, indent=2)
        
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