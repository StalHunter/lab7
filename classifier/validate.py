"""Validation and quality checks for classification"""

from typing import Dict, List, Any, Optional
import sys
import os

# Add packages to path
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)


def validate_classification(elements: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Validate classification results and return quality metrics.
    
    Returns:
        Dict with validation results and metrics
    """
    total = len(elements)
    if total == 0:
        return {"valid": True, "metrics": {}, "issues": []}
    
    # Count by type
    type_counts = {}
    method_counts = {}
    score_sum = 0.0
    low_confidence = 0
    issues = []
    
    for el in elements:
        clf = el.get("classification", {})
        el_type = clf.get("type", "unknown")
        method = clf.get("method", "unknown")
        score = clf.get("heuristic_score", 0.0)
        
        type_counts[el_type] = type_counts.get(el_type, 0) + 1
        method_counts[method] = method_counts.get(method, 0) + 1
        score_sum += score
        
        if score < 0.3:
            low_confidence += 1
            issues.append({
                "element_id": el.get("id"),
                "issue": "low_confidence",
                "score": score,
                "type": el_type
            })
    
    avg_score = score_sum / total
    
    # Check for expected types
    has_text = type_counts.get("text", 0) > 0
    has_page_number = type_counts.get("page_number", 0) > 0
    
    # Coherence checks
    # Page numbers should be at top/bottom
    for el in elements:
        clf = el.get("classification", {})
        if clf.get("type") == "page_number":
            bbox = el.get("bbox", [0, 0, 0, 0])
            y0, y1 = bbox[1], bbox[3]
            # This would need page_height to validate properly
            # Just flag for manual review
            pass
    
    metrics = {
        "total_elements": total,
        "type_distribution": type_counts,
        "method_distribution": method_counts,
        "average_confidence": round(avg_score, 3),
        "low_confidence_count": low_confidence,
        "low_confidence_rate": round(low_confidence / total, 3),
    }
    
    return {
        "valid": len(issues) == 0,
        "metrics": metrics,
        "issues": issues
    }


def validate_classification_across_pages(all_classified: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Validate classification consistency across pages."""
    issues = []
    
    # Check page_number consistency
    page_numbers_by_position = {}
    for page_idx, elements in all_classified.items():
        for el in elements:
            clf = el.get("classification", {})
            if clf.get("type") == "page_number":
                text = el.get("text", "").strip()
                bbox = el.get("bbox", [0, 0, 0, 0])
                x0, y0 = bbox[0], bbox[1]
                pos_key = f"x:{round(x0)}_y:{round(y0)}"
                if pos_key not in page_numbers_by_position:
                    page_numbers_by_position[pos_key] = []
                page_numbers_by_position[pos_key].append(text)
    
    # Check for running header consistency
    running_headers = {}
    for page_idx, elements in all_classified.items():
        for el in elements:
            clf = el.get("classification", {})
            if clf.get("type") == "running_header":
                text = el.get("text", "").strip()
                if text not in running_headers:
                    running_headers[text] = []
                running_headers[text].append(page_idx)
    
    # Headers that appear on many pages are likely true running headers
    consistent_headers = {t: pages for t, pages in running_headers.items() if len(pages) > 2}
    
    return {
        "page_number_positions": page_numbers_by_position,
        "consistent_running_headers": consistent_headers,
        "issues": issues
    }


def get_classification_summary(elements: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Get human-readable summary of classification."""
    type_counts = {}
    for el in elements:
        clf = el.get("classification", {})
        el_type = clf.get("type", "unknown")
        type_counts[el_type] = type_counts.get(el_type, 0) + 1
    
    summary_lines = [f"Total elements: {len(elements)}"]
    for typ, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        summary_lines.append(f"  {typ}: {count}")
    
    return {
        "counts": type_counts,
        "summary": "\n".join(summary_lines)
    }