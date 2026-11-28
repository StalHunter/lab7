"""Main classification pipeline"""

from typing import Dict, List, Any, Optional
import sys
import os

# Add packages to path
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

from .profile import build_document_profile, DocumentProfile
from .features import extract_all_features
from .rules import apply_classification_rules, ClassificationResult


def _detect_table_regions(page, page_width: float, page_height: float) -> List[Dict[str, Any]]:
    """Detect and normalize table regions using PyMuPDF's find_tables()."""
    try:
        tables = page.find_tables().tables
    except Exception:
        return []

    regions = []
    seen = set()
    for table in tables:
        # PyMuPDF already reports coordinates in the page coordinate system.
        bbox = [round(float(value), 2) for value in table.bbox]
        key = tuple(bbox)
        if key in seen:
            continue
        seen.add(key)
        regions.append({
            "bbox": bbox,
            "rows": table.row_count,
            "cols": table.col_count,
            "area": round((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 2),
        })
    return regions


def _bbox_intersection_area(first: List[float], second: List[float]) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _assign_table_regions(elements: List[Dict[str, Any]], table_regions: List[Dict[str, Any]]) -> None:
    """Assign each detected table to one representative layout element.

    Preferring a drawing element prevents every text span inside a table from
    becoming a duplicate table classification.
    """
    for region in table_regions:
        candidates = []
        for element in elements:
            area = _bbox_intersection_area(element.get("bbox", [0, 0, 0, 0]), region["bbox"])
            if area > 0:
                priority = 0 if element.get("source") == "pymupdf_drawing" else 1
                candidates.append((priority, -area, element))
        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1], item[2].get("id", 0)))
            representative = candidates[0][2]
            representative.setdefault("_table_regions", []).append(region)


def _mark_raster_table_candidates(elements: List[Dict[str, Any]]) -> None:
    """Mark likely table-containing images without classifying them as tables."""
    import re

    captions = []
    for element in elements:
        if element.get("source") != "pymupdf_text":
            continue
        text = (element.get("text") or "").strip().lower()
        if re.match(r"^(table|таблица)\s*\d+", text) or re.search(
            r"(продолжение таблицы|continuation of table)", text
        ):
            captions.append(element)

    images = []
    for image in elements:
        if image.get("source") != "pymupdf_image":
            continue
        bbox = image.get("bbox", [0, 0, 0, 0])
        image_area = max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])
        if image_area >= 2000:
            images.append(image)

    # Use only the nearest qualifying image for each caption. This avoids
    # marking unrelated figures elsewhere on the same page.
    selected = {}
    for caption in captions:
        cap_bbox = caption.get("bbox", [0, 0, 0, 0])
        cap_y = (cap_bbox[1] + cap_bbox[3]) / 2
        candidates = []
        for image in images:
            bbox = image.get("bbox", [0, 0, 0, 0])
            image_y = (bbox[1] + bbox[3]) / 2
            horizontal_gap = max(cap_bbox[0] - bbox[2], bbox[0] - cap_bbox[2], 0)
            vertical_distance = abs(image_y - cap_y)
            # Captions normally precede the associated image. Prefer that
            # direction over a geometrically closer unrelated image above it.
            below_gap = bbox[1] - cap_bbox[3]
            is_below = below_gap >= -10
            if vertical_distance <= 180 and horizontal_gap <= 120:
                candidates.append((0 if is_below else 1,
                                   max(0, below_gap) if is_below else vertical_distance,
                                   horizontal_gap, image))
        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3].get("id", 0)))
            selected.setdefault(candidates[0][3].get("id"), []).append(caption.get("id"))

    for image in images:
        caption_ids = selected.get(image.get("id"))
        if caption_ids:
            image["_raster_table_candidate"] = {
                "status": "pending_image_processing",
                "reason": "near_table_caption",
                "caption_ids": caption_ids,
            }


def _link_captions(classified_elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Link captions to their associated tables/figures based on spatial proximity."""
    # Separate elements by type
    captions = [el for el in classified_elements if el.get("classification", {}).get("type") in ("table_caption", "figure_caption")]
    tables = [el for el in classified_elements if el.get("classification", {}).get("type") == "table"]
    figures = [el for el in classified_elements if el.get("classification", {}).get("type") == "figure"]
    
    for caption in captions:
        cap_clf = caption.get("classification", {})
        cap_type = cap_clf.get("type")
        cap_bbox = caption.get("bbox", [0, 0, 0, 0])
        
        # Find closest table or figure
        targets = tables if cap_type == "table_caption" else figures
        if not targets:
            continue
        
        best_target = None
        best_distance = float('inf')
        
        for target in targets:
            tgt_bbox = target.get("bbox", [0, 0, 0, 0])
            # Calculate vertical distance (captions usually above or below)
            cap_center_y = (cap_bbox[1] + cap_bbox[3]) / 2
            tgt_center_y = (tgt_bbox[1] + tgt_bbox[3]) / 2
            vert_dist = abs(cap_center_y - tgt_center_y)
            
            # Check horizontal overlap
            cap_x0, cap_x1 = cap_bbox[0], cap_bbox[2]
            tgt_x0, tgt_x1 = tgt_bbox[0], tgt_bbox[2]
            horiz_overlap = max(0, min(cap_x1, tgt_x1) - max(cap_x0, tgt_x0))
            
            # Prefer targets with horizontal overlap and close vertical distance
            if horiz_overlap > 0 and vert_dist < best_distance:
                best_distance = vert_dist
                best_target = target
            elif horiz_overlap == 0 and vert_dist < best_distance * 0.5:
                # Allow non-overlapping if very close vertically
                best_distance = vert_dist
                best_target = target
        
        if best_target:
            # Link caption to target
            cap_clf["linked_elements"] = [best_target.get("id")]
            # Also link target to caption
            tgt_clf = best_target.get("classification", {})
            tgt_clf["linked_elements"] = tgt_clf.get("linked_elements", []) + [caption.get("id")]
    
    return classified_elements


def classify_page(page_elements: List[Dict[str, Any]], page_width: float, page_height: float,
                  doc: Any = None, doc_profile: Optional[DocumentProfile] = None,
                  page: Any = None, page_index: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Classify all elements on a page.
    
    Args:
        page_elements: List of elements from LayoutExtractor
        page_width: Page width in PDF points
        page_height: Page height in PDF points
        doc: Optional PDF document for building profile
        doc_profile: Optional pre-built document profile
        
    Returns:
        List of elements with added 'classification' field
    """
    # Build document profile if not provided
    if doc_profile is None and doc is not None:
        doc_profile = build_document_profile(doc)
    
    # Detect tables on the explicitly supplied current page. Never infer the
    # page from layout elements: LayoutExtractor elements are page-local.
    table_regions = []
    current_page = page
    if current_page is None and doc is not None and page_index is not None:
        current_page = doc[page_index]
    if current_page is not None:
        table_regions = _detect_table_regions(current_page, page_width, page_height)
        _assign_table_regions(page_elements, table_regions)
    _mark_raster_table_candidates(page_elements)
    
    # Build element lookup for cross-referencing
    element_lookup = {el["id"]: el for el in page_elements}
    
    # Classify each element
    classified_elements = []
    for element in page_elements:
        # Extract features
        features = extract_all_features(element, page_width, page_height, doc_profile)
        
        # Apply classification rules
        result = apply_classification_rules(features, element, page_elements, doc_profile)
        
        # Add classification to element
        classified_element = element.copy()
        classified_element["classification"] = {
            "type": result.type,
            "method": result.method,
            "heuristic_score": result.heuristic_score,
            "evidence": result.evidence,
            "linked_elements": result.linked_elements,
            "features": _serialize_features(features)
        }
        
        classified_elements.append(classified_element)
    
    # Post-process: link captions to tables/figures
    classified_elements = _link_captions(classified_elements)
    
    return classified_elements


def _serialize_features(features: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize features for JSON output (exclude non-serializable)."""
    serializable = {}
    for k, v in features.items():
        if isinstance(v, (str, int, float, bool, list, dict, type(None))):
            serializable[k] = v
        else:
            serializable[k] = str(v)
    return serializable


def classify_all_pages(doc, page_elements_by_page: Dict[int, List[Dict[str, Any]]]) -> Dict[int, List[Dict[str, Any]]]:
    """
    Classify elements for all pages.
    
    Args:
        doc: PDF document (fitz.Document)
        page_elements_by_page: Dict mapping page index to elements
        
    Returns:
        Dict mapping page index to classified elements
    """
    # Build document profile once
    doc_profile = build_document_profile(doc)
    
    classified_by_page = {}
    for page_idx, elements in page_elements_by_page.items():
        page = doc[page_idx]
        classified = classify_page(
            elements,
            page.rect.width,
            page.rect.height,
            doc_profile=doc_profile,
            page=page,
            page_index=page_idx,
        )
        classified_by_page[page_idx] = classified
    
    return classified_by_page