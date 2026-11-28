"""Main classification pipeline"""

from typing import Dict, List, Any, Optional
import copy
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


def _canonical_table_bbox(element: Dict[str, Any]) -> Optional[List[float]]:
    """Return a detected table bbox for a classified table element."""
    regions = element.get("_table_regions", []) or []
    bboxes = []
    for region in regions:
        bbox = region.get("bbox") if isinstance(region, dict) else region
        if bbox and len(bbox) >= 4:
            bboxes.append([float(value) for value in bbox[:4]])
    if not bboxes:
        return None
    if len(bboxes) == 1:
        return bboxes[0]

    # A representative drawing can overlap more than one detected region.
    # Choose the region with the greatest overlap deterministically; the full
    # list remains available in _table_regions for provenance.
    source_bbox = element.get("bbox", [0, 0, 0, 0])
    return max(
        bboxes,
        key=lambda bbox: (
            _bbox_intersection_area(source_bbox, bbox),
            (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
            tuple(-value for value in bbox),
        ),
    )


def _expand_multi_table_elements(elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Give each detected table region an independent classified element.

    A drawing may be the best representative for more than one detected table.
    Keep the representative for the first region and create provenance-preserving
    synthetic table elements for the remaining regions instead of duplicating
    unrelated layout elements.
    """
    expanded = []
    used_ids = {element.get("id") for element in elements}
    for element in elements:
        classification = element.get("classification", {})
        regions = element.get("_table_regions", []) or []
        if classification.get("type") != "table" or len(regions) <= 1:
            _canonicalize_table_element(element)
            expanded.append(element)
            continue

        source_id = element.get("id")
        original_bbox = list(element.get("bbox", [0, 0, 0, 0])[:4])
        base_element = copy.deepcopy(element)
        region_count = len(regions)
        for index, region in enumerate(regions):
            table_element = element if index == 0 else copy.deepcopy(base_element)
            if index > 0:
                table_element["bbox"] = list(original_bbox)
            table_element["_table_regions"] = [copy.deepcopy(region)]
            table_element["table_region_index"] = index
            table_element["table_region_count"] = region_count
            if index > 0:
                candidate_id = f"{source_id}::table-{index + 1}"
                suffix = 2
                while candidate_id in used_ids:
                    candidate_id = f"{source_id}::table-{index + 1}-{suffix}"
                    suffix += 1
                table_element["id"] = candidate_id
                table_element["source_element_id"] = source_id
                used_ids.add(candidate_id)
            _canonicalize_table_element(table_element)
            expanded.append(table_element)
    return expanded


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


# Captions should be close to their target on the page.  Keep these values
# named so document-specific tuning does not require changing the algorithm.
MAX_CAPTION_VERTICAL_DISTANCE = 180.0
MAX_CAPTION_HORIZONTAL_GAP = 120.0


def _caption_target_bboxes(target: Dict[str, Any]) -> List[List[float]]:
    """Return the bboxes that can represent a caption target."""
    if target.get("classification", {}).get("type") == "table":
        region_bboxes = []
        for region in target.get("_table_regions", []) or []:
            bbox = region.get("bbox") if isinstance(region, dict) else region
            if bbox and len(bbox) >= 4:
                region_bboxes.append(list(bbox[:4]))
        if region_bboxes:
            return region_bboxes

    bbox = target.get("bbox", [0, 0, 0, 0])
    return [list(bbox[:4])] if bbox and len(bbox) >= 4 else []


def _link_captions(classified_elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Link captions to plausible nearby tables or figures."""
    captions = [
        el for el in classified_elements
        if el.get("classification", {}).get("type") in ("table_caption", "figure_caption")
    ]
    tables = [
        el for el in classified_elements
        if el.get("classification", {}).get("type") == "table"
    ]
    figures = [
        el for el in classified_elements
        if el.get("classification", {}).get("type") == "figure"
    ]

    for caption in captions:
        cap_clf = caption.setdefault("classification", {})
        cap_type = cap_clf.get("type")
        cap_bbox = caption.get("bbox", [0, 0, 0, 0])
        if len(cap_bbox) < 4:
            continue

        targets = tables if cap_type == "table_caption" else figures
        candidates = []
        cap_x0, cap_y0, cap_x1, cap_y1 = cap_bbox[:4]
        cap_center_x = (cap_x0 + cap_x1) / 2
        cap_center_y = (cap_y0 + cap_y1) / 2

        for target in targets:
            target_id = target.get("id")
            if target_id is None:
                continue
            for target_bbox in _caption_target_bboxes(target):
                tgt_x0, tgt_y0, tgt_x1, tgt_y1 = target_bbox
                tgt_center_x = (tgt_x0 + tgt_x1) / 2
                tgt_center_y = (tgt_y0 + tgt_y1) / 2
                vertical_gap = max(tgt_y0 - cap_y1, cap_y0 - tgt_y1, 0)
                center_distance = abs(cap_center_y - tgt_center_y)
                if (vertical_gap > MAX_CAPTION_VERTICAL_DISTANCE or
                        center_distance > MAX_CAPTION_VERTICAL_DISTANCE):
                    continue

                horizontal_overlap = max(0, min(cap_x1, tgt_x1) - max(cap_x0, tgt_x0))
                horizontal_gap = max(cap_x0 - tgt_x1, tgt_x0 - cap_x1, 0)
                if horizontal_overlap <= 0 and horizontal_gap > MAX_CAPTION_HORIZONTAL_GAP:
                    continue

                # Alignment is measured by the distance between horizontal
                # centers; overlap is preferred, while edge-near targets are
                # allowed only when their horizontal gap is bounded.
                alignment = abs(cap_center_x - tgt_center_x)
                is_above = cap_y1 <= tgt_y0
                direction_penalty = 0
                if cap_type == "table_caption" and not is_above:
                    direction_penalty = 1
                candidates.append((
                    0 if horizontal_overlap > 0 else 1,
                    vertical_gap,
                    horizontal_gap,
                    alignment,
                    direction_penalty,
                    center_distance,
                    target_id,
                    target,
                ))

        if not candidates:
            continue

        candidates.sort(key=lambda item: item[:-1])
        best_target = candidates[0][-1]
        target_id = best_target.get("id")
        caption_id = caption.get("id")
        cap_links = cap_clf.get("linked_elements")
        if not isinstance(cap_links, list):
            cap_links = []
            cap_clf["linked_elements"] = cap_links
        if target_id not in cap_links:
            cap_links.append(target_id)

        target_clf = best_target.setdefault("classification", {})
        target_links = target_clf.get("linked_elements")
        if not isinstance(target_links, list):
            target_links = []
            target_clf["linked_elements"] = target_links
        if caption_id is not None and caption_id not in target_links:
            target_links.append(caption_id)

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

    # A single drawing can represent multiple independently detected tables.
    classified_elements = _expand_multi_table_elements(classified_elements)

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


def _canonicalize_table_element(element: Dict[str, Any]) -> None:
    """Expose the detected table bbox while preserving source geometry."""
    classification = element.get("classification", {})
    if classification.get("type") != "table":
        return
    canonical_bbox = _canonical_table_bbox(element)
    if canonical_bbox is None:
        return

    source_bbox = element.get("bbox")
    if source_bbox is not None:
        element["source_bbox"] = list(source_bbox[:4])
    element["bbox"] = canonical_bbox
    features = classification.get("features")
    if isinstance(features, dict) and "bbox" in features:
        features["bbox"] = list(canonical_bbox)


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