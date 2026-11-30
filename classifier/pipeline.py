"""Main classification pipeline"""

from typing import Dict, List, Any, Optional
import copy
import math
import sys
import os

# Add packages to path
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

from .profile import build_document_profile, DocumentProfile
from .features import extract_all_features
from .rules import apply_classification_rules, ClassificationResult


def _stable_id_key(value: Any) -> tuple:
    """Return a total-order key for heterogeneous element IDs."""
    if value is None:
        return (0, "")
    if isinstance(value, bool):
        return (1, str(value))
    if isinstance(value, (int, float)):
        return (2, repr(value))
    return (3, str(value))


def _normalize_page_bbox(bbox: Any, page_width: float, page_height: float) -> Optional[List[float]]:
    """Normalize, clip, and validate a page-local bbox."""
    if not bbox or len(bbox) < 4:
        return None
    try:
        values = [float(value) for value in bbox[:4]]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    x0, x1 = sorted((values[0], values[2]))
    y0, y1 = sorted((values[1], values[3]))
    x0, x1 = max(0.0, min(page_width, x0)), max(0.0, min(page_width, x1))
    y0, y1 = max(0.0, min(page_height, y0)), max(0.0, min(page_height, y1))
    if x1 - x0 <= 0.01 or y1 - y0 <= 0.01:
        return None
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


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
        bbox = _normalize_page_bbox(table.bbox, page_width, page_height)
        if bbox is None:
            continue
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
            candidates.sort(key=lambda item: (item[0], item[1], _stable_id_key(item[2].get("id"))))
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


def _mark_raster_table_candidates(elements: List[Dict[str, Any]],
                                  table_regions: Optional[List[Dict[str, Any]]] = None) -> None:
    """Attach conservative raster evidence without changing classification.type."""
    import re

    table_re = re.compile(r"^(?:table|таблица|tab\.)\s*\d+|^(?:продолжение таблицы|continuation of table)\s*\d*", re.I)
    figure_re = re.compile(r"^(?:figure|рисунок|fig\.|рис\.|image|img\.)\s*\d+", re.I)
    figure_table_re = re.compile(
        r"^(?:figure|рисунок|fig\.|рис\.|image|img\.)\s*\d+\b.*\b(?:tables?|таблиц\w*)\b",
        re.I,
    )
    table_reference_re = re.compile(
        r"\b(?:figure|рисунок|fig\.|рис\.)\s*\d+\b.*\b(?:tables?|таблиц\w*)\b",
        re.I,
    )
    table_captions = [e for e in elements if e.get("source") == "pymupdf_text" and
                      (table_re.search((e.get("text") or "").strip()) or
                       figure_table_re.search((e.get("text") or "").strip()))]
    table_references = [
        e for e in elements
        if e.get("source") == "pymupdf_text"
        and e not in table_captions
        and table_reference_re.search((e.get("text") or "").strip())
    ]
    figure_captions = [e for e in elements if e.get("source") == "pymupdf_text" and
                       figure_re.search((e.get("text") or "").strip()) and
                       not figure_table_re.search((e.get("text") or "").strip())]
    images = [e for e in elements if e.get("source") == "pymupdf_image"]

    def bbox(e):
        return e.get("bbox", [0, 0, 0, 0])

    def pair_score(caption, image):
        cb, ib = bbox(caption), bbox(image)
        overlap = max(0.0, min(cb[2], ib[2]) - max(cb[0], ib[0]))
        gap = max(cb[0] - ib[2], ib[0] - cb[2], 0.0)
        below_gap = ib[1] - cb[3]
        alignment = abs((cb[0] + cb[2]) / 2 - (ib[0] + ib[2]) / 2)
        # Captions are conventionally above their target.  A small tolerance
        # handles touching boxes, but broad nearest-neighbour matches are gone.
        if below_gap < -6 or below_gap > MAX_CAPTION_VERTICAL_DISTANCE:
            return None
        if overlap <= 0 and gap > 32:
            return None
        if overlap <= 0 and alignment > 90:
            return None
        overlap_ratio = overlap / max(1.0, min(cb[2] - cb[0], ib[2] - ib[0]))
        return (0 if overlap > 0 else 1, round(below_gap, 3), round(gap, 3),
                round(alignment, 3), -round(overlap_ratio, 3))

    # Deterministic one-to-one assignment prevents a broad caption from being
    # attached to several unrelated images.  A continuation caption can still
    # be matched to its own placement.
    pairs = []
    for caption in table_captions:
        for image in images:
            score = pair_score(caption, image)
            if score is not None:
                pairs.append((score, caption.get("id"), image.get("id"), caption, image))
    pairs.sort(key=lambda item: (item[0], _stable_id_key(item[1]), _stable_id_key(item[2])))
    assigned_captions, assigned_images, selected = set(), set(), {}
    for _, caption_id, image_id, caption, image in pairs:
        if caption_id in assigned_captions or image_id in assigned_images:
            continue
        assigned_captions.add(caption_id)
        assigned_images.add(image_id)
        selected[image_id] = caption

    reference_pairs = []
    for reference in table_references:
        for image in images:
            score = pair_score(reference, image)
            if score is not None:
                reference_pairs.append(
                    (score, reference.get("id"), image.get("id"), reference, image)
                )
    reference_pairs.sort(
        key=lambda item: (item[0], _stable_id_key(item[1]), _stable_id_key(item[2]))
    )
    assigned_references, referenced_images, selected_references = set(), set(), {}
    for _, reference_id, image_id, reference, _ in reference_pairs:
        if reference_id in assigned_references or image_id in referenced_images:
            continue
        assigned_references.add(reference_id)
        referenced_images.add(image_id)
        selected_references[image_id] = reference

    figure_matches = {}
    for caption in figure_captions:
        candidates = []
        for image in images:
            cb, ib = bbox(caption), bbox(image)
            overlap = max(0.0, min(cb[2], ib[2]) - max(cb[0], ib[0]))
            gap = max(cb[0] - ib[2], ib[0] - cb[2], 0.0)
            vertical_gap = max(ib[1] - cb[3], cb[1] - ib[3], 0.0)
            alignment = abs((cb[0] + cb[2]) / 2 - (ib[0] + ib[2]) / 2)
            if vertical_gap <= 100 and (overlap > 0 or (gap <= 32 and alignment <= 90)):
                candidates.append(((0 if overlap > 0 else 1, vertical_gap, gap, alignment), image))
        if candidates:
            candidates.sort(key=lambda item: (item[0], _stable_id_key(item[1].get("id"))))
            image_id = candidates[0][1].get("id")
            figure_matches.setdefault(image_id, []).append(caption)

    vector_regions = table_regions or []
    for image in images:
        image_id = image.get("id")
        metadata = image.get("image_metadata") or {}
        analysis = image.get("raster_geometry") or {}
        metadata_available = metadata.get("status") == "available"
        analysis_available = analysis.get("status") == "available"
        candidate = {
            "status": "pending_image_processing" if not (metadata_available and analysis_available) else "ambiguous_image",
            "caption_ids": [],
            "image_metadata": metadata,
            "geometric_features": analysis,
            "evidence": [],
            "analysis_method": analysis.get("version", "raster-geometry-v1"),
        }
        caption = selected.get(image_id)
        table_reference = selected_references.get(image_id)
        competing_figures = figure_matches.get(image_id, [])
        if caption is not None:
            candidate["caption_ids"] = [caption.get("id")]
            candidate["evidence"].append("table_caption_above_with_horizontal_alignment")
        if table_reference is not None:
            candidate["description_ids"] = [table_reference.get("id")]
            candidate["evidence"].append("nearby_text_references_figure_as_table")
        if competing_figures:
            candidate["caption_ids"].extend(c.get("id") for c in competing_figures)
            candidate["evidence"].append("figure_caption_association")
        conflicting_caption_types = caption is not None and bool(competing_figures)
        if conflicting_caption_types:
            candidate["status"] = "ambiguous_image"
            candidate["evidence"].append("conflicting_caption_types")
        elif competing_figures:
            # A figure caption is explicit ordinary-figure evidence.  It wins
            # over generic line/rectangle counts, which are common in diagrams.
            candidate["status"] = "ordinary_figure"
        if not (metadata_available and analysis_available):
            candidate["status"] = "pending_image_processing"
            candidate["evidence"].append("pixel_analysis_unavailable")
        elif conflicting_caption_types:
            pass
        elif (caption is not None or table_reference is not None) and analysis.get("strong_grid_evidence"):
            # A nearby vector table is a conflict, not evidence for the image.
            image_bbox = bbox(image)
            conflict = any(_bbox_intersection_area(image_bbox, region.get("bbox", region) if isinstance(region, dict) else region) > 0
                           for region in vector_regions)
            if conflict:
                candidate["status"] = "ambiguous_image"
                candidate["evidence"].append("overlaps_vector_table_region")
            else:
                candidate["status"] = "probable_raster_table"
                candidate["evidence"].append("repeated_rows_and_columns_with_coherent_grid")
        elif analysis.get("diagonal_signal") and caption is None and table_reference is None:
            candidate["status"] = "ordinary_figure"
            candidate["evidence"].append("diagonal_structure")
        elif caption is not None or table_reference is not None:
            candidate["evidence"].append("caption_associated_but_geometry_insufficient")
        image["_raster_table_candidate"] = candidate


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

        candidates.sort(key=lambda item: item[:6] + (_stable_id_key(item[6]),))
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

    normalized_elements = []
    for element in page_elements:
        bbox = _normalize_page_bbox(element.get("bbox"), page_width, page_height)
        if bbox is None:
            continue
        if element.get("source") == "pymupdf_text" and not (element.get("text") or "").strip():
            continue
        normalized = element.copy()
        normalized["bbox"] = bbox
        normalized_elements.append(normalized)
    page_elements = normalized_elements
    
    # Detect tables on the explicitly supplied current page. Never infer the
    # page from layout elements: LayoutExtractor elements are page-local.
    table_regions = []
    current_page = page
    if current_page is None and doc is not None and page_index is not None:
        current_page = doc[page_index]
    if current_page is not None:
        table_regions = _detect_table_regions(current_page, page_width, page_height)
        _assign_table_regions(page_elements, table_regions)
    _mark_raster_table_candidates(page_elements, table_regions=table_regions)
    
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