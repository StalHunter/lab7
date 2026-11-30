"""Classification rules for layout elements"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import sys
import os

# Add packages to path
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)


@dataclass
class ClassificationResult:
    """Result of classification."""
    type: str
    method: str
    heuristic_score: float
    evidence: List[str]
    linked_elements: List[int]


def classify_page_number(features: Dict[str, Any], element: Dict[str, Any]) -> Optional[ClassificationResult]:
    """Classify as page_number."""
    text = features.get("text", "").strip()
    import re
    if not text or re.fullmatch(r'\d+(?:\.\d+)+\.?', text):
        return None

    explicit_page_number = re.fullmatch(
        r'(?:page|страница|стр\.?|p\.)\s*#?\s*\d{1,4}',
        text,
        re.IGNORECASE,
    )
    if not text.isdigit() and explicit_page_number is None:
        return None
    if not features.get("looks_like_page_number", False):
        return None

    width_ratio = features.get("bbox_width_ratio")
    height_ratio = features.get("bbox_height_ratio")
    if width_ratio is None or height_ratio is None:
        return None
    if width_ratio > 0.15 or height_ratio > 0.04:
        return None

    evidence = ["Position in top/bottom margin", "Compact bbox with page-number text"]
    if text.isdigit():
        evidence.append("Text is pure digits")
    else:
        evidence.append("Text contains an explicit page indicator")
    return ClassificationResult(
        type="page_number",
        method="heuristic",
        heuristic_score=0.9,
        evidence=evidence,
        linked_elements=[]
    )


def classify_running_header(features: Dict[str, Any], element: Dict[str, Any], 
                            page_elements: List[Dict[str, Any]]) -> Optional[ClassificationResult]:
    """Classify as running_header - more conservative, requires consistent patterns."""
    evidence = []
    score = 0.0
    
    # Must be in margin area
    if not features.get("looks_like_running_header", False):
        return None
    
    text = features.get("text", "").strip().lower()
    
    # EXPLICITLY EXCLUDE table and figure caption patterns - more robust check
    import re
    # Match keyword followed by whitespace, end of string, or digit (for numbered captions)
    caption_start_patterns = [
        r'^table(\s|\d|$)', r'^таблица(\s|\d|$)', r'^tab\.', r'^продолжение таблицы', r'^continuation of table',
        r'^figure(\s|\d|$)', r'^fig\.', r'^рисунок(\s|\d|$)', r'^рис\.', r'^image(\s|\d|$)', r'^img\.'
    ]
    for pattern in caption_start_patterns:
        if re.match(pattern, text):
            evidence.append(f"Excluded: matches caption start pattern '{pattern}'")
            return None
    
    # Also exclude text that looks like "Table 9 – Example 2" pattern
    if re.search(r'(table|таблица|figure|рисунок)\s*\d+', text):
        evidence.append("Excluded: matches numbered caption pattern")
        return None
    
    evidence.append("Position in top/bottom margin")
    score += 0.4
    
    # Running headers are typically short
    if len(text) < 60 and len(text) > 3:
        evidence.append("Short text appropriate for header")
        score += 0.1
    else:
        # Too long for running header
        return None
    
    # Running headers typically have consistent formatting - NOT body text style
    # They're often smaller or italic, not same as body
    if features.get("is_smaller_than_body", False):
        evidence.append("Font smaller than body text")
        score += 0.2
    elif features.get("is_italic", False) and not features.get("is_bold", False):
        evidence.append("Italic style (common for running headers)")
        score += 0.15
    elif features.get("font_size_ratio", 1.0) < 0.9:
        evidence.append("Font size notably smaller than body")
        score += 0.1
    else:
        # If it looks exactly like body text (same size, not bold, not italic), 
        # it's probably body text, not a running header
        if (not features.get("is_bold", False) and 
            not features.get("is_italic", False) and
            abs(features.get("font_size_ratio", 1.0) - 1.0) < 0.1):
            evidence.append("Formatting matches body text - unlikely running header")
            score -= 0.5  # Penalize
    
    # Check for recurring pattern: same text appearing on multiple pages
    # This would need cross-page analysis; for now we require other strong signals
    if score < 0.4:
        return None
    
    return ClassificationResult(
        type="running_header",
        method="heuristic",
        heuristic_score=min(score, 1.0),
        evidence=evidence,
        linked_elements=[]
    )


def classify_table_caption(features: Dict[str, Any], element: Dict[str, Any], 
                           page_elements: List[Dict[str, Any]]) -> Optional[ClassificationResult]:
    """Classify as table_caption."""
    evidence = []
    score = 0.0
    
    text = features.get("text", "").strip()
    text_lower = text.lower()
    
    # Must look like a TABLE caption (starts with Table keyword + number)
    import re
    caption_patterns = [
        r'^(table|таблица)\s*\d+',
        r'^(tab\.)\s*\d+',
    ]
    
    matched = False
    for pattern in caption_patterns:
        if re.match(pattern, text_lower):
            evidence.append(f"Matches table caption pattern: '{pattern}'")
            matched = True
            score += 0.5
            break

    if not matched and re.match(
        r'^(figure|рисунок|fig\.|рис\.|image|img\.)\s*\d+\b.*\b(tables?|таблиц\w*)\b',
        text_lower,
    ):
        associated_raster_table = any(
            other.get("source") == "pymupdf_image"
            and other.get("_raster_table_candidate", {}).get("status")
            == "probable_raster_table"
            and element.get("id")
            in other.get("_raster_table_candidate", {}).get("caption_ids", [])
            for other in page_elements
        )
        if associated_raster_table:
            evidence.append("Figure-style caption explicitly describes an associated raster table")
            matched = True
            score += 0.5
    
    if not matched:
        # Check for continuation patterns like "Продолжение таблицы 9"
        if re.search(r'(продолжение таблицы|continuation of table)\s*\d*', text_lower):
            evidence.append("Matches continuation of table pattern")
            matched = True
            score += 0.5
    
    if not matched:
        return None
    
    # Caption is typically near a table/figure
    # Check vertical proximity to table/figure elements using HEURISTIC detection
    # (since classification is sequential and table/figure may not be classified yet)
    element_bbox = element.get("bbox", [0, 0, 0, 0])
    element_y_center = (element_bbox[1] + element_bbox[3]) / 2
    
    # Look for table-like or figure-like elements on same page
    for other in page_elements:
        if other.get("id") == element.get("id"):
            continue
            
        # Heuristic: check if other element has table-like features
        other_source = other.get("source", "")
        other_bbox = other.get("bbox", [0, 0, 0, 0])
        other_y_center = (other_bbox[1] + other_bbox[3]) / 2
        vertical_dist = abs(element_y_center - other_y_center)
        
        # Skip if too far
        if vertical_dist > 100:
            continue
        
        # Check for table-like elements
        is_table_like = False
        if "table" in other_source.lower():
            is_table_like = True
            evidence.append(f"Near table source element (vertical distance: {vertical_dist:.1f})")
        elif other_source == "pymupdf_drawing":
            # Check for grid-like drawing structures
            rect_count = other.get("_rect_count", 0)
            line_intersections = other.get("_line_intersections", 0)
            grid_coherence = other.get("_grid_coherence", 0.0)
            if rect_count >= 4 and line_intersections >= 4 and grid_coherence > 0.4:
                is_table_like = True
                evidence.append(f"Near table-like drawing grid (vertical distance: {vertical_dist:.1f})")
            elif rect_count >= 2 and grid_coherence > 0.3:
                is_table_like = True
                evidence.append(f"Near drawing with rectangular structures (vertical distance: {vertical_dist:.1f})")
        
        if is_table_like:
            score += 0.3
            break
    
    # Caption often above table
    if score > 0:
        return ClassificationResult(
            type="table_caption",
            method="heuristic",
            heuristic_score=min(score, 1.0),
            evidence=evidence,
            linked_elements=[]
        )
    return None


def classify_figure_caption(features: Dict[str, Any], element: Dict[str, Any],
                            page_elements: List[Dict[str, Any]]) -> Optional[ClassificationResult]:
    """Classify as figure_caption."""
    evidence = []
    score = 0.0
    
    text = features.get("text", "").strip()
    text_lower = text.lower()
    
    import re
    figure_caption_patterns = [
        r'^(figure|рисунок|fig\.|рис\.)\s*\d+',
        r'^(image|img\.)\s*\d+',
    ]
    
    matched = False
    for pattern in figure_caption_patterns:
        if re.match(pattern, text_lower):
            evidence.append(f"Matches figure caption pattern: '{pattern}'")
            matched = True
            score += 0.5
            break
    
    if not matched:
        return None
    
    # Check proximity to figure elements using HEURISTIC detection
    # (since classification is sequential and figure may not be classified yet)
    element_bbox = element.get("bbox", [0, 0, 0, 0])
    element_y_center = (element_bbox[1] + element_bbox[3]) / 2
    
    for other in page_elements:
        if other.get("id") == element.get("id"):
            continue
            
        # Heuristic: check if other element has figure-like features
        other_source = other.get("source", "")
        other_bbox = other.get("bbox", [0, 0, 0, 0])
        other_y_center = (other_bbox[1] + other_bbox[3]) / 2
        vertical_dist = abs(element_y_center - other_y_center)
        
        # Skip if too far
        if vertical_dist > 100:
            continue
        
        # Check for figure-like elements
        is_figure_like = False
        if other_source == "pymupdf_image":
            is_figure_like = True
            evidence.append(f"Near image element (vertical distance: {vertical_dist:.1f})")
        elif other_source == "pymupdf_drawing":
            # Check for drawing that's not table-like (fewer rects, more organic shapes)
            rect_count = other.get("_rect_count", 0)
            grid_coherence = other.get("_grid_coherence", 0.0)
            # Figure drawings: some rects but low grid coherence, or organic shapes
            if rect_count > 0 and grid_coherence < 0.4:
                is_figure_like = True
                evidence.append(f"Near vector drawing/figure (vertical distance: {vertical_dist:.1f})")
            elif rect_count == 0:
                # Pure drawing/vector art
                is_figure_like = True
                evidence.append(f"Near vector drawing (vertical distance: {vertical_dist:.1f})")
        
        if is_figure_like:
            score += 0.3
            break
    
    if score > 0:
        return ClassificationResult(
            type="figure_caption",
            method="heuristic",
            heuristic_score=min(score, 1.0),
            evidence=evidence,
            linked_elements=[]
        )
    return None


def classify_code(features: Dict[str, Any], element: Dict[str, Any]) -> Optional[ClassificationResult]:
    """Classify as code block."""
    evidence = []
    score = 0.0
    
    if features.get("has_code_pattern", False):
        evidence.append("Detected code-like patterns (indentation, keywords, brackets)")
        score += 0.4
    
    if features.get("is_monospaced", False):
        evidence.append("Monospaced font")
        score += 0.3
    
    if features.get("font_size_variance", 0) > 0:
        evidence.append("Variable font sizes (common in syntax highlighted code)")
        score += 0.1
    
    if score >= 0.4:
        return ClassificationResult(
            type="code",
            method="heuristic",
            heuristic_score=min(score, 1.0),
            evidence=evidence,
            linked_elements=[]
        )
    return None


def classify_formula(features: Dict[str, Any], element: Dict[str, Any]) -> Optional[ClassificationResult]:
    """Classify as formula/equation."""
    evidence = []
    has_explicit_notation = features.get("has_formula_pattern", False)
    has_grouped_math_fonts = (
        len(element.get("source_fragments", [])) > 1
        and features.get("font_family_diversity", 1) > 2
        and features.get("special_char_ratio", 0) > 0.15
    )

    if has_explicit_notation:
        evidence.append("Detected explicit mathematical notation")
    elif has_grouped_math_fonts:
        evidence.append("Grouped fragments combine diverse math fonts and symbols")
    else:
        return None

    return ClassificationResult(
        type="formula",
        method="heuristic",
        heuristic_score=0.7,
        evidence=evidence,
        linked_elements=[]
    )


def classify_heading(features: Dict[str, Any], element: Dict[str, Any],
                     doc_profile=None, page_elements: Optional[List[Dict[str, Any]]] = None
                     ) -> Optional[ClassificationResult]:
    """Classify a heading conservatively and assign one of three levels.

    Numbering is the strongest level signal, while unnumbered headings require
    corroborating typography and layout evidence.  Ambiguous text falls
    through to the normal text classifier instead of receiving an invented
    heading level.
    """
    import re

    text = (features.get("text") or element.get("text") or "").strip()
    text_length = len(text)
    if not text or text_length > 200:
        return None

    # A heading is suppressed only when its complete text bbox is inside an
    # actual detected table region.  Merely being near a table, or crossing a
    # table boundary, is not sufficient to reject the heading.
    bbox = element.get("bbox", [0, 0, 0, 0])
    if len(bbox) >= 4:
        ex0, ey0, ex1, ey1 = bbox[:4]
        for page_element in [*(page_elements or []), element]:
            for region in page_element.get("_table_regions", []) or []:
                region_bbox = region.get("bbox") if isinstance(region, dict) else region
                if not region_bbox or len(region_bbox) < 4:
                    continue
                rx0, ry0, rx1, ry1 = region_bbox[:4]
                if ex0 >= rx0 and ey0 >= ry0 and ex1 <= rx1 and ey1 <= ry1:
                    return None

    evidence = []
    score = 0.0
    ratio = float(features.get("font_size_ratio", 1.0) or 1.0)
    percentile = float(features.get("size_percentile", 0.5) or 0.5)
    is_bold = bool(features.get("is_bold", False))

    if ratio >= 1.3:
        evidence.append(f"Font larger than body ({ratio:.2f}x)")
        score += 0.3
    elif ratio >= 1.1:
        evidence.append(f"Font slightly larger than body ({ratio:.2f}x)")
        score += 0.15
    if percentile >= 0.8:
        evidence.append("High document font-size percentile")
        score += 0.15
    if is_bold:
        evidence.append("Bold text")
        score += 0.25
    if text_length <= 100:
        evidence.append("Short text appropriate for heading")
        score += 0.1
    if features.get("is_all_caps", False):
        evidence.append("ALL CAPS style")
        score += 0.1
    elif features.get("is_title_case", False):
        evidence.append("Title Case style")
        score += 0.08

    x0_norm = features.get("x0_norm", 0)
    x_center_norm = features.get("x_center_norm", 0.5)
    if x0_norm < 0.15 or 0.4 < x_center_norm < 0.6:
        evidence.append("Positioned at left margin or center")
        score += 0.08

    # A generous vertical gap around a short text block is useful evidence,
    # but never sufficient on its own.
    bbox = element.get("bbox", [0, 0, 0, 0])
    own_height = max(1.0, bbox[3] - bbox[1])
    if page_elements:
        neighboring = [other for other in page_elements
                       if other is not element and other.get("source") == "pymupdf_text"]
        before = [bbox[1] - other.get("bbox", [0, 0, 0, 0])[3]
                  for other in neighboring if other.get("bbox", [0, 0, 0, 0])[3] <= bbox[1]]
        after = [other.get("bbox", [0, 0, 0, 0])[1] - bbox[3]
                 for other in neighboring if other.get("bbox", [0, 0, 0, 0])[1] >= bbox[3]]
        if (before and max(0.0, min(before)) > own_height * 0.8) or \
                (after and max(0.0, min(after)) > own_height * 0.8):
            evidence.append("Spacing separates block from surrounding text")
            score += 0.12

    numbering = re.match(r"^(\d+(?:\.\d+)*)(?:[.)]|\s+)", text)
    standalone_number = re.match(r"^\d+(?:\.\d+)*\.?$", text)
    if numbering or standalone_number:
        year_token = text.rstrip(".")
        if (standalone_number and re.fullmatch(r"\d{4}\.?", text) and
                1000 <= int(year_token) <= 2999 and
                not (is_bold or ratio >= 1.1 or percentile >= 0.8)):
            return None
        token = (numbering.group(1) if numbering else standalone_number.group(0)).rstrip(".")
        depth = len(token.split("."))
        # A sequence of several independent numbers is usually a chart axis,
        # legend, or extracted decorative label rather than a section heading.
        if numbering and len(re.findall(r"\d+", text)) > depth:
            return None
        evidence.append(f"Numbered heading pattern (depth {depth})")
        score += 0.35
        if standalone_number:
            score += 0.15
        if score < 0.55:
            return None
        level = min(depth, 3)
    else:
        # Unnumbered levels require more than size alone.
        if score < 0.55 or not (is_bold or features.get("is_all_caps", False)
                                or features.get("is_title_case", False)):
            return None
        if (ratio >= 1.6 or percentile >= 0.9) and is_bold:
            level = 1
        elif ratio >= 1.3 and (is_bold or features.get("is_all_caps", False)):
            level = 2
        elif ratio >= 1.1 and (is_bold or features.get("is_title_case", False)):
            level = 3
        else:
            return None

    return ClassificationResult(
        type=f"heading_{level}",
        method="heuristic",
        heuristic_score=min(score, 1.0),
        evidence=evidence,
        linked_elements=[]
    )


def classify_table(features: Dict[str, Any], element: Dict[str, Any], 
                   page_elements: List[Dict[str, Any]]) -> Optional[ClassificationResult]:
    """Classify as table using geometry-based detection with grid coherence."""
    evidence = []
    score = 0.0
    
    # Source-based detection (from pdfplumber or pymupdf table extraction)
    source = element.get("source", "")
    raster_candidate = element.get("_raster_table_candidate") or {}
    if (source == "pymupdf_image" and
            raster_candidate.get("status") == "probable_raster_table"):
        evidence.append("Image has a probable raster-table candidate")
        evidence.extend(raster_candidate.get("evidence") or [])
        return ClassificationResult(
            type="table",
            method="heuristic",
            heuristic_score=0.85,
            evidence=evidence,
            linked_elements=[]
        )

    if "table" in source.lower():
        evidence.append(f"Source indicates table: {source}")
        score += 0.8
    
    # Geometry-based detection using PyMuPDF's table finder
    # Check if element overlaps with detected table regions
    table_regions = element.get("_table_regions", [])
    if table_regions:
        # Element overlaps with a detected table region
        evidence.append(f"Overlaps with {len(table_regions)} detected table region(s)")
        score += 0.6
        
        # Check grid coherence - how well element aligns with table grid
        grid_coherence = element.get("_grid_coherence", 0.0)
        if grid_coherence > 0.7:
            evidence.append(f"High grid coherence: {grid_coherence:.2f}")
            score += 0.3
        elif grid_coherence > 0.4:
            evidence.append(f"Moderate grid coherence: {grid_coherence:.2f}")
            score += 0.15
    
    # Drawing-based: check for table-like line structures
    if element.get("source") == "pymupdf_drawing":
        # Geometry is extracted into features; do not require a duplicated copy
        # on the raw layout element.  The element fallback preserves compatibility
        # with callers that provide precomputed metadata.
        rect_count = features.get("_rect_count", element.get("_rect_count", 0))
        line_count = features.get("_line_count", element.get("_line_count", 0))
        line_intersections = features.get("_line_intersections",
                                          element.get("_line_intersections", 0))
        grid_coherence = features.get("_grid_coherence",
                                      element.get("_grid_coherence", 0.0))

        # Require a real, coherent grid.  This rejects isolated chart axes and
        # decorative segments which have few or no finite crossings.
        if line_count >= 4 and line_intersections >= 4 and grid_coherence > 0.5:
            evidence.append(f"Drawing forms line grid: {line_count} lines, {line_intersections} intersections, coherence {grid_coherence:.2f}")
            score += 0.6
        elif rect_count >= 2 and grid_coherence > 0.3:
            evidence.append(f"Drawing has rectangular grid structures: {rect_count} rects, coherence {grid_coherence:.2f}")
            score += 0.3
        elif rect_count >= 2:
            evidence.append(f"Drawing cluster has rectangular structures: {rect_count} rects")
            score += 0.2
    
    # Text-based: look for tabular patterns in text
    text = features.get("text", "")
    if text and features.get("font_family_diversity", 1) <= 2:
        lines = text.split('\n')
        if len(lines) > 2:
            # Check for consistent column alignment (multiple spaces or tabs)
            alignment_score = _check_column_alignment(lines)
            if alignment_score > 0.6:
                evidence.append(f"Text shows column alignment (score: {alignment_score:.2f})")
                score += 0.3
            elif alignment_score > 0.3:
                evidence.append(f"Text shows weak column alignment (score: {alignment_score:.2f})"
                               )
                score += 0.1
    
    if score >= 0.5:
        return ClassificationResult(
            type="table",
            method="heuristic",
            heuristic_score=min(score, 1.0),
            evidence=evidence,
            linked_elements=[]
        )
    return None


def _check_column_alignment(lines: List[str]) -> float:
    """Check if text lines have consistent column alignment."""
    if len(lines) < 3:
        return 0.0
    
    # Find positions of significant whitespace gaps (potential column separators)
    gap_positions = []
    for line in lines:
        # Find runs of 2+ spaces
        import re
        for match in re.finditer(r' {2,}', line):
            gap_positions.append(match.start())
    
    if len(gap_positions) < 2:
        return 0.0
    
    # Check if gaps align across lines (within tolerance)
    tolerance = 5
    aligned_groups = []
    for pos in gap_positions:
        matched = False
        for group in aligned_groups:
            if abs(pos - group[0]) <= tolerance:
                group.append(pos)
                matched = True
                break
        if not matched:
            aligned_groups.append([pos])
    
    # Score based on how many lines share the same column positions
    max_group_size = max(len(g) for g in aligned_groups)
    return min(max_group_size / len(lines), 1.0)


def classify_figure(features: Dict[str, Any], element: Dict[str, Any], page_elements: Optional[List[Dict[str, Any]]] = None) -> Optional[ClassificationResult]:
    """Classify as figure/image."""
    evidence = []
    score = 0.0
    
    source = element.get("source", "")
    if source == "pymupdf_image":
        evidence.append("Extracted as image from PDF")
        score += 0.9
    elif source == "pymupdf_drawing":
        # Could be vector figure
        evidence.append("Vector drawing element")
        score += 0.3
    
    if score >= 0.5:
        return ClassificationResult(
            type="figure",
            method="heuristic",
            heuristic_score=min(score, 1.0),
            evidence=evidence,
            linked_elements=[]
        )
    return None


def classify_text(features: Dict[str, Any], element: Dict[str, Any]) -> Optional[ClassificationResult]:
    """Default classification for non-empty extracted text blocks only."""
    if element.get("source") != "pymupdf_text" or not features.get("text", "").strip():
        return None
    return ClassificationResult(
        type="text",
        method="default",
        heuristic_score=0.5,
        evidence=["Default text block classification"],
        linked_elements=[]
    )


# Classification priority order (high to low)
CLASSIFICATION_RULES = [
    ("page_number", classify_page_number),
    ("running_header", classify_running_header),
    ("table_caption", classify_table_caption),
    ("figure_caption", classify_figure_caption),
    ("table", classify_table),
    ("figure", classify_figure),
    ("heading", classify_heading),
    ("code", classify_code),
    ("formula", classify_formula),
    ("text", classify_text),
]


def apply_classification_rules(features: Dict[str, Any], element: Dict[str, Any], 
                               page_elements: List[Dict[str, Any]],
                               doc_profile=None) -> ClassificationResult:
    """Apply classification rules in priority order."""
    
    for rule_name, rule_func in CLASSIFICATION_RULES:
        if rule_name == "table_caption" or rule_name == "figure_caption" or rule_name == "running_header":
            result = rule_func(features, element, page_elements)
        elif rule_name == "heading":
            result = rule_func(features, element, doc_profile, page_elements)
        elif rule_name == "table" or rule_name == "figure":
            result = rule_func(features, element, page_elements)
        else:
            result = rule_func(features, element)
        
        if result:
            return result
    
    # Fallback
    return ClassificationResult(
        type="unknown",
        method="fallback",
        heuristic_score=0.0,
        evidence=["No rule matched"],
        linked_elements=[]
    )