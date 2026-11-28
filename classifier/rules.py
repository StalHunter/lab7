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
    evidence = []
    score = 0.0
    
    if features.get("looks_like_page_number", False):
        evidence.append("Position in top/bottom margin")
        evidence.append("Short text with high digit ratio")
        score += 0.7
    
    text = features.get("text", "").strip()
    
    # EXCLUDE short numeric section labels like "7.1", "1.2.3" - these are headings
    import re
    if re.match(r'^\d+(\.\d+)*\.?\s*$', text) and len(text) < 20:
        # This is a section number, not a page number
        return None
    
    if text.isdigit():
        evidence.append("Text is pure digits")
        score += 0.2
    elif text.lower().startswith(("page", "стр", "p.")):
        evidence.append("Text contains page indicator")
        score += 0.3
    
    if score > 0:
        return ClassificationResult(
            type="page_number",
            method="heuristic",
            heuristic_score=min(score, 1.0),
            evidence=evidence,
            linked_elements=[]
        )
    return None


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
    score = 0.0
    
    if features.get("has_formula_pattern", False):
        evidence.append("Detected mathematical formula patterns")
        score += 0.5
    
    # Formulas often have mixed fonts or special characters
    if features.get("font_family_diversity", 1) > 2:
        evidence.append("Multiple font families (math symbols)")
        score += 0.2
    
    if features.get("special_char_ratio", 0) > 0.15:
        evidence.append("High ratio of special/math characters")
        score += 0.2
    
    if score >= 0.4:
        return ClassificationResult(
            type="formula",
            method="heuristic",
            heuristic_score=min(score, 1.0),
            evidence=evidence,
            linked_elements=[]
        )
    return None


def classify_heading(features: Dict[str, Any], element: Dict[str, Any], 
                     doc_profile=None) -> Optional[ClassificationResult]:
    """Classify as heading."""
    evidence = []
    score = 0.0
    
    # Check font size relative to body
    font_size_ratio = features.get("font_size_ratio", 1.0)
    if font_size_ratio > 1.3:
        evidence.append(f"Font significantly larger than body ({font_size_ratio:.2f}x)")
        score += 0.4
    elif font_size_ratio > 1.1:
        evidence.append(f"Font larger than body ({font_size_ratio:.2f}x)")
        score += 0.2
    
    # Bold is strong indicator
    if features.get("is_bold", False):
        evidence.append("Bold text")
        score += 0.3
    
    # Short text typical for headings
    text_length = features.get("text_length", 0)
    if text_length < 100:
        evidence.append("Short text appropriate for heading")
        score += 0.1
    elif text_length > 200:
        return None  # Too long for heading
    
    # Check for numbering pattern (e.g., "1. Introduction", "1.2.3 Section", "7.1")
    text = features.get("text", "").strip()
    import re
    if re.match(r'^\d+(\.\d+)*[\s\.]', text):
        evidence.append("Numbered heading pattern")
        score += 0.4  # Increased weight for numbered headings
    
    # Short numeric labels like "7.1", "1.2.3" are strong heading indicators
    if re.match(r'^\d+(\.\d+)*\.?\s*$', text) and text_length < 20:
        evidence.append("Short numeric section label")
        score += 0.5  # Very strong indicator
    
    # All caps or title case
    if features.get("is_all_caps", False):
        evidence.append("ALL CAPS style")
        score += 0.15
    elif features.get("is_title_case", False):
        evidence.append("Title Case style")
        score += 0.1
    
    # Position: headings often start near left margin or centered
    x0_norm = features.get("x0_norm", 0)
    x_center_norm = features.get("x_center_norm", 0.5)
    if x0_norm < 0.15 or (0.4 < x_center_norm < 0.6):
        evidence.append("Positioned at left margin or center")
        score += 0.1
    
    if score >= 0.5:
        return ClassificationResult(
            type="heading",
            method="heuristic",
            heuristic_score=min(score, 1.0),
            evidence=evidence,
            linked_elements=[]
        )
    return None


def classify_table(features: Dict[str, Any], element: Dict[str, Any], 
                   page_elements: List[Dict[str, Any]]) -> Optional[ClassificationResult]:
    """Classify as table using geometry-based detection with grid coherence."""
    evidence = []
    score = 0.0
    
    # Source-based detection (from pdfplumber or pymupdf table extraction)
    source = element.get("source", "")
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
        # Check for rectangular grid structure in drawings
        rect_count = element.get("_rect_count", 0)
        line_count = element.get("_line_count", 0)
        line_intersections = element.get("_line_intersections", 0)
        grid_coherence = element.get("_grid_coherence", 0.0)
        
        # Strong table: grid formed by lines (horizontal + vertical) with good coherence
        if line_count >= 4 and line_intersections >= 4 and grid_coherence > 0.5:
            evidence.append(f"Drawing forms line grid: {line_count} lines, {line_intersections} intersections, coherence {grid_coherence:.2f}")
            score += 0.6
        # Moderate table: some rectangular structures
        elif rect_count >= 2 and grid_coherence > 0.3:
            evidence.append(f"Drawing has rectangular grid structures: {rect_count} rects, coherence {grid_coherence:.2f}")
            score += 0.3
        # Weak table: basic rectangular structures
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
    """Default classification for text blocks."""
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
            result = rule_func(features, element, doc_profile)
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