"""Feature extraction for layout classification"""

from typing import Dict, List, Any, Optional
import re
import sys
import os

# Add packages to path
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)


def extract_text_features(element: Dict[str, Any], page_width: float, page_height: float, 
                          doc_profile=None) -> Dict[str, Any]:
    """Extract features from a text element for classification."""
    features = {}
    
    # Basic geometry
    bbox = element.get("bbox", [0, 0, 0, 0])
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    height = y1 - y0
    
    features["bbox"] = bbox
    features["width"] = width
    features["height"] = height
    features["bbox_width_ratio"] = width / page_width if page_width > 0 else 0
    features["bbox_height_ratio"] = height / page_height if page_height > 0 else 0
    features["area"] = width * height
    features["aspect_ratio"] = width / max(1, height)
    
    # Position features (normalized)
    features["x_center_norm"] = (x0 + x1) / (2 * page_width)
    features["y_center_norm"] = (y0 + y1) / (2 * page_height)
    features["x0_norm"] = x0 / page_width
    features["y0_norm"] = y0 / page_height
    features["x1_norm"] = x1 / page_width
    features["y1_norm"] = y1 / page_height
    
    # Text content
    text = element.get("text", "") or ""
    features["text"] = text
    features["text_length"] = len(text)
    features["word_count"] = len(text.split())
    features["char_density"] = len(text) / max(1, width * height / 1000)
    
    # Font features
    fonts = element.get("fonts", [])
    if not fonts and element.get("font"):
        font = element["font"]
        if isinstance(font, list):
            fonts = font
        else:
            fonts = [font]
    
    features["font_count"] = len(fonts)
    
    if fonts:
        primary_font = fonts[0]
        features["primary_font_name"] = primary_font.get("name", "")
        features["primary_font_size"] = primary_font.get("size", 0)
        features["primary_font_flags"] = primary_font.get("flags", 0)
        
        # Font style flags (PyMuPDF constants)
        flags = primary_font.get("flags", 0)
        features["is_bold"] = bool(flags & 0x10)      # 16
        features["is_italic"] = bool(flags & 0x02)    # 2
        features["is_monospaced"] = bool(flags & 0x08) # 8
        features["is_serif"] = bool(flags & 0x04)     # 4
        features["is_superscript"] = bool(flags & 0x01) # 1
        
        # Font size relative to body
        if doc_profile and doc_profile.get_body_size():
            body_size = doc_profile.get_body_size()
            features["font_size_ratio"] = primary_font.get("size", 0) / body_size
            features["is_larger_than_body"] = doc_profile.is_larger_than_body(primary_font.get("size", 0))
            features["is_smaller_than_body"] = doc_profile.is_smaller_than_body(primary_font.get("size", 0))
            features["size_percentile"] = doc_profile.get_size_rank(primary_font.get("size", 0))
        else:
            features["font_size_ratio"] = 1.0
            features["is_larger_than_body"] = False
            features["is_smaller_than_body"] = False
            features["size_percentile"] = 0.5
        
        # Font diversity
        unique_families = set(f.get("name", "").split("-")[0] for f in fonts)
        features["font_family_diversity"] = len(unique_families)
        features["font_size_variance"] = _compute_font_size_variance(fonts)
    else:
        features["primary_font_name"] = ""
        features["primary_font_size"] = 0
        features["primary_font_flags"] = 0
        features["is_bold"] = False
        features["is_italic"] = False
        features["is_monospaced"] = False
        features["is_serif"] = False
        features["is_superscript"] = False
        features["font_size_ratio"] = 1.0
        features["is_larger_than_body"] = False
        features["is_smaller_than_body"] = False
        features["size_percentile"] = 0.5
        features["font_family_diversity"] = 0
        features["font_size_variance"] = 0
    
    # Text pattern features
    features["starts_with_number"] = text.lstrip().startswith(tuple("0123456789"))
    features["starts_with_bullet"] = text.lstrip().startswith(("•", "·", "▪", "▫", "–", "-", "*"))
    features["ends_with_colon"] = text.rstrip().endswith(":")
    features["ends_with_period"] = text.rstrip().endswith(".")
    features["has_code_pattern"] = _has_code_pattern(text)
    features["has_formula_pattern"] = _has_formula_pattern(text)
    features["is_all_caps"] = text.isupper() and len(text) > 2
    features["is_title_case"] = text.istitle() and len(text) > 2
    features["digit_ratio"] = sum(c.isdigit() for c in text) / max(1, len(text))
    features["special_char_ratio"] = sum(not c.isalnum() and not c.isspace() for c in text) / max(1, len(text))
    
    # Page number / running header patterns
    features["looks_like_page_number"] = _looks_like_page_number(text, y0, y1, page_height)
    features["looks_like_running_header"] = _looks_like_running_header(text, y0, y1, page_height)
    
    return features


def extract_drawing_features(element: Dict[str, Any], page_width: float, page_height: float) -> Dict[str, Any]:
    """Extract features from a drawing/cluster element."""
    features = {}
    
    bbox = element.get("bbox", [0, 0, 0, 0])
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    height = y1 - y0
    
    features["bbox"] = bbox
    features["width"] = width
    features["height"] = height
    features["area"] = width * height
    features["aspect_ratio"] = width / max(1, height)
    
    features["x_center_norm"] = (x0 + x1) / (2 * page_width)
    features["y_center_norm"] = (y0 + y1) / (2 * page_height)
    
    # Analyze drawing paths for table-like structures.  Keep the geometry
    # local to this function: only the derived scalar features are propagated
    # to the classifier, avoiding a second copy of the same values on element.
    paths = element.get("paths", [])
    if paths:
        rect_count = 0
        line_count = 0
        horizontal_segments = []
        vertical_segments = []

        for path in paths:
            rect = path.get("rect", [0, 0, 0, 0])
            r_x0, r_y0, r_x1, r_y1 = rect
            # PDF rectangles should be normalized, but normalizing here also
            # makes synthetic and hand-built test paths deterministic.
            left, right = sorted((float(r_x0), float(r_x1)))
            top, bottom = sorted((float(r_y0), float(r_y1)))
            r_width = right - left
            r_height = bottom - top

            if r_width <= 2 and r_height > 5:
                line_count += 1
                vertical_segments.append((left, top, right, bottom))
            elif r_height <= 2 and r_width > 5:
                line_count += 1
                horizontal_segments.append((left, top, right, bottom))
            elif r_width > 10 and r_height > 10:
                rect_count += 1

        features["_rect_count"] = rect_count
        features["_line_count"] = line_count

        # Count only intersections whose finite segment extents cross.  The
        # old Cartesian product over-counted disjoint decorative lines.
        features["_line_intersections"] = _count_segment_intersections(
            horizontal_segments, vertical_segments
        )

        horizontal_coords = sorted((segment[1] + segment[3]) / 2 for segment in horizontal_segments)
        vertical_coords = sorted((segment[0] + segment[2]) / 2 for segment in vertical_segments)
        h_spacing = _sorted_spacings(horizontal_coords)
        v_spacing = _sorted_spacings(vertical_coords)
        if h_spacing and v_spacing:
            h_consistency = _spacing_consistency(h_spacing)
            v_consistency = _spacing_consistency(v_spacing)
            features["_grid_coherence"] = (h_consistency + v_consistency) / 2
        else:
            features["_grid_coherence"] = 0.0

    return features


def _sorted_spacings(coordinates: List[float]) -> List[float]:
    """Return positive gaps between sorted line coordinates."""
    ordered = sorted(coordinates)
    return [current - previous for previous, current in zip(ordered, ordered[1:])
            if current - previous > 1e-6]


def _spacing_consistency(spacings: List[float]) -> float:
    """Return a conservative 0..1 regularity score for line spacing."""
    if not spacings:
        return 0.0
    spread = max(spacings) - min(spacings)
    return max(0.0, min(1.0, 1.0 - spread / max(max(spacings), 1.0)))


def _count_segment_intersections(horizontal_segments: List[tuple],
                                  vertical_segments: List[tuple],
                                  tolerance: float = 0.75) -> int:
    """Count finite horizontal/vertical segment crossings, including endpoints."""
    intersections = 0
    for hx0, hy0, hx1, hy1 in horizontal_segments:
        h_left, h_right = sorted((hx0, hx1))
        h_y = (hy0 + hy1) / 2
        for vx0, vy0, vx1, vy1 in vertical_segments:
            v_x = (vx0 + vx1) / 2
            v_top, v_bottom = sorted((vy0, vy1))
            if (h_left - tolerance <= v_x <= h_right + tolerance and
                    v_top - tolerance <= h_y <= v_bottom + tolerance):
                intersections += 1
    return intersections


def extract_image_features(element: Dict[str, Any], page_width: float, page_height: float) -> Dict[str, Any]:
    """Extract features from an image element."""
    features = {}
    
    bbox = element.get("bbox", [0, 0, 0, 0])
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    height = y1 - y0
    
    features["bbox"] = bbox
    features["width"] = width
    features["height"] = height
    features["area"] = width * height
    features["aspect_ratio"] = width / max(1, height)
    
    features["x_center_norm"] = (x0 + x1) / (2 * page_width)
    features["y_center_norm"] = (y0 + y1) / (2 * page_height)
    
    return features


def _compute_font_size_variance(fonts: List[Dict]) -> float:
    """Compute variance of font sizes in a block."""
    sizes = [f.get("size", 0) for f in fonts if f.get("size", 0) > 0]
    if len(sizes) < 2:
        return 0.0
    mean = sum(sizes) / len(sizes)
    return sum((s - mean) ** 2 for s in sizes) / len(sizes)


def _has_code_pattern(text: str) -> bool:
    """Check if text looks like code."""
    # Strong code indicators - keywords/patterns very unlikely in natural language
    strong_code_indicators = [
        "def ", "class ", "import ", "from ", "return ", "else:", "try:", "except:",
        "with ", "lambda ", "console.log", "function ", "=>",
        "self.", "this.", "__init__", "__main__", "#include", "using namespace",
        "public ", "private ", "protected ", "static ", "void ", "int ", "float ",
        "const ", "var ", "let ", "void ", "bool ", "string ", "char ",
    ]
    
    # Weak code indicators - may appear in natural language but strong in context
    weak_code_indicators = [
        "if ", "for ", "while ", "print(", "as ",
        "{", "}", "[", "]", "();", "==", "!=", "<=", ">=", "&&", "||",
    ]
    
    # Negative indicators - natural language words that strongly suggest it's NOT code
    # Only common function words, not programming keywords
    natural_language_indicators = [
        "the ", "and ", "that ", "this ", "with ", "from ", "has ",
        "been ", "were ", "will ", "would ", "could ", "should ", "about ",
        "into ", "your ", "their ", "there ", "which ", "when ", "then ",
        "than ", "have ", "after ", "before ", "over ",
        "under ", "above ", "below ", "between ", "during ", "without ",
        "within ", "through ", "across ", "against ", "among ", "around ",
        "because ", "become ", "behind ", "beneath ",
        "beside ", "besides ", "beyond ", "despite ", "except ", "inside ",
        "outside ", "since ", "until ", "upon ", "where ", "while ", "within ",
        "is ", "are ", "was ", "be ", "being ",
        "do ", "does ", "did ", "can ", "shall ", "may ", "might ", "must ",
        "a ", "an ", "the ", "to ", "of ", "in ", "on ", "at ", "by ",
        "it ", "its ", "we ", "our ", "you ", "he ", "she ", "they ",
    ]
    
    text_lower = text.lower()
    
    # Check strong indicators first - these are highly reliable
    has_strong_code = any(ind in text_lower for ind in strong_code_indicators)
    
    # Check weak indicators - need structure to confirm
    has_weak_code = any(ind in text_lower for ind in weak_code_indicators)
    
    has_natural = any(ind in text_lower for ind in natural_language_indicators)
    
    # Structural patterns that confirm code
    has_structure = (
        text.count('    ') > 1 or  # indentation (4 spaces)
        text.count('\t') > 1 or    # tabs
        text.count(';') > 2 or     # semicolons
        (text.count('{') > 0 and text.count('}') > 0) or  # braces
        (text.count('(') > 2 and text.count(')') > 2)     # parentheses
    )
    
    # If strong indicator present, only need structure (natural language filter less strict)
    if has_strong_code:
        return has_structure and not has_natural
    
    # If only weak indicators, need strong structure AND no natural language
    if has_weak_code:
        return has_structure and not has_natural
    
    return False


def _has_formula_pattern(text: str) -> bool:
    """Check if text looks like a mathematical formula."""
    formula_chars = set("∑∏∫∂∆∇∞±×÷≤≥≠≈√∝∈∉⊂⊃∪∩∅∀∃¬∧∨⊕⊗∴∵")
    formula_patterns = ["frac", "sqrt", "sum", "int", "lim", "sin", "cos", "tan",
                        "log", "ln", "exp", "pi", "alpha", "beta", "gamma",
                        "theta", "lambda", "sigma", "omega", "mu", "delta",
                        "^", "_", "{", "}", "∑", "∏", "∫", "∂", "∇", "∞"]
    
    # Negative indicators - natural language that suggests it's NOT a formula
    # These are common sentence structures
    natural_language_indicators = [
        "the ", "and ", "that ", "this ", "with ", "for ", "from ", "has ",
        "been ", "were ", "will ", "would ", "could ", "should ", "about ",
        "into ", "your ", "their ", "there ", "which ", "when ", "then ",
        "than ", "have ", "after ", "before ", "over ",
        "under ", "above ", "below ", "between ", "during ", "without ",
        "within ", "through ", "across ", "against ", "among ", "around ",
        "because ", "become ", "behind ", "beneath ",
        "beside ", "besides ", "beyond ", "despite ", "except ", "inside ",
        "outside ", "since ", "until ", "upon ", "where ", "while ", "within ",
        "is ", "are ", "was ", "were ", "be ", "been ", "being ",
        "have ", "has ", "had ", "do ", "does ", "did ", "can ", "could ",
        "shall ", "may ", "might ", "must ",
        "a ", "an ", "the ", "to ", "of ", "in ", "on ", "at ", "by ",
        "it ", "its ", "we ", "our ", "you ", "he ", "she ", "they ",
        "this ", "these ", "those ", "such ", "each ", "every ",
        "one ", "two ", "three ", "four ", "five ", "first ", "second ", "third ",
        "last ", "next ", "previous ", "following ", "following ",
    ]
    
    text_lower = text.lower()
    has_formula_char = any(c in formula_chars for c in text)
    has_formula_pattern = any(
        bool(re.search(rf"\b{re.escape(pattern)}\b", text_lower))
        if pattern.isalpha()
        else pattern in text_lower
        for pattern in formula_patterns
    )
    has_natural = any(ind in text_lower for ind in natural_language_indicators)
    
    has_math_structure = (
        # Has special math chars (superscript, subscript, greek, operators)
        has_formula_char or
        # Has balanced parentheses with operators inside (like f(x) = x^2)
        (text.count("(") == text.count(")") and text.count("(") > 0 and 
         any(c in text for c in "+-*/^")) or
        # Has explicit subscript/superscript notation
        (text.count("^") > 0 and text.count("_") > 0) or
        # Has single-letter variables with math operators (like x = y + z)
        (len(text) < 100 and "=" in text and 
         any(c in text for c in "+-*/^") and
         text.count("=") == 1 and
         not has_natural)
    )
    
    # Strong math: special chars OR clear math structure
    # Weak math: formula patterns without natural language AND short
    strong_math = has_formula_char or has_math_structure
    weak_math = has_formula_pattern and not has_natural and len(text) < 150
    
    # But reject if it's clearly a sentence (many natural language words)
    if has_natural and not has_formula_char and not has_math_structure:
        return False
    
    return strong_math or weak_math


def _looks_like_page_number(text: str, y0: float, y1: float, page_height: float) -> bool:
    """Check if element looks like a page number."""
    text_clean = text.strip()
    if not text_clean:
        return False

    if len(text_clean) > 20:
        return False
    has_explicit_page_number = re.fullmatch(
        r'(?:page|страница|стр\.?|p\.)\s*#?\s*\d{1,4}',
        text_clean,
        re.IGNORECASE,
    )
    if has_explicit_page_number is None:
        digit_ratio = sum(c.isdigit() for c in text_clean) / len(text_clean)
        if digit_ratio < 0.5:
            return False

    # Position: top or bottom margin (within 10% of page height)
    in_top_margin = y0 < page_height * 0.1
    in_bottom_margin = y1 > page_height * 0.9

    return in_top_margin or in_bottom_margin


def _looks_like_running_header(text: str, y0: float, y1: float, page_height: float) -> bool:
    """Check if element looks like a running header/footer."""
    text_clean = text.strip()
    if not text_clean or len(text_clean) > 80:
        return False
    
    # Position: top or bottom margin (within 15% of page height)
    in_top_margin = y0 < page_height * 0.15
    in_bottom_margin = y1 > page_height * 0.85
    
    if not (in_top_margin or in_bottom_margin):
        return False
    
    # Not a page number
    if _looks_like_page_number(text, y0, y1, page_height):
        return False
    
    return True


def extract_all_features(element: Dict[str, Any], page_width: float, page_height: float,
                         doc_profile=None) -> Dict[str, Any]:
    """Extract all features based on element source."""
    source = element.get("source", "")
    
    if source == "pymupdf_text":
        return extract_text_features(element, page_width, page_height, doc_profile)
    elif source == "pymupdf_drawing":
        return extract_drawing_features(element, page_width, page_height)
    elif source == "pymupdf_image":
        return extract_image_features(element, page_width, page_height)
    else:
        return {"bbox": element.get("bbox", [0, 0, 0, 0])}