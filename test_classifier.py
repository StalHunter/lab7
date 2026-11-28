"""Test classifier with mock data to verify fixes"""

import sys
import os

# Add packages to path
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

# Import classifier components
from classifier.features import (
    extract_text_features, 
    extract_drawing_features,
    _has_code_pattern,
    _has_formula_pattern
)
from classifier.rules import (
    classify_code,
    classify_formula,
    classify_heading,
    apply_classification_rules,
    ClassificationResult
)

# Mock document profile
class MockDocProfile:
    def __init__(self):
        self.body_size = 12.0
    
    def get_body_size(self):
        return self.body_size
    
    def is_larger_than_body(self, size):
        return size > self.body_size * 1.1
    
    def is_smaller_than_body(self, size):
        return size < self.body_size * 0.9
    
    def get_size_rank(self, size):
        return 0.5


def test_code_pattern_detection():
    """Test that code detection doesn't false positive on natural language"""
    print("=== Testing Code Pattern Detection ===")
    
    # Natural language that previously triggered false positives
    natural_texts = [
        "This is a paragraph of text that describes something in natural language. It has many common words like the, and, that, this, with, for, from, has, been, were, will, would, could, should.",
        "The system includes several components that work together to provide the desired functionality. Each component has a specific role.",
        "Figure 1.1 shows the overall architecture of the system. It includes the input layer, processing layer, and output layer.",
        "Table 3.2 summarizes the performance metrics for each configuration. The results show significant improvement.",
    ]
    
    # Actual code snippets
    code_texts = [
        "def hello_world():\n    print('Hello, World!')\n    return 42",
        "for i in range(10):\n    print(i)\n    if i == 5:\n        break",
        "function calculateSum(a, b) {\n    return a + b;\n}",
        "public class MyClass {\n    private int value;\n    public void setValue(int v) {\n        value = v;\n    }\n}",
    ]
    
    print("\nNatural language texts (should be FALSE):")
    for text in natural_texts:
        result = _has_code_pattern(text)
        status = "[OK]" if not result else "[FALSE POSITIVE]"
        print(f"  {status}: {text[:60]}...")
    
    print("\nCode snippets (should be TRUE):")
    for text in code_texts:
        result = _has_code_pattern(text)
        status = "[OK]" if result else "[FALSE NEGATIVE]"
        print(f"  {status}: {text[:60]}...")


def test_formula_pattern_detection():
    """Test that formula detection doesn't false positive on natural language"""
    print("\n=== Testing Formula Pattern Detection ===")
    
    # Natural language that previously triggered false positives
    natural_texts = [
        "The equation E = mc^2 is one of the most famous in physics.",
        "We define x = 5 and y = 10 as our initial values for the experiment.",
        "The function f(x) = x^2 + 2x + 1 has a minimum at x = -1.",
        "According to the formula, the result is calculated as a + b = c.",
    ]
    
    # Actual formulas
    formula_texts = [
        "E = mc^2",
        "Sum_{i=1}^n x_i = n(n+1)/2",
        "int_0^inf e^{-x^2} dx = sqrt(pi)/2",
        "alpha = beta + gamma",
        "sin^2(x) + cos^2(x) = 1",
        "lim_{x->0} sin(x)/x = 1",
    ]
    
    print("\nNatural language texts (should be FALSE or low confidence):")
    for text in natural_texts:
        result = _has_formula_pattern(text)
        status = "[OK]" if not result else "[FALSE POSITIVE]"
        print(f"  {status}: {text[:60]}...")
    
    print("\nFormula texts (should be TRUE):")
    for text in formula_texts:
        result = _has_formula_pattern(text)
        status = "[OK]" if result else "[FALSE NEGATIVE]"
        print(f"  {status}: {text[:60]}...")


def test_heading_detection():
    """Test heading detection with short numeric labels"""
    print("\n=== Testing Heading Detection ===")
    
    doc_profile = MockDocProfile()
    
    # Test cases: (text, font_size, is_bold, expected)
    test_cases = [
        ("7.1", 14, True, True),      # Short numeric label - should be heading
        ("1.2.3", 14, True, True),    # Multi-level numeric - should be heading
        ("7.1 Introduction", 14, True, True),  # Numbered heading
        ("Introduction", 14, True, True),       # Regular heading
        ("Chapter 1", 16, True, True),          # Large heading
        ("This is a very long text that should not be classified as a heading because it exceeds the length limit for headings", 14, False, False),
        ("The quick brown fox", 12, False, False),  # Body text size
    ]
    
    for text, font_size, is_bold, expected in test_cases:
        features = {
            "text": text,
            "text_length": len(text),
            "font_size_ratio": font_size / doc_profile.get_body_size(),
            "is_bold": is_bold,
            "is_all_caps": text.isupper(),
            "is_title_case": text.istitle(),
            "x0_norm": 0.1,
            "x_center_norm": 0.5,
        }
        
        result = classify_heading(features, {"text": text}, doc_profile)
        is_heading = result is not None
        status = "[OK]" if is_heading == expected else "[FAIL]"
        print(f"  {status}: '{text}' (size={font_size}, bold={is_bold}) -> heading={is_heading} (expected={expected})")
        if result:
            print(f"      Score: {result.heuristic_score:.2f}, Evidence: {result.evidence}")


def test_drawing_features():
    """Test table detection in drawing features"""
    print("\n=== Testing Drawing Features (Table Detection) ===")
    
    # Mock drawing element with grid-like paths (table structure)
    table_drawing = {
        "bbox": [100, 100, 400, 300],
        "paths": [
            # Horizontal lines
            {"rect": [100, 100, 400, 102]},  # top border
            {"rect": [100, 150, 400, 152]},  # row 1
            {"rect": [100, 200, 400, 202]},  # row 2
            {"rect": [100, 250, 400, 252]},  # row 3
            {"rect": [100, 300, 400, 302]},  # bottom border
            # Vertical lines
            {"rect": [100, 100, 102, 300]},  # left border
            {"rect": [200, 100, 202, 300]},  # col 1
            {"rect": [300, 100, 302, 300]},  # col 2
            {"rect": [400, 100, 402, 300]},  # right border
        ]
    }
    
    features = extract_drawing_features(table_drawing, 600, 800)
    print(f"Table-like drawing features:")
    print(f"  Rect count: {features.get('_rect_count', 0)}")
    print(f"  Line count: {features.get('_line_count', 0)}")
    print(f"  Line intersections: {features.get('_line_intersections', 0)}")
    print(f"  Grid coherence: {features.get('_grid_coherence', 0):.3f}")
    
    # Non-table drawing
    non_table_drawing = {
        "bbox": [100, 100, 400, 300],
        "paths": [
            {"rect": [120, 120, 380, 280]},  # single large rect
            {"rect": [150, 150, 152, 250]},  # one line
        ]
    }
    
    features2 = extract_drawing_features(non_table_drawing, 600, 800)
    print(f"\nNon-table drawing features:")
    print(f"  Rect count: {features2.get('_rect_count', 0)}")
    print(f"  Line count: {features2.get('_line_count', 0)}")
    print(f"  Line intersections: {features2.get('_line_intersections', 0)}")
    print(f"  Grid coherence: {features2.get('_grid_coherence', 0):.3f}")


def test_full_classification():
    """Test full classification pipeline with mock elements"""
    print("\n=== Testing Full Classification Pipeline ===")
    
    doc_profile = MockDocProfile()
    page_width, page_height = 600, 800
    
    # Mock elements
    elements = [
        # Heading with short numeric label
        {
            "id": "1",
            "source": "pymupdf_text",
            "bbox": [50, 50, 150, 70],
            "text": "7.1",
            "fonts": [{"name": "Helvetica-Bold", "size": 14, "flags": 16}],
        },
        # Regular heading
        {
            "id": "2",
            "source": "pymupdf_text",
            "bbox": [50, 80, 300, 100],
            "text": "Introduction to Algorithms",
            "fonts": [{"name": "Helvetica-Bold", "size": 16, "flags": 16}],
        },
        # Body text (natural language)
        {
            "id": "3",
            "source": "pymupdf_text",
            "bbox": [50, 120, 500, 180],
            "text": "This chapter introduces the fundamental concepts of algorithm design and analysis. We will discuss the basic principles that underlie efficient algorithms.",
            "fonts": [{"name": "Helvetica", "size": 12, "flags": 0}],
        },
        # Code snippet
        {
            "id": "4",
            "source": "pymupdf_text",
            "bbox": [50, 200, 500, 280],
            "text": "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1",
            "fonts": [{"name": "Courier", "size": 10, "flags": 8}],
        },
        # Formula
        {
            "id": "5",
            "source": "pymupdf_text",
            "bbox": [50, 300, 300, 320],
            "text": "T(n) = 2T(n/2) + O(n)",
            "fonts": [{"name": "Times-Italic", "size": 12, "flags": 2}],
        },
        # Table-like drawing
        {
            "id": "6",
            "source": "pymupdf_drawing",
            "bbox": [50, 350, 500, 500],
            "paths": [
                {"rect": [50, 350, 500, 352]},   # top
                {"rect": [50, 400, 500, 402]},   # header separator
                {"rect": [50, 450, 500, 452]},   # row 1
                {"rect": [50, 500, 500, 502]},   # bottom
                {"rect": [50, 350, 52, 500]},    # left
                {"rect": [200, 350, 202, 500]},  # col 1
                {"rect": [350, 350, 352, 500]},  # col 2
                {"rect": [500, 350, 502, 500]},  # right
            ]
        },
        # Table caption
        {
            "id": "7",
            "source": "pymupdf_text",
            "bbox": [50, 510, 300, 530],
            "text": "Table 7.1: Algorithm Comparison",
            "fonts": [{"name": "Helvetica", "size": 11, "flags": 0}],
        },
        # Figure caption
        {
            "id": "8",
            "source": "pymupdf_text",
            "bbox": [50, 550, 300, 570],
            "text": "Figure 7.2: Complexity Chart",
            "fonts": [{"name": "Helvetica", "size": 11, "flags": 0}],
        },
    ]
    
    classified = []
    for element in elements:
        features = extract_text_features(element, page_width, page_height, doc_profile) \
            if element["source"] == "pymupdf_text" else \
            extract_drawing_features(element, page_width, page_height)
        
        result = apply_classification_rules(features, element, elements, doc_profile)
        
        clf_element = element.copy()
        clf_element["classification"] = {
            "type": result.type,
            "method": result.method,
            "heuristic_score": result.heuristic_score,
            "evidence": result.evidence,
            "linked_elements": result.linked_elements,
        }
        classified.append(clf_element)
        print(f"  Element {element['id']}: {result.type} (score={result.heuristic_score:.2f}) - {element.get('text', '')[:40]}...")
    
    # Check caption linking
    print("\nCaption Linking Results:")
    for el in classified:
        clf = el.get("classification", {})
        linked = clf.get("linked_elements", [])
        if linked:
            print(f"  {clf['type']} {el['id']} -> linked to: {linked}")


if __name__ == "__main__":
    test_code_pattern_detection()
    test_formula_pattern_detection()
    test_heading_detection()
    test_drawing_features()
    test_full_classification()
    print("\n=== All Tests Complete ===")