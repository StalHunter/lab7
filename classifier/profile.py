"""Document-wide font profile for classification"""

from collections import Counter
from typing import Dict, List, Any, Optional
import sys
import os

# Add packages to path
PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'packages')
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)


class DocumentProfile:
    """Builds document-wide font statistics from all pages."""
    
    # PyMuPDF font flags (approved constants)
    BOLD_FLAG = 0x10      # 16
    ITALIC_FLAG = 0x02    # 2
    MONOSPACED_FLAG = 0x08  # 8
    SERIF_FLAG = 0x04     # 4
    SUPERSCRIPT_FLAG = 0x01  # 1
    
    def __init__(self, doc):
        self.doc = doc
        self.font_stats: Dict[str, Dict[str, Any]] = {}
        self.size_stats: Dict[float, int] = Counter()
        self.body_size: Optional[float] = None
        self.body_font: Optional[str] = None
        self._built = False
        
    def build(self) -> 'DocumentProfile':
        """Build font statistics from all pages in document."""
        if self._built:
            return self
            
        font_counter = Counter()
        size_counter = Counter()
        font_size_pairs = Counter()
        
        for page_num in range(self.doc.page_count):
            page = self.doc[page_num]
            blocks = page.get_text("dict")["blocks"]
            
            for block in blocks:
                if "lines" not in block:
                    continue
                    
                for line in block["lines"]:
                    for span in line["spans"]:
                        font_name = span["font"]
                        font_size = round(span["size"], 2)
                        flags = span["flags"]
                        
                        font_key = f"{font_name}|{font_size}|{flags}"
                        font_counter[font_key] += 1
                        size_counter[font_size] += 1
                        font_size_pairs[(font_name, font_size)] += 1
                        
        # Convert to detailed stats
        for font_key, count in font_counter.items():
            font_name, font_size_str, flags_str = font_key.split("|")
            font_size = float(font_size_str)
            flags = int(flags_str)
            
            is_bold = bool(flags & self.BOLD_FLAG)
            is_italic = bool(flags & self.ITALIC_FLAG)
            is_mono = bool(flags & self.MONOSPACED_FLAG)
            is_serif = bool(flags & self.SERIF_FLAG)
            is_superscript = bool(flags & self.SUPERSCRIPT_FLAG)
            
            self.font_stats[font_key] = {
                "font_name": font_name,
                "font_size": font_size,
                "flags": flags,
                "is_bold": is_bold,
                "is_italic": is_italic,
                "is_monospaced": is_mono,
                "is_serif": is_serif,
                "is_superscript": is_superscript,
                "count": count,
            }
            
        self.size_stats = dict(size_counter)
        
        # Determine body font (most frequent size)
        if self.size_stats:
            self.body_size = max(self.size_stats, key=self.size_stats.get)
            
        # Determine body font name (most frequent at body size)
        if self.body_size is not None:
            candidates = {
                k: v for k, v in font_size_pairs.items() 
                if abs(k[1] - self.body_size) < 0.5
            }
            if candidates:
                self.body_font = max(candidates, key=candidates.get)[0]
                
        self._built = True
        return self
    
    def get_font_stats(self, font_name: str, font_size: float, flags: int) -> Dict[str, Any]:
        """Get statistics for a specific font style."""
        font_key = f"{font_name}|{round(font_size, 2)}|{flags}"
        return self.font_stats.get(font_key, {
            "font_name": font_name,
            "font_size": round(font_size, 2),
            "flags": flags,
            "is_bold": bool(flags & self.BOLD_FLAG),
            "is_italic": bool(flags & self.ITALIC_FLAG),
            "is_monospaced": bool(flags & self.MONOSPACED_FLAG),
            "is_serif": bool(flags & self.SERIF_FLAG),
            "is_superscript": bool(flags & self.SUPERSCRIPT_FLAG),
            "count": 0,
        })
    
    def get_body_size(self) -> Optional[float]:
        return self.body_size
    
    def get_body_font(self) -> Optional[str]:
        return self.body_font
    
    def get_size_rank(self, font_size: float) -> float:
        """Get percentile rank of font size (0-1)."""
        if not self.size_stats:
            return 0.5
        sizes = sorted(self.size_stats.keys())
        idx = 0
        for i, s in enumerate(sizes):
            if s >= font_size:
                idx = i
                break
        else:
            idx = len(sizes) - 1
        return idx / max(1, len(sizes) - 1)
    
    def is_larger_than_body(self, font_size: float, threshold: float = 1.2) -> bool:
        """Check if font size is significantly larger than body."""
        if self.body_size is None:
            return False
        return font_size >= self.body_size * threshold
    
    def is_smaller_than_body(self, font_size: float, threshold: float = 0.9) -> bool:
        """Check if font size is significantly smaller than body."""
        if self.body_size is None:
            return False
        return font_size <= self.body_size * threshold


def build_document_profile(doc) -> DocumentProfile:
    """Factory function to build document profile."""
    return DocumentProfile(doc).build()