"""Formula detection and LaTeX recognition for PDF pages."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List

import numpy as np
import fitz

from classifier.paddle_cache import configure_paddle_cache


_FORMULA_ENGINE = None
_RENDER_SCALE = 2.0
_LAYOUT_THRESHOLD = 0.3


def _get_formula_engine():
    global _FORMULA_ENGINE
    if _FORMULA_ENGINE is None:
        configure_paddle_cache()
        cache_home = os.environ.get("PADDLE_PDX_CACHE_HOME")
        original_user_profile = os.environ.get("USERPROFILE")
        if cache_home:
            os.environ["USERPROFILE"] = cache_home
        try:
            from paddleocr import FormulaRecognitionPipeline

            _FORMULA_ENGINE = FormulaRecognitionPipeline(
                use_layout_detection=True,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                layout_threshold=_LAYOUT_THRESHOLD,
                formula_recognition_model_name="PP-FormulaNet_plus-L",
                device="cpu",
            )
        finally:
            if original_user_profile is None:
                os.environ.pop("USERPROFILE", None)
            else:
                os.environ["USERPROFILE"] = original_user_profile
    return _FORMULA_ENGINE


def _formula_records(result: Any, page: fitz.Page, pixmap: fitz.Pixmap) -> List[Dict[str, Any]]:
    formula_results = result.get("formula_res_list")
    if not isinstance(formula_results, list):
        raise ValueError("Formula OCR result is missing formula_res_list")

    scale_x = pixmap.width / page.rect.width
    scale_y = pixmap.height / page.rect.height
    formulas = []
    for formula in formula_results:
        if not isinstance(formula, dict):
            raise ValueError("Formula OCR returned an invalid formula")
        latex = formula.get("rec_formula")
        polygon = formula.get("dt_polys")
        if not isinstance(latex, str) or not latex.strip():
            raise ValueError("Formula OCR returned an empty formula")
        try:
            coordinates = np.asarray(polygon, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Formula OCR returned an invalid formula polygon") from exc
        if coordinates.size == 4:
            x0, y0, x1, y1 = (float(value) for value in coordinates.reshape(-1))
        else:
            try:
                points = coordinates.reshape(-1, 2)
            except ValueError as exc:
                raise ValueError("Formula OCR returned an invalid formula polygon") from exc
            if len(points) < 3:
                raise ValueError("Formula OCR formula polygon must contain at least 3 points")
            x0, y0 = np.min(points, axis=0)
            x1, y1 = np.max(points, axis=0)
            x0, y0, x1, y1 = (float(value) for value in (x0, y0, x1, y1))
        if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            raise ValueError("Formula OCR bbox must contain finite coordinates")
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Formula OCR bbox must have positive area")

        formulas.append({
            "bbox": [
                round(x0 / scale_x, 2),
                round(y0 / scale_y, 2),
                round(x1 / scale_x, 2),
                round(y1 / scale_y, 2),
            ],
            "latex": latex.strip(),
            "engine": "PP-FormulaNet",
        })

    return sorted(formulas, key=lambda formula: (formula["bbox"][1], formula["bbox"][0]))


def recognize_page_formulas(page: fitz.Page) -> List[Dict[str, Any]]:
    pixmap = page.get_pixmap(matrix=fitz.Matrix(_RENDER_SCALE, _RENDER_SCALE), alpha=False)
    image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    ).copy()
    formulas = []
    for result in _get_formula_engine().predict(
        input=image,
        use_layout_detection=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        layout_threshold=_LAYOUT_THRESHOLD,
    ):
        formulas.extend(_formula_records(result, page, pixmap))
    return formulas
