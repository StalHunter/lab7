"""Распознавание текста на изображениях фигур, выявленных при классификации PDF."""

from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from difflib import SequenceMatcher
from math import isfinite
from typing import Dict, List, Optional, Tuple

PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages")
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

import fitz


# Параметры распознавания и эвристики для отбора текстовых изображений.
DEFAULT_LANGUAGE = "rus+eng"
DEFAULT_DPI = 300
MIN_OCR_CONFIDENCE = 40.0
MIN_TEXT_FIGURE_DARK_RATIO = 0.015
MAX_TEXT_FIGURE_DARK_RATIO = 0.18
MIN_TEXT_FIGURE_WORDS = 30
MIN_TEXT_FIGURE_LONG_LINES = 3
MIN_TEXT_FIGURE_LINE_LENGTH = 45


def _find_tesseract(executable: Optional[str] = None) -> str:
    # Сначала учитываем явную настройку, затем PATH; на Windows проверяем стандартную папку установки.
    command = executable or os.environ.get("TESSERACT_CMD", "tesseract")
    resolved = shutil.which(command)
    if resolved is None and os.name == "nt" and executable is None:
        installed_path = os.path.join(
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            "Tesseract-OCR",
            "tesseract.exe",
        )
        if os.path.isfile(installed_path):
            resolved = installed_path
    if resolved is None:
        raise FileNotFoundError(
            "Tesseract was not found. Install Tesseract OCR, add it to PATH, "
            "or set TESSERACT_CMD to its executable."
        )
    return resolved


def _validated_bbox(bbox: object, page: fitz.Page) -> Tuple[float, float, float, float]:
    # Проверка координат нужна до рендеринга, чтобы не обрабатывать некорректную область страницы.
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("Figure image has an invalid bbox")
    if any(isinstance(value, bool) for value in bbox):
        raise ValueError("Figure image bbox cannot contain boolean values")
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError("Figure image bbox must contain numeric coordinates") from exc

    page_rect = page.rect
    if not all(isfinite(value) for value in (x0, y0, x1, y1)):
        raise ValueError("Figure image bbox must contain finite coordinates")
    if x0 < page_rect.x0 or y0 < page_rect.y0 or x1 > page_rect.x1 or y1 > page_rect.y1:
        raise ValueError("Figure image bbox is outside its page")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Figure image bbox must have positive area")
    return x0, y0, x1, y1


def _text_bbox_overlap_ratio(
    text_bbox: object,
    image_bbox: Tuple[float, float, float, float],
) -> float:
    # При некорректных координатах считаем, что перекрытия нет.
    if not isinstance(text_bbox, (list, tuple)) or len(text_bbox) != 4:
        return 0.0
    try:
        x0, y0, x1, y1 = (float(value) for value in text_bbox)
    except (TypeError, ValueError):
        return 0.0
    if not all(isfinite(value) for value in (x0, y0, x1, y1)):
        return 0.0
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area == 0:
        return 0.0
    # Делим пересечение на площадь текстового блока, а не изображения.
    intersection = (
        max(0.0, min(image_bbox[2], x1) - max(image_bbox[0], x0))
        * max(0.0, min(image_bbox[3], y1) - max(image_bbox[1], y0))
    )
    return intersection / area


def _image_bytes_for_figure(
    pdf: fitz.Document,
    page: fitz.Page,
    element: Dict[str, object],
    bbox: Tuple[float, float, float, float],
    scale: float,
) -> bytes:
    # Извлечённый оригинал предпочтительнее повторного рендеринга; для него нужен xref изображения.
    metadata = element.get("image_metadata")
    xref = element.get("xref")
    if xref is None and isinstance(metadata, dict):
        xref = metadata.get("xref")
    if xref is not None:
        if isinstance(xref, bool) or not isinstance(xref, int) or xref < 0:
            raise ValueError(f"Invalid image xref: {xref!r}")
        if xref > 0:
            image_data = pdf.extract_image(xref).get("image")
            if not isinstance(image_data, bytes):
                raise RuntimeError(f"PDF image {xref} has no extractable image data")
            return image_data

    # Если оригинальные байты недоступны, вырезаем область фигуры из отрисованной страницы.
    pixmap = page.get_pixmap(
        matrix=fitz.Matrix(scale, scale),
        clip=fitz.Rect(*bbox),
        alpha=False,
    )
    return pixmap.tobytes("png")


def _text_figure_dark_ratio(image_data: bytes) -> float:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(image_data)) as source:
        # Приводим изображение к единому виду и накладываем прозрачность на белый фон.
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        grayscale = ImageOps.grayscale(Image.alpha_composite(background, rgba))
        total_pixels = grayscale.width * grayscale.height
        return sum(grayscale.histogram()[:100]) / total_pixels


def _has_text_figure_ink(image_data: bytes) -> bool:
    """Отклоняет изображения с плотностью пикселей, нехарактерной для печатного текста."""
    dark_ratio = _text_figure_dark_ratio(image_data)
    return MIN_TEXT_FIGURE_DARK_RATIO <= dark_ratio <= MAX_TEXT_FIGURE_DARK_RATIO


def _is_text_figure(ocr_text: str) -> bool:
    """Проверяет, похож ли результат OCR на абзац, а не на короткие подписи интерфейса."""
    lines = [line.strip() for line in ocr_text.splitlines() if line.strip()]
    # Требуем одновременно достаточно слов и несколько длинных строк.
    return (
        len(ocr_text.split()) >= MIN_TEXT_FIGURE_WORDS
        and sum(len(line) >= MIN_TEXT_FIGURE_LINE_LENGTH for line in lines)
        >= MIN_TEXT_FIGURE_LONG_LINES
    )


def _remove_duplicate_ocr_lines(ocr_text: str, existing_texts: List[str]) -> str:
    # Каждый existing_text — отдельный нативный блок; его строки склеиваются при нормализации.
    normalized_existing = [
        re.sub(r"[\W_]+", "", text.casefold())
        for text in existing_texts
    ]
    lines = []
    for line in ocr_text.splitlines():
        normalized_line = re.sub(r"[\W_]+", "", line.casefold())
        duplicate = False
        if normalized_line:
            for existing in normalized_existing:
                # Для строки от 3 символов ищем точное вхождение подстроки без проверки границ слов.
                if len(normalized_line) >= 3 and normalized_line in existing:
                    duplicate = True
                    break
                if len(normalized_line) >= 12:
                    # Для длинных строк допускаем совпадение фрагмента от 60% длины OCR-строки.
                    match_size = SequenceMatcher(
                        None,
                        normalized_line,
                        existing,
                        autojunk=False,
                    ).find_longest_match(
                        0,
                        len(normalized_line),
                        0,
                        len(existing),
                    ).size
                    if match_size / len(normalized_line) >= 0.6:
                        duplicate = True
                        break
        if duplicate:
            continue
        if line.strip():
            lines.append(line.strip())
    return "\n".join(lines)


def _run_tesseract(
    image_data: bytes,
    executable: str,
    language: str,
) -> str:
    environment = os.environ.copy()
    local_tessdata = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".venv",
        "ocrdata",
        "tessdata",
    )
    if not environment.get("TESSDATA_PREFIX") and os.path.isdir(local_tessdata):
        environment["TESSDATA_PREFIX"] = local_tessdata
    elif not environment.get("TESSDATA_PREFIX"):
        user_tessdata = os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Tesseract-OCR",
            "tessdata",
        )
        if os.path.isdir(user_tessdata):
            environment["TESSDATA_PREFIX"] = user_tessdata

    # Reading an image file avoids Leptonica's failing Windows stdin temp-file path.
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "figure_image")
        with open(image_path, "wb") as image_file:
            image_file.write(image_data)

        # TSV сохраняет уверенность и координаты каждого слова, необходимые для фильтрации и восстановления строк.
        result = subprocess.run(
            [
                executable,
                image_path,
                "stdout",
                "-l",
                language,
                "--psm",
                "6",
                "-c",
                "tessedit_create_tsv=1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
            check=False,
        )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            "Tesseract OCR failed. Check that the requested language data "
            f"({language}) is installed. {detail}"
        )
    reader = csv.DictReader(io.StringIO(result.stdout.decode("utf-8")), delimiter="\t")
    required_columns = {"level", "block_num", "par_num", "line_num", "left", "top", "conf", "text"}
    if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
        raise RuntimeError("Tesseract returned TSV with an unexpected format")

    # TSV содержит отдельные слова: собираем их в строки и сортируем по координатам.
    lines: Dict[Tuple[int, int, int], List[Tuple[int, str]]] = {}
    line_tops: Dict[Tuple[int, int, int], int] = {}
    for row in reader:
        text = (row.get("text") or "").strip()
        if row.get("level") != "5" or not text:
            continue
        try:
            confidence = float(row["conf"])
            left = int(row["left"])
            top = int(row["top"])
            key = (int(row["block_num"]), int(row["par_num"]), int(row["line_num"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("Tesseract returned an invalid TSV word row") from exc
        if confidence < MIN_OCR_CONFIDENCE:
            continue
        lines.setdefault(key, []).append((left, text))
        line_tops[key] = min(top, line_tops.get(key, top))

    ordered_lines = sorted(lines, key=lambda key: (line_tops[key], key))
    return "\n".join(
        " ".join(word for _, word in sorted(lines[key]))
        for key in ordered_lines
    )


def ocr_figure_images(
    pdf: fitz.Document,
    classified_results: Dict[str, object],
    language: str = DEFAULT_LANGUAGE,
    dpi: int = DEFAULT_DPI,
    executable: Optional[str] = None,
) -> int:
    """Распознаёт текст только на текстовых фигурах, пропуская таблицы и скриншоты."""
    pages = classified_results.get("pages")
    if not isinstance(pages, list):
        raise ValueError("Classified results must contain a pages list")

    # Храним пару «страница и фигура», чтобы позже получить страницу PDF и соседние элементы.
    figure_elements: List[Tuple[Dict[str, object], Dict[str, object]]] = []
    # Отбираем только растровые элементы, классифицированные как фигуры.
    for page_data in pages:
        if not isinstance(page_data, dict):
            continue
        elements = page_data.get("elements")
        if not isinstance(elements, list):
            continue
        for element in elements:
            classification = element.get("classification") if isinstance(element, dict) else None
            if (
                isinstance(element, dict)
                and element.get("source") == "pymupdf_image"
                and isinstance(classification, dict)
                and classification.get("type") == "figure"
            ):
                figure_elements.append((page_data, element))

    if not figure_elements:
        # Нет подходящих изображений — OCR не запускался, распознанных фигур нет.
        return 0
    if dpi <= 0:
        raise ValueError("OCR render DPI must be positive")

    from visualizer import _is_composite_raster_background

    tesseract = _find_tesseract(executable)
    scale = dpi / 72.0
    # Удаляем метаданные предыдущего запуска, чтобы повторная обработка не оставляла устаревший результат.
    for _, element in figure_elements:
        for key in ("ocr_text", "ocr_engine", "ocr_language", "ocr_skipped_reason"):
            element.pop(key, None)

    for page_data, element in figure_elements:
        page_number = page_data.get("page")
        if (
            isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
            or page_number > pdf.page_count
        ):
            raise ValueError(f"Invalid page number for figure image: {page_number!r}")

        # В результатах страницы нумеруются с 1, а индекс PDF-страницы начинается с 0.
        page = pdf[page_number - 1]
        bbox = _validated_bbox(element.get("bbox"), page)
        elements = page_data["elements"]
        if _is_composite_raster_background(
            element,
            bbox,
            elements,
            float(page.rect.width),
            float(page.rect.height),
        ):
            # Большое фоновое изображение может содержать уже извлечённую страницу целиком.
            element["ocr_skipped_reason"] = "composite_raster_background"
            continue

        image_data = _image_bytes_for_figure(pdf, page, element, bbox, scale)
        if not _has_text_figure_ink(image_data):
            # Быстрый фильтр отсекает изображения, чья плотность тёмных пикселей не похожа на текст.
            element["ocr_skipped_reason"] = "not_text_only_figure"
            continue
        ocr_text = _run_tesseract(image_data, tesseract, language)
        if not _is_text_figure(ocr_text):
            # Даже после OCR оставляем только достаточно длинный, похожий на абзац результат.
            element["ocr_skipped_reason"] = "not_text_only_figure"
            continue

        # Берём текстовые блоки этой страницы, чья рамка хотя бы на 40% покрыта изображением.
        existing_texts = [
            other["text"]
            for other in elements
            if (
                isinstance(other, dict)
                and other.get("source") == "pymupdf_text"
                and isinstance(other.get("text"), str)
                and _text_bbox_overlap_ratio(other.get("bbox"), bbox) >= 0.4
            )
        ]
        filtered_text = _remove_duplicate_ocr_lines(ocr_text, existing_texts)
        if not filtered_text:
            element["ocr_skipped_reason"] = "already_in_native_text"
            continue
        # Экспортёр использует ocr_text; дополнительные поля (метаданные) помогают определить движок и язык.
        element["ocr_text"] = filtered_text
        element["ocr_engine"] = "tesseract"
        element["ocr_language"] = language

    for page_data, parent in figure_elements:
        parent_bbox = parent.get("bbox")
        if not isinstance(parent_bbox, (list, tuple)) or len(parent_bbox) != 4:
            continue
        # Считаем изображение вложенным, если не менее 95% его рамки лежит внутри рамки родителя.
        nested_ocr_texts = [
            child["ocr_text"]
            for child_page, child in figure_elements
            if (
                child_page is page_data
                and child is not parent
                and isinstance(child.get("ocr_text"), str)
                and _text_bbox_overlap_ratio(child.get("bbox"), tuple(parent_bbox)) >= 0.95
            )
        ]
        # Удаляем из родителя строки, которые уже распознаны на вложенных изображениях.
        parent["ocr_text"] = _remove_duplicate_ocr_lines(
            parent.get("ocr_text", ""),
            nested_ocr_texts,
        )

    for _, element in figure_elements:
        if not element.get("ocr_text"):
            # Удаляем пустой результат и его метаданные; setdefault не затирает прежнюю причину пропуска.
            element.pop("ocr_text", None)
            element.pop("ocr_engine", None)
            element.pop("ocr_language", None)
            element.setdefault("ocr_skipped_reason", "duplicate_nested_image_text")

    # Возвращаем число фигур с текстом после всех фильтров и удаления повторов.
    return sum(bool(element.get("ocr_text")) for _, element in figure_elements)
