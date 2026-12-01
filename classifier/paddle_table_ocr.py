# Распознавание таблиц, встроенных в растровые изображения, с помощью PaddleOCR.

from __future__ import annotations

from html.parser import HTMLParser
import io
import json
import os
from typing import Any, Dict, List, Optional, Tuple


_OCR_ENGINE = None
_WIRED_TABLE_RECOGNITION_MODEL = "SLANeXt_wired"
_WIRELESS_TABLE_RECOGNITION_MODEL = "SLANeXt_wireless"
_TEXT_RECOGNITION_MODEL = "eslav_PP-OCRv5_mobile_rec"


def _configure_model_cache() -> None:
    # В Windows размещает кэш моделей в каталоге без символов Unicode,
    # если домашний каталог пользователя содержит такие символы.
    if os.name != "nt" or os.environ.get("PADDLE_PDX_CACHE_HOME"):
        return

    user_home = os.path.expanduser("~")
    public_dir = os.environ.get("PUBLIC", r"C:\Users\Public")
    if not user_home.isascii() and public_dir.isascii():
        # Среда выполнения Paddle не открывает модели по путям Windows
        # с символами Unicode, поэтому используется путь только из ASCII.
        os.environ["PADDLE_PDX_CACHE_HOME"] = os.path.join(
            public_dir, "PaddleXCache"
        )


# Разбирает HTML-разметку таблицы, сохраняя ячейки и объединения строк/столбцов.
class _TableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: List[List[Tuple[str, int, int]]] = []
        self._row: Optional[List[Tuple[str, int, int]]] = None
        self._cell_parts: Optional[List[str]] = None
        self._colspan = 1
        self._rowspan = 1

    @staticmethod
    def _span(attributes: List[Tuple[str, Optional[str]]], name: str) -> int:
        # Возвращает положительный размер объединения; при некорректном значении — 1.
        value = dict(attributes).get(name)
        try:
            return max(1, int(value or 1))
        except ValueError:
            return 1

    def handle_starttag(self, tag: str, attributes: List[Tuple[str, Optional[str]]]) -> None:
        if tag == "tr":
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell_parts = []
            self._colspan = self._span(attributes, "colspan")
            self._rowspan = self._span(attributes, "rowspan")
        elif tag == "br" and self._cell_parts is not None:
            self._cell_parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._cell_parts is not None:
            self._cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._cell_parts is not None:
            cell_text = " ".join("".join(self._cell_parts).split())
            if self._row is not None:
                self._row.append((cell_text, self._colspan, self._rowspan))
            self._cell_parts = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None


def _table_html_to_text(table_html: str) -> str:
    # Преобразует HTML-таблицу в строки с табуляцией между ячейками.
    # Объединённые ячейки занимают нужные позиции, оставляя их продолжения пустыми.
    parser = _TableHTMLParser()
    parser.feed(table_html)
    parser.close()
    if not parser.rows:
        return ""

    grid: List[List[Optional[str]]] = []

    def ensure_cell(row_index: int, column_index: int) -> None:
        while len(grid) <= row_index:
            grid.append([])
        while len(grid[row_index]) <= column_index:
            grid[row_index].append(None)

    for row_index, row in enumerate(parser.rows):
        ensure_cell(row_index, 0)
        column_index = 0
        for cell_text, colspan, rowspan in row:
            while (
                column_index < len(grid[row_index])
                and grid[row_index][column_index] is not None
            ):
                column_index += 1
            for row_offset in range(rowspan):
                for column_offset in range(colspan):
                    target_row = row_index + row_offset
                    target_column = column_index + column_offset
                    ensure_cell(target_row, target_column)
                    if grid[target_row][target_column] is None:
                        grid[target_row][target_column] = (
                            cell_text if row_offset == 0 and column_offset == 0 else ""
                        )
            column_index += colspan

    if not any(cell for row in grid for cell in row):
        return ""

    width = max(len(row) for row in grid)
    return "\n".join(
        "\t".join((cell or "") for cell in row + [None] * (width - len(row)))
        for row in grid
    )


def _result_mapping(result: Any) -> Dict[str, Any]:
    # Приводит разные форматы ответа PaddleOCR к словарю и разворачивает вложенный ключ res.
    if isinstance(result, dict):
        mapping = result
    else:
        mapping = getattr(result, "json", None)
        if callable(mapping):
            mapping = mapping()
        if isinstance(mapping, str):
            mapping = json.loads(mapping)
        if not isinstance(mapping, dict):
            raise TypeError("PaddleOCR returned an unsupported result format")

    while isinstance(mapping.get("res"), dict):
        mapping = mapping["res"]
    return mapping


def _get_ocr_engine():
    # Создаёт OCR-конвейер только при первом запросе и далее повторно использует его.
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _configure_model_cache()
        try:
            from paddleocr import TableRecognitionPipelineV2
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR is required for raster table extraction. "
                "Install dependencies from requirements.txt."
            ) from exc

        _OCR_ENGINE = TableRecognitionPipelineV2(
            text_recognition_model_name=_TEXT_RECOGNITION_MODEL,
            wired_table_structure_recognition_model_name=_WIRED_TABLE_RECOGNITION_MODEL,
            wireless_table_structure_recognition_model_name=_WIRELESS_TABLE_RECOGNITION_MODEL,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_layout_detection=False,
        )
    return _OCR_ENGINE


def extract_table_text(image_bytes: bytes, engine=None) -> str:
    # Распознаёт таблицу в байтах изображения и возвращает ячейки по строкам.
    # PaddleOCR восстанавливает структуру таблицы, HTML-результат преобразуется в текст.
    if not image_bytes:
        raise ValueError("Cannot run table OCR without image bytes")

    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as source:
        image = np.asarray(source.convert("RGB"))

    ocr_engine = engine if engine is not None else _get_ocr_engine()
    tables = []
    for result in ocr_engine.predict(
        input=image,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_layout_detection=False,
    ):
        result_data = _result_mapping(result)
        for table_result in result_data.get("table_res_list", []) or []:
            table_html = table_result.get("pred_html")
            if isinstance(table_html, str):
                table_text = _table_html_to_text(table_html)
                if table_text:
                    tables.append(table_text)

    if not tables:
        raise RuntimeError("PaddleOCR did not return any table cells for a raster table")
    return "\n\n".join(tables)
