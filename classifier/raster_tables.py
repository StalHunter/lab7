# Консервативный анализ геометрии растровых изображений на уровне пикселей.
# Модуль не классифицирует изображения как таблицы, а возвращает признаки
# проекций и регулярности для последующего этапа распознавания.

from __future__ import annotations

import io
import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple


ANALYSIS_VERSION = "raster-geometry-v3"
MIN_GRID_COHERENCE = 0.30
MAX_IMAGE_CACHE_ENTRIES = 128
OPEN_GRID_SPACING_RATIO = 1.45
MIN_GRID_INTERSECTION_COVERAGE = 0.30


def _grid_coherence(row_consistency: float, col_consistency: float) -> float:
    # Вычисляет гармоническую согласованность; если одна ось не поддерживается,
    # итоговая согласованность равна нулю.
    total = row_consistency + col_consistency
    if total <= 0:
        return 0.0
    return 2.0 * row_consistency * col_consistency / total


def _has_strong_grid_evidence(
    rectangular_structure: bool,
    grid_coherence: float,
    perspective_grid_signal: bool,
) -> bool:
    # Требует согласованных признаков по обеим осям: одного количества линий
    # недостаточно, чтобы подтвердить наличие сетки.
    return bool(
        rectangular_structure
        and grid_coherence >= MIN_GRID_COHERENCE
        and not perspective_grid_signal
    )


def _has_balanced_open_grid(
    horizontal: Sequence[Tuple[int, int]],
    vertical: Sequence[Tuple[int, int]],
    width: int,
    height: int,
    dark: Sequence[Sequence[int]],
) -> bool:
    # Ищет таблицу без внешних границ размером 3 на 3 по двум внутренним
    # разделителям на каждой оси.
    if len(horizontal) != 2 or len(vertical) != 2 or width <= 0 or height <= 0:
        return False

    h_centers = [(start + end) / 2.0 for start, end in horizontal]
    v_centers = [(start + end) / 2.0 for start, end in vertical]

    def balanced(centers: Sequence[float], extent: int) -> bool:
        positions = sorted(center / extent for center in centers)
        intervals = (positions[0], positions[1] - positions[0], 1.0 - positions[1])
        return min(intervals) > 0 and max(intervals) / min(intervals) <= OPEN_GRID_SPACING_RATIO

    if not balanced(h_centers, height) or not balanced(v_centers, width):
        return False

    for y_center in h_centers:
        y = int(round(y_center))
        for x_center in v_centers:
            x = int(round(x_center))
            samples = [
                dark[row][col]
                for row in range(max(0, y - 1), min(height, y + 2))
                for col in range(max(0, x - 1), min(width, x + 2))
            ]
            if not samples or sum(samples) / len(samples) < MIN_GRID_INTERSECTION_COVERAGE:
                return False
    return True


def _groups(values: Sequence[int], max_gap: int = 2) -> List[Tuple[int, int]]:
    # Объединяет индексы в группы, если промежуток не превышает заданный порог.
    groups: List[Tuple[int, int]] = []
    for value in values:
        if not groups or value - groups[-1][1] > max_gap:
            groups.append((value, value))
        else:
            groups[-1] = (groups[-1][0], value)
    return groups


def _consistency(spacings: Sequence[float]) -> float:
    # Оценивает регулярность расстояний с помощью ограниченного коэффициента
    # вариации: чем равномернее интервалы, тем выше оценка.
    if len(spacings) < 2:
        return 0.0
    mean = sum(spacings) / len(spacings)
    if mean <= 0:
        return 0.0
    variance = sum((spacing - mean) ** 2 for spacing in spacings) / len(spacings)
    coefficient_of_variation = math.sqrt(variance) / mean
    return max(0.0, min(1.0, 1.0 / (1.0 + coefficient_of_variation)))


def _line_candidates(projection: Sequence[float], limit: float, coverage: float) -> List[int]:
    if not projection:
        return []
    # Считает линией длинную тёмную полосу. Относительный порог помогает
    # учитывать JPEG-изображения с разным уровнем контрастности.
    threshold = max(coverage, limit * 0.55)
    return [i for i, value in enumerate(projection) if value >= threshold]


def _projection(values: Iterable[Iterable[int]]) -> List[float]:
    # Суммирует значения каждой строки входных данных.
    return [float(sum(row)) for row in values]


def analyze_image_bytes(data: bytes) -> Dict[str, Any]:
    # Возвращает детерминированные и интерпретируемые геометрические признаки.
    # Для чтения изображения используется имеющаяся в проекте библиотека PIL.
    # Ошибка декодирования записывается в результат, а не прерывает обработку
    # страницы исключением.
    result: Dict[str, Any] = {
        "method": "pixel_projection",
        "version": ANALYSIS_VERSION,
        "status": "unavailable",
    }
    if not data:
        result["reason"] = "image_bytes_unavailable"
        return result
    try:
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(data)) as source:
            image = ImageOps.exif_transpose(source).convert("L")
            original_width, original_height = image.size
            # Ограничивает объём анализа, сохраняя значимые признаки структуры.
            max_side = 700
            if max(original_width, original_height) > max_side:
                scale = max_side / float(max(original_width, original_height))
                image = image.resize((max(1, round(original_width * scale)),
                                      max(1, round(original_height * scale))))
            width, height = image.size
            pixels = list(image.getdata())
            dark = [[1 if pixels[y * width + x] < 190 else 0 for x in range(width)]
                    for y in range(height)]
            row_projection = _projection(dark)
            col_projection = _projection(zip(*dark))
            row_fraction = [v / max(1, width) for v in row_projection]
            col_fraction = [v / max(1, height) for v in col_projection]

            horizontal = _groups(_line_candidates(row_fraction, 1.0, 0.43))
            vertical = _groups(_line_candidates(col_fraction, 1.0, 0.43))
            h_centers = [(a + b) / 2.0 for a, b in horizontal]
            v_centers = [(a + b) / 2.0 for a, b in vertical]
            row_spacings = [b - a for a, b in zip(h_centers, h_centers[1:]) if b - a > 2]
            col_spacings = [b - a for a, b in zip(v_centers, v_centers[1:]) if b - a > 2]

            # Таблицы только из текста или без границ часто дают повторяющиеся
            # полосы пикселей. Используем широкие участки, а не отдельные символы.
            row_bands = _groups([i for i, v in enumerate(row_fraction) if v >= 0.08], 3)
            col_bands = _groups([i for i, v in enumerate(col_fraction) if v >= 0.08], 3)
            row_band_spacings = [b[0] - a[1] for a, b in zip(row_bands, row_bands[1:])
                                 if b[0] - a[1] > 2]
            col_band_spacings = [b[0] - a[1] for a, b in zip(col_bands, col_bands[1:])
                                 if b[0] - a[1] > 2]
            line_row_consistency = _consistency(row_spacings)
            band_row_consistency = _consistency(row_band_spacings)
            line_col_consistency = _consistency(col_spacings)
            band_col_consistency = _consistency(col_band_spacings)
            repeated_rows = max(len(horizontal), len(row_bands))
            repeated_cols = max(len(vertical), len(col_bands))

            # Не смешивает признаки линий и текстовых полос. Если доступны оба,
            # учитывает более слабый признак оси, чтобы сильный его не скрыл.
            row_consistency = (
                band_row_consistency if len(horizontal) < 2 else
                line_row_consistency if len(row_bands) < 2 else
                min(line_row_consistency, band_row_consistency)
            )
            col_consistency = (
                band_col_consistency if len(vertical) < 2 else
                line_col_consistency if len(col_bands) < 2 else
                min(line_col_consistency, band_col_consistency)
            )

            # Проверяет диагонали обоих наклонов. Этот признак намеренно слабый:
            # он отмечает длинные прямые диагонали, но не распознаёт стрелки.
            diagonal_hits = {"positive": 0, "negative": 0}
            min_diagonal_length = max(8, min(width, height) // 5)
            for sign in (1, -1):
                for offset in range(-height + 1, width):
                    count = 0
                    total = 0
                    for y in range(height):
                        x = sign * y + offset
                        if 0 <= x < width:
                            total += 1
                            count += dark[y][x]
                    if total >= min_diagonal_length and count / total >= 0.45:
                        diagonal_hits["positive" if sign == 1 else "negative"] += 1
            diagonal_signal = sum(diagonal_hits.values()) >= 2
            row_axis_support = repeated_rows >= 3 and row_consistency >= 0.25
            col_axis_support = repeated_cols >= 3 and col_consistency >= 0.25
            # Для сетки таблицы нужны признаки по обеим осям. Проверка через ИЛИ
            # позволяла регулярным текстовым полосам одной оси выглядеть как сетка.
            rectangular_structure = row_axis_support and col_axis_support
            # Гармоническое среднее учитывает нулевую или слабую ось и не даёт
            # среднему арифметическому скрыть недостаток признаков.
            grid_coherence = _grid_coherence(row_consistency, col_consistency)
            # Это консервативная эвристика для диагональных признаков; она не
            # распознаёт полностью таблицы с перспективой или формой трапеции.
            perspective_grid_signal = bool(diagonal_signal and
                                           (repeated_rows >= 3 or repeated_cols >= 3))
            open_grid_evidence = (
                not perspective_grid_signal
                and _has_balanced_open_grid(horizontal, vertical, width, height, dark)
            )
            strong_grid = _has_strong_grid_evidence(
                rectangular_structure, grid_coherence, perspective_grid_signal
            ) or open_grid_evidence
            result.update({
                "status": "available",
                "pixel_width": original_width,
                "pixel_height": original_height,
                "analysis_width": width,
                "analysis_height": height,
                "horizontal_line_count": len(horizontal),
                "vertical_line_count": len(vertical),
                "row_band_count": len(row_bands),
                "column_band_count": len(col_bands),
                "repeated_row_boundaries": repeated_rows,
                "repeated_column_boundaries": repeated_cols,
                "line_row_consistency": round(line_row_consistency, 4),
                "band_row_consistency": round(band_row_consistency, 4),
                "line_column_consistency": round(line_col_consistency, 4),
                "band_column_consistency": round(band_col_consistency, 4),
                "row_height_consistency": round(row_consistency, 4),
                "column_width_consistency": round(col_consistency, 4),
                "grid_coherence": round(grid_coherence, 4),
                "rectangular_cell_structure": bool(rectangular_structure or open_grid_evidence),
                "strong_grid_evidence": bool(strong_grid),
                "open_grid_evidence": bool(open_grid_evidence),
                "perspective_grid_signal": bool(perspective_grid_signal),
                "diagonal_hits": diagonal_hits,
                "diagonal_signal": bool(diagonal_signal),
                "elongated_diagonal_structure": bool(diagonal_signal and width > height * 1.3),
                "evidence": [
                    f"horizontal_boundaries={repeated_rows}",
                    f"vertical_boundaries={repeated_cols}",
                    f"grid_coherence={grid_coherence:.3f}",
                    f"row_consistency={row_consistency:.3f}",
                    f"column_consistency={col_consistency:.3f}",
                    "balanced_open_grid" if open_grid_evidence else "no_balanced_open_grid",
                    "perspective_grid_heuristic" if perspective_grid_signal else "no_perspective_grid_heuristic",
                    "diagonal_structure_detected" if diagonal_signal else "no_strong_diagonal_structure",
                ],
            })
            return result
    except Exception as exc:
        result["reason"] = "image_decode_failed"
        result["error"] = type(exc).__name__
        return result
