"""Общие геометрические операции над прямоугольными областями."""

import math
from typing import Optional, Sequence, Tuple


BBox = Tuple[float, float, float, float]


def clip_bbox(
    bbox: Sequence[object],
    bounds: Sequence[float],
    min_size: float = 0.01,
) -> Optional[BBox]:
    """Нормализует bbox, обрезает его по границам и отклоняет вырожденные области."""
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
    min_x, min_y, max_x, max_y = bounds
    x0, x1 = max(min_x, min(max_x, x0)), max(min_x, min(max_x, x1))
    y0, y1 = max(min_y, min(max_y, y0)), max(min_y, min(max_y, y1))
    if x1 - x0 <= min_size or y1 - y0 <= min_size:
        return None
    return x0, y0, x1, y1


def bbox_area(bbox: Sequence[float]) -> float:
    """Возвращает положительную площадь bbox; пустые и обратные стороны дают ноль."""
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def bbox_intersection_area(first: Sequence[float], second: Sequence[float]) -> float:
    """Вычисляет площадь пересечения двух bbox."""
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def bbox_contains(
    outer: Sequence[float],
    inner: Sequence[float],
    tolerance: float = 0.0,
) -> bool:
    """Проверяет вложенность bbox с указанным допуском."""
    return (
        inner[0] >= outer[0] - tolerance
        and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance
        and inner[3] <= outer[3] + tolerance
    )
