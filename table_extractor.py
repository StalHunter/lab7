"""Извлечение содержимого обычных (векторных) таблиц с сохранением строк и столбцов.

Формат хранения таблицы в текстовом файле:
    | ячейка 1.1 | ячейка 1.2 |
    | ячейка 2.1 | ячейка 2.2 |
Одна строка таблицы = одна строка файла, ячейки разделены символом "|".
Перенос строки внутри ячейки заменяется пробелом. Пустая ячейка -> "".
"""

import os
import re
import sys

PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages")
if os.path.exists(PACKAGES_DIR) and PACKAGES_DIR not in sys.path:
    sys.path.insert(0, PACKAGES_DIR)

import fitz

ROW_Y_TOLERANCE = 3.0      # слова с близким центром по y попадают в одну строку
MIN_COLUMN_GAP = 8.0       # минимальный пустой промежуток между столбцами, pt


def _clean(value):
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()



EDGE_TOLERANCE = 1.5       # допуск при объединении близких линий сетки, pt
THIN_RECT = 2.5            # прямоугольник тоньше этого считается линией
COVER_RATIO = 0.8          # доля границы ячейки, которая должна быть закрыта линией


def _collect_segments(page, bbox):
    """Горизонтальные и вертикальные линии таблицы (линии и тонкие прямоугольники)."""
    clip = fitz.Rect(*bbox)
    clip = fitz.Rect(clip.x0 - 2, clip.y0 - 2, clip.x1 + 2, clip.y1 + 2)
    horizontal, vertical = [], []   # (y, x0, x1) и (x, y0, y1)

    def add_segment(x0, y0, x1, y1):
        if abs(y1 - y0) <= EDGE_TOLERANCE and abs(x1 - x0) > EDGE_TOLERANCE:
            horizontal.append(((y0 + y1) / 2, min(x0, x1), max(x0, x1)))
        elif abs(x1 - x0) <= EDGE_TOLERANCE and abs(y1 - y0) > EDGE_TOLERANCE:
            vertical.append(((x0 + x1) / 2, min(y0, y1), max(y0, y1)))

    for drawing in page.get_drawings():
        if not drawing["rect"].intersects(clip):
            continue
        for item in drawing["items"]:
            kind = item[0]
            if kind == "l":
                add_segment(item[1].x, item[1].y, item[2].x, item[2].y)
            elif kind == "re":
                rect = item[1]
                if rect.width <= THIN_RECT or rect.height <= THIN_RECT:
                    add_segment(rect.x0, rect.y0, rect.x1, rect.y1)
                else:  # рамка ячейки: четыре стороны
                    add_segment(rect.x0, rect.y0, rect.x1, rect.y0)
                    add_segment(rect.x0, rect.y1, rect.x1, rect.y1)
                    add_segment(rect.x0, rect.y0, rect.x0, rect.y1)
                    add_segment(rect.x1, rect.y0, rect.x1, rect.y1)
    return horizontal, vertical


def _cluster(values):
    values = sorted(values)
    clusters = []
    for value in values:
        if clusters and value - clusters[-1][-1] <= EDGE_TOLERANCE:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return [sum(c) / len(c) for c in clusters]


def _covered(segments, position, start, end):
    """Закрывает ли линия на координате position участок [start, end] не менее чем на COVER_RATIO."""
    length = end - start
    if length <= 0:
        return True
    covered = 0.0
    spans = sorted(
        (max(s0, start), min(s1, end))
        for pos, s0, s1 in segments
        if abs(pos - position) <= EDGE_TOLERANCE and s1 > start and s0 < end
    )
    last_end = start
    for s0, s1 in spans:
        s0 = max(s0, last_end)
        if s1 > s0:
            covered += s1 - s0
            last_end = s1
    return covered / length >= COVER_RATIO


def _join_words(words):
    """Собрать текст ячейки из слов: строки по y (с допуском), внутри строки - по x."""
    lines = []
    for word in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        center = (word[1] + word[3]) / 2
        if lines and abs(center - lines[-1]["y"]) <= ROW_Y_TOLERANCE:
            lines[-1]["words"].append(word)
        else:
            lines.append({"y": center, "words": [word]})
    return _clean(" ".join(
        w[4] for line in lines for w in sorted(line["words"], key=lambda w: w[0])
    ))


def _rows_from_grid(page, bbox):
    """Сетка по нарисованным линиям с учётом объединённых ячеек (rowspan/colspan).

    Текст объединённой ячейки записывается в её левую верхнюю клетку,
    остальные клетки объединения остаются пустыми.
    """
    horizontal, vertical = _collect_segments(page, bbox)
    xs = _cluster([x for x, _, _ in vertical])
    ys = _cluster([y for y, _, _ in horizontal])
    if len(xs) < 2 or len(ys) < 2:
        return []

    n_rows, n_cols = len(ys) - 1, len(xs) - 1
    parent = {(i, j): (i, j) for i in range(n_rows) for j in range(n_cols)}

    def find(cell):
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    for i in range(n_rows):
        for j in range(n_cols):
            if j + 1 < n_cols and not _covered(vertical, xs[j + 1], ys[i], ys[i + 1]):
                union((i, j), (i, j + 1))
            if i + 1 < n_rows and not _covered(horizontal, ys[i + 1], xs[j], xs[j + 1]):
                union((i, j), (i + 1, j))

    words = [w for w in page.get_text("words", clip=fitz.Rect(*bbox)) if w[4].strip()]
    groups = {}
    assigned = 0
    for word in words:
        cx, cy = (word[0] + word[2]) / 2, (word[1] + word[3]) / 2
        j = next((k for k in range(n_cols) if xs[k] - EDGE_TOLERANCE <= cx <= xs[k + 1] + EDGE_TOLERANCE), None)
        i = next((k for k in range(n_rows) if ys[k] - EDGE_TOLERANCE <= cy <= ys[k + 1] + EDGE_TOLERANCE), None)
        if i is None or j is None:
            continue
        groups.setdefault(find((i, j)), []).append(word)
        assigned += 1
    if not words or assigned / len(words) < COVER_RATIO:
        return []   # сетка не описывает таблицу - пусть сработают запасные способы

    rows = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    for root, group_words in groups.items():
        rows[root[0]][root[1]] = _join_words(group_words)
    rows = [row for row in rows if any(row)]
    # убрать столбцы, в которых нигде нет текста
    used = [j for j in range(n_cols) if any(row[j] for row in rows)]
    return [[row[j] for j in used] for row in rows]


def _rows_from_find_tables(page, bbox):
    """Основной способ: сетка по линиям таблицы (PyMuPDF find_tables)."""
    try:
        finder = page.find_tables(clip=fitz.Rect(*bbox))
    except Exception:
        return []
    tables = sorted(finder.tables, key=lambda t: (t.bbox[1], t.bbox[0]))
    rows = []
    for table in tables:
        for raw_row in table.extract():
            row = [_clean(cell) for cell in raw_row]
            if any(row):
                rows.append(row)
    return rows


def _rows_from_words(page, bbox):
    """Запасной способ (таблица без линий): строки по y, столбцы по пустым промежуткам по x."""
    words = page.get_text("words", clip=fitz.Rect(*bbox))
    words = [w for w in words if w[4].strip()]
    if not words:
        return []

    # 1. строки
    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines = []
    for word in words:
        center = (word[1] + word[3]) / 2
        if lines and abs(center - lines[-1]["y"]) <= ROW_Y_TOLERANCE:
            lines[-1]["words"].append(word)
            lines[-1]["y"] = (lines[-1]["y"] + center) / 2
        else:
            lines.append({"y": center, "words": [word]})

    # 2. границы столбцов: x-интервалы, не покрытые словами ни в одной строке
    intervals = sorted((w[0], w[2]) for w in words)
    merged = []
    for start, end in intervals:
        if merged and start - merged[-1][1] < MIN_COLUMN_GAP:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    separators = [(merged[i][1] + merged[i + 1][0]) / 2 for i in range(len(merged) - 1)]

    # 3. распределение слов по столбцам
    rows = []
    for line in lines:
        cells = [[] for _ in range(len(separators) + 1)]
        for word in sorted(line["words"], key=lambda w: w[0]):
            column = sum(1 for sep in separators if word[0] >= sep)
            cells[column].append(word[4])
        rows.append([_clean(" ".join(cell)) for cell in cells])
    return rows


def extract_table_rows(page, bbox):
    """Вернуть таблицу как список строк, каждая строка - список строк-ячеек."""
    rows = _rows_from_grid(page, bbox)
    if not rows:
        rows = _rows_from_find_tables(page, bbox)
    if not rows:
        rows = _rows_from_words(page, bbox)

    width = max((len(row) for row in rows), default=0)
    return [row + [""] * (width - len(row)) for row in rows]


def rows_to_text(rows):
    """Сериализация таблицы: одна строка таблицы - одна строка текста."""
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def expand_table_bbox(page, bbox, tolerance=3.0):
    """Достроить рамку таблицы по всем линиям, связанным с исходной областью.

    Кластеры рисунков из layout_extractor могут резать одну таблицу на части
    (например, вокруг строки с объединёнными ячейками). Добавляем к рамке все
    линии, которые касаются уже найденной области, пока она растёт.
    """
    page_rect = page.rect
    segments = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l":
                rect = fitz.Rect(
                    min(item[1].x, item[2].x), min(item[1].y, item[2].y),
                    max(item[1].x, item[2].x), max(item[1].y, item[2].y),
                )
            elif item[0] == "re":
                rect = fitz.Rect(item[1])
            else:
                continue
            if rect.width > 0.9 * page_rect.width and rect.height > 0.9 * page_rect.height:
                continue  # рамка страницы / фон
            segments.append(rect)

    current = fitz.Rect(*bbox)
    used = set()
    grew = True
    while grew:
        grew = False
        zone = fitz.Rect(current.x0 - tolerance, current.y0 - tolerance,
                         current.x1 + tolerance, current.y1 + tolerance)
        for index, rect in enumerate(segments):
            if index in used:
                continue
            if rect.x0 <= zone.x1 and rect.x1 >= zone.x0 and rect.y0 <= zone.y1 and rect.y1 >= zone.y0:
                used.add(index)
                if rect not in current:
                    current |= rect
                    grew = True
    return [current.x0, current.y0, current.x1, current.y1]