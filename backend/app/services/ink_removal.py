"""OpenCV ink removal — removes pen marks while preserving printed worksheet text."""

import io

import cv2
import numpy as np
from PIL import Image

from app.services.handwriting_classifier import (
    HANDWRITING_CERTAINTY,
    human_written_probability,
    is_human_written,
)

HEADER_SPLIT = 0.36
PRESERVE_BANDS = (
    (0.00, 0.108),
    (0.152, 0.176),
    (0.298, 0.338),
)
ANSWER_BANDS = (
    (0.108, 0.152),
    (0.176, 0.298),
)


def _bgr_from_bytes(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _bytes_from_bgr(bgr: np.ndarray, mime_type: str = "image/jpeg") -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    if mime_type == "image/png":
        pil.save(buf, format="PNG", optimize=True)
    else:
        pil.save(buf, format="JPEG", quality=95, optimize=True)
    return buf.getvalue()


def _colored_ink_mask(hsv: np.ndarray) -> np.ndarray:
    red1 = cv2.inRange(hsv, (0, 45, 30), (15, 255, 255))
    red2 = cv2.inRange(hsv, (165, 45, 30), (180, 255, 255))
    blue = cv2.inRange(hsv, (75, 25, 30), (145, 255, 255))
    cyan = cv2.inRange(hsv, (140, 25, 30), (180, 255, 255))
    green = cv2.inRange(hsv, (30, 25, 30), (90, 255, 255))
    return red1 | red2 | blue | cyan | green


def _binary_ink(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
    )


def _dedupe_lines(lines: list[int], min_gap: int = 8) -> list[int]:
    if not lines:
        return []
    merged = [lines[0]]
    for x in lines[1:]:
        if x - merged[-1] >= min_gap:
            merged.append(x)
    return merged


def _line_positions(projection: np.ndarray, length: int, ratio: float) -> list[int]:
    threshold = length * ratio * 255
    positions: list[int] = []
    in_line = False
    for i, value in enumerate(projection):
        if value > threshold:
            if not in_line:
                positions.append(i)
                in_line = True
        else:
            in_line = False
    return _dedupe_lines(positions)


def _grid_line_score(gray: np.ndarray, page_width: int) -> int:
    binary = _binary_ink(gray)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(page_width // 5, 30), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(gray.shape[0] // 8, 10)))
    h_count = len(_line_positions(cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk).sum(axis=1), page_width, 0.12))
    v_count = len(_line_positions(cv2.morphologyEx(binary, cv2.MORPH_OPEN, vk).sum(axis=0), gray.shape[1], 0.12))
    return h_count + v_count


def _compute_table_start_y(bgr: np.ndarray) -> int:
    """Y coordinate of the first table grid line (start of cleanable table body)."""
    h = bgr.shape[0]
    search_start = int(h * 0.30)
    gray = cv2.cvtColor(bgr[search_start:], cv2.COLOR_BGR2GRAY)
    _, h_lines, _ = _detect_grid(gray)
    if h_lines:
        return search_start + h_lines[0]
    return int(h * HEADER_SPLIT)


def _compute_header_split(bgr: np.ndarray) -> float:
    """
    Return split ratio when Q10/Q11 comprehension is above the tables.
    Return 0 when the image is table-only (Task 1 starts at the top).
    Split is placed at the first table grid line so row 1 is always cleaned.
    """
    h, w = bgr.shape[:2]
    if h < 40:
        return 0.0

    split_guess = int(h * HEADER_SPLIT)
    top_gray = cv2.cvtColor(bgr[:split_guess], cv2.COLOR_BGR2GRAY)
    bottom_gray = cv2.cvtColor(bgr[split_guess:], cv2.COLOR_BGR2GRAY)
    top_score = _grid_line_score(top_gray, w)
    bottom_score = _grid_line_score(bottom_gray, w)

    if bottom_score >= 8 and top_score / max(bottom_score, 1) < 0.45:
        return _compute_table_start_y(bgr) / h
    return 0.0


def _print_layer(gray: np.ndarray) -> np.ndarray:
    binary = _binary_ink(gray)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)


def _handwriting_mask(
    gray: np.ndarray,
    grid: np.ndarray | None = None,
    threshold: float = HANDWRITING_CERTAINTY,
) -> np.ndarray:
    """Ink scored as human-written: messy / not uniform printed type."""
    binary = _binary_ink(gray)
    if grid is not None:
        binary = cv2.subtract(binary, grid)

    cleaned = np.zeros_like(binary)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 8:
            continue
        if is_human_written(gray, labels, i, stats[i], threshold):
            cleaned[labels == i] = 255
            continue
        printed = _print_layer(gray)
        if printed[labels == i].mean() < 100 and area >= 40:
            prob = human_written_probability(gray, labels, i, stats[i])
            if prob >= max(0.55, threshold - 0.15):
                cleaned[labels == i] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.dilate(cleaned, kernel, iterations=1)


def _clean_cell(orig_cell: np.ndarray, cell_grid: np.ndarray | None = None) -> np.ndarray:
    """Keep printed text; white-out handwriting and colored marks."""
    out = orig_cell.copy()
    gray = cv2.cvtColor(orig_cell, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(orig_cell, cv2.COLOR_BGR2HSV)

    remove = _handwriting_mask(gray, cell_grid)
    remove = cv2.bitwise_or(remove, _colored_ink_mask(hsv))

    printed = _print_layer(gray)
    remove = cv2.bitwise_and(remove, cv2.bitwise_not(printed))

    paper = np.array([255, 255, 255], dtype=np.uint8)
    for c in range(3):
        ch = out[:, :, c]
        out[:, :, c] = np.where(remove > 0, paper[c], ch)

    return out


def _clean_cell_preserve_print(orig_cell: np.ndarray, cell_grid: np.ndarray | None = None) -> np.ndarray:
    """White cell interior; restore only printed worksheet text (not handwriting)."""
    h, w, _ = orig_cell.shape
    out = np.full((h, w, 3), 255, dtype=np.uint8)
    gray = cv2.cvtColor(orig_cell, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(orig_cell, cv2.COLOR_BGR2HSV)

    printed = _print_layer(gray)
    hw = _handwriting_mask(gray, cell_grid)
    colored = _colored_ink_mask(hsv)
    remove = cv2.bitwise_or(hw, colored)
    keep = cv2.bitwise_and(printed, cv2.bitwise_not(remove))

    for c in range(3):
        out[:, :, c] = np.where(keep > 0, orig_cell[:, :, c], 255)

    sw = max(int(w * 0.14), 16)
    write_end = max(int(w * 0.85), sw + 1)
    write_mask = np.zeros((h, w), dtype=np.uint8)
    write_mask[:, sw:write_end] = 255
    if cell_grid is not None:
        write_mask = cv2.bitwise_and(write_mask, cv2.bitwise_not(cell_grid))

    leftover = cv2.bitwise_and(_binary_ink(gray), write_mask)
    leftover = cv2.bitwise_and(leftover, cv2.bitwise_not(keep))
    out[leftover > 0] = 255

    return out


def _blank_cell(orig_cell: np.ndarray, keep_print_labels: bool = False) -> np.ndarray:
    """White cell keeping only printed row numbers (and optional right-edge labels)."""
    h, w, _ = orig_cell.shape
    out = np.full((h, w, 3), 255, dtype=np.uint8)
    sw = max(int(w * 0.18), 22)
    if sw >= w:
        return out

    gray = cv2.cvtColor(orig_cell, cv2.COLOR_BGR2GRAY)
    printed = _print_layer(gray)
    hsv = cv2.cvtColor(orig_cell, cv2.COLOR_BGR2HSV)

    left_print = printed[:, :sw]
    for c in range(3):
        out[:, :sw, c] = np.where(left_print > 0, orig_cell[:, :sw, c], 255)

    if keep_print_labels:
        rx = int(w * 0.72)
        right_print = printed[:, rx:]
        for c in range(3):
            out[:, rx:, c] = np.where(right_print > 0, orig_cell[:, rx:, c], out[:, rx:, c])

    return out


def _header_row_indices(h_lines: list[int], rh: int) -> set[int]:
    """Row indices for section titles (TASK 1 / TASK 2) and sub-headers."""
    if len(h_lines) < 2:
        return {0}

    gaps = [h_lines[i + 1] - h_lines[i] for i in range(len(h_lines) - 1)]
    median_gap = max(int(np.median(gaps)), 18)
    section_threshold = max(int(median_gap * 1.55), int(rh * 0.08))

    headers = {0}
    for i, gap in enumerate(gaps):
        if gap >= section_threshold:
            headers.add(i + 1)
            if i + 2 < len(h_lines):
                headers.add(i + 2)
    return headers


def _is_header_cell(y1: int, y2: int, h_lines: list[int], rh: int) -> bool:
    """Skip only section title rows (TASK 1 / TASK 2 / Part of Speech), not data rows."""
    if len(h_lines) < 2:
        return False

    row_h = max(int(np.median(np.diff(h_lines))), 18)
    gaps = [h_lines[i + 1] - h_lines[i] for i in range(len(h_lines) - 1)]
    median_gap = max(int(np.median(gaps)), 18)
    section_threshold = max(int(median_gap * 1.55), int(rh * 0.08))

    for i, gap in enumerate(gaps):
        if gap < section_threshold:
            continue
        title_y = h_lines[i + 1] + 2
        if abs(y1 - title_y) <= row_h // 2:
            return True
        if i + 2 < len(h_lines):
            sub_y = h_lines[i + 2] + 2
            if abs(y1 - sub_y) <= row_h // 2:
                return True
    return False


def _detect_grid(gray: np.ndarray) -> tuple[np.ndarray, list[int], list[int]]:
    rh, rw = gray.shape
    binary = _binary_ink(gray)
    h_len = max(rw // 10, 25)
    v_len = max(rh // 20, 8)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
    grid = cv2.bitwise_or(horizontal, vertical)
    h_lines = _line_positions(horizontal.sum(axis=1), rw, 0.16)
    v_lines = _line_positions(vertical.sum(axis=0), rh, 0.10)
    return grid, h_lines, v_lines


def _grid_cell_rects(h_lines: list[int], v_lines: list[int], rh: int, rw: int) -> list[tuple[int, int, int, int]]:
    rects: list[tuple[int, int, int, int]] = []
    if len(h_lines) < 2 or len(v_lines) < 2:
        return rects

    for ri in range(len(h_lines) - 1):
        y1 = min(h_lines[ri] + 2, rh - 1)
        y2 = max(h_lines[ri + 1] - 2, y1 + 1)
        if y2 - y1 < 8 or _is_header_cell(y1, y2, h_lines, rh):
            continue
        for ci in range(len(v_lines) - 1):
            x1 = min(v_lines[ci] + 2, rw - 1)
            x2 = max(v_lines[ci + 1] - 2, x1 + 1)
            if x2 - x1 < 12:
                continue
            rects.append((y1, y2, x1, x2))
    return rects


def _fallback_cell_rects(rh: int, rw: int) -> list[tuple[int, int, int, int]]:
    rects: list[tuple[int, int, int, int]] = []
    tables = ((0.02, 0.47, 10), (0.48, 0.98, 10))

    for t_top, t_bot, rows in tables:
        ty1, ty2 = int(rh * t_top), int(rh * t_bot)
        header_h = max(int((ty2 - ty1) * 0.13), 12)
        body_y1 = ty1 + header_h
        row_h = max((ty2 - body_y1) // rows, 5)
        col_w = rw // 2

        for row in range(rows):
            y1 = body_y1 + row * row_h + 1
            y2 = min(body_y1 + (row + 1) * row_h - 1, rh)
            if y2 - y1 < 4:
                continue
            for col in range(2):
                x1 = col * col_w + 2
                x2 = min((col + 1) * col_w - 2, rw)
                if x2 - x1 < 8:
                    continue
                rects.append((y1, y2, x1, x2))
    return rects


def _rect_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ay1, ay2, ax1, ax2 = a
    by1, by2, bx1, bx2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max((ax2 - ax1) * (ay2 - ay1), 1)
    return inter / area_a


def _dedupe_rects(rects: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    if not rects:
        return []

    ordered = sorted(rects, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    kept: list[tuple[int, int, int, int]] = []
    for rect in ordered:
        if any(_rect_overlap(rect, other) > 0.45 for other in kept):
            continue
        if any(abs(rect[0] - other[0]) < 6 and abs(rect[2] - other[2]) < 10 for other in kept):
            continue
        kept.append(rect)
    return kept


def _refine_wide_cells(rects: list[tuple[int, int, int, int]], rw: int) -> list[tuple[int, int, int, int]]:
    """Split wide table cells into sub-columns so handwriting cannot hide in label zones."""
    refined: list[tuple[int, int, int, int]] = []
    min_sub = max(int(rw * 0.08), 24)

    for y1, y2, x1, x2 in rects:
        cw = x2 - x1
        if cw <= int(rw * 0.34):
            refined.append((y1, y2, x1, x2))
            continue

        parts = 4 if cw > int(rw * 0.42) else 2
        step = max(cw // parts, min_sub)
        sx = x1 + 2
        while sx < x2 - min_sub:
            ex = min(sx + step, x2 - 2)
            if ex - sx >= min_sub:
                refined.append((y1, y2, sx, ex))
            sx = ex
    return refined


def _table_cell_rects(h_lines: list[int], v_lines: list[int], rh: int, rw: int) -> list[tuple[int, int, int, int]]:
    grid_rects = _refine_wide_cells(_grid_cell_rects(h_lines, v_lines, rh, rw), rw)
    if len(grid_rects) >= 8:
        return grid_rects
    return _dedupe_rects(grid_rects + _fallback_cell_rects(rh, rw))


def _apply_printed_layer(orig: np.ndarray, proc: np.ndarray) -> np.ndarray:
    """Restore computer-printed pixels from the original onto the processed image."""
    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    printed = _print_layer(gray)
    out = proc.copy()
    for c in range(3):
        out[:, :, c] = np.where(printed > 0, orig[:, :, c], out[:, :, c])
    return out


def _scrub_non_printed_ink(cell: np.ndarray, orig_cell: np.ndarray, hw_threshold: float = 0.58) -> np.ndarray:
    """Remove remaining ink that is not part of the printed layer."""
    out = cell.copy()
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    orig_gray = cv2.cvtColor(orig_cell, cv2.COLOR_BGR2GRAY)
    printed = _print_layer(orig_gray)
    hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)

    hw = _handwriting_mask(gray, threshold=hw_threshold)
    colored = _colored_ink_mask(hsv)
    stray = cv2.bitwise_and(_binary_ink(gray), cv2.bitwise_not(printed))
    remove = cv2.bitwise_or(cv2.bitwise_or(hw, colored), stray)
    remove = cv2.bitwise_and(remove, cv2.bitwise_not(printed))
    out[remove > 0] = 255
    return _apply_printed_layer(orig_cell, out)


def _page_ink_ratio(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float((gray < 220).mean())


def _clean_top_region(bgr_top: np.ndarray) -> np.ndarray:
    """Clean comprehension / answer lines: keep printed questions, erase handwriting."""
    orig = bgr_top.copy()
    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(orig, cv2.COLOR_BGR2HSV)
    printed = _print_layer(gray)

    hw = _handwriting_mask(gray, threshold=0.62)
    colored = _colored_ink_mask(hsv)
    remove = cv2.bitwise_or(hw, colored)
    remove = cv2.bitwise_and(remove, cv2.bitwise_not(printed))

    line_ink = cv2.bitwise_and(_answer_line_mask(gray), _binary_ink(gray))
    line_remove = cv2.bitwise_and(line_ink, cv2.bitwise_not(printed))
    remove = cv2.bitwise_or(remove, line_remove)

    out = _apply_mask(orig, remove, white_fill=True)
    return _apply_printed_layer(orig, out)


def _clean_table_region(bgr_table: np.ndarray, deep: bool = False) -> np.ndarray:
    orig = bgr_table.copy()
    gray = cv2.cvtColor(bgr_table, cv2.COLOR_BGR2GRAY)
    rh, rw = gray.shape

    grid, h_lines, v_lines = _detect_grid(gray)
    rects = _table_cell_rects(h_lines, v_lines, rh, rw)
    hw_threshold = 0.58 if deep else 0.65

    result = orig.copy()
    for y1, y2, x1, x2 in rects:
        cell = orig[y1:y2, x1:x2]
        cell_grid = grid[y1:y2, x1:x2] if grid is not None else None
        cleaned = _clean_cell_preserve_print(cell, cell_grid)
        if deep:
            cleaned = _scrub_non_printed_ink(cleaned, cell, hw_threshold=hw_threshold)
        result[y1:y2, x1:x2] = cleaned

    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
    colored = _colored_ink_mask(hsv)
    result[colored > 0] = 255

    margin_x = int(rw * 0.82)
    margin_mask = np.zeros((rh, rw), dtype=np.uint8)
    margin_mask[:, margin_x:] = _colored_ink_mask(hsv[:, margin_x:])
    result = _apply_mask(result, margin_mask, white_fill=True)

    result = _draw_grid_lines(result, h_lines, v_lines)
    return _remove_write_zone_specks(result, grid, deep=deep)


def _draw_grid_lines(
    bgr: np.ndarray,
    h_lines: list[int],
    v_lines: list[int],
) -> np.ndarray:
    """Redraw thin table borders without restoring handwriting from the original."""
    out = bgr.copy()
    rh, rw = out.shape[:2]
    black = (0, 0, 0)
    for y in h_lines:
        if 0 <= y < rh:
            out[y, :] = black
    for x in v_lines:
        if 0 <= x < rw:
            out[:, x] = black
    return out


def _remove_write_zone_specks(bgr: np.ndarray, grid: np.ndarray, deep: bool = False) -> np.ndarray:
    """Remove handwriting fragments left in table cell write areas."""
    out = bgr.copy()
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    binary = _binary_ink(gray)
    printed = _print_layer(gray)
    if grid is not None:
        binary = cv2.subtract(binary, grid)

    h, w = binary.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    sw = max(int(w * 0.14), 16)
    max_area = 900 if deep else 450
    hw_cutoff = 0.55 if deep else 0.62

    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        cx = x + stats[i, cv2.CC_STAT_WIDTH] / 2
        area = stats[i, cv2.CC_STAT_AREA]
        in_write_zone = sw <= cx <= w * 0.78
        is_printed = printed[labels == i].mean() > 110
        if not in_write_zone or is_printed:
            continue
        prob = human_written_probability(gray, labels, i, stats[i])
        if area <= max_area and prob >= hw_cutoff:
            out[labels == i] = 255
        elif area < 80 and not is_printed:
            out[labels == i] = 255

    return out


def _answer_line_mask(gray: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(gray, 40, 120)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=80,
        minLineLength=gray.shape[1] // 6, maxLineGap=30,
    )
    mask = np.zeros(gray.shape, dtype=np.uint8)
    if lines is None:
        return mask

    binary = _binary_ink(gray)
    for line in lines:
        coords = np.asarray(line).reshape(-1)
        x1, y1, x2, y2 = [int(v) for v in coords[:4]]
        if abs(y2 - y1) > 8:
            continue
        cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=20)

    on_lines = cv2.bitwise_and(binary, mask)
    return cv2.dilate(on_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=2)


def _answer_band_mask(bgr_band: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_band, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr_band, cv2.COLOR_BGR2GRAY)
    mask = cv2.bitwise_or(_colored_ink_mask(hsv), _handwriting_mask(gray))
    line_mask = cv2.bitwise_and(_answer_line_mask(gray), _handwriting_mask(gray))
    mask = cv2.bitwise_or(mask, line_mask)
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)


def _apply_mask(bgr: np.ndarray, mask: np.ndarray, radius: int = 3, white_fill: bool = False) -> np.ndarray:
    if mask.max() == 0:
        return bgr.copy()

    result = bgr.copy()
    if white_fill:
        result[mask > 0] = 255
        return result

    inpainted = cv2.inpaint(bgr, mask, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)
    result[mask > 0] = inpainted[mask > 0]
    return result


def _clean_top_from_original(bgr: np.ndarray) -> np.ndarray:
    h = bgr.shape[0]
    result = bgr.copy()

    for y0_ratio, y1_ratio in PRESERVE_BANDS:
        y0, y1 = int(h * y0_ratio), int(h * y1_ratio)
        if y1 > y0:
            result[y0:y1] = bgr[y0:y1]

    for i, (y0_ratio, y1_ratio) in enumerate(ANSWER_BANDS):
        y0, y1 = int(h * y0_ratio), int(h * y1_ratio)
        if y1 <= y0:
            continue
        band = bgr[y0:y1]
        mask = _answer_band_mask(band)
        result[y0:y1] = _apply_mask(band, mask, radius=3, white_fill=True)

    return result


def table_ink_ratio(bgr_table: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr_table, cv2.COLOR_BGR2GRAY)
    sw = int(bgr_table.shape[1] * 0.12)
    write = gray[:, sw:int(bgr_table.shape[1] * 0.85)]
    return float((write < 200).mean())


def extract_table_region_bytes(image_bytes: bytes, split_row: int) -> bytes:
    bgr = _bgr_from_bytes(image_bytes)
    return _bytes_from_bgr(bgr[split_row:])


def merge_table_ai_result(
    original_bytes: bytes,
    base_processed_bytes: bytes,
    table_ai_bytes: bytes,
    split_row: int,
) -> bytes:
    orig = _bgr_from_bytes(original_bytes)
    base = _bgr_from_bytes(base_processed_bytes)
    table = _bgr_from_bytes(table_ai_bytes)
    h, w = orig.shape[:2]
    target_h, target_w = h - split_row, w

    if table.shape[:2] != (target_h, target_w):
        table = cv2.resize(table, (target_w, target_h))

    merged = base.copy()
    if merged.shape[:2] != (h, w):
        merged = cv2.resize(merged, (w, h))
    merged[split_row:h] = table
    return merge_preserve_questions(original_bytes, _bytes_from_bgr(merged), split_row)


def merge_preserve_questions(
    original_bytes: bytes,
    processed_bytes: bytes,
    split_row: int | None = None,
) -> bytes:
    orig = _bgr_from_bytes(original_bytes)
    proc = _bgr_from_bytes(processed_bytes)
    h, w = orig.shape[:2]

    if proc.shape[:2] != (h, w):
        proc = cv2.resize(proc, (w, h))

    split = split_row if split_row is not None else int(h * _compute_header_split(orig))
    merged = proc.copy()

    if split > 0:
        merged[0:split] = _clean_top_region(orig[0:split])

    for y0_ratio, y1_ratio in PRESERVE_BANDS:
        y0, y1 = int(h * y0_ratio), int(h * y1_ratio)
        if y1 > y0:
            merged[y0:y1] = _apply_printed_layer(orig[y0:y1], merged[y0:y1])

    return _bytes_from_bgr(merged)


def clean_worksheet_opencv(original_bytes: bytes, deep: bool = False) -> tuple[bytes, int]:
    bgr = _bgr_from_bytes(original_bytes)
    split = int(bgr.shape[0] * _compute_header_split(bgr))
    orig_ink = _page_ink_ratio(bgr)

    if split > 0:
        bottom = _clean_table_region(bgr[split:].copy(), deep=deep)
        result = bgr.copy()
        result[split:] = bottom
    else:
        result = _clean_table_region(bgr.copy(), deep=deep)

    if orig_ink > 0.02 and _page_ink_ratio(result) < orig_ink * 0.12:
        result = bgr.copy()
        if split > 0:
            result[split:] = _clean_table_region(bgr[split:].copy(), deep=False)
        else:
            result = _clean_table_region(bgr.copy(), deep=False)

    out = merge_preserve_questions(original_bytes, _bytes_from_bgr(result), split)
    return out, split


def remove_ink(image_bytes: bytes, aggressive: bool = False) -> bytes:
    cleaned, _ = clean_worksheet_opencv(image_bytes, deep=aggressive)
    return cleaned
