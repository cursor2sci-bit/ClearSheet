"""Worksheet segmentation: printed vs handwriting vs diagrams, user-editable removal."""

import base64
import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

# Bump when detection pipeline changes — shown in /api/health and ai_debug.
DETECT_TUNE_VERSION = "tune-v33"

from app.services.ink_removal import (
    _answer_line_mask,
    _binary_ink,
    _bgr_from_bytes,
    _bytes_from_bgr,
    _colored_ink_mask,
    _detect_grid,
    _print_layer,
)
from app.services.handwriting_classifier import (
    AMBIGUOUS_PROTECT_MAX,
    ANSWER_LINE_OVERLAP,
    HANDWRITING_ANSWER_LINE_MIN,
    HANDWRITING_ANSWER_ZONE_MIN,
    HANDWRITING_FRAGMENT_MIN,
    HANDWRITING_SUGGEST_MIN,
    PRINT_CERTAINTY_THRESHOLD,
    PRINT_PROTECT_THRESHOLD,
    TABLE_CELL_OVERLAP,
    human_written_probability,
    is_confidently_printed,
    looks_like_printed_text,
    printed_certainty,
    removal_handwriting_score,
)


def _prep_worksheet_bgr(bgr: np.ndarray) -> np.ndarray:
    """Flatten uneven lighting on phone photos before ink detection."""
    h, w = bgr.shape[:2]
    if max(h, w) < 300:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    flat = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    k = max(31, (min(h, w) // 16) | 1)
    bg = cv2.medianBlur(gray, k)
    norm = cv2.divide(gray, bg, scale=255)
    return cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)


def _worksheet_ink(gray: np.ndarray, *, photo: bool = False) -> np.ndarray:
    """Conservative ink map — avoids shadow/fold blobs on camera photos."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    block = 21 if min(gray.shape[:2]) > 600 else 15
    c = 6 if photo else (11 if min(gray.shape[:2]) > 600 else 9)
    ink = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        c,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel, iterations=1)
    if photo:
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, close_k, iterations=1)
        ink = cv2.dilate(ink, kernel, iterations=1)
    return ink


def _solution_space_mask(
    gray: np.ndarray,
    printed_lines: np.ndarray,
    hard_protect: np.ndarray,
    *,
    photo: bool = False,
) -> np.ndarray:
    """Narrow writable strips around answer lines — not full question-text rows."""
    h, w = gray.shape
    answer_bands = _answer_bands(gray)
    question_body = _question_body_protect(gray, answer_bands, np.zeros((h, w), dtype=np.uint8))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 16))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
    out = cv2.dilate(answer_bands, vk, iterations=2)
    out = cv2.dilate(out, hk, iterations=1)

    if out.max() == 0:
        ink = _worksheet_ink(gray, photo=photo)
        y_start = int(h * 0.10)
        x_answer = int(w * 0.55)
        for y in range(y_start, h):
            if ink[y].sum() < 6:
                continue
            if float(printed_lines[y].mean()) > 120:
                continue
            if float(question_body[y].mean()) > 120:
                continue
            if float(hard_protect[y].mean()) > 200:
                continue
            # Narrow strip on the right (typical answer margin) — not full question rows.
            out[y, x_answer:] = 255
        out = cv2.dilate(out, vk, iterations=1)

    out = cv2.bitwise_and(out, cv2.bitwise_not(question_body))
    return out


def _row_has_long_print_run(row: np.ndarray, row_w: int) -> bool:
    """True when row ink looks like a full printed sentence (long contiguous run)."""
    if row_w <= 0:
        return False
    longest = 0
    current = 0
    threshold = max(int(row_w * 0.38), 28)
    for v in row:
        if v > 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    ink_cols = int(np.count_nonzero(row))
    return longest >= threshold and ink_cols >= int(row_w * 0.22)


def _photo_exam_answer_rows(
    gray: np.ndarray,
    question_body: np.ndarray,
    printed_lines: np.ndarray,
) -> np.ndarray:
    """Exam papers (MC/fill-in): sparse answer rows — not dense printed question lines."""
    h, w = gray.shape
    ink = _worksheet_ink(gray, photo=True)
    out = np.zeros((h, w), dtype=np.uint8)
    y_start = int(h * 0.06)
    x_margin = int(w * 0.06)
    row_w = max(w - x_margin, 1)
    for y in range(y_start, h):
        row = ink[y, x_margin:]
        ink_cols = int(np.count_nonzero(row))
        if ink_cols < 8:
            continue
        if ink_cols > int(row_w * 0.52):
            continue
        if _row_has_long_print_run(row, row_w):
            continue
        qb_row = float(question_body[y].mean())
        pl_row = float(printed_lines[y].mean())
        if qb_row > 215 and ink_cols < max(20, int(w * 0.04)):
            continue
        if pl_row > 240:
            continue
        out[y, x_margin:] = 255
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 22))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
    out = cv2.dilate(out, vk, iterations=1)
    out = cv2.dilate(out, hk, iterations=1)
    return cv2.bitwise_and(out, cv2.bitwise_not(question_body))


def _photo_writable_mask(
    gray: np.ndarray,
    answer_bands: np.ndarray,
    question_body: np.ndarray,
    printed_lines: np.ndarray,
) -> tuple[np.ndarray, bool, float]:
    """Broad pen-answer areas on camera photos. Returns (mask, broad_mode, exam_rows_pct)."""
    h, w = gray.shape
    bands_pct = _mask_pct(answer_bands)
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 32))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
    from_bands = cv2.dilate(answer_bands, vk, iterations=2)
    from_bands = cv2.dilate(from_bands, hk, iterations=1)
    # Wider answer margins — pen often sits just outside thin underline bands.
    vk_wide = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 48))
    hk_wide = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    wide_bands = cv2.dilate(answer_bands, vk_wide, iterations=2)
    wide_bands = cv2.dilate(wide_bands, hk_wide, iterations=2)

    broad_mode = bands_pct < 2.5
    print_guard = cv2.bitwise_or(question_body, printed_lines)
    exam_rows = _photo_exam_answer_rows(gray, question_body, printed_lines)
    exam_rows_pct = _mask_pct(exam_rows)
    use_exam_rows = exam_rows_pct > 0 and exam_rows_pct < 38.0
    if broad_mode:
        # English/Chinese/exam worksheets: row-based answer areas, not just underline bands.
        solution = _solution_space_mask(
            gray, printed_lines, print_guard, photo=True
        )
        zones = cv2.bitwise_or(from_bands, solution)
        if use_exam_rows:
            zones = cv2.bitwise_or(zones, exam_rows)
    elif from_bands.max() > 0:
        zones = from_bands
        if use_exam_rows and bands_pct < 8.0:
            zones = cv2.bitwise_or(zones, exam_rows)
    else:
        zones = np.zeros((h, w), dtype=np.uint8)
        zones[int(h * 0.10) :, :] = 255
        if use_exam_rows:
            zones = cv2.bitwise_or(zones, exam_rows)

    zones = cv2.bitwise_or(zones, wide_bands)
    zones = cv2.bitwise_and(zones, cv2.bitwise_not(question_body))
    zones = cv2.bitwise_and(zones, cv2.bitwise_not(printed_lines))
    return zones, broad_mode, exam_rows_pct


def _photo_strip_printed_remove(
    gray: np.ndarray,
    remove: np.ndarray,
    hard_protect: np.ndarray,
    printed_lines: np.ndarray,
    question_body: np.ndarray,
    *,
    broad_mode: bool = False,
    low_bands: bool = False,
    answer_bands: np.ndarray | None = None,
    writable: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Detect-only: drop highlighted components that are machine-printed."""
    if remove.max() == 0:
        return remove, 0
    out = remove.copy()
    stripped = 0
    w = gray.shape[1]
    relax = broad_mode and low_bands
    answer_bands = answer_bands if answer_bands is not None else np.zeros_like(remove)
    writable = writable if writable is not None else np.zeros_like(remove)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(remove)
    for i in range(1, num_labels):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        hw = human_written_probability(gray, labels, i, stats[i])
        pc = printed_certainty(gray, labels, i, stats[i])
        hard_hit = float(hard_protect[comp].mean())
        pl_hit = float(printed_lines[comp].mean())
        qb_hit = float(question_body[comp].mean())
        band_hit = float(answer_bands[comp].mean())
        write_hit = float(writable[comp].mean())
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])

        if (band_hit > 8 or write_hit > 10) and hw >= 0.03:
            continue
        if relax and hw >= 0.08:
            continue

        if looks_like_printed_text(gray, labels, i, stats[i]) and hw < (0.24 if relax else 0.36):
            out[comp] = 0
            stripped += 1
            continue
        if is_confidently_printed(
            gray, labels, i, stats[i], threshold=0.58 if relax else 0.54
        ) and hw < (0.26 if relax else 0.38):
            out[comp] = 0
            stripped += 1
            continue
        if hard_hit > (48 if relax else 32) and hw < (0.26 if relax else 0.38):
            out[comp] = 0
            stripped += 1
            continue
        if pl_hit > 22 and hw < 0.34:
            out[comp] = 0
            stripped += 1
            continue
        if qb_hit > 30 and hw < 0.40:
            out[comp] = 0
            stripped += 1
            continue
        if area < 180 and (looks_like_printed_text(gray, labels, i, stats[i]) or hard_hit > 22):
            if hw < 0.42:
                out[comp] = 0
                stripped += 1
                continue
        if bh <= 50 and bw >= max(10, int(w * 0.035)) and hw < 0.30:
            out[comp] = 0
            stripped += 1
    return out, stripped


def _photo_colored_pen_mask(
    hsv: np.ndarray,
    ink: np.ndarray,
    bgr: np.ndarray | None = None,
) -> np.ndarray:
    """Red / blue / green / maroon pen strokes on camera photos."""
    min_sat = 35
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, min_sat, 28), (22, 255, 255)),
        cv2.inRange(hsv, (155, min_sat, 28), (180, 255, 255)),
    )
    cool = cv2.bitwise_or(
        cv2.inRange(hsv, (80, min_sat, 25), (135, 255, 255)),
        cv2.inRange(hsv, (35, min_sat, 25), (85, 255, 255)),
    )
    colored = cv2.bitwise_and(cv2.bitwise_or(red, cool), ink)
    if bgr is not None:
        b, g, r = cv2.split(bgr)
        ri, gi, bi = r.astype(np.int16), g.astype(np.int16), b.astype(np.int16)
        maroon = (
            (ri > gi + 12)
            & (ri > bi + 12)
            & (r > 68)
            & (g < 110)
            & (b < 110)
        ).astype(np.uint8) * 255
        colored = cv2.bitwise_or(colored, cv2.bitwise_and(maroon, ink))
    return colored


def _photo_red_by_channel(
    bgr: np.ndarray,
    ink: np.ndarray,
    writable: np.ndarray,
    printed_lines: np.ndarray,
    question_body: np.ndarray,
) -> np.ndarray:
    """Dark red pen often reads as black in HSV — detect via R−gray channel excess."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(bgr)
    ri, gi, bi = r.astype(np.int16), g.astype(np.int16), b.astype(np.int16)
    gray16 = gray.astype(np.int16)
    red_excess = r.astype(np.int16) - gray16
    mask = (
        (red_excess > 2)
        & (ri > gi - 2)
        & (ri > bi - 2)
        & (r > 28)
    ).astype(np.uint8) * 255
    out = cv2.bitwise_and(mask, ink)
    out = cv2.bitwise_and(out, writable)
    out = cv2.bitwise_and(out, cv2.bitwise_not(printed_lines))
    return cv2.bitwise_and(out, cv2.bitwise_not(question_body))


def _photo_color_only_pen(
    bgr: np.ndarray,
    ink: np.ndarray,
    writable: np.ndarray,
    printed_lines: np.ndarray,
) -> np.ndarray:
    """Strong red signal intersected with ink — avoids flooding the writable zone."""
    b, g, r = cv2.split(bgr)
    ri, gi, bi = r.astype(np.int16), g.astype(np.int16), b.astype(np.int16)
    gray16 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    red_excess = r.astype(np.int16) - gray16
    chan = (
        (red_excess > 2)
        & (ri > gi)
        & (ri > bi)
        & (r > 30)
    ).astype(np.uint8) * 255
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv_red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 8, 22), (30, 255, 255)),
        cv2.inRange(hsv, (145, 8, 22), (180, 255, 255)),
    )
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab_red = ((lab[:, :, 1] > 132) & (lab[:, :, 0] > 30)).astype(np.uint8) * 255
    pen = cv2.bitwise_or(cv2.bitwise_or(chan, hsv_red), lab_red)
    pen = cv2.bitwise_and(pen, ink)
    pen = cv2.bitwise_and(pen, writable)
    return cv2.bitwise_and(pen, cv2.bitwise_not(printed_lines))


def _photo_broad_pen_mask(
    bgr: np.ndarray,
    ink: np.ndarray,
    writable: np.ndarray,
    printed_lines: np.ndarray,
    *,
    require_ink: bool = True,
) -> np.ndarray:
    """Aggressive pen capture when answer underlines are missing on camera photos."""
    b, g, r = cv2.split(bgr)
    ri, gi, bi = r.astype(np.int16), g.astype(np.int16), b.astype(np.int16)
    gray16 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    red_ink = (
        (ri > gi - 3)
        & (ri > bi - 3)
        & (r > 28)
        & (r.astype(np.int16) - gray16 > 1)
    ).astype(np.uint8) * 255
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab_red = ((lab[:, :, 1] > 130) & (lab[:, :, 0] > 32)).astype(np.uint8) * 255
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv_red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 8, 22), (28, 255, 255)),
        cv2.inRange(hsv, (148, 8, 22), (180, 255, 255)),
    )
    pen = cv2.bitwise_or(cv2.bitwise_or(red_ink, lab_red), hsv_red)
    if require_ink:
        pen = cv2.bitwise_and(pen, ink)
    pen = cv2.bitwise_and(pen, writable)
    return cv2.bitwise_and(pen, cv2.bitwise_not(printed_lines))


def _photo_colored_component_ok(
    gray: np.ndarray,
    labels: np.ndarray,
    component_id: int,
    stats_row: np.ndarray,
    printed_lines: np.ndarray,
    question_body: np.ndarray,
    *,
    trust_color: bool = False,
) -> bool:
    comp = labels == component_id
    hw = human_written_probability(gray, labels, component_id, stats_row)
    pl_hit = float(printed_lines[comp].mean())
    qb_hit = float(question_body[comp].mean())
    if trust_color:
        if looks_like_printed_text(gray, labels, component_id, stats_row) and hw < 0.16 and pl_hit > 58:
            return False
        if qb_hit > 72 and hw < 0.12 and pl_hit > 45:
            return False
        return True
    if looks_like_printed_text(gray, labels, component_id, stats_row) and hw < 0.32:
        return False
    if pl_hit > 42 and qb_hit > 32 and hw < 0.35:
        return False
    if pl_hit > 55 and hw < 0.38:
        return False
    if qb_hit > 50 and hw < 0.38:
        return False
    bw = int(stats_row[cv2.CC_STAT_WIDTH])
    bh = int(stats_row[cv2.CC_STAT_HEIGHT])
    if bh <= 50 and bw >= max(12, int(gray.shape[1] * 0.04)) and hw < 0.24:
        return False
    return True


def _photo_expand_near_colored(
    gray: np.ndarray,
    ink: np.ndarray,
    colored_remove: np.ndarray,
    writable: np.ndarray,
    printed_lines: np.ndarray,
    question_body: np.ndarray,
) -> np.ndarray:
    """Include pen strokes adjacent to colored ink (dark red reads as black in places)."""
    if colored_remove.max() == 0:
        return colored_remove
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out = colored_remove.copy()
    envelope = cv2.dilate(colored_remove, k, iterations=2)
    envelope = cv2.bitwise_and(envelope, writable)
    candidates = cv2.bitwise_and(ink, envelope)
    candidates = cv2.bitwise_and(candidates, cv2.bitwise_not(printed_lines))
    candidates = cv2.bitwise_and(candidates, cv2.bitwise_not(question_body))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidates)
    for i in range(1, num_labels):
        comp = labels == i
        if out[comp].any():
            continue
        if not _photo_colored_component_ok(
            gray, labels, i, stats[i], printed_lines, question_body, trust_color=True
        ):
            continue
        hw = human_written_probability(gray, labels, i, stats[i])
        if hw >= 0.09 or int(stats[i, cv2.CC_STAT_AREA]) >= 12:
            out[comp] = 255
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, close_k, iterations=1)
    return out


def _photo_drop_specks(
    remove: np.ndarray,
    colored_pen: np.ndarray,
    *,
    min_area: int = 10,
) -> np.ndarray:
    """Remove tiny isolated highlights that are not near colored pen ink."""
    if remove.max() == 0:
        return remove
    out = remove.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    colored_near = cv2.dilate(colored_pen, k, iterations=2)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(remove)
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area:
            continue
        comp = labels == i
        if not np.any(colored_near[comp]):
            out[comp] = 0
    return out


def _looks_like_camera_photo(bgr: np.ndarray) -> bool:
    """Phone photos: dark borders, uneven lighting, or a bright paper sheet in frame."""
    h, w = bgr.shape[:2]
    if max(h, w) < 400:
        return False
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    margin = max(2, min(h, w) // 35)
    edge = np.concatenate(
        [
            gray[:margin, :].ravel(),
            gray[-margin:, :].ravel(),
            gray[:, :margin].ravel(),
            gray[:, -margin:].ravel(),
        ]
    )
    if float(edge.mean()) < 190:
        return True
    k = max(31, (min(h, w) // 12) | 1)
    bg = cv2.medianBlur(gray, k)
    if float(cv2.absdiff(gray, bg).mean()) > 10:
        return True
    center = gray[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]
    if center.size and float(center.mean()) > 155 and float(edge.mean()) > 115:
        return True
    return False


def _rank_cap_remove_mask(
    gray: np.ndarray,
    hsv: np.ndarray,
    printed_lines: np.ndarray,
    hard_protect: np.ndarray,
    grid: np.ndarray | None,
    *,
    max_pct: float = 20.0,
) -> np.ndarray:
    """Keep highest-scoring handwriting blobs until a page-coverage budget."""
    h, w = gray.shape
    ink = _worksheet_ink(gray)
    write_zone = _table_write_zone(h, w, grid)
    answer_bands = _answer_bands(gray)
    budget = int(h * w * max_pct / 100.0)
    scored: list[tuple[float, int]] = []
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    for i in range(1, num_labels):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        hard_hit = float(hard_protect[comp].mean())
        if hard_hit > 88:
            continue
        if hard_hit > 52 and looks_like_printed_text(gray, labels, i, stats[i]):
            continue
        if float(printed_lines[comp].mean()) > 55:
            continue
        if _component_on_printed_line(comp, printed_lines) and hard_hit > 35:
            continue
        if looks_like_printed_text(gray, labels, i, stats[i]):
            continue
        band_overlap = float(answer_bands[comp].mean())
        in_zone = _in_removal_zone(comp, answer_bands, write_zone)
        score = removal_handwriting_score(
            gray,
            labels,
            i,
            stats[i],
            in_answer_zone=in_zone,
            answer_band_overlap=band_overlap,
        )
        y = int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] // 2)
        if y > h * 0.14:
            score += 0.08
        scored.append((score, i))
    scored.sort(reverse=True)
    out = np.zeros((h, w), dtype=np.uint8)
    used = 0
    for score, i in scored:
        if score < HANDWRITING_FRAGMENT_MIN:
            break
        area = int(stats[i, cv2.CC_STAT_AREA])
        if used + area > budget:
            continue
        out[labels == i] = 255
        used += area
    return out


def _trim_remove_mask_budget(
    gray: np.ndarray,
    remove: np.ndarray,
    *,
    max_pct: float = 15.0,
    colored_pen: np.ndarray | None = None,
    hard_protect: np.ndarray | None = None,
    question_body: np.ndarray | None = None,
    printed_lines: np.ndarray | None = None,
    solution: np.ndarray | None = None,
) -> np.ndarray:
    """Trim remove mask — always keep colored pen; drop printed-question false positives."""
    if remove.max() == 0:
        return remove
    h, w = gray.shape
    budget = int(h * w * max_pct / 100.0)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(remove)
    colored_pen = colored_pen if colored_pen is not None else np.zeros((h, w), np.uint8)
    hard_protect = hard_protect if hard_protect is not None else np.zeros((h, w), np.uint8)
    question_body = question_body if question_body is not None else np.zeros((h, w), np.uint8)
    printed_lines = printed_lines if printed_lines is not None else np.zeros((h, w), np.uint8)
    solution = solution if solution is not None else np.zeros((h, w), np.uint8)

    scored: list[tuple[float, int, int, bool]] = []
    for i in range(1, num_labels):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 3:
            continue
        hw = human_written_probability(gray, labels, i, stats[i])
        hard_hit = float(hard_protect[comp].mean())
        qb_hit = float(question_body[comp].mean())
        is_colored = float(colored_pen[comp].mean()) > 18
        in_solution = float(solution[comp].mean()) > 20

        if (
            not is_colored
            and looks_like_printed_text(gray, labels, i, stats[i])
            and hw < 0.38
        ):
            continue
        if not is_colored and hard_hit > 62 and qb_hit > 38 and hw < 0.32:
            continue
        if not is_colored and hard_hit > 78 and hw < 0.42:
            continue

        score = removal_handwriting_score(
            gray,
            labels,
            i,
            stats[i],
            in_answer_zone=in_solution,
            answer_band_overlap=float(solution[comp].mean()),
        )
        if is_colored:
            score += 0.55
        if in_solution:
            score += 0.12
        if hard_hit > 45:
            score -= 0.25
        if qb_hit > 42:
            score -= 0.15
        scored.append((score + area * 0.00008, i, area, is_colored))

    scored.sort(reverse=True)
    out = np.zeros((h, w), dtype=np.uint8)
    used = 0
    for _, i, area, is_colored in scored:
        if not is_colored and used + area > budget:
            continue
        if is_colored and used + area > int(budget * 1.15):
            continue
        out[labels == i] = 255
        used += area
    return out if out.max() > 0 else remove


def _photo_filter_remove_false_positives(
    gray: np.ndarray,
    remove: np.ndarray,
    hard_protect: np.ndarray,
    question_body: np.ndarray,
    printed_lines: np.ndarray,
    colored_pen: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Drop highlighted printed question strokes; keep colored pen answers."""
    if remove.max() == 0:
        return remove, 0
    out = remove.copy()
    stripped = 0
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(out)
    for i in range(1, num_labels):
        comp = labels == i
        hw = human_written_probability(gray, labels, i, stats[i])
        hard_hit = float(hard_protect[comp].mean())
        qb_hit = float(question_body[comp].mean())
        pl_hit = float(printed_lines[comp].mean())
        is_colored = float(colored_pen[comp].mean()) > 22
        if is_colored:
            continue
        if looks_like_printed_text(gray, labels, i, stats[i]) and hw < 0.40:
            out[comp] = 0
            stripped += 1
            continue
        if hard_hit > 58 and qb_hit > 35 and hw < 0.34:
            out[comp] = 0
            stripped += 1
            continue
        if pl_hit > 48 and hard_hit > 40 and hw < 0.30:
            out[comp] = 0
            stripped += 1
    return out, stripped


def _photo_recover_missed_answers(
    gray: np.ndarray,
    remove: np.ndarray,
    ink: np.ndarray,
    colored_pen: np.ndarray,
    hard_protect: np.ndarray,
    writable: np.ndarray,
    printed_lines: np.ndarray,
    answer_bands: np.ndarray,
    question_body: np.ndarray,
    *,
    low_bands: bool = False,
    broad_mode: bool = False,
) -> tuple[np.ndarray, int]:
    """Pick up pen strokes in answer zones that hard_protect / strip filters dropped."""
    if _mask_pct(remove) >= 10.0:
        return remove, 0
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 24))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))
    answer_zone = cv2.dilate(answer_bands, vk, iterations=2)
    answer_zone = cv2.dilate(answer_zone, hk, iterations=1)
    if _mask_pct(writable) <= 55 and not broad_mode:
        near_bands = cv2.dilate(answer_bands, vk, iterations=3)
        near_writable = cv2.bitwise_and(writable, near_bands)
        near_writable = cv2.bitwise_and(near_writable, cv2.bitwise_not(question_body))
        near_writable = cv2.bitwise_and(near_writable, cv2.bitwise_not(printed_lines))
        answer_zone = cv2.bitwise_or(answer_zone, near_writable)
    candidates = cv2.bitwise_and(ink, answer_zone)
    candidates = cv2.bitwise_and(candidates, cv2.bitwise_not(printed_lines))
    candidates = cv2.bitwise_and(candidates, cv2.bitwise_not(remove))
    candidates = cv2.bitwise_and(candidates, cv2.bitwise_not(question_body))
    if candidates.max() == 0:
        return remove, 0
    out = remove.copy()
    added = 0
    hw_min = 0.16 if (low_bands or broad_mode) else 0.12
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidates)
    for i in range(1, num_labels):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 3 or area > int(gray.size * 0.04):
            continue
        band_hit = float(answer_bands[comp].mean())
        write_hit = float(writable[comp].mean())
        qb_hit = float(question_body[comp].mean())
        hard_hit = float(hard_protect[comp].mean())
        on_answer = band_hit > 18 or (write_hit > 18 and band_hit > 6)
        hw = human_written_probability(gray, labels, i, stats[i])
        is_colored = float(colored_pen[comp].mean()) > 15
        is_printed = looks_like_printed_text(gray, labels, i, stats[i])
        if qb_hit > 45 and band_hit < 10 and not is_colored and hw < 0.14:
            continue
        if is_printed and hw < 0.18 and not is_colored:
            continue
        if hard_hit > 35 and not is_colored and hw < 0.24:
            continue
        if is_colored or (on_answer and hw >= hw_min) or hw >= hw_min + 0.02:
            out[comp] = 255
            added += 1
        elif band_hit > 24 and write_hit > 28 and hw >= hw_min - 0.05:
            out[comp] = 255
            added += 1
    return out, added


def _filter_colored_handwriting_only(
    gray: np.ndarray,
    colored_remove: np.ndarray,
    hard_protect: np.ndarray,
    answer_bands: np.ndarray,
) -> np.ndarray:
    """Drop colored blobs that sit on machine-printed text (JPG false red on gray print)."""
    if colored_remove.max() == 0:
        return colored_remove
    out = np.zeros_like(colored_remove)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(colored_remove)
    for i in range(1, num_labels):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 2:
            continue
        hw = human_written_probability(gray, labels, i, stats[i])
        hard_hit = float(hard_protect[comp].mean())
        band_hit = float(answer_bands[comp].mean())
        if hard_hit > 42 and hw < 0.20 and band_hit < 18:
            continue
        if looks_like_printed_text(gray, labels, i, stats[i]) and hw < 0.24:
            continue
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bh <= 44 and bw >= max(14, int(gray.shape[1] * 0.05)) and hw < 0.20:
            continue
        out[comp] = 255
    return out


def _clip_remove_from_printed(
    remove: np.ndarray,
    hard_protect: np.ndarray,
    printed_lines: np.ndarray,
    question_body: np.ndarray,
    diagram: np.ndarray | None = None,
    *,
    colored_pen: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Pixel-level guard: never mark printed question ink or diagrams for removal."""
    if remove.max() == 0:
        return remove, 0
    before = int((remove > 0).sum())
    safe = cv2.bitwise_and(remove, cv2.bitwise_not(hard_protect))
    safe = cv2.bitwise_and(safe, cv2.bitwise_not(printed_lines))
    safe = cv2.bitwise_and(safe, cv2.bitwise_not(question_body))
    if diagram is not None and diagram.size:
        safe = cv2.bitwise_and(safe, cv2.bitwise_not(diagram))
    return safe, before - int((safe > 0).sum())


def _photo_final_scrub_remove(
    gray: np.ndarray,
    remove: np.ndarray,
    hard_protect: np.ndarray,
    printed_lines: np.ndarray,
    question_body: np.ndarray,
    answer_bands: np.ndarray,
    colored_pen: np.ndarray,
    diagram: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Last pass: clip printed pixels and drop printed-looking remove blobs."""
    if remove.max() == 0:
        return remove, 0, 0
    clipped, clip_px = _clip_remove_from_printed(
        remove,
        hard_protect,
        printed_lines,
        question_body,
        diagram,
    )
    stripped, n = _strip_printed_components(
        gray, clipped, min_hw=0.26, answer_bands=answer_bands
    )
    stripped = cv2.bitwise_and(stripped, cv2.bitwise_not(printed_lines))
    stripped = cv2.bitwise_and(stripped, cv2.bitwise_not(question_body))
    stripped = cv2.bitwise_and(stripped, cv2.bitwise_not(hard_protect))
    return stripped, clip_px, n


def _strip_printed_components(
    gray: np.ndarray,
    remove: np.ndarray,
    *,
    min_hw: float = 0.32,
    answer_bands: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Drop remove blobs that still look like machine-printed text."""
    if remove.max() == 0:
        return remove, 0
    out = remove.copy()
    stripped = 0
    answer_bands = answer_bands if answer_bands is not None else np.zeros_like(remove)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(out)
    for i in range(1, num_labels):
        comp = labels == i
        hw = human_written_probability(gray, labels, i, stats[i])
        band_hit = float(answer_bands[comp].mean())
        if band_hit > 40 and hw >= 0.22:
            continue
        if looks_like_printed_text(gray, labels, i, stats[i]) and hw < min_hw:
            out[comp] = 0
            stripped += 1
            continue
        if (
            is_confidently_printed(gray, labels, i, stats[i], threshold=0.52)
            and hw < min_hw + 0.08
        ):
            out[comp] = 0
            stripped += 1
    return out, stripped


@dataclass
class WorksheetAnalysis:
    width: int
    height: int
    remove_mask_png: bytes
    diagram_mask_png: bytes
    preview_png: bytes
    printed_pct: float
    handwriting_pct: float
    diagram_pct: float
    to_remove_pct: float
    has_diagrams: bool
    ai_segmentation_used: bool = False
    ai_debug: dict | None = None
    opencv_remove_pct: float = 0.0


def _thin_underline_mask(gray: np.ndarray) -> np.ndarray:
    """Detect blank underlines only — thin wide strokes, not printed text rows."""
    h, w = gray.shape
    binary = _binary_ink(gray)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 4, 28), 1))
    thin = cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk)

    out = np.zeros_like(binary)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thin)
    min_width = max(int(w * 0.06), 36)
    for i in range(1, num_labels):
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if bh <= 6 and bw >= min_width and area >= 24:
            out[labels == i] = 255
    return out


def _answer_bands(gray: np.ndarray) -> np.ndarray:
    """Narrow bands around blank underlines — not full question text rows."""
    underline = _thin_underline_mask(gray)
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 14))
    bands = cv2.dilate(underline, vk, iterations=1)
    if bands.max() == 0:
        line_ink = cv2.bitwise_and(_answer_line_mask(gray), _binary_ink(gray))
        bands = cv2.dilate(
            line_ink,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 12)),
            iterations=1,
        )
    return bands


def _table_write_zone(h: int, w: int, grid: np.ndarray | None) -> np.ndarray:
    """Table cell interiors only (not the whole page). Empty when no table grid."""
    zone = np.zeros((h, w), dtype=np.uint8)
    if grid is None or grid.size == 0 or grid.max() == 0:
        return zone

    coords = cv2.findNonZero(grid)
    if coords is None:
        return zone

    x, y, gw, gh = cv2.boundingRect(coords)
    row_num_w = max(int(w * 0.12), 14)
    cell_left = min(x + row_num_w, x + gw - 1)
    if cell_left >= x + gw:
        return zone

    zone[y : y + gh, cell_left : x + gw] = 255
    return cv2.bitwise_and(zone, cv2.bitwise_not(grid))


def _group_text_line_bands(row_indices: np.ndarray, gap: int = 10) -> list[tuple[int, int]]:
    if len(row_indices) == 0:
        return []
    bands: list[tuple[int, int]] = []
    start = int(row_indices[0])
    prev = int(row_indices[0])
    for row in row_indices[1:]:
        row = int(row)
        if row - prev > gap:
            bands.append((start, prev))
            start = row
        prev = row
    bands.append((start, prev))
    return bands


def _printed_line_mask(
    gray: np.ndarray,
    write_zone: np.ndarray,
    answer_bands: np.ndarray,
) -> np.ndarray:
    """
    Detect machine-printed text at line level (paragraphs, questions).
    More reliable than single-letter connected components.
    """
    h, w = gray.shape
    binary = _binary_ink(gray)
    print_layer = _print_layer(gray)
    out = np.zeros_like(binary)

    row_sums = binary.sum(axis=1)
    ink_rows = np.where(row_sums > max(w * 0.012, 8))[0]
    for y0, y1 in _group_text_line_bands(ink_rows):
        band_bin = binary[y0 : y1 + 1]
        band_print = print_layer[y0 : y1 + 1]
        ink = band_bin > 0
        if not ink.any():
            continue

        print_ratio = float(band_print[ink].mean()) / 255.0
        cols_with_ink = int(np.sum(band_bin.sum(axis=0) > 0))
        span = cols_with_ink / max(w, 1)
        line_h = y1 - y0 + 1
        in_cell = write_zone.max() > 0 and float(write_zone[y0 : y1 + 1].mean()) > 100
        on_answer = float(answer_bands[y0 : y1 + 1].mean()) > 90

        if in_cell:
            # Printed row labels / headers inside table cells
            if print_ratio >= 0.65 and span < 0.40:
                out[y0 : y1 + 1] = cv2.bitwise_or(out[y0 : y1 + 1], band_print)
            continue

        if on_answer:
            if print_ratio >= 0.40 and span >= 0.10:
                out[y0 : y1 + 1] = cv2.bitwise_or(out[y0 : y1 + 1], band_print)
            elif print_ratio >= 0.18 and span >= 0.06 and line_h <= 52:
                # Printed question wording overlapping an underline band
                out[y0 : y1 + 1] = cv2.bitwise_or(out[y0 : y1 + 1], band_bin)
            continue

        # Question paragraphs and instructions (not on underlines)
        if print_ratio >= 0.22 and span >= 0.06 and line_h <= 56:
            out[y0 : y1 + 1] = cv2.bitwise_or(out[y0 : y1 + 1], band_bin)
        elif print_ratio >= 0.45:
            out[y0 : y1 + 1] = cv2.bitwise_or(out[y0 : y1 + 1], band_print)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.dilate(out, kernel, iterations=1)


def _question_body_protect(
    gray: np.ndarray,
    answer_bands: np.ndarray,
    write_zone: np.ndarray,
) -> np.ndarray:
    """Protect wide printed question / instruction lines (not blank answer strips)."""
    h, w = gray.shape
    binary = _binary_ink(gray)
    out = np.zeros_like(binary)
    row_sums = binary.sum(axis=1)
    ink_rows = np.where(row_sums > max(w * 0.012, 8))[0]

    for y0, y1 in _group_text_line_bands(ink_rows):
        band = binary[y0 : y1 + 1]
        if not band.any():
            continue
        cols_with_ink = int(np.sum(band.sum(axis=0) > 0))
        span = cols_with_ink / max(w, 1)
        line_h = y1 - y0 + 1
        in_cell = write_zone.max() > 0 and float(write_zone[y0 : y1 + 1].mean()) > 100
        on_answer = float(answer_bands[y0 : y1 + 1].mean()) > 85

        if in_cell:
            continue
        print_layer = _print_layer(gray[y0 : y1 + 1])
        print_ratio = float(print_layer[band > 0].mean()) / 255.0 if band.any() else 0.0

        # Dense English/Chinese question lines (shorter span than math worksheets)
        if span >= 0.06 and line_h >= 6 and line_h <= 64:
            if print_ratio >= 0.18 or span >= 0.14:
                if not on_answer or span >= 0.18:
                    out[y0 : y1 + 1] = cv2.bitwise_or(out[y0 : y1 + 1], band)
        elif span >= 0.14 and line_h >= 7 and line_h <= 64:
            if not on_answer or span >= 0.20:
                out[y0 : y1 + 1] = cv2.bitwise_or(out[y0 : y1 + 1], band)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.dilate(out, kernel, iterations=1)


def _component_on_printed_line(comp_mask: np.ndarray, printed_lines: np.ndarray) -> bool:
    total = int(comp_mask.sum())
    if total == 0:
        return False
    on_line = int((comp_mask & (printed_lines > 0)).sum())
    return on_line / total >= 0.45


def _on_answer_line(comp_mask: np.ndarray, answer_bands: np.ndarray) -> bool:
    total = int(comp_mask.sum())
    if total == 0:
        return False
    on_band = int((comp_mask & (answer_bands > 0)).sum())
    if on_band / total < 0.50:
        return False
    return float(answer_bands[comp_mask].mean()) > ANSWER_LINE_OVERLAP


def _in_table_cell(comp_mask: np.ndarray, write_zone: np.ndarray) -> bool:
    if write_zone.max() == 0:
        return False
    return float(write_zone[comp_mask].mean()) > TABLE_CELL_OVERLAP


def _in_removal_zone(
    comp_mask: np.ndarray,
    answer_bands: np.ndarray,
    write_zone: np.ndarray,
) -> bool:
    """True only on underlines or inside table cell interiors — not all question text."""
    return _on_answer_line(comp_mask, answer_bands) or _in_table_cell(
        comp_mask, write_zone
    )


def _component_in_answer_area(
    comp_mask: np.ndarray,
    answer_bands: np.ndarray,
    write_zone: np.ndarray,
) -> bool:
    """Alias used by protect logic — same as removal zone."""
    return _in_removal_zone(comp_mask, answer_bands, write_zone)


def _question_number_mask(
    gray: np.ndarray,
    grid: np.ndarray | None,
    answer_bands: np.ndarray,
    write_zone: np.ndarray,
) -> np.ndarray:
    """
    Protect question / row numbers that belong to the worksheet — not student answers.

    Rule 3: numbers about the question (row index, Q labels) but not fill-in answers.
    """
    h, w = gray.shape
    binary = _binary_ink(gray)
    protect = np.zeros_like(binary)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 3 or area > 900:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx = x + bw / 2
        comp = labels == i

        if _component_in_answer_area(comp, answer_bands, write_zone):
            continue

        # Table row numbers in the left index column
        if cx < w * 0.12 and bh <= 55 and bw <= 70:
            protect[comp] = 255
            continue

        # Question prefix at line start ("10.", "Q10")
        if x < w * 0.14 and bh <= 38 and bw <= 55 and area <= 450:
            protect[comp] = 255
            continue

        # Small printed digit clusters next to question text, not in write zone
        if (
            cx < w * 0.20
            and bh <= 42
            and bw <= 80
            and printed_certainty(gray, labels, i, stats[i]) >= 0.65
        ):
            protect[comp] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.dilate(protect, kernel, iterations=1)


def _confidently_printed_mask(
    gray: np.ndarray,
    answer_bands: np.ndarray,
    write_zone: np.ndarray,
    threshold: float = PRINT_CERTAINTY_THRESHOLD,
) -> np.ndarray:
    """
    Rule 1: protect printed words only when printed certainty >= threshold (default 80%).
    """
    binary = _binary_ink(gray)
    protect = np.zeros_like(binary)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        comp = labels == i

        if not is_confidently_printed(gray, labels, i, stats[i], threshold):
            continue

        if _component_in_answer_area(comp, answer_bands, write_zone):
            continue

        protect[comp] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.dilate(protect, kernel, iterations=1)


def _patch_text_row_ratio(binary: np.ndarray) -> float:
    """Share of rows that look like printed text lines inside a patch."""
    if binary.size == 0:
        return 0.0
    min_cols = max(int(binary.shape[1] * 0.02), 4)
    text_rows = int((binary.sum(axis=1) > min_cols).sum())
    return text_rows / max(binary.shape[0], 1)


def _patch_ink_spreads_2d(binary: np.ndarray) -> bool:
    """True when ink occupies a 2D region (figures), not a single text row."""
    h, w = binary.shape
    if h < 8 or w < 8:
        return False
    row_active = int((binary.sum(axis=1) > 0).sum())
    col_active = int((binary.sum(axis=0) > 0).sum())
    return row_active >= max(int(h * 0.10), 6) and col_active >= max(int(w * 0.10), 6)


def _patch_looks_like_text_bands(binary: np.ndarray) -> bool:
    """True when ink rows resemble sentence/text lines (not sparse figure strokes)."""
    h, w = binary.shape
    if h < 8 or w < 8:
        return False
    min_cols = max(int(w * 0.02), 4)
    spans: list[float] = []
    for y in range(h):
        row = binary[y]
        if int(row.sum()) <= min_cols:
            continue
        cols = np.where(row > 0)[0]
        spans.append(len(cols) / max(w, 1))
    if len(spans) < 2:
        return False
    span_mean = float(np.mean(spans))
    span_std = float(np.std(spans))
    if len(spans) >= 3 and span_mean > 0.10 and span_std < 0.14:
        return True
    if len(spans) >= 2 and span_mean > 0.22 and span_std < 0.18:
        return True
    return False


def _patch_looks_like_character_text(binary: np.ndarray) -> bool:
    """True for multi-row character grids (printed/handwritten sentences)."""
    h, w = binary.shape
    min_cols = max(int(w * 0.015), 3)
    active = [y for y in range(h) if int(binary[y].sum()) > min_cols]
    if len(active) < max(int(h * 0.16), 8):
        return False
    thin_rows = 0
    for y in active:
        cols = int((binary[y] > 0).sum())
        if 3 <= cols <= max(int(w * 0.50), 24):
            thin_rows += 1
    return thin_rows / len(active) > 0.50


def _diagram_axis_regions(gray: np.ndarray, grid: np.ndarray | None) -> np.ndarray:
    """Detect graph/figure regions from perpendicular axis-like line pairs."""
    h, w = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 32, 115)
    if grid is not None and grid.size:
        edges = cv2.bitwise_and(edges, cv2.bitwise_not(grid))

    min_len = max(40, min(h, w) // 14)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=48,
        minLineLength=min_len,
        maxLineGap=12,
    )
    if lines is None:
        return np.zeros((h, w), dtype=np.uint8)

    horiz: list[tuple[int, int, int, int]] = []
    vert: list[tuple[int, int, int, int]] = []
    for ln in lines.reshape(-1, 4):
        x1, y1, x2, y2 = (int(v) for v in ln)
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if max(dx, dy) < min_len:
            continue
        angle = float(np.degrees(np.arctan2(dy, max(dx, 1))))
        if angle < 20 or angle > 160:
            horiz.append((x1, y1, x2, y2))
        elif 70 < angle < 110:
            vert.append((x1, y1, x2, y2))

    out = np.zeros((h, w), dtype=np.uint8)
    if not horiz or not vert:
        return out

    for hx1, hy1, hx2, hy2 in horiz:
        hy = (hy1 + hy2) // 2
        hx_lo, hx_hi = min(hx1, hx2), max(hx1, hx2)
        if hx_hi - hx_lo < min_len:
            continue
        for vx1, vy1, vx2, vy2 in vert:
            vx = (vx1 + vx2) // 2
            vy_lo, vy_hi = min(vy1, vy2), max(vy1, vy2)
            if vy_hi - vy_lo < min_len * 0.65:
                continue
            if not (hx_lo - 30 <= vx <= hx_hi + 30 and vy_lo - 30 <= hy <= vy_hi + 30):
                continue
            x0 = max(0, min(vx, hx_lo) - 24)
            y0 = max(0, min(hy, vy_lo) - 24)
            x1 = min(w, max(vx, hx_hi) + 24)
            y1 = min(h, max(hy, vy_hi) + 24)
            out[y0:y1, x0:x1] = 255
    return out


def _diagram_sliding_blocks(gray: np.ndarray, grid: np.ndarray | None) -> np.ndarray:
    """Multi-scale edge-density scan for graphs, geometry, and figure regions."""
    h, w = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 35, 120)
    diag = np.zeros((h, w), dtype=np.uint8)

    for block in (64, 96, 128):
        stride = block // 2
        min_edge = 0.045 if block <= 64 else 0.052
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                ye, xe = min(y + block, h), min(x + block, w)
                ph, pw = ye - y, xe - x
                if ph < block // 2 or pw < block // 2:
                    continue

                patch_e = edges[y:ye, x:xe]
                patch_g = gray[y:ye, x:xe]
                edge_ratio = float(patch_e.mean()) / 255.0
                row_ratio = _patch_text_row_ratio(_binary_ink(patch_g))

                if grid is not None:
                    grid_frac = float(grid[y:ye, x:xe].mean()) / 255.0
                    if grid_frac > 0.04:
                        continue

                patch_binary = _binary_ink(patch_g)
                if _patch_looks_like_text_bands(patch_binary):
                    continue
                if _patch_looks_like_character_text(patch_binary):
                    continue
                if not _patch_ink_spreads_2d(patch_binary):
                    continue

                if row_ratio > 0.34:
                    continue

                ink = patch_binary
                if ink.any():
                    print_on_ink = float(_print_layer(patch_g)[ink > 0].mean()) / 255.0
                    if print_on_ink > 0.52 and row_ratio > 0.10:
                        continue

                if edge_ratio > min_edge and row_ratio < 0.34 and edge_ratio > row_ratio * 0.12:
                    diag[y:ye, x:xe] = 255
    return diag


def _diagram_figure_clusters(gray: np.ndarray, grid: np.ndarray | None) -> np.ndarray:
    """Catch medium/large figure blobs that block sliding windows can miss."""
    h, w = gray.shape
    ink = _worksheet_ink(gray)
    if grid is not None and grid.size:
        ink = cv2.bitwise_and(ink, cv2.bitwise_not(grid))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    out = np.zeros((h, w), dtype=np.uint8)
    min_area = max(int(h * w * 0.0006), 320)

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bw < 24 or bh < 24:
            continue
        if bw > bh * 9 and bh < 36:
            continue
        if bh > bw * 9 and bw < 36:
            continue

        if grid is not None and float(grid[y : y + bh, x : x + bw].mean()) / 255.0 > 0.06:
            continue

        patch_g = gray[y : y + bh, x : x + bw]
        patch_b = ink[y : y + bh, x : x + bw]
        if _patch_looks_like_text_bands(patch_b):
            continue
        row_ratio = _patch_text_row_ratio(patch_b)
        if row_ratio > 0.38:
            continue

        edges = cv2.Canny(cv2.GaussianBlur(patch_g, (3, 3), 0), 35, 120)
        edge_ratio = float(edges.mean()) / 255.0
        fill_ratio = area / max(bw * bh, 1)

        is_figure = (
            (edge_ratio > 0.032 and row_ratio < 0.26)
            or (edge_ratio > 0.048 and row_ratio < 0.34)
            or (fill_ratio < 0.14 and edge_ratio > 0.035 and bw >= 50 and bh >= 50)
        )
        if not is_figure:
            continue

        print_layer = _print_layer(patch_g)
        print_on_ink = (
            float(print_layer[patch_b > 0].mean()) / 255.0 if patch_b.any() else 0.0
        )
        if print_on_ink > 0.74 and row_ratio > 0.20:
            continue

        pad = 6
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        out[y0:y1, x0:x1] = 255

    return out


def _diagram_line_structures(gray: np.ndarray, grid: np.ndarray | None) -> np.ndarray:
    """Highlight regions with graph/axis-like line clusters (needs crossing orientations)."""
    h, w = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 32, 110)
    if grid is not None and grid.size:
        edges = cv2.bitwise_and(edges, cv2.bitwise_not(grid))

    min_len = max(36, min(h, w) // 18)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=55,
        minLineLength=min_len,
        maxLineGap=10,
    )
    if lines is None:
        return np.zeros((h, w), dtype=np.uint8)

    line_mask = np.zeros((h, w), dtype=np.uint8)
    orient_masks: list[np.ndarray] = []
    for bucket in ("h", "v", "d"):
        orient_masks.append(np.zeros((h, w), dtype=np.uint8))

    for ln in lines.reshape(-1, 4):
        x1, y1, x2, y2 = (int(v) for v in ln)
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if max(dx, dy) < min_len:
            continue
        cv2.line(line_mask, (x1, y1), (x2, y2), 255, 2)
        angle = float(np.degrees(np.arctan2(dy, max(dx, 1))))
        if angle < 22 or angle > 158:
            cv2.line(orient_masks[0], (x1, y1), (x2, y2), 255, 2)
        elif 68 < angle < 112:
            cv2.line(orient_masks[1], (x1, y1), (x2, y2), 255, 2)
        else:
            cv2.line(orient_masks[2], (x1, y1), (x2, y2), 255, 2)

    block = 80
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(0, h, block // 2):
        for x in range(0, w, block // 2):
            ye, xe = min(y + block, h), min(x + block, w)
            patch_l = line_mask[y:ye, x:xe]
            if float(patch_l.mean()) < 8.0:
                continue
            patch_g = gray[y:ye, x:xe]
            row_ratio = _patch_text_row_ratio(_binary_ink(patch_g))
            if row_ratio > 0.24:
                continue
            if grid is not None and float(grid[y:ye, x:xe].mean()) / 255.0 > 0.05:
                continue
            ink = _binary_ink(patch_g)
            if ink.any():
                print_on_ink = float(_print_layer(patch_g)[ink > 0].mean()) / 255.0
                if print_on_ink > 0.50:
                    continue
            h_frac = float(orient_masks[0][y:ye, x:xe].mean()) / 255.0
            v_frac = float(orient_masks[1][y:ye, x:xe].mean()) / 255.0
            d_frac = float(orient_masks[2][y:ye, x:xe].mean()) / 255.0
            orient_buckets = int(h_frac > 0.004) + int(v_frac > 0.004) + int(d_frac > 0.004)
            if orient_buckets < 2:
                continue
            if float(patch_l.mean()) / 255.0 > 0.014:
                out[y:ye, x:xe] = 255
    return out


def _diagram_mask(gray: np.ndarray, grid: np.ndarray | None) -> np.ndarray:
    """
    Rule 2: detect maths/science diagrams, graphs, and geometric figures.
    """
    diag = _diagram_sliding_blocks(gray, grid)
    diag = cv2.bitwise_or(diag, _diagram_figure_clusters(gray, grid))
    diag = cv2.bitwise_or(diag, _diagram_axis_regions(gray, grid))
    diag = cv2.bitwise_or(diag, _diagram_line_structures(gray, grid))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    diag = cv2.morphologyEx(diag, cv2.MORPH_CLOSE, kernel)
    return cv2.dilate(diag, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)


def _protected_mask(
    gray: np.ndarray,
    grid: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    diagram = _diagram_mask(gray, grid)
    protected = _strict_protect_mask(gray, grid, diagram)
    return protected, diagram


def _component_on_diagram(comp: np.ndarray, diagram: np.ndarray) -> bool:
    return float(diagram[comp].mean()) > 80


def _is_question_number_component(
    gray: np.ndarray,
    labels: np.ndarray,
    component_id: int,
    stats_row: np.ndarray,
    answer_bands: np.ndarray,
    write_zone: np.ndarray,
) -> bool:
    comp = labels == component_id
    if _component_in_answer_area(comp, answer_bands, write_zone):
        return False

    h, w = gray.shape
    area = int(stats_row[cv2.CC_STAT_AREA])
    x = int(stats_row[cv2.CC_STAT_LEFT])
    bw = int(stats_row[cv2.CC_STAT_WIDTH])
    bh = int(stats_row[cv2.CC_STAT_HEIGHT])
    cx = x + bw / 2

    if area < 3 or area > 900:
        return False
    if cx < w * 0.12 and bh <= 55 and bw <= 70:
        return True
    if x < w * 0.14 and bh <= 38 and bw <= 55 and area <= 450:
        return True
    return False


def _is_proper_printed_component(
    gray: np.ndarray,
    labels: np.ndarray,
    component_id: int,
    stats_row: np.ndarray,
) -> bool:
    """True when ink looks like uniform machine-printed text (not handwriting)."""
    if not is_confidently_printed(
        gray, labels, component_id, stats_row, PRINT_CERTAINTY_THRESHOLD
    ):
        return False
    comp = labels == component_id
    patch = gray.copy()
    patch[~comp] = 255
    printed = _print_layer(patch)
    print_ratio = float(printed[comp].mean()) / 255.0
    return print_ratio > 0.50


@dataclass(frozen=True)
class _InkComponents:
    binary: np.ndarray
    num_labels: int
    labels: np.ndarray
    stats: np.ndarray


def _ink_components(gray: np.ndarray) -> _InkComponents:
    binary = _worksheet_ink(gray)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    return _InkComponents(binary, num_labels, labels, stats)


def _strict_protect_mask(
    gray: np.ndarray,
    grid: np.ndarray | None,
    diagram: np.ndarray,
    *,
    ink: _InkComponents | None = None,
) -> np.ndarray:
    """Printed text, diagrams, and question numbers — never suggested for removal."""
    h, w = gray.shape
    answer_bands = _answer_bands(gray)
    write_zone = _table_write_zone(h, w, grid)
    if ink is None:
        ink = _ink_components(gray)
    binary = ink.binary
    num_labels, labels, stats = ink.num_labels, ink.labels, ink.stats
    protect = np.zeros_like(binary)

    printed_lines = _printed_line_mask(gray, write_zone, answer_bands)
    printed = _confidently_printed_mask(
        gray, answer_bands, write_zone, threshold=PRINT_PROTECT_THRESHOLD
    )
    q_numbers = _question_number_mask(gray, grid, answer_bands, write_zone)
    protect = cv2.bitwise_or(protect, printed_lines)
    protect = cv2.bitwise_or(protect, printed)
    protect = cv2.bitwise_or(protect, q_numbers)
    protect = cv2.bitwise_or(protect, diagram)

    for i in range(1, num_labels):
        comp = labels == i

        if _component_on_printed_line(comp, printed_lines):
            protect[comp] = 255
            continue

        if _is_question_number_component(
            gray, labels, i, stats[i], answer_bands, write_zone
        ):
            protect[comp] = 255
            continue

        if (
            looks_like_printed_text(gray, labels, i, stats[i])
            or _is_proper_printed_component(gray, labels, i, stats[i])
            or is_confidently_printed(
                gray, labels, i, stats[i], PRINT_PROTECT_THRESHOLD
            )
        ):
            in_cell = _in_table_cell(comp, write_zone)
            if not in_cell:
                protect[comp] = 255
                continue
            hw_prob = human_written_probability(gray, labels, i, stats[i])
            if hw_prob < HANDWRITING_ANSWER_ZONE_MIN + 0.08:
                protect[comp] = 255
            continue

        hw_prob = human_written_probability(gray, labels, i, stats[i])

        if _component_on_diagram(comp, diagram) and hw_prob < 0.45:
            protect[comp] = 255
            continue

        # Ambiguous ink outside removal zones: protect when unclear
        if (
            not _in_removal_zone(comp, answer_bands, write_zone)
            and hw_prob < AMBIGUOUS_PROTECT_MAX + 0.08
        ):
            protect[comp] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    protect = cv2.dilate(protect, kernel, iterations=1)
    return protect


def _build_remove_mask(
    gray: np.ndarray,
    hsv: np.ndarray,
    protected: np.ndarray,
    diagram: np.ndarray,
    grid: np.ndarray | None,
    *,
    ink: _InkComponents | None = None,
) -> np.ndarray:
    """
    Suggest removal only for likely handwriting — conservative preview mask.
    Nothing is erased until the user clicks Clean.
    """
    h, w = gray.shape
    if ink is None:
        ink = _ink_components(gray)
    answer_bands = _answer_bands(gray)
    write_zone = _table_write_zone(h, w, grid)
    printed_lines = _printed_line_mask(gray, write_zone, answer_bands)
    remove = np.zeros_like(ink.binary)
    num_labels, labels, stats = ink.num_labels, ink.labels, ink.stats

    for i in range(1, num_labels):
        comp = labels == i
        if float(protected[comp].mean()) > 80:
            continue

        if _component_on_printed_line(comp, printed_lines):
            continue

        in_zone = _in_removal_zone(comp, answer_bands, write_zone)
        on_line = _on_answer_line(comp, answer_bands)
        in_cell = _in_table_cell(comp, write_zone)
        band_overlap = float(answer_bands[comp].mean())
        hw_prob = removal_handwriting_score(
            gray,
            labels,
            i,
            stats[i],
            in_answer_zone=in_zone,
            answer_band_overlap=band_overlap,
        )

        if looks_like_printed_text(gray, labels, i, stats[i]) and not (
            in_cell and hw_prob >= 0.36
        ):
            continue

        area = int(stats[i, cv2.CC_STAT_AREA])
        if in_cell and hw_prob >= HANDWRITING_ANSWER_ZONE_MIN:
            remove[comp] = 255
        elif on_line and band_overlap > 130 and hw_prob >= HANDWRITING_ANSWER_LINE_MIN:
            remove[comp] = 255
        elif in_cell and area >= 2 and hw_prob >= HANDWRITING_FRAGMENT_MIN:
            remove[comp] = 255
        elif in_zone and hw_prob >= HANDWRITING_ANSWER_ZONE_MIN:
            remove[comp] = 255

    if grid is not None and grid.size:
        remove = cv2.bitwise_and(remove, cv2.bitwise_not(grid))

    return remove


def _print_preserve(gray: np.ndarray) -> np.ndarray:
    """Expanded printed mask used when restoring text after cleaning."""
    printed = _print_layer(gray)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.dilate(printed, kernel, iterations=2)


def _auto_handwriting_mask(
    gray: np.ndarray,
    hsv: np.ndarray,
    hard_protect: np.ndarray,
    printed_lines: np.ndarray,
    grid: np.ndarray | None,
) -> np.ndarray:
    """
    Target likely handwriting in answer blanks and table cells only.
    Never blanket-remove all ink in a zone.
    """
    h, w = gray.shape
    ink = _worksheet_ink(gray)
    write_zone = _table_write_zone(h, w, grid)
    answer_bands = _answer_bands(gray)

    auto = np.zeros_like(ink)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    for i in range(1, num_labels):
        comp = labels == i
        if float(hard_protect[comp].mean()) > 55:
            continue
        if _component_on_printed_line(comp, printed_lines):
            continue

        band_overlap = float(answer_bands[comp].mean())
        cell_overlap = float(write_zone[comp].mean())
        in_cell = cell_overlap > TABLE_CELL_OVERLAP
        on_line = _on_answer_line(comp, answer_bands)
        in_zone = in_cell or on_line

        if not in_zone:
            continue

        hw_prob = removal_handwriting_score(
            gray,
            labels,
            i,
            stats[i],
            in_answer_zone=True,
            answer_band_overlap=band_overlap,
        )

        if looks_like_printed_text(gray, labels, i, stats[i]):
            if not (in_cell and hw_prob >= 0.42):
                continue

        if in_cell and hw_prob >= HANDWRITING_ANSWER_ZONE_MIN:
            auto[comp] = 255
        elif on_line and hw_prob >= HANDWRITING_ANSWER_LINE_MIN:
            auto[comp] = 255
        elif in_cell and hw_prob >= HANDWRITING_FRAGMENT_MIN:
            auto[comp] = 255

    return auto


def _photo_colored_answer_mask(
    colored_pen: np.ndarray,
    hard_protect: np.ndarray,
    writable: np.ndarray,
    answer_bands: np.ndarray,
    printed_lines: np.ndarray,
    question_body: np.ndarray,
) -> np.ndarray:
    """Keep whole pen strokes in answer zones — not pixel-clipped by nearby print."""
    out = np.zeros_like(colored_pen)
    if colored_pen.max() == 0:
        return out
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(colored_pen)
    for i in range(1, num_labels):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 3:
            continue
        hard_hit = float(hard_protect[comp].mean())
        pl_hit = float(printed_lines[comp].mean())
        qb_hit = float(question_body[comp].mean())
        band_hit = float(answer_bands[comp].mean())
        in_zone = float(writable[comp].mean()) > 8 or band_hit > 10
        off_hard = hard_hit < 78
        # Drop question-line paragraphs; keep pen in answer areas.
        if pl_hit > 62 and qb_hit > 48 and band_hit < 12:
            continue
        if qb_hit > 78 and band_hit < 10 and hard_hit > 55:
            continue
        if in_zone and (off_hard or band_hit > 12 or float(writable[comp].mean()) > 18):
            out[comp] = 255
        elif off_hard and band_hit > 8:
            out[comp] = 255
        elif hard_hit < 45:
            out[comp] = 255
    return cv2.bitwise_and(out, cv2.bitwise_not(printed_lines))


def _fast_photo_strict_protect(
    gray: np.ndarray,
    diagram: np.ndarray,
    printed_lines: np.ndarray,
    question_body: np.ndarray,
) -> np.ndarray:
    """Fast protect for camera photos — row masks only, no per-glyph classifier loop."""
    protect = cv2.bitwise_or(printed_lines, question_body)
    protect = cv2.bitwise_or(protect, diagram)
    protect = cv2.bitwise_or(protect, _print_preserve(gray))
    return cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)


def _extend_photo_print_protect(
    gray: np.ndarray,
    hard: np.ndarray,
    *,
    write_zone: np.ndarray | None = None,
    answer_bands: np.ndarray | None = None,
) -> np.ndarray:
    """Mark machine-printed glyphs on phone photos — row-level only (fast)."""
    out = hard.copy()
    if write_zone is not None and answer_bands is not None:
        row_print = _printed_line_mask(gray, write_zone, answer_bands)
        out = cv2.bitwise_or(out, row_print)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.dilate(out, kernel, iterations=1)


def _photo_diagram_protect(
    gray: np.ndarray,
    diagram: np.ndarray,
    grid: np.ndarray | None,
) -> np.ndarray:
    """Expand diagram/figure protection on camera photos (fast morph only)."""
    if grid is not None and grid.max() > 0:
        return diagram
    if diagram.max() > 0:
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        return cv2.dilate(cv2.morphologyEx(diagram, cv2.MORPH_CLOSE, close_k), close_k, iterations=1)
    boosted = _diagram_mask(gray, grid)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    return cv2.dilate(cv2.morphologyEx(boosted, cv2.MORPH_CLOSE, close_k), close_k, iterations=1)


def _photo_low_coverage_fallback(
    gray: np.ndarray,
    ink: np.ndarray,
    remove: np.ndarray,
    writable: np.ndarray,
    answer_bands: np.ndarray,
    printed_lines: np.ndarray,
    question_body: np.ndarray,
) -> np.ndarray:
    """When print-stripping leaves too little mask, recover ink in answer/writable zones."""
    if _mask_pct(remove) >= 12.0:
        return remove
    zones = cv2.bitwise_or(writable, answer_bands)
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20))
    zones = cv2.dilate(zones, vk, iterations=1)
    full_ink = cv2.bitwise_or(ink, _photo_pencil_ink(gray))
    candidates = cv2.bitwise_and(full_ink, zones)
    candidates = cv2.bitwise_and(candidates, cv2.bitwise_not(printed_lines))
    if candidates.max() == 0:
        return remove
    out = remove.copy()
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidates)
    for i in range(1, num_labels):
        comp = labels == i
        if out[comp].any():
            continue
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 3:
            continue
        hw = human_written_probability(gray, labels, i, stats[i])
        band_hit = float(answer_bands[comp].mean())
        write_hit = float(writable[comp].mean())
        qb_hit = float(question_body[comp].mean())
        if qb_hit > 62 and band_hit < 8 and hw < 0.06:
            continue
        if looks_like_printed_text(gray, labels, i, stats[i]) and hw < 0.08:
            continue
        if hw >= 0.032 or band_hit > 10 or write_hit > 12:
            out[comp] = 255
    return out


def _photo_pencil_ink(gray: np.ndarray) -> np.ndarray:
    """Light pencil / faint pen: pixels darker than a local blur patch."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    darker = cv2.subtract(blur, gray)
    _, mask = cv2.threshold(darker, 6, 255, cv2.THRESH_BINARY)
    return mask


def _photo_sweep_exam_ink(
    gray: np.ndarray,
    ink: np.ndarray,
    remove: np.ndarray,
    writable: np.ndarray,
    question_body: np.ndarray,
    printed_lines: np.ndarray,
    *,
    low_bands: bool,
) -> tuple[np.ndarray, int]:
    """Final pass for exam papers: grab remaining ink in writable answer rows."""
    if _mask_pct(remove) >= 14.0:
        return remove, 0
    # Run sweep when coverage is still low — even on pages with large writable zones.
    if not low_bands and _mask_pct(remove) >= 8.0 and _mask_pct(writable) > 20.0:
        return remove, 0
    full_ink = cv2.bitwise_or(ink, _photo_pencil_ink(gray))
    candidates = cv2.bitwise_and(full_ink, writable)
    candidates = cv2.bitwise_and(candidates, cv2.bitwise_not(printed_lines))
    candidates = cv2.bitwise_and(candidates, cv2.bitwise_not(remove))
    if candidates.max() == 0:
        return remove, 0
    out = remove.copy()
    added = 0
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidates)
    for i in range(1, num_labels):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 2 or area > int(gray.size * 0.06):
            continue
        hw = human_written_probability(gray, labels, i, stats[i])
        qb_hit = float(question_body[comp].mean())
        write_hit = float(writable[comp].mean())
        if qb_hit > 65 and write_hit < 12 and hw < 0.05:
            continue
        if looks_like_printed_text(gray, labels, i, stats[i]) and hw < 0.06:
            continue
        if hw >= 0.025 or write_hit > 8:
            out[comp] = 255
            added += 1
    return out, added


def _photo_handwriting_remove_mask(
    gray: np.ndarray,
    hsv: np.ndarray,
    printed_lines: np.ndarray,
    hard_protect: np.ndarray,
    *,
    raw_bgr: np.ndarray | None = None,
    diagram: np.ndarray | None = None,
) -> np.ndarray:
    """Phone photos: classify ink as human-written vs printed question text."""
    h, w = gray.shape
    ink = _worksheet_ink(gray, photo=True)
    answer_bands = _answer_bands(gray)
    solution = _solution_space_mask(gray, printed_lines, hard_protect, photo=True)
    question_body = _question_body_protect(gray, answer_bands, np.zeros((h, w), dtype=np.uint8))
    writable, broad_mode, exam_rows_pct = _photo_writable_mask(
        gray, answer_bands, question_body, printed_lines
    )
    writable = cv2.bitwise_or(writable, solution)
    low_bands = broad_mode and _mask_pct(answer_bands) < 1.5
    if raw_bgr is not None and raw_bgr.shape[:2] == gray.shape[:2]:
        raw_hsv = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2HSV)
        colored_pen = cv2.bitwise_or(
            _photo_colored_pen_mask(raw_hsv, ink, raw_bgr),
            _photo_colored_pen_mask(hsv, ink, None),
        )
        if low_bands:
            channel_red = _photo_red_by_channel(
                raw_bgr, ink, writable, printed_lines, question_body
            )
            broad_pen = _photo_broad_pen_mask(
                raw_bgr, ink, writable, printed_lines, require_ink=True
            )
            color_only = _photo_color_only_pen(raw_bgr, ink, writable, printed_lines)
            colored_pen = cv2.bitwise_or(colored_pen, channel_red)
            colored_pen = cv2.bitwise_or(colored_pen, broad_pen)
            colored_pen = cv2.bitwise_or(colored_pen, color_only)
    else:
        colored_pen = _photo_colored_pen_mask(hsv, ink, None)
    if low_bands:
        colored_remove = _photo_colored_answer_mask(
            colored_pen, hard_protect, writable, answer_bands, printed_lines, question_body
        )
        colored_remove = cv2.bitwise_and(colored_remove, writable)
    else:
        colored_remove = _photo_colored_answer_mask(
            colored_pen, hard_protect, writable, answer_bands, printed_lines, question_body
        )
    colored_remove = _filter_colored_handwriting_only(
        gray, colored_remove, hard_protect, answer_bands
    )
    colored_pen_raw_pct = _mask_pct(colored_remove)
    color_only_pct = (
        _mask_pct(_photo_color_only_pen(raw_bgr, ink, writable, printed_lines))
        if low_bands and raw_bgr is not None
        else 0.0
    )
    colored_kept_px = int(colored_remove.sum() // 255)
    remove_black = np.zeros((h, w), dtype=np.uint8)
    max_area = int(h * w * 0.08)
    hw_kept = 0
    hw_rejected = 0
    kept_on_answer = 0
    kept_question_overlap = 0
    rejected_not_writable = 0
    rejected_printed = 0
    bulk_added = 0

    zone_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    zone_ink = cv2.bitwise_and(ink, cv2.dilate(writable, zone_k, iterations=1))
    zone_ink = cv2.bitwise_and(zone_ink, cv2.bitwise_not(colored_remove))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(zone_ink)
    for i in range(1, num_labels):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 3 or area > max_area:
            continue
        if colored_remove[comp].any():
            continue

        hw = human_written_probability(gray, labels, i, stats[i])
        pc = printed_certainty(gray, labels, i, stats[i])
        in_writable = float(writable[comp].mean()) > 12
        band_overlap = float(answer_bands[comp].mean())
        on_answer = band_overlap > 35
        q_overlap = float(question_body[comp].mean()) > 40
        hw_score = removal_handwriting_score(
            gray,
            labels,
            i,
            stats[i],
            in_answer_zone=in_writable or on_answer,
            answer_band_overlap=band_overlap,
        )
        y_top = int(stats[i, cv2.CC_STAT_TOP])
        hard_hit = float(hard_protect[comp].mean())
        printed_line_hit = float(printed_lines[comp].mean())
        is_printed = looks_like_printed_text(gray, labels, i, stats[i])

        if q_overlap and not on_answer and not in_writable:
            hw_rejected += 1
            continue

        if broad_mode and in_writable:
            if float(printed_lines[comp].mean()) > 32 and hw < 0.30:
                hw_rejected += 1
                rejected_printed += 1
                continue
            if looks_like_printed_text(gray, labels, i, stats[i]) and hw < 0.26:
                hw_rejected += 1
                rejected_printed += 1
                continue
            if is_printed and pc >= 0.40 and hw < 0.24:
                hw_rejected += 1
                rejected_printed += 1
                continue
            if is_confidently_printed(gray, labels, i, stats[i], threshold=0.58) and hw < 0.28:
                hw_rejected += 1
                rejected_printed += 1
                continue
            if hard_hit > 52 and hw < 0.24:
                hw_rejected += 1
                rejected_printed += 1
                continue
            if printed_line_hit > 38 and hw < 0.22:
                hw_rejected += 1
                rejected_printed += 1
                continue
            if float(question_body[comp].mean()) > 45 and hw < 0.28:
                hw_rejected += 1
                rejected_printed += 1
                continue
            if (
                bh <= 48
                and bw >= max(12, int(w * 0.045))
                and hw < 0.18
            ):
                hw_rejected += 1
                rejected_printed += 1
                continue
            if hw < 0.07 and hw_score < 0.07 and not on_answer:
                hw_rejected += 1
                continue
            if hw >= 0.07 or hw_score >= 0.07 or (on_answer and hw >= 0.06):
                remove_black[comp] = 255
                hw_kept += 1
                if on_answer:
                    kept_on_answer += 1
            else:
                hw_rejected += 1
            continue

        if in_writable or on_answer:
            if is_printed and hw < 0.35:
                hw_rejected += 1
                rejected_printed += 1
                continue
            if (
                bh <= 44
                and bw >= max(14, int(w * 0.055))
                and hw < 0.22
                and not on_answer
            ):
                hw_rejected += 1
                continue
            if hard_hit > 65 and hw < 0.25 and not on_answer:
                hw_rejected += 1
                continue
            if on_answer or in_writable:
                if (
                    hw_score >= 0.04
                    or hw >= 0.03
                    or (on_answer and hw >= 0.02)
                    or (area >= 3 and not is_printed)
                ):
                    remove_black[comp] = 255
                    hw_kept += 1
                    if on_answer:
                        kept_on_answer += 1
                else:
                    hw_rejected += 1
            continue

        rejected_not_writable += 1
        if is_printed:
            hw_rejected += 1
            continue
        if y_top < h * 0.16 and hw < 0.42:
            hw_rejected += 1
            continue
        if bh <= 52 and bw >= max(12, int(w * 0.035)) and hw < 0.38:
            hw_rejected += 1
            continue
        if pc >= 0.38 and hw < 0.40:
            hw_rejected += 1
            continue
        if hard_hit > 35 and hw < 0.45:
            hw_rejected += 1
            continue
        if printed_line_hit > 40 and hw < 0.32:
            hw_rejected += 1
            continue

        y = y_top + bh // 2
        if y > h * 0.08 and (hw_score >= 0.14 or hw >= 0.17):
            remove_black[comp] = 255
            hw_kept += 1
        elif hw >= 0.28:
            remove_black[comp] = 255
            hw_kept += 1

    ink_grabbed = 0
    if colored_pen.max() > 0:
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        seeds = cv2.dilate(cv2.bitwise_or(colored_remove, remove_black), k3, iterations=2)
        grab = cv2.bitwise_and(colored_pen, seeds)
        grab = cv2.bitwise_and(grab, cv2.bitwise_not(printed_lines))
        grab = cv2.bitwise_and(grab, cv2.bitwise_not(hard_protect))
        if not low_bands:
            grab = cv2.bitwise_and(grab, cv2.bitwise_not(question_body))
        grab = _filter_colored_handwriting_only(
            gray, grab, hard_protect, answer_bands
        )
        colored_remove = cv2.bitwise_or(colored_remove, grab)
        ink_grabbed = int(grab.sum() // 255)

    remove_black, stripped_printed = _photo_strip_printed_remove(
        gray,
        remove_black,
        hard_protect,
        printed_lines,
        question_body,
        broad_mode=broad_mode,
        low_bands=low_bands,
        answer_bands=answer_bands,
        writable=writable,
    )
    if not low_bands:
        rb_labels, rb_l, rb_s, _ = cv2.connectedComponentsWithStats(remove_black)
        clipped = remove_black.copy()
        for i in range(1, rb_labels):
            comp = rb_l == i
            if float(answer_bands[comp].mean()) > 22:
                continue
            clipped[comp] = cv2.bitwise_and(clipped[comp], cv2.bitwise_not(hard_protect)[comp])
        remove_black = clipped
    remove_black = cv2.bitwise_and(remove_black, cv2.bitwise_not(printed_lines))
    remove_black = cv2.bitwise_and(remove_black, cv2.bitwise_not(question_body))
    remove_black = _photo_drop_specks(remove_black, colored_pen)

    colored_remove = _photo_expand_near_colored(
        gray, ink, colored_remove, writable, printed_lines, question_body
    )
    if low_bands:
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        colored_remove = cv2.morphologyEx(colored_remove, cv2.MORPH_CLOSE, close_k, iterations=2)
        colored_remove = cv2.dilate(colored_remove, close_k, iterations=2)
        colored_remove = cv2.bitwise_and(colored_remove, writable)
        colored_remove = cv2.bitwise_and(colored_remove, cv2.bitwise_not(printed_lines))
        cr_labels, cr_l, cr_s, _ = cv2.connectedComponentsWithStats(colored_remove)
        clipped_col = colored_remove.copy()
        for i in range(1, cr_labels):
            comp = cr_l == i
            if float(answer_bands[comp].mean()) > 22:
                continue
            clipped_col[comp] = cv2.bitwise_and(
                clipped_col[comp], cv2.bitwise_not(hard_protect)[comp]
            )
        colored_remove = clipped_col
        colored_remove = cv2.bitwise_and(colored_remove, cv2.bitwise_not(question_body))
    elif broad_mode and _mask_pct(colored_remove) > 0.5:
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        colored_remove = cv2.morphologyEx(colored_remove, cv2.MORPH_CLOSE, close_k, iterations=2)
        colored_remove = cv2.dilate(colored_remove, close_k, iterations=1)
        colored_remove = cv2.bitwise_and(colored_remove, writable)
        colored_remove = cv2.bitwise_and(colored_remove, cv2.bitwise_not(printed_lines))
        colored_remove = cv2.bitwise_and(colored_remove, cv2.bitwise_not(question_body))

    remove = cv2.bitwise_or(colored_remove, remove_black)
    if not low_bands:
        remove = cv2.bitwise_and(remove, cv2.bitwise_not(question_body))
    remove = cv2.bitwise_and(remove, cv2.bitwise_not(printed_lines))

    if broad_mode and _mask_pct(remove) < 8.0 and colored_pen.max() > 0:
        boost = cv2.bitwise_and(colored_pen, writable)
        boost = cv2.bitwise_and(boost, cv2.bitwise_not(hard_protect))
        boost = cv2.bitwise_and(boost, cv2.bitwise_not(printed_lines))
        if not low_bands:
            boost = cv2.bitwise_and(boost, cv2.bitwise_not(question_body))
        bk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        boost = cv2.morphologyEx(boost, cv2.MORPH_CLOSE, bk, iterations=2)
        boost = cv2.dilate(boost, bk, iterations=1)
        boost = cv2.bitwise_and(boost, writable)
        boost = cv2.bitwise_and(boost, cv2.bitwise_not(printed_lines))
        boost = cv2.bitwise_and(boost, cv2.bitwise_not(question_body))
        bulk_added = int(cv2.bitwise_and(boost, cv2.bitwise_not(remove)).sum() // 255)
        remove = cv2.bitwise_or(remove, boost)

    stripped_fp = 0
    if low_bands and colored_remove.max() > 0 and solution.max() > 0:
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        near = cv2.dilate(colored_remove, k5, iterations=4)
        near = cv2.bitwise_and(near, solution)
        missed = cv2.bitwise_and(ink, near)
        missed = cv2.bitwise_and(missed, cv2.bitwise_not(remove))
        missed = cv2.bitwise_and(missed, cv2.bitwise_not(printed_lines))
        mn, ml, ms, _ = cv2.connectedComponentsWithStats(missed)
        for i in range(1, mn):
            comp = ml == i
            if remove[comp].any():
                continue
            hw = human_written_probability(gray, ml, i, ms[i])
            if hw >= 0.07 or colored_pen[comp].any():
                remove[comp] = 255
                hw_kept += 1

    stripped_fp = 0
    if low_bands and _mask_pct(remove) > 3.0:
        remove, stripped_fp = _photo_filter_remove_false_positives(
            gray, remove, hard_protect, question_body, printed_lines, colored_pen
        )

    pre_clip_remove_pct = _mask_pct(remove)
    on_hard_before = 0
    if remove.max() > 0:
        on_hard_before = int(((remove > 0) & (hard_protect > 0)).sum())
    diagram_guard = diagram if diagram is not None else np.zeros_like(remove)
    remove = cv2.bitwise_and(remove, cv2.bitwise_not(printed_lines))
    remove = cv2.bitwise_and(remove, cv2.bitwise_not(diagram_guard))
    remove = cv2.bitwise_and(remove, cv2.bitwise_not(question_body))
    stripped_printed_px = max(0, on_hard_before - int(((remove > 0) & (hard_protect > 0)).sum()))
    remove, stripped_components = _strip_printed_components(
        gray, remove, min_hw=0.20, answer_bands=answer_bands
    )

    recover_added = 0
    pre_recover_pct = _mask_pct(remove)
    remove, recover_added = _photo_recover_missed_answers(
        gray,
        remove,
        ink,
        colored_pen,
        hard_protect,
        writable,
        printed_lines,
        answer_bands,
        question_body,
        low_bands=low_bands,
        broad_mode=broad_mode,
    )
    post_recover_pct = _mask_pct(remove)

    fallback_added_pct = 0.0
    pre_fallback_pct = _mask_pct(remove)
    if pre_fallback_pct < 12.0:
        remove = _photo_low_coverage_fallback(
            gray, ink, remove, writable, answer_bands, printed_lines, question_body
        )
        fallback_added_pct = round(_mask_pct(remove) - pre_fallback_pct, 2)

    sweep_added = 0
    if _mask_pct(remove) < 10.0:
        remove, sweep_added = _photo_sweep_exam_ink(
            gray,
            ink,
            remove,
            writable,
            question_body,
            printed_lines,
            low_bands=low_bands,
        )

    # Connect fragmented pen strokes — never expand beyond existing remove blobs.
    merge_inflation_pct = 0.0
    if remove.max() > 0:
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        pre_merge_pct = _mask_pct(remove)
        merge_seed = cv2.dilate(remove, close_k, iterations=2)
        merged = cv2.morphologyEx(remove, cv2.MORPH_CLOSE, close_k, iterations=1)
        merged = cv2.dilate(merged, close_k, iterations=1)
        merged = cv2.bitwise_and(merged, merge_seed)
        answer_zone = cv2.dilate(answer_bands, close_k, iterations=3)
        if answer_zone.max() == 0:
            narrow = cv2.bitwise_and(writable, cv2.bitwise_not(question_body))
            narrow = cv2.bitwise_and(narrow, cv2.bitwise_not(hard_protect))
            answer_zone = cv2.bitwise_and(narrow, merge_seed)
        else:
            answer_zone = cv2.bitwise_and(answer_zone, merge_seed)
        merged = cv2.bitwise_and(merged, answer_zone)
        merged = cv2.bitwise_and(merged, cv2.bitwise_not(printed_lines))
        merged = cv2.bitwise_and(merged, cv2.bitwise_not(question_body))
        merged = cv2.bitwise_and(merged, cv2.bitwise_not(hard_protect))
        remove = cv2.bitwise_or(remove, merged)
        merge_inflation_pct = round(_mask_pct(remove) - pre_merge_pct, 2)

    post_scrub_clip_px = 0
    post_scrub_stripped = 0
    pre_scrub_pct = _mask_pct(remove)
    remove, post_scrub_clip_px, post_scrub_stripped = _photo_final_scrub_remove(
        gray,
        remove,
        hard_protect,
        printed_lines,
        question_body,
        answer_bands,
        colored_pen,
        diagram_guard,
    )
    post_scrub_pct = _mask_pct(remove)

    on_printed_px = 0
    on_hard_px = 0
    if remove.max() > 0:
        on_printed_px = int(((remove > 0) & (printed_lines > 0)).sum())
        on_hard_px = int(((remove > 0) & (hard_protect > 0)).sum())
    if question_body.max() > 0 and remove.max() > 0:
        kept_question_overlap = int(((remove > 0) & (question_body > 0)).sum())

    if _mask_pct(remove) > 16.0:
        if low_bands:
            remove = _trim_remove_mask_budget(
                gray,
                remove,
                max_pct=15.0,
                colored_pen=colored_pen,
                hard_protect=hard_protect,
                question_body=question_body,
                printed_lines=printed_lines,
                solution=solution,
            )
        else:
            remove = _rank_cap_remove_mask(
                gray, hsv, printed_lines, hard_protect, None, max_pct=14.0
            )
    return remove, pre_clip_remove_pct


def _handwriting_only_remove_mask(
    gray: np.ndarray,
    hsv: np.ndarray,
    printed_lines: np.ndarray,
    hard_protect: np.ndarray,
    grid: np.ndarray | None,
    *,
    photo: bool = False,
) -> np.ndarray:
    """
    Conservative fallback for camera photos — handwriting strokes only,
    never whole-page color/shadow blobs.
    """
    h, w = gray.shape
    ink = _worksheet_ink(gray, photo=photo)
    write_zone = _table_write_zone(h, w, grid)
    answer_bands = _answer_bands(gray)
    solution = _solution_space_mask(gray, printed_lines, hard_protect, photo=photo)
    remove = np.zeros_like(ink)
    max_area = int(h * w * (0.10 if photo else 0.06))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    for i in range(1, num_labels):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 4 or area > max_area:
            continue
        hard_hit = float(hard_protect[comp].mean())
        hw_raw = human_written_probability(gray, labels, i, stats[i])
        in_zone = _in_removal_zone(comp, answer_bands, write_zone)
        on_line = _on_answer_line(comp, answer_bands)
        in_cell = _in_table_cell(comp, write_zone)
        in_solution = float(solution[comp].mean()) > 35

        if in_solution:
            if looks_like_printed_text(gray, labels, i, stats[i]) and (
                printed_certainty(gray, labels, i, stats[i]) >= 0.62 or hard_hit > 75
            ):
                pass
            elif hw_raw >= 0.10 or (
                not looks_like_printed_text(gray, labels, i, stats[i]) and area >= 6
            ):
                remove[comp] = 255
                continue

        if hard_hit > 96:
            continue
        if hard_hit > 70 and looks_like_printed_text(gray, labels, i, stats[i]):
            continue
        if float(printed_lines[comp].mean()) > 55:
            continue
        if _component_on_printed_line(comp, printed_lines) and hard_hit > 50:
            continue
        if (
            looks_like_printed_text(gray, labels, i, stats[i])
            and float(answer_bands[comp].mean()) < 90
            and hard_hit > 45
            and hw_raw < 0.35
        ):
            continue

        hw_prob = removal_handwriting_score(
            gray,
            labels,
            i,
            stats[i],
            in_answer_zone=in_zone or on_line or in_cell or in_solution,
            answer_band_overlap=float(answer_bands[comp].mean()),
        )
        y = int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] // 2)

        if in_zone or on_line or in_cell:
            if hw_prob >= HANDWRITING_FRAGMENT_MIN:
                remove[comp] = 255
        elif y > h * 0.12 and hw_raw >= 0.20 and not looks_like_printed_text(
            gray, labels, i, stats[i]
        ):
            remove[comp] = 255
        elif hw_prob >= HANDWRITING_FRAGMENT_MIN:
            remove[comp] = 255

    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 55, 55), (12, 255, 255)),
        cv2.inRange(hsv, (168, 55, 55), (180, 255, 255)),
    )
    red = cv2.bitwise_and(red, ink)
    red = cv2.bitwise_and(red, cv2.bitwise_not(hard_protect))
    red = cv2.bitwise_and(red, cv2.bitwise_not(printed_lines))
    remove = cv2.bitwise_or(remove, red)
    return remove


def _sanitize_remove_mask(
    gray: np.ndarray,
    remove: np.ndarray,
    grid: np.ndarray | None,
    hard_protect: np.ndarray,
    printed_lines: np.ndarray,
) -> np.ndarray:
    """Strip printed/question ink from a remove mask — never expand it."""
    h, w = gray.shape
    write_zone = _table_write_zone(h, w, grid)
    answer_bands = _answer_bands(gray)
    ink = _worksheet_ink(gray)
    safe = cv2.bitwise_and(remove, ink)
    safe = cv2.bitwise_and(safe, cv2.bitwise_not(hard_protect))
    safe = cv2.bitwise_and(safe, cv2.bitwise_not(printed_lines))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(safe)
    filtered = np.zeros_like(safe)
    for i in range(1, num_labels):
        comp = labels == i
        if _component_on_printed_line(comp, printed_lines):
            continue
        if looks_like_printed_text(gray, labels, i, stats[i]) and not _in_table_cell(
            comp, write_zone
        ):
            continue
        if not _in_removal_zone(comp, answer_bands, write_zone):
            if not (
                _in_table_cell(comp, write_zone)
                and removal_handwriting_score(
                    gray,
                    labels,
                    i,
                    stats[i],
                    in_answer_zone=True,
                    answer_band_overlap=float(answer_bands[comp].mean()),
                )
                >= HANDWRITING_ANSWER_ZONE_MIN
            ):
                continue
        filtered[comp] = 255

    if grid is not None and grid.size:
        filtered = cv2.bitwise_and(filtered, cv2.bitwise_not(grid))
    return filtered


def _sanitize_analyze_remove_mask(
    gray: np.ndarray,
    remove: np.ndarray,
    hard_protect: np.ndarray,
    printed_lines: np.ndarray,
    *,
    photo: bool = False,
    question_body: np.ndarray | None = None,
    diagram: np.ndarray | None = None,
) -> np.ndarray:
    """Analyze-step sanitize — keep colored pen strokes; do not re-gate through ink map."""
    if not photo:
        return _sanitize_remove_mask(gray, remove, None, hard_protect, printed_lines)
    qb = question_body if question_body is not None else np.zeros_like(remove)
    diagram_guard = diagram if diagram is not None else np.zeros_like(remove)
    safe, _ = _clip_remove_from_printed(remove, hard_protect, printed_lines, qb, diagram_guard)
    return safe


def _finalize_remove_mask(
    gray: np.ndarray,
    hsv: np.ndarray,
    remove: np.ndarray,
    grid: np.ndarray | None,
    hard_protect: np.ndarray,
) -> np.ndarray:
    """Merge classifier hints with conservative zone-based detection."""
    h, w = gray.shape
    write_zone = _table_write_zone(h, w, grid)
    answer_bands = _answer_bands(gray)
    printed_lines = _printed_line_mask(gray, write_zone, answer_bands)

    auto = _auto_handwriting_mask(gray, hsv, hard_protect, printed_lines, grid)
    merged = cv2.bitwise_or(remove, auto)
    merged = _dilate_remove_mask(merged, hard_protect, printed_lines)
    merged = _sweep_answer_ink(
        gray, merged, hard_protect, write_zone, printed_lines, _print_preserve(gray)
    )
    merged = _sweep_answer_lines(
        gray, merged, answer_bands, hard_protect, printed_lines, write_zone
    )
    return _sanitize_remove_mask(gray, merged, grid, hard_protect, printed_lines)


def _sweep_answer_lines(
    gray: np.ndarray,
    remove: np.ndarray,
    answer_bands: np.ndarray,
    hard_protect: np.ndarray,
    printed_lines: np.ndarray,
    write_zone: np.ndarray,
) -> np.ndarray:
    """Add pen strokes on underlines only when they score as handwriting."""
    ink = _worksheet_ink(gray)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    for i in range(1, num_labels):
        comp = labels == i
        if not _on_answer_line(comp, answer_bands):
            continue
        if float(hard_protect[comp].mean()) > 50:
            continue
        if _component_on_printed_line(comp, printed_lines):
            continue
        if looks_like_printed_text(gray, labels, i, stats[i]):
            continue
        hw_prob = removal_handwriting_score(
            gray,
            labels,
            i,
            stats[i],
            in_answer_zone=True,
            answer_band_overlap=float(answer_bands[comp].mean()),
        )
        if hw_prob >= HANDWRITING_ANSWER_LINE_MIN:
            remove[comp] = 255
    return remove


def _sweep_answer_ink(
    gray: np.ndarray,
    remove: np.ndarray,
    protect: np.ndarray,
    write_zone: np.ndarray,
    printed_lines: np.ndarray,
    print_layer: np.ndarray,
) -> np.ndarray:
    """Pick up pen strokes in table cells — skip printed cell labels."""
    if write_zone.max() == 0:
        return remove

    ink = _worksheet_ink(gray)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    for i in range(1, num_labels):
        comp = labels == i
        if not _in_table_cell(comp, write_zone):
            continue
        if float(protect[comp].mean()) > 50:
            continue
        if _component_on_printed_line(comp, printed_lines):
            continue
        if looks_like_printed_text(gray, labels, i, stats[i]):
            continue
        print_hit = float(print_layer[comp].mean()) / 255.0
        if print_hit > 0.72:
            continue
        hw_prob = removal_handwriting_score(
            gray,
            labels,
            i,
            stats[i],
            in_answer_zone=True,
            answer_band_overlap=0.0,
        )
        if hw_prob >= HANDWRITING_ANSWER_ZONE_MIN:
            remove[comp] = 255
    return remove


def _dilate_remove_mask(
    remove: np.ndarray,
    protect: np.ndarray,
    printed_lines: np.ndarray,
) -> np.ndarray:
    """Expand removal mask slightly, then clip away protected print."""
    base_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(remove, base_k, iterations=1)
    dilated = cv2.bitwise_and(dilated, cv2.bitwise_not(protect))
    return cv2.bitwise_and(dilated, cv2.bitwise_not(printed_lines))


def build_remove_mask_fast(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast mask build for the upload wizard — skips heavy finalize sweeps."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = gray.shape
    grid, _, _ = _detect_grid(gray)
    write_zone = _table_write_zone(h, w, grid)
    answer_bands = _answer_bands(gray)
    printed_lines = _printed_line_mask(gray, write_zone, answer_bands)
    hard_protect = _hard_print_protect(gray, grid)
    if grid is not None and grid.max() > 0:
        diagram = np.zeros((h, w), dtype=np.uint8)
    else:
        diagram = _diagram_mask(gray, grid)
    protected = _strict_protect_mask(gray, grid, diagram)
    remove = _build_remove_mask(gray, hsv, protected, diagram, grid)
    remove = _sanitize_remove_mask(gray, remove, grid, hard_protect, printed_lines)
    return remove, _print_preserve(gray), diagram


def build_remove_mask(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (remove_mask, printed_mask, diagram_mask).
    remove_mask = suggested pixels to erase.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    grid, _, _ = _detect_grid(gray)
    protected, diagram = _protected_mask(gray, grid)
    remove = _build_remove_mask(gray, hsv, protected, diagram, grid)
    print_preserve = _print_preserve(gray)
    hard_protect = _hard_print_protect(gray, grid)
    remove = _finalize_remove_mask(gray, hsv, remove, grid, hard_protect)
    return remove, print_preserve, diagram


def _mask_pct(mask: np.ndarray) -> float:
    return round(float((mask > 0).mean()) * 100, 2)


def build_preview_overlay(bgr: np.ndarray, remove: np.ndarray, diagram: np.ndarray) -> np.ndarray:
    """Tint only marked pixels — never dim the whole page (avoids full-page pink wash)."""
    out = bgr.copy()
    red = np.zeros_like(bgr)
    red[:, :, 2] = remove
    diagram_only = cv2.bitwise_and(diagram, cv2.bitwise_not(remove))
    blue = np.zeros_like(bgr)
    blue[:, :, 0] = diagram_only
    out = np.where(remove[:, :, np.newaxis] > 0, cv2.addWeighted(out, 0.45, red, 0.55, 0), out)
    out = np.where(
        diagram_only[:, :, np.newaxis] > 0,
        cv2.addWeighted(out, 0.55, blue, 0.45, 0),
        out,
    )
    return out


def _hard_print_protect(gray: np.ndarray, grid: np.ndarray | None) -> np.ndarray:
    """
    Non-negotiable protect: printed questions, table lines, diagrams.
    Used to clip removal — does not block ink in answer cells/lines.
    """
    h, w = gray.shape
    write_zone = _table_write_zone(h, w, grid)
    answer_bands = _answer_bands(gray)
    printed_lines = _printed_line_mask(gray, write_zone, answer_bands)
    print_layer = _print_preserve(gray)
    diagram = _diagram_mask(gray, grid)
    question_body = _question_body_protect(gray, answer_bands, write_zone)

    hard = cv2.bitwise_and(print_layer, cv2.bitwise_not(write_zone))
    hard = cv2.bitwise_or(hard, printed_lines)
    hard = cv2.bitwise_or(hard, question_body)
    hard = cv2.bitwise_or(hard, diagram)
    if grid is not None and grid.size:
        hard = cv2.bitwise_or(hard, grid)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.dilate(hard, kernel, iterations=1)


def _apply_protect_mask(gray: np.ndarray, grid: np.ndarray | None) -> np.ndarray:
    """
    Ink that must never be erased on Clean.
    Full print layer is protected except table cell interiors and answer-line bands.
    """
    h, w = gray.shape
    diagram = _diagram_mask(gray, grid)
    strict = _strict_protect_mask(gray, grid, diagram)
    print_layer = _print_preserve(gray)
    write_zone = _table_write_zone(h, w, grid)
    answer_bands = _answer_bands(gray)
    printed_lines = _printed_line_mask(gray, write_zone, answer_bands)

    print_protect = cv2.bitwise_and(print_layer, cv2.bitwise_not(write_zone))
    print_protect = cv2.bitwise_or(print_protect, printed_lines)
    print_protect = cv2.bitwise_or(
        print_protect, _question_body_protect(gray, answer_bands, write_zone)
    )

    protect = cv2.bitwise_or(strict, print_protect)
    protect = cv2.bitwise_or(protect, diagram)
    if grid is not None and grid.size:
        protect = cv2.bitwise_or(protect, grid)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.dilate(protect, kernel, iterations=1)


def analyze_worksheet(image_bytes: bytes, *, skip_ai: bool = False) -> WorksheetAnalysis:
    """Detect handwriting — returns editable removal mask (fast single-pass path)."""
    import time

    t0 = time.perf_counter()
    bgr = _bgr_from_bytes(image_bytes)
    bgr = _maybe_downscale(bgr)
    masks = _worksheet_masks_once(bgr)
    masks_ms = int((time.perf_counter() - t0) * 1000)
    bgr = masks["bgr"]
    h, w = bgr.shape[:2]
    remove = masks["remove"]
    printed = masks["printed"]
    diagram = masks["diagram"]
    ai_used = False
    ai_debug: dict | None = None
    opencv_remove_pct = _mask_pct(remove)
    photo = masks.get("photo", False)

    from app.config import should_run_ai_segmentation

    ai_should_run = (
        not skip_ai
        and should_run_ai_segmentation(
            opencv_remove_pct,
            low_bands=masks.get("low_bands", False),
            pre_clip_remove_pct=masks.get("pre_clip_remove_pct"),
        )
    )
    pre_clip = masks.get("pre_clip_remove_pct") or opencv_remove_pct
    print_scrub_success = pre_clip >= 4.0 and opencv_remove_pct < pre_clip * 0.65
    add_only_merge = (
        (masks.get("low_bands", False) or (photo and opencv_remove_pct < 5.0))
        and not print_scrub_success
    )
    try:
        if ai_should_run:
            from app.services.poe_client import ai_refine_worksheet_masks

            refined_remove, refined_diagram, ai_used, ai_debug = ai_refine_worksheet_masks(
                bgr,
                remove,
                diagram,
                printed,
                hard_protect=masks["hard_protect"],
                add_only_merge=add_only_merge,
            )
            if ai_used:
                remove = cv2.bitwise_and(
                    refined_remove, cv2.bitwise_not(masks["hard_protect"])
                )
                diagram = refined_diagram
                remove = _sanitize_analyze_remove_mask(
                    masks["gray"],
                    remove,
                    masks["hard_protect"],
                    masks["printed_lines"],
                    photo=photo,
                    question_body=masks.get("question_body"),
                    diagram=masks.get("diagram"),
                )
                if photo:
                    answer_bands = _answer_bands(masks["gray"])
                    remove, post_fp = _photo_filter_remove_false_positives(
                        masks["gray"],
                        remove,
                        masks["hard_protect"],
                        masks.get("question_body", np.zeros((h, w), dtype=np.uint8)),
                        masks["printed_lines"],
                        np.zeros((h, w), dtype=np.uint8),
                    )
                    remove, post_sc = _strip_printed_components(
                        masks["gray"], remove, answer_bands=answer_bands
                    )
                    remove, post_sp = _clip_remove_from_printed(
                        remove,
                        masks["hard_protect"],
                        masks["printed_lines"],
                        masks.get("question_body", np.zeros((h, w), dtype=np.uint8)),
                        masks.get("diagram"),
                    )
                    remove, post_sp2, post_sc2 = _photo_final_scrub_remove(
                        masks["gray"],
                        remove,
                        masks["hard_protect"],
                        masks["printed_lines"],
                        masks.get("question_body", np.zeros((h, w), dtype=np.uint8)),
                        answer_bands,
                        np.zeros((h, w), dtype=np.uint8),
                        masks.get("diagram"),
                    )
                    post_sp += post_sp2
                    post_sc += post_sc2
                    if ai_debug is not None:
                        ai_debug["post_ai_stripped_fp"] = post_fp
                        ai_debug["post_ai_stripped_components"] = post_sc
                        ai_debug["post_ai_stripped_print_px"] = post_sp
    except Exception as exc:
        ai_debug = {
            "error": str(exc)[:500],
            "opencv_remove_pct": opencv_remove_pct,
        }

    if ai_debug is None:
        ai_debug = {
            "opencv_remove_pct": opencv_remove_pct,
            "final_remove_pct": _mask_pct(remove),
            "ai_ran": ai_used,
        }
    else:
        ai_debug.setdefault("opencv_remove_pct", opencv_remove_pct)
        ai_debug["final_remove_pct"] = _mask_pct(remove)
    on_hard_px = 0
    if remove.max() > 0:
        on_hard_px = int(((remove > 0) & (masks["hard_protect"] > 0)).sum())
    ai_debug["on_hard_px"] = on_hard_px
    ai_debug["tune_version"] = DETECT_TUNE_VERSION
    ai_debug["print_scrub_success"] = print_scrub_success
    ai_debug["detect_path"] = masks.get("detect_path")

    preview = build_preview_overlay(bgr, remove, diagram)

    _, remove_png = cv2.imencode(".png", remove)
    _, diagram_png = cv2.imencode(".png", diagram)
    _, preview_png = cv2.imencode(".png", preview)

    return WorksheetAnalysis(
        width=w,
        height=h,
        remove_mask_png=remove_png.tobytes(),
        diagram_mask_png=diagram_png.tobytes(),
        preview_png=preview_png.tobytes(),
        printed_pct=_mask_pct(printed),
        handwriting_pct=_mask_pct(remove),
        diagram_pct=_mask_pct(diagram),
        to_remove_pct=_mask_pct(remove),
        has_diagrams=_mask_pct(diagram) > 1.0,
        ai_segmentation_used=ai_used,
        ai_debug=ai_debug,
        opencv_remove_pct=opencv_remove_pct,
    )


def _mask_from_bytes(mask_bytes: bytes, shape: tuple[int, int]) -> np.ndarray:
    arr = np.array(Image.open(io.BytesIO(mask_bytes)).convert("L"))
    h, w = shape
    if arr.shape[:2] != (h, w):
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
    _, binary = cv2.threshold(arr, 127, 255, cv2.THRESH_BINARY)
    return binary


def _compute_safe_remove(
    bgr: np.ndarray,
    remove: np.ndarray,
    protect: np.ndarray | None,
    grid: np.ndarray | None,
    *,
    hard_protect: np.ndarray | None = None,
    printed_lines: np.ndarray | None = None,
) -> np.ndarray:
    """Pixels that may be erased — handwriting mask minus protected print."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if printed_lines is None:
        write_zone = _table_write_zone(h, w, grid)
        answer_bands = _answer_bands(gray)
        printed_lines = _printed_line_mask(gray, write_zone, answer_bands)
    clip = hard_protect if hard_protect is not None else protect
    if clip is None:
        clip = np.zeros((h, w), dtype=np.uint8)
    safe = _sanitize_remove_mask(gray, remove, grid, clip, printed_lines)
    if grid is not None and grid.size:
        safe = cv2.bitwise_and(safe, cv2.bitwise_not(grid))
    return safe


def _worksheet_masks_once(bgr: np.ndarray) -> dict:
    """
    One-pass mask build for the upload wizard.
    Avoids duplicate grid/diagram/strict-protect work (was 2–3× per clean).
    """
    photo = _looks_like_camera_photo(bgr)
    raw_bgr = bgr.copy()
    bgr = _prep_worksheet_bgr(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = gray.shape
    grid, _, _ = _detect_grid(gray)
    write_zone = _table_write_zone(h, w, grid)
    answer_bands = _answer_bands(gray)
    printed_lines = _printed_line_mask(gray, write_zone, answer_bands)
    if grid is not None and grid.max() > 0:
        diagram = np.zeros((h, w), dtype=np.uint8)
    else:
        diagram = _diagram_mask(gray, grid)
    if photo:
        diagram = _photo_diagram_protect(gray, diagram, grid)

    print_layer = _print_preserve(gray)
    question_body = cv2.bitwise_or(
        _question_body_protect(gray, answer_bands, write_zone),
        printed_lines,
    )

    ink = None if photo else _ink_components(gray)
    if photo:
        strict = _fast_photo_strict_protect(gray, diagram, printed_lines, question_body)
    else:
        strict = _strict_protect_mask(gray, grid, diagram, ink=ink)

    hard = cv2.bitwise_and(print_layer, cv2.bitwise_not(write_zone))
    hard = cv2.bitwise_or(hard, printed_lines)
    hard = cv2.bitwise_or(hard, question_body)
    hard = cv2.bitwise_or(hard, diagram)
    if grid is not None and grid.size:
        hard = cv2.bitwise_or(hard, grid)
    hard = cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)
    if photo:
        hard = _extend_photo_print_protect(
            gray, hard, write_zone=write_zone, answer_bands=answer_bands
        )
        hard = cv2.bitwise_or(hard, diagram)

    print_protect = cv2.bitwise_and(print_layer, cv2.bitwise_not(write_zone))
    print_protect = cv2.bitwise_or(print_protect, printed_lines)
    print_protect = cv2.bitwise_or(print_protect, question_body)
    protect = cv2.bitwise_or(strict, print_protect)
    protect = cv2.bitwise_or(protect, diagram)
    if grid is not None and grid.size:
        protect = cv2.bitwise_or(protect, grid)
    protect = cv2.dilate(
        protect, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1
    )

    remove = np.zeros((h, w), dtype=np.uint8)
    detect_path = "build"
    pre_clip_remove_pct = 0.0
    if photo:
        remove, pre_clip_remove_pct = _photo_handwriting_remove_mask(
            gray, hsv, printed_lines, hard, raw_bgr=raw_bgr, diagram=diagram
        )
        detect_path = "photo_fast"
    else:
        remove = _build_remove_mask(gray, hsv, strict, diagram, grid, ink=ink)
        pre_clip_remove_pct = _mask_pct(remove)
        auto = _auto_handwriting_mask(gray, hsv, hard, printed_lines, grid)
        remove = cv2.bitwise_or(remove, auto)
        remove = _sweep_answer_lines(
            gray, remove, answer_bands, hard, printed_lines, write_zone
        )
        remove = _sweep_answer_ink(
            gray, remove, protect, write_zone, printed_lines, print_layer
        )
        remove = _sanitize_remove_mask(gray, remove, grid, hard, printed_lines)
        remove = cv2.bitwise_and(remove, cv2.bitwise_not(hard))
        if _mask_pct(remove) > 15.0:
            remove = _handwriting_only_remove_mask(
                gray, hsv, printed_lines, hard, grid, photo=False
            )

    if not photo:
        remove = cv2.bitwise_and(remove, cv2.bitwise_not(hard))
    answer_bands_pct = _mask_pct(answer_bands)
    low_bands_photo = photo and answer_bands_pct < 1.5
    low_bands_scan = not photo and answer_bands_pct < 2.0
    if photo and _mask_pct(remove) > 16.0:
        if low_bands_photo:
            remove = _trim_remove_mask_budget(
                gray,
                remove,
                max_pct=15.0,
                hard_protect=hard,
                printed_lines=printed_lines,
            )
            detect_path = "photo_trim_cap"
        else:
            remove = _rank_cap_remove_mask(
                gray, hsv, printed_lines, hard, grid, max_pct=14.0
            )
            detect_path = "photo_rank_cap"
    elif not photo and _mask_pct(remove) < 10.0:
        # PDF/scanned exam pages: OpenCV-only path often finds almost nothing — use photo exam recovery.
        remove, pre_clip_remove_pct = _photo_handwriting_remove_mask(
            gray, hsv, printed_lines, hard, raw_bgr=raw_bgr, diagram=diagram
        )
        remove = cv2.bitwise_and(remove, cv2.bitwise_not(hard))
        detect_path = "scan_exam_recovery"
    elif not photo and _mask_pct(remove) > 8.0:
        remove, _ = _photo_handwriting_remove_mask(
            gray, hsv, printed_lines, hard, raw_bgr=raw_bgr, diagram=diagram
        )
        detect_path = "photo_safety_net"
    if not photo and _mask_pct(remove) > 22.0:
        remove = _rank_cap_remove_mask(
            gray, hsv, printed_lines, hard, grid, max_pct=18.0
        )
        remove = cv2.bitwise_and(remove, cv2.bitwise_not(hard))
        detect_path = "rank_cap"

    return {
        "bgr": bgr,
        "gray": gray,
        "photo": photo,
        "grid": grid,
        "printed": print_layer,
        "diagram": diagram,
        "protect": protect,
        "hard_protect": hard,
        "printed_lines": printed_lines,
        "question_body": question_body,
        "remove": remove,
        "low_bands": low_bands_photo or low_bands_scan,
        "answer_bands_pct": answer_bands_pct,
        "pre_clip_remove_pct": pre_clip_remove_pct,
        "detect_path": detect_path,
    }


def _trust_user_remove_mask(
    gray: np.ndarray,
    remove_mask: np.ndarray,
    grid: np.ndarray | None,
    hard_protect: np.ndarray,
    printed_lines: np.ndarray,
) -> np.ndarray:
    """Step 4: honor the user-edited mask from step 2 — only clip table grid lines."""
    _, binary = cv2.threshold(remove_mask, 127, 255, cv2.THRESH_BINARY)
    safe = binary
    if grid is not None and grid.size:
        safe = cv2.bitwise_and(safe, cv2.bitwise_not(grid))
    return safe


def _opencv_clean(
    bgr: np.ndarray,
    safe_remove: np.ndarray,
    printed: np.ndarray,
    diagram: np.ndarray,
    grid: np.ndarray | None,
    protect: np.ndarray | None = None,
    *,
    fast: bool = False,
    trust_user_mask: bool = False,
) -> np.ndarray:
    """
    Remove handwriting while preserving printed questions and layout.
    fast=True uses white fill; trust_user_mask skips protect restore over cleared areas.
    """
    result = bgr.copy()
    if safe_remove.max() > 0:
        if fast:
            result[safe_remove > 0] = (255, 255, 255)
        else:
            patch_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            inpaint_mask = cv2.dilate(safe_remove, patch_k, iterations=1)
            coords = cv2.findNonZero(inpaint_mask)
            if coords is not None:
                x, y, bw, bh = cv2.boundingRect(coords)
                pad = 12
                x0 = max(0, x - pad)
                y0 = max(0, y - pad)
                x1 = min(bgr.shape[1], x + bw + pad)
                y1 = min(bgr.shape[0], y + bh + pad)
                roi = result[y0:y1, x0:x1]
                roi_mask = inpaint_mask[y0:y1, x0:x1]
                if roi_mask.max() > 0:
                    result[y0:y1, x0:x1] = cv2.inpaint(
                        roi, roi_mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA
                    )

    if trust_user_mask:
        diagram_keep = cv2.bitwise_and(diagram, cv2.bitwise_not(safe_remove))
        for c in range(3):
            result[:, :, c] = np.where(diagram_keep > 0, bgr[:, :, c], result[:, :, c])
        if grid is not None and grid.size:
            for c in range(3):
                result[:, :, c] = np.where(grid > 0, bgr[:, :, c], result[:, :, c])
        return result

    for c in range(3):
        result[:, :, c] = np.where(printed > 0, bgr[:, :, c], result[:, :, c])
    if grid is not None and grid.size:
        for c in range(3):
            result[:, :, c] = np.where(grid > 0, bgr[:, :, c], result[:, :, c])
    diagram_keep = cv2.bitwise_and(diagram, cv2.bitwise_not(safe_remove))
    for c in range(3):
        result[:, :, c] = np.where(diagram_keep > 0, bgr[:, :, c], result[:, :, c])
    if protect is not None and protect.size and not trust_user_mask:
        for c in range(3):
            result[:, :, c] = np.where(protect > 0, bgr[:, :, c], result[:, :, c])
    return result


def _maybe_downscale(bgr: np.ndarray, max_side: int = 1600) -> np.ndarray:
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr
    scale = max_side / longest
    return cv2.resize(
        bgr,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA,
    )


def _clean_from_user_mask(
    bgr: np.ndarray,
    remove_mask: np.ndarray,
    *,
    use_ai: bool = False,
) -> tuple[np.ndarray, bool]:
    """Fast apply path — user already edited the mask; skip full re-detection."""
    photo = _looks_like_camera_photo(bgr)
    bgr = _prep_worksheet_bgr(_maybe_downscale(bgr))
    h, w = bgr.shape[:2]
    if remove_mask.shape[:2] != (h, w):
        remove_mask = cv2.resize(remove_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    grid, _, _ = _detect_grid(gray)
    write_zone = _table_write_zone(h, w, grid)
    answer_bands = _answer_bands(gray)
    printed_lines = _printed_line_mask(gray, write_zone, answer_bands)
    printed = _print_preserve(gray)
    question_body = cv2.bitwise_or(
        _question_body_protect(gray, answer_bands, write_zone),
        printed_lines,
    )
    if grid is not None and grid.max() > 0:
        diagram = np.zeros((h, w), dtype=np.uint8)
    else:
        diagram = _diagram_mask(gray, grid)
    if photo:
        diagram = _photo_diagram_protect(gray, diagram, grid)

    hard = cv2.bitwise_and(printed, cv2.bitwise_not(write_zone))
    hard = cv2.bitwise_or(hard, printed_lines)
    hard = cv2.bitwise_or(hard, question_body)
    hard = cv2.bitwise_or(hard, diagram)
    if grid is not None and grid.size:
        hard = cv2.bitwise_or(hard, grid)
    hard = cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)
    if photo:
        hard = _extend_photo_print_protect(
            gray, hard, write_zone=write_zone, answer_bands=answer_bands
        )
        hard = cv2.bitwise_or(hard, diagram)

    safe_remove = _trust_user_remove_mask(gray, remove_mask, grid, hard, printed_lines)
    mask_in_pct = _mask_pct(remove_mask)
    safe_trust_pct = _mask_pct(safe_remove)
    mask_in_px = int((remove_mask > 127).sum()) if remove_mask.max() > 0 else 0
    safe_trust_px = int((safe_remove > 0).sum()) if safe_remove.max() > 0 else 0
    if safe_remove.max() > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        safe_remove = cv2.dilate(safe_remove, k, iterations=1)

    safe_final_pct = _mask_pct(safe_remove)
    safe_final_px = int((safe_remove > 0).sum()) if safe_remove.max() > 0 else 0

    protect = cv2.bitwise_or(hard, diagram)
    result = _opencv_clean(
        bgr,
        safe_remove,
        printed,
        diagram,
        grid,
        protect,
        fast=True,
        trust_user_mask=True,
    )
    return result, False


def _clean_bgr(
    bgr: np.ndarray,
    *,
    use_ai: bool = True,
    remove_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Shared detect + clean on a BGR image. Returns (result_bgr, ai_used)."""
    bgr = _maybe_downscale(bgr)
    h, w = bgr.shape[:2]

    if remove_mask is None:
        masks = _worksheet_masks_once(bgr)
        safe_remove = _compute_safe_remove(
            bgr,
            masks["remove"],
            masks["protect"],
            masks["grid"],
            hard_protect=masks["hard_protect"],
            printed_lines=masks["printed_lines"],
        )
        result = _opencv_clean(
            bgr,
            safe_remove,
            masks["printed"],
            masks["diagram"],
            masks["grid"],
            masks["protect"],
            fast=not use_ai,
        )
        diagram = masks["diagram"]
        protect = masks["protect"]
        printed = masks["printed"]
        grid = masks["grid"]
    else:
        return _clean_from_user_mask(bgr, remove_mask, use_ai=use_ai)

    ai_used = False
    remove_pct = float((safe_remove > 0).mean())
    if use_ai and safe_remove.max() > 0 and remove_pct >= 0.002:
        from app.config import resolve_ai_inpaint_enabled

        if resolve_ai_inpaint_enabled():
            from app.services.poe_client import ai_inpaint_with_mask

            try:
                ai_result = ai_inpaint_with_mask(
                    bgr,
                    result,
                    safe_remove,
                    diagram,
                    printed,
                    grid,
                    protect_mask=protect,
                )
                if ai_result is not None and _print_preserved_enough(
                    bgr, ai_result, cv2.bitwise_or(printed, protect)
                ):
                    result = ai_result
                    ai_used = True
            except Exception:
                pass

    return result, ai_used


def process_worksheet(
    image_bytes: bytes,
    use_ai: bool = True,
) -> tuple[bytes, str, bool]:
    """One-pass upload → clean. No mask previews or duplicate analysis."""
    bgr = _bgr_from_bytes(image_bytes)
    result, ai_used = _clean_bgr(bgr, use_ai=use_ai)
    return _bytes_from_bgr(result, "image/jpeg"), "image/jpeg", ai_used


def _composite_ai_patch(
    bgr: np.ndarray,
    opencv_result: np.ndarray,
    ai_result: np.ndarray,
    safe_remove: np.ndarray,
) -> np.ndarray:
    """
    Apply AI inpaint only inside the removal mask — never replace the full page.
    Prevents the 'scanned black and white' look from whole-image AI regeneration.
    """
    if safe_remove.max() == 0:
        return opencv_result

    patch_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    patch_zone = cv2.dilate(safe_remove, patch_k, iterations=1)
    out = opencv_result.copy()
    for c in range(3):
        out[:, :, c] = np.where(patch_zone > 0, ai_result[:, :, c], opencv_result[:, :, c])
    return out


def _print_preserved_enough(bgr: np.ndarray, candidate: np.ndarray, printed: np.ndarray) -> bool:
    """Reject AI output that erased too much printed content."""
    if candidate.shape[:2] != bgr.shape[:2]:
        return False
    if printed.max() == 0:
        return True
    orig_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cand_gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = printed > 0
    orig_std = float(orig_gray[mask].std())
    cand_std = float(cand_gray[mask].std())
    if orig_std > 8 and cand_std < orig_std * 0.45:
        return False
    diff = np.abs(orig_gray[mask] - cand_gray[mask]).mean()
    return diff < 55


def apply_removal(
    image_bytes: bytes,
    remove_mask_bytes: bytes | None = None,
    use_ai: bool = True,
) -> tuple[bytes, str, bool]:
    bgr = _bgr_from_bytes(image_bytes)
    remove_mask = None
    if remove_mask_bytes:
        # Align mask to the same downscaled/prep dimensions used in analyze + apply.
        prep = _prep_worksheet_bgr(_maybe_downscale(bgr))
        remove_mask = _mask_from_bytes(remove_mask_bytes, prep.shape[:2])
    result, ai_used = _clean_bgr(bgr, use_ai=use_ai, remove_mask=remove_mask)
    return _bytes_from_bgr(result, "image/jpeg"), "image/jpeg", ai_used


def analysis_to_json(analysis: WorksheetAnalysis) -> dict:
    return {
        "width": analysis.width,
        "height": analysis.height,
        "remove_mask_b64": base64.b64encode(analysis.remove_mask_png).decode("ascii"),
        "diagram_mask_b64": base64.b64encode(analysis.diagram_mask_png).decode("ascii"),
        "preview_b64": base64.b64encode(analysis.preview_png).decode("ascii"),
        "stats": {
            "printed_pct": analysis.printed_pct,
            "handwriting_pct": analysis.handwriting_pct,
            "diagram_pct": analysis.diagram_pct,
            "to_remove_pct": analysis.to_remove_pct,
            "has_diagrams": analysis.has_diagrams,
            "ai_segmentation_used": analysis.ai_segmentation_used,
            "opencv_remove_pct": analysis.opencv_remove_pct,
        },
        "ai_debug": analysis.ai_debug,
    }
