"""Score ink blobs as human-written vs computer-printed."""

from dataclasses import dataclass

import cv2
import numpy as np

HANDWRITING_CERTAINTY = 0.80
PRINT_CERTAINTY_THRESHOLD = 0.80  # protect printed ink only when certainty >= this
HANDWRITING_LIKELY_THRESHOLD = 0.10  # mark for removal when handwriting score >= this
HANDWRITING_SUGGEST_MIN = 0.34  # suggest removing ink outside answer zones
HANDWRITING_ANSWER_ZONE_MIN = 0.20  # table cell interiors only
HANDWRITING_ANSWER_LINE_MIN = 0.16  # ink sitting on detected underlines
HANDWRITING_FRAGMENT_MIN = 0.12  # tiny strokes in answer zones
PRINT_PROTECT_THRESHOLD = 0.48  # when in doubt outside answer zones, treat as printed
PRINT_LAYER_MIN_RATIO = 0.42
AMBIGUOUS_PROTECT_MAX = 0.32  # protect ambiguous ink outside removal zones
ANSWER_LINE_OVERLAP = 150  # min answer-band overlap to treat as on a blank line
TABLE_CELL_OVERLAP = 120  # min write-zone overlap to treat as inside a table cell


def _binary_ink(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
    )


def _print_layer(gray: np.ndarray) -> np.ndarray:
    binary = _binary_ink(gray)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)


def human_written_probability(
    gray: np.ndarray,
    labels: np.ndarray,
    component_id: int,
    stats_row: np.ndarray,
) -> float:
    """
    Return 0–1 probability that a connected ink component is human-written.
    High score = messy, irregular strokes — not uniform printed type.
    """
    mask = labels == component_id
    if not mask.any():
        return 0.0

    x = int(stats_row[cv2.CC_STAT_LEFT])
    y = int(stats_row[cv2.CC_STAT_TOP])
    bw = int(stats_row[cv2.CC_STAT_WIDTH])
    bh = int(stats_row[cv2.CC_STAT_HEIGHT])
    area = int(stats_row[cv2.CC_STAT_AREA])

    patch = gray.copy()
    patch[~mask] = 255
    binary = _binary_ink(patch)
    printed = _print_layer(patch)

    ink_pixels = mask.sum()
    print_ratio = float(printed[mask].mean()) / 255.0
    not_printed = 1.0 - print_ratio

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    stroke_vals = dist[mask]
    messiness = min(1.0, float(stroke_vals.std()) / 2.2) if stroke_vals.size else 0.0

    row_hits = np.where(binary.sum(axis=1) > 0)[0]
    baseline_jitter = 0.0
    if len(row_hits) >= 3:
        baseline_jitter = min(1.0, float(np.std(np.diff(row_hits))) / 3.5)

    aspect = bw / max(bh, 1)
    word_like = min(1.0, max(0.0, (aspect - 1.2) / 4.0)) if bw > 28 else 0.0

    roughness = min(1.0, (2.0 * (bw + bh)) / max(area ** 0.5, 1.0) / 8.0)

    large_phrase = min(1.0, area / 450.0) if area > 80 else 0.0

    score = (
        0.28 * not_printed
        + 0.26 * messiness
        + 0.20 * baseline_jitter
        + 0.10 * word_like
        + 0.10 * roughness
        + 0.06 * large_phrase
    )

    if bw > 50 and area > 100:
        if print_ratio < 0.55:
            score = min(1.0, score + 0.14)
    if messiness > 0.35 or baseline_jitter > 0.25:
        if print_ratio < 0.45:
            score = min(1.0, score + 0.10)
    if print_ratio > 0.92 and bw <= 32 and area <= 280 and messiness < 0.20:
        score = max(0.0, score - 0.50)
    elif print_ratio > 0.70 and messiness < 0.28:
        score = max(0.0, score - 0.32)
    elif print_ratio > 0.55 and bh <= 48:
        score = max(0.0, score - 0.22)

    # Uniform small glyphs on a straight baseline = printed worksheet text (phone photos)
    if bh <= 40 and bw >= 6 and baseline_jitter < 0.20 and messiness < 0.25 and area <= 900:
        score = max(0.0, score - 0.38)
    if bh <= 52 and bw >= 120 and baseline_jitter < 0.15:
        score = max(0.0, score - 0.45)

    return float(min(1.0, max(0.0, score)))


def removal_handwriting_score(
    gray: np.ndarray,
    labels: np.ndarray,
    component_id: int,
    stats_row: np.ndarray,
    *,
    in_answer_zone: bool,
    answer_band_overlap: float,
) -> float:
    """
    Handwriting score tuned for removal suggestions.
    Boosts ink on answer lines / in table cells; leaves question text conservative.
    """
    score = human_written_probability(gray, labels, component_id, stats_row)
    if not in_answer_zone:
        return score

    boost = 0.06
    if answer_band_overlap > ANSWER_LINE_OVERLAP:
        boost += 0.06
    if answer_band_overlap > 200:
        boost += 0.05
    return min(1.0, score + boost)


def printed_certainty(
    gray: np.ndarray,
    labels: np.ndarray,
    component_id: int,
    stats_row: np.ndarray,
) -> float:
    """0–1 confidence that ink is machine-printed (inverse of handwriting score)."""
    return 1.0 - human_written_probability(gray, labels, component_id, stats_row)


def is_confidently_printed(
    gray: np.ndarray,
    labels: np.ndarray,
    component_id: int,
    stats_row: np.ndarray,
    threshold: float = PRINT_CERTAINTY_THRESHOLD,
) -> bool:
    return printed_certainty(gray, labels, component_id, stats_row) >= threshold


def looks_like_printed_text(
    gray: np.ndarray,
    labels: np.ndarray,
    component_id: int,
    stats_row: np.ndarray,
    min_print_ratio: float = PRINT_LAYER_MIN_RATIO,
    min_certainty: float = PRINT_PROTECT_THRESHOLD,
) -> bool:
    """True when a blob matches thin uniform printed type rather than pen handwriting."""
    comp = labels == component_id
    if not comp.any():
        return False

    bw = int(stats_row[cv2.CC_STAT_WIDTH])
    bh = int(stats_row[cv2.CC_STAT_HEIGHT])
    area = int(stats_row[cv2.CC_STAT_AREA])

    patch = gray.copy()
    patch[~comp] = 255
    printed = _print_layer(patch)
    print_ratio = float(printed[comp].mean()) / 255.0

    if print_ratio >= min_print_ratio:
        return True
    if printed_certainty(gray, labels, component_id, stats_row) >= min_certainty:
        return True
    # Small uniform glyphs typical of printed worksheets
    if (
        print_ratio >= 0.32
        and bh <= 42
        and bw <= 80
        and area <= 600
        and bw >= 4
    ):
        return True
    return False


def is_human_written(
    gray: np.ndarray,
    labels: np.ndarray,
    component_id: int,
    stats_row: np.ndarray,
    threshold: float = HANDWRITING_CERTAINTY,
) -> bool:
    return human_written_probability(gray, labels, component_id, stats_row) >= threshold


@dataclass
class ConfidenceResult:
    percent: float
    handwriting_removed: float
    remaining_handwriting: float
    printed_preserved: float
    detail: str = ""


def _table_write_mask(gray: np.ndarray, split_row: int) -> np.ndarray:
    """Mask of table cell write areas (middle of cells, excluding number column)."""
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    start_y = split_row if split_row > 0 else int(h * 0.08)
    sw = max(int(w * 0.14), 16)
    wx2 = max(int(w * 0.72), sw + 1)
    mask[start_y:, sw:wx2] = 255
    return mask


def assess_cleaning_confidence(
    original_bytes: bytes,
    cleaned_bytes: bytes,
    split_row: int = 0,
) -> ConfidenceResult:
    """
    Confidence (0–100) that handwriting was removed and printed text kept.
    """
    import io

    from PIL import Image

    from app.services.ink_removal import _bgr_from_bytes, table_ink_ratio

    try:
        orig = np.array(Image.open(io.BytesIO(original_bytes)).convert("L"), dtype=np.uint8)
        clean = np.array(Image.open(io.BytesIO(cleaned_bytes)).convert("L"), dtype=np.uint8)
    except Exception:
        return ConfidenceResult(0.0, 0.0, 1.0, 0.0, "Could not read images.")

    if clean.shape != orig.shape:
        clean = np.array(
            Image.fromarray(clean).resize((orig.shape[1], orig.shape[0])),
            dtype=np.uint8,
        )

    orig_bgr = _bgr_from_bytes(original_bytes)
    clean_bgr = _bgr_from_bytes(cleaned_bytes)
    if clean_bgr.shape[:2] != orig_bgr.shape[:2]:
        clean_bgr = cv2.resize(clean_bgr, (orig_bgr.shape[1], orig_bgr.shape[0]))

    table_start = split_row if split_row > 0 else 0
    orig_table = orig_bgr[table_start:]
    clean_table = clean_bgr[table_start:]

    orig_density = table_ink_ratio(orig_table)
    clean_density = table_ink_ratio(clean_table)
    removal_ratio = 1.0 - min(1.0, clean_density / max(orig_density, 0.001))

    write_mask = _table_write_mask(orig, split_row)
    clean_bin = _binary_ink(clean) & write_mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_bin)
    remaining_hw = 0
    orig_area = max(int((_binary_ink(orig) & write_mask).sum() / 255), 1)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 24:
            continue
        prob = human_written_probability(clean, labels, i, stats[i])
        if prob >= 0.70:
            remaining_hw += area

    remaining_ratio = min(1.0, remaining_hw / orig_area)

    num_col = max(int(orig.shape[1] * 0.14), 16)
    num_mask = np.zeros(orig.shape, dtype=np.uint8)
    num_mask[table_start:, :num_col] = 255
    orig_nums = _binary_ink(orig) & num_mask
    clean_nums = _binary_ink(clean) & num_mask
    num_orig = max(int(orig_nums.sum() / 255), 1)
    num_kept = int(clean_nums.sum() / 255)
    printed_preserved = min(1.0, num_kept / num_orig)

    percent = 100.0 * (
        0.55 * removal_ratio
        + 0.30 * (1.0 - remaining_ratio)
        + 0.15 * printed_preserved
    )
    if clean_density < 0.06:
        percent = max(percent, 90.0 - remaining_ratio * 20.0)
    percent = round(min(99.0, max(0.0, percent)), 1)

    if percent >= 85:
        detail = "Handwriting removed; printed numbers and layout preserved."
    elif percent >= 70:
        detail = "Most handwriting removed; some faint marks may remain."
    else:
        detail = "Some handwriting may still remain - try Clear it again (deep mode)."

    return ConfidenceResult(
        percent=percent,
        handwriting_removed=round(removal_ratio * 100, 1),
        remaining_handwriting=round(remaining_ratio * 100, 1),
        printed_preserved=round(printed_preserved * 100, 1),
        detail=detail,
    )
