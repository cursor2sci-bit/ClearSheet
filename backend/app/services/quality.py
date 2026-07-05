"""Quality checks for cleaned worksheet images."""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class QualityResult:
    passed: bool
    score: float
    reason: str = ""


def _size_ratio(a: int, b: int) -> float:
    if b == 0:
        return 0.0
    return min(a, b) / max(a, b)


def _region_correlation(orig_arr: np.ndarray, clean_arr: np.ndarray, y_start: float, y_end: float) -> float:
    h = orig_arr.shape[0]
    y0, y1 = int(h * y_start), int(h * y_end)
    o = orig_arr[y0:y1].flatten()
    c = clean_arr[y0:y1].flatten()
    if o.std() < 1 or c.std() < 1:
        return 1.0
    return float(np.corrcoef(o, c)[0, 1])


def assess_cleaned_image(
    original_bytes: bytes,
    cleaned_bytes: bytes,
    min_score: float = 0.35,
    relaxed: bool = False,
    require_cleaning: bool = False,
) -> QualityResult:
    if not cleaned_bytes or len(cleaned_bytes) < 512:
        return QualityResult(False, 0.0, "Output image is empty or too small.")

    try:
        original = Image.open(io.BytesIO(original_bytes)).convert("L")
        cleaned = Image.open(io.BytesIO(cleaned_bytes)).convert("L")
    except Exception:
        return QualityResult(False, 0.0, "Could not read output image.")

    ow, oh = original.size
    cw, ch = cleaned.size
    if _size_ratio(ow, cw) < 0.90 or _size_ratio(oh, ch) < 0.90:
        return QualityResult(False, 0.0, "Output dimensions do not match the original.")

    orig_arr = np.array(original, dtype=np.float32)
    clean_arr = np.array(cleaned.resize(original.size), dtype=np.float32)

    if clean_arr.std() < 5:
        return QualityResult(False, 0.0, "Output appears blank or uniform.")

    diff = np.abs(orig_arr - clean_arr).mean() / 255.0

    if require_cleaning and diff < 0.008:
        return QualityResult(False, diff, "Handwriting was not removed — try Deep clean.")

    if diff < 0.002:
        return QualityResult(False, diff, "No visible cleaning was applied.")

    if diff > 0.25:
        return QualityResult(
            False,
            diff,
            "Output changed too much — printed text may have been altered.",
        )

    orig_flat = orig_arr.flatten()
    clean_flat = clean_arr.flatten()
    if orig_flat.std() > 1 and clean_flat.std() > 1:
        corr = float(np.corrcoef(orig_flat, clean_flat)[0, 1])
        min_corr = 0.55 if relaxed else 0.75
        if corr < min_corr:
            return QualityResult(
                False,
                corr,
                "Document structure was altered — result may have regenerated text.",
            )
    else:
        corr = 0.5

    # Top of page (Q10, Q11) — allow answer-line cleaning to lower correlation
    top_corr = _region_correlation(orig_arr, clean_arr, 0.0, 0.22)
    if top_corr < 0.35:
        return QualityResult(False, top_corr, "Top questions (e.g. Q10) were altered or removed.")

    edge_orig = np.abs(np.diff(orig_arr, axis=1)).mean()
    edge_clean = np.abs(np.diff(clean_arr, axis=1)).mean()
    edge_ratio = edge_clean / edge_orig if edge_orig > 0 else 1.0

    if edge_orig > 0 and edge_ratio < (0.12 if relaxed else 0.18):
        return QualityResult(False, 0.2, "Output lost too much document structure.")

    score = min(1.0, corr * 0.5 + min(diff * 3.0, 0.35) + edge_ratio * 0.15 + top_corr * 0.1)
    threshold = min_score if not relaxed else min(min_score, 0.22)

    if score < threshold:
        return QualityResult(False, score, "Quality score too low.")

    return QualityResult(True, score)
