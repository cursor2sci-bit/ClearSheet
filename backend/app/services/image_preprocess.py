"""Image preprocessing: deskew, crop, contrast enhancement."""

import io
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from app.prompts import CleanMode
from app.services.ink_removal import remove_ink


def _pil_to_cv(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB")
    return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def _cv_to_pil(arr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _find_document_contour(gray: np.ndarray) -> np.ndarray | None:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    h, w = gray.shape
    min_area = h * w * 0.55  # only crop when contour is most of the page

    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2)

    return None


def _order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _perspective_warp(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = _order_points(pts.astype(np.float32))
    width_a = np.linalg.norm(rect[2] - rect[3])
    width_b = np.linalg.norm(rect[1] - rect[0])
    max_width = int(max(width_a, width_b))
    height_a = np.linalg.norm(rect[1] - rect[2])
    height_b = np.linalg.norm(rect[0] - rect[3])
    max_height = int(max(height_a, height_b))
    max_width = max(max_width, 100)
    max_height = max(max_height, 100)

    dst = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(img, matrix, (max_width, max_height))


def preprocess_image(
    image_bytes: bytes,
    mime_type: str,
    skip_document_detection: bool = False,
    max_dim: int = 2048,
    light_enhance: bool = False,
    mode: CleanMode = "standard",
) -> Tuple[bytes, str]:
    """Auto-orient, optional deskew, ink removal, contrast, resize."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    cv_img = _pil_to_cv(img)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    if not skip_document_detection:
        corners = _find_document_contour(gray)
        if corners is not None:
            cv_img = _perspective_warp(cv_img, corners)

    buf = io.BytesIO()
    _cv_to_pil(cv_img).save(buf, format="JPEG", quality=95)
    current = buf.getvalue()

    aggressive_ink = mode in ("standard", "deep")
    current = remove_ink(current, aggressive=aggressive_ink)

    pil = Image.open(io.BytesIO(current))
    if not light_enhance:
        pil = ImageEnhance.Contrast(pil).enhance(1.08)
        pil = ImageEnhance.Sharpness(pil).enhance(1.05)

    if max(pil.size) > max_dim:
        pil.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    if mime_type == "image/png":
        out = io.BytesIO()
        pil.save(out, format="PNG", optimize=True)
        return out.getvalue(), "image/png"

    if pil.mode in ("RGBA", "P"):
        pil = pil.convert("RGB")

    out = io.BytesIO()
    pil.save(out, format="JPEG", quality=95, optimize=True)
    return out.getvalue(), "image/jpeg"
