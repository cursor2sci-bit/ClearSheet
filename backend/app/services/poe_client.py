"""
Worksheet cleaning: OpenCV-first (no API quota needed).
Optional AI table pass on Deep mode when AI_ENABLED=true and an API key is set.
Supports OpenRouter (recommended) and legacy Poe OpenAI-compatible API.
"""

import base64
import io
import json
import re
from typing import Literal, Tuple

import httpx
import numpy as np
from openai import OpenAI
from PIL import Image

from app.config import ENV_FILE, get_settings, read_env_file, resolve_ai_enabled, resolve_api_key
from app.prompts import (
    MASK_INPAINT_GUIDELINES,
    TABLE_USER_MESSAGE,
    CleanMode,
    get_segmentation_system_prompt,
    get_table_prompt,
)
from app.services.ink_removal import (
    clean_worksheet_opencv,
    extract_table_region_bytes,
    merge_table_ai_result,
    table_ink_ratio,
)
from app.services.handwriting_classifier import ConfidenceResult, assess_cleaning_confidence
from app.services.quality import assess_cleaned_image

ImageSource = Literal["photo", "pdf"]

IMAGE_MARKDOWN_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
BASE64_DATA_URL_RE = re.compile(r"data:image/[^;]+;base64,([A-Za-z0-9+/=]+)")

OPENROUTER_IMAGES_URL = "https://openrouter.ai/api/v1/images"


def _file_env() -> dict[str, str]:
    return read_env_file()


def _api_key() -> str:
    return resolve_api_key()


def _uses_openrouter() -> bool:
    env = _file_env()
    cfg = get_settings()
    if env.get("OPENROUTER_API_KEY") or cfg.openrouter_api_key:
        return True
    if env.get("POE_API_KEY") or cfg.poe_api_key:
        return False
    return "openrouter.ai" in (env.get("OPENROUTER_BASE_URL") or cfg.openrouter_base_url)


def _ai_enabled() -> bool:
    return resolve_ai_enabled()


def _ai_available() -> bool:
    """AI table pass is opt-in; OpenCV handles all modes by default."""
    return _ai_enabled() and bool(_api_key())


def get_ai_client() -> OpenAI:
    api_key = _api_key()
    env = _file_env()
    cfg = get_settings()
    if _uses_openrouter():
        base_url = env.get("OPENROUTER_BASE_URL") or cfg.openrouter_base_url
    else:
        base_url = env.get("POE_BASE_URL") or cfg.poe_base_url
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY (or POE_API_KEY) is not set.")
    return OpenAI(api_key=api_key, base_url=base_url)


def mime_to_data_url(image_bytes: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def extract_image_from_response(content: str) -> Tuple[bytes, str]:
    if not content:
        raise ValueError("Model returned an empty response.")

    base64_match = BASE64_DATA_URL_RE.search(content)
    if base64_match:
        return base64.b64decode(base64_match.group(1)), "image/png"

    markdown_match = IMAGE_MARKDOWN_RE.search(content)
    if markdown_match:
        url = markdown_match.group(1).strip().strip('"').strip("'")
        if url.startswith("data:"):
            header, _, data = url.partition(",")
            mime = header.split(";")[0].replace("data:", "") or "image/png"
            return base64.b64decode(data), mime

        with httpx.Client(timeout=120.0, follow_redirects=True) as client:
            response = client.get(url)
            response.raise_for_status()
            mime = response.headers.get("content-type", "image/png").split(";")[0]
            return response.content, mime

    raise ValueError("Model did not return a clean image.")


def _models_for_mode(mode: CleanMode) -> list[str]:
    env = _file_env()
    cfg = get_settings()
    models: list[str] = []
    for m in (
        env.get("AI_MODEL") or env.get("OPENROUTER_MODEL") or env.get("POE_MODEL") or cfg.ai_model,
        env.get("AI_IMAGE_FALLBACK_MODEL")
        or env.get("OPENROUTER_IMAGE_FALLBACK_MODEL")
        or env.get("POE_IMAGE_FALLBACK_MODEL")
        or cfg.ai_image_fallback_model,
    ):
        if m and m not in models:
            models.append(m)
    return models


def _questions_preserved(original_bytes: bytes, cleaned_bytes: bytes) -> bool:
    orig = np.array(Image.open(io.BytesIO(original_bytes)).convert("L"), dtype=np.float32)
    clean = np.array(Image.open(io.BytesIO(cleaned_bytes)).convert("L"), dtype=np.float32)
    if clean.shape != orig.shape:
        return False
    h = orig.shape[0]
    split_guess = int(h * 0.12)
    if orig[:split_guess].std() > 10 and clean[:split_guess].std() < orig[:split_guess].std() * 0.5:
        return False
    return True


def _call_openrouter_image(
    image_bytes: bytes,
    prompt: str,
    model: str,
    *,
    resolution: str = "1K",
) -> bytes:
    """Image-to-image editing via OpenRouter's dedicated Image API."""
    api_key = _api_key()
    cfg = get_settings()
    data_url = mime_to_data_url(image_bytes, "image/jpeg")

    with httpx.Client(timeout=90.0) as client:
        response = client.post(
            OPENROUTER_IMAGES_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": cfg.frontend_url,
                "X-Title": "ClearSheet",
            },
            json={
                "model": model,
                "prompt": prompt,
                "input_references": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
                "output_format": "jpeg",
                "resolution": resolution,
            },
        )
        if response.status_code >= 400:
            detail = response.text[:500]
            raise ValueError(f"OpenRouter image API error ({response.status_code}): {detail}")

        payload = response.json()
        items = payload.get("data") or []
        if not items or not items[0].get("b64_json"):
            raise ValueError("OpenRouter did not return an image.")
        return base64.b64decode(items[0]["b64_json"])


def _vision_model() -> str:
    env = _file_env()
    cfg = get_settings()
    return (
        env.get("AI_VISION_MODEL")
        or env.get("OPENROUTER_VISION_MODEL")
        or cfg.ai_vision_model
    )


VISION_MODEL_FALLBACKS = (
    "bytedance-seed/seed-1.6-flash",
    "bytedance-seed/seed-1.6",
    "mistralai/mistral-small-3.1-24b-instruct",
)


def _vision_model_retryable(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "403",
            "404",
            "region",
            "not available",
            "no endpoints",
            "not a valid model",
        )
    )


def _vision_model_candidates() -> list[str]:
    primary = _vision_model()
    seen = {primary}
    out = [primary]
    for model in VISION_MODEL_FALLBACKS:
        if model not in seen:
            out.append(model)
            seen.add(model)
    return out


SEGMENTATION_SYSTEM_PROMPT = get_segmentation_system_prompt()


SEGMENTATION_USER_PROMPT = (
    "Process this worksheet document. Remove all student answers and handwritten ink. "
    "Keep all printed questions, headers, and table structure intact. "
    "Use the printed-vs-handwriting visual cues: straight uniform font = printed (protect); "
    "irregular slanted pen strokes in blanks = handwriting (remove). "
    "Draw protect boxes ONLY over printed question text and headers (>80% sure). "
    "NEVER draw protect boxes over handwritten pen strokes or filled answers. "
    "Draw remove boxes that fully cover (fill) every handwriting stroke and red/blue pen mark. "
    "Remove boxes must be solid filled rectangles, not outlines or rings."
)


JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}")


def _parse_segmentation_json(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    match = JSON_OBJECT_RE.search(content)
    if not match:
        raise ValueError("No JSON object in vision model response.")
    return json.loads(match.group(0))


def _jpeg_for_vision(bgr: np.ndarray, max_side: int = 1536) -> bytes:
    import cv2

    from app.services.ink_removal import _bytes_from_bgr

    h, w = bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        resized = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        resized = bgr
    return _bytes_from_bgr(resized, "image/jpeg")


def _bbox_mask_overlap_pct(
    mask: np.ndarray,
    x: float,
    y: float,
    rw: float,
    rh: float,
) -> float:
    ih, iw = mask.shape[:2]
    x1 = max(0, int(x * iw))
    y1 = max(0, int(y * ih))
    x2 = min(iw, int((x + rw) * iw))
    y2 = min(ih, int((y + rh) * ih))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    patch = mask[y1:y2, x1:x2]
    return float((patch > 0).mean()) * 100.0


def _bbox_center_in_mask(
    mask: np.ndarray,
    x: float,
    y: float,
    rw: float,
    rh: float,
) -> bool:
    ih, iw = mask.shape[:2]
    cx = min(iw - 1, max(0, int((x + rw * 0.5) * iw)))
    cy = min(ih - 1, max(0, int((y + rh * 0.5) * ih)))
    return mask[cy, cx] > 0


def _apply_bbox_mask(
    mask: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    value: int = 255,
) -> None:
    ih, iw = mask.shape[:2]
    x1 = max(0, int(x * iw))
    y1 = max(0, int(y * ih))
    x2 = min(iw, int((x + w) * iw))
    y2 = min(ih, int((y + h) * ih))
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = value


def ai_refine_worksheet_masks(
    bgr: np.ndarray,
    opencv_remove: np.ndarray,
    opencv_diagram: np.ndarray,
    print_preserve: np.ndarray,
    *,
    hard_protect: np.ndarray | None = None,
    add_only_merge: bool = False,
) -> tuple[np.ndarray, np.ndarray, bool, dict | None]:
    """
    Use a vision LLM to refine protect/remove masks per user guidelines.
    Returns (remove_mask, diagram_mask, ai_was_used, debug_info).
    """
    if not _ai_available():
        return opencv_remove, opencv_diagram, False, None

    import cv2

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if hard_protect is None:
        hard_protect = np.zeros((h, w), dtype=np.uint8)
    image_bytes = _jpeg_for_vision(bgr)
    data_url = mime_to_data_url(image_bytes, "image/jpeg")

    client = get_ai_client()
    response = None
    model_used = None
    last_error: Exception | None = None
    for model in _vision_model_candidates():
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SEGMENTATION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": SEGMENTATION_USER_PROMPT,
                            },
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
                stream=False,
                temperature=0.1,
            )
            model_used = model
            break
        except Exception as exc:
            last_error = exc
            if _vision_model_retryable(exc):
                continue
            raise
    if response is None:
        raise last_error or ValueError("All vision models failed.")
    content = response.choices[0].message.content or ""
    payload = _parse_segmentation_json(content)

    ai_protect = np.zeros((h, w), dtype=np.uint8)
    ai_diagram = opencv_diagram.copy()
    ai_remove = np.zeros((h, w), dtype=np.uint8)
    protect_skipped = 0
    remove_skipped = 0

    for region in payload.get("protect") or []:
        try:
            rtype = str(region.get("type", "")).lower()
            certainty = float(region.get("certainty", 100))
            x, y, rw, rh = (
                float(region["x"]),
                float(region["y"]),
                float(region["w"]),
                float(region["h"]),
            )
        except (KeyError, TypeError, ValueError):
            continue

        if rtype == "printed" and certainty <= 80:
            continue

        ink_overlap = _bbox_mask_overlap_pct(opencv_remove, x, y, rw, rh)
        if ink_overlap > 4.0:
            protect_skipped += 1
            continue

        if rtype in ("diagram", "question_number", "table_structure", "printed"):
            if rtype == "diagram":
                _apply_bbox_mask(ai_diagram, x, y, rw, rh)
            _apply_bbox_mask(ai_protect, x, y, rw, rh)
            continue

        _apply_bbox_mask(ai_protect, x, y, rw, rh)

    for region in payload.get("remove") or []:
        try:
            x, y, rw, rh = (
                float(region["x"]),
                float(region["y"]),
                float(region["w"]),
                float(region["h"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        if _bbox_center_in_mask(hard_protect, x, y, rw, rh) and _bbox_mask_overlap_pct(
            hard_protect, x, y, rw, rh
        ) > 35.0:
            remove_skipped += 1
            continue
        _apply_bbox_mask(ai_remove, x, y, rw, rh)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ai_remove = cv2.dilate(ai_remove, k3, iterations=1)

    opencv_before = int(np.count_nonzero(opencv_remove))
    if add_only_merge:
        remove = cv2.bitwise_or(opencv_remove, ai_remove)
        clipped_by_protect = 0
    else:
        remove = cv2.bitwise_and(opencv_remove, cv2.bitwise_not(ai_protect))
        extra_remove = cv2.bitwise_and(ai_remove, cv2.bitwise_not(ai_protect))
        remove = cv2.bitwise_or(remove, extra_remove)
        clipped_by_protect = opencv_before - int(
            np.count_nonzero(cv2.bitwise_and(opencv_remove, cv2.bitwise_not(ai_protect)))
        )

    diagram = cv2.bitwise_or(opencv_diagram, ai_diagram)
    diagram = cv2.bitwise_and(diagram, cv2.bitwise_not(remove))

    ai_debug = {
        "model_used": model_used,
        "raw_response": content,
        "parsed": payload,
        "protect_boxes": len(payload.get("protect") or []),
        "remove_boxes": len(payload.get("remove") or []),
        "merged_remove_pct": float(np.count_nonzero(remove)) / max(1, remove.size) * 100,
        "protect_skipped": protect_skipped,
        "remove_skipped": remove_skipped,
        "clipped_by_protect_px": clipped_by_protect,
        "add_only_merge": add_only_merge,
    }

    return remove, diagram, True, ai_debug


MASK_INPAINT_PROMPT = (
    MASK_INPAINT_GUIDELINES
    + "\nThis image may be a cropped answer region. "
    "Fill erased handwriting with clean blank paper matching the surrounding tone. "
    "Do not alter any printed text. Output the same crop size."
)


def _inpaint_crop_bounds(
    remove_mask: np.ndarray, shape: tuple[int, int], pad: int = 48
) -> tuple[int, int, int, int]:
    import cv2

    h, w = shape
    coords = cv2.findNonZero(remove_mask)
    if coords is None:
        return 0, 0, w, h
    x, y, bw, bh = cv2.boundingRect(coords)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)
    crop_w, crop_h = x2 - x1, y2 - y1
    if crop_w * crop_h > 0.72 * w * h:
        return 0, 0, w, h
    return x1, y1, x2, y2


def _build_inpaint_guidance(
    base: np.ndarray,
    remove_mask: np.ndarray,
    diagram_mask: np.ndarray,
) -> np.ndarray:
    import cv2

    guidance = base.copy()
    tint = np.zeros_like(base)
    tint[:, :, 2] = remove_mask
    blue = np.zeros_like(base)
    blue[:, :, 0] = cv2.bitwise_and(diagram_mask, cv2.bitwise_not(remove_mask))
    guidance = cv2.addWeighted(guidance, 0.65, tint, 0.30, 0)
    guidance = cv2.addWeighted(guidance, 0.92, blue, 0.08, 0)
    return guidance


def _restore_protected_pixels(
    original: np.ndarray,
    candidate: np.ndarray,
    printed_mask: np.ndarray,
    diagram_mask: np.ndarray,
    remove_mask: np.ndarray,
    grid: np.ndarray | None,
    protect_mask: np.ndarray | None,
) -> np.ndarray:
    import cv2

    out = candidate.copy()
    for c in range(3):
        out[:, :, c] = np.where(printed_mask > 0, original[:, :, c], out[:, :, c])
    if protect_mask is not None and protect_mask.size:
        for c in range(3):
            out[:, :, c] = np.where(protect_mask > 0, original[:, :, c], out[:, :, c])
    if grid is not None and grid.size:
        for c in range(3):
            out[:, :, c] = np.where(grid > 0, original[:, :, c], out[:, :, c])
    diagram_keep = cv2.bitwise_and(diagram_mask, cv2.bitwise_not(remove_mask))
    for c in range(3):
        out[:, :, c] = np.where(diagram_keep > 0, original[:, :, c], out[:, :, c])
    return out


def ai_inpaint_with_mask(
    bgr: np.ndarray,
    opencv_result: np.ndarray,
    remove_mask: np.ndarray,
    diagram_mask: np.ndarray,
    printed_mask: np.ndarray,
    grid: np.ndarray | None = None,
    protect_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Refine OpenCV-cleaned answer areas via a cropped AI inpaint pass."""
    if not _ai_available():
        return None

    import cv2

    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = _inpaint_crop_bounds(remove_mask, (h, w))
    crop_remove = remove_mask[y1:y2, x1:x2]
    if crop_remove.max() == 0:
        return None

    base = opencv_result[y1:y2, x1:x2]
    crop_diagram = diagram_mask[y1:y2, x1:x2]
    guidance = _build_inpaint_guidance(base, crop_remove, crop_diagram)

    from app.services.ink_removal import _bytes_from_bgr

    raw = _bytes_from_bgr(guidance, "image/jpeg")
    last_error: Exception | None = None
    crop_h, crop_w = base.shape[:2]
    resolution = "1K" if max(crop_w, crop_h) <= 1280 else "2K"

    for model in _models_for_mode("deep"):
        try:
            cleaned_bytes = _call_openrouter_image(
                raw, MASK_INPAINT_PROMPT, model, resolution=resolution
            )
            cleaned = cv2.cvtColor(
                np.array(Image.open(io.BytesIO(cleaned_bytes)).convert("RGB")),
                cv2.COLOR_RGB2BGR,
            )
            if cleaned.shape[:2] != (crop_h, crop_w):
                cleaned = cv2.resize(cleaned, (crop_w, crop_h), interpolation=cv2.INTER_AREA)

            crop_orig = bgr[y1:y2, x1:x2]
            crop_printed = printed_mask[y1:y2, x1:x2]
            crop_protect = (
                protect_mask[y1:y2, x1:x2] if protect_mask is not None else None
            )
            crop_grid = grid[y1:y2, x1:x2] if grid is not None and grid.size else None
            cleaned = _restore_protected_pixels(
                crop_orig,
                cleaned,
                crop_printed,
                crop_diagram,
                crop_remove,
                crop_grid,
                crop_protect,
            )

            out = opencv_result.copy()
            patch_zone = cv2.dilate(
                crop_remove,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                iterations=1,
            )
            for c in range(3):
                out[y1:y2, x1:x2, c] = np.where(
                    patch_zone > 0,
                    cleaned[:, :, c],
                    out[y1:y2, x1:x2, c],
                )
            return out
        except Exception as exc:
            last_error = exc

    if last_error:
        raise last_error
    return None


def _call_openrouter_table(table_bytes: bytes, mode: CleanMode, model: str) -> bytes:
    prompt = f"{get_table_prompt(mode)}\n\n{TABLE_USER_MESSAGE}"
    return _call_openrouter_image(table_bytes, prompt, model)


def _call_chat_image(table_bytes: bytes, mode: CleanMode, model: str) -> bytes:
    """Legacy Poe / chat-completions path for image-returning bots."""
    client = get_ai_client()
    data_url = mime_to_data_url(table_bytes, "image/jpeg")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": get_table_prompt(mode)},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": TABLE_USER_MESSAGE},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
        stream=False,
    )
    content = response.choices[0].message.content or ""
    cleaned, _ = extract_image_from_response(content)
    return cleaned


def _call_ai_table(table_bytes: bytes, mode: CleanMode) -> bytes:
    last_error: Exception | None = None

    for model in _models_for_mode(mode):
        try:
            if _uses_openrouter():
                return _call_openrouter_table(table_bytes, mode, model)
            return _call_chat_image(table_bytes, mode, model)
        except Exception as exc:
            last_error = exc

    raise last_error or ValueError("AI table cleaning failed.")


def _try_ai_table_clean(
    original_bytes: bytes,
    opencv_bytes: bytes,
    split_row: int,
    mode: CleanMode,
) -> bytes | None:
    if mode != "deep" or not _ai_available():
        return None

    try:
        from app.services.ink_removal import _bgr_from_bytes

        opencv_before = table_ink_ratio(
            _bgr_from_bytes(extract_table_region_bytes(opencv_bytes, split_row))
        )
        table_crop = extract_table_region_bytes(opencv_bytes, split_row)
        ai_table = _call_ai_table(table_crop, mode)
        merged = merge_table_ai_result(original_bytes, opencv_bytes, ai_table, split_row)

        if not _questions_preserved(original_bytes, merged):
            return None

        ai_after = table_ink_ratio(
            _bgr_from_bytes(extract_table_region_bytes(merged, split_row))
        )
        if ai_after > opencv_before * 1.15:
            return None

        return merged
    except Exception:
        return None


def restore_worksheet(
    image_bytes: bytes,
    mime_type: str,
    mode: CleanMode = "standard",
    source: ImageSource = "photo",
) -> Tuple[bytes, str, ConfidenceResult]:
    """Clean worksheet using OpenCV. AI pass is optional and never required."""
    deep = mode == "deep"
    opencv_clean, split_row = clean_worksheet_opencv(image_bytes, deep=deep)

    ai_clean = _try_ai_table_clean(image_bytes, opencv_clean, split_row, mode)
    result = ai_clean if ai_clean is not None else opencv_clean

    assess_cleaned_image(
        image_bytes,
        result,
        min_score=0.15,
        relaxed=True,
        require_cleaning=False,
    )

    confidence = assess_cleaning_confidence(image_bytes, result, split_row)
    return result, "image/jpeg", confidence


# Backward-compatible aliases
get_poe_client = get_ai_client
