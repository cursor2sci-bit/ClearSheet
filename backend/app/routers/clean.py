import asyncio
import base64
import io
import json
import time
import uuid
import zipfile
from pathlib import Path
from typing import List, Optional

_DEBUG_LOG = Path(__file__).resolve().parent.parent.parent.parent / "debug-d8083a.log"


def _agent_log(location: str, message: str, data: dict, hypothesis_id: str = "") -> None:
    # #region agent log
    try:
        payload = {
            "sessionId": "d8083a",
            "timestamp": int(time.time() * 1000),
            "location": location,
            "message": message,
            "data": data,
            "hypothesisId": hypothesis_id,
        }
        with _DEBUG_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, default=str) + "\n")
    except Exception:
        pass
    # #endregion

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy.orm import Session

from app.config import ENV_FILE, get_settings, read_env_file, resolve_ai_enabled, resolve_api_key
from app.network import get_lan_ipv4
from app.database import get_db
from app.models import Job, User, Worksheet
from app.prompts import CleanMode
from app.services.auth import check_user_quota, get_current_user, require_user
from app.services.jobs import create_job, get_job
from app.services.pdf import images_to_pdf, pdf_to_images
from app.services.poe_client import restore_worksheet
from app.services.segmentation import (
    DETECT_TUNE_VERSION,
    analysis_to_json,
    analyze_worksheet,
    apply_removal,
    process_worksheet,
)
from app.services.storage import save_bytes
from app.services.usage import check_and_increment

router = APIRouter(prefix="/api", tags=["clear-sheet"])

IMAGE_TYPES = {"image/jpeg", "image/png", "image/jpg"}
PDF_TYPE = "application/pdf"


def _ascii_header(value: str) -> str:
    """HTTP response headers must be latin-1 encodable."""
    return (
        value.replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .encode("latin-1", "replace")
        .decode("latin-1")
    )


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client:
        return request.client.host
    return "local"


def _normalize_mime(content_type: str | None) -> str:
    mime = content_type or "image/jpeg"
    return "image/jpeg" if mime == "image/jpg" else mime


@router.get("/health")
async def health():
    file_env = read_env_file()
    cfg = get_settings()
    api_key = resolve_api_key()
    openrouter_key = file_env.get("OPENROUTER_API_KEY") or cfg.openrouter_api_key
    uses_openrouter = bool(openrouter_key) or "openrouter" in (
        file_env.get("OPENROUTER_BASE_URL") or cfg.openrouter_base_url
    )
    ai_on = resolve_ai_enabled()
    primary_model = (
        file_env.get("AI_MODEL")
        or file_env.get("OPENROUTER_MODEL")
        or file_env.get("POE_MODEL")
        or cfg.ai_model
    )
    fallback_model = (
        file_env.get("AI_IMAGE_FALLBACK_MODEL")
        or file_env.get("OPENROUTER_IMAGE_FALLBACK_MODEL")
        or file_env.get("POE_IMAGE_FALLBACK_MODEL")
        or cfg.ai_image_fallback_model
    )
    from app.services.segmentation import DETECT_TUNE_VERSION

    lan_ip = get_lan_ipv4()
    port = cfg.bind_port
    lan_app_url = f"http://{lan_ip}:{port}" if lan_ip else None

    return {
        "status": "ok",
        "app": "ClearSheet",
        "detect_tune_version": DETECT_TUNE_VERSION,
        "lan_ip": lan_ip,
        "lan_app_url": lan_app_url,
        "opencv_ready": True,
        "api_key_configured": bool(api_key),
        "ai_provider": "openrouter" if uses_openrouter else ("poe" if api_key else None),
        "ai_enabled": ai_on and bool(api_key),
        "model": primary_model,
        "image_fallback_model": fallback_model,
        "max_upload_mb": cfg.max_upload_mb,
        "max_pdf_pages": cfg.max_pdf_pages,
        "daily_page_limit": cfg.daily_page_limit,
        "pdf_parallel_workers": cfg.pdf_parallel_workers,
        "enforce_limits": cfg.enforce_limits,
        "version": "2.4.0",
        "app_version": "1.7.0",
        "workflow": "detect-edit-clear",
    }


@router.post("/clear-sheet/pdf/extract")
async def extract_pdf_pages(file: UploadFile = File(...)):
    """Extract PDF pages as JPEG images for the review wizard."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty PDF.")

    mime = _normalize_mime(file.content_type)
    filename = (file.filename or "").lower()
    is_pdf = mime == PDF_TYPE or mime == "application/octet-stream" or filename.endswith(".pdf")
    if not is_pdf:
        raise HTTPException(status_code=400, detail="Upload a PDF file.")

    try:
        pages = await asyncio.to_thread(pdf_to_images, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc

    from PIL import Image

    encoded_pages = []
    max_side = 1600
    for i, page_png in enumerate(pages):
        img = Image.open(io.BytesIO(page_png)).convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / longest
            img = img.resize(
                (int(w * scale), int(h * scale)),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85, optimize=True)
        encoded_pages.append(
            {
                "index": i,
                "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                "mime": "image/jpeg",
            }
        )

    return {
        "page_count": len(encoded_pages),
        "filename": file.filename or "worksheet.pdf",
        "pages": encoded_pages,
    }


@router.post("/clear-sheet/assemble-pdf")
async def assemble_cleaned_pdf(files: List[UploadFile] = File(...)):
    """Combine cleaned page images into a single PDF."""
    if not files:
        raise HTTPException(status_code=400, detail="No pages provided.")

    page_bytes: list[bytes] = []
    for f in files:
        raw = await f.read()
        if raw:
            page_bytes.append(raw)

    if not page_bytes:
        raise HTTPException(status_code=400, detail="Empty pages.")

    try:
        pdf_out = await asyncio.to_thread(images_to_pdf, page_bytes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not build PDF: {exc}") from exc

    return Response(
        content=pdf_out,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="clean-worksheet.pdf"'},
    )


@router.post("/clear-sheet/analyze-batch")
async def analyze_batch(files: List[UploadFile] = File(...)):
    """Detect handwriting on multiple pages in parallel (full tune-v33 + AI rescue when needed)."""
    if not files:
        raise HTTPException(status_code=400, detail="No pages provided.")

    page_data: list[bytes] = []
    for i, upload in enumerate(files):
        mime = _normalize_mime(upload.content_type)
        if mime not in IMAGE_TYPES:
            raise HTTPException(status_code=400, detail=f"Page {i + 1}: upload PNG or JPEG.")
        raw = await upload.read()
        if not raw:
            raise HTTPException(status_code=400, detail=f"Page {i + 1} is empty.")
        page_data.append(raw)

    cfg = get_settings()
    # Limit concurrency so vision rescue stays reliable on multi-page PDFs.
    workers = max(1, min(cfg.pdf_parallel_workers, 3))
    sem = asyncio.Semaphore(workers)
    batch_t0 = time.perf_counter()
    _agent_log(
        "clean.py:analyze_batch",
        "batch_start",
        {"page_count": len(page_data), "workers": workers, "skip_ai": False},
        "H1",
    )

    async def _analyze_one(idx: int, raw: bytes):
        async with sem:
            t0 = time.perf_counter()
            try:
                result = await asyncio.to_thread(analyze_worksheet, raw)
            except Exception as exc:
                raise HTTPException(
                    status_code=500, detail=f"Analysis failed on page {idx + 1}: {exc}"
                ) from exc
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            _agent_log(
                "clean.py:analyze_batch",
                "page_done",
                {
                    "page": idx + 1,
                    "elapsed_ms": elapsed_ms,
                    "ai_used": result.ai_segmentation_used,
                    "opencv_remove_pct": result.opencv_remove_pct,
                    "handwriting_pct": result.handwriting_pct,
                    "detect_path": (result.ai_debug or {}).get("detect_path"),
                },
                "H2",
            )
            return result

    results = list(
        await asyncio.gather(
            *[_analyze_one(i, raw) for i, raw in enumerate(page_data)]
        )
    )

    total_ms = int((time.perf_counter() - batch_t0) * 1000)
    ai_count = sum(1 for r in results if r.ai_segmentation_used)
    _agent_log(
        "clean.py:analyze_batch",
        "batch_done",
        {"page_count": len(results), "total_ms": total_ms, "ai_used_count": ai_count},
        "H3",
    )

    return JSONResponse(
        {
            "pages": [analysis_to_json(r) for r in results],
            "page_count": len(results),
        },
        headers={"X-Detect-Tune-Version": DETECT_TUNE_VERSION},
    )


@router.post("/clear-sheet/analyze")
async def analyze_sheet(file: UploadFile = File(...)):
    """Step 2: detect handwriting, printed text, and diagrams; return editable removal mask."""
    mime = _normalize_mime(file.content_type)
    if mime not in IMAGE_TYPES:
        raise HTTPException(status_code=400, detail="Upload PNG or JPEG for the review workflow.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")

    try:
        analysis = await asyncio.to_thread(analyze_worksheet, raw)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc

    return JSONResponse(
        analysis_to_json(analysis),
        headers={"X-Detect-Tune-Version": DETECT_TUNE_VERSION},
    )


@router.post("/clear-sheet/apply-batch")
async def apply_sheet_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    masks: Optional[List[UploadFile]] = File(None),
    use_ai: bool = Form(False),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    """Apply removal masks to multiple pages and return one combined PDF."""
    if not files:
        raise HTTPException(status_code=400, detail="No pages provided.")

    page_count = len(files)
    cfg = get_settings()
    if cfg.enforce_limits:
        if user:
            allowed, remaining, limit = check_user_quota(user, page_count)
            db.commit()
        else:
            allowed, remaining, limit = check_and_increment(_client_key(request), page_count)
        if not allowed:
            raise HTTPException(status_code=429, detail="Page limit exceeded.")
    else:
        remaining, limit = cfg.daily_page_limit, cfg.daily_page_limit

    page_data: list[tuple[bytes, bytes | None]] = []
    mask_list = masks or []
    for i, upload in enumerate(files):
        mime = _normalize_mime(upload.content_type)
        if mime not in IMAGE_TYPES:
            raise HTTPException(status_code=400, detail=f"Page {i + 1}: upload PNG or JPEG.")
        raw = await upload.read()
        if not raw:
            raise HTTPException(status_code=400, detail=f"Page {i + 1} is empty.")
        mask_bytes = None
        if i < len(mask_list):
            mb = await mask_list[i].read()
            if mb:
                mask_bytes = mb
        page_data.append((raw, mask_bytes))

    sem = asyncio.Semaphore(max(1, min(cfg.pdf_parallel_workers, 8)))

    async def _clean_page(idx: int, raw: bytes, mask_bytes: bytes | None) -> bytes:
        async with sem:
            try:
                cleaned_bytes, _, _ = await asyncio.to_thread(
                    apply_removal, raw, mask_bytes, use_ai
                )
                return cleaned_bytes
            except Exception as exc:
                msg = str(exc)
                if "402" in msg or "insufficient_quota" in msg:
                    raise HTTPException(
                        status_code=503, detail="AI quota unavailable — try without AI."
                    ) from exc
                raise HTTPException(
                    status_code=500, detail=f"Cleaning failed on page {idx + 1}: {exc}"
                ) from exc

    cleaned_pages = list(
        await asyncio.gather(
            *[_clean_page(i, raw, mb) for i, (raw, mb) in enumerate(page_data)]
        )
    )

    try:
        pdf_out = await asyncio.to_thread(images_to_pdf, cleaned_pages)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not build PDF: {exc}") from exc

    return Response(
        content=pdf_out,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="clean-worksheet.pdf"',
            "X-Pages-Remaining": str(remaining),
            "X-Daily-Limit": str(limit),
            "X-Page-Count": str(page_count),
        },
    )


@router.post("/clear-sheet/apply")
async def apply_sheet_clean(
    request: Request,
    file: UploadFile = File(...),
    mask: UploadFile | None = File(default=None),
    use_ai: bool = Form(False),
    save_to_library: bool = Form(False),
    folder_id: Optional[int] = Form(None),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    """Step 4: apply user-edited removal mask; optional OpenRouter AI inpaint."""
    mime = _normalize_mime(file.content_type)
    if mime not in IMAGE_TYPES:
        raise HTTPException(status_code=400, detail="Upload PNG or JPEG.")

    raw = await file.read()
    mask_bytes = await mask.read() if mask is not None else None
    if not raw:
        raise HTTPException(status_code=400, detail="Image is required.")
    if not mask_bytes:
        mask_bytes = None

    cfg = get_settings()
    if cfg.enforce_limits:
        if user:
            allowed, remaining, limit = check_user_quota(user, 1)
            db.commit()
        else:
            allowed, remaining, limit = check_and_increment(_client_key(request), 1)
        if not allowed:
            raise HTTPException(status_code=429, detail="Page limit exceeded.")
    else:
        remaining, limit = cfg.daily_page_limit, cfg.daily_page_limit

    try:
        cleaned_bytes, cleaned_mime, ai_used = await asyncio.to_thread(
            apply_removal, raw, mask_bytes, use_ai
        )
    except Exception as exc:
        msg = str(exc)
        if "402" in msg or "insufficient_quota" in msg:
            raise HTTPException(status_code=503, detail="AI quota unavailable — try without AI.") from exc
        raise HTTPException(status_code=500, detail=f"Cleaning failed: {exc}") from exc

    from app.services.handwriting_classifier import assess_cleaning_confidence

    confidence = assess_cleaning_confidence(raw, cleaned_bytes, 0)

    if user and save_to_library:
        from app.services.storage import save_thumbnail

        orig_path = await save_bytes(user.id, raw, ".jpg")
        clean_path = await save_bytes(user.id, cleaned_bytes, ".jpg")
        thumb_path = await save_thumbnail(user.id, cleaned_bytes)
        db.add(
            Worksheet(
                user_id=user.id,
                folder_id=folder_id,
                title=file.filename or "worksheet",
                original_path=orig_path,
                cleaned_path=clean_path,
                thumbnail_path=thumb_path,
                quality_score=confidence.percent,
            )
        )
        db.commit()

    ext = "jpg" if "jpeg" in cleaned_mime else "png"
    return Response(
        content=cleaned_bytes,
        media_type=cleaned_mime,
        headers={
            "Content-Disposition": f'attachment; filename="clean-sheet.{ext}"',
            "X-Pages-Remaining": str(remaining),
            "X-Daily-Limit": str(limit),
            "X-Confidence-Percent": str(round(confidence.percent, 1)),
            "X-Confidence-Detail": _ascii_header(confidence.detail),
            "X-AI-Used": "true" if ai_used else "false",
        },
    )


async def _check_page_quota(
    request: Request,
    user: Optional[User],
    db: Session,
    pages: int = 1,
) -> tuple[int, int]:
    cfg = get_settings()
    if cfg.enforce_limits:
        if user:
            allowed, remaining, limit = check_user_quota(user, pages)
            db.commit()
        else:
            allowed, remaining, limit = check_and_increment(_client_key(request), pages)
        if not allowed:
            raise HTTPException(status_code=429, detail="Page limit exceeded.")
    else:
        remaining, limit = cfg.daily_page_limit, cfg.daily_page_limit
    return remaining, limit


@router.post("/clear-sheet/process")
async def process_sheet(
    request: Request,
    file: UploadFile = File(...),
    use_ai: bool = Form(False),
    save_to_library: bool = Form(False),
    folder_id: Optional[int] = Form(None),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    """One-shot detect + clean (fast path for the upload wizard)."""
    mime = _normalize_mime(file.content_type)
    if mime not in IMAGE_TYPES:
        raise HTTPException(status_code=400, detail="Upload PNG or JPEG.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")

    remaining, limit = await _check_page_quota(request, user, db, 1)

    try:
        cleaned_bytes, cleaned_mime, ai_used = await asyncio.to_thread(
            process_worksheet, raw, use_ai
        )
    except Exception as exc:
        msg = str(exc)
        if "402" in msg or "insufficient_quota" in msg:
            raise HTTPException(status_code=503, detail="AI quota unavailable — try without AI.") from exc
        raise HTTPException(status_code=500, detail=f"Cleaning failed: {exc}") from exc

    ext = "jpg" if "jpeg" in cleaned_mime else "png"
    return Response(
        content=cleaned_bytes,
        media_type=cleaned_mime,
        headers={
            "Content-Disposition": f'attachment; filename="clean-sheet.{ext}"',
            "X-Pages-Remaining": str(remaining),
            "X-Daily-Limit": str(limit),
            "X-AI-Used": "true" if ai_used else "false",
        },
    )


@router.post("/clear-sheet/process-pdf")
async def process_pdf_sheet(
    request: Request,
    file: UploadFile = File(...),
    use_ai: bool = Form(False),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    """Extract, clean all pages server-side, return one PDF — no per-page round trips."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty PDF.")

    mime = _normalize_mime(file.content_type)
    filename = (file.filename or "").lower()
    is_pdf = mime == PDF_TYPE or mime == "application/octet-stream" or filename.endswith(".pdf")
    if not is_pdf:
        raise HTTPException(status_code=400, detail="Upload a PDF file.")

    cfg = get_settings()
    try:
        pages = await asyncio.to_thread(pdf_to_images, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc

    if not pages:
        raise HTTPException(status_code=400, detail="PDF has no pages.")
    if cfg.enforce_limits and len(pages) > cfg.max_pdf_pages:
        raise HTTPException(status_code=400, detail=f"Max {cfg.max_pdf_pages} pages per PDF.")

    remaining, limit = await _check_page_quota(request, user, db, len(pages))

    async def clean_page(page_bytes: bytes) -> tuple[bytes, bool]:
        return await asyncio.to_thread(process_worksheet, page_bytes, use_ai)

    results = await asyncio.gather(*(clean_page(p) for p in pages))
    cleaned_pages = [r[0] for r in results]
    ai_used = any(r[2] for r in results)

    try:
        pdf_out = await asyncio.to_thread(images_to_pdf, cleaned_pages)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not build PDF: {exc}") from exc

    return Response(
        content=pdf_out,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="clean-worksheet.pdf"',
            "X-Pages-Remaining": str(remaining),
            "X-Daily-Limit": str(limit),
            "X-AI-Used": "true" if ai_used else "false",
        },
    )


@router.post("/clear-sheet")
async def clear_sheet(
    request: Request,
    file: UploadFile = File(...),
    mode: CleanMode = Form("standard"),
    save_to_library: bool = Form(False),
    folder_id: Optional[int] = Form(None),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    cfg = get_settings()
    file_env = read_env_file()
    mime = _normalize_mime(file.content_type)

    if mime not in IMAGE_TYPES:
        raise HTTPException(status_code=400, detail="Upload PNG or JPEG.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")
    if cfg.enforce_limits and len(raw) > cfg.max_upload_bytes:
        raise HTTPException(status_code=400, detail=f"Max {cfg.max_upload_mb} MB.")

    if cfg.enforce_limits:
        if user:
            allowed, remaining, limit = check_user_quota(user, 1)
            db.commit()
        else:
            allowed, remaining, limit = check_and_increment(_client_key(request), 1)

        if not allowed:
            raise HTTPException(status_code=429, detail=f"Page limit reached ({limit}/month).")
    else:
        remaining, limit = cfg.daily_page_limit, cfg.daily_page_limit

    try:
        cleaned_bytes, cleaned_mime, confidence = await asyncio.to_thread(
            restore_worksheet, raw, mime, mode
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        msg = str(exc)
        if "402" in msg or "insufficient_quota" in msg or "points" in msg.lower():
            raise HTTPException(
                status_code=503,
                detail="AI quota unavailable. Standard cleaning uses OpenCV only — try Standard mode.",
            ) from exc
        raise HTTPException(status_code=500, detail="Processing failed. Please try again.") from exc

    if user and save_to_library:
        from app.services.storage import save_thumbnail

        orig_path = await save_bytes(user.id, raw, ".jpg")
        clean_path = await save_bytes(user.id, cleaned_bytes, ".jpg")
        thumb_path = await save_thumbnail(user.id, cleaned_bytes)
        ws = Worksheet(
            user_id=user.id,
            folder_id=folder_id,
            title=file.filename or "worksheet",
            original_path=orig_path,
            cleaned_path=clean_path,
            thumbnail_path=thumb_path,
            quality_score=confidence.percent,
        )
        db.add(ws)
        db.commit()

    ext = "png" if "png" in cleaned_mime else "jpg"
    return Response(
        content=cleaned_bytes,
        media_type=cleaned_mime,
        headers={
            "Content-Disposition": f'attachment; filename="clean-sheet.{ext}"',
            "X-Pages-Remaining": str(remaining),
            "X-Daily-Limit": str(limit),
            "X-Quality-Score": str(round(confidence.percent, 1)),
            "X-Confidence-Percent": str(round(confidence.percent, 1)),
            "X-Confidence-Detail": _ascii_header(confidence.detail),
        },
    )


@router.post("/clear-sheet/batch")
async def clear_sheet_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    mode: CleanMode = Form("standard"),
    save_to_library: bool = Form(False),
    folder_id: Optional[int] = Form(None),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    cfg = get_settings()
    if cfg.enforce_limits:
        if len(files) > 20:
            raise HTTPException(status_code=400, detail="Max 20 files per batch.")
        if user:
            allowed, remaining, limit = check_user_quota(user, len(files))
            db.commit()
        else:
            allowed, remaining, limit = check_and_increment(_client_key(request), len(files))

        if not allowed:
            raise HTTPException(status_code=429, detail="Page limit exceeded.")

    cleaned_pages: list[bytes] = []
    entries: list[tuple[bytes, bytes, str, float]] = []
    for f in files:
        raw = await f.read()
        mime = _normalize_mime(f.content_type)
        cleaned, _, confidence = await asyncio.to_thread(restore_worksheet, raw, mime, mode)
        cleaned_pages.append(cleaned)
        entries.append((raw, cleaned, f.filename or f"worksheet-{len(entries) + 1}", confidence.percent))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, pg in enumerate(cleaned_pages, 1):
            zf.writestr(f"clean-{i}.jpg", pg)

    if user and save_to_library:
        from app.services.storage import save_thumbnail

        for raw, clean, title, score in entries:
            orig_path = await save_bytes(user.id, raw, ".jpg")
            clean_path = await save_bytes(user.id, clean, ".jpg")
            thumb_path = await save_thumbnail(user.id, clean)
            db.add(
                Worksheet(
                    user_id=user.id,
                    folder_id=folder_id,
                    title=title,
                    original_path=orig_path,
                    cleaned_path=clean_path,
                    thumbnail_path=thumb_path,
                    quality_score=score,
                )
            )
        db.commit()

    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="clean-worksheets.zip"'},
    )


@router.post("/clear-sheet/pdf")
async def clear_sheet_pdf(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    mode: CleanMode = Form("standard"),
    async_job: bool = Form(True),
    save_to_library: bool = Form(False),
    folder_id: Optional[int] = Form(None),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty PDF.")

    mime = _normalize_mime(file.content_type)
    if mime != PDF_TYPE and not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Upload a PDF file.")

    if len(raw) > get_settings().max_upload_bytes and get_settings().enforce_limits:
        raise HTTPException(
            status_code=400,
            detail=f"Max {get_settings().max_upload_mb} MB.",
        )

    try:
        pages = pdf_to_images(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc

    cfg = get_settings()
    if cfg.enforce_limits:
        if user:
            allowed, _, limit = check_user_quota(user, len(pages))
            db.commit()
        else:
            allowed, _, limit = check_and_increment(_client_key(request), len(pages))

        if not allowed:
            raise HTTPException(status_code=429, detail=f"Limit exceeded ({limit} pages).")

    # PDF cleaning takes ~30–60s per page; always return a job unless caller opts out.
    if async_job:
        job_id = await create_job(
            db,
            background_tasks,
            user,
            raw,
            file.filename or "doc.pdf",
            PDF_TYPE,
            mode,
            save_to_library,
            folder_id,
        )
        return JSONResponse(
            {
                "job_id": job_id,
                "total_pages": len(pages),
                "status": "pending",
            }
        )

    cleaned = []
    for page in pages:
        c, _, _ = await asyncio.to_thread(
            restore_worksheet, page, "image/png", mode, "pdf"
        )
        cleaned.append(c)

    pdf_out = images_to_pdf(cleaned)
    return Response(
        content=pdf_out,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="clean-worksheet.pdf"'},
    )


@router.get("/jobs/{job_id}")
def job_status(job_id: str, db: Session = Depends(get_db)):
    job = get_job(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "id": job.id,
        "status": job.status,
        "total_pages": job.total_pages,
        "completed_pages": job.completed_pages,
        "error": job.error,
        "download_ready": job.status == "completed" and bool(job.result_path),
    }


@router.get("/jobs/{job_id}/download")
def job_download(job_id: str, db: Session = Depends(get_db)):
    job = get_job(db, job_id)
    if not job or job.status != "completed" or not job.result_path:
        raise HTTPException(status_code=404, detail="Result not ready.")
    path = Path(job.result_path)
    suffix = path.suffix.lower()
    media = {
        ".pdf": "application/pdf",
        ".zip": "application/zip",
        ".jpg": "image/jpeg",
    }.get(suffix, "application/octet-stream")
    return FileResponse(path, media_type=media, filename=f"clearsheet{suffix}")


@router.post("/feedback")
async def feedback(
    rating: str = Form(...),
    job_id: str = Form(""),
):
    return {"ok": True, "rating": rating}
