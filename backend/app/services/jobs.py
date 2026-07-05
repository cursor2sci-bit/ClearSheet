"""Background job processing for batch/PDF uploads."""

import asyncio
import io
import uuid
import zipfile
from datetime import datetime
from typing import List, Optional

from fastapi import BackgroundTasks
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Job, User, Worksheet
from app.prompts import CleanMode
from app.services.pdf import images_to_pdf, pdf_to_images
from app.services.poe_client import ImageSource, restore_worksheet
from app.services.storage import save_bytes, save_job_result


def _update_job_progress(job_id: str, completed_pages: int) -> None:
    """Use a fresh DB session so parallel workers don't lock SQLite."""
    from app.database import SessionLocal

    db = SessionLocal()
    try:
        job = db.query(Job).filter(Job.id == job_id).first()
        if job:
            job.completed_pages = completed_pages
            job.updated_at = datetime.utcnow()
            db.commit()
    finally:
        db.close()


async def create_job(
    db: Session,
    background_tasks: BackgroundTasks,
    user: Optional[User],
    file_bytes: bytes,
    filename: str,
    mime: str,
    mode: CleanMode = "standard",
    save_to_library: bool = False,
    folder_id: Optional[int] = None,
) -> str:
    job_id = str(uuid.uuid4())
    job = Job(id=job_id, user_id=user.id if user else None, status="pending")
    db.add(job)
    db.commit()

    background_tasks.add_task(
        _run_job,
        job_id,
        user,
        file_bytes,
        filename,
        mime,
        mode,
        save_to_library,
        folder_id,
    )
    return job_id


async def _process_pages_parallel(
    job_id: str,
    pages: List[bytes],
    mode: CleanMode,
    source: ImageSource,
) -> List[bytes]:
    cfg = get_settings()
    workers = max(1, cfg.pdf_parallel_workers)
    sem = asyncio.Semaphore(workers)
    results: List[Optional[bytes]] = [None] * len(pages)
    done_count = 0
    lock = asyncio.Lock()

    async def clean_one(index: int, page_bytes: bytes) -> None:
        nonlocal done_count
        async with sem:
            cleaned, _, _ = await asyncio.to_thread(
                restore_worksheet,
                page_bytes,
                "image/png" if source == "pdf" else "image/jpeg",
                mode,
                source,
            )
            results[index] = cleaned
            async with lock:
                done_count += 1
                await asyncio.to_thread(_update_job_progress, job_id, done_count)

    await asyncio.gather(*(clean_one(i, page) for i, page in enumerate(pages)))
    return [page for page in results if page is not None]


async def _run_job(
    job_id: str,
    user: Optional[User],
    file_bytes: bytes,
    filename: str,
    mime: str,
    mode: CleanMode,
    save_to_library: bool,
    folder_id: Optional[int],
):
    from app.database import SessionLocal

    db = SessionLocal()
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        db.close()
        return

    try:
        is_pdf = mime == "application/pdf" or filename.lower().endswith(".pdf")
        if is_pdf:
            pages = pdf_to_images(file_bytes)
        else:
            pages = [file_bytes]

        job.total_pages = len(pages)
        job.status = "processing"
        job.completed_pages = 0
        db.commit()

        source: ImageSource = "pdf" if is_pdf else "photo"
        cleaned_pages = await _process_pages_parallel(job_id, pages, mode, source)

        if len(cleaned_pages) != len(pages):
            raise ValueError("Some pages failed to process.")

        if user and save_to_library:
            from app.services.storage import save_thumbnail

            for i, (orig, clean) in enumerate(zip(pages, cleaned_pages)):
                orig_path = await save_bytes(user.id, orig, ".jpg")
                clean_path = await save_bytes(user.id, clean, ".jpg")
                thumb_path = await save_thumbnail(user.id, clean)
                db.add(
                    Worksheet(
                        user_id=user.id,
                        folder_id=folder_id,
                        title=f"{filename} p{i + 1}",
                        original_path=orig_path,
                        cleaned_path=clean_path,
                        thumbnail_path=thumb_path,
                    )
                )

        if is_pdf:
            result = images_to_pdf(cleaned_pages)
            suffix = ".pdf"
        elif len(cleaned_pages) == 1:
            result = cleaned_pages[0]
            suffix = ".jpg"
        else:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for idx, pg in enumerate(cleaned_pages, 1):
                    zf.writestr(f"clean-page-{idx}.jpg", pg)
            result = buf.getvalue()
            suffix = ".zip"

        job.result_path = await save_job_result(job_id, result, suffix)
        job.status = "completed"
        job.updated_at = datetime.utcnow()
        db.commit()
    except Exception as exc:
        job.status = "failed"
        job.error = str(exc)
        job.updated_at = datetime.utcnow()
        db.commit()
    finally:
        db.close()


def get_job(db: Session, job_id: str) -> Optional[Job]:
    return db.query(Job).filter(Job.id == job_id).first()
