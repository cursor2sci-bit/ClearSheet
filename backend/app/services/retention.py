"""Purge stale job files and optional user data per retention settings."""

import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path

from app.config import STORAGE_DIR, get_settings
from app.database import SessionLocal
from app.models import Job, User, Worksheet
from app.services.storage import delete_file

logger = logging.getLogger(__name__)


def _purge_old_job_files(cutoff: datetime) -> int:
    jobs_dir = STORAGE_DIR / "jobs"
    if not jobs_dir.is_dir():
        return 0
    removed = 0
    for path in jobs_dir.iterdir():
        if not path.is_file():
            continue
        mtime = datetime.utcfromtimestamp(path.stat().st_mtime)
        if mtime < cutoff:
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def _purge_ephemeral_worksheets(cutoff: datetime) -> int:
    """Remove library rows for users who opted out of long-term storage."""
    db = SessionLocal()
    removed = 0
    try:
        user_ids = [
            u.id
            for u in db.query(User).filter(User.delete_after_processing.is_(True)).all()
        ]
        if not user_ids:
            return 0
        sheets = (
            db.query(Worksheet)
            .filter(Worksheet.user_id.in_(user_ids), Worksheet.created_at < cutoff)
            .all()
        )
        for ws in sheets:
            delete_file(ws.original_path)
            delete_file(ws.cleaned_path)
            delete_file(ws.thumbnail_path)
            db.delete(ws)
            removed += 1
        if removed:
            db.commit()
    finally:
        db.close()
    return removed


def _purge_stale_jobs(cutoff: datetime) -> int:
    db = SessionLocal()
    removed = 0
    try:
        jobs = (
            db.query(Job)
            .filter(Job.updated_at < cutoff, Job.status.in_(("completed", "failed")))
            .all()
        )
        for job in jobs:
            delete_file(job.result_path)
            db.delete(job)
            removed += 1
        if removed:
            db.commit()
    finally:
        db.close()
    return removed


def run_retention_cleanup() -> None:
    hours = get_settings().data_retention_hours
    if hours <= 0:
        return
    cutoff = datetime.utcnow() - timedelta(hours=hours)
    jobs_files = _purge_old_job_files(cutoff)
    job_rows = _purge_stale_jobs(cutoff)
    worksheets = _purge_ephemeral_worksheets(cutoff)
    if jobs_files or job_rows or worksheets:
        logger.info(
            "Retention cleanup: %s job files, %s job rows, %s worksheets",
            jobs_files,
            job_rows,
            worksheets,
        )


async def retention_loop() -> None:
    """Run cleanup on startup, then every 6 hours."""
    await asyncio.to_thread(run_retention_cleanup)
    while True:
        await asyncio.sleep(6 * 3600)
        await asyncio.to_thread(run_retention_cleanup)
