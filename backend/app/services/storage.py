"""Worksheet storage on disk."""

import io
import uuid
from pathlib import Path

import aiofiles
from PIL import Image

from app.config import STORAGE_DIR

THUMB_MAX = 320


def ensure_storage():
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)


def _user_dir(user_id: int) -> Path:
    path = STORAGE_DIR / str(user_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


async def save_bytes(user_id: int, data: bytes, suffix: str) -> str:
    ensure_storage()
    filename = f"{uuid.uuid4().hex}{suffix}"
    path = _user_dir(user_id) / filename
    async with aiofiles.open(path, "wb") as f:
        await f.write(data)
    return str(path)


async def save_thumbnail(user_id: int, image_bytes: bytes) -> str:
    """Save a small JPEG preview for library grid cards."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((THUMB_MAX, THUMB_MAX), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82, optimize=True)
    return await save_bytes(user_id, buf.getvalue(), ".thumb.jpg")


async def read_bytes(path: str) -> bytes:
    async with aiofiles.open(path, "rb") as f:
        return await f.read()


def delete_file(path: str | None) -> None:
    if not path:
        return
    try:
        p = Path(path)
        if p.is_file():
            p.unlink()
    except OSError:
        pass


async def save_job_result(job_id: str, data: bytes, suffix: str) -> str:
    ensure_storage()
    job_dir = STORAGE_DIR / "jobs"
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / f"{job_id}{suffix}"
    async with aiofiles.open(path, "wb") as f:
        await f.write(data)
    return str(path)
