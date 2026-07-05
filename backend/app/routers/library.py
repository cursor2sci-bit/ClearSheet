from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Folder, User, Worksheet
from app.services.auth import require_user
from app.services.pdf import images_to_pdf
from app.services.storage import delete_file, read_bytes, save_bytes, save_thumbnail

router = APIRouter(prefix="/api/library", tags=["library"])


class FolderCreate(BaseModel):
    name: str


class FolderUpdate(BaseModel):
    name: str


class WorksheetUpdate(BaseModel):
    title: Optional[str] = None
    folder_id: Optional[int] = None


def _worksheet_dict(w: Worksheet) -> dict:
    return {
        "id": w.id,
        "title": w.title,
        "folder_id": w.folder_id,
        "quality_score": w.quality_score,
        "created_at": w.created_at.isoformat(),
    }


@router.get("/folders")
def list_folders(user: User = Depends(require_user), db: Session = Depends(get_db)):
    folders = db.query(Folder).filter(Folder.user_id == user.id).order_by(Folder.name).all()
    return [{"id": f.id, "name": f.name, "created_at": f.created_at.isoformat()} for f in folders]


@router.post("/folders")
def create_folder(
    body: FolderCreate,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Folder name is required.")
    folder = Folder(user_id=user.id, name=name)
    db.add(folder)
    db.commit()
    db.refresh(folder)
    return {"id": folder.id, "name": folder.name}


@router.patch("/folders/{folder_id}")
def update_folder(
    folder_id: int,
    body: FolderUpdate,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    folder = _get_folder(db, user, folder_id)
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Folder name is required.")
    folder.name = name
    db.commit()
    return {"id": folder.id, "name": folder.name}


@router.delete("/folders/{folder_id}")
def delete_folder(
    folder_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    folder = _get_folder(db, user, folder_id)
    for ws in db.query(Worksheet).filter(Worksheet.folder_id == folder_id).all():
        ws.folder_id = None
    db.delete(folder)
    db.commit()
    return {"ok": True}


def _suffix_for_mime(mime: str, default: str) -> str:
    mime = (mime or "").lower()
    if "pdf" in mime:
        return ".pdf"
    if "png" in mime:
        return ".png"
    return default


@router.post("/worksheets")
async def save_worksheet(
    original: UploadFile = File(...),
    cleaned: UploadFile = File(...),
    title: str = Form("worksheet"),
    folder_id: Optional[int] = Form(None),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """Save a cleaned worksheet (original + cleaned) to the user's library."""
    orig_bytes = await original.read()
    clean_bytes = await cleaned.read()
    if not orig_bytes or not clean_bytes:
        raise HTTPException(status_code=400, detail="Original and cleaned files are required.")

    if folder_id is not None:
        _get_folder(db, user, folder_id)

    orig_suffix = _suffix_for_mime(original.content_type or "", ".jpg")
    clean_suffix = _suffix_for_mime(cleaned.content_type or "", ".jpg")

    orig_path = await save_bytes(user.id, orig_bytes, orig_suffix)
    clean_path = await save_bytes(user.id, clean_bytes, clean_suffix)

    thumb_path: str | None = None
    if clean_suffix != ".pdf":
        try:
            thumb_path = await save_thumbnail(user.id, clean_bytes)
        except Exception:
            thumb_path = None

    name = (title or original.filename or "worksheet").strip() or "worksheet"
    ws = Worksheet(
        user_id=user.id,
        folder_id=folder_id,
        title=name,
        original_path=orig_path,
        cleaned_path=clean_path,
        thumbnail_path=thumb_path,
        quality_score=0.0,
    )
    db.add(ws)
    db.commit()
    db.refresh(ws)
    return _worksheet_dict(ws)


@router.get("/worksheets")
def list_worksheets(
    folder_id: Optional[int] = None,
    q: Optional[str] = Query(None, max_length=120),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    query = db.query(Worksheet).filter(Worksheet.user_id == user.id)
    if folder_id is not None:
        query = query.filter(Worksheet.folder_id == folder_id)
    if q:
        query = query.filter(Worksheet.title.ilike(f"%{q.strip()}%"))
    sheets = query.order_by(Worksheet.created_at.desc()).all()
    return [_worksheet_dict(w) for w in sheets]


@router.get("/worksheets/{worksheet_id}")
def get_worksheet(
    worksheet_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ws = _get_worksheet(db, user, worksheet_id)
    return _worksheet_dict(ws)


@router.patch("/worksheets/{worksheet_id}")
def update_worksheet(
    worksheet_id: int,
    body: WorksheetUpdate,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ws = _get_worksheet(db, user, worksheet_id)
    if body.title is not None:
        title = body.title.strip()
        if not title:
            raise HTTPException(status_code=400, detail="Title cannot be empty.")
        ws.title = title
    if body.folder_id is not None:
        if body.folder_id == 0:
            ws.folder_id = None
        else:
            _get_folder(db, user, body.folder_id)
            ws.folder_id = body.folder_id
    db.commit()
    db.refresh(ws)
    return _worksheet_dict(ws)


@router.get("/worksheets/{worksheet_id}/original")
async def download_original(
    worksheet_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ws = _get_worksheet(db, user, worksheet_id)
    return FileResponse(ws.original_path, filename=f"{ws.title}-original.jpg")


@router.get("/worksheets/{worksheet_id}/cleaned")
async def download_cleaned(
    worksheet_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ws = _get_worksheet(db, user, worksheet_id)
    return FileResponse(ws.cleaned_path, filename=f"{ws.title}-clean.jpg")


@router.get("/worksheets/{worksheet_id}/thumbnail")
async def worksheet_thumbnail(
    worksheet_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ws = _get_worksheet(db, user, worksheet_id)
    if ws.thumbnail_path:
        return FileResponse(ws.thumbnail_path, media_type="image/jpeg")
    return FileResponse(ws.cleaned_path, media_type="image/jpeg")


class ExportRequest(BaseModel):
    worksheet_ids: list[int]


@router.post("/export/pdf")
async def export_pdf(
    body: ExportRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    if not body.worksheet_ids:
        raise HTTPException(status_code=400, detail="No worksheets selected.")
    images = []
    for wid in body.worksheet_ids:
        ws = _get_worksheet(db, user, wid)
        images.append(await read_bytes(ws.cleaned_path))
    pdf = images_to_pdf(images)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="clearsheet-export.pdf"'},
    )


@router.delete("/worksheets/{worksheet_id}")
def delete_worksheet(
    worksheet_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ws = _get_worksheet(db, user, worksheet_id)
    delete_file(ws.original_path)
    delete_file(ws.cleaned_path)
    delete_file(ws.thumbnail_path)
    db.delete(ws)
    db.commit()
    return {"ok": True}


def _get_folder(db: Session, user: User, folder_id: int) -> Folder:
    folder = (
        db.query(Folder)
        .filter(Folder.id == folder_id, Folder.user_id == user.id)
        .first()
    )
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found.")
    return folder


def _get_worksheet(db: Session, user: User, worksheet_id: int) -> Worksheet:
    ws = (
        db.query(Worksheet)
        .filter(Worksheet.id == worksheet_id, Worksheet.user_id == user.id)
        .first()
    )
    if not ws:
        raise HTTPException(status_code=404, detail="Worksheet not found.")
    return ws
