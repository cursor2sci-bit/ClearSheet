import re
import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Organization, User
from app.services.auth import hash_password, require_user

router = APIRouter(prefix="/api/admin", tags=["admin"])


class OrgCreate(BaseModel):
    name: str


class InviteUser(BaseModel):
    email: EmailStr
    password: str
    name: str = ""


def _require_org_admin(user: User) -> User:
    if not user.org_id or user.role not in ("admin", "owner"):
        raise HTTPException(status_code=403, detail="Org admin required.")
    return user


@router.post("/orgs")
def create_org(
    body: OrgCreate,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    slug = re.sub(r"[^a-z0-9]+", "-", body.name.lower()).strip("-") or uuid.uuid4().hex[:8]
    org = Organization(name=body.name, slug=slug)
    db.add(org)
    db.commit()
    db.refresh(org)
    user.org_id = org.id
    user.role = "owner"
    db.commit()
    return {"id": org.id, "name": org.name}


@router.get("/orgs/{org_id}/members")
def list_members(
    org_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    _require_org_admin(user)
    if user.org_id != org_id:
        raise HTTPException(status_code=403, detail="Wrong organization.")
    members = db.query(User).filter(User.org_id == org_id).all()
    return [
        {
            "id": m.id,
            "email": m.email,
            "name": m.name,
            "role": m.role,
            "tier": m.tier,
            "pages_used": m.pages_used_this_month,
        }
        for m in members
    ]


@router.post("/orgs/{org_id}/invite")
def invite_member(
    org_id: int,
    body: InviteUser,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    _require_org_admin(user)
    if user.org_id != org_id:
        raise HTTPException(status_code=403, detail="Wrong organization.")
    if db.query(User).filter(User.email == body.email).first():
        raise HTTPException(status_code=400, detail="Email already registered.")
    member = User(
        email=body.email,
        hashed_password=hash_password(body.password),
        name=body.name or body.email.split("@")[0],
        org_id=org_id,
        role="member",
        tier="student",
    )
    db.add(member)
    db.commit()
    return {"id": member.id, "email": member.email}


@router.get("/orgs/{org_id}/usage")
def org_usage(
    org_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    _require_org_admin(user)
    if user.org_id != org_id:
        raise HTTPException(status_code=403, detail="Wrong organization.")
    members = db.query(User).filter(User.org_id == org_id).all()
    total_pages = sum(m.pages_used_this_month for m in members)
    return {
        "org_id": org_id,
        "member_count": len(members),
        "total_pages_this_month": total_pages,
        "members": [
            {"email": m.email, "pages_used": m.pages_used_this_month, "tier": m.tier}
            for m in members
        ],
    }


@router.get("/compliance")
def compliance_info():
    return {
        "data_retention": "Images can be auto-deleted after 24h or kept in your library.",
        "third_party_ai": "Optional Deep clean may use OpenRouter AI (third-party). See privacy policy.",
        "training": "ClearSheet does not use your images for model training.",
        "ferpa_note": "For school use, contact us for enterprise data processing agreement.",
        "delete_after_processing": True,
    }
