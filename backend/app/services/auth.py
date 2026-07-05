"""Authentication helpers."""

from datetime import datetime, timedelta
from typing import Optional

import bcrypt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models import User

security = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))


def create_access_token(user_id: int, email: str) -> str:
    cfg = get_settings()
    expire = datetime.utcnow() + timedelta(minutes=cfg.jwt_expire_minutes)
    payload = {"sub": str(user_id), "email": email, "exp": expire}
    return jwt.encode(payload, cfg.jwt_secret, algorithm=cfg.jwt_algorithm)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    db: Session = Depends(get_db),
) -> Optional[User]:
    if not credentials:
        return None
    try:
        cfg = get_settings()
        payload = jwt.decode(
            credentials.credentials,
            cfg.jwt_secret,
            algorithms=[cfg.jwt_algorithm],
        )
        user_id = int(payload.get("sub", 0))
    except (JWTError, ValueError):
        return None
    return db.query(User).filter(User.id == user_id).first()


def require_user(user: Optional[User] = Depends(get_current_user)) -> User:
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Login required.")
    return user


def tier_page_limit(tier: str) -> int:
    cfg = get_settings()
    limits = {
        "free": cfg.free_tier_pages_monthly,
        "student": cfg.student_tier_pages_monthly,
        "pro": cfg.pro_tier_pages_monthly,
        "admin": 10000,
    }
    return limits.get(tier, cfg.free_tier_pages_monthly)


def check_user_quota(user: User, pages: int) -> tuple[bool, int, int]:
    cfg = get_settings()
    if not cfg.enforce_limits:
        return True, cfg.daily_page_limit, cfg.daily_page_limit

    now = datetime.utcnow()
    if user.usage_reset_at.month != now.month or user.usage_reset_at.year != now.year:
        user.pages_used_this_month = 0
        user.usage_reset_at = now

    limit = tier_page_limit(user.tier)
    if user.pages_used_this_month + pages > limit:
        return False, max(0, limit - user.pages_used_this_month), limit

    user.pages_used_this_month += pages
    return True, limit - user.pages_used_this_month, limit
