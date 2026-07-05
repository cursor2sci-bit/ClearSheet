from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models import User
from app.services.auth import require_user
from app.services.stripe_service import create_checkout_session

router = APIRouter(prefix="/api/billing", tags=["billing"])


@router.post("/checkout")
def checkout(tier: str = Query(...), user: User = Depends(require_user)):
    cfg = get_settings()
    base = cfg.frontend_url.rstrip("/")
    url = create_checkout_session(
        user.email,
        tier,
        success_url=f"{base}/?billing=success",
        cancel_url=f"{base}/?billing=cancel",
    )
    if not url:
        raise HTTPException(status_code=503, detail="Stripe not configured.")
    return {"checkout_url": url}


@router.post("/webhook")
async def stripe_webhook(request: Request, db: Session = Depends(get_db)):
    cfg = get_settings()
    if not cfg.stripe_webhook_secret:
        raise HTTPException(status_code=503, detail="Webhook not configured.")

    import stripe

    stripe.api_key = cfg.stripe_secret_key
    payload = await request.body()
    sig = request.headers.get("stripe-signature", "")

    try:
        event = stripe.Webhook.construct_event(payload, sig, cfg.stripe_webhook_secret)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if event["type"] == "checkout.session.completed":
        session = event["data"]["object"]
        email = session.get("customer_email") or session.get("customer_details", {}).get("email")
        tier = session.get("metadata", {}).get("tier", "student")
        if email:
            user = db.query(User).filter(User.email == email).first()
            if user:
                user.tier = tier
                db.commit()

    return {"ok": True}


@router.get("/plans")
def plans():
    cfg = get_settings()
    return {
        "free": {"pages": cfg.free_tier_pages, "price": 0},
        "student": {"pages": cfg.student_tier_pages, "price": 6},
        "pro": {"pages": cfg.pro_tier_pages, "price": 12},
    }
