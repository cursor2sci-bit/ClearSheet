"""Stripe billing integration."""

from typing import Optional

import stripe

from app.config import get_settings


def _stripe():
    cfg = get_settings()
    if not cfg.stripe_secret_key:
        return None
    stripe.api_key = cfg.stripe_secret_key
    return stripe


def create_checkout_session(user_email: str, tier: str, success_url: str, cancel_url: str) -> Optional[str]:
    s = _stripe()
    cfg = get_settings()
    if not s:
        return None

    price_id = (
        cfg.stripe_price_pro_monthly
        if tier == "pro"
        else cfg.stripe_price_student_monthly
    )
    if not price_id:
        return None

    session = s.checkout.Session.create(
        mode="subscription",
        customer_email=user_email,
        line_items=[{"price": price_id, "quantity": 1}],
        success_url=success_url,
        cancel_url=cancel_url,
        metadata={"tier": tier},
    )
    return session.url
