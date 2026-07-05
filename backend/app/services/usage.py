import json
from datetime import date
from pathlib import Path

from app.config import get_settings

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
USAGE_FILE = DATA_DIR / "usage.json"


def _load_usage() -> dict:
    if not USAGE_FILE.exists():
        return {}
    try:
        return json.loads(USAGE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_usage(data: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    USAGE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def check_and_increment(client_key: str, pages: int) -> tuple[bool, int, int]:
    """Returns (allowed, remaining, limit)."""
    cfg = get_settings()
    if not cfg.enforce_limits:
        return True, cfg.daily_page_limit, cfg.daily_page_limit

    today = date.today().isoformat()
    limit = cfg.daily_page_limit
    usage = _load_usage()
    record = usage.get(client_key, {})
    current = record.get("count", 0) if record.get("date") == today else 0

    if current + pages > limit:
        return False, max(0, limit - current), limit

    usage[client_key] = {"date": today, "count": current + pages}
    _save_usage(usage)
    return True, limit - current - pages, limit
