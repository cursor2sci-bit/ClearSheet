from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = DATA_DIR / "storage"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    ai_model: str = "bytedance-seed/seedream-4.5"
    ai_image_fallback_model: str = "black-forest-labs/flux.2-pro"
    ai_vision_model: str = "bytedance-seed/seed-1.6-flash"
    # OpenCV handles all cleaning by default; set true to enable optional AI table pass (Deep mode).
    ai_enabled: bool = False
    poe_api_key: str = ""
    poe_base_url: str = "https://api.poe.com/v1"
    poe_model: str = "GPT-Image-1.5"
    poe_image_fallback_model: str = "GPT-4o"
    poe_ai_enabled: bool = False

    frontend_origin: str = "http://localhost:5173"
    frontend_url: str = "http://localhost:5173"
    # 0.0.0.0 = reachable from other devices on the same Wi‑Fi/LAN
    bind_host: str = "0.0.0.0"
    bind_port: int = 8000

    # Dev defaults — no artificial caps while building the product.
    enforce_limits: bool = False
    max_upload_mb: int = 500
    max_pdf_pages: int = 999
    daily_page_limit: int = 999999
    pdf_parallel_workers: int = 4
    pdf_render_scale: float = 2.0

    database_url: str = f"sqlite:///{DATA_DIR / 'clearsheet.db'}"
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7

    free_tier_pages_monthly: int = 10
    student_tier_pages_monthly: int = 100
    pro_tier_pages_monthly: int = 500

    stripe_secret_key: str = ""
    stripe_webhook_secret: str = ""
    stripe_price_student_monthly: str = ""
    stripe_price_pro_monthly: str = ""

    data_retention_hours: int = 24
    delete_after_processing_default: bool = False

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def free_tier_pages(self) -> int:
        return self.free_tier_pages_monthly

    @property
    def student_tier_pages(self) -> int:
        return self.student_tier_pages_monthly

    @property
    def pro_tier_pages(self) -> int:
        return self.pro_tier_pages_monthly


def get_settings() -> Settings:
    return Settings()


def read_env_file() -> dict[str, str]:
    from dotenv import dotenv_values

    raw = dotenv_values(ENV_FILE) or {}
    return {k: (v or "").strip() for k, v in raw.items() if k}


def resolve_api_key() -> str:
    env = read_env_file()
    cfg = get_settings()
    return (
        env.get("OPENROUTER_API_KEY")
        or cfg.openrouter_api_key
        or env.get("POE_API_KEY")
        or cfg.poe_api_key
    )


def resolve_ai_enabled() -> bool:
    env = read_env_file()
    cfg = get_settings()
    flag = env.get("AI_ENABLED") or env.get("POE_AI_ENABLED")
    if flag is not None:
        return str(flag).lower() in ("1", "true", "yes")
    return cfg.ai_enabled or cfg.poe_ai_enabled


def resolve_ai_segmentation_enabled() -> bool:
    """Slow vision-LLM mask refine — off by default; OpenCV handles detection."""
    env = read_env_file()
    flag = env.get("AI_SEGMENTATION") or env.get("AI_SEGMENTATION_ENABLED")
    if flag is not None:
        return str(flag).lower() in ("1", "true", "yes")
    return False


def resolve_ai_segmentation_auto_fallback() -> bool:
    """When OpenCV under-detects handwriting, call vision model if AI + key are set."""
    env = read_env_file()
    flag = env.get("AI_SEGMENTATION_AUTO") or env.get("AI_SEGMENTATION_FALLBACK")
    if flag is not None:
        return str(flag).lower() in ("1", "true", "yes")
    return False


def should_run_ai_segmentation(
    opencv_remove_pct: float,
    *,
    low_bands: bool = False,
    pre_clip_remove_pct: float | None = None,
) -> bool:
    if resolve_ai_segmentation_enabled():
        return True
    # OpenCV found little handwriting — use vision if AI key is set (exam scans, any layout).
    if opencv_remove_pct < 5.0 and resolve_ai_enabled():
        # Skip AI only when print-scrub left a solid final mask (not empty/wrong).
        if (
            pre_clip_remove_pct is not None
            and pre_clip_remove_pct >= 5.0
            and opencv_remove_pct >= 2.5
        ):
            return False
        return True
    if not resolve_ai_segmentation_auto_fallback():
        return False
    # OpenCV found ink then print-clip removed noise — skip slow vision pass.
    if (
        pre_clip_remove_pct is not None
        and pre_clip_remove_pct > 8.0
        and opencv_remove_pct < 4.0
    ):
        return False
    if low_bands and opencv_remove_pct < 10.0:
        return True
    return opencv_remove_pct < 1.0


def resolve_ai_inpaint_enabled() -> bool:
    """Slow image-model inpaint — off by default; OpenCV inpaint is fast."""
    if not resolve_ai_enabled():
        return False
    env = read_env_file()
    flag = env.get("AI_INPAINT") or env.get("AI_INPAINT_ENABLED")
    if flag is not None:
        return str(flag).lower() in ("1", "true", "yes")
    return False


settings = get_settings()
