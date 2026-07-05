"""PDF extraction and assembly."""

import io
from typing import List

import fitz
import img2pdf
from PIL import Image

from app.config import get_settings


def pdf_to_images(pdf_bytes: bytes, max_pages: int | None = None) -> List[bytes]:
    cfg = get_settings()
    limit = max_pages if max_pages is not None else cfg.max_pdf_pages

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total = doc.page_count
    if total == 0:
        doc.close()
        raise ValueError("PDF has no pages.")

    if cfg.enforce_limits and total > limit:
        doc.close()
        raise ValueError(f"PDF has {total} pages. Maximum is {limit} pages per upload.")

    scale = cfg.pdf_render_scale
    matrix = fitz.Matrix(scale, scale)

    pages: List[bytes] = []
    for page in doc:
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        pages.append(pix.tobytes("png"))

    doc.close()
    return pages


def images_to_pdf(image_bytes_list: List[bytes]) -> bytes:
    png_streams = []
    for raw in image_bytes_list:
        img = Image.open(io.BytesIO(raw))
        if img.mode in ("RGBA", "P"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1] if img.mode == "RGBA" else None)
            img = bg
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG", optimize=True)
        png_streams.append(buf.getvalue())
    return img2pdf.convert(png_streams)
