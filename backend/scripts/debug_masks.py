import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.ink_removal import _bgr_from_bytes, _binary_ink
from app.services.pdf import pdf_to_images
from app.services.segmentation import (
    _apply_protect_mask,
    _build_remove_mask,
    _detect_grid,
    _hard_print_protect,
    _protected_mask,
    _table_write_zone,
    build_remove_mask,
)

pdf_path = Path(__file__).resolve().parents[1] / "test_upload.pdf"
raw = pdf_to_images(pdf_path.read_bytes())[0]
bgr = _bgr_from_bytes(raw)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
grid, _, _ = _detect_grid(gray)
h, w = gray.shape
write_zone = _table_write_zone(h, w, grid)
protected, diagram = _protected_mask(gray, grid)
remove = _build_remove_mask(gray, hsv, protected, diagram, grid)
protect = _hard_print_protect(gray, grid)
ink = _binary_ink(gray)

print("ink_pct", round((ink > 0).mean() * 100, 2))
print("protected_pct", round((protected > 0).mean() * 100, 2))
print("protect_pct", round((protect > 0).mean() * 100, 2))
print("remove_build_pct", round((remove > 0).mean() * 100, 2))
print("write_zone_pct", round((write_zone > 0).mean() * 100, 2))

final, _, _ = build_remove_mask(bgr)
print("remove_final_pct", round((final > 0).mean() * 100, 2))

safe = cv2.bitwise_and(final, cv2.bitwise_not(protect))
safe = cv2.bitwise_and(safe, ink)
print("safe_remove_pct", round((safe > 0).mean() * 100, 2))
