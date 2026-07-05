import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.pdf import pdf_to_images
from app.services.segmentation import analyze_worksheet, apply_removal

pdf_path = Path(__file__).resolve().parents[1] / "test_upload.pdf"
raw = pdf_to_images(pdf_path.read_bytes())[0]
analysis = analyze_worksheet(raw)
print("remove_pct", analysis.to_remove_pct, "printed_pct", analysis.printed_pct)

clean, _, ai = apply_removal(raw, analysis.remove_mask_png, use_ai=False)
print("ai_used", ai, "clean_size", len(clean))

orig = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
out = np.array(Image.open(io.BytesIO(clean)).convert("RGB"))
print("orig_rgb_mean", orig.mean(axis=(0, 1)))
print("out_rgb_mean", out.mean(axis=(0, 1)))
print("diff_mean", float(np.abs(orig.astype(float) - out.astype(float)).mean()))

out_path = Path(__file__).resolve().parents[1] / "test_clean_out.jpg"
out_path.write_bytes(clean)
print("wrote", out_path)
