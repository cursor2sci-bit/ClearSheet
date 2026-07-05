"""Quick mask stats on a phone-photo worksheet."""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.ink_removal import _bgr_from_bytes
from app.services.segmentation import (
    _looks_like_camera_photo,
    _mask_pct,
    _worksheet_masks_once,
    analyze_worksheet,
    apply_removal,
)

IMG = Path(
    r"C:\Users\harie\.cursor\projects\c-Users-harie-OneDrive-Hand-writing-disappear-app\assets"
    r"\c__Users_harie_AppData_Roaming_Cursor_User_workspaceStorage_empty-window_images"
    r"________2026-07-05_000337-ace933e7-a6c2-4f3f-a8e7-fe118cc05321.png"
)


def main() -> None:
    if not IMG.exists():
        print("missing", IMG)
        return
    raw = IMG.read_bytes()
    bgr = _bgr_from_bytes(raw)
    print("photo_like", _looks_like_camera_photo(bgr))
    masks = _worksheet_masks_once(bgr)
    print("remove_pct", _mask_pct(masks["remove"]))
    print("hard_protect_pct", _mask_pct(masks["hard_protect"]))
    print("printed_lines_pct", _mask_pct(masks["printed_lines"]))

    analysis = analyze_worksheet(raw)
    print("analyze to_remove_pct", analysis.to_remove_pct)

    out_bytes, _, _ = apply_removal(raw, analysis.remove_mask_png, use_ai=False)
    out_path = Path(__file__).resolve().parent / "test_photo_out.jpg"
    out_path.write_bytes(out_bytes)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
