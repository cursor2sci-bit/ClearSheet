import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.handwriting_classifier import (
    HANDWRITING_FRAGMENT_MIN,
    human_written_probability,
    looks_like_printed_text,
    removal_handwriting_score,
)
from app.services.ink_removal import _bgr_from_bytes
from app.services.segmentation import (
    _answer_bands,
    _component_on_printed_line,
    _detect_grid,
    _handwriting_only_remove_mask,
    _in_removal_zone,
    _in_table_cell,
    _looks_like_camera_photo,
    _mask_pct,
    _on_answer_line,
    _prep_worksheet_bgr,
    _printed_line_mask,
    _print_preserve,
    _question_body_protect,
    _table_write_zone,
    _worksheet_ink,
    _worksheet_masks_once,
)

IMG = Path(
    r"C:\Users\harie\.cursor\projects\c-Users-harie-OneDrive-Hand-writing-disappear-app\assets"
    r"\c__Users_harie_AppData_Roaming_Cursor_User_workspaceStorage_empty-window_images"
    r"________2026-07-05_000337-ace933e7-a6c2-4f3f-a8e7-fe118cc05321.png"
)

raw = _bgr_from_bytes(IMG.read_bytes())
print("photo raw", _looks_like_camera_photo(raw))
bgr = _prep_worksheet_bgr(raw)
print("photo prepped", _looks_like_camera_photo(bgr))
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
h, w = gray.shape
grid, _, _ = _detect_grid(gray)
write_zone = _table_write_zone(h, w, grid)
answer_bands = _answer_bands(gray)
printed_lines = _printed_line_mask(gray, write_zone, answer_bands)
printed = _print_preserve(gray)
question_body = _question_body_protect(gray, answer_bands, write_zone)
hard = cv2.bitwise_and(printed, cv2.bitwise_not(write_zone))
hard = cv2.bitwise_or(hard, printed_lines)
hard = cv2.bitwise_or(hard, question_body)
hard = cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)

ink = _worksheet_ink(gray)
print("ink_pct", _mask_pct(ink))
max_area = int(h * w * 0.06)
reasons: dict[str, int] = {}
accepted = 0
num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
for i in range(1, num_labels):
    comp = labels == i
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area < 4:
        reasons["tiny"] = reasons.get("tiny", 0) + 1
        continue
    if area > max_area:
        reasons["big"] = reasons.get("big", 0) + 1
        continue
    hard_hit = float(hard[comp].mean())
    if hard_hit > 88:
        reasons["hard88"] = reasons.get("hard88", 0) + 1
        continue
    if hard_hit > 52 and looks_like_printed_text(gray, labels, i, stats[i]):
        reasons["hard_print"] = reasons.get("hard_print", 0) + 1
        continue
    if float(printed_lines[comp].mean()) > 55:
        reasons["plines"] = reasons.get("plines", 0) + 1
        continue
    if _component_on_printed_line(comp, printed_lines) and hard_hit > 35:
        reasons["on_line"] = reasons.get("on_line", 0) + 1
        continue
    if looks_like_printed_text(gray, labels, i, stats[i]) and float(
        answer_bands[comp].mean()
    ) < 90 and hard_hit > 45:
        reasons["printed"] = reasons.get("printed", 0) + 1
        continue

    in_zone = _in_removal_zone(comp, answer_bands, write_zone)
    on_line = _on_answer_line(comp, answer_bands)
    in_cell = _in_table_cell(comp, write_zone)
    hw_prob = removal_handwriting_score(
        gray, labels, i, stats[i],
        in_answer_zone=in_zone or on_line or in_cell,
        answer_band_overlap=float(answer_bands[comp].mean()),
    )
    hw_raw = human_written_probability(gray, labels, i, stats[i])
    y = int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] // 2)
    ok = False
    if in_zone or on_line or in_cell:
        ok = hw_prob >= HANDWRITING_FRAGMENT_MIN
    elif y > h * 0.12 and hw_raw >= 0.22 and not looks_like_printed_text(gray, labels, i, stats[i]):
        ok = True
    elif hw_prob >= HANDWRITING_FRAGMENT_MIN:
        ok = True
    if ok:
        accepted += area
    else:
        reasons["score"] = reasons.get("score", 0) + 1

print("reasons", reasons)
print("accepted_pct", round(accepted / (h * w) * 100, 2))
remove = _handwriting_only_remove_mask(gray, hsv, printed_lines, hard, grid)
print("handwriting_only_pct", _mask_pct(remove))
masks = _worksheet_masks_once(raw)
print("final remove_pct", _mask_pct(masks["remove"]))
out = Path(__file__).resolve().parent / "test_photo_mask.png"
cv2.imwrite(str(out), remove)
