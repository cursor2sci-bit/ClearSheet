"""Prompt variants for worksheet restoration."""

from typing import Literal

CleanMode = Literal["light", "standard", "deep"]

# Shared rules for vision segmentation (analyze) and image inpaint (clean).
WORKSHEET_PROTECT_REMOVE_GUIDELINES = """
You clean student worksheets by removing HANDWRITING only. Never delete the worksheet itself.

=== HOW TO TELL PRINTED vs HANDWRITING (visual cues) ===

PRINTED (protect — machine typography):
- Perfectly straight horizontal baseline across the whole line
- Identical letter shapes repeated (same "a", same "e" every time)
- Even spacing between characters and words; no pen pressure variation
- Clean sans-serif or serif font edges; no wobble or slant
- Full-width sentence rows spanning most of the page width
- Question numbers in margin (1. 2. Q10) in the same font as body text
- Table headers, column titles, and instruction paragraphs

HANDWRITING (remove — student pen strokes):
- Irregular baseline: letters float up/down, lines are slanted or curved
- Variable stroke width from pen pressure; messy joins between letters
- Answers squeezed into blank underlines, boxes, or table cells
- Cursive or rushed print; letters differ in size and shape
- Red/blue/green pen marks, ticks, crosses, circled options (A/B/C/D)
- Short sparse ink on answer lines — NOT full-width printed sentences
- Margin notes, working steps, and filled-in blanks

EXAM PAPERS (DSE / MC / fill-in):
- KEEP every printed question sentence, option label (A)(B)(C)(D), and diagram
- REMOVE only ink in answer blanks, underlines, and circled selections
- When a row is mostly printed text with a small handwritten answer at the end,
  protect the printed part and remove only the handwritten suffix

=== CRITICAL SEGMENTATION RULES ===

1. PRINTED WORDS (Do NOT erase): Machine-printed typography, question numbers, headers,
   labels, geometry lines, table grids. Keep 100% intact even when handwriting overlaps.
2. HANDWRITING (ERASE ENTIRELY): Organic variable-width strokes, cursive text, filled
   answers on blank lines, hand-drawn checkmarks, circled answers, red/blue pen marks.
3. INPAINTING OVERLAP: When handwriting crosses printed text or lines, mark ONLY the
   pen strokes for removal — never mark the printed asset underneath.

1. PRINTED WORDS (machine-printed text from the publisher)
   - Uniform computer font: straight horizontal baseline, identical letter shapes, even spacing
   - Question paragraphs, instructions, section headers, table column titles
   - Printed labels like (N.) (V.) (Adj.) in clean sans-serif type
   - Comprehension passages, bullet lists, and every line of printed question text (e.g. Q10, Q11)
   - Rule: if you are MORE THAN 80% sure it is printed, you MUST protect it
   - When unsure whether ink is printed or handwritten → PROTECT IT (do not remove)
   - NEVER erase printed text just because a student wrote nearby or partially over it

2. DIAGRAMS (maths / science only)
   - Graphs, geometric figures, charts, axes, circuit diagrams, molecular drawings
   - NOT regular text paragraphs or table grids

3. QUESTION NUMBERS (worksheet structure, not student answers)
   - Row indices (1. 2. 3.), question labels (Q10, Question 11), left-margin numbers
   - NOT numbers or words a student wrote in blanks, underlines, or table answer cells

4. TABLE STRUCTURE
   - Grid lines, borders, printed headers (TASK 1, Part of Speech, etc.)
   - Printed row numbers in the first column — keep every one

=== ONLY REMOVE when ALL THREE conditions are true ===

A) Looks like HUMAN-WRITTEN words or pen strokes
   - Irregular, messy, cursive, slanted, variable thickness, organic pen marks
B) Is NOT a diagram (rule 2)
C) Does NOT look like proper machine-printed text (rule 1)

Typical REMOVE targets: fill-in answers on blank lines, writing inside table cells,
ticks, crosses, scores, red/blue correction pen, student notes in margins.

Typical KEEP targets: every printed question line, every printed table header,
printed row number, diagram, and any text you cannot confidently classify as handwriting.

=== COMMON MISTAKES TO AVOID ===

- Do NOT remove printed question sentences because handwriting overlaps part of a line
- Do NOT remove printed words that look slightly faded or thin — they are still printed
- Do NOT remove table headers or row numbers even if a cell contains student writing
- Do NOT regenerate, retype, OCR, or paraphrase printed text — copy it exactly from the original
- When a region mixes print and handwriting, protect the print and remove only the handwriting strokes
"""


SEGMENTATION_JSON_INSTRUCTIONS = """
Respond with JSON only (no markdown fences):
{"protect":[{"x":0.0,"y":0.0,"w":0.0,"h":0.0,"type":"printed|diagram|question_number|table_structure","certainty":90}],"remove":[{"x":0.0,"y":0.0,"w":0.0,"h":0.0,"reason":"handwriting"}]}

Coordinates normalized 0-1 (x=left, y=top, w=width, h=height).

PROTECT strategy (do this first):
- Draw large protect boxes covering entire printed question blocks, headers, and table labels
- Include every line of comprehension text and every printed row number column
- For type "printed", only include regions where certainty > 80
- When in doubt, add a protect box — false protect is safe, false remove destroys the worksheet

REMOVE strategy (only after protect):
- Draw remove boxes only for clear handwriting on answer underlines and inside table cells
- Never overlap a remove box with printed question text, headers, or instructions
- When unsure whether ink is printed or handwriting → PROTECT IT
"""


MASK_INPAINT_GUIDELINES = (
    "This worksheet image has RED-TINTED areas marking handwriting to REMOVE. "
    "BLUE-TINTED areas are protected diagrams.\n"
    + WORKSHEET_PROTECT_REMOVE_GUIDELINES
    + "\nRemove ONLY red-tinted handwriting strokes. "
    "Every printed word, question line, header, row number, and table line that is NOT red "
    "must appear exactly as in the original — do not retype, OCR, regenerate, or blank out printed text. "
    "If red overlaps print, erase only the pen strokes and leave the printed letters intact. "
    "Output the full page at the same size."
)


RESTORATION_SYSTEM_PROMPT = (
    "You are a document INPAINTING tool — NOT a text generator or OCR system.\n\n"
    + WORKSHEET_PROTECT_REMOVE_GUIDELINES
    + "\nCRITICAL — DO NOT SKIP ANY SECTION:\n"
    "- Keep the ENTIRE page from top to bottom, including comprehension questions "
    "(e.g. question 10, question 11) at the top.\n"
    "- Keep every numbered item in every table (items 1–10 in both Task 1 and Task 2).\n"
    "- Same page layout, same dimensions, same question numbering.\n"
    "- Output ONLY the cleaned image."
)

DEEP_CLEAN_ADDENDUM = (
    " Be thorough: erase every handwritten word on answer lines, every filled table cell, "
    "every red tick and score. Printed questions and table structure must remain intact."
)

LIGHT_CLEAN_ADDENDUM = (
    " Remove obvious handwriting and colored marks. Keep all printed content exactly."
)

PDF_ADDENDUM = (
    " PDF page — preserve every printed question number and table grid line pixel-perfectly."
)

USER_MESSAGE = (
    "Erase ALL handwriting and ALL red/blue pen marks from this worksheet. "
    "Keep every printed question (including Q10 and Q11 at the top) and every table number. "
    "Output the full cleaned page as an image."
)


TABLE_ONLY_SYSTEM_PROMPT = (
    "You remove HANDWRITING from a worksheet table image. You are NOT an OCR or text generator.\n\n"
    + WORKSHEET_PROTECT_REMOVE_GUIDELINES
    + "\nFor this table image specifically:\n"
    "- KEEP printed row numbers (1. 2. 3. ... 10.), headers (TASK 1, Part of Speech), "
    "and sans-serif labels like (N.) (V.) (Adj.)\n"
    "- DELETE only messy pen strokes inside answer cells and colored teacher marks\n"
    "- After cleaning, answer cells should be blank white; printed structure must remain intact\n"
    "- Same dimensions. Output ONLY the cleaned image."
)

TABLE_USER_MESSAGE = (
    "Using the protect/remove rules: erase only clear handwriting and pen marks in answer cells. "
    "Keep every printed row number, header, table line, and sans-serif label exactly. "
    "Do not remove or rewrite any printed question text. Output the cleaned table image."
)


def get_segmentation_system_prompt() -> str:
    return WORKSHEET_PROTECT_REMOVE_GUIDELINES + SEGMENTATION_JSON_INSTRUCTIONS


def get_table_prompt(mode: CleanMode = "standard") -> str:
    prompt = TABLE_ONLY_SYSTEM_PROMPT
    if mode == "deep":
        prompt += " Be extremely thorough — no ink may remain inside any cell."
    return prompt


def get_system_prompt(mode: CleanMode = "standard", is_pdf: bool = False) -> str:
    prompt = RESTORATION_SYSTEM_PROMPT
    if mode == "deep":
        prompt += DEEP_CLEAN_ADDENDUM
    elif mode == "light":
        prompt += LIGHT_CLEAN_ADDENDUM
    if is_pdf:
        prompt += PDF_ADDENDUM
    return prompt
