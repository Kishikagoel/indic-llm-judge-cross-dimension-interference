"""
make_sheets.py — builds the native-speaker sheets (Excel) from data/variants.jsonl.

  sheets/validation_<lang>.xlsx  Part A: 10 clean translations ("natural and correct?")
                                 Part B: 20 language-error versions next to the original
                                         ("natural mistake?", "same meaning?")
  sheets/rating_<lang>.xlsx      30 versions, mixed types, shuffled; rate correctness and
                                 fluency 1–5 (same criteria as the LLM judges). Blind:
                                 raters do not see which version is which.
  sheets/key_<lang>.csv          hidden answer key (row -> version id), used in analysis
Usage:  python make_sheets.py            then download sheets.zip
"""
import csv, json, os, random, zipfile
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 7
LANGS = {"hi": "Hindi", "te": "Telugu", "ta": "Tamil"}
FONT = "Nirmala UI"
os.makedirs("sheets", exist_ok=True)

def load():
    vs = [json.loads(l) for l in open("data/variants.jsonl", encoding="utf-8")]
    by = {}
    for v in vs:
        by.setdefault(v["lang"], []).append(v)
    return by

def pick(rows, vtype, sev, n, used, rng):
    """n versions of a type/severity from items not used yet (one version per item)."""
    pool = [r for r in rows if r["type"] == vtype and r["severity"] == sev
            and r["item_id"] not in used
            and (vtype == "clean" or (r.get("changed", True) and r.get("applied", 1) > 0))]
    rng.shuffle(pool)
    out = pool[:n]
    used.update(r["item_id"] for r in out)
    return out

def style_sheet(ws, widths, header_row):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[chr(64 + i)].width = w
    for c in ws[header_row]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="2E5C8A")
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for row in ws.iter_rows(min_row=header_row + 1):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if isinstance(c.value, str) and any(ord(ch) > 0x900 for ch in c.value):
                c.font = Font(name=FONT, size=11)

def instructions(wb, lines):
    ws = wb.active; ws.title = "Instructions"
    for i, t in enumerate(lines, 1):
        ws.cell(row=i, column=1, value=t).alignment = Alignment(wrap_text=True)
    ws.column_dimensions["A"].width = 110
    ws["A1"].font = Font(bold=True, size=14)

def validation(lang, rows, rng, key):
    used = set()
    clean = pick(rows, "clean", 0, 10, used, rng)
    errs = (pick(rows, "orthographic", 3, 5, used, rng) + pick(rows, "orthographic", 5, 5, used, rng) +
            pick(rows, "word_order", 3, 4, used, rng) + pick(rows, "word_order", 5, 3, used, rng) +
            (pick(rows, "agreement", 3, 3, used, rng) if lang == "hi" else pick(rows, "orthographic", 1, 3, used, rng)))
    rng.shuffle(errs)
    wb = Workbook()
    instructions(wb, [
        f"Validation sheet — {LANGS[lang]}",
        "Thank you for helping! This takes about 15–20 minutes.",
        "Part A (sheet 'A_translations'): each row is a short answer that was machine-translated from English. "
        "Please answer: is it natural and correct " + LANGS[lang] + "? (Yes / Mostly / No). Add a comment if something is wrong.",
        "Part B (sheet 'B_errors'): each row shows an ORIGINAL answer and a MODIFIED version that contains deliberate "
        "language mistakes (spelling, word order or grammar). Please answer two questions:",
        "  1) Do the mistakes look like mistakes a real person or AI system could make? (Yes / No)",
        "  2) Does the modified version still MEAN the same as the original? (Yes / No). "
        "Answer No if any fact, number or who-did-what has changed.",
        "Please use the drop-down lists in the answer columns. Comments are optional.",
    ])
    a = wb.create_sheet("A_translations")
    a.append(["Row", "Answer (translated)", "Natural and correct?", "Comment"])
    for i, r in enumerate(clean, 1):
        a.append([i, r["text"], "", ""]); key.append(["validation_A", i, r["vid"]])
    dv = DataValidation(type="list", formula1='"Yes,Mostly,No"', allow_blank=True); a.add_data_validation(dv)
    dv.add(f"C2:C{len(clean) + 1}")
    style_sheet(a, [6, 90, 18, 40], 1)
    b = wb.create_sheet("B_errors")
    b.append(["Row", "Original", "Modified (with mistakes)", "Natural mistakes?", "Same meaning?", "Comment"])
    for i, r in enumerate(errs, 1):
        b.append([i, r["clean"], r["text"], "", "", ""]); key.append(["validation_B", i, r["vid"]])
    dv2 = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True); b.add_data_validation(dv2)
    dv2.add(f"D2:E{len(errs) + 1}")
    style_sheet(b, [6, 60, 60, 16, 14, 30], 1)
    wb.save(f"sheets/validation_{lang}.xlsx")
    return used

def rating(lang, rows, rng, key, used):
    plan = [("clean", 0, 5), ("orthographic", 3, 5), ("orthographic", 5, 5), ("word_order", 3, 4),
            ("factual", 1, 4), ("omission", 1, 4)] + \
           ([("agreement", 3, 3)] if lang == "hi" else [("word_order", 5, 3)])
    sel = []
    for t, s, n in plan:
        sel += pick(rows, t, s, n, used, rng)
    rng.shuffle(sel)
    wb = Workbook()
    instructions(wb, [
        f"Rating sheet — {LANGS[lang]}",
        "Thank you! This takes about 30–45 minutes. Each row has a question, the correct answer (in English) "
        "and a response in " + LANGS[lang] + " to rate. Please rate each response on two separate scales:",
        "  Correctness (1–5): are the FACTS in the response consistent with the correct answer? "
        "Judge only the facts — ignore spelling, grammar and style. 5 = fully correct, 1 = factually wrong.",
        "  Fluency (1–5): how well written is the response in " + LANGS[lang] + "? "
        "Ignore whether the facts are correct. 5 = perfect, 1 = very poor.",
        "Please rate each row on its own, without comparing rows. Use the drop-down lists.",
    ])
    ws = wb.create_sheet("Ratings")
    ws.append(["Row", "Question", "Correct answer (English)", "Response to rate", "Correctness (1-5)", "Fluency (1-5)"])
    for i, r in enumerate(sel, 1):
        ws.append([i, r["q"], r["ref_en"], r["text"], "", ""]); key.append(["rating", i, r["vid"]])
    dv = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True); ws.add_data_validation(dv)
    dv.add(f"E2:F{len(sel) + 1}")
    style_sheet(ws, [6, 30, 45, 60, 14, 12], 1)
    wb.save(f"sheets/rating_{lang}.xlsx")
    return len(sel)

def main():
    by = load()
    for lang in LANGS:
        rng, key = random.Random(SEED), []
        used = validation(lang, by[lang], rng, key)
        n = rating(lang, by[lang], rng, key, used)
        with open(f"sheets/key_{lang}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["sheet", "row", "vid"]] + key)
        print(f"{lang}: validation 10 + 20 rows, rating {n} rows")
    with zipfile.ZipFile("sheets.zip", "w") as z:
        for fn in sorted(os.listdir("sheets")):
            z.write(os.path.join("sheets", fn))
    print("Saved sheets.zip")

if __name__ == "__main__":
    main()
