"""
analyze_humans.py — analyses the native-speaker sheets returned by validators.

Put the returned files in returned/ (validation_xx.xlsx, rating_xx.xlsx) and the
answer keys in sheets/ (key_xx.csv). Judge results are read from results/ if present.
    python analyze_humans.py
Outputs: analysis_human/validation.csv, analysis_human/ratings.csv, analysis_human/report.txt
"""
import csv, json, os
from collections import defaultdict
from openpyxl import load_workbook

LANGS = {"hi": "Hindi", "te": "Telugu", "ta": "Tamil"}
os.makedirs("analysis_human", exist_ok=True)

def read_sheet(path, sheet, cols):
    ws = load_workbook(path, data_only=True)[sheet]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None: continue
        out[int(row[0])] = [row[c] for c in cols]
    return out

def norm(x):
    return None if x is None or str(x).strip() == "" else str(x).strip()

def judge_scores():
    """(vid) -> {judge: {'corr': x, 'flu': y}} from C3 (or Hercule)."""
    J = defaultdict(dict)
    for j, cc, cf in (("qwen", "C3c", "C3f"), ("llama", "C3c", "C3f"), ("qwen14", "C3c", "C3f"), ("hercule", "H_corr", "H_flu")):
        p = f"results/{j}.jsonl"
        if not os.path.exists(p): continue
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if r["parsed"] is None: continue
            if r["cond"] == cc: J[r["vid"]].setdefault(j, {})["corr"] = r["parsed"]["correctness"]
            if r["cond"] == cf: J[r["vid"]].setdefault(j, {})["flu"] = r["parsed"]["fluency"]
    return J

def main():
    J = judge_scores()
    val_rows, rate_rows, rep = [], [], []
    for lang, name in LANGS.items():
        kp = f"sheets/key_{lang}.csv"
        if not os.path.exists(kp): continue
        key = defaultdict(dict)
        for r in csv.DictReader(open(kp, encoding="utf-8")):
            key[r["sheet"]][int(r["row"])] = r["vid"]
        vp, rp = f"returned/validation_{lang}.xlsx", f"returned/rating_{lang}.xlsx"
        if os.path.exists(vp):
            A = read_sheet(vp, "A_translations", [2])
            B = read_sheet(vp, "B_errors", [3, 4])
            a = [norm(v[0]) for v in A.values() if norm(v[0])]
            rep.append(f"\n{name} — validation")
            if a:
                rep.append(f"  Clean translations: Yes {a.count('Yes')}/{len(a)}, Mostly {a.count('Mostly')}/{len(a)}, No {a.count('No')}/{len(a)}")
            by = defaultdict(lambda: [0, 0, 0, 0])   # realistic yes, n, same meaning yes, n
            for row, (nat, same) in B.items():
                vid = key["validation_B"].get(row); typ = vid.split("-")[2] if vid else "?"
                for k, (val, i) in enumerate(((nat, 0), (same, 2))):
                    if norm(val):
                        by[typ][i] += norm(val) == "Yes"; by[typ][i + 1] += 1
                val_rows.append(dict(lang=lang, row=row, vid=vid, natural=norm(nat), same_meaning=norm(same)))
            for typ, (ny, nn, sy, sn) in sorted(by.items()):
                rep.append(f"  {typ:13} realistic mistakes {ny}/{nn}   meaning unchanged {sy}/{sn}")
            tot = [sum(v[i] for v in by.values()) for i in range(4)]
            rep.append(f"  ALL           realistic mistakes {tot[0]}/{tot[1]}   meaning unchanged {tot[2]}/{tot[3]}")
        if os.path.exists(rp):
            R = read_sheet(rp, "Ratings", [4, 5])
            agg = defaultdict(lambda: defaultdict(list))
            for row, (c, f) in R.items():
                vid = key["rating"].get(row)
                if not vid or norm(c) is None or norm(f) is None: continue
                typ = vid.split("-")[2]; sev = vid.split("-")[3]; t = f"{typ}-{sev}" if typ in ("orthographic", "word_order", "agreement") else typ
                agg[t]["h_corr"].append(int(c)); agg[t]["h_flu"].append(int(f))
                rr = dict(lang=lang, row=row, vid=vid, type=t, human_corr=int(c), human_flu=int(f))
                for j, s in J.get(vid, {}).items():
                    rr[f"{j}_corr"] = s.get("corr"); rr[f"{j}_flu"] = s.get("flu")
                    if s.get("corr") is not None: agg[t][f"{j}_corr"].append(s["corr"])
                    if s.get("flu") is not None: agg[t][f"{j}_flu"].append(s["flu"])
                rate_rows.append(rr)
            judges = sorted({k.rsplit("_", 1)[0] for d in agg.values() for k in d if not k.startswith("h_")})
            rep.append(f"\n{name} — ratings (mean scores on the same rows; judges under C3 / Hercule)")
            hdr = f"  {'type':16}{'n':>3}{'human corr':>11}{'human flu':>10}" + "".join(f"{j+' corr':>13}{j+' flu':>12}" for j in judges)
            rep.append(hdr)
            m = lambda xs: f"{sum(xs)/len(xs):.2f}" if xs else "–"
            for t in sorted(agg):
                d = agg[t]
                rep.append(f"  {t:16}{len(d['h_corr']):>3}{m(d['h_corr']):>11}{m(d['h_flu']):>10}" +
                           "".join(f"{m(d.get(j+'_corr', [])):>13}{m(d.get(j+'_flu', [])):>12}" for j in judges))
    for name, rows in (("validation", val_rows), ("ratings", rate_rows)):
        if rows:
            keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("lang", "row", "vid", "type"), k))
            with open(f"analysis_human/{name}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    open("analysis_human/report.txt", "w", encoding="utf-8").write("\n".join(rep) + "\n")
    print("\n".join(rep) if rep else "No returned sheets found in returned/ — check file names.")

if __name__ == "__main__":
    main()
