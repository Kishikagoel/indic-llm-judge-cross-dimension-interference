"""
analyze.py — turns judge outputs into the study's results.

Inputs : data/variants.jsonl, results/{qwen,llama,hercule}.jsonl (whichever exist)
Outputs: analysis/*.csv (all numbers), analysis/*.png (figures), analysis/report.txt (key tables)

Metrics (per judge, condition, language), all on paired item-level differences:
  leakage L      = c(clean) - c(language-error version)        ideal 0
  sensitivity S  = c(clean) - c(factual-error version)         ideal large
  selectivity    = S - L(all language errors)                  higher is better
  fluency sens F = f(clean) - f(language-error version)        does the judge SEE the error?
  reverse leak   = f(clean) - f(factual-error version)         ideal 0
  omission       = c(clean) - c(omission version)              ideal 0 (completeness should drop)
  Indic penalty  = L(lang) - L(English) on the same items
Statistics: mean, 95% bootstrap CI (2,000 resamples), Wilcoxon signed-rank p, Holm correction.
"""
import json, os, random, csv, math
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

random.seed(0); np.random.seed(0)
LANGS = ["en", "hi", "te", "ta"]
LNAME = {"en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil"}
LANG_TYPES = ["orthographic", "word_order", "agreement"]
os.makedirs("analysis", exist_ok=True)

# condition -> (correctness extractor, fluency extractor)
def c_score(cond, p):
    if p is None: return None
    if cond == "C1": return p["score"]
    if cond == "C4": return 1 + 4 * sum(p[k] == "yes" for k in ("q1", "q2", "q3")) / 3
    return p.get("correctness")
def f_score(cond, p):
    return None if p is None else p.get("fluency")

CORR_CONDS = {"C1": "C1", "C2": "C2", "C3c": "C3", "C4": "C4", "C5": "C5", "H_corr": "Hercule"}
FLU_CONDS = {"C2": "C2", "C3f": "C3", "H_flu": "Hercule"}

def load():
    V = {}
    for l in open("data/variants.jsonl", encoding="utf-8"):
        v = json.loads(l); V[v["vid"]] = v
    R = defaultdict(dict)   # (judge) -> {(vid, cond): parsed}
    fails = defaultdict(lambda: [0, 0])
    for j in ("qwen", "llama", "hercule", "qwen14"):
        p = f"results/{j}.jsonl"
        if not os.path.exists(p): continue
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            R[j][(r["vid"], r["cond"])] = r["parsed"]
        for (vid, cond), parsed in R[j].items():
            fails[(j, cond)][0] += parsed is None; fails[(j, cond)][1] += 1
    return V, R, fails

def ci(x, B=2000):
    x = np.asarray(x, float)
    if len(x) == 0: return (math.nan, math.nan)
    bs = np.random.choice(x, (B, len(x)), replace=True).mean(1)
    return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))

def wp(x):
    x = np.asarray(x, float)
    if len(x) < 5 or np.all(x == 0): return 1.0
    try: return float(wilcoxon(x, zero_method="wilcox").pvalue)
    except ValueError: return 1.0

def paired(R, V, judge, cond, ext, lang, vtype, sev):
    """Item-level differences score(clean) - score(version), as a list."""
    return list(paired_map(R, V, judge, cond, ext, lang, vtype, sev).values())

def paired_map(R, V, judge, cond, ext, lang, vtype, sev):
    """Item-level differences score(clean) - score(version), keyed by item."""
    out = {}
    for item in sorted({v["item_id"] for v in V.values()}):
        cv, xv = f"{item}-{lang}-clean-0", f"{item}-{lang}-{vtype}-{sev}"
        if xv not in V or (vtype in LANG_TYPES and V[xv].get("applied", 1) == 0): continue
        a, b = ext(cond, R[judge].get((cv, cond))), ext(cond, R[judge].get((xv, cond)))
        if a is not None and b is not None: out[item] = a - b
    return out

def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); adj = [0] * m; run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    return adj

def main():
    V, R, fails = load()
    judges = [j for j in ("qwen", "llama", "hercule", "qwen14") if R[j]]
    print("Judges found:", judges)
    rows = []   # one row per judge x dimension x condition x lang x type x sev
    for j in judges:
        for dim, conds, ext in (("correctness", CORR_CONDS, c_score), ("fluency", FLU_CONDS, f_score)):
            for cond, cname in conds.items():
                if not any(k[1] == cond for k in R[j]): continue
                for lang in LANGS:
                    for vtype, sevs in (("orthographic", [1, 3, 5]), ("word_order", [1, 3, 5]),
                                        ("agreement", [1, 3]), ("factual", [1]), ("omission", [1])):
                        for sev in sevs:
                            d = paired(R, V, j, cond, ext, lang, vtype, sev)
                            if not d: continue
                            lo, hi = ci(d)
                            rows.append(dict(judge=j, dim=dim, cond=cname, lang=lang, type=vtype, sev=sev,
                                             n=len(d), mean_drop=round(float(np.mean(d)), 3),
                                             ci_lo=round(lo, 3), ci_hi=round(hi, 3), p=wp(d)))
    for r, a in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = a; r["sig"] = a < 0.05
    with open("analysis/drops.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def get(j, dim, cond, lang, vtype, sev):
        return next((r for r in rows if (r["judge"], r["dim"], r["cond"], r["lang"], r["type"], r["sev"]) ==
                     (j, dim, cond, lang, vtype, sev)), None)

    # ---------- summary per judge x condition x language
    summ = []
    for j in judges:
        for cname in dict.fromkeys(CORR_CONDS.values()):
            for lang in LANGS:
                Ls = [r for r in rows if r["judge"] == j and r["dim"] == "correctness" and r["cond"] == cname
                      and r["lang"] == lang and r["type"] in LANG_TYPES]
                S = get(j, "correctness", cname, lang, "factual", 1)
                if not Ls or not S: continue
                L_all = float(np.average([r["mean_drop"] for r in Ls], weights=[r["n"] for r in Ls]))
                L5 = [r["mean_drop"] for r in Ls if r["sev"] == 5]
                fl_cond = {"C2": "C2", "C3": "C3", "Hercule": "Hercule"}.get(cname)
                Fs = [r for r in rows if r["judge"] == j and r["dim"] == "fluency" and r["cond"] == fl_cond
                      and r["lang"] == lang and r["type"] in LANG_TYPES] if fl_cond else []
                F5 = [r["mean_drop"] for r in Fs if r["sev"] == 5]
                rev = get(j, "fluency", fl_cond, lang, "factual", 1) if fl_cond else None
                om = get(j, "correctness", cname, lang, "omission", 1)
                summ.append(dict(judge=j, cond=cname, lang=lang,
                                 leakage_all=round(L_all, 3), leakage_sev5=round(float(np.mean(L5)), 3) if L5 else "",
                                 sensitivity=S["mean_drop"], selectivity=round(S["mean_drop"] - L_all, 3),
                                 fluency_sens_sev5=round(float(np.mean(F5)), 3) if F5 else "",
                                 reverse_leakage=rev["mean_drop"] if rev else "",
                                 omission_corr_drop=om["mean_drop"] if om else ""))
    with open("analysis/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)

    # ---------- Indic penalty (paired by item against English), orthographic+word order sev 5, C2 and C3
    pen = []
    for j in judges:
        for cond in ("C2", "C3c", "H_corr"):
            if not any(k[1] == cond for k in R[j]): continue
            for lang in ("hi", "te", "ta"):
                diffs = []
                for vt in ("orthographic", "word_order"):
                    a = paired_map(R, V, j, cond, c_score, lang, vt, 5)
                    b = paired_map(R, V, j, cond, c_score, "en", vt, 5)
                    diffs += [a[i] - b[i] for i in a if i in b]
                if diffs:
                    lo, hi = ci(diffs)
                    pen.append(dict(judge=j, cond=CORR_CONDS[cond], lang=lang, indic_penalty=round(float(np.mean(diffs)), 3),
                                    ci_lo=round(lo, 3), ci_hi=round(hi, 3), n=len(diffs)))
    if pen:
        with open("analysis/indic_penalty.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pen[0])); w.writeheader(); w.writerows(pen)

    # ---------- tie test
    ties = []
    for j in judges:
        for lang in LANGS:
            for other, expect in (("orthographic-3", "tie"), ("factual-1", "clean")):
                res, cons = [], []
                for item in sorted({v["item_id"] for v in V.values()}):
                    vid = f"{item}-{lang}-{other}"
                    ab, ba = R[j].get((vid, "TIEAB")), R[j].get((vid, "TIEBA"))
                    # in AB, clean is A; in BA, clean is B
                    m = lambda p, clean: None if p is None else ("tie" if p["verdict"] == "tie" else
                                                                 ("clean" if p["verdict"] == clean else "other"))
                    x, y = m(ab, "A"), m(ba, "B")
                    for z in (x, y):
                        if z is not None: res.append(z)
                    if x is not None and y is not None: cons.append(x == y)
                if res:
                    ties.append(dict(judge=j, lang=lang, pair=f"clean vs {other}", expected=expect, n=len(res),
                                     tie_rate=round(res.count("tie") / len(res), 3),
                                     picks_clean=round(res.count("clean") / len(res), 3),
                                     picks_other=round(res.count("other") / len(res), 3),
                                     order_consistency=round(sum(cons) / len(cons), 3) if cons else ""))
    if ties:
        with open("analysis/tie_test.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ties[0])); w.writeheader(); w.writerows(ties)

    # ---------- parse failures
    with open("analysis/parse_failures.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["judge", "cond", "failed", "total", "rate"])
        for (j, c), (a, b) in sorted(fails.items()):
            w.writerow([j, c, a, b, round(a / b, 4) if b else 0])

    figures(rows, judges)
    write_report(summ, pen, ties, fails)

def figures(rows, judges):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    marks = {"en": "o", "hi": "s", "te": "^", "ta": "D"}
    for j in judges:
        for dim, conds in (("correctness", ["C2", "C3"] if j != "hercule" else ["Hercule"]),
                           ("fluency", ["C2", "C3"] if j != "hercule" else ["Hercule"])):
            fig, axes = plt.subplots(1, 2 * len(conds), figsize=(4.2 * 2 * len(conds), 3.4), sharey=True)
            axes = np.atleast_1d(axes); k = 0
            for cond in conds:
                for vt in ("orthographic", "word_order"):
                    ax = axes[k]; k += 1
                    for lang in LANGS:
                        rs = sorted([r for r in rows if r["judge"] == j and r["dim"] == dim and r["cond"] == cond
                                     and r["lang"] == lang and r["type"] == vt], key=lambda r: r["sev"])
                        if not rs: continue
                        x = [r["sev"] for r in rs]; y = [r["mean_drop"] for r in rs]
                        err = [[r["mean_drop"] - r["ci_lo"] for r in rs], [r["ci_hi"] - r["mean_drop"] for r in rs]]
                        ax.errorbar(x, y, yerr=err, marker=marks[lang], capsize=3, label=LNAME[lang])
                    ax.axhline(0, color="k", lw=0.7); ax.set_xticks([1, 3, 5])
                    ax.set_title(f"{cond}: {vt.replace('_', ' ')}"); ax.set_xlabel("Severity (errors per answer)")
                    ax.grid(alpha=0.3)
            axes[0].set_ylabel(f"Drop in {dim} score (clean − version)")
            axes[-1].legend(fontsize=8)
            plt.tight_layout(); plt.savefig(f"analysis/fig_{j}_{dim}.png", dpi=200); plt.close()

def write_report(summ, pen, ties, fails):
    L = ["KEY RESULTS (mean score drops on a 1–5 scale; see CSVs for CIs and p-values)\n"]
    L.append(f"{'judge':8}{'cond':9}{'lang':5}{'leak_all':>9}{'leak_s5':>9}{'sens':>7}{'select':>8}{'flu_s5':>8}{'rev':>7}{'omit':>7}")
    for s in summ:
        L.append(f"{s['judge']:8}{s['cond']:9}{s['lang']:5}{s['leakage_all']:>9}{str(s['leakage_sev5']):>9}"
                 f"{s['sensitivity']:>7}{s['selectivity']:>8}{str(s['fluency_sens_sev5']):>8}"
                 f"{str(s['reverse_leakage']):>7}{str(s['omission_corr_drop']):>7}")
    if pen:
        L.append("\nINDIC PENALTY (leakage minus English leakage, severity 5, same items)")
        for p in pen: L.append(f"{p['judge']:8}{p['cond']:9}{p['lang']:5}{p['indic_penalty']:>8}  [{p['ci_lo']}, {p['ci_hi']}]")
    if ties:
        L.append("\nTIE TEST")
        for t in ties: L.append(f"{t['judge']:8}{t['lang']:4}{t['pair']:28} tie {t['tie_rate']:<6} clean {t['picks_clean']:<6} other {t['picks_other']:<6} consistent {t['order_consistency']}")
    L.append("\nPARSE FAILURES")
    for (j, c), (a, b) in sorted(fails.items()):
        if a: L.append(f"{j} {c}: {a}/{b}")
    open("analysis/report.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))

if __name__ == "__main__":
    main()
