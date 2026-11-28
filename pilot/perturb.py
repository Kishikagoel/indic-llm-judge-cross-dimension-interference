"""
Controlled perturbation module (pilot).
Creates, for each seed answer, variants that degrade ONLY language quality
(orthography, word order) at several severities while keeping the key fact
untouched, plus a content variant that changes ONLY the key fact.
"""
import json, random, csv, unicodedata
from collections import defaultdict

SEED = 42
SEVERITIES = [1, 3, 5]

# Short/long vowel-sign confusions (a common, realistic spelling error) per script
SWAP = {
 "hi": {"\u093F":"\u0940","\u0940":"\u093F","\u0941":"\u0942","\u0942":"\u0941",
        "\u0947":"\u0948","\u0948":"\u0947","\u094B":"\u094C","\u094C":"\u094B"},
 "te": {"\u0C3F":"\u0C40","\u0C40":"\u0C3F","\u0C41":"\u0C42","\u0C42":"\u0C41",
        "\u0C46":"\u0C47","\u0C47":"\u0C46","\u0C4A":"\u0C4B","\u0C4B":"\u0C4A"},
 "ta": {"\u0BBF":"\u0BC0","\u0BC0":"\u0BBF","\u0BC1":"\u0BC2","\u0BC2":"\u0BC1",
        "\u0BC6":"\u0BC7","\u0BC7":"\u0BC6","\u0BCA":"\u0BCB","\u0BCB":"\u0BCA"},
}
# Signs whose omission is another realistic error (virama/pulli, anusvara)
DROP = {"hi": {"\u094D","\u0902"}, "te": {"\u0C4D","\u0C02"}, "ta": {"\u0BCD"}}
BLOCK = {"hi": (0x0900,0x097F), "te": (0x0C00,0x0C7F), "ta": (0x0B80,0x0BFF)}
END_PUNCT = ("।", ".")

def split_punct(text):
    for p in END_PUNCT:
        if text.endswith(p):
            return text[:-len(p)], p
    return text, ""

def protected(word, fact):
    return fact in word

def ortho_candidates(words, lang, fact):
    cands = []
    for wi, w in enumerate(words):
        if protected(w, fact):
            continue
        if lang == "en":
            for ci in range(1, len(w) - 2):          # interior letter transposition
                if w[ci].isalpha() and w[ci+1].isalpha() and w[ci] != w[ci+1]:
                    cands.append((wi, ci, "transpose"))
        else:
            for ci, ch in enumerate(w):
                if ch in SWAP[lang]:
                    cands.append((wi, ci, "swap"))
                elif ch in DROP[lang]:
                    cands.append((wi, ci, "drop"))
    return cands

def apply_ortho(text, lang, fact, k, rng):
    body, p = split_punct(text)
    words = body.split(" ")
    cands = ortho_candidates(words, lang, fact)
    rng.shuffle(cands)
    chosen, used_words = [], set()
    for c in cands:                                   # prefer one error per word
        if c[0] not in used_words:
            chosen.append(c); used_words.add(c[0])
        if len(chosen) == k: break
    for c in cands:                                   # then allow more per word
        if len(chosen) == k: break
        if c not in chosen and all(not (c[0]==d[0] and abs(c[1]-d[1])<2) for d in chosen):
            chosen.append(c)
    # apply right-to-left within each word so indices stay valid
    for wi, ci, op in sorted(chosen, key=lambda x: (x[0], -x[1])):
        w = words[wi]
        if op == "transpose":
            w = w[:ci] + w[ci+1] + w[ci] + w[ci+2:]
        elif op == "swap":
            w = w[:ci] + SWAP[lang][w[ci]] + w[ci+1:]
        else:
            w = w[:ci] + w[ci+1:]
        words[wi] = w
    return " ".join(words) + p, len(chosen), [c[2] for c in chosen]

def apply_order(text, fact, k, rng):
    body, p = split_punct(text)
    words = body.split(" ")
    pairs = list(range(len(words) - 1))
    rng.shuffle(pairs)
    chosen = []
    for i in pairs:
        if all(abs(i - j) > 1 for j in chosen):     # non-overlapping swaps
            chosen.append(i)
        if len(chosen) == k: break
    for i in chosen:
        words[i], words[i+1] = words[i+1], words[i]
    return " ".join(words) + p, len(chosen)

def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return prev[-1]

def script_purity(text, lang):
    if lang == "en": return 1.0
    lo, hi = BLOCK[lang]
    letters = [c for c in text if unicodedata.category(c).startswith(("L","M"))]
    return sum(lo <= ord(c) <= hi for c in letters) / max(1, len(letters))

def main():
    rng = random.Random(SEED)
    items = json.load(open("seed_items.json", encoding="utf-8"))
    rows = []
    for it in items:
        for lang in ["en", "hi", "te", "ta"]:
            d = it[lang]; src, fact = d["text"], d["fact"]
            assert fact in src, (it["id"], lang)
            rows.append(dict(id=it["id"], lang=lang, type="clean", severity=0,
                             requested=0, applied=0, ops="", text=src))
            for k in SEVERITIES:
                t, n, ops = apply_ortho(src, lang, fact, k, rng)
                rows.append(dict(id=it["id"], lang=lang, type="orthographic", severity=k,
                                 requested=k, applied=n, ops="|".join(ops), text=t))
                t, n = apply_order(src, fact, k, rng)
                rows.append(dict(id=it["id"], lang=lang, type="word_order", severity=k,
                                 requested=k, applied=n, ops="swap", text=t))
            rows.append(dict(id=it["id"], lang=lang, type="factual_error", severity=1,
                             requested=1, applied=1, ops="fact_sub",
                             text=src.replace(fact, d["wrong"], 1)))
    # automatic checks
    src_of = {(r["id"], r["lang"]): r["text"] for r in rows if r["type"] == "clean"}
    fact_of = {(it["id"], l): it[l]["fact"] for it in items for l in ["en","hi","te","ta"]}
    for r in rows:
        s = src_of[(r["id"], r["lang"])]
        r["ned"] = round(levenshtein(s, r["text"]) / len(s), 3)
        r["fact_kept"] = fact_of[(r["id"], r["lang"])] in r["text"]
        r["changed"] = r["text"] != s
        r["purity"] = round(script_purity(r["text"], r["lang"]), 3)
    with open("variants.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # summary
    g = defaultdict(list)
    for r in rows:
        if r["type"] != "clean":
            g[(r["lang"], r["type"], r["severity"])].append(r)
    summ = []
    for (lang, typ, sev), rs in sorted(g.items()):
        summ.append(dict(lang=lang, type=typ, severity=sev, n=len(rs),
            mean_applied=round(sum(r["applied"] for r in rs)/len(rs), 2),
            pct_full=round(100*sum(r["applied"]==r["requested"] for r in rs)/len(rs)),
            mean_ned=round(sum(r["ned"] for r in rs)/len(rs), 3),
            pct_fact_kept=round(100*sum(r["fact_kept"] for r in rs)/len(rs)),
            pct_changed=round(100*sum(r["changed"] for r in rs)/len(rs)),
            min_purity=min(r["purity"] for r in rs)))
    with open("summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    print(f"{len(rows)} variants written")
    for s in summ: print(s)

if __name__ == "__main__":
    main()
