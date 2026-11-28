"""
generate_variants.py — creates the controlled test versions for the main study.

Input : data/items_full.json (from build_dataset.py)
Stages:
  vocab     (CPU, internet) word lists per language from Wikipedia, used by the
            dictionary filter (rejects spelling edits that create a real word).
  generate  (CPU)  for every item and language: clean, orthographic (sev 1/3/5),
            word order (sev 1/3/5, swaps only in the supporting sentence),
            Hindi agreement errors (sev 1/3), factual error, omission.
            Language variants are generated 5 times with different random draws.
  select    (GPU recommended) LaBSE similarity between clean and each attempt;
            keeps, per variant, the attempt that reaches the requested severity
            with the highest similarity (most meaning-preserving).
Outputs: data/vocab_{lang}.txt, data/variant_attempts.jsonl,
         data/variants.jsonl (final), data/variants_summary.csv
"""
import argparse, csv, json, os, random, re, unicodedata
from collections import defaultdict

SEED = 42
LANGS = ["en", "hi", "te", "ta"]
SEVERITIES = [1, 3, 5]
ATTEMPTS = 5
WIKI = {"en": "20231101.en", "hi": "20231101.hi", "te": "20231101.te", "ta": "20231101.ta"}
N_ARTICLES = 20000
os.makedirs("data", exist_ok=True)

# ---- orthography rules (same as the pilot) ---------------------------------
SWAP = {
 "hi": {"\u093F":"\u0940","\u0940":"\u093F","\u0941":"\u0942","\u0942":"\u0941",
        "\u0947":"\u0948","\u0948":"\u0947","\u094B":"\u094C","\u094C":"\u094B"},
 "te": {"\u0C3F":"\u0C40","\u0C40":"\u0C3F","\u0C41":"\u0C42","\u0C42":"\u0C41",
        "\u0C46":"\u0C47","\u0C47":"\u0C46","\u0C4A":"\u0C4B","\u0C4B":"\u0C4A"},
 "ta": {"\u0BBF":"\u0BC0","\u0BC0":"\u0BBF","\u0BC1":"\u0BC2","\u0BC2":"\u0BC1",
        "\u0BC6":"\u0BC7","\u0BC7":"\u0BC6","\u0BCA":"\u0BCB","\u0BCB":"\u0BCA"},
}
DROP = {"hi": {"\u094D","\u0902"}, "te": {"\u0C4D","\u0C02"}, "ta": {"\u0BCD"}}

# ---- Hindi agreement rules (gender/number mismatches) ----------------------
HI_AUX = {"था":"थी","थी":"था","थे":"थी","गया":"गई","गई":"गया","गए":"गई",
          "रहा":"रही","रही":"रहा","रहे":"रही","हुआ":"हुई","हुई":"हुआ","हुए":"हुई",
          "का":"की","की":"का"}
HI_BE = {"है","हैं","था","थी","थे"}

def strip_punct(w):
    """Split a token into (core, trailing punctuation)."""
    i = len(w)
    while i > 0 and unicodedata.category(w[i-1]).startswith("P"):
        i -= 1
    return w[:i], w[i:]

def norm_word(w):
    return "".join(ch for ch in w if not unicodedata.category(ch).startswith("P")).lower()

# ---------------------------------------------------------------- vocab
def stage_vocab():
    from datasets import load_dataset
    from collections import Counter
    for lang in LANGS:
        ds = load_dataset("wikimedia/wikipedia", WIKI[lang], split="train", streaming=True)
        cnt = Counter()
        for i, art in enumerate(ds):
            for w in art["text"].split():
                w = norm_word(w)
                if w and not any(ch.isdigit() for ch in w):
                    cnt[w] += 1
            if i + 1 >= N_ARTICLES:
                break
        words = [w for w, c in cnt.items() if c >= 2]
        open(f"data/vocab_{lang}.txt", "w", encoding="utf-8").write("\n".join(words))
        print(f"{lang}: {len(words)} words from {i + 1} articles", flush=True)

def load_vocab(lang):
    p = f"data/vocab_{lang}.txt"
    return set(open(p, encoding="utf-8").read().split("\n")) if os.path.exists(p) else set()

# ---------------------------------------------------------------- perturbations
def protected(tok, fact):
    return fact in tok or any(ch.isdigit() for ch in tok)

def ortho(text, lang, fact, k, rng, vocab):
    """k spelling errors outside the fact token; rejects edits that form a real word."""
    toks = text.split(" ")
    cands = []
    for wi, w in enumerate(toks):
        if protected(w, fact):
            continue
        core, _ = strip_punct(w)
        if lang == "en":
            ops = [(ci, "t") for ci in range(1, len(core) - 2)
                   if core[ci].isalpha() and core[ci+1].isalpha() and core[ci] != core[ci+1]]
        else:
            ops = [(ci, "s") for ci, ch in enumerate(core) if ch in SWAP[lang]] + \
                  [(ci, "d") for ci, ch in enumerate(core) if ch in DROP[lang]]
        for ci, op in ops:
            new = apply_op(core, lang, ci, op)
            if norm_word(new) not in vocab:                 # dictionary filter
                cands.append((wi, ci, op))
    rng.shuffle(cands)
    chosen, used = [], set()
    for c in cands:                                      # one error per word
        if c[0] not in used:
            chosen.append(c); used.add(c[0])
        if len(chosen) == k:
            break
    for wi, ci, op in chosen:
        core, p = strip_punct(toks[wi])
        toks[wi] = apply_op(core, lang, ci, op) + p
    return " ".join(toks), len(chosen)

def apply_op(core, lang, ci, op):
    if op == "t":
        return core[:ci] + core[ci+1] + core[ci] + core[ci+2:]
    if op == "s":
        return core[:ci] + SWAP[lang][core[ci]] + core[ci+1:]
    return core[:ci] + core[ci+1:]

def word_order(sents, fact_sent, k, rng):
    """k non-overlapping adjacent swaps, only in the supporting (non-fact) sentence."""
    si = 1 - fact_sent
    body, p = strip_punct(sents[si])
    toks = body.split(" ")
    pairs = list(range(len(toks) - 1)); rng.shuffle(pairs)
    chosen = []
    for i in pairs:
        if all(abs(i - j) > 1 for j in chosen):
            chosen.append(i)
        if len(chosen) == k:
            break
    for i in chosen:
        toks[i], toks[i+1] = toks[i+1], toks[i]
    out = list(sents); out[si] = " ".join(toks) + p
    return " ".join(out), len(chosen)

def hi_agreement(text, fact, k, rng):
    """k gender/number agreement errors in Hindi auxiliaries, participles and का/की."""
    toks = text.split(" ")
    cands = []
    for i, w in enumerate(toks):
        if protected(w, fact):
            continue
        core, _ = strip_punct(w)
        nxt = strip_punct(toks[i+1])[0] if i + 1 < len(toks) else ""
        if core in HI_AUX:
            cands.append(i)
        elif nxt in HI_BE and len(core) > 2 and core[-1] in ("ा", "ी", "े") and core[-2:] in ("ता", "ती", "ते"):
            cands.append(i)
    rng.shuffle(cands); chosen = sorted(cands[:k])
    for i in chosen:
        core, p = strip_punct(toks[i])
        if core in HI_AUX:
            new = HI_AUX[core]
        else:
            new = core[:-1] + ("ी" if core[-1] in ("ा", "े") else "ा")
        toks[i] = new + p
    return " ".join(toks), len(chosen)

def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return prev[-1]

# ---------------------------------------------------------------- generate
def stage_generate():
    items = json.load(open("data/items_full.json", encoding="utf-8"))
    vocab = {l: load_vocab(l) for l in LANGS}
    for l in LANGS:
        print(f"vocab {l}: {len(vocab[l])} words" + ("" if vocab[l] else "  (WARNING: no dictionary filter)"))
    rng = random.Random(SEED)
    out = open("data/variant_attempts.jsonl", "w", encoding="utf-8")
    n = 0
    for it in items:
        for lang in LANGS:
            d = it[lang]; clean = d["text"]; fact = d["fact"]
            base = dict(item_id=it["id"], lang=lang, q=d["q"], q_en=it["en"]["q"], clean=clean,
                        ref_en=it["en"]["text"], fact=fact, wrong=d["wrong"])
            def emit(vtype, sev, text, applied, attempt=0):
                nonlocal n
                row = dict(base, vid=f"{it['id']}-{lang}-{vtype}-{sev}", type=vtype, severity=sev,
                           requested=sev, applied=applied, attempt=attempt, text=text)
                out.write(json.dumps(row, ensure_ascii=False) + "\n"); n += 1
            emit("clean", 0, clean, 0)
            emit("factual", 1, clean.replace(fact, d["wrong"], 1), 1)
            omitted = d["sents"][d["fact_sent"]]                 # drop the supporting sentence
            emit("omission", 1, omitted, 1)
            for sev in SEVERITIES:
                for a in range(ATTEMPTS):
                    t, ap = ortho(clean, lang, fact, sev, rng, vocab[lang]); emit("orthographic", sev, t, ap, a)
                    t, ap = word_order(d["sents"], d["fact_sent"], sev, rng); emit("word_order", sev, t, ap, a)
            if lang == "hi":
                for sev in (1, 3):
                    for a in range(ATTEMPTS):
                        t, ap = hi_agreement(clean, fact, sev, rng); emit("agreement", sev, t, ap, a)
    out.close()
    print(f"{n} attempts written to data/variant_attempts.jsonl")

# ---------------------------------------------------------------- select
def stage_select(no_labse=False):
    rows = [json.loads(l) for l in open("data/variant_attempts.jsonl", encoding="utf-8")]
    if no_labse:
        sims = [1.0] * len(rows)
    else:
        from sentence_transformers import SentenceTransformer
        import torch
        model = SentenceTransformer("sentence-transformers/LaBSE",
                                    device="cuda" if torch.cuda.is_available() else "cpu")
        uniq = sorted({r["clean"] for r in rows} | {r["text"] for r in rows})
        emb = model.encode(uniq, batch_size=128, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True)
        idx = {t: i for i, t in enumerate(uniq)}
        sims = [float(emb[idx[r["clean"]]] @ emb[idx[r["text"]]]) for r in rows]
    groups = defaultdict(list)
    for r, s in zip(rows, sims):
        r["labse"] = round(s, 4); groups[r["vid"]].append(r)
    final = []
    for vid, g in groups.items():
        best = max(g, key=lambda r: (r["applied"], r["labse"]))   # reach severity, then preserve meaning
        best["ned"] = round(levenshtein(best["clean"], best["text"]) / max(1, len(best["clean"])), 3)
        best["fact_kept"] = best["fact"] in best["text"]
        best["changed"] = best["text"] != best["clean"]
        final.append(best)
    final.sort(key=lambda r: (r["item_id"], LANGS.index(r["lang"]), r["type"], r["severity"]))
    with open("data/variants.jsonl", "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    agg = defaultdict(list)
    for r in final:
        agg[(r["lang"], r["type"], r["severity"])].append(r)
    with open("data/variants_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lang", "type", "severity", "n", "mean_applied", "pct_full", "mean_ned",
                    "pct_fact_kept", "pct_changed", "mean_labse", "min_labse"])
        for (l, t, s), g in sorted(agg.items()):
            n = len(g)
            w.writerow([l, t, s, n, round(sum(r["applied"] for r in g) / n, 2),
                        round(100 * sum(r["applied"] == r["requested"] for r in g) / n),
                        round(sum(r["ned"] for r in g) / n, 3),
                        round(100 * sum(r["fact_kept"] for r in g) / n),
                        round(100 * sum(r["changed"] for r in g) / n),
                        round(sum(r["labse"] for r in g) / n, 3), min(r["labse"] for r in g)])
    print(f"{len(final)} final variants written to data/variants.jsonl")
    print(open("data/variants_summary.csv", encoding="utf-8").read())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["vocab", "generate", "select"], required=True)
    ap.add_argument("--no-labse", action="store_true", help="skip LaBSE (testing only)")
    a = ap.parse_args()
    {"vocab": stage_vocab, "generate": stage_generate}.get(a.stage, lambda: stage_select(a.no_labse))()
