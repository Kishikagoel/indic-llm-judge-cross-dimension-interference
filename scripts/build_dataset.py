"""
build_dataset.py — builds the parallel QA dataset for the fluency-leakage study.

Stage 1 (select, CPU):  picks English factual questions from SQuAD v1.1 whose
                        answer is a whole number or year, builds a two-sentence
                        reference answer, marks the number as the fact word and
                        creates a believable wrong number.
Stage 2 (translate, GPU) + stage 3 (merge, CPU): translates questions and answers into Hindi, Telugu
                        and Tamil with IndicTrans2 (sentence by sentence) and
                        keeps only items where the fact number survives
                        translation exactly once in every language.

Usage on Kaggle (GPU on, Internet on):
    python build_dataset.py --stage select
    CUDA_VISIBLE_DEVICES=0 python build_dataset.py --stage translate --langs hi,ta &
    CUDA_VISIBLE_DEVICES=1 python build_dataset.py --stage translate --langs te &
    CUDA_VISIBLE_DEVICES=0 python build_dataset.py --stage backtranslate --langs hi,ta &
    CUDA_VISIBLE_DEVICES=1 python build_dataset.py --stage backtranslate --langs te &
    python build_dataset.py --stage merge          (after all finish; ranks by round-trip chrF)
Outputs:
    data/candidates_en.json   (stage 1)
    data/items_full.json      (stage 2, final dataset)
    data/build_report.txt     (counts for the report)
"""
import argparse, json, os, random, re

SEED = 42
N_CANDIDATES = 400        # selected in stage 1
N_FINAL = 200             # kept after translation
LANGS = {"hi": "hin_Deva", "te": "tel_Telu", "ta": "tam_Taml"}   # add "bn": "ben_Beng" later
CURRENT_YEAR = 2026
os.makedirs("data", exist_ok=True)

# ---------------------------------------------------------------- stage 1
NUM_RE = re.compile(r"^\d{1,3}(,\d{3})+$|^\d+$")        # 1947, 12, 1,500 (no decimals)

def parse_int(s):
    return int(s.replace(",", ""))

def fmt_like(value, original):
    return f"{value:,}" if "," in original else str(value)

def occurs(num_str, text):
    """Positions where num_str appears as a whole number (not inside a longer number)."""
    pat = re.compile(r"(?<![\d,.])" + re.escape(num_str) + r"(?![\d]|,\d)")
    return [m.start() for m in pat.finditer(text)]

def wrong_number(orig, rng):
    """A believable but different number in the same format."""
    v = parse_int(orig)
    if 1000 <= v <= CURRENT_YEAR and "," not in orig:          # a year
        for _ in range(50):
            w = v + rng.choice([-1, 1]) * rng.randint(5, 40)
            if 1000 <= w <= CURRENT_YEAR and w != v:
                return str(w)
    if v <= 20:                                                 # a small count
        cands = [x for x in range(max(1, v - 3), v + 4) if x != v]
        return str(rng.choice(cands))
    zeros = len(str(v)) - len(str(v).rstrip("0"))                # keep round numbers round
    step = 10 ** min(zeros, len(str(v)) - 1)
    for _ in range(50):                                          # any other number
        w = int(round(v * rng.uniform(0.6, 1.5) / step)) * step
        if w != v and len(str(w)) == len(str(v)):
            return fmt_like(w, orig)
    return fmt_like(v + 1, orig)

def split_sentences(text):
    try:
        import nltk
        try:
            return nltk.sent_tokenize(text)
        except LookupError:
            nltk.download("punkt", quiet=True); nltk.download("punkt_tab", quiet=True)
            return nltk.sent_tokenize(text)
    except ImportError:
        return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s]

def build_answer(context, ans_start, ans_text):
    """Sentence containing the answer plus one neighbouring sentence."""
    sents, pos, spans = split_sentences(context), 0, []
    for s in sents:
        i = context.find(s, pos); spans.append((i, i + len(s))); pos = i + len(s)
    k = next((j for j, (a, b) in enumerate(spans) if a <= ans_start < b), None)
    if k is None or ans_text not in sents[k]:
        return None
    if k + 1 < len(sents):
        chosen = [sents[k], sents[k + 1]]
    elif k > 0:
        chosen = [sents[k - 1], sents[k]]
    else:
        return None
    return chosen

def select_candidates(rows, rng):
    seen_ctx, per_title, out = set(), {}, []
    rows = list(rows); rng.shuffle(rows)
    for r in rows:
        ans = r["answers"]["text"][0].strip()
        start = r["answers"]["answer_start"][0]
        if not NUM_RE.match(ans) or r["context"] in seen_ctx:
            continue
        if per_title.get(r["title"], 0) >= 3:                   # diversity across articles
            continue
        sents = build_answer(r["context"], start, ans)
        if not sents:
            continue
        text = " ".join(sents)
        n_words = len(text.split())
        if not (25 <= n_words <= 80):
            continue
        if len(occurs(ans, text)) != 1:                         # fact must appear exactly once
            continue
        if not all(len(s.split()) <= 60 for s in sents):        # keep sentences translatable
            continue
        wrong = wrong_number(ans, rng)
        if occurs(wrong, text):
            continue
        fact_sent = 0 if ans in sents[0] else 1
        out.append({"id": len(out) + 1, "squad_id": r["id"], "title": r["title"],
                    "en": {"q": r["question"].strip(), "sents": sents, "text": text,
                           "fact": ans, "wrong": wrong, "fact_sent": fact_sent}})
        seen_ctx.add(r["context"]); per_title[r["title"]] = per_title.get(r["title"], 0) + 1
        if len(out) == N_CANDIDATES:
            break
    return out

def stage_select():
    from datasets import load_dataset
    rng = random.Random(SEED)
    from datasets import concatenate_datasets
    ds = concatenate_datasets([load_dataset("rajpurkar/squad", split=s) for s in ("validation", "train")])
    cands = select_candidates(ds, rng)
    json.dump(cands, open("data/candidates_en.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Selected {len(cands)} candidates from {len(ds)} SQuAD questions")

# ---------------------------------------------------------------- stage 2
def load_translator(name="ai4bharat/indictrans2-en-indic-1B"):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    try:
        from IndicTransToolkit.processor import IndicProcessor
    except ImportError:
        from IndicTransToolkit import IndicProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        name, trust_remote_code=True,
        torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    return tok, model, IndicProcessor(inference=True), dev

def translate(sents, tgt, tok, model, ip, dev, bs=24, src="eng_Latn"):
    import torch
    out = []
    for i in range(0, len(sents), bs):
        batch = ip.preprocess_batch(sents[i:i + bs], src_lang=src, tgt_lang=tgt)
        enc = tok(batch, truncation=True, padding="longest", return_tensors="pt",
                  return_attention_mask=True).to(dev)
        with torch.no_grad():
            try:
                gen = model.generate(**enc, use_cache=True, min_length=0, max_length=256,
                                     num_beams=5, num_return_sequences=1)
            except Exception:       # some transformers versions break the cache path
                gen = model.generate(**enc, use_cache=False, min_length=0, max_length=256,
                                     num_beams=5, num_return_sequences=1)
        dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        out += ip.postprocess_batch(dec, lang=tgt)
        print(f"  {tgt}: {min(i + bs, len(sents))}/{len(sents)}", flush=True)
    return out

def stage_translate(langs):
    """Translate candidates into the given languages; saves one file per language."""
    cands = json.load(open("data/candidates_en.json", encoding="utf-8"))
    tok, model, ip, dev = load_translator()
    segs = []                       # question + each answer sentence, per candidate
    for c in cands:
        segs.append(c["en"]["q"]); segs += c["en"]["sents"]
    for lang in langs:
        tr = translate(segs, LANGS[lang], tok, model, ip, dev)
        json.dump(tr, open(f"data/tr_{lang}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"Saved data/tr_{lang}.json", flush=True)

def stage_backtranslate(langs):
    """Round-trip check: translate each language back into English."""
    tok, model, ip, dev = load_translator("ai4bharat/indictrans2-indic-en-1B")
    for lang in langs:
        tr = json.load(open(f"data/tr_{lang}.json", encoding="utf-8"))
        bt = translate(tr, "eng_Latn", tok, model, ip, dev, src=LANGS[lang])
        json.dump(bt, open(f"data/bt_{lang}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"Saved data/bt_{lang}.json", flush=True)

def chrf(hyp, ref):
    from sacrebleu.metrics import CHRF
    return CHRF().sentence_score(hyp, [ref]).score

def stage_merge():
    """Combine per-language translations; keep items whose fact survives in every language."""
    cands = json.load(open("data/candidates_en.json", encoding="utf-8"))
    report = [f"Candidates: {len(cands)}"]
    for lang in LANGS:
        tr, k = json.load(open(f"data/tr_{lang}.json", encoding="utf-8")), 0
        for c in cands:
            n = len(c["en"]["sents"])
            q, sents = tr[k], tr[k + 1:k + 1 + n]; k += 1 + n
            text, fact = " ".join(sents), c["en"]["fact"]
            ok = len(occurs(fact, text)) == 1 and fact in sents[c["en"]["fact_sent"]]
            c[lang] = {"q": q, "sents": sents, "text": text, "fact": fact,
                       "wrong": c["en"]["wrong"], "fact_sent": c["en"]["fact_sent"], "fact_ok": ok}
        assert k == len(tr), f"{lang}: translation count mismatch"
        n_ok = sum(c[lang]["fact_ok"] for c in cands)
        report.append(f"{lang}: fact number preserved exactly once in {n_ok}/{len(cands)}")
    ok_all = [c for c in cands if all(c[l]["fact_ok"] for l in LANGS)]
    report.append(f"Fact preserved in all languages: {len(ok_all)}")
    if all(os.path.exists(f"data/bt_{l}.json") for l in LANGS):
        # round-trip quality: chrF between back-translation and original English
        for lang in LANGS:
            bt, k = json.load(open(f"data/bt_{lang}.json", encoding="utf-8")), 0
            for c in cands:
                n = len(c["en"]["sents"])
                back = " ".join([bt[k]] + bt[k + 1:k + 1 + n]); k += 1 + n
                c[lang]["backtrans"] = " ".join(bt[k - n:k])
                c[lang]["chrf"] = round(chrf(back, c["en"]["q"] + " " + c["en"]["text"]), 1)
        for c in ok_all:
            c["min_chrf"] = min(c[l]["chrf"] for l in LANGS)
        ok_all.sort(key=lambda c: -c["min_chrf"])
        keep = ok_all[:N_FINAL]
        if keep:
            import statistics as st
            report.append(f"Round-trip chrF of kept items (worst language): min {keep[-1]['min_chrf']}, "
                          f"median {st.median(c['min_chrf'] for c in keep)}")
            for lang in LANGS:
                report.append(f"  {lang}: mean chrF {st.mean(c[lang]['chrf'] for c in keep):.1f}")
            dropped = ok_all[N_FINAL:]
            if dropped:
                report.append(f"Dropped for low round-trip quality: {len(dropped)} "
                              f"(worst-language chrF {dropped[-1]['min_chrf']}–{dropped[0]['min_chrf']})")
    else:
        report.append("No back-translations found: keeping the first items (no quality ranking)")
        keep = ok_all[:N_FINAL]
    for i, c in enumerate(keep, 1):
        c["id"] = i
    report.append(f"Kept (all languages ok): {len(keep)} (target {N_FINAL})")
    json.dump(keep, open("data/items_full.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open("data/build_report.txt", "w").write("\n".join(report) + "\n")
    print("\n".join(report))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select", "translate", "backtranslate", "merge"], required=True)
    ap.add_argument("--langs", default=",".join(LANGS), help="e.g. hi,ta")
    a = ap.parse_args()
    if a.stage == "select":
        stage_select()
    elif a.stage == "translate":
        stage_translate([l.strip() for l in a.langs.split(",") if l.strip()])
    elif a.stage == "backtranslate":
        stage_backtranslate([l.strip() for l in a.langs.split(",") if l.strip()])
    else:
        stage_merge()
