"""
translate_variants.py — English translations of every Hindi/Telugu/Tamil test version,
used by condition C5 (translate-then-judge). Runs in the translation notebook.

    CUDA_VISIBLE_DEVICES=0 python translate_variants.py --langs hi,ta &
    CUDA_VISIBLE_DEVICES=1 python translate_variants.py --langs te &
    python translate_variants.py --merge            (after both finish)
Output: data/variants_en.json  {vid: English translation}
"""
import argparse, json, re
from build_dataset import load_translator, translate, LANGS

SPLIT = re.compile(r"(?<=[।.!?])\s+")

def split(text):
    return [s for s in SPLIT.split(text.strip()) if s]

def run(langs, translate_fn=None):
    rows = [json.loads(l) for l in open("data/variants.jsonl", encoding="utf-8")]
    if translate_fn is None:
        tok, model, ip, dev = load_translator("ai4bharat/indictrans2-indic-en-1B")
        translate_fn = lambda segs, src: translate(segs, "eng_Latn", tok, model, ip, dev, src=src)
    for lang in langs:
        rs = [r for r in rows if r["lang"] == lang]
        texts = sorted({r["text"] for r in rs})                 # identical texts translated once
        parts = [split(t) for t in texts]
        segs = [s for p in parts for s in p]
        tr = translate_fn(segs, LANGS[lang])
        k, t2e = 0, {}
        for t, p in zip(texts, parts):
            t2e[t] = " ".join(tr[k:k + len(p)]); k += len(p)
        out = {r["vid"]: t2e[r["text"]] for r in rs}
        json.dump(out, open(f"data/variants_en_{lang}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"Saved data/variants_en_{lang}.json ({len(out)} versions, {len(segs)} sentences)", flush=True)

def merge():
    out = {}
    for lang in LANGS:
        out.update(json.load(open(f"data/variants_en_{lang}.json", encoding="utf-8")))
    json.dump(out, open("data/variants_en.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"Saved data/variants_en.json ({len(out)} versions)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge() if a.merge else run([l for l in a.langs.split(",") if l])
