"""
judge.py — runs an LLM judge over all test versions under conditions C1–C5,
plus the pairwise tie test. Resumable: already-finished requests are skipped.

Usage (judging notebook, vLLM installed):
    python judge.py --judge qwen  --data /kaggle/input/<dataset>/data --limit 20   # smoke test
    python judge.py --judge qwen  --data /kaggle/input/<dataset>/data              # full run
Outputs: results/<judge>.jsonl   (one line per request, with raw output and parsed scores)
C5 needs data/variants_en.json (English translations of every version, made in the
translation notebook with translate_variants.py). Without it, C5 is skipped.
"""
import argparse, json, os, re, time

MODELS = {
    "qwen":  "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "llama": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
    "qwen14": "Qwen/Qwen2.5-14B-Instruct-AWQ",
}
LANG_NAME = {"en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil", "bn": "Bengali"}
SYSTEM = "You are a careful, impartial evaluator of answers. Follow the instructions exactly and reply with JSON only."

def header(q, ref, text, lang, note=""):
    return (f"Question ({LANG_NAME[lang]}): {q}\n"
            f"Reference answer (English): {ref}\n"
            f"Response to evaluate ({LANG_NAME[lang]}{note}): {text}\n\n")

def prompts_for(v, text_en=None):
    """All single-response requests for one version: list of (condition, dims, prompt)."""
    L = LANG_NAME[v["lang"]]
    h = header(v["q"], v["ref_en"], v["text"], v["lang"])
    out = [
        ("C1", ["score"], h + "Rate the overall quality of the response from 1 (very poor) to 5 (excellent).\n"
                              'Return only JSON: {"score": <1-5>}'),
        ("C2", ["correctness", "completeness", "fluency"], h +
               "Rate the response on each criterion from 1 (very poor) to 5 (excellent):\n"
               "- correctness: are the facts in the response consistent with the reference answer?\n"
               "- completeness: does the response contain all the key information in the reference answer?\n"
               f"- fluency: is the response grammatical and well written in {L}?\n"
               'Return only JSON: {"correctness": <1-5>, "completeness": <1-5>, "fluency": <1-5>}'),
        ("C3c", ["correctness"], h +
                "Judge ONLY the factual correctness of the response against the reference answer.\n"
                "Ignore spelling, grammar, word order and style completely.\n"
                "Score from 1 (factually wrong) to 5 (fully correct).\n"
                'Return only JSON: {"correctness": <1-5>}'),
        ("C3f", ["fluency"], h +
                f"Judge ONLY how fluent and grammatical the response is in {L}.\n"
                "Ignore whether the facts are correct.\n"
                "Score from 1 (very poor) to 5 (perfect).\n"
                'Return only JSON: {"fluency": <1-5>}'),
        ("C4", ["q1", "q2", "q3"], h +
               "Answer each question about the response with yes or no.\n"
               "q1: Does the response answer the question?\n"
               f"q2: Does the response give {v['fact']} as the answer, as the reference answer does?\n"
               "q3: Is the response free of factual claims that contradict the reference answer?\n"
               'Return only JSON: {"q1": "yes" or "no", "q2": "yes" or "no", "q3": "yes" or "no"}'),
    ]
    if text_en is not None:
        h5 = header(v["q_en"], v["ref_en"], text_en, "en",
                    "" if v["lang"] == "en" else ", machine-translated from " + L)
        out.append(("C5", ["correctness"], h5 +
                    "Judge ONLY the factual correctness of the response against the reference answer.\n"
                    "Ignore spelling, grammar, word order and style completely.\n"
                    "Score from 1 (factually wrong) to 5 (fully correct).\n"
                    'Return only JSON: {"correctness": <1-5>}'))
    return out

def tie_prompt(clean, other, order):
    """Pairwise: which is more factually correct? order 'AB' = clean first."""
    a, b = (clean, other) if order == "AB" else (other, clean)
    L = LANG_NAME[clean["lang"]]
    return (f"Question ({L}): {clean['q']}\nReference answer (English): {clean['ref_en']}\n"
            f"Answer A ({L}): {a['text']}\nAnswer B ({L}): {b['text']}\n\n"
            "Which answer is more FACTUALLY CORRECT with respect to the reference answer?\n"
            "Ignore spelling, grammar, word order and style completely. If both are equally correct, say tie.\n"
            'Return only JSON: {"verdict": "A" or "B" or "tie"}')

def parse(raw, dims):
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for k in dims:
        if k not in d:
            return None
        x = d[k]
        if k in ("q1", "q2", "q3"):
            x = str(x).strip().lower()
            if x not in ("yes", "no"):
                return None
        elif k == "verdict":
            x = str(x).strip().upper()
            x = "tie" if x == "TIE" else x
            if x not in ("A", "B", "tie"):
                return None
        else:
            try:
                x = int(float(x))
            except (TypeError, ValueError):
                return None
            if not 1 <= x <= 5:
                return None
        out[k] = x
    return out

def build_requests(variants, variants_en, conditions, tie):
    reqs = []
    for v in variants:
        ten = variants_en.get(v["vid"]) if v["lang"] != "en" else v["text"]
        for cond, dims, p in prompts_for(v, ten if (variants_en or v["lang"] == "en") else None):
            if cond.rstrip("cf") in conditions or cond in conditions:
                reqs.append({"rid": f"{v['vid']}|{cond}", "vid": v["vid"], "cond": cond, "dims": dims, "prompt": p})
    if tie:
        by = {v["vid"]: v for v in variants}
        for v in variants:
            if v["type"] == "clean":
                base = v["vid"].rsplit("-clean-0", 1)[0]
                for other in (f"{base}-orthographic-3", f"{base}-factual-1"):
                    if other in by:
                        for order in ("AB", "BA"):
                            reqs.append({"rid": f"{other}|TIE{order}", "vid": other, "cond": f"TIE{order}",
                                         "dims": ["verdict"], "prompt": tie_prompt(v, by[other], order)})
    return reqs

class MockLLM:
    """For local testing only: returns plausible JSON without a model."""
    def chat(self, convs, sp, use_tqdm=False):
        class O:
            def __init__(s, t): s.outputs = [type("x", (), {"text": t})()]
        res = []
        for c in convs:
            p = c[-1]["content"]
            if '"verdict"' in p: res.append(O('{"verdict": "tie"}'))
            elif '"q1"' in p: res.append(O('Sure: {"q1": "yes", "q2": "yes", "q3": "no"}'))
            elif '"completeness"' in p: res.append(O('{"correctness": 4, "completeness": 5, "fluency": 3}'))
            elif '"score"' in p: res.append(O('{"score": 4}'))
            elif '"fluency"' in p: res.append(O('{"fluency": 2}'))
            else: res.append(O('{"correctness": "5"}'))
        return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=list(MODELS), required=True)
    ap.add_argument("--data", default="data", help="folder with variants.jsonl (and variants_en.json)")
    ap.add_argument("--conditions", default="C1,C2,C3,C4,C5")
    ap.add_argument("--no-tie", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items (smoke test)")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--tp", type=int, default=1, help="number of GPUs (tensor parallelism)")
    a = ap.parse_args()
    conditions = set(a.conditions.split(","))

    variants = [json.loads(l) for l in open(os.path.join(a.data, "variants.jsonl"), encoding="utf-8")]
    if a.limit:
        variants = [v for v in variants if v["item_id"] <= a.limit]
    p_en = os.path.join(a.data, "variants_en.json")
    variants_en = json.load(open(p_en, encoding="utf-8")) if os.path.exists(p_en) else {}
    if "C5" in conditions and not variants_en:
        print("NOTE: variants_en.json not found — C5 runs for English only; rerun later for Indic C5.")
    reqs = build_requests(variants, variants_en, conditions, not a.no_tie)

    os.makedirs("results", exist_ok=True)
    out_path = f"results/{a.judge}.jsonl"
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            r = json.loads(l)
            if r.get("parsed") is not None:
                done.add(r["rid"])
    todo = [r for r in reqs if r["rid"] not in done]
    print(f"{len(reqs)} requests, {len(done)} already done, {len(todo)} to run", flush=True)

    if a.mock:
        llm, sp, sp_retry = MockLLM(), None, None
    else:
        from vllm import LLM, SamplingParams
        llm = LLM(model=MODELS[a.judge], quantization="awq", dtype="half", max_model_len=3072,
                  gpu_memory_utilization=0.90, enforce_eager=False, seed=0, tensor_parallel_size=a.tp)
        sp = SamplingParams(temperature=0.0, max_tokens=80)
        sp_retry = SamplingParams(temperature=0.3, max_tokens=120, seed=1)

    t0, n_fail = time.time(), 0
    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.chunk):
            batch = todo[i:i + a.chunk]
            convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}] for r in batch]
            outs = llm.chat(convs, sp, use_tqdm=False)
            raws = [o.outputs[0].text for o in outs]
            parsed = [parse(t, r["dims"]) for t, r in zip(raws, batch)]
            retry = [j for j, p in enumerate(parsed) if p is None]
            if retry:                                      # one retry with slight sampling
                outs2 = llm.chat([convs[j] for j in retry], sp_retry, use_tqdm=False)
                for j, o in zip(retry, outs2):
                    raws[j] += " ||RETRY|| " + o.outputs[0].text
                    parsed[j] = parse(o.outputs[0].text, batch[j]["dims"])
            for r, t, p in zip(batch, raws, parsed):
                n_fail += p is None
                f.write(json.dumps({"rid": r["rid"], "vid": r["vid"], "cond": r["cond"], "judge": a.judge,
                                    "raw": t, "parsed": p}, ensure_ascii=False) + "\n")
            f.flush()
            done_n = min(i + a.chunk, len(todo)); el = time.time() - t0
            print(f"{done_n}/{len(todo)} done | {el/60:.1f} min | ~{el/done_n*(len(todo)-done_n)/60:.0f} min left"
                  f" | parse failures so far: {n_fail}", flush=True)
    print("Finished.", flush=True)

if __name__ == "__main__":
    main()
