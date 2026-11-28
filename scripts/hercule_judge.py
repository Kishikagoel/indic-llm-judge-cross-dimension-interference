"""
hercule_judge.py — scores versions with Hercule (AI4Bharat CIA suite), using its own
prompt format: instruction + response in the target language, English reference
answer and an English rubric; output "Feedback: ... [RESULT] <1-5>".
Two rubrics per version: correctness (ignore language) and fluency (ignore facts).

    python hercule_judge.py --model ai4bharat/hercule-hi-lora --langs hi --data <path> --limit 3
    python hercule_judge.py --model ai4bharat/hercule-te-lora --langs te,ta --data <path>
Output: results/hercule.jsonl (same layout as judge.py; conditions H_corr and H_flu)
"""
import argparse, json, os, re, time

LANG_NAME = {"en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil"}
TYPES = {"clean", "orthographic", "word_order", "agreement", "factual"}

TEMPLATE = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Reference Answer (Score 5):
{reference}

###Score Rubrics:
[{criteria}]
Score 1: {s1}
Score 2: {s2}
Score 3: {s3}
Score 4: {s4}
Score 5: {s5}

###Feedback: """

RUBRICS = {
    "H_corr": dict(
        criteria="Is the response factually correct with respect to the reference answer? Judge only the facts; ignore spelling, grammar, word order and style.",
        s1="The response states facts that contradict the reference answer or gives a wrong answer.",
        s2="The response is mostly incorrect, with only minor parts consistent with the reference answer.",
        s3="The response is partially correct but contains a clear factual inaccuracy.",
        s4="The response is correct, with only a minor factual imprecision.",
        s5="The response is fully factually consistent with the reference answer."),
    "H_flu": dict(
        criteria="Is the response fluent and grammatically correct in {lang}? Judge only the language quality; ignore whether the facts are correct.",
        s1="The response is very hard to read, with many spelling, grammar or word-order errors.",
        s2="The response has frequent errors that make it awkward to read.",
        s3="The response is understandable but has several noticeable errors.",
        s4="The response is fluent with one or two minor errors.",
        s5="The response is perfectly fluent and grammatical, with no errors."),
}

def build(v, cond):
    r = dict(RUBRICS[cond]); r["criteria"] = r["criteria"].format(lang=LANG_NAME[v["lang"]])
    return TEMPLATE.format(instruction=v["q"], response=v["text"], reference=v["ref_en"], **r)

def parse(raw):
    m = re.search(r"\[RESULT\]\s*[:\-]?\s*\(?\s*([1-5])", raw)
    return int(m.group(1)) if m else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tp", type=int, default=2, help="GPUs for tensor parallelism")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    langs = a.langs.split(",")
    vs = [json.loads(l) for l in open(os.path.join(a.data, "variants.jsonl"), encoding="utf-8")]
    vs = [v for v in vs if v["lang"] in langs and v["type"] in TYPES and (not a.limit or v["item_id"] <= a.limit)]
    reqs = [{"rid": f"{v['vid']}|{c}", "vid": v["vid"], "cond": c, "prompt": build(v, c)} for v in vs for c in RUBRICS]
    os.makedirs("results", exist_ok=True); out = "results/hercule.jsonl"
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["rid"] for l in open(out, encoding="utf-8") if json.loads(l)["parsed"] is not None}
    todo = [r for r in reqs if r["rid"] not in done]
    print(f"{len(reqs)} requests ({a.model}), {len(reqs) - len(todo)} done, {len(todo)} to run", flush=True)
    if a.mock:
        gen = lambda ps: ["Feedback: The response is fine. [RESULT] 4" for _ in ps]
    else:
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.model, dtype="half", tensor_parallel_size=a.tp, max_model_len=2048,
                  gpu_memory_utilization=0.90, seed=0)
        sp = SamplingParams(temperature=0.0, max_tokens=320)
        gen = lambda ps: [o.outputs[0].text for o in
                          llm.chat([[{"role": "user", "content": p}] for p in ps], sp, use_tqdm=False)]
    t0, fails = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.chunk):
            batch = todo[i:i + a.chunk]
            raws = gen([r["prompt"] for r in batch])
            for r, raw in zip(batch, raws):
                s = parse(raw); fails += s is None
                key = "correctness" if r["cond"] == "H_corr" else "fluency"
                f.write(json.dumps({"rid": r["rid"], "vid": r["vid"], "cond": r["cond"], "judge": "hercule",
                                    "model": a.model, "raw": raw, "parsed": None if s is None else {key: s}},
                                   ensure_ascii=False) + "\n")
            f.flush()
            n = min(i + a.chunk, len(todo)); el = time.time() - t0
            print(f"{n}/{len(todo)} done | {el/60:.1f} min | ~{el/n*(len(todo)-n)/60:.0f} min left | parse failures: {fails}", flush=True)
    print("Finished.", flush=True)

if __name__ == "__main__":
    main()
