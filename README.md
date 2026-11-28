# Measuring Cross-Dimension Interference in LLM-as-a-Judge Evaluation of Indic Languages

B.Tech capstone project, Department of Computer Science and Engineering, Shiv Nadar University (2026).
Student: Kishika Goel · Supervisor: Dr. Pooja Singh

LLM judges usually score several dimensions of an answer, such as factual **correctness** and **fluency**.
This project measures whether an error in one dimension changes the score a judge gives for another
(*cross-dimension interference*), with a focus on Hindi, Telugu and Tamil (English as a control).

## Main findings
- **English:** language errors leak into correctness scores, increasingly with severity. Decomposed scoring
  (correctness and fluency asked separately) reduces leakage most consistently across judges.
- **Hindi, Telugu, Tamil:** correctness leakage is close to zero, but so is the judges' *fluency sensitivity*:
  the judges largely do not perceive the language errors. Zero leakage here reflects blindness, not fairness.
  This holds for Qwen2.5-7B, Llama-3.1-8B and the Indic-specialised evaluator Hercule.
- **Interference runs both ways:** factual errors lower fluency scores, even when the judge is told to ignore facts.
- **Judge size:** Qwen2.5-14B perceives some Indic errors (mainly word order) but far less than in English, and
  those errors then start to leak under holistic scoring. In English it leaks more than the 7B model unless
  correctness is scored separately.

See `analysis/report.txt` for the key tables and the project report for full details.

## Repository structure
```
data/variants.jsonl        7,600 test versions (200 items x 4 languages x error types), with clean answers,
                           English references, fact spans and generation metadata
results/*.jsonl            raw judge outputs: qwen (Qwen2.5-7B), llama (Llama-3.1-8B), qwen14 (Qwen2.5-14B),
                           hercule (Hercule, Hindi/Telugu/Tamil); one line per judgment
analysis/                  all metrics (summary.csv, drops.csv with CIs and Holm-adjusted p-values,
                           indic_penalty.csv, tie_test.csv, parse_failures.csv), figures and report.txt
scripts/                   full pipeline (below)
pilot/                     mid-term pilot of the error-generation module
```

## Pipeline and how to reproduce
All steps were run on free NVIDIA T4 GPUs (Kaggle, Google Colab). Run every command from the repository root.

| Step | Script | Environment | What it does |
|---|---|---|---|
| 1 | `scripts/build_dataset.py --stage select` | translate | 400 SQuAD v1.1 questions with numeric answers; two-sentence reference answers |
| 2 | `scripts/build_dataset.py --stage translate --langs hi,te,ta` | translate (GPU) | IndicTrans2 En→Hi/Te/Ta, sentence by sentence |
| 3 | `scripts/build_dataset.py --stage backtranslate` then `--stage merge` | translate (GPU) | round-trip chrF quality ranking; keeps the 200 best items |
| 4 | `scripts/generate_variants.py --stage vocab / generate / select` | translate | word lists for the dictionary filter; 7,600 versions; LaBSE-based selection |
| 5 | `scripts/translate_variants.py` then `--merge` | translate (GPU) | English translations of all Indic versions (condition C5) |
| 6 | `scripts/judge.py --judge qwen` (also `llama`, `qwen14 --tp 2`) | judge (GPU) | five evaluation conditions C1–C5 plus the pairwise tie test; resumable |
| 7 | `scripts/hercule_judge.py --model ai4bharat/hercule-hi-lora --langs hi --tp 2` (and `hercule-te-lora --langs te,ta`) | judge (2 GPUs) | Hercule correctness and fluency rubrics |
| 8 | `scripts/analyze.py` | any (CPU) | all metrics, statistics and figures into `analysis/` |
| 9 | `scripts/make_sheets.py`, `scripts/analyze_humans.py` | any (CPU) | blind native-speaker sheets and their analysis |

To reproduce the analysis from the included results only (no GPU needed):
```
pip install numpy scipy matplotlib
python scripts/analyze.py
```
The bootstrap uses a fixed seed, so `analysis/` is reproduced exactly.

**Two environments are needed** because IndicTrans2 and vLLM require different `transformers` versions:
`requirements-translate.txt` (steps 1–5) and `requirements-judge.txt` (steps 6–7).
`scripts/backup.py` optionally copies results to a private Hugging Face dataset every 15 minutes, which
protects long runs on free GPU sessions.

## Evaluation conditions
| ID | Condition | Description |
|---|---|---|
| C1 | Holistic | one overall 1–5 score |
| C2 | Joint | correctness, completeness and fluency in one prompt |
| C3 | Decomposed | separate correctness (ignore language) and fluency (ignore facts) calls |
| C4 | Checklist | three yes/no questions; score = 1 + 4 x share of "yes" |
| C5 | Translate-then-judge | IndicTrans2 to English, then C3-style correctness |

## Data and model licences
The test data is derived from SQuAD v1.1 (Rajpurkar et al., 2016; CC BY-SA 4.0), so `data/` is shared under
CC BY-SA 4.0. Translation: IndicTrans2 (AI4Bharat). Judges: Qwen2.5-7B/14B-Instruct-AWQ (Qwen),
Llama-3.1-8B-Instruct (Meta, AWQ quantisation by hugging-quants; Llama 3.1 Community Licence),
Hercule (AI4Bharat). Similarity: LaBSE. Answer keys for the blind human-rating sheets are not included.
