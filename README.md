# QuestionForge (Keras): multilingual automatic question generation

**NLP Final Project 05: Automatic Question Generation** (Very Advanced, +5), ESIB / USJ
Jovani Bou Khalil · Ziad Boutros · Ralph Alpha · Matteo Luca Homsy

> Generate factual questions from educational passages using a pretrained sequence-to-sequence model and assess relevance and answerability.

Paste a passage in **English, French or Arabic**. The language is detected automatically. For each informative sentence, a LoRA-tuned **T5Gemma 2** writes a question *and* its answer, and an **XLM-RoBERTa answerability checker** scores whether the passage really answers it. Everything is written in **Keras 3 + KerasHub**.

```
passage ──► language detection ──► sentence selection ──► <hl> sentence <hl> + context window
        ──► T5Gemma 2 (270M+270M, LoRA)  ──►  "answer <sep> question"
        ──► XLM-R checker: P(answerable)  ──►  keep / re-rank / export (worksheet, answer key, CSV)
```

**Try it:** https://jovanibk-questionforge.hf.space (website, no account needed). It runs **version 2**, trained on more data.

> **Two versions.** *Version 1* is the submitted project: the main notebook, the slides, the human evaluation and every section below that does not say otherwise. *Version 2* keeps the same models and sizes and changes only the training data and the answer check. Its results, better and worse, are in [Version 2](#version-2-more-balanced-training-data).

## Main notebook
[`notebooks/QuestionForge_Keras.ipynb`](notebooks/QuestionForge_Keras.ipynb) is the runnable, commented deliverable. It covers data, EDA, both baselines, the checker, three generator configurations, test evaluation, the answerability analysis, error analysis and the demo path. Every cell shows its output: `python tools/run_notebook_cpu.py` executed the whole notebook on a laptop CPU (~10 min), reusing the trained adapters and checker in `artifacts/` and the saved predictions of our Colab T4 run (`REUSE_PREDICTIONS`, so the 638 × 6 test questions are not generated again; set it to `False` to recompute everything). Its first section, *Results of our full run (saved outputs)*, gathers the main tables and figures in one place. The notebook is generated from [`tools/build_notebook.py`](tools/build_notebook.py).

| Folder | Content |
|---|---|
| `src/qforge/config.py` | every hyperparameter, path and the seed (42) |
| `src/qforge/data.py` | download, cleaning, **article-level split** (leakage check), example building, answerability pairs |
| `src/qforge/text_utils.py` | sentence splitting, `<hl>` input format, output parsing, language detection |
| `src/qforge/baselines.py` | WH-template baseline · BiLSTM encoder–decoder with Luong attention (Keras) |
| `src/qforge/generator.py` | T5Gemma 2 text-only rebuild, LoRA training, greedy / sample-and-rerank decoding |
| `src/qforge/answerability.py` | XLM-R (LoRA) pair classifier |
| `src/qforge/metrics.py` | BLEU, chrF++, ROUGE-L (multi-reference, Unicode-safe), relevance, grounding, leakage, ECE, bootstrap CI |
| `src/qforge/evaluate.py` | identical evaluation harness for every system |
| `src/qforge/study.py` | study mode: sentence selection (chapter key terms), question filters, de-duplication |
| `src/qforge/answer_check.py` | answer check: XLM-R (LoRA) extractive reader; drops a question whose passage answers it with something else |
| `src/qforge/examples.py` | the example chapters shown by the app and the Colab demo |
| `src/qforge/data_v2.py`, `src/qforge/answer_match.py`, `scripts/improve.py` | version 2: balanced data, comparison of answers, experiments and the rules fixed before training |
| `web/` | the website (`python web/server.py`) and its deployment files; runs version 2 |
| `app.py` | Streamlit demo (CPU): upload a chapter (PDF / DOCX / TXT), get flash cards + answer key |
| `scripts/evaluate_cpu.py` | CPU-only re-evaluation of a seeded subset |
| `scripts/reevaluate_cpu.py` | full CPU re-evaluation with the `<eos>` fix (writes the final `results/`) |
| `scripts/evaluate_study_filter.py`, `scripts/human_eval.py`, `scripts/human_eval_vs_filter.py` | filter analysis, human-rating sheets and their summary |
| `scripts/train_answer_head.py`, `scripts/evaluate_answer_check.py`, `scripts/answer_ablation.py` | answer-check reader: training, evaluation, and the failed first idea |
| `tests/` | smoke tests (tiny random models, no gated download) |
| `artifacts/` | small LoRA adapters + checker head (a few MB; no full model weights) |
| `results/`, `figures/` | metric tables, predictions and plots used in the slides; version 2 is in `results/v2/` |
| `slides/QuestionForge_presentation.html` | **the presentation** (11 slides, ~5 min, open in Chrome or Edge; F fullscreen, T timer). `slides/QuestionForge_slides.pptx` is a PowerPoint backup |

## Data
| Lang | Dataset | URL | Records (raw → clean) | Train / val / test used | License |
|---|---|---|---|---|---|
| EN | SQuAD v1.1 | https://huggingface.co/datasets/rajpurkar/squad | 98,169 → 97,123 | 2,500 q. / 300 groups / 300 groups | CC BY-SA 4.0 |
| FR | PIAF v1.1 | https://huggingface.co/datasets/AgentPublic/piaf | 3,835 → 3,719 | 2,500 q. / 262 / 240 groups | MIT |
| AR | ARCD | https://huggingface.co/datasets/hsseinmz/arcd | 1,395 → 1,386 | 1,092 q. / 79 / 98 groups | MIT |

*Groups* = distinct highlighted sentences. All gold questions about a sentence are its references. The split is by **article title** (80/10/10), so no paragraph and no article is shared between partitions; `data.check_no_leakage()` asserts it. The parquet files are downloaded automatically from the Hugging Face Hub (`data.download_raw()`), and the splits are rebuilt deterministically (seed 42).

## Models and experiments
| System | Description |
|---|---|
| Template | rule-based WH rewrite of the highlighted sentence (no learning) |
| BiLSTM + attention | Keras encoder–decoder trained from scratch (30k-word vocabulary, 256 units) |
| T5Gemma 2 `multi_r8` | LoRA rank 8, EN+FR+AR |
| T5Gemma 2 `multi_r4` | LoRA rank 4, EN+FR+AR (**selected on validation**) |
| T5Gemma 2 `en_r8` | variation: English-only training (zero-shot FR/AR transfer), same number of steps |
| `…_sample4_rerank` | decoding variation: 4 nucleus samples re-ranked by the checker vs. greedy |

The configuration is selected on validation ROUGE-L, and the test set is used once. Differences are reported with paired paragraph-bootstrap 95 % intervals.

## Results
Test set: 638 sentence groups (EN 300, FR 240, AR 98), used once. `multi_r4` was selected on validation ROUGE-L (0.327 vs 0.319 for `multi_r8`).

| System | BLEU | chrF++ | ROUGE-L [95 % CI] | answerable | grounded | well-formed | answer leak |
|---|---|---|---|---|---|---|---|
| Template | 5.5 | 32.0 | 0.228 [0.215, 0.240] | 1.000* | 1.000 | 0.630 | 0.027 |
| BiLSTM + attention | 0.0 | 5.9 | 0.044 [0.040, 0.048] | 0.843 | 0.002 | 0.157 | 0.002 |
| T5Gemma 2 `multi_r8` | 13.6 | 30.6 | 0.315 [0.298, 0.333] | 0.983 | 0.958 | 0.994 | 0.050 |
| **T5Gemma 2 `multi_r4` (selected)** | 13.2 | 30.8 | **0.314 [0.297, 0.333]** | 0.973 | 0.950 | 0.992 | 0.060 |
| T5Gemma 2 `en_r8` | 11.6 | 31.3 | 0.284 [0.265, 0.304] | 0.970 | 0.953 | 0.940 | 0.125 |
| `multi_r4` sample-4 + rerank | 11.2 | 29.4 | 0.280 [0.263, 0.297] | 0.995 | 0.987 | 1.000 | 0.052 |

\* the template copies the sentence, so the passage always "answers" it, but 37 % of its outputs are not well-formed questions.

* **vs template:** +0.087 ROUGE-L, paired bootstrap 95 % CI [0.071, 0.103]. **vs English-only:** Arabic 0.273 vs 0.174, French 0.247 vs 0.181 (`results/test_metrics.csv`).
* **Re-ranking** makes questions more answerable (0.995) and always well-formed, but further from the human wording (−0.035 ROUGE-L, CI [−0.049, −0.020]).
* **BiLSTM** collapses to repeated tokens with 2.5k–7.5k training questions per language: a from-scratch model needs far more data, which is why a pretrained seq2seq model is used.
* **Checker** (XLM-R LoRA, 2,042 test pairs): accuracy 0.924, macro-F1 0.924, AUROC 0.978, ECE 0.015.
* **Bug found and fixed:** at generation time KerasHub did not append `<eos>` to the encoder input as in training, which gave 74 % empty answers. `generator.match_training_encoder` fixes it (now 0.3 %); the numbers before the fix are kept in `results/v2_before_eos_fix/`.

### How much does it copy the sentence?
| | new content words (not in the sentence) | longest run copied word for word | question length |
|---|---|---|---|
| Template | 0.5 % | 23.8 words | 30.2 words |
| T5Gemma 2 `multi_r4` | 31 % | 3.8 words | 9.1 words |
| Human questions (references) | 53 % | 2.3 words | 9.5 words |

The model writes short questions like the annotators and does not copy the sentence like the template, but it rephrases less than humans (`results/copying.csv`).

### Study-mode filter (what the demo shows)
Uploaded PDFs and Word files are first cleaned (`study.text_from_pages`: page numbers, letter-spaced banners, repeated headers and footers, headings and table rows are removed, bullets become sentences). The demo then keeps a question only if its answer is in its own sentence, it does not give its answer away, it is specific (no "this structure" without context), the answer has the right type (a number for "how many", a date for "when"), and the checker accepts it (`src/qforge/study.py`). On the test set it keeps 65 % of questions:

| | share | ROUGE-L | grounded | answer leak |
|---|---|---|---|---|
| kept | 0.65 | **0.352** | 1.000 | 0.000 |
| dropped | 0.35 | 0.243 | 0.855 | 0.172 |

Gain +0.109 ROUGE-L, 95 % CI [0.076, 0.142] (`results/study_filter.json`).

Study mode also prefers sentences and answers built on the chapter's **key terms** (words repeated across several sentences) over one-off details.

### Answer check (does the passage give the answer we show?)
The raters' main complaint about the model was not wording but **wrong answers**, e.g. *"What is the main protocol on the Internet?"* shown with *"routing packets between different networks"* while the sentence says *IP*. The checker cannot see this: it judges whether the passage is about the question, not where the answer is. Deleting the answer from the passage barely changes its score (AUROC 0.47, `scripts/answer_ablation.py`).

So a second XLM-R base was fine-tuned with LoRA (r16) as an **extractive reader** on the training questions (5,699, EN/FR/AR, 3-sentence windows: the answer's sentence and its neighbours; study mode gives it the generator's longer window, up to about 900 characters; 2 epochs, 84 min on CPU; `scripts/train_answer_head.py`). Study mode drops a question when the reader confidently (P(span) ≥ 0.4, chosen on validation) finds an answer that shares no word with the shown one: round-trip consistency (Alberti et al., 2019). A frozen-encoder head was tried first and read too poorly (F1 0.28).

| Test (gold questions) | EN | FR | AR | all |
|---|---|---|---|---|
| reader exact match / F1 | 0.55 / 0.74 | 0.31 / 0.51 | 0.29 / 0.58 | 0.42 / 0.63 |
| right answers wrongly rejected | 2.8 % | 4.7 % | 1.9 % | 3.4 % |
| wrong answers caught (another span of the sentence) | 59 % | 31 % | 19 % | 42 % |

On the model's own test questions it removes 4.1 % of those the filter kept; their answers match the human answers less (answer F1 0.38 vs 0.50). In the human ratings it flags 2 of 40 model questions: the *"main protocol" → "routing packets"* one (relevance 2.0, answerable 2.0; the reader reads *IP*) and one good question (a false alarm); none in round 1 (`results/answer_check.json`, `results/answer_check_eval.json`). It is conservative by design: it misses more than half of the wrong answers in French and Arabic, where it reads less well.

### Human evaluation
60 blinded items (10 passages per language × template / model), rated 1–3 by three team members; items 1–30 by one rater, items 31–60 by two (`scripts/human_eval.py`).

| | fluency | relevance | answerable |
|---|---|---|---|
| Template | 1.43 | 2.02 | 2.32 |
| Model (raw greedy) | **2.70** | **2.42** | 2.43 |
| Model, kept by the study filter (23 of 30) | **2.76** | **2.59** | **2.59** |
| Model, dropped by the filter (7 of 30) | 2.50 | 1.86 | 1.93 |

Model vs template: Mann-Whitney p < 0.001 (fluency), 0.004 (relevance), 0.40 (answerable). Kept vs dropped: p = 0.018 (relevance), 0.019 (answerable), so the automatic filter removes the questions humans dislike (`results/human_eval_vs_filter.json`). Inter-rater agreement (quadratic Cohen's kappa, 30 shared items): fluency 0.55, relevance 0.20, answerable 0.25; this is a small, low-agreement study and is reported as such.

**Round 2: AI / NLP / networking passages (computer-engineering content).** 20 blinded items (10 passages, mostly English, template vs model), rated 1–5 by two team members (`results/human_eval_ce/`, `python scripts/human_eval.py summarize_ce`).

| | fluency | relevance | answerable |
|---|---|---|---|
| Template | 2.50 | 3.15 | 3.55 |
| Model (raw greedy) | **4.45** | **3.65** | **3.80** |

Model vs template: Mann-Whitney p = 0.002 (fluency), 0.20 (relevance), 0.69 (answerable). Kappa: fluency 0.79, relevance 0.19, answerable 0.52. Both raters agree that the model's questions read well; its weak cases are wrong answer types, e.g. *"What is the main protocol on the Internet?"* with answer *"routing packets…"* (the right answer, IP, is in the sentence), and one French item that the leak rule added after the sheets were made now rejects.

## Version 2: more, balanced training data
Same models, same sizes, same LoRA ranks. Two questions: does the generator improve with about four times more training questions, and can the answer check catch more wrong answers in French and Arabic? The selection rules were written before training (top of `scripts/improve.py`), every choice was made on validation, and the test set was run **once**, after the final version was fixed.

**Data.** 8,000 questions per language (24,000) instead of 2,500 / 2,500 / 1,092. The validation and test sets are unchanged. A new question is dropped if its article shares a title, or 8 words in a row, with a validation or test article (1,039 French and 126 Arabic questions dropped). Counts and fingerprints: `data/v2_manifest.json`.

| Lang | Sources of the 8,000 questions | License of the added data |
|---|---|---|
| EN | SQuAD v1.1 (more of our training articles) | CC BY-SA 4.0 |
| FR | PIAF v1.1 (2,895) + [PIAF v1.2](https://static.data.gouv.fr/resources/piaf-le-dataset-francophone-de-questions-reponses/20210323-174441/piaf-v1.2.json) (5,105) | v1.1 is MIT; **the v1.2 download page states no license** |
| AR | ARCD (1,092) + [TyDi QA](https://huggingface.co/datasets/google-research-datasets/tydiqa), Arabic gold passages (6,908) | Apache 2.0 |

### Generator (test set, 638 sentence groups)
| | Version 1 `multi_r4` | Version 2 `v2_8000_r4` | Paired difference [95 % CI] |
|---|---|---|---|
| ROUGE-L, all | 0.314 | 0.322 | +0.008 [−0.006, 0.024] |
| ROUGE-L, EN / FR / AR | 0.382 / 0.247 / 0.273 | 0.389 / 0.251 / 0.295 | no clear difference in any language |
| BLEU / chrF++ | 13.2 / 30.8 | 14.4 / 30.7 | not tested |
| answer leak (lower is better) | 0.060 | **0.016** | −0.044 [−0.065, −0.024] |
| well-formed | 0.992 | 0.998 | +0.006 [0.002, 0.013] |
| grounded | 0.950 | 0.961 | +0.011 [−0.006, 0.027] |
| answerable, all | 0.973 | 0.970 | −0.003 [−0.017, 0.013] |
| answerable, AR | **0.990** | 0.918 | −0.071 [−0.134, −0.019] |

More data did **not** clearly bring the questions closer to the human ones. It made them give away their answer much less often, but the checker accepts fewer Arabic questions. The run with 4,000 questions per language was not better than version 1 on validation (ROUGE-L 0.323 vs 0.327) and was refused by the rule.

### Answer check (test set, gold questions)
| | EN | FR | AR |
|---|---|---|---|
| wrong answers caught, v1 → v2 | 59 % → 60 % | 31 % → **39 %** | 19 % → **45 %** |
| right answers wrongly rejected, v1 → v2 | 2.8 % → 2.6 % | 4.7 % → **6.5 %** | 1.9 % → 3.1 % |

The gain is in Arabic and French. The cost is in French, where more right answers are rejected (above the 5 % limit we had set on validation). The wrong answers are drawn at random and separately for the two versions, so small differences mean little. Confidence limits, chosen on validation: EN 0.36, FR 0.34, AR 0.32.

**What failed.** The first training of this reader (learning rate 1e-3, as in version 1) learned nothing in Arabic: its loss there equalled a random guess, even on its own training questions, and all Arabic tokens had the same representation. The labels we checked were right. Training again with only the learning rate changed (3e-4) fixed it; that points to the learning rate, but we ran each setting only once. The failed run was better in English and French on validation, but the rule refused it. Comparing Arabic words without their glued prefixes did not help and is not used. All of these results are kept in `results/v2/`.

**In practice** the difference is small. On 10 texts (4 example chapters and 6 validation articles, 6 questions asked for each) version 1 kept 49 questions and version 2 kept 46, with the same kinds of mistakes. The human evaluation above was done on version 1 and was not repeated.

**Reproduce:** `notebooks/QuestionForge_v2_experiments.ipynb`, then `notebooks/QuestionForge_v2_answer_check_retry.ipynb` (free Colab T4).

## How to run
### 0. Quick demo in Colab (≈ 5 min, no training)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JovaniBouKhalil/Top-Q/blob/main/notebooks/QuestionForge_demo_colab.ipynb)
[`notebooks/QuestionForge_demo_colab.ipynb`](notebooks/QuestionForge_demo_colab.ipynb) loads the trained adapter and checker from this repository and turns the example chapters, or a chapter you paste or upload, into filtered revision questions. It needs the same Kaggle secret as below (the base model is gated). Built by `tools/build_demo_notebook.py`.

### 1. Train and evaluate (free Colab T4, ≈ 1 h)
1. Accept the Gemma license for **T5Gemma 2** on Kaggle: https://www.kaggle.com/models/keras/t5gemma-2
2. In Colab: *File → Open notebook → GitHub* → `JovaniBouKhalil/Top-Q` → `notebooks/QuestionForge_Keras.ipynb`. Select the T4 GPU runtime and add the `KAGGLE_USERNAME` and `KAGGLE_KEY` secrets.
3. *Run all*. The last cell downloads `questionforge_outputs.zip`. Unzip it at the repository root.

### 2. CPU-only path (local, Windows / Linux / macOS)
```bash
python -m venv .venv && .venv/Scripts/activate        # (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
set KAGGLE_USERNAME=...  &  set KAGGLE_KEY=...        # once, to download the gated base model
python scripts/evaluate_cpu.py --per-lang 20          # re-scores a seeded test subset on CPU
streamlit run app.py                                  # live demo
```
`python scripts/reevaluate_cpu.py` re-runs the full test evaluation on CPU (several hours) and rewrites `results/`. To run only the demo on a laptop without a Kaggle account, follow [`docs/DEMO_SETUP.md`](docs/DEMO_SETUP.md) (base models shipped as one zip, nothing downloaded).

`KERAS_BACKEND=jax` is the default. Windows has no `tensorflow-text` build, so all text preprocessing runs on KerasHub's pure-Python path (SentencePiece + Grain).

### 3. Smoke tests (no gated download, CPU, a few minutes)
```bash
python tests/smoke_generator.py      # tiny random T5Gemma 2: LoRA train, save/load, greedy + sample-rerank
python tests/smoke_baselines.py      # template + BiLSTM through the evaluation harness
set QF_DRY_RUN=1 && jupyter nbconvert --execute notebooks/QuestionForge_Keras.ipynb --to notebook --output dry_run.ipynb
```

## Design notes
* **Why T5Gemma 2 instead of T5 / mT5 / AraT5?** One encoder–decoder covers all three languages (Gemma 3 vocabulary and pretraining, 140+ languages), and it is in KerasHub. The vision tower of the released checkpoint is removed (`generator.text_only_model`).
* **Why not an LLM judge any more?** The previous Qwen-4B planner/editor made the demo far too slow on CPU. A discriminative checker needs one forward pass per question.
* **Why sample-and-rerank instead of beam search?** KerasHub 0.34's `BeamSampler` does not support T5Gemma 2's encoder–decoder cache. Sampling 4 candidates and keeping the most answerable one also uses the checker directly.
* **Known limitations:** reference metrics punish valid paraphrases; the checker is trained on gold questions and only approximates human judgement (the human study is small, with low agreement on relevance); version 1 has about 1k Arabic training questions (version 2 has 8k); Wikipedia text is not school textbooks.

## Licenses
Code: MIT. Data: see the tables above. T5Gemma 2 weights: [Gemma Terms of Use](https://ai.google.dev/gemma/terms) (not redistributed; only LoRA deltas are committed). XLM-RoBERTa: MIT.
