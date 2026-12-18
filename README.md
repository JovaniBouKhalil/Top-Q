# QuestionForge (Keras): multilingual automatic question generation

**NLP Final Project 05: Automatic Question Generation** (Very Advanced, +5), ESIB / USJ
Jovani Bou Khalil · Ziad Boutros · Ralph Alpha · Matteo Homsy

> Generate factual questions from educational passages using a pretrained sequence-to-sequence model and assess relevance and answerability.

Paste a passage in **English, French or Arabic**. The language is detected automatically. For each informative sentence, a LoRA-tuned **T5Gemma 2** writes a question *and* its answer, and an **XLM-RoBERTa answerability checker** scores whether the passage really answers it. Everything is written in **Keras 3 + KerasHub**.

```
passage ──► language detection ──► sentence selection ──► <hl> sentence <hl> + context window
        ──► T5Gemma 2 (270M+270M, LoRA)  ──►  "question <sep> answer"
        ──► XLM-R checker: P(answerable)  ──►  keep / re-rank / export (worksheet, answer key, CSV)
```

## Main notebook
[`notebooks/QuestionForge_Keras.ipynb`](notebooks/QuestionForge_Keras.ipynb) is the runnable, commented deliverable. It covers data, EDA, both baselines, the checker, three generator configurations, test evaluation, the answerability analysis, error analysis and the demo path. It is generated from [`tools/build_notebook.py`](tools/build_notebook.py).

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
| `app.py` | Streamlit demo (CPU) |
| `scripts/evaluate_cpu.py` | CPU-only re-evaluation from the committed adapters |
| `tests/` | smoke tests (tiny random models, no gated download) |
| `artifacts/` | small LoRA adapters + checker head (a few MB; no full model weights) |
| `results/`, `figures/` | metric tables, predictions and plots used in the slides |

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
| T5Gemma 2 `multi_r8` | **main**: LoRA rank 8, EN+FR+AR |
| T5Gemma 2 `multi_r4` | variation: LoRA rank 4 |
| T5Gemma 2 `en_r8` | variation: English-only training (zero-shot FR/AR transfer), same number of steps |
| `…_sample4_rerank` | decoding variation: 4 nucleus samples re-ranked by the checker vs. greedy |

The configuration is selected on validation ROUGE-L, and the test set is used once. Differences are reported with paired paragraph-bootstrap 95 % intervals.

## Results
Final numbers come from `results/test_metrics.csv`, `results/checker_metrics.csv`, `results/paired_bootstrap.csv` and `results/risk_coverage.csv`, all written by the notebook (see the slides).

## How to run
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
* **Known limitations:** reference metrics punish valid paraphrases; the checker is trained on gold questions and only approximates human judgement (a blinded human-rating sheet is in `results/`); Arabic has about 1k training questions; Wikipedia text is not school textbooks.

## Licenses
Code: MIT. Data: see the table above. T5Gemma 2 weights: [Gemma Terms of Use](https://ai.google.dev/gemma/terms) (not redistributed; only LoRA deltas are committed). XLM-RoBERTa: MIT.
