"""Builds notebooks/QuestionForge_Keras.ipynb from the cell list below
(keeps the notebook diff-friendly and easy to regenerate).
Run:  python tools/build_notebook.py
"""
import json
from pathlib import Path

CELLS = []   # the notebook, in order: (kind, source[, tags])


def md(s):
    """Add a markdown (text) cell."""
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    """Add a code cell."""
    CELLS.append(("code", s.strip("\n")))


def saved(s):
    """A code cell that only displays saved results (outputs filled by tools/fill_saved_results.py)."""
    CELLS.append(("code", s.strip("\n"), ["saved-results"]))


# =============================================================================
md(r"""
# QuestionForge (Keras): multilingual automatic question generation
**NLP Final Project 05: Automatic Question Generation** (Very Advanced, +5)
Jovani Bou Khalil · Ziad Boutros · Ralph Alpha · Matteo Luca Homsy — ESIB / USJ

> *Generate factual questions from educational passages using a pretrained sequence-to-sequence model and assess relevance and answerability.*

| | |
|---|---|
| **Task** | sentence in a passage → a factual question about it + its short answer, in **English, French and Arabic** |
| **Baselines** | (1) rule-based WH template, (2) BiLSTM encoder–decoder with Luong attention trained from scratch (Keras) |
| **Advanced model** | **T5Gemma 2** (270M encoder + 270M decoder, Gemma 3-based, KerasHub) fine-tuned with **LoRA** |
| **Advanced component** | **XLM-RoBERTa answerability checker** (KerasHub, LoRA): scores every question, re-ranks sampled candidates, filters low-confidence questions (risk–coverage), stress-tested with unsupported-premise probes |
| **Metrics** | BLEU-4, chrF++, ROUGE-L (multi-reference) · answerability, relevance, grounded answer, answer leakage, well-formedness · checker: accuracy, macro-F1, AUROC, ECE, confusion matrix |
| **Framework** | Keras 3 + KerasHub (JAX backend), as in the course GPT-2 / Transformer notebooks |

### Why we rebuilt the project
The first version (PyTorch) used three separate checkpoints (T5, mT5, AraT5) and a **Qwen-4B** planner/editor to improve weak questions. Quality improved, but every question took far too long on CPU to demo live. This version uses:
* **one** multilingual encoder–decoder for all three languages (T5Gemma 2 is built from Gemma 3, pretrained on 140+ languages);
* the **highlighted-sentence** input format: the model writes the question *and* its answer in one pass, so no separate answer extractor is needed;
* a small **discriminative** checker (one forward pass) instead of a generative LLM judge → milliseconds per question.

### How to run (reproducibility)
1. Open in **Google Colab** → *Runtime → Change runtime type → T4 GPU* (free). Total run time ≈ 1 h.
2. T5Gemma 2 weights are gated: accept the Gemma license once at <https://www.kaggle.com/models/keras/t5gemma-2>, then add your Kaggle token in Colab *Secrets* (🔑 icon): `KAGGLE_API_TOKEN` for a new token (starts with `KGAT_`), or `KAGGLE_USERNAME` + `KAGGLE_KEY` for a legacy `kaggle.json`.
3. *Run all*. Everything is seeded (`SEED = 42`); data splits are rebuilt deterministically from the Hugging Face Hub.
4. The last cell zips `artifacts/`, `results/` and `figures/`: copy them into the repository so the **CPU-only** demo (`streamlit run app.py`) and `scripts/evaluate_cpu.py` can reuse the trained adapters.
""")


# =============================================================================
# "Saved results" section: cells tagged `saved-results` only READ files that the
# full run below wrote (results/, figures/). tools/run_notebook_cpu.py executes the
# whole notebook and stores every output. "Run all" on Colab recomputes everything.
md(r"""
## Results of our full run (saved outputs)
The cells in this section **do not compute anything**: they only display the files that sections 1–8 wrote during our full run on a free Colab T4 (`results/*.csv|json`, `figures/*.png`, all committed in the repository). They are here so the main results can be read in one place. Sections 0–9 below contain the code that produces every one of these files, with its outputs; *Run all* on Colab recomputes and overwrites them.
""")

saved(r"""
# Locate the repository root (works from notebooks/ locally or from the clone in Colab)
import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ROOT = next((p for p in [Path.cwd(), Path.cwd().parent, Path("/content/Top-Q")] if (p / "results").exists()), None)
if ROOT is None:
    print("results/ not found yet: run the full notebook (sections 0-9) first.")
R, FIG = ROOT / "results", ROOT / "figures"
pd.set_option("display.width", 200, "display.max_columns", 30)
""")

md(r"""
### Data (section 1): token lengths and question types per language
""")
saved(r"""
# Saved EDA tables (token lengths, question types) and the EDA figure
display(pd.read_csv(R / "eda_lengths.csv", header=[0, 1], index_col=0))
display(pd.read_csv(R / "eda_question_types.csv", index_col=0))
display(Image(filename=str(FIG / "eda.png"), width=900))
""")

md(r"""
### Generator configurations (section 4) and validation selection (section 4.1)
""")
saved(r"""
# Saved generator training table, validation scores used to pick the model, BiLSTM learning curves
display(pd.read_csv(R / "generator_training.csv"))
val = pd.read_csv(R / "validation_metrics.csv")
display(val[val.lang == "all"][["system", "n", "BLEU", "chrF", "rougeL", "rougeL_ci", "answerable",
                               "answer_grounded", "answer_leak", "well_formed"]].round(3))
display(Image(filename=str(FIG / "lstm_curves.png"), width=700))
""")

md(r"""
### Held-out test set: baselines vs T5Gemma 2 (section 5)
""")
saved(r"""
# Saved test results: all systems, per language, paired bootstrap, comparison figure
test = pd.read_csv(R / "test_metrics.csv")
cols = ["system", "lang", "n", "BLEU", "chrF", "rougeL", "rougeL_ci", "answerable",
        "answer_grounded", "answer_leak", "well_formed", "sec_per_question"]
display(test[test.lang == "all"][cols].round(3))
print("Per language, ROUGE-L:")
display(test.pivot(index="system", columns="lang", values="rougeL").round(3))
print("Paired bootstrap (95 % CI of the difference):")
display(pd.read_csv(R / "paired_bootstrap.csv"))
display(Image(filename=str(FIG / "test_comparison.png"), width=900))
""")

md(r"""
### Answerability checker (sections 3 and 6)
""")
saved(r"""
# Saved checker metrics, 'on Mars' false-premise probe, confusion matrix / reliability, risk-coverage
display(pd.read_csv(R / "checker_metrics.csv", index_col=0))
print("Unsupported-premise probe ('... on Mars'): share accepted before and after")
display(pd.read_csv(R / "checker_mars_probe.csv"))
display(Image(filename=str(FIG / "checker_confusion_reliability.png"), width=900))
rc = pd.read_csv(R / "risk_coverage.csv")
display(rc.iloc[::4].round(3))
display(Image(filename=str(FIG / "risk_coverage.png"), width=700))
""")

md(r"""
### Error analysis (section 7)
""")
saved(r"""
# Saved error tags and one success + one failure per language for the selected model
display(pd.read_csv(R / "error_tags.csv", index_col=0))
display(Image(filename=str(FIG / "error_tags.png"), width=700))
pred = pd.read_json(R / "test_predictions.jsonl", lines=True)
best = pred[pred.system == "t5gemma2_multi_r4_greedy"]
print("Representative successes (high ROUGE-L) and failures (tagged by the checks), one per language:")
for lang in ["en", "fr", "ar"]:
    sub = best[best.lang == lang]
    good = sub.sort_values("rougeL", ascending=False).iloc[0]
    bad = sub[(sub.answer_grounded == 0) | (sub.answerable == 0)].iloc[0]
    for tag, r in [("SUCCESS", good), ("FAILURE", bad)]:
        print(f"[{lang}] {tag}  ROUGE-L={r.rougeL:.2f}  grounded={int(r.answer_grounded)}  P(answerable)={r.p_answerable:.2f}")
        print("   sentence :", r.sentence[:160])
        print("   generated:", r.question, "->", r.answer)
        print("   reference:", r.references[0])
""")

md(r"""
### Study-mode filter, human evaluation and answer check (sections 7.2–7.3)
""")
saved(r"""
# Saved study-mode filter results, both human-evaluation rounds and the answer-check scores
sf = pd.read_csv(R / "study_filter.csv")
display(sf[sf.lang == "all"].round(3))
print("Human evaluation, round 1 (1-3 scale, 30 items per system):")
display(pd.read_csv(R / "human_eval_summary.csv"))
print("Human evaluation, round 2 (1-5 scale, computer-engineering passages):")
display(pd.read_csv(R / "human_eval_ce_summary.csv"))
ac = json.load(open(R / "answer_check.json", encoding="utf-8"))
print("Answer check (XLM-R reader), test set, threshold", ac["min_confidence"])
display(pd.DataFrame(ac["test"]).T.round(3))
""")


md("## 0. Setup")
code(r"""
# --- Environment -----------------------------------------------------------------
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
REPO = "https://github.com/JovaniBouKhalil/Top-Q.git"
if IN_COLAB:
    if os.path.basename(os.getcwd()) != "Top-Q":
        if not os.path.exists("Top-Q"):
            subprocess.run(["git", "clone", "-q", REPO], check=True)
        os.chdir("Top-Q")
    subprocess.run(["git", "pull", "-q"])          # latest code when the runtime is reused
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
    # Kaggle credentials (needed once to download the gated T5Gemma 2 preset)
    from google.colab import userdata
    # New Kaggle tokens (start with "KGAT_") -> secret KAGGLE_API_TOKEN;
    # legacy kaggle.json keys -> secrets KAGGLE_USERNAME + KAGGLE_KEY.
    found = []
    for k in ["KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"]:
        try:
            os.environ[k] = userdata.get(k); found.append(k)
        except Exception:
            pass
    print("Kaggle secrets found:", found or "NONE - add them in the key icon (Secrets) panel")
    # Download gated weights with OUR token, not through Colab's own Kaggle mount (which returns 403)
    os.environ["DISABLE_COLAB_CACHE"] = "true"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kagglehub"], check=True)
os.environ["KERAS_BACKEND"] = "jax"          # fastest Keras backend on GPU and CPU (see README)
# RESUME: reuse adapters / checker already trained in this runtime (artifacts/ on disk)
# instead of training again, e.g. after a Colab session restart.  Set to False to retrain everything.
RESUME = True
# REUSE_PREDICTIONS: when results/ already holds the predictions of our full run, sections 4.1 and 5
# score and display those saved predictions instead of generating 638 x 6 questions again
# (about 6 h on a CPU; the saved outputs shown in this notebook were produced this way, on CPU).
# The BiLSTM is then not retrained either (its learning curves are in figures/lstm_curves.png).
# Set to False to recompute everything (Colab T4: about 1 h).
REUSE_PREDICTIONS = not os.environ.get("QF_DRY_RUN") == "1" and os.path.exists("results/test_predictions.jsonl")
# QF_DRY_RUN=1 -> tiny random T5Gemma 2 + small subsets: checks that every cell runs (CPU, minutes).
DRY = os.environ.get("QF_DRY_RUN") == "1"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.90"
sys.path.insert(0, "src")
# Forget any qforge modules imported earlier in this Python process (e.g. a re-run
# after `git pull`), so the code just pulled is the code that runs.
for _m in [m for m in sys.modules if m == "qforge" or m.startswith("qforge.")]:
    del sys.modules[_m]
""")
code(r"""
# Imports, seed, folders; prints the library versions and the device (CPU or GPU)
import gc, time, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")   # TF is only used for text preprocessing: keep the GPU for JAX
import keras, keras_hub
from qforge import config as C
from qforge import data, baselines, generator, answerability, metrics, text_utils
from qforge.evaluate import evaluate_system, save, save_json

keras.utils.set_random_seed(C.SEED)
if DRY:   # tiny random model: never load or overwrite the real adapters
    generator.ARTIFACTS = C.ARTIFACTS / "_smoke_dry"
for d in [C.RESULTS, C.FIGURES, C.ARTIFACTS]:
    d.mkdir(parents=True, exist_ok=True)
print("qforge code: target format =", generator.FORMAT, "| checker file =", answerability.CLS_DIR.name + "/xlmr_v2_trainable.npz")
print("Keras", keras.__version__, "| KerasHub", keras_hub.__version__, "| backend", keras.backend.backend())
import jax; print("devices:", jax.devices())
pd.set_option("display.max_colwidth", 120)
""")

# =============================================================================
md(r"""
## 1. Datasets
All three are human-written extractive QA datasets: every question was written by an annotator for a paragraph, and its answer is a span of that paragraph. We turn them around: **paragraph + answer sentence → question**.

| Lang | Dataset | Source | Domain | License |
|---|---|---|---|---|
| EN | SQuAD v1.1 | <https://huggingface.co/datasets/rajpurkar/squad> | Wikipedia | CC BY-SA 4.0 |
| FR | PIAF v1.1 | <https://huggingface.co/datasets/AgentPublic/piaf> | French Wikipedia | MIT |
| AR | ARCD | <https://huggingface.co/datasets/hsseinmz/arcd> | Arabic Wikipedia | MIT |

**Preprocessing** (`src/qforge/data.py`):
1. keep only answers whose text is found exactly at `answer_start` (no guessed repairs); drop duplicated (paragraph, question) pairs;
2. **split by article title** (80/10/10): no paragraph, and no other paragraph of the same article, is shared by train / validation / test → no leakage of facts or wording. An assertion checks it;
3. sentence-split the paragraph, wrap the answer sentence in `<hl>` … `<hl>` and keep neighbouring sentences up to 900 characters (the model's context window);
4. target = `answer <sep> question` (answer-first: the model copies a short answer span, then asks about it; see section 7 for why);
5. evaluation inputs are **grouped by highlighted sentence**: all gold questions about the same sentence are references (multi-reference BLEU/ROUGE is fairer, because many questions are valid for one sentence).

**Subset justification:** SQuAD alone has 87k questions. We keep 2,500 training questions per language (Arabic only has 1,092): every language gets a similar weight, and one LoRA epoch takes about 10 minutes on a free T4. Evaluation uses up to 300 sentence groups per language.
""")
code(r"""
# Step 1: download SQuAD / PIAF / ARCD, clean, split by article, write data/processed/*.jsonl
summary = data.prepare_all()
summary   # one row per language and split: articles, questions, sentence groups, records before / after cleaning
""")
code(r"""
# Load the splits: generator pairs, grouped evaluation sets, answerability pairs; show one example
train_df = data.load_split("gen", "train"); val_df = data.load_split("gen", "validation")
eval_val = data.load_split("eval", "validation"); eval_test = data.load_split("eval", "test")
ans = {s: data.load_split("answerability", s) for s in ["train", "validation", "test"]}
if DRY:   # tiny subsets for the dry run only
    train_df, val_df = train_df.groupby("lang").head(40), val_df.groupby("lang").head(8)
    eval_val, eval_test = eval_val.groupby("lang").head(4), eval_test.groupby("lang").head(6)
    ans = {s: d.groupby("lang").head(16) for s, d in ans.items()}
print("generator train/val:", len(train_df), len(val_df), "| eval groups val/test:", len(eval_val), len(eval_test))
print("answerability pairs:", {s: len(d) for s, d in ans.items()})
ex = train_df.iloc[3]
print("\nINPUT :", ex.input[:400], "...\nTARGET:", ex.target)
""")

md(r"""
### 1.1 Exploration
Lengths are measured with the **T5Gemma 2 SentencePiece tokenizer** (262k-token Gemma 3 vocabulary), which is what the model sees. They justify the encoder length of 320 tokens and the decoder length of 64 tokens.
""")
code(r"""
# EDA: token lengths with the real T5Gemma 2 tokenizer (justifies 320 / 64) and question types
gen_tok = (generator.text_only_model().preprocessor.tokenizer if DRY
           else keras_hub.models.T5Gemma2Tokenizer.from_preset(   # local copy if present (no Kaggle token needed)
               str(generator.TEXT_ONLY_DIR) if generator.TEXT_ONLY_DIR.exists() else C.GEN_PRESET))
sample = train_df.groupby("lang").head(600)          # 600 examples per language are enough for the statistics
in_len = [len(t) for t in gen_tok.tokenize(list(sample.input))]
out_len = [len(t) for t in gen_tok.tokenize(list(sample.target))]
sample = sample.assign(input_tokens=in_len, target_tokens=out_len,
                       q_words=sample.question.str.split().str.len(), a_words=sample.answer.str.split().str.len())
eda = sample.groupby("lang")[["input_tokens", "target_tokens", "q_words", "a_words"]].describe(
    percentiles=[.5, .95]).loc[:, (slice(None), ["mean", "50%", "95%", "max"])].round(1)
display(eda)
print("share of inputs <= 320 tokens:", np.mean(np.array(in_len) <= C.GEN_ENC_LEN).round(3),
      "| targets <= 64 tokens:", np.mean(np.array(out_len) <= C.GEN_DEC_LEN).round(3))

# question type distribution (first word) per language
def qtype(q):
    # Question type from its WH-word (EN / FR / AR).
    q = q.lower()
    for k, keys in {"what/que/ما": ["what", "which", "que", "quel", "quoi", "qu'", "ما", "ماذا"],
                    "who/qui/من": ["who", "whom", "qui", "من"], "when/quand/متى": ["when", "quand", "متى", "في أي عام"],
                    "where/où/أين": ["where", "où", "أين"], "how many/combien/كم": ["how many", "how much", "combien", "كم"],
                    "how/comment/كيف": ["how", "comment", "كيف"], "why/pourquoi/لماذا": ["why", "pourquoi", "لماذا"]}.items():
        if any(w in q for w in keys):
            return k
    return "other"
qt = pd.crosstab(train_df.question.map(qtype), train_df.lang, normalize="columns").round(3)

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for lang in C.LANGS:
    ax[0].hist(sample[sample.lang == lang].input_tokens, bins=40, alpha=.5, label=lang)
    ax[1].hist(sample[sample.lang == lang].target_tokens, bins=30, alpha=.5, label=lang)
ax[0].axvline(C.GEN_ENC_LEN, color="k", ls="--"); ax[0].set_title("Encoder input length (tokens)"); ax[0].legend()
ax[1].axvline(C.GEN_DEC_LEN, color="k", ls="--"); ax[1].set_title("Target length (tokens)")
qt.plot.barh(ax=ax[2]); ax[2].set_title("Question type share (train)")
plt.tight_layout(); plt.savefig(C.FIGURES / "eda.png", dpi=150); plt.show()
eda.to_csv(C.RESULTS / "eda_lengths.csv"); qt.to_csv(C.RESULTS / "eda_question_types.csv")
""")

# =============================================================================
md(r"""
## 2. Baselines
Both baselines receive **exactly the same input** as the advanced model (passage window with the highlighted sentence) and must output a question and an answer.

* **Template (no learning):** find a year → *When*, a number → *How many*, a capitalised name → *Who/what*, else the last words → *What*; remove it from the sentence and prepend the WH-word (EN/FR/AR word lists).
* **BiLSTM + attention (Keras, from scratch):** word-level `TextVectorization` (30k words, learned on train only), 128-d embeddings, bidirectional LSTM encoder (256), LSTM decoder initialised with the encoder states, dot-product (Luong) attention over the encoder outputs, softmax over the vocabulary. Teacher forcing, Adam 1e-3, early stopping on validation loss, greedy decoding.
""")
code(r"""
# Baseline 1 (template): no training; show what it writes for three test sentences
template_fn = lambda inputs, langs: [baselines.template_question(x, l) for x, l in zip(inputs, langs)]
for x, l in zip(eval_test.input[:3], eval_test.lang[:3]):
    print(l, "|", text_utils.highlighted_sentence(x)[:150], "\n   ->", baselines.template_question(x, l))
""")
code(r"""
# Baseline 2 (BiLSTM + Luong attention, Keras): train from scratch, or reuse the saved predictions
if REUSE_PREDICTIONS:
    from IPython.display import Image
    print("REUSE_PREDICTIONS: BiLSTM predictions are read from results/test_predictions.jsonl; learning curves of our run:")
    display(Image(filename=str(C.FIGURES / "lstm_curves.png"), width=420))
    lstm_fn = None
else:
    t0 = time.time()
    lstm = baselines.LSTMSeq2Seq(vocab_size=30000, enc_len=160, dec_len=40, emb_dim=128, units=256)
    lstm.adapt(train_df.input, train_df.target)
    lstm.build(); lstm.model.summary()
    lstm_hist = lstm.fit(train_df, val_df, epochs=1 if DRY else 25, batch_size=64)
    lstm_train_sec = time.time() - t0
    pd.DataFrame(lstm_hist.history)[["loss", "val_loss"]].plot(title="BiLSTM+attention: cross-entropy", figsize=(5, 3))
    plt.savefig(C.FIGURES / "lstm_curves.png", dpi=150); plt.show()
    # Inference copy on the CPU: the LSTM is small, and this leaves all GPU memory to T5Gemma 2
    import jax
    cpu = jax.devices("cpu")[0]
    _w = [np.asarray(w) for w in lstm.model.get_weights()]
    with jax.default_device(cpu):
        lstm.build(use_cudnn=False); lstm.model.set_weights(_w)
    def lstm_fn(inputs, langs):
        with jax.default_device(cpu):
            return [text_utils.parse_output(t) for t in lstm.generate(inputs, batch_size=64)]
    print(f"trained in {lstm_train_sec/60:.1f} min")
""")

# =============================================================================
md(r"""
## 3. Answerability checker (advanced component, part 1)
**Question:** *can this question be answered from this passage?* A binary classifier over the pair `(question, context window)`.

* Model: **XLM-RoBERTa base** (`xlm_roberta_base_multi`, 100 languages) with a classification head; LoRA rank 16 on query/value + trained head (AdamW, peak LR 1e-3 with 10 % warmup + cosine decay, up to 3 epochs, early stopping, 256 tokens). Pairs are tokenised explicitly as `<s> question </s></s> passage </s>` (`answerability.encode`).
* Data: every gold pair is a positive; negatives pair the same window with a question from **another paragraph of the same article** (*hard*: same topic and vocabulary) or **another article** (*easy*). Negatives whose answer string appears in the window are discarded. The classes are balanced.
* It is used (1) as an automatic **answerability metric** for generated questions, (2) to **re-rank** sampled candidates, and (3) to **filter** questions in the demo.
""")
code(r"""
# Answerability checker: load the trained XLM-R + LoRA (RESUME) or train it
t0 = time.time()
if RESUME and answerability.exists():
    clf = answerability.load(); print("checker loaded from artifacts/answerability (RESUME)")
else:
    clf, clf_hist = answerability.train(ans["train"], ans["validation"], **(dict(steps=2, seq_len=64, epochs=1) if DRY else {}))
    print(f"checker trained in {(time.time() - t0)/60:.1f} min")
checker = lambda qs, ws: answerability.predict_proba(clf, qs, ws)
""")
code(r"""
# Evaluate the checker on the held-out test pairs: accuracy, precision, recall, F1, AUROC, ECE, Brier,
# accuracy per pair type, confusion matrix and reliability diagram
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, brier_score_loss)
te = ans["test"].copy()
te["p"] = checker(list(te.question), list(te.window)); te["pred"] = (te.p >= .5).astype(int)   # P(answerable), decision at 0.5

def cls_report(d):
    # All classification metrics of the checker on a subset d.
    return dict(n=len(d), accuracy=accuracy_score(d.label, d.pred), precision=precision_score(d.label, d.pred, zero_division=0),
                recall=recall_score(d.label, d.pred, zero_division=0), macro_F1=f1_score(d.label, d.pred, average="macro"),
                AUROC=roc_auc_score(d.label, d.p) if d.label.nunique() > 1 else np.nan,
                ECE=metrics.expected_calibration_error(d.p, d.label), Brier=brier_score_loss(d.label, d.p))
checker_table = pd.DataFrame({k: cls_report(d) for k, d in [("all", te)] + list(te.groupby("lang"))}).T.round(3)
display(checker_table)
# accuracy per pair type: hard negatives are the difficult part
display(te.groupby(["lang", "kind"]).apply(lambda d: (d.pred == d.label).mean()).unstack().round(3))
checker_table.to_csv(C.RESULTS / "checker_metrics.csv")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay(confusion_matrix(te.label, te.pred), display_labels=["unanswerable", "answerable"]).plot(ax=ax[0], colorbar=False)
ax[0].set_title("Checker confusion matrix (test)")
# reliability diagram: in each probability bin, the real share of answerable pairs
bins = np.linspace(0, 1, 11); idx = np.digitize(te.p, bins) - 1
rel = te.groupby(idx).agg(conf=("p", "mean"), acc=("label", "mean"), n=("p", "size"))
ax[1].plot([0, 1], [0, 1], "k--"); ax[1].plot(rel.conf, rel.acc, "o-")
ax[1].set_xlabel("predicted P(answerable)"); ax[1].set_ylabel("observed share answerable"); ax[1].set_title("Reliability diagram")
plt.tight_layout(); plt.savefig(C.FIGURES / "checker_confusion_reliability.png", dpi=150); plt.show()
""")
md(r"""
**Stress test: unsupported premise.** A checker that only matches words could accept a question with a false premise. We take gold test questions and add a qualifier that the passage never supports (*on Mars* / *sur Mars* / *على كوكب المريخ*). A good checker should reject them.
""")
code(r"""
# Stress test: add 'on Mars' to answerable questions; a good checker should now reject them
def add_mars(q, lang):
    # Add a premise the passage never supports: '... on Mars?'.
    q = q.rstrip(" ?؟")
    return {"en": q + " on Mars?", "fr": q + " sur Mars ?", "ar": q + " على كوكب المريخ؟"}[lang]
pos = te[te.label == 1].copy()                        # only the truly answerable pairs
pos["q_probe"] = [add_mars(q, l) for q, l in zip(pos.question, pos.lang)]
pos["p_probe"] = checker(list(pos.q_probe), list(pos.window))
probe = pos.groupby("lang").agg(original_accepted=("p", lambda s: (s >= .5).mean()),
                                probe_accepted=("p_probe", lambda s: (s >= .5).mean()),
                                mean_drop=("p", "mean")).round(3)
probe["mean_drop"] = (pos.groupby("lang").p.mean() - pos.groupby("lang").p_probe.mean()).round(3)
display(probe); probe.to_csv(C.RESULTS / "checker_mars_probe.csv")
""")

# =============================================================================
md(r"""
## 4. Advanced model: T5Gemma 2 + LoRA
* **Architecture.** Encoder–decoder Transformer adapted from Gemma 3 (270M + 270M). The encoder reads the passage with bidirectional self-attention; each decoder layer uses *merged* self + cross attention (one attention over [previous output tokens ; encoder states]), grouped-query attention, RoPE and Q/K-norm.
* **Text-only.** The released checkpoint contains a 400M SigLIP vision tower. We rebuild the backbone without it and copy the text weights (`generator.text_only_model`): fewer parameters and no dummy image at every forward pass.
* **LoRA.** `backbone.enable_lora(rank)` freezes all weights and adds trainable low-rank matrices to every query and value projection: $W_{eff} = W + BA$, $B \in \mathbb{R}^{d\times r}, A \in \mathbb{R}^{r\times d}$.
* **Training.** AdamW 2e-4, batch 8, 1 epoch, encoder 320 / decoder 64 tokens, loss = token cross-entropy on the target (padding masked).

### Experiment design (one change at a time)
| Config | Training data | LoRA rank | What it tests |
|---|---|---|---|
| **A: multi_r8** (main) | EN+FR+AR | 8 | reference |
| **B: multi_r4** | EN+FR+AR | 4 | capacity of the adapter |
| **C: en_r8** | EN only (same number of steps) | 8 | is multilingual fine-tuning needed, or does English transfer zero-shot to FR/AR? |
| decoding | – | – | greedy vs. 4 top-p samples re-ranked by the checker |

The configuration is chosen on **validation**; the **test** set is used once for the final table.
""")
code(r"""
# Load the text-only T5Gemma 2 and count its parameters; a 20-step timing test if we must train
base_model = generator.text_only_model()
tr, tot = generator.count_params(base_model)
print(f"text-only T5Gemma 2: {tot/1e6:.0f}M parameters")
already = RESUME and all(generator.adapter_exists(n) for n in ["multi_r8", "multi_r4", "en_r8"])
if not already:
    # --- timing test (20 steps) before the real runs --------------------------------
    m = generator.build(rank=8, model=base_model)
    _, sec_per_step = generator.train(m, train_df.sample(min(160, len(train_df)), random_state=0), val_df.head(16), steps=20)
    print(f"{sec_per_step:.2f} s/step -> one epoch ≈ {sec_per_step*len(train_df)/C.GEN_BATCH/60:.1f} min")
    del m
del base_model; gc.collect()   # free GPU memory before the real runs
""")
code(r"""
# Train the three LoRA configurations (or reuse the saved adapters with RESUME)
CONFIGS = {
    "multi_r8": dict(rank=8, langs=["en", "fr", "ar"]),
    "multi_r4": dict(rank=4, langs=["en", "fr", "ar"]),
    "en_r8":    dict(rank=8, langs=["en"]),
}
prev_file = C.RESULTS / "generator_training.json"
prev = json.load(open(prev_file)) if (RESUME and prev_file.exists()) else {}
gen_runs = {}
for name, cfg in CONFIGS.items():
    if name in prev and generator.adapter_exists(name):
        gen_runs[name] = prev[name]; print(name, "reused from artifacts/generator (RESUME)"); continue
    keras.backend.clear_session()
    model = generator.build(rank=cfg["rank"], model=generator.text_only_model())
    trn = train_df[train_df.lang.isin(cfg["langs"])]
    if name == "en_r8":   # same number of optimisation steps as the multilingual runs (fair budget)
        trn = trn.sample(len(train_df), replace=True, random_state=C.SEED)
    hist, sps = generator.train(model, trn, val_df)
    trainable, total = generator.count_params(model)
    generator.save_adapter(model, name)
    gen_runs[name] = dict(history=hist, sec_per_step=sps, trainable=trainable, total=total,
                          train_examples=len(trn), **cfg)
    print(name, {k: v for k, v in gen_runs[name].items() if k != "history"})
    del model; gc.collect()       # only the small adapter is kept (on disk)
save_json(gen_runs, "generator_training.json")
""")
code(r"""
# Table of the three training runs: trainable parameters, final losses, seconds per step
rows = []
for name, r in gen_runs.items():
    rows.append(dict(config=name, rank=r["rank"], train_langs="+".join(r["langs"]), trainable_params=r["trainable"],
                     trainable_pct=100 * r["trainable"] / r["total"], train_loss=r["history"]["loss"][-1],
                     val_loss=r["history"]["val_loss"][-1], sec_per_step=r["sec_per_step"]))
train_table = pd.DataFrame(rows).round(4); display(train_table)
train_table.to_csv(C.RESULTS / "generator_training.csv", index=False)
""")

md(r"""
### 4.1 Model selection on the validation set (greedy decoding)
""")
code(r"""
# Model selection: score the three adapters on VALIDATION and keep the best ROUGE-L (multi_r4)
def t5_fn(model):
    # Wrap a T5Gemma 2 model as a system for evaluate_system (inputs, langs) -> [(question, answer)].
    return lambda inputs, langs: generator.generate(model, inputs, batch_size=32)

val_rows, val_frames, models = [], [], {}
if REUSE_PREDICTIONS:   # predictions of our full run (see section 0)
    val_table = pd.read_csv(C.RESULTS / "validation_metrics.csv")
    val_pred = pd.read_json(C.RESULTS / "validation_predictions.jsonl", lines=True)
    print("validation predictions read from results/:", val_pred.groupby("system").size().to_dict())
else:
    for name, cfg in CONFIGS.items():
        keras.backend.clear_session()
        models[name] = generator.load_adapter(name, rank=cfg["rank"], model=generator.text_only_model())
        generator.set_decoding(models[name], "greedy")
        df, rows = evaluate_system(name, t5_fn(models[name]), eval_val, checker)
        val_rows += rows; val_frames.append(df)
    val_table = save(val_rows, val_frames, "validation")
display(val_table[val_table.lang == "all"].round(3))
BEST = val_table[val_table.lang == "all"].sort_values("rougeL", ascending=False).system.iloc[0]
print("selected on validation ROUGE-L:", BEST)
if BEST not in models:  # the selected model is used again in section 8
    models[BEST] = generator.load_adapter(BEST, rank=CONFIGS[BEST]["rank"], model=generator.text_only_model())
    generator.set_decoding(models[BEST], "greedy")
for n in [n for n in models if n != BEST]:   # keep only the selected model on the GPU
    del models[n]
_ = gc.collect()
""")

# =============================================================================
md(r"""
## 5. Final comparison on the held-out test set
Every system receives the same 638 highlighted sentences (EN 300, FR 240, AR 98).
""")
code(r"""
# Final test: template, BiLSTM, the three T5Gemma 2 adapters and sample-and-rerank, same 638 inputs
if REUSE_PREDICTIONS:   # predictions of our full run (see section 0), not regenerated
    pred_test = pd.read_json(C.RESULTS / "test_predictions.jsonl", lines=True)
    pred_test = pred_test.merge(eval_test[["input", "context"]].drop_duplicates("input"), on="input", how="left")
    test_table = pd.read_csv(C.RESULTS / "test_metrics.csv")
    print("test predictions read from results/:", pred_test.groupby("system").size().to_dict())
    display(test_table[test_table.lang == "all"].round(3))
else:
    test_rows, test_frames = [], []
    for name, fn in [("template", template_fn), ("bilstm_attention", lstm_fn)]:
        df, rows = evaluate_system(name, fn, eval_test, checker)
        test_rows += rows; test_frames.append(df)
        print(f"{name:28s} done")
    # T5Gemma configurations: one model on the GPU at a time (a T4 cannot hold all three)
    for n, cfg in CONFIGS.items():
        mdl = models[n] if n in models else generator.load_adapter(n, rank=cfg["rank"], model=generator.text_only_model())
        generator.set_decoding(mdl, "greedy")
        df, rows = evaluate_system(f"t5gemma2_{n}_greedy", t5_fn(mdl), eval_test, checker)
        test_rows += rows; test_frames.append(df)
        print(f"{'t5gemma2_' + n + '_greedy':28s} done")
        if n != BEST:
            del mdl
        gc.collect()

    # decoding experiment on the selected model: 4 top-p samples re-ranked by the checker
    windows = [data.window_text(x) for x in eval_test.input]
    def rerank_fn(inputs, langs):
        # 4 top-p samples per input, keep the one the checker prefers.
        best, _ = generator.generate_reranked(models[BEST], inputs, windows, checker, k=4)
        return best
    df, rows = evaluate_system(f"t5gemma2_{BEST}_sample4_rerank", rerank_fn, eval_test, checker)
    test_rows += rows; test_frames.append(df)

    test_table = save(test_rows, test_frames, "test")
    pred_test = pd.concat(test_frames)
    display(test_table[test_table.lang == "all"].round(3))
""")
code(r"""
# Test results per language (ROUGE-L, chrF++, answerable) as a table and bar charts
pivot = test_table.pivot(index="system", columns="lang", values=["rougeL", "chrF", "answerable"]).round(3)
display(pivot)
order = list(test_table[test_table.lang == "all"].system)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
for ax, metric, title in zip(axes, ["chrF", "rougeL", "answerable"], ["chrF++ (0-100)", "ROUGE-L F1", "Answerable (checker ≥ 0.5)"]):
    t = test_table[test_table.lang != "all"].pivot(index="system", columns="lang", values=metric).loc[order]
    t.plot.barh(ax=ax, width=.8); ax.set_title(title); ax.grid(axis="x", alpha=.3)
plt.tight_layout(); plt.savefig(C.FIGURES / "test_comparison.png", dpi=150); plt.show()
""")

md(r"""
### 5.1 Statistical check: paired bootstrap
Is the selected T5Gemma configuration really better than the BiLSTM baseline and than the other LoRA configurations? We resample whole **paragraphs** 1,000 times and compute the 95 % interval of the ROUGE-L difference.
""")
code(r"""
# Paired bootstrap: is multi_r4 really better? 1,000 resamples of whole paragraphs -> 95 % CI of the difference
def paired_diff(a, b, metric="rougeL", n=1000):
    # Mean difference a - b on the same inputs, with a 95 % paragraph-bootstrap interval.
    A = pred_test[pred_test.system == a].set_index("input")[[metric, "context"]]
    B = pred_test[pred_test.system == b].set_index("input")[metric]
    d = (A[metric] - B.loc[A.index]).values
    lo, hi = metrics.bootstrap_ci(d, A.context.values, n=n)
    return dict(a=a, b=b, metric=metric, mean_diff=d.mean(), ci_low=lo, ci_high=hi)
best_sys = f"t5gemma2_{BEST}_greedy"
comps = [paired_diff(best_sys, s, m) for s in pred_test.system.unique() if s != best_sys for m in ["rougeL", "answerable"]]
comp_table = pd.DataFrame(comps).round(4); display(comp_table)
comp_table.to_csv(C.RESULTS / "paired_bootstrap.csv", index=False)
""")

# =============================================================================
md(r"""
## 6. Answerability analysis (advanced component, part 2)
1. **Does the checker agree with the reference metrics?** Spearman correlation between P(answerable) and ROUGE-L / grounded answer.
2. **Risk–coverage:** if the demo keeps only questions with P(answerable) ≥ τ, how many questions survive (coverage) and how good are they?
""")
code(r"""
# Does the checker agree with the reference metrics (Spearman)? and the risk-coverage curve
from scipy.stats import spearmanr
main = pred_test[pred_test.system == best_sys].copy()   # questions of the selected model only
print("Spearman P(answerable) vs ROUGE-L      :", round(float(spearmanr(main.p_answerable, main.rougeL).correlation), 3))
print("Spearman P(answerable) vs grounded ans.:", round(float(spearmanr(main.p_answerable, main.answer_grounded).correlation), 3))
rc = []
for tau in np.linspace(0, .95, 20):                    # keep only questions with P(answerable) >= tau
    kept = main[main.p_answerable >= tau]
    rc.append(dict(tau=tau, coverage=len(kept) / len(main), rougeL=kept.rougeL.mean(),
                   grounded=kept.answer_grounded.mean(), well_formed=kept.well_formed.mean()))
rc = pd.DataFrame(rc); rc.to_csv(C.RESULTS / "risk_coverage.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 4))
for c in ["rougeL", "grounded", "well_formed"]:
    ax.plot(rc.coverage, rc[c], "o-", label=c)
ax.invert_xaxis(); ax.set_xlabel("coverage (share of questions kept)"); ax.set_ylabel("quality of kept questions")
ax.set_title(f"Filtering by the checker ({best_sys})"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(C.FIGURES / "risk_coverage.png", dpi=150); plt.show()
rc.iloc[[0, 10, 14, 18]].round(3)
""")

# =============================================================================
md(r"""
## 7. Error analysis
Automatic error tags are computed for every generated question of the selected model, then we read examples of each tag in each language.
* **malformed:** no question mark, or < 3 / > 30 words
* **leak:** the answer is written inside its own question
* **ungrounded answer:** the generated answer is not in the passage
* **unanswerable:** checker P < 0.5
* **off-sentence:** < 50 % of the content words come from the window (relevance)
""")
code(r"""
# Error analysis: tag every question of the selected model (malformed, leak, ungrounded, unanswerable, off-sentence)
def tags(r):
    # Error tags of one generated question (['ok'] if none).
    t = []
    if not r.well_formed: t.append("malformed")
    if r.answer_leak: t.append("leak")
    if not r.answer_grounded: t.append("ungrounded answer")
    if r.p_answerable < .5: t.append("unanswerable")
    if r.relevance < .5: t.append("off-sentence")
    return t or ["ok"]
main["tags"] = main.apply(tags, axis=1)
err = main.explode("tags").groupby(["lang", "tags"]).size().unstack(fill_value=0)
err = (err.T / main.groupby("lang").size()).T.round(3); display(err)   # share of questions with each tag, per language
err.to_csv(C.RESULTS / "error_tags.csv")
err.plot.bar(stacked=False, figsize=(9, 3.5), title="Error tags per language (share of questions)")
plt.tight_layout(); plt.savefig(C.FIGURES / "error_tags.png", dpi=150); plt.show()
""")
code(r"""
# representative successes (high ROUGE-L and answerable) and failures, per language
cols = ["lang", "sentence", "question", "answer", "references", "rougeL", "p_answerable", "tags"]
for lang in C.LANGS:
    d = main[main.lang == lang]
    print(f"===== {lang}: successes"); display(d.sort_values(["rougeL", "p_answerable"], ascending=False)[cols].head(3))
    print(f"===== {lang}: failures");  display(d[d.tags.map(lambda t: t != ["ok"])].sample(min(4, len(d)), random_state=1)[cols])
main[cols].to_json(C.RESULTS / "error_analysis_examples.jsonl", orient="records", lines=True, force_ascii=False)
""")
code(r"""
# side-by-side for the same inputs: template vs BiLSTM vs T5Gemma 2
side = pred_test.pivot_table(index="input", columns="system", values="question", aggfunc="first")
pick = eval_test.groupby("lang").head(2).input
side.loc[pick, ["template", "bilstm_attention", best_sys]]
""")
md(r"""
### 7.1 What went wrong in our first run (v1) and how we fixed it
The first complete run (results kept in `results/v1_question_first/`) exposed two failures. The automatic error tags found both.

| Symptom in v1 | Diagnosis | Fix in v2 |
|---|---|---|
| **~30 % empty questions** (raw output `" <sep> Jack Brickhouse"`), ROUGE-L 0.213 < template 0.228 | target was `question <sep> answer`; with greedy decoding the first question word (What/Who/How…) is uncertain, while `<sep>` is a single consistent token, so it sometimes won | **answer-first** target `answer <sep> question`: the model first copies a short answer span, then asks about it (answer-aware QG) |
| **Checker at chance level** (accuracy 0.50, AUROC 0.54, all P ≈ 0.49) | the (question, passage) tuple was read by Keras as (inputs, labels) in some paths, so the checker saw only the question; LR 2e-5 also too low for LoRA | explicit pair encoding + assertion in `tests/smoke_answerability.py`; peak LR 1e-3 with warm-up and cosine decay; all trainable tensors saved (LoRA leaves q/v biases trainable) |
| **v2 still had 44 % empty answers** (questions fine, raw output `" <sep> What nickname did Jack Brickhouse use?"`); the *same passages* failed in v1, so the format was not the cause | KerasHub trains with `<eos>` at the end of every encoder input and truncation to 320 tokens, but `generate_preprocess` adds no `<eos>` and does not truncate: at generation the model saw an input it never saw in training, and skipped its first output segment | `generator.match_training_encoder` packs the encoder input exactly as in training. No retraining: the same adapters, re-evaluated on CPU (`scripts/reevaluate_cpu.py`); results before the fix are kept in `results/v2_before_eos_fix/` |
""")
code(r"""
# v1 vs v2: why the first run failed (empty questions) and how the answer-first format fixed it
v1 = pd.read_csv(C.RESULTS / "v1_question_first" / "test_metrics.csv")
v1 = v1[v1.lang == "all"].set_index("system")[["BLEU", "chrF", "rougeL", "well_formed", "answer_grounded"]]
v2 = test_table[test_table.lang == "all"].set_index("system")[["BLEU", "chrF", "rougeL", "well_formed", "answer_grounded"]]
both = v1.add_suffix("_v1").join(v2.add_suffix("_v2"), how="inner")
display(both.round(3)); both.to_csv(C.RESULTS / "v1_vs_v2.csv")
v1p = pd.read_json(C.RESULTS / "v1_question_first" / "test_predictions.jsonl", lines=True)
print("empty questions (multi_r8 greedy): v1 =",
      round(float((v1p[v1p.system == "t5gemma2_multi_r8_greedy"].question.str.strip() == "").mean()), 3),
      "| v2 =", round(float((pred_test[pred_test.system == best_sys].question.str.strip() == "").mean()), 3))
""")
md(r"""
### 7.2 Human evaluation and the study-mode filter
Automatic metrics do not measure correctness, so 60 blinded, shuffled items (10 passages per language, template vs selected model) were rated 1–3 for **fluency**, **relevance** and **answerability** by three team members. `scripts/human_eval.py make` writes one Excel sheet per rater; `scripts/human_eval.py summarize` averages the raters of each item, tests model vs template (Mann-Whitney) and reports quadratic-weighted Cohen's kappa on the items rated twice.

The demo does not show raw output: `qforge.study` drops questions whose answer is not in their own sentence, that are about another sentence, that give their answer away, that are vague, or that the checker rejects. `scripts/evaluate_study_filter.py` measures this filter on the whole test set, and `scripts/human_eval_vs_filter.py` checks that the questions it drops are the ones humans rated low.
""")
code(r"""
# Human evaluation round 1 and the study-mode filter (results written by scripts/)
for f in ["human_eval_summary.csv", "human_eval_by_lang.csv", "study_filter.csv"]:
    if (C.RESULTS / f).exists():
        print(f); display(pd.read_csv(C.RESULTS / f).round(3))
for f in ["human_eval_agreement.json", "human_eval_vs_filter.json", "study_filter.json"]:
    if (C.RESULTS / f).exists():
        print(f, json.dumps(json.load(open(C.RESULTS / f, encoding="utf-8")), ensure_ascii=False)[:800])
""")

md(r"""
### 7.3 Round 2 and the answer check
A second human round on AI / NLP / networking passages (20 items, 1–5, two raters) confirms the gap on fluency (model 4.45 vs template 2.50, p = 0.002, kappa 0.79). The model's remaining errors are mostly **wrong answers** (asks for the protocol, answers with the layer's role). The checker cannot see these: deleting the answer from the passage barely changes its score (AUROC 0.47, `scripts/answer_ablation.py`).

`qforge.answer_check` adds an **extractive reader**: a second XLM-R base fine-tuned with LoRA r16 on the training questions (`scripts/train_answer_head.py`, 84 min on CPU). Study mode drops a question when the reader confidently (P ≥ 0.4, set on validation) finds an answer sharing no word with the shown one (round-trip consistency, Alberti et al. 2019). `scripts/evaluate_answer_check.py` measures it on the model's test questions and on the human ratings.
""")
code(r"""
# Human evaluation round 2 and the answer check (results written by scripts/)
for f in ["human_eval_ce_summary.csv"]:
    if (C.RESULTS / f).exists():
        print(f); display(pd.read_csv(C.RESULTS / f).round(2))
for f in ["human_eval_ce_agreement.json", "answer_ablation.json", "answer_check.json", "answer_check_eval.json"]:
    if (C.RESULTS / f).exists():
        r = json.load(open(C.RESULTS / f, encoding="utf-8"))
        r.pop("validation_tradeoff", None); r.pop("test_flagged_examples", None)
        print(f, json.dumps(r, ensure_ascii=False)[:900])
""")

# =============================================================================
md(r"""
## 8. Demo path: automatic language detection and latency
The demo never asks for the language: `text_utils.detect_language` (Arabic-script ratio, then French vs English function words) chooses it. Here we check it on every test passage and measure the CPU-relevant latency of one question.
""")
code(r"""
# Demo path: automatic language detection on every test passage, then one French example and its speed
detected = eval_test.context.map(text_utils.detect_language)
print("language detection accuracy on test passages:", round(float((detected == eval_test.lang).mean()), 4))
display(pd.crosstab(eval_test.lang, detected, rownames=["gold"], colnames=["detected"]))
# a French passage the model never saw: the language is detected, then one question per sentence
passage = ("La photosynthèse est le processus par lequel les plantes vertes transforment l'énergie lumineuse en énergie chimique. "
           "Elle se déroule principalement dans les chloroplastes, qui contiennent de la chlorophylle.")
spans = text_utils.split_sentences(passage)
inputs = [text_utils.build_input(passage, spans, i) for i in range(len(spans))]
t0 = time.time(); qa = generator.generate(models[BEST], inputs); dt = time.time() - t0
p = checker([q for q, _ in qa], [data.window_text(x) for x in inputs])
for (q, a), pp in zip(qa, p):
    print(f"[{text_utils.detect_language(passage)}] {q}  ->  {a}   (P answerable = {pp:.2f})")
print(f"{dt/len(inputs):.2f} s per question on {jax.devices()[0].platform.upper()}")
""")

md(r"""
## 9. Conclusions and limitations
* **Main result:** the selected LoRA T5Gemma 2 (`multi_r4`) reaches ROUGE-L 0.314 on test vs 0.228 for the template (+0.087, paired bootstrap 95 % CI [0.071, 0.103]) and 0.044 for the BiLSTM, with 99 % well-formed questions and 95 % grounded answers.
* **Variations:** rank 4 and rank 8 are equivalent (difference −0.001, CI [−0.014, 0.011]), so the smaller adapter is enough. Multilingual training matters: Arabic 0.273 vs 0.174 and French 0.247 vs 0.181 for the English-only adapter. Sample-and-rerank raises answerability (0.995) but lowers ROUGE-L (0.280).
* **Answerability:** the XLM-R checker has accuracy 0.924, AUROC 0.978 and ECE 0.015, and it reacts to false premises (Mars probe). On generated questions most are accepted, so the threshold alone removes little; the study-mode filters do the main cleaning: kept questions have ROUGE-L 0.352 vs 0.243, 100 % grounded and no answer leak.
* **Humans:** model vs template fluency 2.70 vs 1.43 and relevance 2.42 vs 2.02 (both significant); questions kept by the filter score 2.59 relevance vs 1.86 for dropped ones. Agreement is moderate on fluency (kappa 0.55) and low on relevance (0.20).
* **Answer check:** a LoRA XLM-R reader (test F1 0.63) drops questions whose passage confidently gives another answer: it catches 42 % of wrong answers for 3.4 % of right ones rejected, including the wrong-answer question both round-2 raters marked down.
* **Engineering lesson:** a train/generate mismatch (`<eos>` missing from the encoder input at generation) caused 74 % empty answers; matching the training preprocessing fixed it (0.3 %).
* **Limitations:** reference metrics punish valid paraphrases; the checker is trained on gold questions; Arabic has ~1k training questions; Wikipedia ≠ school textbooks; the human study is small (3 raters, 60 items) with low agreement on relevance; a 270M model can still ask about a minor detail of a sentence; the answer check misses most wrong answers in French and Arabic.
""")
code(r"""
# Package everything needed by the CPU demo + slides
for p in ["artifacts/generator", "artifacts/answerability", "results", "figures"]:
    print(p, sorted(os.listdir(p))[:12])
import zipfile
if IN_COLAB:
    with zipfile.ZipFile("questionforge_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in ["artifacts/generator", "artifacts/answerability", "results", "figures"]:
            for root, _, fs in os.walk(p):
                for f in fs:
                    z.write(os.path.join(root, f))
if IN_COLAB and not DRY:
    from google.colab import files; files.download("questionforge_outputs.zip")
""")


def build():
    """Write the cells as a Colab notebook (GPU runtime, no outputs)."""
    nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    for kind, src, *tags in CELLS:
        cell = {"cell_type": kind, "metadata": {"tags": tags[0]} if tags else {},
                "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        nb["cells"].append(cell)
    out = Path(__file__).resolve().parents[1] / "notebooks" / "QuestionForge_Keras.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, len(CELLS), "cells")


if __name__ == "__main__":
    build()
