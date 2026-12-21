"""Builds notebooks/QuestionForge_demo_colab.ipynb: a short notebook that runs the
trained system (no training) on example chapters or your own chapter, in Colab.
Run:  python tools/build_demo_notebook.py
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


md(r"""
# QuestionForge · quick demo (about 5 minutes, no training)
**NLP Final Project 05: Automatic Question Generation** · Jovani Bou Khalil · Ziad Boutros · Ralph Alpha · Matteo Luca Homsy

This notebook loads the **already trained** system from the GitHub repository and turns a chapter into revision questions:
T5Gemma 2 + LoRA writes an answer and a question for the key sentences, study mode filters weak questions, and the XLM-R checker scores answerability. The language (English, French or Arabic) is detected automatically.

The full pipeline (data, baselines, training, evaluation) is in `notebooks/QuestionForge_Keras.ipynb` (≈ 1 h on a T4).

**Before running**
1. *Runtime → Change runtime type → T4 GPU* (a CPU runtime also works, just slower).
2. The base model is gated: accept the Gemma license once at <https://www.kaggle.com/models/keras/t5gemma-2>, then add your Kaggle token in the 🔑 *Secrets* panel: `KAGGLE_API_TOKEN` (new tokens, start with `KGAT_`) or `KAGGLE_USERNAME` + `KAGGLE_KEY` (legacy `kaggle.json`). Turn on *Notebook access* for them.
3. *Runtime → Run all*. The first run downloads the base models (≈ 5 GB, a few minutes).
""")

md("## 1. Setup")
code(r"""
# Colab: clone the repository, install the requirements, read the Kaggle secrets
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
REPO = "https://github.com/JovaniBouKhalil/Top-Q.git"
if IN_COLAB:
    if os.path.basename(os.getcwd()) != "Top-Q":
        if not os.path.exists("Top-Q"):
            subprocess.run(["git", "clone", "-q", REPO], check=True)
        os.chdir("Top-Q")
    subprocess.run(["git", "pull", "-q"])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt", "pypdf", "python-docx"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kagglehub"], check=True)
    from google.colab import userdata
    found = []
    for k in ["KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"]:
        try:
            os.environ[k] = userdata.get(k); found.append(k)
        except Exception:
            pass
    print("Kaggle secrets found:", found or "NONE - add them in the key icon (Secrets) panel")
    os.environ["DISABLE_COLAB_CACHE"] = "true"     # download with our token, not Colab's Kaggle mount
os.environ["KERAS_BACKEND"] = "jax"
sys.path.insert(0, "src")
for _m in [m for m in sys.modules if m == "qforge" or m.startswith("qforge.")]:
    del sys.modules[_m]
""")

md("## 2. Load the trained models\nThe LoRA adapter (2 MB) and the checker head (16 MB) come from the repository; the base models are downloaded once.")
code(r"""
# load the selected generator (T5Gemma 2 + multi_r4 LoRA), the XLM-R checker and the answer reader
import time, json
import pandas as pd
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")          # TF only does text preprocessing; keep the GPU for JAX
from qforge import config as C, examples, study, text_utils, generator, answerability

t0 = time.time()
SELECTED = json.load(open(C.RESULTS / "cpu_reevaluation.json"))["selected"]   # chosen on validation: multi_r4
model = generator.load_adapter(SELECTED, rank=int(SELECTED.split("_r")[1]), model=generator.text_only_model())
generator.set_decoding(model, "greedy")
clf = answerability.load()
checker = lambda qs, ws: answerability.predict_proba(clf, qs, ws)
from qforge import answer_check
reader = answer_check.AnswerReader().check if answer_check.exists() else None   # answer-check reader
print(f"loaded {SELECTED} + XLM-R checker in {time.time() - t0:.0f} s")
""")

md("## 3. Revision questions for a chapter")
code(r"""
LANG = {"en": "English", "fr": "Français", "ar": "العربية"}
pd.set_option("display.max_colwidth", 110)


# revise(): run study mode on a chapter and print the kept questions (optionally the rejected ones)
def revise(chapter, n=6, show_rejected=False):
    text = study.text_from_pages([chapter])
    t0 = time.time()
    kept, cands = study.study_questions(text, n, lambda xs: generator.generate_candidates(model, xs, k=0),
                                        checker, tau=0.5, reader=reader)
    print(f"Detected language: {LANG[text_utils.detect_language(text)]} · {len(kept)} questions kept "
          f"out of {len(cands)} candidates · {time.time() - t0:.1f} s\n")
    for i, c in enumerate(kept, 1):
        print(f"{i}. {c['question']}\n   → {c['answer']}   (answerable: {c['p_answerable']:.0%})\n")
    if show_rejected:
        rej = [c for c in cands if c["reason"] not in (None, "kept")]
        if rej:
            display(pd.DataFrame(rej)[["reason", "question", "answer"]])
        else:
            print("(no candidate was rejected)")
    return kept


# one run per example chapter (English, French, Arabic)
for name, chapter in examples.EXAMPLES.items():
    print("=" * 20, name, "=" * 20)
    revise(chapter)
""")

md("## 4. Why some questions were rejected\nStudy mode drops questions whose answer is not in their own sentence, that give their answer away, that are vague (\"this structure\"), whose answer has the wrong type (not a number for *how many*), or that the checker finds unanswerable.")
code(r"""
# the Arabic example, with the table of rejected candidates and their reasons
_ = revise(examples.EXAMPLES["العربية · جغرافيا"], n=5, show_rejected=True)
""")

md("## 5. Try your own chapter\nPaste a chapter between the triple quotes (English, French or Arabic), or set `UPLOAD = True` to upload a PDF / Word / text file.")
code(r'''
# your own chapter: edit CHAPTER, or set UPLOAD = True to upload a file
UPLOAD = False
CHAPTER = """
The Transformer is a neural architecture for sequences that was introduced by Vaswani and colleagues in 2017.
It replaces recurrence with self-attention, which lets every word look at every other word of the sentence in one step.
Positional encodings are added to the word embeddings so that the model knows the order of the words.
Models such as BERT use only the encoder of the Transformer, while GPT models use only the decoder.
"""
if UPLOAD and IN_COLAB:
    import io
    from google.colab import files
    name, data = next(iter(files.upload().items()))
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        pages = [p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages]
    elif name.lower().endswith(".docx"):
        import docx
        pages = ["\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)]
    else:
        pages = [data.decode("utf-8", errors="ignore")]
    CHAPTER = study.text_from_pages(pages)
_ = revise(CHAPTER, n=6, show_rejected=True)
''')


def build():
    """Write the cells as a Colab notebook (GPU runtime, no outputs)."""
    nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    out = Path(__file__).resolve().parents[1] / "notebooks" / "QuestionForge_demo_colab.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, len(nb["cells"]), "cells")


if __name__ == "__main__":
    build()
