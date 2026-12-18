"""QuestionForge live demo (CPU friendly).

    streamlit run app.py

Paste or upload a passage in English, French or Arabic -> the language is
detected automatically -> informative sentences are highlighted one by one ->
T5Gemma 2 + LoRA writes a question and its answer for each -> the XLM-R
checker scores answerability -> the teacher keeps / exports the good ones.
"""
import os
import re
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import pandas as pd
import streamlit as st

from qforge import config as C
from qforge import text_utils
from qforge.data import window_text
from qforge.metrics import answer_grounded, answer_leak, relevance, well_formed

LANG_NAMES = {"en": "English", "fr": "Français", "ar": "العربية"}
EXAMPLES = {
    "English": ("Photosynthesis is the process by which green plants convert light energy into chemical energy. "
                "It takes place mainly in the chloroplasts, which contain the green pigment chlorophyll. "
                "In 1779, Jan Ingenhousz showed that plants need sunlight to produce oxygen. "
                "The glucose produced is used by the plant for growth and stored as starch."),
    "Français": ("La Révolution française commence en 1789 avec la réunion des États généraux à Versailles. "
                 "Le 14 juillet 1789, les Parisiens prennent la Bastille, une prison royale. "
                 "La monarchie est abolie en septembre 1792 et la Première République est proclamée."),
    "العربية": ("يعد نهر النيل أطول نهر في العالم، إذ يبلغ طوله حوالي 6650 كيلومترا. "
                "ينبع النيل من بحيرة فيكتوريا ويصب في البحر الأبيض المتوسط. "
                "وقد اعتمد المصريون القدماء على فيضان النيل في الزراعة منذ آلاف السنين."),
}


# ----------------------------------------------------------------------------
# Models are loaded once per server process (st.cache_resource)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading T5Gemma 2 + LoRA adapter (first time only)...")
def load_generator(adapter):
    from qforge import generator
    rank = int(re.search(r"_r(\d+)", adapter).group(1))
    model = generator.load_adapter(adapter, rank=rank, model=generator.text_only_model())
    generator.set_decoding(model, "greedy")
    return model


@st.cache_resource(show_spinner="Loading the XLM-R answerability checker...")
def load_checker():
    from qforge import answerability
    clf = answerability.load()
    return lambda qs, ws: answerability.predict_proba(clf, qs, ws)


def pick_sentences(passage, k):
    """Choose up to k informative sentences: long enough, preferring ones that
    contain numbers or names (more factual), kept in reading order."""
    spans = text_utils.split_sentences(passage)
    scored = []
    for i, (s, e) in enumerate(spans):
        sent = passage[s:e]
        n_words = len(sent.split())
        if n_words < 5:
            continue
        score = min(n_words, 30) / 30 + 0.5 * bool(re.search(r"\d", sent)) + \
            0.3 * len(re.findall(r"\b[A-Z][a-z]+", sent[1:])) / 3
        scored.append((score, i))
    chosen = sorted(i for _, i in sorted(scored, reverse=True)[:k])
    return spans, chosen


def worksheet_html(rows, with_answers):
    items = "".join(
        f"<li dir='auto'><p>{r['question']}</p>"
        + (f"<p class='answer'>→ {r['answer']}</p>" if with_answers else "<div class='blank'></div>")
        + "</li>" for r in rows)
    title = "Answer key" if with_answers else "Worksheet"
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>QuestionForge · {title}</title>"
            "<style>body{font:18px Arial,sans-serif;max-width:800px;margin:48px auto;padding:0 24px}"
            "li{padding:12px 0}.blank{height:60px;border-bottom:1px solid #ccd5d9}.answer{color:#126457}</style>"
            f"</head><body><h1>QuestionForge · {title}</h1><p>Name / Nom / الاسم: ____________________</p>"
            f"<ol>{items}</ol></body></html>")


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="QuestionForge", page_icon="❓", layout="wide")
st.title("QuestionForge")
st.caption("Multilingual question generation · T5Gemma 2 + LoRA (Keras) · XLM-R answerability check")

adapters = sorted(p.name.replace(".lora.h5", "") for p in (C.ARTIFACTS / "generator").glob("*.lora.h5")
                  if not p.name.startswith("_"))
if not adapters:
    st.error("No generator adapter found in artifacts/generator/. Run the Colab notebook first "
             "and copy its artifacts/ folder into this repository.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    adapter = st.selectbox("Generator adapter", adapters,
                           index=adapters.index("multi_r8") if "multi_r8" in adapters else 0)
    n_q = st.slider("Number of questions", 1, 10, 4)
    mode = st.radio("Mode", ["Fast (greedy)", "Best of 4 (re-ranked by checker)"],
                    help="Best of 4 samples 4 questions per sentence and keeps the one the checker "
                         "finds most answerable: better quality, about 4x slower.")
    tau = st.slider("Answerability threshold", 0.0, 1.0, 0.5, 0.05)
    example = st.selectbox("Load an example", ["—"] + list(EXAMPLES))

default = EXAMPLES.get(example, "")
passage = st.text_area("Passage (English, French or Arabic)", value=default, height=180)
upload = st.file_uploader("...or upload a .txt file", type=["txt"])
if upload is not None:
    passage = upload.read().decode("utf-8", errors="ignore")

if st.button("Generate questions", type="primary") and passage.strip():
    lang = text_utils.detect_language(passage)
    st.info(f"Detected language: **{LANG_NAMES[lang]}**")
    from qforge import generator
    model, checker = load_generator(adapter), load_checker()
    spans, chosen = pick_sentences(passage, n_q)
    if not chosen:
        st.warning("The passage is too short: write at least one sentence of five words or more.")
        st.stop()
    inputs = [text_utils.build_input(passage, spans, i) for i in chosen]
    windows = [window_text(x) for x in inputs]
    t0 = time.time()
    if mode.startswith("Best"):
        qa, _ = generator.generate_reranked(model, inputs, windows, checker, k=4)
    else:
        qa = generator.generate(model, inputs)
    p = checker([q for q, _ in qa], windows)
    dt = time.time() - t0
    rows = []
    for i, ((q, a), pp, w) in enumerate(zip(qa, p, windows)):
        sent = text_utils.highlighted_sentence(inputs[i])
        rows.append(dict(keep=bool(pp >= tau), question=q, answer=a, p_answerable=round(float(pp), 3),
                         relevance=round(relevance(q, w), 2), grounded=bool(answer_grounded(a, w)),
                         leak=bool(answer_leak(q, a)), well_formed=bool(well_formed(q)), source_sentence=sent))
    st.session_state["rows"] = rows
    st.session_state["timing"] = f"{len(rows)} questions in {dt:.1f} s ({dt / len(rows):.2f} s/question)"

if "rows" in st.session_state:
    st.caption(st.session_state["timing"])
    df = pd.DataFrame(st.session_state["rows"])
    edited = st.data_editor(
        df, hide_index=True, use_container_width=True,
        column_config={"keep": st.column_config.CheckboxColumn("Keep"),
                       "p_answerable": st.column_config.ProgressColumn("P(answerable)", min_value=0, max_value=1),
                       "source_sentence": st.column_config.TextColumn("Source sentence", width="large")},
        disabled=["p_answerable", "relevance", "grounded", "leak", "well_formed", "source_sentence"])
    kept = edited[edited.keep].to_dict("records")
    st.write(f"**{len(kept)}** question(s) selected for export.")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Worksheet (HTML)", worksheet_html(kept, False), "worksheet.html", "text/html")
    c2.download_button("Answer key (HTML)", worksheet_html(kept, True), "answer_key.html", "text/html")
    c3.download_button("CSV", edited.to_csv(index=False).encode("utf-8"), "questions.csv", "text/csv")
