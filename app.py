"""QuestionForge live demo (CPU friendly).

    streamlit run app.py

A student drops a chapter (paste, .txt, .pdf or .docx) in English, French or
Arabic -> the language is detected automatically -> study mode picks the
sentences worth revising across the chapter -> T5Gemma 2 + LoRA writes an
answer and a question for each -> weak questions are filtered out (answer not
in the text, answer given away, vague, duplicate, or judged unanswerable by the
XLM-R checker) -> the student revises with flash cards or exports a worksheet.
"""
import io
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
from qforge import study, text_utils

LANG_NAMES = {"en": "English", "fr": "Français", "ar": "العربية"}
EXAMPLES = {
    "English · biology": (
        "In this chapter we will see how cells produce energy. "
        "Cellular respiration is the process by which cells break down glucose to release energy. "
        "It takes place mainly in the mitochondria, which are often called the powerhouse of the cell. "
        "The process produces about 36 molecules of ATP for each molecule of glucose. "
        "Oxygen is needed because it accepts the electrons at the end of the electron transport chain. "
        "Without oxygen, cells switch to fermentation, which produces only 2 molecules of ATP. "
        "In 1937, Hans Krebs described the citric acid cycle, a key stage of respiration. "
        "Photosynthesis is the opposite process: green plants use light energy to make glucose in the chloroplasts."),
    "Français · histoire": (
        "Dans ce chapitre, nous étudions les débuts de la Révolution française. "
        "La Révolution française commence en 1789 avec la réunion des États généraux à Versailles. "
        "Le 14 juillet 1789, les Parisiens prennent la Bastille, une prison royale qui symbolise le pouvoir du roi. "
        "En août 1789, l'Assemblée nationale adopte la Déclaration des droits de l'homme et du citoyen. "
        "Le roi Louis XVI tente de fuir en juin 1791 mais il est arrêté à Varennes. "
        "La monarchie est abolie en septembre 1792 et la Première République est proclamée."),
    "العربية · جغرافيا": (
        "يعد نهر النيل أطول نهر في العالم، إذ يبلغ طوله حوالي 6650 كيلومترا. "
        "ينبع النيل من بحيرة فيكتوريا ويصب في البحر الأبيض المتوسط. "
        "يمر النيل عبر إحدى عشرة دولة، منها مصر والسودان وأوغندا. "
        "وقد اعتمد المصريون القدماء على فيضان النيل في الزراعة منذ آلاف السنين. "
        "وفي عام 1970 اكتمل بناء السد العالي في أسوان للتحكم في الفيضان وتوليد الكهرباء."),
}


# ----------------------------------------------------------------------------
# Models: loaded and warmed up once per server process (st.cache_resource), so
# the first click is as fast as the next ones.
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading T5Gemma 2 + LoRA and warming up (first start only, ~1-2 min)...")
def load_generator(adapter):
    from qforge import generator
    rank = int(re.search(r"_r(\d+)", adapter).group(1))
    model = generator.load_adapter(adapter, rank=rank, model=generator.text_only_model())
    generator.set_decoding(model, "greedy")
    text = list(EXAMPLES.values())[0]
    spans = text_utils.split_sentences(text)
    warm = [text_utils.build_input(text, spans, i) for i in range(len(spans))]
    for n in (4, 8):                     # compile the usual batch sizes now
        generator.generate(model, warm[:n])
    return model


@st.cache_resource(show_spinner="Loading the XLM-R answerability checker...")
def load_checker():
    from qforge import answerability
    clf = answerability.load()
    check = lambda qs, ws: answerability.predict_proba(clf, qs, ws)
    check(["What is it?"], ["It is a test."])
    return check


def read_upload(f):
    name = f.name.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(f.read())).pages)
    if name.endswith(".docx"):
        import docx
        return "\n".join(p.text for p in docx.Document(io.BytesIO(f.read())).paragraphs)
    return f.read().decode("utf-8", errors="ignore")


def clean_text(t):
    t = re.sub(r"-\n(?=\w)", "", t)            # words cut at line ends in PDFs
    t = re.sub(r"\s*\n\s*", " ", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def worksheet_html(rows, with_answers):
    items = "".join(
        f"<li dir='auto'><p>{r['question']}</p>"
        + (f"<p class='answer'>→ {r['answer']}</p><p class='src'>{r['sentence']}</p>" if with_answers
           else "<div class='blank'></div>")
        + "</li>" for r in rows)
    title = "Answer key" if with_answers else "Revision questions"
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>QuestionForge · {title}</title>"
            "<style>body{font:18px Arial,sans-serif;max-width:800px;margin:48px auto;padding:0 24px}"
            "li{padding:12px 0}.blank{height:60px;border-bottom:1px solid #ccd5d9}.answer{color:#126457}"
            ".src{color:#777;font-size:14px}</style>"
            f"</head><body><h1>QuestionForge · {title}</h1><ol>{items}</ol></body></html>")


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="QuestionForge", page_icon="❓", layout="wide")
st.title("QuestionForge")
st.caption("Revise a chapter with exam-style questions · English · Français · العربية · "
           "T5Gemma 2 + LoRA (Keras) with an XLM-R answerability check")

adapters = sorted(p.name.replace(".lora.h5", "") for p in (C.ARTIFACTS / "generator").glob("*.lora.h5")
                  if not p.name.startswith("_"))
if not adapters:
    st.error("No generator adapter found in artifacts/generator/.")
    st.stop()
default_adapter = next((a for a in ("multi_r4", "multi_r8") if a in adapters), adapters[0])

with st.sidebar:
    st.header("Settings")
    n_q = st.slider("Number of questions", 3, 15, 6)
    quality = st.toggle("Best quality (~1 min)", value=False,
                        help="Writes 3 candidate questions per sentence instead of 1 and keeps the best. "
                             "Takes about a minute on a laptop CPU; the fast mode is enough for most chapters.")
    tau = st.slider("Answerability threshold", 0.0, 1.0, 0.5, 0.05,
                    help="Questions the XLM-R checker finds less answerable than this are dropped.")
    adapter = st.selectbox("Generator adapter", adapters, index=adapters.index(default_adapter))
    example = st.selectbox("Load an example chapter", ["—"] + list(EXAMPLES))

model, checker = load_generator(adapter), load_checker()   # warm before the first click

upload = st.file_uploader("Drop your chapter (.pdf, .docx, .txt)", type=["pdf", "docx", "txt"])
default = clean_text(read_upload(upload)) if upload is not None else EXAMPLES.get(example, "")
text = st.text_area("...or paste it here", value=default, height=200)

if st.button("Make my revision questions", type="primary") and text.strip():
    from qforge import generator
    lang = text_utils.detect_language(text)
    t0 = time.time()
    k = 2 if quality else 0
    with st.spinner("Picking the key sentences and writing questions..."):
        kept, cands = study.study_questions(
            text, n_q, lambda xs: generator.generate_candidates(model, xs, k=k), checker, tau=tau)
    st.session_state.update(kept=kept, cands=cands, lang=lang, dt=time.time() - t0,
                            n_sent=len(text_utils.split_sentences(text)))

if "kept" in st.session_state:
    kept, cands = st.session_state["kept"], st.session_state["cands"]
    st.info(f"Detected language: **\u2068{LANG_NAMES[st.session_state['lang']]}\u2069** · "
            f"{st.session_state['n_sent']} sentences read · {len(kept)} questions kept out of "
            f"{len(cands)} candidates · {st.session_state['dt']:.1f} s")
    if not kept:
        st.warning("No question passed the quality checks. Try a longer passage or a lower threshold.")

    tab_cards, tab_why, tab_export = st.tabs(["Flash cards", "Why these questions?", "Export"])
    with tab_cards:
        for i, r in enumerate(kept, 1):
            with st.container(border=True):
                st.markdown(f"<div dir='auto'><b>{i}. {r['question']}</b></div>", unsafe_allow_html=True)
                with st.expander("Show answer"):
                    st.markdown(f"<div dir='auto'>✅ <b>{r['answer']}</b><br>"
                                f"<span style='color:#777'>From the text: “{r['sentence']}”</span></div>",
                                unsafe_allow_html=True)
                st.progress(r["p_answerable"], text=f"answerable: {r['p_answerable']:.0%}")
    with tab_why:
        st.write("Every candidate the model wrote, and why it was kept or dropped.")
        df = pd.DataFrame(cands)
        if not df.empty:
            df["verdict"] = df.reason.fillna("good, but a duplicate or not needed")
            st.bar_chart(df.verdict.value_counts())
            st.dataframe(df[["verdict", "question", "answer", "sentence"]], hide_index=True,
                         use_container_width=True)
    with tab_export:
        c1, c2, c3 = st.columns(3)
        c1.download_button("Questions (HTML)", worksheet_html(kept, False), "questions.html", "text/html")
        c2.download_button("Answer key (HTML)", worksheet_html(kept, True), "answer_key.html", "text/html")
        c3.download_button("CSV", pd.DataFrame(kept)[["question", "answer", "sentence"]].to_csv(index=False)
                           .encode("utf-8"), "questions.csv", "text/csv")
