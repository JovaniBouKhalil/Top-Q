"""QuestionForge live demo (CPU friendly).

    streamlit run app.py

A student drops a chapter (paste, .txt, .pdf or .docx) in English, French or
Arabic -> the language is detected automatically -> study mode picks the
sentences worth revising across the chapter -> T5Gemma 2 + LoRA writes an
answer and a question for each -> weak questions are filtered out (answer not
in the text, answer given away, vague, duplicate, or judged unanswerable by the
XLM-R checker) -> the student revises with flash cards or exports a worksheet.
"""
import html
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
from qforge import examples, study, text_utils

LANG_NAMES = {"en": "English", "fr": "Français", "ar": "العربية"}
EXAMPLES = examples.EXAMPLES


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
    from qforge import answer_check
    clf = answerability.load()
    check = lambda qs, ws: answerability.predict_proba(clf, qs, ws)
    check(["What is it?"], ["It is a test."])
    # answer check: an XLM-R reader that finds the answer in the passage
    reader = answer_check.AnswerReader().check if answer_check.exists() else None
    if reader:
        reader(["What is it?"], ["It is a test."], ["a test"])
    return check, reader


def show_missing_models_error():
    """Explain the offline demo-model requirement without exposing a traceback."""
    st.error("The base NLP models are not installed yet.", icon="📦")
    st.markdown(
        "QuestionForge includes the small fine-tuned adapters, but they still need the two base models. "
        "Extract **`QuestionForge_demo_models.zip`** into the project’s **`Top-Q`** folder."
    )
    st.code(
        "Top-Q\\artifacts\\t5gemma2_text_only\\model.weights.h5\n"
        "Top-Q\\artifacts\\xlm_roberta_base_multi\\model.weights.h5",
        language=None,
    )
    st.caption(
        "If the extracted files are under Top-Q\\QuestionForge_demo_models\\artifacts, move those "
        "two model folders into Top-Q\\artifacts and restart the app."
    )


def read_upload(f):
    """Uploaded file -> clean sentences, one per line (see study.text_from_pages)."""
    name = f.name.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        pages = [p.extract_text() or "" for p in PdfReader(io.BytesIO(f.read())).pages]
    elif name.endswith(".docx"):
        import docx
        pages = ["\n".join(p.text for p in docx.Document(io.BytesIO(f.read())).paragraphs)]
    else:
        pages = [f.read().decode("utf-8", errors="ignore")]
    return study.text_from_pages(pages)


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
st.set_page_config(page_title="QuestionForge", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
#MainMenu, footer, [data-testid="stDecoration"] {display: none;}
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"] {display: none;}
:root {color-scheme: light;}
.stApp {background: #f6f7f9; color: #1d2939;}
header[data-testid="stHeader"] {background: transparent;}
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 1080px; padding-top: 1.25rem !important; padding-bottom: 4rem;
}
h1, h2, h3 {letter-spacing: -.02em;}
.qf-brand {display: flex; align-items: center; gap: 14px; padding: 4px 0 12px; margin-bottom: 18px;}
.qf-brand-copy {flex: 1;}
.qf-brand h1 {font-size: 1.45rem; line-height: 1.2; margin: 0; color: #172b3a;}
.qf-brand p {font-size: .86rem; color: #667085; margin: 3px 0 0;}
.qf-languages {font-size: .74rem; color: #667085; letter-spacing: .06em; white-space: nowrap;}
.qf-label {font-size: .74rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
           color: #667085; margin-bottom: 6px;}
.qf-question-number {font-size: .7rem; font-weight: 700; color: #667085; letter-spacing: .07em;
                     text-transform: uppercase; margin-bottom: 6px;}
.qf-question {font-size: 1.03rem; line-height: 1.5; color: #1d2939; font-weight: 650; margin: 0;}
.qf-answer {font-size: 1rem; font-weight: 650; color: #184d4a; margin: 0 0 7px;}
.qf-source {font-size: .84rem; color: #667085; margin: 0 0 5px; line-height: 1.5;}
.qf-score {font-size: .73rem; color: #8b95a3; margin: 0; font-variant-numeric: tabular-nums;}
.stButton > button[kind="primary"] {border-radius: 6px; background: #176b66; border-color: #176b66;
                                    min-height: 2.75rem; font-weight: 650;}
.stButton > button[kind="primary"]:hover {background: #125752; border-color: #125752;}
textarea, div[data-baseweb="select"] > div {border-radius: 7px !important;}
div[data-testid="stFileUploader"] section {border-radius: 7px; background: #fbfcfd;}
div[data-testid="stVerticalBlockBorderWrapper"] {background: white; border-color: #dfe4ea; border-radius: 8px;}
div[data-testid="stMetric"] {background: white; border: 1px solid #dfe4ea; border-radius: 7px; padding: 12px 14px;}
section[data-testid="stSidebar"] {border-right: 1px solid #dfe4ea; background: #f2f4f7;}
section[data-testid="stSidebar"] .qf-method {font-size: .8rem; color: #667085; line-height: 1.55;}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding: 0 1.5rem 1rem !important; overflow: hidden !important;
    scrollbar-width: none; scrollbar-gutter: auto;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar {display: none;}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    height: 3.5rem; margin-bottom: .25rem; min-height: 3.5rem;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top: 0;}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .65rem;}
section[data-testid="stSidebar"] hr {margin: .2rem 0;}
@media (max-width: 700px) {.qf-languages {display:none;} .qf-brand {align-items:flex-start;}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="qf-brand">
  <div class="qf-brand-copy"><h1>QuestionForge</h1>
  <p>Generate verified revision questions from course material.</p></div>
  <div class="qf-languages">EN &nbsp;·&nbsp; FR &nbsp;·&nbsp; AR</div>
</div>
""", unsafe_allow_html=True)

adapters = sorted(p.name.replace(".lora.h5", "") for p in (C.ARTIFACTS / "generator").glob("*.lora.h5")
                  if not p.name.startswith("_"))
if not adapters:
    st.error("No generator adapter found in artifacts/generator/.")
    st.stop()
default_adapter = next((a for a in ("multi_r4", "multi_r8") if a in adapters), adapters[0])

with st.sidebar:
    st.markdown("### Settings")
    st.caption("Configure the output before generating.")
    n_q = st.slider("Number of questions", 3, 15, 6)
    quality = st.toggle("Generate extra candidates", value=False,
                        help="Writes three candidates per sentence and keeps the strongest. This takes longer on CPU.")
    with st.expander("Advanced settings", expanded=True):
        tau = st.slider("Answerability threshold", 0.0, 1.0, 0.5, 0.05,
                        help="Candidates below this score are removed. The recommended value is 0.5.")
        adapter = st.selectbox("Model adapter", adapters, index=adapters.index(default_adapter))
    st.caption("T5Gemma 2 + LoRA generates candidates. Rule-based and XLM-R checks remove weak results.")

with st.container(border=True):
    st.subheader("Create a question set")
    st.caption("Paste course material, upload a document, or use an example to preview the workflow.")
    left, right = st.columns([3, 2], gap="large")
    with right:
        upload = st.file_uploader("Upload a document", type=["pdf", "docx", "txt"],
                                  help="Supported formats: PDF, Word, and plain text.")
        example = st.selectbox("Or choose an example", ["None"] + list(EXAMPLES), index=1)
    with left:
        default = read_upload(upload) if upload is not None else EXAMPLES.get(example, "")
        text = st.text_area("Chapter text", value=default, height=245,
                            placeholder="Paste a chapter or passage here…")
    st.caption("The first generation loads the models and can take one to two minutes on CPU.")
    go = st.button("Generate revision questions", type="primary", use_container_width=True)

if go and text.strip():
    from qforge import generator
    lang = text_utils.detect_language(text)
    t0 = time.time()
    k = 2 if quality else 0
    try:
        with st.spinner("Loading the models, reading the chapter, and checking candidate questions…"):
            model = load_generator(adapter)
            checker, reader = load_checker()
            kept, cands = study.study_questions(
                study.text_from_pages([text]), n_q,
                lambda xs: generator.generate_candidates(model, xs, k=k), checker,
                tau=tau, reader=reader)
    except ValueError as exc:
        if "has no config.json" not in str(exc):
            raise
        show_missing_models_error()
        st.stop()
    st.session_state.update(kept=kept, cands=cands, lang=lang, dt=time.time() - t0,
                            n_sent=len(text_utils.split_sentences(text)))
elif go:
    st.warning("Add some text or upload a document before generating questions.")

if "kept" in st.session_state:
    from qforge.answer_check import answers_agree
    kept, cands = st.session_state["kept"], st.session_state["cands"]
    st.markdown("## Results")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Language", LANG_NAMES[st.session_state["lang"]])
    m2.metric("Sentences", st.session_state["n_sent"])
    m3.metric("Questions kept", f"{len(kept)} of {len(cands)}")
    m4.metric("Processing time", f"{st.session_state['dt']:.1f} s")
    if not kept:
        st.warning("No question passed the quality checks. Try a longer passage or a lower threshold.")

    tab_q, tab_why, tab_export = st.tabs(["Questions", "Quality review", "Export"])
    with tab_q:
        direction = "rtl" if st.session_state["lang"] == "ar" else "auto"
        for i, r in enumerate(kept, 1):
            ra = r.get("reader_answer")
            agree = "reader finds the same answer" if ra and answers_agree(ra, r["answer"]) else "reader unsure"
            with st.container(border=True):
                st.markdown(
                    f"<div dir='{direction}'><div class='qf-question-number'>Question {i:02d}</div>"
                    f"<p class='qf-question'>{html.escape(r['question'])}</p></div>",
                    unsafe_allow_html=True,
                )
                with st.expander("Show answer"):
                    st.markdown(
                        f"<div dir='{direction}'><p class='qf-answer'>{html.escape(r['answer'])}</p>"
                        f"<p class='qf-source'><b>Source:</b> {html.escape(r['sentence'])}</p>"
                        f"<p class='qf-score'>Answerability {r['p_answerable']:.2f} · {agree}</p></div>",
                        unsafe_allow_html=True,
                    )
    with tab_why:
        df = pd.DataFrame(cands)
        if not df.empty:
            df["verdict"] = df.reason.fillna("good, not needed (duplicate or enough questions)")
            st.caption("Review every generated candidate and the reason it was accepted or removed.")
            counts = df.verdict.value_counts().rename_axis("reason").reset_index(name="candidates")
            st.dataframe(counts, hide_index=True, use_container_width=True)
            st.dataframe(df[["verdict", "question", "answer", "sentence"]], hide_index=True,
                         use_container_width=True)
    with tab_export:
        st.caption("Printable sheets: questions with blank lines, and the answer key.")
        c1, c2, c3 = st.columns(3)
        c1.download_button("Questions (HTML)", worksheet_html(kept, False), "questions.html", "text/html",
                           use_container_width=True)
        c2.download_button("Answer key (HTML)", worksheet_html(kept, True), "answer_key.html", "text/html",
                           use_container_width=True)
        c3.download_button("CSV", pd.DataFrame(kept)[["question", "answer", "sentence"]].to_csv(index=False)
                           .encode("utf-8"), "questions.csv", "text/csv", use_container_width=True)
