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

os.environ.setdefault("KERAS_BACKEND", "jax")        # Keras runs on JAX (fastest on CPU)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # hide TensorFlow log messages
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))   # so "import qforge" works

import pandas as pd
import streamlit as st

from qforge import config as C
from qforge import examples, study, text_utils

LANG_NAMES = {"en": "English", "fr": "Français", "ar": "العربية"}   # shown in the results row
EXAMPLES = examples.EXAMPLES                                           # the example chapters of the menu


# ----------------------------------------------------------------------------
# Models: loaded and warmed up once per server process (st.cache_resource), so
# the first click is as fast as the next ones.
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading T5Gemma 2 + LoRA and warming up (once per start, ~1-2 min)...")
def load_generator(adapter):
    """Load T5Gemma 2 with the chosen LoRA adapter and run it once so JAX compiles it now."""
    from qforge import generator
    rank = int(re.search(r"_r(\d+)", adapter).group(1))       # "multi_r4" -> rank 4
    model = generator.load_adapter(adapter, rank=rank, model=generator.text_only_model())
    generator.set_decoding(model, "greedy")
    # warm-up: generate on the first example so the first real click is not slow
    text = list(EXAMPLES.values())[0]
    spans = text_utils.split_sentences(text)
    warm = [text_utils.build_input(text, spans, i) for i in range(len(spans))]
    for n in (4, 8):                     # compile the usual batch sizes now
        generator.generate(model, warm[:n])
    return model


@st.cache_resource(show_spinner="Loading the XLM-R answerability checker...")
def load_checker():
    """Load the XLM-R answerability checker and the XLM-R answer reader (warmed up once)."""
    from qforge import answerability
    from qforge import answer_check
    clf = answerability.load()
    check = lambda qs, ws: answerability.predict_proba(clf, qs, ws)   # (questions, windows) -> P(answerable)
    check(["What is it?"], ["It is a test."])                         # warm-up call
    # answer check: an XLM-R reader that finds the answer in the passage
    reader = answer_check.AnswerReader().check if answer_check.exists() else None
    if reader:
        reader(["What is it?"], ["It is a test."], ["a test"])
    return check, reader


@st.cache_resource
def model_status():
    """Shared across sessions: lets the sidebar say whether the models are warm."""
    return {"loaded": False}


def load_all(adapter):
    """Load every model (cached after the first call) and mark them as ready for the sidebar."""
    model = load_generator(adapter)
    checker, reader = load_checker()
    model_status()["loaded"] = True
    return model, checker, reader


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
    # one text string per page (PDF) or one for the whole file (Word / text)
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
    """Printable HTML sheet: questions with blank lines, or (with_answers) the answer key with sources."""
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
# page style (colours, cards, pipeline strip, results row, chips, right-to-left for Arabic)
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
.qf-steps {display: grid; grid-template-columns: repeat(5, 1fr); gap: 0; margin: -4px 0 22px;
            border: 1px solid #dfe4ea; border-radius: 8px; background: white; overflow: hidden;}
.qf-step {padding: 11px 14px; border-right: 1px solid #edf0f3;}
.qf-step:last-child {border-right: none;}
.qf-step b {display: block; font-size: .7rem; letter-spacing: .07em; color: #176b66; margin-bottom: 3px;}
.qf-step span {display: block; font-size: .84rem; font-weight: 650; color: #1d2939; line-height: 1.3;}
.qf-step small {display: block; font-size: .74rem; color: #667085; margin-top: 2px; line-height: 1.35;}
.qf-flow {display: flex; align-items: stretch; gap: 0; margin: 4px 0 18px; border: 1px solid #dfe4ea;
           border-radius: 8px; background: white; overflow: hidden;}
.qf-flow div {flex: 1; padding: 12px 16px; border-right: 1px solid #edf0f3;}
.qf-flow div:last-child {border-right: none;}
.qf-flow b {display: block; font-size: 1.45rem; font-weight: 700; color: #172b3a;
            font-variant-numeric: tabular-nums; line-height: 1.15;}
.qf-flow span {font-size: .76rem; color: #667085;}
.qf-flow .qf-hi b {color: #176b66;}
.qf-rtl {direction: rtl; text-align: right;}
.qf-chips.qf-end {justify-content: flex-end;}
.qf-rtl .qf-question {font-size: 1.12rem;}
.qf-chips {display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px;}
.qf-chip {font-size: .72rem; font-weight: 600; padding: 3px 9px; border-radius: 999px;
          border: 1px solid #dfe4ea; color: #475467; background: #f8fafb; white-space: nowrap;}
.qf-chip.ok {border-color: #b9dcd6; color: #125752; background: #eef7f5;}
.qf-meter {display: inline-block; width: 46px; height: 5px; border-radius: 3px; background: #e4e9ee;
           vertical-align: middle; margin-left: 6px; overflow: hidden;}
.qf-meter i {display: block; height: 100%; background: #176b66;}
.qf-status {font-size: .8rem; padding: 8px 10px; border-radius: 7px; border: 1px solid #dfe4ea; background: white;}
.qf-status b {color: #1d2939;}
.qf-dot {display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 7px;
         vertical-align: 1px; background: #c4ccd5;}
.qf-dot.on {background: #2e9d6f;}
@media (max-width: 900px) {.qf-steps {grid-template-columns: 1fr 1fr;}}
@media (max-width: 700px) {.qf-languages {display:none;} .qf-brand {align-items:flex-start;}}
</style>
""", unsafe_allow_html=True)

# header and the 5-step pipeline strip
st.markdown("""
<div class="qf-brand">
  <div class="qf-brand-copy"><h1>QuestionForge</h1>
  <p>Generate verified revision questions from course material.</p></div>
  <div class="qf-languages">EN &nbsp;·&nbsp; FR &nbsp;·&nbsp; AR</div>
</div>
<div class="qf-steps">
  <div class="qf-step"><b>01</b><span>Detect language</span><small>English, French or Arabic, automatically</small></div>
  <div class="qf-step"><b>02</b><span>Pick key sentences</span><small>spread across the whole chapter</small></div>
  <div class="qf-step"><b>03</b><span>Write question + answer</span><small>T5Gemma 2 fine-tuned with LoRA</small></div>
  <div class="qf-step"><b>04</b><span>Check answerability</span><small>XLM-R scores every question</small></div>
  <div class="qf-step"><b>05</b><span>Verify the answer</span><small>an XLM-R reader re-finds it</small></div>
</div>
""", unsafe_allow_html=True)

# the LoRA adapters found in artifacts/generator/ (the selected multi_r4 is the default)
adapters = sorted(p.name.replace(".lora.h5", "") for p in (C.ARTIFACTS / "generator").glob("*.lora.h5")
                  if not p.name.startswith("_"))
if not adapters:
    st.error("No generator adapter found in artifacts/generator/.")
    st.stop()
default_adapter = next((a for a in ("multi_r4", "multi_r8") if a in adapters), adapters[0])

# ---------------------------------------------------------------- sidebar: settings + model status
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
    st.divider()
    # model status box with a "Load models now" button (to warm up before the demo)
    warm = model_status()["loaded"]
    st.markdown(
        f"<div class='qf-status'><span class='qf-dot{' on' if warm else ''}'></span><b>Models "
        f"{'ready' if warm else 'not loaded'}</b><br><span style='color:#667085'>"
        f"{'Each run takes about 10–30 s on CPU.' if warm else 'Loading takes 1–2 min, once per start.'}"
        "</span></div>", unsafe_allow_html=True)
    if not warm and st.button("Load models now", use_container_width=True):
        try:
            with st.spinner("Loading the models…"):
                load_all(adapter)
        except ValueError as exc:
            if "has no config.json" not in str(exc):     # only the "base model missing" error is explained
                raise
            show_missing_models_error()
            st.stop()
        st.rerun()                                        # redraw so the status says "ready"

# ---------------------------------------------------------------- input: paste, upload or example
with st.container(border=True):
    st.subheader("Create a question set")
    st.caption("Paste course material, upload a document, or use an example to preview the workflow.")
    left, right = st.columns([3, 2], gap="large")
    with right:
        upload = st.file_uploader("Upload a document", type=["pdf", "docx", "txt"],
                                  help="Supported formats: PDF, Word, and plain text.")
        example = st.selectbox("Or choose an example", ["None"] + list(EXAMPLES), index=1)
    with left:
        # an uploaded file wins over the example; the text stays editable
        default = read_upload(upload) if upload is not None else EXAMPLES.get(example, "")
        text = st.text_area("Chapter text", value=default, height=245,
                            placeholder="Paste a chapter or passage here…")
    st.caption("The first generation loads the models and can take one to two minutes on CPU.")
    go = st.button("Generate revision questions", type="primary", use_container_width=True)

# ---------------------------------------------------------------- run the pipeline
if go and text.strip():
    from qforge import generator
    lang = text_utils.detect_language(text)      # step 01: EN / FR / AR, never asked to the user
    t0 = time.time()
    k = 2 if quality else 0                      # extra sampled candidates per sentence
    try:
        with st.spinner("Loading the models, reading the chapter, and checking candidate questions…"):
            model, checker, reader = load_all(adapter)
            # steps 02-05: pick sentences, generate, filter, check answerability, verify the answer
            kept, cands = study.study_questions(
                study.text_from_pages([text]), n_q,
                lambda xs: generator.generate_candidates(model, xs, k=k), checker,
                tau=tau, reader=reader)
    except ValueError as exc:
        if "has no config.json" not in str(exc):
            raise
        show_missing_models_error()
        st.stop()
    # keep the results across Streamlit reruns (e.g. when a tab or expander is clicked)
    st.session_state.update(kept=kept, cands=cands, lang=lang, dt=time.time() - t0,
                            n_sent=len(text_utils.split_sentences(text)))
    if not st.session_state.get("warm_shown"):      # refresh the sidebar's model status once
        st.session_state["warm_shown"] = True
        st.rerun()
elif go:
    st.warning("Add some text or upload a document before generating questions.")

# ---------------------------------------------------------------- results
if "kept" in st.session_state:
    from qforge.answer_check import answers_agree
    kept, cands = st.session_state["kept"], st.session_state["cands"]
    st.markdown("## Results")
    # summary row: language, sentences, candidates, kept, time
    st.markdown(
        "<div class='qf-flow'>"
        f"<div><b>{LANG_NAMES[st.session_state['lang']]}</b><span>detected language</span></div>"
        f"<div><b>{st.session_state['n_sent']}</b><span>sentences read</span></div>"
        f"<div><b>{len(cands)}</b><span>candidate questions checked</span></div>"
        f"<div class='qf-hi'><b>{len(kept)}</b><span>questions kept</span></div>"
        f"<div><b>{st.session_state['dt']:.1f} s</b><span>processing time</span></div>"
        "</div>", unsafe_allow_html=True)
    if not kept:
        st.warning("No question passed the quality checks. Try a longer passage or a lower threshold.")

    tab_q, tab_why, tab_export = st.tabs(["Questions", "Quality review", "Export"])
    with tab_q:
        direction = "rtl" if st.session_state["lang"] == "ar" else "auto"
        rtl = " class='qf-rtl'" if direction == "rtl" else ""   # Streamlit drops dir=, so a class too
        for i, r in enumerate(kept, 1):
            # "verified" = the XLM-R reader found the same answer in the passage
            ra = r.get("reader_answer")
            verified = bool(ra and answers_agree(ra, r["answer"]))
            agree = "reader finds the same answer" if verified else "reader unsure"
            p = float(r["p_answerable"])
            # the two labels under each question: answerability score (+ bar) and reader verdict
            chips = (f"<span class='qf-chip ok'>Answerable {p:.2f}"
                     f"<span class='qf-meter'><i style='width:{p * 100:.0f}%'></i></span></span>"
                     + ("<span class='qf-chip ok'>Answer verified by the reader</span>" if verified
                        else "<span class='qf-chip'>Reader unsure</span>"))
            with st.container(border=True):
                st.markdown(
                    f"<div dir='{direction}'{rtl}><div class='qf-question-number'>Question {i:02d}</div>"
                    f"<p class='qf-question'>{html.escape(r['question'])}</p></div>"
                    f"<div class='qf-chips{' qf-end' if rtl else ''}'>{chips}</div>",
                    unsafe_allow_html=True,
                )
                with st.expander("Show answer"):
                    st.markdown(
                        f"<div dir='{direction}'{rtl}><p class='qf-answer'>{html.escape(r['answer'])}</p>"
                        f"<p class='qf-source'><b>Source:</b> {html.escape(r['sentence'])}</p>"
                        f"<p class='qf-score'>Answerability {r['p_answerable']:.2f} · {agree}</p></div>",
                        unsafe_allow_html=True,
                    )
    with tab_why:
        # every candidate with the reason it was kept or removed (from study.reject_reason)
        df = pd.DataFrame(cands)
        if not df.empty:
            df["verdict"] = df.reason.fillna("good, not needed (duplicate or enough questions)")
            st.caption("Review every generated candidate and the reason it was accepted or removed.")
            # how many candidates per reason, with a share bar
            counts = df.verdict.value_counts().rename_axis("reason").reset_index(name="candidates")
            counts["share"] = counts.candidates / counts.candidates.sum()
            st.dataframe(counts, hide_index=True, use_container_width=True, column_config={
                "share": st.column_config.ProgressColumn("share of candidates", format="percent",
                                                         min_value=0.0, max_value=1.0)})
            st.dataframe(df[["verdict", "question", "answer", "sentence"]], hide_index=True,
                         use_container_width=True)
    with tab_export:
        # download the questions as a worksheet, an answer key or a CSV
        st.caption("Printable sheets: questions with blank lines, and the answer key.")
        c1, c2, c3 = st.columns(3)
        c1.download_button("Questions (HTML)", worksheet_html(kept, False), "questions.html", "text/html",
                           use_container_width=True)
        c2.download_button("Answer key (HTML)", worksheet_html(kept, True), "answer_key.html", "text/html",
                           use_container_width=True)
        c3.download_button("CSV", pd.DataFrame(kept)[["question", "answer", "sentence"]].to_csv(index=False)
                           .encode("utf-8"), "questions.csv", "text/csv", use_container_width=True)
