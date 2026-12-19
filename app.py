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
# UI: laid out like a printed revision sheet (type, rules and white space;
# one ink colour), so the questions are what the eye goes to.
# ----------------------------------------------------------------------------
st.set_page_config(page_title="QuestionForge", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none;}
.stApp {background: #EEF1F4;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1000px; background: #FFFFFF; margin-top: 2.2rem; margin-bottom: 3rem;
                  padding: 2.6rem 3.2rem 3rem; border: 1px solid #E1E5EA; border-radius: 6px;
                  box-shadow: 0 12px 32px -18px rgba(28,39,51,0.25);}
h1, h2, h3, .qf-serif {font-family: Georgia, "Times New Roman", serif; font-weight: 400;}
.qf-over {font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase; color: #1F5C6B; margin-bottom: 6px;}
.qf-head {display: flex; justify-content: space-between; align-items: baseline;
          border-bottom: 2px solid #1C2733; padding-bottom: 12px; margin-bottom: 6px;}
.qf-head h1, .qf-head h1 * {font-family: Georgia, "Times New Roman", serif !important; font-weight: 400 !important;
          font-size: 2.7rem; line-height: 1.1; margin: 0; padding: 0; color: #1C2733; letter-spacing: -0.5px;}
.qf-head > .qf-langs {font-size: 0.8rem; color: #6A737D; letter-spacing: 0.08em; text-transform: uppercase;}
.qf-lede {color: #4A5560; font-size: 1.05rem; line-height: 1.55; margin: 14px 0 30px; max-width: 660px;}
.qf-label {font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; color: #6A737D; margin-bottom: 4px;}
.qf-meta {font-size: 0.85rem; color: #6A737D; border-top: 1px solid #D9DEE3; border-bottom: 1px solid #D9DEE3;
          padding: 8px 0; margin: 22px 0 8px;}
.qf-meta b {color: #1C2733; font-weight: 600;}
ol.qf-list {list-style: none; counter-reset: q; padding: 0; margin: 8px 0 0;}
ol.qf-list > li {counter-increment: q; position: relative; padding: 20px 0 18px 56px; border-bottom: 1px solid #ECEFF2;}
ol.qf-list > li:last-child {border-bottom: none;}
ol.qf-list > li::before {content: counter(q, decimal-leading-zero); position: absolute; left: 0; top: 19px; width: 40px;
                         text-align: right; font-family: Georgia, serif; font-size: 1.25rem; color: #1F5C6B;}
ol.qf-list > li.rtl {padding: 20px 56px 18px 0; direction: rtl; text-align: right;}
ol.qf-list > li.rtl .qf-src::before {content: "";}
ol.qf-list > li.rtl .qf-scores, ol.qf-list > li.rtl summary {direction: ltr; unicode-bidi: isolate;}
ol.qf-list > li.rtl::before {left: auto; right: 0; text-align: left;}
.qf-q {font-family: Georgia, "Times New Roman", serif; font-size: 1.22rem; line-height: 1.5; color: #1C2733;}
.qf-list details {margin-top: 8px;}
.qf-list details[open] .qf-reveal {background: #F2F6F7; border-radius: 4px; padding: 10px 14px 10px; margin-top: 8px;}
.qf-list summary {cursor: pointer; font-size: 0.78rem; letter-spacing: 0.06em; text-transform: uppercase;
                  color: #1F5C6B; list-style: none; display: inline-block;}
.qf-list summary::-webkit-details-marker {display: none;}
.qf-list details[open] summary {color: #8A949E;}
.qf-a {font-size: 1.02rem; font-weight: 600; color: #134B57; margin: 0 0 4px;}
.qf-src {font-size: 0.88rem; color: #6A737D; margin: 0;}
.qf-src::before {content: "Source: ";}
.qf-scores {font-size: 0.75rem; color: #9AA3AC; margin-top: 6px; font-variant-numeric: tabular-nums;}
.stButton > button[kind="primary"] {border-radius: 3px; background: #1C2733; border-color: #1C2733;
                                    font-weight: 500; letter-spacing: 0.02em;}
.stButton > button[kind="primary"]:hover {background: #1F5C6B; border-color: #1F5C6B;}
textarea, div[data-baseweb="select"] > div {border-radius: 3px !important;}
div[data-testid="stFileUploader"] section {border-radius: 3px; background: #FAFBFC;}
section[data-testid="stSidebar"] {border-right: 1px solid #E3E7EB;}
section[data-testid="stSidebar"] .qf-method {font-size: 0.82rem; color: #4A5560; line-height: 1.5;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="qf-over">Automatic question generation for revision</div>
<div class="qf-head"><h1>QuestionForge</h1><div class="qf-langs">English · Français · العربية</div></div>
<p class="qf-lede">Paste or upload a chapter. You get short exam questions on its key points, each with
its answer and the sentence it comes from. The language is detected automatically.</p>
""", unsafe_allow_html=True)

adapters = sorted(p.name.replace(".lora.h5", "") for p in (C.ARTIFACTS / "generator").glob("*.lora.h5")
                  if not p.name.startswith("_"))
if not adapters:
    st.error("No generator adapter found in artifacts/generator/.")
    st.stop()
default_adapter = next((a for a in ("multi_r4", "multi_r8") if a in adapters), adapters[0])

with st.sidebar:
    st.markdown('<div class="qf-label">Settings</div>', unsafe_allow_html=True)
    n_q = st.slider("Questions", 3, 15, 6)
    quality = st.toggle("More candidates (slower)", value=False,
                        help="Writes 3 candidate questions per sentence instead of 1 and keeps the best. "
                             "About a minute on a laptop CPU.")
    with st.expander("Advanced"):
        tau = st.slider("Answerability threshold", 0.0, 1.0, 0.5, 0.05,
                        help="Questions the XLM-R checker finds less answerable than this are dropped. Keep 0.5.")
        adapter = st.selectbox("Generator adapter", adapters, index=adapters.index(default_adapter))
    st.markdown("""
<div class="qf-label" style="margin-top:28px">Method</div>
<div class="qf-method">
The chapter is cleaned and split into sentences, and the ones carrying the chapter's key terms are picked.
T5Gemma&nbsp;2 (fine-tuned with LoRA) writes an answer and a question for each.
Rule-based filters, an XLM-R answerability classifier and an XLM-R reader that looks the answer up
in the text remove weak questions.<br><br>Keras / KerasHub · CPU only.
</div>""", unsafe_allow_html=True)

model, (checker, reader) = load_generator(adapter), load_checker()   # warm before the first click

left, right = st.columns([3, 2], gap="large")
with right:
    st.markdown('<div class="qf-label">File</div>', unsafe_allow_html=True)
    upload = st.file_uploader("PDF, Word or text file", type=["pdf", "docx", "txt"], label_visibility="collapsed")
    st.markdown('<div class="qf-label" style="margin-top:14px">Example</div>', unsafe_allow_html=True)
    example = st.selectbox("Example", ["—"] + list(EXAMPLES), index=1, label_visibility="collapsed")
with left:
    default = read_upload(upload) if upload is not None else EXAMPLES.get(example, "")
    st.markdown('<div class="qf-label">Text</div>', unsafe_allow_html=True)
    text = st.text_area("Text", value=default, height=220, label_visibility="collapsed",
                        placeholder="Paste a chapter here.")
    go = st.button("Generate questions", type="primary")

if go and text.strip():
    from qforge import generator
    lang = text_utils.detect_language(text)
    t0 = time.time()
    k = 2 if quality else 0
    with st.spinner("Reading the chapter and writing questions…"):
        kept, cands = study.study_questions(
            study.text_from_pages([text]), n_q, lambda xs: generator.generate_candidates(model, xs, k=k), checker,
            tau=tau, reader=reader)
    st.session_state.update(kept=kept, cands=cands, lang=lang, dt=time.time() - t0,
                            n_sent=len(text_utils.split_sentences(text)))

if "kept" in st.session_state:
    from qforge.answer_check import answers_agree
    kept, cands = st.session_state["kept"], st.session_state["cands"]
    st.markdown(
        f"<div class='qf-meta'>Language <b>\u2068{LANG_NAMES[st.session_state['lang']]}\u2069</b> &nbsp;·&nbsp; "
        f"<b>{st.session_state['n_sent']}</b> sentences &nbsp;·&nbsp; <b>{len(kept)}</b> questions kept of "
        f"{len(cands)} written &nbsp;·&nbsp; {st.session_state['dt']:.1f} s</div>", unsafe_allow_html=True)
    if not kept:
        st.warning("No question passed the quality checks. Try a longer passage or a lower threshold.")

    tab_q, tab_why, tab_export = st.tabs(["Questions", "Rejected candidates", "Export"])
    with tab_q:
        items, rtl = [], " class='rtl'" if st.session_state["lang"] == "ar" else ""
        for r in kept:
            ra = r.get("reader_answer")
            agree = "reader finds the same answer" if ra and answers_agree(ra, r["answer"]) else "reader unsure"
            items.append(
                f"<li{rtl}><div class='qf-q'>{html.escape(r['question'])}</div>"
                f"<details><summary>Answer</summary><div class='qf-reveal'>"
                f"<p class='qf-a'>{html.escape(r['answer'])}</p>"
                f"<p class='qf-src'>{html.escape(r['sentence'])}</p>"
                f"<div class='qf-scores'>answerability {r['p_answerable']:.2f} · {agree}</div>"
                f"</div></details></li>")
        st.markdown(f"<ol class='qf-list'>{''.join(items)}</ol>", unsafe_allow_html=True)
    with tab_why:
        df = pd.DataFrame(cands)
        if not df.empty:
            df["verdict"] = df.reason.fillna("good, not needed (duplicate or enough questions)")
            st.caption("Every candidate the model wrote and the reason it was kept or dropped.")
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
