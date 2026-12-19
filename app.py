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
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="QuestionForge", page_icon="❓", layout="wide")
st.markdown("""
<style>
#MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
.block-container {padding-top: 1.6rem; max-width: 1180px;}
.qf-hero {background: #1B2A41; color: #fff; border-radius: 18px; padding: 28px 34px 24px; margin-bottom: 22px;}
.qf-hero h1 {color: #fff; font-size: 2.4rem; margin: 0 0 4px; letter-spacing: -0.5px;}
.qf-hero p {color: #C9D6E3; font-size: 1.05rem; margin: 0 0 18px;}
.qf-steps {display: flex; flex-wrap: wrap; gap: 8px; align-items: center;}
.qf-step {background: rgba(255,255,255,0.09); border: 1px solid rgba(255,255,255,0.16); color: #fff;
          border-radius: 999px; padding: 5px 13px; font-size: 0.86rem;}
.qf-step b {color: #7FD1DC; margin-right: 6px;}
.qf-arrow {color: #7FD1DC; font-size: 0.9rem;}
.qf-langs {float: right; margin-top: 6px;}
.qf-lang {display: inline-block; background: #2A7F8E; color: #fff; border-radius: 8px; padding: 3px 10px;
          margin-left: 6px; font-size: 0.85rem; font-weight: 600;}
.qf-stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 6px 0 18px;}
.qf-stat {background: #fff; border-radius: 14px; padding: 14px 18px; box-shadow: 0 1px 3px rgba(27,42,65,0.08);}
.qf-stat .v {font-size: 1.7rem; font-weight: 700; color: #2A7F8E; line-height: 1.2;}
.qf-stat .l {font-size: 0.85rem; color: #5B6B7D;}
.qf-card {background: #fff; border-radius: 14px; padding: 16px 20px 12px; margin-bottom: 12px;
          box-shadow: 0 1px 3px rgba(27,42,65,0.08);}
.qf-q {display: flex; gap: 14px; align-items: flex-start;}
.qf-num {flex: none; width: 34px; height: 34px; border-radius: 50%; background: #E3F1F3; color: #2A7F8E;
         font-weight: 700; display: flex; align-items: center; justify-content: center;}
.qf-qtext {font-size: 1.12rem; font-weight: 600; color: #1B2A41; padding-top: 4px; flex: 1;}
.qf-card details {margin: 10px 0 2px 48px;}
.qf-card summary {cursor: pointer; color: #2A7F8E; font-weight: 600; font-size: 0.92rem; list-style: none;}
.qf-card summary::-webkit-details-marker {display: none;}
.qf-card summary::before {content: "▸ "; } .qf-card details[open] summary::before {content: "▾ ";}
.qf-ans {font-size: 1.05rem; font-weight: 700; color: #126457; margin: 8px 0 4px;}
.qf-src {color: #6B7785; font-size: 0.9rem; font-style: italic;}
.qf-meter {margin: 10px 0 0 48px; display: flex; align-items: center; gap: 10px; font-size: 0.8rem; color: #6B7785;}
.qf-bar {flex: none; width: 140px; height: 6px; background: #E8EDF1; border-radius: 999px; overflow: hidden;}
.qf-bar span {display: block; height: 100%; background: #2A7F8E;}
.qf-ok {color: #126457; font-weight: 600;}
div[data-testid="stFileUploader"] section {border-radius: 14px; border: 2px dashed #B9CBD6; background: #fff;}
.stButton > button[kind="primary"] {border-radius: 12px; padding: 0.6rem 1.4rem; font-weight: 700; font-size: 1.05rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="qf-hero">
  <div class="qf-langs"><span class="qf-lang">EN</span><span class="qf-lang">FR</span><span class="qf-lang">AR</span></div>
  <h1>QuestionForge</h1>
  <p>Drop a chapter, get exam-style revision questions with their answers. The language is detected for you.</p>
  <div class="qf-steps">
    <span class="qf-step"><b>1</b>Detect language</span><span class="qf-arrow">→</span>
    <span class="qf-step"><b>2</b>Pick key sentences</span><span class="qf-arrow">→</span>
    <span class="qf-step"><b>3</b>T5Gemma 2 + LoRA writes</span><span class="qf-arrow">→</span>
    <span class="qf-step"><b>4</b>Filters + XLM-R checker</span><span class="qf-arrow">→</span>
    <span class="qf-step"><b>5</b>Reader verifies the answer</span>
  </div>
</div>
""", unsafe_allow_html=True)

adapters = sorted(p.name.replace(".lora.h5", "") for p in (C.ARTIFACTS / "generator").glob("*.lora.h5")
                  if not p.name.startswith("_"))
if not adapters:
    st.error("No generator adapter found in artifacts/generator/.")
    st.stop()
default_adapter = next((a for a in ("multi_r4", "multi_r8") if a in adapters), adapters[0])

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    n_q = st.slider("Number of questions", 3, 15, 6)
    quality = st.toggle("Best quality (~1 min)", value=False,
                        help="Writes 3 candidate questions per sentence instead of 1 and keeps the best. "
                             "Takes about a minute on a laptop CPU; the fast mode is enough for most chapters.")
    with st.expander("Advanced"):
        tau = st.slider("Answerability threshold", 0.0, 1.0, 0.5, 0.05,
                        help="Questions the XLM-R checker finds less answerable than this are dropped. Keep 0.5.")
        adapter = st.selectbox("Generator adapter", adapters, index=adapters.index(default_adapter))
    st.markdown("---")
    st.caption("T5Gemma 2 (270M + 270M) with LoRA, XLM-R answerability checker and answer reader · "
               "Keras / KerasHub · runs on a laptop CPU")

model, (checker, reader) = load_generator(adapter), load_checker()   # warm before the first click

left, right = st.columns([3, 2], gap="large")
with right:
    st.markdown("#### 📄 File")
    upload = st.file_uploader("PDF, Word or text file", type=["pdf", "docx", "txt"], label_visibility="collapsed")
    example = st.selectbox("…or try an example", ["—"] + list(EXAMPLES))
with left:
    default = read_upload(upload) if upload is not None else EXAMPLES.get(example, "")
    st.markdown("#### ✍️ Text")
    text = st.text_area("Paste text", value=default, height=230, label_visibility="collapsed",
                        placeholder="Paste a chapter here, upload a file, or pick an example on the right.")
go = st.button("✨ Make my revision questions", type="primary", use_container_width=True)

if go and text.strip():
    from qforge import generator
    lang = text_utils.detect_language(text)
    t0 = time.time()
    k = 2 if quality else 0
    with st.spinner("Picking the key sentences and writing questions..."):
        kept, cands = study.study_questions(
            study.text_from_pages([text]), n_q, lambda xs: generator.generate_candidates(model, xs, k=k), checker,
            tau=tau, reader=reader)
    st.session_state.update(kept=kept, cands=cands, lang=lang, dt=time.time() - t0,
                            n_sent=len(text_utils.split_sentences(text)))

if "kept" in st.session_state:
    kept, cands = st.session_state["kept"], st.session_state["cands"]
    st.markdown(f"""
<div class="qf-stats">
  <div class="qf-stat"><div class="v">\u2068{LANG_NAMES[st.session_state['lang']]}\u2069</div><div class="l">language detected</div></div>
  <div class="qf-stat"><div class="v">{st.session_state['n_sent']}</div><div class="l">sentences read</div></div>
  <div class="qf-stat"><div class="v">{len(kept)} <span style="font-size:1rem;color:#5B6B7D">/ {len(cands)}</span></div><div class="l">questions kept / written</div></div>
  <div class="qf-stat"><div class="v">{st.session_state['dt']:.0f} s</div><div class="l">on this laptop's CPU</div></div>
</div>""", unsafe_allow_html=True)
    if not kept:
        st.warning("No question passed the quality checks. Try a longer passage or a lower threshold.")

    tab_cards, tab_why, tab_export = st.tabs(["🃏 Flash cards", "🔍 Why these questions?", "⬇️ Export"])
    with tab_cards:
        for i, r in enumerate(kept, 1):
            p = r["p_answerable"]
            from qforge.answer_check import answers_agree
            verified = bool(r.get("reader_answer")) and answers_agree(r["reader_answer"], r["answer"])
            st.markdown(f"""
<div class="qf-card" dir="auto">
  <div class="qf-q"><div class="qf-num">{i}</div><div class="qf-qtext">{html.escape(r['question'])}</div></div>
  <details><summary>Show answer</summary>
    <div class="qf-ans">{html.escape(r['answer'])}</div>
    <div class="qf-src">From the text: “{html.escape(r['sentence'])}”</div>
  </details>
  <div class="qf-meter"><span class="qf-bar"><span style="width:{p * 100:.0f}%"></span></span>
    answerable {p:.0%}{' · <span class="qf-ok">✓ answer verified</span>' if verified else ''}</div>
</div>""", unsafe_allow_html=True)
    with tab_why:
        st.write("Every candidate the model wrote, and why it was kept or dropped.")
        df = pd.DataFrame(cands)
        if not df.empty:
            df["verdict"] = df.reason.fillna("good, but a duplicate or not needed")
            st.bar_chart(df.verdict.value_counts(), color="#2A7F8E", horizontal=True)
            st.dataframe(df[["verdict", "question", "answer", "sentence"]], hide_index=True,
                         use_container_width=True)
    with tab_export:
        c1, c2, c3 = st.columns(3)
        c1.download_button("📝 Questions (HTML)", worksheet_html(kept, False), "questions.html", "text/html",
                           use_container_width=True)
        c2.download_button("🔑 Answer key (HTML)", worksheet_html(kept, True), "answer_key.html", "text/html",
                           use_container_width=True)
        c3.download_button("📊 CSV", pd.DataFrame(kept)[["question", "answer", "sentence"]].to_csv(index=False)
                           .encode("utf-8"), "questions.csv", "text/csv", use_container_width=True)
