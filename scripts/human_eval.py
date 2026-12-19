"""Blind human evaluation of generated questions (rubric: "human judgments").

    python scripts/human_eval.py make        # writes results/human_eval/<rater>.xlsx
    python scripts/human_eval.py summarize   # reads the filled files back
    python scripts/human_eval.py make_ce     # 2nd round: computer-engineering passages, 1-5 scale
    python scripts/human_eval.py summarize_ce

Design
* 60 items = 10 test passages per language x 2 systems: the template baseline
  and the selected T5Gemma 2 system (greedy). Same passages for both systems.
* Items are shuffled and the system is hidden (results/human_eval/key.csv).
* Every item is rated by TWO raters: Jovani + Ziad rate half A, Ralph + Matteo
  half B (30 items each, ~15 min). Agreement = quadratic-weighted Cohen's kappa.
* Three 1-3 scores, defined in the sheet: fluency, relevance, answerable.

Round 2 (AI / NLP / computer and communications engineering, ``make_ce``)
* the test set has almost no passage from our own field, so 10 short
  textbook-style passages were written for this round (8 EN, 2 FR:
  data/human_eval_ai_passages.json). Neither the model nor the filters saw
  them. Study mode picks the key sentence of each; the template and the
  selected model both ask about that sentence: 20 shuffled, blinded items;
* every rater rates all items on a 1-5 scale, so agreement is the mean
  pairwise quadratic-weighted kappa over all rater pairs.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qforge import config as C  # noqa: E402

OUT = C.RESULTS / "human_eval"
RATERS = {"A": ["Jovani", "Ziad"], "B": ["Ralph", "Matteo"]}
SCORES = ["fluency", "relevance", "answerable"]
GUIDE = [
    ("fluency", "3 = correct, natural question · 2 = understandable with small errors · 1 = broken or not a question"),
    ("relevance", "3 = asks about the passage's key content · 2 = about the passage but minor / vague · 1 = off-topic"),
    ("answerable", "3 = the passage answers it and the shown answer is right · 2 = answerable but the shown answer "
                   "is wrong or partial · 1 = the passage does not answer it"),
]


def make(pred=None, best=None):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    if pred is None:
        pred = pd.read_json(C.RESULTS / "test_predictions.jsonl", lines=True)
        best = "t5gemma2_" + json.load(open(C.RESULTS / "cpu_reevaluation.json"))["selected"] + "_greedy"
    systems = ["template", best]
    test = pred[pred.system == best]
    items = []
    for lang in C.LANGS:
        ids = test[test.lang == lang].input.sample(10, random_state=C.SEED)
        for s in systems:
            d = pred[(pred.system == s) & pred.input.isin(ids)]
            items += [dict(lang=lang, system=s, passage=r.window, question=r.question, answer=r.answer)
                      for r in d.itertuples()]
    df = pd.DataFrame(items).sample(frac=1, random_state=C.SEED).reset_index(drop=True)
    df["item"] = np.arange(1, len(df) + 1)
    df["half"] = np.where(df.index % 2 == 0, "A", "B")
    OUT.mkdir(parents=True, exist_ok=True)
    df[["item", "half", "lang", "system"]].to_csv(OUT / "key.csv", index=False)

    for half, names in RATERS.items():
        part = df[df.half == half]
        for name in names:
            wb = Workbook(); ws = wb.active; ws.title = "rate"
            head = ["item", "passage", "question", "answer"] + SCORES
            ws.append(head)
            for r in part.itertuples():
                ws.append([r.item, r.passage, r.question, r.answer, None, None, None])
            dv = DataValidation(type="whole", operator="between", formula1="1", formula2="3", allow_blank=True,
                                showErrorMessage=True, error="Enter 1, 2 or 3")
            ws.add_data_validation(dv); dv.add(f"E2:G{len(part) + 1}")
            for col, w in zip("ABCDEFG", [6, 90, 45, 25, 11, 11, 12]):
                ws.column_dimensions[col].width = w
            for row in ws.iter_rows(min_row=2):
                for c in row[1:4]:
                    c.alignment = Alignment(wrap_text=True, vertical="top")
            for c in ws[1]:
                c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDEBF0")
            for c in ws["E"][1:] + ws["F"][1:] + ws["G"][1:]:
                c.fill = PatternFill("solid", fgColor="FFF6DD")
            ws.freeze_panes = "B2"
            g = wb.create_sheet("how to rate", 0)
            g.append([f"Hi {name}! Rate each generated question 1, 2 or 3 in the yellow cells (sheet 'rate')."])
            g.append(["Do not discuss with the other raters. Some questions are from a simple template, some from the model; "
                      "you are not told which."])
            g.append([])
            for k, v in GUIDE:
                g.append([k, v])
            g.column_dimensions["A"].width = 14; g.column_dimensions["B"].width = 120
            wb.save(OUT / f"{name}.xlsx")
    print("wrote", sorted(p.name for p in OUT.glob("*.xlsx")), "->", OUT)


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3]))


def summarize():
    key = pd.read_csv(OUT / "key.csv")
    frames = []
    for half, names in RATERS.items():
        for name in names:
            f = OUT / f"{name}.xlsx"
            if not f.exists():
                print("missing", f); continue
            d = pd.read_excel(f, sheet_name="rate")[["item"] + SCORES].dropna()
            d["rater"] = name
            frames.append(d)
    if not frames:
        return
    r = pd.concat(frames).merge(key, on="item")
    # average the raters of each item first, so items rated twice do not count double
    items = r.groupby(["item", "system", "lang"])[SCORES].mean().reset_index()
    means = items.groupby(["system", "lang"])[SCORES].mean().round(2)
    overall = items.groupby("system")[SCORES].mean().round(2)
    overall["n_items"] = items.groupby("system").size()
    agree = {}
    for half, (a, b) in RATERS.items():
        x = r[r.rater == a].set_index("item"); y = r[r.rater == b].set_index("item")
        common = x.index.intersection(y.index)
        if len(common):
            agree[half] = {s: round(kappa(x.loc[common, s].astype(int), y.loc[common, s].astype(int)), 3)
                           for s in SCORES}
    from scipy.stats import mannwhitneyu
    systems = sorted(items.system.unique())
    test = {}
    if len(systems) == 2:
        a, b = (items[items.system == x] for x in systems)
        test = {sc: round(float(mannwhitneyu(a[sc], b[sc]).pvalue), 4) for sc in SCORES}
    agree = dict(kappa=agree, mannwhitney_p=test)
    means.to_csv(C.RESULTS / "human_eval_by_lang.csv")
    overall.to_csv(C.RESULTS / "human_eval_summary.csv")
    json.dump(dict(n_ratings=len(r), n_items=len(items), raters=sorted(r.rater.unique()), **agree),
              open(C.RESULTS / "human_eval_agreement.json", "w"), indent=2)
    print(overall.to_string()); print(means.to_string()); print(agree)


# ---------------------------------------------------------------------------
# Round 2: computer-engineering passages, 1-5 scale, every rater rates everything
# ---------------------------------------------------------------------------
OUT_CE = C.RESULTS / "human_eval_ce"
RATERS_CE = ["Jovani", "Ziad", "Ralph", "Matteo"]
CE_TITLES = r"comput|transistor|semicond|circuit|data_compression|processor|software|electron|network|digital"
GUIDE_CE = [
    ("fluency", "5 = perfect, natural question · 4 = small slip · 3 = understandable but awkward · "
                "2 = hard to understand · 1 = broken or not a question"),
    ("relevance", "5 = asks about a key idea of the passage, useful for an exam · 4 = useful but a secondary point · "
                  "3 = about the passage but a minor detail · 2 = vague or trivial · 1 = off-topic"),
    ("answerable", "5 = the passage answers it and the shown answer is exactly right · 4 = right but incomplete · "
                   "3 = answerable, but the shown answer is wrong · 2 = only partly answerable · "
                   "1 = the passage does not answer it"),
]


def make_ce(n_passages=10):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    from qforge import answerability, baselines, generator, study
    from qforge.data import window_text
    from qforge.text_utils import build_input, highlighted_sentence
    sel = json.load(open(C.RESULTS / "cpu_reevaluation.json"))["selected"]
    best = f"t5gemma2_{sel}_greedy"
    passages = json.load(open(C.ROOT / "data" / "human_eval_ai_passages.json", encoding="utf-8"))[:n_passages]
    inputs = []
    for ps in passages:
        spans, chosen = study.pick_sentences(ps["text"], 1, oversample=1.0)
        inputs.append(build_input(ps["text"], spans, chosen[0]))
    model = generator.load_adapter(sel, rank=int(sel.split("_r")[1]), model=generator.text_only_model())
    generator.set_decoding(model, "greedy")
    qa = generator.generate(model, inputs)
    clf = answerability.load()
    rows = []
    for ps, x, (q, a) in zip(passages, inputs, qa):
        w, sent = window_text(x), highlighted_sentence(x)
        a = study.clean_answer(a)
        tq, ta = baselines.template_question(x, ps["lang"])
        p = float(answerability.predict_proba(clf, [q], [w])[0])
        verdict = study.reject_reason(q, a, w, sent) or ("checker: not answerable" if p < 0.5 else "kept")
        rows.append(dict(lang=ps["lang"], title=ps["topic"], system=best, passage=ps["text"], question=q,
                         answer=a, sentence=sent, study_verdict=verdict))
        rows.append(dict(lang=ps["lang"], title=ps["topic"], system="template", passage=ps["text"], question=tq,
                         answer=ta, sentence=sent, study_verdict=""))
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=C.SEED).reset_index(drop=True)
    df["item"] = np.arange(1, len(df) + 1)
    OUT_CE.mkdir(parents=True, exist_ok=True)
    df[["item", "lang", "title", "system", "study_verdict", "question", "answer", "sentence"]].to_csv(
        OUT_CE / "key.csv", index=False)
    for name in RATERS_CE:
        wb = Workbook(); ws = wb.active; ws.title = "rate"
        ws.append(["item", "passage", "question", "answer"] + SCORES)
        for r in df.itertuples():
            ws.append([r.item, r.passage, r.question, r.answer, None, None, None])
        dv = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True,
                            showErrorMessage=True, error="Enter a whole number from 1 to 5")
        ws.add_data_validation(dv); dv.add(f"E2:G{len(df) + 1}")
        for col, w in zip("ABCDEFG", [6, 90, 45, 25, 11, 11, 12]):
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row[1:4]:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        for c in ws[1]:
            c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDEBF0")
        for c in ws["E"][1:] + ws["F"][1:] + ws["G"][1:]:
            c.fill = PatternFill("solid", fgColor="FFF6DD")
        ws.freeze_panes = "B2"
        g = wb.create_sheet("how to rate", 0)
        g.append([f"Hi {name}! {len(df)} questions on AI, NLP and networking (about 10 minutes). "
                  "Rate each one from 1 to 5 in the yellow cells of the sheet 'rate'."])
        g.append(["Use the whole scale. Do not discuss with the others. Some questions come from a simple template, "
                  "some from the model; you are not told which."])
        g.append([])
        for k, v in GUIDE_CE:
            g.append([k, v])
        g.column_dimensions["A"].width = 14; g.column_dimensions["B"].width = 130
        wb.save(OUT_CE / f"{name}.xlsx")
    print(len(df), "items from", df.title.value_counts().to_dict(), "->", OUT_CE)


def summarize_ce():
    from itertools import combinations

    from scipy.stats import wilcoxon
    from sklearn.metrics import cohen_kappa_score
    key = pd.read_csv(OUT_CE / "key.csv")
    frames = []
    for name in RATERS_CE:
        f = OUT_CE / f"{name}.xlsx"
        if f.exists():
            d = pd.read_excel(f, sheet_name="rate")[["item"] + SCORES].dropna()
            d["rater"] = name
            frames.append(d)
    if not frames:
        print("no sheets in", OUT_CE); return
    r = pd.concat(frames).merge(key, on="item")
    items = r.groupby(["item", "system", "title"])[SCORES].mean().reset_index()
    overall = items.groupby("system")[SCORES].mean().round(2)
    overall["n_items"] = items.groupby("system").size()
    # paired by passage: template vs model on the same passage
    pairs = {}
    wide = items.pivot_table(index="title", columns="system", values=SCORES, aggfunc="mean")
    sysnames = sorted(items.system.unique())
    if len(sysnames) == 2 and len(r.rater.unique()):
        a, b = sysnames
        for sc in SCORES:
            x, y = items[items.system == a][sc].to_numpy(), items[items.system == b][sc].to_numpy()
            from scipy.stats import mannwhitneyu
            pairs[sc] = round(float(mannwhitneyu(x, y).pvalue), 4)
    kap = {}
    raters = sorted(r.rater.unique())
    for sc in SCORES:
        vals = []
        for a, b in combinations(raters, 2):
            x = r[r.rater == a].set_index("item")[sc]; y = r[r.rater == b].set_index("item")[sc]
            common = x.index.intersection(y.index)
            if len(common) > 1:
                vals.append(cohen_kappa_score(x[common].astype(int), y[common].astype(int),
                                              weights="quadratic", labels=[1, 2, 3, 4, 5]))
        kap[sc] = round(float(np.mean(vals)), 3) if vals else None
    overall.to_csv(C.RESULTS / "human_eval_ce_summary.csv")
    json.dump(dict(n_ratings=len(r), n_items=len(items), raters=raters, mean_pairwise_kappa=kap,
                   mannwhitney_p=pairs), open(C.RESULTS / "human_eval_ce_agreement.json", "w"), indent=2)
    print(overall.to_string()); print("kappa:", kap, "p:", pairs)


if __name__ == "__main__":
    {"make": make, "summarize": summarize, "make_ce": make_ce, "summarize_ce": summarize_ce}[
        sys.argv[1] if len(sys.argv) > 1 else "make"]()

