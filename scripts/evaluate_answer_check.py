"""Does the answer check (src/qforge/answer_check.py) remove wrong-answer questions?

A. Test set, selected T5Gemma system: among the questions the study filter
   already keeps, which ones does the reader flag ("the passage answers it with
   something else")? Compare flagged vs not flagged on ROUGE-L (vs the human
   questions) and on answer F1 (the model's answer vs the human answers).
B. Human ratings (rounds 1 and 2): human "answerable" scores of the model
   questions the reader flags vs the ones it accepts.

Writes results/answer_check_eval.json.   Run: python scripts/evaluate_answer_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")
from qforge import answer_check as AC  # noqa: E402
from qforge import answerability, study  # noqa: E402
from qforge import config as C  # noqa: E402

clf = answerability.load()          # XLM-R answerability checker
reader = AC.AnswerReader()          # XLM-R extractive reader (the answer check)
rng = np.random.default_rng(C.SEED)
out = {}

# ---- A. test set ------------------------------------------------------------
pred = pd.read_json(C.RESULTS / "test_predictions.jsonl", lines=True)
system = f"t5gemma2_{json.load(open(C.RESULTS / 'cpu_reevaluation.json'))['selected']}_greedy"
d = pred[pred.system == system].copy()
d["answer"] = d.answer.map(study.clean_answer)
# questions the study filter keeps: no rule-based rejection and P(answerable) >= 0.5
d["kept"] = [study.reject_reason(q, a, w, s) is None and p >= 0.5
             for q, a, w, s, p in zip(d.question, d.answer, d.window, d.sentence, d.p_answerable)]
k = d[d.kept].copy()
chk = reader.check(list(k.question), list(k.window), list(k.answer))   # (span read, rejected?)
k["found"] = [f for f, _ in chk]
k["agree"] = [not r for _, r in chk]
# token F1 of the model's answer, and of the reader's span, against the human answers
k["answer_f1"] = [max(AC.token_f1(a, g) for g in gs) if len(gs) else 0.0 for a, gs in zip(k.answer, k.answers)]
k["reader_f1"] = [max(AC.token_f1(f, g) for g in gs) if len(gs) else 0.0 for f, gs in zip(k.found, k.answers)]
flag, ok = k[~k.agree], k[k.agree]
# bootstrap 95 % CI of the ROUGE-L difference accepted - flagged
boot = [rng.choice(ok.rougeL.values, len(ok)).mean() - rng.choice(flag.rougeL.values, len(flag)).mean()
        for _ in range(1000)]
out["test"] = {
    "system": system, "kept_before": int(len(k)), "flagged": int(len(flag)),
    "flagged_share": round(len(flag) / len(k), 3),
    "flagged_share_by_lang": k.groupby("lang").agree.apply(lambda s: round(1 - s.mean(), 3)).to_dict(),
    "rougeL_accepted": round(ok.rougeL.mean(), 4), "rougeL_flagged": round(flag.rougeL.mean(), 4),
    "rougeL_gain_ci": [round(float(np.percentile(boot, q)), 4) for q in (2.5, 97.5)],
    "answer_f1_accepted": round(ok.answer_f1.mean(), 3), "answer_f1_flagged": round(flag.answer_f1.mean(), 3),
    "reader_f1_vs_human_answers": round(k.reader_f1.mean(), 3),
}
out["test_flagged_examples"] = flag.sample(min(12, len(flag)), random_state=0)[
    ["lang", "question", "answer", "found"]].to_dict("records")

# ---- B. human ratings ---------------------------------------------------------
S = ["fluency", "relevance", "answerable"]   # the three human criteria


def rated(folder, names):
    """Mean human score of every item over the raters' Excel sheets of one round."""
    frames = []
    for n in names:
        f = ROOT / "results" / folder / f"{n}.xlsx"
        if f.exists():
            x = pd.read_excel(f, sheet_name="rate")
            frames.append(x[["item"] + S].dropna())      # each rater did part of round 1
    return pd.concat(frames).groupby("item")[S].mean().reset_index()


# round 1: windows are stored with the items
items = {x["question"]: x for x in map(json.loads, open(ROOT / "results/human_eval/items.jsonl", encoding="utf-8"))}
key1 = pd.read_csv(ROOT / "results/human_eval/key.csv")
r1 = rated("human_eval", ["Ziad", "Ralph", "Matteo"]).merge(key1, on="item")
sheet1 = pd.concat(pd.read_excel(ROOT / f"results/human_eval/{n}.xlsx", sheet_name="rate")[["item", "question"]]
                   for n in ["Ziad", "Matteo"]).drop_duplicates("item")       # each sheet holds half the items
r1 = r1.merge(sheet1, on="item")
r1 = r1[r1.system != "template"].copy()
r1["window"] = [items[q]["window"] for q in r1.question]
r1["answer"] = [study.clean_answer(items[q]["answer"]) for q in r1.question]

# round 2: the window is the passage the sentence comes from
passages = json.load(open(ROOT / "data/human_eval_ai_passages.json", encoding="utf-8"))
texts = [p["text"] for p in (passages if isinstance(passages, list) else passages.values())]
key2 = pd.read_csv(ROOT / "results/human_eval_ce/key.csv")
r2 = rated("human_eval_ce", ["Jovani", "Ziad", "Ralph", "Matteo"]).merge(key2, on="item")
r2 = r2[r2.system != "template"].copy()
r2["window"] = [next((t for t in texts if s[:40] in t), s) for s in r2.sentence]

out["human"] = {}
# for each round: human scores of the model questions the reader accepts vs flags
for name, r, scale in (("round1_1to3", r1, 3), ("round2_1to5", r2, 5)):
    chk = reader.check(list(r.question), list(r.window), list(r.answer))
    r["found"] = [f for f, _ in chk]
    r["agree"] = [not x for _, x in chk]
    out["human"][name] = {
        "n_model_items": int(len(r)), "flagged": int((~r.agree).sum()),
        "accepted_mean": r[r.agree][S].mean().round(2).to_dict(),
        "flagged_mean": r[~r.agree][S].mean().round(2).to_dict(),
        "flagged_items": r[~r.agree][["item", "question", "answer", "found"] + S].to_dict("records"),
    }

(C.RESULTS / "answer_check_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=2, ensure_ascii=False))
