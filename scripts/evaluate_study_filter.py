"""Does the study-mode quality filter keep the good questions and drop the bad ones?

Applies `qforge.study.reject_reason` + the checker threshold to every test
question of the selected T5Gemma system (results/test_predictions.jsonl, no model
needed) and compares the questions it keeps with the ones it drops, using the
reference-based metrics (ROUGE-L against the human questions) and the
reference-free ones. If the filter is useful, kept questions must score higher.

    python scripts/evaluate_study_filter.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd  # noqa: E402

from qforge import config as C  # noqa: E402
from qforge import metrics, study  # noqa: E402

# saved test predictions of the selected model (no model needed)
pred = pd.read_json(C.RESULTS / "test_predictions.jsonl", lines=True)
info = json.load(open(C.RESULTS / "cpu_reevaluation.json"))
system = f"t5gemma2_{info['selected']}_greedy"
d = pred[pred.system == system].copy()
d["answer"] = d.answer.map(study.clean_answer)
# the verdict study mode would give: a rejection reason, "checker: not answerable", or "kept"
d["reason"] = [study.reject_reason(q, a, w, s) or ("checker: not answerable" if p < 0.5 else "kept")
               for q, a, w, s, p in zip(d.question, d.answer, d.window, d.sentence, d.p_answerable)]
d["kept"] = d.reason == "kept"

# mean metrics of kept vs dropped questions, for all languages and per language
cols = ["rougeL", "answer_grounded", "well_formed", "answer_leak", "relevance", "p_answerable"]
rows = []
for lang, part in [("all", d)] + list(d.groupby("lang")):
    for kept, g in part.groupby("kept"):
        r = dict(lang=lang, group="kept" if kept else "dropped", n=len(g), share=len(g) / len(part))
        r.update(g[cols].mean().round(4).to_dict())
        rows.append(r)
table = pd.DataFrame(rows)
table.to_csv(C.RESULTS / "study_filter.csv", index=False)

# share of questions removed for each reason, per language
reasons = d.groupby(["lang", "reason"]).size().unstack(fill_value=0)
reasons = (reasons.T / d.groupby("lang").size()).T.round(3)
reasons.to_csv(C.RESULTS / "study_filter_reasons.csv")

# is the ROUGE-L gain of kept over dropped questions more than chance? (bootstrap over questions)
k, x = d[d.kept].rougeL.values, d[~d.kept].rougeL.values
diff = k.mean() - x.mean()
import numpy as np  # noqa: E402
rng = np.random.default_rng(C.SEED)
boot = [rng.choice(k, len(k)).mean() - rng.choice(x, len(x)).mean() for _ in range(1000)]
summary = dict(system=system, kept_share=float(d.kept.mean()), rougeL_kept=float(k.mean()),
               rougeL_dropped=float(x.mean()), rougeL_gain=float(diff),
               rougeL_gain_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
               rougeL_by_reason=d.groupby("reason").rougeL.agg(["mean", "size"]).round(4).to_dict("index"))
with open(C.RESULTS / "study_filter.json", "w") as f:
    json.dump(summary, f, indent=2)
print(table.to_string()); print(reasons.to_string()); print(summary)
