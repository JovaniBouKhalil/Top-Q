"""Human scores of the questions the study filter keeps vs drops.

The human sheets rated raw greedy output; the demo shows only what
`qforge.study` keeps. Writes results/human_eval_vs_filter.json.
Run: python scripts/human_eval_vs_filter.py
"""
import sys, json, pandas as pd
sys.path.insert(0, "src"); sys.stdout.reconfigure(encoding="utf-8")
from qforge import study
from scipy.stats import mannwhitneyu
L = [json.loads(l) for l in open("results/human_eval/items.jsonl", encoding="utf-8")]
key = pd.read_csv("results/human_eval/key.csv")
fr = []
for n in ["Ziad", "Ralph", "Matteo"]:
    d = pd.read_excel(f"results/human_eval/{n}.xlsx", sheet_name="rate"); fr.append(d)
r = pd.concat(fr).merge(key, on="item")
S = ["fluency", "relevance", "answerable"]
m = r.groupby(["item", "system", "lang", "question"])[S].mean().reset_index()
byq = {x["question"]: x for x in L}
assert all(q in byq for q in m.question)
from qforge import answerability
clf = answerability.load()
none = [x for x in L if x["p_answerable"] is None]
for x, p in zip(none, answerability.predict_proba(clf, [x["question"] for x in none], [x["window"] for x in none])):
    x["p_answerable"] = float(p)
def verdict(x):
    a = study.clean_answer(x["answer"])
    why = study.reject_reason(x["question"], a, x["window"], x["sentence"])
    return why or ("checker: not answerable" if x["p_answerable"] < 0.5 else "kept")
m["verdict"] = [verdict(byq[q]) for q in m.question]
mod = m[m.system != "template"]
print(mod.verdict.value_counts().to_string())
k, d = mod[mod.verdict == "kept"], mod[mod.verdict != "kept"]
out = {"n_model_items": len(mod), "n_kept": len(k),
       "kept_mean": k[S].mean().round(2).to_dict(), "dropped_mean": d[S].mean().round(2).to_dict(),
       "template_mean": m[m.system == "template"][S].mean().round(2).to_dict(),
       "p_kept_vs_dropped": {s: round(float(mannwhitneyu(k[s], d[s]).pvalue), 4) for s in S}}
print(json.dumps(out, indent=1, ensure_ascii=False))
print(mod[["item", "lang", "question", "verdict"] + S].sort_values("verdict").to_string())
json.dump(out, open("results/human_eval_vs_filter.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
