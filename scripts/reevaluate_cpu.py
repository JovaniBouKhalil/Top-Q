"""Re-run the T5Gemma 2 evaluation on CPU with the committed adapters (no training).

Used after the encoder end-token fix (`generator.match_training_encoder`): the
adapters were trained with an <eos> at the end of every encoder input, but
KerasHub's generate_preprocess left it out, so ~44 % of answers came out empty.
This script rebuilds every result file of notebook sections 4.1-7 that depends
on the T5Gemma predictions. Template and BiLSTM predictions are not affected by
the fix: their outputs are read back from the previous results/test_predictions.jsonl
and re-scored with the same code. Speed (sec_per_question) keeps the T4 values of
the notebook run, so the systems stay comparable; CPU timings go to
results/cpu_reevaluation.json.

    python scripts/reevaluate_cpu.py          # ~2-3 h on a laptop CPU
"""
import json
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from qforge import answerability, data, generator, metrics  # noqa: E402
from qforge import config as C  # noqa: E402
from qforge.evaluate import evaluate_system, save  # noqa: E402

CONFIGS = {"multi_r8": 8, "multi_r4": 4, "en_r8": 8}   # adapter name -> LoRA rank
BATCH = 16
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

eval_val = data.load_split("eval", "validation")
eval_test = data.load_split("eval", "test")
# results of the GPU run (before the fix): reused for the baselines and for the speed column
old_pred = pd.read_json(C.RESULTS / "test_predictions.jsonl", lines=True)
old_table = pd.read_csv(C.RESULTS / "test_metrics.csv")
old_val = pd.read_csv(C.RESULTS / "validation_metrics.csv")
t4_speed = {**old_table.groupby("system").sec_per_question.first().to_dict(),
            **{f"t5gemma2_{k}_greedy": v for k, v in old_val.groupby("system").sec_per_question.first().items()}}

clf = answerability.load()
checker = lambda qs, ws: answerability.predict_proba(clf, qs, ws)
cpu = {}   # CPU seconds per question of each system


def replay(system):
    """Previous outputs of a system that the fix does not touch."""
    d = old_pred[old_pred.system == system].set_index("input")
    return lambda inputs, langs: [(d.question[x], d.answer[x]) for x in inputs]


def run(name, fn, ev, rows, frames):
    """Evaluate one system, keep the T4 speed in the table and log its ROUGE-L / empty-answer rate."""
    t = time.time()
    df, r = evaluate_system(name, fn, ev, checker)
    cpu[name] = (time.time() - t) / len(ev)
    for x in r:
        x["sec_per_question"] = t4_speed.get(name, x["sec_per_question"])
    rows += r
    frames.append(df)
    log(f"{name:34s} ROUGE-L {r[0]['rougeL']:.3f}  empty answers {(df.answer.str.strip() == '').mean():.3f}")


def t5_fn(model):
    """A T5Gemma 2 model as a system for evaluate_system."""
    return lambda inputs, langs: generator.generate(model, inputs, batch_size=BATCH)


# load the three adapters once (with the <eos> fix built in)
models = {}
for n, rank in CONFIGS.items():
    models[n] = generator.load_adapter(n, rank=rank, model=generator.text_only_model())
    generator.set_decoding(models[n], "greedy")

# ---- 4.1 model selection on validation --------------------------------------
val_rows, val_frames = [], []
for n in CONFIGS:
    run(n, t5_fn(models[n]), eval_val, val_rows, val_frames)
val_table = save(val_rows, val_frames, "validation")
BEST = val_table[val_table.lang == "all"].sort_values("rougeL", ascending=False).system.iloc[0]
log("selected on validation ROUGE-L:", BEST)

# ---- 5. test set --------------------------------------------------------------
test_rows, test_frames = [], []
for s in ["template", "bilstm_attention"]:        # baselines: same outputs, re-scored
    run(s, replay(s), eval_test, test_rows, test_frames)
for n in CONFIGS:
    run(f"t5gemma2_{n}_greedy", t5_fn(models[n]), eval_test, test_rows, test_frames)
windows = [data.window_text(x) for x in eval_test.input]
rerank = lambda inputs, langs: generator.generate_reranked(models[BEST], inputs, windows, checker, k=4, batch_size=BATCH)[0]
run(f"t5gemma2_{BEST}_sample4_rerank", rerank, eval_test, test_rows, test_frames)
test_table = save(test_rows, test_frames, "test")
pred_test = pd.concat(test_frames)
best_sys = f"t5gemma2_{BEST}_greedy"

# test comparison figure (same as the notebook)
order = list(test_table[test_table.lang == "all"].system)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
for ax, metric, title in zip(axes, ["chrF", "rougeL", "answerable"],
                             ["chrF++ (0-100)", "ROUGE-L F1", "Answerable (checker ≥ 0.5)"]):
    t = test_table[test_table.lang != "all"].pivot(index="system", columns="lang", values=metric).loc[order]
    t.plot.barh(ax=ax, width=.8); ax.set_title(title); ax.grid(axis="x", alpha=.3)
plt.tight_layout(); plt.savefig(C.FIGURES / "test_comparison.png", dpi=150); plt.close()


# ---- 5.1 paired bootstrap -----------------------------------------------------
def paired_diff(a, b, metric="rougeL", n=1000):
    """Mean difference a - b on the same inputs, with a 95 % paragraph-bootstrap interval."""
    A = pred_test[pred_test.system == a].set_index("input")[[metric, "context"]]
    B = pred_test[pred_test.system == b].set_index("input")[metric]
    d = (A[metric] - B.loc[A.index]).values
    lo, hi = metrics.bootstrap_ci(d, A.context.values, n=n)
    return dict(a=a, b=b, metric=metric, mean_diff=d.mean(), ci_low=lo, ci_high=hi)


comps = [paired_diff(best_sys, s, m) for s in pred_test.system.unique() if s != best_sys for m in ["rougeL", "answerable"]]
pd.DataFrame(comps).round(4).to_csv(C.RESULTS / "paired_bootstrap.csv", index=False)

# ---- 6. risk-coverage -----------------------------------------------------------
main = pred_test[pred_test.system == best_sys].copy()
spear = dict(rougeL=float(spearmanr(main.p_answerable, main.rougeL).correlation),
             grounded=float(spearmanr(main.p_answerable, main.answer_grounded).correlation))
rc = []
for tau in np.linspace(0, .95, 20):
    kept = main[main.p_answerable >= tau]
    rc.append(dict(tau=tau, coverage=len(kept) / len(main), rougeL=kept.rougeL.mean(),
                   grounded=kept.answer_grounded.mean(), well_formed=kept.well_formed.mean()))
rc = pd.DataFrame(rc); rc.to_csv(C.RESULTS / "risk_coverage.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 4))
for c in ["rougeL", "grounded", "well_formed"]:
    ax.plot(rc.coverage, rc[c], "o-", label=c)
ax.invert_xaxis(); ax.set_xlabel("coverage (share of questions kept)"); ax.set_ylabel("quality of kept questions")
ax.set_title(f"Filtering by the checker ({best_sys})"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(C.FIGURES / "risk_coverage.png", dpi=150); plt.close()


# ---- 7. error tags ----------------------------------------------------------------
def tags(r):
    """Error tags of one generated question (['ok'] if none)."""
    t = []
    if not r.well_formed: t.append("malformed")
    if r.answer_leak: t.append("leak")
    if not r.answer_grounded: t.append("ungrounded answer")
    if r.p_answerable < .5: t.append("unanswerable")
    if r.relevance < .5: t.append("off-sentence")
    return t or ["ok"]


main["tags"] = main.apply(tags, axis=1)
err = main.explode("tags").groupby(["lang", "tags"]).size().unstack(fill_value=0)
err = (err.T / main.groupby("lang").size()).T.round(3)
err.to_csv(C.RESULTS / "error_tags.csv")
err.plot.bar(stacked=False, figsize=(9, 3.5), title="Error tags per language (share of questions)")
plt.tight_layout(); plt.savefig(C.FIGURES / "error_tags.png", dpi=150); plt.close()
cols = ["lang", "sentence", "question", "answer", "references", "rougeL", "p_answerable", "tags"]
main[cols].to_json(C.RESULTS / "error_analysis_examples.jsonl", orient="records", lines=True, force_ascii=False)

# ---- 7.1 v1 vs v2 -----------------------------------------------------------------
keep = ["BLEU", "chrF", "rougeL", "well_formed", "answer_grounded"]
v1 = pd.read_csv(C.RESULTS / "v1_question_first" / "test_metrics.csv")
v1 = v1[v1.lang == "all"].set_index("system")[keep]
v2 = test_table[test_table.lang == "all"].set_index("system")[keep]
v1.add_suffix("_v1").join(v2.add_suffix("_v2"), how="inner").to_csv(C.RESULTS / "v1_vs_v2.csv")

# empty-answer rate per system, after and before the fix (74 % -> 0.3 % for multi_r4)
empty = {s: float((d.answer.str.strip() == "").mean()) for s, d in pred_test.groupby("system")}
with open(C.RESULTS / "cpu_reevaluation.json", "w", encoding="utf-8") as f:
    json.dump(dict(selected=BEST, spearman=spear, empty_answer_rate=empty,
                   empty_answer_rate_before_fix={s: float((d.answer.str.strip() == "").mean())
                                                 for s, d in old_pred.groupby("system")},
                   cpu_sec_per_question=cpu), f, indent=2)
log("done")
print(test_table[test_table.lang == "all"].round(3).to_string())
