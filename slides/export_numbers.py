"""Collect every number the slides show into slides/numbers.json.

The deck (build_deck.js) reads only this file, so re-running this script after
new results and rebuilding the deck keeps the slides in sync with results/."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

cpu = json.loads((R / "cpu_reevaluation.json").read_text(encoding="utf-8"))
SEL = cpu["selected"]                       # the adapter selected on validation (multi_r4)
val = pd.read_csv(R / "validation_metrics.csv")
test = pd.read_csv(R / "test_metrics.csv")
# result-file system name -> name shown on the slides
SYSTEMS = {
    "template": "Template",
    "bilstm_attention": "BiLSTM",
    "t5gemma2_multi_r8_greedy": "multi_r8",
    "t5gemma2_multi_r4_greedy": "multi_r4",
    "t5gemma2_en_r8_greedy": "en_r8",
    "t5gemma2_multi_r4_sample4_rerank": "multi_r4 + rerank",
}
test = test[test.system.isin(SYSTEMS)]
metrics = {}                                # slide name -> language -> metrics
for r in test.itertuples():
    metrics.setdefault(SYSTEMS[r.system], {})[r.lang] = {
        k: round(float(getattr(r, k)), 4) for k in
        ["BLEU", "chrF", "rougeL", "answerable", "answer_grounded", "answer_leak",
         "well_formed", "sec_per_question"]} | {"rougeL_ci": r.rougeL_ci}

# share of empty questions / answers per system
pred = pd.read_json(R / "test_predictions.jsonl", lines=True)
empty = {SYSTEMS[s]: {"question": round(float((g.question.str.strip() == "").mean()), 4),
                      "answer": round(float((g.answer.str.strip() == "").mean()), 4)}
         for s, g in pred.groupby("system") if s in SYSTEMS}

# paired-bootstrap differences quoted on the slides (vs template, vs rerank, vs rank 8)
boot = pd.read_csv(R / "paired_bootstrap.csv")
b = boot[(boot.b == "template") & (boot.metric == "rougeL")].iloc[0]
rr = boot[(boot.b == "t5gemma2_multi_r4_sample4_rerank") & (boot.metric == "rougeL")].iloc[0]
r48 = boot[(boot.b == "t5gemma2_multi_r8_greedy") & (boot.metric == "rougeL")].iloc[0]

# checker, Mars probe, the first run (v1), training table and dataset summary
checker = pd.read_csv(R / "checker_metrics.csv", index_col=0)
probe = pd.read_csv(R / "checker_mars_probe.csv", index_col=0)
v1 = pd.read_csv(R / "v1_question_first" / "test_metrics.csv")
v1_check = pd.read_csv(R / "v1_question_first" / "checker_metrics.csv", index_col=0)
v1_pred = pd.read_json(R / "v1_question_first" / "test_predictions.jsonl", lines=True)
v1_main = v1_pred[v1_pred.system == "t5gemma2_multi_r8_greedy"]
train = pd.read_csv(R / "generator_training.csv").set_index("config")
summary = pd.read_csv(ROOT / "data" / "processed" / "dataset_summary.csv")

# everything the deck shows, in one JSON file
out = {
    "metrics": metrics,
    "empty": empty,
    "vs_template_rougeL": {"diff": float(b.mean_diff), "lo": float(b.ci_low), "hi": float(b.ci_high)},
    "vs_rerank_rougeL": {"diff": float(rr.mean_diff), "lo": float(rr.ci_low), "hi": float(rr.ci_high)},
    "vs_r8_rougeL": {"diff": float(r48.mean_diff), "lo": float(r48.ci_low), "hi": float(r48.ci_high)},
    "checker": {lang: {k: float(checker.loc[lang, k]) for k in
                       ["accuracy", "macro_F1", "AUROC", "ECE", "precision", "recall"]}
                for lang in checker.index},
    "probe": {lang: {"original": float(probe.loc[lang, "original_accepted"]),
                     "probe": float(probe.loc[lang, "probe_accepted"])} for lang in probe.index},
    "v1": {"rougeL": float(v1[(v1.system == "t5gemma2_multi_r8_greedy") & (v1.lang == "all")].rougeL.iloc[0]),
           "empty_question": round(float((v1_main.question.str.strip() == "").mean()), 4),
           "checker_accuracy": float(v1_check.loc["all", "accuracy"]),
           "checker_auroc": float(v1_check.loc["all", "AUROC"])},
    "lora": {"trainable": int(train.loc[SEL, "trainable_params"]),
             "pct": float(train.loc[SEL, "trainable_pct"]),
             "trainable_r8": int(train.loc["multi_r8", "trainable_params"]),
             "sec_per_step": float(train.loc[SEL, "sec_per_step"])},
    "selected": SEL,
    "val_rougeL": {r.system: round(float(r.rougeL), 4) for r in val.itertuples() if r.lang == "all"},
    "empty_answer_before_fix": cpu["empty_answer_rate_before_fix"].get(f"t5gemma2_{SEL}_greedy"),
    "empty_answer_after_fix": cpu["empty_answer_rate"].get(f"t5gemma2_{SEL}_greedy"),
    "study_filter": json.loads((R / "study_filter.json").read_text(encoding="utf-8")),
    "study_filter_table": pd.read_csv(R / "study_filter.csv").round(4).to_dict("records"),
    "human": {"summary": pd.read_csv(R / "human_eval_summary.csv", index_col=0).round(2).to_dict("index"),
              "agreement": json.loads((R / "human_eval_agreement.json").read_text(encoding="utf-8")),
              "vs_filter": json.loads((R / "human_eval_vs_filter.json").read_text(encoding="utf-8")),
              "ce_summary": pd.read_csv(R / "human_eval_ce_summary.csv", index_col=0).round(2).to_dict("index"),
              "ce_agreement": json.loads((R / "human_eval_ce_agreement.json").read_text(encoding="utf-8"))},
    "answer_check": json.loads((R / "answer_check.json").read_text(encoding="utf-8")),
    "data": [{"lang": r.lang, "dataset": r.dataset.split(" (")[0], "license": r.license,
              "split": r.split, "articles": int(r.articles), "questions": int(r.questions),
              "groups": int(r.sentence_groups)} for r in summary.itertuples()],
}
(Path(__file__).parent / "numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote slides/numbers.json")
