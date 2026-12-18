"""Fair comparison harness: every system receives the SAME test inputs
(highlighted sentence + context window) and is scored with the SAME metrics."""
import json
import time

import pandas as pd

from .config import RESULTS
from .data import window_text
from .metrics import score_predictions, summarize


def evaluate_system(name, generate_fn, eval_df, checker=None):
    """``generate_fn(list_of_inputs, list_of_langs) -> list of (question, answer)``.

    Returns (per-row DataFrame, summary rows per language + 'all')."""
    t0 = time.time()
    preds = generate_fn(list(eval_df.input), list(eval_df.lang))
    seconds = time.time() - t0
    df = eval_df.copy()
    df["question"] = [q for q, _ in preds]
    df["answer"] = [a for _, a in preds]
    df["window"] = df.input.map(window_text)
    if checker is not None:
        df["p_answerable"] = checker(list(df.question), list(df.window))
        df["answerable"] = (df.p_answerable >= 0.5).astype(float)
    rows = []
    for lang, part in [("all", df)] + list(df.groupby("lang")):
        part, corpus = score_predictions(part)
        s = summarize(part, corpus)
        s.update(system=name, lang=lang, sec_per_question=seconds / len(df))
        rows.append(s)
        if lang == "all":
            df = part
    df["system"] = name
    return df, rows


def save(all_rows, per_row_frames, tag):
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(all_rows)
    cols = ["system", "lang", "n", "BLEU", "chrF", "rougeL", "rougeL_ci", "answerable", "relevance",
            "answer_grounded", "answer_leak", "well_formed", "sec_per_question"]
    table = table[[c for c in cols if c in table]]
    table.to_csv(RESULTS / f"{tag}_metrics.csv", index=False)
    pd.concat(per_row_frames).drop(columns=["context"], errors="ignore").to_json(
        RESULTS / f"{tag}_predictions.jsonl", orient="records", lines=True, force_ascii=False)
    return table


def save_json(obj, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)
