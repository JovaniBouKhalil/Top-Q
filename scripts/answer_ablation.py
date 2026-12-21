"""Does the checker notice a WRONG answer?

The XLM-R checker reads (question, window) only, so it cannot tell whether the
answer shown to the student is the right one.  Idea: delete the answer from
the window and ask the checker again.
  * right answer removed  -> the question loses its answer -> P(answerable) drops
  * wrong answer removed  -> the real answer is still there -> P stays high
On gold test questions we compare the drop for the gold answer against the
drop for a wrong span of the same sentence (same length, no overlap).

Result: it does NOT work (AUROC 0.47): the checker judges whether the passage
is about the question, not where the answer is. Hence answer_check.py.
Writes results/answer_ablation.json (AUROC of the drop, and the share of wrong
answers caught / right answers wrongly rejected at the study-mode threshold).
Usage: python scripts/answer_ablation.py [n_per_lang]
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # so "import qforge" works
from qforge import answerability  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ABLATION_MIN_DROP = 0.1   # a drop of P(answerable) smaller than this = "the answer was not needed"


def remove_answer(window, answer):
    """The window with every occurrence of the answer deleted (case-insensitive)."""
    out = re.sub(re.escape(answer.strip()), " ", window, flags=re.I)
    return re.sub(r"\s{2,}", " ", out).strip()


def auroc(pos, neg):
    """AUROC = probability that a random positive scores higher than a random negative (ties count half)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def wrong_span(sentence, answer, rng):
    """A span of the sentence as long as the answer that does not overlap it."""
    words, a = sentence.split(), answer.split()
    n = max(1, min(len(a), 6))                       # same number of words as the answer (max 6)
    start = sentence.find(answer)                    # word position of the real answer
    a_lo = len(sentence[:start].split()) if start >= 0 else -1
    a_hi = a_lo + len(a)
    # every start position whose span does not touch the real answer
    options = [i for i in range(len(words) - n + 1) if i + n <= a_lo or i >= a_hi]
    if not options:
        return None
    i = rng.choice(options)
    return " ".join(words[i:i + n]).strip(" ,.;:")


def main(n_per_lang=100):
    """Run the ablation on n_per_lang gold test questions per language and write the JSON."""
    rng = random.Random(0)
    rows = [json.loads(l) for l in open(ROOT / "data/processed/gen_test.jsonl", encoding="utf-8")]
    picked = []                                      # (gold row, wrong span of the same sentence)
    for lang in ("en", "fr", "ar"):
        pool = [r for r in rows if r["lang"] == lang and r["answer"] in r["context"]]
        rng.shuffle(pool)
        for r in pool:
            w = wrong_span(r["sentence"], r["answer"], rng)
            if w and w not in r["answer"] and r["answer"] not in w:
                picked.append((r, w))
            if sum(p[0]["lang"] == lang for p in picked) >= n_per_lang:
                break
    clf = answerability.load()
    P = lambda qs, ws: answerability.predict_proba(clf, qs, ws)
    qs = [r["question"] for r, _ in picked]
    full = P(qs, [r["context"] for r, _ in picked])                                  # passage intact
    no_gold = P(qs, [remove_answer(r["context"], r["answer"]) for r, _ in picked])   # real answer deleted
    no_wrong = P(qs, [remove_answer(r["context"], w) for r, w in picked])            # wrong span deleted
    drop_gold, drop_wrong = full - no_gold, full - no_wrong
    # if the checker understood answers, drop_gold would be much larger than drop_wrong (AUROC near 1)
    langs = np.array([r["lang"] for r, _ in picked])
    out = {"n": len(picked), "min_drop": ABLATION_MIN_DROP,
           "auroc_drop": auroc(drop_gold, drop_wrong),
           "mean_p_full": float(full.mean()),
           "mean_p_gold_removed": float(no_gold.mean()),
           "mean_p_wrong_removed": float(no_wrong.mean()),
           "wrong_caught": float((drop_wrong < ABLATION_MIN_DROP).mean()),
           "right_rejected": float((drop_gold < ABLATION_MIN_DROP).mean()),
           "by_lang": {}}
    for lang in ("en", "fr", "ar"):
        m = langs == lang
        out["by_lang"][lang] = {"n": int(m.sum()), "auroc_drop": auroc(drop_gold[m], drop_wrong[m]),
                                "wrong_caught": float((drop_wrong[m] < ABLATION_MIN_DROP).mean()),
                                "right_rejected": float((drop_gold[m] < ABLATION_MIN_DROP).mean())}
    for t in (0.05, 0.1, 0.15, 0.2, 0.3):                # the same rates at other thresholds
        out[f"at_{t}"] = {"wrong_caught": float((drop_wrong < t).mean()),
                          "right_rejected": float((drop_gold < t).mean())}
    (ROOT / "results/answer_ablation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
