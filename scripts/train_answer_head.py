"""Fine-tune and evaluate the answer-check reader (src/qforge/answer_check.py).

1. Build (question, 3-sentence window, answer span) examples from the
   generator's train / validation / test splits (study mode uses a longer window).
2. Fine-tune XLM-R base + LoRA r16 + span head (2 epochs, warmup + cosine).
3. Validation: pick the confidence threshold that rejects at most 3 % of the
   gold answers while catching as many wrong answers as possible
   (wrong answer = a span of the same sentence, same length, no overlap).
4. Test: exact match / F1 of the reader, per language, and at that threshold
   the share of right answers kept and wrong answers caught.

Writes artifacts/answer_check/qa_lora_trainable.npz and results/answer_check.json.
Usage: python scripts/train_answer_head.py [--epochs 2] [--max-train N]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qforge import answer_check as AC  # noqa: E402
from qforge import answerability  # noqa: E402


def load_split(name):
    """Generator examples of a split with the 3-sentence window around their answer."""
    rows = [json.loads(l) for l in open(ROOT / f"data/processed/gen_{name}.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["answer"] and r["answer"] in r["context"]]
    for r in rows:
        r["window"] = AC.answer_window(r["context"], r["answer_start"])
    return [r for r in rows if r["answer"] in r["window"]]


def examples(rows, tok):
    """Encoded inputs and (start, end) labels; rows whose answer was cut off by truncation are dropped."""
    x = AC.encode([r["question"] for r in rows], [r["window"] for r in rows])
    y = AC.span_labels(x["token_ids"], [r["answer"] for r in rows], tok)
    keep = np.where(y[:, 0] >= 0)[0]                 # -1 = answer not found in the tokens
    return {k: v[keep] for k, v in x.items()}, y[keep], [rows[i] for i in keep]


def wrong_span(sentence, answer, rng):
    """A span of the sentence as long as the answer that does not overlap it (a realistic wrong answer)."""
    words, a = sentence.split(), answer.split()
    n = max(1, min(len(a), 6))
    start = sentence.find(answer)
    a_lo = len(sentence[:start].split()) if start >= 0 else -1
    a_hi = a_lo + len(a)
    options = [i for i in range(len(words) - n + 1) if i + n <= a_lo or i >= a_hi]
    if not options:
        return None
    i = rng.choice(options)
    return " ".join(words[i:i + n]).strip(" ,.;:")


def agreement(reader, rows, seed=0):
    """Per row: reader span, confidence, agrees with gold, agrees with a wrong span (or None)."""
    rng = random.Random(seed)
    res = reader.read([r["question"] for r in rows], [r["window"] for r in rows], with_confidence=True)
    out = []
    for (t, p), r in zip(res, rows):
        w = wrong_span(r["sentence"], r["answer"], rng)
        ok_w = w and w not in r["answer"] and r["answer"] not in w
        out.append(dict(found=t, conf=p, gold=AC.answers_agree(t, r["answer"]),
                        wrong=AC.answers_agree(t, w) if ok_w else None))
    return out


def rates(ag, t):
    """At threshold t: (share of right answers rejected, share of wrong answers caught)."""
    right_rej = np.mean([(not a["gold"]) and a["conf"] >= t for a in ag])
    ws = [a for a in ag if a["wrong"] is not None]
    caught = np.mean([(not a["wrong"]) and a["conf"] >= t for a in ws])
    return float(right_rej), float(caught)


def main():
    """Train the reader, choose its threshold on validation, evaluate on test, save everything."""
    import keras
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-train", type=int, default=0)
    args = ap.parse_args()

    tok = answerability.get_preprocessor(AC.SEQ_LEN).tokenizer
    train, val, test = load_split("train"), load_split("validation"), load_split("test")
    if args.max_train:
        random.Random(0).shuffle(train); train = train[:args.max_train]
    xtr, ytr, _ = examples(train, tok)
    xva, yva, val = examples(val, tok)
    print(f"train {len(ytr)}  validation {len(yva)}  test rows {len(test)}", flush=True)

    steps = int(np.ceil(len(ytr) / args.batch)) * args.epochs   # total steps for the warm-up + cosine schedule
    model = AC.build_reader(lr=args.lr, total_steps=steps)
    t0 = time.time()
    # two targets: the start token and the end token of the answer
    hist = model.fit(xtr, [ytr[:, 0], ytr[:, 1]], validation_data=(xva, [yva[:, 0], yva[:, 1]]),
                     epochs=args.epochs, batch_size=args.batch, shuffle=True, verbose=2)
    AC.save(model)
    reader = AC.AnswerReader(model)

    # threshold on validation: reject at most 3 % of right answers
    ag_val = agreement(reader, val)
    grid = [round(t, 2) for t in np.arange(0.0, 0.95, 0.05)]
    table = {t: rates(ag_val, t) for t in grid}
    best = min((t for t in grid if table[t][0] <= 0.03), default=0.9)

    # test: exact match / F1 of the reader and the rates at the chosen threshold, per language
    ag = agreement(reader, test)
    found = [a["found"] for a in ag]
    res = {"n_train": int(len(ytr)), "epochs": args.epochs, "train_minutes": round((time.time() - t0) / 60, 1),
           "val_loss": [round(float(v), 3) for v in hist.history["val_loss"]],
           "min_confidence": best,
           "validation_tradeoff": {str(t): {"right_rejected": round(a, 3), "wrong_caught": round(b, 3)}
                                   for t, (a, b) in table.items()},
           "test": {}}
    for lang in ("en", "fr", "ar", "all"):
        idx = [i for i, r in enumerate(test) if lang in ("all", r["lang"])]
        sub = [ag[i] for i in idx]
        rr, wc = rates(sub, best)
        res["test"][lang] = {
            "n": len(idx),
            "exact_match": round(float(np.mean([AC.normalize(found[i]) == AC.normalize(test[i]["answer"]) for i in idx])), 3),
            "f1": round(float(np.mean([AC.token_f1(found[i], test[i]["answer"]) for i in idx])), 3),
            "right_answer_rejected": round(rr, 3), "wrong_answer_caught": round(wc, 3)}
    (ROOT / "results/answer_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
