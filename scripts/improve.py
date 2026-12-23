"""model-v2 experiments. Same models as before; every choice is made on VALIDATION only.

    python scripts/improve.py data              balanced training sets, checked against data/v2_manifest.json
    python scripts/improve.py train-gen 4000    experiment 1, run A: T5Gemma 2 + LoRA r4, 4,000 questions per language
    python scripts/improve.py train-gen 8000    experiment 1, run B: 8,000 per language
    python scripts/improve.py eval-gen          old model, A and B on validation -> choice of the generator
    python scripts/improve.py train-reader      experiment 2: the XLM-R answer reader on 8,000 per language
    python scripts/improve.py eval-reader       old / new reader x old / new comparison -> choice of the check
    python scripts/improve.py retry-reader      the reader again with a lower learning rate (see "Second attempt")
    python scripts/improve.py eval-retry        same comparison and same rule as eval-reader, for the second attempt
    python scripts/improve.py test --final      ONCE, at the very end: the chosen version on the test set

Finished steps are skipped, so the same commands can be run again after a disconnection.
With QF_BACKUP=<folder> every finished step is copied there and restored from there.
``--dry`` runs the same code on a few rows with a tiny random generator (no result is meaningful).

Rules, fixed before training
  generator  The new model must have a higher ROUGE-L than the old one overall. It is refused if, in any
             language, the 95 % interval of the ROUGE-L difference is entirely below 0, or if "answer found
             in the text" or "well-formed" falls by more than 2 points overall. Best ROUGE-L wins;
             if both are refused, the old model stays.
  check      At most 3 % of right answers rejected, one limit per language. The version that catches the
             most wrong answers in French + Arabic wins, if English does not lose more than 3 points,
             if it beats the check now online, and if it rejects at most 5 % of right answers in every
             language on articles that were not used to pick its limits. Otherwise the old check stays.

Second attempt of the reader, decided after the first validation results
  The first new reader improved in English and French but learned nothing in Arabic: its loss there equals
  a random guess, even on training questions, although the labels are right. The likely cause is the
  learning rate (1e-3), not proven. Only the learning rate changes: 3e-4, then 1e-4 if a language still
  does not learn. Training stops as soon as a language is no better than a random guess after epoch 1.
  The rule above is unchanged, and the first attempt stays in the results.
"""
import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qforge import config as C  # noqa: E402
from qforge import data, data_v2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["data", "train-gen", "eval-gen", "train-reader", "eval-reader", "retry-reader", "eval-retry", "test"])
ap.add_argument("size", nargs="?", type=int, choices=data_v2.SIZES)
ap.add_argument("--final", action="store_true")
ap.add_argument("--dry", action="store_true")
args = ap.parse_args()

ART = C.ARTIFACTS / "_smoke_v2" if args.dry else C.ARTIFACTS        # trained files
RES = ART / "results" if args.dry else C.RESULTS / "v2"             # tables
NAME = "v2_{}_r4"                                                   # adapter name of a run
READER = ART / "answer_check" / "qa_lora_v2_trainable.npz"
RETRY = ART / "answer_check" / "qa_lora_v2_retry_trainable.npz"
RETRY_RATES = (3e-4, 1e-4)                                          # tried in this order; the first one that learns is kept
RANK, READER_SIZE = 4, max(data_v2.SIZES)
BACKUP = os.environ.get("QF_BACKUP")


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def sync(restore=False):
    """Copy the new files to the backup folder, or back from it after a disconnection."""
    if not BACKUP or args.dry:
        return
    pairs = [(p, Path(BACKUP) / p.relative_to(ROOT)) for p in (ART / "generator", READER.parent, RES)]
    for here, there in pairs:
        src, dst = (there, here) if restore else (here, there)
        for f in src.glob("*") if src.exists() else []:
            new = f.name.startswith(("v2_", "qa_lora_v2")) or src.name == "v2"
            if new and f.is_file() and not (restore and (dst / f.name).exists()):
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst / f.name)


def write(name, obj):
    """Save a table (.csv) or a dict (.json) in the results folder."""
    RES.mkdir(parents=True, exist_ok=True)
    if name.endswith(".csv"):
        obj.to_csv(RES / name, index=False)
    else:
        (RES / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def read(name):
    """A saved result, or None."""
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def few(df, n):
    """In a dry run: the first n rows of every language."""
    return df.groupby("lang").head(n).reset_index(drop=True) if args.dry else df


def libraries():
    """Import the deep-learning code (slow); TensorFlow only prepares text, the GPU is for JAX."""
    if args.dry:
        os.environ["QF_DRY_RUN"] = "1"
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import jax
    from qforge import answer_check, answerability, generator
    if args.dry:
        generator.ARTIFACTS = ART
    print("device:", jax.devices()[0], flush=True)
    assert args.dry or not args.step.startswith("train") or jax.default_backend() == "gpu", "no GPU: choose a T4 GPU first"
    return generator, answerability, answer_check


# ---------------------------------------------------------------------------
# experiment 1: the generator
# ---------------------------------------------------------------------------
def train_generator(size):
    """The old recipe (rank 4, 1 epoch, same learning rate and batch) on the bigger set."""
    generator, _, _ = libraries()
    name = NAME.format(size)
    if (ART / "generator" / f"{name}.lora.h5").exists() and not args.dry:
        return print(name, "is already trained")
    train, val = few(data_v2.load_train(size), 8), few(data.load_split("gen", "validation"), 3)
    model = generator.build(rank=RANK, model=generator.text_only_model())
    trainable, total = generator.count_params(model)
    print(f"{name}: {len(train)} questions, {trainable:,} trained weights of {total:,}", flush=True)
    t0 = time.time()
    hist, sec = generator.train(model, train, val)
    generator.save_adapter(model, name)
    write(f"train_{size}.json", dict(name=name, rank=RANK, questions=len(train), epochs=C.GEN_EPOCHS, trainable=trainable,
                                     minutes=(time.time() - t0) / 60, sec_per_step=sec, history=hist))


def score_generator(generator, name, rank, ev, checker):
    """Questions of one adapter on ``ev`` with every metric of the project."""
    from qforge.evaluate import evaluate_system
    model = generator.load_adapter(name, rank=rank, model=generator.text_only_model())
    generator.set_decoding(model, "greedy")
    return evaluate_system(name, lambda x, langs: generator.generate(model, x, batch_size=32), ev, checker)


def differences(new, old, cols):
    """Paired difference new - old on the same inputs, overall and per language, with a 95 % paragraph bootstrap."""
    from qforge.metrics import bootstrap_ci
    old = old.set_index("input").loc[new.input]
    rows = []
    for lang in ["all"] + C.LANGS:
        m = np.ones(len(new), bool) if lang == "all" else (new.lang == lang).values
        for c in cols:
            d = new[c].values[m].astype(float) - old[c].values[m].astype(float)
            lo, hi = bootstrap_ci(d, new.context.values[m])
            rows.append(dict(system=new.system.iloc[0], lang=lang, metric=c, n=int(m.sum()), diff=d.mean(), low=lo, high=hi))
    return pd.DataFrame(rows)


def choose_generator(table, diff):
    """Apply the rule written at the top of this file."""
    allowed, why = [], {}
    for name, d in diff.groupby("system"):
        get = lambda lang, metric, col: float(d[(d.lang == lang) & (d.metric == metric)][col].iloc[0])
        problems = [] if get("all", "rougeL", "diff") > 0 else ["ROUGE-L is not higher overall"]
        problems += [f"ROUGE-L clearly lower in {lang}" for lang in C.LANGS if get(lang, "rougeL", "high") < 0]
        problems += [f"{m} fell by more than 2 points" for m in ("answer_grounded", "well_formed") if get("all", m, "diff") < -0.02]
        why[name] = problems or ["accepted"]
        if not problems:
            allowed.append(name)
    score = table[table.lang == "all"].set_index("system").rougeL
    best = max(allowed, key=lambda n: score[n]) if allowed else "multi_r4"
    clear = best != "multi_r4" and float(diff[(diff.system == best) & (diff.lang == "all") & (diff.metric == "rougeL")].low.iloc[0]) > 0
    return dict(chosen=best, clear_improvement=clear, rule=why)


def evaluate_generators():
    """Old model, run A and run B on the same validation inputs, on the same machine."""
    if read("generator_choice.json") and not args.dry:
        return print("already done:", read("generator_choice.json"))
    names = [NAME.format(s) for s in data_v2.SIZES]
    missing = [n for n in names if not (ART / "generator" / f"{n}.lora.h5").exists()]
    assert not missing, f"train these first: {missing}"
    generator, answerability, _ = libraries()
    ev = few(data.load_split("eval", "validation"), 2)
    clf = answerability.load()
    checker = lambda q, w: answerability.predict_proba(clf, q, w)
    frames, rows = {}, []
    for name in ["multi_r4"] + names:
        if args.dry and name == "multi_r4":            # the real old adapter does not fit the tiny model
            generator.save_adapter(generator.build(rank=RANK, model=generator.text_only_model()), name)
        frames[name], r = score_generator(generator, name, RANK, ev, checker)
        rows += r
        print(name, "done", flush=True)
    table = pd.DataFrame(rows)
    cols = ["rougeL", "answer_grounded", "well_formed", "answerable", "answer_leak"]
    diff = pd.concat([differences(frames[n], frames["multi_r4"], cols) for n in names])
    write("validation_generator.csv", table)
    write("validation_generator_differences.csv", diff)
    pd.concat(frames.values()).drop(columns="context").to_json(RES / "validation_generator_questions.jsonl",
                                                               orient="records", lines=True, force_ascii=False)
    choice = choose_generator(table, diff)
    write("generator_choice.json", choice)
    print(table[["system", "lang", "n", "rougeL", "chrF", *cols[1:]]].round(3).to_string(index=False))
    print(diff[diff.metric == "rougeL"].round(3).to_string(index=False))
    print(json.dumps(choice, indent=2))


# ---------------------------------------------------------------------------
# experiment 2: the answer check
# ---------------------------------------------------------------------------
def reader_rows(df):
    """Rows of the reader: 3-sentence window around the answer (same as train_answer_head.load_split)."""
    from qforge.answer_check import answer_window
    rows = [r for r in df.to_dict("records") if r["answer"] and r["answer"] in r["context"]]
    for r in rows:
        r["window"] = answer_window(r["context"], r["answer_start"])
    return [r for r in rows if r["answer"] in r["window"]]


def train_reader():
    """The old recipe (LoRA r16, 2 epochs, batch 16) on the balanced set. The test set is not read."""
    import train_answer_head as old
    _, answerability, AC = libraries()
    if READER.exists() and not args.dry:
        return print("the reader is already trained")
    tok = answerability.get_preprocessor(AC.SEQ_LEN).tokenizer
    train = reader_rows(few(data_v2.load_train(READER_SIZE), 6))
    val = reader_rows(few(data.load_split("gen", "validation"), 3))
    print("preparing", len(train), "questions", flush=True)
    xtr, ytr, _ = old.examples(train, tok)
    xva, yva, _ = old.examples(val, tok)
    epochs, batch = (1, 6) if args.dry else (2, 16)
    model = AC.build_reader(total_steps=int(np.ceil(len(ytr) / batch)) * epochs)
    t0 = time.time()
    hist = model.fit(xtr, [ytr[:, 0], ytr[:, 1]], validation_data=(xva, [yva[:, 0], yva[:, 1]]),
                     epochs=epochs, batch_size=batch, shuffle=True, verbose=1)
    AC.save(model, READER)
    write("train_reader.json", dict(questions=len(ytr), epochs=epochs, minutes=(time.time() - t0) / 60, history=hist.history))


def language_losses(model, x, y, langs):
    """Loss per language divided by the loss of a random guess: 1 = nothing learned, lower is better."""
    start, end = (np.asarray(t, "float64") for t in model.predict(x, batch_size=16, verbose=0))
    ratio = {}
    guess = 2 * np.log(x["window_mask"].sum(axis=1))
    loss = np.zeros(len(y))
    for logits, gold in ((start, y[:, 0]), (end, y[:, 1])):
        top = logits.max(axis=1)
        loss += np.log(np.exp(logits - top[:, None]).sum(axis=1)) + top - logits[np.arange(len(y)), gold]
    for lang in C.LANGS:
        m = np.array([l == lang for l in langs])
        ratio[lang] = float(loss[m].mean() / guess[m].mean())
    return ratio


def not_learning(ratio, limit=0.95):
    """Languages where the reader is (almost) no better than a random guess."""
    return [lang for lang, r in ratio.items() if not r < limit]       # "not <" also catches NaN


def retry_reader():
    """Second attempt: same data, model, epochs and batch as train_reader, lower learning rate, watched per language."""
    import train_answer_head as old
    _, answerability, AC = libraries()
    if RETRY.exists() and not args.dry:
        return print("the second reader is already trained")
    tok = answerability.get_preprocessor(AC.SEQ_LEN).tokenizer
    train = reader_rows(few(data_v2.load_train(READER_SIZE), 6))
    val = reader_rows(few(data.load_split("gen", "validation"), 3))
    print("preparing", len(train), "questions", flush=True)
    xtr, ytr, _ = old.examples(train, tok)
    xva, yva, val = old.examples(val, tok)
    langs = [r["lang"] for r in val]
    epochs, batch, every = (1, 6, 2) if args.dry else (2, 16, 350)    # every: training steps between two checks
    steps = int(np.ceil(len(ytr) / batch))                            # per epoch
    log = []
    for rate in RETRY_RATES:
        model = AC.build_reader(lr=rate, total_steps=steps * epochs)
        rng, t0, bad, checks = np.random.default_rng(C.SEED), time.time(), [], []
        for epoch in range(epochs):
            order = rng.permutation(len(ytr))
            # several short fit() calls: the optimizer and its learning-rate schedule continue from one to the next
            for a in range(0, len(order), every * batch):
                part = order[a:a + every * batch]
                model.fit({k: v[part] for k, v in xtr.items()}, [ytr[part, 0], ytr[part, 1]], batch_size=batch, shuffle=False, verbose=0)
                done = epoch * steps + min(steps, a // batch + every)
                ratio = language_losses(model, xva, yva, langs)
                checks.append(dict(step=done, **ratio))
                print(f"rate {rate:g}  step {done}/{steps * epochs}  {(time.time() - t0) / 60:.1f} min  loss / random guess:",
                      {k: round(v, 2) for k, v in ratio.items()}, flush=True)
                bad = not_learning(ratio)
                if bad and done >= steps and not args.dry:
                    break
            if bad and not args.dry:
                break
        log.append(dict(rate=rate, learned=not bad, not_learning=bad, minutes=(time.time() - t0) / 60, checks=checks))
        write("train_reader_retry.json", dict(questions=len(ytr), epochs=epochs, batch=batch, attempts=log))
        if not bad or args.dry:
            AC.save(model, RETRY)
            return print("saved: every language learned" if not bad else "saved (rehearsal)")
        print(f"stopped: {bad} did not learn with rate {rate:g}", flush=True)
    print("no learning rate worked for every language: the first choice of the check stands")


def read_answers(AC, path, rows, seeds):
    """What a reader finds for each question, with ``seeds`` wrong answers per question to catch."""
    from train_answer_head import wrong_span
    found = AC.AnswerReader(AC.load(path)).read([r["question"] for r in rows], [r["window"] for r in rows], with_confidence=True)
    rngs = [random.Random(s) for s in range(seeds)]
    out = []
    for (text, conf), r in zip(found, rows):
        wrong = {wrong_span(r["sentence"], r["answer"], g) for g in rngs}
        wrong = sorted(w for w in wrong if w and w not in r["answer"] and r["answer"] not in w)
        out.append(dict(lang=r["lang"], title=r["title"], answer=r["answer"], found=text, conf=conf, wrong_answers=wrong))
    return out


def judged(found, matching):
    """Add gold / wrong agreement with the old ("words") or the new ("light") comparison."""
    from qforge.answer_check import answers_agree
    from qforge.answer_match import agree
    same = (lambda a, b, lang: answers_agree(a, b)) if matching == "words" else agree
    return [dict(r, gold=same(r["found"], r["answer"], r["lang"]),
                 wrong=[same(r["found"], w, r["lang"]) for w in r["wrong_answers"]]) for r in found]


def choose_check(table):
    """Apply the rule written at the top of this file."""
    caught = table.pivot(index="version", columns="lang", values="wrong_caught")
    online, rejected = caught.loc["online now"], table.groupby("version").right_rejected.max()
    score = (caught.fr + caught.ar) / 2
    ok = [v for v in caught.index if v != "online now" and rejected[v] <= 0.05 and caught.en[v] >= online.en - 0.03 and score[v] > score["online now"]]
    return max(ok, key=lambda v: score[v]) if ok else "online now"


def evaluate_readers(new="new", path_new=READER, suffix=""):
    """Old / new reader x old / new comparison on validation. The second attempt has its own result files."""
    from qforge.answer_match import cross_fit, pick_limit, rates
    if read(f"check_choice{suffix}.json") and not args.dry:
        return print("already done:", read(f"check_choice{suffix}.json"))
    if suffix and not path_new.exists() and read("train_reader_retry.json"):
        return print("the second attempt gave no usable reader: the first choice of the check stands")
    assert path_new.exists(), "train the reader first"
    _, _, AC = libraries()
    rows = reader_rows(few(data.load_split("gen", "validation"), 4))
    table, limits = [], {}
    for reader, path in (("old", AC.QA_PATH), (new, path_new)):
        found = read_answers(AC, path, rows, seeds=5)
        write(f"validation_reader_{reader}{suffix if reader == 'old' else ''}.json", found)
        for matching in ("words", "light"):
            j = judged(found, matching)
            versions = [f"{reader} reader, {matching}"] + (["online now"] if (reader, matching) == ("old", "words") else [])
            for v in versions:
                for lang in C.LANGS:
                    r = [x for x in j if x["lang"] == lang]
                    limits.setdefault(v, {})[lang] = AC.MIN_CONFIDENCE if v == "online now" else pick_limit(r)
                    # "online now" has one fixed limit; the others are measured on articles not used to pick theirs
                    rej, caught = rates(r, AC.MIN_CONFIDENCE) if v == "online now" else cross_fit(r)
                    table.append(dict(version=v, lang=lang, n=len(r), right_rejected=rej, wrong_caught=caught,
                                      reader_f1=float(np.mean([AC.token_f1(x["found"], x["answer"]) for x in r])), limit=limits[v][lang]))
    table = pd.DataFrame(table)
    best = choose_check(table)
    write(f"validation_check{suffix}.csv", table)
    write(f"check_choice{suffix}.json", dict(chosen=best, limits=limits[best]))
    print(table.round(3).to_string(index=False))
    print("chosen:", best, limits[best])


# ---------------------------------------------------------------------------
# the end: test set, once
# ---------------------------------------------------------------------------
def final_test():
    """The chosen version on the test set, next to the published scores of the old one."""
    assert args.final or args.dry, "the test set is run once, at the very end: add --final"
    started = RES / "TEST_WAS_RUN.txt"
    assert args.dry or not started.exists(), ("the test set was already run; its result is in results/v2/ "
                                                 "(if it crashed before showing any score, delete TEST_WAS_RUN.txt)")
    gen, chk = read("generator_choice.json"), read("check_choice_retry.json") or read("check_choice.json")
    assert gen and chk, "choose the final version on validation first"
    generator, answerability, AC = libraries()
    ev = data.load_split("eval", "validation" if args.dry else "test")        # a dry run never opens the test set
    gold = data.load_split("gen", "validation" if args.dry else "test")
    ev, gold = few(ev, 2), few(gold, 4)
    RES.mkdir(parents=True, exist_ok=True)
    started.write_text(time.strftime("started %Y-%m-%d %H:%M\n") + json.dumps(dict(generator=gen["chosen"], check=chk["chosen"])))
    if gen["chosen"] == "multi_r4":
        print("the old generator stays: its published test scores are unchanged")
    else:
        clf = answerability.load()
        df, rows = score_generator(generator, gen["chosen"], RANK, ev, lambda q, w: answerability.predict_proba(clf, q, w))
        old = pd.read_csv(C.RESULTS / "test_metrics.csv")
        table = pd.concat([old[old.system == "t5gemma2_multi_r4_greedy"], pd.DataFrame(rows)])
        write("test_generator.csv", table)
        df.drop(columns="context").to_json(RES / "test_generator_questions.jsonl", orient="records", lines=True, force_ascii=False)
        print(table[["system", "lang", "n", "rougeL", "chrF", "answer_grounded", "well_formed", "answerable"]].round(3).to_string(index=False))
    if chk["chosen"] == "online now":
        return print("the old answer check stays: its published test scores are unchanged")
    from qforge.answer_match import rates
    reader, matching = chk["chosen"].split(" reader, ")
    found = judged(read_answers(AC, {"new": READER, "retry": RETRY, "old": AC.QA_PATH}[reader], reader_rows(gold), seeds=1), matching)
    before = json.loads((C.RESULTS / "answer_check.json").read_text())["test"]
    table = []
    for lang in C.LANGS:
        r = [x for x in found if x["lang"] == lang]
        rej, caught = rates(r, chk["limits"][lang])
        table.append(dict(lang=lang, n=len(r), old_right_rejected=before[lang]["right_answer_rejected"], new_right_rejected=rej,
                          old_wrong_caught=before[lang]["wrong_answer_caught"], new_wrong_caught=caught))
    write("test_check.csv", pd.DataFrame(table))
    print(pd.DataFrame(table).round(3).to_string(index=False))


if __name__ == "__main__":
    sync(restore=True)
    if args.step == "train-gen" and not args.size:
        ap.error("train-gen needs 4000 or 8000")
    {"data": data_v2.prepare, "train-gen": lambda: train_generator(args.size), "eval-gen": evaluate_generators,
     "train-reader": train_reader, "eval-reader": evaluate_readers,
     "retry-reader": retry_reader, "eval-retry": lambda: evaluate_readers("retry", RETRY, "_retry"), "test": final_test}[args.step]()
    sync()
