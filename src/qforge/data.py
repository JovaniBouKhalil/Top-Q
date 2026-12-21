"""Dataset download, cleaning, leakage-free splitting and example building.

Pipeline (per language):
  1. download the parquet files from the Hugging Face Hub (once);
  2. keep only answers whose text really occurs at ``answer_start``
     (no guessed repairs), drop duplicated (context, question) pairs;
  3. split by ARTICLE TITLE into train / validation / test, so that no
     paragraph -- and no other paragraph of the same article -- is shared
     between partitions (prevents leakage of facts and wording);
  4. build one generator example per question:
        input  = context window with the answer sentence wrapped in <hl>
        target = "answer <sep> question"  (answer-first, see text_utils.build_target)
  5. for evaluation, group questions that share the same highlighted
     sentence: they become multiple references for that input;
  6. build balanced (window, question, label) pairs for the answerability
     checker using hard negatives (other paragraphs of the same article)
     and easy negatives (other articles).
"""
import json
import random
import urllib.request
from collections import defaultdict

import pandas as pd

from .config import (DATA_PROC, DATA_RAW, DATASETS, LANGS, MAX_EVAL_PER_LANG,
                     MAX_TRAIN_PER_LANG, SEED, SPLIT_FRACTIONS)
from .text_utils import (build_input, build_target, normalize, sentence_index,
                         split_sentences)


# ----------------------------------------------------------------------------
# 1. Download + load
# ----------------------------------------------------------------------------
def download_raw():
    """Download every parquet file listed in config.DATASETS (skips existing)."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for lang, info in DATASETS.items():
        for fname, url in info["files"]:
            path = DATA_RAW / fname
            if not path.exists():
                print(f"[{lang}] downloading {url}")
                urllib.request.urlretrieve(url, path)


def load_raw(lang):
    """Return one DataFrame with columns title, context, question, answer, answer_start."""
    frames = [pd.read_parquet(DATA_RAW / f) for f, _ in DATASETS[lang]["files"]]
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for r in df.itertuples():
        # the HF datasets store answers as {"text": [...], "answer_start": [...]}; keep the first one
        texts, starts = list(r.answers["text"]), list(r.answers["answer_start"])
        if not texts:
            continue
        rows.append(dict(title=str(r.title).strip(), context=r.context, question=r.question.strip(),
                         answer=texts[0].strip(), answer_start=int(starts[0])))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 2. Cleaning
# ----------------------------------------------------------------------------
def clean(df):
    """Keep exact answer spans, non-trivial questions and unique pairs."""
    n0 = len(df)
    # 1) the answer text must really be at answer_start in the paragraph (broken annotations are dropped)
    ok_span = [c[s:s + len(a)] == a for c, s, a in zip(df.context, df.answer_start, df.answer)]
    df = df[ok_span]
    # 2) remove too short / too long questions and answers
    df = df[df.question.str.len().between(8, 250) & df.answer.str.len().between(1, 120)]
    # 3) remove duplicated (paragraph, question) pairs, compared after normalisation
    df = df.assign(_k=df.context.map(normalize) + "||" + df.question.map(normalize))
    df = df.drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)
    stats = dict(raw=n0, kept=len(df), removed=n0 - len(df))
    return df, stats


# ----------------------------------------------------------------------------
# 3. Group split by article title
# ----------------------------------------------------------------------------
def split_by_title(df, seed=SEED):
    """Split 80/10/10 by ARTICLE: all paragraphs of one Wikipedia article go to the same split."""
    titles = sorted(df.title.unique())
    random.Random(seed).shuffle(titles)          # seeded shuffle -> same split every run
    n = len(titles)
    n_tr, n_va = int(SPLIT_FRACTIONS[0] * n), int(SPLIT_FRACTIONS[1] * n)
    # first 80 % of titles -> train, next 10 % -> validation, rest -> test
    part = {t: "train" for t in titles[:n_tr]}
    part.update({t: "validation" for t in titles[n_tr:n_tr + n_va]})
    part.update({t: "test" for t in titles[n_tr + n_va:]})
    df = df.assign(split=df.title.map(part))
    # Extra safety: a paragraph text that also appears in train is removed from eval.
    train_ctx = set(df[df.split == "train"].context.map(normalize))
    leak = (df.split != "train") & df.context.map(normalize).isin(train_ctx)
    return df[~leak].reset_index(drop=True)


# ----------------------------------------------------------------------------
# 4-5. Generator examples
# ----------------------------------------------------------------------------
def add_generator_fields(df):
    """Add the sentence index, model input and target for every question."""
    inputs, sentences, targets, sidx = [], [], [], []
    cache = {}                                    # split each paragraph into sentences only once
    for r in df.itertuples():
        spans = cache.setdefault(r.context, split_sentences(r.context))
        i = sentence_index(spans, r.answer_start)  # which sentence contains the answer
        # input: window around that sentence, with it wrapped in <hl>; target: "answer <sep> question"
        inputs.append(build_input(r.context, spans, i))
        sentences.append(r.context[spans[i][0]:spans[i][1]].strip())
        targets.append(build_target(r.question, r.answer))
        sidx.append(i)
    return df.assign(sent_idx=sidx, input=inputs, sentence=sentences, target=targets)


def group_for_eval(df):
    """One row per highlighted sentence, with every gold question as a reference."""
    g = df.groupby("input", sort=False)   # same input text = same highlighted sentence
    out = g.agg(lang=("lang", "first"), title=("title", "first"), context=("context", "first"),
                sentence=("sentence", "first"), references=("question", list),
                answers=("answer", list)).reset_index()
    return out


# ----------------------------------------------------------------------------
# 6. Answerability pairs
# ----------------------------------------------------------------------------
def window_text(model_input):
    """The context window without the task prefix and highlight markers
    (this is what the checker reads)."""
    return model_input.replace("generate question: ", "").replace("<hl>", "").strip()


def build_answerability_pairs(df, seed=SEED):
    """Balanced positives / negatives.

    positive : (window, its own gold question)                 label 1
    hard neg : (window, question of another paragraph, same article) label 0
    easy neg : (window, question of another article)          label 0
    A negative is discarded if its gold answer string occurs in the window
    (it might accidentally be answerable).
    """
    rng = random.Random(seed)
    rows = []
    by_title = defaultdict(list)                 # article title -> its questions
    for r in df.itertuples():
        by_title[r.title].append(r)
    all_rows = list(df.itertuples())
    for r in all_rows:
        w = window_text(r.input)
        # positive: the passage with its own question
        rows.append(dict(lang=r.lang, window=w, question=r.question, label=1, kind="positive"))
        # negative: half the time from the same article (hard), else from anywhere (easy)
        same = [x for x in by_title[r.title] if x.context != r.context]
        use_hard = bool(same) and rng.random() < 0.5
        pool = same if use_hard else all_rows
        for _ in range(10):                      # up to 10 tries to find a safe negative
            x = rng.choice(pool)
            if x.context != r.context and normalize(x.answer) not in normalize(w):
                rows.append(dict(lang=r.lang, window=w, question=x.question, label=0,
                                 kind="hard_negative" if use_hard else "easy_negative"))
                break
    out = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)   # shuffle
    return out


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def prepare_all(verbose=True):
    """Build every split for every language and write JSONL files.

    Returns a summary DataFrame (the dataset table used in the slides).
    """
    download_raw()
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    summary, gen_parts, eval_parts, ans_parts = [], defaultdict(list), defaultdict(list), defaultdict(list)
    for lang in LANGS:
        df, stats = clean(load_raw(lang))            # steps 1-2
        df = split_by_title(df).assign(lang=lang)    # step 3
        df = add_generator_fields(df)                # step 4
        for split in ["train", "validation", "test"]:
            part = df[df.split == split]
            if split == "train":
                # keep at most 2,500 training questions per language (balanced languages)
                part = part.sample(n=min(MAX_TRAIN_PER_LANG, len(part)), random_state=SEED)
                gen_parts[split].append(part)
                ans_parts[split].append(build_answerability_pairs(part))
            else:
                # step 5: one row per highlighted sentence, at most 300 per language
                grouped = group_for_eval(part)
                grouped = grouped.sample(n=min(MAX_EVAL_PER_LANG, len(grouped)), random_state=SEED)
                eval_parts[split].append(grouped)
                part = part[part.input.isin(set(grouped.input))]
                gen_parts[split].append(part)
                ans_parts[split].append(build_answerability_pairs(part))
            summary.append(dict(lang=lang, dataset=DATASETS[lang]["name"], license=DATASETS[lang]["license"],
                                split=split, articles=part.title.nunique(), questions=len(part),
                                sentence_groups=part.input.nunique(), raw_records=stats["raw"],
                                after_cleaning=stats["kept"]))
            if verbose:
                print(f"[{lang}] {split:10s} questions={len(part):5d} articles={part.title.nunique()}")
    # write every split as JSONL in data/processed/
    cols = ["lang", "title", "context", "question", "answer", "answer_start", "sentence", "input", "target"]
    for split in ["train", "validation", "test"]:
        pd.concat(gen_parts[split])[cols].to_json(DATA_PROC / f"gen_{split}.jsonl", orient="records",
                                                  lines=True, force_ascii=False)
        pd.concat(ans_parts[split]).to_json(DATA_PROC / f"answerability_{split}.jsonl", orient="records",
                                            lines=True, force_ascii=False)
        if split != "train":
            pd.concat(eval_parts[split]).to_json(DATA_PROC / f"eval_{split}.jsonl", orient="records",
                                                 lines=True, force_ascii=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(DATA_PROC / "dataset_summary.csv", index=False)
    check_no_leakage()                               # stops with an error if any split shares an article
    return summary


def load_split(kind, split):
    """kind in {gen, eval, answerability}."""
    return pd.read_json(DATA_PROC / f"{kind}_{split}.jsonl", lines=True)


def check_no_leakage():
    """Assert that no article title or paragraph is shared between splits."""
    parts = {s: load_split("gen", s) for s in ["train", "validation", "test"]}
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        for col in ["title", "context"]:
            key = lambda d: set(d.lang + "::" + d[col])      # e.g. "en::Normandy"
            inter = key(parts[a]) & key(parts[b])
            assert not inter, f"leakage: {len(inter)} {col}s shared by {a} and {b}"
    print("Leakage check passed: no title or paragraph shared between splits.")


if __name__ == "__main__":
    print(prepare_all().to_string())
    with open(DATA_PROC / "README.json", "w", encoding="utf-8") as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "files"} for k, v in DATASETS.items()},
                  f, indent=2, ensure_ascii=False)
