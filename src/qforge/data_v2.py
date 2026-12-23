"""Bigger, balanced training set for the "model-v2" experiments.

The validation and test files of data.py are NOT changed. Only the training set
grows, with the same number of questions in every language:

  en  SQuAD v1.1       more questions of our own training articles (CC BY-SA 4.0)
  fr  + PIAF v1.2      the later release of the PIAF we already use
                       (v1.1 is MIT; the v1.2 page gives no licence)
  ar  + TyDi QA        Arabic part of the gold-passage task (Apache 2.0)

Leakage rule: a new question is dropped if its article has the title of one of
our validation / test articles, if its paragraph shares 8 words in a row with
one of their paragraphs, or if another paragraph of the same article does.

The first questions of every language are the ones the old model was trained on,
and the smaller set is the beginning of the bigger one, so the only difference
between the runs is the amount of data.
"""
import hashlib
import json
import random
import urllib.parse
import urllib.request

import pandas as pd

from . import data
from .config import DATA_RAW, LANGS, ROOT, SEED
from .text_utils import normalize

OUT = ROOT / "data" / "processed_v2"            # rebuilt from the public files, not committed
MANIFEST = ROOT / "data" / "v2_manifest.json"   # counts + fingerprints, committed
SIZES = (4000, 8000)                            # training questions per language (runs A and B)
SHINGLE = 8                                     # words in a row that count as shared text
COLS = ["lang", "source", "title", "context", "question", "answer", "answer_start", "sentence", "input", "target"]

_TYDI = ("https://huggingface.co/datasets/google-research-datasets/tydiqa/resolve/"
         "da78f23f9119363459acbaf46bf89426ff26c259/secondary_task/")
# local name -> (download URL, SHA-256 of the file we tested)
FILES = {
    "tydi_train.parquet": (_TYDI + "train-00000-of-00001.parquet", "8139944554bcd89f6c4b167b93c9a63ec44a6d97b8caebe049061f78fcc0e786"),
    "tydi_validation.parquet": (_TYDI + "validation-00000-of-00001.parquet", "38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d"),
    "piaf-v1.2.json": ("https://static.data.gouv.fr/resources/piaf-le-dataset-francophone-de-questions-reponses/"
                       "20210323-174441/piaf-v1.2.json", "6f2734336d64e4a363bd6bbcc790a8ff993af51586f73a57f1d15a34d8440bf2"),
}


# ----------------------------------------------------------------------------
# Download + load
# ----------------------------------------------------------------------------
def download():
    """Download the extra files once and check that they are the ones we tested."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in FILES.items():
        path = DATA_RAW / name
        if not path.exists():
            print("downloading", name)
            urllib.request.urlretrieve(url, path)
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        assert found == sha, f"{name} is not the file we tested (delete it and try again)"


def align(context, answer, start):
    """Exact position of the answer, or -1.

    Many TyDi positions are a few characters too far (mostly 1). The answer text itself is
    right, so we look for it at the given position, then up to 7 characters around it."""
    for shift in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7):
        i = start + shift
        if i >= 0 and context[i:i + len(answer)] == answer:
            return i
    return -1


def load_tydi():
    """Arabic questions of TyDi QA, in the columns of data.load_raw."""
    rows = []
    for name in ("tydi_train.parquet", "tydi_validation.parquet"):
        for r in pd.read_parquet(DATA_RAW / name).itertuples():
            if not r.id.startswith("arabic") or not len(r.answers["text"]):
                continue
            answer = r.answers["text"][0].strip()
            start = align(r.context, answer, int(r.answers["answer_start"][0]))
            if answer and start >= 0:
                rows.append(dict(title=str(r.title).strip(), context=r.context, question=r.question.strip(),
                                 answer=answer, answer_start=start))
    return pd.DataFrame(rows)


def load_piaf12():
    """French questions of PIAF v1.2 (SQuAD-style JSON), in the columns of data.load_raw."""
    rows = []
    for art in json.loads((DATA_RAW / "piaf-v1.2.json").read_text(encoding="utf-8"))["data"]:
        for p in art["paragraphs"]:
            for q in p["qas"]:
                if q.get("answers"):
                    a = q["answers"][0]
                    rows.append(dict(title=art["title"].strip(), context=p["context"], question=q["question"].strip(),
                                     answer=a["text"].strip(), answer_start=int(a["answer_start"])))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# No overlap with validation / test
# ----------------------------------------------------------------------------
def title_key(title):
    """Article title without URL codes, underscores, case or punctuation."""
    return normalize(urllib.parse.unquote(str(title)).replace("_", " "))


def shingles(text, n=SHINGLE):
    """Every run of n words of a text (the whole text if it is shorter)."""
    w = normalize(text).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def drop_overlap(new, held_out):
    """Remove from ``new`` everything that touches the held-out (validation / test) articles."""
    titles = set(held_out.title.map(title_key))
    seen = set().union(*(shingles(c) for c in held_out.context.unique()))
    shared = {c: bool(shingles(c) & seen) for c in new.context.unique()}
    bad_text = new.context.map(shared)
    bad = new.title.map(title_key).isin(titles) | bad_text
    bad |= new.title.isin(set(new[bad_text].title))      # the whole article goes, not only the paragraph
    return new[~bad], int(bad.sum())


# ----------------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------------
def pair_key(df):
    """(paragraph, question) after normalisation: two rows with the same key are the same question."""
    return df.context.map(normalize) + "||" + df.question.map(normalize)


def fingerprint(df):
    """Short hash of the model inputs and targets, in order."""
    h = hashlib.sha256()
    for a, b in zip(df.input, df.target):
        h.update(f"{a}\t{b}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def build_language(lang, old_train):
    """Up to max(SIZES) training questions of one language, old ones first, and its counts."""
    split = data.split_by_title(data.clean(data.load_raw(lang))[0])       # same split as the old model
    held_out = split[split.split != "train"]
    pool = split[split.split == "train"].assign(source=data.DATASETS[lang]["name"].split(" (")[0])
    dropped = 0
    if lang in ("fr", "ar"):
        extra = load_piaf12() if lang == "fr" else load_tydi()
        extra, dropped = drop_overlap(data.clean(extra)[0], held_out)
        pool = pd.concat([pool, extra.assign(source="PIAF v1.2" if lang == "fr" else "TyDi QA")])
    pool = pool.assign(lang=lang, k=pair_key(pool)).drop_duplicates("k")
    old = set(pair_key(old_train[old_train.lang == lang]))
    first = pool[pool.k.isin(old)].sample(frac=1.0, random_state=SEED)
    rest = pool[~pool.k.isin(old)].sample(frac=1.0, random_state=SEED)
    assert len(first) == len(old), f"{lang}: {len(old) - len(first)} old training questions not found"
    kept = pd.concat([first, rest]).head(max(SIZES)).reset_index(drop=True)
    assert len(kept) == max(SIZES), f"{lang}: only {len(kept)} questions available"
    counts = dict(available=len(pool), dropped_for_overlap=dropped, old_questions=len(first),
                  sources=kept.source.value_counts().to_dict())
    return data.add_generator_fields(kept), counts


def prepare():
    """Write data/processed_v2/gen_train_<size>.jsonl and return the manifest.

    If data/v2_manifest.json exists, the result must match it exactly: this proves that
    Colab / Kaggle train and validate on the same questions as this repository."""
    download()
    if not (data.DATA_PROC / "eval_test.jsonl").exists():
        data.prepare_all(verbose=False)                   # the unchanged splits of the old model
    parts, counts = {}, {}
    old_train = data.load_split("gen", "train")
    for lang in LANGS:
        parts[lang], counts[lang] = build_language(lang, old_train)
        print(lang, counts[lang])
    OUT.mkdir(parents=True, exist_ok=True)
    prints = {f"old_{s}": fingerprint(data.load_split("gen", s)) for s in ("train", "validation", "test")}
    prints["eval_validation"] = hashlib.sha256("\n".join(data.load_split("eval", "validation").input).encode()).hexdigest()[:16]
    prints["eval_test"] = hashlib.sha256("\n".join(data.load_split("eval", "test").input).encode()).hexdigest()[:16]
    for size in SIZES:
        df = pd.concat([parts[lang].head(size) for lang in LANGS])[COLS]
        check(df)
        df.to_json(OUT / f"gen_train_{size}.jsonl", orient="records", lines=True, force_ascii=False)
        prints[f"train_{size}"] = fingerprint(df)
    manifest = dict(per_language=counts, fingerprints=prints)
    if MANIFEST.exists():
        saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert saved == manifest, f"the data differs from the committed manifest:\n{saved}\n{manifest}"
        print("data identical to the committed manifest")
    else:
        MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def check(train):
    """Stop with an error if a training row is wrong or touches validation / test."""
    assert (train.lang.value_counts() == len(train) // len(LANGS)).all(), "languages are not balanced"
    assert all(c[s:s + len(a)] == a for c, s, a in zip(train.context, train.answer_start, train.answer))
    for split in ("validation", "test"):
        held = data.load_split("gen", split)
        for lang in LANGS:
            t, h = train[train.lang == lang], held[held.lang == lang]
            assert not set(t.title.map(title_key)) & set(h.title.map(title_key)), f"{lang}: article shared with {split}"
            assert not set(t.context.map(normalize)) & set(h.context.map(normalize)), f"{lang}: paragraph shared with {split}"


def load_train(size):
    """Training questions of run A (4000 per language) or B (8000)."""
    return pd.read_json(OUT / f"gen_train_{size}.jsonl", lines=True)


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2, ensure_ascii=False))
