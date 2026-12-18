"""Evaluation metrics for generated questions.

Reference-based (multi-reference: every gold question written for the same
highlighted sentence counts as a valid reference):
  * BLEU-4   (sacrebleu, corpus level)              -- n-gram precision
  * chrF++   (sacrebleu, corpus level)              -- character n-grams, robust for Arabic morphology
  * ROUGE-L  (rouge_score, best reference, F1)      -- longest common subsequence

Reference-free (they do not need a gold question):
  * answerability    -- XLM-R checker probability that the question can be
                        answered from the context window (answerability.py)
  * relevance        -- share of the question's content words that occur in the
                        highlighted sentence / window (lexical grounding)
  * answer_grounded  -- the generated answer is literally present in the window
  * answer_leak      -- the answer is copied inside its own question (bad)
  * well_formed      -- ends with ? / ؟ and is 3-30 words long
Plus a paragraph bootstrap 95 % confidence interval for each mean.
"""
import numpy as np
import sacrebleu
from rouge_score import rouge_scorer

from .text_utils import UnicodeTokenizer, normalize, tokenize

_rouge = rouge_scorer.RougeScorer(["rougeL"], tokenizer=UnicodeTokenizer())

# Tiny stop-word lists so that "relevance" counts content words only.
STOP = set("""the a an of in on at to for is are was were be been by with from and or what which who whom
whose when where why how did does do that this these those it its as into than then there their
le la les l de des du un une et ou est sont était été en dans au aux pour par sur avec que qui quoi
quel quelle quels quelles quand où comment pourquoi combien ce cette ces il elle ils elles a d qu
في من على إلى عن ما ماذا متى أين كيف لماذا هل هو هي التي الذي التى كان كانت مع أو ثم أن إن لم
""".split())


def bleu_chrf(hyps, refs_list):
    """Corpus BLEU and chrF++ with a variable number of references.

    sacrebleu needs the same number of reference streams for every sentence,
    so shorter reference lists are padded by repeating their first reference
    (a repeated reference does not change either score)."""
    k = max(len(r) for r in refs_list)
    streams = [[refs[i] if i < len(refs) else refs[0] for refs in refs_list] for i in range(k)]
    bleu = sacrebleu.corpus_bleu(hyps, streams, tokenize="intl").score
    chrf = sacrebleu.corpus_chrf(hyps, streams, word_order=2).score
    return bleu, chrf


def rouge_l(hyp, refs):
    return max(_rouge.score(r, hyp)["rougeL"].fmeasure for r in refs)


def content_words(text):
    return [w for w in tokenize(text) if w not in STOP and len(w) > 1]


def relevance(question, source):
    """Fraction of the question's content words that appear in ``source``."""
    q = content_words(question)
    if not q:
        return 0.0
    src = set(tokenize(source))
    return sum(w in src for w in q) / len(q)


def well_formed(question):
    n = len(question.split())
    return float(question.strip().endswith(("?", "\u061F")) and 3 <= n <= 30)


def answer_grounded(answer, window):
    return float(bool(answer) and normalize(answer) in normalize(window))


def answer_leak(question, answer):
    a = normalize(answer)
    return float(bool(a) and len(a) > 2 and a in normalize(question))


def bootstrap_ci(values, groups=None, n=1000, seed=42):
    """95 % CI of the mean, resampling whole paragraphs (``groups``) so that
    questions from the same paragraph are not treated as independent."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(values))
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    means = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        means.append(values[np.concatenate([idx[g] for g in pick])].mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score_predictions(df):
    """``df`` needs columns: question (generated), answer (generated, may be ''),
    references (list), sentence, window, context.  Returns per-row metrics and
    the corpus-level BLEU / chrF++."""
    df = df.copy()
    df["rougeL"] = [rouge_l(h, r) for h, r in zip(df.question, df.references)]
    df["relevance"] = [relevance(q, s) for q, s in zip(df.question, df.window)]
    df["well_formed"] = df.question.map(well_formed)
    df["answer_grounded"] = [answer_grounded(a, w) for a, w in zip(df.answer, df.window)]
    df["answer_leak"] = [answer_leak(q, a) for q, a in zip(df.question, df.answer)]
    bleu, chrf = bleu_chrf(list(df.question), list(df.references))
    return df, dict(BLEU=bleu, chrF=chrf)


def summarize(df, corpus, extra_cols=("answerable",)):
    """Mean of every per-row metric + bootstrap CI for ROUGE-L."""
    out = dict(corpus)
    for c in ["rougeL", "relevance", "well_formed", "answer_grounded", "answer_leak", *extra_cols]:
        if c in df:
            out[c] = float(df[c].mean())
    lo, hi = bootstrap_ci(df.rougeL, df.context)
    out["rougeL_ci"] = f"[{lo:.3f}, {hi:.3f}]"
    out["n"] = len(df)
    return out


# ----------------------------------------------------------------------------
# Classifier metrics (answerability checker)
# ----------------------------------------------------------------------------
def expected_calibration_error(probs, labels, bins=10):
    """ECE: weighted mean |accuracy - confidence| over equal-width bins of the
    predicted probability of the positive class."""
    probs, labels = np.asarray(probs), np.asarray(labels)
    conf = np.where(probs >= 0.5, probs, 1 - probs)
    pred = (probs >= 0.5).astype(int)
    edges = np.linspace(0.5, 1.0, bins // 2 + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == labels[m]).mean() - conf[m].mean())
    return float(ece)
