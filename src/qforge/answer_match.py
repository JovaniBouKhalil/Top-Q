"""Experiment 2: a fairer comparison of two answers, and one confidence limit per language.

answer_check.answers_agree compares whole words. In Arabic, "the", "and", "with" are
glued to the word, so "الجاذبية" and "وللجاذبية" count as different answers although they are
the same word. ``agree`` compares words without those prefixes and with one spelling per
letter. English and French are compared as before.
"""
import re

from .answer_check import answers_agree
from .metrics import content_words
from .text_utils import normalize

MAX_RIGHT_REJECTED = 0.03       # same rule as the old check: lose at most 3 % of the right answers
_SPELLING = str.maketrans("أإآٱىة٠١٢٣٤٥٦٧٨٩", "اااايه0123456789")
_ARTICLE = re.compile(r"^(?:[وف]?(?:ال|بال|كال|لل))(?=\w{3})")   # (and/so) + the / with the / like the / to the


def arabic_stem(word):
    """The word without its glued article ("the", "and the", "with the"...), in one spelling."""
    return _ARTICLE.sub("", word.translate(_SPELLING))


def _variants(word):
    """The stem, and the stem without a leading "and" (و) when enough letters are left."""
    s = arabic_stem(word)
    return {s, s[1:]} if s.startswith("و") and len(s) > 4 else {s}


def agree(found, shown, lang):
    """True if the span the reader found and the shown answer share a word."""
    if answers_agree(found, shown) or lang != "ar":
        return answers_agree(found, shown)
    a = content_words(found) or normalize(found).split()
    b = content_words(shown) or normalize(shown).split()
    return bool(set().union(*map(_variants, a)) & set().union(*map(_variants, b))) if a and b else False


def rates(rows, limit):
    """(share of right answers rejected, share of wrong answers caught) at a confidence limit.

    rows: dicts with conf, gold (reader agrees with the right answer), wrong (list: agrees with each wrong one)."""
    right = [(not r["gold"]) and r["conf"] >= limit for r in rows]
    wrong = [(not w) and r["conf"] >= limit for r in rows for w in r["wrong"]]
    return sum(right) / max(1, len(right)), sum(wrong) / max(1, len(wrong))


def pick_limit(rows, max_rejected=MAX_RIGHT_REJECTED):
    """Lowest confidence limit that rejects at most ``max_rejected`` of the right answers."""
    grid = [round(0.02 * i, 2) for i in range(50)]
    return next((t for t in grid if rates(rows, t)[0] <= max_rejected), 0.98)


def cross_fit(rows, folds=2):
    """Honest rates: the limit is chosen on one half of the ARTICLES and measured on the other half."""
    titles = sorted({r["title"] for r in rows})
    right, wrong = [], []
    for f in range(folds):
        here = set(titles[f::folds])
        test = [r for r in rows if r["title"] in here]
        limit = pick_limit([r for r in rows if r["title"] not in here])
        right += [(not r["gold"]) and r["conf"] >= limit for r in test]
        wrong += [(not w) and r["conf"] >= limit for r in test for w in r["wrong"]]
    return sum(right) / max(1, len(right)), sum(wrong) / max(1, len(wrong))
