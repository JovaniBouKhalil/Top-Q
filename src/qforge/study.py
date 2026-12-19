"""Study mode: turn a whole chapter into a short set of exam-preparation questions.

The generator writes one (answer, question) pair for a highlighted sentence. On its
own that gives one question per sentence, including sentences that are not worth
revising ("In this chapter we will see..."). Study mode adds what a student needs:

1. **Sentence selection** -- score every sentence for study value (definitions,
   causes and consequences, dates, numbers, names, key terms) and skip filler,
   then spread the picks over the whole chapter so every part is covered.
2. **Several candidates** -- for each chosen sentence, the greedy question plus
   ``k`` sampled ones.
3. **Quality filter** -- reject a candidate if the answer is not in the passage,
   the question gives its answer away, is not a real question, is too vague, or
   just copies the sentence; score the rest by the XLM-R answerability checker.
4. **No duplicates** -- drop questions with the same answer or almost the same
   words as a better one, then return the best ``n`` in reading order.

Everything except generation and the checker is plain Python, so it is tested
without a model (tests/smoke_study.py).
"""
import re

from .metrics import answer_grounded, answer_leak, content_words, well_formed
from .text_utils import build_input, highlighted_sentence, normalize, split_sentences, tokenize
from .data import window_text

# Words that signal a sentence worth revising, per language.
_CUES = {
    "definition": [r"\bis (?:called|defined as|known as)\b", r"\brefers? to\b", r"\bmeans\b",
                   r"\bconsists? of\b", r"\bis (?:a|an|the) (?:type|kind|form|process|method)\b",
                   r"\b(?:est|sont) (?:appelée?s?|définie?s?|nommée?s?)\b", r"\bdésigne\b",
                   r"\bse définit\b", r"\bconsiste\b", r"\bc'est-à-dire\b",
                   r"يسمى", r"تسمى", r"يعرف", r"تعرف", r"يعني", r"هو عملية", r"هي عملية"],
    "cause": [r"\bbecause\b", r"\bdue to\b", r"\bcaused?\b", r"\bleads? to\b", r"\bresults? in\b",
              r"\btherefore\b", r"\bso that\b", r"\bparce que\b", r"\bà cause\b", r"\bgrâce à\b",
              r"\bentraîne\b", r"\bprovoque\b", r"\bdonc\b", r"بسبب", r"لأن", r"يؤدي", r"نتيجة"],
    "fact": [r"\b(?:first|largest|smallest|main|most|only)\b", r"\b(?:premier|première|principal|seul)\b",
             r"أول", r"أكبر", r"أطول", r"الرئيسي"],
}
# Sentences that talk about the document rather than the subject.
_FILLER = re.compile(
    r"^(?:in this (?:chapter|section|lesson|unit)|as (?:we|you) (?:saw|have seen|will see)|"
    r"see (?:figure|table)|figure \d|table \d|exercise|for example, see|dans ce chapitre|"
    r"comme (?:nous l'avons|on l'a) vu|voir (?:la )?(?:figure|tableau)|exercice|"
    r"في هذا الفصل|كما رأينا)", re.I)
_PRONOUN_START = re.compile(r"^(?:it|this|these|they|he|she|il|elle|ils|elles|cela|ceci)\b", re.I)


def sentence_value(sent):
    """Study value of one sentence (higher = more worth a question; <= 0 = skip)."""
    s = sent.strip()
    words = s.split()
    n = len(words)
    if n < 6 or n > 60 or s.endswith(("?", "\u061F", ":")) or _FILLER.search(s):
        return 0.0
    low = s.lower()
    score = min(n, 25) / 25                                   # enough content
    score += 0.8 * any(re.search(p, low) for p in _CUES["definition"])
    score += 0.5 * any(re.search(p, low) for p in _CUES["cause"])
    score += 0.3 * any(re.search(p, low) for p in _CUES["fact"])
    score += 0.5 * bool(re.search(r"\b1\d{3}\b|\b20\d{2}\b", s))   # a year
    score += 0.3 * bool(re.search(r"\d", s))                       # a number
    score += 0.3 * min(len(re.findall(r"(?<!^)(?<![.!?] )\b[A-ZÀ-Ý][a-zà-ÿ]{2,}", s)), 3) / 3   # names
    score -= 0.3 * bool(_PRONOUN_START.search(s))             # depends on the previous sentence
    return score


def pick_sentences(text, n, oversample=2.0):
    """Indices of about ``n * oversample`` sentences: the most valuable ones,
    spread evenly over the chapter (one block of sentences per pick)."""
    spans = split_sentences(text)
    values = [sentence_value(text[s:e]) for s, e in spans]
    want = max(1, int(round(n * oversample)))
    candidates = [i for i, v in enumerate(values) if v > 0]
    if len(candidates) <= want:
        return spans, candidates
    # split the chapter into `want` blocks and take the best sentence of each block
    chosen = []
    for b in range(want):
        lo, hi = b * len(spans) // want, (b + 1) * len(spans) // want
        block = [i for i in candidates if lo <= i < hi]
        if block:
            chosen.append(max(block, key=lambda i: values[i]))
    # blocks without a candidate: fill with the best remaining sentences
    rest = sorted((i for i in candidates if i not in chosen), key=lambda i: -values[i])
    chosen += rest[:want - len(chosen)]
    return spans, sorted(chosen)


def _copy_ratio(question, sentence):
    """Share of the question's content words copied from the sentence, in order
    (1.0 = the question is the sentence turned around word for word)."""
    q = content_words(question)
    if not q:
        return 1.0
    s = set(tokenize(sentence))
    return sum(w in s for w in q) / len(q)


def _match(word, tokens):
    """Word found in ``tokens``, allowing a different ending or an Arabic prefix
    (plural / conjugation / article): same first 4 letters after stripping و / ال."""
    strip = lambda t: re.sub(r"^(?:و|ف|ب|ل)?(?:ال)?", "", t) if re.match(r"[\u0600-\u06FF]", t) else t
    w = strip(word)
    return any(w == strip(t) or (len(w) >= 5 and strip(t)[:4] == w[:4]) for t in tokens)


def about_sentence(question, answer, sentence):
    """Share of the question's content words (answer words excluded) that come from
    the chosen sentence. Low = the question is about another sentence of the
    window, so the answer copied from the chosen sentence is probably wrong."""
    a = set(tokenize(answer))
    q = [w for w in content_words(question) if w not in a]
    if not q:
        return 0.0
    s = tokenize(sentence)
    return sum(_match(w, s) for w in q) / len(q)


def reject_reason(question, answer, window, sentence):
    """Why a candidate is not good enough for a student, or None if it is fine."""
    if not answer.strip():
        return "no answer"
    if not well_formed(question):
        return "not a question"
    if not answer_grounded(answer, window):
        return "answer not in the text"
    if not answer_grounded(answer, sentence):
        return "answer from another sentence"
    if about_sentence(question, answer, sentence) < 0.5:
        return "question about another sentence"
    if answer_leak(question, answer):
        return "gives its answer away"
    if len(answer.split()) > 12:
        return "answer too long"
    if len(content_words(question)) < 2:
        return "too vague"
    if normalize(answer) in {"it", "they", "this", "il", "elle", "هو", "هي"}:
        return "answer is a pronoun"
    return None


def score_candidate(p_answerable, question, sentence):
    """Higher is better. The checker decides most; small bonus for a question that
    rephrases the sentence instead of copying it, and for a short answer."""
    return p_answerable + 0.2 * (1 - _copy_ratio(question, sentence))


def _similar(a, b):
    A, B = set(content_words(a)), set(content_words(b))
    return bool(A and B) and len(A & B) / len(A | B) >= 0.6


def _same_answer(a, b):
    """"1970" and "في عام 1970", or "Hans Krebs" and "Krebs": one contains the other."""
    pad = lambda t: f" {t} "
    return bool(a and b) and (a == b or pad(a) in pad(b) or pad(b) in pad(a))


def clean_answer(answer):
    return answer.strip().strip(" .,;:،؛")


def dedupe(items):
    """Keep the best of questions that share their answer or most of their words.
    ``items`` must be sorted best first."""
    kept = []
    for it in items:
        a = normalize(it["answer"])
        if any(_same_answer(a, normalize(k["answer"])) or _similar(it["question"], k["question"])
               for k in kept):
            continue
        kept.append(it)
    return kept


def study_questions(text, n, generate_candidates, checker, tau=0.5):
    """Full study-mode pipeline.

    ``generate_candidates(inputs) -> list (one per input) of lists of (question, answer)``
    ``checker(questions, windows) -> list of P(answerable)``
    Returns (kept items in reading order, every candidate with its verdict).
    Each item: question, answer, sentence, p_answerable, score, reason, position.
    """
    spans, chosen = pick_sentences(text, n)
    if not chosen:
        return [], []
    inputs = [build_input(text, spans, i) for i in chosen]
    windows = [window_text(x) for x in inputs]
    cands = generate_candidates(inputs)
    flat = []
    for pos, (cl, w, x) in zip(chosen, zip(cands, windows, inputs)):
        sent = highlighted_sentence(x)
        seen = set()
        for q, a in cl:
            a = clean_answer(a)
            key = (normalize(q), normalize(a))
            if key in seen:
                continue
            seen.add(key)
            flat.append(dict(question=q, answer=a, sentence=sent, window=w, position=pos,
                             reason=reject_reason(q, a, w, sent)))
    ok = [c for c in flat if c["reason"] is None]
    if ok:
        probs = checker([c["question"] for c in ok], [c["window"] for c in ok])
        for c, p in zip(ok, probs):
            c["p_answerable"] = float(p)
            c["score"] = score_candidate(float(p), c["question"], c["sentence"])
            if c["p_answerable"] < tau:
                c["reason"] = "checker: not answerable"
    good = sorted((c for c in ok if c["reason"] is None), key=lambda c: -c["score"])
    best_per_sentence, used = [], set()
    for c in good:                       # one question per sentence first, for coverage
        if c["position"] not in used:
            best_per_sentence.append(c); used.add(c["position"])
    best = dedupe(best_per_sentence)[:n]
    if len(best) < n:                    # short chapter: allow a 2nd question on a sentence
        extra = dedupe(best + [c for c in good if c not in best])
        best = extra[:n]
    for c in best:
        c["reason"] = "kept"
    return sorted(best, key=lambda c: c["position"]), flat
