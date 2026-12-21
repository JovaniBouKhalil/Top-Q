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
# a sentence starting with a pronoun ("It ...") needs the previous sentence to be understood
_PRONOUN_START = re.compile(r"^(?:it|this|these|they|he|she|il|elle|ils|elles|cela|ceci)\b", re.I)


def sentence_value(sent):
    """Study value of one sentence (higher = more worth a question; <= 0 = skip)."""
    s = sent.strip()
    words = s.split()
    n = len(words)
    # too short, too long, a question, a "Title:" line or a filler sentence -> not worth a question
    if n < 6 or n > 60 or s.endswith(("?", "\u061F", ":")) or _FILLER.search(s):
        return 0.0
    if re.match(r"^(?:why|how|where|what|when|which|pourquoi|comment|où|quand|quel(?:le)?s?|لماذا|كيف|أين|متى|ما)\b", s, re.I):
        return 0.0                                            # roadmap heading phrased as a question
    if sum(bool(re.fullmatch(r"[^\W\d_][^\W\d_'’-]*[.,;:!?]?", w)) for w in words) < 0.7 * n:
        return 0.0                                            # table row, formula or code
    low = s.lower()
    score = min(n, 25) / 25                                   # enough content
    score += 0.8 * any(re.search(p, low) for p in _CUES["definition"])
    score += 0.5 * any(re.search(p, low) for p in _CUES["cause"])
    score += 0.3 * any(re.search(p, low) for p in _CUES["fact"])
    score += 0.5 * bool(re.search(r"\b1\d{3}\b|\b20\d{2}\b", s))   # a year
    score += 0.3 * bool(re.search(r"\d", s))                       # a number
    score += 0.3 * min(len(re.findall(r"(?<!^)(?<![.!?] )\b[A-ZÀ-Ý][a-zà-ÿ]{2,}", s)), 3) / 3   # names
    score -= 0.3 * bool(_PRONOUN_START.search(s))             # depends on the previous sentence
    if len(re.findall(r"\b\d[\d.,]*\b", s)) >= 3 or re.match(r"^(?:example|exemple|مثال)\b", s, re.I):
        score -= 0.8                                          # worked example, not a concept to revise
    return score


def _stem(word):
    """Crude stem shared by EN / FR / AR: drop the Arabic article, keep 6 letters
    ("network", "networks", "networking" -> "networ")."""
    return re.sub(r"^(?:وال|بال|لل|ال)(?=\w{3})", "", word)[:6]


def key_terms(text):
    """Chapter key terms: stem -> number of sentences it appears in.
    A word repeated across the chapter is what the chapter is about; a word
    seen once is usually a detail."""
    df = {}                                   # stem -> number of sentences that contain it
    for s, e in split_sentences(text):
        for st in {_stem(w) for w in content_words(text[s:e]) if len(w) >= 4 or not w.isascii()}:
            df[st] = df.get(st, 0) + 1
    return df


def keyness(passage, keys):
    """0..1: how much of ``passage`` is made of chapter key terms
    (a stem counts fully when it appears in 4+ sentences)."""
    stems = [_stem(w) for w in content_words(passage) if len(w) >= 4 or not w.isascii()]
    if not stems or not keys:
        return 0.0
    # each word scores 0 (seen in 1 sentence) .. 1 (seen in 4+ sentences); average over the passage
    return sum(min(keys.get(st, 1) - 1, 3) / 3 for st in stems) / len(stems)


def answer_keyness(answer, keys):
    """0..1: is the answer a key term of the chapter (its best word)?"""
    stems = [_stem(w) for w in content_words(answer) if len(w) >= 4 or not w.isascii()]
    return max((min(keys.get(st, 1) - 1, 3) / 3 for st in stems), default=0.0)


def pick_sentences(text, n, oversample=2.0, exclude=(), keys=None):
    """Indices of about ``n * oversample`` sentences: the most valuable ones,
    spread evenly over the chapter (one block of sentences per pick).
    Sentences built on the chapter's key terms are preferred over details.
    Sentences in ``exclude`` (already tried) are skipped."""
    spans = split_sentences(text)
    keys = key_terms(text) if keys is None else keys
    values = [sentence_value(text[s:e]) for s, e in spans]          # study value of each sentence
    # bonus for sentences made of the chapter's key terms
    values = [v + 0.6 * keyness(text[s:e], keys) if v > 0 else v for v, (s, e) in zip(values, spans)]
    want = max(1, int(round(n * oversample)))                       # pick 2x more than needed: some will be rejected
    candidates = [i for i, v in enumerate(values) if v > 0 and i not in exclude]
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
    s = set(tokenize(sentence))                   # words of the sentence
    return sum(w in s for w in q) / len(q)


def _match(word, tokens):
    """Word found in ``tokens``, allowing a different ending or an Arabic prefix
    (plural / conjugation / article): same first 4 letters after stripping و / ال."""
    strip = lambda t: re.sub(r"^(?:و|ف|ب|ل)?(?:ال)?", "", t) if re.match(r"[\u0600-\u06FF]", t) else t
    w = strip(word)
    # same word, or (for words of 5+ letters) the same first 4 letters
    return any(w == strip(t) or (len(w) >= 5 and strip(t)[:4] == w[:4]) for t in tokens)


def about_sentence(question, answer, sentence):
    """Share of the question's content words (answer words excluded) that come from
    the chosen sentence. Low = the question is about another sentence of the
    window, so the answer copied from the chosen sentence is probably wrong."""
    a = set(tokenize(answer))
    q = [w for w in content_words(question) if w not in a]   # question words that are not the answer
    if not q:
        return 0.0
    s = tokenize(sentence)
    return sum(_match(w, s) for w in q) / len(q)


# ---------------------------------------------------------------------------
# Turning PDF / Word pages into clean sentences
# ---------------------------------------------------------------------------
# Lecture PDFs are often slides: page numbers, letter-spaced headers ("P A R T 1"),
# a footer repeated on every page, headings and bullets without full stops. Joined
# as they are, they produce "sentences" such as "7 What a cache is Chapter 5 · The
# memory hierarchy 11 Cache was the name ...", and the generator asks nonsense.
# letter-spaced text such as "P A R T 1"
_SPACED = re.compile(r"(?:(?<![^\s.])\S {1,3}){3,}\S(?!\S)")
# a bullet or "1." / "2)" at the start of a line
_BULLET = re.compile(r"^\s*(?:[•▪◦●○■□➢►\-–—*]|\d+[.)])\s+")
_END = re.compile(r"[.!?؟:;…]$")      # a line that ends a sentence


def _footer_key(line):
    """A line without its digits and separators: "Chapter 5 · page 12" and "Chapter 5 · page 13" give the same key."""
    return re.sub(r"[\d\s·|•\-–]+", " ", line).strip().lower()


def text_from_pages(pages):
    """Clean page texts (one string per page) into plain sentences that end with a full stop.

    Drops page numbers, letter-spaced banners, lines repeated on many pages
    (headers / footers) and short headings; joins lines a PDF wrapped in the
    middle of a sentence; turns each bullet into its own sentence.
    """
    pages = [p or "" for p in pages]
    # 1) find header / footer lines: the same line on at least 30 % of the pages (and 3+ pages)
    keys = {}
    for p in pages:
        for k in {_footer_key(l) for l in p.splitlines() if l.strip()}:
            keys[k] = keys.get(k, 0) + 1
    repeated = {k for k, c in keys.items() if k and len(pages) >= 3 and c >= max(3, 0.3 * len(pages))}
    # 2) rebuild sentences line by line ("cur" = the sentence being built)
    units = []
    for p in pages:
        cur = ""
        for raw in p.splitlines():
            line = _SPACED.sub("\n", raw)             # letter-spaced banners become line breaks
            for part in line.split("\n"):
                part = part.strip()
                # empty line, page number or header / footer: ends the current sentence
                if not part or re.fullmatch(r"[\d\s.·|/–-]+", part) or _footer_key(part) in repeated:
                    if cur:
                        units.append(cur); cur = ""
                    continue
                bullet = bool(_BULLET.match(part))
                part = _BULLET.sub("", part)
                # the PDF cut a sentence in two: no full stop yet and the next line continues it
                wrapped = (cur and not bullet and not _END.search(cur)
                           and (part[:1].islower() or cur.endswith((",", "-", "(", "—"))))
                if wrapped:
                    cur = re.sub(r"-$", "", cur) + ("" if cur.endswith("-") else " ") + part   # re-join (and un-hyphenate)
                else:
                    if cur:
                        units.append(cur)
                    cur = part
        if cur:
            units.append(cur)
    # 3) drop short headings, make sure every sentence ends with a full stop
    out = []
    for u in units:
        u = re.sub(r"^\d+\s+(?=[^\W\d_])", "", re.sub(r"\s+", " ", u)).strip()
        if len(u.split()) < 6 and not _END.search(u):
            continue                                   # heading or label, not a sentence
        if not _END.search(u):
            u += "."
        out.append(u)
    return "\n".join(out)

# "What is the name of this cache structure?" cannot be revised from the question alone.
_DEICTIC = re.compile(r"\b(?:this|these|those)\s+(?!is\b|are\b|was\b|were\b)\w+|"
                      r"\b(?:cet|cette|ces)\s+\w+|\bce\s+(?!qui\b|que\b|qu|dont\b)\w+|"
                      r"\b(?:هذا|هذه|هؤلاء)\b", re.I)
# questions that ask for a number / a date, and words that are numbers / times (used by answer_fits)
_NUMBER_Q = re.compile(r"\b(?:how (?:many|much|long|big|large|old|far)|what (?:is|was|are) the "
                       r"(?:value|size|number|amount|percentage|rate|cost)|combien|quelle est la "
                       r"(?:valeur|taille)|quel est le (?:nombre|taux)|in what year|en quelle année)\b|كم", re.I)
_WHEN_Q = re.compile(r"^\s*(?:when|quand|متى)\b|\b(?:what year|quelle année|في أي عام)", re.I)
_NUM_WORDS = re.compile(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|"
                        r"\w+teen|\w+ty|eleven|twelve|million|billion|half|double|twice|un|une|onze|douze|treize|quatorze|quinze|seize|vingt|trente|quarante|cinquante|soixante|deux|trois|quatre|cinq|six|sept|huit|"
                        r"neuf|dix|cent|mille|moitié)\b|واحد|اثن|ثلاث|أربع|خمس|ست|سبع|ثمان|تسع|عشر|مئ|ألف|مليون", re.I)
_TIME_WORDS = re.compile(r"\d|\b(?:century|siècle|january|february|march|april|may|june|july|august|"
                         r"september|october|november|december|janvier|février|mars|avril|mai|juin|"
                         r"juillet|août|septembre|octobre|novembre|décembre|before|after|during|when|"
                         r"avant|après|pendant|lorsque)\b|قرن|عام|سنة|قبل|بعد|خلال", re.I)


# "What happens when ...?" needs a full explanation, not a one-word answer
_WHAT_HAPPENS = re.compile(r"\b(?:what happens|what does .* do|que se passe|que fait|ماذا يحدث)\b", re.I)


# answers that are a linking word, not a fact ("How do we ...?" -> "first")
_FILLER_ANSWERS = {"first", "then", "also", "only", "always", "never", "often", "usually", "finally",
                   "however", "therefore", "d'abord", "ensuite", "aussi", "seulement", "toujours", "jamais",
                   "souvent", "enfin", "donc", "ثم", "أيضا", "فقط", "دائما"}


def answer_fits(question, answer):
    """The answer must be of the kind the question asks for: a number for "how many",
    a date or time for "when"."""
    if _WHEN_Q.search(question):
        return bool(_TIME_WORDS.search(answer))
    if _NUMBER_Q.search(question):
        return bool(_NUM_WORDS.search(answer))
    return True


def reject_reason(question, answer, window, sentence):
    """Why a candidate is not good enough for a student, or None if it is fine.

    The checks run in order and the first failed one is the reason shown in the app's
    Quality review tab."""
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
    aw = content_words(answer)
    # the question already contains every word of its answer
    if answer_leak(question, answer) or (aw and all(_match(w, tokenize(question)) for w in aw)):
        return "gives its answer away"                        # also "word embedding" -> "word embeddings"
    if len(answer.split()) > 12:
        return "answer too long"
    if re.match(r"^\s*(?:chapter|section|figure|table|page|slide|part|chapitre|partie|tableau|الفصل|الشكل|الجدول)\b",
                answer, re.I):
        return "answer points to the document"
    # fewer than 2 content words ("What is it?") is too vague, except "What is X?" with a real definition
    if len(content_words(question)) < 2 and not (
            re.match(r"^\s*(?:what (?:is|are)|qu'est-ce qu|que (?:sont|est)|ما (?:هو|هي))\b", question, re.I)
            and len(answer.split()) >= 3):
        return "too vague"
    if normalize(answer) in {"it", "they", "this", "il", "elle", "هو", "هي"}:
        return "answer is a pronoun"
    if len(answer.strip()) < 2 and not answer.strip().isdigit():
        return "answer too short"
    if normalize(answer) in _FILLER_ANSWERS:
        return "answer is a filler word"
    if _WHAT_HAPPENS.search(question) and len(answer.split()) < 3:
        return "answer does not fit the question"
    if _DEICTIC.search(question):
        return "refers to 'this' without context"
    if not answer_fits(question, answer):
        return "answer does not fit the question"
    return None


def score_candidate(p_answerable, question, sentence, answer_key=0.0):
    """Higher is better. The checker decides most; small bonus for a question that
    rephrases the sentence instead of copying it, and for an answer that is a key
    term of the chapter (asks about a main idea, not a detail)."""
    return p_answerable + 0.2 * (1 - _copy_ratio(question, sentence)) + 0.2 * answer_key


def _similar(a, b):
    """True if two questions share at least 60 % of their content words (Jaccard >= 0.6)."""
    A, B = set(content_words(a)), set(content_words(b))
    return bool(A and B) and len(A & B) / len(A | B) >= 0.6


def _same_answer(a, b):
    """"1970" and "في عام 1970", or "Hans Krebs" and "Krebs": one contains the other."""
    pad = lambda t: f" {t} "
    return bool(a and b) and (a == b or pad(a) in pad(b) or pad(b) in pad(a))


def clean_answer(answer):
    """Strip spaces and trailing punctuation from a generated answer."""
    return answer.strip().strip(" .,;:،؛")


def dedupe(items):
    """Keep the best of questions that share their answer or most of their words.
    ``items`` must be sorted best first."""
    kept = []
    for it in items:
        a = normalize(it["answer"])
        # skip it if a better question (already kept) has the same answer or almost the same words
        if any(_same_answer(a, normalize(k["answer"])) or _similar(it["question"], k["question"])
               for k in kept):
            continue
        kept.append(it)
    return kept


def _judge(text, spans, chosen, generate_candidates, checker, tau, keys=None, reader=None):
    """Generate candidates for the chosen sentences, filter them and score the survivors.
    ``reader(questions, windows, answers) -> [(span read, reject)]``
    (answer_check.AnswerReader.check), if given, rejects a question that the passage
    confidently answers with something else than the answer shown."""
    inputs = [build_input(text, spans, i) for i in chosen]   # one generator input per chosen sentence
    windows = [window_text(x) for x in inputs]
    cands = generate_candidates(inputs)                      # greedy + sampled (question, answer) pairs
    flat = []
    for pos, (cl, w, x) in zip(chosen, zip(cands, windows, inputs)):
        sent = highlighted_sentence(x)
        seen = set()
        for q, a in cl:
            a = clean_answer(a)
            key = (normalize(q), normalize(a))
            if key in seen:                                  # the same candidate sampled twice
                continue
            seen.add(key)
            flat.append(dict(question=q, answer=a, sentence=sent, window=w, position=pos,
                             reason=reject_reason(q, a, w, sent)))
    # the XLM-R checker scores only the candidates that passed the rule-based filters
    ok = [c for c in flat if c["reason"] is None]
    if ok:
        probs = checker([c["question"] for c in ok], [c["window"] for c in ok])
        for c, p in zip(ok, probs):
            c["p_answerable"] = float(p)
            c["score"] = score_candidate(float(p), c["question"], c["sentence"],
                                         answer_keyness(c["answer"], keys or {}))
            if c["p_answerable"] < tau:
                c["reason"] = "checker: not answerable"
    # the answer check (XLM-R reader) runs last, on the survivors only
    if reader is not None:
        live = [c for c in ok if c["reason"] is None]
        if live:
            checks = reader([c["question"] for c in live], [c["window"] for c in live],
                            [c["answer"] for c in live])
            for c, (found, reject) in zip(live, checks):
                c["reader_answer"] = found
                if reject:
                    c["reason"] = "the passage answers it with something else"
    return flat


def study_questions(text, n, generate_candidates, checker, tau=0.5, max_rounds=2, reader=None):
    """Full study-mode pipeline.

    ``generate_candidates(inputs) -> list (one per input) of lists of (question, answer)``
    ``checker(questions, windows) -> list of P(answerable)``
    If too few questions pass the filters, new sentences are tried (up to
    ``max_rounds`` rounds), so the student gets the number asked for when the
    chapter allows it.
    Returns (kept items in reading order, every candidate with its verdict).
    Each item: question, answer, sentence, p_answerable, score, reason, position.
    """
    flat, tried = [], set()
    keys = key_terms(text)                   # the chapter's key terms, computed once
    for round_ in range(max_rounds):
        # how many more sentences with a good question we still need
        need = n - len({c["position"] for c in flat if c["reason"] is None})
        if need <= 0:
            break
        spans, chosen = pick_sentences(text, need if round_ else n, oversample=2.0, exclude=tried, keys=keys)
        if not chosen:
            break
        tried.update(chosen)
        flat += _judge(text, spans, chosen, generate_candidates, checker, tau, keys, reader)
    if not flat:
        return [], []
    ok = [c for c in flat if c.get("p_answerable") is not None]
    # all accepted candidates, best score first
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
    # questions in the order of the chapter, plus every candidate (for the Quality review tab)
    return sorted(best, key=lambda c: c["position"]), flat
