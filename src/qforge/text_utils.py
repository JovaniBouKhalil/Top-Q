"""Language-independent text helpers: sentence splitting, language detection,
building the generator prompt and parsing its output.

These functions have no deep-learning dependency so they are shared by the
data preparation, the baselines, the evaluation and the Streamlit demo.
"""
import re
import unicodedata

from .config import CONTEXT_CHARS, HL, SEP

# ----------------------------------------------------------------------------
# Sentence splitting
# ----------------------------------------------------------------------------
# A sentence ends with . ! ? or the Arabic question mark (U+061F), followed by
# whitespace.  We avoid splitting after common abbreviations and initials
# ("U.S.", "M.", "J.-C.") because a wrong split would cut the answer sentence.
_ABBREV = re.compile(r"(?:\b[A-Z]|\b(?:Mr|Mrs|Dr|St|M|Mme|av|J\.-C|etc|vs|No|Jr|Sr))\.$")
_BOUNDARY = re.compile(r"(?<=[.!?\u061F])\s+")


def split_sentences(text):
    """Return a list of (start_char, end_char) spans, one per sentence."""
    spans, start = [], 0
    for m in _BOUNDARY.finditer(text):           # every "punctuation + space" position
        candidate = text[start:m.start()]          # the text since the last cut
        if ("\n" not in m.group() and _ABBREV.search(candidate)) or len(candidate.strip()) < 3:
            continue  # abbreviation or tiny fragment: keep going
        spans.append((start, m.start()))           # accept this sentence
        start = m.end()
    if start < len(text):                          # the last sentence (no punctuation after it)
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def sentence_index(spans, char_pos):
    """Index of the sentence that contains character position ``char_pos``."""
    for i, (s, e) in enumerate(spans):
        if s <= char_pos < e + 1:
            return i
    return len(spans) - 1


# ----------------------------------------------------------------------------
# Generator input / output format
# ----------------------------------------------------------------------------
def build_input(context, spans, idx, max_chars=CONTEXT_CHARS):
    """Highlight sentence ``idx`` with <hl> markers and add neighbouring
    sentences (alternating left / right) until ``max_chars`` is reached.

    Example output:
        "generate question: The sun is a star. <hl> It is 4.6 billion years old. <hl> ..."
    The model learns to ask about the highlighted sentence only, which is how
    the user (or the demo) chooses *where* a question should come from.
    """
    s, e = spans[idx]
    left, right = idx - 1, idx + 1                 # next sentence to try on each side
    pieces = [f"{HL} {context[s:e].strip()} {HL}"]  # the highlighted sentence
    length = len(pieces[0])
    while left >= 0 or right < len(spans):
        added = False
        if left >= 0:                              # add the previous sentence if it fits
            t = context[spans[left][0]:spans[left][1]].strip()
            if length + len(t) <= max_chars:
                pieces.insert(0, t); length += len(t); added = True
            left -= 1
        if right < len(spans):                     # add the next sentence if it fits
            t = context[spans[right][0]:spans[right][1]].strip()
            if length + len(t) <= max_chars:
                pieces.append(t); length += len(t); added = True
            right += 1
        if not added and length > max_chars * 0.6:  # nothing fits any more and the window is big enough
            break
    return "generate question: " + " ".join(pieces)


def build_target(question, answer):
    """Training target: the short ANSWER first, then the question about it.

    v1 used "question <sep> answer": with greedy decoding the model skipped
    the question in ~30 % of cases (it emitted "<sep>" first, because the
    first word of a question -- What / Who / How / When... -- is uncertain,
    while "<sep>" is one consistent token).  Answer-first ("answer-aware"
    generation) makes the first step an easy copy from the passage and then
    conditions the question on that answer.
    """
    return f"{answer.strip()}{SEP}{question.strip()}"


def parse_output(text):
    """Split a generated "answer <sep> question" string into (question, answer).
    Robust to a missing separator (then the whole text is taken as the question)."""
    text = text.replace("<eos>", "").replace("<pad>", "").strip()   # remove special tokens
    if SEP.strip() in text:
        a, q = text.split(SEP.strip(), 1)          # left of <sep> = answer, right = question
        return q.strip(), a.strip()
    return text, ""


def highlighted_sentence(model_input):
    """Recover the highlighted sentence from a generator input string."""
    m = re.search(re.escape(HL) + r"(.*?)" + re.escape(HL), model_input, flags=re.S)   # text between the two <hl>
    return m.group(1).strip() if m else model_input


# ----------------------------------------------------------------------------
# Language detection (used by the demo so the user never picks a language)
# ----------------------------------------------------------------------------
# very frequent function words of each language (they appear in almost every sentence)
_FR_WORDS = set("le la les des du de un une et est sont dans pour que qui sur avec au aux "
                "ce cette il elle ils elles nous vous pas plus par en été était ont ou".split())
_EN_WORDS = set("the of and is are was were in to for that which on with by as it this "
                "an at from be has have had not or its their".split())


def detect_language(text):
    """Very small rule-based detector for our three languages.

    1. If more than 30 % of the letters are Arabic-script -> "ar".
    2. Otherwise compare how many very frequent French vs English function
       words occur (plus French accents as a tie-breaker).
    It is deterministic and needs no extra download; in the notebook we
    check it against the gold language of every test passage.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    # count letters whose Unicode name contains "ARABIC"
    arabic = sum(1 for c in letters if "ARABIC" in unicodedata.name(c, ""))
    if arabic / len(letters) > 0.3:
        return "ar"
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", text.lower())
    # French score: French function words + half a point per accented letter
    fr = sum(w in _FR_WORDS for w in words) + 0.5 * sum(ch in "éèàçùêâôî" for ch in text.lower())
    en = sum(w in _EN_WORDS for w in words)        # English score: English function words
    return "fr" if fr > en else "en"


# ----------------------------------------------------------------------------
# Normalisation / tokenisation used by the metrics
# ----------------------------------------------------------------------------
def normalize(text):
    """Lower-case, remove punctuation and Arabic diacritics, collapse spaces."""
    text = unicodedata.normalize("NFKC", text.lower())
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)  # Arabic tashkeel + tatweel
    text = re.sub(r"[^\w\s]", " ", text)           # punctuation -> space
    return " ".join(text.split())


def tokenize(text):
    """Normalised text split on spaces (works for EN / FR / AR)."""
    return normalize(text).split()


class UnicodeTokenizer:
    """Tokenizer object for ``rouge_score`` (its default drops non-Latin
    characters, which would give Arabic a ROUGE of 0)."""

    def tokenize(self, text):
        """Called by rouge_score for every text."""
        return tokenize(text)
