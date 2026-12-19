"""Answer check: does the passage answer the question with the answer we show?

The XLM-R checker (answerability.py) reads (question, window) only. It says
whether the passage is about the question, not which words answer it, so a
question shown with the wrong answer passes (scripts/answer_ablation.py:
deleting the answer from the window barely changes its score, AUROC 0.47).

Here a second XLM-R base is fine-tuned as an extractive reader (SQuAD-style):

    <s> question </s></s> window </s>  ->  XLM-R + LoRA (r16)  ->  Dense(2)
                                       ->  start / end logits over window tokens

trained on the generator's training questions (EN / FR / AR) with the same
3-sentence windows study mode uses. In study mode the span it reads is compared
with the answer the generator wrote; if they share no word and the reader is
confident, the question asks for something else and is dropped. This is the
"round-trip consistency" filter used to clean synthetic QA data (Alberti et al.,
2019). A frozen-encoder head was tried first and read too poorly (test F1 0.28).
Only the LoRA matrices and the head are saved (a few MB).
"""
import numpy as np

from .config import ARTIFACTS, SEED
from .metrics import content_words
from .text_utils import normalize, split_sentences

QA_DIR = ARTIFACTS / "answer_check"
QA_PATH = QA_DIR / "qa_lora_trainable.npz"
SEQ_LEN = 192
LORA_RANK = 16
MAX_ANSWER_TOKENS = 20
MIN_CONFIDENCE = 0.4          # reject only when the reader is this sure (validation: <= 3 % right answers rejected)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def answer_window(context, answer_start):
    """The sentence holding the answer with one sentence on each side (as in study mode)."""
    sp = split_sentences(context)
    if not sp:
        return context
    k = next((i for i, (a, b) in enumerate(sp) if a <= answer_start < b), 0)
    return context[sp[max(0, k - 1)][0]:sp[min(len(sp) - 1, k + 1)][1]]


def _find(ids, sub, lo):
    n = len(sub)
    for j in range(lo, len(ids) - n + 1):
        if ids[j:j + n] == sub:
            return j
    return -1


def window_start(ids, eos_id=2):
    """First token of the window: after the "</s></s>" that closes the question."""
    seen = 0
    for j, t in enumerate(ids):
        if t == eos_id:
            seen += 1
            if seen == 2:
                return j + 1
    return 1


def span_labels(token_ids, answers, tokenizer):
    """(start, end) token index of each answer inside its window, or (-1, -1)."""
    out = []
    for ids, ans in zip(token_ids, answers):
        ids = [int(t) for t in ids]
        lo = window_start(ids)
        pos = (-1, -1)
        for cand in (ans, " " + ans, ans.strip()):
            sub = [int(t) for t in np.asarray(tokenizer(cand))]
            j = _find(ids, sub, lo) if sub else -1
            if j >= 0:
                pos = (j, j + len(sub) - 1)
                break
        out.append(pos)
    return np.asarray(out, dtype="int32")


def window_mask(token_ids, padding_mask):
    """1 for the window tokens (where an answer may start/end), 0 elsewhere."""
    m = np.zeros(padding_mask.shape, dtype="float32")
    for i, ids in enumerate(token_ids):
        lo = window_start([int(t) for t in ids])
        last = int(padding_mask[i].sum()) - 1          # final </s>
        m[i, lo:last] = 1.0
    return m


def encode(questions, windows):
    from . import answerability
    x = answerability.encode(list(questions), list(windows), SEQ_LEN)
    x["window_mask"] = window_mask(x["token_ids"], x["padding_mask"])
    return x


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def build_reader(lr=1e-3, total_steps=None):
    import keras
    import keras_hub
    from keras import layers

    from .answerability import _preset
    keras.utils.set_random_seed(SEED)
    backbone = keras_hub.models.XLMRobertaBackbone.from_preset(_preset())
    backbone.enable_lora(rank=LORA_RANK)
    ids = keras.Input((SEQ_LEN,), dtype="int32", name="token_ids")
    pad = keras.Input((SEQ_LEN,), dtype="int32", name="padding_mask")
    wm = keras.Input((SEQ_LEN,), dtype="float32", name="window_mask")
    h = backbone({"token_ids": ids, "padding_mask": pad})
    h = layers.Dropout(0.1)(h)
    logits = layers.Dense(2, name="span_head")(h)
    logits = logits + (1.0 - keras.ops.expand_dims(wm, -1)) * -1e4
    start = layers.Lambda(lambda t: t[..., 0], name="start")(logits)
    end = layers.Lambda(lambda t: t[..., 1], name="end")(logits)
    model = keras.Model({"token_ids": ids, "padding_mask": pad, "window_mask": wm}, [start, end])
    if total_steps:
        warm = max(1, total_steps // 10)
        lr = keras.optimizers.schedules.CosineDecay(0.0, decay_steps=total_steps - warm,
                                                    warmup_target=lr, warmup_steps=warm)
    model.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=0.01),
                  loss=[keras.losses.SparseCategoricalCrossentropy(from_logits=True)] * 2)
    return model


def save(model, path=QA_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{v.path: np.asarray(v) for v in model.trainable_weights})


def load(path=QA_PATH):
    model = build_reader()
    arrays = np.load(path)
    by_path = {v.path: v for v in model.trainable_weights}
    missing = set(by_path) - set(arrays.files)
    assert not missing, f"checkpoint lacks {sorted(missing)[:3]}"
    for k, v in by_path.items():
        v.assign(arrays[k])
    return model


def exists():
    return QA_PATH.exists()


def best_spans(start_logits, end_logits, max_len=MAX_ANSWER_TOKENS):
    """Best (start, end, P(span)) per row with start <= end < start + max_len."""
    out = []
    for s, e in zip(start_logits, end_logits):
        s, e = np.asarray(s, "float64"), np.asarray(e, "float64")
        ps = np.exp(s - s.max()); ps /= ps.sum()
        pe = np.exp(e - e.max()); pe /= pe.sum()
        best = (0, 0, -1.0)
        for i in np.argsort(-ps)[:20]:
            for j in np.argsort(-pe)[:20]:
                if i <= j < i + max_len and ps[i] * pe[j] > best[2]:
                    best = (int(i), int(j), float(ps[i] * pe[j]))
        out.append(best)
    return out


# ---------------------------------------------------------------------------
# use
# ---------------------------------------------------------------------------
class AnswerReader:
    """Reads the answer span of a question in its window (EN / FR / AR)."""

    def __init__(self, model=None):
        from . import answerability
        self.model = model if model is not None else load()
        self.tokenizer = answerability.get_preprocessor(SEQ_LEN).tokenizer

    def read(self, questions, windows, with_confidence=False):
        """Answer span per question; with ``with_confidence`` also P(span) in 0..1."""
        if not len(questions):
            return []
        x = encode(questions, windows)
        s, e = self.model.predict(x, batch_size=16, verbose=0)
        out = []
        for ids, (i, j, p) in zip(x["token_ids"], best_spans(s, e)):
            text = np.asarray(self.tokenizer.detokenize(np.asarray(ids[i:j + 1]))).item()
            text = (text.decode() if isinstance(text, bytes) else str(text)).strip()
            out.append((text, p) if with_confidence else text)
        return out

    def check(self, questions, windows, answers, min_confidence=MIN_CONFIDENCE):
        """For each question: (span read, True if the shown answer is rejected)."""
        res = self.read(questions, windows, with_confidence=True)
        return [(t, p >= min_confidence and not answers_agree(t, a)) for (t, p), a in zip(res, answers)]


def answers_agree(found, shown):
    """True if the span the reader found and the shown answer share a word."""
    a, b = set(content_words(found)), set(content_words(shown))
    if not a or not b:                       # numbers / stop-word answers
        a, b = set(normalize(found).split()), set(normalize(shown).split())
    return bool(a & b)


def token_f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)
