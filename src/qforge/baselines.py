"""Two baselines that receive exactly the same input as the neural generator.

1. TemplateBaseline -- no learned parameters.  It picks an answer candidate in
   the highlighted sentence (a number / date, else a capitalised name, else
   the last words) and rewrites the sentence with a WH-word of the right
   language.  It shows what pure "copying + rules" can achieve.

2. LSTM seq2seq with attention (Keras, trained from scratch) -- the classical
   encoder-decoder seen in the course (weeks 7-8): word embeddings ->
   bidirectional LSTM encoder -> LSTM decoder with dot-product (Luong)
   attention over the encoder states -> softmax over the vocabulary.
   It has no pretraining, so it shows what the pretrained Transformer adds.
"""
import re

import numpy as np

from .config import SEED, SEP
from .text_utils import highlighted_sentence


# ============================================================================
# 1. Template baseline
# ============================================================================
# question word to use for each kind of answer, per language
_WH = {
    "en": {"num": "How many", "date": "When", "name": "Who or what is", "other": "What"},
    "fr": {"num": "Combien", "date": "Quand", "name": "Qui ou qu'est-ce que", "other": "Qu'est-ce que"},
    "ar": {"num": "كم", "date": "متى", "name": "من أو ما هو", "other": "ما"},
}
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")     # a year 1000-2099 -> "When"
_NUM = re.compile(r"\b\d[\d,.]*\b")                      # any number -> "How many"
# a capitalised name that is not the first word of the sentence -> "Who or what is"
_NAME = re.compile(r"(?<!^)(?<![.!?] )\b([A-Z\u00C0-\u00DD][\w\-]+(?: [A-Z\u00C0-\u00DD][\w\-]+)*)")


def template_question(model_input, lang):
    """Rule-based question for the highlighted sentence: returns (question, answer).

    The first year / number / name found becomes the answer; it is removed from the
    sentence and the matching WH-word is put in front."""
    sent = highlighted_sentence(model_input).rstrip(" .!?\u061F")
    wh = _WH[lang]
    for kind, pattern in (("date", _YEAR), ("num", _NUM), ("name", _NAME)):   # try in this order
        m = pattern.search(sent)
        if m:
            answer = m.group(0)
            rest = (sent[:m.start()] + sent[m.end():]).strip(" ,")      # sentence without the answer
            q = f"{wh[kind]} {rest[0].lower() + rest[1:] if rest else ''}"
            break
    else:  # fall back: ask about the last three words
        words = sent.split()
        answer = " ".join(words[-3:])
        q = f"{wh['other']} {' '.join(words[:-3])}"
    # question mark of the language: Arabic "؟", French " ?" (space before), English "?"
    q = q.strip() + ("؟" if lang == "ar" else " ?" if lang == "fr" else "?")
    return q, answer


# ============================================================================
# 2. LSTM encoder-decoder with attention
# ============================================================================
START, END = "[start]", "[end]"   # markers added around every target so the decoder knows where to begin / stop


def _standardize(text):
    """Lower-case and put spaces around punctuation so that "?" and <sep>
    become their own tokens (Keras' default would delete them)."""
    import tensorflow as tf
    text = tf.strings.lower(text)
    # drop the generator's prompt words: the LSTM gets the same passage, without them
    text = tf.strings.regex_replace(text, r"<hl>|generate question:", " ")
    text = tf.strings.regex_replace(text, "([?\u061F.,!;:()\"«»])", r" \1 ")
    return tf.strings.strip(text)


class LSTMSeq2Seq:
    """BiLSTM encoder + LSTM decoder with Luong attention, trained from scratch (baseline 2)."""

    def __init__(self, vocab_size=30000, enc_len=160, dec_len=40, emb_dim=128, units=256):
        """vocab 30k words, passage cut to 160 words, output to 40 words, 128-d embeddings, 256 LSTM units."""
        self.vocab_size, self.enc_len, self.dec_len = vocab_size, enc_len, dec_len
        self.emb_dim, self.units = emb_dim, units

    # ------------------------------------------------------------------ data
    def adapt(self, inputs, targets):
        """Learn the vocabulary from the TRAINING split only."""
        import keras
        # two word-level vocabularies: one for the passages, one for the outputs
        self.src_vec = keras.layers.TextVectorization(self.vocab_size, standardize=_standardize,
                                                      output_sequence_length=self.enc_len)
        self.tgt_vec = keras.layers.TextVectorization(self.vocab_size, standardize=_standardize,
                                                      output_sequence_length=self.dec_len + 1)
        self.src_vec.adapt(list(inputs))
        self.tgt_vec.adapt([f"{START} {t} {END}" for t in targets])
        self.tgt_vocab = self.tgt_vec.get_vocabulary()       # id -> word, used to decode
        self.start_id = self.tgt_vocab.index(START)
        self.end_id = self.tgt_vocab.index(END)

    def vectorize(self, inputs, targets=None):
        """Texts -> padded word-id arrays (and the decoder input / expected output when targets are given)."""
        x = np.asarray(self.src_vec(list(inputs)))
        if targets is None:
            return x
        y = np.asarray(self.tgt_vec([f"{START} {t} {END}" for t in targets]))
        # teacher forcing: decoder sees y[:-1] and predicts y[1:]
        return (x, y[:, :-1]), y[:, 1:]

    # ----------------------------------------------------------------- model
    def build(self, use_cudnn="auto"):
        """use_cudnn=False builds the plain-LSTM version (needed for a CPU copy
        when a GPU is present; the weights are identical)."""
        import keras
        from keras import layers
        keras.utils.set_random_seed(SEED)
        enc_in = keras.Input((self.enc_len,), dtype="int32", name="encoder_tokens")
        dec_in = keras.Input((self.dec_len,), dtype="int32", name="decoder_tokens")
        # --- encoder: embeddings -> bidirectional LSTM (128 units each way = 256)
        enc_emb = layers.Embedding(self.vocab_size, self.emb_dim)(enc_in)
        enc_out, fh, fc, bh, bc = layers.Bidirectional(
            layers.LSTM(self.units // 2, return_sequences=True, return_state=True, use_cudnn=use_cudnn))(enc_emb)
        # final forward + backward states, joined, start the decoder
        state = [layers.Concatenate()([fh, bh]), layers.Concatenate()([fc, bc])]
        # --- decoder: embeddings -> LSTM (256 units) initialised with the encoder state
        dec_emb = layers.Embedding(self.vocab_size, self.emb_dim)(dec_in)
        dec_out = layers.LSTM(self.units, return_sequences=True, use_cudnn=use_cudnn)(dec_emb, initial_state=state)
        # Padding (id 0) of the passage is masked so attention ignores it;
        # padded *target* positions are ignored by the loss (ignore_class=0).
        enc_mask = keras.ops.not_equal(enc_in, 0)
        context = layers.Attention(name="luong_attention")(
            [dec_out, enc_out], mask=[None, enc_mask])   # query=decoder states, value=encoder states
        # combine each decoder state with its attention context, then predict the next word
        h = layers.Concatenate()([dec_out, context])
        h = layers.Dense(self.units, activation="tanh")(h)
        h = layers.Dropout(0.2)(h)
        logits = layers.Dense(self.vocab_size, name="vocab_logits")(h)
        self.model = keras.Model([enc_in, dec_in], logits, name="lstm_attention_qg")
        self.model.compile(optimizer=keras.optimizers.Adam(1e-3),
                           loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=0),
                           metrics=["sparse_categorical_accuracy"])
        return self.model

    def fit(self, train, val, epochs=20, batch_size=64):
        """Train with teacher forcing; early stopping on validation loss (patience 3)."""
        import keras
        (xtr, dtr), ytr = self.vectorize(train.input, train.target)
        (xva, dva), yva = self.vectorize(val.input, val.target)
        cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
        return self.model.fit([xtr, dtr], ytr, validation_data=([xva, dva], yva),
                              epochs=epochs, batch_size=batch_size, callbacks=cb, verbose=2)

    # ------------------------------------------------------------- inference
    def generate(self, inputs, batch_size=32):
        """Greedy decoding, one token at a time for a whole batch."""
        x = self.vectorize(inputs)
        outs = []
        for b in range(0, len(x), batch_size):
            xb = x[b:b + batch_size]
            dec = np.zeros((len(xb), self.dec_len), dtype="int32")
            dec[:, 0] = self.start_id                      # every output starts with [start]
            done = np.zeros(len(xb), bool)
            for t in range(self.dec_len - 1):
                logits = self.model.predict_on_batch([xb, dec])
                nxt = np.asarray(logits)[:, t, :].argmax(-1)   # greedy: most likely next word
                nxt[done] = 0                              # finished rows only get padding
                dec[:, t + 1] = nxt
                done |= nxt == self.end_id
                if done.all():
                    break
            # ids -> words, stopping at [end] / padding; glue "?" and <sep> back together
            for row in dec:
                words = []
                for i in row[1:]:
                    if i in (0, self.end_id):
                        break
                    words.append(self.tgt_vocab[i])
                outs.append(" ".join(words).replace(" ?", "?").replace(" \u061F", "\u061F")
                            .replace("< sep >", SEP.strip()))
        return outs
