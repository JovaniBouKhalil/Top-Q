"""Answerability checker: XLM-RoBERTa base (KerasHub) fine-tuned as a binary
classifier on (question, context window) pairs.

Why a classifier and not a second LLM?  In the PyTorch version a Qwen-4B
judge made every question take many seconds on CPU.  A 270M-parameter
encoder reads the pair once (one forward pass, no generation), so it scores
a question in a few tens of milliseconds and can run in the live demo.

Input  : <s> question </s></s> context window </s>  (truncated to 256 tokens)
Output : P(answerable | question, window)
Training pairs come from data.build_answerability_pairs (balanced, with hard
negatives taken from other paragraphs of the same article).

Parameter-efficient fine-tuning: LoRA (rank 16) on the query / value
projections + a fully trained classification head.  Only these small
tensors are saved (a few MB instead of the 1.1 GB full model).
"""
import numpy as np

from .config import (ARTIFACTS, CLS_BATCH, CLS_EPOCHS, CLS_LR, CLS_PRESET,
                     CLS_SEQ_LEN, SEED)

CLS_DIR = ARTIFACTS / "answerability"   # where the trained checker weights are saved
CLS_LORA_RANK = 16                      # rank of the LoRA matrices


_PRE = {}   # cache: one tokenizer/packer per sequence length (building it is slow)


_PRESET_FILES = ("config.json", "model.weights.h5", "tokenizer.json", "assets/tokenizer/vocabulary.spm")


def _preset():
    """Local copy of the XLM-R preset if there is one (offline demo), else the KerasHub name."""
    from pathlib import Path
    # 1) artifacts/xlm_roberta_base_multi (shipped with the demo), 2) the kagglehub download cache
    for d in (ARTIFACTS / CLS_PRESET,
              Path.home() / ".cache/kagglehub/models/keras/xlm_roberta/keras" / CLS_PRESET / "3"):
        # every file must be there: kagglehub downloads them one by one, so the cache can be half full
        if all((d / f).exists() for f in _PRESET_FILES):
            return str(d)
    return CLS_PRESET


def get_preprocessor(seq_len=CLS_SEQ_LEN):
    """XLM-R pair packer: <s> question </s></s> window </s>, padded to seq_len."""
    import keras_hub
    if seq_len not in _PRE:
        _PRE[seq_len] = keras_hub.models.XLMRobertaTextClassifierPreprocessor.from_preset(
            _preset(), sequence_length=seq_len)
    return _PRE[seq_len]


def encode(questions, windows, seq_len=CLS_SEQ_LEN, chunk=512):
    """Tokenise (question, window) PAIRS into numpy arrays ourselves.

    Bug fixed in v2: passing the pair tuple straight to fit()/predict() let Keras
    read (questions, windows) as (inputs, labels) in some code paths, so the
    model only ever saw the QUESTION and could not judge answerability
    (AUROC 0.54).  Explicit encoding removes that ambiguity; the decoded
    tokens are checked in tests/smoke_answerability.py.
    """
    pre = get_preprocessor(seq_len)
    q = np.asarray(questions, dtype=object); w = np.asarray(windows, dtype=object)
    ids, mask = [], []
    for i in range(0, len(q), chunk):          # 512 pairs at a time to limit memory
        # x=(questions, windows) -> token_ids and padding_mask for each pair
        out = pre(x=(q[i:i + chunk], w[i:i + chunk]))
        ids.append(np.asarray(out["token_ids"])); mask.append(np.asarray(out["padding_mask"]))
    return {"token_ids": np.concatenate(ids), "padding_mask": np.concatenate(mask)}


def build_classifier(seq_len=CLS_SEQ_LEN, lora_rank=CLS_LORA_RANK, lr=CLS_LR, total_steps=None):
    """XLM-R classifier WITHOUT an attached preprocessor (inputs come from encode()).

    With ``total_steps`` the learning rate warms up linearly for 10 % of the
    steps, then follows a cosine decay (stabilises LoRA at a high peak LR)."""
    import keras
    import keras_hub
    keras.utils.set_random_seed(SEED)
    if total_steps:
        warm = max(1, total_steps // 10)       # 10 % warm-up steps
        lr = keras.optimizers.schedules.CosineDecay(0.0, decay_steps=total_steps - warm,
                                                    warmup_target=lr, warmup_steps=warm)
    # pretrained XLM-R base + a new 2-class head (0 = unanswerable, 1 = answerable)
    clf = keras_hub.models.XLMRobertaTextClassifier.from_preset(
        _preset(), num_classes=2, preprocessor=None, dropout=0.1)
    if lora_rank:
        # freeze the 270M backbone weights and add small trainable LoRA matrices to query / value
        clf.backbone.enable_lora(rank=lora_rank)
    clf.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=0.01),
                loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                metrics=["sparse_categorical_accuracy"])
    clf._qf_seq_len = seq_len   # remembered so predict_proba() tokenises with the same length
    return clf


def train(train_df, val_df, epochs=CLS_EPOCHS, batch_size=CLS_BATCH, seq_len=CLS_SEQ_LEN,
          steps=None, lora_rank=CLS_LORA_RANK, lr=CLS_LR, name="xlmr_v2"):
    """Fine-tune the checker on labelled (question, window, label) pairs and save it.

    Returns the trained classifier and its training history (loss / accuracy per epoch)."""
    import keras
    n_steps = (steps or int(np.ceil(len(train_df) / batch_size))) * epochs   # total steps, for the LR schedule
    clf = build_classifier(seq_len, lora_rank, lr, total_steps=n_steps)
    xtr = encode(train_df.question, train_df.window, seq_len)
    xva = encode(val_df.question, val_df.window, seq_len)
    # stop when the validation loss stops improving and keep the best epoch
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)]
    hist = clf.fit(x=xtr, y=train_df.label.values, validation_data=(xva, val_df.label.values),
                   epochs=epochs, batch_size=batch_size, steps_per_epoch=steps, shuffle=True,
                   callbacks=cb, verbose=1)
    save(clf, name)
    return clf, hist.history


def save(clf, name="xlmr_v2"):
    """Save every TRAINABLE tensor by name: LoRA A/B matrices, the query/value
    biases (Keras' LoRA leaves them trainable, and save_lora_weights does not
    store them) and the classification head.  A few MB instead of 1.1 GB."""
    CLS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(CLS_DIR / f"{name}_trainable.npz", **{v.path: np.asarray(v) for v in clf.trainable_weights})


def exists(name="xlmr_v2"):
    """True if a trained checker is saved in artifacts/answerability/."""
    return (CLS_DIR / f"{name}_trainable.npz").exists()


def load(name="xlmr_v2", lora_rank=CLS_LORA_RANK, seq_len=CLS_SEQ_LEN):
    """Rebuild the classifier (pretrained XLM-R + LoRA) and copy the saved trainable tensors in."""
    clf = build_classifier(seq_len=seq_len, lora_rank=lora_rank)
    arrays = np.load(CLS_DIR / f"{name}_trainable.npz")
    by_path = {v.path: v for v in clf.trainable_weights}      # match tensors by their name
    missing = set(by_path) - set(arrays.files)
    assert not missing, f"checkpoint lacks {sorted(missing)[:3]}"   # fail loudly on a wrong file
    for k, v in by_path.items():
        v.assign(arrays[k])
    return clf


def predict_proba(clf, questions, windows, batch_size=32):
    """Probability that each question is answerable from its window."""
    import keras
    x = encode(questions, windows, getattr(clf, "_qf_seq_len", CLS_SEQ_LEN))
    logits = clf.predict(x, batch_size=batch_size, verbose=0)    # shape (n, 2)
    # softmax over the 2 classes, keep column 1 = P(answerable)
    return np.asarray(keras.ops.softmax(logits, axis=-1))[:, 1]
