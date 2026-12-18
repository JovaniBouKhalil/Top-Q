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

CLS_DIR = ARTIFACTS / "answerability"
CLS_LORA_RANK = 16


def build_classifier(seq_len=CLS_SEQ_LEN, lora_rank=CLS_LORA_RANK, lr=CLS_LR):
    import keras
    import keras_hub
    keras.utils.set_random_seed(SEED)
    pre = keras_hub.models.XLMRobertaTextClassifierPreprocessor.from_preset(
        CLS_PRESET, sequence_length=seq_len)
    clf = keras_hub.models.XLMRobertaTextClassifier.from_preset(
        CLS_PRESET, num_classes=2, preprocessor=pre, dropout=0.1)
    if lora_rank:
        clf.backbone.enable_lora(rank=lora_rank)
    clf.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=0.01),
                loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                metrics=["sparse_categorical_accuracy"])
    return clf


def _head_layers(clf):
    """Classification-head layers (everything with weights except the backbone)."""
    return [l for l in clf.layers if l.weights and l is not clf.backbone
            and "preprocessor" not in l.name]


def _features(df):
    # A tuple of two string arrays = a sentence pair for the preprocessor.
    return (np.asarray(df.question, dtype=object), np.asarray(df.window, dtype=object))


def train(train_df, val_df, epochs=CLS_EPOCHS, batch_size=CLS_BATCH, seq_len=CLS_SEQ_LEN,
          steps=None, lora_rank=CLS_LORA_RANK, lr=CLS_LR, name="xlmr"):
    import keras
    clf = build_classifier(seq_len, lora_rank, lr)
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)]
    hist = clf.fit(x=_features(train_df), y=train_df.label.values,
                   validation_data=(_features(val_df), val_df.label.values),
                   epochs=epochs, batch_size=batch_size, steps_per_epoch=steps, callbacks=cb, verbose=1)
    save(clf, name)
    return clf, hist.history


def save(clf, name="xlmr"):
    CLS_DIR.mkdir(parents=True, exist_ok=True)
    clf.backbone.save_lora_weights(str(CLS_DIR / f"{name}.lora.h5"))
    arrays = {f"{i}_{j}": np.asarray(w) for i, l in enumerate(_head_layers(clf))
              for j, w in enumerate(l.get_weights())}
    np.savez(CLS_DIR / f"{name}_head.npz", **arrays)


def exists(name="xlmr"):
    return (CLS_DIR / f"{name}.lora.h5").exists() and (CLS_DIR / f"{name}_head.npz").exists()


def load(name="xlmr", lora_rank=CLS_LORA_RANK):
    clf = build_classifier(lora_rank=lora_rank)
    clf.backbone.load_lora_weights(str(CLS_DIR / f"{name}.lora.h5"))
    arrays = np.load(CLS_DIR / f"{name}_head.npz")
    for i, l in enumerate(_head_layers(clf)):
        l.set_weights([arrays[f"{i}_{j}"] for j in range(len(l.get_weights()))])
    return clf


def predict_proba(clf, questions, windows, batch_size=32):
    """Probability that each question is answerable from its window."""
    import keras
    logits = clf.predict((np.asarray(questions, dtype=object), np.asarray(windows, dtype=object)),
                         batch_size=batch_size, verbose=0)
    return np.asarray(keras.ops.softmax(logits, axis=-1))[:, 1]
