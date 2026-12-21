"""Question generator: T5Gemma 2 (270M encoder + 270M decoder, KerasHub)
fine-tuned with LoRA.

Why this model?
  * encoder-decoder (seq2seq) like T5: the encoder reads the passage with
    bidirectional attention, the decoder writes the question token by token
    with cross-attention to the encoder -- the right architecture for
    "text in -> new text out" tasks (course: Transformers, weeks 10-13);
  * built from Gemma 3, pretrained on 140+ languages with a 262k-token
    SentencePiece vocabulary -> ONE model for English, French and Arabic
    instead of three separate T5 / mT5 / AraT5 models;
  * available natively in KerasHub (``from_preset``), like the GPT-2 used in
    class, so the whole project stays in Keras.

The released checkpoint is multimodal (it ships a 400M SigLIP vision encoder).
We never use images, so ``text_only_model`` rebuilds the backbone without the
vision tower and copies the text weights: ~40 % fewer parameters and no
dummy image going through the vision encoder at every step (much faster on CPU).

LoRA (Hu et al., 2021): every query / value projection W stays frozen and
learns a low-rank update  W_eff = W + B.A  (rank r).  Only ~0.3-0.6 % of
the weights are trained, which fits a free Colab T4 and gives small adapter
files (a few MB) that we can commit instead of the full model.
"""
import time

import numpy as np

from .config import (ARTIFACTS, GEN_BATCH, GEN_DEC_LEN, GEN_ENC_LEN, GEN_EPOCHS,
                     GEN_LR, GEN_PRESET, LORA_RANK, SEED)
from .text_utils import parse_output

TEXT_ONLY_DIR = ARTIFACTS / "t5gemma2_text_only"   # local cache, NOT committed (~2 GB)


# ----------------------------------------------------------------------------
# Model construction
# ----------------------------------------------------------------------------
def debug_model():
    """Tiny random T5Gemma 2 with a small SentencePiece vocabulary trained on
    our own data.  Used only when QF_DRY_RUN=1 to test the whole notebook on a
    laptop CPU without downloading the gated Gemma weights."""
    import tempfile

    import keras_hub
    import sentencepiece as spm

    from .data import load_split
    # train a 2,000-piece SentencePiece vocabulary on 400 of our own examples
    df = load_split("gen", "train").sample(400, random_state=SEED)
    tmp = tempfile.mkdtemp()
    with open(f"{tmp}/c.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(list(df.input) + list(df.target)))
    spm.SentencePieceTrainer.train(
        input=f"{tmp}/c.txt", model_prefix=f"{tmp}/sp", vocab_size=2000, pad_id=0, eos_id=1, bos_id=2,
        unk_id=3, pad_piece="<pad>", eos_piece="<eos>", bos_piece="<bos>", minloglevel=2)
    # a very small encoder and decoder (2 layers, 64-d): random weights, only for testing the code path
    layer = dict(hidden_dim=64, intermediate_dim=128, num_layers=2, num_attention_heads=2,
                 num_key_value_heads=1, head_dim=32, layer_types=["full_attention"] * 2)
    kw = {f"{side}_{k}": v for side in ("encoder", "decoder") for k, v in layer.items()}
    bb = keras_hub.models.T5Gemma2Backbone(
        vocabulary_size=2000, dropout_rate=0.0, rms_norm_eps=1e-6, query_pre_attn_scalar=1.0,
        attention_bias=False, hidden_activation="gelu_approximate", **kw)
    pre = keras_hub.models.T5Gemma2Seq2SeqLMPreprocessor(
        tokenizer=keras_hub.models.T5Gemma2Tokenizer(proto=f"{tmp}/sp.model"),
        encoder_sequence_length=GEN_ENC_LEN, decoder_sequence_length=GEN_DEC_LEN)
    return keras_hub.models.T5Gemma2Seq2SeqLM(backbone=bb, preprocessor=pre)


def text_only_model(preset=GEN_PRESET):
    """Load the KerasHub preset and return a text-only T5Gemma2Seq2SeqLM."""
    import os

    import keras_hub
    if os.environ.get("QF_DRY_RUN") == "1":
        return debug_model()
    # fastest path: the text-only model was already built and saved once
    if TEXT_ONLY_DIR.exists():
        return keras_hub.models.T5Gemma2Seq2SeqLM.from_preset(str(TEXT_ONLY_DIR))
    # Without a Kaggle token, from_preset cannot reach the gated model even when it is
    # already downloaded, so use the local kagglehub cache directly if it exists.
    from pathlib import Path
    cached = (Path.home() / ".cache/kagglehub/models/keras/t5gemma-2/keras" / preset / "2")
    if (cached / "config.json").exists():
        preset = str(cached)
    # load the full multimodal checkpoint, then rebuild the same backbone without the vision tower
    full = keras_hub.models.T5Gemma2Seq2SeqLM.from_preset(preset)
    bb = full.backbone
    cfg = bb.get_config()
    cfg["vision_encoder"] = None                       # -> text_only_model = True
    text_bb = keras_hub.models.T5Gemma2Backbone.from_config(cfg)
    # copy every text component (embeddings, encoder / decoder blocks, norms)
    pairs = [(text_bb.token_embedding, bb.token_embedding),
             (text_bb.decoder_token_embedding, bb.decoder_token_embedding),
             (text_bb.encoder_norm, bb.encoder_norm), (text_bb.decoder_norm, bb.decoder_norm)]
    pairs += list(zip(text_bb.encoder_layers, bb.encoder_layers))
    pairs += list(zip(text_bb.decoder_layers, bb.decoder_layers))
    for dst, src in pairs:
        dst.set_weights(src.get_weights())
    # same tokenizer, with our encoder (320) / decoder (64) lengths
    tok = full.preprocessor.tokenizer
    pre = keras_hub.models.T5Gemma2Seq2SeqLMPreprocessor(
        tokenizer=tok, encoder_sequence_length=GEN_ENC_LEN, decoder_sequence_length=GEN_DEC_LEN)
    model = keras_hub.models.T5Gemma2Seq2SeqLM(backbone=text_bb, preprocessor=pre)
    del full                                           # free the memory of the multimodal model
    # save it, so the next load skips the conversion
    TEXT_ONLY_DIR.mkdir(parents=True, exist_ok=True)
    model.save_to_preset(str(TEXT_ONLY_DIR))
    return model


def count_params(model):
    """(trainable, total) number of weights; with LoRA, trainable is ~0.1-0.2 % of total."""
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    total = int(sum(np.prod(w.shape) for w in model.weights))
    return trainable, total


def build(rank=LORA_RANK, lr=GEN_LR, model=None):
    """Text-only T5Gemma 2 with LoRA of the given rank, compiled for training."""
    import keras
    keras.utils.set_random_seed(SEED)
    model = model or text_only_model()
    model.preprocessor.encoder_sequence_length = GEN_ENC_LEN
    model.preprocessor.decoder_sequence_length = GEN_DEC_LEN
    match_training_encoder(model)                      # the <eos> fix (see below)
    if rank:
        model.backbone.enable_lora(rank=rank)          # freezes W, adds trainable A, B
    # loss = cross-entropy of every target token (padding is masked by the sample weights)
    model.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=0.01),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  weighted_metrics=["sparse_categorical_accuracy"], sampler="greedy")
    return model


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def to_inputs(df, shuffle=True):
    """{encoder_text, decoder_text} dict of Python lists.  KerasHub's
    preprocessor tokenises, pads and builds the shifted decoder labels.
    We pass in-memory lists (not tf.data) so KerasHub uses its pure-Python
    Grain path: this also works on Windows, where tensorflow-text does not exist."""
    if shuffle:
        df = df.sample(frac=1.0, random_state=SEED)
    return {"encoder_text": list(df.input), "decoder_text": list(df.target)}


def train(model, train_df, val_df, epochs=GEN_EPOCHS, batch_size=GEN_BATCH, steps=None):
    """Fine-tune; returns Keras history + wall-clock seconds per step."""
    t0 = time.time()
    # KerasHub tokenises the texts and shifts the target for teacher forcing
    hist = model.fit(x=to_inputs(train_df), batch_size=batch_size,
                     validation_data=(to_inputs(val_df, False),),
                     epochs=epochs, steps_per_epoch=steps, verbose=1)
    n_steps = steps or int(np.ceil(len(train_df) / batch_size)) * epochs
    return hist.history, (time.time() - t0) / max(n_steps, 1)   # history, seconds per step


def save_adapter(model, name):
    """Save only the LoRA matrices (a few MB) to artifacts/generator/<name>.lora.h5."""
    path = ARTIFACTS / "generator" / f"{name}.lora.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "FORMAT").write_text(FORMAT)       # remember which target format they were trained with
    model.backbone.save_lora_weights(str(path))
    return path


FORMAT = "answer_first"   # bump when the target format changes: old adapters are then never reused


def match_training_encoder(model):
    """Make generation see the encoder input exactly as training did.

    KerasHub packs the encoder with ``add_end_value=True`` and truncation to
    ``encoder_sequence_length`` in training, but ``generate_preprocess`` adds no
    end token and does not truncate. Without the end token the model skipped
    the answer segment for ~44 % of test inputs (empty answers), in both the
    question-first and the answer-first formats. This wraps the preprocessor so
    every encoder sequence is cut to GEN_ENC_LEN - 1 tokens and ends with <eos>.
    """
    import types

    import numpy as np
    pre = model.preprocessor
    if getattr(pre, "_qf_eos_patched", False):         # already patched: do nothing
        return model
    orig = pre.generate_preprocess                     # KerasHub's original function
    eos = pre.tokenizer.end_token_id

    def generate_preprocess(self, x, **kw):
        """KerasHub's preprocessing, then: cut each passage and append <eos> as in training."""
        out = dict(orig(x, **kw))
        ids = np.asarray(out["encoder_token_ids"])
        mask = np.asarray(out["encoder_padding_mask"]).astype(bool)
        lens = np.minimum(mask.sum(1), GEN_ENC_LEN - 1)    # real length of each passage, max 319
        # pad to a few fixed widths: JAX compiles generate() once per input shape,
        # so free widths would recompile (seconds) for almost every new passage
        need = int(lens.max()) + 1
        width = next(b for b in (64, 128, 192, 256, GEN_ENC_LEN) if b >= need)
        new_ids = np.zeros((ids.shape[0], width), ids.dtype)
        new_mask = np.zeros((ids.shape[0], width), bool)
        for i, n in enumerate(lens):
            new_ids[i, :n] = ids[i, :n]                    # the passage tokens
            new_ids[i, n] = eos                            # + <eos>, exactly like in training
            new_mask[i, :n + 1] = True
        out["encoder_token_ids"], out["encoder_padding_mask"] = new_ids, new_mask
        return out

    # replace the method on this preprocessor object only
    pre.generate_preprocess = types.MethodType(generate_preprocess, pre)
    pre._qf_eos_patched = True
    return model


def adapter_exists(name):
    """True if the adapter file exists AND was trained with the current target format."""
    d = ARTIFACTS / "generator"
    marker = d / "FORMAT"
    return (d / f"{name}.lora.h5").exists() and marker.exists() and marker.read_text().strip() == FORMAT


def load_adapter(name, rank=LORA_RANK, model=None):
    """Pretrained T5Gemma 2 + LoRA of this rank, with the saved LoRA matrices loaded in."""
    model = build(rank=rank, model=model)
    model.backbone.load_lora_weights(str(ARTIFACTS / "generator" / f"{name}.lora.h5"))
    return model


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------
def set_decoding(model, strategy="greedy", p=0.9, temperature=0.8):
    """greedy : most probable token at every step (deterministic).
    top_p  : nucleus sampling -- used to draw several *different* candidates
             that the answerability checker then re-ranks.
    (KerasHub's BeamSampler does not support T5Gemma2's encoder-decoder cache
    in keras-hub 0.34, so sample-and-rerank is our "wider search" setting.)"""
    import keras_hub
    if strategy == "top_p":
        sampler = keras_hub.samplers.TopPSampler(p=p, temperature=temperature, seed=SEED)
    else:
        sampler = "greedy"
    model.compile(sampler=sampler)    # in KerasHub the decoding strategy is set by compile()
    return model


def generate(model, inputs, batch_size=16, max_length=GEN_DEC_LEN):
    """Return a list of (question, answer) tuples, one per input string."""
    outs = []
    inputs = list(inputs)
    for b in range(0, len(inputs), batch_size):
        chunk = inputs[b:b + batch_size]
        # pad the batch to a power of two (min 4) for the same reason as the encoder
        # width: a new batch size means a new JAX compilation
        size = max(4, 1 << (len(chunk) - 1).bit_length())
        texts = model.generate(chunk + [chunk[-1]] * (size - len(chunk)), max_length=max_length)
        texts = [texts] if isinstance(texts, str) else texts
        # drop the padding copies; split each "answer <sep> question" text into (question, answer)
        outs.extend(parse_output(t) for t in texts[:len(chunk)])
    return outs


def generate_candidates(model, inputs, k=4, batch_size=16):
    """For each input: the greedy (question, answer) followed by ``k`` top-p samples.
    Used by study mode (qforge.study), which filters and ranks them."""
    inputs = list(inputs)
    greedy = generate(model, inputs, batch_size=batch_size)      # 1 deterministic candidate
    sampled = []
    if k:
        # k more, different, candidates by nucleus sampling (each input repeated k times)
        set_decoding(model, "top_p")
        sampled = generate(model, [x for x in inputs for _ in range(k)], batch_size=batch_size)
        set_decoding(model, "greedy")                            # back to the default
    # per input: [greedy, sample 1, ..., sample k]
    return [[greedy[i]] + sampled[i * k:(i + 1) * k] for i in range(len(inputs))]


def generate_reranked(model, inputs, windows, scorer, k=4, batch_size=16):
    """Sample ``k`` candidates per input (top-p) and keep the one with the
    highest score = P(answerable) from the XLM-R checker, plus bonuses for a
    well-formed question and an answer that is found in the window.

    ``scorer(questions, windows) -> array of probabilities``.
    Returns (best (question, answer) per input, all candidates)."""
    from .metrics import answer_grounded, well_formed
    set_decoding(model, "top_p")
    rep_inputs = [x for x in inputs for _ in range(k)]       # each input k times
    rep_windows = [w for w in windows for _ in range(k)]
    cands = generate(model, rep_inputs, batch_size=batch_size)
    probs = scorer([q for q, _ in cands], rep_windows)       # P(answerable) of every candidate
    best = []
    for i in range(len(inputs)):
        block = range(i * k, (i + 1) * k)                     # the k candidates of input i
        # score = P(answerable) + 0.5 if the answer is in the passage + 0.5 if the question is well formed
        score = lambda j: (probs[j] + 0.5 * answer_grounded(cands[j][1], rep_windows[j])
                           + 0.5 * well_formed(cands[j][0]))
        best.append(cands[max(block, key=score)])
    set_decoding(model, "greedy")
    return best, cands
