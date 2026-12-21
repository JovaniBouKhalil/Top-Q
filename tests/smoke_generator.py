"""Smoke test of the generator code path WITHOUT downloading Gemma weights:
a tiny random T5Gemma2 backbone + a small SentencePiece vocabulary trained on
our own data.  Checks training, LoRA save/load, greedy + beam generation."""
import os, sys, tempfile
os.environ.setdefault("KERAS_BACKEND", "jax")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import sentencepiece as spm, keras_hub
from qforge import data, generator

# a small SentencePiece vocabulary (800 pieces) trained on 64 of our examples
df = data.load_split("gen", "train").sample(64, random_state=0)
tmp = tempfile.mkdtemp()
with open(f"{tmp}/c.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(list(df.input) + list(df.target)))
spm.SentencePieceTrainer.train(input=f"{tmp}/c.txt", model_prefix=f"{tmp}/sp", vocab_size=800,
    pad_id=0, eos_id=1, bos_id=2, unk_id=3, pad_piece="<pad>", eos_piece="<eos>", bos_piece="<bos>",
    user_defined_symbols=["<hl>", "<sep>"], minloglevel=2)
tok = keras_hub.models.T5Gemma2Tokenizer(proto=f"{tmp}/sp.model")
# a tiny random T5Gemma 2 (2 layers, 64-d) with the same architecture as the real one
bb = keras_hub.models.T5Gemma2Backbone(vocabulary_size=800, encoder_hidden_dim=64, encoder_intermediate_dim=128,
    encoder_num_layers=2, encoder_num_attention_heads=2, encoder_num_key_value_heads=1, encoder_head_dim=32,
    encoder_layer_types=["full_attention"] * 2, decoder_hidden_dim=64, decoder_intermediate_dim=128,
    decoder_num_layers=2, decoder_num_attention_heads=2, decoder_num_key_value_heads=1, decoder_head_dim=32,
    decoder_layer_types=["full_attention"] * 2, dropout_rate=0.0, rms_norm_eps=1e-6, query_pre_attn_scalar=1.0,
    attention_bias=False, hidden_activation="gelu_approximate")
pre = keras_hub.models.T5Gemma2Seq2SeqLMPreprocessor(tokenizer=tok, encoder_sequence_length=64,
                                                     decoder_sequence_length=24)
model = keras_hub.models.T5Gemma2Seq2SeqLM(backbone=bb, preprocessor=pre)
model = generator.build(rank=4, model=model)        # add LoRA rank 4, as for the real model
print("trainable/total params:", generator.count_params(model))
hist, sps = generator.train(model, df, df.head(16), epochs=1, batch_size=8, steps=4)
print("loss", hist["loss"], "sec/step", round(sps, 3))
# save the adapter, generate greedy and top-p, reload the adapter, test sample-and-rerank
path = generator.save_adapter(model, "_smoke")
print(generator.generate(model, df.input[:2], max_length=24))
generator.set_decoding(model, "top_p")
print(generator.generate(model, df.input[:2], max_length=24))
model.backbone.load_lora_weights(str(path)); os.remove(path)
import numpy as np
best, c = generator.generate_reranked(model, list(df.input[:2]), ["x", "y"], lambda q, w: np.random.rand(len(q)), k=3)
print(len(best), len(c))
print("SMOKE OK")
