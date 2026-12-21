"""Smoke test of both baselines (tiny LSTM, 1 epoch) + metrics."""
import os, sys
os.environ.setdefault("KERAS_BACKEND", "jax")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qforge import data, baselines
from qforge.evaluate import evaluate_system
tr = data.load_split("gen", "train").sample(300, random_state=0)
va = data.load_split("gen", "validation").sample(60, random_state=0)
ev = data.load_split("eval", "test").groupby("lang").head(5)
# a tiny BiLSTM trained for 1 epoch, then rebuilt without cuDNN (CPU copy) with the same weights
m = baselines.LSTMSeq2Seq(vocab_size=3000, units=64, emb_dim=32)
m.adapt(tr.input, tr.target); m.build(); m.fit(tr, va, epochs=1)
w = m.model.get_weights(); m.build(use_cudnn=False); m.model.set_weights(w)
from qforge.text_utils import parse_output
# both baselines through the same evaluation harness as the real models
df, rows = evaluate_system("lstm", lambda x, l: [parse_output(t) for t in m.generate(x)], ev)
df2, rows2 = evaluate_system("template", lambda x, l: [baselines.template_question(i, g) for i, g in zip(x, l)], ev)
for r in rows + rows2: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
print(df2[["lang", "question", "answer"]].to_string()[:1500])
print("SMOKE OK")
