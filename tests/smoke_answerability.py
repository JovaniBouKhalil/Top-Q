"""Smoke test of the XLM-R answerability checker.

1. the encoded input must contain BOTH the question and the passage (v1 bug);
2. a few training steps, save, load, predict."""
import os, sys
os.environ.setdefault("KERAS_BACKEND", "jax")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from qforge import answerability, data
# 64 training pairs and 16 validation pairs are enough to test the code path
tr = data.load_split("answerability", "train").sample(64, random_state=0)
va = data.load_split("answerability", "validation").sample(16, random_state=0)
# 1. the encoded pair, decoded back to text, must contain the passage
x = answerability.encode(tr.question[:1], tr.window[:1], seq_len=64)
text = answerability.get_preprocessor(64).tokenizer.detokenize(x["token_ids"][:1])[0]
print("decoded:", text[:200])
assert tr.window.iloc[0].split()[0] in text, "passage missing from the checker input"
assert (x["token_ids"][0] == 2).sum() >= 3, "expected </s></s> separator between question and passage"
# 2. train 3 steps, save, reload: the reloaded checker must give the same probabilities
clf, hist = answerability.train(tr, va, epochs=1, batch_size=8, seq_len=64, steps=3, name="_smoke")
clf2 = answerability.load("_smoke", seq_len=64)
p1 = answerability.predict_proba(clf, list(va.question[:4]), list(va.window[:4]))
p2 = answerability.predict_proba(clf2, list(va.question[:4]), list(va.window[:4]))
print(p1, p2)
assert np.allclose(p1, p2, atol=1e-5), "reloaded checker differs from trained one"
for f in answerability.CLS_DIR.glob("_smoke*"):     # delete the test checkpoint
    f.unlink()
print("SMOKE OK")
