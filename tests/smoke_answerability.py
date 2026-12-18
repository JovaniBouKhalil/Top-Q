"""Smoke test of the XLM-R answerability checker (few steps, short sequences)."""
import os, sys
os.environ.setdefault("KERAS_BACKEND", "jax")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qforge import answerability, data
tr = data.load_split("answerability", "train").sample(64, random_state=0)
va = data.load_split("answerability", "validation").sample(16, random_state=0)
clf, hist = answerability.train(tr, va, epochs=1, batch_size=8, seq_len=64, steps=3)
print("loss", hist["loss"])
print(answerability.predict_proba(clf, list(va.question[:4]), list(va.window[:4])))
print("SMOKE OK")
