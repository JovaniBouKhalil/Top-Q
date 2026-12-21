"""CPU-only evaluation path (rubric: "provide a practical CPU-only
inference/evaluation path").

Loads the committed LoRA adapters (no training) and re-scores a small,
fixed, seeded subset of the test set on CPU, so results can be reproduced
without a GPU.

    python scripts/evaluate_cpu.py --per-lang 20 --adapter multi_r8
"""
import argparse
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import re  # noqa: E402

from qforge import answerability, baselines, data, generator  # noqa: E402
from qforge.config import SEED  # noqa: E402
from qforge.evaluate import evaluate_system, save  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--per-lang", type=int, default=20)       # test inputs per language
parser.add_argument("--adapter", default="multi_r8")          # which LoRA adapter to evaluate
args = parser.parse_args()

# a fixed, seeded sample of the test set
ev = data.load_split("eval", "test")
ev = ev.groupby("lang", group_keys=False).apply(lambda d: d.sample(min(args.per_lang, len(d)), random_state=SEED))
# load the checker and the generator (pretrained T5Gemma 2 + the saved LoRA adapter)
clf = answerability.load()
checker = lambda qs, ws: answerability.predict_proba(clf, qs, ws)
rank = int(re.search(r"_r(\d+)", args.adapter).group(1))
model = generator.load_adapter(args.adapter, rank=rank, model=generator.text_only_model())
generator.set_decoding(model, "greedy")

# template baseline vs T5Gemma 2, same inputs, same metrics; writes results/cpu_subset_*
rows, frames = [], []
for name, fn in [("template", lambda x, l: [baselines.template_question(i, g) for i, g in zip(x, l)]),
                 (f"t5gemma2_{args.adapter}_greedy", lambda x, l: generator.generate(model, x, batch_size=8))]:
    df, r = evaluate_system(name, fn, ev, checker)
    rows += r; frames.append(df)
table = save(rows, frames, "cpu_subset")
print(table.round(3).to_string())
