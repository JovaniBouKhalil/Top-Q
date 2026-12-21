"""Executes the whole notebooks/QuestionForge_Keras.ipynb on CPU and saves every output
in the notebook file, so Colab / GitHub show the outputs without re-running.

With REUSE_PREDICTIONS (the default when results/test_predictions.jsonl exists) the
notebook reuses the trained adapters and checker in artifacts/ and the saved
predictions of our full run, so this takes about 30-60 min on a laptop CPU instead
of ~7 h. Everything else (data preparation, EDA, checker evaluation, Mars probe,
bootstrap, risk-coverage, error analysis, language detection, latency) really runs.

Run (from the repository root, with the base models in artifacts/):
    python tools/build_notebook.py && python tools/run_notebook_cpu.py
"""
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "QuestionForge_Keras.ipynb"


def main():
    """Execute every cell from the repository root and save the outputs into the notebook."""
    os.environ.setdefault("KERAS_BACKEND", "jax")
    nb = nbformat.read(NB, as_version=4)
    t0 = time.time()
    client = NotebookClient(nb, timeout=3 * 3600, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
    finally:
        for cell in nb.cells:   # drop library warnings (stderr): they only add noise
            if cell.cell_type == "code":
                cell.outputs = [o for o in cell.outputs
                                if not (o.output_type == "stream" and o.name == "stderr")]
        nbformat.write(nb, NB)   # keep the outputs written so far, even after an error
        print(f"wrote {NB.name} after {(time.time() - t0) / 60:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
