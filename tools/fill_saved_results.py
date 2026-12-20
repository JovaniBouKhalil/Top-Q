"""Fills the outputs of the "Results of our full run (saved outputs)" section of
notebooks/QuestionForge_Keras.ipynb.

Only the cells tagged `saved-results` are executed. They read files that the full
Colab run wrote (results/, figures/) and compute nothing, so this needs no GPU,
no model download and takes a few seconds. All other cells keep empty outputs.

Run:  python tools/build_notebook.py && python tools/fill_saved_results.py
"""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "QuestionForge_Keras.ipynb"


def main():
    nb = nbformat.read(NB, as_version=4)
    idx = [i for i, c in enumerate(nb.cells)
           if c.cell_type == "code" and "saved-results" in c.metadata.get("tags", [])]
    sub = nbformat.v4.new_notebook(cells=[nb.cells[i] for i in idx], metadata=nb.metadata)
    NotebookClient(sub, timeout=300, kernel_name="python3",
                   resources={"metadata": {"path": str(NB.parent)}}).execute()
    for n, (i, cell) in enumerate(zip(idx, sub.cells), start=1):
        cell.execution_count = n
        for out in cell.outputs:
            if "execution_count" in out:
                out["execution_count"] = n
        nb.cells[i] = cell
    nbformat.write(nb, NB)
    print(f"filled {len(idx)} saved-results cells in {NB.name}")


if __name__ == "__main__":
    main()
