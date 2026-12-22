"""Run the real models on the example chapters and save the results to web/examples.json.

    python web/make_examples.py
"""
import json
from pathlib import Path

from engine import Models, examples, make_questions

if __name__ == "__main__":
    models, out = Models(), []
    for name, text in examples.EXAMPLES.items():
        result = make_questions(models, text, 6)
        out.append({"name": name, "text": text, "result": result})
        print(ascii(name), result["language"], len(result["questions"]), "questions in", result["seconds"], "s", flush=True)
    (Path(__file__).parent / "examples.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
