"""Collect the files for Hugging Face into two folders next to the project.

    python web/deploy/build_space.py

../QuestionForge_space    the website: upload to a Docker Space
../QuestionForge_models   the two base models: upload to a PRIVATE model repository
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "web"))
from engine import ADAPTER, READER  # noqa: E402  (the versions the website loads)

DEPLOY = ROOT / "web" / "deploy"
SPACE, MODELS = ROOT.parent / "QuestionForge_space", ROOT.parent / "QuestionForge_models"
SKIP = shutil.ignore_patterns("__pycache__", "deploy", "*.pyc")


def main():
    """Rebuild both folders. They only hold copies, so they are emptied first."""
    for d in (SPACE, MODELS):
        if d.exists():
            assert (d / ".made_by_build_space").exists(), f"{d} was not made by this script"
            shutil.rmtree(d)
        d.mkdir()
        (d / ".made_by_build_space").touch()
    # the website: code, small trained files, setup files (nothing else from the project)
    shutil.copytree(ROOT / "web", SPACE / "web", ignore=SKIP)
    shutil.copytree(ROOT / "src" / "qforge", SPACE / "src" / "qforge", ignore=SKIP)
    for f in [f"generator/{ADAPTER}.lora.h5", "generator/FORMAT", "answerability/xlmr_v2_trainable.npz",
              f"answer_check/{READER}"]:
        (SPACE / "artifacts" / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "artifacts" / f, SPACE / "artifacts" / f)
    shutil.copy2(DEPLOY / "SPACE_README.md", SPACE / "README.md")
    for f in ["Dockerfile", "requirements.txt", "NOTICE.txt"]:
        shutil.copy2(DEPLOY / f, SPACE / f)
    # the base models
    for m in ["t5gemma2_text_only", "xlm_roberta_base_multi"]:
        shutil.copytree(ROOT / "artifacts" / m, MODELS / m)
    shutil.copy2(DEPLOY / "NOTICE.txt", MODELS / "NOTICE.txt")
    for d in (SPACE, MODELS):
        files = [p for p in d.rglob("*") if p.is_file()]
        print(d, len(files), "files", round(sum(p.stat().st_size for p in files) / 1e6), "MB")


if __name__ == "__main__":
    main()
