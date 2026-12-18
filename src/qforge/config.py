"""Central configuration for QuestionForge (Keras version).

Every script and the notebook import these values so that all experiments
share the same seed, sequence lengths and file locations (reproducibility).
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"            # downloaded parquet files (not committed)
DATA_PROC = ROOT / "data" / "processed"     # our train/val/test JSONL splits (committed, small)
ARTIFACTS = ROOT / "artifacts"              # LoRA adapters + small classifier weights
RESULTS = ROOT / "results"                  # metric tables (CSV / JSON)
FIGURES = ROOT / "figures"                  # plots used in the slides

SEED = 42

# ----------------------------------------------------------------------------
# Datasets (all downloaded from the Hugging Face Hub as parquet files)
# ----------------------------------------------------------------------------
HF = "https://huggingface.co/datasets"
DATASETS = {
    # language: list of (local file name, download URL)
    "en": {
        "name": "SQuAD v1.1 (rajpurkar/squad)",
        "url": "https://huggingface.co/datasets/rajpurkar/squad",
        "license": "CC BY-SA 4.0",
        "files": [
            ("squad_train.parquet", f"{HF}/rajpurkar/squad/resolve/main/plain_text/train-00000-of-00001.parquet"),
            ("squad_validation.parquet", f"{HF}/rajpurkar/squad/resolve/main/plain_text/validation-00000-of-00001.parquet"),
        ],
    },
    "fr": {
        "name": "PIAF v1.1 (AgentPublic/piaf)",
        "url": "https://huggingface.co/datasets/AgentPublic/piaf",
        "license": "MIT",
        "files": [
            ("piaf_train.parquet", f"{HF}/AgentPublic/piaf/resolve/main/plain_text/train-00000-of-00001.parquet"),
        ],
    },
    "ar": {
        "name": "ARCD (hsseinmz/arcd)",
        "url": "https://huggingface.co/datasets/hsseinmz/arcd",
        "license": "MIT",
        "files": [
            ("arcd_train.parquet", f"{HF}/hsseinmz/arcd/resolve/main/plain_text/train-00000-of-00001.parquet"),
            ("arcd_validation.parquet", f"{HF}/hsseinmz/arcd/resolve/main/plain_text/validation-00000-of-00001.parquet"),
        ],
    },
}
LANGS = ["en", "fr", "ar"]

# Maximum number of *training* examples kept per language.  SQuAD alone has
# 87k questions; we keep a representative subset so that every language has a
# comparable weight and one LoRA epoch fits in ~10 minutes on a free Colab T4.
MAX_TRAIN_PER_LANG = 2500
MAX_EVAL_PER_LANG = 300          # validation and test (sentence groups) per language
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)  # train / validation / test, split by ARTICLE title

# Context window given to the generator: the highlighted answer sentence plus
# neighbouring sentences until this many characters are reached.
CONTEXT_CHARS = 900

# ----------------------------------------------------------------------------
# Generator (T5Gemma 2, KerasHub) -- see generator.py
# ----------------------------------------------------------------------------
GEN_PRESET = "t5gemma2_270m_270m"
GEN_ENC_LEN = 320      # covers > 95 % of inputs (see notebook EDA)
GEN_DEC_LEN = 64       # "question ... <sep> answer ..." targets are short
GEN_BATCH = 8
GEN_LR = 2e-4
GEN_EPOCHS = 1
LORA_RANK = 8

# ----------------------------------------------------------------------------
# Answerability checker (XLM-RoBERTa base, KerasHub) -- see answerability.py
# ----------------------------------------------------------------------------
CLS_PRESET = "xlm_roberta_base_multi"
CLS_SEQ_LEN = 256
CLS_BATCH = 16
CLS_LR = 1e-3          # peak LR for LoRA (with warmup + cosine decay); 2e-5 and 2e-4 did not learn
CLS_EPOCHS = 3

# Special markers used in the generator input / output
HL = "<hl>"            # surrounds the answer-bearing sentence
SEP = " <sep> "        # separates the generated question from its answer
