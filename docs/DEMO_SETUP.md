# Running the demo on another Windows laptop (no GPU, no Kaggle account)

You need: the repository, the file `QuestionForge_demo_models.zip` (about 3.2 GB, sent separately), Python 3.11, and about 8 GB of free RAM.

1. **Get the code**
   ```powershell
   git clone https://github.com/JovaniBouKhalil/Top-Q.git
   cd Top-Q
   ```
   The small trained files (LoRA adapters, 11 MB, and the checker, 16 MB) are already in `artifacts/`.

2. **Add the two base models.** Unzip `QuestionForge_demo_models.zip` **into the `Top-Q` folder**. Afterwards these folders must exist:
   ```
   Top-Q/artifacts/t5gemma2_text_only/model.weights.h5        (2.1 GB)
   Top-Q/artifacts/xlm_roberta_base_multi/model.weights.h5    (1.1 GB)
   ```
   With them, nothing is downloaded and no Kaggle token is needed.

3. **Install** (once, about 5 minutes)
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

4. **Run**
   ```powershell
   streamlit run app.py
   ```
   The browser opens at http://localhost:8501. The first start loads both models (about 1–2 minutes); the page shows "Loading…" until they are ready.

5. **Before the presentation:** start it once the day before, and on the day start it **5 minutes before your turn** so the models are already loaded. Then:
   * choose an example chapter in the sidebar (English, French or Arabic) or paste / upload a chapter (PDF, Word, text);
   * click **Make my revision questions**: about 10–20 s for 6 questions;
   * show the **Flash cards** (click "Show answer"), then **Why these questions?** (what the filter rejected and why), then **Export**.

Keep **Best quality** off during the demo (it takes about a minute).

**If something fails**
* `No generator adapter found`: you are not in the `Top-Q` folder.
* An error about `config.json` or Kaggle: step 2 is missing; check the two folders above.
* Very slow: close other programs; the demo uses the CPU only.
