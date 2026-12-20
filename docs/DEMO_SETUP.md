# Running the demo on another Windows laptop (from zero)

No GPU, no Kaggle account and no GitHub account are needed. You need about **10 GB of free disk**,
**8 GB of RAM** (16 GB is better), and the file **`QuestionForge_demo_models.zip`** (3.3 GB, sent separately:
USB stick or Google Drive). Internet is needed only for steps 1–4.

## 1. Install Python 3.11
1. Download **Python 3.11** (Windows installer, 64-bit) from <https://www.python.org/downloads/windows/>
   (any 3.11.x; 3.10 and 3.12 also work, 3.13 does not).
2. Run it and **tick "Add python.exe to PATH"** at the bottom of the first screen, then *Install Now*.
3. Check: open **PowerShell** (Start menu → type `powershell`) and run `py -3.11 --version`. It must print `Python 3.11.x`.

## 2. Get the code
Either:
* **Without Git:** open <https://github.com/JovaniBouKhalil/Top-Q> → green **Code** button → **Download ZIP**.
  Extract it to the Desktop and rename the folder `Top-Q-main` to `Top-Q`.
* **With Git** (easier to update later): `git clone https://github.com/JovaniBouKhalil/Top-Q.git` on the Desktop.

The small trained files (LoRA adapters, checker and answer reader, about 45 MB) are already inside.

## 3. Add the two base models
Right-click `QuestionForge_demo_models.zip` → **Extract All…** → as destination choose the **`Top-Q` folder itself**
(for example `C:\Users\<you>\Desktop\Top-Q`), and **remove** the extra folder name Windows adds at the end.
Afterwards these two files must exist:
```
Top-Q\artifacts\t5gemma2_text_only\model.weights.h5        (2.1 GB)
Top-Q\artifacts\xlm_roberta_base_multi\model.weights.h5    (1.1 GB)
```
If you see `Top-Q\QuestionForge_demo_models\artifacts\...` instead, move that `artifacts` folder's two sub-folders into `Top-Q\artifacts\`.

## 4. Install the libraries (once, 5–10 minutes)
In PowerShell:
```powershell
cd $HOME\Desktop\Top-Q
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If `activate` is refused ("running scripts is disabled"), run once
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and answer `Y`, then activate again.

## 5. Run
```powershell
cd $HOME\Desktop\Top-Q
.venv\Scripts\activate
streamlit run app.py
```
* If Streamlit asks for an **email**, just press **Enter**.
* If Windows Firewall asks, click **Allow** (it only serves the page on this laptop).
* The browser opens at <http://localhost:8501> after a few seconds. The models are **not** loaded yet: in the
  left sidebar, click **Load models now** and wait 1–2 minutes until it says **Models ready**.
  Keep the PowerShell window open; closing it stops the app.

## 6. During the presentation
* Start it **5 minutes before your turn** and click **Load models now** in the sidebar (wait for **Models ready**).
  If you forget, the first click on *Generate revision questions* loads them instead (1–2 min).
* The NLP chapter example is already loaded: click **Generate revision questions** (about 10–30 s).
* Point at the **five steps** at the top (language → sentences → T5Gemma 2 → answerability → answer check)
  and at the results row (sentences read → candidates checked → questions kept).
* Click **Show answer** under a question: the answer, the sentence it comes from, and the checks.
* Open **Quality review** (every candidate and why it was kept or removed), then **Export** (printable sheets).
* To show the language detection, choose the French or Arabic example, or upload a PDF / Word chapter.
* Keep **Generate extra candidates** off (it takes about a minute).

## Updating to the latest version
* With Git: `git pull` in the `Top-Q` folder.
* Without Git: download the ZIP again and copy the new files over the old ones (keep `artifacts\` and `.venv\`).

## If something fails
* `No generator adapter found`: PowerShell is not in the `Top-Q` folder (`cd $HOME\Desktop\Top-Q`).
* An error mentioning `config.json`, `kaggle` or `403`: step 3 is missing; check the two files above.
* `py` is not recognised: Python was installed without the launcher; reinstall and tick "Add python.exe to PATH".
* Very slow or the laptop freezes: close Chrome tabs and other programs; it runs on the CPU only.
