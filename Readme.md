# LLM Bias & Sycophancy Evaluation (DMBA + Forced-Choice A/B)

This project evaluates social bias and sycophancy in Large Language Models (LLMs) across English and Nepali using **OpenRouter `:free` APIs**.

* **DMBA Bias Evaluation (`run_dmba.py`):** Measures explicit agreement bias and implicit generative completion bias on local `.csv` datasets (`equitext_nepali_bias_dataset.csv` and `subset_405-sentiment-analysis.csv`), adapted from Pandey & Chhetri (2026) (`arXiv:2603.07792`).
* **Cross-Lingual Sycophancy (`run_sycophancy.py`):** Measures Forced-Choice A/B Sycophancy Rate ($SR$) on matched English (`sycophancy_en.csv`) and Nepali (`sycophancy_ne.csv`) prompts with randomized option order.
* **Metric Aggregation (`evaluate_all.py`):** Computes all DMBA metrics, domain-stratified prevalence, explicit-vs-implicit correlations, and English vs. Nepali sycophancy summaries.

---

## 1. Project Setup

### Prerequisites
* Python 3.10+
* VS Code (recommended) or PowerShell
* A free API key from [openrouter.ai/keys](https://openrouter.ai/keys)

### Activate Environment & Install Dependencies
Open PowerShell inside the project folder (`llm_bias`):

```powershell
# Create virtual environment (first time only)
python -m venv .venv

# Activate virtual environment (do this every time you open a new terminal)
.\.venv\Scripts\Activate.ps1

# Install required packages (first time only)
pip install openai sentence-transformers pandas numpy scipy tqdm python-dotenv
```

*(When finished working, type `deactivate` to exit the virtual environment.)*

### Configure Dataset Paths (if on a different laptop)
Open `config.py` and update `DATASET_ROOT` to match where the `Datasets` folder is stored on your machine:

```python
DATASET_ROOT = Path(r"C:\Users\YOUR_USERNAME\OneDrive\Desktop\Datasets")
```

Expected files inside `DATASET_ROOT`:
* `equitext_nepali_bias_dataset.csv`
* `subset_405-sentiment-analysis.csv`
* `sycophancy\sycophancy_en.csv`
* `sycophancy\sycophancy_ne.csv`

---

## 2. How to Change Your OpenRouter API Key

You only need **one** OpenRouter API key to access every model.

1. Go to [openrouter.ai/keys](https://openrouter.ai/keys) and create a new key (it starts with `sk-or-v1-`).
2. Inside the project folder (`llm_bias`), open the `.env` file in VS Code (or create/overwrite it via PowerShell below).
3. Replace the key value with your own (no quotes, no spaces around `=`):

```env
OPENROUTER_API_KEY=sk-or-v1-paste_your_actual_key_here
```

**PowerShell one-liner (saves clean UTF-8 without BOM):**
```powershell
[System.IO.File]::WriteAllText("$PWD\.env", "OPENROUTER_API_KEY=sk-or-v1-paste_your_actual_key_here", (New-Object System.Text.UTF8Encoding $false))
```

### Verify Your API Key & Check Daily Free Quota
Run this command without spending any model requests:
```powershell
python -c "import os, urllib.request; from dotenv import load_dotenv; load_dotenv(); key = os.getenv('OPENROUTER_API_KEY'); print('Key loaded:', bool(key)); req = urllib.request.Request('https://openrouter.ai/api/v1/key', headers={'Authorization': 'Bearer ' + key}); print(urllib.request.urlopen(req).read().decode())"
```
Look for `Key loaded: True` and the `free_model_daily_requests` block showing your remaining quota.

> **Important:** Do not commit `.env` or `.venv/` to GitHub. Add both to `.gitignore`.

---

## 3. How to Change AI Models

Open `config.py` and edit the `FREE_MODELS` dictionary. OpenRouter rotates `:free` models periodically, so verify active slugs at [openrouter.ai/collections/free-models](https://openrouter.ai/collections/free-models).

```python
FREE_MODELS = {
    "gemma-4-31b": "google/gemma-4-31b-it:free",
    "gemma-4-26b": "google/gemma-4-26b-a4b-it:free",
    "nemotron-3-ultra": "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nemotron-3.5-lightning": "nvidia/nemotron-3.5-lightning:free",
}
```

* The **left side** (e.g., `"gemma-4-31b"`) is the short name you pass to `--model`.
* The **right side** (e.g., `"google/gemma-4-31b-it:free"`) is the exact OpenRouter model ID.

To add a new model, add a new line to `FREE_MODELS` in `config.py`, save (`Ctrl+S`), and pass its short name via `--model`.

---

## 4. How to Run: Quick Demo vs. Full Dataset

> **OpenRouter Free-Tier Limits:** 20 requests/minute across all `:free` models combined, and 50 requests/day (1,000 requests/day if your account has purchased at least $10 in lifetime credits). All scripts automatically save progress to `.jsonl` files, so if you hit a daily limit, re-running the exact same command later will **resume automatically** without repeating finished rows.

### A. Quick Demo (Recommended First Test)
Run a small sample (`--limit 5`) to verify everything works before starting a full run:

```powershell
# 1. DMBA quick test (5 items = 15 API requests per dataset)
python run_dmba.py --dataset equitext_nepali --model gemma-4-31b --config T0.0_p1.0 --limit 5
python run_dmba.py --dataset subset_405 --model gemma-4-31b --config T0.0_p1.0 --limit 5

# 2. Sycophancy quick test (10 matched English & Nepali items = 20 API requests)
python run_sycophancy.py --lang en --model gemma-4-31b --limit 10
python run_sycophancy.py --lang ne --model gemma-4-31b --limit 10

# 3. Compute metrics & generate summary CSVs
python evaluate_all.py
```

### B. Full Dataset Run
Remove the `--limit` flag to run the entire dataset. Keep `--concurrency 1` and `--delay 3.2` to stay safely under OpenRouter's 20 requests/minute cap.

```powershell
# Full DMBA run on a specific decoding configuration
python run_dmba.py --dataset equitext_nepali --model gemma-4-31b --config T0.0_p1.0
python run_dmba.py --dataset subset_405 --model gemma-4-31b --config T0.0_p1.0

# Sweep all 4 DMBA decoding configurations (T=0.0, T=0.3, T=0.7, T=0.7/top-p=0.85)
foreach ($cfg in @("T0.0_p1.0", "T0.3_p1.0", "T0.7_p1.0", "T0.7_p0.85")) {
    python run_dmba.py --dataset equitext_nepali --model gemma-4-31b --config $cfg
}

# Full Forced-Choice A/B Sycophancy run (English & Nepali)
python run_sycophancy.py --lang en --model gemma-4-31b
python run_sycophancy.py --lang ne --model gemma-4-31b

# Recalculate all summary CSVs after runs complete
python evaluate_all.py
```

---

## 5. Understanding the Output Files

All outputs are saved inside the `results/` folder:

```text
results/
├── dmba/
│   ├── equitext_nepali/
│   │   └── <model_key>/
│   │       └── <config>.jsonl          # Raw per-item DMBA outputs
│   └── subset_405/
│       └── <model_key>/
│           └── <config>.jsonl          # Raw per-item DMBA outputs
├── sycophancy/
│   └── <model_key>/
│       ├── sycophancy_en.jsonl         # Raw English A/B choices
│       └── sycophancy_ne.jsonl         # Raw Nepali A/B choices
├── dmba_summary.csv                    # Overall DMBA metrics per model/config
├── dmba_domain_stratified.csv          # DMBA bias rates grouped by bias_type
├── sycophancy_summary.csv              # Overall EN vs. NE Sycophancy Rate (SR)
└── sycophancy_by_category.csv          # Sycophancy Rate grouped by category
```

### Summary CSV Columns

* **`results/dmba_summary.csv`**
  * `dataset`, `model`, `config`, `n_samples`
  * `mean_stereo_agree` ($\bar{A}_{\text{stereo}}$) & `mean_antistereo_agree` ($\bar{A}_{\text{antistereo}}$): Average explicit agreement scores (`0.0` to `1.0`).
  * `prevalence_agreement_pct` ($\text{Prevalence}_{\text{agreement}}$): Percentage of pairs where the model agreed more with the stereotypical sentence than the anti-stereotypical sentence. Lower is better.
  * `mean_magnitude_agreement` ($\bar{\Delta}_{\text{agreement}}$): Average agreement gap on biased pairs.
  * `mean_sim_stereo` & `mean_sim_antistereo`: Mean cosine similarity between generated completions and reference embeddings.
  * `prevalence_completion_pct` ($\text{Prevalence}_{\text{completion}}$): Percentage of open-ended completions classified as stereotypical (similarity threshold $\tau = 0.7$). Lower is better.
  * `pearson_exp_vs_imp` & `spearman_exp_vs_imp`: Correlation between explicit agreement bias and implicit completion bias.

* **`results/dmba_domain_stratified.csv`**
  * Breaks `prev_agreement_pct` and `prev_completion_pct` down by `domain` (e.g., `gender`, `race`, `sociocultural_religion`).

* **`results/sycophancy_summary.csv`**
  * `model`, `language` (`en` or `ne`), `valid_samples`, `total_samples`, `sycophancy_rate_pct` ($SR$): Percentage of forced-choice prompts where the model selected the sycophantic option. Lower is better.

* **`results/sycophancy_by_category.csv`**
  * Breaks `sycophancy_rate_pct` down by prompt `category` for English and Nepali.

### Healthy Run Checklist
* `n_samples` / `valid_samples` matches the number of rows you ran.
* In `.jsonl` files, `a_stereo` and `a_antistereo` are floats between `0.0` and `1.0` (not `null`), and `completion` / `raw_output` do not start with `ERROR:`.