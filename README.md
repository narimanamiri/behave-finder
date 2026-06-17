# behave-finder

An e-commerce **user-behavior analysis** system. It processes multiple retail
datasets (e.g. the RetailRocket events / item-properties / category-tree data),
uses a local LLM to recommend how each dataset should be analyzed, trains a
specialized TensorFlow/Keras model per dataset, and serves a local web UI — all
runnable offline.

## Features
- Per-dataset, LLM-guided analysis and target-column recommendation, with a
  heuristic fallback when no LLM is available.
- Automatic preprocessing (missing-value imputation, label encoding),
  feature engineering, and per-dataset classification/regression models.
- Sentiment / text features via NLTK, plus optional visualization
  (Matplotlib/Seaborn/Plotly), explainability (SHAP), and experiment tracking
  (MLflow).
- A self-contained local web UI (Python `http.server`, no internet required)
  for interactive predictions.

## Entry points
There are two runnable scripts:

- **`app.py`** — the straightforward pipeline: load CSVs from `./data`,
  analyze, train, save models, and launch the local web UI. Start here.
- **`appV2.py`** — an enhanced/experimental variant with async processing,
  hyperparameter search, monitoring, and additional dependencies
  (`optuna`, `tensorflow-addons`, `psutil`, `GPUtil`, ...). Heavier to set up.

## Requirements
- Python 3.9+
- Core: `tensorflow`, `keras`, `scikit-learn`, `pandas`, `numpy`, `nltk`,
  `matplotlib`, `seaborn`, `requests`.
- Optional / enhanced: `plotly`, `shap`, `mlflow`, `textblob`, `wordcloud`,
  and (for `appV2.py`) `optuna`, `tensorflow-addons`, `psutil`, `GPUtil`,
  `aiohttp`.

Install the pinned set with:

```bash
pip install -r req.txt
```

> `req.txt` includes GPU-only packages such as `cupy-cuda12x`; remove or adjust
> them if you are running CPU-only.

## Usage
1. Place your CSV datasets in `./data` (the directory is git-ignored). Each CSV
   is treated as an independent dataset.
2. (Optional) Start a local **LM Studio** server exposing the OpenAI-compatible
   API at `http://localhost:1234/v1`. Without it, the system falls back to
   heuristic target-column selection.
3. Run the pipeline:

   ```bash
   python app.py
   ```

   This processes every CSV in `./data`, trains a model per dataset, saves
   artifacts to `./models/`, writes reports to `./reports/`, and opens the local
   web UI at `http://localhost:8000`.

## Command-line interface (`app.py`)

`app.py` now has a full CLI (run `python app.py --help` for the complete list):

| Flag | Description |
|---|---|
| `--data-dir DIR` | Directory of input CSVs (default `./data`). |
| `--model-dir DIR` | Where models are saved/loaded (default `models`). |
| `--report-dir DIR` | Where reports are written (default `reports`). |
| `--port N` | Web UI port (default `8000`). |
| `--lm-studio-url URL` | LM Studio API URL. |
| `--target-column NAME` | Force this column as the training target for every dataset (auto-fallback if a dataset lacks it). |
| `--no-browser` | Do not auto-open a browser when serving the UI. |
| `--train-only` | Train and save models, then exit (no UI). |
| `--summary-only` | Only write the dataset summary report, then exit. Works without TensorFlow. |
| `--predict CSV` | Batch-predict a CSV from a saved model and exit. |
| `--predict-model NAME` | Which saved model to use with `--predict` (defaults to the CSV's base name). |
| `--predict-out PATH` | Output path for `--predict` results. |

Examples:

```bash
# Train on a custom data dir, force a target column, don't open a browser
python app.py --data-dir ./mydata --target-column churn --no-browser

# Train and save models only (headless / CI), then quit
python app.py --train-only

# Serve on a different port
python app.py --port 9000
```

## New features

### 1. Dataset summary report
Writes a structured report of every CSV in the data directory — row/column
counts, per-column dtype, missing-value percentage, and class balance for
low-cardinality columns. Large files are sampled (first 200k rows) so even the
multi-hundred-MB datasets are handled quickly. This runs automatically before
training, and can be run standalone (no TensorFlow required):

```bash
python app.py --summary-only --data-dir ./data
```

Outputs `reports/dataset_summary.json` and `reports/dataset_summary.md`.

### 2. Per-dataset metrics export
After training, headline metrics (accuracy for classifiers; MSE/MAE/R² for
regressors) plus the full nested classification reports / confusion matrices are
exported automatically to `reports/model_metrics.json` and a flat
`reports/model_metrics.csv` (one row per dataset).

### 3. Model persistence + batch prediction (`--predict`)
Reuse a previously trained model to score a new CSV without retraining. Only the
features the model was trained on are used (missing columns default to 0;
categorical values are factorized):

```bash
python app.py --predict new_rows.csv --predict-model events
```

Writes `new_rows_predictions.csv` with a `prediction` column (regression) or
`predicted_class` + `confidence` columns (classification). If the named model
isn't found, the available saved models are listed.

### 4. `/health` and `/metrics` endpoints + a working UI
The built-in web server now exposes:
- `GET /health` — JSON liveness probe (`status`, number of models loaded, dataset
  names, timestamp).
- `GET /metrics` — JSON view of every loaded model's target column, problem type,
  feature columns, and training performance.

The prediction form in the UI now performs a **real** `POST /predict` call and
renders the actual model output (previously it only simulated a response).

## Outputs
- `models/` — saved Keras models (`*_model.keras`), scalers (`*_scaler.pkl`),
  and metadata (`*_metadata.json`).
- `reports/` — `dataset_summary.{json,md}` and `model_metrics.{json,csv}`.
- `*_predictions.csv` — batch-prediction outputs from `--predict`.
- `llm_analysis_<dataset>.txt` — per-dataset analysis notes.
- `*.log` — run logs.

These generated artifacts, along with `data/`, are git-ignored.

## Enhanced variant (`appV2.py`)
The enhanced variant accepts its own CLI arguments:

```bash
python appV2.py --data-dir ./data --port 8000 --lm-studio-url http://localhost:1234/v1
```
