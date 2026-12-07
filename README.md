# Car inventory management

Predict whether a used-vehicle listing took more than 60 active days to reach a recorded inferred sale. Start with [the executed notebook](notebooks/01_chloe_cleaning_linear_probabilistic.ipynb), which contains the workflow, cleaning summaries, model comparisons, and plots.

The notebook is the main entry point. It calls two helper modules:

```text
notebooks/01_chloe_cleaning_linear_probabilistic.ipynb
scripts/auto_sales_pipeline.py  # acquisition, cleaning, labels, splits, models
scripts/inspect_dewey_api.py    # authentication and shared API access
tests/test_auto_sales_pipeline.py # checks using synthetic data
requirements.txt
.env.example
```

## Set up and run

Use **Python 3.13**. From the cloned repository folder on macOS/Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

For a fresh download, edit `.env` and add your own authorized Dewey API key:

```text
DEWEY_API_KEY=your_key
```

Open `notebooks/01_chloe_cleaning_linear_probabilistic.ipynb` in a Jupyter-compatible editor. Select the project's `.venv/bin/python` kernel, choose **Run All**, and **save the notebook** when execution finishes. The saved notebook includes its tables and figures, so teammates can review the results on GitHub without executing it.

If you need a browser-based editor, install and launch
[JupyterLab](https://jupyterlab.readthedocs.io/en/stable/getting_started/installation.html)
inside the activated environment:

```bash
python -m pip install jupyterlab
python -m jupyter lab notebooks/01_chloe_cleaning_linear_probabilistic.ipynb
```

With a complete frozen source cache already copied into `data/cache/`, the notebook can rerun offline without an API key. The first remote run requires internet access; DuckDB also downloads its `httpfs` extension if needed. Acquisition resumes completed months after an interruption.

To check the implementation:

```bash
python -m unittest discover -s tests -v
```

## Data source and local data

The source is **MarketCheck Compass Detailed Auto Sales Data**, accessed through [Dewey](https://app.deweydata.io/data/marketcheck/compass-automotive?datasetSlug=marketcheck-compass-detailed-auto-sales-data). The saved export applies `COUNTRY = US` and `OPPORTUNITY_START_DATE >= 2020-01-01`. It contains both new and used vehicles; cleaning retains used vehicles. Each row is an inferred sale event.

The dataset ID is configured in `scripts/inspect_dewey_api.py`. For a different authorized export, update `dataset_id` in the notebook's `CONFIG` before the acquisition cell. API files are partitioned by `STATUS_CHANGE_DATE` (recorded sale/status-change date); `OPPORTUNITY_START_DATE` defines the listing cohort.

The original export is about **18.53 GB across 2,509 daily files**. The workflow uses a fixed, label-independent **1-in-200 VIN sample (0.5%)** across the 2020-onward export. It queries selected Parquet columns remotely and stores monthly sample files. Sampling reduces local storage and training size; remote queries can still transfer substantial data.

The current frozen snapshot ends **November 13, 2026**, spans **83 months**, and contains **1,089,963 sampled records**. After restricting to used vehicles, requiring mature labels, resolving contradictions, and deduplicating listing episodes, it contains **637,202 cleaned labeled episodes**.

All paths below are relative to the repository root:

| Data | Local location | Contents |
| --- | --- | --- |
| Frozen source sample (~38 MB) | `data/cache/auto_sales_2020_onward/` | Monthly `sample_YYYY-MM.parquet` files and `manifest.json` with the sampling rule, source file names, snapshot date, and checksums |
| Cleaned labeled data | `data/processed/chloe_2020_onward/clean_labeled.parquet` | Cleaned episodes, label, candidate predictors, and outcome fields retained for auditing |
| Shared split assignments | `data/processed/chloe_2020_onward/split_assignments.parquet` | Episode IDs, VINs, dates, labels, and assigned prediction periods before modeling caps |
| Modeling tables | `data/processed/chloe_2020_onward/train.parquet`, `validation.parquet`, `test.parquet` | 200,000 training rows and 50,000 rows each for validation and test |
| Cleaning report | `data/processed/chloe_2020_onward/cleaning_report.json` | Removal counts, class rates, split sizes, feature whitelist, timing assumptions, and file checksums |

The processed Parquet files occupy about **73 MB** in total. The source API
inspection report, if present, is in `data/metadata/auto_sales_api_report.json`.
Any earlier files under `data/releases/` are exploratory extracts and are not
inputs to the current notebook.

The licensed data and models are **not included on GitHub**. Authorized
teammates should copy the frozen `data/cache/auto_sales_2020_onward/` and
`data/processed/chloe_2020_onward/` folders from the team's restricted storage
into those same local paths. This gives everyone the same snapshot and splits.
An independent fresh download may reflect later source updates. Use new cache
and output directory names if changing the sampling settings or snapshot.

## Labels, features, and evaluation

The label is `target = 1` when `DOM_ACTIVE > 60`, otherwise `0`. Missing, negative, or noninteger durations are excluded. Episodes are identified by VIN, website, and opportunity-start date. Contradictory-label episodes are excluded; consistent duplicates retain the earliest inferred sale.

Default prediction periods:

| Split | Opportunity-start dates | Label availability |
| --- | --- | --- |
| Training | January 2020–October 2023 | Before January 2024 |
| Validation | January–October 2024 | Before January 2025 |
| Test | January–December 2025 | By the frozen snapshot date |

A seven-day reporting lag is an explicit assumption, and only mature listings are retained. Temporal gaps and label-availability checks are applied together. VINs are restricted to their earliest eligible split, preventing VIN overlap. Modeling caps are selected independently of labels.

The notebook fits **logistic regression** and **Bernoulli Naive Bayes**, along with dummy benchmarks. Preprocessing is fitted on training data only. Hyperparameters are selected by validation average precision (AP), and decision thresholds by validation F1. The held-out test is evaluated after those choices. AP is not trapezoidal precision–recall area.

Always load predictors using the saved whitelist: the modeling tables also retain outcome and identifier fields for auditing.

```python
import json
from pathlib import Path
import duckdb

processed = Path("data/processed/chloe_2020_onward")
report = json.loads((processed / "cleaning_report.json").read_text())
with duckdb.connect() as con:
    train = con.read_parquet(str(processed / "train.parquet")).df()
X_train = train[report["feature_columns"]]
y_train = train["target"]
```

Sales are inferred events. These results describe aging **among observed inferred sales**. Vehicles without recorded sales are absent, and excluding recent listings does not correct that selection bias. Confirm the timing and meaning of `FIRST_LISTED_PRICE` and `DOM_ACTIVE` with the provider dictionary. Final prices, final-record mileage, modeled market prices, and outcome dates are omitted from predictors. Dealer history, local supply, and the proposed price-to-market benchmark remain future feature work.

## Outputs and where to find them

| Output | Local location |
| --- | --- |
| Saved code cells, tables, and plots | `notebooks/01_chloe_cleaning_linear_probabilistic.ipynb` |
| Fitted models with preprocessing | `artifacts/chloe_2020_onward/logistic_regression.joblib`, `bernoulli_naive_bayes.joblib` |
| Fitted dummy benchmarks | `artifacts/chloe_2020_onward/dummy_most_frequent.joblib`, `dummy_prior.joblib` |
| Validation/test comparison | `artifacts/chloe_2020_onward/metrics.csv` |
| Hyperparameter search | `artifacts/chloe_2020_onward/validation_search.csv` |
| Configuration, feature list, and thresholds | `artifacts/chloe_2020_onward/run_config.json` |
| Completion status and source scope | `artifacts/chloe_2020_onward/run_status.json` |
| Precision–recall plot | `artifacts/chloe_2020_onward/precision_recall.png` |
| Confusion matrices | `artifacts/chloe_2020_onward/confusion_matrices.png` |
| Logistic coefficient plot | `artifacts/chloe_2020_onward/logistic_coefficients.png` |

The latest saved test results are:

| Model | Average precision | F1 |
| --- | ---: | ---: |
| Logistic regression | 0.3247 | 0.4202 |
| Bernoulli Naive Bayes | 0.3048 | 0.4083 |
| Prior-probability dummy | 0.2287 | 0.3723 |

The authoritative values for a run are in its `metrics.csv` and executed notebook. Reuse the same processed data and split assignments for teammates' tree and kNN comparisons.

`.gitignore` excludes `.env`, `data/`, `artifacts/`, `.venv/`, caches, and the local course writeups. `.env.example`, notebook aggregate outputs, source code, tests, dependency requirements, and this README are intended for GitHub.
