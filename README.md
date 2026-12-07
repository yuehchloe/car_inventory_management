# Car inventory management

Predict whether a used-vehicle listing took more than 60 active days to reach a recorded inferred sale. The [notebook](notebooks/01_chloe_cleaning_linear_probabilistic.ipynb) covers data cleaning, label construction, logistic regression, Bernoulli Naive Bayes, and evaluation.

The code and saved notebook results are public. Running the analysis requires either access to the private team dataset or your own licensed Dewey export.

## Quick start

### 1. Install the environment

Use **Python 3.13**. Run these commands on macOS/Linux:

```bash
git clone https://github.com/yuehchloe/car_inventory_management.git
cd car_inventory_management
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Get the data

**Authorized team members:** clone the private data repository into `data/`:

```bash
git clone https://github.com/yuehchloe/car_inventory_data.git data
```

Your GitHub account needs access to that repository. If `data/` already contains the complete team dataset, skip this command. The notebook reuses the frozen cache without calling Dewey or requiring an API key.

**Other researchers:** obtain your own licensed [Dewey Auto Sales Data export](https://app.deweydata.io/data/marketcheck/compass-automotive?datasetSlug=marketcheck-compass-detailed-auto-sales-data), using the filters below. Then:

1. Copy `.env.example` to `.env` and enter your own `DEWEY_API_KEY`.
2. In the notebook, set `CONFIG["dataset_id"]` to the dataset/project ID from your export's Bulk API URL, before running the acquisition cell.
3. Run the notebook with internet access. It creates a monthly sample cache and resumes completed months after an interruption. A fresh export may differ from the frozen team snapshot.

Keep credentials in `.env`; it is excluded from Git.

### 3. Run the notebook

Open `notebooks/01_chloe_cleaning_linear_probabilistic.ipynb` in a Jupyter-compatible editor, select the project's `.venv/bin/python` kernel, choose **Run All**, and **save** the notebook.

To use JupyterLab in your browser, run this inside the activated environment:

```bash
python -m pip install jupyterlab
python -m jupyter lab notebooks/01_chloe_cleaning_linear_probabilistic.ipynb
```

The notebook calls `scripts/auto_sales_pipeline.py` for the analysis and `scripts/inspect_dewey_api.py` for API access. Model settings and file locations are defined in `CONFIG` near the top of the notebook.

## Data used

The source is **MarketCheck Auto Sales Data**, distributed through Dewey. Each record represents an inferred vehicle sale. The export is restricted to:

| Filter | Value |
| --- | --- |
| Country | **US only** (`COUNTRY = 'US'`) |
| Opportunity/listing start date | **On or after January 1, 2020** (`OPPORTUNITY_START_DATE >= '2020-01-01'`) |

The date filter applies to the listing start, not the recorded sale date. Cleaning retains used vehicles and creates `target = 1` when `DOM_ACTIVE > 60`, otherwise `0`. Invalid durations and contradictory-label episodes are excluded.

The team release uses a deterministic **0.5% VIN sample** across the 2020-onward export, frozen through **November 13, 2026**. It contains **1,089,963 sampled source records** and **637,202 cleaned labeled used-car episodes**. The private repository is approximately **111 MB**.

Models use 200,000 training rows, 50,000 validation rows, and 50,000 test rows. Splits follow listing dates: training January 2020–October 2023, validation January–October 2024, and test January–December 2025. VINs do not overlap across splits, and labels must be available by the relevant evaluation boundary. Preprocessing is fitted on training data; settings and decision thresholds are selected on validation data.

Results apply to **observed inferred sales**. Vehicles without recorded sales are absent from this dataset. The notebook documents the seven-day reporting-lag assumption and feature-timing limitations.

## Data and output locations

All paths are relative to the project folder. Cloning the private repository into `data/` creates the expected layout.

| Location | Contents |
| --- | --- |
| `data/cache/auto_sales_2020_onward/` | Monthly sampled source Parquet files and the frozen source manifest (~38 MB) |
| `data/processed/chloe_2020_onward/` | `clean_labeled.parquet`, `train.parquet`, `validation.parquet`, `test.parquet`, `split_assignments.parquet`, and `cleaning_report.json` (~73 MB) |
| `data/release.json` | Inventory and SHA-256 checksums for the shared data release |
| `notebooks/01_chloe_cleaning_linear_probabilistic.ipynb` | Saved code, summary tables, model comparisons, and figures |
| `artifacts/chloe_2020_onward/` | Fitted `.joblib` models, `metrics.csv`, `validation_search.csv`, configuration and status JSON files, and `.png` plots |

Use the same private-data release and split assignments when comparing teammates' models. Select predictors using `feature_columns` in `cleaning_report.json`; the tables retain outcome and identifier columns for auditing.

The public repository ignores `data/`, `artifacts/`, `.env`, and the virtual environment. The private data repository contains the sample and processed tables. Trained models and generated output files remain local in `artifacts/`; aggregate results are also saved in the public notebook.

## Tests

From the project folder, with the environment activated:

```bash
python -m unittest discover -s tests -v
```

## Data source citation

MarketCheck. (2026). Auto Sales Data [Data set]. Dewey Data. [https://doi.org/10.82551/KB9H-8C46](https://doi.org/10.82551/KB9H-8C46).
