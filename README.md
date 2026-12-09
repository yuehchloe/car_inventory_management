# Car inventory management

Predict whether a used-vehicle listing took more than 60 active days to reach a recorded inferred sale.

- [`notebooks/01_data_preparation.ipynb`](notebooks/01_data_preparation.ipynb): data sample, cleaning, label, market and dealer features, time-based split.
- [`notebooks/02_models.ipynb`](notebooks/02_models.ipynb): baselines (majority class, price-to-market rule), logistic regression, Bernoulli Naive Bayes, kNN, random forest, LightGBM, target-encoding comparison, market-feature ablation, success-criteria check and figures.

The SQL for each data step is in `scripts/auto_sales_pipeline.py` (one function per step). The notebooks call these steps and show the results.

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
2. In `settings()` in `scripts/auto_sales_pipeline.py`, set `dataset_id` (Auto Sales) and `inventory_dataset_id` (Auto Inventory) to the IDs from your export's Bulk API URLs (the last part of the URL).
3. Run notebook 01 with internet access. It creates a monthly sample cache and resumes completed months after an interruption. A fresh export may differ from the frozen team snapshot.

Keep credentials in `.env`; it is excluded from Git.

### 3. Build the market features (once, in the terminal)

The market and dealer features need the **full** Auto Sales export, not only the 0.5% sample (with the sample, most "same state + same model in the last 3 months" groups have 0-2 cars). This step needs the API key in `.env` and reads about 18.5 GB (only 10 columns), so the first run takes a while. Finished months are cached in `data/cache/auto_sales_market/` and reused.

```bash
python scripts/auto_sales_pipeline.py market
```

Optional check of the supply feature against one day of the Auto Inventory export (about 470 MB):

```bash
python scripts/auto_sales_pipeline.py inventory-check --day 2024-06-12
```

### 4. Run the notebooks

Open the notebooks in a Jupyter-compatible editor, select the project's `.venv/bin/python` kernel, choose **Run All**, and **save**. Run `01_data_preparation.ipynb` first, then `02_models.ipynb`.

To use JupyterLab in your browser, run this inside the activated environment:

```bash
python -m pip install jupyterlab
python -m jupyter lab notebooks/
```

Settings (dates, sample size, lag, file locations) are in `settings()` in `scripts/auto_sales_pipeline.py` and are shown at the top of notebook 01.

## Data used

The source is **MarketCheck Auto Sales Data**, distributed through Dewey. Each record represents an inferred vehicle sale. The export is restricted to:

| Filter | Value |
| --- | --- |
| Country | **US only** (`COUNTRY = 'US'`) |
| Opportunity/listing start date | **On or after January 1, 2020** (`OPPORTUNITY_START_DATE >= '2020-01-01'`) |

The date filter applies to the listing start, not the recorded sale date. Cleaning retains used vehicles and creates `target = 1` when `DOM_ACTIVE > 60`, otherwise `0`. Invalid durations and contradictory-label episodes are excluded.

Column meanings come from the provider's data dictionary (`MC_Compass_Academic_Data_Feed_Dictionary_Support.xlsx`): `FIRST_LISTED_PRICE` is the first listed price (used), `PRICE` is the last listed price before the car left the market (not used, it would leak the outcome), `WEBSITE_ID` is one dealer location (used only to build dealer history), and sale records arrive about 8 days after the sale (our reporting lag).

The team release uses a deterministic **0.5% VIN sample** across the 2020-onward export, frozen through **November 13, 2026**. It contains **1,089,963 sampled source records**. The number of cleaned labeled episodes is in `cleaning_report.json` (about 637,000; it changes a little with the 8-day lag).

The market features use all VINs (not the sample) from the same export and the same end date, but only the sample rows get features. See notebook 01, Step 2, for the definitions.

Models use up to 200,000 training rows, 50,000 validation rows, and 50,000 test rows. Splits follow listing dates: training January 2020–October 2023, validation January–October 2024, and test January–December 2025. A label counts as available on listing date + 61 days + 8-day lag (by day 61 we know if the car is still unsold), and it must be available before the next period starts. VINs do not overlap across splits. Preprocessing is inside each scikit-learn `Pipeline`, so it is fitted on training data only; settings and decision thresholds are selected on validation data (the price-to-market rule threshold is chosen on training data, as in our proposal).

Results apply to **observed inferred sales**. Vehicles without recorded sales are absent from this dataset. Notebook 01 documents the reporting lag and the feature-timing limits.

## Data and output locations

All paths are relative to the project folder. Cloning the private repository into `data/` creates the expected layout.

| Location | Contents |
| --- | --- |
| `data/metadata/` | API inspection reports (`python scripts/inspect_dewey_api.py --schema`) |
| `data/cache/auto_sales_2020_onward/` | Monthly sampled source Parquet files and the frozen source manifest (~38 MB) |
| `data/cache/auto_sales_market/` | Monthly files with 10 columns of the full export, used only for market features. **Large; keep it local, do not push it to GitHub.** |
| `data/processed/chloe_2020_onward/` | `clean_labeled.parquet`, `market_features.parquet`, `train.parquet`, `validation.parquet`, `test.parquet`, `split_assignments.parquet`, `cleaning_report.json`, `market_features_report.json`, and `inventory_supply_check.csv` if the check was run |
| `data/release.json` | Inventory and SHA-256 checksums for the shared data release |
| `notebooks/01_data_preparation.ipynb` | Data steps with checks and the days-on-market histogram |
| `notebooks/02_models.ipynb` | All models, comparison table, success criteria and figures |
| `artifacts/chloe_2020_onward/` | `metrics_all_models.csv`, `validation_search.csv`, `ablation_market_features.csv`, `final_model.joblib`, status JSON, and `.png` figures |

Use the same private-data release and split assignments when comparing teammates' models. Select predictors with `FEATURES` in `scripts/auto_sales_pipeline.py` (also `feature_columns` in `cleaning_report.json`); the tables keep outcome and identifier columns for auditing.

Teammates who only clone the private data repository do not need the large market cache: `market_features.parquet` in `data/processed/` is enough to run both notebooks.

The public repository ignores `data/`, `artifacts/`, `.env`, and the virtual environment. The private data repository contains the sample and processed tables. Trained models and generated output files remain local in `artifacts/`; aggregate results are also saved in the public notebook.

## Tests

From the project folder, with the environment activated:

```bash
python -m unittest discover -s tests -v
```

## Code notes

- Model code (notebook 02) follows the scikit-learn style from the SI 670 labs: a `Pipeline` with a `ColumnTransformer`, a `for` loop over hyperparameters scored on the validation set, and `predict_proba`.
- Data steps use DuckDB SQL, so the multi-GB export never has to fit in pandas.
- LightGBM is the boosting library named in our proposal.

## Data source citation

MarketCheck. (2026). Auto Sales Data [Data set]. Dewey Data. [https://doi.org/10.82551/KB9H-8C46](https://doi.org/10.82551/KB9H-8C46).
