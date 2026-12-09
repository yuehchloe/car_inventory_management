# Car Inventory Management (SI 670 final project)

Team Human Stupidity: Chloe Yueh, Min-Yi Chen, Xin Jie Zhuo

We try to predict, at the time a used car is listed, if it will stay on the market for more than 60 days. We use the MarketCheck Auto Sales Data from Dewey.

## Files

- `notebooks/01_data_preparation.ipynb`: sample, cleaning, label, market and dealer features, time split
- `notebooks/02_models.ipynb`: baselines (majority class, price-to-market rule), logistic regression, Bernoulli Naive Bayes, kNN, random forest, LightGBM, target encoding test, ablation of the market features, success criteria and figures
- `scripts/auto_sales_pipeline.py`: the SQL (DuckDB) for each data step, one function per step. The notebooks call these functions.
- `scripts/inspect_dewey_api.py`: looks at the Dewey API (file list, schema)
- `tests/`: small tests with fake data

Our code and notebooks are public, but the data is not (Dewey license). To run everything you need access to our private data repo, or your own Dewey export.

## How to run

### 1. Set up Python

We used Python 3.13. On Mac/Linux:

```bash
git clone https://github.com/yuehchloe/car_inventory_management.git
cd car_inventory_management
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Get the data

**Our team:** clone the private data repo into `data/`:

```bash
git clone https://github.com/yuehchloe/car_inventory_data.git data
```

Your GitHub account needs access to it. With this data, the notebooks use the saved files and don't call Dewey, so you don't need an API key.

**Other people:** get your own [Dewey Auto Sales Data export](https://app.deweydata.io/data/marketcheck/compass-automotive?datasetSlug=marketcheck-compass-detailed-auto-sales-data) with the filters in "About the data" below. Then:

1. Copy `.env.example` to `.env` and put your own `DEWEY_API_KEY` in it.
2. In `settings()` in `scripts/auto_sales_pipeline.py`, set `dataset_id` (Auto Sales) and `inventory_dataset_id` (Auto Inventory) to the IDs of your export (the last part of the Bulk API URL).
3. Run notebook 01 with internet. It downloads the sample month by month and can continue if it stops. A new export may be a bit different from our data.

Don't put your key anywhere except `.env` (it is in `.gitignore`).

### 3. Build the market features (once, in the terminal)

The market and dealer features need the **full** Auto Sales export, not only our 0.5% sample. With only the sample, most "same state + same model in the last 3 months" groups have 0 to 2 cars. This step needs the API key (with "downloader" access to the Dewey project). The export is 18.5 GB, but only 12 columns are read (including `TRIM` and `PSEUDO_VIN` to compare the same trim), so the download is about 3.7 GB and took about 6 minutes, and building the features about 7 minutes. If the cache was made with other columns, all months are downloaded again. Finished months are saved in `data/cache/auto_sales_market/` and reused.

```bash
python scripts/auto_sales_pipeline.py market
```

Optional: check our supply feature against one day of the Auto Inventory export (about 470 MB):

```bash
python scripts/auto_sales_pipeline.py inventory-check --day 2024-06-12
```

If you only cloned our data repo, you can skip this step. `market_features.parquet` in `data/processed/` is enough to run both notebooks.

### 4. Run the notebooks

Run `01_data_preparation.ipynb` first, then `02_models.ipynb`. In VS Code or Jupyter, pick the `.venv/bin/python` kernel, click **Run All**, then save.

Notebook 01 only **reads and checks** the processed files by default: they must match the settings in `settings()` and the checksums in `cleaning_report.json`. It does not rewrite anything in `data/`. If you change a setting (dates, price bounds, ...), remake the files once, offline (a few seconds, `market_features.parquet` is not touched):

```bash
python scripts/auto_sales_pipeline.py status    # are the processed files current?
python scripts/auto_sales_pipeline.py rebuild   # remake clean_labeled.parquet and the splits
```

(or set `REBUILD = True` in notebook 01). A rebuild with the same settings gives byte-identical files, so teammates can compare checksums. Commit a rebuild to the data repo as a new release, so everyone uses the same files. First write `data/release.json` from the files on disk (it refuses if the files are out of date):

```bash
python scripts/auto_sales_pipeline.py release --release-id auto_sales_2020_onward_2026-11-13_v3 --change "what changed"
```

For JupyterLab in the browser:

```bash
python -m pip install jupyterlab
python -m jupyter lab notebooks/
```

The settings (dates, sample size, lag, folders) are in `settings()` in `scripts/auto_sales_pipeline.py`, and notebook 01 shows them at the top.

### Tests

```bash
python -m unittest discover -s tests -v
```

## About the data

Source: **MarketCheck Auto Sales Data** from Dewey. Each row is one sale (MarketCheck calls it an inferred sale: the listing was gone for 7 days). Our export uses these filters:

| Filter | Value |
| --- | --- |
| Country | US only (`COUNTRY = 'US'`) |
| Listing start date | on or after Jan 1, 2020 (`OPPORTUNITY_START_DATE >= '2020-01-01'`) |

The date filter is on the listing start, not the sale date. In cleaning we keep used cars and set `target = 1` when `DOM_ACTIVE > 60`, else `0`. Rows with a bad duration or two different labels for the same listing are dropped. `STATE` had some full names and junk values in about 0.3% of rows, which we changed to 2-letter codes. A first listed price below $1,000 or above $2,000,000 is treated as missing, and so are both price features when the price is less than 1/4 or more than 4 times the market price of the same car (for example $99,999 placeholders).

What some columns mean (from the provider's data dictionary, `MC_Compass_Academic_Data_Feed_Dictionary_Support.xlsx`):

- `FIRST_LISTED_PRICE`: the first listed price. We use it.
- `PRICE`: the last listed price before the car left the market. We don't use it, it would leak the answer.
- `WEBSITE_ID`: one dealer website (usually one dealer, but a few are big online sellers). Only used to build the dealer history features.
- Sales show up in the data about 8 days after the sale, so we use an 8-day lag.

Our sample is 1 in 200 VINs (0.5%) from the 2020-onward export, with data up to **Nov 13, 2026**. It has **1,089,963** rows before cleaning and about 637,000 after (the exact number is in `cleaning_report.json`). The market features use all VINs from the same export and the same end date, but only the sample rows get features (see notebook 01, Step 2).

Models use at most 200,000 train rows, 50,000 validation rows and 50,000 test rows. We split by listing date:

| Split | Listings from | Label must be known before |
| --- | --- | --- |
| Train | Jul 2020 to Oct 2023 | Jan 2024 |
| Validation | Jan to Oct 2024 | Jan 2025 |
| Test | Jan to Dec 2025 | end of our data |

Training starts in July 2020, not January: our export only has listings from 2020 on, so in the first months of 2020 the market and dealer features have no history (in Jan 2020 all dealer features are missing, and until about June the dealer slow rate is close to 0). Notebook 01 shows this by month.

A label is known at listing date + 61 days + 8 days of lag (on day 61 we know if the car is still unsold). A VIN is only in one split. All preprocessing is inside scikit-learn `Pipeline`s, so it is fit on training data only. Hyperparameters (for LightGBM also the number of trees) and thresholds are picked on validation (the price-to-market rule threshold is picked on training, like in our proposal). Test results get 95% confidence intervals from a bootstrap over dealers.

**Limit:** the Sales file only has cars that sold, so our results are only about cars that were sold in the end. Cars that never sold are not in the data.

## Where the files are

All paths are from the project folder. Cloning our private data repo into `data/` gives this layout.

| Folder / file | What is in it |
| --- | --- |
| `data/metadata/` | API reports (`python scripts/inspect_dewey_api.py --schema`) |
| `data/cache/auto_sales_2020_onward/` | the monthly sample files and their manifest (~38 MB) |
| `data/cache/auto_sales_market/` | monthly files with 12 columns of the full export (about 3.7 GB), only for the market features. Keep it on your computer, don't push it to GitHub. |
| `data/processed/chloe_2020_onward/` | `clean_labeled.parquet`, `market_features.parquet`, `train/validation/test.parquet`, `split_assignments.parquet`, `cleaning_report.json`, `market_features_report.json`, and `inventory_supply_check.csv` if you ran the check |
| `data/release.json` | list of the shared data files with SHA-256 checksums |
| `artifacts/chloe_2020_onward/` | `metrics_all_models.csv`, `validation_search.csv`, `ablation_market_features.csv`, `bootstrap_ci.csv`, `bootstrap_differences.csv`, `errors_by_group.csv`, `final_model.joblib`, `run_status.json` and the `.png` figures |

When teammates compare models, use the same data files and splits. The model features are in `FEATURES` in `scripts/auto_sales_pipeline.py` (also `feature_columns` in `cleaning_report.json`). The tables also keep the outcome and ID columns so we can check things, but they are not features.

The public repo ignores `data/`, `artifacts/`, `.env` and `.venv`. The private data repo has the sample and the processed tables. Trained models and figures stay local in `artifacts/`, and the main results are also saved in the notebooks.


## Data source

MarketCheck. (2026). Auto Sales Data [Data set]. Dewey Data. https://doi.org/10.82551/KB9H-8C46
