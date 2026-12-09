"""2020-onward sales sampling, cleaning, labels, market features and temporal splits.
The target is conditional on an observed inferred sale, not all incoming inventory.
The models themselves are in notebooks/02_models.ipynb.

Command line (long downloads, run once):
    python scripts/auto_sales_pipeline.py market
    python scripts/auto_sales_pipeline.py inventory-check --day 2024-06-12
"""

from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

import duckdb

try:
    from .inspect_dewey_api import FOLDER_ID, api_json, local_api_key, safe_http_error
except ImportError:
    from inspect_dewey_api import FOLDER_ID, api_json, local_api_key, safe_http_error


RAW_COLUMNS = [
    "PSEUDO_VIN",
    "WEBSITE_ID",
    "OPPORTUNITY_START_DATE",
    "STATUS_CHANGE_DATE",
    "DOM_ACTIVE",
    "COUNTRY",
    "INVENTORY_TYPE",
    "VEHICLE_YEAR",
    "FIRST_LISTED_PRICE",
    "MILES",
    "MAKE",
    "MODEL",
    "STATE",
    "BODY_TYPE",
    "FUEL_TYPE",
    "DRIVE_TRAIN",
    "POWER_TRAIN_TYPE",
    "COUNTRY_OF_ASSEMBLY",
    "DEALER_TYPE",
]
CATEGORICAL = [
    "MAKE",
    "MODEL",
    "STATE",
    "BODY_TYPE",
    "FUEL_TYPE",
    "DRIVE_TRAIN",
    "POWER_TRAIN_TYPE",
    "COUNTRY_OF_ASSEMBLY",
    "DEALER_TYPE",
]
# market features: price compared with similar cars, and how many similar cars are for sale
MARKET_FEATURES = ["price_to_market", "log_local_supply", "log_market_days_supply"]
# dealer history: how this dealer's recent sales went
DEALER_FEATURES = ["log_dealer_sales_90d", "dealer_slow_rate_90d"]
NUMERIC = (
    ["log_first_price", "vehicle_age", "month_sin", "month_cos"]
    + MARKET_FEATURES
    + DEALER_FEATURES
)
FEATURES = NUMERIC + CATEGORICAL + ["listing_month"]

INVENTORY_ID = "prj_y7dnpo87__cdst_dm393tyucbmncu9p"
# columns kept from the full (not sampled) sales export, only for market features
MARKET_COLUMNS = [
    "WEBSITE_ID",
    "OPPORTUNITY_START_DATE",
    "STATUS_CHANGE_DATE",
    "DOM_ACTIVE",
    "VEHICLE_YEAR",
    "FIRST_LISTED_PRICE",
    "MAKE",
    "MODEL",
    "STATE",
    "BODY_TYPE",
]


class SourceUnavailable(RuntimeError):
    pass


def settings(root):
    root = Path(root).resolve()
    return {
        "root": str(root),
        "dataset_id": FOLDER_ID,
        "seed": 42,
        "sample_modulus": 200,
        "sample_bucket": 0,
        "source_start": "2020-01-01",
        # data dictionary: a sale shows up in the file about 8 days after it happens
        "reporting_lag_days": 8,
        "train_start": "2020-01-01",
        "train_end": "2023-11-01",
        "validation_start": "2024-01-01",
        "validation_end": "2024-11-01",
        "test_start": "2025-01-01",
        "test_end": "2026-01-01",
        "train_limit": 200000,
        "validation_limit": 50000,
        "test_limit": 50000,
        "inventory_dataset_id": INVENTORY_ID,
        "market_months": 3,
        "min_comparables": 3,
        "cache_dir": str(root / "data/cache/auto_sales_2020_onward"),
        "market_cache_dir": str(root / "data/cache/auto_sales_market"),
        "processed_dir": str(root / "data/processed/chloe_2020_onward"),
        "artifact_dir": str(root / "artifacts/chloe_2020_onward"),
    }


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


# STATE is messy in a small number of rows (about 0.3%): full names (TEXAS),
# "TEXAS TX", "OF GEORGIA", "FLINT, MI", "FL.", and some junk (HONDA, PARAGUAY).
# We turn everything into the 2-letter code, so one state is one category.
STATE_CODES = {
    "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR", "CALIFORNIA": "CA",
    "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE", "DISTRICT OF COLUMBIA": "DC",
    "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI", "IDAHO": "ID", "ILLINOIS": "IL",
    "INDIANA": "IN", "IOWA": "IA", "KANSAS": "KS", "KENTUCKY": "KY", "LOUISIANA": "LA",
    "MAINE": "ME", "MARYLAND": "MD", "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN",
    "MISSISSIPPI": "MS", "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE", "NEVADA": "NV",
    "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ", "NEW MEXICO": "NM", "NEW YORK": "NY",
    "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH", "OKLAHOMA": "OK", "OREGON": "OR",
    "PENNSYLVANIA": "PA", "PUERTO RICO": "PR", "RHODE ISLAND": "RI", "SOUTH CAROLINA": "SC",
    "SOUTH DAKOTA": "SD", "TENNESSEE": "TN", "TEXAS": "TX", "UTAH": "UT", "VERMONT": "VT",
    "VIRGINIA": "VA", "WASHINGTON": "WA", "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "WYOMING": "WY",
}


def clean_state(column):
    """SQL that turns one STATE value into a 2-letter code (or __MISSING__ / __OTHER__)."""
    value = f"upper(trim(replace({column}, '.', '')))"         # "fl." -> "FL"
    no_of = f"regexp_replace({value}, '^OF ', '')"             # "OF GEORGIA" -> "GEORGIA"
    last_word = f"regexp_extract({value}, '([A-Z]+)$', 1)"     # "FLINT, MI" -> "MI"
    codes = ", ".join(literal(c) for c in sorted(set(STATE_CODES.values())))
    names = " ".join(f"WHEN {literal(n)} THEN {literal(c)}" for n, c in STATE_CODES.items())
    from_name = f"CASE {no_of} {names} END"
    return f"""CASE
        WHEN {value} IS NULL OR {value} = '' THEN '__MISSING__'
        WHEN {value} IN ({codes}) THEN {value}
        WHEN {from_name} IS NOT NULL THEN {from_name}
        WHEN {last_word} IN ({codes}) THEN {last_word}
        ELSE '__OTHER__' END"""


def clean_category(column, name):
    """SQL for one category column: upper case, empty -> __MISSING__ (STATE gets clean_state)."""
    if name == "STATE":
        return f"{clean_state(column)} AS {name}"
    return f"coalesce(nullif(upper(trim({column})),''),'__MISSING__') AS {name}"


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    temp.replace(path)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def connection(config):
    scratch = Path(config["root"]) / ".cache/duckdb"
    scratch.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(
        config={"memory_limit": "2GB", "threads": 4, "temp_directory": str(scratch)}
    )


def sample_signature(config):
    return {
        k: config[k]
        for k in (
            "dataset_id",
            "sample_modulus",
            "sample_bucket",
            "seed",
            "source_start",
        )
    }


def sample_source(config, refresh=False, progress=print):
    """Freeze a VIN sample over ALL export dates; cache one atomic file per month.

    Each VIN has the same label-independent sampling probability in every year.
    API requests fetch file listings; DuckDB reads selected remote Parquet columns.
    A complete local snapshot is reused without any network requests.
    """
    cache = Path(config["cache_dir"])
    manifest_path = cache / "manifest.json"
    signature = sample_signature(config)
    previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if previous and previous.get("sampling") != signature:
        raise ValueError(
            "Sampling settings changed. Use a new cache directory to preserve the old snapshot."
        )
    if previous.get("complete") and not refresh:
        for month, item in previous["months"].items():
            p = cache / item["file"]
            if not p.is_file() or sha256(p) != item["sha256"]:
                raise ValueError(
                    f"Cached sample is missing or changed: {month}. Restore it or refresh the cache."
                )
        progress("Using complete, frozen 2020-onward source sample.")
        return previous
    key = local_api_key()
    if not key:
        raise SourceUnavailable(
            "Add DEWEY_API_KEY to the project .env file, then rerun."
        )
    try:
        metadata = api_json(key, config["dataset_id"], "/metadata")
        if metadata.get("partition_column") != "STATUS_CHANGE_DATE":
            raise ValueError(
                "Unexpected date partition column; inspect the export before proceeding."
            )
        files, page = [], 1
        while True:
            listing = api_json(
                key,
                config["dataset_id"],
                "/files",
                {
                    "page": page,
                    "partition_key_after": config["source_start"],
                },
            )
            files.extend(listing["download_links"])
            if page >= listing["total_pages"]:
                break
            page += 1
    except HTTPError as exc:
        raise SourceUnavailable(
            f"Dewey HTTP {exc.code}: {safe_http_error(exc, key)}"
        ) from None
    except URLError:
        raise SourceUnavailable(
            "Dewey is unreachable from this session. Open the project notebook in a network-enabled environment and use Run All; cached months will resume."
        ) from None
    if not files:
        raise SourceUnavailable("The API returned no files for the 2020-onward source.")
    batches = defaultdict(list)
    source_dates = []
    for item in files:
        if urlsplit(item["link"]).scheme != "https":
            raise ValueError("A file URL is not HTTPS.")
        partition_date = date.fromisoformat(item["file_name"][:10])
        source_dates.append(partition_date)
        batches[str(partition_date)[:7]].append(item)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": False,
        "sampling": signature,
        "months": previous.get("months", {}),
        "snapshot_status_date": str(max(source_dates)),
        "source_file_count": len(files),
        "source_bytes": sum(f["file_size_bytes"] for f in files),
        "source_filters": {"COUNTRY": "US", "OPPORTUNITY_START_DATE_gte": "2020-01-01"},
        "sampling_rule": "md5_number_lower(seed || ':' || PSEUDO_VIN) % sample_modulus = sample_bucket",
        "raw_columns": RAW_COLUMNS,
        "duckdb_version": duckdb.__version__,
    }
    cache.mkdir(parents=True, exist_ok=True)
    save_json(manifest_path, manifest)
    with connection(config) as con:
        con.install_extension("httpfs")
        con.load_extension("httpfs")
        for month, items in sorted(batches.items()):
            source_files = sorted((i["file_name"], i["file_size_bytes"]) for i in items)
            digest = hashlib.sha256(json.dumps(source_files).encode()).hexdigest()
            target = cache / f"sample_{month}.parquet"
            old = manifest["months"].get(month, {})
            if (
                old.get("source_digest") == digest
                and target.is_file()
                and sha256(target) == old.get("sha256")
            ):
                progress(f"{month}: cached ({old['rows']:,} sampled rows)")
                continue
            temporary = target.with_suffix(".partial.parquet")
            temporary.unlink(missing_ok=True)
            try:
                con.read_parquet([i["link"] for i in items]).create_view(
                    "remote_sales", replace=True
                )
                cols = ", ".join(RAW_COLUMNS)
                query = f"""SELECT {cols} FROM remote_sales
                    WHERE nullif(trim(PSEUDO_VIN), '') IS NOT NULL
                    AND md5_number_lower({literal(str(config["seed"]) + ":")} || PSEUDO_VIN)
                        % {int(config["sample_modulus"])} = {int(config["sample_bucket"])}"""
                con.sql(query).write_parquet(str(temporary), compression="zstd")
                count = con.read_parquet(str(temporary)).count("*").fetchall()[0][0]
                temporary.replace(target)
            except duckdb.Error:
                temporary.unlink(missing_ok=True)
                raise SourceUnavailable(
                    f"Remote read failed during {month}. API file URLs are suppressed. Rerun to refresh URLs and resume cached months."
                ) from None
            manifest["months"][month] = {
                "file": target.name,
                "rows": count,
                "source_digest": digest,
                "source_files": [
                    {"file_name": n, "file_size_bytes": size}
                    for n, size in source_files
                ],
                "sha256": sha256(target),
            }
            save_json(manifest_path, manifest)
            progress(f"{month}: saved {count:,} sampled rows", flush=True)
    manifest["complete"] = True
    save_json(manifest_path, manifest)
    return manifest


def clean_listings(config, source_manifest):
    """Step 1: clean the frozen sample, build the label and remove duplicate episodes.

    Writes clean_labeled.parquet. The train/validation/test split is a later step
    (make_splits), because market features are added in between.
    """
    if not source_manifest.get("complete"):
        raise ValueError("Refusing to train on an incomplete API snapshot.")
    files = [
        str(Path(config["cache_dir"]) / m["file"])
        for m in source_manifest["months"].values()
    ]
    output = Path(config["processed_dir"])
    output.mkdir(parents=True, exist_ok=True)
    asof = date.fromisoformat(source_manifest["snapshot_status_date"])
    lag = int(config["reporting_lag_days"])
    with connection(config) as con:
        con.read_parquet(files).create_view("sampled_raw")
        raw_count = con.sql("SELECT count(*) FROM sampled_raw").fetchall()[0][0]
        # Removal counts are sequential, so their sum is interpretable.
        conditions = [
            (
                "US_used",
                "upper(trim(COUNTRY))='US' AND lower(trim(INVENTORY_TYPE))='used'",
            ),
            (
                "episode_identifiers",
                "nullif(trim(PSEUDO_VIN),'') IS NOT NULL AND nullif(trim(WEBSITE_ID),'') IS NOT NULL",
            ),
            (
                "valid_dates",
                "OPPORTUNITY_START_DATE IS NOT NULL AND STATUS_CHANGE_DATE IS NOT NULL AND OPPORTUNITY_START_DATE <= STATUS_CHANGE_DATE AND OPPORTUNITY_START_DATE >= DATE '2020-01-01'",
            ),
            (
                "valid_duration",
                "DOM_ACTIVE IS NOT NULL AND isfinite(CAST(DOM_ACTIVE AS DOUBLE)) AND DOM_ACTIVE >= 0 AND DOM_ACTIVE = floor(DOM_ACTIVE)",
            ),
            (
                "mature_listing",
                f"OPPORTUNITY_START_DATE + INTERVAL 61 DAY <= DATE {literal(asof)} - INTERVAL {lag} DAY",
            ),
        ]
        audit = [
            {
                "step": "VIN-sampled raw export",
                "rows_remaining": raw_count,
                "rows_removed": 0,
            }
        ]
        previous = raw_count
        where = []
        for name, condition in conditions:
            where.append(f"({condition})")
            remaining = con.sql(
                f"SELECT count(*) FROM sampled_raw WHERE {' AND '.join(where)}"
            ).fetchall()[0][0]
            audit.append(
                {
                    "step": name,
                    "rows_remaining": remaining,
                    "rows_removed": previous - remaining,
                }
            )
            previous = remaining
        con.sql(
            f"CREATE VIEW eligible AS SELECT *, CAST(DOM_ACTIVE > 60 AS INTEGER) AS target FROM sampled_raw WHERE {' AND '.join(where)}"
        )
        con.sql("""CREATE VIEW episode_counts AS SELECT PSEUDO_VIN, WEBSITE_ID, OPPORTUNITY_START_DATE,
            count(*) AS n, count(DISTINCT target) AS label_values FROM eligible GROUP BY 1,2,3""")
        conflict_rows = con.sql(
            "SELECT coalesce(sum(n),0) FROM episode_counts WHERE label_values>1"
        ).fetchall()[0][0]
        # An episode with contradictory labels is excluded. Otherwise the earliest
        # inferred sale is retained; ties use a stable row-content digest.
        cats = ", ".join(clean_category(f"e.{c}", c) for c in CATEGORICAL)
        query = f"""WITH unique_episodes AS (
            SELECT e.* FROM eligible e JOIN episode_counts g USING(PSEUDO_VIN,WEBSITE_ID,OPPORTUNITY_START_DATE)
            WHERE g.label_values=1
            QUALIFY row_number() OVER (PARTITION BY PSEUDO_VIN,WEBSITE_ID,OPPORTUNITY_START_DATE
                ORDER BY STATUS_CHANGE_DATE, DOM_ACTIVE, md5(to_json(e)))=1
        ) SELECT
            md5(to_json(struct_pack(vin := PSEUDO_VIN, site := WEBSITE_ID, started := OPPORTUNITY_START_DATE))) AS row_id,
            PSEUDO_VIN, WEBSITE_ID, OPPORTUNITY_START_DATE, STATUS_CHANGE_DATE,
            OPPORTUNITY_START_DATE + INTERVAL 61 DAY + INTERVAL {lag} DAY AS label_available_date,
            CAST(DOM_ACTIVE AS BIGINT) AS DOM_ACTIVE, target,
            CASE WHEN isfinite(FIRST_LISTED_PRICE) AND FIRST_LISTED_PRICE>0
                 THEN FIRST_LISTED_PRICE ELSE NULL END AS first_listed_price,
            CASE WHEN isfinite(FIRST_LISTED_PRICE) AND FIRST_LISTED_PRICE>0
                 THEN ln(1+FIRST_LISTED_PRICE) ELSE NULL END AS log_first_price,
            CASE WHEN isfinite(VEHICLE_YEAR) AND VEHICLE_YEAR = floor(VEHICLE_YEAR)
                      AND VEHICLE_YEAR BETWEEN 1900 AND year(OPPORTUNITY_START_DATE)+1
                 THEN year(OPPORTUNITY_START_DATE)-VEHICLE_YEAR ELSE NULL END AS vehicle_age,
            CASE WHEN isfinite(VEHICLE_YEAR) AND VEHICLE_YEAR = floor(VEHICLE_YEAR)
                      AND VEHICLE_YEAR BETWEEN 1900 AND year(OPPORTUNITY_START_DATE)+1
                 THEN VEHICLE_YEAR ELSE NULL END AS vehicle_year,
            CAST(year(OPPORTUNITY_START_DATE) AS DOUBLE) AS listing_year,
            CAST(month(OPPORTUNITY_START_DATE) AS VARCHAR) AS listing_month,
            sin(2*pi()*month(OPPORTUNITY_START_DATE)/12) AS month_sin,
            cos(2*pi()*month(OPPORTUNITY_START_DATE)/12) AS month_cos,
            {cats}
            FROM unique_episodes e"""
        clean_path = output / "clean_labeled.parquet"
        con.sql(query).write_parquet(str(clean_path), compression="zstd")
        con.read_parquet(str(clean_path)).create_view("clean_labeled")
        clean_count = con.sql("SELECT count(*) FROM clean_labeled").fetchall()[0][0]
        audit.append(
            {
                "step": "drop episodes with contradictory labels",
                "rows_remaining": previous - conflict_rows,
                "rows_removed": conflict_rows,
            }
        )
        audit.append(
            {
                "step": "deduplicate VIN/site/start episodes",
                "rows_remaining": clean_count,
                "rows_removed": previous - conflict_rows - clean_count,
            }
        )
        years = con.sql(
            "SELECT listing_year,count(*),avg(target) FROM clean_labeled GROUP BY 1 ORDER BY 1"
        ).fetchall()
        missing = con.sql(
            "SELECT avg(CAST(log_first_price IS NULL AS INTEGER)),avg(CAST(vehicle_age IS NULL AS INTEGER)) FROM clean_labeled"
        ).fetchall()[0]
    result = {
        "status": "cleaned (splits not made yet)",
        "source_snapshot_status_date": str(asof),
        "config": config,
        "cleaning_audit": audit,
        "listing_year_summary": [
            {"year": int(y), "rows": n, "positive_rate": p} for y, n, p in years
        ],
        "missing_feature_rates": dict(zip(["log_first_price", "vehicle_age"], missing)),
        "feature_columns": FEATURES,
        "target": "target = 1[DOM_ACTIVE > 60]",
        "feature_exclusions": [
            "DOM_ACTIVE",
            "STATUS_CHANGE_DATE",
            "label_available_date",
            "PSEUDO_VIN",
            "WEBSITE_ID",
            "PRICE",
            "MARKETCHECK_PRICE",
            "MILES",
            "listing_year",
            "vehicle_year",
        ],
        "scope_limit": "Only recorded inferred sales are observed. Excluding recent listings does not correct sold-only selection bias.",
        "timing_assumptions": [
            "FIRST_LISTED_PRICE is the price the first time the car was listed (data dictionary)",
            "Sales reach the file about 8 days after the sale date (data dictionary, Data Nuances #2)",
            "PRICE is the last listed price before the car left the market, so it is not a feature",
        ],
        "files": {p.name: sha256(p) for p in output.glob("*.parquet")},
    }
    save_json(output / "cleaning_report.json", result)
    return result


def make_splits(config, source_manifest):
    """Step 3: add the market features to the clean rows, then split by time.

    Needs clean_labeled.parquet (step 1) and market_features.parquet (step 2).
    """
    output = Path(config["processed_dir"])
    clean_path = output / "clean_labeled.parquet"
    market_path = output / "market_features.parquet"
    if not market_path.is_file():
        raise FileNotFoundError(
            "market_features.parquet is missing. Run `python scripts/auto_sales_pipeline.py market` first."
        )
    asof = date.fromisoformat(source_manifest["snapshot_status_date"])
    report_path = output / "cleaning_report.json"
    report = json.loads(report_path.read_text())
    with connection(config) as con:
        con.read_parquet(str(clean_path)).create_view("clean_labeled")
        con.read_parquet(str(market_path)).create_view("market_features")
        # every clean row should have one row of market features (missing values are allowed)
        con.sql("""CREATE VIEW with_market AS
            SELECT c.*, m.* EXCLUDE(row_id)
            FROM clean_labeled c LEFT JOIN market_features m USING(row_id)""")
        # Labels must already be available before the next prediction period.
        con.sql(f"""CREATE VIEW candidates AS SELECT *, CASE
            WHEN OPPORTUNITY_START_DATE >= DATE {literal(config["train_start"])}
                 AND OPPORTUNITY_START_DATE < DATE {literal(config["train_end"])}
                 AND label_available_date < DATE {literal(config["validation_start"])} THEN 'train'
            WHEN OPPORTUNITY_START_DATE >= DATE {literal(config["validation_start"])}
                 AND OPPORTUNITY_START_DATE < DATE {literal(config["validation_end"])}
                 AND label_available_date < DATE {literal(config["test_start"])} THEN 'validation'
            WHEN OPPORTUNITY_START_DATE >= DATE {literal(config["test_start"])}
                 AND OPPORTUNITY_START_DATE < DATE {literal(config["test_end"])}
                 AND label_available_date <= DATE {literal(asof)} THEN 'test'
            ELSE NULL END AS split FROM with_market""")
        # A VIN may contribute only to its earliest eligible prediction period.
        con.sql("""CREATE VIEW grouped_splits AS SELECT *,
            min(CASE split WHEN 'train' THEN 1 WHEN 'validation' THEN 2 WHEN 'test' THEN 3 END)
                OVER (PARTITION BY PSEUDO_VIN) AS first_period
            FROM candidates WHERE split IS NOT NULL""")
        con.sql("""CREATE VIEW disjoint_splits AS SELECT * EXCLUDE(first_period) FROM grouped_splits
            WHERE first_period = CASE split WHEN 'train' THEN 1 WHEN 'validation' THEN 2 ELSE 3 END""")
        overlapping_rows = con.sql(
            "SELECT (SELECT count(*) FROM grouped_splits)-(SELECT count(*) FROM disjoint_splits)"
        ).fetchall()[0][0]
        split_summary = []
        for split in ("train", "validation", "test"):
            pool_rows = con.sql(
                f"SELECT count(*) FROM disjoint_splits WHERE split={literal(split)}"
            ).fetchall()[0][0]
            destination = output / f"{split}.parquet"
            cap = int(config[f"{split}_limit"])
            con.sql(f"""SELECT * FROM disjoint_splits WHERE split={literal(split)}
                ORDER BY md5({literal(str(config["seed"]) + ":cap:")} || row_id) LIMIT {cap}""").write_parquet(
                str(destination), compression="zstd"
            )
            row = (
                con.read_parquet(str(destination))
                .aggregate("count(*) AS n, avg(target) AS prevalence")
                .fetchall()[0]
            )
            split_summary.append(
                {
                    "split": split,
                    "eligible_pool_rows": pool_rows,
                    "model_rows": row[0],
                    "positive_rate": row[1],
                }
            )
        assignments = output / "split_assignments.parquet"
        con.sql(
            "SELECT row_id,PSEUDO_VIN,OPPORTUNITY_START_DATE,label_available_date,target,split FROM disjoint_splits"
        ).write_parquet(str(assignments), compression="zstd")
        missing_market = con.sql(
            "SELECT " + ", ".join(
                f"avg(CAST({c} IS NULL AS INTEGER)) AS {c}" for c in MARKET_FEATURES + DEALER_FEATURES
            ) + " FROM with_market"
        ).df().iloc[0].to_dict()
    report["status"] = "cleaned and split"
    report["split_summary"] = split_summary
    report["VIN_overlap_rows_removed"] = overlapping_rows
    report["missing_market_feature_rates"] = missing_market
    report["files"] = {p.name: sha256(p) for p in output.glob("*.parquet")}
    save_json(report_path, report)
    return report


def load_splits(config):
    """Only bounded modeling tables enter pandas; the bulk export stays on disk."""
    result = {}
    with connection(config) as con:
        for split in ("train", "validation", "test"):
            path = Path(config["processed_dir"]) / f"{split}.parquet"
            result[split] = con.read_parquet(str(path)).df()
    return result


def validate_splits(frames, config):
    for name, frame in frames.items():
        if len(frame) < 20 or set(frame["target"].unique()) != {0, 1}:
            raise ValueError(
                f"{name} needs at least 20 rows and both labels. Increase the VIN sampling fraction."
            )
        assert frame.row_id.is_unique
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not set(frames[a].PSEUDO_VIN) & set(frames[b].PSEUDO_VIN), (
            f"VIN overlap: {a}/{b}"
        )
        assert (
            frames[a].OPPORTUNITY_START_DATE.max()
            < frames[b].OPPORTUNITY_START_DATE.min()
        )
    assert frames["train"].label_available_date.max().date() < date.fromisoformat(
        config["validation_start"]
    )
    assert frames["validation"].label_available_date.max().date() < date.fromisoformat(
        config["test_start"]
    )
    assert not set(FEATURES) & {
        "target",
        "DOM_ACTIVE",
        "STATUS_CHANGE_DATE",
        "PSEUDO_VIN",
        "WEBSITE_ID",
        "label_available_date",
        "listing_year",
    }


def best_f1_threshold(y, probabilities):
    import numpy as np
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    if not len(thresholds):
        return 0.5
    scores = (
        2
        * precision[:-1]
        * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    best = np.flatnonzero(np.isclose(scores, np.nanmax(scores), rtol=0, atol=1e-12))[-1]
    return float(thresholds[best])


def score_predictions(y, probabilities, threshold):
    import numpy as np
    from sklearn.metrics import (
        average_precision_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        brier_score_loss,
    )

    pred = probabilities >= threshold
    k = max(1, int(np.ceil(len(y) * 0.1)))
    top = np.argsort(-probabilities, kind="stable")[:k]
    return {
        "average_precision": float(average_precision_score(y, probabilities)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "brier_score": float(brier_score_loss(y, probabilities)),
        "precision_at_top_10pct": float(np.asarray(y)[top].mean()),
        "threshold": float(threshold),
        "rows": len(y),
        "positive_rate": float(np.mean(y)),
    }


# ---------------------------------------------------------------------------
# Market features from the FULL sales export (not the 0.5% sample)
# ---------------------------------------------------------------------------


def api_json_wait(key, dataset_id, endpoint, params, tries=10):
    """Same as api_json, but if Dewey says "too many requests" (HTTP 429), wait and try again."""
    for attempt in range(tries):
        try:
            return api_json(key, dataset_id, endpoint, params)
        except HTTPError as exc:
            if exc.code != 429 or attempt == tries - 1:
                raise
            message = safe_http_error(exc, key)
            found = re.search(r"(\d+) seconds", message)
            wait = int(found.group(1)) + 5 if found else 60
            print(f"Dewey: too many requests. Waiting {wait} seconds, then trying again ...", flush=True)
            time.sleep(wait)


def api_file_list(dataset_id, after, before=None):
    """Get the file list (all pages) for one Dewey dataset. Links are never printed."""
    key = local_api_key()
    if not key:
        raise SourceUnavailable("Add DEWEY_API_KEY to the project .env file, then rerun.")
    files, page = [], 1
    try:
        while True:
            params = {"page": page, "partition_key_after": after}
            if before:
                params["partition_key_before"] = before
            listing = api_json_wait(key, dataset_id, "/files", params)
            files.extend(listing["download_links"])
            if page >= listing["total_pages"]:
                break
            page += 1
    except HTTPError as exc:
        raise SourceUnavailable(f"Dewey HTTP {exc.code}: {safe_http_error(exc, key)}") from None
    except URLError:
        raise SourceUnavailable("Dewey is unreachable from this computer.") from None
    for item in files:
        if urlsplit(item["link"]).scheme != "https":
            raise ValueError("A file URL is not HTTPS.")
    return files


def market_source(config, snapshot_date, progress=print):
    """Cache a few columns of ALL used US sales (no VIN sampling), one file per month.

    Only used for the market features. The 0.5% sample is too small for this: most
    state + model groups would have 0-2 cars in a 3-month window. The first run reads
    the whole export (it takes a while); finished months are reused after that.
    The end date is the same as the frozen sample, so both use the same data.
    """
    cache = Path(config["market_cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {"complete": False, "months": {}}
    if manifest["complete"] and manifest.get("snapshot_status_date") == str(snapshot_date):
        progress("Using the cached full market data.")
        return manifest
    manifest["complete"] = False
    manifest["snapshot_status_date"] = str(snapshot_date)
    manifest["filters"] = {"COUNTRY": "US", "INVENTORY_TYPE": "used"}
    manifest["columns"] = MARKET_COLUMNS
    files = api_file_list(config["dataset_id"], config["source_start"])
    files = [f for f in files if date.fromisoformat(f["file_name"][:10]) <= snapshot_date]
    batches = defaultdict(list)
    for item in files:
        batches[item["file_name"][:7]].append(item)
    cols = ", ".join(MARKET_COLUMNS)
    with connection(config) as con:
        con.install_extension("httpfs")
        con.load_extension("httpfs")
        for month, items in sorted(batches.items()):
            target = cache / f"market_{month}.parquet"
            names = sorted(i["file_name"] for i in items)
            old = manifest["months"].get(month)
            if old and old["source_files"] == names and target.is_file():
                progress(f"{month}: cached ({old['rows']:,} rows)")
                continue
            temporary = target.with_suffix(".partial.parquet")
            temporary.unlink(missing_ok=True)
            try:
                con.read_parquet([i["link"] for i in items]).create_view(
                    "remote_sales", replace=True
                )
                con.sql(f"""SELECT {cols} FROM remote_sales
                    WHERE upper(trim(COUNTRY))='US' AND lower(trim(INVENTORY_TYPE))='used'""").write_parquet(
                    str(temporary), compression="zstd"
                )
                count = con.read_parquet(str(temporary)).count("*").fetchall()[0][0]
                temporary.replace(target)
            except duckdb.Error:
                temporary.unlink(missing_ok=True)
                raise SourceUnavailable(
                    f"Remote read failed during {month}. Rerun to get new file URLs; finished months are kept."
                ) from None
            manifest["months"][month] = {"file": target.name, "rows": count, "source_files": names}
            save_json(manifest_path, manifest)
            progress(f"{month}: saved {count:,} rows", flush=True)
    manifest["complete"] = True
    save_json(manifest_path, manifest)
    return manifest


def market_view(con, config):
    """View `market` over the cached full export, with the same category cleaning as the sample."""
    files = sorted(Path(config["market_cache_dir"]).glob("market_*.parquet"))
    files = [f for f in files if not f.name.endswith(".partial.parquet")]
    if not files:
        raise FileNotFoundError(
            "No market cache. Run `python scripts/auto_sales_pipeline.py market` first."
        )
    file_list = "[" + ", ".join(literal(f) for f in files) + "]"
    cats = ", ".join(clean_category(c, c) for c in ("MAKE", "MODEL", "STATE", "BODY_TYPE"))
    con.sql(f"""CREATE OR REPLACE VIEW market AS SELECT
        {cats}, WEBSITE_ID,
        CAST(OPPORTUNITY_START_DATE AS DATE) AS start_date,
        CAST(STATUS_CHANGE_DATE AS DATE) AS sold_date,
        CAST(DOM_ACTIVE AS INTEGER) AS dom,
        VEHICLE_YEAR,
        CASE WHEN isfinite(FIRST_LISTED_PRICE) AND FIRST_LISTED_PRICE > 0
             THEN FIRST_LISTED_PRICE ELSE NULL END AS price
        FROM read_parquet({file_list})
        WHERE OPPORTUNITY_START_DATE IS NOT NULL AND STATUS_CHANGE_DATE IS NOT NULL
          AND OPPORTUNITY_START_DATE <= STATUS_CHANGE_DATE""")


def build_market_features(config):
    """Step 2: market and dealer features for every clean row, using only past information.

    For a car listed on day d (state, body type, make, model, model year, dealer):
      local_supply          cars of the same state and body type that were listed before d
                            and were still for sale on d
      sold_last_30d         cars of the same state and body type sold in the last 30 days
                            that we already know about on d (a sale is known ~8 days later)
      market_days_supply    local_supply / (sold_last_30d / 30): days to sell the current supply
      price_to_market       first listed price / median first listed price of the same make,
                            model and model year sold in the same state in the 3 months before
                            the listing month (whole US if fewer than 3 such cars)
      dealer_sales_90d      cars this dealer (WEBSITE_ID) sold in those 3 months
      dealer_slow_rate_90d  share of those cars that took more than 60 days

    Note: local_supply needs the sale date to know that a car is still for sale on d. A dealer
    can see these cars on the market on day d, but we only get them from the Sales file
    (cars that never sold are missing). inventory_supply_check compares it with Inventory.
    """
    output = Path(config["processed_dir"])
    lag = int(config["reporting_lag_days"])
    months_back = int(config["market_months"])
    min_n = int(config["min_comparables"])
    with connection(config) as con:
        market_view(con, config)
        con.read_parquet(str(output / "clean_labeled.parquet")).create_view("clean_labeled")

        # 1) local supply and sales speed, per state + body type and day
        # a car is gone at least one day after it was listed
        con.sql("""CREATE TABLE daily_counts AS
            SELECT STATE, BODY_TYPE, day, sum(n_listed) AS n_listed, sum(n_sold) AS n_sold FROM (
                SELECT STATE, BODY_TYPE, start_date AS day, count(*) AS n_listed, 0 AS n_sold
                FROM market GROUP BY ALL
                UNION ALL
                SELECT STATE, BODY_TYPE, greatest(sold_date, start_date + 1) AS day, 0 AS n_listed, count(*) AS n_sold
                FROM market GROUP BY ALL
            ) GROUP BY ALL""")
        first_day, last_day = con.sql("SELECT min(day), max(day) FROM daily_counts").fetchall()[0]
        # one row for every day (also days with nothing), so "ROWS" below means days
        con.sql(f"""CREATE TABLE all_days AS
            SELECT g.STATE, g.BODY_TYPE, CAST(d.day AS DATE) AS day,
                   coalesce(c.n_listed, 0) AS n_listed, coalesce(c.n_sold, 0) AS n_sold
            FROM (SELECT DISTINCT STATE, BODY_TYPE FROM daily_counts) g
            CROSS JOIN range(DATE {literal(first_day)}, DATE {literal(last_day)} + INTERVAL 1 DAY, INTERVAL 1 DAY) d(day)
            LEFT JOIN daily_counts c
              ON c.STATE = g.STATE AND c.BODY_TYPE = g.BODY_TYPE AND c.day = CAST(d.day AS DATE)""")
        # listed before day d, minus the ones already gone on day d
        con.sql(f"""CREATE TABLE supply AS SELECT STATE, BODY_TYPE, day,
            coalesce(sum(n_listed) OVER (PARTITION BY STATE, BODY_TYPE ORDER BY day
                     ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)
              - sum(n_sold) OVER (PARTITION BY STATE, BODY_TYPE ORDER BY day
                     ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS local_supply,
            coalesce(sum(n_sold) OVER (PARTITION BY STATE, BODY_TYPE ORDER BY day
                     ROWS BETWEEN {lag + 30} PRECEDING AND {lag + 1} PRECEDING), 0) AS sold_last_30d
            FROM all_days""")

        # 2) market price and dealer history, one listing month at a time
        con.sql("""CREATE TABLE month_features (row_id VARCHAR, state_price DOUBLE, state_n BIGINT,
            us_price DOUBLE, us_n BIGINT, dealer_sales_90d BIGINT, dealer_slow_rate_90d DOUBLE)""")
        months = con.sql("""SELECT DISTINCT CAST(date_trunc('month', OPPORTUNITY_START_DATE) AS DATE)
            FROM clean_labeled ORDER BY 1""").fetchall()
        for (month,) in months:
            m = literal(month)
            # sales known (sale date + lag) during the 3 months before the listing month
            known = f"""sold_date < DATE {m} - INTERVAL {lag} DAY
                AND sold_date >= DATE {m} - INTERVAL {months_back} MONTH - INTERVAL {lag} DAY"""
            con.sql(f"""INSERT INTO month_features
                WITH listed AS (
                    SELECT row_id, STATE, MAKE, MODEL, vehicle_year, WEBSITE_ID FROM clean_labeled
                    WHERE CAST(date_trunc('month', OPPORTUNITY_START_DATE) AS DATE) = DATE {m}),
                state_prices AS (
                    SELECT STATE, MAKE, MODEL, VEHICLE_YEAR AS vehicle_year,
                           median(price) AS state_price, count(price) AS state_n
                    FROM market WHERE {known} GROUP BY ALL),
                us_prices AS (
                    SELECT MAKE, MODEL, VEHICLE_YEAR AS vehicle_year,
                           median(price) AS us_price, count(price) AS us_n
                    FROM market WHERE {known} GROUP BY ALL),
                dealers AS (
                    SELECT WEBSITE_ID, count(*) AS dealer_sales_90d,
                           avg(CAST(dom > 60 AS DOUBLE)) AS dealer_slow_rate_90d
                    FROM market WHERE {known} GROUP BY ALL)
                SELECT l.row_id, s.state_price, s.state_n, u.us_price, u.us_n,
                       d.dealer_sales_90d, d.dealer_slow_rate_90d
                FROM listed l
                LEFT JOIN state_prices s USING (STATE, MAKE, MODEL, vehicle_year)
                LEFT JOIN us_prices u USING (MAKE, MODEL, vehicle_year)
                LEFT JOIN dealers d USING (WEBSITE_ID)""")

        # 3) put everything together, one row per clean row
        days_supply = "CASE WHEN s.sold_last_30d > 0 THEN s.local_supply / (s.sold_last_30d / 30.0) END"
        out_path = output / "market_features.parquet"
        con.sql(f"""SELECT c.row_id,
            CASE WHEN f.state_n >= {min_n} THEN c.first_listed_price / f.state_price
                 WHEN f.us_n >= {min_n} THEN c.first_listed_price / f.us_price END AS price_to_market,
            CASE WHEN f.state_n >= {min_n} THEN 'state'
                 WHEN f.us_n >= {min_n} THEN 'us' ELSE 'none' END AS price_compared_with,
            s.local_supply, s.sold_last_30d,
            {days_supply} AS market_days_supply,
            ln(1 + s.local_supply) AS log_local_supply,
            ln(1 + {days_supply}) AS log_market_days_supply,
            coalesce(f.dealer_sales_90d, 0) AS dealer_sales_90d,
            ln(1 + coalesce(f.dealer_sales_90d, 0)) AS log_dealer_sales_90d,
            f.dealer_slow_rate_90d
            FROM clean_labeled c
            LEFT JOIN month_features f USING (row_id)
            LEFT JOIN supply s ON s.STATE = c.STATE AND s.BODY_TYPE = c.BODY_TYPE
                 AND s.day = CAST(c.OPPORTUNITY_START_DATE AS DATE)""").write_parquet(
            str(out_path), compression="zstd"
        )
        summary = con.read_parquet(str(out_path)).aggregate(
            """count(*) AS rows,
            avg(CAST(price_compared_with = 'state' AS DOUBLE)) AS share_compared_with_state,
            avg(CAST(price_compared_with = 'us' AS DOUBLE)) AS share_compared_with_us,
            avg(CAST(price_to_market IS NULL AS DOUBLE)) AS missing_price_to_market,
            median(price_to_market) AS median_price_to_market,
            median(local_supply) AS median_local_supply,
            median(market_days_supply) AS median_market_days_supply,
            avg(CAST(dealer_sales_90d = 0 AS DOUBLE)) AS share_dealer_no_history"""
        ).df().iloc[0].to_dict()
    save_json(output / "market_features_report.json", summary)
    return summary


def inventory_supply_check(config, day, progress=print):
    """Compare our sales-based count of cars for sale with the Inventory data on one day.

    Inventory has one row per car per day it is for sale, so counting the cars on one
    calendar day gives the number of cars for sale (data dictionary, Data Nuances #3).
    Only one day is downloaded (~470 MB); the whole Inventory export is almost 1 TB.
    Pick a day away from late December / early January (year-file break, Nuances #4).
    """
    day = date.fromisoformat(str(day))
    files = api_file_list(
        config["inventory_dataset_id"],
        str(day - timedelta(days=1)),
        str(day + timedelta(days=1)),
    )
    files = [f for f in files if f["file_name"].startswith(str(day))]
    if not files:
        raise SourceUnavailable(f"No Inventory files found for {day}.")
    progress(f"Reading {len(files)} Inventory file(s) for {day} ...")
    cats = ", ".join(clean_category(c, c) for c in ("STATE", "BODY_TYPE"))
    with connection(config) as con:
        con.install_extension("httpfs")
        con.load_extension("httpfs")
        try:
            con.read_parquet([f["link"] for f in files]).create_view("inventory")
            inventory = con.sql(f"""SELECT {cats}, count(DISTINCT PSEUDO_VIN) AS inventory_count
                FROM inventory
                WHERE CAST(CALENDAR_DATE AS DATE) = DATE {literal(day)}
                  AND upper(trim(COUNTRY))='US' AND lower(trim(INVENTORY_TYPE))='used'
                GROUP BY ALL""").df()
        except duckdb.Error:
            raise SourceUnavailable("Remote Inventory read failed. Rerun to get new file URLs.") from None
        market_view(con, config)
        # same idea as local_supply: listed on or before the day and not gone yet
        sales_based = con.sql(f"""SELECT STATE, BODY_TYPE, count(*) AS sales_based_count
            FROM market
            WHERE start_date <= DATE {literal(day)} AND sold_date > DATE {literal(day)}
            GROUP BY ALL""").df()
    result = inventory.merge(sales_based, on=["STATE", "BODY_TYPE"], how="outer").fillna(0)
    result.insert(0, "day", str(day))
    out = Path(config["processed_dir"]) / "inventory_supply_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Long steps that only need to run once.")
    parser.add_argument("step", choices=["market", "inventory-check"])
    parser.add_argument("--day", default="2024-06-12", help="day for inventory-check (YYYY-MM-DD)")
    args = parser.parse_args()
    config = settings(Path(__file__).resolve().parents[1])
    try:
        source_manifest = sample_source(config)
        if args.step == "market":
            # same cleaning as notebook 01, so the row ids match
            clean_listings(config, source_manifest)
            snapshot = date.fromisoformat(source_manifest["snapshot_status_date"])
            market_source(config, snapshot)
            print(json.dumps(build_market_features(config), indent=2, default=str))
        else:
            result = inventory_supply_check(config, args.day)
            print(result.sort_values("inventory_count", ascending=False).head(20).to_string(index=False))
            print("Saved to", Path(config["processed_dir"]) / "inventory_supply_check.csv")
    except SourceUnavailable as error:
        raise SystemExit(f"Stopped: {error}")


if __name__ == "__main__":
    main()
