"""2020-onward sales sampling, cleaning, labels, temporal splits, and baseline models.
The target is conditional on an observed inferred sale, not all incoming inventory.
"""

from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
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
NUMERIC = ["log_first_price", "vehicle_age", "listing_year", "month_sin", "month_cos"]
FEATURES = NUMERIC + CATEGORICAL + ["listing_month"]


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
        "reporting_lag_days": 7,
        "train_start": "2020-01-01",
        "train_end": "2023-11-01",
        "validation_start": "2024-01-01",
        "validation_end": "2024-11-01",
        "test_start": "2025-01-01",
        "test_end": "2026-01-01",
        "train_limit": 200000,
        "validation_limit": 50000,
        "test_limit": 50000,
        "cache_dir": str(root / "data/cache/auto_sales_2020_onward"),
        "processed_dir": str(root / "data/processed/chloe_2020_onward"),
        "artifact_dir": str(root / "artifacts/chloe_2020_onward"),
    }


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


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


def clean_and_split(config, source_manifest):
    """Clean the frozen sample, resolve episodes, and split with label-availability checks."""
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
        cats = ", ".join(
            f"coalesce(nullif(upper(trim(e.{c})),''),'__MISSING__') AS {c}"
            for c in CATEGORICAL
        )
        query = f"""WITH unique_episodes AS (
            SELECT e.* FROM eligible e JOIN episode_counts g USING(PSEUDO_VIN,WEBSITE_ID,OPPORTUNITY_START_DATE)
            WHERE g.label_values=1
            QUALIFY row_number() OVER (PARTITION BY PSEUDO_VIN,WEBSITE_ID,OPPORTUNITY_START_DATE
                ORDER BY STATUS_CHANGE_DATE, DOM_ACTIVE, md5(to_json(e)))=1
        ) SELECT
            md5(to_json(struct_pack(vin := PSEUDO_VIN, site := WEBSITE_ID, started := OPPORTUNITY_START_DATE))) AS row_id,
            PSEUDO_VIN, WEBSITE_ID, OPPORTUNITY_START_DATE, STATUS_CHANGE_DATE,
            STATUS_CHANGE_DATE + INTERVAL {lag} DAY AS label_available_date,
            CAST(DOM_ACTIVE AS BIGINT) AS DOM_ACTIVE, target,
            CASE WHEN isfinite(FIRST_LISTED_PRICE) AND FIRST_LISTED_PRICE>0
                 THEN FIRST_LISTED_PRICE ELSE NULL END AS first_listed_price,
            CASE WHEN isfinite(FIRST_LISTED_PRICE) AND FIRST_LISTED_PRICE>0
                 THEN ln(1+FIRST_LISTED_PRICE) ELSE NULL END AS log_first_price,
            CASE WHEN isfinite(VEHICLE_YEAR) AND VEHICLE_YEAR = floor(VEHICLE_YEAR)
                      AND VEHICLE_YEAR BETWEEN 1900 AND year(OPPORTUNITY_START_DATE)+1
                 THEN year(OPPORTUNITY_START_DATE)-VEHICLE_YEAR ELSE NULL END AS vehicle_age,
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
            ELSE NULL END AS split FROM clean_labeled""")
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
        years = con.sql(
            "SELECT listing_year,count(*),avg(target) FROM clean_labeled GROUP BY 1 ORDER BY 1"
        ).fetchall()
        missing = con.sql(
            "SELECT avg(CAST(log_first_price IS NULL AS INTEGER)),avg(CAST(vehicle_age IS NULL AS INTEGER)) FROM clean_labeled"
        ).fetchall()[0]
    result = {
        "status": "cleaned",
        "source_snapshot_status_date": str(asof),
        "config": config,
        "cleaning_audit": audit,
        "split_summary": split_summary,
        "VIN_overlap_rows_removed": overlapping_rows,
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
        ],
        "scope_limit": "Only recorded inferred sales are observed. Excluding recent listings does not correct sold-only selection bias.",
        "timing_assumptions": [
            "FIRST_LISTED_PRICE represents price at opportunity start; confirm in provider dictionary",
            "Seven-day reporting lag is a conservative assumption; not a verified field definition",
        ],
        "files": {p.name: sha256(p) for p in output.glob("*.parquet")},
    }
    save_json(output / "cleaning_report.json", result)
    return result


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
    }


def build_preprocessors():
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

    def encoder():
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=30,
            max_categories=200,
            sparse_output=True,
            dtype=np.float64,
        )

    linear = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="median",
                                add_indicator=True,
                                keep_empty_features=True,
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUMERIC,
            ),
            ("category", encoder(), CATEGORICAL),
        ],
        sparse_threshold=1.0,
    )
    nb = ColumnTransformer(
        [
            (
                "numeric_bins",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        (
                            "bins",
                            KBinsDiscretizer(
                                n_bins=5,
                                encode="onehot",
                                strategy="quantile",
                                quantile_method="inverted_cdf",
                                subsample=200000,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
                ["log_first_price", "vehicle_age", "listing_year"],
            ),
            ("category", encoder(), CATEGORICAL + ["listing_month"]),
        ],
        sparse_threshold=1.0,
    )
    return {"logistic_regression": linear, "bernoulli_naive_bayes": nb}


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


def train_models(frames, config, progress=print):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.base import clone
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.naive_bayes import BernoulliNB
    from sklearn.pipeline import Pipeline
    from threadpoolctl import threadpool_limits

    validate_splits(frames, config)
    artifact = Path(config["artifact_dir"])
    artifact.mkdir(parents=True, exist_ok=True)
    x = {name: frame[FEATURES] for name, frame in frames.items()}
    y = {name: frame.target.astype(int).to_numpy() for name, frame in frames.items()}
    models, thresholds, search, evaluation = {}, {}, [], []
    preprocessors = build_preprocessors()
    for family, preprocessor in preprocessors.items():
        # Imputation, categories, scaling, and quantile bins see training rows only.
        transformed_train = preprocessor.fit_transform(x["train"])
        transformed_val = preprocessor.transform(x["validation"])
        if family == "logistic_regression":
            candidates = [
                LogisticRegression(
                    C=c,
                    class_weight=w,
                    solver="liblinear",
                    max_iter=2000,
                    random_state=config["seed"],
                )
                for c in (0.1, 1.0, 10.0)
                for w in (None, "balanced")
            ]
        else:
            candidates = [BernoulliNB(alpha=a, binarize=None) for a in (0.1, 1.0, 10.0)]
        best_score, best_model = -1, None
        for candidate in candidates:
            with threadpool_limits(limits=4):
                candidate.fit(transformed_train, y["train"])
                prob = candidate.predict_proba(transformed_val)[:, 1]
            ap = float(average_precision_score(y["validation"], prob))
            params = {
                k: v
                for k, v in candidate.get_params().items()
                if k in ("C", "class_weight", "alpha")
            }
            search.append(
                {
                    "model": family,
                    "parameters": json.dumps(params),
                    "validation_average_precision": ap,
                }
            )
            progress(f"{family} {params}: validation AP={ap:.4f}", flush=True)
            if ap > best_score:
                best_score, best_model = ap, candidate
        model = Pipeline([("preprocess", preprocessor), ("classifier", best_model)])
        models[family] = model
        thresholds[family] = best_f1_threshold(
            y["validation"], model.predict_proba(x["validation"])[:, 1]
        )
    # Most-frequent baseline has hard majority decisions; prior baseline has a
    # validation-tuned threshold. Both have a constant ranking score.
    for strategy in ("most_frequent", "prior"):
        name = f"dummy_{strategy}"
        models[name] = DummyClassifier(
            strategy=strategy, random_state=config["seed"]
        ).fit(x["train"], y["train"])
        thresholds[name] = (
            0.5
            if strategy == "most_frequent"
            else best_f1_threshold(
                y["validation"], models[name].predict_proba(x["validation"])[:, 1]
            )
        )
    probabilities = {}
    # Hyperparameters and thresholds have been frozen before test scores are read.
    for name, model in models.items():
        probabilities[name] = {}
        for split in ("validation", "test"):
            prob = model.predict_proba(x[split])[:, 1]
            probabilities[name][split] = prob
            evaluation.append(
                {
                    "model": name,
                    "split": split,
                    **score_predictions(y[split], prob, thresholds[name]),
                }
            )
        joblib.dump(model, artifact / f"{name}.joblib", compress=3)
    metrics, search_frame = pd.DataFrame(evaluation), pd.DataFrame(search)
    metrics.to_csv(artifact / "metrics.csv", index=False)
    search_frame.to_csv(artifact / "validation_search.csv", index=False)
    save_json(
        artifact / "run_config.json",
        {
            "config": config,
            "thresholds": thresholds,
            "selection_metric": "validation average precision (AP), not trapezoidal PR area",
            "threshold_metric": "validation F1 only",
            "features": FEATURES,
        },
    )
    return {
        "models": models,
        "thresholds": thresholds,
        "metrics": metrics,
        "search": search_frame,
        "probabilities": probabilities,
        "y": y,
    }


def plot_results(results, config):
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import PrecisionRecallDisplay, ConfusionMatrixDisplay

    artifact = Path(config["artifact_dir"])
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ("logistic_regression", "bernoulli_naive_bayes"):
        PrecisionRecallDisplay.from_predictions(
            results["y"]["test"],
            results["probabilities"][name]["test"],
            name=name,
            ax=ax,
        )
    ax.axhline(
        np.mean(results["y"]["test"]),
        color="gray",
        linestyle="--",
        label="Test prevalence",
    )
    ax.set_title("Held-out observed sales: precision–recall")
    ax.legend()
    fig.tight_layout()
    fig.savefig(artifact / "precision_recall.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, ax in zip(("logistic_regression", "bernoulli_naive_bayes"), axes):
        predicted = (
            results["probabilities"][name]["test"] >= results["thresholds"][name]
        )
        ConfusionMatrixDisplay.from_predictions(
            results["y"]["test"], predicted, ax=ax, colorbar=False
        )
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(artifact / "confusion_matrices.png", dpi=160)
    plt.close(fig)
    model = results["models"]["logistic_regression"]
    names = model.named_steps["preprocess"].get_feature_names_out()
    coefs = model.named_steps["classifier"].coef_[0]
    top = np.argsort(np.abs(coefs))[-20:]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(np.asarray(names)[top], coefs[top])
    ax.set_xlabel("Log-odds coefficient")
    ax.set_title("Largest logistic coefficients (association, not causation)")
    fig.tight_layout()
    fig.savefig(artifact / "logistic_coefficients.png", dpi=160)
    plt.close(fig)
    return [
        artifact / name
        for name in (
            "precision_recall.png",
            "confusion_matrices.png",
            "logistic_coefficients.png",
        )
    ]
