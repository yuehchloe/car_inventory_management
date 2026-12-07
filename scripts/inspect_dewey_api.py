"""Shared Dewey API access and optional export-metadata inspection."""

import argparse
from datetime import date, datetime, timezone
from getpass import getpass
import json
import os
from pathlib import Path
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


FOLDER_ID = "prj_y7dnpo87__cdst_yc9bbowcr88odtnh"


def api_json(api_key, folder_id, endpoint, params=None):
    url = f"https://api.deweydata.io/api/v1/external/data/{folder_id}{endpoint}"
    if params:
        url += "?" + urlencode(params)
    request = Request(
        url,
        headers={
            "X-API-Key": api_key.strip(),
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "car-inventory-management/0.1",
        },
    )
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def safe_http_error(error, api_key):
    """Extract an API error message without logging keys or signed URLs."""
    raw = error.read(65536)
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return "The server returned a non-JSON error response; it may come from a gateway rather than the API."
    if isinstance(payload, dict):
        details = [
            payload[field]
            for field in ("detail", "message", "error", "reason")
            if payload.get(field)
        ]
    else:
        details = [payload] if isinstance(payload, str) else []
    message = "; ".join(
        value if isinstance(value, str) else json.dumps(value) for value in details
    )
    message = message.replace(api_key, "[API key redacted]")
    message = re.sub(r"https?://[^\s\"<>]+", "[URL omitted]", message)
    return message[:1000] or "The API returned no recognized error message."


def local_api_key():
    """Read only this project's key assignment; never execute a .env file."""
    key = os.environ.get("DEWEY_API_KEY", "").strip()
    if key:
        return key
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            name, separator, value = line.partition("=")
            if separator and name.strip() == "DEWEY_API_KEY":
                key = value.strip()
                if len(key) >= 2 and key[0] == key[-1] and key[0] in "\"'":
                    key = key[1:-1]
                if key.strip():
                    return key.strip()
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder-id",
        default=FOLDER_ID,
        help="ID from this saved dataset's current Bulk API URL",
    )
    parser.add_argument(
        "--after", type=date.fromisoformat, help="Inclusive partition start, YYYY-MM-DD"
    )
    parser.add_argument(
        "--before", type=date.fromisoformat, help="Inclusive partition end, YYYY-MM-DD"
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Use DuckDB to inspect one remote Parquet file's schema",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "metadata"
        / "auto_sales_api_report.json",
        help="Local report destination; excludes the API key and signed URLs",
    )
    args = parser.parse_args()
    if args.after and args.before and args.after > args.before:
        parser.error("--after must not be later than --before")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.folder_id):
        parser.error(
            "--folder-id must be the ID after /data/ in the API URL, rather than the full URL"
        )

    api_key = local_api_key()
    if not api_key and sys.stdin.isatty():
        api_key = getpass("Dewey API key (hidden): ")
    if not api_key.strip():
        parser.error(
            "Set DEWEY_API_KEY in the project .env file or environment, or run interactively to enter it privately."
        )

    def request_json(endpoint, params=None):
        return api_json(api_key, args.folder_id, endpoint, params)

    try:
        metadata = request_json("/metadata")
        print("Saved export metadata (before any additional partition limits):")
        for field in (
            "total_files",
            "total_size",
            "partition_column",
            "partition_aggregation",
        ):
            print(f"  {field}: {metadata.get(field, 'not reported')}")
        print("  total_size is in bytes when provided by the API.")

        params = {"page": 1}
        if args.after:
            params["partition_key_after"] = args.after.isoformat()
        if args.before:
            params["partition_key_before"] = args.before.isoformat()
        listing = request_json("/files", params)
        files = listing.get("download_links", [])
        print(f"File listing: page 1 of {listing.get('total_pages', 'unknown')}")
        for item in files[:10]:
            print(
                f"  {item.get('file_name', '(unnamed)')}: {item.get('file_size_bytes', 'unknown')} bytes"
            )
        print(
            "No bulk files downloaded. File URLs and API key are not printed or saved."
        )
    except HTTPError as exc:
        detail = safe_http_error(exc, api_key)
        diagnostic = {
            "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "api_error",
            "http_status": exc.code,
            "folder_id": args.folder_id,
            "endpoint": urlsplit(exc.geturl()).path,
            "message": detail,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(diagnostic, indent=2) + "\n")
        parser.exit(
            1,
            f"Dewey API returned HTTP {exc.code}: {detail}\nDiagnostic saved to: {args.report}\n",
        )
    except URLError as exc:
        parser.exit(1, f"Could not reach Dewey: {exc.reason}\n")

    report = {
        "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        "folder_id": args.folder_id,
        "metadata": {
            field: metadata.get(field)
            for field in (
                "total_files",
                "total_size",
                "partition_column",
                "partition_aggregation",
            )
        },
        "partition_limits": {
            "after": str(args.after) if args.after else None,
            "before": str(args.before) if args.before else None,
        },
        "file_listing_page": 1,
        "total_pages": listing.get("total_pages"),
        "files_on_first_page": [
            {
                "file_name": item.get("file_name"),
                "file_size_bytes": item.get("file_size_bytes"),
            }
            for item in files
        ],
        "schema": None,
    }

    def save_report():
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")

    # Keep metadata available even if the optional remote schema check fails.
    save_report()
    print(f"Inspection report saved to: {args.report}")

    if args.schema:
        parquet_files = [
            item
            for item in files
            if str(item.get("file_name", "")).lower().endswith((".parquet", ".parq"))
        ]
        if not parquet_files:
            parser.exit(
                1,
                "No Parquet files were identified on this page. Check the export format and partition limits.\n",
            )
        url = parquet_files[0].get("link", "")
        if urlsplit(url).scheme != "https":
            parser.exit(1, "The API did not return an HTTPS file URL.\n")
        try:
            import duckdb
        except ModuleNotFoundError:
            parser.exit(
                1,
                "Schema inspection requires DuckDB. From the project root, run: .venv/bin/python -m pip install -r requirements.txt\n",
            )
        temp_dir = Path(__file__).resolve().parents[1] / ".cache" / "duckdb"
        temp_dir.mkdir(parents=True, exist_ok=True)
        # Request only the first file's schema; do not fetch the full export.
        with duckdb.connect(
            config={
                "memory_limit": "2GB",
                "threads": 4,
                "temp_directory": str(temp_dir),
            }
        ) as con:
            try:
                con.install_extension("httpfs")
                con.load_extension("httpfs")
                relation = con.read_parquet(url)
                print("First file's columns and types:")
                report["schema_file"] = parquet_files[0].get("file_name")
                report["schema"] = []
                for name, dtype in zip(relation.columns, relation.types):
                    print(f"  {name}: {dtype}")
                    report["schema"].append({"name": name, "type": str(dtype)})
                save_report()
            except duckdb.Error:
                # DuckDB errors can include signed file URLs; keep those out of logs.
                parser.exit(
                    1,
                    "Remote schema inspection failed. Check connectivity, httpfs installation, and the export format. Re-run to obtain a fresh file URL.\n",
                )


if __name__ == "__main__":
    main()
