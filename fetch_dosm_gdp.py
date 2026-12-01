"""
Fetch Malaysia quarterly nominal GDP data from OpenDOSM.
Dataset: gdp_qtr_nominal
Source: https://open.dosm.gov.my/data-catalogue/gdp_qtr_nominal

Usage:
    python fetch_dosm_gdp.py

Saves output to: data/gdp_qtr_nominal.csv
"""

import os
import requests
import pandas as pd

# OpenDOSM public API — paginated JSON endpoint
API_URL = "https://api.data.gov.my/data-catalogue"
DATASET_ID = "gdp_qtr_nominal"
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "gdp_qtr_nominal.csv")

LIMIT = 1000  # records per page


def fetch_all_records(dataset_id: str) -> list:
    """Fetch all records from the OpenDOSM catalogue endpoint with pagination."""
    records = []
    offset = 0

    print(f"Fetching dataset '{dataset_id}' from OpenDOSM API...")

    while True:
        params = {
            "id": dataset_id,
            "limit": LIMIT,
            "offset": offset,
        }
        resp = requests.get(API_URL, params=params, timeout=30)
        resp.raise_for_status()

        payload = resp.json()

        # The API may return a list directly or wrap in a data key
        if isinstance(payload, list):
            batch = payload
        elif isinstance(payload, dict):
            batch = payload.get("data", payload.get("result", payload.get("records", [])))
        else:
            batch = []

        if not batch:
            break

        records.extend(batch)
        print(f"  Retrieved {len(records)} records so far (offset={offset})...")

        if len(batch) < LIMIT:
            break  # last page

        offset += LIMIT

    return records


def main():
    records = fetch_all_records(DATASET_ID)

    if not records:
        print("ERROR: No records returned. Check the API endpoint or dataset ID.")
        return

    df = pd.DataFrame(records)
    print(f"\nTotal records fetched: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head().to_string())

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
