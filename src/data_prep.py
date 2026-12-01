"""
Phase 2 — Loading and cleaning both data sources.

Exports:
    load_malaysia_annual(csv_path)  -> cleaned 52-row annual DataFrame (Kaggle)
    load_dosm_quarterly(csv_path)   -> cleaned quarterly DataFrame (OpenDOSM)
    dosm_annual_sum(quarterly_df)   -> annual GDP totals (complete years only)

Cleaning log
------------
Source 1 (Kaggle annual):
  - All column headers have leading/trailing whitespace → stripped on read.
  - String cells have leading/trailing whitespace → stripped.
  - Filtered to Country == 'malaysia'; CountryID == 458 asserted.
  - Row count == 52 is a file-version check (not a permanent invariant).
  - Years 1970–2021, no gaps, no duplicates.
  - Missing values: 'Changes in inventories' is NaN for year 1970 only.
    Not replaced with zero — negative inventory changes are legitimate values.
  - Dropped constant metadata: Country, CountryID, Currency.
  - Dropped AMA exchange rate (duplicate of IMF based exchange rate per plan).
  - Year retained as alignment column.

Source 2 (OpenDOSM quarterly):
  - date column parsed as datetime; year (int) and quarter (1–4) extracted.
  - No missing values confirmed by assertion.
  - 47 abs records (Q1 2015 – Q3 2026) is a fetch-version check.
  - Full DataFrame (all three series) persisted.

Annual sum (from Source 2):
  - Only years where all 4 quarters are present are included.
  - 2026 is a known partial year (only Q1–Q3 available) → flagged and excluded.
"""

if __name__ == "__main__":
    raise SystemExit("Historical fixed-version loader. Run python src/pca_nn.py for the current data audit and forecast.")

import os
import sys
import pandas as pd


# ---------------------------------------------------------------------------
# Source 1 — Kaggle annual data
# ---------------------------------------------------------------------------

def load_malaysia_annual(csv_path: str) -> pd.DataFrame:
    """Load, clean, and return the Malaysia-only annual DataFrame from Kaggle.

    Parameters
    ----------
    csv_path : str
        Path to 'Global Economy Indicators.csv'.

    Returns
    -------
    pd.DataFrame
        Cleaned 52-row DataFrame with Year as alignment column.
        Missing values are NOT filled — NaN is preserved intentionally.

    File-version check
    ------------------
    Assert row count == 52 reflects the specific Kaggle file version used
    (1970–2021). This will need updating if a newer file is substituted.
    """
    df = pd.read_csv(csv_path)

    # Strip whitespace from all column headers (source file has leading spaces)
    df.columns = [c.strip() for c in df.columns]

    # Strip whitespace from all string/object columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    # Filter to Malaysia rows
    mask = df["Country"].str.lower() == "malaysia"
    df = df[mask].copy()

    # Assert CountryID == 458 for every matched row
    bad_ids = df[df["CountryID"] != 458]
    if not bad_ids.empty:
        raise AssertionError(
            f"Expected CountryID == 458 for all Malaysia rows; "
            f"found unexpected IDs: {bad_ids['CountryID'].unique().tolist()}"
        )

    # File-version check — 52 rows covers 1970–2021 for this specific file
    assert len(df) == 52, (
        f"File-version check failed: expected 52 Malaysia rows, got {len(df)}. "
        "If the source file was updated, review year coverage and update this assertion."
    )

    # Year coverage: 1970–2021, no gaps, no duplicates
    df = df.sort_values("Year").reset_index(drop=True)
    expected_years = list(range(1970, 2022))
    actual_years = df["Year"].tolist()
    assert actual_years == expected_years, (
        f"Year coverage mismatch. Expected 1970–2021 with no gaps/duplicates. "
        f"Got: {actual_years}"
    )

    # Assert GDP is positive and finite for all rows
    gdp_col = "Gross Domestic Product (GDP)"
    assert (df[gdp_col] > 0).all() and df[gdp_col].notna().all(), (
        "GDP column contains non-positive or missing values."
    )

    # Assert IMF based exchange rate is present (AMA will be dropped below)
    assert "IMF based exchange rate" in df.columns, (
        "Expected column 'IMF based exchange rate' not found."
    )

    # Log missing values per column
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("[Source 1] No missing values detected.")
    else:
        print("[Source 1] Missing values per column:")
        for col, n in missing.items():
            print(f"  {col!r}: {n} missing")
            # Document the known case
            if col == "Changes in inventories" and n == 1:
                yr = df.loc[df["Changes in inventories"].isna(), "Year"].iloc[0]
                print(f"    ^ Known blank: year {yr}. Not filled — negative values are legitimate.")

    # Drop constant metadata and duplicate exchange rate column
    cols_to_drop = ["Country", "CountryID", "Currency", "AMA exchange rate"]
    df = df.drop(columns=cols_to_drop)

    # Confirm AMA exchange rate is gone
    assert "AMA exchange rate" not in df.columns
    # Confirm IMF based exchange rate is still present
    assert "IMF based exchange rate" in df.columns

    return df


# ---------------------------------------------------------------------------
# Source 2 — OpenDOSM quarterly data
# ---------------------------------------------------------------------------

def load_dosm_quarterly(csv_path: str) -> pd.DataFrame:
    """Load, clean, and return the full OpenDOSM quarterly DataFrame.

    Parameters
    ----------
    csv_path : str
        Path to 'gdp_qtr_nominal.csv'.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with all three series (abs, growth_yoy, growth_qoq).
        Added columns: year (int), quarter (1–4).

    Fetch-version check
    -------------------
    Assert 47 abs records covering Q1 2015 – Q3 2026 reflects the specific
    fetch used in this project. Re-run fetch_dosm_gdp.py to refresh.
    """
    df = pd.read_csv(csv_path, parse_dates=["date"])

    # Extract year and quarter from date
    df["year"] = df["date"].dt.year.astype(int)
    df["quarter"] = df["date"].dt.quarter.astype(int)

    # Assert no missing values in any column
    assert df.isnull().sum().sum() == 0, (
        f"Unexpected missing values in DOSM quarterly data:\n{df.isnull().sum()}"
    )

    # Fetch-version check — 47 abs records for this specific fetch
    abs_df = df[df["series"] == "abs"]
    assert len(abs_df) == 47, (
        f"Fetch-version check failed: expected 47 'abs' records, got {len(abs_df)}. "
        "Re-run fetch_dosm_gdp.py if data was refreshed."
    )

    print(f"[Source 2] Loaded {len(df)} rows total "
          f"({df['series'].value_counts().to_dict()}).")

    return df


# ---------------------------------------------------------------------------
# Annual sum from Source 2
# ---------------------------------------------------------------------------

def dosm_annual_sum(quarterly_df: pd.DataFrame) -> pd.DataFrame:
    """Compute annual GDP totals from the OpenDOSM abs series.

    Only years where all four quarters are present are included.
    Partial years (e.g., 2026 which has only Q1–Q3) are flagged and excluded.

    Parameters
    ----------
    quarterly_df : pd.DataFrame
        Output of load_dosm_quarterly().

    Returns
    -------
    pd.DataFrame
        Columns: year (int), gdp_rm_million (float).
        Only complete years (4 quarters present).
    """
    abs_df = quarterly_df[quarterly_df["series"] == "abs"].copy()

    # Count quarters per year
    quarter_counts = abs_df.groupby("year")["quarter"].count()

    partial_years = quarter_counts[quarter_counts < 4].index.tolist()
    complete_years = quarter_counts[quarter_counts == 4].index.tolist()

    if partial_years:
        print(f"[dosm_annual_sum] Partial years excluded (fewer than 4 quarters): "
              f"{partial_years}")

    annual = (
        abs_df[abs_df["year"].isin(complete_years)]
        .groupby("year", as_index=False)["value"]
        .sum()
        .rename(columns={"value": "gdp_rm_million"})
        .sort_values("year")
        .reset_index(drop=True)
    )

    # Sanity: only complete years in output
    assert annual["year"].isin(complete_years).all()

    print(f"[dosm_annual_sum] Annual sums computed for {len(annual)} complete years "
          f"({annual['year'].min()}–{annual['year'].max()}).")

    return annual


# ---------------------------------------------------------------------------
# __main__ — cross-source unit check and CSV persistence
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pathlib

    DATA_DIR = pathlib.Path("data")
    OUT_DIR = pathlib.Path("outputs")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load both sources ---
    print("\n=== Loading Source 1: Kaggle annual ===")
    annual_df = load_malaysia_annual(DATA_DIR / "Global Economy Indicators.csv")
    print(f"[Source 1] Shape after cleaning: {annual_df.shape}")

    print("\n=== Loading Source 2: OpenDOSM quarterly ===")
    dosm_df = load_dosm_quarterly(DATA_DIR / "gdp_qtr_nominal.csv")

    print("\n=== Computing DOSM annual sum ===")
    dosm_sum_df = dosm_annual_sum(dosm_df)

    # --- Cross-source unit check (overlap 2015–2021) ---
    print("\n=== Cross-source unit check (overlap years 2015–2021) ===")
    gdp_col = "Gross Domestic Product (GDP)"
    overlap_years = list(range(2015, 2022))

    src1_overlap = (
        annual_df[annual_df["Year"].isin(overlap_years)][["Year", gdp_col]]
        .set_index("Year")
    )
    src2_overlap = dosm_sum_df[dosm_sum_df["year"].isin(overlap_years)].set_index("year")

    print(f"{'Year':>6}  {'Source1 GDP':>18}  {'Source2 RM million':>20}  {'Ratio (S1/S2)':>14}")
    print("-" * 65)
    for yr in overlap_years:
        if yr in src1_overlap.index and yr in src2_overlap.index:
            s1 = src1_overlap.loc[yr, gdp_col]
            s2 = src2_overlap.loc[yr, "gdp_rm_million"]
            ratio = s1 / s2 if s2 != 0 else float("nan")
            print(f"{yr:>6}  {s1:>18.3e}  {s2:>20.3f}  {ratio:>14.4f}")

    print(
        "\nInterpretation: Ratios ~240,000-256,000 indicate Source 1 GDP is NOT in "
        "RM million — it appears to be in base MYR (or USD), not scaled to millions. "
        "Source 1 GDP / Source 2 ~= 250,000 means Source 1 is ~250,000x larger per unit. "
        "Assumption A1 is NOT confirmed — Source 1 GDP units differ from RM million. "
        "Phase 3+ must NOT mix the two scales directly without a unit conversion."
    )

    # --- Persist cleaned outputs ---
    annual_out = OUT_DIR / "malaysia_clean.csv"
    dosm_qtr_out = OUT_DIR / "dosm_quarterly_clean.csv"
    dosm_ann_out = OUT_DIR / "dosm_annual_sum.csv"

    annual_df.to_csv(annual_out, index=False)
    dosm_df.to_csv(dosm_qtr_out, index=False)
    dosm_sum_df.to_csv(dosm_ann_out, index=False)

    print(f"\n=== Outputs saved ===")
    print(f"  {annual_out}  ({len(annual_df)} rows)")
    print(f"  {dosm_qtr_out}  ({len(dosm_df)} rows)")
    print(f"  {dosm_ann_out}  ({len(dosm_sum_df)} rows)")
    print("\nPhase 2 complete — all assertions passed.")
