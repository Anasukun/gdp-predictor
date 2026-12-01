"""
Phase 8 — Integration tests for src/data_prep.py.

Covers:
  - load_malaysia_annual(): row count, year coverage, GDP quality, known null
  - load_dosm_quarterly(): no missing values, three distinct series values
  - dosm_annual_sum(): only complete years (2026 must NOT be present)
"""

import math
import pathlib
import pytest
import pandas as pd

from src.data_prep import load_malaysia_annual, load_dosm_quarterly, dosm_annual_sum

ANNUAL_CSV = pathlib.Path("data/Global Economy Indicators.csv")
QUARTERLY_CSV = pathlib.Path("data/gdp_qtr_nominal.csv")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def annual_df():
    return load_malaysia_annual(str(ANNUAL_CSV))


@pytest.fixture(scope="module")
def quarterly_df():
    return load_dosm_quarterly(str(QUARTERLY_CSV))


@pytest.fixture(scope="module")
def annual_sum_df(quarterly_df):
    return dosm_annual_sum(quarterly_df)


# ---------------------------------------------------------------------------
# load_malaysia_annual() tests
# ---------------------------------------------------------------------------

class TestLoadMalaysiaAnnual:

    def test_row_count(self, annual_df):
        """load_malaysia_annual() must return exactly 52 rows."""
        assert len(annual_df) == 52, (
            f"Expected 52 rows, got {len(annual_df)}"
        )

    def test_years_complete_range(self, annual_df):
        """Years must span 1970–2021 with no gaps."""
        expected = set(range(1970, 2022))
        actual = set(annual_df["Year"])
        assert actual == expected, (
            f"Year set mismatch. Missing: {expected - actual}. "
            f"Extra: {actual - expected}."
        )

    def test_no_duplicate_years(self, annual_df):
        """No year appears more than once."""
        duplicates = annual_df[annual_df.duplicated(subset="Year")]
        assert duplicates.empty, (
            f"Duplicate years found: {duplicates['Year'].tolist()}"
        )

    def test_gdp_positive_finite(self, annual_df):
        """GDP column must be positive and finite for all 52 rows."""
        gdp = annual_df["Gross Domestic Product (GDP)"]
        assert gdp.notna().all(), "GDP column contains NaN values."
        assert (gdp > 0).all(), "GDP column contains non-positive values."
        assert all(math.isfinite(v) for v in gdp), (
            "GDP column contains non-finite values (inf or nan)."
        )

    def test_changes_in_inventories_null_at_1970(self, annual_df):
        """'Changes in inventories' must be NaN for year 1970 and present for all other years."""
        col = "Changes in inventories"
        assert col in annual_df.columns, f"Column '{col}' not found."

        # Exactly 1 null expected
        null_rows = annual_df[annual_df[col].isna()]
        assert len(null_rows) == 1, (
            f"Expected exactly 1 null in '{col}', found {len(null_rows)}."
        )

        # That null must be for year 1970
        null_year = null_rows["Year"].iloc[0]
        assert null_year == 1970, (
            f"Expected null in '{col}' at year 1970, got year {null_year}."
        )


# ---------------------------------------------------------------------------
# load_dosm_quarterly() tests
# ---------------------------------------------------------------------------

class TestLoadDosmQuarterly:

    def test_no_missing_values(self, quarterly_df):
        """Quarterly DataFrame must have zero missing values."""
        total_nulls = quarterly_df.isnull().sum().sum()
        assert total_nulls == 0, (
            f"Expected 0 missing values, found {total_nulls}."
        )

    def test_three_distinct_series(self, quarterly_df):
        """Must contain exactly three distinct series values."""
        expected = {"abs", "growth_yoy", "growth_qoq"}
        actual = set(quarterly_df["series"].unique())
        assert actual == expected, (
            f"Expected series {expected}, got {actual}."
        )


# ---------------------------------------------------------------------------
# dosm_annual_sum() tests
# ---------------------------------------------------------------------------

class TestDosmAnnualSum:

    def test_only_complete_years(self, annual_sum_df):
        """dosm_annual_sum() must include only years where all 4 quarters contributed."""
        # Recompute quarter counts from the raw quarterly data to cross-check
        qdf = load_dosm_quarterly(str(QUARTERLY_CSV))
        abs_df = qdf[qdf["series"] == "abs"]
        quarter_counts = abs_df.groupby("year")["quarter"].count()
        incomplete_years = quarter_counts[quarter_counts < 4].index.tolist()

        returned_years = set(annual_sum_df["year"].tolist())
        for yr in incomplete_years:
            assert yr not in returned_years, (
                f"Partial year {yr} must not appear in dosm_annual_sum output, "
                f"but it was found."
            )

    def test_2026_not_in_result(self, annual_sum_df):
        """2026 is a known partial year (only Q1–Q3 available) and must be excluded."""
        assert 2026 not in set(annual_sum_df["year"]), (
            "2026 is a partial year but was found in dosm_annual_sum output."
        )
