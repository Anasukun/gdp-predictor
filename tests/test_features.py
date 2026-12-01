"""
Phase 8 — Integration tests for src/features.py.

Covers:
  - build_features(): 50 rows, year range, FEATURE_COLS present, no t+1 leakage
  - get_splits(): 35/10/5 row counts, total == 50, max train year == 2006
  - build_inference_row(): returns 1-row DataFrame with FEATURE_COLS columns
  - build_inference_row() with override: GDP_t and GDP_t1 == override value
"""

import pathlib
import pytest
import pandas as pd

from src.data_prep import load_malaysia_annual
from src.features import build_features, get_splits, build_inference_row, FEATURE_COLS

ANNUAL_CSV = pathlib.Path("data/Global Economy Indicators.csv")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def annual_df():
    return load_malaysia_annual(str(ANNUAL_CSV))


@pytest.fixture(scope="module")
def features_df(annual_df):
    return build_features(annual_df)


# ---------------------------------------------------------------------------
# build_features() tests
# ---------------------------------------------------------------------------

class TestBuildFeatures:

    def test_exactly_50_rows(self, features_df):
        """build_features() must return exactly 50 labeled rows."""
        assert len(features_df) == 50, (
            f"Expected 50 rows, got {len(features_df)}"
        )

    def test_min_year(self, features_df):
        """Minimum target year must be 1972."""
        assert features_df["Year"].min() == 1972, (
            f"Expected min Year == 1972, got {features_df['Year'].min()}"
        )

    def test_max_year(self, features_df):
        """Maximum target year must be 2021."""
        assert features_df["Year"].max() == 2021, (
            f"Expected max Year == 2021, got {features_df['Year'].max()}"
        )

    def test_feature_cols_all_present(self, features_df):
        """All FEATURE_COLS must be columns in the DataFrame."""
        for col in FEATURE_COLS:
            assert col in features_df.columns, (
                f"FEATURE_COL '{col}' not found in features_df columns."
            )

    def test_year_column_present(self, features_df):
        """'Year' must be present as an alignment column."""
        assert "Year" in features_df.columns, (
            "'Year' column not found in features_df."
        )

    def test_gdp_next_not_in_feature_cols(self):
        """'GDP_next' (the target label) must NOT appear in FEATURE_COLS."""
        assert "GDP_next" not in FEATURE_COLS, (
            "'GDP_next' (t+1 label) must not be in FEATURE_COLS — this would be leakage."
        )


# ---------------------------------------------------------------------------
# get_splits() tests
# ---------------------------------------------------------------------------

class TestGetSplits:

    def test_train_row_count(self, features_df):
        train, val, holdout, _ = get_splits(features_df)
        assert len(train) == 35, f"Expected 35 train rows, got {len(train)}"

    def test_val_row_count(self, features_df):
        train, val, holdout, _ = get_splits(features_df)
        assert len(val) == 10, f"Expected 10 val rows, got {len(val)}"

    def test_holdout_row_count(self, features_df):
        train, val, holdout, _ = get_splits(features_df)
        assert len(holdout) == 5, f"Expected 5 holdout rows, got {len(holdout)}"

    def test_total_equals_50(self, features_df):
        train, val, holdout, _ = get_splits(features_df)
        total = len(train) + len(val) + len(holdout)
        assert total == 50, (
            f"train + val + holdout must be 50, got {total}."
        )

    def test_train_max_year(self, features_df):
        """Training split must end at year 2006 (no future data leaks into training)."""
        train, _, _, _ = get_splits(features_df)
        assert train["Year"].max() == 2006, (
            f"Training split max Year must be 2006, got {train['Year'].max()}"
        )


# ---------------------------------------------------------------------------
# build_inference_row() tests
# ---------------------------------------------------------------------------

class TestBuildInferenceRow:

    def test_returns_one_row(self, annual_df):
        """build_inference_row() must return a 1-row DataFrame."""
        row = build_inference_row(annual_df, year=2021)
        assert len(row) == 1, (
            f"Expected 1 row from build_inference_row, got {len(row)}"
        )

    def test_has_feature_cols(self, annual_df):
        """The returned row must have exactly FEATURE_COLS as columns."""
        row = build_inference_row(annual_df, year=2021)
        for col in FEATURE_COLS:
            assert col in row.columns, (
                f"FEATURE_COL '{col}' missing from build_inference_row output."
            )

    def test_override_sets_gdp_t(self, annual_df):
        """With predicted_gdp_override, GDP_t must equal the override value."""
        override_val = 999e9
        row = build_inference_row(annual_df, year=2021, predicted_gdp_override=override_val)
        assert row["GDP_t"].iloc[0] == override_val, (
            f"Expected GDP_t == {override_val}, got {row['GDP_t'].iloc[0]}"
        )

    def test_override_sets_gdp_t1(self, annual_df):
        """With predicted_gdp_override, GDP_t1 must equal the override value."""
        override_val = 999e9
        row = build_inference_row(annual_df, year=2021, predicted_gdp_override=override_val)
        assert row["GDP_t1"].iloc[0] == override_val, (
            f"Expected GDP_t1 == {override_val}, got {row['GDP_t1'].iloc[0]}"
        )
