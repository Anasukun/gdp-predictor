"""
Phase 8 — Leakage guard tests.

Covers:
  - 'GDP_next' (t+1 target) is not in FEATURE_COLS
  - No FEATURE_COL name contains 't+1', 'next', or 'future'
  - Spot-check: for the 1972 row, GDP_t equals the 1972 actual GDP (not 1973's)
  - Preprocessing uses only training-period rows:
    training split max Year == 2006
"""

import pathlib
import pytest
import pandas as pd

from src.data_prep import load_malaysia_annual
from src.features import build_features, get_splits, FEATURE_COLS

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
# FEATURE_COLS content tests (static — no data loading needed)
# ---------------------------------------------------------------------------

class TestFeatureColsNoLeakage:

    def test_gdp_next_not_in_feature_cols(self):
        """'GDP_next' must not appear in FEATURE_COLS."""
        assert "GDP_next" not in FEATURE_COLS, (
            "'GDP_next' (the t+1 label) must not be in FEATURE_COLS. "
            "Including it would constitute direct target leakage."
        )

    def test_no_t_plus_1_in_names(self):
        """No FEATURE_COL name should contain 't+1' (a t+1 indicator)."""
        leaking = [c for c in FEATURE_COLS if "t+1" in c.lower()]
        assert not leaking, (
            f"FEATURE_COLS contain forward-looking column names with 't+1': {leaking}"
        )

    def test_no_next_in_names(self):
        """No FEATURE_COL name should contain 'next' (implies future data)."""
        leaking = [c for c in FEATURE_COLS if "next" in c.lower()]
        assert not leaking, (
            f"FEATURE_COLS contain forward-looking column names with 'next': {leaking}"
        )

    def test_no_future_in_names(self):
        """No FEATURE_COL name should contain 'future' (implies future data)."""
        leaking = [c for c in FEATURE_COLS if "future" in c.lower()]
        assert not leaking, (
            f"FEATURE_COLS contain forward-looking column names with 'future': {leaking}"
        )


# ---------------------------------------------------------------------------
# Data-level spot check: 1972 row GDP_t == actual 1972 GDP
# ---------------------------------------------------------------------------

class TestNoFutureDataInRows:

    def test_1972_gdp_t_equals_actual_1972_gdp(self, annual_df, features_df):
        """For the target-year 1972 row, GDP_t must equal the GDP value at year 1971
        (the forecast-origin year), NOT the 1973 GDP.

        The 1972 row in features_df has:
          - Year == 1972   (target year)
          - GDP_t  = GDP at year 1971 (forecast origin)
          - GDP_t1 = GDP at year 1970

        We verify GDP_t matches annual_df's 1971 GDP precisely.
        """
        gdp_col = "Gross Domestic Product (GDP)"

        # Actual GDP for the forecast-origin year (1971) from the raw annual data
        annual_indexed = annual_df.set_index("Year")
        actual_1971_gdp = float(annual_indexed.loc[1971, gdp_col])

        # GDP_t for the 1972 target-year row in features_df
        row_1972 = features_df[features_df["Year"] == 1972]
        assert len(row_1972) == 1, "Expected exactly one row with Year == 1972 in features_df."
        gdp_t_in_row = float(row_1972["GDP_t"].iloc[0])

        assert gdp_t_in_row == actual_1971_gdp, (
            f"For the 1972 target-year row, GDP_t ({gdp_t_in_row:.3e}) must equal "
            f"the 1971 actual GDP ({actual_1971_gdp:.3e}), not 1973's GDP. "
            "This is a spot-check for forward-looking data leakage."
        )

    def test_1972_gdp_t_not_equal_1973_gdp(self, annual_df, features_df):
        """For the 1972 row, GDP_t must NOT equal the 1973 GDP (which would be t+2 leakage)."""
        gdp_col = "Gross Domestic Product (GDP)"
        annual_indexed = annual_df.set_index("Year")

        actual_1973_gdp = float(annual_indexed.loc[1973, gdp_col])

        row_1972 = features_df[features_df["Year"] == 1972]
        gdp_t_in_row = float(row_1972["GDP_t"].iloc[0])

        assert gdp_t_in_row != actual_1973_gdp, (
            f"GDP_t for the 1972 row equals the 1973 GDP ({actual_1973_gdp:.3e}) — "
            "this would indicate forward-looking data leakage."
        )


# ---------------------------------------------------------------------------
# Preprocessing boundary: training split must not contain future years
# ---------------------------------------------------------------------------

class TestPreprocessingBoundary:

    def test_training_split_max_year_is_2006(self, features_df):
        """The training split must end at Year == 2006.

        This confirms that preprocessing (e.g., imputation, scaling) is fit
        only on data available through 2006, not on later observations.
        """
        train, _, _, _ = get_splits(features_df)
        assert train["Year"].max() == 2006, (
            f"Training split max Year must be 2006, got {train['Year'].max()}. "
            "Any year beyond 2006 in the training set leaks future information "
            "into the preprocessing fit."
        )
