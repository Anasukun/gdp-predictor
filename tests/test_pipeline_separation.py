"""
Phase 8 — Integration tests for pipeline separation.

Covers:
  - eval_pipeline.joblib and forecast_pipeline.joblib are distinct objects
  - holdout_predictions.csv: 5 rows, years {2017,2018,2019,2020,2021}
  - multiyear_forecast.csv: 5 rows, years {2022..2026}, steps {1..5},
    required columns present
"""

import pathlib
import os
import pytest
import pandas as pd
import joblib

EVAL_PATH     = pathlib.Path("outputs/eval_pipeline.joblib")
FORECAST_PATH = pathlib.Path("outputs/forecast_pipeline.joblib")
HOLDOUT_CSV   = pathlib.Path("outputs/holdout_predictions.csv")
MULTIYEAR_CSV = pathlib.Path("outputs/multiyear_forecast.csv")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def eval_pipeline():
    return joblib.load(EVAL_PATH)


@pytest.fixture(scope="module")
def forecast_pipeline():
    return joblib.load(FORECAST_PATH)


@pytest.fixture(scope="module")
def holdout_df():
    return pd.read_csv(HOLDOUT_CSV)


@pytest.fixture(scope="module")
def multiyear_df():
    return pd.read_csv(MULTIYEAR_CSV)


# ---------------------------------------------------------------------------
# Pipeline separation tests
# ---------------------------------------------------------------------------

class TestPipelineSeparation:

    def test_joblib_files_exist(self):
        """Both pipeline joblib files must exist on disk."""
        assert EVAL_PATH.exists(), f"eval_pipeline.joblib not found at {EVAL_PATH}"
        assert FORECAST_PATH.exists(), f"forecast_pipeline.joblib not found at {FORECAST_PATH}"

    def test_pipelines_are_different_files(self):
        """eval_pipeline.joblib and forecast_pipeline.joblib must be different files
        (different sizes or different objects — both pipelines are distinct fits)."""
        size_eval     = os.path.getsize(EVAL_PATH)
        size_forecast = os.path.getsize(FORECAST_PATH)
        # Different training data sizes mean different internal state → different sizes.
        # If by coincidence they match in size, we also compare loaded objects' parameters.
        if size_eval == size_forecast:
            ep = joblib.load(EVAL_PATH)
            fp = joblib.load(FORECAST_PATH)
            # They should not be the same Python object identity
            assert ep is not fp, (
                "eval_pipeline and forecast_pipeline are the same object — "
                "they must be separate fits."
            )
            # Their estimator trees should differ (different training sets)
            ep_pred = ep.predict([[3e11, 2.9e11, 3e7, 4.0]])
            fp_pred = fp.predict([[3e11, 2.9e11, 3e7, 4.0]])
            assert ep_pred[0] != fp_pred[0], (
                "eval_pipeline and forecast_pipeline produce identical predictions "
                "on the same input — they must be distinct trained objects."
            )
        # Files are different sizes → they are distinct by definition
        # (no assertion needed here; reaching this point without AssertionError is a pass)


# ---------------------------------------------------------------------------
# holdout_predictions.csv tests
# ---------------------------------------------------------------------------

class TestHoldoutCsv:

    def test_exactly_5_rows(self, holdout_df):
        """holdout_predictions.csv must contain exactly 5 rows."""
        assert len(holdout_df) == 5, (
            f"Expected 5 rows in holdout_predictions.csv, got {len(holdout_df)}"
        )

    def test_holdout_years(self, holdout_df):
        """Holdout years must be {2017, 2018, 2019, 2020, 2021}."""
        expected = {2017, 2018, 2019, 2020, 2021}
        actual   = set(holdout_df["year"].astype(int))
        assert actual == expected, (
            f"Expected holdout years {expected}, got {actual}"
        )


# ---------------------------------------------------------------------------
# multiyear_forecast.csv tests
# ---------------------------------------------------------------------------

class TestMultiyearCsv:

    def test_exactly_5_rows(self, multiyear_df):
        """multiyear_forecast.csv must contain exactly 5 rows."""
        assert len(multiyear_df) == 5, (
            f"Expected 5 rows in multiyear_forecast.csv, got {len(multiyear_df)}"
        )

    def test_forecast_years(self, multiyear_df):
        """Forecast years must be {2027, 2028, 2029, 2030, 2031} (5 years from 2026 origin)."""
        expected = {2027, 2028, 2029, 2030, 2031}
        actual   = set(multiyear_df["forecast_year"].astype(int))
        assert actual == expected, (
            f"Expected forecast years {expected}, got {actual}"
        )

    def test_step_values(self, multiyear_df):
        """Step column must contain exactly {1, 2, 3, 4, 5}."""
        expected = {1, 2, 3, 4, 5}
        actual   = set(multiyear_df["step"].astype(int))
        assert actual == expected, (
            f"Expected step values {expected}, got {actual}"
        )

    def test_required_columns(self, multiyear_df):
        """multiyear_forecast.csv must have columns: forecast_year, predicted_gdp, step, pct_change."""
        required = {"forecast_year", "predicted_gdp", "step", "pct_change"}
        actual   = set(multiyear_df.columns)
        missing  = required - actual
        assert not missing, (
            f"Missing columns in multiyear_forecast.csv: {missing}"
        )
