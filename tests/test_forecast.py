"""
Phase 8 — Integration tests for recursive_forecast().

Covers:
  - Returns exactly 5 rows when n_years=5
  - forecast_year column == [2022, 2023, 2024, 2025, 2026]
  - step column == [1, 2, 3, 4, 5]
  - Required columns present: forecast_year, predicted_gdp, step, pct_change
  - Step 1 uses actual 2021 GDP values as inputs (predict from actual data)
  - Step 1 prediction differs from step 2+ (or step 1 uses actual values)
  - pct_change for step 1 ≈ (predicted_2022 - actual_2021_gdp) / actual_2021_gdp * 100
  - OpenDOSM data does NOT enter the recursive forecast inputs
"""

import math
import pathlib
import pytest
import pandas as pd
import joblib

from src.train_eval import recursive_forecast
from src.features import build_inference_row, FEATURE_COLS

FORECAST_PIPELINE_PATH = pathlib.Path("outputs/forecast_pipeline.joblib")
ANNUAL_CSV             = pathlib.Path("outputs/malaysia_clean.csv")

# GDP at year 2021 from the Kaggle source (USD, nominal)
ACTUAL_2021_GDP = 373_000_000_000.0  # 3.73e11 USD confirmed in plan A1


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def forecast_pipeline():
    return joblib.load(FORECAST_PIPELINE_PATH)


@pytest.fixture(scope="module")
def annual_df():
    df = pd.read_csv(ANNUAL_CSV)
    df.columns = df.columns.str.strip()
    return df


@pytest.fixture(scope="module")
def forecast_result(forecast_pipeline, annual_df):
    return recursive_forecast(
        pipeline=forecast_pipeline,
        annual_df=annual_df,
        start_year=2021,
        n_years=5,
    )


# ---------------------------------------------------------------------------
# Shape and structure tests
# ---------------------------------------------------------------------------

class TestForecastShape:

    def test_exactly_5_rows(self, forecast_result):
        """recursive_forecast(n_years=5) must return exactly 5 rows."""
        assert len(forecast_result) == 5, (
            f"Expected 5 rows, got {len(forecast_result)}"
        )

    def test_forecast_years(self, forecast_result):
        """forecast_year column must be [2022, 2023, 2024, 2025, 2026]."""
        expected = [2022, 2023, 2024, 2025, 2026]
        actual = forecast_result["forecast_year"].astype(int).tolist()
        assert actual == expected, (
            f"Expected forecast_year == {expected}, got {actual}"
        )

    def test_step_column(self, forecast_result):
        """step column must be [1, 2, 3, 4, 5]."""
        expected = [1, 2, 3, 4, 5]
        actual = forecast_result["step"].astype(int).tolist()
        assert actual == expected, (
            f"Expected step == {expected}, got {actual}"
        )

    def test_required_columns(self, forecast_result):
        """Result must have columns: forecast_year, predicted_gdp, step, pct_change."""
        required = {"forecast_year", "predicted_gdp", "step", "pct_change"}
        missing  = required - set(forecast_result.columns)
        assert not missing, (
            f"Missing columns in recursive_forecast result: {missing}"
        )


# ---------------------------------------------------------------------------
# Step 1 correctness: uses actual 2021 inputs
# ---------------------------------------------------------------------------

class TestStep1UsesActualInputs:

    def test_step1_prediction_is_finite(self, forecast_result):
        """Step 1 predicted GDP must be a finite positive number."""
        step1 = forecast_result[forecast_result["step"] == 1]["predicted_gdp"].iloc[0]
        assert math.isfinite(step1) and step1 > 0, (
            f"Step 1 predicted GDP must be finite and positive, got {step1}"
        )

    def test_step1_pct_change_matches_actual_2021(self, forecast_result, annual_df):
        """pct_change for step 1 must equal (predicted_2022 - actual_2021) / actual_2021 * 100.

        Uses actual 2021 GDP from annual_df to verify the formula exactly.
        """
        gdp_col = "Gross Domestic Product (GDP)"
        actual_2021 = float(annual_df.set_index("Year").loc[2021, gdp_col])

        row_step1 = forecast_result[forecast_result["step"] == 1].iloc[0]
        predicted_2022 = float(row_step1["predicted_gdp"])
        reported_pct   = float(row_step1["pct_change"])

        expected_pct = (predicted_2022 - actual_2021) / actual_2021 * 100.0
        assert abs(reported_pct - expected_pct) < 1e-6, (
            f"pct_change for step 1 should be {expected_pct:.6f}, got {reported_pct:.6f}. "
            "Step 1 must use actual 2021 GDP as the prior for percent-change computation."
        )

    def test_step1_inference_row_matches_actual(self, annual_df):
        """build_inference_row(year=2021, override=None) must use actual 2021 GDP
        — this confirms that step 1 of recursive_forecast starts from real data."""
        actual_2021_gdp = float(
            annual_df.set_index("Year").loc[2021, "Gross Domestic Product (GDP)"]
        )
        row = build_inference_row(annual_df, year=2021, predicted_gdp_override=None)
        gdp_t_actual = float(row["GDP_t"].iloc[0])
        assert gdp_t_actual == actual_2021_gdp, (
            f"build_inference_row for step 1 should have GDP_t == {actual_2021_gdp:.3e} "
            f"(actual 2021 GDP), got {gdp_t_actual:.3e}."
        )


# ---------------------------------------------------------------------------
# No OpenDOSM data in recursive forecast
# ---------------------------------------------------------------------------

class TestNoDosmDataInForecast:

    def test_annual_df_has_no_dosm_columns(self, annual_df):
        """The annual_df used for forecasting must not contain OpenDOSM-derived columns.

        OpenDOSM data (RM million) must never enter the annual model's input;
        it is used only for the post-hoc display, not as a predictor.
        """
        dosm_markers = ["gdp_rm_million", "rm_million", "dosm", "quarterly", "growth_yoy", "growth_qoq"]
        for col in annual_df.columns:
            for marker in dosm_markers:
                assert marker not in col.lower(), (
                    f"Column '{col}' in annual_df appears to be from OpenDOSM — "
                    "DOSM data must not enter the annual model pipeline."
                )

    def test_feature_cols_are_kaggle_only(self):
        """FEATURE_COLS must only reference Kaggle-sourced indicators (GDP, Population, ExchangeRate).

        None of the feature names should suggest quarterly or DOSM origin.
        """
        dosm_markers = ["quarterly", "dosm", "rm_million", "qoq", "yoy"]
        for col in FEATURE_COLS:
            for marker in dosm_markers:
                assert marker not in col.lower(), (
                    f"FEATURE_COL '{col}' appears to reference OpenDOSM data. "
                    "DOSM data must never enter the ML feature matrix."
                )
