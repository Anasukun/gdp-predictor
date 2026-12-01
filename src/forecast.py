# Phase 6 — Historical forecast challenge and recursive multi-year forecast.
# Exports:
#   run_holdout_challenge()      -> displays holdout predictions table from outputs/
#   forecast_multi_year(annual_df, n_years=5)
#     - Loads outputs/forecast_pipeline.joblib
#     - Runs recursive_forecast() for 2027–2031 (up to 5 steps from 2026 origin)
#     - Population/ExchangeRate for 2022-2026 projected via _build_extended_annual_df()
#     - Post-hoc comparison to OpenDOSM annual sums (RM million, different currency)
#     - Saves outputs/multiyear_forecast.csv
#
# GDP units: confirmed USD (Kaggle source; 2021 ≈ USD 373 billion).
# OpenDOSM units: RM million (nominal). The two are NOT converted or mixed.

if __name__ == "__main__":
    raise SystemExit("Historical annual-model script. Run python src/pca_nn.py for the current evaluated forecast.")

import os
import sys
import math
import numpy as np
import pandas as pd
import joblib

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_OUTPUTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs"))
_HOLDOUT_CSV = os.path.join(_OUTPUTS_DIR, "holdout_predictions.csv")
_FORECAST_PIPELINE = os.path.join(_OUTPUTS_DIR, "forecast_pipeline.joblib")
_DOSM_ANNUAL_SUM_CSV = os.path.join(_OUTPUTS_DIR, "dosm_annual_sum.csv")
_MULTIYEAR_FORECAST_CSV = os.path.join(_OUTPUTS_DIR, "multiyear_forecast.csv")


# ---------------------------------------------------------------------------
# Helper metrics
# ---------------------------------------------------------------------------

def _mae(actuals: np.ndarray, preds: np.ndarray) -> float:
    return float(np.mean(np.abs(actuals - preds)))


def _rmse(actuals: np.ndarray, preds: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actuals - preds) ** 2)))


def _pct_improvement(baseline_mae: float, model_mae: float) -> float:
    """% MAE improvement over baseline. Guards against zero baseline."""
    if baseline_mae == 0.0:
        return float("nan")
    return (baseline_mae - model_mae) / baseline_mae * 100.0


# ---------------------------------------------------------------------------
# Phase 6a — Holdout challenge (reads pre-saved predictions only)
# ---------------------------------------------------------------------------

def run_holdout_challenge() -> pd.DataFrame:
    """Load and display the frozen holdout predictions (2017–2021).

    Reads outputs/holdout_predictions.csv written by Phase 4.
    Does NOT refit or rerun the model — the pipeline is intentionally frozen.

    Returns
    -------
    DataFrame with the five holdout rows.
    """
    if not os.path.exists(_HOLDOUT_CSV):
        raise FileNotFoundError(
            f"holdout_predictions.csv not found at {_HOLDOUT_CSV}. "
            "Run Phase 4 first: python src/train_eval.py"
        )

    df = pd.read_csv(_HOLDOUT_CSV)

    print("\n=== Holdout Challenge (2017-2021) -- frozen predictions from Phase 4 ===")
    print("  GDP units: USD (nominal, Kaggle source)")
    print()

    # Year-by-year table
    hdr = (f"  {'Year':>4} | {'Actual (USD)':>22} | {'Model (USD)':>22} | "
           f"{'Persistence (USD)':>22} | {'Drift (USD)':>22} | "
           f"{'Signed Err (USD)':>22} | {'Abs Err (USD)':>22}")
    sep = "  " + "-" * 4 + "-+-" + "-" * 22 + "-+-" + "-" * 22 + "-+-" + \
          "-" * 22 + "-+-" + "-" * 22 + "-+-" + "-" * 22 + "-+-" + "-" * 22
    print(hdr)
    print(sep)

    for _, row in df.iterrows():
        print(
            f"  {int(row['year']):>4} | {row['actual_gdp']:>22,.0f} | "
            f"{row['model_pred']:>22,.0f} | {row['persistence_pred']:>22,.0f} | "
            f"{row['drift_pred']:>22,.0f} | {row['signed_error']:>+22,.0f} | "
            f"{row['abs_error']:>22,.0f}"
        )

    # Summary metrics
    actuals = df["actual_gdp"].values
    model_preds = df["model_pred"].values
    persist_preds = df["persistence_pred"].values

    model_mae = _mae(actuals, model_preds)
    model_rmse = _rmse(actuals, model_preds)
    persist_mae = _mae(actuals, persist_preds)
    pct_vs_persist = _pct_improvement(persist_mae, model_mae)

    print()
    print(f"  Summary (5-year holdout 2017-2021):")
    print(f"    Model MAE         : {model_mae:>22,.0f} USD")
    print(f"    Model RMSE        : {model_rmse:>22,.0f} USD")
    print(f"    Persistence MAE   : {persist_mae:>22,.0f} USD")
    print(f"    % Improvement vs persistence: {pct_vs_persist:+.1f}%")

    if pct_vs_persist < 0:
        print("    NOTE: Model does NOT beat persistence baseline on the 5-year holdout.")
    else:
        print("    NOTE: Model beats persistence baseline on the 5-year holdout.")

    print(
        "\n  CAUTION: 5 holdout observations is insufficient for statistically reliable\n"
        "  accuracy claims. These results reflect one specific historical window (2017-2021)."
    )

    return df


# ---------------------------------------------------------------------------
# Phase 6b — Recursive multi-year forecast (2027–2031)
# ---------------------------------------------------------------------------

def forecast_multi_year(annual_df: pd.DataFrame, n_years: int = 5) -> pd.DataFrame:
    """Generate a recursive 5-step GDP forecast from 2026 (2027–2031).

    Parameters
    ----------
    annual_df : cleaned annual DataFrame from load_malaysia_annual().
    n_years   : number of steps to forecast (1–5). Default 5 (2027–2031).

    Returns
    -------
    DataFrame with columns: forecast_year, predicted_gdp, step, pct_change.
    Also saves outputs/multiyear_forecast.csv.

    Notes
    -----
    - Uses outputs/forecast_pipeline.joblib (trained on all 50 examples, 1972–2021).
    - Origin year is 2026. Population and ExchangeRate for 2022–2025 are projected
      by _build_extended_annual_df() using CAGR (population) and trailing mean (FX).
    - Errors compound with each recursive step; step 5 (2031) carries the highest
      uncertainty and should NOT be treated as a reliable forecast.
    - OpenDOSM post-hoc comparison is in RM million (nominal) — a DIFFERENT currency
      from the model's USD outputs. No conversion is performed or implied.
    """
    sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))
    from src.train_eval import recursive_forecast

    # --- Load forecast pipeline ---
    if not os.path.exists(_FORECAST_PIPELINE):
        raise FileNotFoundError(
            f"forecast_pipeline.joblib not found at {_FORECAST_PIPELINE}. "
            "Run Phase 4 first: python src/train_eval.py"
        )
    pipeline = joblib.load(_FORECAST_PIPELINE)

    # --- Recursive forecast: start_year=2026 → forecast years 2027-2031 ---
    print(
        "\n=== Recursive Multi-Year Forecast (2027-2031) ===\n"
        "  Source: outputs/forecast_pipeline.joblib (trained on all 50 examples, 1972-2021)\n"
        "  Origin: 2026 (Population/ExchangeRate 2022-2025 projected; GDP from recursive steps)\n"
        "  Label: recursive forecast beyond the Kaggle dataset's endpoint (last actual: 2021)\n"
        "  CAUTION: Errors compound with each step. Step 5 (2031) carries the highest uncertainty."
    )

    forecast_df = recursive_forecast(
        pipeline=pipeline,
        annual_df=annual_df,
        start_year=2026,
        n_years=n_years,
    )

    # --- Print forecast table ---
    print()
    print(f"  {'Year':>4} | {'Predicted GDP (USD)':>24} | {'Step':>4} | {'% Change':>10}")
    print("  " + "-" * 4 + "-+-" + "-" * 24 + "-+-" + "-" * 4 + "-+-" + "-" * 10)
    for _, row in forecast_df.iterrows():
        pct_str = f"{row['pct_change']:>+9.2f}%" if not math.isnan(row["pct_change"]) else "       n/a"
        print(
            f"  {int(row['forecast_year']):>4} | {row['predicted_gdp']:>24,.0f} | "
            f"{int(row['step']):>4} | {pct_str}"
        )

    # --- Save to CSV ---
    os.makedirs(_OUTPUTS_DIR, exist_ok=True)
    forecast_df.to_csv(_MULTIYEAR_FORECAST_CSV, index=False)
    print(f"\n  Saved -> {_MULTIYEAR_FORECAST_CSV}")

    # --- Post-hoc comparison to OpenDOSM is not applicable for 2027-2031
    #     since OpenDOSM data only runs through Q3 2026 (no complete 2026 annual sum).
    #     Print a note explaining this.
    print(
        "\n  NOTE: OpenDOSM data covers Q1 2015 – Q3 2026. No complete annual OpenDOSM actuals\n"
        "  exist for 2027–2031, so no post-hoc comparison is shown for the new forecast range."
    )

    return forecast_df


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Allow running from workspace root or from src/
    sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

    from src.data_prep import load_malaysia_annual

    _DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data"))
    _KAGGLE_CSV = os.path.join(_DATA_DIR, "Global Economy Indicators.csv")

    if not os.path.exists(_KAGGLE_CSV):
        print(f"ERROR: Kaggle CSV not found at {_KAGGLE_CSV}")
        sys.exit(1)

    annual_df = load_malaysia_annual(_KAGGLE_CSV)

    # --- Phase 6a: holdout challenge ---
    holdout_df = run_holdout_challenge()

    # --- Phase 6b: recursive multi-year forecast ---
    forecast_df = forecast_multi_year(annual_df, n_years=5)

    print("\n=== Phase 6 complete ===")
    print(f"  holdout_predictions.csv  : {len(holdout_df)} rows (read-only, frozen from Phase 4)")
    print(f"  multiyear_forecast.csv   : {len(forecast_df)} rows saved to {_MULTIYEAR_FORECAST_CSV}")
