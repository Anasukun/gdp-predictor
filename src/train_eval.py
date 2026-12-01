# Phase 4 — Regression Training and Evaluation.
# Exports:
#   persistence_baseline(train_df, eval_df, feature_cols)  -> np.ndarray of predictions
#   drift_baseline(train_df, eval_df, feature_cols)        -> np.ndarray of predictions
#   run_training_pipeline(features_df)                     -> dict of metrics
#   recursive_forecast(pipeline, annual_df, start_year, n_years) -> DataFrame
#
# GDP units: confirmed USD (Kaggle source; 2021 ≈ USD 373 billion).
# All MAE/RMSE figures are in USD.
#
# Two separate pipelines:
#   eval_pipeline    : RandomForestRegressor — used for frozen holdout evaluation only.
#   forecast_pipeline: LinearRegression — used for recursive multi-year forecast (2027-2031).
#                      Linear regression extrapolates beyond its training range; a Random
#                      Forest cannot (it anchors to leaf-node means within training data).

if __name__ == "__main__":
    raise SystemExit("Historical annual-model script. Run python src/pca_nn.py for the current evaluated forecast.")

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

EVAL_PIPELINE_PATH = os.path.normpath(os.path.join(_OUTPUTS_DIR, "eval_pipeline.joblib"))
FORECAST_PIPELINE_PATH = os.path.normpath(os.path.join(_OUTPUTS_DIR, "forecast_pipeline.joblib"))
HOLDOUT_CSV_PATH = os.path.normpath(os.path.join(_OUTPUTS_DIR, "holdout_predictions.csv"))


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def persistence_baseline(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list,
) -> np.ndarray:
    """Predict GDP(t+1) = GDP_t for each row in eval_df.

    Uses only the GDP_t column (the most recent known GDP at forecast origin).
    train_df is accepted for API symmetry but is not used.
    """
    return eval_df["GDP_t"].values.copy()


def drift_baseline(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list,
) -> np.ndarray:
    """Predict GDP(t+1) = GDP_t + mean annual GDP change over training years.

    Mean annual change = mean of (GDP_next - GDP_t) across all training rows.
    This is the constant drift estimated on the training period only.
    """
    mean_change = (train_df["GDP_next"] - train_df["GDP_t"]).mean()
    return (eval_df["GDP_t"] + mean_change).values.copy()


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _pct_improvement(baseline_mae: float, model_mae: float) -> float:
    """% MAE improvement over baseline. Guards against zero baseline."""
    if baseline_mae == 0.0:
        return float("nan")
    return (baseline_mae - model_mae) / baseline_mae * 100.0


# ---------------------------------------------------------------------------
# Grid of configs
# ---------------------------------------------------------------------------

_GRID = [
    dict(label="Config A", n_estimators=200, max_depth=3, min_samples_leaf=5, random_state=42),
    dict(label="Config B", n_estimators=200, max_depth=5, min_samples_leaf=3, random_state=42),
    dict(label="Config C", n_estimators=200, max_depth=None, min_samples_leaf=2, random_state=42),
]


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------

def run_training_pipeline(features_df: pd.DataFrame) -> dict:
    """Train and evaluate the RandomForestRegressor pipeline.

    Steps:
    1.  Split into train (1972-2006), val (2007-2016), holdout (2017-2021).
    2.  Grid search on val MAE only (no holdout labels consulted).
    3.  Refit best config on dev set (train + val, 1972-2016, 45 examples).
    4.  Evaluate frozen eval_pipeline on holdout.
    5.  Save eval_pipeline and holdout_predictions.csv.
    6.  Fit forecast_pipeline on all 50 examples; save.

    Returns a dict with keys: best_config, val_results, holdout_metrics,
    eval_pipeline, forecast_pipeline.
    """
    from src.features import get_splits  # local import to allow running as a script

    train, val, holdout, feature_cols = get_splits(features_df)

    X_train = train[feature_cols].values
    y_train = train["GDP_next"].values
    X_val = val[feature_cols].values
    y_val = val["GDP_next"].values
    X_holdout = holdout[feature_cols].values
    y_holdout = holdout["GDP_next"].values

    # ------------------------------------------------------------------
    # Step 2 — Grid search on validation MAE only
    # ------------------------------------------------------------------
    print("\n=== Grid search (val MAE) ===")
    val_results = []
    for cfg in _GRID:
        rf = RandomForestRegressor(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            random_state=cfg["random_state"],
        )
        rf.fit(X_train, y_train)
        preds_val = rf.predict(X_val)
        mae_v = _mae(y_val, preds_val)
        val_results.append({"label": cfg["label"], "mae": mae_v, "config": cfg})
        print(f"  {cfg['label']:10s}  val MAE = {mae_v:>18,.0f} USD")

    best = min(val_results, key=lambda x: x["mae"])
    print(f"\n  Best: {best['label']}  (val MAE = {best['mae']:,.0f} USD)")

    # ------------------------------------------------------------------
    # Step 3 — Refit best config on dev set (train + val, 45 examples)
    # ------------------------------------------------------------------
    dev = pd.concat([train, val], ignore_index=True)
    X_dev = dev[feature_cols].values
    y_dev = dev["GDP_next"].values

    best_cfg = best["config"]
    eval_rf = RandomForestRegressor(
        n_estimators=best_cfg["n_estimators"],
        max_depth=best_cfg["max_depth"],
        min_samples_leaf=best_cfg["min_samples_leaf"],
        random_state=best_cfg["random_state"],
    )
    eval_rf.fit(X_dev, y_dev)
    print(f"\n  Refit '{best['label']}' on dev set ({len(dev)} examples, 1972-2016). Frozen as eval_pipeline.")

    # ------------------------------------------------------------------
    # Step 4 — Evaluate eval_pipeline on holdout
    # ------------------------------------------------------------------
    model_preds = eval_rf.predict(X_holdout)
    persist_preds = persistence_baseline(train, holdout, feature_cols)
    drift_preds = drift_baseline(train, holdout, feature_cols)

    model_mae = _mae(y_holdout, model_preds)
    model_rmse = _rmse(y_holdout, model_preds)
    persist_mae = _mae(y_holdout, persist_preds)
    persist_rmse = _rmse(y_holdout, persist_preds)
    drift_mae = _mae(y_holdout, drift_preds)
    drift_rmse = _rmse(y_holdout, drift_preds)

    pct_vs_persist = _pct_improvement(persist_mae, model_mae)
    pct_vs_drift = _pct_improvement(drift_mae, model_mae)

    print("\n=== Holdout Evaluation (2017-2021) ===")
    print(f"  GDP units: USD (nominal, Kaggle source — unit confirmed by OpenDOSM overlap)")
    print(f"\n  {'Metric':<22} {'Model':>20} {'Persistence':>20} {'Drift':>20}")
    print(f"  {'-'*22} {'-'*20} {'-'*20} {'-'*20}")
    print(f"  {'MAE (USD)':<22} {model_mae:>20,.0f} {persist_mae:>20,.0f} {drift_mae:>20,.0f}")
    print(f"  {'RMSE (USD)':<22} {model_rmse:>20,.0f} {persist_rmse:>20,.0f} {drift_rmse:>20,.0f}")
    print(f"\n  % MAE improvement vs persistence : {pct_vs_persist:+.1f}%")
    print(f"  % MAE improvement vs drift        : {pct_vs_drift:+.1f}%")

    if pct_vs_persist < 0:
        print("  NOTE: Model does NOT beat persistence baseline on holdout.")
    if pct_vs_drift < 0:
        print("  NOTE: Model does NOT beat drift baseline on holdout.")

    # Year-by-year table
    print(f"\n  {'Year':>4} | {'Actual (USD)':>22} | {'Model (USD)':>22} | "
          f"{'Persistence (USD)':>22} | {'Drift (USD)':>22} | "
          f"{'Signed Err (USD)':>22} | {'Abs Err (USD)':>22}")
    sep = "-" * 4 + "-+-" + "-" * 22 + "-+-" + "-" * 22 + "-+-" + \
          "-" * 22 + "-+-" + "-" * 22 + "-+-" + "-" * 22 + "-+-" + "-" * 22
    print("  " + sep)
    holdout_rows = []
    for i, (_, row) in enumerate(holdout.iterrows()):
        yr = int(row["Year"])
        actual = row["GDP_next"]
        m_pred = model_preds[i]
        p_pred = persist_preds[i]
        d_pred = drift_preds[i]
        signed = m_pred - actual
        abs_e = abs(signed)
        holdout_rows.append(
            {
                "year": yr,
                "actual_gdp": actual,
                "model_pred": m_pred,
                "persistence_pred": p_pred,
                "drift_pred": d_pred,
                "signed_error": signed,
                "abs_error": abs_e,
            }
        )
        print(f"  {yr:>4} | {actual:>22,.0f} | {m_pred:>22,.0f} | "
              f"{p_pred:>22,.0f} | {d_pred:>22,.0f} | "
              f"{signed:>+22,.0f} | {abs_e:>22,.0f}")

    # ------------------------------------------------------------------
    # Step 5 — Save eval_pipeline
    # ------------------------------------------------------------------
    os.makedirs(_OUTPUTS_DIR, exist_ok=True)
    joblib.dump(eval_rf, EVAL_PIPELINE_PATH)
    print(f"\n  Saved eval_pipeline -> {EVAL_PIPELINE_PATH}")

    # Step 6 — Save holdout_predictions.csv
    holdout_df = pd.DataFrame(holdout_rows)
    holdout_df.to_csv(HOLDOUT_CSV_PATH, index=False)
    print(f"  Saved holdout_predictions.csv -> {HOLDOUT_CSV_PATH}")

    # ------------------------------------------------------------------
    # Step 7 — Fit forecast_pipeline (LinearRegression) on all 50 examples
    # ------------------------------------------------------------------
    # NOTE: A RandomForestRegressor cannot extrapolate beyond its training
    # range — it converges to a leaf-node mean and produces flat forecasts.
    # For the recursive multi-year forecast (2027-2031) we use LinearRegression,
    # which extrapolates naturally along the learned feature relationships.
    # The eval_pipeline (RandomForest) is kept strictly for holdout evaluation.
    X_all = features_df[feature_cols].values
    y_all = features_df["GDP_next"].values

    forecast_lr = LinearRegression()
    forecast_lr.fit(X_all, y_all)
    joblib.dump(forecast_lr, FORECAST_PIPELINE_PATH)
    print(f"  Fitted forecast_pipeline (LinearRegression) on all 50 examples (1972-2021).")
    print(f"  Saved forecast_pipeline -> {FORECAST_PIPELINE_PATH}")

    holdout_metrics = {
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "persistence_mae": persist_mae,
        "persistence_rmse": persist_rmse,
        "drift_mae": drift_mae,
        "drift_rmse": drift_rmse,
        "pct_improvement_vs_persistence": pct_vs_persist,
        "pct_improvement_vs_drift": pct_vs_drift,
    }

    return {
        "best_config": best["label"],
        "val_results": val_results,
        "holdout_metrics": holdout_metrics,
        "eval_pipeline": eval_rf,
        "forecast_pipeline": forecast_lr,
    }


# ---------------------------------------------------------------------------
# Recursive forecast helpers
# ---------------------------------------------------------------------------

def _build_extended_annual_df(annual_df: pd.DataFrame, through_year: int) -> pd.DataFrame:
    """Extend annual_df beyond its last actual year by projecting Population
    and ExchangeRate, so recursive forecast steps have varying (non-pinned)
    context rows instead of repeating the last known year.

    Strategy (transparent, documented):
      - Population: compound annual growth rate from last 3 actual years.
      - ExchangeRate: 3-year trailing mean of recent actuals (MYR/USD).
      - GDP: filled by the recursive forecast at call time (placeholder 0 here;
        build_inference_row() will override with predicted_gdp_override).

    Only years beyond annual_df.Year.max() are appended.
    """
    gdp_col = "Gross Domestic Product (GDP)"
    pop_col = "Population"
    fx_col  = "IMF based exchange rate"

    df = annual_df.sort_values("Year").copy()
    last_year = int(df["Year"].max())

    if through_year <= last_year:
        return df  # nothing to extend

    # Estimate Population CAGR from last 3 actual years
    pop_series = df.set_index("Year")[pop_col]
    yr_end   = last_year
    yr_start = last_year - 3
    if yr_start in pop_series.index:
        cagr_pop = (pop_series[yr_end] / pop_series[yr_start]) ** (1 / 3) - 1
    else:
        cagr_pop = 0.009  # fallback: ~0.9%/year (Malaysia recent trend)

    # 3-year trailing mean ExchangeRate
    fx_series = df.set_index("Year")[fx_col]
    recent_fx_years = [y for y in [last_year, last_year-1, last_year-2] if y in fx_series.index]
    mean_fx = float(fx_series[recent_fx_years].mean())

    extra_rows = []
    last_pop = float(pop_series[last_year])
    for yr in range(last_year + 1, through_year + 1):
        projected_pop = last_pop * ((1 + cagr_pop) ** (yr - last_year))
        extra_rows.append({
            "Year": yr,
            gdp_col: 0.0,          # placeholder; overridden by recursive loop
            pop_col: projected_pop,
            fx_col:  mean_fx,
        })

    extra_df = pd.DataFrame(extra_rows)
    # Fill all other columns with NaN so the join doesn't fail
    for col in df.columns:
        if col not in extra_df.columns:
            extra_df[col] = float("nan")

    extended = pd.concat([df, extra_df[df.columns]], ignore_index=True)
    return extended.sort_values("Year").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Recursive forecast
# ---------------------------------------------------------------------------

def recursive_forecast(
    pipeline,
    annual_df: pd.DataFrame,
    start_year: int,
    n_years: int,
) -> pd.DataFrame:
    """Generate a recursive multi-year GDP forecast.

    Parameters
    ----------
    pipeline   : fitted sklearn estimator (forecast_pipeline).
    annual_df  : cleaned annual DataFrame from load_malaysia_annual().
    start_year : last year with actual (or already-forecasted) GDP data.
                 GDP for start_year+1 is the step-1 prediction.
    n_years    : number of years to forecast (max 5).

    How it works
    ------------
    For each step k (1..n_years):
      - origin_year = start_year + k - 1  (advances each step).
      - For years beyond the last actual in annual_df, Population and
        ExchangeRate are projected via _build_extended_annual_df().
      - GDP_t / GDP_t1 for synthetic years are supplied via
        predicted_gdp_override so the model sees the prior prediction,
        not a stale 2021 value.

    Returns
    -------
    DataFrame with columns: forecast_year, predicted_gdp, step, pct_change.
    pct_change = (predicted_gdp - prior_gdp) / prior_gdp * 100; guarded
                 against zero denominator.
    """
    from src.features import build_inference_row  # local import

    last_actual_year = int(annual_df["Year"].max())

    # Extend annual_df so every origin_year from the last actual year up to
    # start_year + n_years - 1 has a row (for Population / ExchangeRate).
    extended_df = _build_extended_annual_df(
        annual_df, through_year=start_year + n_years - 1
    )

    gdp_col = "Gross Domestic Product (GDP)"

    # --- Warm-up phase ---
    # If start_year is beyond the last actual year, we need to recursively
    # fill in predicted GDPs for every year from (last_actual_year+1) up to
    # start_year so that the forecast origin row carries a meaningful GDP value
    # instead of the placeholder 0.
    warmup_gdp = float(
        annual_df.set_index("Year").loc[last_actual_year, gdp_col]
    )
    for warm_year in range(last_actual_year + 1, start_year + 1):
        X_warm = build_inference_row(
            extended_df,
            year=warm_year - 1,
            predicted_gdp_override=(warmup_gdp if warm_year - 1 > last_actual_year else None),
        )
        warmup_pred = float(pipeline.predict(X_warm.values)[0])
        # Write the warmup prediction into the extended_df row for warm_year
        extended_df.loc[extended_df["Year"] == warm_year, gdp_col] = warmup_pred
        warmup_gdp = warmup_pred

    # prior_gdp for pct_change: the GDP at start_year (now populated by warmup).
    prior_gdp = float(
        extended_df.set_index("Year").loc[start_year, gdp_col]
    ) if start_year in extended_df["Year"].values else warmup_gdp

    rows = []
    prev_predicted_gdp = prior_gdp  # start with the warmed-up GDP at start_year

    for step in range(1, n_years + 1):
        # origin_year advances each step so Population/ExchangeRate update.
        origin_year = start_year + step - 1

        # For origin_years beyond the last actual year, supply predicted GDP.
        if origin_year > last_actual_year:
            gdp_override = prev_predicted_gdp
        else:
            gdp_override = None  # use actual values from annual_df

        X_row = build_inference_row(
            extended_df,
            year=origin_year,
            predicted_gdp_override=gdp_override,
        )
        pred_gdp = float(pipeline.predict(X_row.values)[0])

        if prior_gdp != 0.0:
            pct_change = (pred_gdp - prior_gdp) / prior_gdp * 100.0
        else:
            pct_change = float("nan")

        forecast_year = start_year + step
        rows.append(
            {
                "forecast_year": forecast_year,
                "predicted_gdp": pred_gdp,
                "step": step,
                "pct_change": pct_change,
            }
        )

        # Update the extended_df so the next origin_year row has the correct
        # predicted GDP (used if that row is in the extended zone).
        extended_df.loc[extended_df["Year"] == origin_year + 1, gdp_col] = pred_gdp

        prior_gdp = pred_gdp
        prev_predicted_gdp = pred_gdp

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Allow running from workspace root or from src/
    csv_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "malaysia_clean.csv")
    csv_path = os.path.normpath(csv_path)

    if not os.path.exists(csv_path):
        print(f"ERROR: malaysia_clean.csv not found at {csv_path}")
        print("Run Phase 2 first: python src/data_prep.py")
        sys.exit(1)

    # Load the cleaned annual dataset
    annual_df = pd.read_csv(csv_path)
    annual_df.columns = annual_df.columns.str.strip()

    # Build the supervised feature matrix (Phase 3)
    # Import after path adjustment so relative imports work
    sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))
    from src.features import build_features

    features_df = build_features(annual_df)
    print(f"Feature matrix: {features_df.shape[0]} rows, target years "
          f"{features_df['Year'].min()}-{features_df['Year'].max()}")

    # Run the full training + evaluation pipeline
    results = run_training_pipeline(features_df)

    # Demonstrate recursive forecast from 2026 (start_year), 5 steps ahead → 2027-2031
    print("\n=== Recursive Forecast (2027-2031, from forecast_pipeline) ===")
    print("  Origin: 2026 | Forecast: 2027-2031 (5 years ahead from last available data)")
    print("  NOTE: Errors compound with each recursive step. "
          "Step 5 (2031) carries the highest uncertainty.")
    forecast_rf = results["forecast_pipeline"]
    forecast_table = recursive_forecast(
        pipeline=forecast_rf,
        annual_df=annual_df,
        start_year=2026,
        n_years=5,
    )
    print(f"\n  {'Year':>4} | {'Predicted GDP (USD)':>24} | {'Step':>4} | {'% Change':>10}")
    print("  " + "-" * 4 + "-+-" + "-" * 24 + "-+-" + "-" * 4 + "-+-" + "-" * 10)
    for _, frow in forecast_table.iterrows():
        print(f"  {int(frow['forecast_year']):>4} | {frow['predicted_gdp']:>24,.0f} | "
              f"{int(frow['step']):>4} | {frow['pct_change']:>+9.2f}%")

    print("\n=== All outputs saved ===")
    print(f"  eval_pipeline.joblib     -> {EVAL_PIPELINE_PATH}")
    print(f"  forecast_pipeline.joblib -> {FORECAST_PIPELINE_PATH}")
    print(f"  holdout_predictions.csv  -> {HOLDOUT_CSV_PATH}")
    print("\nPhase 4 complete.")
