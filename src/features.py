# Phase 3 — Feature engineering for the annual forecasting model.
# Exports:
#   build_features(annual_df)                             -> 50-row supervised DataFrame
#   get_splits(features_df)                               -> (train, val, holdout, FEATURE_COLS)
#   build_inference_row(annual_df, year,
#                       predicted_gdp_override=None)      -> single predictor row for forecasting

import pandas as pd

# Historical annual-only features retained for earlier tests and artifacts.
# Units are numerically consistent with USD; formal source metadata was not supplied.
# The current forecast engine is src/pca_nn.py and uses DOSM nominal RM million.

GDP_COL = "Gross Domestic Product (GDP)"
POP_COL = "Population"
FX_COL = "IMF based exchange rate"

FEATURE_COLS = ["GDP_t", "GDP_t1", "Population_t", "ExchangeRate_t"]


def build_features(annual_df: pd.DataFrame) -> pd.DataFrame:
    """Return a 50-row supervised DataFrame with one example per target year 1972–2021.

    Columns: Year, GDP_t, GDP_t1, Population_t, ExchangeRate_t, GDP_next

    Year   = target year t+1 (the year whose GDP we predict).
    GDP_t  = GDP at the forecast-origin year t.
    GDP_t1 = GDP at t-1 (one-year lag relative to the origin).
    GDP_next = actual GDP at t+1 (the target label).

    No t+1 indicator ever appears as a predictor column.
    """
    df = annual_df.sort_values("Year").reset_index(drop=True)

    rows = []
    years = df["Year"].tolist()
    gdp = df.set_index("Year")[GDP_COL]
    pop = df.set_index("Year")[POP_COL]
    fx = df.set_index("Year")[FX_COL]

    for i, t in enumerate(years):
        t_prev = t - 1
        t_next = t + 1
        # Need t-1 (for GDP_t1), t (all predictors), and t+1 (target label).
        if t_prev not in gdp.index or t_next not in gdp.index:
            continue
        rows.append(
            {
                "Year": t_next,          # target year (for alignment/display only)
                "GDP_t": gdp[t],
                "GDP_t1": gdp[t_prev],
                "Population_t": pop[t],
                "ExchangeRate_t": fx[t],
                "GDP_next": gdp[t_next], # label
            }
        )

    result = pd.DataFrame(rows)
    assert len(result) == 50, f"Expected 50 rows, got {len(result)}"
    assert result["Year"].min() == 1972, f"Min year should be 1972, got {result['Year'].min()}"
    assert result["Year"].max() == 2021, f"Max year should be 2021, got {result['Year'].max()}"
    return result.reset_index(drop=True)


def get_splits(features_df: pd.DataFrame):
    """Split features_df chronologically by target Year into train / val / holdout.

    Returns:
        train    : Year 1972–2006 (35 rows)
        val      : Year 2007–2016 (10 rows)
        holdout  : Year 2017–2021  (5 rows)
        FEATURE_COLS : list of predictor column names (excludes Year and GDP_next)
    """
    train = features_df[features_df["Year"] <= 2006].copy()
    val = features_df[(features_df["Year"] >= 2007) & (features_df["Year"] <= 2016)].copy()
    holdout = features_df[features_df["Year"] >= 2017].copy()

    assert len(train) == 35, f"Expected 35 train rows, got {len(train)}"
    assert len(val) == 10, f"Expected 10 val rows, got {len(val)}"
    assert len(holdout) == 5, f"Expected 5 holdout rows, got {len(holdout)}"

    return train, val, holdout, FEATURE_COLS


def build_inference_row(
    annual_df: pd.DataFrame,
    year: int,
    predicted_gdp_override=None,
) -> pd.DataFrame:
    """Construct a single-row predictor DataFrame for forecasting from origin *year*.

    Parameters
    ----------
    annual_df : cleaned annual DataFrame (from load_malaysia_annual).
    year      : forecast-origin year t.  GDP at t+1 is what will be predicted.
    predicted_gdp_override : when not None, replace both GDP_t and GDP_t1 with
                             this value.  Used in recursive steps 2–5 where
                             actual values are not available.

    Returns
    -------
    1-row DataFrame with columns matching FEATURE_COLS.
    """
    df = annual_df.set_index("Year")

    if year not in df.index:
        raise ValueError(f"Year {year} not found in annual_df (available: {sorted(df.index.tolist())})")

    gdp_t = float(df.loc[year, GDP_COL])
    gdp_t1 = float(df.loc[year - 1, GDP_COL]) if (year - 1) in df.index else gdp_t
    pop_t = float(df.loc[year, POP_COL])
    fx_t = float(df.loc[year, FX_COL])

    if predicted_gdp_override is not None:
        gdp_t = float(predicted_gdp_override)
        gdp_t1 = float(predicted_gdp_override)

    return pd.DataFrame(
        [{"GDP_t": gdp_t, "GDP_t1": gdp_t1, "Population_t": pop_t, "ExchangeRate_t": fx_t}]
    )


if __name__ == "__main__":
    import os
    import sys

    # Allow running from workspace root or from src/
    csv_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "malaysia_clean.csv")
    csv_path = os.path.normpath(csv_path)

    # The clean CSV is already filtered/cleaned — load it directly.
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # --- build_features ---
    features = build_features(df)
    print("=== build_features ===")
    print(f"Shape: {features.shape}")
    print("First 2 rows:")
    print(features.head(2).to_string(index=False))
    print("Last 2 rows:")
    print(features.tail(2).to_string(index=False))

    # --- get_splits ---
    train, val, holdout, feat_cols = get_splits(features)
    assert len(train) == 35, f"train={len(train)}"
    assert len(val) == 10, f"val={len(val)}"
    assert len(holdout) == 5, f"holdout={len(holdout)}"
    print("\n=== get_splits ===")
    print(f"Train: {len(train)} rows  ({train['Year'].min()}–{train['Year'].max()})")
    print(f"Val:   {len(val)} rows  ({val['Year'].min()}–{val['Year'].max()})")
    print(f"Holdout: {len(holdout)} rows  ({holdout['Year'].min()}–{holdout['Year'].max()})")
    print(f"FEATURE_COLS: {feat_cols}")

    # --- build_inference_row (actual 2021 data) ---
    row_actual = build_inference_row(df, year=2021)
    print("\n=== build_inference_row(year=2021) ===")
    print(row_actual.to_string(index=False))

    # --- build_inference_row with override ---
    override_val = 999e9
    row_override = build_inference_row(df, year=2021, predicted_gdp_override=override_val)
    assert row_override["GDP_t"].iloc[0] == override_val, "GDP_t not overridden"
    assert row_override["GDP_t1"].iloc[0] == override_val, "GDP_t1 not overridden"
    print("\n=== build_inference_row(year=2021, predicted_gdp_override=999e9) ===")
    print(row_override.to_string(index=False))
    print("\nAll assertions passed. Phase 3 feature engineering OK.")
