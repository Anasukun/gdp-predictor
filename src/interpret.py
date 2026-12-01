# Phase 5 — Model interpretation.
# Exports:
#   compute_importances(pipeline, X_val, y_val)
#     - Returns built-in feature importances and permutation importances
#       computed on the validation set (2007–2016).
#
# GDP units: confirmed USD (Kaggle source; 2021 ≈ USD 373 billion).

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_OUTPUTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs"))
_MALAYSIA_CSV = os.path.join(_OUTPUTS_DIR, "malaysia_clean.csv")


# ---------------------------------------------------------------------------
# Config C (best config from Phase 4 — training-through-2006 model for interpretation)
# ---------------------------------------------------------------------------
_CONFIG_C = dict(n_estimators=200, max_depth=None, min_samples_leaf=2, random_state=42)


def compute_importances(pipeline, X_val: pd.DataFrame, y_val: np.ndarray) -> dict:
    """Compute built-in and permutation feature importances.

    Parameters
    ----------
    pipeline : fitted RandomForestRegressor trained on 1972–2006 training data only.
               Must NOT be the dev-refitted model (1972–2016) to avoid leakage.
    X_val    : validation feature DataFrame (2007–2016, 10 rows), columns = FEATURE_COLS.
    y_val    : validation target array (GDP_next for 2007–2016).

    Returns
    -------
    dict with keys:
        'builtin'      : pd.Series — mean decrease in impurity (MDI) per feature.
        'permutation'  : pd.DataFrame — mean and std of permutation importance per feature.

    Notes
    -----
    Limitations to keep in mind (do NOT claim causal economic drivers):
    - Only 10 validation observations make all rankings exploratory.
    - Serial dependence in annual GDP series means shuffling a feature for
      permutation importance disrupts temporal structure, inflating apparent importance.
    - GDP_t and GDP_t1 are highly correlated (one-year lag of the same series),
      making their individual rankings unstable across bootstrap samples.
    - If sector indicators are added later, overlapping totals (e.g., Total Value Added
      and sub-sector columns) will further destabilise rankings.
    """
    feature_cols = list(X_val.columns)

    # --- Built-in importance (mean decrease in impurity) ---
    builtin = pd.Series(
        pipeline.feature_importances_,
        index=feature_cols,
        name="builtin_importance",
    ).sort_values(ascending=False)

    # --- Permutation importance (validation set, scoring = neg_MAE) ---
    perm_result = permutation_importance(
        pipeline,
        X_val.values,
        y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=20,
        random_state=42,
    )
    perm_df = pd.DataFrame(
        {
            "perm_mean": perm_result.importances_mean,
            "perm_std": perm_result.importances_std,
        },
        index=feature_cols,
    ).sort_values("perm_mean", ascending=False)

    # --- Print comparison table ---
    print("\n=== Feature Importances (Phase 5) ===")
    print(f"  {'Feature':<20} {'Built-in (MDI)':>18} {'Perm Mean':>14} {'Perm Std':>12}")
    print("  " + "-" * 20 + "  " + "-" * 18 + "  " + "-" * 14 + "  " + "-" * 12)
    for feat in feature_cols:
        bi = builtin.get(feat, float("nan"))
        pm = perm_df.loc[feat, "perm_mean"] if feat in perm_df.index else float("nan")
        ps = perm_df.loc[feat, "perm_std"] if feat in perm_df.index else float("nan")
        print(f"  {feat:<20}  {bi:>18.4f}  {pm:>14.6f}  {ps:>12.6f}")

    print(
        "\n  NOTE: Rankings are exploratory only.\n"
        "  - Only 10 validation observations (2007-2016); results are sensitive to individual years.\n"
        "  - Annual GDP series has strong serial dependence; permutation importance disrupts\n"
        "    this temporal structure and may overstate or understate true relevance.\n"
        "  - GDP_t and GDP_t1 are highly correlated (r ~0.99+); their individual rankings\n"
        "    are unstable across bootstrap samples.\n"
        "  - Do not interpret these rankings as causal economic drivers.\n"
    )

    return {"builtin": builtin, "permutation": perm_df}


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Allow running from workspace root or from src/
    sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

    from src.data_prep import load_malaysia_annual
    from src.features import build_features, get_splits, FEATURE_COLS

    # --- Load data ---
    if not os.path.exists(_MALAYSIA_CSV):
        print(f"ERROR: malaysia_clean.csv not found at {_MALAYSIA_CSV}")
        print("Run Phase 2 first: python src/data_prep.py")
        sys.exit(1)

    annual_df = load_malaysia_annual(
        os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "data", "Global Economy Indicators.csv")
        )
    )

    features_df = build_features(annual_df)
    train, val, holdout, feat_cols = get_splits(features_df)

    X_train = train[feat_cols]
    y_train = train["GDP_next"].values
    X_val = val[feat_cols]
    y_val = val["GDP_next"].values

    # --- Fit Config C on training data only (1972–2006, 35 examples) ---
    # This is the pre-refit model: trained through 2006, NOT the dev-refitted
    # model (1972–2016). Using it here avoids leakage of val-period labels into
    # the importance computation.
    print("  Fitting Config C on training data only (1972-2006, 35 examples) ...")
    rf_train_only = RandomForestRegressor(**_CONFIG_C)
    rf_train_only.fit(X_train.values, y_train)
    print(f"  Fitted. n_estimators={rf_train_only.n_estimators}, "
          f"max_depth={rf_train_only.max_depth}, "
          f"min_samples_leaf={rf_train_only.min_samples_leaf}")

    # --- Compute importances ---
    result = compute_importances(rf_train_only, X_val, y_val)

    print("\n  Built-in importances (sorted):")
    print(result["builtin"].to_string())
    print("\n  Permutation importances (sorted by mean):")
    print(result["permutation"].to_string())

    print("\nPhase 5 complete.")
