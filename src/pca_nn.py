"""Reproducible Malaysia-only GDP audit, PCA/NN backtest, and five-year forecast.

Run from the project root: python src/pca_nn.py
"""

from __future__ import annotations

import hashlib
import io
import json
import warnings
from pathlib import Path
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
GDP = "Gross Domestic Product (GDP)"
OFFICIAL_URL = "https://storage.dosm.gov.my/gdp/gdp_qtr_nominal.csv"
METHODS = ("PCA + neural network", "PCA + ridge", "Seasonal naive", "Seasonal drift")
Q_FEATURES = [f"log_change_lag_{i}" for i in range(8)] + [
    "latest_log_yoy", "next_quarter_sin", "next_quarter_cos"
]


def source_path(name, root=ROOT):
    """The root files are authoritative; data/ is a fallback, never a silent merge."""
    path = root / name
    return path if path.exists() else root / "data" / name


def read_sources(annual_path, quarterly_path):
    annual_all = pd.read_csv(annual_path)
    annual_all.columns = annual_all.columns.str.strip()
    for col in annual_all.select_dtypes(include=["object", "string"]).columns:
        annual_all[col] = annual_all[col].str.strip()
    annual = annual_all.loc[annual_all.Country.str.casefold().eq("malaysia")].copy()
    if annual.empty or not annual.CountryID.eq(458).all():
        raise ValueError("Malaysia country name/ID is absent or inconsistent.")
    for col in annual.columns.difference(["Country", "Currency"]):
        annual[col] = pd.to_numeric(annual[col], errors="raise")
        if np.isinf(annual[col]).any():
            raise ValueError(f"Nonfinite annual economic values in {col}.")
    annual = annual.sort_values("Year").reset_index(drop=True)
    if annual.Year.duplicated().any() or not np.all(np.diff(annual.Year) == 1):
        raise ValueError("Malaysia annual years must be unique and consecutive.")
    if not np.isfinite(annual[GDP]).all() or not annual[GDP].gt(0).all():
        raise ValueError("Annual GDP must be finite and positive.")

    quarterly = pd.read_csv(quarterly_path, parse_dates=["date"])
    quarterly["value"] = pd.to_numeric(quarterly.value, errors="raise")
    if quarterly[["date", "series", "value"]].isna().any().any():
        raise ValueError("Quarterly data contains missing fields.")
    if quarterly.duplicated(["series", "date"]).any():
        raise ValueError("Duplicate quarter/series: annual totals would double count.")
    if not set(quarterly.series).issubset({"abs", "growth_yoy", "growth_qoq"}):
        raise ValueError("Unknown quarterly series.")
    if not np.isfinite(quarterly.value).all():
        raise ValueError("Quarterly values must be finite.")
    dates = quarterly.date
    if not (dates.dt.is_quarter_start & dates.dt.day.eq(1)).all():
        raise ValueError("Quarterly dates must be calendar quarter starts.")
    absolute = quarterly.loc[quarterly.series.eq("abs")].sort_values("date")
    periods = pd.PeriodIndex(absolute.date, freq="Q")
    if len(periods) < 40 or not np.all(np.diff(periods.asi8) == 1):
        raise ValueError("Need at least 40 consecutive absolute GDP quarters.")
    if not absolute.value.gt(0).all():
        raise ValueError("Absolute quarterly GDP must be positive.")
    series = pd.Series(absolute.value.to_numpy(float), index=periods, name="gdp_rm_million")
    return annual_all, annual, quarterly, series


def quarterly_features(levels, next_quarter):
    """Only the nine most recent observed/recursively predicted levels are used."""
    levels = np.asarray(levels, dtype=float)
    if len(levels) < 9 or not np.isfinite(levels).all() or np.any(levels <= 0):
        raise ValueError("Feature history needs at least nine finite, positive quarters.")
    changes = np.diff(np.log(levels[-9:]))[::-1]
    angle = 2 * np.pi * (next_quarter.quarter - 1) / 4
    return np.r_[changes, np.log(levels[-1] / levels[-5]), np.sin(angle), np.cos(angle)]


def make_pipeline(method):
    if method == METHODS[0]:
        # Fixed before evaluation; small network, no random early-stopping split.
        estimator = MLPRegressor(
            hidden_layer_sizes=(4,), activation="tanh", solver="lbfgs",
            alpha=1.0, max_iter=3000, tol=1e-7, random_state=42,
            early_stopping=False,
        )
    elif method == METHODS[1]:
        estimator = Ridge(alpha=1.0)
    else:
        raise ValueError(f"No fitted pipeline for baseline {method!r}.")
    regression = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, svd_solver="full")),
        ("regressor", estimator),
    ])
    return TransformedTargetRegressor(regressor=regression, transformer=StandardScaler())


def fit_quarterly(history, method):
    if method not in METHODS[:2]:
        return None, 0
    x = np.vstack([quarterly_features(history.iloc[:i], history.index[i])
                   for i in range(9, len(history))])
    y = np.diff(np.log(history.to_numpy()))[8:]
    model = make_pipeline(method)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    failures = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, failures


def forecast_path(history, periods, method, model=None, shocks=None):
    """Freeze fitted parameters and recurse without reading future actual values."""
    values = history.to_numpy(float).tolist()
    periods = pd.PeriodIndex(periods, freq="Q")
    if len(periods) and periods[0] != history.index[-1] + 1:
        raise ValueError("Forecast must begin immediately after the last actual quarter.")
    if len(periods) > 1 and not np.all(np.diff(periods.asi8) == 1):
        raise ValueError("Forecast periods must be consecutive.")
    yoy = np.log(np.asarray(values[4:]) / np.asarray(values[:-4]))
    drift = float(np.mean(yoy[-12:]))
    result = []
    for i, period in enumerate(periods):
        if method == "Seasonal naive":
            prediction = values[-4]
        elif method == "Seasonal drift":
            prediction = values[-4] * np.exp(drift)
        elif method in METHODS[:2] and model is not None:
            change = float(model.predict(quarterly_features(values, period)[None, :])[0])
            prediction = values[-1] * np.exp(change)
        else:
            raise ValueError("Unknown method or missing fitted model.")
        if shocks is not None:
            prediction *= np.exp(shocks[i])
        if not np.isfinite(prediction) or prediction <= 0:
            raise ValueError("Model generated invalid GDP; forecast was not silently clipped.")
        values.append(float(prediction))
        result.append(float(prediction))
    return np.asarray(result)


def backtest_quarterly(series):
    rows, convergence = [], 0
    holdout_start = series.index[-8]
    # Every fit, imputer, scaler and PCA sees only the prefix at its origin.
    for end in range(24, len(series)):
        history = series.iloc[:end]
        future = series.index[end:min(end + 20, len(series))]
        for method in METHODS:
            model, count = fit_quarterly(history, method)
            convergence += count
            predicted = forecast_path(history, future, method, model)
            for h, (period, pred) in enumerate(zip(future, predicted), start=1):
                actual = float(series.loc[period])
                rows.append(dict(
                    origin=str(history.index[-1]), target_quarter=str(period),
                    horizon=h, method=method, actual=actual, prediction=pred,
                    signed_error=pred-actual, abs_error=abs(pred-actual),
                    ape_pct=abs(pred-actual)/actual*100,
                    partition="holdout" if period >= holdout_start else "development",
                ))
    return pd.DataFrame(rows), convergence


def summarize_backtest(backtest):
    rows = []
    for (partition, method, horizon), group in backtest.groupby(["partition", "method", "horizon"]):
        rows.append(dict(
            partition=partition, method=method, horizon=int(horizon), n=len(group),
            mae_rm_million=float(group.abs_error.mean()),
            rmse_rm_million=float(np.sqrt(np.mean(group.signed_error**2))),
            mape_pct=float(group.ape_pct.mean()),
        ))
    return pd.DataFrame(rows)


def annual_indicator_backtest(annual):
    """Use every nonconstant economic indicator retrospectively, without inventing future X."""
    numeric = [c for c in annual if c not in ["Year", "CountryID", "Country", "Currency"]]
    audit = pd.DataFrame([
        dict(column=c, missing=int(annual[c].isna().sum()),
             unique=int(annual[c].nunique()), negative=int(annual[c].lt(0).sum()),
             minimum=float(annual[c].min()), maximum=float(annual[c].max()))
        for c in numeric
    ])
    retained = [c for c in numeric if c != "AMA exchange rate" and annual[c].nunique() > 1]
    v = annual[retained].to_numpy(float)
    transformed = np.sign(v) * np.log1p(np.abs(v))
    x = np.diff(transformed, axis=0)[:-1]
    x = np.column_stack([x, np.log(annual[GDP].to_numpy()[1:-1])])
    y = np.diff(np.log(annual[GDP].to_numpy()))[1:]
    targets = annual.Year.to_numpy()[2:]
    previous = annual[GDP].to_numpy()[1:-1]
    records, convergence = [], 0
    for i in range(20, len(y)):
        model = make_pipeline(METHODS[0])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x[:i], y[:i])
        convergence += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        pred = previous[i] * np.exp(float(model.predict(x[i:i+1])[0]))
        actual = float(annual[GDP].iloc[i+2])
        records.append(dict(
            target_year=int(targets[i]), training_target_end=int(targets[i-1]),
            actual_source_units=actual, prediction_source_units=pred,
            persistence_source_units=previous[i], ape_pct=abs(pred-actual)/actual*100,
            partition="holdout" if targets[i] >= 2017 else "development",
        ))
    return audit, pd.DataFrame(records), retained, convergence


def complete_annual(series):
    if not series.index.is_unique:
        raise ValueError("Duplicate quarters cannot form an annual actual total.")
    frame = pd.DataFrame({"year": series.index.year, "quarter": series.index.quarter,
                          "gdp_rm_million": series.to_numpy()})
    counts = frame.groupby("year").quarter.nunique()
    return frame[frame.year.isin(counts[counts.eq(4)].index)].groupby("year").gdp_rm_million.sum()


def annual_forecast(series, periods, predictions):
    actual = pd.DataFrame({"period": series.index, "actual": series.to_numpy()})
    forecast = pd.DataFrame({"period": periods, "prediction": predictions})
    combined = actual.merge(forecast, on="period", how="outer")
    combined["year"] = combined.period.map(lambda p: p.year)
    combined["total"] = combined.actual.fillna(combined.prediction)
    rows = []
    last_total = None
    for year, group in combined.sort_values("period").groupby("year"):
        if len(group) != 4:
            continue
        total = float(group.total.sum())
        n_pred = int(group.prediction.notna().sum())
        if n_pred:
            rows.append(dict(
                forecast_year=int(year), predicted_gdp_rm_million=total,
                predicted_gdp_rm_trillion=total/1e6,
                observed_quarters=4-n_pred, predicted_quarters=n_pred,
                status="partial-year estimate" if n_pred < 4 else "forecast",
                pct_change=(total/last_total-1)*100 if last_total else np.nan,
            ))
        last_total = total
    return pd.DataFrame(rows)


def residual_scenarios(model, series, periods, residuals, simulations=400):
    """Moving-block residual bootstrap; descriptive scenario spread, not calibrated coverage."""
    residuals = np.asarray(residuals)
    residuals = residuals - residuals.mean()
    rng = np.random.default_rng(42)
    paths = np.tile(series.to_numpy(), (simulations, 1))
    shocks = np.empty((simulations, len(periods)))
    for k in range(0, len(periods), 4):
        starts = rng.integers(0, len(residuals), size=simulations)
        block = residuals[(starts[:, None] + np.arange(4)) % len(residuals)]
        shocks[:, k:k+4] = block[:, :min(4, len(periods)-k)]
    for k, period in enumerate(periods):
        x = np.vstack([quarterly_features(path, period) for path in paths])
        prediction = paths[:, -1] * np.exp(model.predict(x) + shocks[:, k])
        if not np.isfinite(prediction).all() or np.any(prediction <= 0):
            raise ValueError("Invalid scenario generated; inspect model stability.")
        paths = np.column_stack([paths, prediction])
    return paths[:, len(series):]


def run_analysis(root=ROOT, verify_live=True):
    out = root / "outputs"
    out.mkdir(exist_ok=True)
    annual_path = source_path("Global Economy Indicators.csv", root)
    q_path = source_path("gdp_qtr_nominal.csv", root)
    all_annual, annual, q, series = read_sources(annual_path, q_path)
    live = {"status": "not checked"}
    if verify_live:
        try:
            with urlopen(OFFICIAL_URL, timeout=20) as response:
                official = pd.read_csv(io.BytesIO(response.read()), parse_dates=["date"])
            matched = q.merge(official, on=["date", "series"], suffixes=("_local", "_official"))
            live = dict(status="checked", matched_rows=len(matched), local_rows=len(q),
                        official_rows=len(official), official_latest=str(official.date.max().date()),
                        max_value_difference=float((matched.value_local-matched.value_official).abs().max()))
        except Exception as exc:
            live = dict(status="unavailable", reason=str(exc))

    growth_checks = {}
    levels_by_date = q.loc[q.series.eq("abs")].set_index("date").value.sort_index()
    for label, lag in [("growth_yoy", 4), ("growth_qoq", 1)]:
        supplied = q.loc[q.series.eq(label)].set_index("date").value
        delta = (levels_by_date.pct_change(lag)*100-supplied).dropna()
        growth_checks[label] = dict(compared_rows=len(delta), max_abs_percentage_point_difference=float(delta.abs().max()))

    totals = complete_annual(series)
    recon = annual[["Year", GDP, "IMF based exchange rate"]].merge(
        totals.rename("dosm_rm_million"), left_on="Year", right_index=True)
    recon["annual_times_fx_div_million"] = recon[GDP]*recon["IMF based exchange rate"]/1e6
    recon["difference_pct"] = (recon.annual_times_fx_div_million/recon.dosm_rm_million-1)*100
    recon.to_csv(out / "source_reconciliation.csv", index=False)
    audit, annual_bt, retained, annual_warnings = annual_indicator_backtest(annual)
    audit.to_csv(out / "annual_indicator_audit.csv", index=False)
    annual_bt.to_csv(out / "annual_pca_nn_backtest.csv", index=False)

    bt, convergence = backtest_quarterly(series)
    metrics = summarize_backtest(bt)
    bt.to_csv(out / "pca_nn_backtest.csv", index=False)
    metrics.to_csv(out / "pca_nn_metrics.csv", index=False)
    holdout_start = series.index[-8]
    bt[bt.partition.eq("holdout") & bt.horizon.eq(1)].to_csv(
        out / "pca_nn_holdout_predictions.csv", index=False)
    model, final_warnings = fit_quarterly(series, METHODS[0])
    eval_history = series.iloc[:-8]
    eval_model, eval_warnings = fit_quarterly(eval_history, METHODS[0])
    bundle = dict(pipeline=model, method=METHODS[0], training_end=str(series.index[-1]),
                  feature_names=Q_FEATURES, units="RM million, nominal", training_rows=len(series)-9)
    joblib.dump(bundle, out / "pca_nn_pipeline.joblib")
    joblib.dump(dict(bundle, pipeline=eval_model, training_end=str(eval_history.index[-1]),
                     training_rows=len(eval_history)-9), out / "pca_nn_eval_pipeline.joblib")
    last_year = series.index[-1].year
    periods = pd.period_range(series.index[-1]+1, f"{last_year+5}Q4", freq="Q")
    neural_predictions = forecast_path(series, periods, METHODS[0], model)
    final_fc = annual_forecast(series, periods, neural_predictions)
    one_step = bt[bt.method.eq(METHODS[0]) & bt.horizon.eq(1)]
    residuals = np.log(one_step.actual.to_numpy()/one_step.prediction.to_numpy())
    scenarios = residual_scenarios(model, series, periods, residuals)
    for idx, row in final_fc.iterrows():
        year = int(row.forecast_year)
        year_mask = periods.year == year
        observed = float(series[series.index.year == year].sum())
        totals_sim = scenarios[:, year_mask].sum(axis=1) + observed
        low, high = np.quantile(totals_sim, [0.1, 0.9])
        final_fc.loc[idx, "scenario_p10_rm_million"] = low
        final_fc.loc[idx, "scenario_p90_rm_million"] = high
    final_fc.to_csv(out / "pca_nn_annual_forecast.csv", index=False)
    future_rows = pd.DataFrame({"quarter": periods.astype(str), "prediction_rm_million": neural_predictions,
                                "horizon_quarters": np.arange(1, len(periods)+1)})
    for method in METHODS[1:]:
        fitted, _ = fit_quarterly(series, method)
        future_rows[method] = forecast_path(series, periods, method, fitted)
    future_rows.to_csv(out / "pca_nn_quarterly_forecast.csv", index=False)
    pd.DataFrame({"quarter": series.index.astype(str), "gdp_rm_million": series.to_numpy()}).to_csv(
        out / "pca_nn_quarterly_actuals.csv", index=False)
    totals.rename_axis("year").to_csv(out / "pca_nn_annual_actuals.csv")

    pca = model.regressor_.named_steps["pca"]
    pd.DataFrame(pca.components_.T, index=Q_FEATURES,
                 columns=[f"PC{i+1}" for i in range(pca.n_components_)]).rename_axis("feature").to_csv(
        out / "pca_nn_loadings.csv")
    development = metrics[metrics.partition.eq("development") & metrics.horizon.eq(1)]
    best = development.loc[development.mae_rm_million.idxmin(), "method"]
    profile = dict(
        annual_file=str(annual_path), quarterly_file=str(q_path),
        annual_sha256=hashlib.sha256(annual_path.read_bytes()).hexdigest(),
        quarterly_sha256=hashlib.sha256(q_path.read_bytes()).hexdigest(),
        annual_all_rows=len(all_annual), annual_all_countries=int(all_annual.Country.nunique()),
        annual_malaysia_rows=len(annual), annual_years=[int(annual.Year.min()), int(annual.Year.max())],
        annual_missing={k:int(v) for k,v in annual.isna().sum().items() if v},
        annual_used_indicators=retained, quarterly_rows=len(q), absolute_quarters=len(series),
        quarterly_start=str(series.index[0]), quarterly_cutoff=str(series.index[-1]),
        quarterly_units="RM million, nominal (current prices)",
        official_csv_verification=live, growth_series_checks=growth_checks,
        currency_reconciliation_max_abs_pct=float(recon.difference_pct.abs().max()),
        currency_interpretation="Annual figures are consistent with USD after FX conversion; formal annual metadata not supplied. Never splice with RM levels.",
        holdout_start=str(holdout_start), holdout_end=str(series.index[-1]),
        minimum_backtest_history_quarters=24, model_selection="Fixed architecture/settings; no holdout tuning.",
        development_best_one_quarter_method=str(best), published_forecast_method=METHODS[0],
        pca_components=int(pca.n_components_), pca_explained_variance=pca.explained_variance_ratio_.tolist(),
        total_convergence_warnings=convergence+annual_warnings+final_warnings+eval_warnings,
        residual_scenario_paths=400, residual_count=len(residuals), scenario_block_quarters=4,
        scenario_band="10th-90th percentile moving-block residual bootstrap; not calibrated prediction intervals.",
        limitations=["Latest-vintage backtests assume historical availability; release-vintage data is absent.",
                     "Only one complete five-calendar-year quarterly hindcast window is available in this sample.",
                     "Annual indicators end in 2021 and are evaluated separately, not projected as observed inputs.",
                     "PCA reduces dimensionality; it does not itself predict GDP or establish causation.",
                     "Long-horizon errors compound. Scenario bands exclude many structural and policy risks."],
    )
    (out / "data_evaluation.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    # Aggregate only complete calendar-year predictions from each fixed forecast origin.
    annual_tests = []
    for (origin, method), group in bt.groupby(["origin", "method"]):
        if pd.Period(origin, freq="Q").quarter != 4:
            continue
        for year, yr in group.groupby(group.target_quarter.str[:4]):
            if len(yr) == 4:
                actual, pred = yr.actual.sum(), yr.prediction.sum()
                annual_tests.append(dict(origin=origin, method=method, target_year=int(year),
                    horizon_years=int(year)-pd.Period(origin, freq="Q").year,
                    actual_rm_million=actual, prediction_rm_million=pred,
                    ape_pct=abs(pred-actual)/actual*100))
    pd.DataFrame(annual_tests).to_csv(out / "pca_nn_annual_backtest.csv", index=False)
    print("Verified data:", len(annual), "Malaysia annual records;", len(series), "GDP quarters.", flush=True)
    print("Holdout, one-quarter ahead:\n", metrics[metrics.partition.eq("holdout") & metrics.horizon.eq(1)].to_string(index=False), flush=True)
    print("PCA + neural network annual forecast (RM trillion):\n", final_fc.to_string(index=False), flush=True)
    print("Convergence warnings:", profile["total_convergence_warnings"], flush=True)
    return profile, final_fc, metrics


if __name__ == "__main__":
    run_analysis()
