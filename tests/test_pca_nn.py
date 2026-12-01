"""Checks of future-data isolation, recursive maths, units, and delivered outputs."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.pca_nn import (METHODS, ROOT, annual_forecast, backtest_quarterly,
                        complete_annual, fit_quarterly, forecast_path,
                        quarterly_features, read_sources)


@pytest.fixture(scope="module")
def sources():
    return read_sources(ROOT / "Global Economy Indicators.csv", ROOT / "gdp_qtr_nominal.csv")


def test_duplicate_quarters_are_rejected_before_summing(sources, tmp_path):
    q = sources[2]
    path = tmp_path / "duplicate.csv"
    pd.concat([q, q.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate quarter"):
        read_sources(ROOT / "Global Economy Indicators.csv", path)
    with pytest.raises(ValueError, match="Duplicate quarters"):
        complete_annual(pd.concat([sources[3], sources[3].iloc[:1]]))


def test_feature_alignment_uses_past_nine_quarters(sources):
    s = sources[3].iloc[:24]
    x = quarterly_features(s, s.index[-1]+1)
    assert x[0] == pytest.approx(np.log(s.iloc[-1]/s.iloc[-2]))
    assert x[7] == pytest.approx(np.log(s.iloc[-8]/s.iloc[-9]))
    assert x[8] == pytest.approx(np.log(s.iloc[-1]/s.iloc[-5]))


def test_scaler_and_pca_are_fitted_only_to_training_prefix(sources):
    s = sources[3].iloc[:30]
    model, warnings = fit_quarterly(s, METHODS[0])
    train_x = np.vstack([quarterly_features(s.iloc[:i], s.index[i]) for i in range(9, len(s))])
    scaler = model.regressor_.named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, train_x.mean(axis=0))
    assert scaler.n_samples_seen_ == 21
    assert warnings == 0


def test_future_actuals_do_not_change_earlier_forecast_paths(sources):
    s = sources[3]
    altered = s.copy()
    altered.iloc[-4:] *= 2
    original = backtest_quarterly(s)[0]
    changed = backtest_quarterly(altered)[0]
    cutoff = str(s.index[-5])
    columns = ["origin", "target_quarter", "horizon", "method"]
    left = original[original.origin.le(cutoff)].set_index(columns)
    right = changed[changed.origin.le(cutoff)].set_index(columns)
    np.testing.assert_allclose(left.prediction, right.prediction)
    assert not np.array_equal(left.actual, right.actual)


def test_recursion_and_calendar_year_aggregation(sources):
    s = sources[3]
    before = s.copy()
    periods = pd.period_range(s.index[-1]+1, f"{s.index[-1].year+5}Q4", freq="Q")

    class ConstantLogChange:
        def predict(self, x):
            return np.repeat(0.01, len(x))

    predictions = forecast_path(s, periods, METHODS[0], ConstantLogChange())
    np.testing.assert_allclose(predictions, s.iloc[-1]*np.exp(0.01*np.arange(1, len(periods)+1)))
    pd.testing.assert_series_equal(s, before)
    annual = annual_forecast(s, periods, predictions)
    bridge = annual.iloc[0]
    assert bridge.predicted_gdp_rm_million == pytest.approx(s.iloc[-3:].sum()+predictions[0])
    assert bridge.observed_quarters == 3
    forecast = annual[annual.status.eq("forecast")]
    assert forecast.forecast_year.tolist() == list(range(s.index[-1].year+1, s.index[-1].year+6))
    for row in forecast.itertuples():
        expected = sum(p for q, p in zip(periods, predictions) if q.year == row.forecast_year)
        assert row.predicted_gdp_rm_million == pytest.approx(expected)
        assert row.predicted_gdp_rm_trillion == pytest.approx(expected/1e6)


def test_saved_evaluation_and_forecast_have_distinct_training_cutoffs(sources):
    out = ROOT / "outputs"
    fitted = joblib.load(out / "pca_nn_pipeline.joblib")
    evaluated = joblib.load(out / "pca_nn_eval_pipeline.joblib")
    assert pd.Period(evaluated["training_end"], freq="Q") < pd.Period(fitted["training_end"], freq="Q")
    assert fitted["training_rows"]-evaluated["training_rows"] == 8
    fc = pd.read_csv(out / "pca_nn_annual_forecast.csv")
    assert len(fc[fc.status.eq("forecast")]) == 5
    assert np.isfinite(fc.select_dtypes(include="number")).all().all()
    assert (fc.scenario_p10_rm_million < fc.scenario_p90_rm_million).all()
    profile = json.loads((out / "data_evaluation.json").read_text())
    assert profile["quarterly_units"] == "RM million, nominal (current prices)"
    assert profile["total_convergence_warnings"] == 0
    annual, quarterly = sources[1], sources[3]
    last = annual.iloc[-1]
    actual_rm_total = quarterly[quarterly.index.year == int(last.Year)].sum()
    converted = last["Gross Domestic Product (GDP)"] * last["IMF based exchange rate"] / 1e6
    assert abs(converted/actual_rm_total-1) < 0.003


def test_streamlit_app_renders_all_views_without_errors():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "src" / "app.py")).run(timeout=30)
    assert not app.exception
    assert [tab.label.split("  ", 1)[-1] for tab in app.tabs] == [
        "GDP Outlook", "Scenario Explorer", "Model Reliability", "Data & Method"
    ]
    app.slider[0].set_value(1.0).run(timeout=30)
    assert not app.exception
