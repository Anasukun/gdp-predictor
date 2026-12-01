"""Malaysia nominal GDP: observed data, tested PCA/NN, and five annual forecasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
METHOD = "PCA + neural network"

st.set_page_config(page_title="Malaysia GDP Predictor", layout="wide")
st.title("Malaysia GDP Predictor")
st.caption("Actual Malaysia data • PCA + neural network • Nominal GDP at current prices")
if not (OUT / "data_evaluation.json").exists():
    st.info("Generate the evaluated forecasts first: python src/pca_nn.py")
    st.stop()
profile = json.loads((OUT / "data_evaluation.json").read_text(encoding="utf-8"))


@st.cache_data
def read_csv(name, modified):
    return pd.read_csv(OUT / name)


def table(name):
    return read_csv(name, (OUT / name).stat().st_mtime_ns)


annual_fc = table("pca_nn_annual_forecast.csv")
quarterly_fc = table("pca_nn_quarterly_forecast.csv")
actual_q = table("pca_nn_quarterly_actuals.csv")
metrics = table("pca_nn_metrics.csv")
annual_bt = table("pca_nn_annual_backtest.csv")
cutoff = profile["quarterly_cutoff"]
st.write(f"Recorded quarterly data ends at **{cutoff}**. Forecasts use that actual cutoff.")
tab_forecast, tab_evaluation, tab_data = st.tabs(
    ["Five-year forecast", "Historical evaluation", "Data and PCA"]
)

with tab_forecast:
    forecasts = annual_fc[annual_fc.status.eq("forecast")]
    first_year, last_year = int(forecasts.forecast_year.min()), int(forecasts.forecast_year.max())
    st.header(f"Malaysia GDP forecast: {first_year}–{last_year}")
    st.write(
        "The neural network predicts quarterly GDP growth from historical changes and seasonality. "
        "PCA compresses those inputs. Predicted quarters are added into calendar-year totals. "
        "These are model estimates in Malaysian ringgit, including price effects."
    )
    bridge = annual_fc[annual_fc.status.eq("partial-year estimate")]
    if not bridge.empty:
        r = bridge.iloc[0]
        st.info(f"{int(r.forecast_year)} estimate: RM {r.predicted_gdp_rm_trillion:.3f} trillion, "
                f"combining {int(r.observed_quarters)} recorded quarters with "
                f"{int(r.predicted_quarters)} predicted quarter. This is not a complete annual actual.")
    display = forecasts[["forecast_year", "predicted_gdp_rm_trillion", "pct_change",
                         "scenario_p10_rm_million", "scenario_p90_rm_million"]].copy()
    display[["scenario_p10_rm_million", "scenario_p90_rm_million"]] /= 1e6
    display.columns = ["Year", "GDP (RM trillion)", "Nominal growth (%)",
                       "Scenario P10 (RM trillion)", "Scenario P90 (RM trillion)"]
    st.dataframe(display, hide_index=True, width="stretch", column_config={
        col: st.column_config.NumberColumn(format="%.3f") for col in display if col != "Year"
    })
    yearly_actuals = table("pca_nn_annual_actuals.csv")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yearly_actuals.year, y=yearly_actuals.gdp_rm_million/1e6,
                            name="Recorded annual total", mode="lines+markers"))
    anchor = yearly_actuals.iloc[-1]
    x = [int(anchor.year)] + annual_fc.forecast_year.astype(int).tolist()
    y = [float(anchor.gdp_rm_million)/1e6] + annual_fc.predicted_gdp_rm_trillion.tolist()
    fig.add_trace(go.Scatter(x=annual_fc.forecast_year, y=annual_fc.scenario_p90_rm_million/1e6,
                            line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=annual_fc.forecast_year, y=annual_fc.scenario_p10_rm_million/1e6,
                            fill="tonexty", fillcolor="rgba(28,120,180,0.14)", line=dict(width=0),
                            name="P10–P90 residual scenarios"))
    fig.add_trace(go.Scatter(x=x, y=y, name="PCA + neural network estimate",
                            mode="lines+markers", line=dict(dash="dash")))
    fig.update_layout(yaxis_title="Nominal GDP (RM trillion)", xaxis_title="Calendar year",
                      hovermode="x unified", legend=dict(orientation="h", y=-0.2), height=470)
    st.plotly_chart(fig, width="stretch")
    year_five = annual_bt[annual_bt.method.eq(METHOD) & annual_bt.horizon_years.eq(5)]
    if not year_five.empty:
        st.warning(
            "Five-year uncertainty is substantial. In the only complete five-year historical test "
            f"available here, the neural network's year-five annual error was {year_five.ape_pct.iloc[0]:.1f}%. "
            "The shaded range is a residual-bootstrap scenario spread, not a calibrated confidence interval."
        )
    st.download_button("Download annual forecast", annual_fc.to_csv(index=False),
                       file_name="malaysia_gdp_pca_nn_forecast.csv", mime="text/csv")
    with st.expander("Quarterly actuals and the forecast path"):
        fig_q = go.Figure()
        fig_q.add_trace(go.Scatter(x=actual_q.quarter, y=actual_q.gdp_rm_million/1000,
                                  name="Recorded", mode="lines"))
        fig_q.add_trace(go.Scatter(x=quarterly_fc.quarter, y=quarterly_fc.prediction_rm_million/1000,
                                  name="Predicted", mode="lines", line=dict(dash="dash")))
        fig_q.update_layout(yaxis_title="Nominal GDP (RM billion)", xaxis_title="Quarter")
        st.plotly_chart(fig_q, width="stretch")
        st.dataframe(quarterly_fc, hide_index=True, width="stretch")

with tab_evaluation:
    st.header("Predictions tested against recorded outcomes")
    st.write(
        "Expanding-origin tests fit the imputer, scaler, PCA and model only on data available "
        "at each origin. Multi-quarter paths feed back predictions and never consume future actuals. "
        "Settings were fixed before evaluation. These tests use the latest data vintage; "
        "historical release vintages are unavailable."
    )
    holdout = metrics[metrics.partition.eq("holdout") & metrics.horizon.eq(1)].copy()
    st.subheader(f"One quarter ahead: {profile['holdout_start']}–{profile['holdout_end']}")
    st.caption("Eight sequential forecasts. Each fit may use actuals available before its own origin.")
    holdout["MAE (RM billion)"] = holdout.mae_rm_million/1000
    holdout["RMSE (RM billion)"] = holdout.rmse_rm_million/1000
    st.dataframe(holdout[["method", "n", "MAE (RM billion)", "RMSE (RM billion)", "mape_pct"]],
                 hide_index=True, width="stretch")
    nn = holdout.loc[holdout.method.eq(METHOD)].iloc[0]
    naive = holdout.loc[holdout.method.eq("Seasonal naive")].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Neural network MAPE", f"{nn.mape_pct:.2f}%")
    b.metric("Seasonal naive MAPE", f"{naive.mape_pct:.2f}%")
    c.metric("MAE reduction vs seasonal naive", f"{(1-nn.mae_rm_million/naive.mae_rm_million)*100:.1f}%")
    st.caption("MAPE measures average absolute percentage error. It is not an accuracy percentage or a five-year guarantee.")
    st.subheader("Five-year test from a fixed 2020 Q4 origin")
    st.write(
        "Only data through 2020 Q4 was fitted for this test. All 20 quarters from 2021 to 2025 "
        "were predicted recursively. This short source history provides only one complete "
        "five-calendar-year test window."
    )
    long = annual_bt[annual_bt.origin.eq("2020Q4") & annual_bt.method.eq(METHOD)].copy()
    long["Actual (RM trillion)"] = long.actual_rm_million/1e6
    long["Predicted (RM trillion)"] = long.prediction_rm_million/1e6
    st.dataframe(long[["target_year", "horizon_years", "Actual (RM trillion)",
                       "Predicted (RM trillion)", "ape_pct"]], hide_index=True, width="stretch")
    with st.expander("Every test horizon and baseline"):
        st.dataframe(metrics, hide_index=True, width="stretch")
        st.caption("Overlapping origins are dependent observations. n counts predictions, not independent replications.")
        bt = table("pca_nn_backtest.csv")
        st.download_button("Download all backtests", bt.to_csv(index=False),
                           file_name="malaysia_gdp_backtests.csv", mime="text/csv")

with tab_data:
    st.header("Evaluated input data")
    st.write(
        f"Annual source: **{profile['annual_malaysia_rows']} Malaysia records**, "
        f"{profile['annual_years'][0]}–{profile['annual_years'][1]}. "
        f"Quarterly source: **{profile['absolute_quarters']} GDP quarters**, "
        f"{profile['quarterly_start']}–{cutoff}, plus both supplied growth series."
    )
    official = profile["official_csv_verification"]
    if official.get("status") == "checked" and official.get("matched_rows") == official.get("local_rows") and official.get("max_value_difference") == 0:
        st.success(f"All {official['local_rows']} supplied quarterly rows matched the official download at the analysis run.")
    else:
        st.info("Official-source comparison was unavailable or incomplete. See the saved data evaluation.")
    st.markdown("[OpenDOSM source and units](https://open.dosm.gov.my/data-catalogue/gdp_qtr_nominal)")
    st.write(
        "The annual figures are numerically consistent with USD: multiplying by their exchange "
        "rate and dividing by one million reconciles the overlapping RM annual totals within "
        f"{profile['currency_reconciliation_max_abs_pct']:.3f}%. "
        "Formal annual-source unit metadata is absent. The GDP level series are not spliced."
    )
    st.subheader("Annual economic indicators: separate retrospective test")
    st.write(
        "All varying annual economic indicators are assessed. The duplicate AMA exchange rate "
        "is excluded; signed log changes allow legitimate negative inventory changes. "
        "Annual indicators end in 2021, so their unavailable future values are not invented "
        "as predictors of the current forecast."
    )
    annual_eval = table("annual_pca_nn_backtest.csv")
    past = annual_eval[annual_eval.partition.eq("holdout")]
    annual_persistence = np.mean(np.abs(past.actual_source_units-past.persistence_source_units)/past.actual_source_units)*100
    st.write(f"Annual holdout 2017–2021: neural network MAPE **{past.ape_pct.mean():.2f}%**; "
             f"persistence **{annual_persistence:.2f}%**. "
             "The annual neural network does not beat persistence in this window.")
    st.dataframe(table("annual_indicator_audit.csv"), hide_index=True, width="stretch")
    st.subheader("What PCA contributes")
    st.write(
        f"The final quarterly model compresses 11 historical/seasonal inputs into "
        f"**{profile['pca_components']} principal components**, retaining "
        f"**{sum(profile['pca_explained_variance'])*100:.2f}%** of their standardized input variance. "
        "That percentage measures retained input variation, not forecast accuracy. "
        "PCA is fitted afresh inside every historical training prefix."
    )
    st.dataframe(table("pca_nn_loadings.csv"), hide_index=True, width="stretch")
    st.caption("Neural network: one hidden layer of four tanh units, L2 regularization, fixed seed. "
               f"Recorded convergence warnings: {profile['total_convergence_warnings']}.")
    st.download_button("Download data evaluation", json.dumps(profile, indent=2),
                       file_name="data_evaluation.json", mime="application/json")
